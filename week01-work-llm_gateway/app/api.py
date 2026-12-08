import json
import time
import uuid
from typing import Any, Optional, Union

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import metrics, prompts
from .adapters import invoke, invoke_stream
from .config import ModelConfig
from .ir import (
    GatewayError,
    Message,
    UnifiedRequest,
)

router = APIRouter()


# ---------------------------------------------------------------------------
# 协议请求体（只声明需要的字段，其余忽略；prompt_ref/prompt_variables 是网关扩展）
# ---------------------------------------------------------------------------
class OpenAIResponsesBody(BaseModel):
    model: str
    input: Optional[Union[str, list[dict]]] = None  # 字符串或 items 数组
    instructions: Optional[str] = None
    max_output_tokens: Optional[int] = None
    temperature: Optional[float] = None
    stream: bool = False
    text: Optional[dict] = None          # Responses API 原生：{"format": {...}}
    response_format: Optional[dict] = None  # 兼容 Chat Completions 写法
    prompt_ref: Optional[str] = None
    prompt_variables: Optional[dict[str, str]] = None


class AnthropicMessagesBody(BaseModel):
    model: str
    max_tokens: Optional[int] = None
    messages: list[dict] = []
    system: Any = None
    temperature: Optional[float] = None
    stream: bool = False
    response_format: Optional[dict] = None
    prompt_ref: Optional[str] = None
    prompt_variables: Optional[dict[str, str]] = None


def _content_text(content: Any) -> str:
    """content 可能是字符串，也可能是 [{type, text}] 块数组，统一取出文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict))
    return ""


def _openai_to_ir(body: OpenAIResponsesBody) -> UnifiedRequest:
    messages: list[Message] = []
    if body.instructions:
        messages.append(Message(role="system", content=body.instructions))
    if isinstance(body.input, str):
        messages.append(Message(role="user", content=body.input))
    elif isinstance(body.input, list):
        for item in body.input:
            role = item.get("role", "user")
            if role in ("system", "developer"):
                role = "system"
            if role not in ("system", "user", "assistant"):
                continue
            messages.append(Message(role=role, content=_content_text(item.get("content"))))
    response_format = body.response_format
    if body.text and isinstance(body.text.get("format"), dict):
        response_format = body.text["format"]
    return UnifiedRequest(
        model=body.model,
        messages=messages,
        temperature=body.temperature,
        max_tokens=body.max_output_tokens,
        stream=body.stream,
        response_format=response_format,
        prompt_ref=body.prompt_ref,
        prompt_variables=body.prompt_variables,
    )


def _anthropic_to_ir(body: AnthropicMessagesBody) -> UnifiedRequest:
    messages: list[Message] = []
    if body.system:
        messages.append(Message(role="system", content=_content_text(body.system)))
    for m in body.messages:
        role = m.get("role", "user")
        if role not in ("system", "user", "assistant"):
            continue
        messages.append(Message(role=role, content=_content_text(m.get("content"))))
    return UnifiedRequest(
        model=body.model,
        messages=messages,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
        stream=body.stream,
        response_format=body.response_format,
        prompt_ref=body.prompt_ref,
        prompt_variables=body.prompt_variables,
    )


# ---------------------------------------------------------------------------
# 出站格式：按入站协议序列化响应与 SSE，严禁串协议
# ---------------------------------------------------------------------------
def _openai_response(rid: str, model: str, resp) -> dict:
    return {
        "id": rid,
        "object": "response",
        "created_at": int(time.time()),
        "model": model,
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": f"msg_{rid}",
                "role": "assistant",
                "content": [{"type": "output_text", "text": resp.text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": resp.usage.prompt_tokens,
            "output_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.prompt_tokens + resp.usage.completion_tokens,
            "input_tokens_details": {"cached_tokens": resp.usage.cached_tokens},
            "output_tokens_details": {"reasoning_tokens": resp.usage.reasoning_tokens},
        },
    }


def _anthropic_response(rid: str, model: str, resp) -> dict:
    return {
        "id": rid,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": resp.text}],
        "stop_reason": _to_anthropic_stop(resp.stop_reason),
        "stop_sequence": None,
        "usage": {
            "input_tokens": resp.usage.prompt_tokens,
            "output_tokens": resp.usage.completion_tokens,
            "cache_read_input_tokens": resp.usage.cached_tokens,
        },
    }


def _to_anthropic_stop(reason: Optional[str]) -> Optional[str]:
    return {
        "stop": "end_turn",
        "completed": "end_turn",
        "max_tokens": "max_tokens",
        "incomplete": "max_tokens",  # Responses 因长度截断时的状态
    }.get(reason, reason)


async def _openai_sse(events, rid: str, model: str):
    """把统一事件序列化成 OpenAI Responses 风格的 SSE。"""
    try:
        async for ev in events:
            if ev.type == "text_delta":
                data = {"type": "response.output_text.delta", "delta": ev.text}
                yield f"event: response.output_text.delta\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            else:
                usage = ev.usage
                data = {
                    "type": "response.completed",
                    "response": {
                        "id": rid,
                        "object": "response",
                        "model": model,
                        "status": "completed",
                        "usage": {
                            "input_tokens": usage.prompt_tokens if usage else 0,
                            "output_tokens": usage.completion_tokens if usage else 0,
                            "input_tokens_details": {"cached_tokens": usage.cached_tokens if usage else 0},
                            "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens if usage else 0},
                        },
                    },
                }
                yield f"event: response.completed\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    except GatewayError as e:
        data = {"type": "error", "error": {"type": "server_error", "code": e.code.value, "message": e.message}}
        yield f"event: response.failed\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _anthropic_sse(events, rid: str, model: str):
    """把统一事件序列化成 Anthropic Messages 风格的 SSE。"""
    yield (
        "event: message_start\ndata: "
        + json.dumps(
            {
                "type": "message_start",
                "message": {
                    "id": rid, "type": "message", "role": "assistant", "model": model,
                    "content": [], "stop_reason": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )
    yield (
        "event: content_block_start\ndata: "
        + json.dumps({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        + "\n\n"
    )
    try:
        async for ev in events:
            if ev.type == "text_delta":
                data = {"type": "content_block_delta", "index": 0,
                        "delta": {"type": "text_delta", "text": ev.text}}
                yield f"event: content_block_delta\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            else:
                usage = ev.usage
                data = {"type": "message_delta",
                        "delta": {"stop_reason": _to_anthropic_stop(ev.stop_reason)},
                        "usage": {"output_tokens": usage.completion_tokens if usage else 0}}
                yield f"event: message_delta\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    except GatewayError as e:
        data = {"type": "error", "error": {"type": "api_error", "message": e.message}}
        yield f"event: error\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    finally:
        yield "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
        yield "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"


def _models(request: Request) -> dict[str, ModelConfig]:
    return request.app.state.models


SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


# ---------------------------------------------------------------------------
# 业务路由
# ---------------------------------------------------------------------------
@router.post("/v1/responses")
async def responses(body: OpenAIResponsesBody, request: Request):
    req = _openai_to_ir(body)
    rid = f"resp_{uuid.uuid4().hex}"
    models = _models(request)
    if body.stream:
        events = await invoke_stream(req, models, rid)
        return StreamingResponse(
            _openai_sse(events, rid, body.model),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )
    resp = await invoke(req, models, rid)
    return _openai_response(rid, body.model, resp)


@router.post("/v1/messages")
async def messages(body: AnthropicMessagesBody, request: Request):
    req = _anthropic_to_ir(body)
    rid = f"msg_{uuid.uuid4().hex}"
    models = _models(request)
    if body.stream:
        events = await invoke_stream(req, models, rid)
        return StreamingResponse(
            _anthropic_sse(events, rid, body.model),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )
    resp = await invoke(req, models, rid)
    return _anthropic_response(rid, body.model, resp)


@router.get("/v1/models")
async def list_models(request: Request):
    return {
        "object": "list",
        "data": [{"id": name, "object": "model", "owned_by": "gateway"} for name in _models(request)],
    }


@router.get("/v1/usage")
async def usage():
    return metrics.usage_summary()


@router.get("/healthz")
async def healthz():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# 提示词版本管理
# ---------------------------------------------------------------------------
class PromptCreate(BaseModel):
    name: str
    content: str
    variables: list[str] = []
    description: str = ""


class PromptRender(BaseModel):
    variables: dict[str, str] = {}


@router.post("/v1/prompts")
async def create_prompt(body: PromptCreate):
    return prompts.create_prompt(body.name, body.content, body.variables, body.description)


@router.get("/v1/prompts")
async def list_prompts_route():
    return {"data": prompts.list_prompts()}


@router.get("/v1/prompts/{name}")
async def prompt_versions(name: str):
    return {"data": prompts.list_versions(name)}


@router.get("/v1/prompts/{name}/{version}")
async def prompt_detail(name: str, version: int):
    return prompts.get_prompt(name, version)


@router.post("/v1/prompts/{name}/render")
async def render_prompt(name: str, body: PromptRender, version: Optional[int] = None):
    p = prompts.get_prompt(name, version)
    return {"name": name, "version": p["version"], "text": prompts.render(p["content"], body.variables)}


@router.delete("/v1/prompts/{name}/{version}")
async def delete_prompt_version(name: str, version: int):
    prompts.delete_version(name, version)
    return {"deleted": True}