import json
import os

import httpx

from app.adapters import AnthropicAdapter, OpenAIAdapter
from app.config import ModelConfig
from app.ir import Message, UnifiedRequest

OPENAI_SSE = (
    'data: {"type":"response.output_text.delta","delta":"你"}\n\n'
    'data: {"type":"response.output_text.delta","delta":"好"}\n\n'
    'data: {"type":"response.completed","response":{"status":"completed",'
    '"usage":{"input_tokens":5,"output_tokens":2,'
    '"input_tokens_details":{"cached_tokens":1},"output_tokens_details":{"reasoning_tokens":0}}}}\n\n'
)

ANTHROPIC_SSE = (
    'event: message_start\n'
    'data: {"type":"message_start","message":{"usage":{"input_tokens":7,"output_tokens":0}}}\n\n'
    'event: content_block_delta\n'
    'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"哈"}}\n\n'
    'event: message_delta\n'
    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n'
    'event: message_stop\n'
    'data: {"type":"message_stop"}\n\n'
)


def _openai_cfg() -> ModelConfig:
    os.environ["OPENAI_API_KEY"] = "sk-test"
    return ModelConfig(
        "gpt-4o",
        {
            "adapter": "openai",
            "upstream_model": "gpt-4o-2024",
            "base_url": "https://fake.test/v1",
            "api_key_env": "OPENAI_API_KEY",
        },
    )


def _anthropic_cfg() -> ModelConfig:
    os.environ["ANTHROPIC_API_KEY"] = "ak-test"
    return ModelConfig(
        "claude",
        {
            "adapter": "anthropic",
            "upstream_model": "claude-sonnet-4-20250514",
            "base_url": "https://fake.test",
            "api_key_env": "ANTHROPIC_API_KEY",
        },
    )


def _request(**kwargs) -> UnifiedRequest:
    kwargs.setdefault("messages", [Message(role="user", content="hi")])
    return UnifiedRequest(model=kwargs.pop("model", "gpt-4o"), **kwargs)


async def test_openai_chat_translation():
    captured = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "resp_1",
                "status": "completed",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "OK"}]}
                ],
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 4,
                    "input_tokens_details": {"cached_tokens": 2},
                    "output_tokens_details": {"reasoning_tokens": 1},
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAIAdapter(client)
    req = _request(
        messages=[
            Message(role="system", content="你是助手"),
            Message(role="user", content="hi"),
        ],
        max_tokens=64,
        response_format={"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object"}}},
    )
    resp = await adapter.chat(req, _openai_cfg())
    await client.aclose()

    assert captured["url"] == "https://fake.test/v1/responses"
    assert captured["auth"] == "Bearer sk-test"
    assert captured["body"]["model"] == "gpt-4o-2024"
    assert captured["body"]["instructions"] == "你是助手"
    assert captured["body"]["input"] == [{"role": "user", "content": "hi"}]
    assert captured["body"]["max_output_tokens"] == 64
    assert captured["body"]["text"]["format"]["type"] == "json_schema"
    assert captured["body"]["text"]["format"]["name"] == "out"
    assert resp.text == "OK"
    assert resp.usage.prompt_tokens == 3
    assert resp.usage.cached_tokens == 2
    assert resp.usage.reasoning_tokens == 1


async def test_openai_stream():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=OPENAI_SSE.encode(), headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAIAdapter(client)
    events = [ev async for ev in adapter.stream(_request(), _openai_cfg())]
    await client.aclose()

    assert [e.text for e in events if e.type == "text_delta"] == ["你", "好"]
    assert events[-1].type == "done"
    assert events[-1].usage.prompt_tokens == 5
    assert events[-1].usage.completion_tokens == 2


async def test_anthropic_chat_translation():
    captured = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("x-api-key")
        captured["version"] = request.headers.get("anthropic-version")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "content": [{"type": "text", "text": "好的"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 9, "output_tokens": 2, "cache_read_input_tokens": 4},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = AnthropicAdapter(client)
    req = _request(
        model="claude",
        messages=[
            Message(role="system", content="系统提示"),
            Message(role="user", content="hi"),
        ],
        response_format={"type": "json_object"},
    )
    resp = await adapter.chat(req, _anthropic_cfg())
    await client.aclose()

    assert captured["url"] == "https://fake.test/v1/messages"
    assert captured["api_key"] == "ak-test"
    assert captured["version"] == "2023-06-01"
    assert captured["body"]["model"] == "claude-sonnet-4-20250514"
    assert captured["body"]["max_tokens"] == 1024  # 未传时默认值
    assert captured["body"]["system"].startswith("系统提示")
    assert "只输出合法 JSON" in captured["body"]["system"]
    assert resp.text == "好的"
    assert resp.usage.cached_tokens == 4


async def test_anthropic_stream():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=ANTHROPIC_SSE.encode(), headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = AnthropicAdapter(client)
    events = [ev async for ev in adapter.stream(_request(model="claude"), _anthropic_cfg())]
    await client.aclose()

    assert [e.text for e in events if e.type == "text_delta"] == ["哈"]
    assert events[-1].type == "done"
    assert events[-1].usage.prompt_tokens == 7
    assert events[-1].usage.completion_tokens == 1
    assert events[-1].stop_reason == "end_turn"


async def test_upstream_4xx_not_retried():
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": "bad request"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAIAdapter(client)
    try:
        await adapter.chat(_request(), _openai_cfg())
        raise AssertionError("应当抛异常")
    except Exception as e:
        assert "400" in str(e)
    await client.aclose()
    assert calls["n"] == 1