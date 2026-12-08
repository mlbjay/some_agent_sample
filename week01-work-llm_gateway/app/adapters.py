import asyncio
import json
import logging
import random
import time
from abc import ABC, abstractmethod
from typing import AsyncIterator, Optional

import httpx

from . import metrics, prompts
from .config import ModelConfig, settings
from .ir import (
    ErrorCode,
    GatewayError,
    Message,
    StreamEvent,
    UnifiedRequest,
    UnifiedResponse,
    UsageInfo,
)

logger = logging.getLogger("gateway")


# ---------------------------------------------------------------------------
# 令牌桶限流：每模型一个，qps 为补充速率，burst 为容量。不足时立即 429，不排队。
# ---------------------------------------------------------------------------
class TokenBucket:
    def __init__(self, qps: float, burst: int):
        self.rate = qps
        self.capacity = burst
        self.tokens = float(burst)
        self.updated = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self.lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= 1:
                self.tokens -= 1
                return
            wait = (1 - self.tokens) / self.rate if self.rate > 0 else 60
            raise GatewayError(
                ErrorCode.RATE_LIMITED,
                f"模型限流触发，请 {int(wait) + 1} 秒后重试",
                retry_after=int(wait) + 1,
            )


_buckets: dict[str, TokenBucket] = {}


def _bucket(cfg: ModelConfig) -> Optional[TokenBucket]:
    """qps/burst 未配置（<=0）视为不限流。"""
    if cfg.qps <= 0 or cfg.burst <= 0:
        return None
    bucket = _buckets.get(cfg.name)
    if bucket is None:
        bucket = TokenBucket(cfg.qps, cfg.burst)
        _buckets[cfg.name] = bucket
    return bucket


# ---------------------------------------------------------------------------
# 重试：仅连接错误 / 超时 / 429 / 5xx。退避 min(base*2^n, max)+jitter。
# ---------------------------------------------------------------------------
class _RetrySignal(Exception):
    """适配器内部信号：本次失败可重试。"""

    def __init__(self, message: str, status: Optional[int] = None):
        self.status = status
        super().__init__(message)


def _delay(attempt: int) -> float:
    return min(0.5 * (2**attempt), 8.0) + random.uniform(0, 0.2)


def _retryable_status(status: int) -> bool:
    return status == 429 or status >= 500


def _upstream_error(e: Exception) -> GatewayError:
    """重试耗尽后把底层异常统一转成网关错误码。"""
    if isinstance(e, httpx.TimeoutException):
        return GatewayError(ErrorCode.UPSTREAM_TIMEOUT, f"上游超时: {e}")
    return GatewayError(ErrorCode.UPSTREAM_ERROR, f"上游调用失败: {e}")


# ---------------------------------------------------------------------------
# 适配器抽象：只做“协议翻译 + 一次上游调用”，重试/限流/记账在外层 invoke()。
# ---------------------------------------------------------------------------
class BaseAdapter(ABC):
    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    @abstractmethod
    async def chat(self, req: UnifiedRequest, cfg: ModelConfig) -> UnifiedResponse:
        ...

    @abstractmethod
    async def stream(self, req: UnifiedRequest, cfg: ModelConfig) -> AsyncIterator[StreamEvent]:
        ...

    @staticmethod
    def _url(cfg: ModelConfig, path: str) -> str:
        """拼上游地址：base_url 已带 /v1 就用，否则补上 /v1。"""
        base = cfg.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        return base + path

    @staticmethod
    def _check_status(resp: httpx.Response, body: str) -> None:
        if resp.status_code < 400:
            return
        if _retryable_status(resp.status_code):
            raise _RetrySignal(f"上游返回 {resp.status_code}: {body[:500]}", resp.status_code)
        raise GatewayError(ErrorCode.UPSTREAM_ERROR, f"上游返回 {resp.status_code}: {body[:500]}")


# ---------------------------------------------------------------------------
# OpenAI Responses API 适配器
# ---------------------------------------------------------------------------
class OpenAIAdapter(BaseAdapter):
    def _headers(self, cfg: ModelConfig) -> dict:
        return {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}

    def _body(self, req: UnifiedRequest, cfg: ModelConfig) -> dict:
        input_items = []
        instructions = []
        for m in req.messages:
            if m.role == "system":
                instructions.append(m.content)
            else:
                input_items.append({"role": m.role, "content": m.content})
        body: dict = {"model": cfg.upstream_model, "input": input_items}
        if instructions:
            body["instructions"] = "\n\n".join(instructions)
        if req.max_tokens is not None:
            body["max_output_tokens"] = req.max_tokens
        if req.temperature is not None:
            body["temperature"] = req.temperature
        if req.response_format:
            body["text"] = {"format": self._map_format(req.response_format)}
        return body

    @staticmethod
    def _map_format(rf: dict) -> dict:
        """OpenAI 的 response_format → Responses API 的 text.format。"""
        if rf.get("type") == "json_schema":
            schema = rf.get("json_schema") or {}
            fmt = {"type": "json_schema", "name": schema.get("name", "response")}
            if "schema" in schema:
                fmt["schema"] = schema["schema"]
            if "strict" in schema:
                fmt["strict"] = schema["strict"]
            return fmt
        return {"type": rf.get("type", "text")}

    @staticmethod
    def _usage(data: dict) -> UsageInfo:
        u = data.get("usage") or {}
        return UsageInfo(
            prompt_tokens=u.get("input_tokens", 0),
            completion_tokens=u.get("output_tokens", 0),
            cached_tokens=(u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0,
            reasoning_tokens=(u.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
        )

    @staticmethod
    def _text(data: dict) -> str:
        parts = []
        for item in data.get("output") or []:
            for c in item.get("content") or []:
                if c.get("type") == "output_text":
                    parts.append(c.get("text", ""))
        return "".join(parts)

    async def chat(self, req: UnifiedRequest, cfg: ModelConfig) -> UnifiedResponse:
        resp = await self.client.post(
            self._url(cfg, "/responses"),
            headers=self._headers(cfg),
            json=self._body(req, cfg),
        )
        self._check_status(resp, resp.text)
        data = resp.json()
        return UnifiedResponse(
            id=data.get("id", ""),
            model=req.model,
            text=self._text(data),
            stop_reason=data.get("status"),
            usage=self._usage(data),
        )

    async def stream(self, req: UnifiedRequest, cfg: ModelConfig) -> AsyncIterator[StreamEvent]:
        body = self._body(req, cfg)
        body["stream"] = True
        async with self.client.stream(
            "POST", self._url(cfg, "/responses"), headers=self._headers(cfg), json=body
        ) as resp:
            if resp.status_code >= 400:
                text = (await resp.aread()).decode("utf-8", "replace")
                self._check_status(resp, text)
            usage = UsageInfo()
            stop_reason = None
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                data = json.loads(payload)
                etype = data.get("type")
                if etype == "response.output_text.delta":
                    yield StreamEvent(type="text_delta", text=data.get("delta", ""))
                elif etype == "response.completed":
                    r = data.get("response") or {}
                    usage = self._usage(r)
                    stop_reason = r.get("status")
                elif etype in ("response.failed", "error"):
                    raise GatewayError(ErrorCode.UPSTREAM_ERROR, f"上游流式错误: {payload[:500]}")
            yield StreamEvent(type="done", stop_reason=stop_reason, usage=usage)


# ---------------------------------------------------------------------------
# Anthropic Messages API 适配器
# ---------------------------------------------------------------------------
class AnthropicAdapter(BaseAdapter):
    def _headers(self, cfg: ModelConfig) -> dict:
        return {
            "x-api-key": cfg.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    def _body(self, req: UnifiedRequest, cfg: ModelConfig) -> dict:
        system_parts = []
        messages = []
        for m in req.messages:
            if m.role == "system":
                system_parts.append(m.content)
            else:
                messages.append({"role": m.role, "content": m.content})
        # Anthropic 无原生 json_schema：降级为 system 约束，要求只输出合法 JSON
        if req.response_format:
            system_parts.append(
                "你必须只输出合法 JSON，不要包含任何解释或 Markdown 代码块，结构需满足："
                + json.dumps(req.response_format, ensure_ascii=False)
            )
        body: dict = {
            "model": cfg.upstream_model,
            "max_tokens": req.max_tokens or 1024,  # Anthropic 必填，未传时用默认值
            "messages": messages,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if req.temperature is not None:
            body["temperature"] = req.temperature
        return body

    @staticmethod
    def _usage(u: dict) -> UsageInfo:
        return UsageInfo(
            prompt_tokens=u.get("input_tokens", 0),
            completion_tokens=u.get("output_tokens", 0),
            cached_tokens=u.get("cache_read_input_tokens", 0) or 0,
            reasoning_tokens=0,  # Anthropic 无 reasoning token 概念
        )

    @staticmethod
    def _text(data: dict) -> str:
        return "".join(c.get("text", "") for c in data.get("content") or [] if c.get("type") == "text")

    async def chat(self, req: UnifiedRequest, cfg: ModelConfig) -> UnifiedResponse:
        resp = await self.client.post(
            self._url(cfg, "/messages"),
            headers=self._headers(cfg),
            json=self._body(req, cfg),
        )
        self._check_status(resp, resp.text)
        data = resp.json()
        return UnifiedResponse(
            id=data.get("id", ""),
            model=req.model,
            text=self._text(data),
            stop_reason=data.get("stop_reason"),
            usage=self._usage(data.get("usage") or {}),
        )

    async def stream(self, req: UnifiedRequest, cfg: ModelConfig) -> AsyncIterator[StreamEvent]:
        body = self._body(req, cfg)
        body["stream"] = True
        async with self.client.stream(
            "POST", self._url(cfg, "/messages"), headers=self._headers(cfg), json=body
        ) as resp:
            if resp.status_code >= 400:
                text = (await resp.aread()).decode("utf-8", "replace")
                self._check_status(resp, text)
            usage = UsageInfo()
            stop_reason = None
            async for line in resp.aiter_lines():
                if line.startswith("event:"):
                    continue
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload:
                    continue
                data = json.loads(payload)
                etype = data.get("type")
                if etype == "message_start":
                    usage = self._usage((data.get("message") or {}).get("usage") or {})
                elif etype == "content_block_delta":
                    delta = data.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        yield StreamEvent(type="text_delta", text=delta.get("text", ""))
                elif etype == "message_delta":
                    usage.completion_tokens = (data.get("usage") or {}).get(
                        "output_tokens", usage.completion_tokens
                    )
                    stop_reason = (data.get("delta") or {}).get("stop_reason", stop_reason)
                elif etype == "error":
                    raise GatewayError(ErrorCode.UPSTREAM_ERROR, f"上游流式错误: {payload[:500]}")
            yield StreamEvent(type="done", stop_reason=stop_reason, usage=usage)


_adapters: dict[str, BaseAdapter] = {}


def init_adapters(client: httpx.AsyncClient) -> None:
    _adapters["openai"] = OpenAIAdapter(client)
    _adapters["anthropic"] = AnthropicAdapter(client)


# ---------------------------------------------------------------------------
# 调用管线：解析 prompt_ref → 查模型 → 限流 → 重试调适配器 → 记账
# ---------------------------------------------------------------------------
def _prepare(req: UnifiedRequest, models: dict[str, ModelConfig]) -> ModelConfig:
    """路由前处理：展开 prompt_ref，并按 model 查注册表。"""
    if req.prompt_ref:
        text = prompts.resolve_for_chat(req.prompt_ref, req.prompt_variables)
        req.messages.insert(0, Message(role="system", content=text))
    cfg = models.get(req.model)
    if cfg is None:
        raise GatewayError(ErrorCode.MODEL_NOT_FOUND, f"模型 '{req.model}' 未注册")
    return cfg


def _estimate(req: UnifiedRequest, text: str) -> UsageInfo:
    """上游未返回 usage 时的兜底估算。"""
    prompt_text = "\n".join(m.content for m in req.messages)
    return UsageInfo(
        prompt_tokens=metrics.estimate_tokens(prompt_text),
        completion_tokens=metrics.estimate_tokens(text),
        estimated=True,
    )


async def invoke(req: UnifiedRequest, models: dict[str, ModelConfig], request_id: str) -> UnifiedResponse:
    try:
        cfg = _prepare(req, models)
        bucket = _bucket(cfg)
        if bucket:
            await bucket.acquire()
    except GatewayError as e:
        logger.warning(
            "request_id=%s model=%s stream=false status=rejected code=%s",
            request_id, req.model, e.code.value,
        )
        raise

    adapter = _adapters[cfg.adapter]
    started = time.monotonic()
    attempt = 0
    try:
        while True:
            try:
                resp = await adapter.chat(req, cfg)
                break
            except (_RetrySignal, httpx.TimeoutException, httpx.TransportError) as e:
                if attempt + 1 >= settings.retry_max_attempts:
                    raise _upstream_error(e)
                await asyncio.sleep(_delay(attempt))
                attempt += 1
    except GatewayError as e:
        total_ms = int((time.monotonic() - started) * 1000)
        metrics.record_usage(
            request_id, req.model, cfg.upstream_model, cfg.adapter, False,
            UsageInfo(), None, total_ms, "error", attempt, e.code.value,
        )
        logger.warning(
            "request_id=%s model=%s adapter=%s stream=false status=error code=%s retries=%d total_ms=%d",
            request_id, req.model, cfg.adapter, e.code.value, attempt, total_ms,
        )
        raise
    except Exception:
        total_ms = int((time.monotonic() - started) * 1000)
        metrics.record_usage(
            request_id, req.model, cfg.upstream_model, cfg.adapter, False,
            UsageInfo(), None, total_ms, "error", attempt, ErrorCode.INTERNAL_ERROR.value,
        )
        logger.exception(
            "request_id=%s model=%s adapter=%s stream=false status=error code=%s retries=%d total_ms=%d",
            request_id, req.model, cfg.adapter, ErrorCode.INTERNAL_ERROR.value, attempt, total_ms,
        )
        raise

    total_ms = int((time.monotonic() - started) * 1000)
    if resp.usage.prompt_tokens == 0 and resp.usage.completion_tokens == 0:
        resp.usage = _estimate(req, resp.text)
    metrics.record_usage(
        request_id, req.model, cfg.upstream_model, cfg.adapter, False,
        resp.usage, None, total_ms, "ok", attempt,
    )
    logger.info(
        "request_id=%s model=%s adapter=%s stream=false status=ok retries=%d total_ms=%d tokens=%d/%d",
        request_id, req.model, cfg.adapter, attempt, total_ms,
        resp.usage.prompt_tokens, resp.usage.completion_tokens,
    )
    return resp


async def invoke_stream(
    req: UnifiedRequest, models: dict[str, ModelConfig], request_id: str
) -> AsyncIterator[StreamEvent]:
    # 路由与限流在这里完成（而不是生成器内部），保证流式请求也能在发响应头之前返回 400/429。
    try:
        cfg = _prepare(req, models)
        bucket = _bucket(cfg)
        if bucket:
            await bucket.acquire()
    except GatewayError as e:
        logger.warning(
            "request_id=%s model=%s stream=true status=rejected code=%s",
            request_id, req.model, e.code.value,
        )
        raise

    adapter = _adapters[cfg.adapter]

    async def _gen() -> AsyncIterator[StreamEvent]:
        t0 = time.monotonic()
        ttft_ms: Optional[int] = None
        emitted = False  # 已向客户端发出文本后不再重试
        attempt = 0
        collected: list[str] = []
        usage = UsageInfo()
        try:
            while True:
                try:
                    async for ev in adapter.stream(req, cfg):
                        if ev.type == "text_delta":
                            if ttft_ms is None:
                                ttft_ms = int((time.monotonic() - t0) * 1000)
                            emitted = True
                            collected.append(ev.text)
                            yield ev
                        else:  # done
                            usage = ev.usage or UsageInfo()
                            yield ev
                    break
                except (_RetrySignal, httpx.TimeoutException, httpx.TransportError) as e:
                    if emitted or attempt + 1 >= settings.retry_max_attempts:
                        raise _upstream_error(e)
                    await asyncio.sleep(_delay(attempt))
                    attempt += 1
        except GatewayError as e:
            total_ms = int((time.monotonic() - t0) * 1000)
            metrics.record_usage(
                request_id, req.model, cfg.upstream_model, cfg.adapter, True,
                usage, ttft_ms, total_ms, "error", attempt, e.code.value,
            )
            logger.warning(
                "request_id=%s model=%s adapter=%s stream=true status=error code=%s retries=%d ttft_ms=%s total_ms=%d",
                request_id, req.model, cfg.adapter, e.code.value, attempt, ttft_ms, total_ms,
            )
            raise
        except Exception:
            total_ms = int((time.monotonic() - t0) * 1000)
            metrics.record_usage(
                request_id, req.model, cfg.upstream_model, cfg.adapter, True,
                usage, ttft_ms, total_ms, "error", attempt, ErrorCode.INTERNAL_ERROR.value,
            )
            logger.exception(
                "request_id=%s model=%s adapter=%s stream=true status=error code=%s retries=%d ttft_ms=%s total_ms=%d",
                request_id, req.model, cfg.adapter, ErrorCode.INTERNAL_ERROR.value, attempt, ttft_ms, total_ms,
            )
            raise GatewayError(ErrorCode.INTERNAL_ERROR, "网关内部错误")

        total_ms = int((time.monotonic() - t0) * 1000)
        if usage.prompt_tokens == 0 and usage.completion_tokens == 0:
            usage = _estimate(req, "".join(collected))
        metrics.record_usage(
            request_id, req.model, cfg.upstream_model, cfg.adapter, True,
            usage, ttft_ms, total_ms, "ok", attempt,
        )
        logger.info(
            "request_id=%s model=%s adapter=%s stream=true status=ok retries=%d ttft_ms=%s total_ms=%d tokens=%d/%d",
            request_id, req.model, cfg.adapter, attempt, ttft_ms, total_ms,
            usage.prompt_tokens, usage.completion_tokens,
        )

    return _gen()