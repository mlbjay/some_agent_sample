import httpx
import pytest

from app import adapters, metrics
from app.adapters import TokenBucket, init_adapters, invoke, invoke_stream
from app.config import ModelConfig, settings
from app.ir import ErrorCode, GatewayError, Message, UnifiedRequest


def _cfg(name: str, **extra) -> ModelConfig:
    raw = {"adapter": "openai", "upstream_model": name, "base_url": "https://fake.test/v1"}
    raw.update(extra)
    return ModelConfig(name, raw)


def _req(model: str = "retry-model") -> UnifiedRequest:
    return UnifiedRequest(model=model, messages=[Message(role="user", content="hi")])


async def test_token_bucket_rejects_when_empty():
    bucket = TokenBucket(qps=0.001, burst=1)
    await bucket.acquire()
    with pytest.raises(GatewayError) as e:
        await bucket.acquire()
    assert e.value.code == ErrorCode.RATE_LIMITED
    assert e.value.retry_after and e.value.retry_after > 0


async def test_retry_then_success(monkeypatch):
    monkeypatch.setattr(adapters, "_delay", lambda attempt: 0)
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(
            200,
            json={
                "id": "resp_retry",
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    init_adapters(client)
    cfg = _cfg("retry-model")
    resp = await invoke(_req(), {"retry-model": cfg}, "req_retry")
    await client.aclose()

    assert calls["n"] == 3
    assert resp.text == "ok"


async def test_retry_exhausted_returns_upstream_error():
    settings.retry_max_attempts = 2

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "unavailable"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    init_adapters(client)
    try:
        with pytest.raises(GatewayError) as e:
            await invoke(_req("exhaust-model"), {"exhaust-model": _cfg("exhaust-model")}, "req_exhaust")
        assert e.value.code == ErrorCode.UPSTREAM_ERROR
        assert e.value.http_status == 502
    finally:
        settings.retry_max_attempts = 3
        await client.aclose()


async def test_rate_limited_via_invoke():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "resp_rl",
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    init_adapters(client)
    cfg = _cfg("rl-model", rate_limit={"qps": 0.001, "burst": 1})
    models = {"rl-model": cfg}
    await invoke(_req("rl-model"), models, "req_rl_1")
    with pytest.raises(GatewayError) as e:
        await invoke(_req("rl-model"), models, "req_rl_2")
    await client.aclose()

    assert e.value.code == ErrorCode.RATE_LIMITED
    assert e.value.http_status == 429
    assert e.value.retry_after is not None


async def test_stream_retry_before_first_token(monkeypatch):
    monkeypatch.setattr(adapters, "_delay", lambda attempt: 0)
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(500, json={"error": "boom"})
        sse = (
            'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'
            'data: {"type":"response.completed","response":{"status":"completed",'
            '"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
        )
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    init_adapters(client)
    gen = await invoke_stream(_req("stream-retry-model"), {"stream-retry-model": _cfg("stream-retry-model")}, "req_sr")
    events = [ev async for ev in gen]
    await client.aclose()

    assert calls["n"] == 3
    assert [e.text for e in events if e.type == "text_delta"] == ["ok"]
    assert events[-1].type == "done"


async def test_stream_rate_limited_before_iteration():
    """流式限流必须在返回生成器之前抛错，否则响应头已发出就回不了 429。"""

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"", headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    init_adapters(client)
    cfg = _cfg("rl-stream", rate_limit={"qps": 0.001, "burst": 1})
    models = {"rl-stream": cfg}

    first = await invoke_stream(_req("rl-stream"), models, "req_srl_1")
    [ev async for ev in first]

    with pytest.raises(GatewayError) as e:
        await invoke_stream(_req("rl-stream"), models, "req_srl_2")
    await client.aclose()

    assert e.value.code == ErrorCode.RATE_LIMITED
    assert e.value.http_status == 429


async def test_usage_log_recorded():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "resp_u",
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
                "usage": {"input_tokens": 11, "output_tokens": 7},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    init_adapters(client)
    await invoke(_req("usage-model"), {"usage-model": _cfg("usage-model")}, "req_usage")
    await client.aclose()

    summary = metrics.usage_summary()
    row = next(r for r in summary["recent"] if r["request_id"] == "req_usage")
    assert row["prompt_tokens"] == 11
    assert row["completion_tokens"] == 7
    assert row["status"] == "ok"