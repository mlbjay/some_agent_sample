from typing import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app import adapters
from app.adapters import BaseAdapter
from app.config import ModelConfig
from app.ir import StreamEvent, UnifiedRequest, UnifiedResponse, UsageInfo
from app.main import app


class FakeAdapter(BaseAdapter):
    """假适配器：不访问网络，只按统一事件吐两段文本。"""

    async def chat(self, req: UnifiedRequest, cfg: ModelConfig) -> UnifiedResponse:
        return UnifiedResponse(id="x", model=req.model, text="你好", usage=UsageInfo(prompt_tokens=1, completion_tokens=1))

    async def stream(self, req: UnifiedRequest, cfg: ModelConfig) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(type="text_delta", text="你")
        yield StreamEvent(type="text_delta", text="好")
        yield StreamEvent(
            type="done",
            stop_reason="completed",
            usage=UsageInfo(prompt_tokens=3, completion_tokens=2, cached_tokens=1),
        )


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setitem(adapters._adapters, "openai", FakeAdapter(None))
    monkeypatch.setitem(adapters._adapters, "anthropic", FakeAdapter(None))


def test_openai_stream_sse(client, fake):
    r = client.post("/v1/responses", json={"model": "gpt-4o", "input": "hi", "stream": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    body = r.text
    assert "event: response.output_text.delta" in body
    assert '"delta": "你"' in body or '"delta":"你"' in body
    assert "event: response.completed" in body
    assert '"input_tokens": 3' in body or '"input_tokens":3' in body


def test_anthropic_stream_sse(client, fake):
    r = client.post(
        "/v1/messages",
        json={"model": "claude-sonnet-4", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert r.status_code == 200
    body = r.text
    assert "event: message_start" in body
    assert "event: content_block_delta" in body
    assert "event: message_delta" in body
    assert '"stop_reason": "end_turn"' in body or '"stop_reason":"end_turn"' in body
    assert "event: message_stop" in body