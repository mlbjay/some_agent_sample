import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_models(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    ids = [m["id"] for m in r.json()["data"]]
    assert "gpt-4o" in ids and "claude-sonnet-4" in ids


def test_model_not_found_openai_shape(client):
    r = client.post("/v1/responses", json={"model": "no-such-model", "input": "hi"})
    assert r.status_code == 400
    body = r.json()
    assert body["error"]["code"] == "MODEL_NOT_FOUND"


def test_model_not_found_anthropic_shape(client):
    r = client.post(
        "/v1/messages",
        json={"model": "no-such-model", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 400
    body = r.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "not_found_error"


def test_validation_error_anthropic_shape(client):
    r = client.post("/v1/messages", json={})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_validation_error_openai_shape(client):
    r = client.post("/v1/responses", json={"model": "gpt-4o", "input": {"bad": "type"}})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_REQUEST"


def test_prompts_crud(client):
    name = f"p_{uuid.uuid4().hex[:8]}"
    r = client.post("/v1/prompts", json={"name": name, "content": "你好 ${who}", "variables": ["who"]})
    assert r.status_code == 200 and r.json()["version"] == 1
    r = client.post("/v1/prompts", json={"name": name, "content": "Hi ${who}", "variables": ["who"]})
    assert r.json()["version"] == 2

    assert client.get("/v1/prompts").json()["data"][0]["name"] == name
    versions = client.get(f"/v1/prompts/{name}").json()["data"]
    assert [v["version"] for v in versions] == [1, 2]
    assert client.get(f"/v1/prompts/{name}/1").json()["content"] == "你好 ${who}"

    r = client.post(f"/v1/prompts/{name}/render?version=1", json={"variables": {"who": "老王"}})
    assert r.json()["text"] == "你好 老王"
    r = client.post(f"/v1/prompts/{name}/render", json={"variables": {}})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "PROMPT_VAR_MISSING"

    assert client.delete(f"/v1/prompts/{name}/1").json() == {"deleted": True}
    assert client.get(f"/v1/prompts/{name}/1").status_code == 404


def test_gateway_auth(monkeypatch, client):
    monkeypatch.setattr(settings, "gateway_api_key", "secret")
    assert client.get("/v1/models").status_code == 401
    assert client.get("/healthz").status_code == 200
    r = client.get("/v1/models", headers={"Authorization": "Bearer secret"})
    assert r.status_code == 200


def test_usage_endpoint(client):
    r = client.get("/v1/usage")
    assert r.status_code == 200
    body = r.json()
    assert {"by_model", "by_day", "recent"} <= set(body)