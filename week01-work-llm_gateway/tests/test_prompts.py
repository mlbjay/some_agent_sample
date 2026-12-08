import sqlite3

import pytest

from app import metrics, prompts
from app.adapters import _prepare
from app.config import ModelConfig, settings
from app.ir import ErrorCode, GatewayError, Message, UnifiedRequest


@pytest.fixture(autouse=True)
def _clean_prompts():
    """每个用例前清空表，避免版本号互相污染。"""
    metrics.init_db()
    conn = sqlite3.connect(settings.database_path)
    with conn:
        conn.execute("DELETE FROM prompts")
    conn.close()
    yield


def test_version_increments_and_render():
    assert prompts.create_prompt("greet", "你好 ${name}", ["name"])["version"] == 1
    assert prompts.create_prompt("greet", "Hi ${name}!", ["name"])["version"] == 2

    latest = prompts.get_prompt("greet")
    assert latest["version"] == 2
    assert prompts.render(latest["content"], {"name": "老王"}) == "Hi 老王!"
    assert prompts.get_prompt("greet", 1)["content"] == "你好 ${name}"


def test_render_missing_variable():
    with pytest.raises(GatewayError) as e:
        prompts.render("你好 ${name}", {})
    assert e.value.code == ErrorCode.PROMPT_VAR_MISSING


def test_resolve_ref():
    assert prompts.resolve_ref("greet@2") == ("greet", 2)
    assert prompts.resolve_ref("greet@latest") == ("greet", None)
    assert prompts.resolve_ref("greet") == ("greet", None)
    with pytest.raises(GatewayError):
        prompts.resolve_ref("greet@abc")


def test_prompt_ref_injected_as_system_message():
    prompts.create_prompt("greet", "你是${role}", ["role"])
    cfg = ModelConfig("m", {"adapter": "openai", "upstream_model": "m"})
    req = UnifiedRequest(
        model="m",
        messages=[Message(role="user", content="hi")],
        prompt_ref="greet@latest",
        prompt_variables={"role": "助手"},
    )
    _prepare(req, {"m": cfg})
    assert req.messages[0].role == "system"
    assert req.messages[0].content == "你是助手"
    assert req.messages[1].content == "hi"


def test_prompt_not_found():
    with pytest.raises(GatewayError) as e:
        prompts.resolve_for_chat("nope@1", {})
    assert e.value.code == ErrorCode.PROMPT_NOT_FOUND