import os
import subprocess
import sys


def test_dotenv_is_exported_for_yaml(tmp_path):
    """.env 中的自定义变量必须能被 models.yaml 的 ${ENV} 与 api_key_env 使用。"""
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-dotenv\n"
        "OPENAI_BASE_URL=http://dotenv.local/v1\n"
        "CUSTOM_KEY=custom-secret\n",
        encoding="utf-8",
    )
    (tmp_path / "models.yaml").write_text(
        "models:\n"
        "  m:\n"
        "    adapter: openai\n"
        "    base_url: ${OPENAI_BASE_URL:https://default.local/v1}\n"
        "    api_key_env: CUSTOM_KEY\n",
        encoding="utf-8",
    )

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": project_root}
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CUSTOM_KEY"):
        env.pop(name, None)  # 确保只从 .env 读取

    code = (
        "from app.config import load_models;"
        "m = load_models('models.yaml')['m'];"
        "print(m.base_url); print(m.api_key)"
    )
    out = subprocess.check_output([sys.executable, "-c", code], cwd=tmp_path, env=env, text=True)

    assert "http://dotenv.local/v1" in out
    assert "custom-secret" in out