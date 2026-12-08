import os
import re
from typing import Any

import yaml
from dotenv import dotenv_values
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """从 .env 读取的全局设置。密钥只来自环境变量，不进 yaml。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com"

    models_config: str = "./models.yaml"
    database_path: str = "./gateway.db"
    gateway_api_key: str = ""
    retry_max_attempts: int = 3
    log_level: str = "INFO"


settings = Settings()

# pydantic-settings 只把 .env 读进 Settings，不会写进 os.environ；
# 这里把 .env 的条目回写环境变量，保证 models.yaml 的 ${ENV} 插值、api_key_env
# 以及用户自定义的环境变量名都能生效。显式环境变量优先（setdefault）。
for _name, _value in dotenv_values(".env").items():
    if _value:
        os.environ.setdefault(_name, _value)


class ModelConfig:
    """单个模型的注册信息（models.yaml 中一条）。"""

    def __init__(self, name: str, raw: dict[str, Any]):
        self.name = name
        self.adapter: str = raw["adapter"]
        self.upstream_model: str = raw.get("upstream_model", name)
        self.base_url: str = _interpolate(raw.get("base_url", ""))
        self.api_key_env: str = raw.get("api_key_env", "")
        rl = raw.get("rate_limit") or {}
        self.qps: float = float(rl.get("qps", 0))
        self.burst: int = int(rl.get("burst", 0))

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""


# 匹配 ${VAR} 或 ${VAR:default}，用于 yaml 里的环境变量插值
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def _interpolate(value: str) -> str:
    if not isinstance(value, str):
        return value

    def repl(m: re.Match) -> str:
        var_name, default = m.group(1), m.group(2)
        return os.environ.get(var_name, default if default is not None else "")

    return _ENV_PATTERN.sub(repl, value)


def load_models(path: str) -> dict[str, ModelConfig]:
    """加载模型注册表，返回 {模型名: ModelConfig}。启动时调用一次，不支持热加载。"""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    models: dict[str, ModelConfig] = {}
    for name, raw in (data.get("models") or {}).items():
        models[name] = ModelConfig(name, raw)
    return models