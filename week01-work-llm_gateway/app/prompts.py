import json
import logging
import sqlite3
import string
from datetime import datetime, timezone
from typing import Optional

from .config import settings
from .ir import ErrorCode, GatewayError

logger = logging.getLogger("gateway")

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS prompts (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  version INTEGER NOT NULL,
  content TEXT NOT NULL,
  variables TEXT,
  description TEXT,
  created_at TEXT NOT NULL,
  UNIQUE(name, version)
);
"""


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.database_path)
    conn.row_factory = sqlite3.Row
    return conn


def create_prompt(name: str, content: str, variables: list[str], description: str = "") -> dict:
    """新建一个提示词版本：同名自动递增版本号。"""
    with _conn() as conn:
        row = conn.execute("SELECT MAX(version) AS v FROM prompts WHERE name = ?", (name,)).fetchone()
        version = (row["v"] or 0) + 1
        conn.execute(
            """INSERT INTO prompts (name, version, content, variables, description, created_at)
               VALUES (?,?,?,?,?,?)""",
            (name, version, content, json.dumps(variables, ensure_ascii=False), description,
             datetime.now(timezone.utc).isoformat()),
        )
        return {"name": name, "version": version}


def list_prompts() -> list[dict]:
    """列出每个提示词名称及其最新版本。"""
    with _conn() as conn:
        rows = conn.execute(
            """SELECT name, MAX(version) AS latest_version, COUNT(*) AS versions
               FROM prompts GROUP BY name ORDER BY name"""
        ).fetchall()
    return [dict(r) for r in rows]


def get_prompt(name: str, version: Optional[int] = None) -> dict:
    """取某个版本；version 为 None 时取最新版本。找不到抛 PROMPT_NOT_FOUND。"""
    with _conn() as conn:
        if version is None:
            row = conn.execute(
                "SELECT * FROM prompts WHERE name = ? ORDER BY version DESC LIMIT 1", (name,)
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM prompts WHERE name = ? AND version = ?", (name, version)
            ).fetchone()
    if row is None:
        raise GatewayError(ErrorCode.PROMPT_NOT_FOUND, f"prompt '{name}' 不存在（version={version}）")
    d = dict(row)
    d["variables"] = json.loads(d["variables"] or "[]")
    return d


def list_versions(name: str) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT version, variables, description, created_at FROM prompts WHERE name = ? ORDER BY version",
            (name,),
        ).fetchall()
    if not rows:
        raise GatewayError(ErrorCode.PROMPT_NOT_FOUND, f"prompt '{name}' 不存在")
    return [dict(r) for r in rows]


def delete_version(name: str, version: int) -> None:
    with _conn() as conn:
        cur = conn.execute("DELETE FROM prompts WHERE name = ? AND version = ?", (name, version))
    if cur.rowcount == 0:
        raise GatewayError(ErrorCode.PROMPT_NOT_FOUND, f"prompt '{name}@{version}' 不存在")


def render(content: str, variables: dict[str, str]) -> str:
    """用 string.Template 做 ${var} 替换，缺变量抛 PROMPT_VAR_MISSING。"""
    try:
        return string.Template(content).substitute(variables)
    except KeyError as e:
        raise GatewayError(ErrorCode.PROMPT_VAR_MISSING, f"缺少模板变量: {e.args[0]}")


def resolve_ref(prompt_ref: str) -> tuple[str, Optional[int]]:
    """解析 'name@v2' / 'name@latest' / 'name'，返回 (name, version)。"""
    if "@" in prompt_ref:
        name, ver = prompt_ref.rsplit("@", 1)
        if ver.lower() == "latest":
            return name, None
        try:
            return name, int(ver)
        except ValueError:
            raise GatewayError(ErrorCode.INVALID_REQUEST, f"非法的 prompt_ref 版本: {prompt_ref}")
    return prompt_ref, None


def resolve_for_chat(prompt_ref: str, variables: Optional[dict[str, str]]) -> str:
    """chat 请求里 prompt_ref 的展开：取版本 + 渲染，返回可直接插入 system 的文本。"""
    name, version = resolve_ref(prompt_ref)
    prompt = get_prompt(name, version)
    variables = variables or {}
    extra = set(variables) - set(prompt["variables"])
    if extra:
        logger.warning("prompt '%s' 传入多余变量（已忽略）: %s", name, sorted(extra))
    return render(prompt["content"], variables)