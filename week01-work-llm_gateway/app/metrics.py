import sqlite3
from datetime import datetime, timezone
from typing import Optional

import tiktoken

from .config import settings
from .ir import UsageInfo

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS usage_log (
  id INTEGER PRIMARY KEY,
  request_id TEXT,
  model TEXT,
  upstream_model TEXT,
  adapter TEXT,
  stream INTEGER,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  cached_tokens INTEGER,
  reasoning_tokens INTEGER,
  estimated INTEGER,
  ttft_ms INTEGER,
  total_ms INTEGER,
  status TEXT,
  retry_count INTEGER,
  error_code TEXT,
  created_at TEXT
);
"""


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.database_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """启动时建表（usage_log 与 prompts 在同一数据库）。"""
    from .prompts import CREATE_SQL as PROMPTS_CREATE_SQL

    with _conn() as conn:
        conn.execute(_CREATE_SQL)
        conn.execute(PROMPTS_CREATE_SQL)


def estimate_tokens(text: str) -> int:
    """上游未返回 usage 时的兜底估算：用 tiktoken 按 cl100k_base 编码计数。"""
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # tiktoken 不可用（如无法下载编码文件）时退化为按字符近似
        return max(1, len(text) // 4)


def record_usage(
    request_id: str,
    model: str,
    upstream_model: str,
    adapter: str,
    stream: bool,
    usage: UsageInfo,
    ttft_ms: Optional[int],
    total_ms: int,
    status: str,
    retry_count: int,
    error_code: Optional[str] = None,
) -> None:
    """写一条调用记录。"""
    with _conn() as conn:
        conn.execute(
            """INSERT INTO usage_log (request_id, model, upstream_model, adapter, stream,
               prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens, estimated,
               ttft_ms, total_ms, status, retry_count, error_code, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                request_id, model, upstream_model, adapter, int(stream),
                usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens,
                usage.reasoning_tokens, int(usage.estimated),
                ttft_ms, total_ms, status, retry_count, error_code,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def usage_summary() -> dict:
    """GET /v1/usage：按模型、按日期的汇总 + 最近明细。"""
    with _conn() as conn:
        by_model = [
            dict(r)
            for r in conn.execute(
                """SELECT model, COUNT(*) AS calls,
                          SUM(prompt_tokens) AS prompt_tokens,
                          SUM(completion_tokens) AS completion_tokens,
                          SUM(cached_tokens) AS cached_tokens,
                          SUM(reasoning_tokens) AS reasoning_tokens,
                          AVG(ttft_ms) AS avg_ttft_ms,
                          AVG(total_ms) AS avg_total_ms
                   FROM usage_log GROUP BY model ORDER BY model"""
            )
        ]
        by_day = [
            dict(r)
            for r in conn.execute(
                """SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS calls,
                          SUM(prompt_tokens + completion_tokens) AS total_tokens
                   FROM usage_log GROUP BY day ORDER BY day"""
            )
        ]
        recent = [
            dict(r)
            for r in conn.execute(
                """SELECT request_id, model, adapter, stream, prompt_tokens, completion_tokens,
                          ttft_ms, total_ms, status, error_code, created_at
                   FROM usage_log ORDER BY id DESC LIMIT 50"""
            )
        ]
    return {"by_model": by_model, "by_day": by_day, "recent": recent}