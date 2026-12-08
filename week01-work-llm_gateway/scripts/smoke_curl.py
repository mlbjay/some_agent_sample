#!/usr/bin/env python3
"""
LLM Gateway 快速验证脚本

用法:
  python scripts/smoke_curl.py all          # 顺序执行全部用例，逐个打印响应
  python scripts/smoke_curl.py 3            # 只执行第 3 个用例（先打印 shell 语句）
  python scripts/smoke_curl.py -help        # 只显示全部 shell 语句，不执行

可选参数:
  --base URL       网关地址，默认 http://127.0.0.1:8000
  --api-key KEY    网关鉴权 key（GATEWAY_API_KEY 非空时使用），
                   也可通过环境变量 GATEWAY_API_KEY 传入

注意:
  用例 9~12 是提示词链路（创建 -> 列表 -> 渲染 -> prompt_ref 对话），
  单独执行后面的用例前，需要先执行过用例 9。
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional


@dataclass
class Case:
    title: str
    method: str
    path: str
    body: Optional[dict] = None
    stream: bool = False
    expected: int = 200
    note: str = ""


PERSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "city": {"type": "string"},
    },
    "required": ["name", "age", "city"],
    "additionalProperties": False,
}

CASES: list[Case] = [
    Case("健康检查", "GET", "/healthz"),
    Case("模型列表", "GET", "/v1/models"),
    Case(
        "OpenAI Responses 非流式（deepseek-v4-pro）",
        "POST",
        "/v1/responses",
        {"model": "deepseek-v4-pro", "input": "用一句话解释什么是向量数据库", "max_output_tokens": 200},
    ),
    Case(
        "OpenAI Responses 流式（deepseek-v4-pro）",
        "POST",
        "/v1/responses",
        {"model": "deepseek-v4-pro", "input": "数一下 1 到 5", "stream": True},
        stream=True,
    ),
    Case(
        "Anthropic Messages 非流式（deepseek-v4.1-flash）",
        "POST",
        "/v1/messages",
        {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 200,
            "messages": [{"role": "user", "content": "用一句话解释什么是向量数据库"}],
        },
    ),
    Case(
        "Anthropic Messages 流式（deepseek-v4.1-flash）",
        "POST",
        "/v1/messages",
        {
            "model": "deepseek-v4.1-flash",
            "max_tokens": 200,
            "messages": [{"role": "user", "content": "数一下 1 到 5"}],
            "stream": True,
        },
        stream=True,
    ),
    Case(
        "跨协议路由：Messages 入口 -> OpenAI 上游（gpt-4o 别名）",
        "POST",
        "/v1/messages",
        {
            "model": "gpt-4o",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "你好"}],
        },
    ),
    Case(
        "结构化输出：OpenAI Responses json_schema",
        "POST",
        "/v1/responses",
        {
            "model": "deepseek-v4-pro",
            "input": "提取：张三，30 岁，北京",
            "max_output_tokens": 200,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "person",
                    "schema": PERSON_SCHEMA,
                    "strict": True,
                }
            },
        },
    ),
    Case(
        "提示词：创建（同名自动递增版本）",
        "POST",
        "/v1/prompts",
        {
            "name": "smoke_greet",
            "content": "你是一个${role}，请用${tone}的语气回答问题。",
            "variables": ["role", "tone"],
            "description": "快速验证脚本创建",
        },
    ),
    Case("提示词：列出全部", "GET", "/v1/prompts"),
    Case(
        "提示词：渲染最新版本",
        "POST",
        "/v1/prompts/smoke_greet/render",
        {"variables": {"role": "资深 Python 工程师", "tone": "简洁"}},
    ),
    Case(
        "提示词：prompt_ref 直接用于对话",
        "POST",
        "/v1/responses",
        {
            "model": "deepseek-v4-pro",
            "input": "什么是 GIL？",
            "max_output_tokens": 200,
            "prompt_ref": "smoke_greet@latest",
            "prompt_variables": {"role": "资深 Python 工程师", "tone": "简洁"},
        },
    ),
    Case("调用统计 /v1/usage", "GET", "/v1/usage"),
    Case(
        "错误码：未知模型（预期 400）",
        "POST",
        "/v1/responses",
        {"model": "no-such-model", "input": "hi"},
        expected=400,
    ),
]


def build_argv(case: Case, base: str, api_key: str) -> list[str]:
    argv = ["curl", "-s"]
    if case.stream:
        argv.append("-N")
    if case.method != "GET":
        argv += ["-X", case.method]
    if case.body is not None:
        argv += ["-H", "Content-Type: application/json"]
    if api_key:
        argv += ["-H", f"Authorization: Bearer {api_key}"]
    if case.body is not None:
        argv += ["-d", json.dumps(case.body, ensure_ascii=False)]
    argv += ["-w", "\n__HTTP_CODE__%{http_code}", base.rstrip("/") + case.path]
    return argv


def format_command(argv: list[str]) -> str:
    """把 argv 渲染成可直接粘贴执行的多行 shell 语句。"""
    parts = [shlex.quote(a) for a in argv]
    return parts[0] + " " + " \\\n  ".join(parts[1:])


def execute(argv: list[str]) -> tuple[Optional[int], int, str]:
    """执行 curl，返回 (HTTP 状态码, curl 退出码, 去掉状态尾缀的响应体)。"""
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return None, -1, "[超时] curl 执行超过 300 秒"
    except FileNotFoundError:
        return None, -2, "[错误] 找不到 curl 命令"

    out = proc.stdout
    code: Optional[int] = None
    if "__HTTP_CODE__" in out:
        body, _, tail = out.rpartition("__HTTP_CODE__")
        out = body.rstrip("\n")
        try:
            code = int(tail.strip())
        except ValueError:
            code = None
    if proc.stderr.strip():
        out += f"\n[stderr] {proc.stderr.strip()}"
    return code, proc.returncode, out


def print_case_header(index: int, case: Case, base: str, api_key: str) -> None:
    print("=" * 78)
    print(f"[{index}] {case.title}")
    if case.note:
        print(f"    说明: {case.note}")
    print(format_command(build_argv(case, base, api_key)))
    print("-" * 78)


def show_help(base: str, api_key: str) -> None:
    print(__doc__.strip())
    print("\n" + "=" * 78)
    print("全部用例：")
    for index, case in enumerate(CASES, 1):
        print(f"\n[{index}] {case.title}" + (f"（{case.note}）" if case.note else ""))
        print(format_command(build_argv(case, base, api_key)))
    print("\n" + "=" * 78)


def run_one(index: int, case: Case, base: str, api_key: str) -> bool:
    print_case_header(index, case, base, api_key)
    code, curl_rc, body = execute(build_argv(case, base, api_key))
    print(body if body else "(空响应)")
    if code is None:
        print(f"\n[结果] 请求失败，curl 退出码={curl_rc}")
        return False
    ok = code == case.expected
    print(f"\n[结果] HTTP {code}（预期 {case.expected}）{'✓' if ok else '✗'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("target", nargs="?", default="", help="all / 数字 / -help")
    parser.add_argument("--base", default=os.environ.get("GATEWAY_BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--api-key", default=os.environ.get("GATEWAY_API_KEY", ""))
    parser.add_argument("-help", "--help", "-h", action="store_true", dest="help")
    args = parser.parse_args()

    if args.help or not args.target:
        show_help(args.base, args.api_key)
        return 0

    if args.target.lower() == "all":
        results = []
        for index, case in enumerate(CASES, 1):
            ok = run_one(index, case, args.base, args.api_key)
            results.append((index, case.title, ok))
            print()
        passed = sum(1 for _, _, ok in results if ok)
        print("=" * 78)
        print(f"汇总: {passed}/{len(results)} 通过")
        for index, title, ok in results:
            print(f"  [{'OK' if ok else 'FAIL'}] {index:>2}. {title}")
        return 0 if passed == len(results) else 1

    if not args.target.isdigit():
        print(f"无法识别的参数: {args.target}\n", file=sys.stderr)
        print("用法: python scripts/smoke_curl.py all | <编号> | -help", file=sys.stderr)
        return 2

    index = int(args.target)
    if not 1 <= index <= len(CASES):
        print(f"编号超出范围: {index}，有效范围 1~{len(CASES)}", file=sys.stderr)
        return 2

    ok = run_one(index, CASES[index - 1], args.base, args.api_key)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())