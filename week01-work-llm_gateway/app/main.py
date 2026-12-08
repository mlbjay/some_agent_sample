import json
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import metrics
from .adapters import init_adapters
from .api import router
from .config import load_models, settings
from .ir import ErrorCode, GatewayError

logger = logging.getLogger("gateway")


class JsonFormatter(logging.Formatter):
    """极简 JSON 日志：逐请求一条，便于后续采集。"""

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            },
            ensure_ascii=False,
        )


def _setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level.upper())


@asynccontextmanager
async def lifespan(app: FastAPI):
    _setup_logging()
    metrics.init_db()  # 建 usage_log / prompts 表
    app.state.models = load_models(settings.models_config)  # 启动时加载，不支持热加载
    client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
    init_adapters(client)
    logger.info("gateway started, models=%s", list(app.state.models))
    yield
    await client.aclose()


app = FastAPI(title="LLM Gateway", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def gateway_auth(request: Request, call_next):
    """GATEWAY_API_KEY 非空时，/v1/* 业务接口要求 Authorization: Bearer <key>。"""
    if settings.gateway_api_key and request.url.path.startswith("/v1"):
        if request.headers.get("authorization", "") != f"Bearer {settings.gateway_api_key}":
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "网关鉴权失败",
                        "type": "authentication_error",
                        "code": None,
                        "param": None,
                    }
                },
            )
    return await call_next(request)


def _error_payload(request: Request, code: ErrorCode, message: str) -> dict:
    """按入站协议序列化错误体：/v1/messages 用 Anthropic 形状，其余用 OpenAI 形状。"""
    if request.url.path.startswith("/v1/messages"):
        etype = {
            ErrorCode.RATE_LIMITED: "rate_limit_error",
            ErrorCode.MODEL_NOT_FOUND: "not_found_error",
            ErrorCode.PROMPT_NOT_FOUND: "not_found_error",
            ErrorCode.INVALID_REQUEST: "invalid_request_error",
            ErrorCode.PROMPT_VAR_MISSING: "invalid_request_error",
        }.get(code, "api_error")
        return {"type": "error", "error": {"type": etype, "message": message}}
    return {
        "error": {
            "message": message,
            "type": "invalid_request_error" if code in (ErrorCode.INVALID_REQUEST, ErrorCode.MODEL_NOT_FOUND,
                                                        ErrorCode.PROMPT_NOT_FOUND, ErrorCode.PROMPT_VAR_MISSING)
            else "server_error",
            "code": code.value,
            "param": None,
        }
    }


@app.exception_handler(GatewayError)
async def gateway_error_handler(request: Request, exc: GatewayError):
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
    return JSONResponse(
        status_code=exc.http_status,
        content=_error_payload(request, exc.code, exc.message),
        headers=headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=400,
        content=_error_payload(request, ErrorCode.INVALID_REQUEST, f"请求体校验失败: {exc.errors()}"),
    )


@app.exception_handler(Exception)
async def internal_error_handler(request: Request, exc: Exception):
    logger.exception("unhandled error: %s", exc)
    return JSONResponse(
        status_code=500,
        content=_error_payload(request, ErrorCode.INTERNAL_ERROR, "网关内部错误"),
    )


app.include_router(router)