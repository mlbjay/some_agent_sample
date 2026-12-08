from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class UnifiedRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False
    # 原样透传给上游（OpenAI 映射到 text.format，Anthropic 降级为 system 约束）
    response_format: Optional[dict] = None
    # 网关扩展：提示词版本引用，如 "greeting@v2" / "greeting@latest"
    prompt_ref: Optional[str] = None
    prompt_variables: Optional[dict[str, str]] = None


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    estimated: bool = False  # 上游未返回 usage 时为 True


class UnifiedResponse(BaseModel):
    id: str
    model: str  # 对外模型名（非 upstream 名）
    text: str
    stop_reason: Optional[str] = None
    usage: UsageInfo


class StreamEvent(BaseModel):
    """流式事件只有两类：text_delta（增量文本）与 done（带 usage 收尾）。"""

    type: Literal["text_delta", "done"]
    text: str = ""
    stop_reason: Optional[str] = None
    usage: Optional[UsageInfo] = None


class ErrorCode(str, Enum):
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    INVALID_REQUEST = "INVALID_REQUEST"
    PROMPT_NOT_FOUND = "PROMPT_NOT_FOUND"
    PROMPT_VAR_MISSING = "PROMPT_VAR_MISSING"
    RATE_LIMITED = "RATE_LIMITED"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"
    UPSTREAM_TIMEOUT = "UPSTREAM_TIMEOUT"
    INTERNAL_ERROR = "INTERNAL_ERROR"


# 网关错误码 → HTTP 状态码
HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.MODEL_NOT_FOUND: 400,
    ErrorCode.INVALID_REQUEST: 400,
    ErrorCode.PROMPT_NOT_FOUND: 404,
    ErrorCode.PROMPT_VAR_MISSING: 422,
    ErrorCode.RATE_LIMITED: 429,
    ErrorCode.UPSTREAM_ERROR: 502,
    ErrorCode.UPSTREAM_TIMEOUT: 504,
    ErrorCode.INTERNAL_ERROR: 500,
}


class GatewayError(Exception):
    """统一异常。路由层捕获后按入站协议序列化成错误体。"""

    def __init__(self, code: ErrorCode, message: str, retry_after: Optional[int] = None):
        self.code = code
        self.message = message
        self.retry_after = retry_after
        super().__init__(message)

    @property
    def http_status(self) -> int:
        return HTTP_STATUS[self.code]