# LLM Gateway 网关设计

## 一、目标

用 Python + FastAPI 实现一个 LLM 网关，对外同时兼容两种协议，对内统一抽象、统一记账、统一容错。

- 协议：OpenAI Responses API、Anthropic Messages API
- 能力：流式输出、结构化输出、提示词版本管理
- 可观测：Token 分类统计、总延迟与首 Token 延迟
- 韧性：统一错误码、指数退避重试（最多 3 次）、按模型独立限流
- 配套：README（启动指南 + curl 示例）

## 二、设计原则

**KISS / YAGNI 优先。** 每个模块必须能回答"去掉它今天就跑不起来"，否则砍掉。不预埋多模态、工具调用、热加载、Repository 抽象等当前用不到的东西。

## 三、总体架构

```
OpenAI SDK  ─► POST /v1/responses ─┐
Anthropic SDK ─► POST /v1/messages ─┤─► 协议解析 ─► UnifiedRequest
curl        ─► /v1/prompts CRUD   ─┘
                                        │
                                        ▼
                              ┌───────────────────────┐
                              │  模型注册表（查表路由）  │
                              │  PromptResolver       │
                              │  RateLimiter(按模型)   │
                              │  RetryPolicy(指数退避) │
                              │  Adapter(openai|anthropic)
                              │  Metrics(记账+日志)     │
                              └───────────────────────┘
                                        │
                          ┌─────────────┴─────────────┐
                   OpenAI Responses            Anthropic Messages
                   （真实上游，base_url 可配）
```

横切的限流、重试、记账统一放在适配器外层（`invoke()` 管线函数），两个协议共享同一份实现，避免在两个适配器里各写一遍。

## 四、对外接口

采用**双入口透明代理**：客户端把 base_url 指向网关即可使用，无需改代码。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/responses` | OpenAI Responses 协议，支持 `stream=true` |
| POST | `/v1/messages` | Anthropic Messages 协议，支持 `stream=true` |
| GET | `/v1/models` | 返回注册表中可用模型 |
| GET | `/healthz` | 健康检查 |
| POST | `/v1/prompts` | 创建提示词（每次生成新版本） |
| GET | `/v1/prompts` | 列出所有提示词及最新版本 |
| GET | `/v1/prompts/{name}` | 某提示词全部版本 |
| GET | `/v1/prompts/{name}/{version}` | 某版本详情 |
| POST | `/v1/prompts/{name}/render` | 传变量返回渲染结果 |
| DELETE | `/v1/prompts/{name}/{version}` | 删除某版本 |
| GET | `/v1/usage` | 调用统计汇总（按模型 / 时间，只读） |

网关自身鉴权可选：`GATEWAY_API_KEY` 为空则不校验；非空时要求客户端携带 `Authorization`，仅保护 `/v1/*` 业务接口，`/healthz` 放行。

## 五、模型注册表（models.yaml）

路由完全由配置驱动，新增模型或更换厂商只改配置、重启即可。

```yaml
models:
  gpt-4o:
    adapter: openai
    upstream_model: gpt-4o
    base_url: ${OPENAI_BASE_URL:https://api.openai.com/v1}
    api_key_env: OPENAI_API_KEY
    rate_limit: { qps: 10, burst: 20 }
  claude-sonnet-4:
    adapter: anthropic
    upstream_model: claude-sonnet-4-20250514
    base_url: ${ANTHROPIC_BASE_URL:https://api.anthropic.com}
    api_key_env: ANTHROPIC_API_KEY
    rate_limit: { qps: 5, burst: 10 }
```

- `${VAR:default}` 由 config 层做环境变量插值；密钥只放环境变量，不写进 yaml。
- 支持模型别名（如 `smart` 映射到某个已注册模型配置）。
- 未注册的 model 直接返回 `MODEL_NOT_FOUND`。
- 配置在启动时加载，不支持热加载。

## 六、统一中间表示（ir.py）

适配器各自把上游协议翻译成 IR，也把 IR 翻译回本协议；IR 只覆盖当前需要的字段。

```python
class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class UnifiedRequest(BaseModel):
    model: str                            # 对外模型名
    messages: list[Message]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    response_format: dict | None = None   # 原样透传上游
    prompt_ref: str | None = None         # 网关扩展: name@v2 / name@latest
    prompt_variables: dict[str, str] | None = None

class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    estimated: bool = False               # 上游未返回 usage 时为 True

class UnifiedResponse(BaseModel):
    id: str
    model: str                            # 对外模型名（非 upstream 名）
    text: str                             # 仅取纯文本输出
    stop_reason: str | None
    usage: UsageInfo
```

流式事件只有两类：`text_delta`（增量文本）和 `done`（带 usage 收尾）；错误以异常形式抛出，由路由层统一转 SSE error 帧。

## 七、适配器与调用管线（adapters.py）

```python
class BaseAdapter(ABC):
    async def chat(self, req: UnifiedRequest, cfg: ModelConfig) -> UnifiedResponse: ...
    async def stream(self, req: UnifiedRequest, cfg: ModelConfig) -> AsyncIterator[str]: ...
```

- `OpenAIAdapter`：IR ↔ Responses API（`input` 规整为 messages；`response_format` 映射到 `text.format`；SSE 解析 `response.output_text.delta` 等事件）。
- `AnthropicAdapter`：IR ↔ Messages API（顶层 `system` 收进 IR 的 system message；SSE 解析 `content_block_delta` / `message_delta`）。
- 出向响应必须翻译回**入站协议**的结构，严禁串协议。

`invoke()` 管线函数负责横切能力，顺序为：

1. 按模型查注册表、取令牌桶（超限 → 429 `RATE_LIMITED`，带 `Retry-After`）
2. 调适配器，失败按策略重试（指数退避）
3. 记录 usage / 延迟 / 状态到 `usage_log`
4. 异常统一转成网关错误码

**重试策略**：仅重试连接错误、超时、429、5xx；4xx 参数与鉴权错误不重试。退避 `min(base * 2^n, max) + jitter`，`base=0.5s`、`max=8s`，最多 3 次尝试（1 次初始 + 2 次重试）。

**流式铁律**：首帧前失败可重试；一旦向客户端发出任何 SSE 数据，绝不重试，改发 error 帧收尾。

## 八、错误码

| 错误码 | HTTP | 场景 |
|---|---|---|
| `MODEL_NOT_FOUND` | 400 | model 未注册 |
| `INVALID_REQUEST` | 400 | 请求体校验失败 |
| `PROMPT_NOT_FOUND` | 404 | prompt_ref 不存在 |
| `PROMPT_VAR_MISSING` | 422 | 模板变量缺失 |
| `RATE_LIMITED` | 429 | 本地令牌桶耗尽 |
| `UPSTREAM_ERROR` | 502 | 上游错误（含 429、鉴权失败），message 带上游原文 |
| `UPSTREAM_TIMEOUT` | 504 | 上游超时且重试耗尽 |
| `INTERNAL_ERROR` | 500 | 兜底 |

错误体按入站协议序列化：

- OpenAI 入口：`{"error": {"message", "type", "code", "param"}}`
- Anthropic 入口：`{"type": "error", "error": {"type", "message"}}`

## 九、可观测性（metrics.py）

- **Token 分类**：prompt / completion / cached / reasoning。来源——
  - OpenAI：`usage.input_tokens`、`output_tokens`、`input_tokens_details.cached_tokens`、`output_tokens_details.reasoning_tokens`
  - Anthropic：`usage.input_tokens`、`output_tokens`、`cache_read_input_tokens`（reasoning 恒 0）
  - 上游未返回时，用 `tiktoken` / `anthropic` 库估算并标 `estimated=true`
- **延迟**：`ttft_ms`（首 Token 延迟，非流式为 null）、`total_ms`
- **日志**：标准库 `logging` + JSON formatter，逐请求一条
- **接口**：`GET /v1/usage` 返回按模型、按日期的汇总与最近若干条明细

```sql
CREATE TABLE usage_log (
  id INTEGER PRIMARY KEY,
  request_id TEXT, model TEXT, upstream_model TEXT, adapter TEXT,
  stream INTEGER, prompt_tokens INT, completion_tokens INT,
  cached_tokens INT, reasoning_tokens INT, estimated INTEGER,
  ttft_ms INT, total_ms INT, status TEXT, retry_count INT,
  error_code TEXT, created_at TEXT
);
```

## 十、提示词版本管理（prompts.py）

```sql
CREATE TABLE prompts (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  version INTEGER NOT NULL,
  content TEXT NOT NULL,      -- 模板，使用 ${var} 占位
  variables TEXT,             -- JSON 数组，声明必填变量
  description TEXT,
  created_at TEXT NOT NULL,
  UNIQUE(name, version)
);
```

- 同一 `name` 每次 POST 自动递增版本号。
- 渲染用 `string.Template.substitute`，缺变量抛 `KeyError` → `PROMPT_VAR_MISSING`。
- 两种使用方式都支持：
  1. 独立调用 `POST /v1/prompts/{name}/render` 拿到渲染文本，自行拼接请求。
  2. 在 chat 请求中带 `prompt_ref: "greeting@v2"`（或 `@latest` / 省略版本取最新）与 `prompt_variables`，网关在路由前解析，将渲染结果作为 system message 插入 messages 首位。

## 十一、结构化输出

- IR 的 `response_format` 原样透传上游，网关不做后置校验。
- **OpenAI**：映射到 Responses API 的 `text.format`（`json_object` / `json_schema`），原生支持。
- **Anthropic**：无原生 json_schema，降级为在 system 中追加"必须输出合法 JSON，遵守给定结构"的约束。
- 两侧保真度不同，README 中明确标注该差异。

## 十二、限流

每模型一个令牌桶（`qps` 速率 + `burst` 容量），`asyncio.Lock` 保护，`dict[model, Bucket]` 懒创建。请求到来时若令牌不足立即返回 429 + `Retry-After`，不排队等待。单进程内存实现；多副本部署需替换为共享存储（当前不做）。

## 十三、目录结构

```
app/
├── main.py          # FastAPI 装配、lifespan 建表、全局异常处理
├── config.py        # pydantic-settings + models.yaml 加载与 ${ENV:default} 插值
├── ir.py            # IR 数据模型 + 错误码枚举
├── adapters.py      # BaseAdapter / OpenAIAdapter / AnthropicAdapter / invoke() 管线 / 令牌桶 / 重试
├── prompts.py       # prompts 建表 + CRUD + 渲染 + prompt_ref 解析
├── metrics.py       # usage_log 建表 + 写日志 + 汇总查询
└── api.py           # 全部路由
models.yaml
requirements.txt
.env.example
README.md
llmgateway网关的设计.md
```

## 十四、配置项（.env）

```
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
ANTHROPIC_API_KEY=
ANTHROPIC_BASE_URL=https://api.anthropic.com
MODELS_CONFIG=./models.yaml
DATABASE_PATH=./gateway.db
GATEWAY_API_KEY=
RETRY_MAX_ATTEMPTS=3
LOG_LEVEL=INFO
```

## 十五、实施顺序

按可独立验证的小步推进，每步跑通再进下一步。

1. **骨架**：`config.py`、`models.yaml`、`ir.py`（IR + 错误码）、`/healthz`、`/v1/models`
2. **OpenAI 非流式**：`OpenAIAdapter.chat` + `/v1/responses`，打通真实上游
3. **Anthropic 非流式**：`AnthropicAdapter.chat` + `/v1/messages`
4. **流式输出**：两个入口的 SSE 入站解析与出站序列化
5. **可观测性**：`usage_log` 落库、TTFT 计时、`/v1/usage`
6. **韧性**：指数退避重试、按模型限流、错误码映射完善
7. **结构化输出**：OpenAI 原生映射、Anthropic system 约束降级
8. **提示词版本管理**：建表、CRUD、render、`prompt_ref` 集成
9. **文档与测试**：README（启动指南 + curl 示例）、关键路径测试