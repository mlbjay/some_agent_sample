# LLM Gateway

一个用 Python + FastAPI 实现的 LLM 网关：对外同时兼容 **OpenAI Responses API** 与 **Anthropic Messages API**，对内用统一抽象层屏蔽两家协议的鉴权、请求体与返回格式差异。

设计文档见 [llmgateway网关的设计.md](./llmgateway网关的设计.md)。

## 功能

- **双协议透明代理**：`POST /v1/responses`、`POST /v1/messages`，客户端只需改 `base_url`
- **按 model 字段动态路由**：模型注册表（`models.yaml`）驱动，支持模型别名
- **流式输出**：`stream=true` 时以 SSE 逐块返回，响应结构仍遵循入站协议
- **结构化输出**：`response_format` 约束返回合法 JSON
- **提示词版本管理**：模板存储、`${var}` 变量替换、按版本引用，支持独立渲染与 `prompt_ref` 内联展开
- **可观测性**：Token 分类统计（prompt / completion / cached / reasoning）、总延迟与首 Token 延迟（TTFT）、调用日志与 `/v1/usage` 汇总
- **韧性**：统一错误码、指数退避重试（最多 3 次尝试）、按模型独立限流（429 + `Retry-After`）

## 目录结构

```
app/
├── main.py          # FastAPI 装配、lifespan 建表、鉴权中间件、全局异常处理
├── config.py        # .env 读取 + models.yaml 加载与 ${ENV:default} 插值
├── ir.py            # 统一中间表示（IR）+ 错误码
├── adapters.py      # OpenAI/Anthropic 适配器 + invoke() 管线 + 令牌桶 + 重试
├── prompts.py       # 提示词建表、CRUD、渲染、prompt_ref 解析
├── metrics.py       # usage_log 建表、记账、/v1/usage 汇总查询
└── api.py           # 全部路由与协议序列化
models.yaml          # 模型注册表
tests/               # 关键路径测试
requirements.txt
.env.example
```

## 快速启动

环境要求：Python 3.10+（开发验证使用 3.11）。

```bash
# 1. 创建虚拟环境并安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. 准备配置
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY / ANTHROPIC_API_KEY
# 如使用兼容代理，同时修改 OPENAI_BASE_URL / ANTHROPIC_BASE_URL

# 3. 启动
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

启动后：

- 健康检查：`http://127.0.0.1:8000/healthz`
- 可用模型：`http://127.0.0.1:8000/v1/models`
- 交互式文档：`http://127.0.0.1:8000/docs`

## 配置

### 环境变量（.env）

| 变量 | 说明 | 默认值 |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI（或兼容代理）密钥 | 空 |
| `OPENAI_BASE_URL` | OpenAI 上游地址 | `https://api.openai.com/v1` |
| `ANTHROPIC_API_KEY` | Anthropic（或兼容代理）密钥 | 空 |
| `ANTHROPIC_BASE_URL` | Anthropic 上游地址 | `https://api.anthropic.com` |
| `MODELS_CONFIG` | 模型注册表路径 | `./models.yaml` |
| `DATABASE_PATH` | SQLite 文件路径 | `./gateway.db` |
| `GATEWAY_API_KEY` | 网关自身鉴权密钥；留空则不校验 | 空 |
| `RETRY_MAX_ATTEMPTS` | 最大尝试次数（含首次） | `3` |
| `LOG_LEVEL` | 日志级别 | `INFO` |

### 模型注册表（models.yaml）

```yaml
models:
  gpt-4o:
    adapter: openai                    # 使用哪个适配器：openai / anthropic
    upstream_model: gpt-4o             # 实际发给上游的模型名
    base_url: ${OPENAI_BASE_URL:https://api.openai.com/v1}
    api_key_env: OPENAI_API_KEY        # 密钥从哪个环境变量取
    rate_limit: { qps: 10, burst: 20 } # 每模型独立令牌桶

  smart:                               # 模型别名：对外叫 smart，实际打 gpt-4o
    adapter: openai
    upstream_model: gpt-4o
    base_url: ${OPENAI_BASE_URL:https://api.openai.com/v1}
    api_key_env: OPENAI_API_KEY
    rate_limit: { qps: 10, burst: 20 }
```

- `${VAR:default}` 支持环境变量插值；密钥只从环境变量读取，不写进 yaml。
- 未注册的 `model` 返回 `MODEL_NOT_FOUND`。
- 配置在启动时加载，修改后需重启。

### 网关鉴权

`GATEWAY_API_KEY` 非空时，所有 `/v1/*` 接口要求：

```bash
-H "Authorization: Bearer <GATEWAY_API_KEY>"
```

`/healthz` 不受限制。

## curl 示例

以下示例假设网关运行在 `http://127.0.0.1:8000`。

### 1. OpenAI Responses：非流式

```bash
curl -s http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "input": "用一句话解释什么是向量数据库",
    "max_output_tokens": 200
  }'
```

### 2. OpenAI Responses：流式（SSE）

```bash
curl -N http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "input": "数一下 1 到 5",
    "stream": true
  }'
```

返回 `event: response.output_text.delta` 增量帧，末尾 `event: response.completed` 带 usage。

### 3. Anthropic Messages：非流式

```bash
curl -s http://127.0.0.1:8000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4",
    "max_tokens": 200,
    "system": "你是一个简洁的助手",
    "messages": [{"role": "user", "content": "用一句话解释什么是向量数据库"}]
  }'
```

### 4. Anthropic Messages：流式（SSE）

```bash
curl -N http://127.0.0.1:8000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4",
    "max_tokens": 200,
    "messages": [{"role": "user", "content": "数一下 1 到 5"}],
    "stream": true
  }'
```

返回 `message_start` → `content_block_delta` → `message_delta`（带 usage）→ `message_stop`。

### 5. 跨协议路由

入口协议与上游协议解耦：用 Responses 入口调用 `claude-sonnet-4`，或反过来，都由 `model` 对应的适配器决定。

```bash
curl -s http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-sonnet-4", "input": "你好"}'
```

### 6. 结构化输出（OpenAI 原生）

```bash
curl -s http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "input": "提取：张三，30 岁，北京",
    "text": {
      "format": {
        "type": "json_schema",
        "name": "person",
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "city": {"type": "string"}
          },
          "required": ["name", "age", "city"],
          "additionalProperties": false
        },
        "strict": true
      }
    }
  }'
```

也兼容 `response_format` 写法：

```bash
curl -s http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o", "input": "输出一个 JSON 对象", "response_format": {"type": "json_object"}}'
```

### 7. 结构化输出（Anthropic 模型，降级实现）

```bash
curl -s http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4",
    "input": "提取：张三，30 岁，北京",
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "person",
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "city": {"type": "string"}
          },
          "required": ["name", "age", "city"]
        }
      }
    }
  }'
```

> **重要差异：Anthropic 上游没有原生 `json_schema` 支持。** 网关的处理方式是把 `response_format` 的内容追加到 system 提示中，要求模型只输出合法 JSON，**不保证严格 schema 约束**，也不做网关侧后置校验。需要强约束时请使用 OpenAI 适配器的模型。

### 8. 提示词版本管理

创建提示词（同名再次创建会自动生成新版本）：

```bash
curl -s -X POST http://127.0.0.1:8000/v1/prompts \
  -H "Content-Type: application/json" \
  -d '{
    "name": "greet",
    "content": "你是一个${role}，请用${tone}的语气回答问题。",
    "variables": ["role", "tone"],
    "description": "问候场景系统提示"
  }'
```

列出版本：

```bash
curl -s http://127.0.0.1:8000/v1/prompts
curl -s http://127.0.0.1:8000/v1/prompts/greet
curl -s http://127.0.0.1:8000/v1/prompts/greet/1
```

独立渲染：

```bash
curl -s -X POST "http://127.0.0.1:8000/v1/prompts/greet/render?version=1" \
  -H "Content-Type: application/json" \
  -d '{"variables": {"role": "资深 Python 工程师", "tone": "简洁"}}'
```

删除某版本：

```bash
curl -s -X DELETE http://127.0.0.1:8000/v1/prompts/greet/1
```

### 9. 在 chat 请求中直接引用提示词

`prompt_ref` 支持 `name@版本`、`name@latest` 或省略版本（取最新）。网关会在路由前把渲染结果作为 system 消息插入最前面：

```bash
curl -s http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "input": "什么是 GIL？",
    "prompt_ref": "greet@latest",
    "prompt_variables": {"role": "资深 Python 工程师", "tone": "简洁"}
  }'
```

Anthropic 入口同样支持：

```bash
curl -s http://127.0.0.1:8000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-4",
    "max_tokens": 200,
    "messages": [{"role": "user", "content": "什么是 GIL？"}],
    "prompt_ref": "greet@1",
    "prompt_variables": {"role": "资深 Python 工程师", "tone": "简洁"}
  }'
```

### 10. 可观测性

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/usage
```

`/v1/usage` 返回三部分：

- `by_model`：按模型的调用次数、Token 分类汇总、平均 TTFT / 总延迟
- `by_day`：按日期的调用次数与总 Token
- `recent`：最近 50 条调用明细

## SDK 接入

客户端只需把 `base_url` 指向网关：

- **OpenAI SDK**：`base_url="http://127.0.0.1:8000/v1"`，使用 `client.responses.create(...)`
- **Anthropic SDK**：`base_url="http://127.0.0.1:8000"`，使用 `client.messages.create(...)`

## 错误码

| 错误码 | HTTP | 场景 |
|---|---|---|
| `MODEL_NOT_FOUND` | 400 | `model` 未在 models.yaml 注册 |
| `INVALID_REQUEST` | 400 | 请求体校验失败 |
| `PROMPT_NOT_FOUND` | 404 | `prompt_ref` 或提示词版本不存在 |
| `PROMPT_VAR_MISSING` | 422 | 模板变量缺失 |
| `RATE_LIMITED` | 429 | 本模型令牌桶耗尽（带 `Retry-After`） |
| `UPSTREAM_ERROR` | 502 | 上游错误（含上游 429、鉴权失败），message 含上游原文 |
| `UPSTREAM_TIMEOUT` | 504 | 上游超时且重试耗尽 |
| `INTERNAL_ERROR` | 500 | 网关内部兜底 |

错误体会按入站协议序列化：

- OpenAI 入口：`{"error": {"message", "type", "code", "param"}}`
- Anthropic 入口：`{"type": "error", "error": {"type", "message"}}`

流式请求在已发出首帧后发生错误时，不再重试，而是发送协议对应的 error 事件后收尾。

## 重试与限流

- **重试**：仅对连接错误、超时、429、5xx 生效；4xx 参数/鉴权错误不重试。退避为 `min(0.5 * 2^n, 8s) + 随机抖动`，`RETRY_MAX_ATTEMPTS=3` 表示 1 次初始 + 最多 2 次重试。
- **限流**：每个模型独立令牌桶（`qps` 补充速率、`burst` 容量），不足时立即返回 429 与 `Retry-After`，不排队等待。
- **单进程内存实现**：多副本部署时各进程独立计数；需要全局限流时应替换为共享存储（当前未实现）。

## 已知限制

- **Anthropic 结构化输出为降级实现**（system 约束，非严格 schema）。
- Anthropic 上游要求 `max_tokens` 必填；请求未传时网关默认使用 `1024`。
- 配置修改需重启进程，不支持热加载。
- 仅支持纯文本内容，不含多模态与工具调用（见设计文档范围）。
- 上游未返回 usage 时，使用 `tiktoken` 估算并标记 `estimated`。

## 测试

```bash
source .venv/bin/activate
pytest -q
```

测试使用 `httpx.MockTransport` 模拟上游，不需要真实 API Key。覆盖：

- 两种适配器的请求翻译、响应解析、SSE 解析
- 令牌桶限流、指数退避重试、重试耗尽
- 提示词版本递增、渲染、缺变量、`prompt_ref` 注入
- API 层的协议错误体、流式 SSE 帧、提示词 CRUD、usage 汇总