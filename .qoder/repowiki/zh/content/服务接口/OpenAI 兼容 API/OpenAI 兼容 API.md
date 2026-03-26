# OpenAI 兼容 API

<cite>
**本文引用的文件**
- [vllm/entrypoints/openai/api_server.py](file://vllm/entrypoints/openai/api_server.py)
- [vllm/entrypoints/openai/server_utils.py](file://vllm/entrypoints/openai/server_utils.py)
- [vllm/entrypoints/openai/generate/api_router.py](file://vllm/entrypoints/openai/generate/api_router.py)
- [vllm/entrypoints/openai/models/api_router.py](file://vllm/entrypoints/openai/models/api_router.py)
- [vllm/entrypoints/openai/chat_completion/api_router.py](file://vllm/entrypoints/openai/chat_completion/api_router.py)
- [vllm/entrypoints/openai/completion/api_router.py](file://vllm/entrypoints/openai/completion/api_router.py)
- [vllm/entrypoints/openai/chat_completion/protocol.py](file://vllm/entrypoints/openai/chat_completion/protocol.py)
- [vllm/entrypoints/openai/completion/protocol.py](file://vllm/entrypoints/openai/completion/protocol.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考虑](#性能考虑)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录：API 参考与示例](#附录api-参考与示例)

## 简介
本文件为 vLLM 的 OpenAI 兼容 API 提供系统化、可操作的技术文档。内容覆盖以下方面：
- HTTP 端点与请求/响应模式：POST /v1/chat/completions、POST /v1/completions、GET /v1/models
- 认证机制（Bearer Token）
- 流式响应（Server-Sent Events）实现
- 请求解析与参数校验（Pydantic 校验器）
- 聊天补全与文本补全的差异
- 模型管理（模型列表查询）
- 多语言客户端调用示例与最佳实践
- 性能优化与排障建议

## 项目结构
vLLM 的 OpenAI 兼容 API 基于 FastAPI 构建，通过多个路由器注册端点，并在应用生命周期中初始化服务层对象（如 OpenAIServingChat、OpenAIServingCompletion、OpenAIServingModels）。认证中间件与异常处理统一接入。

```mermaid
graph TB
subgraph "FastAPI 应用"
A["应用构建<br/>build_app()"]
B["状态初始化<br/>init_app_state()"]
C["路由注册<br/>models/chat/completions"]
end
subgraph "服务层"
S1["OpenAIServingModels"]
S2["OpenAIServingChat"]
S3["OpenAIServingCompletion"]
end
A --> C
B --> S1
B --> S2
B --> S3
C --> S2
C --> S3
```

**图表来源**
- [vllm/entrypoints/openai/api_server.py:166-315](file://vllm/entrypoints/openai/api_server.py#L166-L315)
- [vllm/entrypoints/openai/models/api_router.py:20-29](file://vllm/entrypoints/openai/models/api_router.py#L20-L29)
- [vllm/entrypoints/openai/generate/api_router.py:19-37](file://vllm/entrypoints/openai/generate/api_router.py#L19-L37)

**章节来源**
- [vllm/entrypoints/openai/api_server.py:166-315](file://vllm/entrypoints/openai/api_server.py#L166-L315)
- [vllm/entrypoints/openai/server_utils.py:38-115](file://vllm/entrypoints/openai/server_utils.py#L38-L115)

## 核心组件
- 应用构建与中间件
  - CORS、认证中间件（Bearer Token）、请求 ID 中间件、缩放/实时中间件、自定义中间件注入
  - 异常处理器：HTTP 异常、请求校验异常、引擎生成/死亡异常、通用异常
- 服务层
  - OpenAIServingModels：模型列表与元数据
  - OpenAIServingChat：聊天补全（支持工具调用、结构化输出、推理提示等）
  - OpenAIServingCompletion：文本补全（支持结构化输出、logprobs 等）
- 协议与校验
  - ChatCompletionRequest/CompletionRequest：参数模型与 Pydantic 校验
  - 流式响应：ChatCompletionStreamResponse、CompletionStreamResponse

**章节来源**
- [vllm/entrypoints/openai/api_server.py:256-315](file://vllm/entrypoints/openai/api_server.py#L256-L315)
- [vllm/entrypoints/openai/server_utils.py:38-115](file://vllm/entrypoints/openai/server_utils.py#L38-L115)
- [vllm/entrypoints/openai/chat_completion/protocol.py:150-357](file://vllm/entrypoints/openai/chat_completion/protocol.py#L150-L357)
- [vllm/entrypoints/openai/completion/protocol.py:42-181](file://vllm/entrypoints/openai/completion/protocol.py#L42-L181)

## 架构总览
vLLM OpenAI 兼容 API 的关键流程：
- 启动阶段：解析参数、绑定监听地址、创建 Socket、初始化应用与状态
- 生命周期：注册路由、挂载中间件、注册异常处理器
- 请求处理：JSON 校验、路由分发、服务层处理、流式/非流式响应
- 异常处理：统一返回 ErrorResponse，必要时终止后台任务

```mermaid
sequenceDiagram
participant Client as "客户端"
participant App as "FastAPI 应用"
participant MW as "中间件"
participant Router as "路由"
participant Handler as "服务层"
participant Engine as "引擎"
Client->>App : "HTTP 请求"
App->>MW : "认证/请求ID/缩放中间件"
MW-->>App : "通过或拒绝"
App->>Router : "分发到 /v1/chat/completions 或 /v1/completions"
Router->>Handler : "构造请求并调用处理"
Handler->>Engine : "执行推理可能流式"
Engine-->>Handler : "结果/增量"
Handler-->>Router : "JSON 或 SSE 流"
Router-->>Client : "响应"
```

**图表来源**
- [vllm/entrypoints/openai/api_server.py:577-621](file://vllm/entrypoints/openai/api_server.py#L577-L621)
- [vllm/entrypoints/openai/chat_completion/api_router.py:45-68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L45-L68)
- [vllm/entrypoints/openai/completion/api_router.py:45-66](file://vllm/entrypoints/openai/completion/api_router.py#L45-L66)

## 详细组件分析

### 认证与中间件
- Bearer Token 认证
  - 仅对以 /v1 开头的路径生效；OPTIONS 预检与非 HTTP/WebSocket 请求跳过
  - 使用 SHA-256 哈希比较令牌，避免明文泄露
- 请求 ID 中间件
  - 若请求未携带 X-Request-Id，则为响应添加随机 UUID
- 异常处理
  - 统一包装为 ErrorResponse，包含错误类型、HTTP 状态码与可选参数字段

```mermaid
flowchart TD
Start(["请求进入"]) --> CheckType{"是否 HTTP/WebSocket 且方法!=OPTIONS?"}
CheckType --> |否| Next["继续处理"]
CheckType --> |是| CheckPath{"路径是否以 /v1 开头?"}
CheckPath --> |否| Next
CheckPath --> |是| Verify["校验 Authorization: Bearer"]
Verify --> Allowed{"令牌匹配?"}
Allowed --> |是| Next
Allowed --> |否| Deny["返回 401 Unauthorized"]
```

**图表来源**
- [vllm/entrypoints/openai/server_utils.py:38-84](file://vllm/entrypoints/openai/server_utils.py#L38-L84)

**章节来源**
- [vllm/entrypoints/openai/server_utils.py:38-115](file://vllm/entrypoints/openai/server_utils.py#L38-L115)

### GET /v1/models
- 功能：列出当前服务的模型名称与基础路径
- 路由：/v1/models
- 返回：JSON 结构（模型列表）
- 服务：OpenAIServingModels

```mermaid
sequenceDiagram
participant Client as "客户端"
participant Router as "models 路由"
participant Handler as "OpenAIServingModels"
Client->>Router : "GET /v1/models"
Router->>Handler : "show_available_models()"
Handler-->>Router : "模型列表"
Router-->>Client : "200 OK + JSON"
```

**图表来源**
- [vllm/entrypoints/openai/models/api_router.py:20-25](file://vllm/entrypoints/openai/models/api_router.py#L20-L25)

**章节来源**
- [vllm/entrypoints/openai/models/api_router.py:20-29](file://vllm/entrypoints/openai/models/api_router.py#L20-L29)

### POST /v1/chat/completions
- 功能：聊天补全（支持工具调用、结构化输出、推理提示、流式/非流式）
- 路由：/v1/chat/completions
- 请求体：ChatCompletionRequest（含消息、采样参数、工具、结构化输出等）
- 响应：
  - 非流式：ChatCompletionResponse
  - 流式：text/event-stream，事件类型为 chat.completion.chunk
- 服务：OpenAIServingChat

```mermaid
sequenceDiagram
participant Client as "客户端"
participant Router as "chat 路由"
participant Handler as "OpenAIServingChat"
participant Engine as "引擎"
Client->>Router : "POST /v1/chat/completions"
Router->>Handler : "create_chat_completion()"
alt 非流式
Handler->>Engine : "推理一次性"
Engine-->>Handler : "最终结果"
Handler-->>Client : "200 OK + JSON"
else 流式
Handler->>Engine : "推理增量"
loop 增量
Engine-->>Handler : "增量块"
Handler-->>Client : "SSE : chat.completion.chunk"
end
end
```

**图表来源**
- [vllm/entrypoints/openai/chat_completion/api_router.py:45-68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L45-L68)
- [vllm/entrypoints/openai/chat_completion/protocol.py:97-134](file://vllm/entrypoints/openai/chat_completion/protocol.py#L97-L134)

**章节来源**
- [vllm/entrypoints/openai/chat_completion/api_router.py:34-68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L34-L68)
- [vllm/entrypoints/openai/chat_completion/protocol.py:150-357](file://vllm/entrypoints/openai/chat_completion/protocol.py#L150-L357)

### POST /v1/completions
- 功能：文本补全（支持结构化输出、logprobs、prompt_embeds 等）
- 路由：/v1/completions
- 请求体：CompletionRequest（含 prompt、采样参数、logprobs 等）
- 响应：
  - 非流式：CompletionResponse
  - 流式：text/event-stream，事件类型为 text_completion
- 服务：OpenAIServingCompletion

```mermaid
sequenceDiagram
participant Client as "客户端"
participant Router as "completions 路由"
participant Handler as "OpenAIServingCompletion"
participant Engine as "引擎"
Client->>Router : "POST /v1/completions"
Router->>Handler : "create_completion()"
alt 非流式
Handler->>Engine : "推理一次性"
Engine-->>Handler : "最终结果"
Handler-->>Client : "200 OK + JSON"
else 流式
Handler->>Engine : "推理增量"
loop 增量
Engine-->>Handler : "增量块"
Handler-->>Client : "SSE : text_completion"
end
end
```

**图表来源**
- [vllm/entrypoints/openai/completion/api_router.py:45-66](file://vllm/entrypoints/openai/completion/api_router.py#L45-L66)
- [vllm/entrypoints/openai/completion/protocol.py:473-515](file://vllm/entrypoints/openai/completion/protocol.py#L473-L515)

**章节来源**
- [vllm/entrypoints/openai/completion/api_router.py:34-66](file://vllm/entrypoints/openai/completion/api_router.py#L34-L66)
- [vllm/entrypoints/openai/completion/protocol.py:42-181](file://vllm/entrypoints/openai/completion/protocol.py#L42-L181)

### 请求解析与参数校验
- ChatCompletionRequest/CompletionRequest 使用 Pydantic 校验器进行参数合法性检查：
  - response_format 类型与必填字段校验
  - logprobs/top_logprobs/prompt_logprobs 的互斥与组合约束
  - stream_options 仅在 stream=true 时允许
  - 工具调用与 tool_choice 的一致性校验
  - 缓存盐值、KV 传输参数等扩展字段
- 采样参数默认值与转换：
  - 默认 temperature/top_p/top_k/min_p/repetition_penalty
  - 将请求参数映射为内部 SamplingParams/BeamSearchParams

```mermaid
flowchart TD
Req["收到请求体"] --> Validate["Pydantic 校验器"]
Validate --> Valid{"校验通过?"}
Valid --> |否| Err["返回 400 Bad Request + 错误详情"]
Valid --> |是| Build["构建 TokenizeParams/SamplingParams"]
Build --> Dispatch["路由分发到服务层"]
```

**图表来源**
- [vllm/entrypoints/openai/chat_completion/protocol.py:524-787](file://vllm/entrypoints/openai/chat_completion/protocol.py#L524-L787)
- [vllm/entrypoints/openai/completion/protocol.py:327-446](file://vllm/entrypoints/openai/completion/protocol.py#L327-L446)

**章节来源**
- [vllm/entrypoints/openai/chat_completion/protocol.py:150-357](file://vllm/entrypoints/openai/chat_completion/protocol.py#L150-L357)
- [vllm/entrypoints/openai/completion/protocol.py:42-181](file://vllm/entrypoints/openai/completion/protocol.py#L42-L181)

### 聊天补全 vs 文本补全
- 输入形式
  - 聊天补全：messages 列表（角色+内容），支持工具调用、结构化输出、推理提示
  - 文本补全：直接 prompt（字符串/整数序列/多模态嵌入）
- 输出形式
  - 二者均支持流式与非流式；流式事件类型不同
- 扩展能力
  - 聊天补全支持更丰富的模板渲染、RAG 文档、媒体输入等
  - 文本补全支持 prompt_embeds、echo 等

**章节来源**
- [vllm/entrypoints/openai/chat_completion/protocol.py:150-357](file://vllm/entrypoints/openai/chat_completion/protocol.py#L150-L357)
- [vllm/entrypoints/openai/completion/protocol.py:42-181](file://vllm/entrypoints/openai/completion/protocol.py#L42-L181)

### 流式响应实现（SSE）
- 服务端事件编码器（SSEDecoder）负责：
  - 解析 data 行、识别 [DONE] 结束标记
  - 提取增量内容（delta.content 或 choices[].text）
  - 聚合完整内容并记录日志（可选）
- 客户端需按 SSE 规范消费 text/event-stream，逐条解析事件数据

```mermaid
flowchart TD
Start(["开始接收 SSE 数据"]) --> Append["追加到缓冲区"]
Append --> Split["按换行符拆分行"]
Split --> Loop{"是否存在完整行?"}
Loop --> |是| Parse["提取 data 行并解析 JSON"]
Parse --> Done{"是否 [DONE]?"}
Done --> |是| Log["记录完整内容并结束"]
Done --> |否| Buffer["提取内容并加入聚合缓冲"]
Buffer --> Split
Loop --> |否| Wait["等待更多数据"]
```

**图表来源**
- [vllm/entrypoints/openai/server_utils.py:193-244](file://vllm/entrypoints/openai/server_utils.py#L193-L244)

**章节来源**
- [vllm/entrypoints/openai/server_utils.py:163-244](file://vllm/entrypoints/openai/server_utils.py#L163-L244)

## 依赖分析
- 应用构建与状态初始化
  - 注册模型路由、生成路由、渲染路由、语音/实时路由、池化路由
  - 初始化 OpenAIServingModels、OpenAIServingChat、OpenAIServingCompletion、OpenAIServingTokenization
- 中间件与异常处理
  - 认证、请求 ID、CORS、缩放/实时指标中间件
  - HTTP/校验/引擎异常统一处理

```mermaid
graph LR
API["api_server.py"] --> Reg["register_* routers"]
API --> Mid["中间件/异常处理"]
Reg --> Models["models 路由"]
Reg --> Gen["generate 路由"]
Gen --> Chat["chat 路由"]
Gen --> Comp["completion 路由"]
API --> Init["init_app_state()"]
Init --> SModels["OpenAIServingModels"]
Init --> SChat["OpenAIServingChat"]
Init --> SComp["OpenAIServingCompletion"]
```

**图表来源**
- [vllm/entrypoints/openai/api_server.py:166-315](file://vllm/entrypoints/openai/api_server.py#L166-L315)
- [vllm/entrypoints/openai/generate/api_router.py:19-37](file://vllm/entrypoints/openai/generate/api_router.py#L19-L37)

**章节来源**
- [vllm/entrypoints/openai/api_server.py:166-315](file://vllm/entrypoints/openai/api_server.py#L166-L315)
- [vllm/entrypoints/openai/generate/api_router.py:19-37](file://vllm/entrypoints/openai/generate/api_router.py#L19-L37)

## 性能考虑
- 流式优先：在长文本生成场景下使用流式响应，降低首字节延迟
- 参数选择：合理设置 temperature/top_p/top_k/min_p、logprobs、prompt_logprobs，避免不必要的计算开销
- 日志与统计：生产环境谨慎开启调试日志；必要时启用访问日志过滤
- 连接与并发：根据部署规模调整 keep-alive、连接数与队列长度
- 模型与硬件：优先使用适配的量化/内核以提升吞吐

## 故障排查指南
- 401 未授权
  - 检查 Authorization: Bearer 是否正确配置
- 400 参数错误
  - 关注 ValidationError 的 parameter 字段，修正请求体字段
- 500 引擎错误
  - 查看服务端日志中的堆栈（若开启）；确认模型加载与资源可用性
- 流式响应异常
  - 确认客户端正确解析 SSE；检查网络中断与超时设置

**章节来源**
- [vllm/entrypoints/openai/server_utils.py:318-438](file://vllm/entrypoints/openai/server_utils.py#L318-L438)

## 结论
vLLM 的 OpenAI 兼容 API 在保持与 OpenAI 接口高度一致的同时，提供了强大的扩展能力（工具调用、结构化输出、推理提示、流式响应等）。通过清晰的路由组织、严格的参数校验与完善的异常处理，能够满足从开发测试到生产部署的多样化需求。

## 附录：API 参考与示例

### 端点一览
- GET /v1/models
  - 认证：可选（取决于部署策略）
  - 响应：模型列表
- POST /v1/chat/completions
  - 认证：Bearer
  - 请求体：ChatCompletionRequest
  - 响应：JSON 或 text/event-stream（chat.completion.chunk）
- POST /v1/completions
  - 认证：Bearer
  - 请求体：CompletionRequest
  - 响应：JSON 或 text/event-stream（text_completion）

### 认证方法
- 请求头：Authorization: Bearer <你的令牌>
- 令牌来源：CLI 参数或环境变量（后者可通过中间件注入）

**章节来源**
- [vllm/entrypoints/openai/server_utils.py:38-84](file://vllm/entrypoints/openai/server_utils.py#L38-L84)

### 请求体与响应体要点
- ChatCompletionRequest
  - 关键字段：messages、model、temperature、top_p、max_tokens/max_completion_tokens、stream、tools/tool_choice、response_format、structured_outputs、stream_options 等
  - 采样参数默认值与转换逻辑见协议文件
- CompletionRequest
  - 关键字段：prompt、model、temperature、top_p、max_tokens、stream、logprobs、response_format、structured_outputs、stream_options 等
- 响应
  - 非流式：ChatCompletionResponse/CompletionResponse
  - 流式：ChatCompletionStreamResponse/CompletionStreamResponse

**章节来源**
- [vllm/entrypoints/openai/chat_completion/protocol.py:150-357](file://vllm/entrypoints/openai/chat_completion/protocol.py#L150-L357)
- [vllm/entrypoints/openai/completion/protocol.py:42-181](file://vllm/entrypoints/openai/completion/protocol.py#L42-L181)

### 多语言客户端调用示例（思路）
- Python（requests）
  - 设置 Authorization: Bearer
  - POST /v1/chat/completions 或 /v1/completions
  - 非流式：读取 JSON；流式：逐行解析 SSE
- JavaScript（fetch）
  - fetch(url, { headers: { Authorization: "Bearer ..." }, body: JSON.stringify(...) })
  - 流式：ReadableStream + TextDecoder 解析
- curl
  - curl -H "Authorization: Bearer ..." -H "Content-Type: application/json" -d '{}' http://host:port/v1/chat/completions

### 最佳实践
- 使用流式响应提升交互体验
- 合理设置采样参数与停止条件
- 对工具调用与结构化输出进行严格校验
- 生产环境关闭调试日志，启用访问日志过滤
- 使用请求 ID 进行端到端追踪