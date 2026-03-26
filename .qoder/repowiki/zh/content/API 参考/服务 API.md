# 服务 API

<cite>
**本文引用的文件**
- [vllm/entrypoints/openai/api_server.py](file://vllm/entrypoints/openai/api_server.py)
- [vllm/entrypoints/grpc_server.py](file://vllm/entrypoints/grpc_server.py)
- [vllm/entrypoints/anthropic/api_router.py](file://vllm/entrypoints/anthropic/api_router.py)
- [vllm/entrypoints/openai/chat_completion/api_router.py](file://vllm/entrypoints/openai/chat_completion/api_router.py)
- [vllm/entrypoints/openai/completion/api_router.py](file://vllm/entrypoints/openai/completion/api_router.py)
- [vllm/entrypoints/openai/generate/api_router.py](file://vllm/entrypoints/openai/generate/api_router.py)
- [vllm/entrypoints/openai/models/api_router.py](file://vllm/entrypoints/openai/models/api_router.py)
- [vllm/entrypoints/api_server.py](file://vllm/entrypoints/api_server.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件为 vLLM 服务 API 的权威文档，覆盖以下内容：
- OpenAI 兼容 API：/v1/chat/completions、/v1/completions、/v1/models、/v1/embeddings（如模型支持）等端点的 HTTP 方法、URL 模式、请求/响应模式与认证方法。
- Anthropic Messages API：/v1/messages 与 /v1/messages/count_tokens 的端点规范与使用方法。
- gRPC 服务接口：协议规范、消息格式、事件类型与实时交互模式。
- 请求/响应示例：涵盖流式与非流式、工具调用、推理输出等典型场景。
- 错误处理策略、安全考虑、速率限制与版本信息。
- 性能优化技巧与调试工具。
- 客户端实现指南与最佳实践。

## 项目结构
vLLM 的服务层以 FastAPI 应用为核心，通过路由注册器挂载不同任务类型的 API；gRPC 服务独立于 HTTP 服务器运行。OpenAI 兼容 API 与 Anthropic Messages API 均在统一的 OpenAI 兼容服务器中提供。

```mermaid
graph TB
subgraph "HTTP 服务器"
A["OpenAI 兼容服务器<br/>入口: vllm/entrypoints/openai/api_server.py"]
R1["/v1/chat/completions<br/>路由: chat_completion/api_router.py"]
R2["/v1/completions<br/>路由: completion/api_router.py"]
R3["/v1/models<br/>路由: models/api_router.py"]
R4["/v1/messages<br/>路由: anthropic/api_router.py"]
R5["/v1/messages/count_tokens<br/>路由: anthropic/api_router.py"]
end
subgraph "gRPC 服务器"
G["gRPC 服务入口<br/>vllm/entrypoints/grpc_server.py"]
end
A --> R1
A --> R2
A --> R3
A --> R4
A --> R5
G --> |"生成/推理请求"| A
```

图表来源
- [vllm/entrypoints/openai/api_server.py:166-315](file://vllm/entrypoints/openai/api_server.py#L166-L315)
- [vllm/entrypoints/openai/chat_completion/api_router.py:34-68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L34-L68)
- [vllm/entrypoints/openai/completion/api_router.py:34-66](file://vllm/entrypoints/openai/completion/api_router.py#L34-L66)
- [vllm/entrypoints/openai/models/api_router.py:20-25](file://vllm/entrypoints/openai/models/api_router.py#L20-L25)
- [vllm/entrypoints/anthropic/api_router.py:48-132](file://vllm/entrypoints/anthropic/api_router.py#L48-L132)
- [vllm/entrypoints/grpc_server.py:51-137](file://vllm/entrypoints/grpc_server.py#L51-L137)

章节来源
- [vllm/entrypoints/openai/api_server.py:166-315](file://vllm/entrypoints/openai/api_server.py#L166-L315)
- [vllm/entrypoints/openai/chat_completion/api_router.py:34-68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L34-L68)
- [vllm/entrypoints/openai/completion/api_router.py:34-66](file://vllm/entrypoints/openai/completion/api_router.py#L34-L66)
- [vllm/entrypoints/openai/models/api_router.py:20-25](file://vllm/entrypoints/openai/models/api_router.py#L20-L25)
- [vllm/entrypoints/anthropic/api_router.py:48-132](file://vllm/entrypoints/anthropic/api_router.py#L48-L132)
- [vllm/entrypoints/grpc_server.py:51-137](file://vllm/entrypoints/grpc_server.py#L51-L137)

## 核心组件
- OpenAI 兼容服务器：负责构建 FastAPI 应用、注册路由、初始化状态、异常处理与中间件（CORS、鉴权、请求 ID、弹性伸缩、WS 指标等）。
- OpenAI 路由注册器：按任务类型动态注册 /v1/chat/completions、/v1/completions、/v1/models、Anthropic Messages 等路由。
- gRPC 服务：基于异步 gRPC 服务器，提供与 HTTP 服务器一致的推理能力，适合高吞吐、低延迟或非 HTTP 客户端集成。
- Anthropic Messages 适配：将 OpenAI 风格的推理结果映射为 Anthropic 协议的消息与计数接口。

章节来源
- [vllm/entrypoints/openai/api_server.py:166-315](file://vllm/entrypoints/openai/api_server.py#L166-L315)
- [vllm/entrypoints/openai/generate/api_router.py:19-42](file://vllm/entrypoints/openai/generate/api_router.py#L19-L42)
- [vllm/entrypoints/grpc_server.py:51-137](file://vllm/entrypoints/grpc_server.py#L51-L137)
- [vllm/entrypoints/anthropic/api_router.py:48-132](file://vllm/entrypoints/anthropic/api_router.py#L48-L132)

## 架构总览
vLLM 服务采用“HTTP 服务器 + 异步引擎”的架构，HTTP 路由将请求交由对应处理器（OpenAIServingChat/Completion/Responses/Models 等），gRPC 服务器直接对接异步引擎，二者共享同一套推理内核。

```mermaid
sequenceDiagram
participant C as "客户端"
participant S as "OpenAI 兼容服务器"
participant H as "处理器(聊天/补全/响应/模型)"
participant E as "异步引擎"
C->>S : "POST /v1/chat/completions"
S->>H : "解析请求并校验"
H->>E : "提交生成任务"
alt 流式
E-->>H : "增量输出(token/delta)"
H-->>S : "SSE 数据块"
S-->>C : "text/event-stream"
else 非流式
E-->>H : "完整响应"
H-->>S : "JSON 响应体"
S-->>C : "JSON"
end
```

图表来源
- [vllm/entrypoints/openai/chat_completion/api_router.py:47-68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L47-L68)
- [vllm/entrypoints/openai/api_server.py:318-422](file://vllm/entrypoints/openai/api_server.py#L318-L422)

## 详细组件分析

### OpenAI 兼容 API 端点规范

- /v1/chat/completions
  - 方法与路径：POST /v1/chat/completions
  - 认证：可选（若配置了 API Key 中间件）
  - 请求体字段要点：messages、model、stream、temperature、top_p、max_tokens、tools/tool_choice、response_format 等（具体以协议定义为准）
  - 响应：非流式返回完整 JSON；流式返回 text/event-stream，逐条推送数据块
  - 示例场景：基础对话、工具调用、结构化输出、推理链路输出
  - 参考路径：[vllm/entrypoints/openai/chat_completion/api_router.py:34-68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L34-L68)

- /v1/completions
  - 方法与路径：POST /v1/completions
  - 认证：同上
  - 请求体字段要点：prompt、model、stream、temperature、top_p、max_tokens 等
  - 响应：非流式或流式文本
  - 参考路径：[vllm/entrypoints/openai/completion/api_router.py:34-66](file://vllm/entrypoints/openai/completion/api_router.py#L34-L66)

- /v1/models
  - 方法与路径：GET /v1/models
  - 返回当前服务注册的模型列表
  - 参考路径：[vllm/entrypoints/openai/models/api_router.py:20-25](file://vllm/entrypoints/openai/models/api_router.py#L20-L25)

- /v1/embeddings（如模型支持）
  - 方法与路径：POST /v1/embeddings
  - 认证：同上
  - 请求体字段要点：model、input、encoding_format 等
  - 响应：向量数组或文本格式
  - 说明：是否暴露取决于模型任务类型与路由注册情况

- 认证与中间件
  - 支持通过命令行参数或环境变量设置 API Key，并注入 AuthenticationMiddleware
  - 支持 CORS、请求 ID、弹性伸缩、WS 指标等中间件
  - 参考路径：[vllm/entrypoints/openai/api_server.py:273-292](file://vllm/entrypoints/openai/api_server.py#L273-L292)

- 错误处理
  - 统一的 HTTPException、RequestValidationError、GenerationError、EngineGenerateError、EngineDeadError 等异常处理器
  - 参考路径：[vllm/entrypoints/openai/api_server.py:265-270](file://vllm/entrypoints/openai/api_server.py#L265-L270)

章节来源
- [vllm/entrypoints/openai/chat_completion/api_router.py:34-68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L34-L68)
- [vllm/entrypoints/openai/completion/api_router.py:34-66](file://vllm/entrypoints/openai/completion/api_router.py#L34-L66)
- [vllm/entrypoints/openai/models/api_router.py:20-25](file://vllm/entrypoints/openai/models/api_router.py#L20-L25)
- [vllm/entrypoints/openai/api_server.py:265-292](file://vllm/entrypoints/openai/api_server.py#L265-L292)

### Anthropic Messages API 端点规范

- /v1/messages
  - 方法与路径：POST /v1/messages
  - 认证：同 OpenAI 兼容 API
  - 请求体字段要点：model、messages、stream、max_tokens、tools 等
  - 响应：非流式 JSON 或 SSE 流式响应
  - 参考路径：[vllm/entrypoints/anthropic/api_router.py:48-91](file://vllm/entrypoints/anthropic/api_router.py#L48-L91)

- /v1/messages/count_tokens
  - 方法与路径：POST /v1/messages/count_tokens
  - 功能：统计输入消息的 token 数
  - 参考路径：[vllm/entrypoints/anthropic/api_router.py:94-132](file://vllm/entrypoints/anthropic/api_router.py#L94-L132)

- 协议映射
  - 将 OpenAI 风格的 ErrorResponse 映射为 AnthropicErrorResponse，保持错误语义一致
  - 参考路径：[vllm/entrypoints/anthropic/api_router.py:36-46](file://vllm/entrypoints/anthropic/api_router.py#L36-L46)

章节来源
- [vllm/entrypoints/anthropic/api_router.py:48-132](file://vllm/entrypoints/anthropic/api_router.py#L48-L132)

### gRPC 服务接口规范

- 启动与绑定
  - 使用异步 gRPC 服务器，启用反射便于调试
  - 默认监听地址：0.0.0.0:50051（可通过参数调整）
  - 参考路径：[vllm/entrypoints/grpc_server.py:105-114](file://vllm/entrypoints/grpc_server.py#L105-L114)

- 选项与特性
  - 大消息支持（发送/接收无上限）
  - 降低 keepalive 心跳间隔，适应非流式长生成
  - 参考路径：[vllm/entrypoints/grpc_server.py:83-93](file://vllm/entrypoints/grpc_server.py#L83-L93)

- 事件与交互模式
  - 通过 VllmEngineServicer 提供生成能力，客户端可发起同步/异步请求
  - 参考路径：[vllm/entrypoints/grpc_server.py:79-103](file://vllm/entrypoints/grpc_server.py#L79-L103)

- 版本与日志
  - 输出启动日志包含 vLLM 版本与模型信息
  - 参考路径：[vllm/entrypoints/grpc_server.py:58-59](file://vllm/entrypoints/grpc_server.py#L58-L59)

章节来源
- [vllm/entrypoints/grpc_server.py:51-137](file://vllm/entrypoints/grpc_server.py#L51-L137)

### HTTP 服务器（兼容旧版）
- /generate（非 OpenAI 兼容）
  - 方法与路径：POST /generate
  - 请求体字段：prompt、stream、sampling 参数
  - 响应：非流式或流式文本
  - 说明：该服务器仅用于演示与基准测试，生产建议使用 OpenAI 兼容服务器
  - 参考路径：[vllm/entrypoints/api_server.py:46-95](file://vllm/entrypoints/api_server.py#L46-L95)

章节来源
- [vllm/entrypoints/api_server.py:46-95](file://vllm/entrypoints/api_server.py#L46-L95)

## 依赖分析
- 路由注册链路
  - OpenAI 兼容服务器根据任务类型动态注册路由（聊天、补全、响应、模型、Anthropic、池化等）
  - 生成类任务统一通过 generate/api_router.py 注册
- 中间件与异常处理
  - CORS、鉴权、请求 ID、弹性伸缩、WS 指标、统一异常处理贯穿应用生命周期
- gRPC 与 HTTP 的共享内核
  - 两者均依赖异步引擎，保证一致性与可替换性

```mermaid
graph LR
S["OpenAI 兼容服务器"]
G["生成路由注册器"]
C["聊天路由"]
K["补全路由"]
M["模型路由"]
A["Anthropic 路由"]
S --> G
G --> C
G --> K
G --> M
G --> A
```

图表来源
- [vllm/entrypoints/openai/api_server.py:193-254](file://vllm/entrypoints/openai/api_server.py#L193-L254)
- [vllm/entrypoints/openai/generate/api_router.py:19-42](file://vllm/entrypoints/openai/generate/api_router.py#L19-L42)

章节来源
- [vllm/entrypoints/openai/api_server.py:193-254](file://vllm/entrypoints/openai/api_server.py#L193-L254)
- [vllm/entrypoints/openai/generate/api_router.py:19-42](file://vllm/entrypoints/openai/generate/api_router.py#L19-L42)

## 性能考量
- 连接与并发
  - 设置系统 ulimit，避免并发过高导致请求丢失
  - 参考路径：[vllm/entrypoints/openai/api_server.py:559](file://vllm/entrypoints/openai/api_server.py#L559)
- 流式传输
  - SSE 流式返回时，客户端需正确处理分块与缓冲
  - 参考路径：[vllm/entrypoints/openai/chat_completion/api_router.py:68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L68)
- gRPC 优化
  - 启用大消息支持与合理 keepalive 配置，减少空闲连接的心跳开销
  - 参考路径：[vllm/entrypoints/grpc_server.py:83-93](file://vllm/entrypoints/grpc_server.py#L83-L93)
- 日志与可观测性
  - 可开启请求日志与指标中间件，但需注意生产环境敏感信息泄露风险
  - 参考路径：[vllm/entrypoints/openai/api_server.py:294-300](file://vllm/entrypoints/openai/api_server.py#L294-L300)

## 故障排查指南
- 常见错误与处理
  - HTTP 4xx/5xx：由统一异常处理器返回标准错误响应
  - 生成异常：GenerationError、EngineGenerateError、EngineDeadError
  - 参考路径：[vllm/entrypoints/openai/api_server.py:265-270](file://vllm/entrypoints/openai/api_server.py#L265-L270)
- 认证失败
  - 确认 API Key 中间件已启用且令牌有效
  - 参考路径：[vllm/entrypoints/openai/api_server.py:273-276](file://vllm/entrypoints/openai/api_server.py#L273-L276)
- gRPC 连接问题
  - 检查端口占用与主机绑定，确认反射已启用以便使用 grpcurl 等工具
  - 参考路径：[vllm/entrypoints/grpc_server.py:105-114](file://vllm/entrypoints/grpc_server.py#L105-L114)

章节来源
- [vllm/entrypoints/openai/api_server.py:265-276](file://vllm/entrypoints/openai/api_server.py#L265-L276)
- [vllm/entrypoints/grpc_server.py:105-114](file://vllm/entrypoints/grpc_server.py#L105-L114)

## 结论
vLLM 提供了与 OpenAI 兼容的 HTTP API 与 Anthropic Messages API，同时支持高性能的 gRPC 接入。通过模块化的路由注册与中间件体系，用户可在同一套引擎上灵活选择接入方式，并结合流式传输、工具调用、结构化输出等能力满足多样化的推理需求。

## 附录

### 请求/响应示例（路径指引）
- OpenAI 兼容聊天
  - 非流式：[vllm/entrypoints/openai/chat_completion/api_router.py:62-67](file://vllm/entrypoints/openai/chat_completion/api_router.py#L62-L67)
  - 流式：[vllm/entrypoints/openai/chat_completion/api_router.py:68](file://vllm/entrypoints/openai/chat_completion/api_router.py#L68)
- OpenAI 兼容补全
  - 非流式/流式：[vllm/entrypoints/openai/completion/api_router.py:60-66](file://vllm/entrypoints/openai/completion/api_router.py#L60-L66)
- 模型列表
  - GET /v1/models：[vllm/entrypoints/openai/models/api_router.py:20-25](file://vllm/entrypoints/openai/models/api_router.py#L20-L25)
- Anthropic Messages
  - /v1/messages：[vllm/entrypoints/anthropic/api_router.py:60-91](file://vllm/entrypoints/anthropic/api_router.py#L60-L91)
  - /v1/messages/count_tokens：[vllm/entrypoints/anthropic/api_router.py:106-132](file://vllm/entrypoints/anthropic/api_router.py#L106-L132)
- gRPC
  - 服务启动与绑定：[vllm/entrypoints/grpc_server.py:105-114](file://vllm/entrypoints/grpc_server.py#L105-L114)
  - 选项配置：[vllm/entrypoints/grpc_server.py:83-93](file://vllm/entrypoints/grpc_server.py#L83-L93)

### 安全与认证
- API Key 中间件（可选）
  - 参考路径：[vllm/entrypoints/openai/api_server.py:273-276](file://vllm/entrypoints/openai/api_server.py#L273-L276)
- CORS、请求 ID、弹性伸缩、WS 指标中间件
  - 参考路径：[vllm/entrypoints/openai/api_server.py:257-292](file://vllm/entrypoints/openai/api_server.py#L257-L292)

### 版本信息
- vLLM 版本在启动日志中输出
  - 参考路径：[vllm/entrypoints/openai/api_server.py:129](file://vllm/entrypoints/openai/api_server.py#L129)、[vllm/entrypoints/grpc_server.py:58-59](file://vllm/entrypoints/grpc_server.py#L58-L59)