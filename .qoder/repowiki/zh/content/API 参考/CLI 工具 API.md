# CLI 工具 API

<cite>
**本文引用的文件**
- [docs/cli/README.md](file://docs/cli/README.md)
- [docs/cli/serve.md](file://docs/cli/serve.md)
- [docs/cli/run-batch.md](file://docs/cli/run-batch.md)
- [docs/cli/chat.md](file://docs/cli/chat.md)
- [docs/cli/complete.md](file://docs/cli/complete.md)
- [docs/cli/bench/latency.md](file://docs/cli/bench/latency.md)
- [docs/cli/bench/serve.md](file://docs/cli/bench/serve.md)
- [docs/cli/bench/throughput.md](file://docs/cli/bench/throughput.md)
- [docs/configuration/serve_args.md](file://docs/configuration/serve_args.md)
- [docs/configuration/env_vars.md](file://docs/configuration/env_vars.md)
- [vllm/scripts.py](file://vllm/scripts.py)
- [vllm/envs.py](file://vllm/envs.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考虑](#性能考虑)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件为 vLLM CLI 工具 API 的权威命令行接口文档，覆盖以下子命令与能力：
- 启动服务：vllm serve
- 在线聊天补全：vllm chat
- 文本补全（非聊天）：vllm complete
- 性能基准：vllm bench latency / serve / throughput
- 批量离线推理：vllm run-batch
- 环境信息收集：vllm collect-env
- 以及批量运行 OpenAI 格式批请求：vllm run-batch

文档内容基于仓库内官方文档与实现入口，提供参数来源、参数优先级、环境变量、配置文件、输出与日志、调试选项、典型场景与排错建议。

## 项目结构
vLLM 的 CLI 入口位于 Python 包入口点，通过命令行分发器组织各子命令；官方文档在 docs/cli 下按子命令拆分，便于查阅。

```mermaid
graph TB
subgraph "命令行入口"
A["vllm 脚本入口<br/>vllm/scripts.py"]
end
subgraph "子命令文档"
D1["docs/cli/README.md"]
D2["docs/cli/serve.md"]
D3["docs/cli/run-batch.md"]
D4["docs/cli/chat.md"]
D5["docs/cli/complete.md"]
D6["docs/cli/bench/latency.md"]
D7["docs/cli/bench/serve.md"]
D8["docs/cli/bench/throughput.md"]
end
subgraph "配置与环境"
C1["docs/configuration/serve_args.md"]
C2["docs/configuration/env_vars.md"]
E1["vllm/envs.py"]
end
A --> D1
D1 --> D2
D1 --> D3
D1 --> D4
D1 --> D5
D1 --> D6
D1 --> D7
D1 --> D8
D2 --> C1
D2 --> C2
C2 --> E1
```

图表来源
- [vllm/scripts.py:1-18](file://vllm/scripts.py#L1-L18)
- [docs/cli/README.md:1-189](file://docs/cli/README.md#L1-L189)
- [docs/configuration/serve_args.md:1-36](file://docs/configuration/serve_args.md#L1-L36)
- [docs/configuration/env_vars.md:1-13](file://docs/configuration/env_vars.md#L1-L13)
- [vllm/envs.py:480-800](file://vllm/envs.py#L480-L800)

章节来源
- [docs/cli/README.md:1-189](file://docs/cli/README.md#L1-L189)
- [vllm/scripts.py:1-18](file://vllm/scripts.py#L1-L18)

## 核心组件
- vllm serve：启动 OpenAI 兼容的 API 服务器，支持模型加载、主机与端口绑定、Unix Domain Socket、日志级别、TLS、限流、路由等。
- vllm chat / complete：连接已运行的 API 服务器，进行对话或文本补全，支持快速模式与自定义 URL。
- vllm bench latency / serve / throughput：离线延迟、在线吞吐、离线吞吐三类基准测试，支持随机输入长度、并发、批大小等。
- vllm run-batch：读取 OpenAI Batch 格式的 JSONL 输入，批量执行推理并将结果写入输出文件，支持本地与远程输入。
- vllm collect-env：收集系统与运行时环境信息，便于诊断与报告。
- 配置与环境：支持 YAML 配置文件与环境变量，参数优先级为“命令行 > 配置文件 > 默认值”。

章节来源
- [docs/cli/README.md:15-189](file://docs/cli/README.md#L15-L189)
- [docs/configuration/serve_args.md:10-36](file://docs/configuration/serve_args.md#L10-L36)
- [docs/configuration/env_vars.md:1-13](file://docs/configuration/env_vars.md#L1-L13)

## 架构总览
vLLM CLI 的整体工作流如下：

```mermaid
sequenceDiagram
participant U as "用户"
participant CLI as "vllm 脚本入口<br/>vllm/scripts.py"
participant DOC as "子命令文档<br/>docs/cli/*.md"
participant CFG as "配置/环境<br/>serve_args.md / env_vars.md / vllm/envs.py"
U->>CLI : 运行 vllm 子命令
CLI-->>U : 输出帮助或进入对应子命令逻辑
U->>DOC : 查阅子命令参数与示例
U->>CFG : 读取配置文件与环境变量
U-->>CLI : 提交参数命令行/配置文件/环境变量
CLI-->>U : 执行并输出结果/日志
```

图表来源
- [vllm/scripts.py:1-18](file://vllm/scripts.py#L1-L18)
- [docs/cli/README.md:1-189](file://docs/cli/README.md#L1-L189)
- [docs/configuration/serve_args.md:10-36](file://docs/configuration/serve_args.md#L10-L36)
- [docs/configuration/env_vars.md:1-13](file://docs/configuration/env_vars.md#L1-L13)
- [vllm/envs.py:480-800](file://vllm/envs.py#L480-L800)

## 详细组件分析

### vllm serve
- 用途：启动 OpenAI 兼容 API 服务器，支持多模型、多后端、多硬件平台。
- 关键能力：
  - 模型加载与设备选择
  - 主机与端口绑定，支持 Unix Domain Socket
  - 日志级别与统计输出
  - TLS/证书与鉴权
  - 并发、批处理、采样策略
  - 多模态输入（图像/视频/音频）与媒体加载超时
- 参数来源与示例：
  - 完整参数参考：docs/cli/serve.md
  - 帮助分组查看：--help=listgroup、--help=ModelConfig、--help=max、--help=page
  - 示例：本地模型启动、指定端口、Unix Domain Socket
- 配置文件与环境变量：
  - 支持 YAML 配置文件，参数名为长形式
  - 参数优先级：命令行 > 配置文件 > 默认值
  - 环境变量用于日志、缓存、网络、编译、分布式等

```mermaid
flowchart TD
Start(["启动 vllm serve"]) --> LoadCfg["加载配置文件可选"]
LoadCfg --> MergeEnv["合并环境变量可选"]
MergeEnv --> ParseArgs["解析命令行参数"]
ParseArgs --> Validate{"参数校验通过？"}
Validate --> |否| ExitErr["输出错误并退出"]
Validate --> |是| InitEngine["初始化引擎与模型"]
InitEngine --> StartServer["启动 API 服务器"]
StartServer --> RunLoop["进入请求处理循环"]
```

图表来源
- [docs/configuration/serve_args.md:10-36](file://docs/configuration/serve_args.md#L10-L36)
- [docs/cli/serve.md:1-10](file://docs/cli/serve.md#L1-L10)
- [docs/cli/README.md:15-56](file://docs/cli/README.md#L15-L56)

章节来源
- [docs/cli/serve.md:1-10](file://docs/cli/serve.md#L1-L10)
- [docs/cli/README.md:15-56](file://docs/cli/README.md#L15-L56)
- [docs/configuration/serve_args.md:10-36](file://docs/configuration/serve_args.md#L10-L36)
- [docs/configuration/env_vars.md:1-13](file://docs/configuration/env_vars.md#L1-L13)

### vllm chat / vllm complete
- 用途：连接已运行的 API 服务器，进行聊天或文本补全。
- 关键能力：
  - 直连本地 API 或指定 URL
  - 快速模式一次性输入提示词
  - 流式输出与非流式输出
- 示例与参数：
  - chat/complete 的完整参数参考分别在对应文档中
  - 示例：直接连接、指定 URL、快速模式

```mermaid
sequenceDiagram
participant U as "用户"
participant Chat as "vllm chat"
participant API as "vLLM API 服务器"
U->>Chat : 提交参数URL/快速模式
Chat->>API : 发送聊天/补全请求
API-->>Chat : 返回响应流式/非流式
Chat-->>U : 展示结果
```

图表来源
- [docs/cli/chat.md:1-6](file://docs/cli/chat.md#L1-L6)
- [docs/cli/complete.md:1-6](file://docs/cli/complete.md#L1-L6)
- [docs/cli/README.md:58-91](file://docs/cli/README.md#L58-L91)

章节来源
- [docs/cli/chat.md:1-6](file://docs/cli/chat.md#L1-L6)
- [docs/cli/complete.md:1-6](file://docs/cli/complete.md#L1-L6)
- [docs/cli/README.md:58-91](file://docs/cli/README.md#L58-L91)

### vllm bench latency / serve / throughput
- 用途：性能基准测试，覆盖延迟、在线吞吐、离线吞吐。
- 关键能力：
  - latency：单批请求延迟测试，支持强制 eager、虚拟权重等
  - serve：在线服务吞吐测试，支持随机输入/输出长度、并发数
  - throughput：离线推理吞吐测试，支持输入/输出长度、强制 eager
- 示例与参数：
  - latency/serve/throughput 的完整参数参考分别在对应文档中
  - 示例：指定模型、输入/输出长度、并发、随机长度等

```mermaid
flowchart TD
BenchStart["开始基准测试"] --> SelectTest["选择测试类型<br/>latency/serve/throughput"]
SelectTest --> Prepare["准备数据集/并发参数"]
Prepare --> RunTest["执行测试循环"]
RunTest --> Collect["收集指标延迟/吞吐/耗时"]
Collect --> Report["生成报告/输出结果"]
```

图表来源
- [docs/cli/bench/latency.md:1-10](file://docs/cli/bench/latency.md#L1-L10)
- [docs/cli/bench/serve.md:1-10](file://docs/cli/bench/serve.md#L1-L10)
- [docs/cli/bench/throughput.md:1-10](file://docs/cli/bench/throughput.md#L1-L10)
- [docs/cli/README.md:92-149](file://docs/cli/README.md#L92-L149)

章节来源
- [docs/cli/bench/latency.md:1-10](file://docs/cli/bench/latency.md#L1-L10)
- [docs/cli/bench/serve.md:1-10](file://docs/cli/bench/serve.md#L1-L10)
- [docs/cli/bench/throughput.md:1-10](file://docs/cli/bench/throughput.md#L1-L10)
- [docs/cli/README.md:92-149](file://docs/cli/README.md#L92-L149)

### vllm run-batch
- 用途：批量执行 OpenAI Batch 格式的 JSONL 请求，输出结果到文件。
- 关键能力：
  - 支持本地与远程输入文件
  - 结果写入本地文件
  - 与 serve 的模型参数一致
- 示例与参数：
  - 完整参数参考：docs/cli/run-batch.md
  - 示例：本地 JSONL、远程 JSONL、输出文件

```mermaid
sequenceDiagram
participant U as "用户"
participant RB as "vllm run-batch"
participant FS as "输入/输出文件系统"
U->>RB : 指定输入文件与输出文件
RB->>FS : 读取 JSONL 输入
RB->>RB : 解析批请求并调度执行
RB->>FS : 写入 JSONL 结果
RB-->>U : 输出完成状态
```

图表来源
- [docs/cli/run-batch.md:1-10](file://docs/cli/run-batch.md#L1-L10)
- [docs/cli/README.md:158-181](file://docs/cli/README.md#L158-L181)

章节来源
- [docs/cli/run-batch.md:1-10](file://docs/cli/run-batch.md#L1-L10)
- [docs/cli/README.md:158-181](file://docs/cli/README.md#L158-L181)

### vllm collect-env
- 用途：收集环境信息，便于问题排查与报告。
- 示例与参数：
  - 参考：docs/cli/README.md 中的 collect-env 小节

章节来源
- [docs/cli/README.md:150-157](file://docs/cli/README.md#L150-L157)

## 依赖分析
- 命令行入口与兼容性：
  - vllm/scripts.py 提供主入口与向后兼容警告
- 配置与环境：
  - docs/configuration/serve_args.md：serve 子命令支持 YAML 配置文件，参数为长形式
  - docs/configuration/env_vars.md：列出以 VLLM_ 开头的环境变量及其作用域与注意事项
  - vllm/envs.py：集中定义与校验环境变量，含默认值、类型转换、选择集合校验等

```mermaid
graph LR
S["vllm/scripts.py"] --> R["docs/cli/README.md"]
R --> S1["docs/cli/serve.md"]
R --> Rb["docs/cli/run-batch.md"]
R --> Rc["docs/cli/chat.md"]
R --> Rcc["docs/cli/complete.md"]
R --> Rl["docs/cli/bench/latency.md"]
R --> Rs["docs/cli/bench/serve.md"]
R --> Rt["docs/cli/bench/throughput.md"]
S1 --> SA["docs/configuration/serve_args.md"]
S1 --> EV["docs/configuration/env_vars.md"]
EV --> ENV["vllm/envs.py"]
```

图表来源
- [vllm/scripts.py:1-18](file://vllm/scripts.py#L1-L18)
- [docs/cli/README.md:1-189](file://docs/cli/README.md#L1-L189)
- [docs/configuration/serve_args.md:10-36](file://docs/configuration/serve_args.md#L10-L36)
- [docs/configuration/env_vars.md:1-13](file://docs/configuration/env_vars.md#L1-L13)
- [vllm/envs.py:480-800](file://vllm/envs.py#L480-L800)

章节来源
- [vllm/scripts.py:1-18](file://vllm/scripts.py#L1-L18)
- [docs/configuration/serve_args.md:10-36](file://docs/configuration/serve_args.md#L10-L36)
- [docs/configuration/env_vars.md:1-13](file://docs/configuration/env_vars.md#L1-L13)
- [vllm/envs.py:480-800](file://vllm/envs.py#L480-L800)

## 性能考虑
- 延迟测试（bench latency）：
  - 可通过强制 eager 与虚拟权重减少加载开销，聚焦纯推理延迟
- 在线吞吐（bench serve）：
  - 使用随机输入/输出长度模拟真实场景，控制并发与批大小评估峰值
- 离线吞吐（bench throughput）：
  - 固定长度输入/输出，评估稳定吞吐与资源占用
- 服务端优化：
  - 通过 serve 的日志级别与统计间隔调整观测粒度
  - 合理设置缓存根目录与配置根目录，避免磁盘争用

[本节为通用指导，不直接分析具体文件]

## 故障排除指南
- 端口与主机冲突：
  - 环境变量 VLLM_PORT/VLLM_HOST_IP 仅用于 vLLM 内部通信，不等同于 API 服务器对外端口
- 环境变量命名冲突（Kubernetes）：
  - 避免服务名与 vLLM 环境变量前缀冲突，防止注入错误值
- 参数优先级：
  - 命令行 > 配置文件 > 默认值；当同时提供时，以命令行为准
- 日志与调试：
  - 通过 VLLM_LOGGING_LEVEL 控制日志级别
  - VLLM_LOGGING_COLOR/NO_COLOR 控制彩色输出
  - VLLM_TRACE_FUNCTION 可开启函数跟踪辅助调试
  - VLLM_DEBUG_LOG_API_SERVER_RESPONSE 可记录 API 服务器响应便于诊断

章节来源
- [docs/configuration/env_vars.md:5-8](file://docs/configuration/env_vars.md#L5-L8)
- [docs/configuration/serve_args.md:32-36](file://docs/configuration/serve_args.md#L32-L36)
- [vllm/envs.py:667-694](file://vllm/envs.py#L667-L694)

## 结论
vLLM CLI 提供从服务启动、在线交互、批量推理到性能基准的完整工具链。通过 YAML 配置文件与环境变量，用户可在不同部署场景下灵活定制参数；借助参数优先级与日志/调试选项，能够高效定位问题并优化性能。

[本节为总结，不直接分析具体文件]

## 附录

### 参数优先级与配置文件
- 优先级顺序：命令行 > 配置文件 > 默认值
- serve 子命令支持 YAML 配置文件，参数名为长形式
- 示例与使用方式见 serve_args.md

章节来源
- [docs/configuration/serve_args.md:10-36](file://docs/configuration/serve_args.md#L10-L36)

### 环境变量一览（节选）
- 日志与统计：VLLM_LOGGING_LEVEL、VLLM_LOGGING_COLOR、VLLM_LOG_STATS_INTERVAL
- 编译与缓存：VLLM_USE_AOT_COMPILE、VLLM_USE_MEGA_AOT_ARTIFACT、VLLM_DISABLE_COMPILE_CACHE
- 分布式与通信：VLLM_ENGINE_ITERATION_TIMEOUT_S、VLLM_ENGINE_READY_TIMEOUT_S、VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE
- 多模态：VLLM_IMAGE_FETCH_TIMEOUT、VLLM_VIDEO_FETCH_TIMEOUT、VLLM_AUDIO_FETCH_TIMEOUT、VLLM_MEDIA_LOADING_THREAD_COUNT
- 其他：VLLM_TARGET_DEVICE、VLLM_API_KEY、VLLM_TRACE_FUNCTION 等

章节来源
- [docs/configuration/env_vars.md:1-13](file://docs/configuration/env_vars.md#L1-L13)
- [vllm/envs.py:480-800](file://vllm/envs.py#L480-L800)