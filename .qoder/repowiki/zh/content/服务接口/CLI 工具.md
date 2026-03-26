# CLI 工具

<cite>
**本文引用的文件**
- [docs/cli/README.md](file://docs/cli/README.md)
- [docs/cli/serve.md](file://docs/cli/serve.md)
- [docs/cli/run-batch.md](file://docs/cli/run-batch.md)
- [docs/cli/chat.md](file://docs/cli/chat.md)
- [docs/cli/complete.md](file://docs/cli/complete.md)
- [docs/cli/json_tip.inc.md](file://docs/cli/json_tip.inc.md)
- [setup.py](file://setup.py)
- [vllm/__init__.py](file://vllm/__init__.py)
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
本文件面向 vLLM 的命令行工具使用者，系统性梳理 vllm 命令及其子命令（如 serve、run-batch、chat、complete、bench 等）的用途、参数与使用范式，并结合仓库中的文档与安装脚本信息，给出可操作的使用建议、性能与日志相关配置指引以及常见问题排查思路。目标是帮助用户在本地开发、生产部署与性能测试等不同场景下高效、稳定地使用 vLLM CLI。

## 项目结构
vLLM 的 CLI 使用文档主要位于 docs/cli 目录中，涵盖各子命令的参考与示例；安装与扩展依赖由 setup.py 提供；运行时模块通过 vllm 包导出，便于在 Python 环境中直接调用。

```mermaid
graph TB
A["vllm 命令"] --> B["子命令：serve"]
A --> C["子命令：run-batch"]
A --> D["子命令：chat"]
A --> E["子命令：complete"]
A --> F["子命令：bench"]
A --> G["子命令：collect-env"]
subgraph "文档"
B1["docs/cli/serve.md"]
C1["docs/cli/run-batch.md"]
D1["docs/cli/chat.md"]
E1["docs/cli/complete.md"]
J1["docs/cli/json_tip.inc.md"]
end
subgraph "安装与依赖"
S1["setup.py<br/>[extras_require: bench 等]"]
end
subgraph "运行时"
R1["vllm/__init__.py<br/>模块导出"]
end
B -.-> B1
C -.-> C1
D -.-> D1
E -.-> E1
A -.-> J1
A -.-> S1
A -.-> R1
```

图表来源
- [docs/cli/README.md:1-189](file://docs/cli/README.md#L1-L189)
- [docs/cli/serve.md:1-10](file://docs/cli/serve.md#L1-L10)
- [docs/cli/run-batch.md:1-10](file://docs/cli/run-batch.md#L1-L10)
- [docs/cli/chat.md:1-6](file://docs/cli/chat.md#L1-L6)
- [docs/cli/complete.md:1-6](file://docs/cli/complete.md#L1-L6)
- [docs/cli/json_tip.inc.md:1-11](file://docs/cli/json_tip.inc.md#L1-L11)
- [setup.py:968-1006](file://setup.py#L968-L1006)
- [vllm/__init__.py:16-101](file://vllm/__init__.py#L16-L101)

章节来源
- [docs/cli/README.md:1-189](file://docs/cli/README.md#L1-L189)
- [setup.py:968-1006](file://setup.py#L968-L1006)
- [vllm/__init__.py:16-101](file://vllm/__init__.py#L16-L101)

## 核心组件
- vllm 主命令与子命令
  - 主命令提供帮助与子命令入口，支持按组或关键字查询参数帮助。
  - 子命令包括：serve、run-batch、chat、complete、bench、collect-env。
- 参数传递与 JSON 支持
  - 支持通过 JSON 字符串一次性传参，也支持“点号+键”形式拆分传参，列表元素可通过“+”语法传入。
- 安装与扩展依赖
  - bench 子命令需要额外依赖，需使用带 [bench] 的安装方式启用。

章节来源
- [docs/cli/README.md:1-189](file://docs/cli/README.md#L1-L189)
- [docs/cli/json_tip.inc.md:1-11](file://docs/cli/json_tip.inc.md#L1-L11)
- [setup.py:973-976](file://setup.py#L973-L976)

## 架构总览
vLLM CLI 的整体工作流如下：用户通过 vllm 命令调用具体子命令，子命令根据参数启动服务或执行批处理任务；若涉及性能测试，则使用 bench 子命令进行延迟、在线服务吞吐或离线推理吞吐测试；最终结果以文本或结构化输出呈现。

```mermaid
sequenceDiagram
participant U as "用户"
participant CLI as "vllm CLI"
participant S as "子命令处理器"
participant SV as "服务/引擎"
participant OUT as "输出"
U->>CLI : "vllm <子命令> [参数]"
CLI->>S : 解析参数并路由到子命令
alt serve
S->>SV : 启动 OpenAI 兼容服务
SV-->>OUT : 返回监听地址/状态
else run-batch
S->>SV : 加载模型并读取输入文件
SV-->>OUT : 写入结果文件
else chat/complete
S->>SV : 连接已运行的服务并发起请求
SV-->>OUT : 返回流式/非流式响应
else bench
S->>SV : 执行延迟/吞吐测试
SV-->>OUT : 输出指标报告
end
CLI-->>U : 展示结果/日志
```

图表来源
- [docs/cli/README.md:15-189](file://docs/cli/README.md#L15-L189)

## 详细组件分析

### vllm serve
- 功能概述
  - 启动 vLLM 的 OpenAI 兼容 API 服务器，支持本地或 Unix Domain Socket 监听。
- 关键参数与用法要点
  - 端口与套接字：可通过端口参数指定监听端口，或通过 Unix Domain Socket 指定路径。
  - 参数查询：支持按组、按关键字搜索、分页查看等帮助模式，便于定位参数。
  - JSON 参数：可使用 JSON 字符串一次性传入复杂参数，或拆分为“点号+键”的形式。
- 使用示例
  - 基本启动、指定端口、Unix Domain Socket 示例见主命令文档。
- 参考文档
  - 子命令完整参数参考位于 serve.md；JSON 参数传递规则见 json_tip.inc.md。

章节来源
- [docs/cli/README.md:15-56](file://docs/cli/README.md#L15-L56)
- [docs/cli/serve.md:1-10](file://docs/cli/serve.md#L1-L10)
- [docs/cli/json_tip.inc.md:1-11](file://docs/cli/json_tip.inc.md#L1-L11)

### vllm run-batch
- 功能概述
  - 对批量提示词进行离线推理，将结果写入输出文件；支持本地文件与远程 URL 输入。
- 关键参数与用法要点
  - 输入文件：支持本地路径与 HTTP(S) URL。
  - 输出文件：指定结果写入路径。
  - 模型选择：明确指定模型标识。
  - JSON 参数：同上，支持 JSON 字符串与拆分形式。
- 使用示例
  - 本地文件与远程文件两种输入方式示例见主命令文档。
- 参考文档
  - 子命令完整参数参考位于 run-batch.md；JSON 参数传递规则见 json_tip.inc.md。

章节来源
- [docs/cli/README.md:158-180](file://docs/cli/README.md#L158-L180)
- [docs/cli/run-batch.md:1-10](file://docs/cli/run-batch.md#L1-L10)
- [docs/cli/json_tip.inc.md:1-11](file://docs/cli/json_tip.inc.md#L1-L11)

### vllm chat 与 vllm complete
- 功能概述
  - 通过已运行的 API 服务生成聊天补全或文本补全；支持快速对话与指定 URL。
- 关键参数与用法要点
  - URL 指定：可连接任意主机与端口的 vLLM 服务。
  - 快速模式：支持直接传入单轮提示快速开始。
  - JSON 参数：同上，支持 JSON 字符串与拆分形式。
- 使用示例
  - 本地默认连接、指定 URL、快速对话示例见主命令文档。
- 参考文档
  - 子命令完整参数参考分别位于 chat.md 与 complete.md；JSON 参数传递规则见 json_tip.inc.md。

章节来源
- [docs/cli/README.md:58-90](file://docs/cli/README.md#L58-L90)
- [docs/cli/chat.md:1-6](file://docs/cli/chat.md#L1-L6)
- [docs/cli/complete.md:1-6](file://docs/cli/complete.md#L1-L6)
- [docs/cli/json_tip.inc.md:1-11](file://docs/cli/json_tip.inc.md#L1-L11)

### vllm bench
- 功能概述
  - 性能基准测试工具，覆盖延迟测试、在线服务吞吐测试与离线推理吞吐测试。
- 关键参数与用法要点
  - 需要额外依赖：请使用带 [bench] 的安装方式启用。
  - 子命令：
    - latency：针对单批次请求的延迟测试。
    - serve：在线服务吞吐测试。
    - throughput：离线推理吞吐测试。
- 使用示例
  - 各子命令示例见主命令文档。
- 参考文档
  - 子命令完整参数参考位于 docs/cli/bench/*（本仓库文档中以 include 形式引用）。

章节来源
- [docs/cli/README.md:92-148](file://docs/cli/README.md#L92-L148)
- [setup.py:973-976](file://setup.py#L973-L976)

### vllm collect-env
- 功能概述
  - 收集环境信息，便于诊断与问题排查。
- 使用示例
  - 单条命令即可触发环境信息收集。

章节来源
- [docs/cli/README.md:150-156](file://docs/cli/README.md#L150-L156)

### JSON 参数传递规则
- 规则概览
  - JSON 字符串与“点号+键”形式等价。
  - 列表元素可通过“+”语法传入。
- 应用场景
  - 在 serve、run-batch、chat、complete 等子命令中均可使用。

章节来源
- [docs/cli/json_tip.inc.md:1-11](file://docs/cli/json_tip.inc.md#L1-L11)

## 依赖分析
- 安装与扩展依赖
  - bench 子命令依赖通过 extras_require 中的 [bench] 指定，包含 pandas、matplotlib、seaborn、datasets、scipy、plotly 等库。
  - 其他可选扩展如 tensorizer、fastsafetensors、instanttensor、runai、audio、video、flashinfer、petit-kernel、helion、grpc、otel 等，按需安装。
- 平台与设备检测
  - setup.py 中包含对 CUDA/ROCm/TPU/CPU/XPU 等平台的自动检测逻辑，影响版本后缀与构建行为。

```mermaid
graph LR
A["vllm 安装"] --> B["extras_require: bench"]
A --> C["extras_require: 其他扩展"]
A --> D["平台检测: CUDA/ROCm/TPU/CPU/XPU"]
B --> E["延迟/吞吐测试"]
C --> F["可选功能: 推理/可视化/追踪等"]
D --> G["版本后缀/构建特性"]
```

图表来源
- [setup.py:968-1006](file://setup.py#L968-L1006)

章节来源
- [setup.py:968-1006](file://setup.py#L968-L1006)

## 性能考虑
- 延迟测试（bench latency）
  - 适合评估单批次请求的端到端延迟，常用于模型加载与编译阶段的性能观测。
- 在线服务吞吐（bench serve）
  - 适合评估服务在持续请求下的吞吐能力，常用于容量规划与压力测试。
- 离线推理吞吐（bench throughput）
  - 适合评估离线批处理场景下的吞吐，常用于数据集离线生成与评估。
- 参数建议
  - 使用 enforce-eager、load-format 等参数可影响执行路径与性能表现，具体以各子命令帮助为准。
- 输出与报告
  - bench 子命令会输出指标报告，便于对比不同配置下的性能差异。

章节来源
- [docs/cli/README.md:92-148](file://docs/cli/README.md#L92-L148)

## 故障排除指南
- 子命令帮助与参数定位
  - 使用“按组”“按关键字”“分页”等方式查看帮助，快速定位目标参数。
- JSON 参数传递错误
  - 若出现参数解析异常，优先检查 JSON 字符串格式与“+”语法是否正确。
- bench 子命令不可用
  - 请确认已使用带 [bench] 的安装方式启用依赖。
- 服务无法启动或端口冲突
  - 检查端口占用与权限，必要时切换端口或使用 Unix Domain Socket。
- 连接失败（chat/complete）
  - 确认服务地址与端口正确，网络可达，且服务已启动。

章节来源
- [docs/cli/README.md:37-54](file://docs/cli/README.md#L37-L54)
- [docs/cli/json_tip.inc.md:1-11](file://docs/cli/json_tip.inc.md#L1-L11)
- [setup.py:973-976](file://setup.py#L973-L976)

## 结论
vLLM CLI 提供了从本地开发到生产部署与性能测试的完整工具链。通过主命令的帮助系统与子命令的参数参考，用户可以快速掌握模型服务、批量推理、交互式对话与性能基准测试等关键能力。配合扩展依赖与平台检测机制，vLLM 能够在多硬件与多平台环境下稳定运行。

## 附录
- 常见使用场景示例（基于文档）
  - 本地开发：使用 serve 在本地启动服务，再用 chat/complete 进行交互。
  - 生产部署：通过 serve 指定端口或 Unix Domain Socket，结合外部负载均衡器。
  - 性能测试：使用 bench latency/serve/throughput 评估不同配置下的性能表现。
- 运行时模块导出
  - vllm 包导出了引擎、采样参数、输出类型等核心对象，便于在 Python 环境中直接调用。

章节来源
- [docs/cli/README.md:15-189](file://docs/cli/README.md#L15-L189)
- [vllm/__init__.py:16-101](file://vllm/__init__.py#L16-L101)