# TPU 平台支持

<cite>
**本文引用的文件**
- [requirements/tpu.txt](file://requirements/tpu.txt)
- [docker/Dockerfile.tpu](file://docker/Dockerfile.tpu)
- [setup.py](file://setup.py)
- [README.md](file://README.md)
- [docs/assets/design/tpu/most_model_len.png](file://docs/assets/design/tpu/most_model_len.png)
- [tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh)
- [tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh)
- [tools/vllm-tpu](file://tools/vllm-tpu)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考虑](#性能考虑)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件面向在 Google TPU 平台上部署与运行 vLLM 的用户，系统性梳理 vLLM 在 TPU 上的环境准备、构建流程、分布式并行配置、性能调优与常见问题排查。内容基于仓库中已有的 TPU 相关配置与测试脚本，帮助读者从零开始完成 Cloud TPU 环境下的 vLLM 安装与验证。

## 项目结构
围绕 TPU 支持的相关文件主要分布在以下位置：
- requirements/tpu.txt：定义 TPU 环境所需的 Python 依赖（含 cmake、nixl、tpu-inference 等）
- docker/Dockerfile.tpu：用于构建 TPU 环境的 Dockerfile，指定 XLA Nightly 基础镜像并安装 vLLM
- setup.py：通过环境变量 VLLM_TARGET_DEVICE 控制目标平台（tpu/cuda/cpu 等），并在编译时注入宏
- tests/v1/kv_connector/nixl_integration/*：包含针对 TPU 的 KV 联合（disaggregation）测试脚本
- docs/assets/design/tpu/most_model_len.png：与 TPU 设计相关的示意图资源
- tools/vllm-tpu：工具入口（当前为空或占位）

```mermaid
graph TB
A["仓库根目录"] --> B["requirements/tpu.txt"]
A --> C["docker/Dockerfile.tpu"]
A --> D["setup.py"]
A --> E["tests/v1/kv_connector/nixl_integration/"]
A --> F["docs/assets/design/tpu/most_model_len.png"]
A --> G["tools/vllm-tpu"]
```

**图示来源**
- [requirements/tpu.txt:1-15](file://requirements/tpu.txt#L1-L15)
- [docker/Dockerfile.tpu:1-37](file://docker/Dockerfile.tpu#L1-L37)
- [setup.py:39-151](file://setup.py#L39-L151)
- [tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh)
- [tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh)
- [docs/assets/design/tpu/most_model_len.png](file://docs/assets/design/tpu/most_model_len.png)
- [tools/vllm-tpu](file://tools/vllm-tpu)

**章节来源**
- [requirements/tpu.txt:1-15](file://requirements/tpu.txt#L1-L15)
- [docker/Dockerfile.tpu:1-37](file://docker/Dockerfile.tpu#L1-L37)
- [setup.py:39-151](file://setup.py#L39-L151)
- [README.md:46](file://README.md#L46)

## 核心组件
- TPU 依赖清单：集中于 requirements/tpu.txt，包含构建工具与 TPU 推理相关库
- TPU Docker 构建：docker/Dockerfile.tpu 指定 XLA Nightly 基础镜像，安装 vLLM 及其依赖
- 目标设备选择：setup.py 通过 VLLM_TARGET_DEVICE 切换到 tpu 并在编译阶段注入相应宏
- 分布式测试：tests/v1/kv_connector/nixl_integration 下的脚本覆盖 TPU 环境下的 KV 联合场景
- 文档与设计图：docs/assets/design/tpu/most_model_len.png 提供 TPU 相关设计参考

**章节来源**
- [requirements/tpu.txt:1-15](file://requirements/tpu.txt#L1-L15)
- [docker/Dockerfile.tpu:1-37](file://docker/Dockerfile.tpu#L1-L37)
- [setup.py:39-151](file://setup.py#L39-L151)
- [tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh)
- [tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh)
- [docs/assets/design/tpu/most_model_len.png](file://docs/assets/design/tpu/most_model_len.png)

## 架构总览
下图展示了 vLLM 在 TPU 环境中的关键组件与交互关系：Dockerfile.tpu 提供基础运行时与 XLA；setup.py 决定编译目标平台；requirements/tpu.txt 提供 Python 依赖；测试脚本验证 TPU 场景下的分布式行为。

```mermaid
graph TB
subgraph "容器与运行时"
X["XLA Nightly 基础镜像<br/>docker/Dockerfile.tpu:2"]
end
subgraph "构建与安装"
Y["Python 依赖<br/>requirements/tpu.txt"]
Z["编译目标平台<br/>setup.py:VLLM_TARGET_DEVICE=tpu"]
end
subgraph "验证与测试"
T1["KV 联合准确性测试<br/>run_tpu_disagg_accuracy_test.sh"]
T2["KV 联合边界用例测试<br/>run_tpu_edge_case_test.sh"]
end
X --> Y
Z --> Y
Y --> T1
Y --> T2
```

**图示来源**
- [docker/Dockerfile.tpu:1-37](file://docker/Dockerfile.tpu#L1-L37)
- [requirements/tpu.txt:1-15](file://requirements/tpu.txt#L1-L15)
- [setup.py:39-151](file://setup.py#L39-L151)
- [tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh)
- [tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh)

## 详细组件分析

### 组件一：TPU 依赖与构建环境
- 依赖来源：requirements/tpu.txt 明确列出构建与运行所需的 Python 包，如 cmake、packaging、setuptools、wheel、jinja2、ray、nixl、tpu-inference 等
- Docker 构建：docker/Dockerfile.tpu 使用 XLA Nightly 基础镜像，先卸载现有 torch/torch_xla，再安装 vLLM 及其 TPU 依赖，并以可选方式安装开发依赖
- 目标设备：setup.py 通过环境变量 VLLM_TARGET_DEVICE=tpu 控制编译目标，确保在 TPU 平台上启用相应的内核与路径

```mermaid
flowchart TD
Start(["开始"]) --> Base["拉取 XLA Nightly 基础镜像<br/>docker/Dockerfile.tpu:2"]
Base --> Uninstall["卸载 torch/torch_xla<br/>docker/Dockerfile.tpu:23"]
Uninstall --> InstallReq["安装 requirements/tpu.txt 中的依赖"]
InstallReq --> SetEnv["设置 VLLM_TARGET_DEVICE=tpu<br/>setup.py:39-151"]
SetEnv --> Build["pip 安装 vLLM 源码"]
Build --> Test["运行 TPU 测试脚本<br/>run_tpu_disagg_accuracy_test.sh / run_tpu_edge_case_test.sh"]
Test --> End(["结束"])
```

**图示来源**
- [docker/Dockerfile.tpu:1-37](file://docker/Dockerfile.tpu#L1-L37)
- [requirements/tpu.txt:1-15](file://requirements/tpu.txt#L1-L15)
- [setup.py:39-151](file://setup.py#L39-L151)
- [tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh)
- [tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh)

**章节来源**
- [requirements/tpu.txt:1-15](file://requirements/tpu.txt#L1-L15)
- [docker/Dockerfile.tpu:1-37](file://docker/Dockerfile.tpu#L1-L37)
- [setup.py:39-151](file://setup.py#L39-L151)

### 组件二：分布式与 KV 联合测试（TPU）
- 测试脚本：run_tpu_disagg_accuracy_test.sh 与 run_tpu_edge_case_test.sh 用于验证 TPU 环境下 KV 联合（disaggregation）的正确性与边界条件
- 适用场景：这些脚本通常在 TPU 多实例或多节点环境下执行，验证 KV 存储与分发逻辑在 TPU 上的行为一致性

```mermaid
sequenceDiagram
participant Runner as "测试运行器"
participant Script1 as "run_tpu_disagg_accuracy_test.sh"
participant Script2 as "run_tpu_edge_case_test.sh"
Runner->>Script1 : 执行准确性测试
Script1-->>Runner : 返回测试结果
Runner->>Script2 : 执行边界用例测试
Script2-->>Runner : 返回测试结果
```

**图示来源**
- [tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh)
- [tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh)

**章节来源**
- [tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh)
- [tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh)

### 组件三：目标设备与编译控制
- 环境变量：VLLM_TARGET_DEVICE=tpu 会触发 setup.py 中对编译参数的注入，使构建产物适配 TPU 平台
- 平台判定：setup.py 中包含对不同平台的判定逻辑，确保在 TPU 环境下启用正确的后端与内核

```mermaid
flowchart TD
A["读取环境变量 VLLM_TARGET_DEVICE"] --> B{"是否为 tpu？"}
B --> |是| C["注入编译宏：-DVLLM_TARGET_DEVICE=tpu"]
B --> |否| D["根据平台选择其他目标cuda/cpu/rocm/xpu"]
C --> E["继续后续构建步骤"]
D --> E
```

**图示来源**
- [setup.py:39-151](file://setup.py#L39-L151)

**章节来源**
- [setup.py:39-151](file://setup.py#L39-L151)

## 依赖关系分析
- 运行时依赖：XLA Nightly 基础镜像提供 JAX/TPU 运行时能力
- 构建依赖：cmake、wheel、setuptools、packaging 等保证源码构建与打包
- 推理与分布式：nixl、tpu-inference 为 TPU 推理与分布式通信提供支撑
- 测试依赖：Ray 作为分布式运行时，配合测试脚本验证 TPU 行为

```mermaid
graph LR
Runtime["XLA Nightly 基础镜像"] --> Build["cmake/wheel/setuptools/packaging"]
Build --> PyDeps["requirements/tpu.txt"]
PyDeps --> TPUInference["tpu-inference"]
PyDeps --> Nixl["nixl"]
PyDeps --> Ray["ray[default,data]"]
PyDeps --> VLLM["vLLM 源码安装"]
VLLM --> Tests["run_tpu_disagg_accuracy_test.sh / run_tpu_edge_case_test.sh"]
```

**图示来源**
- [docker/Dockerfile.tpu:1-37](file://docker/Dockerfile.tpu#L1-L37)
- [requirements/tpu.txt:1-15](file://requirements/tpu.txt#L1-L15)
- [tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh)
- [tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh)

**章节来源**
- [docker/Dockerfile.tpu:1-37](file://docker/Dockerfile.tpu#L1-L37)
- [requirements/tpu.txt:1-15](file://requirements/tpu.txt#L1-L15)

## 性能考虑
- 本仓库未提供专门的 TPU 性能基准脚本或内核调优配置，建议结合官方 Cloud TPU 性能最佳实践进行调优
- 在 TPU 上进行推理时，优先使用官方提供的 XLA Nightly 基础镜像以获得稳定的运行时与编译器支持
- 对于 KV 联合（disaggregation）场景，可通过测试脚本验证正确性，再结合业务负载进行吞吐与延迟评估

[本节为通用指导，不直接分析具体文件，故无“章节来源”]

## 故障排查指南
- 环境变量未生效：确认 VLLM_TARGET_DEVICE 是否设置为 tpu，且在构建前已导出
- 依赖冲突：Dockerfile.tpu 在安装前会卸载 torch/torch_xla，避免版本冲突；若本地环境存在旧版本，请清理后再试
- 分布式测试失败：检查 run_tpu_disagg_accuracy_test.sh 与 run_tpu_edge_case_test.sh 的执行上下文与网络连通性
- 文档与设计图：如需参考 TPU 设计思路，可查看 docs/assets/design/tpu/most_model_len.png

**章节来源**
- [docker/Dockerfile.tpu:23-31](file://docker/Dockerfile.tpu#L23-L31)
- [setup.py:39-151](file://setup.py#L39-L151)
- [tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_disagg_accuracy_test.sh)
- [tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh](file://tests/v1/kv_connector/nixl_integration/run_tpu_edge_case_test.sh)
- [docs/assets/design/tpu/most_model_len.png](file://docs/assets/design/tpu/most_model_len.png)

## 结论
本仓库提供了在 TPU 平台上运行 vLLM 的基础支撑：通过 Dockerfile.tpu 提供统一的运行时环境，requirements/tpu.txt 明确 Python 依赖，setup.py 以 VLLM_TARGET_DEVICE=tpu 控制编译目标，测试脚本覆盖了 TPU 环境下的 KV 联合场景。建议结合官方 Cloud TPU 最佳实践进行进一步的性能调优与稳定性验证。

[本节为总结性内容，不直接分析具体文件，故无“章节来源”]

## 附录
- 工具入口：tools/vllm-tpu 当前为空或占位，未来可用于 TPU 相关工具链集成
- 快速参考：README.md 明确指出 vLLM 支持 TPU 平台，便于快速定位平台支持范围

**章节来源**
- [tools/vllm-tpu](file://tools/vllm-tpu)
- [README.md:46](file://README.md#L46)