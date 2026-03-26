# NVIDIA CUDA 支持

<cite>
**本文引用的文件**
- [README.md](file://README.md)
- [setup.py](file://setup.py)
- [pyproject.toml](file://pyproject.toml)
- [requirements/cuda.txt](file://requirements/cuda.txt)
- [docs/configuration/engine_args.md](file://docs/configuration/engine_args.md)
- [docs/configuration/env_vars.md](file://docs/configuration/env_vars.md)
- [docs/design/cuda_graphs.md](file://docs/design/cuda_graphs.md)
- [docs/serving/distributed_troubleshooting.md](file://docs/serving/distributed_troubleshooting.md)
- [docs/getting_started/installation/README.md](file://docs/getting_started/installation/README.md)
- [vllm/envs.py](file://vllm/envs.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件面向在 NVIDIA CUDA 平台上部署与配置 vLLM 的用户，系统性梳理 CUDA 版本与驱动要求、cuDNN 与 NCCL 设置、不同 GPU 架构支持与性能特性、安装方式（从源码编译与使用预构建轮子包）、CUDA 图优化、内存管理策略、性能调优技巧、多 GPU 与 NVLink 分布式推理配置，以及常见问题排查方法。内容基于仓库中的安装文档、设计文档、环境变量定义与构建脚本进行归纳总结，并辅以可视化图示帮助理解。

## 项目结构
围绕 NVIDIA CUDA 支持的关键文件与目录如下：
- 安装与平台支持：docs/getting_started/installation/README.md、requirements/cuda.txt、setup.py、pyproject.toml
- CUDA 图与编译：docs/design/cuda_graphs.md
- 环境变量与引擎参数：docs/configuration/env_vars.md、docs/configuration/engine_args.md、vllm/envs.py
- 分布式与 NVLink：docs/serving/distributed_troubleshooting.md
- 快速概览：README.md

```mermaid
graph TB
A["安装与平台支持<br/>docs/getting_started/installation/README.md"] --> B["CUDA 依赖清单<br/>requirements/cuda.txt"]
A --> C["构建与检测逻辑<br/>setup.py"]
C --> D["PyTorch 版本锁定<br/>pyproject.toml"]
E["CUDA 图设计<br/>docs/design/cuda_graphs.md"] --> F["运行时模式与调度<br/>vllm/envs.py"]
G["环境变量与引擎参数<br/>docs/configuration/env_vars.md<br/>docs/configuration/engine_args.md"] --> F
H["分布式与 NVLink 故障排查<br/>docs/serving/distributed_troubleshooting.md"] --> F
```

**图表来源**
- [docs/getting_started/installation/README.md:1-22](file://docs/getting_started/installation/README.md#L1-L22)
- [requirements/cuda.txt:1-20](file://requirements/cuda.txt#L1-L20)
- [setup.py:1-120](file://setup.py#L1-L120)
- [pyproject.toml:1-175](file://pyproject.toml#L1-L175)
- [docs/design/cuda_graphs.md:1-238](file://docs/design/cuda_graphs.md#L1-L238)
- [docs/configuration/env_vars.md:1-13](file://docs/configuration/env_vars.md#L1-L13)
- [docs/configuration/engine_args.md:1-23](file://docs/configuration/engine_args.md#L1-L23)
- [docs/serving/distributed_troubleshooting.md:1-17](file://docs/serving/distributed_troubleshooting.md#L1-L17)

**章节来源**
- [docs/getting_started/installation/README.md:1-22](file://docs/getting_started/installation/README.md#L1-L22)
- [requirements/cuda.txt:1-20](file://requirements/cuda.txt#L1-L20)
- [setup.py:1-120](file://setup.py#L1-L120)
- [pyproject.toml:1-175](file://pyproject.toml#L1-L175)

## 核心组件
- CUDA 版本与驱动要求
  - 通过构建脚本可检测并使用系统中 nvcc 与 CUDA_HOME，确保与 PyTorch CUDA 版本匹配。
  - 依赖文件中锁定 PyTorch 与相关 CUDA 生态版本，保证兼容性。
- cuDNN 与 NCCL 设置
  - 依赖清单中包含 cuDNN 前端版本范围限制，NCCL 相关配置建议通过环境变量在集群启动脚本中统一设置。
- 安装方式
  - 支持 pip 安装与从源码编译；源码编译通过 CMake 与 Ninja，自动选择 nvcc 路径。
- CUDA 图优化
  - 提供多种 cudagraph_mode（NONE、PIECEWISE、FULL、FULL_DECODE_ONLY、FULL_AND_PIECEWISE），按批类型与后端能力动态调度。
- 内存管理与 KV 缓存
  - 文档强调 PagedAttention 与前缀缓存等机制，有助于降低显存占用与提升吞吐。
- 多 GPU 与 NVLink
  - 分布式部署需验证节点间 GPU 通信，合理设置 NCCL 网络接口与 IP 绑定，避免资源请求不满足导致的调度失败。

**章节来源**
- [setup.py:108-212](file://setup.py#L108-L212)
- [requirements/cuda.txt:6-20](file://requirements/cuda.txt#L6-L20)
- [docs/design/cuda_graphs.md:37-58](file://docs/design/cuda_graphs.md#L37-L58)
- [docs/serving/distributed_troubleshooting.md:5-16](file://docs/serving/distributed_troubleshooting.md#L5-L16)

## 架构总览
下图展示 vLLM 在 NVIDIA CUDA 平台上的关键组件与交互关系，涵盖安装、构建、运行时 CUDA 图调度与分布式通信配置。

```mermaid
graph TB
subgraph "安装与构建"
Inst["安装说明<br/>docs/getting_started/installation/README.md"]
Req["CUDA 依赖<br/>requirements/cuda.txt"]
CMake["CMake/Ninja 构建<br/>setup.py"]
Torch["PyTorch 版本锁定<br/>pyproject.toml"]
end
subgraph "运行时"
CG["CUDA 图模式与调度<br/>docs/design/cuda_graphs.md"]
Env["环境变量与引擎参数<br/>docs/configuration/env_vars.md<br/>docs/configuration/engine_args.md"]
EnvsPy["环境变量定义<br/>vllm/envs.py"]
end
subgraph "分布式"
Dist["分布式故障排查<br/>docs/serving/distributed_troubleshooting.md"]
end
Inst --> Req --> CMake --> Torch
CMake --> CG
Env --> EnvsPy
CG --> EnvsPy
Dist --> EnvsPy
```

**图表来源**
- [docs/getting_started/installation/README.md:1-22](file://docs/getting_started/installation/README.md#L1-L22)
- [requirements/cuda.txt:1-20](file://requirements/cuda.txt#L1-L20)
- [setup.py:108-212](file://setup.py#L108-L212)
- [pyproject.toml:1-175](file://pyproject.toml#L1-L175)
- [docs/design/cuda_graphs.md:1-238](file://docs/design/cuda_graphs.md#L1-L238)
- [docs/configuration/env_vars.md:1-13](file://docs/configuration/env_vars.md#L1-L13)
- [docs/configuration/engine_args.md:1-23](file://docs/configuration/engine_args.md#L1-L23)
- [docs/serving/distributed_troubleshooting.md:1-17](file://docs/serving/distributed_troubleshooting.md#L1-L17)

## 详细组件分析

### CUDA 版本与驱动要求
- 自动检测与路径绑定
  - 构建脚本会根据 CUDA_HOME 与 nvcc 输出解析 CUDA 版本，并在 CMake 中指定 nvcc 路径，确保编译器与驱动栈一致。
- PyTorch 与 CUDA 生态版本锁定
  - 通过 requirements/cuda.txt 与 pyproject.toml 锁定 torch、torchaudio、torchvision 与 FlashInfer、cuDNN 前端版本，避免版本漂移导致的兼容性问题。

```mermaid
flowchart TD
Start(["开始"]) --> Detect["检测 CUDA_HOME 与 nvcc"]
Detect --> Parse["解析 CUDA 版本"]
Parse --> SetArgs["设置 CMake CUDA 编译器路径"]
SetArgs --> LockTorch["锁定 PyTorch/CUDA 生态版本"]
LockTorch --> Build["执行 CMake/Ninja 构建"]
Build --> End(["结束"])
```

**图表来源**
- [setup.py:108-212](file://setup.py#L108-L212)
- [requirements/cuda.txt:6-20](file://requirements/cuda.txt#L6-L20)
- [pyproject.toml:9-12](file://pyproject.toml#L9-L12)

**章节来源**
- [setup.py:108-212](file://setup.py#L108-L212)
- [requirements/cuda.txt:6-20](file://requirements/cuda.txt#L6-L20)
- [pyproject.toml:9-12](file://pyproject.toml#L9-L12)

### cuDNN 与 NCCL 设置
- cuDNN
  - 依赖清单对 nvidia-cudnn-frontend 设定版本范围，避免破坏性变更影响运行时行为。
- NCCL
  - 分布式故障排查文档建议在集群启动脚本中设置 NCCL 网络接口等环境变量，确保跨节点 GPU 通信正常。

```mermaid
flowchart TD
A["集群启动"] --> B["设置 NCCL 环境变量<br/>如 NCCL_SOCKET_IFNAME"]
B --> C["验证节点间 GPU 通信"]
C --> D{"通信是否成功？"}
D --> |是| E["继续分布式推理"]
D --> |否| F["检查网络与 IP 绑定"]
```

**图表来源**
- [docs/serving/distributed_troubleshooting.md:5-16](file://docs/serving/distributed_troubleshooting.md#L5-L16)

**章节来源**
- [requirements/cuda.txt:13-15](file://requirements/cuda.txt#L13-L15)
- [docs/serving/distributed_troubleshooting.md:5-16](file://docs/serving/distributed_troubleshooting.md#L5-L16)

### 安装方式：从源码编译与使用预构建轮子包
- 从源码编译
  - 使用 CMake 与 Ninja，自动定位 nvcc 并传递编译线程数与缓存工具链，支持 sccache/ccache/ninja。
- 预构建轮子包
  - 支持从官方夜间版仓库或本地 wheel 源下载，自动检测 CUDA 主版本并映射到对应变体（如 cu129、cu130）。

```mermaid
sequenceDiagram
participant Dev as "开发者"
participant CMake as "CMake/Ninja"
participant Torch as "PyTorch/CUDA"
participant Wheel as "预构建轮子"
Dev->>CMake : 配置构建参数
CMake->>Torch : 解析 CUDA 版本与 nvcc 路径
CMake-->>Dev : 生成并编译扩展
Dev->>Wheel : 选择预构建轮子或下载
Wheel-->>Dev : 提取二进制库与脚本
```

**图表来源**
- [setup.py:108-212](file://setup.py#L108-L212)
- [setup.py:364-571](file://setup.py#L364-L571)

**章节来源**
- [setup.py:108-212](file://setup.py#L108-L212)
- [setup.py:364-571](file://setup.py#L364-L571)

### CUDA 图优化与运行时调度
- 模式与兼容性
  - 支持 NONE、PIECEWISE、FULL、FULL_DECODE_ONLY、FULL_AND_PIECEWISE 五种模式；不同注意力后端对 CUDA 图支持程度不同，系统会自动降级到可用模式。
- 动态调度
  - 通过批描述符（批大小、token 数、是否均匀、是否含 LoRA）决定运行时模式与缓存键，实现预填充/混合批与纯解码批的分别捕获与复用。

```mermaid
classDiagram
class CUDAGraphMode {
+NONE
+PIECEWISE
+FULL
+FULL_DECODE_ONLY
+FULL_AND_PIECEWISE
}
class CudagraphDispatcher {
+initialize_cudagraph_keys()
+dispatch(batch_descriptor)
}
class CUDAGraphWrapper {
+capture_or_replay()
}
class BatchDescriptor {
+num_tokens
+num_reqs
+uniform
+has_lora
}
CudagraphDispatcher --> CUDAGraphMode : "选择模式"
CudagraphDispatcher --> BatchDescriptor : "生成调度键"
CUDAGraphWrapper --> CUDAGraphMode : "绑定模式"
```

**图表来源**
- [docs/design/cuda_graphs.md:37-142](file://docs/design/cuda_graphs.md#L37-L142)

**章节来源**
- [docs/design/cuda_graphs.md:37-142](file://docs/design/cuda_graphs.md#L37-L142)

### 内存管理策略与性能调优
- KV 缓存与前缀缓存
  - 文档强调 PagedAttention 与前缀缓存对显存占用与吞吐的影响，建议结合模型规模与批特征进行参数调优。
- 量化与内核优化
  - 依赖 FlashInfer、FlashAttention、Cutlass 等加速库，配合量化（GPTQ、AWQ、FP8 等）进一步降低显存与提升吞吐。

**章节来源**
- [README.md:28-48](file://README.md#L28-L48)

### 多 GPU 配置、NVLink 与分布式推理
- 节点间通信验证
  - 启动 Ray 集群后验证跨节点 GPU 通信；必要时设置 NCCL 网络接口与 IP 绑定，确保所有节点一致。
- 资源请求与 IP 绑定
  - 当出现“无可用节点类型满足资源请求”错误时，检查各节点 IP 与 VLLM_HOST_IP 设置一致性。

```mermaid
sequenceDiagram
participant Admin as "管理员"
participant Ray as "Ray 集群"
participant NCCL as "NCCL"
participant Nodes as "计算节点"
Admin->>Ray : 启动集群
Admin->>Nodes : 设置 NCCL 环境变量与 VLLM_HOST_IP
Admin->>Ray : 验证 GPU 通信
Ray-->>Admin : 通信状态
Admin->>Nodes : 若失败，调整网络/IP
```

**图表来源**
- [docs/serving/distributed_troubleshooting.md:5-16](file://docs/serving/distributed_troubleshooting.md#L5-L16)

**章节来源**
- [docs/serving/distributed_troubleshooting.md:5-16](file://docs/serving/distributed_troubleshooting.md#L5-L16)

## 依赖关系分析
- 版本耦合
  - torch 与 torchvision、torchaudio、FlashInfer、cuDNN 前端存在强耦合，需保持版本范围一致。
- 构建工具链
  - CMake 与 Ninja 作为构建后端，sccache/ccache 可加速重复编译；nvcc 线程数受 NVCC_THREADS 控制。

```mermaid
graph TB
Torch["torch==2.10.0"] --> FA["flashinfer-python==0.6.6"]
Torch --> TV["torchvision==0.25.0"]
FA --> CUDNN["nvidia-cudnn-frontend>=1.13.0,<1.19.0"]
Build["CMake/Ninja"] --> NVCC["nvcc (CUDA_HOME/bin/nvcc)"]
Build --> Cache["sccache/ccache"]
```

**图表来源**
- [requirements/cuda.txt:7-15](file://requirements/cuda.txt#L7-L15)
- [setup.py:108-212](file://setup.py#L108-L212)

**章节来源**
- [requirements/cuda.txt:7-15](file://requirements/cuda.txt#L7-L15)
- [setup.py:108-212](file://setup.py#L108-L212)

## 性能考量
- CUDA 图模式选择
  - 对于 FlashAttention 3 等全批型后端，FULL 模式通常更优；对于仅支持均匀解码的后端，优先考虑 FULL_DECODE_ONLY 或 FULL_AND_PIECEWISE。
- 批类型与捕获策略
  - 预填充/混合批与纯解码批分别捕获，可减少首 token 冷启动开销并提升稳定吞吐。
- 编译与图分区
  - 注意某些融合/并行化 Pass 与分段编译的兼容性，必要时采用整图分区以换取更佳性能。

**章节来源**
- [docs/design/cuda_graphs.md:150-191](file://docs/design/cuda_graphs.md#L150-L191)
- [docs/design/cuda_graphs.md:225-230](file://docs/design/cuda_graphs.md#L225-L230)

## 故障排查指南
- 通用排查
  - 参考使用文档中的故障排查页面，定位常见问题。
- 分布式部署
  - 验证跨节点 GPU 通信，设置 NCCL 网络接口与 IP 绑定；若资源请求无法满足，检查 VLLM_HOST_IP 与节点 IP 一致性。
- 环境变量与服务端口
  - 注意 VLLM_PORT/VLLM_HOST_IP 用于 vLLM 内部用途，非 API 服务器监听地址；Kubernetes 用户需避免服务名与环境变量冲突。

**章节来源**
- [docs/serving/distributed_troubleshooting.md:1-16](file://docs/serving/distributed_troubleshooting.md#L1-L16)
- [docs/configuration/env_vars.md:5-12](file://docs/configuration/env_vars.md#L5-L12)

## 结论
vLLM 在 NVIDIA CUDA 平台上提供了完善的安装、构建与运行时优化能力。通过严格的版本锁定、灵活的 CUDA 图调度与分布式通信配置，可在不同 GPU 架构与多卡场景下获得稳定的高吞吐表现。建议在生产环境中遵循本文档的安装与调优建议，并结合实际工作负载选择合适的 CUDA 图模式与批处理策略。

## 附录
- 快速参考
  - 安装：pip 安装或从源码编译；预构建轮子包自动检测 CUDA 变体。
  - CUDA 图：根据注意力后端能力与批类型选择 cudagraph_mode。
  - 分布式：统一设置 NCCL 环境变量与节点 IP，验证 GPU 通信。
  - 环境变量：区分 vLLM 内部使用与 API 服务器监听参数。

**章节来源**
- [docs/getting_started/installation/README.md:1-22](file://docs/getting_started/installation/README.md#L1-L22)
- [docs/design/cuda_graphs.md:37-58](file://docs/design/cuda_graphs.md#L37-L58)
- [docs/serving/distributed_troubleshooting.md:5-16](file://docs/serving/distributed_troubleshooting.md#L5-L16)
- [docs/configuration/env_vars.md:5-12](file://docs/configuration/env_vars.md#L5-L12)