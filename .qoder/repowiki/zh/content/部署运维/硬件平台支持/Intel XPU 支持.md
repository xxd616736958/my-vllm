# Intel XPU 支持

<cite>
**本文档引用的文件**
- [requirements/xpu.txt](file://requirements/xpu.txt)
- [docker/Dockerfile.xpu](file://docker/Dockerfile.xpu)
- [vllm/platforms/xpu.py](file://vllm/platforms/xpu.py)
- [vllm/_xpu_ops.py](file://vllm/_xpu_ops.py)
- [vllm/distributed/device_communicators/xpu_communicator.py](file://vllm/distributed/device_communicators/xpu_communicator.py)
- [vllm/lora/ops/xpu_ops/lora_ops.py](file://vllm/lora/ops/xpu_ops/lora_ops.py)
- [vllm/model_executor/kernels/linear/mixed_precision/xpu.py](file://vllm/model_executor/kernels/linear/mixed_precision/xpu.py)
- [vllm/model_executor/kernels/linear/scaled_mm/xpu.py](file://vllm/model_executor/kernels/linear/scaled_mm/xpu.py)
- [vllm/model_executor/layers/fused_moe/xpu_fused_moe.py](file://vllm/model_executor/layers/fused_moe/xpu_fused_moe.py)
- [vllm/v1/attention/backends/mla/xpu_mla_sparse.py](file://vllm/v1/attention/backends/mla/xpu_mla_sparse.py)
- [vllm/v1/worker/xpu_worker.py](file://vllm/v1/worker/xpu_worker.py)
- [vllm/v1/worker/xpu_model_runner.py](file://vllm/v1/worker/xpu_model_runner.py)
- [tests/kernels/attention/test_xpu_mla_sparse.py](file://tests/kernels/attention/test_xpu_mla_sparse.py)
- [tests/lora/test_punica_xpu_ops.py](file://tests/lora/test_punica_xpu_ops.py)
- [tests/v1/kv_connector/nixl_integration/run_xpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_xpu_disagg_accuracy_test.sh)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构概览](#架构概览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考虑](#性能考虑)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件面向在 Intel XPU 平台上部署和使用 vLLM 的工程师与研究人员，系统性地介绍 XPU 硬件支持、运行时环境、内核优化、内存管理、异构计算实现以及多设备配置与性能调优策略。内容基于仓库中已实现的 XPU 平台适配代码，涵盖从安装到生产部署的关键路径。

## 项目结构
围绕 XPU 支持的相关代码主要分布在以下模块：
- 平台适配层：负责设备能力检测、后端选择、通信后端等
- 运行时与工作器：负责设备初始化、分布式环境、模型执行
- 注意力与 MoE 后端：针对 XPU 的 MLA Sparse、混合精度线性层等
- 量化与 LoRA：XPU 专用的量化内核与 LoRA 扩展
- 分布式通信：基于 XCCL 的设备通信器
- 安装与容器化：OneAPI、SYCL、UMD、oneCCL 等依赖的安装流程

```mermaid
graph TB
subgraph "平台适配"
P1["vllm/platforms/xpu.py"]
P2["vllm/_xpu_ops.py"]
end
subgraph "运行时与工作器"
W1["vllm/v1/worker/xpu_worker.py"]
W2["vllm/v1/worker/xpu_model_runner.py"]
end
subgraph "注意力与MoE"
A1["vllm/v1/attention/backends/mla/xpu_mla_sparse.py"]
M1["vllm/model_executor/layers/fused_moe/xpu_fused_moe.py"]
end
subgraph "量化与LoRA"
Q1["vllm/model_executor/kernels/linear/mixed_precision/xpu.py"]
Q2["vllm/model_executor/kernels/linear/scaled_mm/xpu.py"]
L1["vllm/lora/ops/xpu_ops/lora_ops.py"]
end
subgraph "分布式通信"
C1["vllm/distributed/device_communicators/xpu_communicator.py"]
end
subgraph "安装与容器"
R1["requirements/xpu.txt"]
D1["docker/Dockerfile.xpu"]
end
P1 --> W1
W1 --> W2
P1 --> A1
P1 --> M1
P1 --> Q1
P1 --> Q2
P1 --> L1
P1 --> C1
R1 --> D1
```

**图表来源**
- [vllm/platforms/xpu.py:30-321](file://vllm/platforms/xpu.py#L30-L321)
- [vllm/v1/worker/xpu_worker.py:25-119](file://vllm/v1/worker/xpu_worker.py#L25-L119)
- [vllm/v1/worker/xpu_model_runner.py:22-66](file://vllm/v1/worker/xpu_model_runner.py#L22-L66)
- [vllm/v1/attention/backends/mla/xpu_mla_sparse.py:36-259](file://vllm/v1/attention/backends/mla/xpu_mla_sparse.py#L36-L259)
- [vllm/model_executor/layers/fused_moe/xpu_fused_moe.py:26-158](file://vllm/model_executor/layers/fused_moe/xpu_fused_moe.py#L26-L158)
- [vllm/model_executor/kernels/linear/mixed_precision/xpu.py:16-89](file://vllm/model_executor/kernels/linear/mixed_precision/xpu.py#L16-L89)
- [vllm/model_executor/kernels/linear/scaled_mm/xpu.py:15-60](file://vllm/model_executor/kernels/linear/scaled_mm/xpu.py#L15-L60)
- [vllm/lora/ops/xpu_ops/lora_ops.py:11-55](file://vllm/lora/ops/xpu_ops/lora_ops.py#L11-L55)
- [vllm/distributed/device_communicators/xpu_communicator.py:16-258](file://vllm/distributed/device_communicators/xpu_communicator.py#L16-L258)
- [requirements/xpu.txt:1-19](file://requirements/xpu.txt#L1-L19)
- [docker/Dockerfile.xpu:1-180](file://docker/Dockerfile.xpu#L1-L180)

**章节来源**
- [vllm/platforms/xpu.py:30-321](file://vllm/platforms/xpu.py#L30-L321)
- [docker/Dockerfile.xpu:1-180](file://docker/Dockerfile.xpu#L1-L180)

## 核心组件
- XPU 平台类：统一管理设备能力、注意力后端选择、图模式、内存布局、通信后端等
- XPU 运行时与工作器：负责设备初始化、随机种子设置、内存快照、工作空间管理、模型执行器选择
- XPU 模型执行器：通过替换 CUDA API 为 XPU 对应 API，实现统一的执行路径
- XPU 注意力与 MoE：提供 MLA Sparse 后端、Fused MoE 实现
- XPU 量化与 LoRA：混合精度 wNa16、FP8 Scaled MM、LoRA BGMV 扩展
- XPU 分布式通信：基于 XCCL 的 All2All、ReduceScatter、AllGather 等实现
- 安装与依赖：OneAPI、SYCL、UMD、oneCCL、PyTorch XPU、vllm_xpu_kernels

**章节来源**
- [vllm/platforms/xpu.py:30-321](file://vllm/platforms/xpu.py#L30-L321)
- [vllm/v1/worker/xpu_worker.py:25-119](file://vllm/v1/worker/xpu_worker.py#L25-L119)
- [vllm/v1/worker/xpu_model_runner.py:22-66](file://vllm/v1/worker/xpu_model_runner.py#L22-L66)
- [vllm/v1/attention/backends/mla/xpu_mla_sparse.py:36-259](file://vllm/v1/attention/backends/mla/xpu_mla_sparse.py#L36-L259)
- [vllm/model_executor/layers/fused_moe/xpu_fused_moe.py:26-158](file://vllm/model_executor/layers/fused_moe/xpu_fused_moe.py#L26-L158)
- [vllm/model_executor/kernels/linear/mixed_precision/xpu.py:16-89](file://vllm/model_executor/kernels/linear/mixed_precision/xpu.py#L16-L89)
- [vllm/model_executor/kernels/linear/scaled_mm/xpu.py:15-60](file://vllm/model_executor/kernels/linear/scaled_mm/xpu.py#L15-L60)
- [vllm/lora/ops/xpu_ops/lora_ops.py:11-55](file://vllm/lora/ops/xpu_ops/lora_ops.py#L11-L55)
- [vllm/distributed/device_communicators/xpu_communicator.py:16-258](file://vllm/distributed/device_communicators/xpu_communicator.py#L16-L258)
- [requirements/xpu.txt:1-19](file://requirements/xpu.txt#L1-L19)

## 架构概览
下图展示了 XPU 平台在 vLLM 中的整体架构：平台适配层决定注意力后端与图模式；工作器负责设备初始化与分布式环境；执行器桥接 CUDA API 到 XPU；内核与通信器提供底层加速与数据传输。

```mermaid
graph TB
subgraph "平台适配层"
XPU["XPUPlatform<br/>设备能力/后端选择/图模式"]
Ops["_xpu_ops<br/>自定义算子注册"]
end
subgraph "运行时"
Worker["XPUWorker<br/>设备初始化/分布式/内存快照"]
Runner["XPUModelRunner/V2<br/>CUDA API 替换为 XPU"]
end
subgraph "内核与后端"
Attn["MLA Sparse 后端"]
MoE["XPU Fused MoE"]
Quant["混合精度/FP8 Scaled MM"]
Lora["LoRA BGMV 扩展"]
end
subgraph "通信"
Comm["XpuCommunicator<br/>XCCL All2All/ReduceScatter/AllGather"]
end
subgraph "安装"
Req["requirements/xpu.txt"]
Dock["Dockerfile.xpu<br/>OneAPI/SYCL/UMD/oneCCL"]
end
XPU --> Worker
Worker --> Runner
XPU --> Attn
XPU --> MoE
XPU --> Quant
XPU --> Lora
XPU --> Comm
Req --> Dock
```

**图表来源**
- [vllm/platforms/xpu.py:30-321](file://vllm/platforms/xpu.py#L30-L321)
- [vllm/_xpu_ops.py:89-456](file://vllm/_xpu_ops.py#L89-L456)
- [vllm/v1/worker/xpu_worker.py:25-119](file://vllm/v1/worker/xpu_worker.py#L25-L119)
- [vllm/v1/worker/xpu_model_runner.py:22-66](file://vllm/v1/worker/xpu_model_runner.py#L22-L66)
- [vllm/v1/attention/backends/mla/xpu_mla_sparse.py:36-259](file://vllm/v1/attention/backends/mla/xpu_mla_sparse.py#L36-L259)
- [vllm/model_executor/layers/fused_moe/xpu_fused_moe.py:26-158](file://vllm/model_executor/layers/fused_moe/xpu_fused_moe.py#L26-L158)
- [vllm/model_executor/kernels/linear/mixed_precision/xpu.py:16-89](file://vllm/model_executor/kernels/linear/mixed_precision/xpu.py#L16-L89)
- [vllm/model_executor/kernels/linear/scaled_mm/xpu.py:15-60](file://vllm/model_executor/kernels/linear/scaled_mm/xpu.py#L15-L60)
- [vllm/lora/ops/xpu_ops/lora_ops.py:11-55](file://vllm/lora/ops/xpu_ops/lora_ops.py#L11-L55)
- [vllm/distributed/device_communicators/xpu_communicator.py:16-258](file://vllm/distributed/device_communicators/xpu_communicator.py#L16-L258)
- [requirements/xpu.txt:1-19](file://requirements/xpu.txt#L1-L19)
- [docker/Dockerfile.xpu:1-180](file://docker/Dockerfile.xpu#L1-L180)

## 详细组件分析

### XPU 平台适配（XPUPlatform）
- 设备与后端选择：根据 dtype、是否使用 MLA/Sparse 自动选择注意力后端，强制 KV Cache 布局为 NHD
- 图模式与编译：在不支持 XPU Graph 或 DP/TP 场景下自动降级为 PIECEWISE 或关闭图模式
- 分布式通信：默认使用 XCCL，提供 XpuCommunicator
- 内存与缓存：设置块大小、pin memory 可用、查询峰值内存
- LoRA 包装器：可切换到 Triton 或 XPU 路径
- 设备能力：返回 None 以避免与 CUDA 能力格式冲突

```mermaid
classDiagram
class XPUPlatform {
+device_name : str
+device_type : str
+dispatch_key : str
+ray_device_key : str
+dist_backend : str
+device_control_env_var : str
+get_attn_backend_cls()
+set_device()
+get_device_total_memory()
+check_and_update_config()
+get_device_communicator_cls()
+support_static_graph_mode()
+is_pin_memory_available()
+fp8_dtype()
+get_device_communicator_cls()
}
```

**图表来源**
- [vllm/platforms/xpu.py:30-321](file://vllm/platforms/xpu.py#L30-L321)

**章节来源**
- [vllm/platforms/xpu.py:30-321](file://vllm/platforms/xpu.py#L30-L321)

### XPU 运行时与工作器（XPUWorker/XPUModelRunner）
- 设备初始化：设置 XPU 设备索引、检查 dtype 兼容性、清理缓存、记录初始内存快照
- 分布式环境：配置 oneCCL 传输与本地世界大小，进行全局 all_reduce 预热
- 模型执行器：通过上下文替换 CUDA API 为 XPU 对应 API，支持图模式
- Profiler：启用 Torch Profiler 并指定活动类型为 CPU+XPU

```mermaid
sequenceDiagram
participant W as "XPUWorker"
participant T as "PyTorch XPU"
participant R as "XPUModelRunner"
participant C as "XCCL"
W->>T : 设置设备索引/清理缓存
W->>C : 初始化分布式环境
C-->>W : all_reduce 预热
W->>R : 构造模型执行器
R->>T : 替换 CUDA API 为 XPU API
R-->>W : 返回执行器实例
```

**图表来源**
- [vllm/v1/worker/xpu_worker.py:55-119](file://vllm/v1/worker/xpu_worker.py#L55-L119)
- [vllm/v1/worker/xpu_model_runner.py:48-66](file://vllm/v1/worker/xpu_model_runner.py#L48-L66)

**章节来源**
- [vllm/v1/worker/xpu_worker.py:25-119](file://vllm/v1/worker/xpu_worker.py#L25-L119)
- [vllm/v1/worker/xpu_model_runner.py:22-66](file://vllm/v1/worker/xpu_model_runner.py#L22-L66)

### XPU 注意力与 MoE（MLA Sparse、Fused MoE）
- MLA Sparse 后端：针对 XPU 的稀疏注意力实现，支持 BF16 KV 缓存，提供元数据构建与前向接口
- Fused MoE：在 XPU 上实现专家并行的 MoE 计算，支持静态/动态 FP8 权重量化

```mermaid
flowchart TD
Start(["进入注意力后端选择"]) --> CheckSparse{"是否使用稀疏?"}
CheckSparse --> |是| UseSparse["选择 XPU_MLA_SPARSE 后端"]
CheckSparse --> |否| CheckMLA{"是否使用 MLA?"}
CheckMLA --> |是| UseTriton["选择 Triton MLA 后端"]
CheckMLA --> |否| CheckFloat32{"是否为 float32?"}
CheckFloat32 --> |是| UseTriton2["回退到 Triton Attention"]
CheckFloat32 --> |否| UseFA["选择 Flash Attention 后端"]
UseSparse --> End(["完成"])
UseTriton --> End
UseTriton2 --> End
UseFA --> End
```

**图表来源**
- [vllm/platforms/xpu.py:48-88](file://vllm/platforms/xpu.py#L48-L88)
- [vllm/v1/attention/backends/mla/xpu_mla_sparse.py:36-259](file://vllm/v1/attention/backends/mla/xpu_mla_sparse.py#L36-L259)
- [vllm/model_executor/layers/fused_moe/xpu_fused_moe.py:26-158](file://vllm/model_executor/layers/fused_moe/xpu_fused_moe.py#L26-L158)

**章节来源**
- [vllm/v1/attention/backends/mla/xpu_mla_sparse.py:36-259](file://vllm/v1/attention/backends/mla/xpu_mla_sparse.py#L36-L259)
- [vllm/model_executor/layers/fused_moe/xpu_fused_moe.py:26-158](file://vllm/model_executor/layers/fused_moe/xpu_fused_moe.py#L26-L158)

### XPU 量化与 LoRA 内核
- 混合精度 wNa16：限制组大小与分区维度必须为 32 的倍数，处理权重缩放与零点
- FP8 Scaled MM：仅支持 FP8 权重量化，调用 XPU FP8 GEMM 算子
- LoRA BGMV：提供 shrink/expand/slice 三种扩展，调用 XPU BGMV 算子

```mermaid
classDiagram
class XPUwNa16LinearKernel {
+can_implement()
+process_weights_after_loading()
+apply_weights()
}
class XPUFP8ScaledMMLinearKernel {
+is_supported()
+can_implement()
+apply_weights()
}
class XPU_LoRA_Ops {
+bgmv_shrink()
+bgmv_expand()
+bgmv_expand_slice()
}
XPUwNa16LinearKernel --> "_xpu_C.int4_gemm_w4a16"
XPUFP8ScaledMMLinearKernel --> "_xpu_C.fp8_gemm_w8a16"
```

**图表来源**
- [vllm/model_executor/kernels/linear/mixed_precision/xpu.py:16-89](file://vllm/model_executor/kernels/linear/mixed_precision/xpu.py#L16-L89)
- [vllm/model_executor/kernels/linear/scaled_mm/xpu.py:15-60](file://vllm/model_executor/kernels/linear/scaled_mm/xpu.py#L15-L60)
- [vllm/lora/ops/xpu_ops/lora_ops.py:11-55](file://vllm/lora/ops/xpu_ops/lora_ops.py#L11-L55)

**章节来源**
- [vllm/model_executor/kernels/linear/mixed_precision/xpu.py:16-89](file://vllm/model_executor/kernels/linear/mixed_precision/xpu.py#L16-L89)
- [vllm/model_executor/kernels/linear/scaled_mm/xpu.py:15-60](file://vllm/model_executor/kernels/linear/scaled_mm/xpu.py#L15-L60)
- [vllm/lora/ops/xpu_ops/lora_ops.py:11-55](file://vllm/lora/ops/xpu_ops/lora_ops.py#L11-L55)

### XPU 分布式通信（XpuCommunicator）
- 支持 All2All、ReduceScatter、AllGather、Broadcast 等操作
- 默认使用 AgRsAll2AllManager，兼容不同规模与形状的张量
- 在 gather 场景下采用 all_gather 替代以提升稳定性

```mermaid
sequenceDiagram
participant W as "XPUWorker"
participant C as "XpuCommunicator"
participant PG as "ProcessGroup"
W->>C : dispatch_router_logits(hidden_states, router_logits)
C->>C : 选择 All2All 管理器
C->>PG : reduce_scatter/all_gather
PG-->>C : 返回分发后的张量
C-->>W : 返回组合后的结果
```

**图表来源**
- [vllm/distributed/device_communicators/xpu_communicator.py:199-258](file://vllm/distributed/device_communicators/xpu_communicator.py#L199-L258)

**章节来源**
- [vllm/distributed/device_communicators/xpu_communicator.py:16-258](file://vllm/distributed/device_communicators/xpu_communicator.py#L16-L258)

### 安装与依赖配置
- Python 与包管理：使用 uv 进行虚拟环境与依赖安装，配置 XPU PyTorch 索引
- OneAPI/SYCL/UMD：安装 DPC++ 编译器、IGC、OCLOC、OpenCL ICD、Level-Zero、oneCCL
- PyTorch XPU：安装 torch==2.10.0+xpu 及相关子包
- vllm_xpu_kernels：安装 vllm_xpu_kernels wheel
- OpenAI 服务：额外安装 accelerate、hf_transfer、pytest、lm_eval 等

```mermaid
flowchart TD
A["准备 OneAPI 仓库密钥"] --> B["安装 DPC++ 编译器"]
B --> C["安装 UMD 组件<br/>IGC/OCLOC/OpenCL/Level-Zero"]
C --> D["安装 oneCCL 2021.15.7.8"]
D --> E["uv pip 安装 requirements/xpu.txt"]
E --> F["安装 vllm_xpu_kernels"]
F --> G["可选：安装 OpenAI 服务依赖"]
```

**图表来源**
- [docker/Dockerfile.xpu:8-107](file://docker/Dockerfile.xpu#L8-L107)
- [docker/Dockerfile.xpu:109-180](file://docker/Dockerfile.xpu#L109-L180)
- [requirements/xpu.txt:1-19](file://requirements/xpu.txt#L1-L19)

**章节来源**
- [docker/Dockerfile.xpu:1-180](file://docker/Dockerfile.xpu#L1-L180)
- [requirements/xpu.txt:1-19](file://requirements/xpu.txt#L1-L19)

## 依赖关系分析
- 平台适配依赖 vllm_xpu_kernels 提供的原生算子（_xpu_C、_moe_C）
- 运行时依赖 PyTorch XPU 与 XCCL
- 注意力与 MoE 依赖平台后端选择逻辑
- 量化与 LoRA 依赖 XPU 算子注册与平台能力
- 分布式通信依赖 oneCCL 与 Level-Zero

```mermaid
graph LR
XPU["XPUPlatform"] --> Kernels["vllm_xpu_kernels"]
Worker["XPUWorker"] --> Torch["PyTorch XPU"]
Worker --> XCCL["XCCL"]
Attn["MLA Sparse"] --> XPU
MoE["Fused MoE"] --> XPU
Quant["混合精度/FP8"] --> XPU
Lora["LoRA BGMV"] --> XPU
Comm["XpuCommunicator"] --> XCCL
```

**图表来源**
- [vllm/platforms/xpu.py:10-14](file://vllm/platforms/xpu.py#L10-L14)
- [vllm/v1/worker/xpu_worker.py:80-86](file://vllm/v1/worker/xpu_worker.py#L80-L86)
- [vllm/distributed/device_communicators/xpu_communicator.py:264-272](file://vllm/distributed/device_communicators/xpu_communicator.py#L264-L272)

**章节来源**
- [vllm/platforms/xpu.py:10-14](file://vllm/platforms/xpu.py#L10-L14)
- [vllm/v1/worker/xpu_worker.py:80-86](file://vllm/v1/worker/xpu_worker.py#L80-L86)
- [vllm/distributed/device_communicators/xpu_communicator.py:264-272](file://vllm/distributed/device_communicators/xpu_communicator.py#L264-L272)

## 性能考虑
- 图模式与块大小：在 XPU 上默认块大小为 64，图模式在特定后端下自动调整为 PIECEWISE
- dtype 选择：避免在部分设备上使用 bfloat16（如 A770），建议使用 float16
- KV Cache 布局：强制 NHD 布局以匹配 XPU 注意力内核
- 内存管理：启用 pin memory，合理设置 UCX_MEMTYPE_CACHE=n 避免内存类型缓存误判
- 通信后端：XCCL 作为默认后端，注意 oneCCL 与 Level-Zero 的版本匹配

**章节来源**
- [vllm/platforms/xpu.py:160-228](file://vllm/platforms/xpu.py#L160-L228)
- [vllm/platforms/xpu.py:279-289](file://vllm/platforms/xpu.py#L279-L289)

## 故障排除指南
- bfloat16 兼容性：当检测到特定设备（如 A770）时，抛出错误提示改用 float16
- 图模式不支持：当前 PyTorch 版本不支持 XPU Graph 或存在 DP/TP 时，自动禁用图模式
- 分布式通信不可用：若 XCCL 不可用，会发出警告且通信功能受限
- 内存类型缓存：设置 UCX_MEMTYPE_CACHE=n 以避免内存类型误判导致的访问异常
- 测试验证：可通过 XPU 相关测试脚本与集成测试验证 MLA Sparse、LoRA 等功能

**章节来源**
- [vllm/platforms/xpu.py:179-190](file://vllm/platforms/xpu.py#L179-L190)
- [vllm/platforms/xpu.py:227-227](file://vllm/platforms/xpu.py#L227-L227)
- [tests/kernels/attention/test_xpu_mla_sparse.py](file://tests/kernels/attention/test_xpu_mla_sparse.py)
- [tests/lora/test_punica_xpu_ops.py](file://tests/lora/test_punica_xpu_ops.py)
- [tests/v1/kv_connector/nixl_integration/run_xpu_disagg_accuracy_test.sh](file://tests/v1/kv_connector/nixl_integration/run_xpu_disagg_accuracy_test.sh)

## 结论
vLLM 在 Intel XPU 平台上的支持通过平台适配层、运行时工作器、注意力与 MoE 后端、量化与 LoRA 内核以及分布式通信器形成完整链路。结合 OneAPI/SYCL/UMD 与 oneCCL 的安装配置，可在 XPU 上实现高效的推理与训练。实际部署中需关注 dtype 兼容性、图模式限制、KV Cache 布局与内存类型缓存等关键点，并通过测试脚本验证功能正确性。

## 附录
- 安装步骤要点
  - 使用 Dockerfile.xpu 构建镜像，确保 OneAPI、UMD、oneCCL 正确安装
  - 通过 requirements/xpu.txt 安装 PyTorch XPU 与 vllm_xpu_kernels
  - 在容器内执行 vLLM 安装与服务启动
- 多 XPU 配置建议
  - 使用 XCCL 作为通信后端，合理设置 oneCCL 传输与本地世界大小
  - 关注设备亲和性环境变量与块大小设置
- 性能调优清单
  - 选择合适的注意力后端（Flash Attention/Triton/MLA Sparse）
  - 启用 pin memory，设置 UCX_MEMTYPE_CACHE=n
  - 在支持场景下启用图模式（注意限制条件）