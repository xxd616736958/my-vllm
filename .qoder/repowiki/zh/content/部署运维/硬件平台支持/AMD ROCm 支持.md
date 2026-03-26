# AMD ROCm 支持

<cite>
**本文档引用的文件**
- [requirements/rocm.txt](file://requirements/rocm.txt)
- [requirements/rocm-build.txt](file://requirements/rocm-build.txt)
- [docker/Dockerfile.rocm](file://docker/Dockerfile.rocm)
- [docker/Dockerfile.rocm_base](file://docker/Dockerfile.rocm_base)
- [docs/getting_started/installation/gpu.rocm.inc.md](file://docs/getting_started/installation/gpu.rocm.inc.md)
- [vllm/platforms/rocm.py](file://vllm/platforms/rocm.py)
- [csrc/rocm/ops.h](file://csrc/rocm/ops.h)
- [csrc/rocm/torch_bindings.cpp](file://csrc/rocm/torch_bindings.cpp)
- [tests/rocm/aiter/test_mla_fp8_support_check.py](file://tests/rocm/aiter/test_mla_fp8_support_check.py)
- [.buildkite/test-amd.yaml](file://.buildkite/test-amd.yaml)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考虑](#性能考虑)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件面向在 AMD ROCm 平台上部署与使用 vLLM 的用户，系统性梳理平台支持范围、环境搭建、编译流程、内核与运行时配置、多 GPU 分布式推理以及性能调优与故障排除方法。内容基于仓库中的 ROCm 相关实现与文档，确保技术细节可追溯至具体源码与构建脚本。

## 项目结构
围绕 ROCm 的关键目录与文件如下：
- 安装与依赖：requirements/rocm*.txt、docs/getting_started/installation/gpu.rocm.inc.md
- 构建镜像：docker/Dockerfile.rocm、docker/Dockerfile.rocm_base
- 平台抽象与检测：vllm/platforms/rocm.py
- ROCm 内核接口：csrc/rocm/ops.h、csrc/rocm/torch_bindings.cpp
- 测试与验证：tests/rocm/aiter/test_mla_fp8_support_check.py
- CI 测试：.buildkite/test-amd.yaml

```mermaid
graph TB
subgraph "安装与文档"
D1["requirements/rocm.txt"]
D2["requirements/rocm-build.txt"]
D3["docs/getting_started/installation/gpu.rocm.inc.md"]
end
subgraph "容器化构建"
C1["docker/Dockerfile.rocm"]
C2["docker/Dockerfile.rocm_base"]
end
subgraph "平台与内核"
P1["vllm/platforms/rocm.py"]
K1["csrc/rocm/ops.h"]
K2["csrc/rocm/torch_bindings.cpp"]
end
subgraph "测试"
T1["tests/rocm/aiter/test_mla_fp8_support_check.py"]
CI["Buildkite AMD 测试"]
end
D1 --> C1
D2 --> C2
C1 --> P1
C2 --> P1
P1 --> K1
K1 --> K2
T1 --> P1
CI --> P1
```

图表来源
- [docker/Dockerfile.rocm:1-447](file://docker/Dockerfile.rocm#L1-L447)
- [docker/Dockerfile.rocm_base:1-317](file://docker/Dockerfile.rocm_base#L1-L317)
- [vllm/platforms/rocm.py:1-891](file://vllm/platforms/rocm.py#L1-L891)
- [csrc/rocm/ops.h:1-31](file://csrc/rocm/ops.h#L1-L31)
- [csrc/rocm/torch_bindings.cpp:1-64](file://csrc/rocm/torch_bindings.cpp#L1-L64)
- [tests/rocm/aiter/test_mla_fp8_support_check.py:1-119](file://tests/rocm/aiter/test_mla_fp8_support_check.py#L1-L119)

章节来源
- [docker/Dockerfile.rocm:1-447](file://docker/Dockerfile.rocm#L1-L447)
- [docker/Dockerfile.rocm_base:1-317](file://docker/Dockerfile.rocm_base#L1-L317)
- [docs/getting_started/installation/gpu.rocm.inc.md:1-314](file://docs/getting_started/installation/gpu.rocm.inc.md#L1-L314)

## 核心组件
- ROCm 平台抽象与设备能力检测：负责 GCN 架构识别、设备名称与内存查询、注意力后端选择优先级、量化与编译器自定义算子启用等。
- ROCm 内核接口：声明并注册 PagedAttention、Skinny GEMM 等自定义算子，供 PyTorch 扩展加载。
- 容器化构建与运行：提供完整 ROCm 软件栈构建、预构建镜像与运行参数示例。
- 依赖与版本约束：明确 ROCm 版本要求、PyTorch/Trition/AMDSMI 版本、第三方库（如 AITER）分支与环境变量。

章节来源
- [vllm/platforms/rocm.py:1-891](file://vllm/platforms/rocm.py#L1-L891)
- [csrc/rocm/ops.h:1-31](file://csrc/rocm/ops.h#L1-L31)
- [csrc/rocm/torch_bindings.cpp:1-64](file://csrc/rocm/torch_bindings.cpp#L1-L64)
- [docker/Dockerfile.rocm_base:1-317](file://docker/Dockerfile.rocm_base#L1-L317)
- [requirements/rocm.txt:1-23](file://requirements/rocm.txt#L1-L23)
- [requirements/rocm-build.txt:1-17](file://requirements/rocm-build.txt#L1-L17)

## 架构总览
下图展示 vLLM 在 ROCm 平台上的关键交互：平台层通过设备检测与后端选择影响注意力与量化路径；容器镜像提供统一的 ROCm/PyTorch/Triton/AMDSMI 环境；自定义算子桥接 PyTorch 与底层 HIP 内核。

```mermaid
graph TB
subgraph "应用层"
APP["vLLM 引擎与推理服务"]
end
subgraph "平台层"
ROCM["RocmPlatform<br/>设备检测/后端选择/量化"]
end
subgraph "运行时"
PT["PyTorch ROCm"]
TR["Triton ROCm"]
AMDSMI["AMDSMI 设备拓扑"]
HIP["HIP/ROCm Driver"]
end
subgraph "内核层"
OPS["自定义算子<br/>PagedAttention/SkinnyGEMM"]
KRN["HIP 内核"]
end
APP --> ROCM
ROCM --> PT
ROCM --> TR
ROCM --> AMDSMI
PT --> HIP
TR --> HIP
ROCM --> OPS
OPS --> KRN
```

图表来源
- [vllm/platforms/rocm.py:355-501](file://vllm/platforms/rocm.py#L355-L501)
- [csrc/rocm/torch_bindings.cpp:14-61](file://csrc/rocm/torch_bindings.cpp#L14-L61)
- [docker/Dockerfile.rocm_base:25-33](file://docker/Dockerfile.rocm_base#L25-L33)

## 详细组件分析

### ROCm 平台抽象与设备能力
- 设备检测：通过 AMDSMI 查询 GCN 架构（如 gfx942、gfx950），回退到 torch.cuda 获取设备属性。
- 后端优先级：根据架构（gfx9/gfx1x）与配置（MLA/Sparse/Unified Attention 等）动态选择注意力后端。
- 量化与编译：针对不同架构启用量化类型（FP8、MXFP4 等）、自定义算子（grouped_topk、rotary_embedding 等）。
- 分布式通信：NCCL 后端，设备可见性同步（HIP/CUDA 可见设备变量）。

```mermaid
classDiagram
class RocmPlatform {
+device_name : str
+device_type : str
+dist_backend : str
+get_device_capability()
+get_attn_backend_cls()
+apply_config_platform_defaults()
+supports_fp8()
+use_custom_allreduce()
+is_fully_connected()
}
class Ops {
+paged_attention(...)
+wvSplitK(...)
+wvSplitKrc(...)
+wvSplitKQ(...)
}
RocmPlatform --> Ops : "注册/调用"
```

图表来源
- [vllm/platforms/rocm.py:355-501](file://vllm/platforms/rocm.py#L355-L501)
- [csrc/rocm/torch_bindings.cpp:14-61](file://csrc/rocm/torch_bindings.cpp#L14-L61)

章节来源
- [vllm/platforms/rocm.py:142-243](file://vllm/platforms/rocm.py#L142-L243)
- [vllm/platforms/rocm.py:355-501](file://vllm/platforms/rocm.py#L355-L501)
- [vllm/platforms/rocm.py:760-783](file://vllm/platforms/rocm.py#L760-L783)

### ROCm 内核接口与算子注册
- 接口声明：PagedAttention、Skinny GEMM（Split-K）等算子签名。
- 扩展注册：TORCH_LIBRARY_EXPAND 将 C++ 实现绑定到 PyTorch，指定实现后端为 CUDA（在 ROCm 下由 HIP 编译器映射）。

```mermaid
sequenceDiagram
participant PT as "PyTorch 扩展"
participant BIND as "torch_bindings.cpp"
participant OPS as "ops.h 声明"
participant HIP as "HIP 内核"
PT->>BIND : 调用 rocm_ops.*
BIND->>OPS : 解析函数签名
OPS->>HIP : 调用对应内核实现
HIP-->>OPS : 返回张量/更新输出
OPS-->>BIND : 返回结果
BIND-->>PT : 完成算子执行
```

图表来源
- [csrc/rocm/torch_bindings.cpp:14-61](file://csrc/rocm/torch_bindings.cpp#L14-L61)
- [csrc/rocm/ops.h:5-30](file://csrc/rocm/ops.h#L5-L30)

章节来源
- [csrc/rocm/ops.h:1-31](file://csrc/rocm/ops.h#L1-L31)
- [csrc/rocm/torch_bindings.cpp:1-64](file://csrc/rocm/torch_bindings.cpp#L1-L64)

### 容器化构建与运行
- rocm_base：构建包含 PyTorch、Triton、Flash-Attention、AITER、AMDSMI 的基础镜像，固定各组件分支以保证兼容性。
- rocm：在基础镜像上构建 vLLM 轮子、安装依赖、复制基准与示例、设置性能相关环境变量（如 HIP_FORCE_DEV_KERNARG、MIOpen 调试开关）。
- 运行参数：示例 Dockerfile 提供设备直通、共享内存、IPC 主机模式等运行参数，适配 OpenAI 兼容服务入口。

```mermaid
flowchart TD
Start(["开始"]) --> Base["构建 rocm_base 基础镜像"]
Base --> BuildVLLM["构建 vLLM 轮子"]
BuildVLLM --> InstallDeps["安装测试/运行依赖"]
InstallDeps --> CopyAssets["复制基准/示例/文档"]
CopyAssets --> SetEnv["设置 ROCm 性能环境变量"]
SetEnv --> RunImg["生成最终运行镜像"]
RunImg --> End(["完成"])
```

图表来源
- [docker/Dockerfile.rocm_base:108-317](file://docker/Dockerfile.rocm_base#L108-L317)
- [docker/Dockerfile.rocm:98-447](file://docker/Dockerfile.rocm#L98-L447)

章节来源
- [docker/Dockerfile.rocm_base:1-317](file://docker/Dockerfile.rocm_base#L1-L317)
- [docker/Dockerfile.rocm:1-447](file://docker/Dockerfile.rocm#L1-L447)

### 安装与环境要求
- 支持的 GPU 与 ROCm 版本：MI200s（gfx90a）、MI300（gfx942）、MI350（gfx950）、RX 7900 系列（gfx1100/1101）、RX 9000 系列（gfx1200/1201）、Ryzen AI MAX/AI 300 系列（gfx1150/1151）。
- ROCm 版本：6.3 或以上；部分型号需要更高版本（如 MI350 需 ROCm 7.0，Ryzen AI 300 系列需 ROCm 7.0.2）。
- 预构建轮子：通过额外索引安装；若需其他 ROCm 版本或已有 PyTorch，需从源码构建。
- 源码构建步骤：安装 Triton ROCm、可选 Flash-Attention、可选 AITER/MORI、设置 PYTORCH_ROCM_ARCH、开发模式构建。

章节来源
- [docs/getting_started/installation/gpu.rocm.inc.md:4-172](file://docs/getting_started/installation/gpu.rocm.inc.md#L4-L172)

### 多 GPU 与分布式推理
- 设备可见性：自动同步 HIP_VISIBLE_DEVICES 与 CUDA_VISIBLE_DEVICES，避免冲突。
- 设备连接性：通过 AMDSMI 检测 XGMI 1跳连接（用于全连通拓扑判断）。
- 分布式后端：NCCL；设备控制环境变量与 Ray 相关环境变量处理。
- KV 缓存块大小：根据注意力后端与配置动态调整默认块大小。

章节来源
- [vllm/platforms/rocm.py:69-90](file://vllm/platforms/rocm.py#L69-L90)
- [vllm/platforms/rocm.py:581-597](file://vllm/platforms/rocm.py#L581-L597)
- [vllm/platforms/rocm.py:707-714](file://vllm/platforms/rocm.py#L707-L714)

### 性能与运行时配置
- MIOpen：设置调试相关环境变量以缓解 3D 卷积内核回归问题。
- HIP：启用设备内核参数传递优化标志。
- Profiling：增大事件上限以避免 ROCm 分析器限制。
- 安全加载：启用 safetensors GPU 加速环境变量。

章节来源
- [docker/Dockerfile.rocm:374-439](file://docker/Dockerfile.rocm#L374-L439)

### AITER 与 MLA 支持检测
- 对 MLA FP8 支持进行健壮性检查，捕获导入/签名/属性等异常并缓存结果，避免重复探测开销。
- 测试覆盖多种异常场景，确保在不破坏主流程的前提下正确降级。

章节来源
- [tests/rocm/aiter/test_mla_fp8_support_check.py:1-119](file://tests/rocm/aiter/test_mla_fp8_support_check.py#L1-L119)

## 依赖关系分析
- 平台层依赖：AMDSMI（设备拓扑与 ID 映射）、PyTorch（设备属性/分布式）、Triton（内核编译/运行）。
- 构建链路：rocm_base 固定各组件版本与分支，rocm 在其基础上构建 vLLM 轮子并打包测试与示例。
- 第三方库：Flash-Attention（可选）、AITER（可选）、MORI（可选）。

```mermaid
graph LR
ROCM["RocmPlatform"] --> AMDSMI["AMDSMI"]
ROCM --> PT["PyTorch"]
ROCM --> TR["Triton"]
ROCM --> OPS["自定义算子"]
OPS --> HIP["HIP 内核"]
Base["Docker rocm_base"] --> ROCM
Build["Docker rocm"] --> ROCM
```

图表来源
- [vllm/platforms/rocm.py:27-48](file://vllm/platforms/rocm.py#L27-L48)
- [docker/Dockerfile.rocm_base:108-317](file://docker/Dockerfile.rocm_base#L108-L317)
- [docker/Dockerfile.rocm:98-447](file://docker/Dockerfile.rocm#L98-L447)

章节来源
- [docker/Dockerfile.rocm_base:1-317](file://docker/Dockerfile.rocm_base#L1-L317)
- [docker/Dockerfile.rocm:1-447](file://docker/Dockerfile.rocm#L1-L447)

## 性能考虑
- 架构差异：gfx9（MI 系列）与 gfx1x（RDNA/RX 系列）在注意力后端与量化支持上存在差异，应按架构选择最优后端。
- FP8 支持：不同架构支持的 FP8 类型不同，需依据设备能力选择合适的数据类型。
- 自定义算子：启用 AITER/MLA/Fused MoE/TopK 等可提升吞吐，但需注意与 CUDA Graph 的兼容性。
- KV 缓存块大小：根据注意力后端与配置自动调整，避免不必要的碎片化与内存浪费。
- 系统级优化：参考 MI300x 调优指南与 vLLM ROCm 优化文档，结合工作负载进行系统与内核层面的调优。

章节来源
- [vllm/platforms/rocm.py:760-783](file://vllm/platforms/rocm.py#L760-L783)
- [vllm/platforms/rocm.py:617-714](file://vllm/platforms/rocm.py#L617-L714)
- [docs/getting_started/installation/gpu.rocm.inc.md:168-171](file://docs/getting_started/installation/gpu.rocm.inc.md#L168-L171)

## 故障排除指南
- 设备可见性冲突：确保仅设置一种可见设备变量（HIP 或 CUDA），否则会抛出异常。可在启动前统一同步。
- AMDSMI 初始化失败：若无法获取 GCN 架构，将回退到 torch.cuda，可能触发 CUDA 初始化，需提前设置 CUDA_VISIBLE_DEVICES。
- 注意力后端不可用：当所选后端不满足设备能力或配置条件时，平台会记录原因并选择次优后端；可通过日志定位问题。
- AITER/MLA FP8 支持异常：若签名/模块/属性检查失败，将缓存 False 并降级；建议检查 AITER 版本与函数签名一致性。
- 分布式连接问题：若 XGMI 检测失败，可能影响全连通性判断；请检查设备拓扑与驱动状态。

章节来源
- [vllm/platforms/rocm.py:69-90](file://vllm/platforms/rocm.py#L69-L90)
- [vllm/platforms/rocm.py:110-140](file://vllm/platforms/rocm.py#L110-L140)
- [vllm/platforms/rocm.py:410-501](file://vllm/platforms/rocm.py#L410-L501)
- [tests/rocm/aiter/test_mla_fp8_support_check.py:24-115](file://tests/rocm/aiter/test_mla_fp8_support_check.py#L24-L115)

## 结论
vLLM 在 ROCm 平台提供了完善的设备检测、后端选择与自定义算子集成，配合容器化构建与运行镜像，能够快速搭建稳定高效的推理环境。针对不同架构（gfx9/gfx1x）与应用场景（单卡/多卡/分布式），建议结合本文档的安装、配置与性能调优建议，按需选择注意力后端与量化方案，并通过测试与监控持续优化。

## 附录
- ROCm 版本与 GPU 兼容性：参见安装文档中的“requirements”段落。
- CI 测试：AMD 相关测试配置位于 .buildkite/test-amd.yaml，可用于验证构建与运行流程。

章节来源
- [docs/getting_started/installation/gpu.rocm.inc.md:9-13](file://docs/getting_started/installation/gpu.rocm.inc.md#L9-L13)
- [.buildkite/test-amd.yaml](file://.buildkite/test-amd.yaml)