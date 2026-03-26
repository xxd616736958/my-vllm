# FP8 量化

<cite>
**本文引用的文件**
- [dtype_fp8.cuh](file://csrc/attention/dtype_fp8.cuh)
- [cache_kernels.cu](file://csrc/cache_kernels.cu)
- [quant_utils.cuh（NVIDIA）](file://csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh)
- [quant_utils.cuh（AMD）](file://csrc/quantization/w8a8/fp8/amd/quant_utils.cuh)
- [marlin_int4_fp8_preprocess.cu](file://csrc/quantization/marlin/marlin_int4_fp8_preprocess.cu)
- [scaled_mm_blockwise_sm100_fp8.cu](file://csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm100_fp8.cu)
- [mxfp8_experts_quant.cu](file://csrc/moe/mxfp8_moe/mxfp8_experts_quant.cu)
- [benchmark_fp8_gemm.py](file://benchmarks/kernels/benchmark_fp8_gemm.py)
- [bench_cp_gather_fp8.py](file://benchmarks/kernels/bench_cp_gather_fp8.py)
- [benchmark_per_token_quant_fp8.py](file://benchmarks/kernels/benchmark_per_token_quant_fp8.py)
- [benchmark_fp8_block_dense_gemm.py](file://benchmarks/kernels/deepgemm/benchmark_fp8_block_dense_gemm.py)
- [attention_benchmarks/common.py](file://benchmarks/attention_benchmarks/common.py)
- [attention_benchmarks/mla_runner.py](file://benchmarks/attention_benchmarks/mla_runner.py)
- [attention_benchmarks/runner.py](file://benchmarks/attention_benchmarks/runner.py)
</cite>

## 目录
1. [引言](#引言)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 引言
本文件系统化梳理 vLLM 中的 FP8（8 位浮点数）量化实现，覆盖数值表示、量化/反量化路径、缩放因子管理、内核实现、跨平台适配（NVIDIA/AMD）、以及在注意力 KV 缓存与 MoE 等模块中的应用。同时给出配置要点、精度控制与性能调优建议，并对 FP8 与其他精度格式进行对比与迁移指导。

## 项目结构
围绕 FP8 的实现主要分布在以下区域：
- 注意力与 KV 缓存：KV 缓存写入/读取、缩放因子管理、特定布局（如 MLA 的 fp8_ds_mla）
- 量化工具与向量转换：NVIDIA/AMD 平台的 FP8 转换与缩放转换接口
- GEMM 与专家量化：基于 CUTLASS 的 FP8 GEMM、Marlin 预处理、MXFP8 专家量化
- 基准测试：FP8 GEMM 性能对比、拷贝/收集等内核基准

```mermaid
graph TB
subgraph "注意力与KV缓存"
A["dtype_fp8.cuh<br/>FP8数据类型枚举"]
B["cache_kernels.cu<br/>KV缓存写入/读取/缩放"]
end
subgraph "量化工具"
C["quant_utils.cuh(NVIDIA)<br/>FP8转换/缩放"]
D["quant_utils.cuh(AMD)<br/>FP8转换/缩放"]
end
subgraph "GEMM与专家量化"
E["scaled_mm_blockwise_sm100_fp8.cu<br/>FP8 GEMM入口"]
F["marlin_int4_fp8_preprocess.cu<br/>Marlin预处理"]
G["mxfp8_experts_quant.cu<br/>MXFP8专家量化"]
end
subgraph "基准测试"
H["benchmark_fp8_gemm.py<br/>FP8 GEMM基准"]
I["bench_cp_gather_fp8.py<br/>拷贝/收集基准"]
J["benchmark_per_token_quant_fp8.py<br/>逐token量化基准"]
K["benchmark_fp8_block_dense_gemm.py<br/>块密集GEMM基准"]
end
A --> B
C --> B
D --> B
C --> E
D --> E
C --> F
C --> G
B --> H
E --> H
B --> I
B --> J
E --> K
```

**图表来源**
- [dtype_fp8.cuh:14-18](file://csrc/attention/dtype_fp8.cuh#L14-L18)
- [cache_kernels.cu:13-17](file://csrc/cache_kernels.cu#L13-L17)
- [quant_utils.cuh（NVIDIA）:515-539](file://csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh#L515-L539)
- [quant_utils.cuh（AMD）:615-635](file://csrc/quantization/w8a8/fp8/amd/quant_utils.cuh#L615-L635)
- [scaled_mm_blockwise_sm100_fp8.cu:7-21](file://csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm100_fp8.cu#L7-L21)
- [marlin_int4_fp8_preprocess.cu:58-102](file://csrc/quantization/marlin/marlin_int4_fp8_preprocess.cu#L58-L102)
- [mxfp8_experts_quant.cu:10-54](file://csrc/moe/mxfp8_moe/mxfp8_experts_quant.cu#L10-L54)
- [benchmark_fp8_gemm.py:14-86](file://benchmarks/kernels/benchmark_fp8_gemm.py#L14-L86)

**章节来源**
- [dtype_fp8.cuh:1-42](file://csrc/attention/dtype_fp8.cuh#L1-L42)
- [cache_kernels.cu:1-120](file://csrc/cache_kernels.cu#L1-L120)

## 核心组件
- FP8 数据类型与枚举：定义 KV 缓存可用的 FP8 类型（自动、E4M3、E5M2），并提供向量打包类型以提升访存效率。
- 量化/反量化与缩放：通过平台专用的转换函数完成高精度到 FP8 的量化与缩放，或从 FP8 反量化并乘以 scale。
- KV 缓存内核：支持多种布局（NHD/HND、MLA、fp8_ds_mla），按 token/head/block 维度写入/读取，并管理 per-head 或 per-token scale。
- GEMM 与专家量化：提供 FP8 GEMM 入口与专家层量化，结合 CUTLASS/Marlin/MX 等后端加速。

**章节来源**
- [dtype_fp8.cuh:14-39](file://csrc/attention/dtype_fp8.cuh#L14-L39)
- [quant_utils.cuh（NVIDIA）:515-539](file://csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh#L515-L539)
- [quant_utils.cuh（AMD）:615-635](file://csrc/quantization/w8a8/fp8/amd/quant_utils.cuh#L615-L635)
- [cache_kernels.cu:128-288](file://csrc/cache_kernels.cu#L128-L288)

## 架构总览
FP8 在 vLLM 的整体流程如下：
- 输入张量经量化器生成 FP8 权重/激活及对应 scale
- KV 缓存写入时按布局将高精度值缩放量化为 FP8，并存储 scale
- 推理阶段从 KV 缓存读取 FP8 值并乘以 scale 进行反量化
- GEMM 计算使用 FP8 输入与 scale，结合硬件/库后端获得更高吞吐

```mermaid
sequenceDiagram
participant Host as "主机侧"
participant Q as "量化器<br/>scaled_fp8_quant"
participant Cache as "KV缓存内核<br/>reshape_and_cache_*"
participant GPU as "GPU内核"
participant GEMM as "FP8 GEMM<br/>cutlass_scaled_mm"
Host->>Q : 提供权重/激活张量
Q-->>Host : 返回FP8张量与scale
Host->>Cache : 写入KV缓存(含scale)
Cache->>GPU : 触发内核执行
GPU-->>Cache : 完成FP8写入/缩放
Host->>GEMM : 使用FP8输入与scale执行GEMM
GEMM-->>Host : 返回结果(可选bf16/half)
```

**图表来源**
- [benchmark_fp8_gemm.py:45-86](file://benchmarks/kernels/benchmark_fp8_gemm.py#L45-L86)
- [cache_kernels.cu:582-672](file://csrc/cache_kernels.cu#L582-L672)
- [scaled_mm_blockwise_sm100_fp8.cu:7-21](file://csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm100_fp8.cu#L7-L21)

## 详细组件分析

### 数值范围与类型选择
- 支持的 FP8 类型：自动（根据输入类型决定）、E4M3、E5M2；E4M3 更常见于 KV 缓存，E5M2 用于某些权重场景。
- 向量打包：针对 uint8_t 提供 1/2/4/8 元素的打包类型，提升访存带宽利用率。
- 平台差异：NVIDIA 使用 CUDA FP8 API，AMD 使用 HIP FP8 API；两者均通过统一的 scaled_convert 接口对外暴露。

```mermaid
classDiagram
class Fp8KVCacheDataType {
+kAuto
+kFp8E4M3
+kFp8E5M2
}
class Vec_uint8 {
+Vec<uint8_t,1>
+Vec<uint8_t,2>
+Vec<uint8_t,4>
+Vec<uint8_t,8>
}
Fp8KVCacheDataType <.. Vec_uint8 : "配合使用"
```

**图表来源**
- [dtype_fp8.cuh:14-39](file://csrc/attention/dtype_fp8.cuh#L14-L39)

**章节来源**
- [dtype_fp8.cuh:14-39](file://csrc/attention/dtype_fp8.cuh#L14-L39)

### 量化/反量化与缩放策略
- 量化：将高精度值除以 scale 后转换为 FP8；反量化：将 FP8 值乘以 scale 恢复高精度。
- 缩放因子来源：
  - 固定 scale：逐张量/逐通道 scale
  - 动态 per-token scale：按 token 维度动态计算并存储
- 平台实现：
  - NVIDIA：使用 CUDA FP8 转换原语，支持 E4M3/E5M2
  - AMD：使用 HIP FP8 转换原语，支持 E4M3/FNUZ 变体

```mermaid
flowchart TD
Start(["开始"]) --> Choose["选择缩放策略<br/>固定/逐通道/逐token"]
Choose --> Compute["计算或加载scale"]
Compute --> Quant["量化: x -> FP8(x/scale)"]
Quant --> Store["存储FP8与scale"]
Store --> Dequant["反量化: FP8 -> FP8*scale"]
Dequant --> End(["结束"])
```

**图表来源**
- [quant_utils.cuh（NVIDIA）:528-539](file://csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh#L528-L539)
- [quant_utils.cuh（AMD）:626-635](file://csrc/quantization/w8a8/fp8/amd/quant_utils.cuh#L626-L635)

**章节来源**
- [quant_utils.cuh（NVIDIA）:515-539](file://csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh#L515-L539)
- [quant_utils.cuh（AMD）:615-635](file://csrc/quantization/w8a8/fp8/amd/quant_utils.cuh#L615-L635)

### KV 缓存写入与读取
- 支持布局：
  - NHD/HND：连续 head 或分头布局
  - MLA：拼接 kv_c 与 k_pe，支持 fp8_ds_mla 特殊布局（含 tile scales）
- 写入路径：
  - 逐元素/向量化写入，按 head 维度分块
  - 支持 per-head 或 per-token scale
- 读取路径：
  - 直接按 token/head/block 索引访问，必要时进行反量化

```mermaid
sequenceDiagram
participant Host as "主机侧"
participant Reshape as "reshape_and_cache_*"
participant GPU as "GPU内核"
participant Scale as "scale数组"
Host->>Reshape : key/value张量, slot_mapping
Reshape->>Scale : 选择per-head或per-token scale
Reshape->>GPU : 触发内核(向量化/非向量化)
GPU-->>Reshape : 写入FP8+scale
Reshape-->>Host : 完成
```

**图表来源**
- [cache_kernels.cu:142-288](file://csrc/cache_kernels.cu#L142-L288)
- [cache_kernels.cu:582-672](file://csrc/cache_kernels.cu#L582-L672)

**章节来源**
- [cache_kernels.cu:128-288](file://csrc/cache_kernels.cu#L128-L288)
- [cache_kernels.cu:582-758](file://csrc/cache_kernels.cu#L582-L758)

### GEMM 与专家量化
- FP8 GEMM：根据输出 dtype（bf16/half）选择后端路径，传入 A/B 的 scale。
- Marlin 预处理：对整数量子化权重进行布局/零点调整，便于后续 FP8 流水线。
- MXFP8 专家量化：面向 MoE 专家矩阵的块缩放量化，要求特定设备架构支持。

```mermaid
sequenceDiagram
participant Host as "主机侧"
participant Pre as "Marlin预处理"
participant GEMM as "FP8 GEMM"
participant Exp as "MXFP8专家量化"
Host->>Pre : 整数量子化权重/零点
Pre-->>Host : 预处理后的权重
Host->>GEMM : FP8权重+激活+scale
GEMM-->>Host : 输出(可选bf16/half)
Host->>Exp : 专家输入张量
Exp-->>Host : 量化结果+scale
```

**图表来源**
- [scaled_mm_blockwise_sm100_fp8.cu:7-21](file://csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm100_fp8.cu#L7-L21)
- [marlin_int4_fp8_preprocess.cu:58-102](file://csrc/quantization/marlin/marlin_int4_fp8_preprocess.cu#L58-L102)
- [mxfp8_experts_quant.cu:10-54](file://csrc/moe/mxfp8_moe/mxfp8_experts_quant.cu#L10-L54)

**章节来源**
- [scaled_mm_blockwise_sm100_fp8.cu:7-21](file://csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm100_fp8.cu#L7-L21)
- [marlin_int4_fp8_preprocess.cu:58-102](file://csrc/quantization/marlin/marlin_int4_fp8_preprocess.cu#L58-L102)
- [mxfp8_experts_quant.cu:10-54](file://csrc/moe/mxfp8_moe/mxfp8_experts_quant.cu#L10-L54)

### 注意力与 MLA 的 FP8 支持
- 当请求 kv_cache_dtype 为 fp8 或 fp8_ds_mla 时，查询张量可能被转换为 FP8 以匹配后端。
- fp8_ds_mla 对布局有严格约束（如 kv_lora_rank/pe_dim、字节对齐），并在内核中按 tile 写入 scale。

```mermaid
flowchart TD
CFG["用户配置: kv_cache_dtype"] --> Check{"是否fp8或fp8_ds_mla?"}
Check --> |是| CastQ["查询张量转FP8"]
Check --> |否| KeepQ["保持原精度"]
CastQ --> Run["运行注意力/MLA内核"]
KeepQ --> Run
Run --> DSMLA{"是否fp8_ds_mla?"}
DSMLA --> |是| Layout["按DS布局写入scale/tiles"]
DSMLA --> |否| Norm["常规布局写入"]
Layout --> End
Norm --> End
```

**图表来源**
- [attention_benchmarks/mla_runner.py:743-764](file://benchmarks/attention_benchmarks/mla_runner.py#L743-L764)
- [attention_benchmarks/runner.py:294-301](file://benchmarks/attention_benchmarks/runner.py#L294-L301)
- [attention_benchmarks/common.py:215-216](file://benchmarks/attention_benchmarks/common.py#L215-L216)

**章节来源**
- [attention_benchmarks/mla_runner.py:743-764](file://benchmarks/attention_benchmarks/mla_runner.py#L743-L764)
- [attention_benchmarks/runner.py:356-361](file://benchmarks/attention_benchmarks/runner.py#L356-L361)

## 依赖分析
- 平台适配：通过宏区分 NVIDIA/AMD，在编译期选择对应的量化工具头文件。
- 内核耦合：KV 缓存内核依赖量化工具提供的 scaled_convert；GEMM 内核依赖 CUTLASS/Marlin/MX 实现。
- 外部依赖：CUDA/HIP FP8 原语、Triton、PyTorch 张量接口。

```mermaid
graph LR
NV["NVIDIA量化工具"] --> CK["KV缓存内核"]
AMD["AMD量化工具"] --> CK
NV --> GEMM["FP8 GEMM"]
AMD --> GEMM
CK --> ATT["注意力/MLA"]
GEMM --> ATT
```

**图表来源**
- [cache_kernels.cu:13-17](file://csrc/cache_kernels.cu#L13-L17)
- [quant_utils.cuh（NVIDIA）:515-539](file://csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh#L515-L539)
- [quant_utils.cuh（AMD）:615-635](file://csrc/quantization/w8a8/fp8/amd/quant_utils.cuh#L615-L635)

**章节来源**
- [cache_kernels.cu:13-17](file://csrc/cache_kernels.cu#L13-L17)

## 性能考量
- 吞吐提升：FP8 GEMM 利用硬件原语与向量化访存，显著提高大规模矩阵乘法吞吐。
- 内存节省：KV 缓存以 FP8 存储，减少显存占用；MLA 的 fp8_ds_mla 通过 tile scales 降低冗余。
- 精度权衡：E4M3/E5M2 的动态范围不同，需结合模型特性选择；per-token scale 可提升稳定性但增加存储。
- 并行与访存：向量化写入/读取、warp 级归约、共享内存复用等内核优化有助于提升带宽利用率。

[本节为通用性能讨论，不直接分析具体文件]

## 故障排查指南
- 类型不匹配：确保 kv_cache_dtype 与实际内核支持一致（如 fp8、fp8_e5m2、fp8_ds_mla）。
- 设备一致性：KV 缓存写入要求源/目标在同一 GPU，且块映射在 CPU。
- 尺寸对齐：fp8_ds_mla 对 kv_lora_rank/pe_dim/字节大小有严格限制，需检查断言。
- scale 异常：当 scale 过小导致数值下溢或过大导致上溢，应检查量化范围与归一化策略。

**章节来源**
- [cache_kernels.cu:721-732](file://csrc/cache_kernels.cu#L721-L732)
- [cache_kernels.cu:782-800](file://csrc/cache_kernels.cu#L782-L800)

## 结论
vLLM 的 FP8 量化通过统一的 scaled_convert 接口与多平台适配，实现了 KV 缓存、注意力/MLA、MoE 专家层与 GEMM 的高效集成。合理选择 FP8 类型、scale 策略与布局，可在保证精度的前提下显著提升吞吐与降低显存占用。建议在部署前进行针对性基准测试，结合模型特性与硬件能力制定最优配置。

[本节为总结性内容，不直接分析具体文件]

## 附录

### 配置方法与参数
- KV 缓存类型：支持 "auto"、"fp8"、"fp8_e4m3"、"fp8_e5m2"、"fp8_ds_mla"
- 注意力/MLA：可通过 kv_cache_dtype 控制是否启用 FP8 查询与缓存布局
- GEMM：通过 vllm_scaled_fp8_quant 生成 FP8 权重/激活与 scale，再调用 vllm_scaled_mm 执行

**章节来源**
- [attention_benchmarks/common.py:215-216](file://benchmarks/attention_benchmarks/common.py#L215-L216)
- [attention_benchmarks/mla_runner.py:743-764](file://benchmarks/attention_benchmarks/mla_runner.py#L743-L764)
- [benchmark_fp8_gemm.py:45-86](file://benchmarks/kernels/benchmark_fp8_gemm.py#L45-L86)

### 硬件支持与优化策略
- NVIDIA：CUDA FP8 原语、CUTLASS/Marlin/MX 后端，推荐使用 E4M3 作为默认 KV 缓存类型
- AMD：HIP FP8 原语，注意 ROCm 版本差异；优先使用 E4M3/FNUZ 变体
- 优化建议：启用 per-token scale、向量化内核、合理布局（NHD/HND/MLA）

**章节来源**
- [quant_utils.cuh（NVIDIA）:12-32](file://csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh#L12-L32)
- [quant_utils.cuh（AMD）:17-48](file://csrc/quantization/w8a8/fp8/amd/quant_utils.cuh#L17-L48)

### 与其他精度格式对比与迁移
- FP8 vs INT8/W8A8：FP8 在 KV 缓存与 GEMM 中通常具有更佳吞吐与更低显存占用，但需谨慎处理 scale 与溢出
- 迁移步骤：先以 "auto" 启动，逐步切换到 fp8/fp8_e4m3，验证指标；对注意力/MLA 使用 fp8 或 fp8_ds_mla；对 MoE 使用 MXFP8 专家量化

**章节来源**
- [cache_kernels.cu:582-672](file://csrc/cache_kernels.cu#L582-L672)
- [mxfp8_experts_quant.cu:10-54](file://csrc/moe/mxfp8_moe/mxfp8_experts_quant.cu#L10-L54)