# INT4/INT8 量化

<cite>
**本文引用的文件**
- [vllm/model_executor/layers/fused_moe/config.py](file://vllm/model_executor/layers/fused_moe/config.py)
- [vllm/model_executor/models/config.py](file://vllm/model_executor/models/config.py)
- [benchmarks/kernels/benchmark_int8_gemm.py](file://benchmarks/kernels/benchmark_int8_gemm.py)
- [examples/offline_inference/lora_with_quantization_inference.py](file://examples/offline_inference/lora_with_quantization_inference.py)
- [tests/kernels/quantization/test_awq.py](file://tests/kernels/quantization/test_awq.py)
- [tests/kernels/quantization/test_allspark_gemm.py](file://tests/kernels/quantization/test_allspark_gemm.py)
- [tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py](file://tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py)
- [tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py](file://tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py)
- [tests/kernels/core/test_fused_quant_layernorm.py](file://tests/kernels/core/test_fused_quant_layernorm.py)
- [tests/compile/fusions_e2e/test_tp1_quant.py](file://tests/compile/fusions_e2e/test_tp1_quant.py)
- [tests/compile/passes/test_silu_mul_quant_fusion.py](file://tests/compile/passes/test_silu_mul_quant_fusion.py)
- [tests/model_executor/test_model_load_with_params.py](file://tests/model_executor/test_model_load_with_params.py)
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
本文件系统性梳理 vLLM 在 INT4/INT8 量化方面的实现与使用方式，覆盖权重量化、激活量化、混合精度计算、算子适配（GEMM、注意力、MoE）、配置与参数、精度校准、性能与内存对比以及部署建议。vLLM 支持多种量化方案，其中 INT4/INT8 属于整数量化范畴，通过低比特权重与可选激活量化，在显著降低显存占用的同时保持较高推理性能。

## 项目结构
围绕 INT4/INT8 量化，vLLM 的相关实现与测试主要分布在以下位置：
- 模型层与 MoE 量化配置：vllm/model_executor/layers/fused_moe/config.py
- 模型配置钩子：vllm/model_executor/models/config.py
- 性能基准（如 INT8 GEMM）：benchmarks/kernels/benchmark_int8_gemm.py
- 示例（含 LoRA 与量化推理）：examples/offline_inference/lora_with_quantization_inference.py
- 量化相关测试（AWQ、AllSpark GEMM、MoE 激活量化等）：tests/kernels/quantization/... 与 tests/kernels/moe/...

```mermaid
graph TB
A["模型执行器<br/>model_executor"] --> B["融合MoE量化配置<br/>fused_moe/config.py"]
A --> C["模型配置钩子<br/>models/config.py"]
D["基准测试<br/>benchmarks/kernels"] --> E["INT8 GEMM 基准<br/>benchmark_int8_gemm.py"]
F["示例<br/>examples/offline_inference"] --> G["LoRA+量化推理示例<br/>lora_with_quantization_inference.py"]
H["内核测试<br/>tests/kernels"] --> I["量化测试(AWQ/AllSpark)<br/>test_awq.py / test_allspark_gemm.py"]
H --> J["MoE量化测试<br/>test_silu_mul_fp8_quant_deep_gemm.py<br/>test_silu_mul_per_token_group_quant_fp8_colmajor.py"]
H --> K["融合量化LayerNorm测试<br/>test_fused_quant_layernorm.py"]
L["编译端到端/Pass测试"] --> M["单设备量化融合测试<br/>test_tp1_quant.py"]
L --> N["Silu+Mul量化融合Pass测试<br/>test_silu_mul_quant_fusion.py"]
O["模型加载参数测试"] --> P["模型加载带参数测试<br/>test_model_load_with_params.py"]
```

图示来源
- [vllm/model_executor/layers/fused_moe/config.py:1-1265](file://vllm/model_executor/layers/fused_moe/config.py#L1-L1265)
- [vllm/model_executor/models/config.py:1-680](file://vllm/model_executor/models/config.py#L1-L680)
- [benchmarks/kernels/benchmark_int8_gemm.py:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)
- [examples/offline_inference/lora_with_quantization_inference.py:1-200](file://examples/offline_inference/lora_with_quantization_inference.py#L1-L200)
- [tests/kernels/quantization/test_awq.py:1-200](file://tests/kernels/quantization/test_awq.py#L1-L200)
- [tests/kernels/quantization/test_allspark_gemm.py:1-200](file://tests/kernels/quantization/test_allspark_gemm.py#L1-L200)
- [tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py:1-200](file://tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py#L1-L200)
- [tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py:1-200](file://tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py#L1-L200)
- [tests/kernels/core/test_fused_quant_layernorm.py:1-200](file://tests/kernels/core/test_fused_quant_layernorm.py#L1-L200)
- [tests/compile/fusions_e2e/test_tp1_quant.py:1-200](file://tests/compile/fusions_e2e/test_tp1_quant.py#L1-L200)
- [tests/compile/passes/test_silu_mul_quant_fusion.py:1-200](file://tests/compile/passes/test_silu_mul_quant_fusion.py#L1-L200)
- [tests/model_executor/test_model_load_with_params.py:1-200](file://tests/model_executor/test_model_load_with_params.py#L1-L200)

章节来源
- [vllm/model_executor/layers/fused_moe/config.py:1-1265](file://vllm/model_executor/layers/fused_moe/config.py#L1-L1265)
- [vllm/model_executor/models/config.py:1-680](file://vllm/model_executor/models/config.py#L1-L680)
- [benchmarks/kernels/benchmark_int8_gemm.py:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)
- [examples/offline_inference/lora_with_quantization_inference.py:1-200](file://examples/offline_inference/lora_with_quantization_inference.py#L1-L200)
- [tests/kernels/quantization/test_awq.py:1-200](file://tests/kernels/quantization/test_awq.py#L1-L200)
- [tests/kernels/quantization/test_allspark_gemm.py:1-200](file://tests/kernels/quantization/test_allspark_gemm.py#L1-L200)
- [tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py:1-200](file://tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py#L1-L200)
- [tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py:1-200](file://tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py#L1-L200)
- [tests/kernels/core/test_fused_quant_layernorm.py:1-200](file://tests/kernels/core/test_fused_quant_layernorm.py#L1-L200)
- [tests/compile/fusions_e2e/test_tp1_quant.py:1-200](file://tests/compile/fusions_e2e/test_tp1_quant.py#L1-L200)
- [tests/compile/passes/test_silu_mul_quant_fusion.py:1-200](file://tests/compile/passes/test_silu_mul_quant_fusion.py#L1-L200)
- [tests/model_executor/test_model_load_with_params.py:1-200](file://tests/model_executor/test_model_load_with_params.py#L1-L200)

## 核心组件
- MoE 融合量化配置与描述
  - 提供统一的量化描述对象与配置工厂，支持多种量化类型组合（如 INT8/FP8/INT4/NVFP4/MXFp4 等），并定义激活/权重的分组形状（张量分块/逐张量/逐通道/逐 token）。
  - 关键接口路径参考：[FusedMoEQuantDesc/FusedMoEQuantConfig 定义与构造:152-548](file://vllm/model_executor/layers/fused_moe/config.py#L152-L548)、[INT8/W4A16/FP8/W4A8/NVFP4/MXFp4 等配置工厂:550-803](file://vllm/model_executor/layers/fused_moe/config.py#L550-L803)。

- 模型配置钩子
  - 提供针对特定模型架构的配置验证与更新逻辑，确保量化相关后端与缓存对齐（例如 KV 缓存数据类型、块大小等）。
  - 参考路径：[模型配置验证与更新类:20-28](file://vllm/model_executor/models/config.py#L20-L28)、[HybridAttentionMamba 等配置示例:103-250](file://vllm/model_executor/models/config.py#L103-L250)。

- 基准与示例
  - INT8 GEMM 基准用于评估整数量化矩阵乘性能；LoRA 与量化推理示例展示在推理阶段如何结合量化与 LoRA。
  - 参考路径：[INT8 GEMM 基准:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)、[LoRA+量化推理示例:1-200](file://examples/offline_inference/lora_with_quantization_inference.py#L1-L200)。

- 测试矩阵
  - AWQ、AllSpark GEMM、MoE 激活量化、融合量化 LayerNorm、编译端到端与 Pass 融合等测试覆盖量化加载、执行与精度。
  - 参考路径：[AWQ 测试:1-200](file://tests/kernels/quantization/test_awq.py#L1-L200)、[AllSpark GEMM 测试:1-200](file://tests/kernels/quantization/test_allspark_gemm.py#L1-L200)、[MoE 激活量化测试:1-200](file://tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py#L1-L200)、[融合量化 LayerNorm 测试:1-200](file://tests/kernels/core/test_fused_quant_layernorm.py#L1-L200)、[编译端到端量化测试:1-200](file://tests/compile/fusions_e2e/test_tp1_quant.py#L1-L200)、[Silu+Mul 量化融合 Pass 测试:1-200](file://tests/compile/passes/test_silu_mul_quant_fusion.py#L1-L200)。

章节来源
- [vllm/model_executor/layers/fused_moe/config.py:152-803](file://vllm/model_executor/layers/fused_moe/config.py#L152-L803)
- [vllm/model_executor/models/config.py:20-250](file://vllm/model_executor/models/config.py#L20-L250)
- [benchmarks/kernels/benchmark_int8_gemm.py:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)
- [examples/offline_inference/lora_with_quantization_inference.py:1-200](file://examples/offline_inference/lora_with_quantization_inference.py#L1-L200)
- [tests/kernels/quantization/test_awq.py:1-200](file://tests/kernels/quantization/test_awq.py#L1-L200)
- [tests/kernels/quantization/test_allspark_gemm.py:1-200](file://tests/kernels/quantization/test_allspark_gemm.py#L1-L200)
- [tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py:1-200](file://tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py#L1-L200)
- [tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py:1-200](file://tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py#L1-L200)
- [tests/kernels/core/test_fused_quant_layernorm.py:1-200](file://tests/kernels/core/test_fused_quant_layernorm.py#L1-L200)
- [tests/compile/fusions_e2e/test_tp1_quant.py:1-200](file://tests/compile/fusions_e2e/test_tp1_quant.py#L1-L200)
- [tests/compile/passes/test_silu_mul_quant_fusion.py:1-200](file://tests/compile/passes/test_silu_mul_quant_fusion.py#L1-L200)
- [tests/model_executor/test_model_load_with_params.py:1-200](file://tests/model_executor/test_model_load_with_params.py#L1-L200)

## 架构总览
vLLM 的 INT4/INT8 量化在“模型层”与“内核层”协同工作：
- 模型层：通过 FusedMoEQuantConfig 描述量化策略（类型、分组形状、缩放/零点/偏置等），并在模型加载时注入或校验。
- 内核层：根据配置选择合适的量化内核（如 CUTLASS、Triton、Marlin、Machete 等），在 GEMM/注意力/MoE 等算子上执行量化计算。
- 基准与测试：验证性能、内存与精度，确保在不同硬件与模型上的稳定性。

```mermaid
graph TB
subgraph "模型层"
CFG["FusedMoEQuantConfig<br/>量化配置"]
DESC["FusedMoEQuantDesc<br/>量化描述"]
MODELS["模型配置钩子<br/>models/config.py"]
end
subgraph "内核层"
CUTLASS["CUTLASS/GEMM/MoE"]
TRITON["Triton/MoE"]
MARLIN["Marlin/Machete"]
end
subgraph "基准与测试"
BM["INT8 GEMM 基准"]
TST["量化测试(AWQ/AllSpark/MoE)"]
end
CFG --> DESC
MODELS --> CFG
CFG --> CUTLASS
CFG --> TRITON
CFG --> MARLIN
BM --> CUTLASS
TST --> CUTLASS
TST --> TRITON
TST --> MARLIN
```

图示来源
- [vllm/model_executor/layers/fused_moe/config.py:152-803](file://vllm/model_executor/layers/fused_moe/config.py#L152-L803)
- [vllm/model_executor/models/config.py:20-250](file://vllm/model_executor/models/config.py#L20-L250)
- [benchmarks/kernels/benchmark_int8_gemm.py:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)
- [tests/kernels/quantization/test_awq.py:1-200](file://tests/kernels/quantization/test_awq.py#L1-L200)
- [tests/kernels/quantization/test_allspark_gemm.py:1-200](file://tests/kernels/quantization/test_allspark_gemm.py#L1-L200)
- [tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py:1-200](file://tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py#L1-L200)

## 详细组件分析

### 组件A：MoE 融合量化配置与描述
- 功能要点
  - 统一量化描述对象，支持激活/权重分别指定量化类型与分组形状。
  - 工厂函数快速构建常见量化场景（如 INT8_W8A8、INT4_W4A16、FP8_W8A8、NVFP4、MXFP4 等）。
  - 支持 per-tensor/per-token/per-channel/block-wise 等多种分组策略，便于在不同算子上灵活适配。
- 关键接口路径
  - [FusedMoEQuantDesc 定义:152-188](file://vllm/model_executor/layers/fused_moe/config.py#L152-L188)
  - [FusedMoEQuantConfig 定义与属性访问器:191-420](file://vllm/model_executor/layers/fused_moe/config.py#L191-L420)
  - [INT8/W4A16/FP8/W4A8/NVFP4/MXFp4 等配置工厂:550-803](file://vllm/model_executor/layers/fused_moe/config.py#L550-L803)

```mermaid
classDiagram
class FusedMoEQuantDesc {
+dtype
+shape
+scale
+alpha_or_gscale
+zp
+bias
}
class FusedMoEQuantConfig {
+quant_dtype
+weight_quant_dtype
+is_quantized
+is_per_act_token
+per_act_token_quant
+per_out_ch_quant
+is_per_tensor
+block_shape
+is_block_quantized
+a1_scale
+a1_gscale
+a2_scale
+a2_gscale
+w1_scale
+w1_zp
+w1_bias
+w1_precision
+g1_alphas
+w2_scale
+w2_zp
+w2_bias
+w2_precision
+g2_alphas
+use_fp8_w8a8
+use_int8_w8a8
+use_int8_w8a16
+use_fp8_w8a16
+use_int4_w4a16
+use_nvfp4_w4a16
+ocp_mx_scheme
+use_mxfp4_w4a16
+use_mxfp4_w4a4
+use_nvfp4_w4a4
+use_mxfp4_w4a8
+config_name(dtype)
+scale_shape(max_tokens, hidden_dim)
+batched_scale_shape(num_experts, max_tokens, hidden_dim)
}
FusedMoEQuantConfig --> FusedMoEQuantDesc : "包含4个描述对象"
```

图示来源
- [vllm/model_executor/layers/fused_moe/config.py:152-420](file://vllm/model_executor/layers/fused_moe/config.py#L152-L420)

章节来源
- [vllm/model_executor/layers/fused_moe/config.py:152-803](file://vllm/model_executor/layers/fused_moe/config.py#L152-L803)

### 组件B：INT8 权重 + FP16/BF16 激活（W8A16）与 INT8 激活（W8A8）
- 应用场景
  - INT8 权重显著降低显存占用，同时保持激活为 FP16/BF16 或 INT8，以平衡精度与性能。
- 配置入口
  - [int8_w8a16_moe_quant_config:586-610](file://vllm/model_executor/layers/fused_moe/config.py#L586-L610)
  - [int8_w8a8_moe_quant_config:586-610](file://vllm/model_executor/layers/fused_moe/config.py#L586-L610)
- 性能与内存
  - 基准参考：[INT8 GEMM 基准:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)

```mermaid
sequenceDiagram
participant U as "用户代码"
participant CFG as "FusedMoEQuantConfig"
participant KER as "内核(GEMM/MoE)"
U->>CFG : "构建 INT8 W + FP16 A 配置"
CFG-->>KER : "传递量化参数(缩放/零点/分组)"
KER-->>U : "返回量化后的计算结果"
```

图示来源
- [vllm/model_executor/layers/fused_moe/config.py:586-610](file://vllm/model_executor/layers/fused_moe/config.py#L586-L610)
- [benchmarks/kernels/benchmark_int8_gemm.py:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)

章节来源
- [vllm/model_executor/layers/fused_moe/config.py:586-610](file://vllm/model_executor/layers/fused_moe/config.py#L586-L610)
- [benchmarks/kernels/benchmark_int8_gemm.py:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)

### 组件C：INT4 权重 + FP16 激活（W4A16）
- 应用场景
  - INT4 权重进一步压缩显存，通常搭配 FP16 激活以维持精度；适合大模型长上下文与高吞吐场景。
- 配置入口
  - [int4_w4a16_moe_quant_config:785-803](file://vllm/model_executor/layers/fused_moe/config.py#L785-L803)
- 注意事项
  - 需要硬件/内核支持（如 Marlin/Machete/CUTLASS 等），并正确设置分组形状与零点。

```mermaid
flowchart TD
Start(["开始"]) --> BuildCfg["构建 INT4 W + FP16 A 配置"]
BuildCfg --> SelectKernel["选择匹配内核(Marlin/CUTLASS/Triton)"]
SelectKernel --> CheckSupport{"内核支持 INT4 ?"}
CheckSupport --> |是| Run["执行量化 GEMM/MoE"]
CheckSupport --> |否| Fallback["回退到 W8A16 或其他方案"]
Run --> End(["结束"])
Fallback --> End
```

图示来源
- [vllm/model_executor/layers/fused_moe/config.py:785-803](file://vllm/model_executor/layers/fused_moe/config.py#L785-L803)

章节来源
- [vllm/model_executor/layers/fused_moe/config.py:785-803](file://vllm/model_executor/layers/fused_moe/config.py#L785-L803)

### 组件D：激活量化与分组策略
- 分组策略
  - 支持 per-tensor、per-token、per-channel、block-wise 等，按需选择以适配不同算子与精度要求。
- 典型测试
  - [MoE 激活量化（逐 token/分组）测试:1-200](file://tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py#L1-L200)
  - [融合量化 LayerNorm 测试:1-200](file://tests/kernels/core/test_fused_quant_layernorm.py#L1-L200)

```mermaid
flowchart TD
AStart(["输入激活"]) --> Decide{"选择分组策略"}
Decide --> |Per-Tensor| PT["逐张量缩放/零点"]
Decide --> |Per-Token| PTok["逐 token 缩放/零点"]
Decide --> |Per-Channel| PCh["逐通道缩放/零点"]
Decide --> |Block-Wise| Blk["按块缩放/零点"]
PT --> Apply["应用量化并执行算子"]
PTok --> Apply
PCh --> Apply
Blk --> Apply
Apply --> AEnd(["输出量化激活"])
```

图示来源
- [vllm/model_executor/layers/fused_moe/config.py:68-98](file://vllm/model_executor/layers/fused_moe/config.py#L68-L98)
- [tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py:1-200](file://tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py#L1-L200)
- [tests/kernels/core/test_fused_quant_layernorm.py:1-200](file://tests/kernels/core/test_fused_quant_layernorm.py#L1-L200)

章节来源
- [vllm/model_executor/layers/fused_moe/config.py:68-98](file://vllm/model_executor/layers/fused_moe/config.py#L68-L98)
- [tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py:1-200](file://tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py#L1-L200)
- [tests/kernels/core/test_fused_quant_layernorm.py:1-200](file://tests/kernels/core/test_fused_quant_layernorm.py#L1-L200)

### 组件E：模型配置钩子与 KV 缓存对齐
- 作用
  - 在模型初始化阶段，根据量化后端特性调整 KV 缓存的数据类型与块大小，确保内存布局与算子对齐。
- 参考路径
  - [HybridAttentionMamba 配置示例:103-250](file://vllm/model_executor/models/config.py#L103-L250)

章节来源
- [vllm/model_executor/models/config.py:103-250](file://vllm/model_executor/models/config.py#L103-L250)

## 依赖分析
- 组件耦合
  - FusedMoEQuantConfig 依赖 GroupShape 与平台精度类型（如 FP8），并与 Triton/CUTLASS/Marlin 等内核协作。
  - 模型配置钩子影响 KV 缓存布局与块大小，间接影响量化内核的内存访问模式。
- 外部依赖
  - Triton 内核（PrecisionConfig）、CUTLASS、Marlin/Machete 等。

```mermaid
graph LR
CFG["FusedMoEQuantConfig"] --> GS["GroupShape"]
CFG --> PF["平台精度类型(FP8)"]
CFG --> TK["Triton 内核"]
CFG --> CU["CUTLASS 内核"]
CFG --> MR["Marlin/Machete 内核"]
MC["模型配置钩子(models/config.py)"] --> CFG
MC --> KV["KV 缓存布局/块大小"]
```

图示来源
- [vllm/model_executor/layers/fused_moe/config.py:152-420](file://vllm/model_executor/layers/fused_moe/config.py#L152-L420)
- [vllm/model_executor/models/config.py:103-250](file://vllm/model_executor/models/config.py#L103-L250)

章节来源
- [vllm/model_executor/layers/fused_moe/config.py:152-420](file://vllm/model_executor/layers/fused_moe/config.py#L152-L420)
- [vllm/model_executor/models/config.py:103-250](file://vllm/model_executor/models/config.py#L103-L250)

## 性能考量
- INT4 优势
  - 显存占用更低，适合超大模型与长序列；通常搭配 FP16 激活以平衡精度。
- INT8 特点
  - 在精度与性能之间取得良好平衡，广泛适用于大多数场景。
- 基准参考
  - [INT8 GEMM 基准:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)
- 编译与融合
  - 通过编译 Pass 将量化与算子融合，减少中间张量开销，提升吞吐。
  - 参考：[编译端到端量化测试:1-200](file://tests/compile/fusions_e2e/test_tp1_quant.py#L1-L200)、[Silu+Mul 量化融合 Pass 测试:1-200](file://tests/compile/passes/test_silu_mul_quant_fusion.py#L1-L200)

章节来源
- [benchmarks/kernels/benchmark_int8_gemm.py:1-200](file://benchmarks/kernels/benchmark_int8_gemm.py#L1-L200)
- [tests/compile/fusions_e2e/test_tp1_quant.py:1-200](file://tests/compile/fusions_e2e/test_tp1_quant.py#L1-L200)
- [tests/compile/passes/test_silu_mul_quant_fusion.py:1-200](file://tests/compile/passes/test_silu_mul_quant_fusion.py#L1-L200)

## 故障排查指南
- 常见问题
  - 内核不支持 INT4：检查硬件与内核版本，必要时回退到 W8A16。
  - 激活量化导致精度下降：尝试关闭 per-token 或改用 per-tensor。
  - KV 缓存对齐问题：确认模型配置钩子已正确设置块大小与数据类型。
- 定位手段
  - 使用量化测试套件定位问题：[AWQ 测试:1-200](file://tests/kernels/quantization/test_awq.py#L1-L200)、[AllSpark GEMM 测试:1-200](file://tests/kernels/quantization/test_allspark_gemm.py#L1-L200)、[MoE 激活量化测试:1-200](file://tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py#L1-L200)、[融合量化 LayerNorm 测试:1-200](file://tests/kernels/core/test_fused_quant_layernorm.py#L1-L200)。
  - 检查模型加载参数：[模型加载带参数测试:1-200](file://tests/model_executor/test_model_load_with_params.py#L1-L200)。

章节来源
- [tests/kernels/quantization/test_awq.py:1-200](file://tests/kernels/quantization/test_awq.py#L1-L200)
- [tests/kernels/quantization/test_allspark_gemm.py:1-200](file://tests/kernels/quantization/test_allspark_gemm.py#L1-L200)
- [tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py:1-200](file://tests/kernels/moe/test_silu_mul_fp8_quant_deep_gemm.py#L1-L200)
- [tests/kernels/core/test_fused_quant_layernorm.py:1-200](file://tests/kernels/core/test_fused_quant_layernorm.py#L1-L200)
- [tests/model_executor/test_model_load_with_params.py:1-200](file://tests/model_executor/test_model_load_with_params.py#L1-L200)

## 结论
vLLM 的 INT4/INT8 量化通过统一的量化配置与多内核适配，在 GEMM、注意力与 MoE 等关键算子上实现了高密度存储与高效执行。结合分组策略与编译融合，可在显著降低显存占用的同时维持较高推理性能。建议在部署前基于目标硬件与模型进行基准测试，并根据精度需求选择合适的量化方案（如 INT8 W8A8/W8A16 或 INT4 W4A16）。

## 附录
- 配置与参数建议
  - INT8：优先 W8A8/W8A16，兼顾精度与性能；若显存紧张可尝试 INT8 激活。
  - INT4：优先 W4A16，确保内核支持；必要时采用 per-tensor 或 block-wise 以提升稳定性。
- 精度校准
  - 通过基准测试与端到端测试评估误差，逐步微调分组策略与缩放/零点。
- 实际部署建议
  - 在推理阶段结合 LoRA 与量化，参考示例：[LoRA+量化推理示例:1-200](file://examples/offline_inference/lora_with_quantization_inference.py#L1-L200)。
  - 使用编译 Pass 与融合内核提升吞吐，参考测试：[编译端到端量化测试:1-200](file://tests/compile/fusions_e2e/test_tp1_quant.py#L1-L200)、[Silu+Mul 量化融合 Pass 测试:1-200](file://tests/compile/passes/test_silu_mul_quant_fusion.py#L1-L200)。