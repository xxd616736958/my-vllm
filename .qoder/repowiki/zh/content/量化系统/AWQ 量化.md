# AWQ 量化

<cite>
**本文引用的文件**
- [vllm/model_executor/layers/quantization/awq.py](file://vllm/model_executor/layers/quantization/awq.py)
- [vllm/model_executor/layers/quantization/awq_marlin.py](file://vllm/model_executor/layers/quantization/awq_marlin.py)
- [vllm/model_executor/layers/quantization/awq_triton.py](file://vllm/model_executor/layers/quantization/awq_triton.py)
- [vllm/model_executor/layers/quantization/base_config.py](file://vllm/model_executor/layers/quantization/base_config.py)
- [vllm/model_executor/layers/linear.py](file://vllm/model_executor/layers/linear.py)
- [csrc/quantization/awq/dequantize.cuh](file://csrc/quantization/awq/dequantize.cuh)
- [docs/features/quantization/auto_awq.md](file://docs/features/quantization/auto_awq.md)
- [tests/kernels/quantization/test_awq.py](file://tests/kernels/quantization/test_awq.py)
- [tests/models/quantization/test_awq.py](file://tests/models/quantization/test_awq.py)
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
本文件系统性梳理 vLLM 中的 Activation-aware Weight Quantization（AWQ）量化实现，围绕以下目标展开：
- 解释 AWQ 的理论基础与在 vLLM 中的落地方式：如何利用激活值分布信息指导权重量化，以降低量化误差。
- 详述 vLLM 中 AWQ 的实现路径：线性层与 MoE 层的量化配置、权重加载与格式转换、推理时的解码与 GEMM 路径选择。
- 对比 AWQ 与训练后量化（Post-Training Quantization, PTQ），并给出使用建议与性能调优要点。
- 提供可操作的使用方法、配置项与常见问题排查思路。

## 项目结构
与 AWQ 相关的核心代码分布在如下模块：
- Python 层量化配置与线性层方法：awq.py、awq_marlin.py、awq_triton.py、base_config.py、linear.py
- CUDA/Triton 内核：dequantize.cuh、awq_triton.py（内核函数）
- 文档与测试：auto_awq.md、test_awq.py（内核）、test_awq.py（模型）

```mermaid
graph TB
subgraph "Python 层"
A["awq.py<br/>AWQConfig / AWQLinearMethod"]
B["awq_marlin.py<br/>AWQMarlinConfig / AWQMarlinLinearMethod / AWQMarlinMoEMethod"]
C["awq_triton.py<br/>awq_dequantize_triton / awq_gemm_triton"]
D["base_config.py<br/>QuantizationConfig / QuantizeMethodBase"]
E["linear.py<br/>LinearBase / 支持 AWQ 的权重加载"]
end
subgraph "内核层"
F["dequantize.cuh<br/>CUDA dequantize_s4_to_fp16x2"]
end
subgraph "文档与测试"
G["auto_awq.md<br/>AutoAWQ 使用说明"]
H["test_awq.py<br/>内核测试"]
I["test_awq.py<br/>模型一致性测试"]
end
A --> D
B --> D
E --> A
E --> B
A --> F
A --> C
B --> F
B --> C
G --> A
H --> A
I --> A
```

图表来源
- [vllm/model_executor/layers/quantization/awq.py:32-279](file://vllm/model_executor/layers/quantization/awq.py#L32-L279)
- [vllm/model_executor/layers/quantization/awq_marlin.py:67-791](file://vllm/model_executor/layers/quantization/awq_marlin.py#L67-L791)
- [vllm/model_executor/layers/quantization/awq_triton.py:11-338](file://vllm/model_executor/layers/quantization/awq_triton.py#L11-L338)
- [vllm/model_executor/layers/quantization/base_config.py:18-192](file://vllm/model_executor/layers/quantization/base_config.py#L18-L192)
- [vllm/model_executor/layers/linear.py:45-64](file://vllm/model_executor/layers/linear.py#L45-L64)
- [csrc/quantization/awq/dequantize.cuh:17-99](file://csrc/quantization/awq/dequantize.cuh#L17-L99)
- [docs/features/quantization/auto_awq.md:1-83](file://docs/features/quantization/auto_awq.md#L1-L83)
- [tests/kernels/quantization/test_awq.py:11-49](file://tests/kernels/quantization/test_awq.py#L11-L49)
- [tests/models/quantization/test_awq.py:21-135](file://tests/models/quantization/test_awq.py#L21-L135)

章节来源
- [vllm/model_executor/layers/quantization/awq.py:32-279](file://vllm/model_executor/layers/quantization/awq.py#L32-L279)
- [vllm/model_executor/layers/quantization/awq_marlin.py:67-791](file://vllm/model_executor/layers/quantization/awq_marlin.py#L67-L791)
- [vllm/model_executor/layers/quantization/awq_triton.py:11-338](file://vllm/model_executor/layers/quantization/awq_triton.py#L11-L338)
- [vllm/model_executor/layers/quantization/base_config.py:18-192](file://vllm/model_executor/layers/quantization/base_config.py#L18-L192)
- [vllm/model_executor/layers/linear.py:45-64](file://vllm/model_executor/layers/linear.py#L45-L64)
- [csrc/quantization/awq/dequantize.cuh:17-99](file://csrc/quantization/awq/dequantize.cuh#L17-L99)
- [docs/features/quantization/auto_awq.md:1-83](file://docs/features/quantization/auto_awq.md#L1-L83)
- [tests/kernels/quantization/test_awq.py:11-49](file://tests/kernels/quantization/test_awq.py#L11-L49)
- [tests/models/quantization/test_awq.py:21-135](file://tests/models/quantization/test_awq.py#L21-L135)

## 核心组件
- AWQConfig：定义 AWQ 的位宽、分组大小、零点与跳过层列表；提供从模型配置解析量化方法的能力，并支持 MoE 的 Marlin 后端回退策略。
- AWQLinearMethod：面向线性层的量化方法，负责创建打包后的整数量化权重、零点与尺度参数，并在推理时根据输入规模选择最优执行路径（CUDA 或 Triton）。
- AWQMarlinConfig / AWQMarlinLinearMethod / AWQMarlinMoEMethod：面向 Marlin 内核的 AWQ 适配，负责将 AutoAWQ 格式权重重排为 Marlin 所需布局，处理尺度与零点的转置，并在支持条件下直接使用高性能 Marlin GEMM。
- AWQTrition（Triton 内核）：提供基于 Triton 的解码与 GEMM 实现，作为 CUDA 内核的备选方案。
- 基础配置与线性层基类：QuantizationConfig、QuantizeMethodBase、LinearBase/LinearMethodBase，统一了权重创建、加载与推理调用接口。

章节来源
- [vllm/model_executor/layers/quantization/awq.py:32-279](file://vllm/model_executor/layers/quantization/awq.py#L32-L279)
- [vllm/model_executor/layers/quantization/awq_marlin.py:67-791](file://vllm/model_executor/layers/quantization/awq_marlin.py#L67-L791)
- [vllm/model_executor/layers/quantization/awq_triton.py:11-338](file://vllm/model_executor/layers/quantization/awq_triton.py#L11-L338)
- [vllm/model_executor/layers/quantization/base_config.py:18-192](file://vllm/model_executor/layers/quantization/base_config.py#L18-L192)
- [vllm/model_executor/layers/linear.py:141-180](file://vllm/model_executor/layers/linear.py#L141-L180)

## 架构总览
vLLM 在运行时根据模型配置选择合适的 AWQ 推理路径：
- 若硬件与分组大小满足 Marlin 条件，则优先使用 AWQMarlinLinearMethod/ AWQMarlinMoEMethod，通过重排权重与尺度进入 Marlin 内核，获得更高吞吐。
- 否则回退到 AWQLinearMethod，内部根据输入张量大小选择 CUDA 内核或 Triton 内核进行解码与乘加。

```mermaid
sequenceDiagram
participant Loader as "权重加载器"
participant Layer as "线性层/ MoE 层"
participant Method as "AWQ 方法"
participant Ops as "自定义算子/内核"
participant GPU as "GPU"
Loader->>Layer : 注册 qweight/scales/qzeros
Layer->>Method : process_weights_after_loading()
alt Marlin 可用
Method->>Ops : awq_marlin_repack / 权重重排
Method->>Ops : marlin_permute_scales / marlin_zp 转置
else 回退 AWQ
Method->>Method : 选择 awq_dequantize / awq_gemm
end
Layer->>Method : apply(x, bias)
Method->>Ops : awq_dequantize / awq_gemm
Ops->>GPU : 执行解码与 GEMM
GPU-->>Ops : 输出
Ops-->>Layer : 结果张量
Layer-->>Loader : 返回输出
```

图表来源
- [vllm/model_executor/layers/quantization/awq.py:250-279](file://vllm/model_executor/layers/quantization/awq.py#L250-L279)
- [vllm/model_executor/layers/quantization/awq_marlin.py:359-440](file://vllm/model_executor/layers/quantization/awq_marlin.py#L359-L440)
- [vllm/model_executor/layers/quantization/awq_triton.py:233-337](file://vllm/model_executor/layers/quantization/awq_triton.py#L233-L337)

## 详细组件分析

### AWQConfig 与 AWQLinearMethod
- 配置约束：当前仅支持 4bit 权重量化；group_size=-1 表示按输入维度整除；输出通道需能被 pack_factor 整除。
- 权重参数：
  - qweight：按 pack_factor 打包的整数权重
  - qzeros：按组对齐的零点（用于有零点的 AWQ）
  - scales：按组与输出通道的缩放因子
- 推理路径选择：当输入 token 数较大时走 awq_dequantize + torch.matmul；否则走 awq_gemm，避免额外解码开销。

```mermaid
classDiagram
class QuantizationConfig {
+get_name()
+get_supported_act_dtypes()
+get_min_capability()
+get_config_filenames()
+from_config(config)
+get_quant_method(layer, prefix)
}
class AWQConfig {
+weight_bits
+group_size
+zero_point
+modules_to_not_convert
+get_quant_method(layer, prefix)
}
class QuantizeMethodBase {
+create_weights(layer, ...)
+apply(layer, ...)
+process_weights_after_loading(layer)
}
class AWQLinearMethod {
+create_weights(...)
+process_weights_after_loading(layer)
+apply(layer, x, bias)
}
class LinearBase {
+quant_config
+quant_method
}
AWQConfig --> QuantizationConfig
AWQLinearMethod --> QuantizeMethodBase
LinearBase --> AWQConfig : "选择方法"
LinearBase --> AWQLinearMethod : "实例化"
```

图表来源
- [vllm/model_executor/layers/quantization/awq.py:32-279](file://vllm/model_executor/layers/quantization/awq.py#L32-L279)
- [vllm/model_executor/layers/quantization/base_config.py:69-153](file://vllm/model_executor/layers/quantization/base_config.py#L69-L153)
- [vllm/model_executor/layers/linear.py:231-283](file://vllm/model_executor/layers/linear.py#L231-L283)

章节来源
- [vllm/model_executor/layers/quantization/awq.py:32-279](file://vllm/model_executor/layers/quantization/awq.py#L32-L279)
- [vllm/model_executor/layers/quantization/base_config.py:69-153](file://vllm/model_executor/layers/quantization/base_config.py#L69-L153)
- [vllm/model_executor/layers/linear.py:231-283](file://vllm/model_executor/layers/linear.py#L231-L283)

### AWQMarlinConfig 与 Marlin 适配
- 兼容性检查：在构造阶段验证 GPU 架构、位宽、group_size 与零点设置是否满足 Marlin 要求。
- 权重重排：将 AutoAWQ 格式的 qweight/scales/zeros 重排为 Marlin 所需布局；必要时对尺度进行缩放与全局缩放因子处理。
- 输入类型适配：支持 float8_e4m3fn、int8 等输入类型，必要时进行预处理与转置。
- MoE 支持：提供 AWQMarlinMoEMethod，针对 w13/w2 分支分别重排权重与尺度，并在 LoRA 场景下可切换到模块化专家内核。

```mermaid
flowchart TD
Start(["加载权重后处理开始"]) --> CheckSupport["检查 Marlin 兼容性"]
CheckSupport --> |不兼容| Fallback["回退 AWQ 线性方法"]
CheckSupport --> |兼容| Repack["awq_marlin_repack 重排权重"]
Repack --> PermScales["marlin_permute_scales 转置尺度"]
PermScales --> Zp["awq_to_marlin_zero_points 转置零点"]
Zp --> Preprocess{"输入类型需要预处理？"}
Preprocess --> |是| DoPre["marlin_int4_fp8_preprocess / 缩放"]
Preprocess --> |否| SkipPre["跳过"]
DoPre --> Apply["调用 Marlin GEMM"]
SkipPre --> Apply
Apply --> End(["完成"])
Fallback --> End
```

图表来源
- [vllm/model_executor/layers/quantization/awq_marlin.py:359-440](file://vllm/model_executor/layers/quantization/awq_marlin.py#L359-L440)
- [vllm/model_executor/layers/quantization/awq_marlin.py:557-666](file://vllm/model_executor/layers/quantization/awq_marlin.py#L557-L666)

章节来源
- [vllm/model_executor/layers/quantization/awq_marlin.py:67-791](file://vllm/model_executor/layers/quantization/awq_marlin.py#L67-L791)

### Triton 内核与 CUDA 内核
- Triton 解码与 GEMM：提供 awq_dequantize_triton 与 awq_gemm_triton，支持特定 group_size 列表与 split_k_iters 并行度。
- CUDA 内核：dequantize.cuh 中的 dequantize_s4_to_fp16x2 将 4bit 权重解码为半精度向量，配合 awq_dequantize/awq_gemm 使用。
- 运行时选择：AWQLinearMethod 在 apply 时根据输入规模选择 CUDA 或 Triton 路径。

```mermaid
sequenceDiagram
participant L as "AWQLinearMethod"
participant T as "Triton 内核"
participant C as "CUDA 内核"
participant X as "输入张量"
L->>L : 计算 num_tokens
alt 大批量推理
L->>C : awq_dequantize(qweight, scales, qzeros)
C-->>L : 解码后的全精度权重
L->>L : torch.matmul(X, W_deq)
else 小批量推理
L->>T : awq_gemm_triton(X, qweight, scales, qzeros, split_k)
T-->>L : 直接得到结果
end
```

图表来源
- [vllm/model_executor/layers/quantization/awq.py:255-279](file://vllm/model_executor/layers/quantization/awq.py#L255-L279)
- [vllm/model_executor/layers/quantization/awq_triton.py:233-337](file://vllm/model_executor/layers/quantization/awq_triton.py#L233-L337)
- [csrc/quantization/awq/dequantize.cuh:17-99](file://csrc/quantization/awq/dequantize.cuh#L17-L99)

章节来源
- [vllm/model_executor/layers/quantization/awq_triton.py:11-338](file://vllm/model_executor/layers/quantization/awq_triton.py#L11-L338)
- [csrc/quantization/awq/dequantize.cuh:17-99](file://csrc/quantization/awq/dequantize.cuh#L17-L99)
- [tests/kernels/quantization/test_awq.py:11-49](file://tests/kernels/quantization/test_awq.py#L11-L49)

### 权重量化与激活分布的关系
- AWQ 的核心思想是在量化前估计激活分布，据此选择每组权重的零点与尺度，使量化后的权重更接近原浮点权重的分布，从而降低重建误差。
- vLLM 中的实现通过加载预计算的 scales 与 qzeros 完成，无需在推理时收集激活统计；因此具备“无需额外训练”的特点。
- 由于权重与零点/尺度在离线阶段已确定，推理时只需按组解码并进行矩阵乘法，从而兼顾精度与效率。

章节来源
- [vllm/model_executor/layers/quantization/awq.py:175-279](file://vllm/model_executor/layers/quantization/awq.py#L175-L279)
- [vllm/model_executor/layers/quantization/awq_marlin.py:359-440](file://vllm/model_executor/layers/quantization/awq_marlin.py#L359-L440)

## 依赖关系分析
- 线性层注册：AWQ 与 AWQMarlin 均在权重加载支持列表中，确保加载流程一致。
- 方法选择：LinearBase 根据 QuantizationConfig 返回对应方法；AWQConfig 对于 FusedMoE 层会尝试 Marlin 兼容路径，不满足则回退到其他实现。
- 内核依赖：AWQLinearMethod 依赖 _custom_ops（awq_dequantize/awq_gemm）；AWQMarlinMethod 依赖 marlin 系列重排与 GEMM 算子；Triton 路径依赖 triton.jit 内核。

```mermaid
graph LR
LB["LinearBase"] --> AC["AWQConfig"]
LB --> AMC["AWQMarlinConfig"]
AC --> ALM["AWQLinearMethod"]
AMC --> AM["AWQMarlinLinearMethod"]
AMC --> AMoE["AWQMarlinMoEMethod"]
ALM --> Ops["_custom_ops"]
AM --> Ops
AMoE --> Ops
ALM --> Tr["Triton 内核"]
AM --> Tr
```

图表来源
- [vllm/model_executor/layers/linear.py:45-64](file://vllm/model_executor/layers/linear.py#L45-L64)
- [vllm/model_executor/layers/quantization/awq.py:95-141](file://vllm/model_executor/layers/quantization/awq.py#L95-L141)
- [vllm/model_executor/layers/quantization/awq_marlin.py:174-220](file://vllm/model_executor/layers/quantization/awq_marlin.py#L174-L220)

章节来源
- [vllm/model_executor/layers/linear.py:45-64](file://vllm/model_executor/layers/linear.py#L45-L64)
- [vllm/model_executor/layers/quantization/awq.py:95-141](file://vllm/model_executor/layers/quantization/awq.py#L95-L141)
- [vllm/model_executor/layers/quantization/awq_marlin.py:174-220](file://vllm/model_executor/layers/quantization/awq_marlin.py#L174-L220)

## 性能考量
- 内核选择启发式：当批量 token 数达到阈值时，先解码再 matmul 可减少重复解码开销；小批量时直接在内核中解码可减少内存带宽。
- Marlin 后端：在满足条件时优先使用 Marlin，可显著提升吞吐；注意输入类型与 group_size 的匹配。
- Triton 路径：在 CUDA 不可用或调试场景下可启用 Triton 内核；可通过环境变量控制是否使用 Triton AWQ。
- MoE 场景：Marlin MoE 支持 w13/w2 分支独立重排与尺度处理，LoRA 开启时可切换到模块化专家内核。

章节来源
- [vllm/model_executor/layers/quantization/awq.py:268-279](file://vllm/model_executor/layers/quantization/awq.py#L268-L279)
- [vllm/model_executor/layers/quantization/awq_marlin.py:420-440](file://vllm/model_executor/layers/quantization/awq_marlin.py#L420-L440)
- [tests/kernels/quantization/test_awq.py:11-49](file://tests/kernels/quantization/test_awq.py#L11-L49)

## 故障排查指南
- 不支持的 GPU 架构：AWQ/ Marlin 最低要求为 Turing（能力号 75）。若报错提示不支持，请确认设备能力号。
- group_size 对齐错误：当 group_size 与输入维度不整除或并行度导致输出通道无法被 pack_factor 整除时会抛出异常。请检查模型配置与张量并行设置。
- AutoAWQ 模型格式：Marlin 路径需要 AutoAWQ 格式权重，加载后会进行重排；如出现形状不匹配，检查权重文件与 group_size 是否一致。
- Triton 内核不可用：若未安装 Triton 或设备不支持，可禁用 Triton AWQ；内核测试会检测相关算子是否存在。

章节来源
- [vllm/model_executor/layers/quantization/awq.py:72-76](file://vllm/model_executor/layers/quantization/awq.py#L72-L76)
- [vllm/model_executor/layers/quantization/awq.py:191-204](file://vllm/model_executor/layers/quantization/awq.py#L191-L204)
- [vllm/model_executor/layers/quantization/awq_marlin.py:101-103](file://vllm/model_executor/layers/quantization/awq_marlin.py#L101-L103)
- [tests/kernels/quantization/test_awq.py:11-49](file://tests/kernels/quantization/test_awq.py#L11-L49)

## 结论
vLLM 的 AWQ 实现以“离线计算、在线高效”为核心设计：通过加载预计算的 scales 与 qzeros，在推理时按组解码并进行 GEMM，既避免了训练期的额外成本，又能在不同硬件与输入规模下自动选择最优内核路径。Marlin 后端进一步提升了吞吐，而 Triton 内核提供了灵活的备选方案。结合合理的 group_size 与输入类型配置，AWQ 能在多模型架构上稳定获得高精度与低延迟的收益。

## 附录

### 使用方法与配置选项
- 使用 AutoAWQ 生成 4bit 模型（参考文档），然后在 vLLM 中以 quantization=awq 加载。
- 关键配置项：
  - bits（权重位宽，默认 4）
  - group_size（分组大小，-1 表示按输入维度整除）
  - zero_point（是否使用零点）
  - modules_to_not_convert（跳过量化的模块名列表）
- 运行示例与命令行参数可参考文档中的示例。

章节来源
- [docs/features/quantization/auto_awq.md:1-83](file://docs/features/quantization/auto_awq.md#L1-L83)
- [vllm/model_executor/layers/quantization/awq.py:85-93](file://vllm/model_executor/layers/quantization/awq.py#L85-L93)

### 与训练后量化的对比
- AWQ 属于 PTQ，但其“激活感知”体现在离线阶段对激活分布的估计与零点/尺度的优化，推理时不需再次收集激活统计。
- 相比传统 PTQ，AWQ 在相同位宽下通常能保持更高精度；相比训练加速量化（QAT），AWQ 更易部署且无需微调。

章节来源
- [vllm/model_executor/layers/quantization/awq.py:35-36](file://vllm/model_executor/layers/quantization/awq.py#L35-L36)

### 实际应用案例
- 文档与测试展示了如何使用 AWQ 模型进行推理与图像理解任务的一致性验证，可作为快速上手的参考。

章节来源
- [docs/features/quantization/auto_awq.md:47-82](file://docs/features/quantization/auto_awq.md#L47-L82)
- [tests/models/quantization/test_awq.py:21-135](file://tests/models/quantization/test_awq.py#L21-L135)