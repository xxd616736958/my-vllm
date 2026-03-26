# GPTQ 量化

<cite>
**本文引用的文件**
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)
- [gptq_utils.py](file://vllm/model_executor/layers/quantization/utils/gptq_utils.py)
- [gptqmodel.md](file://docs/features/quantization/gptqmodel.md)
- [test_gptq.py](file://tests/kernels/quantization/test_gptq.py)
- [test_gptq_marlin.py](file://tests/models/quantization/test_gptq_marlin.py)
- [test_gptq_v2.py](file://tests/quantization/test_gptq_v2.py)
</cite>

## 目录
1. [引言](#引言)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 引言
本文件系统化梳理 vLLM 中 GPTQ（Gaussian Error Quantization）量化的实现与使用，覆盖从算法原理到工程实现、从权重分块与反量化到推理内核选择与动态配置的全链路。重点说明：
- 基于二阶统计信息的权重近似与量化策略
- vLLM 中 GPTQ 的权重分块、量化参数计算与反量化路径
- GPTQ 与 Marlin 内核的协同与 MoE 支持
- 高精度、高性能与广泛模型兼容性的优势
- 模型加载流程、配置参数与使用示例
- 与其他量化方法的性能与精度对比及常见问题优化建议

## 项目结构
围绕 GPTQ 的相关代码主要分布在以下位置：
- CUDA 内核层：csrc/quantization/gptq 下的 GEMM 与反量化内核
- Python 层：vllm/model_executor/layers/quantization 下的 GPTQ 与 GPTQ Marlin 线性层方法
- 工具与动态配置：gptq_utils 提供动态 per-module 规则与校验
- 文档与示例：docs/features/quantization/gptqmodel.md
- 测试：tests 下的 GPTQ 相关测试用例

```mermaid
graph TB
subgraph "Python 层"
CFG["GPTQConfig<br/>GPTQMarlinConfig"]
LM["GPTQLinearMethod<br/>GPTQMarlinLinearMethod"]
GM["GPTQMarlinMoEMethod"]
UT["gptq_utils<br/>动态规则/校验"]
end
subgraph "CUDA 内核层"
GEMM["q_gemm.cu<br/>GEMM/反量化/重排内核"]
end
subgraph "外部工具与文档"
DOC["gptqmodel.md<br/>量化与运行示例"]
TEST["测试用例<br/>test_gptq*.py"]
end
CFG --> LM
CFG --> GM
LM --> GEMM
GM --> GEMM
UT --> LM
UT --> GM
DOC --> LM
DOC --> GM
TEST --> LM
TEST --> GM
```

图示来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)
- [gptq_utils.py](file://vllm/model_executor/layers/quantization/utils/gptq_utils.py)
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)
- [gptqmodel.md](file://docs/features/quantization/gptqmodel.md)

章节来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)
- [gptq_utils.py](file://vllm/model_executor/layers/quantization/utils/gptq_utils.py)
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)
- [gptqmodel.md](file://docs/features/quantization/gptqmodel.md)

## 核心组件
- GPTQConfig 与 GPTQMarlinConfig：定义位宽、组大小、是否按通道排序、LM Head 是否量化、动态配置、检查点格式等；并提供从配置字典解析、名称与支持 dtype/能力查询。
- GPTQLinearMethod 与 GPTQMarlinLinearMethod：在线性层创建时注册量化权重、尺度、零点与 g_idx，并在前向时调用相应内核执行 GEMM 或 MoE 路径。
- gptq_utils：提供动态 per-module 规则匹配、覆盖与一致性校验，以及根据模块名判断是否量化。
- CUDA 内核 q_gemm.cu：实现 2/3/4/8bit 的 GEMM、反量化、重排与替代路径（重建后用 cuBLAS），并包含权重重排内核。

章节来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)
- [gptq_utils.py](file://vllm/model_executor/layers/quantization/utils/gptq_utils.py)
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)

## 架构总览
GPTQ 在 vLLM 的执行路径如下：
- 加载阶段：从配置与权重中解析 GPTQ 参数，注册 Packed 权重、尺度、零点与 g_idx。
- 前向阶段：根据位宽与激活维度选择内核路径；若使用 ExLLaMA 路径且满足条件，直接进行量化 GEMM；否则通过反量化或替代路径执行。
- MoE 支持：Marlin 路径对 GPTQ-MoE 提供专门的权重重排、尺度处理与专家级应用。

```mermaid
sequenceDiagram
participant U as "用户/引擎"
participant CFG as "GPTQConfig/GPTQMarlinConfig"
participant LM as "GPTQLinearMethod/GPTQMarlinLinearMethod"
participant OPS as "_custom_ops/内核"
participant KER as "CUDA 内核(q_gemm.cu)"
U->>CFG : 解析量化配置
U->>LM : 创建线性层并注册参数
U->>LM : 前向调用
LM->>OPS : gptq_gemm/gptq_marlin_repack 等
OPS->>KER : 选择内核(2/3/4/8bit)
KER-->>OPS : 计算结果
OPS-->>LM : 返回输出
LM-->>U : 输出张量
```

图示来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)

## 详细组件分析

### GPTQConfig 与 GPTQMarlinConfig
- 关键字段与行为
  - 位宽：仅支持 2/3/4/8 bit（其中 4bit 当前存在已知问题，建议使用 Marlin）
  - 组大小：-1 表示整列一组；否则按 group_size 切分
  - 按通道排序：desc_act 控制是否启用激活顺序
  - 动态配置：支持正负匹配的 per-module 规则，覆盖 bits/group_size/desc_act 等
  - 检查点格式：区分 gptq_v1 与 gptq_v2 的零点偏移差异
  - LM Head 量化：可控制是否对输出头进行量化
- 能力与兼容
  - 最低 GPU 能力要求、支持的激活 dtype、配置文件名等
  - 与 Marlin 的兼容性检测与自动转换提示

章节来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)

### GPTQLinearMethod（ExLLaMA 路径）
- 权重量化参数
  - qweight：按 pack_factor 打包的整型权重
  - scales：按组或通道的缩放因子
  - qzeros：按组打包的零点（考虑 v1/v2 格式差异）
  - g_idx：激活顺序下的索引映射
- 前向流程
  - 将输入重塑为二维，调用 ops.gptq_gemm
  - 根据是否 ExLLaMA 就绪与 v2 格式标志选择内核
  - 可选加上 bias

```mermaid
flowchart TD
Start(["前向开始"]) --> CheckReady{"ExLLaMA 就绪?"}
CheckReady --> |是| CallKernel["调用 gptq_gemm(含 v2 格式标志, 位宽)"]
CheckReady --> |否| Skip["跳过 ExLLaMA 路径"]
CallKernel --> AddBias{"有 bias?"}
Skip --> AddBias
AddBias --> |是| Add["加 bias"]
AddBias --> |否| Reshape["重塑回原形状"]
Add --> Reshape
Reshape --> End(["返回输出"])
```

图示来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)

章节来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)

### GPTQMarlinLinearMethod（Marlin 路径）
- 权重量化参数
  - 使用 Marlin 支持的类型（如 4bit/8bit 对称）
  - 自动选择合适的内核（MPLinear/Experts 等）
  - scales/zeros/g_idx 的分片与重复策略
- 前向流程
  - 通过 choose_mp_linear_kernel 选择具体实现
  - apply_weights 调用内核执行 GEMM/MoE

章节来源
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)

### CUDA 内核：q_gemm.cu
- 内核族
  - 2/3/4/8bit 的 GEMM 内核（gemm_half_q_half_gptq_*）
  - 替代路径：反量化后用 cuBLAS（reconstruct_*）
  - 重排内核：shuffle_*（用于 ExLLaMA 权重重排）
- 关键机制
  - 分块与共享内存预取
  - 按组粒度的 scales/zeros 处理
  - v1/v2 零点偏移差异
  - 2/3bit 特殊打包与解包逻辑

```mermaid
classDiagram
class QGemmKernels {
+gemm_half_q_half_gptq_2bit_kernel()
+gemm_half_q_half_gptq_3bit_kernel()
+gemm_half_q_half_gptq_4bit_kernel()
+gemm_half_q_half_gptq_8bit_kernel()
+reconstruct_exllama_*
+shuffle_*
+gemm_half_q_half_alt_*
}
```

图示来源
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)

章节来源
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)

### 动态配置与规则匹配（gptq_utils）
- 动态 per-module 规则
  - 正/负匹配模式（+:/-: 前缀）
  - 覆盖 bits/group_size/desc_act/sym 等
- 一致性校验
  - 检查是否所有融合层分片的量化方案一致
  - 与 fused_mapping 映射配合

章节来源
- [gptq_utils.py](file://vllm/model_executor/layers/quantization/utils/gptq_utils.py)

### MoE 支持（GPTQMarlinMoEMethod）
- 专家级权重与尺度
  - w13/w2 的 qweight/scales/qzeros/g_idx
  - 根据 desc_act 决定是否保留 g_idx 与排序索引
- 权重重排与尺度处理
  - gptq_marlin_moe_repack
  - marlin_moe_permute_scales 与输入全局 scale 处理

章节来源
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)

## 依赖关系分析
- Python 层依赖
  - GPTQConfig/GPTQMarlinConfig 依赖 gptq_utils 进行动态规则与一致性校验
  - LinearMethod 依赖 _custom_ops（由 ops.gptq_* 提供）与 CUDA 内核
- CUDA 内核依赖
  - compat/matrix_view/qdq_* 头文件提供矩阵视图与反量化函数
  - 与 cuBLAS/HIPBLAS 接口交互

```mermaid
graph LR
PY["Python 层<br/>gptq.py/gptq_marlin.py/gptq_utils.py"]
OPS["_custom_ops/ops.*"]
CUDA["CUDA 内核<br/>q_gemm.cu"]
PY --> OPS
OPS --> CUDA
```

图示来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)
- [gptq_utils.py](file://vllm/model_executor/layers/quantization/utils/gptq_utils.py)
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)

章节来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)
- [gptq_utils.py](file://vllm/model_executor/layers/quantization/utils/gptq_utils.py)
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)

## 性能考量
- 内核选择策略
  - 当激活维度较大或位宽较小时，采用“先反量化再 cuBLAS”的替代路径
  - ExLLaMA 路径在小批量与特定位宽下更高效
- 分块与并行
  - 内核使用固定块大小与线程网格划分，充分利用 SM 并行
- MoE 优化
  - Marlin 路径对 MoE 提供专用重排与内核，减少跨设备通信与数据搬运

章节来源
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)

## 故障排查指南
- 4bit 内核问题
  - 已知 4bit GEMM 内核存在缺陷，建议切换至 GPTQ Marlin 或降低位宽
- 维度对齐错误
  - 输入/输出维度必须与 group_size/pack_factor 对齐，否则会抛出异常
- 激活顺序与分片
  - 启用 desc_act 时，行并行场景需特殊处理 qzeros/scales 的分片与就绪状态
- 动态配置冲突
  - 某些模块被显式排除（负匹配）或不同分片量化不一致会导致报错

章节来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_utils.py](file://vllm/model_executor/layers/quantization/utils/gptq_utils.py)

## 结论
vLLM 的 GPTQ 实现通过“ExLLaMA 路径 + 替代反量化路径 + Marlin 路径”的组合，在保证高精度的同时兼顾了推理性能与广泛模型兼容性。借助动态 per-module 配置与严格的维度/一致性校验，用户可在不同硬件与模型上灵活选择最优量化方案。

## 附录

### GPTQ 算法原理与实现要点
- 基于二阶统计信息的权重近似
  - 每个组内计算均值/方差，得到 scales 与零点（zeros），实现对权重分布的近似
- 量化策略
  - 对称/非对称量化，按组打包存储，提高吞吐
- 反量化与 GEMM
  - 内核在设备端完成反量化与乘加，或先重建 FP16 再使用 cuBLAS

章节来源
- [q_gemm.cu](file://csrc/quantization/gptq/q_gemm.cu)

### 模型加载与使用流程
- 加载流程
  - 从 quantize_config.json 读取 bits/group_size/desc_act/checkpoint_format 等
  - 注册 qweight/scales/qzeros/g_idx 参数
  - 若启用 desc_act，首次前向时进行权重重排
- 使用示例
  - 通过 LLM 入口加载 GPTQModel 量化模型，或使用示例脚本进行离线推理

章节来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptqmodel.md](file://docs/features/quantization/gptqmodel.md)

### 配置参数速览
- GPTQConfig
  - weight_bits：2/3/4/8
  - group_size：-1 或正整数
  - desc_act：是否按通道排序
  - lm_head_quantized：是否量化输出头
  - dynamic：动态 per-module 规则
  - checkpoint_format：gptq_v1/gptq_v2
- GPTQMarlinConfig
  - is_sym：是否对称量化
  - 其他与 GPTQConfig 类似，但受 Marlin 能力约束

章节来源
- [gptq.py](file://vllm/model_executor/layers/quantization/gptq.py)
- [gptq_marlin.py](file://vllm/model_executor/layers/quantization/gptq_marlin.py)

### 与其他量化方法的对比与评估
- Marlin 与 Machete：在 Ampere/Hopper 上提供更高吞吐与更低延迟
- 动态量化：允许不同层采用不同位宽/组大小，提升整体精度-效率平衡
- 测试用例参考
  - [test_gptq.py](file://tests/kernels/quantization/test_gptq.py)
  - [test_gptq_marlin.py](file://tests/models/quantization/test_gptq_marlin.py)
  - [test_gptq_v2.py](file://tests/quantization/test_gptq_v2.py)

章节来源
- [gptqmodel.md](file://docs/features/quantization/gptqmodel.md)
- [test_gptq.py](file://tests/kernels/quantization/test_gptq.py)
- [test_gptq_marlin.py](file://tests/models/quantization/test_gptq_marlin.py)
- [test_gptq_v2.py](file://tests/quantization/test_gptq_v2.py)