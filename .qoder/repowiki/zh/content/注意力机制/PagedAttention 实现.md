# PagedAttention 实现

<cite>
**本文引用的文件**
- [paged_attention_v1.cu](file://csrc/attention/paged_attention_v1.cu)
- [paged_attention_v2.cu](file://csrc/attention/paged_attention_v2.cu)
- [attention.py](file://vllm/model_executor/layers/attention/attention.py)
- [attention.py（配置）](file://vllm/config/attention.py)
- [kv_cache_interface.py](file://vllm/v1/kv_cache_interface.py)
- [benchmark_paged_attention.py](file://benchmarks/kernels/benchmark_paged_attention.py)
</cite>

## 目录
1. [引言](#引言)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [组件详解](#组件详解)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录：配置与调优建议](#附录配置与调优建议)

## 引言
本文件系统性梳理 vLLM 中 PagedAttention 的实现，围绕分页内存管理、连续内存分配策略、页面表管理机制展开；对比 PagedAttentionV1 与 V2 的差异与演进；解释分页策略在页面大小选择、页面分配与回收上的实现细节；并总结相较传统注意力机制在内存占用、缓存命中率与带宽利用方面的优势。最后给出配置参数说明与性能调优建议，并通过基准脚本路径指引正确使用 PagedAttention。

## 项目结构
与 PagedAttention 直接相关的代码主要分布在以下位置：
- CUDA 核心内核与启动器：csrc/attention/paged_attention_v1.cu、csrc/attention/paged_attention_v2.cu
- Python 层注意力模块与量化/缩放支持：vllm/model_executor/layers/attention/attention.py
- 注意力后端与后端选择逻辑：vllm/config/attention.py
- KV 缓存规格与页面尺寸计算：vllm/v1/kv_cache_interface.py
- 内核基准测试脚本：benchmarks/kernels/benchmark_paged_attention.py

```mermaid
graph TB
subgraph "Python 层"
PY_ATTN["attention.py<br/>注意力层与量化缩放"]
CFG["attention.py配置<br/>注意力后端配置"]
KVSPEC["kv_cache_interface.py<br/>KV 规格与页面大小"]
end
subgraph "CUDA 内核"
V1["paged_attention_v1.cu<br/>V1 启动器与内核入口"]
V2["paged_attention_v2.cu<br/>V2 启动器与内核入口"]
end
subgraph "基准"
BM["benchmark_paged_attention.py<br/>内核基准脚本"]
end
PY_ATTN --> V1
PY_ATTN --> V2
CFG --> PY_ATTN
KVSPEC --> PY_ATTN
BM --> V1
BM --> V2
```

**图表来源**
- [attention.py](file://vllm/model_executor/layers/attention/attention.py)
- [attention.py（配置）](file://vllm/config/attention.py)
- [kv_cache_interface.py](file://vllm/v1/kv_cache_interface.py)
- [paged_attention_v1.cu](file://csrc/attention/paged_attention_v1.cu)
- [paged_attention_v2.cu](file://csrc/attention/paged_attention_v2.cu)
- [benchmark_paged_attention.py](file://benchmarks/kernels/benchmark_paged_attention.py)

**章节来源**
- [paged_attention_v1.cu:1-187](file://csrc/attention/paged_attention_v1.cu#L1-L187)
- [paged_attention_v2.cu:1-197](file://csrc/attention/paged_attention_v2.cu#L1-L197)
- [attention.py:1-200](file://vllm/model_executor/layers/attention/attention.py#L1-L200)
- [attention.py（配置）:1-76](file://vllm/config/attention.py#L1-L76)
- [kv_cache_interface.py:1-500](file://vllm/v1/kv_cache_interface.py#L1-L500)
- [benchmark_paged_attention.py:1-252](file://benchmarks/kernels/benchmark_paged_attention.py#L1-L252)

## 核心组件
- PagedAttentionV1 启动器与内核入口：负责根据头维、块大小、是否稀疏化等参数选择并调度对应模板内核，计算注意力输出。
- PagedAttentionV2 启动器与内核入口：引入分区（partition）思想，先在内核中计算每段的局部最大值与指数和，再由归约内核合并，以降低共享内存压力并提升长序列稳定性。
- 注意力层与量化缩放：在 Python 层设置默认缩放因子、处理 KV 缓存量化方法与权重加载，支撑 FP8 等后端。
- KV 规格与页面大小：定义页面字节大小、最大内存占用估算、不同注意力类型的页面尺寸计算方式。
- 基准脚本：提供统一的内核调用入口与参数构造，便于对比 V1/V2 性能。

**章节来源**
- [paged_attention_v1.cu:46-125](file://csrc/attention/paged_attention_v1.cu#L46-L125)
- [paged_attention_v2.cu:46-131](file://csrc/attention/paged_attention_v2.cu#L46-L131)
- [attention.py:117-175](file://vllm/model_executor/layers/attention/attention.py#L117-L175)
- [kv_cache_interface.py:19-122](file://vllm/v1/kv_cache_interface.py#L19-L122)
- [benchmark_paged_attention.py:26-182](file://benchmarks/kernels/benchmark_paged_attention.py#L26-L182)

## 架构总览
下图展示了从 Python 层到 CUDA 内核的调用链路，以及 V1/V2 的关键差异（共享内存需求、是否引入分区与归约）：

```mermaid
sequenceDiagram
participant Py as "Python 层<br/>attention.py"
participant Op as "自定义算子接口<br/>ops.*_attention_*"
participant V1 as "V1 启动器<br/>paged_attention_v1.cu"
participant V2 as "V2 启动器<br/>paged_attention_v2.cu"
participant K1 as "V1 内核"
participant K2 as "V2 内核"
participant KR as "V2 归约内核"
Py->>Op : 调用 paged_attention_vX(...)
Op->>V1 : V1 路径无归约
Op->>V2 : V2 路径含分区与归约
V1->>K1 : 计算注意力输出共享内存受限
V2->>K2 : 分区计算局部最大/指数和
K2->>KR : 归约合并得到最终输出
```

**图表来源**
- [attention.py](file://vllm/model_executor/layers/attention/attention.py)
- [paged_attention_v1.cu:46-125](file://csrc/attention/paged_attention_v1.cu#L46-L125)
- [paged_attention_v2.cu:46-131](file://csrc/attention/paged_attention_v2.cu#L46-L131)

## 组件详解

### PagedAttentionV1：单次内核完成注意力
- 输入张量维度与布局：查询张量、键/值缓存张量、块表、序列长度等。
- 共享内存规划：按最大序列长度的对齐块大小计算 logits 缓冲与输出缓冲的最大需求，取二者较大者作为共享内存大小。
- 线程/网格配置：按头数与批大小设置 grid，固定线程数，按头尺寸进行模板特化以减少编译时间。
- 稀疏化支持：可选的块稀疏模式参数，用于加速特定结构的注意力。

```mermaid
flowchart TD
Start(["进入 V1 启动器"]) --> Parse["解析输入张量与参数"]
Parse --> Grid["设置 grid/threads 并计算共享内存大小"]
Grid --> Dispatch{"头尺寸匹配？"}
Dispatch --> |是| Launch["调用模板内核"]
Dispatch --> |否| Error["报错：不支持的头尺寸"]
Launch --> End(["结束"])
Error --> End
```

**图表来源**
- [paged_attention_v1.cu:46-125](file://csrc/attention/paged_attention_v1.cu#L46-L125)

**章节来源**
- [paged_attention_v1.cu:46-125](file://csrc/attention/paged_attention_v1.cu#L46-L125)

### PagedAttentionV2：分区 + 归约的稳定性与扩展性
- 分区策略：将序列按分区大小切分为多个片段，分别计算局部最大值与指数和，降低单次共享内存压力。
- 双阶段执行：第一阶段内核计算中间结果；第二阶段归约内核将各分区结果聚合为最终输出。
- 共享内存拆分：内核与归约内核分别计算各自所需的共享内存大小，避免 V1 的峰值压力。
- 参数兼容：与 V1 相同的输入布局与可选稀疏化参数。

```mermaid
flowchart TD
S(["进入 V2 启动器"]) --> Part["计算分区数量"]
Part --> GridK["设置内核 grid含分区维度"]
Part --> GridR["设置归约 grid"]
GridK --> K1["内核：分区 logits 最大/指数和"]
GridR --> KR["归约：合并分区结果"]
K1 --> Merge["输出最终注意力"]
KR --> Merge
Merge --> E(["结束"])
```

**图表来源**
- [paged_attention_v2.cu:46-131](file://csrc/attention/paged_attention_v2.cu#L46-L131)

**章节来源**
- [paged_attention_v2.cu:46-131](file://csrc/attention/paged_attention_v2.cu#L46-L131)

### Python 层：注意力与量化缩放
- 默认缩放因子初始化：为 Q/K/V/概率等提供默认缩放因子，支持在权重加载后更新。
- KV 缓存量化方法：当启用量化时，注册并创建 KV 缓存权重，确保在设备侧可用。
- 与后端选择：通过注意力配置枚举与自动选择逻辑，决定使用哪种注意力后端。

```mermaid
classDiagram
class Attention {
+num_heads : int
+head_size : int
+scale : float
+num_kv_heads : int
+alibi_slopes : list
+kv_cache_dtype : str
+_k_scale : Tensor
+_v_scale : Tensor
+_q_scale : Tensor
+_prob_scale : Tensor
+set_default_quant_scales()
+_init_kv_cache_quant()
}
```

**图表来源**
- [attention.py:117-175](file://vllm/model_executor/layers/attention/attention.py#L117-L175)

**章节来源**
- [attention.py:117-175](file://vllm/model_executor/layers/attention/attention.py#L117-L175)

### KV 规格与页面大小
- 页面大小字节计算：基于块大小、头数、头尺寸与数据类型计算真实页面大小。
- 最大内存占用估算：结合模型最大上下文长度与并行度，计算所需页面数量与总内存。
- 不同注意力类型：全注意力、滑动窗口、分块本地注意力等均有各自的页面大小与占用估算规则。

```mermaid
flowchart TD
A["输入：块大小、头数、头尺寸、dtype"] --> B["计算单页字节数"]
B --> C{"是否指定填充页大小？"}
C --> |是| D["返回填充页大小"]
C --> |否| E["返回真实页大小"]
E --> F["结合最大上下文长度与并行度估算总内存"]
```

**图表来源**
- [kv_cache_interface.py:72-122](file://vllm/v1/kv_cache_interface.py#L72-L122)

**章节来源**
- [kv_cache_interface.py:72-122](file://vllm/v1/kv_cache_interface.py#L72-L122)

### 基准脚本：正确使用 PagedAttention
- 参数构造：随机生成块表、KV 缓存张量、序列长度等。
- V1/V2 调用路径：根据版本选择对应算子调用，V2 需要额外准备中间张量（exp_sums、max_logits、tmp_output）。
- 设备与平台适配：针对 ROCm 平台调整分区大小与路径。

```mermaid
sequenceDiagram
participant U as "用户"
participant BM as "benchmark_paged_attention.py"
participant Ops as "ops.*_attention_*"
U->>BM : 指定版本/参数
BM->>BM : 构造输入张量与块表
BM->>Ops : 调用 paged_attention_vX(...)
Ops-->>BM : 返回输出
BM-->>U : 输出平均耗时
```

**图表来源**
- [benchmark_paged_attention.py:26-182](file://benchmarks/kernels/benchmark_paged_attention.py#L26-L182)

**章节来源**
- [benchmark_paged_attention.py:26-182](file://benchmarks/kernels/benchmark_paged_attention.py#L26-L182)

## 依赖关系分析
- Python 层依赖注意力配置与 KV 规格，决定后端选择与页面大小。
- CUDA 启动器依赖 Python 层传入的张量布局、缩放因子与可选稀疏参数。
- V2 在 V1 基础上增加分区与归约阶段，降低共享内存峰值，提升长序列稳定性。

```mermaid
graph LR
CFG["注意力配置<br/>attention.py配置"] --> PY["注意力层<br/>attention.py"]
KVS["KV 规格<br/>kv_cache_interface.py"] --> PY
PY --> V1["V1 启动器<br/>paged_attention_v1.cu"]
PY --> V2["V2 启动器<br/>paged_attention_v2.cu"]
V1 --> K1["V1 内核"]
V2 --> K2["V2 内核"]
V2 --> KR["V2 归约内核"]
```

**图表来源**
- [attention.py（配置）](file://vllm/config/attention.py)
- [attention.py](file://vllm/model_executor/layers/attention/attention.py)
- [kv_cache_interface.py](file://vllm/v1/kv_cache_interface.py)
- [paged_attention_v1.cu](file://csrc/attention/paged_attention_v1.cu)
- [paged_attention_v2.cu](file://csrc/attention/paged_attention_v2.cu)

**章节来源**
- [attention.py（配置）:1-76](file://vllm/config/attention.py#L1-L76)
- [attention.py:1-200](file://vllm/model_executor/layers/attention/attention.py#L1-L200)
- [kv_cache_interface.py:1-500](file://vllm/v1/kv_cache_interface.py#L1-L500)
- [paged_attention_v1.cu:1-187](file://csrc/attention/paged_attention_v1.cu#L1-L187)
- [paged_attention_v2.cu:1-197](file://csrc/attention/paged_attention_v2.cu#L1-L197)

## 性能考量
- 内存使用减少：分页将 KV 缓存按块组织，避免为每个序列分配连续大块内存，显著降低碎片化与峰值显存占用。
- 缓存命中率提升：块大小与页面布局更贴合注意力访问模式，提高缓存局部性。
- 带宽利用率改善：V2 的分区与归约策略降低共享内存峰值，减少 bank 冲突与吞吐瓶颈。
- 头尺寸与块大小特化：针对常用头尺寸与块大小进行模板特化，减少编译时间并提升运行效率。
- 稀疏化支持：可选的块稀疏参数在特定注意力结构中进一步提升吞吐。

[本节为通用性能讨论，无需列出具体文件来源]

## 故障排查指南
- 头尺寸不支持：V1/V2 启动器仅对特定头尺寸进行模板特化，若使用未覆盖的头尺寸会触发错误。请检查模型配置或切换至支持的头尺寸。
- 分区大小与平台：V2 在 ROCm 上默认使用较小分区大小，若遇到异常可参考基准脚本中的平台适配逻辑。
- KV 缓存 dtype 与量化：KV 缓存量化需与后端一致，且注意缩放因子的加载与更新流程，避免推理时出现数值异常。
- 稀疏化参数：启用块稀疏时需确保参数组合有效，否则可能导致内核无法调度。

**章节来源**
- [paged_attention_v1.cu:121-124](file://csrc/attention/paged_attention_v1.cu#L121-L124)
- [paged_attention_v2.cu:127-130](file://csrc/attention/paged_attention_v2.cu#L127-L130)
- [benchmark_paged_attention.py:86-92](file://benchmarks/kernels/benchmark_paged_attention.py#L86-L92)
- [attention.py:166-174](file://vllm/model_executor/layers/attention/attention.py#L166-L174)

## 结论
PagedAttention 通过分页内存管理与连续内存分配策略，显著降低了长序列推理的显存峰值与碎片化；V2 在 V1 基础上引入分区与归约，进一步缓解共享内存压力并提升稳定性；配合 KV 规格与页面大小的合理设计，整体在内存占用、缓存命中与带宽利用方面具备明显优势。通过基准脚本与正确的参数配置，可快速验证与调优 PagedAttention 的性能表现。

[本节为总结性内容，无需列出具体文件来源]

## 附录：配置与调优建议
- 注意力后端选择：可通过注意力配置枚举控制后端选择，必要时强制指定 Flash-Attention 版本以适配硬件能力。
- KV 缓存 dtype：在支持的平台上启用 FP8 KV 缓存可进一步节省显存，但需确保缩放因子正确加载与传播。
- 分区大小（V2）：在长序列场景下适当增大分区大小可提升吞吐，但在某些平台上需遵循平台默认值或自行调整。
- 块大小与头尺寸：优先使用模型常用的块大小与头尺寸组合，以获得最佳编译与运行效率。
- 基准脚本使用：通过基准脚本可对比 V1/V2 的内核耗时，辅助定位性能瓶颈与参数调优方向。

**章节来源**
- [attention.py（配置）:12-76](file://vllm/config/attention.py#L12-L76)
- [benchmark_paged_attention.py:202-252](file://benchmarks/kernels/benchmark_paged_attention.py#L202-L252)