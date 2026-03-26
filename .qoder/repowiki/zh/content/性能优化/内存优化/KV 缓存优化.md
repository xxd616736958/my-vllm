# KV 缓存优化

<cite>
**本文引用的文件**
- [csrc/cache.h](file://csrc/cache.h)
- [csrc/cache_kernels.cu](file://csrc/cache_kernels.cu)
- [csrc/cache_kernels_fused.cu](file://csrc/cache_kernels_fused.cu)
- [vllm/v1/kv_cache_interface.py](file://vllm/v1/kv_cache_interface.py)
- [vllm/v1/core/kv_cache_manager.py](file://vllm/v1/core/kv_cache_manager.py)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py](file://vllm/v1/attention/backends/mla/flashmla_sparse.py)
- [benchmarks/kernels/benchmark_reshape_and_cache.py](file://benchmarks/kernels/benchmark_reshape_and_cache.py)
- [benchmarks/kernels/benchmark_reshape_and_cache_flash.py](file://benchmarks/kernels/benchmark_reshape_and_cache_flash.py)
- [tests/kernels/test_cache_kernels.py](file://tests/kernels/test_cache_kernels.py)
- [tests/v1/core/test_kv_cache_metrics.py](file://tests/v1/core/test_kv_cache_metrics.py)
- [tests/v1/core/test_kv_cache_utils.py](file://tests/v1/core/test_kv_cache_utils.py)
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
本文件面向 KV 缓存优化，系统化梳理 vLLM 在 KV 缓存上的内存布局、管理策略、压缩与稀疏化、淘汰与共享、预取与预热、监控统计以及卸载机制，并给出配置与调优建议及优化案例与性能对比方法。内容以仓库中的内核实现、接口定义与运行时管理为核心，辅以基准测试与单元测试作为验证参考。

## 项目结构
围绕 KV 缓存的关键代码分布在以下层次：
- C++/CUDA 层：内核接口声明与实现（缓存写入、拼接、量化、收集等）
- Python 接口层：KV 缓存规格、块表与组配置
- 运行时管理层：KV 缓存分配、回收、前缀缓存、事件与度量
- 后端注意力实现：针对 MLA 等后端的 KV 缓存格式与工作区
- 基准与测试：内核性能基准与功能正确性测试

```mermaid
graph TB
subgraph "内核与接口(C++)"
CH["csrc/cache.h"]
CK["csrc/cache_kernels.cu"]
CKF["csrc/cache_kernels_fused.cu"]
end
subgraph "接口与配置(Python)"
IF["vllm/v1/kv_cache_interface.py"]
KM["vllm/v1/core/kv_cache_manager.py"]
end
subgraph "注意力后端"
MLA["vllm/v1/attention/backends/mla/flashmla_sparse.py"]
end
subgraph "基准与测试"
BR1["benchmarks/kernels/benchmark_reshape_and_cache.py"]
BR2["benchmarks/kernels/benchmark_reshape_and_cache_flash.py"]
TS1["tests/kernels/test_cache_kernels.py"]
TS2["tests/v1/core/test_kv_cache_metrics.py"]
TS3["tests/v1/core/test_kv_cache_utils.py"]
end
CH --> CK
CH --> CKF
IF --> KM
KM --> CK
KM --> CKF
IF --> MLA
BR1 --> CK
BR2 --> CK
TS1 --> CK
TS2 --> KM
TS3 --> KM
```

图示来源
- [csrc/cache.h:1-90](file://csrc/cache.h#L1-L90)
- [csrc/cache_kernels.cu:1-800](file://csrc/cache_kernels.cu#L1-L800)
- [csrc/cache_kernels_fused.cu:1-280](file://csrc/cache_kernels_fused.cu#L1-L280)
- [vllm/v1/kv_cache_interface.py:1-500](file://vllm/v1/kv_cache_interface.py#L1-L500)
- [vllm/v1/core/kv_cache_manager.py:1-514](file://vllm/v1/core/kv_cache_manager.py#L1-L514)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:1-800](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L1-L800)

章节来源
- [csrc/cache.h:1-90](file://csrc/cache.h#L1-L90)
- [csrc/cache_kernels.cu:1-800](file://csrc/cache_kernels.cu#L1-L800)
- [csrc/cache_kernels_fused.cu:1-280](file://csrc/cache_kernels_fused.cu#L1-L280)
- [vllm/v1/kv_cache_interface.py:1-500](file://vllm/v1/kv_cache_interface.py#L1-L500)
- [vllm/v1/core/kv_cache_manager.py:1-514](file://vllm/v1/core/kv_cache_manager.py#L1-L514)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:1-800](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L1-L800)

## 核心组件
- KV 缓存内核接口与实现：提供 reshape_and_cache、reshape_and_cache_flash、concat_and_cache_mla、concat_and_cache_mla_rope_fused、gather/cp_gather 等内核，支持不同布局与量化格式。
- KV 规格与页面大小计算：通过 KVCacheSpec 及其子类描述块大小、页大小、最大内存占用等，统一不同注意力类型的缓存规格。
- KV 缓存管理器：负责块池、前缀缓存查找、块分配与回收、事件与度量采集。
- MLA 后端与稀疏 KV：定义 MLA 的特殊 KV 存储格式（如 fp8_ds_mla），并提供混合/分离的 FP8/BF16 前缀路径与工作区管理。

章节来源
- [csrc/cache.h:13-90](file://csrc/cache.h#L13-L90)
- [csrc/cache_kernels.cu:582-758](file://csrc/cache_kernels.cu#L582-L758)
- [csrc/cache_kernels_fused.cu:200-280](file://csrc/cache_kernels_fused.cu#L200-L280)
- [vllm/v1/kv_cache_interface.py:19-321](file://vllm/v1/kv_cache_interface.py#L19-L321)
- [vllm/v1/core/kv_cache_manager.py:106-514](file://vllm/v1/core/kv_cache_manager.py#L106-L514)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:64-135](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L64-L135)

## 架构总览
KV 缓存从“规格定义”到“内核执行”，再到“运行时管理”的完整链路如下：

```mermaid
sequenceDiagram
participant S as "调度器/请求"
participant IF as "KV 规格接口(KVCacheSpec)"
participant M as "KV 缓存管理器(KVCacheManager)"
participant K as "KV 内核(reshape/gather/concat)"
participant B as "注意力后端(MLA/其他)"
S->>IF : 查询/合并规格(块大小/页大小/最大内存)
IF-->>S : 返回统一规格对象
S->>M : 请求分配/回收/前缀命中
M->>M : 查找前缀缓存/移除跳过块/计算需分配块数
M->>K : 调用 reshape_and_cache/flash/concat 等内核
K-->>M : 写入/拼接完成
M-->>S : 返回块ID/槽映射
S->>B : 提供块表/槽映射/索引
B->>K : 按需收集/上转换/稀疏采样
K-->>B : 输出注意力结果
```

图示来源
- [vllm/v1/kv_cache_interface.py:19-321](file://vllm/v1/kv_cache_interface.py#L19-L321)
- [vllm/v1/core/kv_cache_manager.py:176-388](file://vllm/v1/core/kv_cache_manager.py#L176-L388)
- [csrc/cache_kernels.cu:582-758](file://csrc/cache_kernels.cu#L582-L758)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:532-800](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L532-L800)

## 详细组件分析

### 组件一：KV 缓存内核与数据布局
- reshape_and_cache/reshape_and_cache_flash：按 token 将 Q/K/V 写入分页块缓存，支持不同布局（NHD/HND）与量化缩放。
- concat_and_cache_mla/concat_and_cache_mla_rope_fused：将 NoPE 与 RoPE 部分拼接到 MLA 的联合缓存，支持 fp8_ds_mla 的 656 字节/块定制格式。
- gather/cp_gather：根据块表与序列信息收集 KV，支持 BF16 上转换与索引量化提取。
- indexer_k_quant_and_cache：对 K 向量进行索引量化并写入缓存，同时记录每量化块的 scale。

```mermaid
flowchart TD
Start(["进入 reshape_and_cache"]) --> CheckSlot["检查槽映射是否有效"]
CheckSlot --> |无效| Exit["返回"]
CheckSlot --> |有效| CalcBlock["计算块号与块内偏移"]
CalcBlock --> Layout{"布局选择"}
Layout --> |NHD| CopyNHD["向量化复制键/值(按头/向量粒度)"]
Layout --> |HND| CopyHND["按头步进复制(按线程束)"]
CopyNHD --> Scale{"是否量化缩放"}
CopyHND --> Scale
Scale --> |是| ApplyScale["按 scale 转换存储"]
Scale --> |否| Store["直接存储"]
ApplyScale --> Done(["完成"])
Store --> Done
```

图示来源
- [csrc/cache_kernels.cu:142-288](file://csrc/cache_kernels.cu#L142-L288)
- [csrc/cache_kernels.cu:582-758](file://csrc/cache_kernels.cu#L582-L758)

章节来源
- [csrc/cache.h:13-90](file://csrc/cache.h#L13-L90)
- [csrc/cache_kernels.cu:142-288](file://csrc/cache_kernels.cu#L142-L288)
- [csrc/cache_kernels.cu:582-758](file://csrc/cache_kernels.cu#L582-L758)
- [csrc/cache_kernels_fused.cu:200-280](file://csrc/cache_kernels_fused.cu#L200-L280)

### 组件二：KV 规格与页面大小计算
- KVCacheSpec/AttentionSpec/FullAttentionSpec/MLAAttentionSpec：定义块大小、头数、头维度、数据类型、滑动窗口/分块参数、页大小与最大内存占用。
- 页面大小与最大内存占用：基于块大小、头数、头维度、数据类型与并行度计算，用于预算与分配。

```mermaid
classDiagram
class KVCacheSpec {
+int block_size
+page_size_bytes() int
+max_memory_usage_bytes(vllm_config) int
+copy_with_new_block_size(size) Self
+merge(specs) Self
}
class AttentionSpec {
+int num_kv_heads
+int head_size
+dtype dtype
+int|None page_size_padded
+real_page_size_bytes() int
+page_size_bytes() int
}
class FullAttentionSpec {
+int head_size_v
+int|None sliding_window
+int|None attention_chunk_size
+max_memory_usage_bytes(vllm_config) int
}
class MLAAttentionSpec {
+str|None cache_dtype_str
+real_page_size_bytes() int
+merge(specs) Self
}
KVCacheSpec <|-- AttentionSpec
AttentionSpec <|-- FullAttentionSpec
FullAttentionSpec <|-- MLAAttentionSpec
```

图示来源
- [vllm/v1/kv_cache_interface.py:19-321](file://vllm/v1/kv_cache_interface.py#L19-L321)

章节来源
- [vllm/v1/kv_cache_interface.py:19-321](file://vllm/v1/kv_cache_interface.py#L19-L321)

### 组件三：KV 缓存管理器与前缀缓存
- 前缀缓存查找：基于 block hashes 查找最长缓存命中，避免重复计算最后 token。
- 分配与回收：根据需分配 token 数、外部已计算 token、前瞻 token 等，计算块数并分配；支持延迟缓存与跨步事件。
- 度量与事件：记录前缀缓存命中、回收事件、新块零值等。

```mermaid
sequenceDiagram
participant R as "请求(Request)"
participant M as "KVCacheManager"
participant C as "协调器/块池"
R->>M : get_computed_blocks()
M->>C : find_longest_cache_hit(block_hashes, max_len)
C-->>M : 返回命中块与命中长度
M-->>R : 返回KVCacheBlocks与命中数
R->>M : allocate_slots(new_tokens, lookahead, external)
M->>C : remove_skipped_blocks()
M->>C : get_num_blocks_to_allocate(...)
alt 有足够空闲块
M->>C : allocate_new_blocks(...)
M->>C : cache_blocks(...) (可选)
C-->>M : 新块列表
M-->>R : KVCacheBlocks
else 不足
C-->>M : 返回 None
M-->>R : 暂不可调度
end
```

图示来源
- [vllm/v1/core/kv_cache_manager.py:176-388](file://vllm/v1/core/kv_cache_manager.py#L176-L388)

章节来源
- [vllm/v1/core/kv_cache_manager.py:106-514](file://vllm/v1/core/kv_cache_manager.py#L106-L514)
- [tests/v1/core/test_kv_cache_utils.py:1-200](file://tests/v1/core/test_kv_cache_utils.py#L1-L200)
- [tests/v1/core/test_kv_cache_metrics.py:1-200](file://tests/v1/core/test_kv_cache_metrics.py#L1-L200)

### 组件四：MLA 稀疏 KV 与 FP8 存储
- fp8_ds_mla：每块 656 字节，NoPE(512B)+Scale(16B)+RoPE(128B)，支持索引量化与 RoPE 融合写入。
- 前缀/解码路径：小头数场景采用混合批处理（全部视为单批），大头数场景采用分离前缀/BF16工作区 + FP8 解码。
- 工作区：为前缀 BF16 上转换预留工作区，按最大模型长度与固定系数估算。

```mermaid
flowchart TD
A["输入: q,kv_c,k_pe,索引"] --> B["RoPE 融合: q_pe/k_pe"]
B --> C{"KV 缓存格式"}
C --> |fp8_ds_mla| D["NoPE打包+Tile Scale写入<br/>RoPE原值写入"]
C --> |BF16| E["直接写入BF16"]
D --> F["索引转换: 全局槽/工作区偏移"]
E --> F
F --> G["MLA 稀疏注意力计算"]
G --> H["输出注意力结果"]
```

图示来源
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:64-135](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L64-L135)
- [csrc/cache_kernels_fused.cu:200-280](file://csrc/cache_kernels_fused.cu#L200-L280)

章节来源
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:64-135](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L64-L135)
- [csrc/cache_kernels_fused.cu:200-280](file://csrc/cache_kernels_fused.cu#L200-L280)

## 依赖关系分析
- 接口层依赖：KV 规格接口被运行时管理器与注意力后端共同使用，确保块大小、页大小与内存预算一致。
- 内核依赖：管理器通过接口提供的规格驱动内核参数（布局、步长、量化缩放），内核再写入/读取缓存。
- 后端依赖：MLA 后端依赖特定 KV 格式与工作区，内核提供融合写入能力。

```mermaid
graph LR
IF["KV 规格接口"] --> KM["KV 缓存管理器"]
KM --> CK["KV 缓存内核"]
IF --> MLA["MLA 后端"]
MLA --> CK
```

图示来源
- [vllm/v1/kv_cache_interface.py:19-321](file://vllm/v1/kv_cache_interface.py#L19-L321)
- [vllm/v1/core/kv_cache_manager.py:106-514](file://vllm/v1/core/kv_cache_manager.py#L106-L514)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:532-800](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L532-L800)

章节来源
- [vllm/v1/kv_cache_interface.py:19-321](file://vllm/v1/kv_cache_interface.py#L19-L321)
- [vllm/v1/core/kv_cache_manager.py:106-514](file://vllm/v1/core/kv_cache_manager.py#L106-L514)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:532-800](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L532-L800)

## 性能考量
- 内存带宽与向量化：内核利用向量化与对齐复制减少访存次数，NHD 布局下按元素粒度向量化，HND 布局下按头步进与线程束协作。
- 量化与缩放：FP8 缩放在内核中按块/头粒度应用，避免额外主机同步；索引量化支持按块 scale 记录，便于后续提取。
- 布局与步长：HND 与 NHD 布局在内核中分别优化，合理设置 head_stride/head_size 与 kv_scale_stride 可提升吞吐。
- 工作区与上转换：MLA 前缀 BF16 上转换使用工作区，需按最大模型长度与固定系数估算，避免 OOM。
- 块大小与页大小：增大块大小可降低页表开销，但会增加未命中惩罚；需结合模型长度与并发度权衡。

章节来源
- [csrc/cache_kernels.cu:142-288](file://csrc/cache_kernels.cu#L142-L288)
- [csrc/cache_kernels.cu:614-672](file://csrc/cache_kernels.cu#L614-L672)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:210-218](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L210-L218)

## 故障排查指南
- 设备一致性与拷贝：swap_blocks 要求源/目的设备组合合法，block_mapping 必须在 CPU，否则触发同步。
- 槽映射与填充：slot_mapping 可为 -1 表示填充，内核需跳过无效槽；注意 CUDA 图形下 key.size(0) 与 slot_mapping.size(0) 的差异。
- 量化格式校验：fp8_ds_mla 的 kv_lora_rank/pe_dim/页宽需满足约束；scale 数量与布局需匹配。
- 前缀缓存命中：若命中导致最后 token 重算，需确认块对齐限制与统计口径。

章节来源
- [csrc/cache_kernels.cu:34-73](file://csrc/cache_kernels.cu#L34-L73)
- [csrc/cache_kernels.cu:637-646](file://csrc/cache_kernels.cu#L637-L646)
- [csrc/cache_kernels.cu:716-732](file://csrc/cache_kernels.cu#L716-L732)
- [vllm/v1/core/kv_cache_manager.py:192-216](file://vllm/v1/core/kv_cache_manager.py#L192-L216)

## 结论
本优化方案以“规格统一 + 内核高效 + 管理有序 + 后端适配”为主线，覆盖 KV 缓存的布局、压缩、淘汰、共享、预取与监控等关键环节。通过 FP8/索引量化、MLA 稀疏格式与工作区上转换，显著降低显存占用与访存压力；通过前缀缓存与块池管理，提升并发与吞吐稳定性；通过基准与测试保障正确性与可复现性。

## 附录

### KV 缓存压缩技术
- 量化压缩：FP8 缩放存储，支持 per-tile 或 per-head scale；索引量化记录每量化块 scale，便于后续提取。
- 稀疏表示：MLA 的 fp8_ds_mla 将 NoPE/RoPE 分区存储，NoPE 使用 8bit 定点并分 tile 记录 scale，RoPE 保持高精度。
- 增量更新：通过 concat_and_cache_mla_rope_fused 融合写入，避免多次访存；gather/cp_gather 支持按需上转换与提取。

章节来源
- [csrc/cache_kernels.cu:128-140](file://csrc/cache_kernels.cu#L128-L140)
- [csrc/cache_kernels.cu:438-499](file://csrc/cache_kernels.cu#L438-L499)
- [csrc/cache_kernels.cu:700-758](file://csrc/cache_kernels.cu#L700-L758)
- [csrc/cache_kernels_fused.cu:200-280](file://csrc/cache_kernels_fused.cu#L200-L280)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:64-76](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L64-L76)

### 淘汰策略与前缀缓存
- 前缀缓存：基于 block hashes 查找最长命中，避免重算尾 token；支持统计命中与预取。
- 块回收：按需移除滑窗外或跳过块，延迟缓存与跨步事件配合，减少抖动。

章节来源
- [vllm/v1/core/kv_cache_manager.py:176-388](file://vllm/v1/core/kv_cache_manager.py#L176-L388)
- [tests/v1/core/test_kv_cache_metrics.py:1-200](file://tests/v1/core/test_kv_cache_metrics.py#L1-L200)

### 预取与预热机制
- 预热：通过提前分配块与写入热点序列，降低首次延迟。
- 预测：MLA 后端的 top-k 采样与索引缓冲有助于减少全量注意力计算。
- 基准：使用基准脚本评估 reshape_and_cache/flash 性能，指导块大小与布局选择。

章节来源
- [benchmarks/kernels/benchmark_reshape_and_cache.py:1-200](file://benchmarks/kernels/benchmark_reshape_and_cache.py#L1-L200)
- [benchmarks/kernels/benchmark_reshape_and_cache_flash.py:1-200](file://benchmarks/kernels/benchmark_reshape_and_cache_flash.py#L1-L200)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:251-264](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L251-L264)

### 缓存共享与复用
- 多模型共享：KVCacheGroupSpec 将多层共享同一块表，统一管理。
- 跨请求复用：前缀缓存命中与块池复用，减少重复分配。
- 内存复用：延迟缓存与块回收配合，最大化块利用率。

章节来源
- [vllm/v1/kv_cache_interface.py:462-472](file://vllm/v1/kv_cache_interface.py#L462-L472)
- [vllm/v1/core/kv_cache_manager.py:106-154](file://vllm/v1/core/kv_cache_manager.py#L106-L154)

### 监控与统计
- 前缀缓存命中统计：PrefixCacheStats 记录命中/预取/抢占等指标。
- 度量采集：KVCacheMetricsCollector 与事件队列提供运行时观测。

章节来源
- [vllm/v1/core/kv_cache_manager.py:164-174](file://vllm/v1/core/kv_cache_manager.py#L164-L174)
- [tests/v1/core/test_kv_cache_metrics.py:1-200](file://tests/v1/core/test_kv_cache_metrics.py#L1-L200)

### 卸载机制与内存压力处理
- CPU-GPU 迁移：swap_blocks 支持设备间块级拷贝，block_mapping 在 CPU 以避免频繁同步。
- 内存压力：通过块池使用率阈值与回收策略控制；MLA 前缀 BF16 工作区按上限估算，防止 OOM。

章节来源
- [csrc/cache_kernels.cu:34-73](file://csrc/cache_kernels.cu#L34-L73)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:210-218](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L210-L218)

### 配置与调优建议
- 块大小：结合 max_model_len 与并发度，优先保证页表开销与块对齐；对长上下文适当增大块。
- 布局选择：NHD 更易向量化，HND 适合多头场景；kv_scale_stride 与 head_stride 需匹配。
- 量化策略：FP8 缩放按块/头粒度配置；索引量化在 K 维度上按量化块大小记录 scale。
- MLA 参数：fp8_ds_mla 仅适用于特定后端；头数较小时采用混合批处理，避免 BF16 前缀的头对齐开销。
- 基准验证：使用基准脚本对比不同布局/量化/块大小下的吞吐与延迟，结合测试用例验证正确性。

章节来源
- [vllm/v1/kv_cache_interface.py:71-87](file://vllm/v1/kv_cache_interface.py#L71-L87)
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:507-513](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L507-L513)
- [benchmarks/kernels/benchmark_reshape_and_cache.py:1-200](file://benchmarks/kernels/benchmark_reshape_and_cache.py#L1-L200)
- [benchmarks/kernels/benchmark_reshape_and_cache_flash.py:1-200](file://benchmarks/kernels/benchmark_reshape_and_cache_flash.py#L1-L200)
- [tests/kernels/test_cache_kernels.py:1-200](file://tests/kernels/test_cache_kernels.py#L1-L200)

### 优化案例与性能对比
- 案例：在 MLA 后端启用 fp8_ds_mla，结合索引量化与 RoPE 融合写入，减少显存占用与访存次数。
- 对比：对比 NHD/HND 布局与不同块大小在相同数据集上的吞吐/延迟；对比混合/分离前缀路径在不同头数下的性能。
- 基准流程：准备数据 → 选择内核与布局 → 运行基准脚本 → 分析指标 → 回归测试 → 调参迭代。

章节来源
- [vllm/v1/attention/backends/mla/flashmla_sparse.py:64-135](file://vllm/v1/attention/backends/mla/flashmla_sparse.py#L64-L135)
- [benchmarks/kernels/benchmark_reshape_and_cache.py:1-200](file://benchmarks/kernels/benchmark_reshape_and_cache.py#L1-L200)
- [benchmarks/kernels/benchmark_reshape_and_cache_flash.py:1-200](file://benchmarks/kernels/benchmark_reshape_and_cache_flash.py#L1-L200)
- [tests/kernels/test_cache_kernels.py:1-200](file://tests/kernels/test_cache_kernels.py#L1-L200)