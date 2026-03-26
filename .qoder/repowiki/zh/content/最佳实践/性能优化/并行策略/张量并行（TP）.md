# 张量并行（TP）

<cite>
**本文引用的文件**
- [vllm/config/parallel.py](file://vllm/config/parallel.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/distributed/utils.py](file://vllm/distributed/utils.py)
- [vllm/model_executor/layers/vocab_parallel_embedding.py](file://vllm/model_executor/layers/vocab_parallel_embedding.py)
- [vllm/lora/layers/column_parallel_linear.py](file://vllm/lora/layers/column_parallel_linear.py)
- [vllm/lora/layers/row_parallel_linear.py](file://vllm/lora/layers/row_parallel_linear.py)
- [vllm/lora/layers/vocal_parallel_embedding.py](file://vllm/lora/layers/vocal_parallel_embedding.py)
- [vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py](file://vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py)
- [vllm/model_executor/kernels/linear/mixed_precision/cutlass.py](file://vllm/model_executor/kernels/linear/mixed_precision/cutlass.py)
- [vllm/model_executor/kernels/linear/mixed_precision/cpu.py](file://vllm/model_executor/kernels/linear/mixed_precision/cpu.py)
- [vllm/model_executor/kernels/linear/mixed_precision/dynamic_4bit.py](file://vllm/model_executor/kernels/linear/mixed_precision/dynamic_4bit.py)
- [vllm/_custom_ops.py](file://vllm/_custom_ops.py)
- [benchmarks/attention_benchmarks/mla_runner.py](file://benchmarks/attention_benchmarks/mla_runner.py)
- [benchmarks/attention_benchmarks/benchmark.py](file://benchmarks/attention_benchmarks/benchmark.py)
- [benchmarks/attention_benchmarks/common.py](file://benchmarks/attention_benchmarks/common.py)
- [benchmarks/kernels/benchmark_lora.py](file://benchmarks/kernels/benchmark_lora.py)
- [benchmarks/cutlass_benchmarks/w8a8_benchmarks.py](file://benchmarks/cutlass_benchmarks/w8a8_benchmarks.py)
- [benchmarks/cutlass_benchmarks/sparse_benchmarks.py](file://benchmarks/cutlass_benchmarks/sparse_benchmarks.py)
- [benchmarks/kernels/benchmark_machete.py](file://benchmarks/kernels/benchmark_machete.py)
- [benchmarks/kernels/benchmark_device_communicators.py](file://benchmarks/kernels/benchmark_device_communicators.py)
- [tests/distributed/test_comm_ops.py](file://tests/distributed/test_comm_ops.py)
- [tests/distributed/test_custom_all_reduce.py](file://tests/distributed/test_custom_all_reduce.py)
- [tests/distributed/test_distributed_oot.py](file://tests/distributed/test_distributed_oot.py)
- [tests/compile/fusions_e2e/common.py](file://tests/compile/fusions_e2e/common.py)
- [tests/models/language/generation/test_common.py](file://tests/models/language/generation/test_common.py)
- [tests/models/multimodal/generation/test_common.py](file://tests/models/multimodal/generation/test_common.py)
- [tests/models/multimodal/processing/test_common.py](file://tests/models/multimodal/processing/test_common.py)
- [docs/configuration/engine_args.md](file://docs/configuration/engine_args.md)
- [docs/configuration/optimization.md](file://docs/configuration/optimization.md)
- [docs/serving/parallelism_scaling.md](file://docs/serving/parallelism_scaling.md)
- [docs/design/arch_overview.md](file://docs/design/arch_overview.md)
- [docs/design/attention_backends.md](file://docs/design/attention_backends.md)
- [docs/design/custom_op.md](file://docs/design/custom_op.md)
- [docs/design/fusions.md](file://docs/design/fusions.md)
- [docs/design/hybrid_kv_cache_manager.md](file://docs/design/hybrid_kv_cache_manager.md)
- [docs/design/paged_attention.md](file://docs/design/paged_attention.md)
- [docs/design/torch_compile.md](file://docs/design/torch_compile.md)
- [docs/design/multiprocessing.md](file://docs/design/multiprocessing.md)
- [docs/design/optimization_levels.md](file://docs/design/optimization_levels.md)
- [docs/design/p2p_nccl_connector.md](file://docs/design/p2p_nccl_connector.md)
- [docs/design/logits_processors.md](file://docs/design/logits_processors.md)
- [docs/design/lora_resolver_plugins.md](file://docs/design/lora_resolver_plugins.md)
- [docs/design/expert_parallel_deployment.md](file://docs/design/expert_parallel_deployment.md)
- [docs/design/context_parallel_deployment.md](file://docs/design/context_parallel_deployment.md)
- [docs/design/data_parallel_deployment.md](file://docs/design/data_parallel_deployment.md)
- [docs/design/disaggregated_prefill.md](file://docs/design/disaggregated_prefill.md)
- [docs/design/disaggregated_encoder.md](file://docs/design/disaggregated_encoder.md)
- [docs/design/metrics.md](file://docs/design/metrics.md)
- [docs/design/mm_processing.md](file://docs/design/mm_processing.md)
- [docs/design/model_runner_v2.md](file://docs/design/model_runner_v2.md)
- [docs/design/moe_kernel_features.md](file://docs/design/moe_kernel_features.md)
- [docs/design/serving/context_parallel_deployment.md](file://docs/design/serving/context_parallel_deployment.md)
- [docs/design/serving/data_parallel_deployment.md](file://docs/design/serving/data_parallel_deployment.md)
- [docs/design/serving/expert_parallel_deployment.md](file://docs/design/serving/expert_parallel_deployment.md)
- [docs/design/serving/offline_inference.md](file://docs/design/serving/offline_inference.md)
- [docs/design/serving/openai_compatible_server.md](file://docs/design/serving/openai_compatible_server.md)
- [docs/design/serving/parallelism_scaling.md](file://docs/design/serving/parallelism_scaling.md)
- [docs/design/serving/parallelism_scaling.md](file://docs/design/serving/parallelism_scaling.md)
- [docs/design/serving/parallelism_scaling.md](file://docs/design/serving/parallelism_scaling.md)
</cite>

## 目录
1. [引言](#引言)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考量](#性能考量)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)
10. [附录](#附录)

## 引言
本文件系统性阐述 vLLM 中的张量并行（Tensor Parallelism, TP）技术与实现，覆盖以下主题：
- 核心原理：如何在多 GPU 上对模型权重与激活进行切分，如何通过并行计算加速前向与反向传播。
- 实现机制：权重切分策略、前向传播中的并行计算、反向传播中的梯度聚合。
- 配置参数详解：并行度设置、通信优化、内存管理等。
- 不同模型架构的优化策略：以 Transformer 为主，兼顾 CNN 等场景的通用思路。
- 性能调优与故障排除：吞吐、延迟与显存影响，以及与其他并行策略的组合。

## 项目结构
围绕 TP 的关键代码分布在如下模块：
- 并行配置与拓扑：vllm/config/parallel.py
- 分布式状态与组协调：vllm/distributed/parallel_state.py、vllm/distributed/utils.py
- 通信算子封装：vllm/distributed/communication_op.py
- 权重切分与层实现：vllm/model_executor/layers/*、vllm/lora/layers/*
- 混合精度线性核与量化：vllm/model_executor/kernels/linear/mixed_precision/*
- 自定义算子桥接：vllm/_custom_ops.py
- 基准与测试：benchmarks/*、tests/distributed/*

```mermaid
graph TB
subgraph "配置与拓扑"
P["ParallelConfig<br/>并行拓扑与参数"]
end
subgraph "分布式运行时"
PS["parallel_state.GroupCoordinator<br/>进程组与通信封装"]
U["utils.stateless_init_torch_distributed_process_group<br/>无状态组初始化"]
end
subgraph "通信算子"
CO["communication_op<br/>all_reduce/all_gather/reduce_scatter"]
end
subgraph "层与权重切分"
EMB["VocabParallelEmbedding<br/>词表维度并行"]
CPM["ColumnParallelLinear<br/>列并行线性层"]
RPM["RowParallelLinear<br/>行并行线性层"]
end
subgraph "混合精度与量化内核"
MPK["MPLinearKernel"]
CUT["cutlass.py"]
CPUK["cpu.py"]
DYN["dynamic_4bit.py"]
end
subgraph "基准与测试"
BM["benchmarks/*"]
TS["tests/distributed/*"]
end
P --> PS
PS --> CO
PS --> U
CO --> EMB
CO --> CPM
CO --> RPM
EMB --> MPK
CPM --> CUT
RPM --> CPUK
MPK --> DYN
BM --> TS
```

图示来源
- [vllm/config/parallel.py](file://vllm/config/parallel.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)
- [vllm/distributed/utils.py](file://vllm/distributed/utils.py)
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/model_executor/layers/vocab_parallel_embedding.py](file://vllm/model_executor/layers/vocab_parallel_embedding.py)
- [vllm/lora/layers/column_parallel_linear.py](file://vllm/lora/layers/column_parallel_linear.py)
- [vllm/lora/layers/row_parallel_linear.py](file://vllm/lora/layers/row_parallel_linear.py)
- [vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py](file://vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py)
- [vllm/model_executor/kernels/linear/mixed_precision/cutlass.py](file://vllm/model_executor/kernels/linear/mixed_precision/cutlass.py)
- [vllm/model_executor/kernels/linear/mixed_precision/cpu.py](file://vllm/model_executor/kernels/linear/mixed_precision/cpu.py)
- [vllm/model_executor/kernels/linear/mixed_precision/dynamic_4bit.py](file://vllm/model_executor/kernels/linear/mixed_precision/dynamic_4bit.py)

章节来源
- [vllm/config/parallel.py](file://vllm/config/parallel.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)
- [vllm/distributed/utils.py](file://vllm/distributed/utils.py)

## 核心组件
- 并行配置（ParallelConfig）
  - 关键字段：tensor_parallel_size、pipeline_parallel_size、prefill_context_parallel_size、decode_context_parallel_size、world_size 等。
  - 校验逻辑：确保 TP 与 DCP 的整除关系、后端选择与平台兼容性、弹性 EP 的约束等。
  - 作用：决定进程组拓扑、工作进程数量、默认后端选择等。

- 分布式状态（GroupCoordinator）
  - 封装 all_reduce、all_gather、reduce_scatter 等集合通信，并支持设备/主机 CPU 双通道。
  - 提供广播、对象/张量收发、屏障同步等工具，支撑跨 GPU 的权重与激活交换。

- 通信算子（communication_op）
  - 对 TP 组的封装：all_reduce、all_gather、reduce_scatter、gather、broadcast_tensor_dict。
  - 作为层实现与内核之间的统一接口。

- 层与权重切分
  - 词表并行嵌入（VocabParallelEmbedding）：按词表维度切分权重，前向时掩码处理与 all_reduce 聚合。
  - 列并行线性层（ColumnParallelLinear）、行并行线性层（RowParallelLinear）：按输出/输入维切分权重，配合 all_gather/reduce_scatter 完成前向与反向。
  - LoRA 的列/行并行变体：与上述机制一致，满足 TP 下的权重分区与通信。

- 混合精度与量化内核
  - MPLinearKernel、cutlass、cpu、dynamic_4bit 等内核适配 partition_weight_shape，确保 TP 分片后的矩阵乘法正确性与性能。

章节来源
- [vllm/config/parallel.py](file://vllm/config/parallel.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/model_executor/layers/vocab_parallel_embedding.py](file://vllm/model_executor/layers/vocab_parallel_embedding.py)
- [vllm/lora/layers/column_parallel_linear.py](file://vllm/lora/layers/column_parallel_linear.py)
- [vllm/lora/layers/row_parallel_linear.py](file://vllm/lora/layers/row_parallel_linear.py)
- [vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py](file://vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py)
- [vllm/model_executor/kernels/linear/mixed_precision/cutlass.py](file://vllm/model_executor/kernels/linear/mixed_precision/cutlass.py)
- [vllm/model_executor/kernels/linear/mixed_precision/cpu.py](file://vllm/model_executor/kernels/linear/mixed_precision/cpu.py)
- [vllm/model_executor/kernels/linear/mixed_precision/dynamic_4bit.py](file://vllm/model_executor/kernels/linear/mixed_precision/dynamic_4bit.py)

## 架构总览
下图展示 TP 在 vLLM 中的端到端流程：配置 → 初始化进程组 → 层级并行 → 内核执行 → 通信聚合 → 输出。

```mermaid
sequenceDiagram
participant CFG as "ParallelConfig"
participant PS as "GroupCoordinator"
participant L as "并行层(Embedding/Linear)"
participant K as "混合精度/量化内核"
participant COMM as "通信算子(all_reduce/all_gather)"
CFG->>PS : "根据TP大小创建TP组"
PS-->>L : "提供组句柄与rank信息"
L->>COMM : "前向 : reduce_scatter(激活)"
L->>K : "执行分片矩阵乘"
K-->>L : "返回分片结果"
L->>COMM : "前向 : all_gather(结果)"
L-->>L : "反向 : reduce_scatter(梯度)"
L->>COMM : "反向 : all_reduce(梯度)"
COMM-->>L : "完成聚合"
L-->>PS : "输出最终张量"
```

图示来源
- [vllm/config/parallel.py](file://vllm/config/parallel.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/model_executor/layers/vocab_parallel_embedding.py](file://vllm/model_executor/layers/vocab_parallel_embedding.py)

## 详细组件分析

### 组件A：并行配置与拓扑（ParallelConfig）
- 并行度设置
  - tensor_parallel_size：张量并行世界大小，决定权重与激活的切分粒度。
  - pipeline_parallel_size、prefill_context_parallel_size、decode_context_parallel_size：流水线与上下文并行参数。
  - world_size = PP × TP × 预填充上下文并行，用于确定工作进程数。
- 校验与约束
  - DCP 与 TP 的整除关系；后端选择与平台兼容；Elastic EP 与 DP/EP 的互斥与拓扑要求。
- 默认后端选择
  - 在单机多卡且满足条件时优先使用 multiprocessing；多节点或 Ray 场景选择 Ray 或外部启动器。
- 作用
  - 为分布式初始化、进程组划分、默认后端选择提供依据。

章节来源
- [vllm/config/parallel.py](file://vllm/config/parallel.py)

### 组件B：分布式状态与组协调（GroupCoordinator）
- 角色
  - 封装进程组生命周期与集合通信原语，屏蔽底层后端差异。
- 关键能力
  - all_reduce、all_gather、reduce_scatter 的 out-place 实现。
  - 设备/主机双通道通信、对象/张量广播、屏障同步。
- 与 TP 的关系
  - 所有层的并行操作均通过 TP 组完成，保证跨 GPU 的权重与激活一致性。

章节来源
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)

### 组件C：通信算子封装（communication_op）
- 封装
  - tensor_model_parallel_all_reduce、tensor_model_parallel_all_gather、tensor_model_parallel_reduce_scatter、gather、broadcast_tensor_dict。
- 使用
  - 词表并行嵌入与线性层在前向/反向中直接调用，屏蔽具体后端细节。

章节来源
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)

### 组件D：权重切分与层实现（Embedding/Linear/Lora）
- 词表并行嵌入（VocabParallelEmbedding）
  - 按词表维度切分权重，前向时掩码处理无效 token，再通过 all_reduce 聚合。
  - 支持 LoRA 嵌入的分片布局与加载。
- 列并行线性层（ColumnParallelLinear）
  - 按输出维切分权重，前向先 reduce_scatter 激活，再本地矩阵乘，最后 all_gather 结果。
- 行并行线性层（RowParallelLinear）
  - 按输入维切分权重，前向先 all_gather 激活，再本地矩阵乘，最后 reduce_scatter 结果。
- LoRA 的列/行并行变体
  - 与上述机制一致，满足 TP 下的权重分区与通信。

```mermaid
classDiagram
class VocabParallelEmbedding {
+forward(input)
-shard_indices
-quant_method
}
class ColumnParallelLinear {
+forward(input)
-output_size_per_partition
}
class RowParallelLinear {
+forward(input)
-input_size_per_partition
}
class GroupCoordinator {
+all_reduce(tensor)
+all_gather(tensor,dim)
+reduce_scatter(tensor,dim)
}
VocabParallelEmbedding --> GroupCoordinator : "all_reduce"
ColumnParallelLinear --> GroupCoordinator : "all_gather/reduce_scatter"
RowParallelLinear --> GroupCoordinator : "all_gather/reduce_scatter"
```

图示来源
- [vllm/model_executor/layers/vocab_parallel_embedding.py](file://vllm/model_executor/layers/vocab_parallel_embedding.py)
- [vllm/lora/layers/column_parallel_linear.py](file://vllm/lora/layers/column_parallel_linear.py)
- [vllm/lora/layers/row_parallel_linear.py](file://vllm/lora/layers/row_parallel_linear.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)

章节来源
- [vllm/model_executor/layers/vocab_parallel_embedding.py](file://vllm/model_executor/layers/vocab_parallel_embedding.py)
- [vllm/lora/layers/column_parallel_linear.py](file://vllm/lora/layers/column_parallel_linear.py)
- [vllm/lora/layers/row_parallel_linear.py](file://vllm/lora/layers/row_parallel_linear.py)

### 组件E：混合精度与量化内核（TP 分片适配）
- MPLinearKernel、cutlass、cpu、dynamic_4bit
  - 通过 partition_weight_shape 等分片形状约束，确保各 rank 的局部矩阵乘合法。
  - 对齐 CUDA/CPU/量化路径，保证 TP 下的数值与性能稳定。

章节来源
- [vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py](file://vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py)
- [vllm/model_executor/kernels/linear/mixed_precision/cutlass.py](file://vllm/model_executor/kernels/linear/mixed_precision/cutlass.py)
- [vllm/model_executor/kernels/linear/mixed_precision/cpu.py](file://vllm/model_executor/kernels/linear/mixed_precision/cpu.py)
- [vllm/model_executor/kernels/linear/mixed_precision/dynamic_4bit.py](file://vllm/model_executor/kernels/linear/mixed_precision/dynamic_4bit.py)

### 组件F：自定义算子桥接（TP 与对称内存）
- _custom_ops 中注册了 all_reduce、all_gather、reduce_scatter 等自定义算子，配合对称内存路径提升通信效率。
- 在 fused_scaled_matmul_reduce_scatter 等融合路径中，利用分片维度与输出形状参数，减少通信次数。

章节来源
- [vllm/_custom_ops.py](file://vllm/_custom_ops.py)

### 组件G：前向传播中的并行计算（流程图）
```mermaid
flowchart TD
S["开始(接收输入)"] --> RS["reduce_scatter激活(按输出维)"]
RS --> GEMM["本地矩阵乘(分片权重)"]
GEMM --> AG["all_gather结果(按输出维)"]
AG --> OUT["输出(全局激活)"]
OUT --> E["结束"]
```

图示来源
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/model_executor/layers/vocab_parallel_embedding.py](file://vllm/model_executor/layers/vocab_parallel_embedding.py)

### 组件H：反向传播中的梯度聚合（流程图）
```mermaid
flowchart TD
GS["开始(接收上游梯度)"] --> RG["reduce_scatter梯度(按输出维)"]
RG --> BACK["本地反向(分片权重)"]
BACK --> AR["all_reduce梯度(累积)"]
AR --> END["结束"]
```

图示来源
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/model_executor/layers/vocab_parallel_embedding.py](file://vllm/model_executor/layers/vocab_parallel_embedding.py)

## 依赖分析
- 组件耦合
  - 层实现强依赖通信算子与 GroupCoordinator；通信算子进一步依赖分布式状态。
  - 内核实现依赖分片形状与权重布局，需与层切分策略保持一致。
- 外部依赖
  - PyTorch 分布式后端（NCCL/Gloo）、对称内存、平台特定设备通信器。
- 潜在风险
  - 不正确的分片导致通信不匹配；后端选择不当引发性能退化；多并行策略叠加时拓扑复杂度上升。

```mermaid
graph LR
Layer["层实现"] --> Op["通信算子"]
Op --> State["GroupCoordinator"]
State --> Backend["PyTorch后端/对称内存"]
Kernel["混合精度/量化内核"] --> Layer
```

图示来源
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)
- [vllm/model_executor/kernels/linear/mixed_precision/cutlass.py](file://vllm/model_executor/kernels/linear/mixed_precision/cutlass.py)

章节来源
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)
- [vllm/distributed/utils.py](file://vllm/distributed/utils.py)

## 性能考量
- 吞吐与延迟
  - TP 增加并行度可提升吞吐，但通信开销与带宽限制可能成为瓶颈；需结合内核融合与通信后端优化。
  - 对称内存与自定义算子（如 fused_scaled_matmul_reduce_scatter）可减少通信轮次。
- 显存占用
  - 权重与激活分片显著降低单卡显存压力；需关注分片对齐与填充策略。
- 与其它并行策略的组合
  - 与数据并行（DP）结合时，注意 DP 同步后端选择（NCCL/Gloo）与拓扑一致性。
  - 与流水线并行（PP）/上下文并行（DCP/PCP）叠加时，需满足整除关系与通信后端兼容性。

章节来源
- [vllm/_custom_ops.py](file://vllm/_custom_ops.py)
- [vllm/config/parallel.py](file://vllm/config/parallel.py)

## 故障排除指南
- 常见问题与定位
  - 通信异常：检查进程组初始化、端口冲突、后端可用性。
  - 分片不匹配：核对 partition_weight_shape、分片维度与对齐要求。
  - 性能退化：评估通信轮次、内核融合程度、后端选择。
- 测试与验证
  - tests/distributed/* 与 benchmarks/* 提供通信与内核性能基准，可用于回归与对比。
  - 注意：部分测试文件路径存在拼写差异，应以实际仓库为准。

章节来源
- [tests/distributed/test_comm_ops.py](file://tests/distributed/test_comm_ops.py)
- [tests/distributed/test_custom_all_reduce.py](file://tests/distributed/test_custom_all_reduce.py)
- [tests/distributed/test_distributed_oot.py](file://tests/distributed/test_distributed_oot.py)
- [benchmarks/kernels/benchmark_device_communicators.py](file://benchmarks/kernels/benchmark_device_communicators.py)

## 结论
vLLM 的张量并行通过“配置—拓扑—组协调—层实现—内核—通信”的完整链路实现高效并行推理。其关键在于：
- 明确的权重与激活切分策略；
- 以 GroupCoordinator 为核心的通信抽象；
- 面向 TP 的混合精度与量化内核适配；
- 与其它并行策略的协同与校验。

合理配置并行度、优化通信后端与内核融合，可在吞吐、延迟与显存之间取得良好平衡。

## 附录
- 配置参数速查（节选）
  - tensor_parallel_size：张量并行度
  - pipeline_parallel_size：流水线并行度
  - prefill_context_parallel_size / decode_context_parallel_size：上下文并行度
  - world_size：进程组规模
  - distributed_executor_backend：分布式执行后端选择
- 参考文档
  - 并行缩放与部署：docs/serving/parallelism_scaling.md
  - 架构概览与设计：docs/design/arch_overview.md、docs/design/attention_backends.md
  - 优化与内核特性：docs/design/optimization_levels.md、docs/design/moe_kernel_features.md

章节来源
- [docs/serving/parallelism_scaling.md](file://docs/serving/parallelism_scaling.md)
- [docs/design/arch_overview.md](file://docs/design/arch_overview.md)
- [docs/design/attention_backends.md](file://docs/design/attention_backends.md)
- [docs/design/optimization_levels.md](file://docs/design/optimization_levels.md)
- [docs/design/moe_kernel_features.md](file://docs/design/moe_kernel_features.md)