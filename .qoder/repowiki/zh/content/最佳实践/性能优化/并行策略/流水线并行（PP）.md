# 流水线并行（PP）

<cite>
**本文引用的文件**
- [test_pipeline_parallel.py](file://tests/distributed/test_pipeline_parallel.py)
- [test_pipeline_partition.py](file://tests/distributed/test_pipeline_partition.py)
- [torchrun_example.py](file://examples/offline_inference/torchrun_example.py)
- [ray_serve_deepseek.py](file://examples/online_serving/ray_serve_deepseek.py)
- [torchrun_dp_example.py](file://examples/offline_inference/torchrun_dp_example.py)
- [test_comm_ops.py](file://tests/distributed/test_comm_ops.py)
- [test_custom_all_reduce.py](file://tests/distributed/test_custom_all_reduce.py)
- [test_multiproc_executor.py](file://tests/distributed/test_multiproc_executor.py)
- [test_pp_cudagraph.py](file://tests/distributed/test_pp_cudagraph.py)
- [benchmark_cutlass_moe_nvfp4.py](file://benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py)
- [benchmark_grouped_gemm_cutlass.py](file://benchmarks/kernels/benchmark_grouped_gemm_cutlass.py)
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
本技术指导文档围绕 vLLM 的流水线并行（Pipeline Parallelism, PP）展开，系统阐述其工作原理、实现细节、配置方法、性能调优与故障诊断。重点覆盖以下方面：
- 模型层划分与设备映射：如何将模型按层切分到不同设备，以及在多设备上的执行顺序。
- 流水线调度与连续推理：如何通过气泡时间（bubble time）优化提升吞吐，以及流水线深度与并行度的权衡。
- 配置指南：流水线长度设置、检查点机制、内存优化策略。
- 与张量并行（TP）组合使用：在不同模型规模下的表现与协同。
- 具体配置示例、性能基准参考与最佳实践建议。

## 项目结构
与 PP 相关的代码与测试主要分布在以下位置：
- 测试用例：tests/distributed 下的 PP 相关测试文件，用于验证层划分、多进程/多节点场景、与 TP 组合等。
- 示例脚本：examples 下的离线/在线示例，展示如何在命令行或服务中启用 PP。
- 基准脚本：benchmarks 下的内核与系统级基准，体现 PP 在不同场景下的影响。

```mermaid
graph TB
A["测试：流水线并行<br/>tests/distributed/test_pipeline_parallel.py"]
B["测试：层划分策略<br/>tests/distributed/test_pipeline_partition.py"]
C["示例：离线推理含 PP<br/>examples/offline_inference/torchrun_example.py"]
D["示例：Ray 在线服务含 PP<br/>examples/online_serving/ray_serve_deepseek.py"]
E["示例：离线数据并行+PP<br/>examples/offline_inference/torchrun_dp_example.py"]
F["测试：通信与组合TP+PP<br/>tests/distributed/test_comm_ops.py"]
G["测试：自定义归约含 PP 参数<br/>tests/distributed/test_custom_all_reduce.py"]
H["测试：多进程执行器含 PP<br/>tests/distributed/test_multiproc_executor.py"]
I["测试：PP+CUDA Graph<br/>tests/distributed/test_pp_cudagraph.py"]
J["基准：内核含 PP 场景<br/>benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py"]
K["基准：内核含 PP 场景<br/>benchmarks/kernels/benchmark_grouped_gemm_cutlass.py"]
A --- B
C --- D
E --- A
F --- A
G --- A
H --- A
I --- A
J --- A
K --- A
```

图表来源
- [test_pipeline_parallel.py:1-446](file://tests/distributed/test_pipeline_parallel.py#L1-L446)
- [test_pipeline_partition.py:1-68](file://tests/distributed/test_pipeline_partition.py#L1-L68)
- [torchrun_example.py:1-50](file://examples/offline_inference/torchrun_example.py#L1-L50)
- [ray_serve_deepseek.py:1-80](file://examples/online_serving/ray_serve_deepseek.py#L1-L80)
- [torchrun_dp_example.py:90-110](file://examples/offline_inference/torchrun_dp_example.py#L90-L110)
- [test_comm_ops.py:350-380](file://tests/distributed/test_comm_ops.py#L350-L380)
- [test_custom_all_reduce.py:120-131](file://tests/distributed/test_custom_all_reduce.py#L120-L131)
- [test_multiproc_executor.py:265-269](file://tests/distributed/test_multiproc_executor.py#L265-L269)
- [test_pp_cudagraph.py:1-40](file://tests/distributed/test_pp_cudagraph.py#L1-L40)
- [benchmark_cutlass_moe_nvfp4.py:260-300](file://benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py#L260-L300)
- [benchmark_grouped_gemm_cutlass.py:180-220](file://benchmarks/kernels/benchmark_grouped_gemm_cutlass.py#L180-L220)

章节来源
- [test_pipeline_parallel.py:1-446](file://tests/distributed/test_pipeline_parallel.py#L1-L446)
- [test_pipeline_partition.py:1-68](file://tests/distributed/test_pipeline_partition.py#L1-L68)

## 核心组件
- 层划分与索引分配
  - 通过环境变量与工具函数进行自定义层分区，支持“均匀”“平衡”“余数放置”等策略；也支持自动不均分场景。
  - 参考路径：[get_pp_indices 使用与断言:11-67](file://tests/distributed/test_pipeline_partition.py#L11-L67)

- 多进程/多节点分布式执行
  - 支持 multiprocessing 与 Ray 后端，覆盖单机多卡与多机多卡场景；在多节点时对后端有特殊限制与提示。
  - 参考路径：[分布式后端选择与跳过逻辑:273-282](file://tests/distributed/test_pipeline_parallel.py#L273-L282)

- 与张量并行（TP）组合
  - 在同一测试中对比 PP 与 TP 的性能差异，验证 TP×PP 的组合场景。
  - 参考路径：[参数化组合 TP/PP 设置:56-90](file://tests/distributed/test_pipeline_parallel.py#L56-L90)、[TP+PP 组合测试入口:375-376](file://tests/distributed/test_comm_ops.py#L375-L376)

- CUDA Graph 与 PP 的结合
  - 提供 PP+CUDA Graph 的专项测试，验证图编译在流水线场景下的稳定性与收益。
  - 参考路径：[PP+CUDA Graph 测试:1-40](file://tests/distributed/test_pp_cudagraph.py#L1-L40)

- 示例与配置
  - 离线推理示例展示了如何在命令行中设置 --pipeline-parallel-size。
  - 在线服务示例展示了如何在配置中设置 pipeline_parallel_size。
  - 参考路径：[离线示例（PP 设置）:30-40](file://examples/offline_inference/torchrun_example.py#L30-L40)、[Ray 在线服务（PP 设置）:35-45](file://examples/online_serving/ray_serve_deepseek.py#L35-L45)、[离线数据并行+PP:90-110](file://examples/offline_inference/torchrun_dp_example.py#L90-L110)

章节来源
- [test_pipeline_partition.py:11-67](file://tests/distributed/test_pipeline_partition.py#L11-L67)
- [test_pipeline_parallel.py:273-282](file://tests/distributed/test_pipeline_parallel.py#L273-L282)
- [test_comm_ops.py:375-376](file://tests/distributed/test_comm_ops.py#L375-L376)
- [test_pp_cudagraph.py:1-40](file://tests/distributed/test_pp_cudagraph.py#L1-L40)
- [torchrun_example.py:30-40](file://examples/offline_inference/torchrun_example.py#L30-L40)
- [ray_serve_deepseek.py:35-45](file://examples/online_serving/ray_serve_deepseek.py#L35-L45)
- [torchrun_dp_example.py:90-110](file://examples/offline_inference/torchrun_dp_example.py#L90-L110)

## 架构总览
下图展示了 PP 在 vLLM 中的关键交互：模型层划分、分布式执行后端、与 TP 的组合、以及 CUDA Graph 的集成。

```mermaid
graph TB
subgraph "模型与执行"
M["模型配置<br/>隐藏层数、并行度"]
P["层划分与索引<br/>get_pp_indices()"]
R["分布式后端<br/>multiprocessing / Ray"]
T["张量并行TP"]
PP["流水线并行PP"]
CG["CUDA Graph"]
end
subgraph "运行时"
W1["rank=0 设备"]
W2["rank=1 设备"]
Wn["rank=n 设备"]
end
M --> P --> PP
PP --> R
T --> R
R --> W1
R --> W2
R --> Wn
PP --> CG
```

图表来源
- [test_pipeline_partition.py:11-67](file://tests/distributed/test_pipeline_partition.py#L11-L67)
- [test_pipeline_parallel.py:332-353](file://tests/distributed/test_pipeline_parallel.py#L332-L353)
- [test_comm_ops.py:354-376](file://tests/distributed/test_comm_ops.py#L354-L376)
- [test_pp_cudagraph.py:1-40](file://tests/distributed/test_pp_cudagraph.py#L1-L40)

## 详细组件分析

### 组件A：层划分与索引（get_pp_indices）
- 功能概述
  - 将模型的隐藏层按流水线并行 rank 进行区间划分，支持自定义分区字符串与自动不均分策略。
  - 自定义分区字符串格式为“层数量列表”，长度需等于 pp_size，且总和需等于模型总层数。
- 关键行为
  - 验证输入合法性：分区字符串必须为正整数序列、长度匹配、求和正确。
  - 自动不均分：当未设置自定义分区时，按层数平均分配，余数优先分配给前若干 rank。
- 典型用法
  - 在测试中通过环境变量设置 VLLM_PP_LAYER_PARTITION，然后断言各 rank 的层区间。
- 复杂度
  - 时间复杂度 O(pp_size)，空间复杂度 O(1)（仅存储区间）。

```mermaid
flowchart TD
Start(["开始"]) --> ReadEnv["读取环境变量 VLLM_PP_LAYER_PARTITION"]
ReadEnv --> Parse["解析为整数列表"]
Parse --> ValidateLen{"长度是否等于 pp_size？"}
ValidateLen --> |否| RaiseErr["抛出异常"]
ValidateLen --> |是| ValidateSum{"求和是否等于总层数？"}
ValidateSum --> |否| RaiseErr
ValidateSum --> |是| Compute["计算各 rank 的层区间"]
Compute --> Return["返回区间元组列表"]
RaiseErr --> End(["结束"])
Return --> End
```

图表来源
- [test_pipeline_partition.py:11-39](file://tests/distributed/test_pipeline_partition.py#L11-L39)

章节来源
- [test_pipeline_partition.py:11-67](file://tests/distributed/test_pipeline_partition.py#L11-L67)

### 组件B：分布式执行与后端选择
- 功能概述
  - 在多进程（mp）与 Ray 两种后端之间切换，支持单机多卡与多机多卡。
  - 在多节点场景下，对某些后端有特殊处理与跳过逻辑。
- 关键行为
  - 当分布式后端为 mp 且处于多节点时，部分测试会跳过以避免调度问题。
  - 在 Ray 后端下可启用特定编译通道（如 NCCL DAG）以提升性能。
- 典型用法
  - 通过命令行参数设置分布式后端，并在测试中传入相应环境变量。

```mermaid
sequenceDiagram
participant U as "用户/测试"
participant T as "测试用例"
participant C as "比较函数"
participant E as "分布式执行器"
U->>T : 传入 pp_size / tp_size / 后端
T->>T : 判断多节点与后端类型
T->>T : 跳过条件满足？多节点+mp
alt 跳过
T-->>U : 跳过当前用例
else 执行
T->>C : 准备 PP/TP 参数
C->>E : 启动分布式执行
E-->>C : 返回结果
C-->>U : 对比 PP vs TP
end
```

图表来源
- [test_pipeline_parallel.py:273-282](file://tests/distributed/test_pipeline_parallel.py#L273-L282)
- [test_pipeline_parallel.py:317-328](file://tests/distributed/test_pipeline_parallel.py#L317-L328)
- [test_pipeline_parallel.py:332-353](file://tests/distributed/test_pipeline_parallel.py#L332-L353)

章节来源
- [test_pipeline_parallel.py:273-282](file://tests/distributed/test_pipeline_parallel.py#L273-L282)
- [test_pipeline_parallel.py:317-328](file://tests/distributed/test_pipeline_parallel.py#L317-L328)
- [test_pipeline_parallel.py:332-353](file://tests/distributed/test_pipeline_parallel.py#L332-L353)

### 组件C：与张量并行（TP）组合
- 功能概述
  - 在同一测试中对比 PP 与 TP 的性能差异，验证 TP×PP 的组合场景。
  - 测试参数化包含不同 tp_base 与 pp_base 的组合，以及 eager 模式开关。
- 关键行为
  - 生成多种并行设置（含 eager 与非 eager），并在不同后端下运行。
  - 通过比较函数对比相同任务在 PP 与 TP 下的性能与一致性。

```mermaid
sequenceDiagram
participant S as "设置生成器"
participant T as "参数化测试"
participant R as "Runner/Engine"
participant M as "模型加载"
S->>T : 生成 (tp_size, pp_size, eager_mode)
loop 不同后端
T->>R : 启动 PP 或 TP 任务
R->>M : 加载模型考虑 dtype/max_len 等
M-->>R : 返回模型实例
R-->>T : 记录指标延迟/吞吐
end
T-->>S : 输出对比结果
```

图表来源
- [test_pipeline_parallel.py:56-90](file://tests/distributed/test_pipeline_parallel.py#L56-L90)
- [test_pipeline_parallel.py:358-385](file://tests/distributed/test_pipeline_parallel.py#L358-L385)

章节来源
- [test_pipeline_parallel.py:56-90](file://tests/distributed/test_pipeline_parallel.py#L56-L90)
- [test_pipeline_parallel.py:358-385](file://tests/distributed/test_pipeline_parallel.py#L358-L385)

### 组件D：CUDA Graph 与 PP 的结合
- 功能概述
  - 验证在 PP 场景下使用 CUDA Graph 的稳定性与收益。
- 关键行为
  - 在测试中启用/禁用图编译，观察端到端性能变化。
- 典型用法
  - 与 PP/TP 组合使用，作为性能优化手段之一。

章节来源
- [test_pp_cudagraph.py:1-40](file://tests/distributed/test_pp_cudagraph.py#L1-L40)

### 组件E：示例与配置
- 离线推理示例
  - 展示如何在命令行中设置 --pipeline-parallel-size 与 --tensor-parallel-size。
  - 参考路径：[离线示例（PP 设置）:30-40](file://examples/offline_inference/torchrun_example.py#L30-L40)
- 在线服务示例（Ray）
  - 展示如何在配置字典中设置 pipeline_parallel_size。
  - 参考路径：[Ray 在线服务（PP 设置）:35-45](file://examples/online_serving/ray_serve_deepseek.py#L35-L45)
- 数据并行+PP 示例
  - 展示如何在离线数据并行场景下同时启用 PP。
  - 参考路径：[离线数据并行+PP:90-110](file://examples/offline_inference/torchrun_dp_example.py#L90-L110)

章节来源
- [torchrun_example.py:30-40](file://examples/offline_inference/torchrun_example.py#L30-L40)
- [ray_serve_deepseek.py:35-45](file://examples/online_serving/ray_serve_deepseek.py#L35-L45)
- [torchrun_dp_example.py:90-110](file://examples/offline_inference/torchrun_dp_example.py#L90-L110)

## 依赖关系分析
- 测试之间的耦合
  - test_pipeline_parallel.py 依赖于分布式后端与比较函数，用于对比 PP 与 TP。
  - test_pipeline_partition.py 依赖于 get_pp_indices 工具函数，验证层划分策略。
  - test_comm_ops.py 与 test_custom_all_reduce.py 提供 TP+PP 组合场景的验证。
  - test_multiproc_executor.py 验证多进程执行器在 PP 场景下的行为。
- 外部依赖
  - Ray 与 multiprocessing 后端的选择会影响分布式行为与性能。
  - CUDA Graph 与内核基准脚本（如 Cutlass MOE/NVFP4、Grouped GEMM）间接反映 PP 在内核层面的影响。

```mermaid
graph LR
TP["test_pipeline_parallel.py"] --> PART["test_pipeline_partition.py"]
TP --> COMM["test_comm_ops.py"]
TP --> CAR["test_custom_all_reduce.py"]
TP --> MPX["test_multiproc_executor.py"]
TP --> PPCG["test_pp_cudagraph.py"]
TP --> EX1["examples/offline_inference/torchrun_example.py"]
TP --> EX2["examples/online_serving/ray_serve_deepseek.py"]
TP --> EX3["examples/offline_inference/torchrun_dp_example.py"]
TP --> BK1["benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py"]
TP --> BK2["benchmarks/kernels/benchmark_grouped_gemm_cutlass.py"]
```

图表来源
- [test_pipeline_parallel.py:1-446](file://tests/distributed/test_pipeline_parallel.py#L1-L446)
- [test_pipeline_partition.py:1-68](file://tests/distributed/test_pipeline_partition.py#L1-L68)
- [test_comm_ops.py:354-376](file://tests/distributed/test_comm_ops.py#L354-L376)
- [test_custom_all_reduce.py:120-131](file://tests/distributed/test_custom_all_reduce.py#L120-L131)
- [test_multiproc_executor.py:265-269](file://tests/distributed/test_multiproc_executor.py#L265-L269)
- [test_pp_cudagraph.py:1-40](file://tests/distributed/test_pp_cudagraph.py#L1-L40)
- [torchrun_example.py:30-40](file://examples/offline_inference/torchrun_example.py#L30-L40)
- [ray_serve_deepseek.py:35-45](file://examples/online_serving/ray_serve_deepseek.py#L35-L45)
- [torchrun_dp_example.py:90-110](file://examples/offline_inference/torchrun_dp_example.py#L90-L110)
- [benchmark_cutlass_moe_nvfp4.py:260-300](file://benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py#L260-L300)
- [benchmark_grouped_gemm_cutlass.py:180-220](file://benchmarks/kernels/benchmark_grouped_gemm_cutlass.py#L180-L220)

章节来源
- [test_pipeline_parallel.py:1-446](file://tests/distributed/test_pipeline_parallel.py#L1-L446)
- [test_pipeline_partition.py:1-68](file://tests/distributed/test_pipeline_partition.py#L1-L68)
- [test_comm_ops.py:354-376](file://tests/distributed/test_comm_ops.py#L354-L376)
- [test_custom_all_reduce.py:120-131](file://tests/distributed/test_custom_all_reduce.py#L120-L131)
- [test_multiproc_executor.py:265-269](file://tests/distributed/test_multiproc_executor.py#L265-L269)
- [test_pp_cudagraph.py:1-40](file://tests/distributed/test_pp_cudagraph.py#L1-L40)
- [torchrun_example.py:30-40](file://examples/offline_inference/torchrun_example.py#L30-L40)
- [ray_serve_deepseek.py:35-45](file://examples/online_serving/ray_serve_deepseek.py#L35-L45)
- [torchrun_dp_example.py:90-110](file://examples/offline_inference/torchrun_dp_example.py#L90-L110)
- [benchmark_cutlass_moe_nvfp4.py:260-300](file://benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py#L260-L300)
- [benchmark_grouped_gemm_cutlass.py:180-220](file://benchmarks/kernels/benchmark_grouped_gemm_cutlass.py#L180-L220)

## 性能考量
- 气泡时间（bubble time）优化
  - 在流水线中，由于各 rank 的计算/通信不完全同步，可能出现“气泡”导致吞吐下降。
  - 优化策略包括：合理设置流水线深度、尽量使各 rank 计算量均衡、减少层间通信开销。
- 流水线深度与并行度的权衡
  - PP 深度越大，气泡越明显；但更深的流水线可提升设备利用率。
  - 通常与 TP 结合，以在设备间分摊层计算，缓解单设备压力。
- 内存优化策略
  - 使用检查点（checkpoint）减少激活内存占用，适合大模型与深流水线。
  - 在测试中可见对 dtype 与 max-model-len 的控制，有助于降低显存峰值。
- CUDA Graph 与内核优化
  - 在 PP 场景下启用 CUDA Graph 可减少启动开销，提升稳定性和吞吐。
  - 基准脚本中涉及 Cutlass MOE/NVFP4、Grouped GEMM 等内核，反映 PP 在底层算子层面的影响。

章节来源
- [test_pipeline_parallel.py:283-316](file://tests/distributed/test_pipeline_parallel.py#L283-L316)
- [test_pp_cudagraph.py:1-40](file://tests/distributed/test_pp_cudagraph.py#L1-L40)
- [benchmark_cutlass_moe_nvfp4.py:260-300](file://benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py#L260-L300)
- [benchmark_grouped_gemm_cutlass.py:180-220](file://benchmarks/kernels/benchmark_grouped_gemm_cutlass.py#L180-L220)

## 故障排查指南
- 多节点与后端兼容性
  - 在多节点场景下，若使用 multiprocessing 后端，可能因调度导致测试失败，应切换到 Ray 或遵循测试内的跳过逻辑。
  - 参考路径：[多节点+mp 跳过逻辑:273-282](file://tests/distributed/test_pipeline_parallel.py#L273-L282)
- 分布式 DAG 与编译通道
  - 在 Ray 后端下可启用特定编译通道（如 NCCL DAG）以提升稳定性，避免某些编译图导致的终止问题。
  - 参考路径：[Ray 编译通道环境变量:317-324](file://tests/distributed/test_pipeline_parallel.py#L317-L324)
- 层划分错误
  - 自定义层分区字符串格式错误、长度不符或求和不等于总层数会导致异常。
  - 参考路径：[层划分异常断言:28-38](file://tests/distributed/test_pipeline_partition.py#L28-L38)
- TP×PP 组合参数
  - 确保 world_size = tp_size × pp_size，避免资源不足导致的 OOM 或调度失败。
  - 参考路径：[TP+PP 组合参数化:120-131](file://tests/distributed/test_custom_all_reduce.py#L120-131)

章节来源
- [test_pipeline_parallel.py:273-282](file://tests/distributed/test_pipeline_parallel.py#L273-L282)
- [test_pipeline_parallel.py:317-324](file://tests/distributed/test_pipeline_parallel.py#L317-L324)
- [test_pipeline_partition.py:28-38](file://tests/distributed/test_pipeline_partition.py#L28-L38)
- [test_custom_all_reduce.py:120-131](file://tests/distributed/test_custom_all_reduce.py#L120-L131)

## 结论
- vLLM 的 PP 通过“层划分 + 分布式执行 + 与 TP 组合”的方式，在多设备/多节点环境下实现高效推理。
- 合理的层划分策略（自定义/自动）与后端选择（mp/Ray）是关键；在多节点场景下需特别注意后端兼容性。
- 气泡时间优化、检查点与 CUDA Graph 是提升 PP 性能的重要手段；与 TP 协同可在更大模型规模下获得更好吞吐。
- 通过测试与示例可快速验证配置与性能，建议在实际部署前进行充分的基准与回归测试。

## 附录
- 配置示例（路径）
  - 离线推理（命令行）：[示例脚本:30-40](file://examples/offline_inference/torchrun_example.py#L30-L40)
  - 在线服务（Ray）：[示例脚本:35-45](file://examples/online_serving/ray_serve_deepseek.py#L35-L45)
  - 数据并行+PP（离线）：[示例脚本:90-110](file://examples/offline_inference/torchrun_dp_example.py#L90-L110)
- 基准参考（路径）
  - Cutlass MOE/NVFP4 基准：[基准脚本:260-300](file://benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py#L260-L300)
  - Grouped GEMM 基准：[基准脚本:180-220](file://benchmarks/kernels/benchmark_grouped_gemm_cutlass.py#L180-L220)