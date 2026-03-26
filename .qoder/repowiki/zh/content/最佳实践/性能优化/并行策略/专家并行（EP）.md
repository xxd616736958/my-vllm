# 专家并行（EP）

<cite>
**本文引用的文件**
- [layer.py](file://vllm/model_executor/layers/fused_moe/layer.py)
- [routed_experts_capturer.py](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py)
- [test_expert_parallel.py](file://tests/distributed/test_expert_parallel.py)
- [test_expert_placement.py](file://tests/distributed/test_expert_placement.py)
- [test_elastic_ep.py](file://tests/distributed/test_elastic_ep.py)
- [scale.py](file://examples/online_serving/elastic_ep/scale.py)
- [routed_experts_e2e.py](file://examples/offline_inference/routed_experts_e2e.py)
- [benchmark_moe.py](file://benchmarks/kernels/benchmark_moe.py)
- [benchmark_cutlass_moe_fp8.py](file://benchmarks/kernels/benchmark_cutlass_moe_fp8.py)
- [benchmark_cutlass_moe_nvfp4.py](file://benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py)
- [test_deepep_moe.py](file://tests/kernels/moe/test_deepep_moe.py)
- [test_deepep_deepgemm_moe.py](file://tests/kernels/moe/test_deepep_deepgemm_moe.py)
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
本文件面向 vLLM 专家并行（Expert Parallelism, EP）的专业用户，系统阐述 EP 的核心概念、实现机制与工程实践。EP 将 MoE（Mixture of Experts）模型中的“专家”按策略映射到不同设备/进程，结合路由与负载均衡，实现大规模 MoE 模型的高效推理与弹性扩展。本文覆盖专家选择与放置、专家间通信、动态负载分配、配置指南、与 TP/PP 协同、监控与排障等内容，并提供可操作的配置示例、性能基准与调优建议。

## 项目结构
围绕 EP 的关键代码主要分布在以下模块：
- MoE 层与专家放置：vllm/model_executor/layers/fused_moe/layer.py
- 路由专家捕获与共享内存：vllm/model_executor/layers/fused_moe/routed_experts_capturer.py
- 测试与示例：tests/distributed、examples/offline_inference、examples/online_serving
- 基准测试：benchmarks/kernels

```mermaid
graph TB
subgraph "MoE 执行层"
L["FusedMoE 层<br/>layer.py"]
R["路由器与运行器<br/>router/runner"]
end
subgraph "专家放置与映射"
D["专家映射与放置<br/>determine_expert_map"]
RT["轮询路由表DeepEP/NIXL<br/>ensure_round_robin_*"]
end
subgraph "路由专家捕获"
C["RoutedExpertsCapturer<br/>捕获/共享内存"]
RE["RoutedExpertsReader<br/>读取"]
end
subgraph "测试与示例"
T1["专家并行测试<br/>test_expert_parallel.py"]
T2["专家放置测试<br/>test_expert_placement.py"]
T3["弹性 EP 测试<br/>test_elastic_ep.py"]
EX1["端到端路由专家示例<br/>routed_experts_e2e.py"]
EX2["弹性缩放示例<br/>scale.py"]
end
subgraph "基准与内核"
B1["MoE 基准<br/>benchmark_moe.py"]
B2["Cutlass FP8 MoE 基准<br/>benchmark_cutlass_moe_fp8.py"]
B3["Cutlass NVFP4 MoE 基准<br/>benchmark_cutlass_moe_nvfp4.py"]
K1["DeepEP MoE 测试<br/>test_deepep_moe.py"]
K2["DeepEP DeepGEMM MoE 测试<br/>test_deepep_deepgemm_moe.py"]
end
L --> D
L --> RT
L --> R
C --> RE
T1 --> L
T2 --> D
T3 --> L
EX1 --> C
EX2 --> T3
B1 --> L
B2 --> L
B3 --> L
K1 --> L
K2 --> L
```

**图表来源**
- [layer.py:67-153](file://vllm/model_executor/layers/fused_moe/layer.py#L67-L153)
- [layer.py:784-800](file://vllm/model_executor/layers/fused_moe/layer.py#L784-L800)
- [routed_experts_capturer.py:79-233](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L79-L233)

**章节来源**
- [layer.py:67-153](file://vllm/model_executor/layers/fused_moe/layer.py#L67-L153)
- [layer.py:784-800](file://vllm/model_executor/layers/fused_moe/layer.py#L784-L800)
- [routed_experts_capturer.py:79-233](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L79-L233)

## 核心组件
- 专家映射与放置
  - 线性放置与轮询放置两种策略，支持冗余专家与负载均衡开关。
  - 计算每个 EP 进程本地专家数、全局到本地索引映射、以及可选的专家掩码。
- 轮询路由表（DeepEP/NIXL）
  - 为轮询放置生成全局/物理/本地专家索引映射，支撑低延迟 all2all 后端。
- 路由专家捕获与共享内存
  - 在前向过程中捕获每 token 的专家路由决策，写入共享内存，供外部工具或监控读取。
- 测试与示例
  - 多套 EP 功能测试，覆盖弹性缩放、不均分场景、确定性校验等。
  - 端到端路由专家捕获示例，验证专家 ID 有效性与结果一致性。

**章节来源**
- [layer.py:67-153](file://vllm/model_executor/layers/fused_moe/layer.py#L67-L153)
- [layer.py:784-800](file://vllm/model_executor/layers/fused_moe/layer.py#L784-L800)
- [routed_experts_capturer.py:79-233](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L79-L233)
- [test_expert_parallel.py:110-232](file://tests/distributed/test_expert_parallel.py#L110-L232)
- [test_expert_placement.py:9-111](file://tests/distributed/test_expert_placement.py#L9-L111)
- [test_elastic_ep.py:62-127](file://tests/distributed/test_elastic_ep.py#L62-L127)
- [routed_experts_e2e.py:75-156](file://examples/offline_inference/routed_experts_e2e.py#L75-L156)

## 架构总览
EP 的执行路径从 MoE 层开始：根据 EP 组大小与放置策略生成专家映射；在前向时通过路由器计算 top-k 专家；随后通过 all2all 通信将专家激活/权重搬运至对应 EP 进程；最后由量化/非量化内核执行专家计算。弹性 EP 支持在线调整 EP 组大小，配合 EPLB（专家并行负载均衡）保障吞吐与稳定性。

```mermaid
sequenceDiagram
participant U as "用户请求"
participant L as "FusedMoE 层"
participant R as "路由器"
participant EP as "专家并行组"
participant K as "MoE 内核"
participant S as "共享内存捕获"
U->>L : 输入张量与采样参数
L->>R : 计算专家分数/Top-K
R-->>L : Top-K 专家索引
L->>EP : all2all 通信按专家映射搬运
EP->>K : 专家计算量化/非量化
K-->>L : 输出张量
L->>S : 捕获路由专家可选
L-->>U : 生成结果含 routed_experts 可选
```

**图表来源**
- [layer.py:507-524](file://vllm/model_executor/layers/fused_moe/layer.py#L507-L524)
- [layer.py:745-782](file://vllm/model_executor/layers/fused_moe/layer.py#L745-L782)
- [routed_experts_capturer.py:162-218](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L162-L218)

## 详细组件分析

### 专家映射与放置（线性/轮询）
- 线性放置：按连续区间分配专家，适合大多数场景。
- 轮询放置：按“全局专家号 % EP_size”均匀分配，需满足特定 all2all 后端与无冗余专家条件。
- 冗余专家与 EPLB：仅在启用 EPLB 时允许，用于提升容错与动态平衡。
- 掩码与 AITER：在 ROCm aiter 融合场景下生成专家掩码，确保内核只处理本地专家。

```mermaid
flowchart TD
Start(["进入 determine_expert_map"]) --> CheckEPSize{"EP_size 是否为 1?"}
CheckEPSize --> |是| ReturnAll["返回全部专家<br/>map=None"]
CheckEPSize --> |否| Calc["计算 base 与 remainder"]
Calc --> Strat{"策略为轮询?"}
Strat --> |是| RR["按 owner=global%ep_size 分配"]
Strat --> |否| Lin["按连续区间分配"]
RR --> Mask{"是否需要掩码?"}
Lin --> Mask
Mask --> |是| BuildMask["构建 expert_mask"]
Mask --> |否| Done["返回 local_num, map"]
BuildMask --> Done
```

**图表来源**
- [layer.py:67-153](file://vllm/model_executor/layers/fused_moe/layer.py#L67-L153)

**章节来源**
- [layer.py:67-153](file://vllm/model_executor/layers/fused_moe/layer.py#L67-L153)
- [test_expert_placement.py:46-111](file://tests/distributed/test_expert_placement.py#L46-L111)
- [test_expert_placement.py:113-245](file://tests/distributed/test_expert_placement.py#L113-L245)

### 轮询路由表（DeepEP/NIXL）
- 为轮询放置生成三类映射：全局→物理、物理→全局、本地→全局，支撑低延迟 all2all。
- 仅在轮询放置且使用 DeepEP 低延迟或 NIXL 后端时生效。

```mermaid
flowchart TD
Init(["ensure_round_robin_expert_routing_tables"]) --> GenGlobal["生成全局索引"]
GenGlobal --> Owner["owner = global % ep_size"]
Owner --> LocalIdx["local_index = global / ep_size"]
LocalIdx --> BaseRem["base=global//ep_size, remainder=global%ep_size"]
BaseRem --> PhysOff["physical_offset = owner * base"]
PhysOff --> Register["注册全局/物理/本地映射"]
Register --> End(["完成"])
```

**图表来源**
- [layer.py:784-800](file://vllm/model_executor/layers/fused_moe/layer.py#L784-L800)

**章节来源**
- [layer.py:784-800](file://vllm/model_executor/layers/fused_moe/layer.py#L784-L800)

### 路由专家捕获与共享内存
- 捕获器在前向中记录每 token 的 top-k 专家索引，写入设备缓冲与共享内存。
- 读取器在其他进程/实例中附加共享内存并读取，便于监控与分析。
- 支持单/多数据并行场景下的分段写入与锁同步。

```mermaid
sequenceDiagram
participant F as "前向过程"
participant Cap as "RoutedExpertsCapturer"
participant SHM as "共享内存"
participant Read as "RoutedExpertsReader"
F->>Cap : capture(layer_id, topk_ids)
Cap->>Cap : 写入设备缓冲
Cap->>SHM : save_captured_experts(indices)
Read->>SHM : attach_buffer(...)
Read->>SHM : get_routed_experts(indices)
SHM-->>Read : 返回专家路由数据
```

**图表来源**
- [routed_experts_capturer.py:162-218](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L162-L218)
- [routed_experts_capturer.py:267-323](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L267-L323)

**章节来源**
- [routed_experts_capturer.py:79-233](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L79-L233)
- [routed_experts_capturer.py:235-338](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L235-L338)

### 弹性 EP 与缩放
- 提供在线调整 EP 组大小的接口与示例脚本，支持 2→3 等不均分场景。
- 使用 API 发送 scale 请求，测试用例验证缩放前后准确率稳定。

```mermaid
sequenceDiagram
participant Client as "客户端/脚本"
participant API as "API 服务"
participant EP as "EP 组"
participant Eval as "评估"
Client->>API : POST /scale_elastic_ep {new_data_parallel_size}
API->>EP : 触发 EP 组规模变更
EP-->>API : 状态确认
API-->>Client : 200 OK
Client->>Eval : 运行 GSM8K 评估
Eval-->>Client : 准确率报告
```

**图表来源**
- [test_elastic_ep.py:31-40](file://tests/distributed/test_elastic_ep.py#L31-L40)
- [scale.py:12-35](file://examples/online_serving/elastic_ep/scale.py#L12-L35)

**章节来源**
- [test_elastic_ep.py:62-127](file://tests/distributed/test_elastic_ep.py#L62-L127)
- [test_elastic_ep.py:129-203](file://tests/distributed/test_elastic_ep.py#L129-L203)
- [scale.py:12-35](file://examples/online_serving/elastic_ep/scale.py#L12-L35)

### 端到端路由专家捕获示例
- 使用 AsyncLLM 生成文本，开启返回 routed_experts，验证形状、范围与确定性。
- 支持两次运行对比，检查 token 与专家路由的一致性。

**章节来源**
- [routed_experts_e2e.py:75-156](file://examples/offline_inference/routed_experts_e2e.py#L75-L156)
- [routed_experts_e2e.py:164-288](file://examples/offline_inference/routed_experts_e2e.py#L164-L288)

## 依赖关系分析
- MoE 层依赖专家映射与放置函数，按策略生成本地专家集合与路由表。
- all2all 通信后端与 EP 组大小、放置策略强相关，轮询放置仅在特定后端可用。
- EPLB 与冗余专家配合，要求专家总数能被 EP_size 整除（或由 EPLB 处理余数）。
- 路由专家捕获依赖共享内存与锁文件，跨进程/实例访问。

```mermaid
graph LR
EPSize["EP_size"] --> Strat["放置策略"]
Strat --> Map["专家映射/掩码"]
Map --> RTbl["轮询路由表"]
RTbl --> Comm["all2all 通信"]
Red["冗余专家"] --> EPLB["EPLB"]
EPLB --> Map
Route["路由器"] --> Comm
Capt["路由专家捕获"] --> SHM["共享内存"]
```

**图表来源**
- [layer.py:424-456](file://vllm/model_executor/layers/fused_moe/layer.py#L424-L456)
- [layer.py:745-782](file://vllm/model_executor/layers/fused_moe/layer.py#L745-L782)
- [routed_experts_capturer.py:143-160](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L143-L160)

**章节来源**
- [layer.py:424-456](file://vllm/model_executor/layers/fused_moe/layer.py#L424-L456)
- [layer.py:745-782](file://vllm/model_executor/layers/fused_moe/layer.py#L745-L782)
- [routed_experts_capturer.py:143-160](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L143-L160)

## 性能考量
- 专家放置策略
  - 线性放置简单高效；轮询放置更均衡，但受限于后端与冗余专家。
- all2all 后端
  - DeepEP 低延迟与 NIXL EP 后端对轮询放置有更好支持，建议在满足条件时优先使用。
- 冗余专家与 EPLB
  - 在高负载波动场景启用冗余专家与 EPLB，可提升稳定性与吞吐。
- 内核与量化
  - 结合 Cutlass/FP8/NVFP4 等内核与量化方案，可在保证精度的同时降低带宽与显存占用。
- 基准测试
  - 使用 benchmark_moe、benchmark_cutlass_moe_fp8、benchmark_cutlass_moe_nvfp4 进行内核级性能评估。

**章节来源**
- [benchmark_moe.py](file://benchmarks/kernels/benchmark_moe.py)
- [benchmark_cutlass_moe_fp8.py](file://benchmarks/kernels/benchmark_cutlass_moe_fp8.py)
- [benchmark_cutlass_moe_nvfp4.py](file://benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py)
- [test_deepep_moe.py](file://tests/kernels/moe/test_deepep_moe.py)
- [test_deepep_deepgemm_moe.py](file://tests/kernels/moe/test_deepep_deepgemm_moe.py)

## 故障排查指南
- 专家放置错误
  - 若使用轮询放置但后端不支持或存在冗余专家，系统会回退为线性放置并发出警告。请检查 all2all 后端与冗余专家配置。
- EP 组大小与专家总数不匹配
  - 启用 EPLB 时，专家总数应能被 EP_size 整除；否则需调整专家数或关闭 EPLB。
- 轮询放置与后端兼容性
  - 轮询放置当前仅支持 DeepEP 低延迟或 NIXL EP 后端；若配置了其他后端，将回退为线性放置。
- 共享内存捕获异常
  - 确认捕获器/读取器初始化顺序正确、锁文件存在且权限正常；避免重复初始化。
- 弹性 EP 缩放失败
  - 检查 API 端点与超时设置；确保新 EP 组规模与硬件资源匹配；参考测试用例的参数组合。

**章节来源**
- [layer.py:162-190](file://vllm/model_executor/layers/fused_moe/layer.py#L162-L190)
- [layer.py:427-434](file://vllm/model_executor/layers/fused_moe/layer.py#L427-L434)
- [routed_experts_capturer.py:143-160](file://vllm/model_executor/layers/fused_moe/routed_experts_capturer.py#L143-L160)
- [test_elastic_ep.py:31-40](file://tests/distributed/test_elastic_ep.py#L31-L40)

## 结论
vLLM 的专家并行通过“策略化专家映射 + all2all 通信 + 可选 EPLB/冗余专家”的组合，在大规模 MoE 模型上实现了高吞吐、低延迟与弹性扩展。配合路由专家捕获与基准测试工具，用户可以有效监控负载、评估性能并进行针对性调优。在实际部署中，建议优先采用与后端兼容的放置策略，并结合 EPLB 与冗余专家以获得更稳健的运行表现。

## 附录

### EP 配置指南（要点）
- 启用 EP
  - 设置专家并行开关与 all2all 后端（如 allgather_reducescatter、DeepEP 低延迟或 NIXL EP）。
- 专家数量与放置
  - 线性放置：默认策略，适用于大多数场景。
  - 轮询放置：需满足后端与无冗余专家条件；适合追求更均衡的负载分布。
- 冗余专家与 EPLB
  - 在高负载波动场景启用冗余专家与 EPLB；EPLB 要求专家总数可整除 EP_size。
- 路由专家捕获
  - 开启返回 routed_experts 并使用捕获器写入共享内存，便于监控与分析。
- 与 TP/PP 协同
  - EP 与 TP/PP 可并行使用；需确保各并行维度的组大小与资源匹配，避免资源争用。

**章节来源**
- [test_elastic_ep.py:62-87](file://tests/distributed/test_elastic_ep.py#L62-L87)
- [layer.py:424-456](file://vllm/model_executor/layers/fused_moe/layer.py#L424-L456)
- [routed_experts_e2e.py:132-156](file://examples/offline_inference/routed_experts_e2e.py#L132-L156)

### 性能基准与调优建议
- 基准测试
  - 使用 benchmark_moe、benchmark_cutlass_moe_fp8、benchmark_cutlass_moe_nvfp4 对比不同内核与量化方案。
  - 使用 DeepEP 相关测试验证低延迟路径的性能收益。
- 调优建议
  - 选择与后端兼容的放置策略（轮询放置需特定 all2all 后端）。
  - 在高负载波动场景启用 EPLB 与冗余专家，提升稳定性。
  - 通过路由专家捕获监控专家使用率，识别热点专家并调整放置或引入冗余。

**章节来源**
- [benchmark_moe.py](file://benchmarks/kernels/benchmark_moe.py)
- [benchmark_cutlass_moe_fp8.py](file://benchmarks/kernels/benchmark_cutlass_moe_fp8.py)
- [benchmark_cutlass_moe_nvfp4.py](file://benchmarks/kernels/benchmark_cutlass_moe_nvfp4.py)
- [test_deepep_moe.py](file://tests/kernels/moe/test_deepep_moe.py)
- [test_deepep_deepgemm_moe.py](file://tests/kernels/moe/test_deepep_deepgemm_moe.py)