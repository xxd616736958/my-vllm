# 数据并行（DP）

<cite>
**本文引用的文件**   
- [examples/offline_inference/data_parallel.py](file://examples/offline_inference/data_parallel.py)
- [examples/offline_inference/torchrun_dp_example.py](file://examples/offline_inference/torchrun_dp_example.py)
- [examples/online_serving/multi_instance_data_parallel.py](file://examples/online_serving/multi_instance_data_parallel.py)
- [vllm/distributed/__init__.py](file://vllm/distributed/__init__.py)
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)
</cite>

## 目录
1. [引言](#引言)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考虑](#性能考虑)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)
10. [附录](#附录)

## 引言
本指南聚焦于 vLLM 的数据并行（Data Parallelism, DP）实现与使用，面向需要在多设备或多节点上扩展推理吞吐量的用户。我们将从基本原理出发，解释如何在多个设备上复制完整模型，并通过批量数据的并行处理提升吞吐；随后介绍 vLLM 中的 DP 实现机制、通信与进程管理、配置参数与调优建议、与张量并行（TP）、流水线并行（PP）的组合策略，以及在不同硬件环境下的性能表现与常见问题排查。

## 项目结构
围绕数据并行，仓库中提供了多种运行方式与示例：
- 离线推理：单机/多机多实例手动启动的数据并行示例
- 离线推理：使用 torchrun 启动的外部启动器模式数据并行示例
- 在线服务：多实例数据并行客户端示例
- 分布式通信与并行状态：底层通信算子与并行状态接口

```mermaid
graph TB
subgraph "离线推理示例"
A1["examples/offline_inference/data_parallel.py"]
A2["examples/offline_inference/torchrun_dp_example.py"]
end
subgraph "在线服务示例"
B1["examples/online_serving/multi_instance_data_parallel.py"]
end
subgraph "分布式基础"
C1["vllm/distributed/__init__.py"]
C2["vllm/distributed/communication_op.py"]
C3["vllm/distributed/parallel_state.py"]
end
A1 --> C1
A2 --> C1
B1 --> C1
C1 --> C2
C1 --> C3
```

**图示来源**
- [examples/offline_inference/data_parallel.py:1-215](file://examples/offline_inference/data_parallel.py#L1-L215)
- [examples/offline_inference/torchrun_dp_example.py:1-152](file://examples/offline_inference/torchrun_dp_example.py#L1-L152)
- [examples/online_serving/multi_instance_data_parallel.py:1-88](file://examples/online_serving/multi_instance_data_parallel.py#L1-L88)
- [vllm/distributed/__init__.py:1-7](file://vllm/distributed/__init__.py#L1-L7)
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)

**章节来源**
- [examples/offline_inference/data_parallel.py:1-215](file://examples/offline_inference/data_parallel.py#L1-L215)
- [examples/offline_inference/torchrun_dp_example.py:1-152](file://examples/offline_inference/torchrun_dp_example.py#L1-L152)
- [examples/online_serving/multi_instance_data_parallel.py:1-88](file://examples/online_serving/multi_instance_data_parallel.py#L1-L88)
- [vllm/distributed/__init__.py:1-7](file://vllm/distributed/__init__.py#L1-L7)

## 核心组件
- 数据并行示例（多进程/多实例）
  - 手动多进程：通过 Python 多进程启动多个 DP 排斥实例，分别分配不同的提示集，适合单机或跨节点场景
  - torchrun 外部启动器：通过 torchrun 启动多个进程，使用外部启动器模式，避免引擎内部再分发工作
- 在线服务多实例：通过独立进程启动多个 DP 实例，客户端按 DP 排名选择目标实例发起请求
- 分布式通信与并行状态
  - 通信算子与并行状态模块导出，为 DP 进程间通信与全局状态访问提供基础

**章节来源**
- [examples/offline_inference/data_parallel.py:86-215](file://examples/offline_inference/data_parallel.py#L86-L215)
- [examples/offline_inference/torchrun_dp_example.py:79-152](file://examples/offline_inference/torchrun_dp_example.py#L79-L152)
- [examples/online_serving/multi_instance_data_parallel.py:36-88](file://examples/online_serving/multi_instance_data_parallel.py#L36-L88)
- [vllm/distributed/__init__.py:1-7](file://vllm/distributed/__init__.py#L1-L7)

## 架构总览
下图展示了 vLLM 数据并行的典型运行时拓扑与交互流程：每个 DP 排名拥有独立的 LLM 引擎实例，各自加载完整模型权重；推理请求被分发到不同实例；实例内部可结合 TP/PP 完成计算；进程间通过通信组进行协调（如 CPU 组用于控制消息、设备组用于张量通信）。

```mermaid
graph TB
subgraph "数据并行实例每个rank一个进程"
R0["DP 排名 0<br/>进程 0"]
R1["DP 排名 1<br/>进程 1"]
RN["DP 排名 N-1<br/>进程 N-1"]
end
subgraph "通信与状态"
PG["进程组<br/>CPU 组/设备组"]
PS["并行状态<br/>rank/size/地址/端口"]
end
Client["客户端/调度器"] --> R0
Client --> R1
Client --> RN
R0 --> PG
R1 --> PG
RN --> PG
PG --> PS
```

**图示来源**
- [examples/offline_inference/data_parallel.py:170-215](file://examples/offline_inference/data_parallel.py#L170-L215)
- [examples/offline_inference/torchrun_dp_example.py:126-152](file://examples/offline_inference/torchrun_dp_example.py#L126-L152)
- [examples/online_serving/multi_instance_data_parallel.py:36-88](file://examples/online_serving/multi_instance_data_parallel.py#L36-L88)
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)

## 详细组件分析

### 示例一：手动多进程数据并行（单机/多机）
- 运行方式
  - 单机：直接启动多个进程，每个进程设置不同的全局 DP 排名与本地 DP 排名
  - 多机：指定主节点地址与端口，各节点根据节点排名与每节点 DP 数量启动对应数量的本地进程
- 关键点
  - 通过环境变量传递全局 DP 排名、本地 DP 排名、DP 规模、主节点地址与端口
  - 将统一的提示列表按 DP 规模均匀切分，确保每个进程处理不同子集
  - 可为不同 DP 排名设置不同的采样参数以演示差异化行为
  - 超时控制与进程回收，防止卡死导致资源泄漏

```mermaid
sequenceDiagram
participant S as "启动器"
participant P0 as "进程 0"
participant P1 as "进程 1"
participant PN as "进程 N-1"
S->>P0 : 设置环境变量/启动
S->>P1 : 设置环境变量/启动
S->>PN : 设置环境变量/启动
P0->>P0 : 切分子提示集
P1->>P1 : 切分子提示集
PN->>PN : 切分子提示集
P0->>P0 : 创建 LLM/生成
P1->>P1 : 创建 LLM/生成
PN->>PN : 创建 LLM/生成
P0-->>S : 返回结果
P1-->>S : 返回结果
PN-->>S : 返回结果
```

**图示来源**
- [examples/offline_inference/data_parallel.py:86-153](file://examples/offline_inference/data_parallel.py#L86-L153)
- [examples/offline_inference/data_parallel.py:170-215](file://examples/offline_inference/data_parallel.py#L170-L215)

**章节来源**
- [examples/offline_inference/data_parallel.py:41-84](file://examples/offline_inference/data_parallel.py#L41-L84)
- [examples/offline_inference/data_parallel.py:86-153](file://examples/offline_inference/data_parallel.py#L86-L153)
- [examples/offline_inference/data_parallel.py:170-215](file://examples/offline_inference/data_parallel.py#L170-L215)

### 示例二：torchrun 外部启动器数据并行
- 运行方式
  - 使用 torchrun 启动多个进程，设置 TP/PP/DP 尺寸与专家并行开关
  - 通过外部启动器模式，引擎仅创建一个工作进程，便于显存与负载控制
  - 显式设置随机种子以保证各进程采样一致性
- 关键点
  - 提示集在进程内按“索引模 DP 规模等于当前 DP 排名”的规则筛选，实现数据分片
  - 提供 CPU 组与设备组的使用示例，便于跨进程控制消息与张量通信

```mermaid
flowchart TD
Start(["启动 torchrun"]) --> SetEnv["设置 TP/PP/DP 参数<br/>启用外部启动器"]
SetEnv --> InitLLM["初始化 LLM 引擎"]
InitLLM --> GetRank["获取当前 DP 排名/规模"]
GetRank --> SlicePrompts["按 DP 排名切分子提示集"]
SlicePrompts --> Generate["执行 generate()"]
Generate --> End(["输出结果"])
```

**图示来源**
- [examples/offline_inference/torchrun_dp_example.py:79-125](file://examples/offline_inference/torchrun_dp_example.py#L79-L125)
- [examples/offline_inference/torchrun_dp_example.py:126-152](file://examples/offline_inference/torchrun_dp_example.py#L126-L152)

**章节来源**
- [examples/offline_inference/torchrun_dp_example.py:25-77](file://examples/offline_inference/torchrun_dp_example.py#L25-L77)
- [examples/offline_inference/torchrun_dp_example.py:79-125](file://examples/offline_inference/torchrun_dp_example.py#L79-L125)
- [examples/offline_inference/torchrun_dp_example.py:126-152](file://examples/offline_inference/torchrun_dp_example.py#L126-L152)

### 示例三：在线服务多实例数据并行
- 运行方式
  - 启动两个独立的 AsyncLLMEngine 实例，分别代表 DP 排名 0 与 1
  - 客户端通过指定 data_parallel_rank=1 将请求发送至特定实例
  - 可选关闭自定义 AllReduce 以简化通信路径
- 关键点
  - 每个实例独立加载模型，互不共享权重
  - 通过 RPC 地址与端口进行实例间通信

```mermaid
sequenceDiagram
participant Client as "客户端"
participant E0 as "实例 0"
participant E1 as "实例 1"
Client->>E1 : 发送请求指定 data_parallel_rank=1
E1->>E1 : 处理请求/生成文本
E1-->>Client : 返回响应
Note over Client,E1 : 实例 0/1 各自独立运行
```

**图示来源**
- [examples/online_serving/multi_instance_data_parallel.py:36-88](file://examples/online_serving/multi_instance_data_parallel.py#L36-L88)

**章节来源**
- [examples/online_serving/multi_instance_data_parallel.py:12-23](file://examples/online_serving/multi_instance_data_parallel.py#L12-L23)
- [examples/online_serving/multi_instance_data_parallel.py:36-88](file://examples/online_serving/multi_instance_data_parallel.py#L36-L88)

### 分布式通信与并行状态
- 模块导出
  - 通信算子与并行状态接口通过 vllm.distributed.__init__ 导出，供上层使用
- 典型用途
  - 获取世界组（CPU 组/设备组），用于跨进程控制消息与张量通信
  - 访问并行配置（rank/size/address/port），用于日志与统计

```mermaid
graph LR
Init["vllm/distributed/__init__.py"] --> CO["communication_op.py"]
Init --> PS["parallel_state.py"]
CO --> |"进程组/通信"| Users["上层使用示例脚本"]
PS --> |"并行状态"| Users
```

**图示来源**
- [vllm/distributed/__init__.py:1-7](file://vllm/distributed/__init__.py#L1-L7)
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)

**章节来源**
- [vllm/distributed/__init__.py:1-7](file://vllm/distributed/__init__.py#L1-L7)
- [vllm/distributed/communication_op.py](file://vllm/distributed/communication_op.py)
- [vllm/distributed/parallel_state.py](file://vllm/distributed/parallel_state.py)

## 依赖分析
- 组件耦合
  - 示例脚本依赖 vllm.LLM/AsyncLLMEngine 与分布式通信接口
  - 并行状态与通信算子作为基础设施，被示例脚本间接使用
- 进程/线程模型
  - 手动多进程：Python 多进程 + 环境变量传递 DP 信息
  - torchrun：外部启动器 + 进程内 rank/size 查询
  - 在线服务：独立进程 + RPC 选择实例

```mermaid
graph TB
D1["data_parallel.py"] --> LLM["vllm.LLM"]
D2["torchrun_dp_example.py"] --> LLM
D3["multi_instance_data_parallel.py"] --> Async["AsyncLLMEngine"]
LLM --> Dist["vllm.distributed.*"]
Async --> Dist
```

**图示来源**
- [examples/offline_inference/data_parallel.py:137](file://examples/offline_inference/data_parallel.py#L137)
- [examples/offline_inference/torchrun_dp_example.py:98-108](file://examples/offline_inference/torchrun_dp_example.py#L98-L108)
- [examples/online_serving/multi_instance_data_parallel.py:51-55](file://examples/online_serving/multi_instance_data_parallel.py#L51-L55)
- [vllm/distributed/__init__.py:1-7](file://vllm/distributed/__init__.py#L1-L7)

**章节来源**
- [examples/offline_inference/data_parallel.py:137](file://examples/offline_inference/data_parallel.py#L137)
- [examples/offline_inference/torchrun_dp_example.py:98-108](file://examples/offline_inference/torchrun_dp_example.py#L98-L108)
- [examples/online_serving/multi_instance_data_parallel.py:51-55](file://examples/online_serving/multi_instance_data_parallel.py#L51-L55)
- [vllm/distributed/__init__.py:1-7](file://vllm/distributed/__init__.py#L1-L7)

## 性能考虑
- 吞吐与并行度
  - DP 通过在多个设备上复制完整模型，将批量数据拆分到不同实例，从而提升整体吞吐
  - 建议将数据分片均匀，避免某些实例空闲
- 通信与同步
  - vLLM 的示例主要展示进程级并行与提示分片；若需层内梯度/参数同步，通常由训练框架负责
  - 若在推理中需要跨实例聚合（如投票/融合），应尽量减少跨进程通信
- 内存与显存
  - 每个 DP 实例持有完整模型副本，显存占用约为单实例的 DP 规模倍数
  - 结合 GPU 内存利用率参数与最大模型长度，合理设置以避免 OOM
- 与 TP/PP 的组合
  - 在同一进程内可同时启用 TP/PP，以进一步提升计算效率
  - 外部启动器模式下，torchrun 控制进程数，vLLM 内部控制 TP/PP 维度

[本节为通用性能讨论，无需引用具体文件]

## 故障排除指南
- 进程超时与退出码
  - 示例脚本对进程设置了超时时间，超时后会强制终止并返回非零退出码
  - 建议检查网络连通性、端口占用与主节点地址配置
- 主节点与端口
  - 多机场景需正确设置主节点地址与端口；单机可使用本地回环地址与动态端口
- 数据分片不均
  - 若提示总数不能整除 DP 规模，需确保每个进程至少处理一条提示（示例已包含占位逻辑）
- 通信组使用
  - 如需跨进程同步或广播，可使用 CPU 组（GLOO 后端）或设备组（NCCL 后端），参考示例中的注释用法

**章节来源**
- [examples/offline_inference/data_parallel.py:170-215](file://examples/offline_inference/data_parallel.py#L170-L215)
- [examples/offline_inference/torchrun_dp_example.py:126-152](file://examples/offline_inference/torchrun_dp_example.py#L126-L152)

## 结论
vLLM 的数据并行通过在多个设备上复制完整模型并并行处理不同批次数据来提升吞吐。仓库提供了多种运行方式：手动多进程、torchrun 外部启动器与在线服务多实例。结合并行状态与通信算子，用户可在不同硬件环境下灵活部署，并与 TP/PP 组合以获得更好的性能。实践中需关注数据分片、通信与内存占用，遵循示例中的配置与排错建议。

[本节为总结性内容，无需引用具体文件]

## 附录

### DP 配置参数与建议
- 基础参数
  - 数据并行规模（DP 规模）：决定复制模型的数量
  - 张量并行规模（TP 规模）：决定模型内核并行度
  - 流水线并行规模（PP 规模）：决定模型层的流水线并行度
  - 专家并行开关：在 MoE 等模型中启用专家并行
- 运行方式
  - 手动多进程：通过环境变量与进程数控制 DP 排名与规模
  - torchrun 外部启动器：通过命令行参数设置 TP/PP/DP，并使用外部启动器模式
  - 在线服务多实例：通过独立进程与 RPC 地址选择实例
- 采样与提示
  - 不同 DP 排名可设置不同采样参数
  - 提示集按 DP 排名均匀分片，避免空负载

**章节来源**
- [examples/offline_inference/data_parallel.py:41-84](file://examples/offline_inference/data_parallel.py#L41-L84)
- [examples/offline_inference/torchrun_dp_example.py:25-77](file://examples/offline_inference/torchrun_dp_example.py#L25-L77)
- [examples/online_serving/multi_instance_data_parallel.py:36-49](file://examples/online_serving/multi_instance_data_parallel.py#L36-L49)

### 与 TP/PP 的组合策略
- 同一进程内的 TP/PP 与 DP 可叠加使用，以最大化计算与内存利用
- 外部启动器模式下，torchrun 控制进程数，vLLM 内部控制 TP/PP 维度
- 在线服务多实例模式下，每个实例可独立启用 TP/PP

**章节来源**
- [examples/offline_inference/torchrun_dp_example.py:13-17](file://examples/offline_inference/torchrun_dp_example.py#L13-L17)
- [examples/online_serving/multi_instance_data_parallel.py:17-19](file://examples/online_serving/multi_instance_data_parallel.py#L17-L19)

### 内存使用与通信开销估算（实践建议）
- 内存估算
  - 每个 DP 实例持有完整模型副本，显存占用约与单实例相同
  - 结合 GPU 内存利用率与最大模型长度参数，评估总显存需求
- 通信开销
  - 示例主要体现进程级并行与提示分片；若需层内同步，通常由训练框架负责
  - 在推理中尽量减少跨实例通信，必要时使用 CPU 组/设备组进行最小化同步

[本节为通用指导，无需引用具体文件]