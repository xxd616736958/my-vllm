# LLM 类 API

<cite>
**本文引用的文件**
- [vllm/entrypoints/llm.py](file://vllm/entrypoints/llm.py)
- [vllm/beam_search.py](file://vllm/beam_search.py)
- [examples/offline_inference/batch_llm_inference.py](file://examples/offline_inference/batch_llm_inference.py)
- [examples/offline_inference/llm_engine_example.py](file://examples/offline_inference/llm_engine_example.py)
- [examples/offline_inference/async_llm_streaming.py](file://examples/offline_inference/async_llm_streaming.py)
- [tests/entrypoints/llm/test_generate.py](file://tests/entrypoints/llm/test_generate.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考虑](#性能考虑)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件为 vLLM 的 LLM 类提供系统化、可操作的 API 文档。LLM 类是 vLLM 的高级离线推理接口，封装了分词器、分布式模型与 KV 缓存，并通过智能批处理与高效内存管理，面向用户提供简洁统一的文本生成、对话、嵌入、分类、评分等能力。其设计目标是在保证易用性的同时，最大化吞吐与资源利用率，适用于离线批量推理与本地开发场景。

## 项目结构
- LLM 类位于 vllm/entrypoints/llm.py，提供高层 API（generate/chat/encode/score 等）与内部调度逻辑。
- 束搜索相关数据结构与排序策略位于 vllm/beam_search.py。
- 示例与测试覆盖了批量推理、异步流式、参数校验与边界条件等典型用法。

```mermaid
graph TB
subgraph "入口层"
LLM["LLM 类<br/>vllm/entrypoints/llm.py"]
end
subgraph "引擎层"
Engine["LLMEngine<br/>v1.engine.llm_engine"]
end
subgraph "工具与配置"
Beam["束搜索数据结构<br/>vllm/beam_search.py"]
Args["EngineArgs/配置类"]
end
subgraph "示例与测试"
Batch["批量推理示例<br/>examples/offline_inference/batch_llm_inference.py"]
Sync["同步生成示例<br/>examples/offline_inference/llm_engine_example.py"]
Async["异步流式示例<br/>examples/offline_inference/async_llm_streaming.py"]
TestGen["生成测试<br/>tests/entrypoints/llm/test_generate.py"]
end
LLM --> Engine
LLM --> Beam
LLM --> Args
Batch --> LLM
Sync --> LLM
Async --> LLM
TestGen --> LLM
```

**图表来源**
- [vllm/entrypoints/llm.py:111-215](file://vllm/entrypoints/llm.py#L111-L215)
- [vllm/beam_search.py:13-158](file://vllm/beam_search.py#L13-L158)

**章节来源**
- [vllm/entrypoints/llm.py:111-215](file://vllm/entrypoints/llm.py#L111-L215)
- [vllm/beam_search.py:13-158](file://vllm/beam_search.py#L13-L158)

## 核心组件
- LLM 类：统一的高级 API 入口，负责参数解析、输入预处理、请求渲染、队列添加与执行循环、结果收集与排序。
- LLMEngine：底层执行引擎，负责调度、批处理、CUDA 图、KV 缓存管理、进度条统计与指标采集。
- 束搜索模块：提供 BeamSearchSequence/BeamSearchInstance/BeamSearchOutput 及排序键函数，支撑 beam_search() 方法。
- 配置与参数：EngineArgs、SamplingParams、PoolingParams、AttentionConfig、CompilationConfig 等贯穿于构造与运行期。

关键职责划分：
- 输入预处理：将用户提供的 PromptType/消息列表转换为引擎可消费的 ProcessorInputs。
- 请求渲染与入队：按需应用 LoRA、优先级、多模态处理器参数，批量入队。
- 执行循环：驱动引擎 step()，聚合完成的输出并按请求 ID 排序返回。
- 输出类型：支持 RequestOutput（生成）、PoolingRequestOutput（编码/评分）、EmbeddingRequestOutput（嵌入）等。

**章节来源**
- [vllm/entrypoints/llm.py:440-501](file://vllm/entrypoints/llm.py#L440-L501)
- [vllm/entrypoints/llm.py:502-581](file://vllm/entrypoints/llm.py#L502-L581)
- [vllm/entrypoints/llm.py:679-834](file://vllm/entrypoints/llm.py#L679-L834)
- [vllm/beam_search.py:13-158](file://vllm/beam_search.py#L13-L158)

## 架构总览
下图展示了 LLM 类与底层引擎、束搜索模块以及外部示例/测试之间的交互关系。

```mermaid
sequenceDiagram
participant U as "用户代码"
participant L as "LLM 类"
participant R as "渲染器/分词器"
participant E as "LLMEngine"
participant W as "工作进程/设备"
U->>L : 调用 generate()/chat()/encode()/score()
L->>R : 预处理/渲染提示(Tokenizer/ProcessorInputs)
R-->>L : 返回 ProcessorInputs
L->>E : add_request()/enqueue()
loop 执行循环
L->>E : step()
E-->>L : RequestOutput/PoolingRequestOutput
L->>L : 收集完成输出/更新进度
end
L-->>U : 返回有序输出列表
```

**图表来源**
- [vllm/entrypoints/llm.py:1805-1904](file://vllm/entrypoints/llm.py#L1805-L1904)
- [vllm/entrypoints/llm.py:1956-2009](file://vllm/entrypoints/llm.py#L1956-L2009)

## 详细组件分析

### LLM 类构造函数与参数
- 模型与分词器
  - model、tokenizer、tokenizer_mode、skip_tokenizer_init、trust_remote_code、tokenizer_revision、revision
- 分布式与并行
  - tensor_parallel_size、disable_custom_all_reduce
- 数据类型与量化
  - dtype、quantization、hf_overrides、hf_token
- 内存与缓存
  - gpu_memory_utilization、kv_cache_memory_bytes、cpu_offload_gb、offload_group_size、offload_num_in_group、offload_prefetch_step、offload_params
- 编译与执行
  - enforce_eager、compilation_config、attention_config、logits_processors
- 多模态与池化
  - allowed_local_media_path、allowed_media_domains、mm_processor_kwargs、pooler_config、structured_outputs_config、profiler_config
- 其他
  - seed、chat_template、**kwargs（透传至 EngineArgs）

参数验证与兼容性：
- 不支持单进程数据并行（会抛出异常），需使用显式的多进程示例。
- swap_space 参数已弃用并被忽略，触发警告。
- kv_transfer_config 若为字典，将尝试转换为 KVTransferConfig 并进行校验，失败时抛出错误。

**章节来源**
- [vllm/entrypoints/llm.py:120-215](file://vllm/entrypoints/llm.py#L120-L215)
- [vllm/entrypoints/llm.py:327-340](file://vllm/entrypoints/llm.py#L327-L340)
- [vllm/entrypoints/llm.py:261-270](file://vllm/entrypoints/llm.py#L261-L270)
- [vllm/entrypoints/llm.py:282-299](file://vllm/entrypoints/llm.py#L282-L299)

### 主要方法与使用方式

#### generate() 同步生成
- 功能：对一组提示进行文本生成，自动批处理并返回最终输出。
- 关键行为：
  - 仅支持“生成”任务模型；否则抛出异常。
  - 若 sampling_params 为空，使用默认采样参数。
  - 内部调用 _run_completion，先入队再执行循环获取结果。
- 典型参数：prompts、sampling_params、use_tqdm、lora_request、priority、tokenization_kwargs。
- 返回：RequestOutput 列表，按请求 ID 升序排列。

**章节来源**
- [vllm/entrypoints/llm.py:440-501](file://vllm/entrypoints/llm.py#L440-L501)
- [vllm/entrypoints/llm.py:1805-1826](file://vllm/entrypoints/llm.py#L1805-L1826)

#### enqueue()/wait_for_completion() 异步队列
- enqueue：将请求加入队列但不立即处理，返回请求 ID 列表，便于后续批量等待。
- wait_for_completion：处理队列中所有请求并返回结果，支持指定输出类型元组。
- 典型流程：enqueue → 多次调用 → wait_for_completion 获取全部结果。
- 注意：输出类型默认为 (RequestOutput, PoolingRequestOutput)，可按需缩小范围。

**章节来源**
- [vllm/entrypoints/llm.py:502-581](file://vllm/entrypoints/llm.py#L502-L581)
- [vllm/entrypoints/llm.py:1774-1803](file://vllm/entrypoints/llm.py#L1774-L1803)
- [vllm/entrypoints/llm.py:1956-2009](file://vllm/entrypoints/llm.py#L1956-L2009)

#### beam_search() 束搜索
- 功能：对给定提示执行束搜索，返回最佳序列集合。
- 关键行为：
  - 基于贪心扩展 2×beam_width 个候选，按累积 logprob 与长度惩罚排序，保留前 beam_width。
  - 支持并发限制 concurrency_limit；当启用并发限制时禁用进度条。
  - 不支持嵌入式提示（Embeds）。
- 返回：BeamSearchOutput 列表，每个包含若干最佳序列及其解码文本。

```mermaid
flowchart TD
Start(["开始束搜索"]) --> Pre["预处理提示/LoRA请求"]
Pre --> Init["初始化束实例(初始tokens)"]
Init --> Loop{"是否达到最大token数或无候选?"}
Loop --> |否| Step["对当前所有束一次性前向一步<br/>收集logprobs"]
Step --> Expand["扩展每个束得到新候选"]
Expand --> Prune["按得分排序并裁剪到beam_width"]
Prune --> Loop
Loop --> |是| Finish["合并已完成与当前束<br/>按得分排序取前beam_width"]
Finish --> Decode["对最佳序列进行解码"]
Decode --> End(["返回结果"])
```

**图表来源**
- [vllm/entrypoints/llm.py:679-834](file://vllm/entrypoints/llm.py#L679-L834)
- [vllm/beam_search.py:13-158](file://vllm/beam_search.py#L13-L158)

**章节来源**
- [vllm/entrypoints/llm.py:679-834](file://vllm/entrypoints/llm.py#L679-L834)
- [vllm/beam_search.py:13-158](file://vllm/beam_search.py#L13-L158)

#### chat() 对话生成
- 功能：将消息列表转换为提示后调用 generate() 进行回复生成。
- 支持多模态输入，可自定义模板、工具、继续对话等参数。
- 仅支持“生成”任务模型。

**章节来源**
- [vllm/entrypoints/llm.py:945-1037](file://vllm/entrypoints/llm.py#L945-L1037)

#### encode()/embed()/classify()/reward()/score() 编码与评分
- encode：通用编码入口，要求明确指定 pooling_task 或通过专用方法调用。
- embed：生成嵌入向量，要求模型支持 embed 转换。
- classify：生成分类 logits，要求模型支持 classify 转换。
- reward：生成奖励（token 级别分类）输出。
- score：支持交叉编码、Late Interaction（如 ColBERT MaxSim）与嵌入相似度三种模式，支持文本与多模态输入配对。

**章节来源**
- [vllm/entrypoints/llm.py:1039-1207](file://vllm/entrypoints/llm.py#L1039-L1207)
- [vllm/entrypoints/llm.py:1209-1346](file://vllm/entrypoints/llm.py#L1209-L1346)
- [vllm/entrypoints/llm.py:1348-1652](file://vllm/entrypoints/llm.py#L1348-L1652)

### 内部辅助方法与流程
- _preprocess_cmpl/_preprocess_chat：将用户输入转换为 ProcessorInputs。
- _run_completion/_run_chat/_render_and_run_requests：统一的渲染、入队与执行循环。
- _add_request/_render_and_add_requests：请求入队与异常回滚。
- _run_engine：进度条、统计与输出收集。
- _params_to_seq/_lora_request_to_seq/_priority_to_seq：参数与 LoRA/优先级的序列化工具。

```mermaid
classDiagram
class LLM {
+generate()
+enqueue()
+wait_for_completion()
+beam_search()
+chat()
+encode()/embed()/classify()/reward()/score()
-_preprocess_cmpl()
-_run_completion()
-_render_and_run_requests()
-_add_request()
-_run_engine()
}
class BeamSearchSequence {
+orig_prompt
+tokens
+logprobs
+cum_logprob
+text
+finish_reason
+stop_reason
+get_prompt()
}
class BeamSearchInstance {
+beams
+completed
}
class BeamSearchOutput {
+sequences
}
LLM --> BeamSearchSequence : "使用"
LLM --> BeamSearchInstance : "使用"
LLM --> BeamSearchOutput : "返回"
```

**图表来源**
- [vllm/entrypoints/llm.py:440-834](file://vllm/entrypoints/llm.py#L440-L834)
- [vllm/beam_search.py:13-158](file://vllm/beam_search.py#L13-L158)

**章节来源**
- [vllm/entrypoints/llm.py:836-943](file://vllm/entrypoints/llm.py#L836-L943)
- [vllm/entrypoints/llm.py:1726-1772](file://vllm/entrypoints/llm.py#L1726-L1772)
- [vllm/entrypoints/llm.py:1805-1904](file://vllm/entrypoints/llm.py#L1805-L1904)
- [vllm/entrypoints/llm.py:1935-2009](file://vllm/entrypoints/llm.py#L1935-L2009)

## 依赖分析
- LLM 类依赖 LLMEngine（v1.engine.llm_engine）进行实际执行。
- 束搜索依赖 beam_search.py 中的数据结构与排序键函数。
- 输入预处理依赖渲染器（renderer）、分词器（tokenizer）、多模态处理器（mm_processor）。
- 配置类（EngineArgs、SamplingParams、PoolingParams、AttentionConfig、CompilationConfig 等）贯穿构造与运行期。

```mermaid
graph LR
LLM["LLM 类"] --> Eng["LLMEngine"]
LLM --> Rend["Renderer/Tokenizer"]
LLM --> BS["束搜索模块"]
LLM --> Cfg["配置类(EngineArgs/Params/Configs)"]
```

**图表来源**
- [vllm/entrypoints/llm.py:382-385](file://vllm/entrypoints/llm.py#L382-L385)
- [vllm/beam_search.py:13-158](file://vllm/beam_search.py#L13-L158)

**章节来源**
- [vllm/entrypoints/llm.py:382-385](file://vllm/entrypoints/llm.py#L382-L385)

## 性能考虑
- 批处理与连续预填充：合理设置 max_num_batched_tokens、enable_chunked_prefill，提升 GPU 利用率。
- 内存与缓存：通过 gpu_memory_utilization 与 kv_cache_memory_bytes 控制 KV 缓存大小；必要时启用 CPU offload 以降低显存占用。
- 执行模式：enforce_eager 可减少编译开销，适合小规模或调试场景；生产环境建议保持混合模式以获得更好吞吐。
- 编译与注意力：根据硬件选择合适的 compilation_config 与 attention_config，平衡延迟与吞吐。
- 束搜索：beam_width 与 concurrency_limit 影响显存与吞吐，建议按资源情况权衡。

[本节为通用指导，无需特定文件来源]

## 故障排查指南
- 单进程数据并行报错：LLM(data_parallel_size>1) 在单进程下会抛出异常，请参考多进程示例。
- swap_space 参数：已被弃用并忽略，若传入将触发警告。
- kv_transfer_config 校验失败：字典无法转换为 KVTransferConfig 时会抛出错误，检查字段与类型。
- 生成/对话/编码任务不匹配：调用对应方法时若模型 runner_type 不匹配会抛出异常，确保模型转换为 generate/pooling。
- 参数长度不一致：prompts 与 sampling_params/lora_request/priority 长度必须一致，否则抛出异常。
- 最大长度限制：总 token 数不超过 max_model_len，超出会被截断。
- LoRA 冲突：多模态默认 LoRA 与显式 LoRARequest 冲突时会告警并优先使用显式请求。

**章节来源**
- [vllm/entrypoints/llm.py:327-340](file://vllm/entrypoints/llm.py#L327-L340)
- [vllm/entrypoints/llm.py:261-270](file://vllm/entrypoints/llm.py#L261-L270)
- [vllm/entrypoints/llm.py:282-299](file://vllm/entrypoints/llm.py#L282-L299)
- [vllm/entrypoints/llm.py:481-487](file://vllm/entrypoints/llm.py#L481-L487)
- [vllm/entrypoints/llm.py:1732-1736](file://vllm/entrypoints/llm.py#L1732-L1736)
- [vllm/entrypoints/llm.py:1747-1752](file://vllm/entrypoints/llm.py#L1747-L1752)
- [vllm/entrypoints/llm.py:1759-1768](file://vllm/entrypoints/llm.py#L1759-L1768)
- [tests/entrypoints/llm/test_generate.py:94-111](file://tests/entrypoints/llm/test_generate.py#L94-L111)

## 结论
LLM 类以“高内聚、低耦合”的方式封装了 vLLM 的核心能力：从输入预处理、请求渲染、队列管理到执行循环与结果聚合，既满足离线批量推理的高性能需求，又提供了清晰直观的 API。结合束搜索、多模态、池化与评分等丰富能力，LLM 类能够覆盖从基础文本生成到复杂检索增强与结构化输出的多种应用场景。

[本节为总结性内容，无需特定文件来源]

## 附录

### 使用场景与示例路径
- 基础文本生成：参考同步生成示例，直接调用 generate()。
  - [examples/offline_inference/llm_engine_example.py:14-29](file://examples/offline_inference/llm_engine_example.py#L14-L29)
- 批量推理（Ray Data）：参考批量推理示例，配置 vLLMEngineProcessorConfig 并进行流式处理。
  - [examples/offline_inference/batch_llm_inference.py:44-76](file://examples/offline_inference/batch_llm_inference.py#L44-L76)
- 异步流式输出：参考异步流式示例，使用 AsyncLLM（V1 引擎）进行 DELTA 模式流式生成。
  - [examples/offline_inference/async_llm_streaming.py:36-59](file://examples/offline_inference/async_llm_streaming.py#L36-L59)
- 束搜索：调用 beam_search()，设置 beam 宽度与并发限制。
  - [vllm/entrypoints/llm.py:679-834](file://vllm/entrypoints/llm.py#L679-L834)
- 参数验证与边界条件：参考生成测试，覆盖多采样参数、优先级、最大长度与日志统计。
  - [tests/entrypoints/llm/test_generate.py:48-124](file://tests/entrypoints/llm/test_generate.py#L48-L124)

### 关键流程图（参数校验与错误处理）
```mermaid
flowchart TD
A["构造 LLM"] --> B{"data_parallel_size > 1 且非外部启动?"}
B --> |是| C["抛出异常: 不支持单进程数据并行"]
B --> |否| D["继续初始化"]
D --> E{"传入 swap_space ?"}
E --> |是| F["警告: 已弃用并忽略"]
E --> |否| G["继续"]
G --> H{"kv_transfer_config 为字典?"}
H --> |是| I["尝试转换为 KVTransferConfig"]
I --> J{"转换成功?"}
J --> |否| K["抛出错误: 无效 kv_transfer_config"]
J --> |是| L["继续"]
H --> |否| L
```

**图表来源**
- [vllm/entrypoints/llm.py:327-340](file://vllm/entrypoints/llm.py#L327-L340)
- [vllm/entrypoints/llm.py:261-270](file://vllm/entrypoints/llm.py#L261-L270)
- [vllm/entrypoints/llm.py:282-299](file://vllm/entrypoints/llm.py#L282-L299)