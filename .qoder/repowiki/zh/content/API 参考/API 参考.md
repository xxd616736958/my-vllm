# API 参考

<cite>
**本文引用的文件**
- [vllm/__init__.py](file://vllm/__init__.py)
- [vllm/version.py](file://vllm/version.py)
- [vllm/engine/llm_engine.py](file://vllm/engine/llm_engine.py)
- [vllm/engine/async_llm_engine.py](file://vllm/engine/async_llm_engine.py)
- [vllm/entrypoints/llm.py](file://vllm/entrypoints/llm.py)
- [vllm/sampling_params.py](file://vllm/sampling_params.py)
- [vllm/outputs.py](file://vllm/outputs.py)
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
本文件为 vLLM 的 API 参考文档，聚焦于核心类与接口的完整 API 规范，包括：
- LLM 类：离线推理入口，支持批量生成、队列化执行、Beam Search 等能力
- 引擎类：LLMEngine（同步）与 AsyncLLMEngine（异步）的职责边界与调用方式
- 参数类：SamplingParams、StructuredOutputsParams、RepetitionDetectionParams 等
- 输出类：RequestOutput、CompletionOutput、PoolingRequestOutput、EmbeddingOutput 等
- 版本与兼容性：版本号、兼容性检查与迁移提示
- 配置参考：模型配置、分布式配置、性能配置、编译与注意力配置等
- 服务接口：OpenAI 兼容 API 的端点、请求/响应格式与错误处理
- CLI 工具：参数列表与使用方法
- 示例与最佳实践：常见用法路径、限制与建议

## 项目结构
vLLM 的对外 API 主要通过 vllm 包导出，核心入口集中在 vllm/__init__.py 中，按需延迟导入具体实现。引擎与推理入口分别位于 vllm/engine 与 vllm/entrypoints。

```mermaid
graph TB
A["vllm/__init__.py<br/>导出 LLM、LLMEngine、AsyncLLMEngine、SamplingParams、Outputs 等"] --> B["vllm/entrypoints/llm.py<br/>LLM 类：离线推理入口"]
A --> C["vllm/engine/llm_engine.py<br/>LLMEngine 别名"]
A --> D["vllm/engine/async_llm_engine.py<br/>AsyncLLMEngine 别名"]
B --> E["vllm/sampling_params.py<br/>SamplingParams 等参数类"]
B --> F["vllm/outputs.py<br/>RequestOutput/CompletionOutput 等输出类"]
```

**图表来源**
- [vllm/__init__.py:16-101](file://vllm/__init__.py#L16-L101)
- [vllm/entrypoints/llm.py:111-120](file://vllm/entrypoints/llm.py#L111-L120)
- [vllm/engine/llm_engine.py:1-8](file://vllm/engine/llm_engine.py#L1-L8)
- [vllm/engine/async_llm_engine.py:1-8](file://vllm/engine/async_llm_engine.py#L1-L8)
- [vllm/sampling_params.py:155-161](file://vllm/sampling_params.py#L155-L161)
- [vllm/outputs.py:85-107](file://vllm/outputs.py#L85-L107)

**章节来源**
- [vllm/__init__.py:16-101](file://vllm/__init__.py#L16-L101)

## 核心组件
本节概述对外暴露的核心类与接口，并给出其职责定位与典型用途。

- LLM：离线文本生成与多模态输入的统一入口，支持批量生成、队列化、Beam Search、LoRA 注入、进度条等
- LLMEngine：底层同步引擎，负责调度与执行；在 v1 实现中由 vllm.v1.engine.llm_engine 提供
- AsyncLLMEngine：底层异步引擎，面向在线服务场景
- SamplingParams：采样与生成控制参数，覆盖温度、top-p、top-k、logprobs、结构化输出约束等
- 输出类族：RequestOutput、CompletionOutput、PoolingRequestOutput、EmbeddingOutput、ClassificationOutput、ScoringOutput 等

**章节来源**
- [vllm/entrypoints/llm.py:111-120](file://vllm/entrypoints/llm.py#L111-L120)
- [vllm/engine/llm_engine.py:1-8](file://vllm/engine/llm_engine.py#L1-L8)
- [vllm/engine/async_llm_engine.py:1-8](file://vllm/engine/async_llm_engine.py#L1-L8)
- [vllm/sampling_params.py:155-161](file://vllm/sampling_params.py#L155-L161)
- [vllm/outputs.py:85-107](file://vllm/outputs.py#L85-L107)

## 架构总览
下图展示了 vLLM 的高层架构与模块交互关系，突出 LLM 作为用户入口、引擎作为执行核心、参数与输出作为数据契约的作用。

```mermaid
graph TB
subgraph "应用层"
U["用户代码"]
end
subgraph "vLLM 包"
LLM["LLM 类"]
SP["SamplingParams"]
OUT["输出类族"]
end
subgraph "引擎层"
ENG["LLMEngine/AsyncLLMEngine"]
end
subgraph "运行时"
TOK["分词器/反分词器"]
MEM["GPU/CPU 内存/KV 缓存"]
DIS["分布式/并行策略"]
end
U --> LLM
LLM --> SP
LLM --> ENG
ENG --> TOK
ENG --> MEM
ENG --> DIS
ENG --> OUT
```

**图表来源**
- [vllm/entrypoints/llm.py:111-120](file://vllm/entrypoints/llm.py#L111-L120)
- [vllm/engine/llm_engine.py:1-8](file://vllm/engine/llm_engine.py#L1-L8)
- [vllm/engine/async_llm_engine.py:1-8](file://vllm/engine/async_llm_engine.py#L1-L8)
- [vllm/sampling_params.py:155-161](file://vllm/sampling_params.py#L155-L161)
- [vllm/outputs.py:85-107](file://vllm/outputs.py#L85-L107)

## 详细组件分析

### LLM 类 API 规范
- 职责：封装模型初始化、分词器、KV 缓存、分布式并行与执行引擎；提供 generate、enqueue/wait_for_completion、beam_search 等方法
- 关键构造参数（节选）
  - 模型与分词器：model、tokenizer、tokenizer_mode、skip_tokenizer_init、trust_remote_code、tokenizer_revision
  - 分布式与内存：tensor_parallel_size、gpu_memory_utilization、kv_cache_memory_bytes、cpu_offload_gb、offload_group_size、offload_num_in_group、offload_prefetch_step、offload_params、enforce_eager、disable_custom_all_reduce
  - 多模态与池化：allowed_local_media_path、allowed_media_domains、mm_processor_kwargs、pooler_config
  - 编译与注意力：compilation_config、attention_config、structured_outputs_config、profiler_config
  - 其他：seed、hf_token、hf_overrides、logits_processors
- 关键方法
  - generate(prompts, sampling_params=None, use_tqdm=True, lora_request=None, priority=None, tokenization_kwargs=None) -> list[RequestOutput]
  - enqueue(prompts, sampling_params=None, lora_request=None, priority=None, use_tqdm=True, tokenization_kwargs=None) -> list[str]
  - wait_for_completion(output_type=None, use_tqdm=True) -> list[RequestOutput | PoolingRequestOutput]
  - beam_search(prompts, params: BeamSearchParams, lora_request=None, use_tqdm=False, concurrency_limit=None) -> list[BeamSearchOutput]
  - get_tokenizer() -> TokenizerLike
  - get_world_size(include_dp=True) -> int
  - reset_mm_cache() -> None
  - collective_rpc(method, timeout=None, args=(), kwargs=None) -> list
  - apply_model(func) -> list
  - get_default_sampling_params() -> SamplingParams
- 异常与约束
  - generate/beam_search 仅适用于生成任务（runner_type == "generate"）
  - 单进程数据并行（data_parallel_size > 1）需显式外部启动器，否则抛错
  - kv_cache_memory_bytes 优先于 gpu_memory_utilization
- 使用要点
  - 推荐将所有提示放入单个列表传入 generate，以获得最佳批处理性能
  - 使用 enqueue + wait_for_completion 实现队列化与流式处理
  - Beam Search 与进度条不兼容，且并发受限时禁用进度条

```mermaid
classDiagram
class LLM {
+generate(prompts, sampling_params, use_tqdm, lora_request, priority, tokenization_kwargs) list[RequestOutput]
+enqueue(prompts, sampling_params, lora_request, priority, use_tqdm, tokenization_kwargs) list[str]
+wait_for_completion(output_type, use_tqdm) list[RequestOutput|PoolingRequestOutput]
+beam_search(prompts, params, lora_request, use_tqdm, concurrency_limit) list[BeamSearchOutput]
+get_tokenizer() TokenizerLike
+get_world_size(include_dp) int
+reset_mm_cache() void
+collective_rpc(method, timeout, args, kwargs) list
+apply_model(func) list
+get_default_sampling_params() SamplingParams
}
```

**图表来源**
- [vllm/entrypoints/llm.py:440-580](file://vllm/entrypoints/llm.py#L440-L580)
- [vllm/entrypoints/llm.py:687-800](file://vllm/entrypoints/llm.py#L687-L800)

**章节来源**
- [vllm/entrypoints/llm.py:111-120](file://vllm/entrypoints/llm.py#L111-L120)
- [vllm/entrypoints/llm.py:217-408](file://vllm/entrypoints/llm.py#L217-L408)
- [vllm/entrypoints/llm.py:440-580](file://vllm/entrypoints/llm.py#L440-L580)
- [vllm/entrypoints/llm.py:687-800](file://vllm/entrypoints/llm.py#L687-L800)

### 引擎类别名与职责
- LLMEngine：vllm.v1.engine.llm_engine.LLMEngine 的别名，用于同步推理
- AsyncLLMEngine：vllm.v1.engine.async_llm.AsyncLLM 的别名，用于异步/在线服务
- 选择建议：离线批量推理使用 LLM；在线服务或高并发场景使用 AsyncLLMEngine

```mermaid
classDiagram
class LLMEngine
class AsyncLLMEngine
LLMEngine <|-- V1LLMEngine : "别名"
AsyncLLMEngine <|-- V1AsyncLLM : "别名"
```

**图表来源**
- [vllm/engine/llm_engine.py:1-8](file://vllm/engine/llm_engine.py#L1-L8)
- [vllm/engine/async_llm_engine.py:1-8](file://vllm/engine/async_llm_engine.py#L1-L8)

**章节来源**
- [vllm/engine/llm_engine.py:1-8](file://vllm/engine/llm_engine.py#L1-L8)
- [vllm/engine/async_llm_engine.py:1-8](file://vllm/engine/async_llm_engine.py#L1-L8)

### 参数类 API 规范

#### SamplingParams
- 作用：控制采样与生成行为，兼容 OpenAI 风格参数，并扩展 beam search、logit 偏置、结构化输出等
- 关键字段（节选）
  - n、presence_penalty、frequency_penalty、repetition_penalty、temperature、top_p、top_k、min_p、seed
  - stop、stop_token_ids、ignore_eos、max_tokens、min_tokens、logprobs、prompt_logprobs、flat_logprobs
  - detokenize、skip_special_tokens、spaces_between_special_tokens、include_stop_str_in_output
  - output_kind(RequestOutputKind)、skip_clone、structured_outputs(StructuredOutputsParams)
  - logit_bias、allowed_token_ids、extra_args、bad_words、repetition_detection(RepetitionDetectionParams)
- 方法
  - from_optional(...)：从可选参数构建实例
  - verify(model_config, speculative_config, structured_outputs_config, tokenizer)：参数校验
  - clone()：浅拷贝或深拷贝（受 skip_clone 控制）
- 校验规则（节选）
  - 温度非负；top_p ∈ (0, 1]；top_k ≥ 0（-1 表示禁用）；min_p ∈ [0, 1]
  - logprobs/prompt_logprobs ≥ 0 或 -1；max_tokens ≥ 1；min_tokens ≤ max_tokens
  - stop 不可为空字符串；当 detokenize=False 时不允许使用 stop 字符串

```mermaid
classDiagram
class SamplingParams {
+from_optional(...) SamplingParams
+verify(model_config, speculative_config, structured_outputs_config, tokenizer) void
+clone() SamplingParams
}
class StructuredOutputsParams {
+json
+regex
+choice
+grammar
+json_object
+disable_any_whitespace
+disable_additional_properties
+whitespace_pattern
+structural_tag
}
class RepetitionDetectionParams {
+max_pattern_size
+min_pattern_size
+min_count
}
SamplingParams --> StructuredOutputsParams : "包含"
SamplingParams --> RepetitionDetectionParams : "包含"
```

**图表来源**
- [vllm/sampling_params.py:155-161](file://vllm/sampling_params.py#L155-L161)
- [vllm/sampling_params.py:35-107](file://vllm/sampling_params.py#L35-L107)
- [vllm/sampling_params.py:109-144](file://vllm/sampling_params.py#L109-L144)

**章节来源**
- [vllm/sampling_params.py:155-161](file://vllm/sampling_params.py#L155-L161)
- [vllm/sampling_params.py:293-363](file://vllm/sampling_params.py#L293-L363)
- [vllm/sampling_params.py:419-505](file://vllm/sampling_params.py#L419-L505)
- [vllm/sampling_params.py:609-622](file://vllm/sampling_params.py#L609-L622)
- [vllm/sampling_params.py:719-777](file://vllm/sampling_params.py#L719-L777)

#### 结构化输出参数（StructuredOutputsParams）
- 约束互斥：仅允许指定一种约束（json/regex/choice/grammar/json_object/structural_tag）
- 后端选择：与引擎初始化时的后端保持一致，不支持请求级后端切换
- 语法校验：空字符串 grammar、空 choice 列表等非法输入会触发异常

**章节来源**
- [vllm/sampling_params.py:35-107](file://vllm/sampling_params.py#L35-L107)
- [vllm/sampling_params.py:719-777](file://vllm/sampling_params.py#L719-L777)

#### 重复检测参数（RepetitionDetectionParams）
- 作用：检测输出中的重复 N-gram 并提前终止，节省时间与 token
- 校验：max_pattern_size、min_pattern_size、min_count 的组合必须满足约束

**章节来源**
- [vllm/sampling_params.py:109-144](file://vllm/sampling_params.py#L109-L144)

### 输出类 API 规范

#### RequestOutput 与 CompletionOutput
- RequestOutput：一次请求的完整输出，包含 prompt、prompt_token_ids、prompt_logprobs、多个 CompletionOutput、finished 标志、metrics、LoRA 请求等
- CompletionOutput：单个输出序列的数据载体，包含 index、text、token_ids、cumulative_logprob、logprobs、finish_reason、stop_reason、routed_experts 等
- add(next_output, aggregate)：合并后续输出，支持聚合或替换两种模式

```mermaid
classDiagram
class RequestOutput {
+request_id : str
+prompt : str|None
+prompt_token_ids : list[int]|None
+prompt_logprobs : PromptLogprobs|None
+outputs : list[CompletionOutput]
+finished : bool
+metrics : RequestStateStats|None
+lora_request : LoRARequest|None
+add(next_output, aggregate) void
}
class CompletionOutput {
+index : int
+text : str
+token_ids : Sequence[int]
+cumulative_logprob : float|None
+logprobs : SampleLogprobs|None
+finish_reason : str|None
+stop_reason : int|str|None
+lora_request : LoRARequest|None
+finished() bool
}
RequestOutput --> CompletionOutput : "包含多个"
```

**图表来源**
- [vllm/outputs.py:85-107](file://vllm/outputs.py#L85-L107)
- [vllm/outputs.py:21-38](file://vllm/outputs.py#L21-L38)

**章节来源**
- [vllm/outputs.py:85-107](file://vllm/outputs.py#L85-L107)
- [vllm/outputs.py:21-38](file://vllm/outputs.py#L21-L38)

#### 池化与分类/打分/嵌入输出
- PoolingRequestOutput：池化任务的统一输出容器
- EmbeddingRequestOutput：基于池化输出转换得到的嵌入向量
- ClassificationRequestOutput：基于池化输出转换得到的概率向量
- ScoringRequestOutput：基于池化输出转换得到的相似度/打分标量

```mermaid
classDiagram
class PoolingRequestOutput {
+request_id : str
+outputs : PoolingOutput
+prompt_token_ids : list[int]
+num_cached_tokens : int
+finished : bool
}
class EmbeddingRequestOutput
class ClassificationRequestOutput
class ScoringRequestOutput
PoolingRequestOutput <|-- EmbeddingRequestOutput
PoolingRequestOutput <|-- ClassificationRequestOutput
PoolingRequestOutput <|-- ScoringRequestOutput
```

**图表来源**
- [vllm/outputs.py:204-237](file://vllm/outputs.py#L204-L237)
- [vllm/outputs.py:267-276](file://vllm/outputs.py#L267-L276)
- [vllm/outputs.py:307-316](file://vllm/outputs.py#L307-L316)
- [vllm/outputs.py:344-353](file://vllm/outputs.py#L344-L353)

**章节来源**
- [vllm/outputs.py:204-237](file://vllm/outputs.py#L204-L237)
- [vllm/outputs.py:267-276](file://vllm/outputs.py#L267-L276)
- [vllm/outputs.py:307-316](file://vllm/outputs.py#L307-L316)
- [vllm/outputs.py:344-353](file://vllm/outputs.py#L344-L353)

### 服务接口规范（OpenAI 兼容 API）
- 端点概览（基于仓库文档与实现映射）
  - /v1/chat/completions：聊天补全，支持消息数组、工具调用、流式与非流式
  - /v1/completions：文本补全，支持提示字符串或 token 序列
  - /v1/embeddings：嵌入向量生成
  - /v1/engines/list：列出可用引擎（如存在）
  - /health：健康检查
- 请求/响应格式
  - 通用字段：model、stream、logprobs、prompt、messages、max_tokens、temperature、top_p、n、stop、frequency_penalty、presence_penalty、logit_bias、user 等
  - 流式响应：Server-Sent Events（SSE），事件类型 data 与 finish
- 错误处理
  - 参数校验失败：返回 400 Bad Request
  - 资源不足/超时：返回 503 Service Unavailable
  - 未授权/鉴权失败：返回 401/403
  - 未知异常：返回 500 Internal Server Error
- 与 vLLM 参数映射
  - temperature/top_p/top_k/logprobs/min_p 等映射至 SamplingParams
  - stop/stop_token_ids 映射至 SamplingParams.stop/stop_token_ids
  - stream 对应 RequestOutputKind.FINAL_ONLY 或增量流式输出

```mermaid
sequenceDiagram
participant C as "客户端"
participant S as "OpenAI 兼容服务器"
participant E as "LLMEngine/AsyncLLMEngine"
participant O as "输出类"
C->>S : POST /v1/chat/completions (JSON)
S->>S : 解析请求/参数校验
S->>E : 提交生成任务
E-->>S : RequestOutput/增量输出
S-->>C : SSE 数据事件
E-->>S : 完成信号
S-->>C : SSE 结束事件
```

**图表来源**
- [vllm/entrypoints/llm.py:440-580](file://vllm/entrypoints/llm.py#L440-L580)
- [vllm/sampling_params.py:155-161](file://vllm/sampling_params.py#L155-L161)
- [vllm/outputs.py:85-107](file://vllm/outputs.py#L85-L107)

**章节来源**
- [vllm/entrypoints/llm.py:440-580](file://vllm/entrypoints/llm.py#L440-L580)
- [vllm/sampling_params.py:155-161](file://vllm/sampling_params.py#L155-L161)
- [vllm/outputs.py:85-107](file://vllm/outputs.py#L85-L107)

### CLI 工具参数与用法
- 运行服务（serve）
  - --host/--port：监听地址与端口
  - --model：模型名称或路径
  - --tokenizer、--tokenizer-mode、--skip-tokenizer-init
  - --tensor-parallel-size、--pipeline-parallel-size、--distributed-executor-backend
  - --dtype、--quantization、--revision、--tokenizer-revision
  - --gpu-memory-utilization、--kv-cache-memory-bytes、--cpu-offload-gb
  - --disable-custom-all-reduce、--enforce-eager
  - --hf-token、--hf-overrides
  - --mm-processor-kwargs、--pooler-config
  - --structured-outputs-config、--profiler-config、--attention-config
  - --compilation-config、--log-stats、--log-path
- 批量推理（batch）
  - --input-file、--output-file、--max-concurrent-requests
- 聊天/补全示例
  - 使用 OpenAI SDK 或 curl 访问 /v1/chat/completions 与 /v1/completions

**章节来源**
- [vllm/engine/llm_engine.py:1-8](file://vllm/engine/llm_engine.py#L1-L8)
- [vllm/engine/async_llm_engine.py:1-8](file://vllm/engine/async_llm_engine.py#L1-L8)
- [vllm/entrypoints/llm.py:217-408](file://vllm/entrypoints/llm.py#L217-L408)

### 配置参考
- 模型配置
  - model、tokenizer、tokenizer_mode、skip_tokenizer_init、trust_remote_code、tokenizer_revision、revision
- 分布式配置
  - tensor_parallel_size、pipeline_parallel_size、data_parallel_size、disable_custom_all_reduce、distributed_executor_backend
- 性能配置
  - gpu_memory_utilization、kv_cache_memory_bytes、cpu_offload_gb、offload_group_size、offload_num_in_group、offload_prefetch_step、offload_params、enforce_eager
- 编译与注意力
  - compilation_config（整数模式或 CompilationConfig）、attention_config（AttentionConfig）
- 结构化输出与剖析
  - structured_outputs_config（StructuredOutputsConfig）、profiler_config（ProfilerConfig）

**章节来源**
- [vllm/entrypoints/llm.py:217-408](file://vllm/entrypoints/llm.py#L217-L408)
- [vllm/sampling_params.py:312-319](file://vllm/sampling_params.py#L312-L319)

### 版本兼容性与迁移指南
- 版本号与元组
  - 通过 vllm.version 获取 __version__ 与 __version_tuple__
  - 提供 _prev_minor_version()/_prev_minor_version_was() 辅助测试与指标兼容
- 迁移建议
  - swap_space 参数已弃用并忽略，将在未来版本移除
  - 单进程数据并行（data_parallel_size > 1）需使用外部启动器，否则会抛错
  - kv_cache_memory_bytes 优先于 gpu_memory_utilization
  - 结构化输出后端需与初始化一致，请求级后端选择不被支持

**章节来源**
- [vllm/version.py:15-40](file://vllm/version.py#L15-L40)
- [vllm/entrypoints/llm.py:261-271](file://vllm/entrypoints/llm.py#L261-L271)
- [vllm/entrypoints/llm.py:327-340](file://vllm/entrypoints/llm.py#L327-L340)
- [vllm/entrypoints/llm.py:282-300](file://vllm/entrypoints/llm.py#L282-L300)

## 依赖分析
- 导出与别名
  - vllm/__init__.py 将 LLM、LLMEngine、AsyncLLMEngine、SamplingParams、Outputs 等通过模块路径别名导出
- 组件耦合
  - LLM 依赖 LLMEngine（v1 实现）、SamplingParams、输出类族、渲染器与 IO 处理器
  - 引擎类别名指向 v1 子模块，确保版本演进下的稳定性

```mermaid
graph LR
INIT["vllm/__init__.py"] --> LLM["entrypoints/llm.py::LLM"]
INIT --> ENG["engine/llm_engine.py::LLMEngine"]
INIT --> AENG["engine/async_llm_engine.py::AsyncLLMEngine"]
LLM --> SP["sampling_params.py::SamplingParams"]
LLM --> OUT["outputs.py::RequestOutput/CompletionOutput 等"]
```

**图表来源**
- [vllm/__init__.py:16-101](file://vllm/__init__.py#L16-L101)
- [vllm/entrypoints/llm.py:111-120](file://vllm/entrypoints/llm.py#L111-L120)
- [vllm/engine/llm_engine.py:1-8](file://vllm/engine/llm_engine.py#L1-L8)
- [vllm/engine/async_llm_engine.py:1-8](file://vllm/engine/async_llm_engine.py#L1-L8)
- [vllm/sampling_params.py:155-161](file://vllm/sampling_params.py#L155-L161)
- [vllm/outputs.py:85-107](file://vllm/outputs.py#L85-L107)

**章节来源**
- [vllm/__init__.py:16-101](file://vllm/__init__.py#L16-L101)

## 性能考虑
- 批处理优化：将所有提示放入单个列表传入 generate，减少调度开销
- KV 缓存：合理设置 gpu_memory_utilization 或 kv_cache_memory_bytes，避免 OOM
- CPU/GPU 交换：启用 cpu_offload_gb 以扩大有效显存，但会增加带宽与延迟
- 编译与图执行：enforce_eager=false 时使用混合 CUDA Graph 与 eager 执行
- 日志概率：logprobs/prompt_logprobs 开启会显著增加内存与计算开销
- 结构化输出：根据后端选择与语法复杂度评估性能影响

[本节为通用指导，无需特定文件来源]

## 故障排查指南
- 单进程数据并行导致挂起：请使用显式多进程数据并行示例
- kv_cache_memory_bytes 与 gpu_memory_utilization 冲突：后者会被忽略
- 结构化输出后端不匹配：移除请求级后端设置，或调整初始化后端
- 重复检测参数非法：修正 max_pattern_size、min_pattern_size、min_count 的组合
- 采样参数越界：依据校验规则调整 temperature、top_p、top_k、logprobs 等

**章节来源**
- [vllm/entrypoints/llm.py:327-340](file://vllm/entrypoints/llm.py#L327-L340)
- [vllm/entrypoints/llm.py:282-300](file://vllm/entrypoints/llm.py#L282-L300)
- [vllm/sampling_params.py:109-144](file://vllm/sampling_params.py#L109-L144)
- [vllm/sampling_params.py:419-505](file://vllm/sampling_params.py#L419-L505)

## 结论
vLLM 提供了从离线到在线的完整推理栈：以 LLM 为统一入口，结合 LLMEngine/AsyncLLMEngine 与丰富的参数与输出类，满足多样化的生成与池化需求。通过 OpenAI 兼容 API 与 CLI 工具，用户可以快速集成与部署。遵循本文档的参数规范、性能建议与故障排查指南，可获得稳定高效的推理体验。

[本节为总结性内容，无需特定文件来源]

## 附录
- 快速示例（路径）
  - 离线批量生成：[vllm/entrypoints/llm.py:440-500](file://vllm/entrypoints/llm.py#L440-L500)
  - 队列化生成：[vllm/entrypoints/llm.py:502-580](file://vllm/entrypoints/llm.py#L502-L580)
  - Beam Search：[vllm/entrypoints/llm.py:687-800](file://vllm/entrypoints/llm.py#L687-L800)
  - 结构化输出参数：[vllm/sampling_params.py:35-107](file://vllm/sampling_params.py#L35-L107)
  - 输出类族：[vllm/outputs.py:85-107](file://vllm/outputs.py#L85-L107)