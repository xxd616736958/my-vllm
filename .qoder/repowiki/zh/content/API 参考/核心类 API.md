# 核心类 API

<cite>
**本文引用的文件**
- [vllm/outputs.py](file://vllm/outputs.py)
- [vllm/sampling_params.py](file://vllm/sampling_params.py)
- [vllm/pooling_params.py](file://vllm/pooling_params.py)
- [vllm/sequence.py](file://vllm/sequence.py)
- [vllm/logits_process.py](file://vllm/logits_process.py)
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
本文件面向 vLLM 的核心类 API，系统性梳理以下关键类型与参数类的接口规范与使用方法：
- 输出类：RequestOutput、CompletionOutput、PoolingOutput、PoolingRequestOutput 及其衍生类（EmbeddingRequestOutput、ClassificationRequestOutput、ScoringRequestOutput）
- 参数类：SamplingParams、StructuredOutputsParams、RepetitionDetectionParams、PoolingParams、LateInteractionParams
- 数据结构：Sequence 相关类型（此处以 IntermediateTensors 为代表）、LogitsProcessor 类型别名与处理器实现
- 关系与依赖：类之间的继承、组合与泛型关系；参数类对采样/池化流程的影响；异常与校验机制

目标是帮助使用者快速理解各类型的职责、字段含义、构造方式、典型用法、异常处理与最佳实践。

## 项目结构
围绕核心类 API 的相关源码主要位于 vllm 子目录中，涉及输出、采样、池化、序列中间张量以及 logits 处理器等模块。

```mermaid
graph TB
subgraph "核心输出"
RO["RequestOutput"]
CO["CompletionOutput"]
PO["PoolingOutput"]
PRO["PoolingRequestOutput[O]"]
ERO["EmbeddingRequestOutput"]
CRO["ClassificationRequestOutput"]
SRO["ScoringRequestOutput"]
end
subgraph "参数类"
SP["SamplingParams"]
SOP["StructuredOutputsParams"]
RDP["RepetitionDetectionParams"]
PP["PoolingParams"]
LIP["LateInteractionParams"]
end
subgraph "数据结构与处理器"
IT["IntermediateTensors"]
LP["LogitsProcessor 类型别名"]
NBW["NoBadWordsLogitsProcessor"]
end
RO --> CO
PRO --> PO
ERO --> PRO
CRO --> PRO
SRO --> PRO
SP --> RO
PP --> PRO
PP --> PO
SP --> SOP
SP --> RDP
PP --> LIP
LP --> NBW
IT --> RO
```

**图示来源**
- [vllm/outputs.py:21-354](file://vllm/outputs.py#L21-L354)
- [vllm/sampling_params.py:155-907](file://vllm/sampling_params.py#L155-L907)
- [vllm/pooling_params.py:34-229](file://vllm/pooling_params.py#L34-L229)
- [vllm/sequence.py:16-65](file://vllm/sequence.py#L16-L65)
- [vllm/logits_process.py:10-122](file://vllm/logits_process.py#L10-L122)

**章节来源**
- [vllm/outputs.py:1-354](file://vllm/outputs.py#L1-L354)
- [vllm/sampling_params.py:1-907](file://vllm/sampling_params.py#L1-L907)
- [vllm/pooling_params.py:1-229](file://vllm/pooling_params.py#L1-L229)
- [vllm/sequence.py:1-65](file://vllm/sequence.py#L1-L65)
- [vllm/logits_process.py:1-122](file://vllm/logits_process.py#L1-L122)

## 核心组件
本节概述各核心类的职责与关键字段，便于快速定位与查阅。

- RequestOutput
  - 职责：封装一次补全请求的完整输出，包含提示词、输出序列集合、完成状态、指标、LoRA 请求等。
  - 关键字段：request_id、prompt、prompt_token_ids、prompt_logprobs、outputs（列表，元素为 CompletionOutput）、finished、metrics、lora_request、encoder_prompt、encoder_prompt_token_ids、num_cached_tokens、kv_transfer_params。
  - 方法：add(next_output, aggregate) 合并后续输出；__repr__ 返回可读字符串。
  - 典型用法：在流式或非流式生成中收集与合并输出片段，最终得到完整结果。

- CompletionOutput
  - 职责：单个补全输出的数据载体。
  - 关键字段：index、text、token_ids、cumulative_logprob、logprobs、routed_experts、finish_reason、stop_reason、lora_request。
  - 方法：finished() 判断是否结束；__repr__ 返回可读字符串。

- PoolingOutput
  - 职责：池化任务的输出载体，通常为隐藏态或嵌入向量。
  - 关键字段：data（torch.Tensor）。
  - 方法：__repr__、__eq__ 比较两个输出是否相等。

- PoolingRequestOutput[O]
  - 泛型容器：封装一次池化请求的输出，O 一般为 EmbeddingOutput、ClassificationOutput 或 ScoringOutput。
  - 关键字段：request_id、outputs（O）、prompt_token_ids、num_cached_tokens、finished。
  - 方法：__repr__ 返回可读字符串。

- EmbeddingRequestOutput、ClassificationRequestOutput、ScoringRequestOutput
  - 基于 PoolingRequestOutput 的具体化：分别从 PoolingOutput 推导出 EmbeddingOutput、ClassificationOutput、ScoringOutput。
  - 提供 from_base 静态方法用于转换。

- SamplingParams
  - 职责：控制文本生成的采样策略与行为，兼容 OpenAI 风格参数，并扩展 beam search、结构化输出、重复检测等能力。
  - 关键字段：n、presence_penalty、frequency_penalty、repetition_penalty、temperature、top_p、top_k、min_p、seed、stop、stop_token_ids、ignore_eos、max_tokens、min_tokens、logprobs、prompt_logprobs、flat_logprobs、detokenize、skip_special_tokens、spaces_between_special_tokens、include_stop_str_in_output、output_kind、skip_clone、structured_outputs（StructuredOutputsParams）、logit_bias、allowed_token_ids、extra_args、bad_words、repetition_detection（RepetitionDetectionParams）等。
  - 方法：from_optional(...) 构造便捷方法；__post_init__ 进行默认值与边界修正；_verify_args/_verify_greedy_sampling 校验；sampling_type 缓存属性；clone 浅拷贝/深拷贝；verify(...) 综合校验；update_from_generation_config/update_from_tokenizer 与模型/分词器联动；for_sampler_warmup 预热参数。
  - 异常：VLLMValidationError、ValueError 等。

- StructuredOutputsParams
  - 职责：定义结构化输出约束（JSON/正则/选择/语法/对象/结构化标签），并进行互斥与存在性校验。
  - 关键字段：json、regex、choice、grammar、json_object、disable_any_whitespace、disable_additional_properties、whitespace_pattern、structural_tag，以及内部字段 _backend、_backend_was_auto。
  - 方法：__post_init__ 校验互斥与必选；all_constraints_none/all_non_structural_tag_constraints_none 辅助判断。

- RepetitionDetectionParams
  - 职责：检测输出中的重复 N-gram 模式，支持最小/最大模式大小与最小重复次数。
  - 关键字段：max_pattern_size、min_pattern_size、min_count。
  - 方法：__post_init__ 校验参数范围与组合有效性。

- PoolingParams
  - 职责：控制池化任务的参数，如维度缩减、激活开关、步长池化参数、延迟交互参数等。
  - 关键字段：use_activation、dimensions、step_tag_id、returned_token_ids、task、requires_token_ids、skip_reading_prefix_cache、late_interaction_params（LateInteractionParams）、extra_kwargs、output_kind。
  - 方法：clone 深拷贝；verify 校验任务与参数有效性；_merge_default_parameters/_set_default_parameters/_verify_valid_parameters 内部验证逻辑；__post_init__ 固化 output_kind 为 FINAL_ONLY。

- LateInteractionParams
  - 职责：工作节点侧延迟交互评分的元数据，支持缓存查询与评分文档两种模式。
  - 关键字段：mode（"cache_query"/"score_doc"）、query_key、query_uses。

- IntermediateTensors
  - 职责：流水线阶段间传递隐藏态与残差，以及 KV 连接器输出。
  - 关键字段：tensors（dict[str, torch.Tensor]）、kv_connector_output。
  - 方法：__getitem__/__setitem__/items/__len__/__eq__/__repr__ 支持字典式访问与切片。

- LogitsProcessor 类型别名与 NoBadWordsLogitsProcessor
  - 职责：对 logits 进行后处理以影响采样分布；NoBadWordsLogitsProcessor 实现禁止特定词序列的逻辑。
  - 类型别名：LogitsProcessor 定义函数签名，支持带/不带 prompt_token_ids 两种形式。
  - 处理器：NoBadWordsLogitsProcessor.__call__ 根据历史 token 与 bad_words_ids 对 logits 加偏置；__post_init__ 初始化 word_bias；_check_token_ids_bounds 校验 token id 范围。

**章节来源**
- [vllm/outputs.py:21-354](file://vllm/outputs.py#L21-L354)
- [vllm/sampling_params.py:155-907](file://vllm/sampling_params.py#L155-L907)
- [vllm/pooling_params.py:34-229](file://vllm/pooling_params.py#L34-L229)
- [vllm/sequence.py:16-65](file://vllm/sequence.py#L16-L65)
- [vllm/logits_process.py:10-122](file://vllm/logits_process.py#L10-L122)

## 架构总览
下图展示了核心类之间的关系与依赖，以及参数类如何驱动输出类的生成与转换。

```mermaid
classDiagram
class CompletionOutput {
+int index
+string text
+GenericSequence~int~ token_ids
+float|None cumulative_logprob
+SampleLogprobs|None logprobs
+np.ndarray|None routed_experts
+string|None finish_reason
+int|string|None stop_reason
+LoRARequest|None lora_request
+finished() bool
+__repr__() string
}
class PoolingOutput {
+torch.Tensor data
+__repr__() string
+__eq__(other) bool
}
class RequestOutput {
+string request_id
+string|None prompt
+int[]|None prompt_token_ids
+PromptLogprobs|None prompt_logprobs
+CompletionOutput[] outputs
+bool finished
+RequestStateStats|None metrics
+LoRARequest|None lora_request
+string|None encoder_prompt
+int[]|None encoder_prompt_token_ids
+int|None num_cached_tokens
+dict|None kv_transfer_params
+add(next_output, aggregate) void
+__repr__() string
}
class PoolingRequestOutput_O_ {
+string request_id
+O outputs
+int[] prompt_token_ids
+int num_cached_tokens
+bool finished
+__repr__() string
}
class EmbeddingRequestOutput {
+from_base(request_output) EmbeddingRequestOutput
}
class ClassificationRequestOutput {
+from_base(request_output) ClassificationRequestOutput
}
class ScoringRequestOutput {
+from_base(request_output) ScoringRequestOutput
}
class SamplingParams {
+int n
+float presence_penalty
+float frequency_penalty
+float repetition_penalty
+float temperature
+float top_p
+int top_k
+float min_p
+int|None seed
+str|list|None stop
+int[]|None stop_token_ids
+bool ignore_eos
+int|None max_tokens
+int min_tokens
+int|None logprobs
+int|None prompt_logprobs
+bool flat_logprobs
+bool detokenize
+bool skip_special_tokens
+bool spaces_between_special_tokens
+bool include_stop_str_in_output
+RequestOutputKind output_kind
+bool skip_clone
+StructuredOutputsParams|None structured_outputs
+dict|None logit_bias
+list|None allowed_token_ids
+dict|None extra_args
+list|None bad_words
+RepetitionDetectionParams|None repetition_detection
+from_optional(...) SamplingParams
+clone() SamplingParams
+verify(...) void
+sampling_type SamplingType
}
class StructuredOutputsParams {
+str|dict|None json
+str|None regex
+list|None choice
+str|None grammar
+bool|None json_object
+bool disable_any_whitespace
+bool disable_additional_properties
+str|None whitespace_pattern
+str|None structural_tag
+__post_init__() void
+all_constraints_none() bool
+all_non_structural_tag_constraints_none() bool
}
class RepetitionDetectionParams {
+int max_pattern_size
+int min_pattern_size
+int min_count
+__post_init__() void
}
class PoolingParams {
+bool|None use_activation
+int|None dimensions
+int|None step_tag_id
+list|None returned_token_ids
+PoolingTask|None task
+bool requires_token_ids
+bool|None skip_reading_prefix_cache
+LateInteractionParams|None late_interaction_params
+dict|None extra_kwargs
+RequestOutputKind output_kind
+clone() PoolingParams
+verify(ModelConfig) void
}
class LateInteractionParams {
+string mode
+string query_key
+int|None query_uses
}
class IntermediateTensors {
+dict~string, Tensor~ tensors
+KVConnectorOutput|None kv_connector_output
+__getitem__(key) any
+__setitem__(key, value) void
+items() iterator
+__len__() int
+__eq__(other) bool
+__repr__() string
}
class LogitsProcessor {
<<alias>>
}
class NoBadWordsLogitsProcessor {
+__call__(past_tokens_ids, logits) Tensor
+_init_word_bias(logits) void
+_check_token_ids_bounds(vocab_size) void
}
RequestOutput --> CompletionOutput : "包含多个"
PoolingRequestOutput_O_ --> PoolingOutput : "泛型 O"
EmbeddingRequestOutput --> PoolingRequestOutput_O_
ClassificationRequestOutput --> PoolingRequestOutput_O_
ScoringRequestOutput --> PoolingRequestOutput_O_
SamplingParams --> RequestOutput : "驱动生成"
SamplingParams --> StructuredOutputsParams : "组合"
SamplingParams --> RepetitionDetectionParams : "组合"
PoolingParams --> PoolingRequestOutput_O_ : "驱动池化"
PoolingParams --> LateInteractionParams : "组合"
LogitsProcessor <|.. NoBadWordsLogitsProcessor : "实现"
IntermediateTensors --> RequestOutput : "中间状态"
```

**图示来源**
- [vllm/outputs.py:21-354](file://vllm/outputs.py#L21-L354)
- [vllm/sampling_params.py:155-907](file://vllm/sampling_params.py#L155-L907)
- [vllm/pooling_params.py:34-229](file://vllm/pooling_params.py#L34-L229)
- [vllm/sequence.py:16-65](file://vllm/sequence.py#L16-L65)
- [vllm/logits_process.py:10-122](file://vllm/logits_process.py#L10-L122)

## 详细组件分析

### RequestOutput 与 CompletionOutput
- 属性与类型
  - RequestOutput：request_id、prompt、prompt_token_ids、prompt_logprobs、outputs（列表，元素为 CompletionOutput）、finished、metrics、lora_request、encoder_prompt、encoder_prompt_token_ids、num_cached_tokens、kv_transfer_params。
  - CompletionOutput：index、text、token_ids、cumulative_logprob、logprobs、routed_experts、finish_reason、stop_reason、lora_request。
- 方法
  - RequestOutput.add(next_output, aggregate)：按 index 合并或替换输出；aggregate=true 时拼接文本、扩展 token_ids、合并 logprobs 并更新统计信息。
  - CompletionOutput.finished()：根据 finish_reason 是否为空判断是否结束。
- 使用示例路径
  - 创建 RequestOutput：[vllm/outputs.py:109-144](file://vllm/outputs.py#L109-L144)
  - 合并输出片段：[vllm/outputs.py:145-174](file://vllm/outputs.py#L145-L174)
  - 打印输出：[vllm/outputs.py:175-188](file://vllm/outputs.py#L175-L188)
- 异常与边界
  - 若传入额外关键字参数，会发出警告但不会抛错（仅记录日志）。
  - 当 aggregate=true 且 token_ids 不可变序列时，会转换为可变序列以便扩展。
- 最佳实践
  - 流式场景建议使用 RequestOutputKind.CUMULATIVE 或 DELTA 控制输出粒度。
  - 合并前确保 index 对齐，避免重复覆盖。

**章节来源**
- [vllm/outputs.py:85-189](file://vllm/outputs.py#L85-L189)

### PoolingOutput 与 PoolingRequestOutput 及其衍生类
- 属性与类型
  - PoolingOutput：data（torch.Tensor）。
  - PoolingRequestOutput[O]：request_id、outputs（O）、prompt_token_ids、num_cached_tokens、finished。
  - EmbeddingRequestOutput/ClassificationRequestOutput/ScoringRequestOutput：通过 from_base 将 PoolingOutput 转换为具体输出类型。
- 使用示例路径
  - 定义池化输出与容器：[vllm/outputs.py:66-238](file://vllm/outputs.py#L66-L238)
  - 从 PoolingOutput 构造 EmbeddingOutput：[vllm/outputs.py:251-258](file://vllm/outputs.py#L251-L258)
  - 从 PoolingOutput 构造 ClassificationOutput：[vllm/outputs.py:290-298](file://vllm/outputs.py#L290-L298)
  - 从 PoolingOutput 构造 ScoringOutput：[vllm/outputs.py:329-339](file://vllm/outputs.py#L329-L339)
- 异常与边界
  - EmbeddingOutput/ClassificationOutput/ScoringOutput 在输入维度不匹配时抛出 ValueError。
- 最佳实践
  - 池化任务需明确 task 类型，确保参数合法。
  - FINAL_ONLY 输出模式适合池化任务，避免中间增量输出。

**章节来源**
- [vllm/outputs.py:66-354](file://vllm/outputs.py#L66-L354)

### SamplingParams 与 StructuredOutputsParams、RepetitionDetectionParams
- SamplingParams 关键字段与语义
  - 采样控制：n、presence_penalty、frequency_penalty、repetition_penalty、temperature、top_p、top_k、min_p、seed。
  - 停止与长度：stop、stop_token_ids、ignore_eos、max_tokens、min_tokens、include_stop_str_in_output。
  - 日志概率：logprobs、prompt_logprobs、flat_logprobs、detokenize、skip_special_tokens、spaces_between_special_tokens。
  - 输出粒度：output_kind（CUMULATIVE/DELTA/FINAL_ONLY）、skip_clone。
  - 结构化输出与过滤：structured_outputs（StructuredOutputsParams）、logit_bias、allowed_token_ids、extra_args。
  - 坏词与重复检测：bad_words、repetition_detection（RepetitionDetectionParams）。
- StructuredOutputsParams 校验
  - 互斥与必选：仅允许一种约束（json/regex/choice/grammar/json_object/structural_tag），且至少一个被设置。
- RepetitionDetectionParams 校验
  - max_pattern_size、min_pattern_size、min_count 必须满足范围与组合约束。
- 使用示例路径
  - from_optional 构造便捷参数：[vllm/sampling_params.py:293-363](file://vllm/sampling_params.py#L293-L363)
  - 采样类型推断（greedy/random/seeded）：[vllm/sampling_params.py:581-588](file://vllm/sampling_params.py#L581-L588)
  - 与生成配置/分词器联动：[vllm/sampling_params.py:510-580](file://vllm/sampling_params.py#L510-L580)
  - 综合校验 verify：[vllm/sampling_params.py:609-622](file://vllm/sampling_params.py#L609-L622)
- 异常与边界
  - 参数越界或非法组合会触发 VLLMValidationError 或 ValueError。
  - 温度过小会被提升到安全阈值，零温度强制 greedy 行为。
- 最佳实践
  - 使用 from_optional 快速构建常用参数组合。
  - 需要稳定复现实验时设置 seed；需要多分支输出时设置 n>1 并结合 output_kind。
  - 结构化输出建议优先使用 JSON/正则约束，并在 verify 中确保后端可用。

**章节来源**
- [vllm/sampling_params.py:155-907](file://vllm/sampling_params.py#L155-L907)

### PoolingParams 与 LateInteractionParams
- PoolingParams 关键字段与语义
  - 通用：use_activation、dimensions。
  - 嵌入：dimensions（支持 Matryoshka 维度）。
  - 分类/打分：use_activation。
  - 步长池化：step_tag_id、returned_token_ids。
  - 内部：task、requires_token_ids、skip_reading_prefix_cache、late_interaction_params、extra_kwargs、output_kind（固定为 FINAL_ONLY）。
- 校验与默认值
  - verify：合并模型默认参数、设置默认值、校验参数合法性。
  - _merge_default_parameters/_set_default_parameters/_verify_valid_parameters：按任务类型与模型能力进行参数融合与校验。
- 使用示例路径
  - clone 深拷贝：[vllm/pooling_params.py:87-89](file://vllm/pooling_params.py#L87-L89)
  - verify 校验：[vllm/pooling_params.py:91-109](file://vllm/pooling_params.py#L91-L109)
  - 默认参数与步长池化处理：[vllm/pooling_params.py:110-161](file://vllm/pooling_params.py#L110-L161)
- 异常与边界
  - 非法任务类型或不支持的参数组合会抛出 ValueError。
  - Matryoshka 维度必须在模型支持集合内。
- 最佳实践
  - 明确 task 类型，避免传入不支持的参数。
  - token_embed/token_classify 任务通常跳过前缀缓存读取，注意性能权衡。

**章节来源**
- [vllm/pooling_params.py:34-229](file://vllm/pooling_params.py#L34-L229)

### IntermediateTensors
- 属性与类型
  - tensors（dict[str, torch.Tensor]）、kv_connector_output（可选）。
- 方法
  - 支持字典式访问与切片；__eq__ 比较张量内容一致性；__repr__ 返回可读字符串。
- 使用示例路径
  - 定义与初始化：[vllm/sequence.py:29-40](file://vllm/sequence.py#L29-L40)
  - 访问与赋值：[vllm/sequence.py:41-49](file://vllm/sequence.py#L41-L49)
  - 长度与项遍历：[vllm/sequence.py:50-54](file://vllm/sequence.py#L50-L54)
- 最佳实践
  - 作为流水线阶段间传输中间隐藏态的标准容器，保持键名一致与张量形状稳定。

**章节来源**
- [vllm/sequence.py:16-65](file://vllm/sequence.py#L16-L65)

### LogitsProcessor 类型别名与 NoBadWordsLogitsProcessor
- 类型别名
  - LogitsProcessor：接受历史 token_ids 与 logits，可选地包含 prompt_token_ids，返回修改后的 logits。
- NoBadWordsLogitsProcessor
  - 功能：基于坏词列表，对可能构成坏词的候选 token 施加负无穷或中性偏置。
  - 核心流程：编码坏词为 token 序列；初始化 word_bias；在调用时根据历史 token 匹配前缀并叠加偏置。
- 使用示例路径
  - 构建坏词处理器列表：[vllm/logits_process.py:21-46](file://vllm/logits_process.py#L21-L46)
  - 处理器调用与偏置计算：[vllm/logits_process.py:56-87](file://vllm/logits_process.py#L56-L87)
  - 令牌 ID 边界检查：[vllm/logits_process.py:106-121](file://vllm/logits_process.py#L106-L121)
- 异常与边界
  - 令牌 ID 越界时抛出 ValueError。
- 最佳实践
  - 在分词器层面预处理 bad_words，确保与 add_prefix_space 等参数一致。
  - 与 SamplingParams 的 bad_words 字段配合使用，由引擎自动转换为 token 序列。

**章节来源**
- [vllm/logits_process.py:10-122](file://vllm/logits_process.py#L10-L122)

## 依赖分析
- 类间依赖
  - RequestOutput 组合 CompletionOutput；PoolingRequestOutput 为泛型容器，绑定 PoolingOutput 及其衍生输出类型。
  - SamplingParams 与 PoolingParams 分别驱动 CompletionOutput 与 PoolingOutput 的生成。
  - LogitsProcessor 与 NoBadWordsLogitsProcessor 作为 logits 后处理插件参与采样过程。
- 外部依赖
  - torch/numpy/msgspec/pydantic（类型注解与序列化）、TokenizerLike（分词器接口）、ModelConfig/PoolerConfig（模型配置）、SpeculativeConfig/StructuredOutputsConfig（推理配置）。
- 循环依赖
  - 代码组织上无明显循环导入；参数类与输出类通过接口耦合，无直接循环引用。

```mermaid
graph LR
SP["SamplingParams"] --> RO["RequestOutput"]
RO --> CO["CompletionOutput"]
PP["PoolingParams"] --> PRO["PoolingRequestOutput[O]"]
PRO --> PO["PoolingOutput"]
SP --> SOP["StructuredOutputsParams"]
SP --> RDP["RepetitionDetectionParams"]
PP --> LIP["LateInteractionParams"]
LP["LogitsProcessor"] --> NBW["NoBadWordsLogitsProcessor"]
```

**图示来源**
- [vllm/outputs.py:21-354](file://vllm/outputs.py#L21-L354)
- [vllm/sampling_params.py:155-907](file://vllm/sampling_params.py#L155-L907)
- [vllm/pooling_params.py:34-229](file://vllm/pooling_params.py#L34-L229)
- [vllm/logits_process.py:10-122](file://vllm/logits_process.py#L10-L122)

**章节来源**
- [vllm/outputs.py:1-354](file://vllm/outputs.py#L1-L354)
- [vllm/sampling_params.py:1-907](file://vllm/sampling_params.py#L1-L907)
- [vllm/pooling_params.py:1-229](file://vllm/pooling_params.py#L1-L229)
- [vllm/logits_process.py:1-122](file://vllm/logits_process.py#L1-L122)

## 性能考虑
- 输出聚合
  - RequestOutput.add 在 aggregate=true 时进行文本拼接与 token_ids 扩展，建议在非必要时使用 DELTA/FINAL_ONLY 减少内存与拷贝开销。
- 日志概率
  - logprobs/prompt_logprobs 开启会增加内存与计算成本；flat_logprobs 可降低 GC 压力。
- 结构化输出
  - 后端选择与自动降级（xgrammar/guidance/outlines/lm-format-enforcer）会影响首 token 延迟与稳定性，建议在生产环境固定后端。
- 池化任务
  - token_embed/token_classify 任务通常跳过前缀缓存读取，注意与 prompt_logprobs 的协同。
- 坏词处理
  - 坏词列表越大，初始化与运行时偏置计算成本越高，建议精简与预处理。

[本节为通用指导，无需列出具体文件来源]

## 故障排查指南
- 采样参数错误
  - 症状：抛出 VLLMValidationError 或 ValueError。
  - 排查：核对 n、top_p、top_k、min_p、max_tokens、min_tokens、logprobs/prompt_logprobs、stop/stop_token_ids 等范围与组合。
  - 参考：[vllm/sampling_params.py:419-505](file://vllm/sampling_params.py#L419-L505)
- 结构化输出后端冲突
  - 症状：请求级别后端与初始化后端不一致或不支持的 tokenizer。
  - 排查：移除请求级别的 _backend 字段，或更换后端；确认 tokenizer 兼容性。
  - 参考：[vllm/sampling_params.py:724-846](file://vllm/sampling_params.py#L724-L846)
- 池化参数非法
  - 症状：Task 不支持的参数或 Matryoshka 维度不在支持集合。
  - 排查：核对 task 与 dimensions/use_activation 组合；确认模型是否支持步长池化。
  - 参考：[vllm/pooling_params.py:162-209](file://vllm/pooling_params.py#L162-L209)
- 坏词令牌越界
  - 症状：令牌 ID 小于 0 或大于等于词表大小。
  - 排查：检查 bad_words 编码结果与分词器上限。
  - 参考：[vllm/logits_process.py:106-121](file://vllm/logits_process.py#L106-L121)
- 输出维度不匹配
  - 症状：EmbeddingOutput/ClassificationOutput/ScoringOutput 输入张量维度不符合要求。
  - 排查：确认池化输出 data 的期望维度。
  - 参考：[vllm/outputs.py:251-258](file://vllm/outputs.py#L251-L258)

**章节来源**
- [vllm/sampling_params.py:419-846](file://vllm/sampling_params.py#L419-L846)
- [vllm/pooling_params.py:162-209](file://vllm/pooling_params.py#L162-L209)
- [vllm/logits_process.py:106-121](file://vllm/logits_process.py#L106-L121)
- [vllm/outputs.py:251-258](file://vllm/outputs.py#L251-L258)

## 结论
本文系统梳理了 vLLM 的核心类 API，覆盖输出类、参数类、数据结构与 logits 处理器的关键接口与使用要点。通过明确字段语义、构造方式、校验规则与异常处理，开发者可以更高效地构建与调试生成与池化任务。建议在实际工程中：
- 明确输出粒度（CUMULATIVE/DELTA/FINAL_ONLY）与任务类型（completion/pooling），合理设置参数。
- 在结构化输出场景中固定后端或显式指定，避免自动降级带来的不确定性。
- 注意日志概率与坏词处理的成本，按需开启。
- 使用 from_optional 与 clone/verify 等工具方法简化配置与校验流程。

[本节为总结性内容，无需列出具体文件来源]

## 附录
- 示例路径索引
  - RequestOutput 构造与合并：[vllm/outputs.py:109-174](file://vllm/outputs.py#L109-L174)
  - CompletionOutput 字段与方法：[vllm/outputs.py:21-64](file://vllm/outputs.py#L21-L64)
  - PoolingOutput 与容器：[vllm/outputs.py:66-238](file://vllm/outputs.py#L66-L238)
  - Embedding/Classification/Scoring 转换：[vllm/outputs.py:251-339](file://vllm/outputs.py#L251-L339)
  - SamplingParams 构造与校验：[vllm/sampling_params.py:293-622](file://vllm/sampling_params.py#L293-L622)
  - PoolingParams 校验与默认值：[vllm/pooling_params.py:91-161](file://vllm/pooling_params.py#L91-L161)
  - 坏词处理器构建与调用：[vllm/logits_process.py:21-87](file://vllm/logits_process.py#L21-L87)
  - 中间张量容器：[vllm/sequence.py:29-65](file://vllm/sequence.py#L29-L65)

[本节为补充索引，无需列出具体文件来源]