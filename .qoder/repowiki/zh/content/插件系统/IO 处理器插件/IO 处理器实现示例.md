# IO 处理器实现示例

<cite>
**本文引用的文件**
- [docs/design/io_processor_plugins.md](file://docs/design/io_processor_plugins.md)
- [vllm/plugins/io_processors/interface.py](file://vllm/plugins/io_processors/interface.py)
- [vllm/plugins/io_processors/__init__.py](file://vllm/plugins/io_processors/__init__.py)
- [vllm/entrypoints/pooling/base/io_processor.py](file://vllm/entrypoints/pooling/base/io_processor.py)
- [vllm/entrypoints/pooling/classify/io_processor.py](file://vllm/entrypoints/pooling/classify/io_processor.py)
- [vllm/entrypoints/pooling/embed/io_processor.py](file://vllm/entrypoints/pooling/embed/io_processor.py)
- [vllm/entrypoints/pooling/io_processor_factories.py](file://vllm/entrypoints/pooling/io_processor_factories.py)
- [examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py](file://examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py)
- [tests/plugins_tests/test_io_processor_plugins.py](file://tests/plugins_tests/test_io_processor_plugins.py)
- [tests/entrypoints/pooling/embed/test_io_processor.py](file://tests/entrypoints/pooling/embed/test_io_processor.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考虑](#性能考虑)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本文件面向 vLLM 的 IO 处理器（IO Processor）实现，提供多种类型处理器的完整实现示例与最佳实践，涵盖：
- 文本输入处理插件：数据解析、预处理与后处理
- 多模态输入处理插件：图像、混合文本图像等
- 嵌入式处理插件：特殊标记识别与处理
- 自定义参数合并插件：采样参数与池化参数的合并策略
- 异步处理插件：异步预处理与后处理流程及性能优化
- 插件测试与验证方法
- 插件与渲染器的集成方式
- 完整项目结构与配置示例
- 常见使用场景与最佳实践

## 项目结构
围绕 IO 处理器的关键目录与文件如下：
- 设计文档：介绍 IO 处理器插件的概念、接口与加载机制
- 插件接口与加载器：定义抽象接口、默认行为与插件发现与实例化
- 池化 IO 处理器基类与具体实现：在线/离线预处理、后处理与多模态渲染
- 示例与测试：演示如何在离线模式下使用自定义 IO 处理器插件生成多模态输出

```mermaid
graph TB
subgraph "设计与接口"
D1["docs/design/io_processor_plugins.md"]
I1["vllm/plugins/io_processors/interface.py"]
I2["vllm/plugins/io_processors/__init__.py"]
end
subgraph "池化 IO 处理器"
B1["vllm/entrypoints/pooling/base/io_processor.py"]
F1["vllm/entrypoints/pooling/io_processor_factories.py"]
E1["vllm/entrypoints/pooling/embed/io_processor.py"]
C1["vllm/entrypoints/pooling/classify/io_processor.py"]
end
subgraph "示例与测试"
X1["examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py"]
T1["tests/plugins_tests/test_io_processor_plugins.py"]
T2["tests/entrypoints/pooling/embed/test_io_processor.py"]
end
D1 --> I1
I1 --> I2
I2 --> B1
B1 --> E1
B1 --> C1
F1 --> B1
X1 --> I2
T1 --> I2
T2 --> E1
```

**图表来源**
- [docs/design/io_processor_plugins.md:1-95](file://docs/design/io_processor_plugins.md#L1-L95)
- [vllm/plugins/io_processors/interface.py:1-125](file://vllm/plugins/io_processors/interface.py#L1-L125)
- [vllm/plugins/io_processors/__init__.py:1-72](file://vllm/plugins/io_processors/__init__.py#L1-L72)
- [vllm/entrypoints/pooling/base/io_processor.py:1-251](file://vllm/entrypoints/pooling/base/io_processor.py#L1-L251)
- [vllm/entrypoints/pooling/io_processor_factories.py:1-36](file://vllm/entrypoints/pooling/io_processor_factories.py#L1-L36)
- [vllm/entrypoints/pooling/embed/io_processor.py:1-484](file://vllm/entrypoints/pooling/embed/io_processor.py#L1-L484)
- [vllm/entrypoints/pooling/classify/io_processor.py:1-9](file://vllm/entrypoints/pooling/classify/io_processor.py#L1-L9)
- [examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py:1-61](file://examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py#L1-L61)
- [tests/plugins_tests/test_io_processor_plugins.py](file://tests/plugins_tests/test_io_processor_plugins.py)
- [tests/entrypoints/pooling/embed/test_io_processor.py](file://tests/entrypoints/pooling/embed/test_io_processor.py)

**章节来源**
- [docs/design/io_processor_plugins.md:1-95](file://docs/design/io_processor_plugins.md#L1-L95)
- [vllm/plugins/io_processors/interface.py:1-125](file://vllm/plugins/io_processors/interface.py#L1-L125)
- [vllm/plugins/io_processors/__init__.py:1-72](file://vllm/plugins/io_processors/__init__.py#L1-L72)
- [vllm/entrypoints/pooling/base/io_processor.py:1-251](file://vllm/entrypoints/pooling/base/io_processor.py#L1-L251)
- [vllm/entrypoints/pooling/io_processor_factories.py:1-36](file://vllm/entrypoints/pooling/io_processor_factories.py#L1-L36)
- [vllm/entrypoints/pooling/embed/io_processor.py:1-484](file://vllm/entrypoints/pooling/embed/io_processor.py#L1-L484)
- [vllm/entrypoints/pooling/classify/io_processor.py:1-9](file://vllm/entrypoints/pooling/classify/io_processor.py#L1-L9)
- [examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py:1-61](file://examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py#L1-L61)
- [tests/plugins_tests/test_io_processor_plugins.py](file://tests/plugins_tests/test_io_processor_plugins.py)
- [tests/entrypoints/pooling/embed/test_io_processor.py](file://tests/entrypoints/pooling/embed/test_io_processor.py)

## 核心组件
- IO 处理器接口与默认行为
  - 抽象接口定义了数据解析、参数合并、预处理、后处理以及异步版本的约定
  - 提供默认实现：参数合并返回默认值；异步默认回退到同步实现
- 插件加载器
  - 支持通过引擎初始化参数或模型配置指定插件名
  - 从插件组中发现并解析处理器类，进行实例化
- 池化 IO 处理器基类与具体实现
  - 在线/离线预处理：支持聊天与补全两种请求类型，结合渲染器生成 ProcessorInputs
  - 多模态渲染：根据模板与令牌化参数渲染消息与提示
  - 具体实现（嵌入）：扩展任务指令前缀、分块长文本嵌入、Cohere 请求适配等

**章节来源**
- [vllm/plugins/io_processors/interface.py:19-125](file://vllm/plugins/io_processors/interface.py#L19-L125)
- [vllm/plugins/io_processors/__init__.py:15-72](file://vllm/plugins/io_processors/__init__.py#L15-L72)
- [vllm/entrypoints/pooling/base/io_processor.py:29-251](file://vllm/entrypoints/pooling/base/io_processor.py#L29-L251)
- [vllm/entrypoints/pooling/embed/io_processor.py:37-484](file://vllm/entrypoints/pooling/embed/io_processor.py#L37-L484)

## 架构总览
IO 处理器在 vLLM 中的职责是：
- 将用户输入转换为模型可理解的 PromptType 或序列
- 在模型编码阶段前后执行自定义逻辑
- 与渲染器协作完成多模态内容的解析与渲染
- 通过插件系统动态加载与替换处理器

```mermaid
sequenceDiagram
participant U as "用户"
participant L as "LLM/AsyncLLM"
participant P as "IO处理器(插件)"
participant R as "渲染器(BaseRenderer)"
participant M as "模型编码器"
U->>L : "encode/推理请求"
L->>P : "parse_data/merge_*_params"
P->>R : "渲染聊天/补全提示"
R-->>P : "ProcessorInputs 序列"
P->>M : "预处理后的提示"
M-->>P : "PoolingRequestOutput 列表"
P->>R : "后处理(可选)"
R-->>P : "最终输出"
P-->>L : "IOProcessorOutput"
L-->>U : "响应"
```

**图表来源**
- [docs/design/io_processor_plugins.md:7-95](file://docs/design/io_processor_plugins.md#L7-L95)
- [vllm/plugins/io_processors/interface.py:27-125](file://vllm/plugins/io_processors/interface.py#L27-L125)
- [vllm/plugins/io_processors/__init__.py:15-72](file://vllm/plugins/io_processors/__init__.py#L15-L72)
- [vllm/entrypoints/pooling/base/io_processor.py:55-251](file://vllm/entrypoints/pooling/base/io_processor.py#L55-L251)

## 详细组件分析

### 组件 A：IO 处理器接口与加载器
- 接口职责
  - 数据解析：将任意对象转换为插件内部输入类型
  - 参数合并：采样参数与池化参数的合并策略
  - 预处理：将插件输入转换为 PromptType 或序列
  - 后处理：将模型输出转换为插件输出
  - 异步支持：默认异步实现会按请求 ID 排序后再聚合
- 加载器职责
  - 优先级：引擎初始化参数 > 模型配置字段
  - 插件组发现：解析处理器类限定名并实例化

```mermaid
classDiagram
class IOProcessor {
+parse_data(data) IOProcessorInput
+merge_sampling_params(params) SamplingParams
+merge_pooling_params(params) PoolingParams
+pre_process(prompt, request_id, **kwargs) PromptType|Sequence
+pre_process_async(prompt, request_id, **kwargs) PromptType|Sequence
+post_process(model_output, request_id, **kwargs) IOProcessorOutput
+post_process_async(model_output, request_id, **kwargs) IOProcessorOutput
}
class IOProcessorLoader {
+get_io_processor(vllm_config, renderer, plugin_from_init) IOProcessor|None
}
IOProcessorLoader --> IOProcessor : "实例化"
```

**图表来源**
- [vllm/plugins/io_processors/interface.py:19-125](file://vllm/plugins/io_processors/interface.py#L19-L125)
- [vllm/plugins/io_processors/__init__.py:15-72](file://vllm/plugins/io_processors/__init__.py#L15-L72)

**章节来源**
- [vllm/plugins/io_processors/interface.py:19-125](file://vllm/plugins/io_processors/interface.py#L19-L125)
- [vllm/plugins/io_processors/__init__.py:15-72](file://vllm/plugins/io_processors/__init__.py#L15-L72)

### 组件 B：池化 IO 处理器基类与工厂
- 基类能力
  - 在线预处理：区分聊天与补全请求，调用渲染器生成 ProcessorInputs
  - 离线预处理：直接将 PromptType 转换为 ProcessorInputs
  - 辅助方法：校验聊天模板、批量渲染聊天消息、构建令牌化参数
- 工厂函数
  - 根据支持的任务列表初始化对应 IO 处理器（分类、嵌入）

```mermaid
flowchart TD
Start(["进入在线预处理"]) --> CheckType{"请求类型？"}
CheckType --> |聊天| ChatPath["渲染聊天消息<br/>生成 ProcessorInputs"]
CheckType --> |补全| CmplPath["解析补全输入<br/>生成 ProcessorInputs"]
ChatPath --> EndOnline(["返回 EnginePrompts"])
CmplPath --> EndOnline
```

**图表来源**
- [vllm/entrypoints/pooling/base/io_processor.py:55-203](file://vllm/entrypoints/pooling/base/io_processor.py#L55-L203)

**章节来源**
- [vllm/entrypoints/pooling/base/io_processor.py:29-251](file://vllm/entrypoints/pooling/base/io_processor.py#L29-L251)
- [vllm/entrypoints/pooling/io_processor_factories.py:12-36](file://vllm/entrypoints/pooling/io_processor_factories.py#L12-L36)

### 组件 C：嵌入式 IO 处理器（EmbedIOProcessor）
- 特性
  - 任务指令前缀：从模型配置或 Sentence Transformers 配置加载
  - 分块长文本嵌入：按模型最大长度切分，进行在线加权平均聚合
  - Cohere 请求适配：支持 images/texts/inputs 三种输入，自动选择渲染路径
- 关键流程
  - 预处理：根据输入类型选择聊天批量渲染或补全路径
  - 后处理：强制最大 token 数检查（当 truncate=NONE 时）
  - 分块聚合：按 prompt 与 chunk 维度计算加权平均嵌入

```mermaid
flowchart TD
S(["开始"]) --> Detect["检测输入类型"]
Detect --> |纯文本| TextPath["应用任务前缀<br/>走补全路径"]
Detect --> |纯图片| ImgPath["构造单图消息<br/>批量渲染聊天"]
Detect --> |混合| MixPath["构建混合消息<br/>批量渲染聊天"]
TextPath --> PreEnd["生成 EnginePrompts"]
ImgPath --> PreEnd
MixPath --> PreEnd
PreEnd --> Chunk{"启用分块？"}
Chunk --> |是| Split["按 max_model_len 切分 token"]
Chunk --> |否| Direct["直接提交"]
Split --> Submit["提交多个子请求"]
Direct --> Submit
Submit --> Aggregate["按 prompt 聚合加权平均"]
Aggregate --> Post["强制 max_tokens 校验"]
Post --> E(["结束"])
```

**图表来源**
- [vllm/entrypoints/pooling/embed/io_processor.py:57-484](file://vllm/entrypoints/pooling/embed/io_processor.py#L57-L484)

**章节来源**
- [vllm/entrypoints/pooling/embed/io_processor.py:37-484](file://vllm/entrypoints/pooling/embed/io_processor.py#L37-L484)

### 组件 D：分类 IO 处理器（ClassifyIOProcessor）
- 继承自池化 IO 处理器基类，名称标识为 classification
- 可用于分类任务的预/后处理扩展点

**章节来源**
- [vllm/entrypoints/pooling/classify/io_processor.py:7-9](file://vllm/entrypoints/pooling/classify/io_processor.py#L7-L9)

### 组件 E：多模态输入处理插件示例（Prithvi 地理空间 MAE）
- 示例目标：以 GeoTIFF 图像为输入，经由自定义 IO 处理器插件生成多模态输出
- 使用方式：离线模式下通过 LLM.encode 调用，指定 io_processor_plugin
- 输出：Base64 编码的 GeoTIFF 文件并落盘

```mermaid
sequenceDiagram
participant U as "用户脚本"
participant L as "LLM"
participant PL as "Terratorch Segmentation 插件"
participant R as "渲染器"
participant M as "模型"
U->>L : "LLM(..., io_processor_plugin='terratorch_segmentation')"
U->>L : "encode({data : image_url}, pooling_task='plugin')"
L->>PL : "parse_data/merge_*_params"
PL->>R : "渲染多模态提示"
R-->>PL : "ProcessorInputs"
PL->>M : "提交编码请求"
M-->>PL : "PoolingRequestOutput"
PL-->>L : "IOProcessorOutput"
L-->>U : "输出字节数据"
```

**图表来源**
- [examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py:19-61](file://examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py#L19-L61)
- [vllm/plugins/io_processors/__init__.py:15-72](file://vllm/plugins/io_processors/__init__.py#L15-L72)

**章节来源**
- [examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py:19-61](file://examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py#L19-L61)

### 组件 F：异步处理插件与性能优化
- 异步接口
  - 预处理与后处理均提供异步版本，默认实现会按请求 ID 排序再聚合
- 性能优化建议
  - 分块长文本嵌入：降低显存峰值，提升吞吐
  - 控制并发：离线模式下限制最大并发数避免 OOM
  - 选择 eager 执行：在特定场景下减少编译开销

**章节来源**
- [vllm/plugins/io_processors/interface.py:111-125](file://vllm/plugins/io_processors/interface.py#L111-L125)
- [vllm/entrypoints/pooling/embed/io_processor.py:85-244](file://vllm/entrypoints/pooling/embed/io_processor.py#L85-L244)
- [examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py:32-44](file://examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py#L32-L44)

### 组件 G：插件测试与验证
- 插件系统测试
  - 验证插件加载、可用插件列表与错误提示
- 嵌入式 IO 处理器测试
  - 验证 Cohere 输入类型、分块聚合与最大 token 校验

**章节来源**
- [tests/plugins_tests/test_io_processor_plugins.py](file://tests/plugins_tests/test_io_processor_plugins.py)
- [tests/entrypoints/pooling/embed/test_io_processor.py](file://tests/entrypoints/pooling/embed/test_io_processor.py)

## 依赖关系分析
- 插件接口与加载器
  - 依赖 vllm.config.VllmConfig、渲染器接口 BaseRenderer
  - 通过插件组动态发现处理器类
- 池化 IO 处理器
  - 依赖渲染器渲染聊天与补全提示
  - 依赖模型配置中的多模态与池化配置
- 具体实现
  - EmbedIOProcessor 依赖任务指令前缀与分块工具
  - ClassifyIOProcessor 继承通用基类

```mermaid
graph LR
IF["IOProcessor 接口"] --> LO["插件加载器"]
LO --> BA["PoolingIOProcessor 基类"]
BA --> EM["EmbedIOProcessor"]
BA --> CL["ClassifyIOProcessor"]
EM --> RE["渲染器"]
CL --> RE
LO --> RE
```

**图表来源**
- [vllm/plugins/io_processors/interface.py:19-125](file://vllm/plugins/io_processors/interface.py#L19-L125)
- [vllm/plugins/io_processors/__init__.py:15-72](file://vllm/plugins/io_processors/__init__.py#L15-L72)
- [vllm/entrypoints/pooling/base/io_processor.py:29-251](file://vllm/entrypoints/pooling/base/io_processor.py#L29-L251)
- [vllm/entrypoints/pooling/embed/io_processor.py:37-484](file://vllm/entrypoints/pooling/embed/io_processor.py#L37-L484)
- [vllm/entrypoints/pooling/classify/io_processor.py:7-9](file://vllm/entrypoints/pooling/classify/io_processor.py#L7-L9)

**章节来源**
- [vllm/plugins/io_processors/interface.py:19-125](file://vllm/plugins/io_processors/interface.py#L19-L125)
- [vllm/plugins/io_processors/__init__.py:15-72](file://vllm/plugins/io_processors/__init__.py#L15-L72)
- [vllm/entrypoints/pooling/base/io_processor.py:29-251](file://vllm/entrypoints/pooling/base/io_processor.py#L29-L251)
- [vllm/entrypoints/pooling/embed/io_processor.py:37-484](file://vllm/entrypoints/pooling/embed/io_processor.py#L37-L484)
- [vllm/entrypoints/pooling/classify/io_processor.py:7-9](file://vllm/entrypoints/pooling/classify/io_processor.py#L7-L9)

## 性能考虑
- 分块长文本嵌入
  - 依据模型最大上下文长度切分 token，降低显存占用
  - 在线加权平均聚合，避免一次性加载全部分块
- 并发控制
  - 通过限制最大并发数避免 OOM
- 执行模式
  - 在某些场景下启用 eager 执行以减少编译开销
- 渲染与令牌化
  - 合理设置令牌化参数与模板，减少不必要的重渲染

**章节来源**
- [vllm/entrypoints/pooling/embed/io_processor.py:85-244](file://vllm/entrypoints/pooling/embed/io_processor.py#L85-L244)
- [examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py:32-44](file://examples/pooling/plugin/prithvi_geospatial_mae_io_processor.py#L32-L44)

## 故障排查指南
- 插件未加载
  - 确认插件组中存在目标处理器类
  - 检查引擎初始化参数与模型配置字段是否正确
- 不支持的输入类型
  - 对于嵌入式处理器，确保 input_type 在任务指令前缀中声明
- Cohere 请求异常
  - 检查 truncate 与 max_tokens 的组合是否导致超出限制
- 分块聚合失败
  - 确保每个分块都有 prompt_token_ids
  - 核对请求 ID 格式与聚合逻辑

**章节来源**
- [vllm/plugins/io_processors/__init__.py:35-72](file://vllm/plugins/io_processors/__init__.py#L35-L72)
- [vllm/entrypoints/pooling/embed/io_processor.py:444-484](file://vllm/entrypoints/pooling/embed/io_processor.py#L444-L484)
- [vllm/entrypoints/pooling/embed/io_processor.py:119-244](file://vllm/entrypoints/pooling/embed/io_processor.py#L119-L244)

## 结论
vLLM 的 IO 处理器插件体系提供了强大的扩展能力，既可覆盖文本输入，也可处理多模态输入，并支持异步与分块优化。通过统一的接口与加载机制，开发者可以快速实现自定义处理器并集成到现有流水线中。

## 附录
- 常见使用场景
  - 文本嵌入：应用任务前缀、分块长文本、Cohere 兼容
  - 图像嵌入：批量渲染聊天消息，支持多图输入
  - 多模态生成：离线模式下通过插件生成 GeoTIFF 等输出
- 最佳实践
  - 明确输入类型与参数合并策略
  - 合理设置分块大小与并发上限
  - 在异步场景中确保输出按请求 ID 正确排序与聚合