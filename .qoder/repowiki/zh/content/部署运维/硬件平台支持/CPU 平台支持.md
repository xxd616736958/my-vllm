# CPU 平台支持

<cite>
**本文档引用的文件**
- [cpu_arch_macros.h](file://csrc/cpu/cpu_arch_macros.h)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)
- [cpu_types_x86.hpp](file://csrc/cpu/cpu_types_x86.hpp)
- [cpu_types_arm.hpp](file://csrc/cpu/cpu_types_arm.hpp)
- [cpu_types_riscv.hpp](file://csrc/cpu/cpu_types_riscv.hpp)
- [cpu_types_vsx.hpp](file://csrc/cpu/cpu_types_vsx.hpp)
- [cpu_types_vxe.hpp](file://csrc/cpu/cpu_types_vxe.hpp)
- [cpu_types_scalar.hpp](file://csrc/cpu/cpu_types_scalar.hpp)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖分析](#依赖分析)
7. [性能考虑](#性能考虑)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)

## 简介
本文件系统性梳理 vLLM 在不同 CPU 架构上的支持与实现，覆盖 x86_64、ARM、Apple Silicon、IBM PowerPC (s390x)、RISC-V 等平台。内容包括：
- 各架构的指令集优化（AVX、NEON、SVE、VSX、VXE、RVV 等）与性能特性
- 针对不同 CPU 架构的完整安装与编译配置指南
- CPU 特定内核实现、向量化计算与并行策略
- 多核配置、NUMA 感知与内存管理优化
- 性能调优方法与常见问题排查

## 项目结构
vLLM 的 CPU 支持主要集中在 csrc/cpu 目录下的类型定义与注意力调度/内核实现，并通过 CMake 脚本进行跨架构编译配置与依赖集成。

```mermaid
graph TB
subgraph "CPU 后端"
A["类型与向量抽象<br/>cpu_types_x86.hpp<br/>cpu_types_arm.hpp<br/>cpu_types_riscv.hpp<br/>cpu_types_vsx.hpp<br/>cpu_types_vxe.hpp<br/>cpu_types_scalar.hpp"]
B["注意力调度与分发<br/>cpu_attn.cpp<br/>generate_cpu_attn_dispatch.py"]
C["扩展与内核源码<br/>activation.cpp<br/>layernorm.cpp<br/>mla_decode.cpp<br/>pos_encoding.cpp<br/>torch_bindings.cpp"]
end
subgraph "构建配置"
D["CPU 扩展 CMake<br/>cpu_extension.cmake"]
end
A --> B
B --> C
D --> A
D --> B
D --> C
```

**图表来源**
- [cpu_types_x86.hpp](file://csrc/cpu/cpu_types_x86.hpp)
- [cpu_types_arm.hpp](file://csrc/cpu/cpu_types_arm.hpp)
- [cpu_types_riscv.hpp](file://csrc/cpu/cpu_types_riscv.hpp)
- [cpu_types_vsx.hpp](file://csrc/cpu/cpu_types_vsx.hpp)
- [cpu_types_vxe.hpp](file://csrc/cpu/cpu_types_vxe.hpp)
- [cpu_types_scalar.hpp](file://csrc/cpu/cpu_types_scalar.hpp)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

**章节来源**
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)

## 核心组件
- 向量类型与算子抽象：在各架构头文件中定义统一的向量类型（如 FP32Vec8/16），封装加载/存储、归约、算术与数学函数，屏蔽底层 SIMD 差异。
- 注意力调度与分发：根据 head_dim 与 ISA 类型生成编译期分发表，运行时按 head_dim/ISA 动态选择具体实现。
- 构建与编译：CMake 自动检测 CPU 特性并启用相应指令集；在部分架构上集成 oneDNN/ACL 以加速 GEMM。

**章节来源**
- [cpu_types_x86.hpp](file://csrc/cpu/cpu_types_x86.hpp)
- [cpu_types_arm.hpp](file://csrc/cpu/cpu_types_arm.hpp)
- [cpu_types_riscv.hpp](file://csrc/cpu/cpu_types_riscv.hpp)
- [cpu_types_vsx.hpp](file://csrc/cpu/cpu_types_vsx.hpp)
- [cpu_types_vxe.hpp](file://csrc/cpu/cpu_types_vxe.hpp)
- [cpu_types_scalar.hpp](file://csrc/cpu/cpu_types_scalar.hpp)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

## 架构总览
vLLM 通过“类型层 + 分发层 + 内核层”的分层设计实现跨架构兼容：
- 类型层：在各架构头文件中定义统一的向量类型与算子，保证上层逻辑一致。
- 分发层：基于 head_dim 与 ISA 编译期生成分发表，运行时选择最优实现。
- 内核层：注意力、激活、LayerNorm、位置编码等内核按架构实现。

```mermaid
graph TB
subgraph "类型层"
X86["x86_64 类型<br/>cpu_types_x86.hpp"]
ARM["ARM 类型<br/>cpu_types_arm.hpp"]
PPC["PowerPC VSX 类型<br/>cpu_types_vsx.hpp"]
S390X["IBM s390x VXE 类型<br/>cpu_types_vxe.hpp"]
RV["RISC-V RVV 类型<br/>cpu_types_riscv.hpp"]
SC["标量回退类型<br/>cpu_types_scalar.hpp"]
end
subgraph "分发层"
DIS["注意力分发宏<br/>generate_cpu_attn_dispatch.py<br/>cpu_attn.cpp"]
end
subgraph "内核层"
KER["注意力/激活/LN/PE 等内核<br/>cpu_attn.cpp 等"]
end
X86 --> DIS
ARM --> DIS
PPC --> DIS
S390X --> DIS
RV --> DIS
SC --> DIS
DIS --> KER
```

**图表来源**
- [cpu_types_x86.hpp](file://csrc/cpu/cpu_types_x86.hpp)
- [cpu_types_arm.hpp](file://csrc/cpu/cpu_types_arm.hpp)
- [cpu_types_vsx.hpp](file://csrc/cpu/cpu_types_vsx.hpp)
- [cpu_types_vxe.hpp](file://csrc/cpu/cpu_types_vxe.hpp)
- [cpu_types_riscv.hpp](file://csrc/cpu/cpu_types_riscv.hpp)
- [cpu_types_scalar.hpp](file://csrc/cpu/cpu_types_scalar.hpp)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)

## 详细组件分析

### x86_64 架构支持
- 指令集与优化
  - AVX2/AVX512F/AVX512BF16/AVX512VNNI/AMX-BF16：通过 CMake 条件编译启用，优先使用 AVX512F + BF16 + VNNI + AMX 的组合以获得最佳性能。
  - 向量类型：FP32Vec8/16、BF16Vec8/16/32、FP16Vec8/16、INT32Vec16/64 等，支持非临时存储、掩码存储、FMA 等。
  - 数学函数：exp、tanh、erf 等在 AVX512 下有专用路径，BF16 转换与存储在 AVX512BF16 可用时走专用路径。
- 注意力分发
  - 依据 head_dim 与 ISA（AMX/NEON/VEC/VEC16/VXE）生成编译期分发表，运行时按 head_dim/ISA 选择实现。
- GEMM 加速
  - 在 x86_64 上默认集成 oneDNN，提升 GEMM 性能。

```mermaid
classDiagram
class FP32Vec16 {
+reduce_sum() float
+reduce_max() float
+reduce_min() float
+operator+()
+operator-()
+operator*()
+operator/()
+save(ptr)
}
class BF16Vec32 {
+save(ptr)
}
class INT8Vec64 {
+nt_save(ptr)
}
FP32Vec16 <.. BF16Vec32 : "转换"
FP32Vec16 <.. INT8Vec64 : "转换"
```

**图表来源**
- [cpu_types_x86.hpp](file://csrc/cpu/cpu_types_x86.hpp)

**章节来源**
- [cpu_types_x86.hpp](file://csrc/cpu/cpu_types_x86.hpp)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

### ARM/Apple Silicon 架构支持
- 指令集与优化
  - NEON/ASIMD：在 ARMv8.2-a+ 基础上启用 dotprod、fp16；可选 bf16（通过环境变量或 CPU 检测）。
  - 向量类型：FP32Vec8/16、BF16Vec8/16/32、FP16Vec8/16，支持 ATen 向量化接口与自定义优化函数。
  - Apple Silicon：macOS 上检测 NEON 与 ARM FEAT_BF16，禁用 NUMA。
- 注意力分发
  - 依据 head_dim 与 ISA（NEON/VEC/VEC16）生成分发表，NEON 作为首选。

```mermaid
sequenceDiagram
participant Host as "主机"
participant CMake as "CMake 检测"
participant Types as "ARM 类型层"
participant Dispatch as "注意力分发"
Host->>CMake : 运行构建
CMake-->>Host : 设置 -march/armv8.2-a+bf16+dotprod+fp16
CMake->>Types : 包含 cpu_types_arm.hpp
Types-->>Dispatch : 定义向量类型与算子
Dispatch-->>Host : 生成分发表
```

**图表来源**
- [cpu_types_arm.hpp](file://csrc/cpu/cpu_types_arm.hpp)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

**章节来源**
- [cpu_types_arm.hpp](file://csrc/cpu/cpu_types_arm.hpp)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

### IBM PowerPC (s390x) 架构支持
- 指令集与优化
  - VSX/Vector：使用 vecintrin.h 提供的 VSX 指令，支持 BF16/FP16 存储与转换。
  - 向量类型：FP32Vec8/16、BF16Vec8/16/32、FP16Vec8/16，提供 exp/tanh/erf/GELU/sigmoid 等数学函数实现。
- 注意力分发
  - 依据 head_dim 与 ISA（VXE/VEC/VEC16）生成分发表。

```mermaid
flowchart TD
Start(["开始"]) --> Detect["检测 s390x 指令集<br/>vx/zvector/native"]
Detect --> Types["包含 cpu_types_vxe.hpp"]
Types --> Ops["定义向量类型与算子"]
Ops --> Math["实现数学函数<br/>exp/tanh/erf/GELU"]
Math --> Dispatch["生成注意力分发表"]
Dispatch --> End(["结束"])
```

**图表来源**
- [cpu_types_vxe.hpp](file://csrc/cpu/cpu_types_vxe.hpp)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

**章节来源**
- [cpu_types_vxe.hpp](file://csrc/cpu/cpu_types_vxe.hpp)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

### RISC-V 架构支持
- 指令集与优化
  - RVV 向量：使用 riscv_vector.h，支持 VLEN=128/256/512/1024 位的向量寄存器。
  - 向量类型：FP32Vec8/16、BF16Vec8/16/32（可选）、FP16Vec8/16，提供 exp/tanh/erf 等数学函数。
  - 可通过环境变量启用 BF16 支持（RISCV_BF16_SUPPORT）。
- 注意力分发
  - 依据 head_dim 与 ISA（VEC/VEC16）生成分发表。

```mermaid
classDiagram
class FP32Vec16 {
+reduce_sum() float
+reduce_max() float
+exp() FP32Vec16
+tanh() FP32Vec16
+er() FP32Vec16
+save(ptr)
}
class BF16Vec32 {
+save(ptr)
}
FP32Vec16 <.. BF16Vec32 : "条件可用"
```

**图表来源**
- [cpu_types_riscv.hpp](file://csrc/cpu/cpu_types_riscv.hpp)

**章节来源**
- [cpu_types_riscv.hpp](file://csrc/cpu/cpu_types_riscv.hpp)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

### PowerPC (VSX) 架构支持
- 指令集与优化
  - VSX：使用 altivec.h，提供 BF16/FP16 存储与转换，exp/tanh/erf 等函数实现。
  - 向量类型：FP32Vec8/16、BF16Vec8/16/32、FP16Vec8/16。
- 注意力分发
  - 依据 head_dim 与 ISA（VXE/VEC/VEC16）生成分发表。

**章节来源**
- [cpu_types_vsx.hpp](file://csrc/cpu/cpu_types_vsx.hpp)
- [cpu_attn.cpp](file://csrc/cpu/cpu_attn.cpp)
- [generate_cpu_attn_dispatch.py](file://csrc/cpu/generate_cpu_attn_dispatch.py)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

### 标量回退实现
- 当目标架构不满足 SIMD 条件时，使用标量版本（cpu_types_scalar.hpp）保证功能可用，但性能较低。
- 标量实现提供基本的向量类型与算子，用于通用场景或调试。

**章节来源**
- [cpu_types_scalar.hpp](file://csrc/cpu/cpu_types_scalar.hpp)

## 依赖分析
- 构建系统
  - CMake 自动检测 CPU 特性（/proc/cpuinfo 或 sysctl），设置编译标志与依赖（如 oneDNN、ACL、libnuma）。
  - x86_64：优先启用 AVX512F + BF16 + VNNI + AMX；ARM/Apple Silicon：启用 armv8.2-a+bf16+dotprod+fp16；s390x：启用 vx/zvector；RISC-V：启用 RVV（可选 BF16）。
- 运行时依赖
  - oneDNN（x86_64/ARM）：加速 GEMM；libnuma（除 Apple Silicon）：NUMA 感知；OpenMP（非 macOS）：并行线程。

```mermaid
graph TB
CMake["CMake 检测与配置<br/>cpu_extension.cmake"] --> Flags["编译标志与 ISA 启用"]
Flags --> OneDNN["oneDNNx86_64/ARM"]
Flags --> Numas["libnuma除 Apple Silicon"]
Flags --> OpenMP["OpenMP非 macOS"]
Flags --> Targets["_C/_C_AVX512/_C_AVX2x86_64"]
```

**图表来源**
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

**章节来源**
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

## 性能考虑
- 指令集选择
  - x86_64：优先 AVX512F + BF16 + VNNI + AMX；若仅支持 AVX2，则回退到 AVX2 路径。
  - ARM：启用 bf16/dotprod/fp16；Apple Silicon：检测 NEON 与 ARM FEAT_BF16。
  - s390x/RISC-V：启用 VSX/VXE 或 RVV，必要时降级为标量。
- 向量化与内存
  - 使用非临时存储（NT）与掩码存储减少缓存污染；合理对齐与分块访问提高带宽利用率。
- 并行与 NUMA
  - 启用 OpenMP 并结合 libnuma（非 Apple Silicon）进行 NUMA 感知绑定，避免跨 NUMA 访问。
- GEMM 加速
  - x86_64/ARM 默认集成 oneDNN；ARM 可选 ACL 作为后端以进一步提升性能。

**章节来源**
- [cpu_types_x86.hpp](file://csrc/cpu/cpu_types_x86.hpp)
- [cpu_types_arm.hpp](file://csrc/cpu/cpu_types_arm.hpp)
- [cpu_types_vxe.hpp](file://csrc/cpu/cpu_types_vxe.hpp)
- [cpu_types_riscv.hpp](file://csrc/cpu/cpu_types_riscv.hpp)
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)

## 故障排除指南
- 编译失败（GCC 版本过低）
  - x86_64 需要 g++ >= 12.3；否则会触发致命错误。
- 未检测到所需 ISA
  - 确认 /proc/cpuinfo 或 sysctl 输出包含目标 ISA；必要时通过环境变量强制启用（如 VLLM_CPU_ARM_BF16）。
- Apple Silicon BF16 不可用
  - macOS 上检测 ARM FEAT_BF16；若不可用，将降级为标量路径。
- s390x/RISC-V BF16 不可用
  - s390x：BF16 通过自定义位操作实现；RISC-V：可通过 RISCV_BF16_SUPPORT 宏启用。
- 性能异常
  - 检查是否启用正确的 ISA；确认 OpenMP 线程数与 NUMA 绑定；确保 oneDNN/ACL 正常链接。

**章节来源**
- [cpu_extension.cmake](file://cmake/cpu_extension.cmake)
- [cpu_types_arm.hpp](file://csrc/cpu/cpu_types_arm.hpp)
- [cpu_types_riscv.hpp](file://csrc/cpu/cpu_types_riscv.hpp)
- [cpu_types_vxe.hpp](file://csrc/cpu/cpu_types_vxe.hpp)

## 结论
vLLM 通过“类型抽象 + 编译期分发 + 架构特定内核”的设计，在 x86_64、ARM、Apple Silicon、IBM PowerPC（s390x）、RISC-V 等平台上实现了高性能且可维护的 CPU 推理支持。借助 CMake 的自动检测与 oneDNN/ACL 的集成，用户可在不同硬件上获得接近原生的性能表现。建议在生产环境中：
- 明确目标平台 ISA 并启用对应编译标志
- 合理配置 OpenMP 与 NUMA 绑定
- 在 x86_64/ARM 上优先使用 oneDNN/ACL
- 遇到性能瓶颈时，结合注意力分发与向量类型选择进行针对性优化