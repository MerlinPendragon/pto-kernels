# Advanced Topics and Optimization

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [block_rotate_fp16.cpp](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16.cpp)
- [block_rotate_fp16_double_buffer.cpp](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16_double_buffer.cpp)
- [matmul_custom_pto.cpp](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp)
- [matmul_original_pto.cpp](file://examples/jit_cpp/matmul_swizzle/matmul_original_pto.cpp)
- [silu_dynamic.cpp](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp)
- [kernel_simple_matmul.cpp](file://csrc/kernel/kernel_simple_matmul.cpp)
- [kernel_utils.h](file://csrc/kernel/kernel_utils.h)
- [quantize.cpp](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/quantize.cpp)
- [fast_hadamard_quant.cpp](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/fast_hadamard_quant.cpp)
- [kernel.py](file://python/pto_kernels/ops/mc2/matmul_all_reduce/kernel.py)
- [kernel.py](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py)
- [kernel.py](file://python/pto_kernels/ops/mc2/grouped_mat_mul_all_reduce/kernel.py)
- [kernel.py](file://python/pto_kernels/ops/ffn/common.py)
</cite>

## Table of Contents
1. [Introduction](#introduction)
2. [Project Structure](#project-structure)
3. [Core Components](#core-components)
4. [Architecture Overview](#architecture-overview)
5. [Detailed Component Analysis](#detailed-component-analysis)
6. [Dependency Analysis](#dependency-analysis)
7. [Performance Considerations](#performance-considerations)
8. [Troubleshooting Guide](#troubleshooting-guide)
9. [Conclusion](#conclusion)
10. [Appendices](#appendices)

## Introduction
This document presents advanced kernel development and performance optimization techniques for Ascend NPUs using the PTO-ISA instruction set architecture. It synthesizes practical examples from the repository’s JIT compilation suite and C++ kernel implementations to explain:
- Advanced C++ kernel patterns and Just-In-Time compilation workflows
- Memory optimization strategies and hardware-specific memory layouts
- Hardware-aware optimizations including double buffering, swizzling, and fused kernels
- Performance debugging, profiling methodologies, and bottleneck identification
- Advanced memory management, cache optimization, and data layout considerations
- Template metaprogramming for kernel generation and advanced PTO-DSL features
- Complex optimization scenarios, multi-kernel coordination, and system-level tuning

## Project Structure
The repository organizes performance-critical kernels and JIT examples under:
- examples/jit_cpp: JIT compilation demonstrations for block rotation, swizzled GEMM, Hadamard transforms, and fused quantization
- csrc/kernel: Reference C++ kernels implementing tile-based computations and memory orchestration
- python/pto_kernels: Python bindings and PTO-DSL metadata for kernel generation and runtime orchestration
- Benchmarks and reports: Real-world kernel artifacts and performance data for analysis and parity checks

```mermaid
graph TB
subgraph "JIT Examples"
BR["block_rotate_fp16.cpp"]
BRDB["block_rotate_fp16_double_buffer.cpp"]
SWZ["matmul_custom_pto.cpp"]
ORG["matmul_original_pto.cpp"]
SILU["silu_dynamic.cpp"]
Q8["fuse_int8_quant/quantize.cpp"]
FH["fuse_int8_quant/fast_hadamard_quant.cpp"]
end
subgraph "C++ Kernels"
KSM["kernel_simple_matmul.cpp"]
KUTIL["kernel_utils.h"]
end
subgraph "Python Bindings"
AR["ops/mc2/matmul_all_reduce/kernel.py"]
RS["ops/mc2/matmul_reduce_scatter/kernel.py"]
GR["ops/mc2/grouped_mat_mul_all_reduce/kernel.py"]
FFN["ops/ffn/common.py"]
end
BR --> KUTIL
BRDB --> KUTIL
SWZ --> KUTIL
ORG --> KUTIL
SILU --> KUTIL
Q8 --> KUTIL
FH --> KUTIL
AR --> KUTIL
RS --> KUTIL
GR --> KUTIL
FFN --> KUTIL
```

**Diagram sources**
- [block_rotate_fp16.cpp:1-149](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16.cpp#L1-L149)
- [block_rotate_fp16_double_buffer.cpp:1-252](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16_double_buffer.cpp#L1-L252)
- [matmul_custom_pto.cpp:1-320](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L1-L320)
- [matmul_original_pto.cpp:1-326](file://examples/jit_cpp/matmul_swizzle/matmul_original_pto.cpp#L1-L326)
- [silu_dynamic.cpp:1-130](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L1-L130)
- [kernel_simple_matmul.cpp:1-166](file://csrc/kernel/kernel_simple_matmul.cpp#L1-L166)
- [kernel_utils.h:1-47](file://csrc/kernel/kernel_utils.h#L1-L47)
- [quantize.cpp:1-25](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/quantize.cpp#L1-L25)
- [fast_hadamard_quant.cpp:172-209](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/fast_hadamard_quant.cpp#L172-L209)
- [kernel.py:127-148](file://python/pto_kernels/ops/mc2/matmul_all_reduce/kernel.py#L127-L148)
- [kernel.py:68-89](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py#L68-L89)
- [kernel.py:130-151](file://python/pto_kernels/ops/mc2/grouped_mat_mul_all_reduce/kernel.py#L130-L151)
- [kernel.py:55-89](file://python/pto_kernels/ops/ffn/common.py#L55-L89)

**Section sources**
- [README.md:1-122](file://README.md#L1-L122)

## Core Components
This section highlights the core components that enable advanced kernel development and optimization on Ascend NPUs.

- Block Rotation FP16 (Single Buffer): Demonstrates tiling, multi-stage transfers (GM→L1→L0), and basic pipeline handshaking for a rotating transform kernel.
- Block Rotation FP16 (Double Buffer): Introduces L1 and L0 double buffering, ping-pong scheduling, and overlapped loads/stores to hide latency.
- Swizzled GEMM (Custom PTO): Implements L2 swizzling for cache locality, multi-phase K-dimension tiling, and L1/L0 double buffering with prefetching.
- Original GEMM (Reference PTO): Provides a baseline double-buffered GEMM with explicit flag synchronization and ping-pong L0 buffers.
- Dynamic SiLU: Vectorized unary activation with dynamic element counts, ping-pong vector tiles, and masked vector operations.
- Fused Quantization + Fast Hadamard: Integrates quantization and transform in a single kernel with careful UB allocation and event-driven orchestration.
- Utility Helpers: Shared flag helpers and ceiling division utilities for robust kernel implementations.

**Section sources**
- [block_rotate_fp16.cpp:39-131](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16.cpp#L39-L131)
- [block_rotate_fp16_double_buffer.cpp:45-215](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16_double_buffer.cpp#L45-L215)
- [matmul_custom_pto.cpp:73-219](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L73-L219)
- [matmul_original_pto.cpp:214-284](file://examples/jit_cpp/matmul_swizzle/matmul_original_pto.cpp#L214-L284)
- [silu_dynamic.cpp:14-119](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L14-L119)
- [quantize.cpp:1-25](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/quantize.cpp#L1-L25)
- [fast_hadamard_quant.cpp:172-209](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/fast_hadamard_quant.cpp#L172-L209)
- [kernel_utils.h:22-44](file://csrc/kernel/kernel_utils.h#L22-L44)

## Architecture Overview
The advanced kernel architecture integrates:
- PTO-ISA primitives for tile-based computation and memory movement
- Event-driven pipeline orchestration across MTE/M/FIX/V/MTE3 pipes
- Hierarchical memory model: GM (global), L1 (tile staging), L0 (compute registers), and UB (vector scratchpads)
- SPMD-style work partitioning across AI Cores with optional L2 swizzling for cache locality

```mermaid
graph TB
GM["Global Memory (GM)"]
L1["L1 Tiles (Staging)"]
L0A["L0A (Left Tile)"]
L0B["L0B (Right Tile)"]
L0C["L0C (Accumulator)"]
UB["UB (Vector Scratchpads)"]
M["M Pipe (MatMul)"]
MTE1["MTE1 Pipe"]
MTE2["MTE2 Pipe"]
FIX["FIX Pipe"]
V["V Pipe (Vector Ops)"]
MTE3["MTE3 Pipe"]
GM --> MTE2 --> L1
L1 --> MTE1 --> L0A
L1 --> MTE1 --> L0B
M --> L0A
M --> L0B
M --> L0C
L0C --> FIX --> GM
UB --> V
MTE1 <- --> M
MTE2 <- --> MTE1
M <- --> FIX
V <- --> MTE2
V <- --> MTE3
```

**Diagram sources**
- [matmul_custom_pto.cpp:81-126](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L81-L126)
- [kernel_simple_matmul.cpp:73-119](file://csrc/kernel/kernel_simple_matmul.cpp#L73-L119)
- [silu_dynamic.cpp:8-11](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L8-L11)

## Detailed Component Analysis

### Block Rotation FP16 (Single Buffer)
This kernel performs C = A × B with a fixed 128×128×128 tile size, multi-core distribution, and staged transfers:
- Loads B once into L0B via L1
- Iterates over 128-row blocks of A, moving each into L0A and computing C via TMATMUL
- Uses event flags to synchronize stages across MTE2/MTE1/M/FIX pipes

```mermaid
sequenceDiagram
participant Host as "Host"
participant K as "Kernel"
participant MTE2 as "MTE2 Pipe"
participant MTE1 as "MTE1 Pipe"
participant M as "M Pipe"
participant FIX as "FIX Pipe"
Host->>K : Launch with pointers and m
K->>MTE2 : TLOAD(B) to L1
MTE2-->>K : SetFlag(0)
K->>MTE1 : WaitFlag(0)
K->>MTE1 : TMOV(L1->L0B)
MTE1-->>K : SetFlag(0)
K->>M : WaitFlag(0)
loop For each 128-row block of A
K->>MTE2 : TLOAD(A) to L1
MTE2-->>K : SetFlag(0)
K->>MTE1 : WaitFlag(0)
K->>MTE1 : TMOV(L1->L0A)
MTE1-->>K : SetFlag(0)
K->>M : WaitFlag(0)
K->>M : TMATMUL(C, L0A, L0B)
M-->>K : SetFlag(0)
K->>FIX : WaitFlag(0)
K->>FIX : TSTORE(C)
FIX-->>K : SetFlag(0)
end
```

**Diagram sources**
- [block_rotate_fp16.cpp:88-130](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16.cpp#L88-L130)

**Section sources**
- [block_rotate_fp16.cpp:39-131](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16.cpp#L39-L131)

### Block Rotation FP16 (Double Buffer)
Extends the single-buffer approach with L1 and L0 double buffering:
- Two L1 buffers and ping-pong L0A/L0C slots
- Overlapping A loads with TMATMUL and TSTORE via event flags
- Swizzles core ownership to improve cache locality

```mermaid
flowchart TD
Start(["Start"]) --> Init["Init L1/L0 buffers<br/>Set initial flags"]
Init --> Loop{"More tiles?"}
Loop --> |Yes| Prefetch["Prefetch next A tile into L1"]
Prefetch --> ExtractA["Extract A sub-tile to L0A (curr)"]
ExtractA --> Compute["TMATMUL into L0C (curr)"]
Compute --> Store["Signal M->FIX, wait FIX->M"]
Store --> Next["Ping-pong indices update"]
Next --> Loop
Loop --> |No| Drain["Drain remaining events"] --> End(["End"])
```

**Diagram sources**
- [block_rotate_fp16_double_buffer.cpp:147-215](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16_double_buffer.cpp#L147-L215)

**Section sources**
- [block_rotate_fp16_double_buffer.cpp:45-215](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16_double_buffer.cpp#L45-L215)

### Swizzled GEMM (Custom PTO)
Implements a cache-friendly tiling strategy:
- L2 swizzle remaps core indices to reduce cache conflicts
- K-dimension split into double-K (L1 A) and quarter-K (L0) phases
- L1 double buffering for A and B, L0 ping-pong for A and B, and overlapped prefetching
- Uses explicit event flags to coordinate MTE2/MTE1/M/FIX pipes

```mermaid
sequenceDiagram
participant K as "Kernel"
participant MTE2 as "MTE2"
participant MTE1 as "MTE1"
participant M as "M"
participant FIX as "FIX"
K->>MTE2 : TLOAD(A panel) to L1[0]
MTE2-->>K : SetFlag(0)
K->>MTE1 : WaitFlag(0)
K->>MTE1 : TLOAD(B half-tile) to L1[0]
MTE1-->>K : SetFlag(0)
loop For each K-phase
K->>MTE1 : WaitFlag(MTE1,M)
K->>MTE1 : Extract A quarter-K to L0A[curr]
K->>MTE1 : Extract B quarter-K to L0B[curr]
K->>M : WaitFlag(MTE1,M)
alt First phase
K->>M : TMATMUL
else Accumulate
K->>M : TMATMUL_ACC
end
K->>M : SetFlag(M,MTE1)
end
K->>M : SetFlag(M,FIX)
K->>FIX : WaitFlag(M,FIX)
K->>FIX : TSTORE(C)
K->>FIX : SetFlag(FIX,M)
```

**Diagram sources**
- [matmul_custom_pto.cpp:138-219](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L138-L219)

**Section sources**
- [matmul_custom_pto.cpp:73-219](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L73-L219)

### Original GEMM (Reference PTO)
Baseline double-buffered GEMM with explicit initialization and drain of synchronization flags:
- Uses templates to parameterize tile shapes and buffer indices
- Manages ping-pong L0A/L0B and L1 staging buffers
- Ensures proper ordering of TLOAD/TSTORE and TMATMUL via flags

```mermaid
flowchart TD
A["Init GM offsets"] --> B["Init sync flags"]
B --> C["For each tile (i,j)"]
C --> D["For each K-iter (kIter)"]
D --> E["TLOAD A/B panels to L1"]
E --> F["Extract A/B to L0 (ping-pong)"]
F --> G{"Accumulate?"}
G --> |Yes| H["TMATMUL_ACC"]
G --> |No| I["TMATMUL"]
H --> J["Set M->MTE1"]
I --> J
J --> K["Set MTE1->M"]
K --> D
D --> L["Store C tile"]
L --> M["Set M->FIX, Wait FIX->M"]
M --> N["Next tile"]
N --> C
```

**Diagram sources**
- [matmul_original_pto.cpp:214-284](file://examples/jit_cpp/matmul_swizzle/matmul_original_pto.cpp#L214-L284)

**Section sources**
- [matmul_original_pto.cpp:214-284](file://examples/jit_cpp/matmul_swizzle/matmul_original_pto.cpp#L214-L284)

### Dynamic SiLU
Vectorized unary activation with dynamic element counts:
- Partitions elements across cores and tiles
- Uses ping-pong vector tiles and masked vector operations
- Coordinates V, MTE2, and MTE3 pipes with event flags

```mermaid
sequenceDiagram
participant K as "Kernel"
participant V as "V Pipe"
participant MTE2 as "MTE2"
participant MTE3 as "MTE3"
loop For each tile
K->>MTE2 : Wait(V,EVENT0/1)
K->>MTE2 : TLOAD(X)
MTE2-->>K : SetFlag(V,EVENT0/1)
K->>MTE2 : Wait(V,EVENT0/1)
K->>MTE3 : Wait(MTE3,EVENT0/1)
K->>MTE3 : TMULS/TEXP/TADDS/TDIV
MTE3-->>K : SetFlag(V,EVENT0/1)
K->>V : Wait(V,EVENT0/1)
K->>V : TSTORE(Y)
V-->>K : SetFlag(MTE3,EVENT0/1)
K->>V : SetFlag(V,EVENT0/1)
end
```

**Diagram sources**
- [silu_dynamic.cpp:76-104](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L76-L104)

**Section sources**
- [silu_dynamic.cpp:14-119](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L14-L119)

### Fused Quantization + Fast Hadamard
Integrates quantization and transform with careful UB allocation:
- Allocates ping-pong buffers for inputs and outputs
- Uses event-driven orchestration to overlap loads, compute, and stores
- Supports INT4/INT8 quantization pathways with balanced tile sizing

```mermaid
flowchart TD
Start(["Start"]) --> Init["Allocate X/Y ping-pong buffers in UB"]
Init --> Loop{"More samples?"}
Loop --> |Yes| Issue["Issue TLOAD for current event"]
Issue --> Compute["Compute quantization/Hadamard"]
Compute --> Store["TSTORE output"]
Store --> Switch["Switch ping/pong"]
Switch --> Loop
Loop --> |No| Drain["Wait for outstanding events"] --> End(["End"])
```

**Diagram sources**
- [quantize.cpp:56-71](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/quantize.cpp#L56-L71)
- [fast_hadamard_quant.cpp:194-209](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/fast_hadamard_quant.cpp#L194-L209)

**Section sources**
- [quantize.cpp:1-25](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/quantize.cpp#L1-L25)
- [fast_hadamard_quant.cpp:172-209](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/fast_hadamard_quant.cpp#L172-L209)

### Utility Helpers and Kernel Patterns
Shared utilities streamline synchronization and arithmetic:
- SetWaitFlag: Atomic set-and-wait pair for pipe synchronization
- CeilDiv: Integral ceiling division for partitioning

```mermaid
classDiagram
class KernelUtils {
+SetWaitFlag(id)
+CeilDiv(value, divisor)
}
class BlockRotateSingle {
+runBlockRotate(...)
}
class BlockRotateDouble {
+runBlockRotate(...)
}
class SwizzledGEMM {
+computeTile(...)
+SwizzleBlockIdx(...)
}
class SiLU {
+runTSilu(...)
}
class QuantFH {
+quantize(...)
+hadamard(...)
}
KernelUtils <.. BlockRotateSingle : "helpers"
KernelUtils <.. BlockRotateDouble : "helpers"
KernelUtils <.. SwizzledGEMM : "helpers"
KernelUtils <.. SiLU : "helpers"
KernelUtils <.. QuantFH : "helpers"
```

**Diagram sources**
- [kernel_utils.h:22-44](file://csrc/kernel/kernel_utils.h#L22-L44)
- [block_rotate_fp16.cpp:20-27](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16.cpp#L20-L27)
- [block_rotate_fp16_double_buffer.cpp:19-26](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16_double_buffer.cpp#L19-L26)
- [matmul_custom_pto.cpp:10-17](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L10-L17)
- [silu_dynamic.cpp:44-47](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L44-L47)
- [quantize.cpp:51-54](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/quantize.cpp#L51-L54)

**Section sources**
- [kernel_utils.h:22-44](file://csrc/kernel/kernel_utils.h#L22-L44)

## Dependency Analysis
The advanced kernels share common dependencies:
- PTO-ISA headers for tile types, memory assignment, and pipe operations
- Event flag helpers for cross-pipe synchronization
- SPMD partitioning logic for multi-core distribution
- Optional swizzling for cache locality

```mermaid
graph LR
PTO["pto/pto-inst.hpp"]
KUTIL["kernel_utils.h"]
BR["block_rotate_fp16.cpp"]
BRDB["block_rotate_fp16_double_buffer.cpp"]
SWZ["matmul_custom_pto.cpp"]
ORG["matmul_original_pto.cpp"]
SILU["silu_dynamic.cpp"]
Q8["fuse_int8_quant/quantize.cpp"]
FH["fuse_int8_quant/fast_hadamard_quant.cpp"]
PTO --> BR
PTO --> BRDB
PTO --> SWZ
PTO --> ORG
PTO --> SILU
PTO --> Q8
PTO --> FH
KUTIL --> BR
KUTIL --> BRDB
KUTIL --> SWZ
KUTIL --> ORG
KUTIL --> SILU
KUTIL --> Q8
KUTIL --> FH
```

**Diagram sources**
- [block_rotate_fp16.cpp:1-2](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16.cpp#L1-L2)
- [block_rotate_fp16_double_buffer.cpp:1-1](file://examples/jit_cpp/block_rotate_fp16/block_rotate_fp16_double_buffer.cpp#L1-L1)
- [matmul_custom_pto.cpp:1-1](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L1-L1)
- [matmul_original_pto.cpp:17-19](file://examples/jit_cpp/matmul_swizzle/matmul_original_pto.cpp#L17-L19)
- [silu_dynamic.cpp:1-1](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L1-L1)
- [quantize.cpp:1-1](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/quantize.cpp#L1-L1)
- [fast_hadamard_quant.cpp:1-1](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/fast_hadamard_quant.cpp#L1-L1)
- [kernel_utils.h:12-12](file://csrc/kernel/kernel_utils.h#L12-L12)

**Section sources**
- [kernel_utils.h:12-12](file://csrc/kernel/kernel_utils.h#L12-L12)

## Performance Considerations
- Pipeline Overlap and Latency Hiding
  - Use L1/L0 double buffering and ping-pong scheduling to overlap TLOAD/TSTORE with TMATMUL
  - Prefetch subsequent tiles while prior results are being stored
  - Coordinate MTE2/MTE1/M/FIX pipes with event flags to minimize stalls

- Memory Optimization and Data Layout
  - Prefer NZ/fractal layouts for tiles to maximize cache locality
  - Split K-dimension into multiple phases to fit L1 capacity and reduce pressure on L0
  - Use swizzling to reorder core assignments and reduce cache conflicts

- Vectorization and UB Utilization
  - For vector ops, allocate ping-pong vector tiles and use masked vector instructions
  - Ensure UB allocations fit within usable limits and avoid TLB penalties

- Template Metaprogramming and Kernel Generation
  - Parameterize tile sizes and buffer indices via templates for compile-time optimization
  - Use shared helpers (e.g., SetWaitFlag, CeilDiv) to reduce boilerplate and improve maintainability

- Multi-Kernel Coordination
  - Align memory boundaries and tile sizes across kernels to minimize inter-kernel synchronization overhead
  - Use consistent event IDs and pipe handshakes for predictable coordination

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and remedies:
- Stalls Due to Synchronization
  - Ensure SetFlag/WaitFlag pairs are correctly ordered and paired across pipes
  - Verify that MTE1/M/FIX handshake events are not reused prematurely

- Memory Allocation Exhaustion
  - Check UB layout bounds and ensure ping-pong buffers fit within usable memory
  - Reduce tile sizes or increase buffer depth if necessary

- Incorrect Work Partitioning
  - Validate core-to-tile mapping and swizzle parameters
  - Confirm that ceil division and modulo operations distribute tiles evenly

- Vectorization Misalignment
  - Ensure vector tiles align with vector instruction widths
  - Use masked operations for partial tails

**Section sources**
- [kernel_utils.h:22-44](file://csrc/kernel/kernel_utils.h#L22-L44)
- [quantize.cpp:22-23](file://examples/jit_cpp/fast_hadamard/fuse_int8_quant/quantize.cpp#L22-L23)
- [silu_dynamic.cpp:76-104](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L76-L104)

## Conclusion
This guide synthesized advanced kernel development patterns and optimization techniques demonstrated in the repository:
- Event-driven pipeline orchestration across PTO pipes
- L1/L0 double buffering and ping-pong scheduling
- L2 swizzling for cache locality and multi-core distribution
- Fused kernels integrating computation and memory transformations
- Template metaprogramming and shared utilities for robust, maintainable kernels

These patterns, when combined with careful memory management and profiling, enable high-performance kernels on Ascend NPUs.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Advanced PTO-DSL Features and Kernel Metadata
- PTO-DSL metadata defines tile buffers and schedules for kernels, enabling JIT wrappers and runtime orchestration
- Example metadata includes pointer types, tensor types, sub-tensor views, and tile buffer definitions for MAT/LEFT/RIGHT/ACC spaces

**Section sources**
- [kernel.py:127-148](file://python/pto_kernels/ops/mc2/matmul_all_reduce/kernel.py#L127-L148)
- [kernel.py:68-89](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py#L68-L89)
- [kernel.py:130-151](file://python/pto_kernels/ops/mc2/grouped_mat_mul_all_reduce/kernel.py#L130-L151)
- [kernel.py:55-89](file://python/pto_kernels/ops/ffn/common.py#L55-L89)