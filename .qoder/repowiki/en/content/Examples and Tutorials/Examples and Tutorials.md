# Examples and Tutorials

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [tutorial/README.md](file://tutorial/README.md)
- [tutorial/01_architecture_overview.md](file://tutorial/01_architecture_overview.md)
- [tutorial/02_repo_layout_and_workflow.md](file://tutorial/02_repo_layout_and_workflow.md)
- [bench/kernel_inventory.yaml](file://bench/kernel_inventory.yaml)
- [bench/canonical_compile_flags.yaml](file://bench/canonical_compile_flags.yaml)
- [examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp](file://examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp)
- [examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp)
- [examples/jit_cpp/silu_dynamic/silu_dynamic.cpp](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp)
- [examples/jit_cpp/matmul_swizzle/README.md](file://examples/jit_cpp/matmul_swizzle/README.md)
- [examples/jit_cpp/silu_dynamic/README.md](file://examples/jit_cpp/silu_dynamic/README.md)
- [tests/test_simple_matmul.py](file://tests/test_simple_matmul.py)
- [tests/test_batch_matrix_square.py](file://tests/test_batch_matrix_square.py)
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
This document is a practical guide to learning and implementing PTO kernels on Ascend NPUs using the pto-kernels repository. It provides a structured tutorial series covering:
- Architecture overview of the PTO-DSL → PTOAS → PTO-ISA → Bisheng pipeline
- Repository layout and the kernel lifecycle from Python to benchmark reports
- First kernel development with hands-on examples
- Advanced topics such as swizzling, quantization fusion, and dynamic operator kernels
- Benchmark specifications, kernel inventory, test cases, and validation procedures
- Progressive learning paths, best practices, and troubleshooting techniques

## Project Structure
The repository organizes PTO kernel development around a benchmark-driven workflow:
- csrc/kernel/: C++ kernel sources
- python/pto_kernels/: Python bindings and operational modules
- examples/jit_cpp/: JIT compilation examples for quick experimentation
- bench/: benchmark specs, adapters, inventory, and generated reports
- tests/: unit tests validating correctness
- tutorial/: step-by-step tutorials for beginners

```mermaid
graph TB
subgraph "Repository"
A["csrc/kernel/*.cpp"]
B["python/pto_kernels/*"]
C["examples/jit_cpp/*"]
D["bench/*"]
E["tests/*"]
F["tutorial/*"]
end
subgraph "Build Pipeline"
DSL["PTO-DSL"]
AS["PTOAS"]
ISA["PTO-ISA"]
BIN["Bisheng (.so)"]
end
B --> DSL
DSL --> AS
AS --> ISA
ISA --> BIN
A --> BIN
C --> BIN
D --> B
E --> B
F --> B
```

**Diagram sources**
- [README.md:89-100](file://README.md#L89-L100)
- [tutorial/01_architecture_overview.md:9-31](file://tutorial/01_architecture_overview.md#L9-L31)

**Section sources**
- [README.md:89-100](file://README.md#L89-L100)
- [tutorial/02_repo_layout_and_workflow.md:9-19](file://tutorial/02_repo_layout_and_workflow.md#L9-L19)

## Core Components
- Kernel sources: C++ implementations under csrc/kernel/ and examples/jit_cpp/.
- Python bindings and operators: python/pto_kernels/ops/* expose compiled kernels and runtime adapters.
- Benchmarking framework: bench/specs/* define shapes and tolerances; bench/adapters/* provide baseline and PTO adapters; bench/generated/* and bench/reports/* track parity and performance.
- Tests: tests/* validate numerical correctness and synchronization behavior.

Practical example highlights:
- Fast Hadamard transform with double buffering and batched in-place computation
- Matmul swizzling with L1/L0 tiling and runtime swizzle parameters
- Dynamic SiLU activation with vectorized operations and ping-pong buffers

**Section sources**
- [examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp:1-288](file://examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp#L1-L288)
- [examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp:1-320](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L1-L320)
- [examples/jit_cpp/silu_dynamic/silu_dynamic.cpp:1-130](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L1-L130)

## Architecture Overview
The tutorial series introduces the PTO pipeline and how this repository integrates it with benchmarking and migration workflows.

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant Py as "kernel.py (PTO-DSL)"
participant PTOAS as "PTOAS"
participant CPP as "kernel.cpp"
participant BSH as "Bisheng"
participant SO as ".so"
participant Bench as "Benchmark Adapters"
Dev->>Py : Write tile ops and sections
Py->>PTOAS : Emit .pto
PTOAS->>CPP : Lower to backend C++
CPP->>BSH : Compile to .so
SO->>Bench : Register runtime wrapper
Bench-->>Dev : report.json + parity metrics
```

**Diagram sources**
- [tutorial/01_architecture_overview.md:9-31](file://tutorial/01_architecture_overview.md#L9-L31)
- [tutorial/02_repo_layout_and_workflow.md:36-72](file://tutorial/02_repo_layout_and_workflow.md#L36-L72)

**Section sources**
- [tutorial/01_architecture_overview.md:3-83](file://tutorial/01_architecture_overview.md#L3-L83)
- [tutorial/02_repo_layout_and_workflow.md:36-72](file://tutorial/02_repo_layout_and_workflow.md#L36-L72)

## Detailed Component Analysis

### Tutorial Series: Step-by-Step Learning Path
- 01 Architecture Overview: Understand PTO-DSL, PTOAS, PTO-ISA, and Bisheng roles; learn the shortest path from kernel.py to .so and why baseline and PTO paths are both tracked.
- 02 Repository Layout and Workflow: Explore directories, the minimum file set for a kernel, and the lifecycle from writing PTODSL to generating reports.
- 03 Your First Kernel: Start with a minimal kernel and validate it against baseline.
- 04 Matmul and Grouped Matmul: Study tiled matmul patterns and grouped matmul specifics.
- 05 Attention Kernels: Learn attention-related kernels and their performance characteristics.
- 06 MoE and Routing: Explore routing and token permutation kernels.
- 07 Reading .pto and Debugging: Decode PTO IR and debug artifacts.
- 08 Performance Guide: Interpret benchmark reports and optimize based on metrics.
- 09 How to Add a New Kernel: End-to-end process for adding a new kernel to the inventory.

**Section sources**
- [tutorial/README.md:17-27](file://tutorial/README.md#L17-L27)
- [tutorial/01_architecture_overview.md:1-119](file://tutorial/01_architecture_overview.md#L1-L119)
- [tutorial/02_repo_layout_and_workflow.md:1-107](file://tutorial/02_repo_layout_and_workflow.md#L1-L107)

### Practical Example: Fast Hadamard Transform
This example demonstrates:
- Batched in-place computation with vector tiles
- Double-buffered micro-operations using ping-pong UB regions
- Dispatch logic for power-of-two sizes and iterative butterfly stages

```mermaid
flowchart TD
Start(["Entry: fast_hadamard_fp16"]) --> Init["Initialize masks and vector lanes"]
Init --> Tiles["Compute samples per core and tiles per load"]
Tiles --> LoopTiles{"More tiles?"}
LoopTiles --> |Yes| Load["Issue TLOAD to ping/pong buffer"]
Load --> Compute["Dispatch by size and run butterfly stages"]
Compute --> Store["TSTORE result to global"]
Store --> LoopTiles
LoopTiles --> |No| Drain["Drain pending events and finalize"]
Drain --> End(["Exit"])
```

**Diagram sources**
- [examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp:142-288](file://examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp#L142-L288)

**Section sources**
- [examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp:1-288](file://examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp#L1-L288)

### Practical Example: Matmul Swizzle (A × B^T)
This example showcases:
- L1/L0 double-buffered matmul with swizzling for cache locality
- Runtime swizzle direction and count parameters
- Templated tile computation supporting variable N tiles

```mermaid
sequenceDiagram
participant Host as "Host Launcher"
participant Kernel as "matmul_kernel_ABt"
participant L1 as "L1 Buffers"
participant L0 as "L0 Buffers"
participant GM as "Global Memory"
Host->>Kernel : call_kernel(M,N,K,swizzle_dir,count)
Kernel->>Kernel : Initialize event flags
loop For each tile
Kernel->>Kernel : SwizzleBlockIdx to map (m,n)
Kernel->>L1 : TLOAD A tile (ND→NZ)
Kernel->>L1 : TLOAD B halves (row-major DN)
loop K-dimension phases
Kernel->>L0 : Extract A/B sub-tiles
Kernel->>L0 : TMATMUL / TMATMUL_ACC
end
Kernel->>GM : TSTORE C tile (NZ→ND, F32→F16)
end
Kernel-->>Host : Done
```

**Diagram sources**
- [examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp:238-320](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L238-L320)

**Section sources**
- [examples/jit_cpp/matmul_swizzle/README.md:1-70](file://examples/jit_cpp/matmul_swizzle/README.md#L1-L70)
- [examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp:1-320](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L1-L320)

### Practical Example: Dynamic SiLU Activation
This example illustrates:
- Vectorized elementwise computation with masked vector lanes
- Ping-pong buffers for continuous processing
- Dynamic dispatch by number of elements

```mermaid
flowchart TD
S(["Entry: runTSilu"]) --> Setup["Setup masks and per-core partition"]
Setup --> Loop{"More elements?"}
Loop --> |Yes| Load["TLOAD x tile"]
Load --> Neg["TMULS x * (-1)"]
Neg --> Exp["TEXP(exp(x))"]
Exp --> One["TADDS exp+1"]
One --> Div["TDIV x/(1+exp)"]
Div --> Store["TSTORE y tile"]
Store --> Loop
Loop --> |No| Sync["Wait for pending events"]
Sync --> E(["Exit"])
```

**Diagram sources**
- [examples/jit_cpp/silu_dynamic/silu_dynamic.cpp:14-130](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L14-L130)

**Section sources**
- [examples/jit_cpp/silu_dynamic/README.md:1-7](file://examples/jit_cpp/silu_dynamic/README.md#L1-L7)
- [examples/jit_cpp/silu_dynamic/silu_dynamic.cpp:1-130](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L1-L130)

### Benchmark Specifications and Kernel Inventory
- Kernel inventory defines families, waves, phases, and statuses for kernels in scope.
- Canonical compile flags standardize benchmarking parameters such as warmup, repeat, statistics, and compiler flags.

```mermaid
graph LR
INV["kernel_inventory.yaml"] --> OPS["Ops Families"]
CF["canonical_compile_flags.yaml"] --> BM["Benchmark Params"]
OPS --> BM
```

**Diagram sources**
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)

**Section sources**
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)

### Test Case Implementations and Validation Procedures
- Numerical correctness tests validate kernel outputs against PyTorch baselines with configurable dtypes and sizes.
- Synchronization tests ensure deterministic execution across cores.

```mermaid
sequenceDiagram
participant Test as "pytest"
participant Torch as "PyTorch (CPU/NPU)"
participant Kernel as "pto_* binding"
participant Ref as "Reference (torch.matmul)"
Test->>Torch : Prepare tensors (dtype, sizes)
Test->>Kernel : Invoke compiled operator
Kernel-->>Test : NPU result
Test->>Ref : Compute reference
Test-->>Test : Assert allclose (atol, rtol)
```

**Diagram sources**
- [tests/test_simple_matmul.py:14-27](file://tests/test_simple_matmul.py#L14-L27)
- [tests/test_batch_matrix_square.py:19-31](file://tests/test_batch_matrix_square.py#L19-L31)

**Section sources**
- [tests/test_simple_matmul.py:1-27](file://tests/test_simple_matmul.py#L1-L27)
- [tests/test_batch_matrix_square.py:1-31](file://tests/test_batch_matrix_square.py#L1-L31)

## Dependency Analysis
The kernel development workflow couples Python bindings, C++ sources, and benchmarking infrastructure.

```mermaid
graph TB
Py["python/pto_kernels/ops/*/kernel.py"] --> Meta["python/pto_kernels/ops/*/meta.py"]
Py --> Spec["bench/specs/*/*.yaml"]
Py --> PTOAS["PTOAS"]
PTOAS --> CPP["csrc/kernel/*.cpp"]
CPP --> BSH["Bisheng (.so)"]
Py --> Bench["bench/adapters/*"]
Bench --> Gen["bench/generated/*"]
Gen --> Reports["bench/reports/*"]
Tests["tests/*"] --> Py
```

**Diagram sources**
- [tutorial/02_repo_layout_and_workflow.md:21-31](file://tutorial/02_repo_layout_and_workflow.md#L21-L31)
- [tutorial/02_repo_layout_and_workflow.md:60-72](file://tutorial/02_repo_layout_and_workflow.md#L60-L72)

**Section sources**
- [tutorial/02_repo_layout_and_workflow.md:21-31](file://tutorial/02_repo_layout_and_workflow.md#L21-L31)
- [tutorial/02_repo_layout_and_workflow.md:60-72](file://tutorial/02_repo_layout_and_workflow.md#L60-L72)

## Performance Considerations
- Use canonical compile flags to standardize benchmarking conditions.
- Prefer swizzling to improve cache locality for large matrices.
- Employ double-buffering and vector masking to hide latency and maximize throughput.
- Validate performance against baseline adapters to ensure parity and speedup.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and remedies:
- Compilation failures in PTOAS: Check unsupported control flow in sections and missing sync insertion.
- Runtime stalls: Verify event flag usage and pipe barriers around loads/stores.
- Incorrect outputs: Confirm dtype handling, alignment, and tail-case processing.
- Benchmark mismatches: Adjust tolerances and ensure identical shapes across adapters.

**Section sources**
- [tutorial/01_architecture_overview.md:62-67](file://tutorial/01_architecture_overview.md#L62-L67)
- [examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp:182-274](file://examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp#L182-L274)
- [examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp:127-219](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L127-L219)
- [examples/jit_cpp/silu_dynamic/silu_dynamic.cpp:44-114](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L44-L114)

## Conclusion
This guide provides a structured path from understanding the PTO pipeline to implementing and optimizing kernels. By following the tutorials, experimenting with examples, and validating with tests and benchmarks, you can progressively master kernel development for Ascend NPUs.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Hands-On Exercises
- Build and run the fast hadamard example: compile the kernel and benchmark across batch and size configurations.
- Tune matmul swizzle parameters: sweep direction/count and record throughput improvements.
- Implement a new dynamic operator: adapt the SiLU pattern for another activation.

**Section sources**
- [examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp:283-288](file://examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp#L283-L288)
- [examples/jit_cpp/matmul_swizzle/README.md:21-50](file://examples/jit_cpp/matmul_swizzle/README.md#L21-L50)
- [examples/jit_cpp/silu_dynamic/README.md:1-7](file://examples/jit_cpp/silu_dynamic/README.md#L1-L7)

### Best Practices and Patterns
- Use ping-pong buffers for continuous processing and overlap computation with memory operations.
- Employ vector masking and aligned tiles to maximize SIMD utilization.
- Keep swizzle logic generic and configurable to adapt to varying shapes.
- Maintain strict parity checks and include baseline comparisons in reports.

**Section sources**
- [examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp:12-23](file://examples/jit_cpp/fast_hadamard/standard/fast_hadamard.cpp#L12-L23)
- [examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp:56-70](file://examples/jit_cpp/matmul_swizzle/matmul_custom_pto.cpp#L56-L70)
- [examples/jit_cpp/silu_dynamic/silu_dynamic.cpp:4-12](file://examples/jit_cpp/silu_dynamic/silu_dynamic.cpp#L4-L12)