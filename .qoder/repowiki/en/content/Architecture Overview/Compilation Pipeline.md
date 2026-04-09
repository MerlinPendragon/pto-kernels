# Compilation Pipeline

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [trace_flow.py](file://scripts/trace_flow.py)
- [adapter_utils.py](file://python/pto_kernels/bench/adapter_utils.py)
- [grouped_matmul.ptodsl adapter](file://bench/adapters/ptodsl/gmm/grouped_matmul.py)
- [flash_attention_score.ptodsl adapter](file://bench/adapters/ptodsl/attention/flash_attention_score.py)
- [grouped_matmul kernel](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- [flash_attention_score kernel](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- [ops_transformer utils](file://python/pto_kernels/utils/ops_transformer.py)
- [flash_attention_score spec](file://bench/specs/attention/flash_attention_score.yaml)
- [grouped_matmul spec](file://bench/specs/gmm/grouped_matmul.yaml)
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

## Introduction
This document explains the PTO Kernels compilation pipeline that transforms Python kernel definitions into optimized NPU executables. The pipeline follows a four-stage process:
- Stage 1: PTODSL (Python kernel definition) produces a .pto assembly-like description via the JIT wrapper.
- Stage 2: PTOAS performs legality checks and lowers the PTODSL IR to PTO-ISA.
- Stage 3: Bisheng compiles PTO-ISA into optimized NPU machine code.
- Stage 4: The resulting .so library integrates with Python bindings for benchmarking and deployment.

We focus on two concrete examples: grouped_matmul and flash_attention_score. The document details each stage’s responsibilities, artifacts, error handling, and debugging strategies, and explains how stage coupling affects performance optimization.

## Project Structure
The repository organizes the pipeline around:
- Python kernel definitions under python/pto_kernels/ops/<family>/<kernel>/kernel.py
- PTODSL adapters under bench/adapters/ptodsl/<family>/<kernel>.py
- Benchmarking specs under bench/specs/<family>/<kernel>.yaml
- Scripts to trace and compile the flow under scripts/

```mermaid
graph TB
subgraph "Kernel Definitions"
KGM["python/pto_kernels/ops/gmm/grouped_matmul/kernel.py"]
KFA["python/pto_kernels/ops/attention/flash_attention_score/kernel.py"]
end
subgraph "Adapters"
AGM["bench/adapters/ptodsl/gmm/grouped_matmul.py"]
AFA["bench/adapters/ptodsl/attention/flash_attention_score.py"]
end
subgraph "Specs"
SGM["bench/specs/gmm/grouped_matmul.yaml"]
SFA["bench/specs/attention/flash_attention_score.yaml"]
end
subgraph "Scripts"
TF["scripts/trace_flow.py"]
end
KGM --> AGM
KFA --> AFA
AGM --> SGM
AFA --> SFA
TF --> KGM
TF --> KFA
```

**Diagram sources**
- [grouped_matmul kernel](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- [flash_attention_score kernel](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- [grouped_matmul.ptodsl adapter](file://bench/adapters/ptodsl/gmm/grouped_matmul.py)
- [flash_attention_score.ptodsl adapter](file://bench/adapters/ptodsl/attention/flash_attention_score.py)
- [grouped_matmul spec](file://bench/specs/gmm/grouped_matmul.yaml)
- [flash_attention_score spec](file://bench/specs/attention/flash_attention_score.yaml)
- [trace_flow.py](file://scripts/trace_flow.py)

**Section sources**
- [README.md:102-109](file://README.md#L102-L109)
- [grouped_matmul.spec:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [flash_attention_score.spec:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)

## Core Components
- PTODSL kernel modules: Define the compute logic using PTO-DSL constructs and expose build_jit_wrapper(output_dir) to generate artifacts.
- PTODSL adapters: Load kernel modules, invoke the JIT wrapper, and collect artifacts for benchmarking.
- Spec files: Bind adapters to kernel modules and define correctness thresholds.
- Trace script: Loads a kernel module and invokes build_jit_wrapper to reveal artifacts and optionally trigger compilation.

Key responsibilities:
- PTODSL kernel: Validates shapes/tiles, defines tile buffers and schedules, and emits a JIT wrapper with metadata and block configuration.
- PTODSL adapter: Imports the kernel module, calls build_jit_wrapper, executes optional _build, and records artifact paths.
- Trace script: Loads a kernel module and prints environment, wrapper type, and artifact paths; optionally builds.

**Section sources**
- [grouped_matmul kernel:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)
- [flash_attention_score kernel:35-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L35-L37)
- [grouped_matmul.ptodsl adapter:29-31](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L29-L31)
- [flash_attention_score.ptodsl adapter:28-30](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L28-L30)
- [adapter_utils.py:47-71](file://python/pto_kernels/bench/adapter_utils.py#L47-L71)
- [trace_flow.py:26-68](file://scripts/trace_flow.py#L26-L68)

## Architecture Overview
The pipeline transforms Python kernel definitions into .so artifacts through four stages. The figure below maps the actual code paths and artifacts produced at each stage.

```mermaid
sequenceDiagram
participant User as "User/Bench"
participant Adapter as "PTODSL Adapter"
participant Kernel as "PTODSL Kernel Module"
participant Wrapper as "JIT Wrapper"
participant PTOAS as "PTOAS Compiler"
participant ISA as "PTO-ISA"
participant Bisheng as "Bisheng Compiler"
participant SO as ".so Library"
User->>Adapter : "compile_kernel(...)" or "benchmark(...)"
Adapter->>Kernel : "import build_jit_wrapper"
Kernel-->>Adapter : "wrapper"
Adapter->>Wrapper : "build_jit_wrapper(output_dir)"
Wrapper-->>Adapter : "wrapper with _artifact_paths()"
Adapter->>Wrapper : "_build()" (optional)
Wrapper->>PTOAS : "emit .pto"
PTOAS-->>Wrapper : "legalization and PTO-ISA"
Wrapper->>Bisheng : "compile PTO-ISA"
Bisheng-->>Wrapper : "optimized NPU code"
Wrapper-->>SO : "produce .so"
SO-->>User : "callable via Python bindings"
```

**Diagram sources**
- [grouped_matmul.ptodsl adapter:29-31](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L29-L31)
- [flash_attention_score.ptodsl adapter:28-30](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L28-L30)
- [adapter_utils.py:47-71](file://python/pto_kernels/bench/adapter_utils.py#L47-L71)
- [trace_flow.py:52-67](file://scripts/trace_flow.py#L52-L67)
- [grouped_matmul kernel:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)
- [flash_attention_score kernel:35-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L35-L37)

## Detailed Component Analysis

### PTODSL Build Process (Stage 1)
- Role: Convert Python kernel definitions into a JIT wrapper that describes the kernel’s metadata, tile buffers, scheduling, and block launch configuration.
- Artifacts: The wrapper exposes _artifact_paths() and optionally _build() to emit intermediate artifacts (e.g., .pto) and compile to .so.
- Example: grouped_matmul kernel defines tile buffers, schedules tiles across blocks, and sets npu_arch and enable_insert_sync.

```mermaid
flowchart TD
Start(["Import PTODSL Kernel"]) --> Config["Load Tunable Config<br/>and Validate Constraints"]
Config --> Meta["Define Tensor/Tile Types<br/>and Buffer Layout"]
Meta --> Schedule["Build Tile Schedule<br/>and Launch Block Dim"]
Schedule --> JIT["Emit JIT Wrapper<br/>with Metadata and Block Config"]
JIT --> Artifacts["_artifact_paths(): list artifacts"]
JIT --> Build["_build(): optional compile step"]
Build --> End(["Ready for PTOAS"])
```

**Diagram sources**
- [grouped_matmul kernel:133-144](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L133-L144)
- [grouped_matmul kernel:147-181](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L147-L181)
- [grouped_matmul kernel:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)

**Section sources**
- [grouped_matmul kernel:133-144](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L133-L144)
- [grouped_matmul kernel:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)

### PTOAS Compilation and Lowering (Stage 2)
- Role: Perform legality checks on PTODSL IR, lower to PTO-ISA, and generate backend-specific code descriptions.
- Integration: The wrapper produced by PTODSL emits .pto during _build(); PTOAS consumes .pto to produce PTO-ISA.
- Impact: Correctness and performance depend on accurate tile declarations, buffer memory spaces, and schedule legality.

```mermaid
flowchart TD
PTO["PTODSL .pto"] --> Legal["Legal Checks<br/>(types, buffers, schedule legality)"]
Legal --> Lower["Lower to PTO-ISA"]
Lower --> ISA[".pto ISA IR"]
ISA --> Backend["Backend Codegen<br/>(NPU-specific)"]
Backend --> Next["Ready for Bisheng"]
```

**Diagram sources**
- [grouped_matmul kernel:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)

**Section sources**
- [grouped_matmul kernel:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)

### Bisheng Compilation (Stage 3)
- Role: Compile PTO-ISA into optimized NPU machine code and produce a shared library (.so).
- Environment: Requires ops-transformer toolchain compatibility and proper version info resolution.
- Integration: The wrapper’s _artifact_paths() includes the final .so; the Python bindings consume it for benchmarking.

```mermaid
sequenceDiagram
participant Wrapper as "PTO JIT Wrapper"
participant Bisheng as "Bisheng"
participant SO as ".so"
Wrapper->>Bisheng : "compile PTO-ISA"
Bisheng-->>Wrapper : "optimized NPU code"
Wrapper-->>SO : "emit .so"
```

**Diagram sources**
- [ops_transformer utils:24-34](file://python/pto_kernels/utils/ops_transformer.py#L24-L34)
- [ops_transformer utils:237-298](file://python/pto_kernels/utils/ops_transformer.py#L237-L298)

**Section sources**
- [ops_transformer utils:24-34](file://python/pto_kernels/utils/ops_transformer.py#L24-L34)
- [ops_transformer utils:237-298](file://python/pto_kernels/utils/ops_transformer.py#L237-L298)

### Python Binding and Benchmarking (Stage 4)
- Role: Expose compiled .so to Python, run benchmarks, and collect performance and correctness metrics.
- Adapters: PTODSL adapters import kernel modules, invoke build_jit_wrapper, and record artifact paths for downstream analysis.

```mermaid
sequenceDiagram
participant Bench as "Benchmark Runner"
participant Adapter as "PTODSL Adapter"
participant Wrapper as "JIT Wrapper"
participant SO as ".so"
Bench->>Adapter : "benchmark(...)"
Adapter->>Wrapper : "build_jit_wrapper(output_dir)"
Wrapper-->>Adapter : "_artifact_paths()"
Adapter-->>Bench : "report with artifact_paths"
Bench->>SO : "invoke compiled kernel"
```

**Diagram sources**
- [grouped_matmul.ptodsl adapter:45-144](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L45-L144)
- [flash_attention_score.ptodsl adapter:48-137](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L48-L137)
- [adapter_utils.py:47-71](file://python/pto_kernels/bench/adapter_utils.py#L47-L71)

**Section sources**
- [grouped_matmul.ptodsl adapter:45-144](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L45-L144)
- [flash_attention_score.ptodsl adapter:48-137](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L48-L137)
- [adapter_utils.py:47-71](file://python/pto_kernels/bench/adapter_utils.py#L47-L71)

### Example: grouped_matmul
- PTODSL kernel: Defines GroupedMatmulConfig, validates divisibility constraints, builds a tile schedule, allocates tile buffers, and emits a JIT wrapper with npu_arch and sync insertion enabled.
- Adapter: Iterates variants, temporarily sets tunable environment variables, builds the wrapper, runs warmups and timed runs, and aggregates correctness and timing metrics.
- Artifacts: The adapter collects _artifact_paths() from the wrapper for post-run analysis.

```mermaid
sequenceDiagram
participant Bench as "Benchmark Runner"
participant Adapter as "grouped_matmul.ptodsl adapter"
participant Kernel as "grouped_matmul kernel"
participant Wrapper as "JIT Wrapper"
Bench->>Adapter : "benchmark(repo_root, spec, artifacts_dir)"
Adapter->>Kernel : "import build_jit_wrapper"
Kernel-->>Adapter : "wrapper"
Adapter->>Wrapper : "build_jit_wrapper(output_dir)"
Wrapper-->>Adapter : "_artifact_paths()"
Adapter-->>Bench : "report with timings and correctness"
```

**Diagram sources**
- [grouped_matmul.ptodsl adapter:45-144](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L45-L144)
- [grouped_matmul kernel:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)

**Section sources**
- [grouped_matmul.ptodsl adapter:21-31](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L21-L31)
- [grouped_matmul.ptodsl adapter:45-144](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L45-L144)
- [grouped_matmul kernel:133-144](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L133-L144)
- [grouped_matmul kernel:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)

### Example: flash_attention_score
- PTODSL kernel: Delegates to a reusable DenseAttentionPipelineWrapper with tunable attention dimensions and block configurations.
- Adapter: Similar lifecycle as grouped_matmul, with environment variables controlling attention-specific tiling and block dimensions.
- Artifacts: Wrapper’s _artifact_paths() includes the final .so and related intermediates.

```mermaid
sequenceDiagram
participant Bench as "Benchmark Runner"
participant Adapter as "flash_attention_score.ptodsl adapter"
participant Kernel as "flash_attention_score kernel"
participant Wrapper as "DenseAttentionPipelineWrapper"
Bench->>Adapter : "benchmark(...)"
Adapter->>Kernel : "import build_jit_wrapper"
Kernel-->>Adapter : "wrapper"
Adapter->>Wrapper : "build_jit_wrapper(output_dir)"
Wrapper-->>Adapter : "_artifact_paths()"
Adapter-->>Bench : "report with timings and correctness"
```

**Diagram sources**
- [flash_attention_score.ptodsl adapter:48-137](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L48-L137)
- [flash_attention_score kernel:35-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L35-L37)

**Section sources**
- [flash_attention_score.ptodsl adapter:20-30](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L20-L30)
- [flash_attention_score.ptodsl adapter:48-137](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L48-L137)
- [flash_attention_score kernel:17-32](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L32)

## Dependency Analysis
- PTODSL kernel depends on ptodsl MLIR constructs and pto_kernels.utils.tuning for tunable parameters.
- PTODSL adapter depends on adapter_utils.compile_pto_kernel to import and build the wrapper.
- Wrapper’s _artifact_paths() and _build() integrate with PTOAS and Bisheng toolchains.
- Bisheng integration relies on ops-transformer toolchain presence and version info compatibility.

```mermaid
graph LR
PTODSL["PTODSL Kernel"] --> Wrapper["JIT Wrapper"]
Wrapper --> PTOAS["PTOAS"]
PTOAS --> ISA["PTO-ISA"]
ISA --> Bisheng["Bisheng"]
Bisheng --> SO[".so"]
Adapter["PTODSL Adapter"] --> Wrapper
Spec["Benchmark Spec"] --> Adapter
```

**Diagram sources**
- [grouped_matmul kernel:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)
- [flash_attention_score kernel:35-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L35-L37)
- [adapter_utils.py:47-71](file://python/pto_kernels/bench/adapter_utils.py#L47-L71)
- [ops_transformer utils:24-34](file://python/pto_kernels/utils/ops_transformer.py#L24-L34)

**Section sources**
- [adapter_utils.py:47-71](file://python/pto_kernels/bench/adapter_utils.py#L47-L71)
- [ops_transformer utils:24-34](file://python/pto_kernels/utils/ops_transformer.py#L24-L34)

## Performance Considerations
- Tile sizing and schedule: The grouped_matmul kernel computes block_dim and schedules tiles to balance occupancy and memory pressure. Poor choices degrade throughput.
- Sync insertion: enable_insert_sync in the JIT wrapper helps maintain correctness; excessive synchronization can reduce performance.
- Tiling parameters: Attention kernels expose separate QK/PV block dimensions and softmax block dim; tuning these impacts memory bandwidth and compute overlap.
- Environment-driven tuning: Variants are controlled via environment variables; incorrect values can lead to illegal schedules or suboptimal block layouts.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common failure points and debugging strategies:
- Missing build_jit_wrapper: If the kernel module lacks build_jit_wrapper(output_dir), compilation is blocked early. Verify the kernel module exports the builder.
- Illegal schedule or buffer configuration: Validation errors in PTODSL kernels (e.g., non-divisible dimensions) halt compilation. Review config.validate() and schedule construction.
- PTOAS legality failures: If PTOAS rejects the IR, inspect tile types, memory spaces, and slice views emitted by the kernel.
- Bisheng toolchain mismatch: Missing version info or incompatible packages prevent .so generation. Use ops_transformer utils to prepare a compatible package path and verify required version info files.
- Trace the flow: Use scripts/trace_flow.py to load a kernel module, inspect wrapper type, and list artifacts without building, then optionally trigger _build().

Error handling highlights:
- Adapter-level blocking: When build_jit_wrapper is missing or raises NotImplementedError, adapters return a blocked report with a reason.
- Compilation exceptions: Exceptions during _build() are caught and reported as blocked with details.
- Toolchain inspection: ops_transformer utils inspects toolkit home, build_out, and required version info files to diagnose missing or incompatible components.

**Section sources**
- [adapter_utils.py:53-70](file://python/pto_kernels/bench/adapter_utils.py#L53-L70)
- [grouped_matmul.ptodsl adapter:111-120](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L111-L120)
- [flash_attention_score.ptodsl adapter:103-112](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L103-L112)
- [ops_transformer utils:237-298](file://python/pto_kernels/utils/ops_transformer.py#L237-L298)
- [trace_flow.py:45-67](file://scripts/trace_flow.py#L45-L67)

## Conclusion
The PTO Kernels pipeline converts Python-defined kernels into optimized NPU executables by composing PTODSL, PTOAS, and Bisheng. The PTODSL kernel defines tile buffers and schedules, the adapter orchestrates compilation and artifact collection, and Bisheng produces the final .so consumed by Python bindings. Correctness and performance hinge on accurate tile declarations, legal schedules, and a properly configured toolchain. Use the provided adapters, specs, and tracing utilities to debug and optimize each stage.