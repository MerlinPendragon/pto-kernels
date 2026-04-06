# Architecture Overview

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [tutorial/01_architecture_overview.md](file://tutorial/01_architecture_overview.md)
- [python/pto_kernels/__init__.py](file://python/pto_kernels/__init__.py)
- [python/pto_kernels/config.py](file://python/pto_kernels/config.py)
- [python/pto_kernels/registry.py](file://python/pto_kernels/registry.py)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- [python/pto_kernels/ops/attention/common.py](file://python/pto_kernels/ops/attention/common.py)
- [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)
- [python/pto_kernels/utils/tuning.py](file://python/pto_kernels/utils/tuning.py)
- [python/pto_kernels/utils/distributed.py](file://python/pto_kernels/utils/distributed.py)
- [scripts/trace_flow.py](file://scripts/trace_flow.py)
- [bench/kernel_inventory.yaml](file://bench/kernel_inventory.yaml)
- [csrc/host/pybind11.cpp](file://csrc/host/pybind11.cpp)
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
This document describes the PTO Kernels system architecture and the multi-stage compilation pipeline from Python kernel definitions to NPU executables. The pipeline integrates:
- Python kernel definitions written in PTO-DSL
- PTOAS lowering and backend selection
- PTO-ISA tile-based instruction set
- Ascend CANN/Bisheng toolchain for NPU compilation
- Baseline PyTorch/NPU adapter paths for correctness and performance parity

It explains how Python kernels are traced through PTODSL, lowered via PTOAS, transformed into backend C++ code, compiled with Bisheng, and exposed to Python for benchmarking and integration. It also documents the relationship between baseline and PTO paths, and outlines architectural patterns used in the system.

## Project Structure
The repository organizes code into distinct areas:
- Python package for kernel definitions, utilities, and benchmarking
- Host C++ bindings for PTO-ISA kernels
- Benchmarks, adapters, and kernel inventory
- Scripts for environment setup, tracing, and toolchain bootstrapping
- Tutorials and documentation

```mermaid
graph TB
subgraph "Python Package"
PY_PKG["python/pto_kernels/*"]
OPS["ops/*"]
UTILS["utils/*"]
BENCH_PY["benchmarking.py"]
end
subgraph "Host Bindings"
CSRC_HOST["csrc/host/pybind11.cpp"]
end
subgraph "Bench"
BENCH_DATA["bench/*"]
KERNEL_INV["bench/kernel_inventory.yaml"]
end
subgraph "Scripts"
SCRIPTS["scripts/*"]
TRACE_FLOW["scripts/trace_flow.py"]
end
PY_PKG --> OPS
PY_PKG --> UTILS
PY_PKG --> BENCH_PY
CSRC_HOST --> PY_PKG
BENCH_DATA --> KERNEL_INV
SCRIPTS --> TRACE_FLOW
```

**Diagram sources**
- [python/pto_kernels/__init__.py:1-23](file://python/pto_kernels/__init__.py#L1-L23)
- [csrc/host/pybind11.cpp:1-44](file://csrc/host/pybind11.cpp#L1-L44)
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [scripts/trace_flow.py:1-73](file://scripts/trace_flow.py#L1-L73)

**Section sources**
- [README.md:89-100](file://README.md#L89-L100)
- [tutorial/01_architecture_overview.md:84-93](file://tutorial/01_architecture_overview.md#L84-L93)

## Core Components
- Python kernel definitions: PTO-DSL-based kernels under python/pto_kernels/ops/* define tile-level logic and orchestrate PTOAS compilation.
- PTOAS and toolchain integration: The PTO-DSL wrappers invoke PTOAS and Bisheng to produce artifacts and shared libraries.
- PTO-ISA host bindings: C++ bindings expose PTO-ISA kernels to Python for direct invocation and performance measurement.
- Benchmarking and parity: Utilities support timing, distributed launches, and parity checks against baseline adapters.
- Inventory and workspace management: YAML inventory tracks kernel families and statuses; config and registry helpers manage workspace layout and manifests.

**Section sources**
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)
- [python/pto_kernels/ops/attention/common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)
- [csrc/host/pybind11.cpp:24-43](file://csrc/host/pybind11.cpp#L24-L43)
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)
- [python/pto_kernels/registry.py:18-69](file://python/pto_kernels/registry.py#L18-L69)
- [python/pto_kernels/config.py:15-46](file://python/pto_kernels/config.py#L15-L46)

## Architecture Overview
The end-to-end pipeline transforms Python kernel definitions into NPU executables and exposes them to Python for evaluation.

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant KernelPy as "PTO-DSL Kernel (Python)"
participant Trace as "trace_flow.py"
participant PTOAS as "PTOAS Lowering"
participant Backend as "Backend C++ Generation"
participant Bisheng as "Bisheng Compiler"
participant SO as "kernel.so"
participant PyBind as "pybind11.cpp"
participant Bench as "benchmarking.py"
Dev->>KernelPy : Write PTO-DSL kernel definition
Dev->>Trace : Invoke trace_flow.py with kernel module
Trace->>KernelPy : Call build_jit_wrapper(output_dir)
KernelPy->>PTOAS : Emit .pto and lower to backend
PTOAS->>Backend : Generate kernel.cpp / backend lowering
Backend->>Bisheng : Compile to .so
Bisheng-->>SO : Produce shared library
SO->>PyBind : Expose PTO-ISA kernel functions
Dev->>Bench : Run do_bench(...) to evaluate performance
```

**Diagram sources**
- [scripts/trace_flow.py:26-68](file://scripts/trace_flow.py#L26-L68)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)
- [python/pto_kernels/ops/attention/common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)
- [csrc/host/pybind11.cpp:24-43](file://csrc/host/pybind11.cpp#L24-L43)
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

## Detailed Component Analysis

### Python Kernel Definitions and PTO-DSL Integration
- PTO-DSL kernels are defined as Python functions decorated with a JIT wrapper that captures metadata, scheduling, and backend targeting.
- Kernels allocate tile buffers, construct slice views over tensors, and compose tile operations (e.g., matmul, mov, store).
- Attention kernels demonstrate staged composition via a pipeline wrapper that orchestrates multiple stages (QK matmul, softmax, PV matmul).

```mermaid
flowchart TD
Start(["Kernel Definition"]) --> Meta["Define meta_data()<br/>and tile buffer types"]
Meta --> Schedule["Compute tile schedule<br/>and block distribution"]
Schedule --> LoopBlocks["Iterate tiles per core"]
LoopBlocks --> Load["Load tiles from slice views"]
Load --> Compute["Tile compute (matmul/mov/acc)"]
Compute --> Store["Store result tile to output view"]
Store --> End(["JIT Wrapper Ready"])
```

**Diagram sources**
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)
- [python/pto_kernels/ops/attention/common.py:146-218](file://python/pto_kernels/ops/attention/common.py#L146-L218)

**Section sources**
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:1-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L1-L277)
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:17-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L37)
- [python/pto_kernels/ops/attention/common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)

### PTOAS Lowering and Backend Selection
- The JIT wrapper triggers PTOAS lowering and backend code generation, emitting artifacts and managing compilation flags.
- The trace utility validates the presence of a build entrypoint and collects artifact paths and environment metadata.

```mermaid
sequenceDiagram
participant Trace as "trace_flow.py"
participant Kernel as "Kernel Module"
participant Wrapper as "JIT Wrapper"
participant PTOAS as "PTOAS"
participant Backend as "Backend Codegen"
Trace->>Kernel : Import kernel module
Trace->>Kernel : Get build_jit_wrapper(output_dir)
Kernel-->>Trace : Wrapper instance
Trace->>Wrapper : Optionally call _build()
Wrapper->>PTOAS : Lower and emit .pto/.cpp
PTOAS->>Backend : Backend lowering
Backend-->>Wrapper : Artifact paths
Trace-->>Trace : Report status and paths
```

**Diagram sources**
- [scripts/trace_flow.py:26-68](file://scripts/trace_flow.py#L26-L68)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-195](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L195)

**Section sources**
- [scripts/trace_flow.py:1-73](file://scripts/trace_flow.py#L1-L73)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)

### PTO-ISA Instruction Set and Tile-Based Programming Model
- PTO-ISA defines tile-level operations and memory spaces (e.g., MAT, LEFT, RIGHT, ACC, VEC) used by kernels.
- Kernels allocate typed tile buffers and compose operations such as matmul, matmul_acc, mov, row-wise reductions, and stores.
- Host bindings expose PTO-ISA kernels to Python for direct invocation and performance measurement.

```mermaid
classDiagram
class DenseAttentionPipelineWrapper {
+config
+output_dir
+library_path
+__call__()
+_build()
+_artifact_paths()
}
class DenseAttentionStages {
+build_qk_stage()
+build_row_softmax_stage()
+build_pv_stage()
}
DenseAttentionPipelineWrapper --> DenseAttentionStages : "composes"
```

**Diagram sources**
- [python/pto_kernels/ops/attention/common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)

**Section sources**
- [python/pto_kernels/ops/attention/common.py:60-143](file://python/pto_kernels/ops/attention/common.py#L60-L143)
- [csrc/host/pybind11.cpp:24-43](file://csrc/host/pybind11.cpp#L24-L43)

### Baseline PyTorch Implementations and Parity
- Baseline paths leverage ops-transformer adapters and torch_npu/torch.ops.npu to establish reference outputs and latencies.
- The tutorial emphasizes maintaining both baseline and PTO paths to validate correctness and measure performance ratios.
- Kernel inventory enumerates families and statuses, guiding migration efforts across waves and phases.

```mermaid
graph LR
BTorch["Baseline Adapter<br/>ops-transformer + torch_npu"] --> BenchRef["Reference Output/Latency"]
PTOPath["PTO Path<br/>PTO-DSL -> PTOAS -> Bisheng -> .so"] --> BenchPTO["PTO Output/Latency"]
BenchRef --> Compare["Parity & Perf Comparison"]
BenchPTO --> Compare
```

**Diagram sources**
- [tutorial/01_architecture_overview.md:23-31](file://tutorial/01_architecture_overview.md#L23-L31)
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)

**Section sources**
- [tutorial/01_architecture_overview.md:94-110](file://tutorial/01_architecture_overview.md#L94-L110)
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)

### Factory and Strategy Patterns
- Factory pattern: Pipeline wrappers assemble stage-specific JIT wrappers (QK, softmax, PV) to form a composite kernel.
- Strategy pattern: Different kernels and stages select backend configurations and memory spaces (e.g., MAT/VEC/ACC) based on operation characteristics.

```mermaid
classDiagram
class DenseAttentionPipelineWrapper {
-config
-output_dir
-_qk
-_softmax
-_pv
+__call__()
+_build()
+_artifact_paths()
}
class StageBuilders {
+build_qk_stage()
+build_row_softmax_stage()
+build_pv_stage()
}
DenseAttentionPipelineWrapper --> StageBuilders : "factory composition"
```

**Diagram sources**
- [python/pto_kernels/ops/attention/common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)

**Section sources**
- [python/pto_kernels/ops/attention/common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)

## Dependency Analysis
The system exhibits clear layering:
- Python kernels depend on PTO-DSL JIT wrappers and environment detection
- PTOAS consumes PTO-DSL IR and generates backend C++
- Bisheng compiles backend C++ into shared libraries
- Host bindings connect PTO-ISA kernels to Python
- Benchmarking utilities rely on torch_npu and distributed launch helpers

```mermaid
graph TB
KernelPy["PTO-DSL Kernel (Python)"] --> PTOAS["PTOAS Lowering"]
PTOAS --> Backend["Backend C++"]
Backend --> Bisheng["Bisheng Compiler"]
Bisheng --> SO[".so"]
SO --> PyBind["pybind11.cpp"]
PyBind --> Bench["benchmarking.py"]
KernelPy --> Trace["trace_flow.py"]
Trace --> PTOAS
Bench --> TorchNPU["torch_npu"]
```

**Diagram sources**
- [scripts/trace_flow.py:26-68](file://scripts/trace_flow.py#L26-L68)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)
- [csrc/host/pybind11.cpp:24-43](file://csrc/host/pybind11.cpp#L24-L43)
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

**Section sources**
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)
- [python/pto_kernels/ops/attention/common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)
- [scripts/trace_flow.py:1-73](file://scripts/trace_flow.py#L1-L73)

## Performance Considerations
- Tuning knobs: Environment-driven tuning enables dynamic selection of tile sizes and block dimensions to optimize performance.
- Distributed benchmarking: Helpers coordinate multi-rank launches and collect per-rank reports for aggregated metrics.
- Synchronization: PTOAS autosync insertion ensures correctness in asynchronous tile pipelines.

**Section sources**
- [python/pto_kernels/utils/tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- [python/pto_kernels/utils/distributed.py:87-182](file://python/pto_kernels/utils/distributed.py#L87-L182)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-195](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L195)

## Troubleshooting Guide
- Compilation failures: PTOAS blocking or missing backend code often indicates unsupported control flow or section constructs; verify kernel uses supported vector/cube sections and tile operations.
- Environment validation: Use the trace utility to confirm environment and artifact paths; it reports status and reasons for failures.
- Toolchain setup: Ensure Ascend toolkit and torch-npu are configured; the repository provides setup and bootstrap scripts for the 910B environment.

**Section sources**
- [scripts/trace_flow.py:26-68](file://scripts/trace_flow.py#L26-L68)
- [README.md:69-88](file://README.md#L69-L88)

## Conclusion
The PTO Kernels system integrates Python-defined PTO-DSL kernels with PTOAS and Bisheng to produce optimized NPU executables. The architecture maintains dual paths—baseline and PTO—to guarantee correctness and performance parity. The use of factory and strategy patterns enables modular composition and flexible backend selection, while host bindings and benchmarking utilities streamline evaluation and deployment.

## Appendices
- Kernel inventory and migration tracking are maintained in YAML for visibility across families and phases.
- Workspace configuration and manifest resolution assist in aligning upstream dependencies for the 910B bring-up.

**Section sources**
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [python/pto_kernels/config.py:15-46](file://python/pto_kernels/config.py#L15-L46)
- [python/pto_kernels/registry.py:18-69](file://python/pto_kernels/registry.py#L18-L69)