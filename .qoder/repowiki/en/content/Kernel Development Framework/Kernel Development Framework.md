# Kernel Development Framework

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [python/pto_kernels/__init__.py](file://python/pto_kernels/__init__.py)
- [python/pto_kernels/config.py](file://python/pto_kernels/config.py)
- [python/pto_kernels/registry.py](file://python/pto_kernels/registry.py)
- [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)
- [tutorial/01_architecture_overview.md](file://tutorial/01_architecture_overview.md)
- [tutorial/02_repo_layout_and_workflow.md](file://tutorial/02_repo_layout_and_workflow.md)
- [tutorial/03_your_first_kernel.md](file://tutorial/03_your_first_kernel.md)
- [tutorial/04_matmul_and_grouped_matmul.md](file://tutorial/04_matmul_and_grouped_matmul.md)
- [tutorial/05_attention_kernels.md](file://tutorial/05_attention_kernels.md)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py)
- [bench/specs/gmm/grouped_matmul.yaml](file://bench/specs/gmm/grouped_matmul.yaml)
- [bench/specs/attention/flash_attention_score.yaml](file://bench/specs/attention/flash_attention_score.yaml)
- [bench/specs/moe/moe_token_permute.yaml](file://bench/specs/moe/moe_token_permute.yaml)
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py)
- [bench/adapters/ops_transformer/attention/flash_attention_score.py](file://bench/adapters/ops_transformer/attention/flash_attention_score.py)
- [bench/adapters/ops_transformer/moe/moe_token_permute.py](file://bench/adapters/ops_transformer/moe/moe_token_permute.py)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py](file://bench/adapters/ptodsl/gmm/grouped_matmul.py)
- [bench/adapters/ptodsl/attention/flash_attention_score.py](file://bench/adapters/ptodsl/attention/flash_attention_score.py)
- [bench/adapters/ptodsl/moe/moe_token_permute.py](file://bench/adapters/ptodsl/moe/moe_token_permute.py)
- [bench/kernel_inventory.yaml](file://bench/kernel_inventory.yaml)
- [bench/gap_board.yaml](file://bench/gap_board.yaml)
- [scripts/trace_flow.py](file://scripts/trace_flow.py)
- [scripts/bootstrap_workspace.sh](file://scripts/bootstrap_workspace.sh)
- [scripts/check_env.py](file://scripts/check_env.py)
- [tests/test_simple_matmul.py](file://tests/test_simple_matmul.py)
- [tests/test_batch_matrix_square.py](file://tests/test_batch_matrix_square.py)
- [tests/test_tri_inv_col_sweep.py](file://tests/test_tri_inv_col_sweep.py)
- [tests/test_tri_inv_rec_unroll.py](file://tests/test_tri_inv_rec_unroll.py)
- [tests/test_tri_inv_trick.py](file://tests/test_tri_inv_trick.py)
- [tests/test_abs.py](file://tests/test_abs.py)
- [tests/test_env_utils.py](file://tests/test_env_utils.py)
- [tests/test_ascend_utils.py](file://tests/test_ascend_utils.py)
- [tests/test_registry_inventory.py](file://tests/test_registry_inventory.py)
- [tests/test_bench_specs.py](file://tests/test_bench_specs.py)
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
This document describes the kernel development framework for Ascend NPUs using the PTO-DSL programming model. It explains how to define kernels in Python with PTO-DSL, how they compile to PTO-ISA via PTOAS, and how to validate and benchmark them against PyTorch/NPU baselines. It covers tile-based computation patterns, memory management strategies, tiling and scheduling, and practical examples drawn from the repository’s attention, grouped matmul, and MoE kernels.

## Project Structure
The repository organizes kernel sources, benchmarks, adapters, and tooling to support a reproducible, traceable workflow from Python to .so artifacts and performance reports.

```mermaid
graph TB
subgraph "Python Layer"
PYOPS["python/pto_kernels/ops/*"]
PYBENCH["python/pto_kernels/bench/*"]
PYUTIL["python/pto_kernels/utils/*"]
end
subgraph "Benchmark & Specs"
SPECS["bench/specs/*"]
ADAPTERS["bench/adapters/*"]
GENREP["bench/generated/*"]
REPORTS["bench/reports/*"]
end
subgraph "Tooling"
SCRIPTS["scripts/*"]
DOCS["docs/*"]
TUTORIAL["tutorial/*"]
end
subgraph "Native"
CSRC["csrc/kernel/*.cpp"]
HOST["csrc/host/*.h"]
end
PYOPS --> ADAPTERS
PYOPS --> SPECS
ADAPTERS --> GENREP
GENREP --> REPORTS
SCRIPTS --> TUTORIAL
SCRIPTS --> DOCS
PYBENCH --> GENREP
PYUTIL --> PYOPS
CSRC --> PYOPS
HOST --> PYOPS
```

**Diagram sources**
- [README.md:89-100](file://README.md#L89-L100)
- [tutorial/02_repo_layout_and_workflow.md:9-19](file://tutorial/02_repo_layout_and_workflow.md#L9-L19)

**Section sources**
- [README.md:89-100](file://README.md#L89-L100)
- [tutorial/02_repo_layout_and_workflow.md:9-19](file://tutorial/02_repo_layout_and_workflow.md#L9-L19)

## Core Components
- PTO-DSL kernel definitions: Python functions decorated with a JIT that lower to PTO IR and backend code.
- Meta and runtime modules: Provide typed views, tile buffers, and memory spaces for PTO-ISA compatibility.
- Benchmarking and adapters: Baseline adapters call torch_npu/torch.ops.npu; PTO adapters call generated wrappers.
- Inventory and gap tracking: Kernel inventory and gap board track migration progress.
- Tooling: Scripts bootstrap environments, trace flows, and validate toolchains.

**Section sources**
- [python/pto_kernels/__init__.py:1-23](file://python/pto_kernels/__init__.py#L1-L23)
- [python/pto_kernels/benchmarking.py:1-44](file://python/pto_kernels/benchmarking.py#L1-L44)
- [python/pto_kernels/registry.py:1-69](file://python/pto_kernels/registry.py#L1-L69)
- [python/pto_kernels/config.py:1-46](file://python/pto_kernels/config.py#L1-L46)

## Architecture Overview
The end-to-end flow from Python kernel to benchmark report:

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant DSL as "PTO-DSL kernel.py"
participant JIT as "JIT Builder"
participant PTOAS as "PTOAS Compiler"
participant ISA as "PTO-ISA Backend"
participant SO as "kernel.so"
participant Adapter as "Adapter (baseline/PTO)"
participant Bench as "Benchmark Runner"
Dev->>DSL : Write kernel with PTO-DSL
DSL->>JIT : @jit(meta_data, output_dir, block_dim, ...)
JIT->>PTOAS : Emit .pto and backend lowering
PTOAS->>ISA : Align to tile ops/memory spaces
ISA-->>SO : Produce .so
Adapter->>SO : Load and call wrapper
Bench->>Adapter : Run baseline vs PTO
Adapter-->>Bench : Results and report.json
```

**Diagram sources**
- [tutorial/01_architecture_overview.md:11-31](file://tutorial/01_architecture_overview.md#L11-L31)
- [tutorial/02_repo_layout_and_workflow.md:36-72](file://tutorial/02_repo_layout_and_workflow.md#L36-L72)

## Detailed Component Analysis

### PTO-DSL Programming Model and Memory Management
- Tile-first design: Kernels describe tile shapes, memory spaces, and compute sequences.
- Memory spaces: Tiles are declared with memory-space attributes aligned to PTO-ISA constraints (e.g., MAT, LEFT, RIGHT, ACC, VEC).
- Sections: Vector sections for elementwise and routing-like operations; Cube sections for matmul-heavy pipelines.
- Scheduling: Block distribution and iteration ranges coordinate per-core work.

Practical example references:
- Vector section with gather and store: [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:145-166](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L145-L166)
- Cube section with matmul and accumulation: [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:202-275](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L202-L275)

**Section sources**
- [tutorial/03_your_first_kernel.md:47-65](file://tutorial/03_your_first_kernel.md#L47-L65)
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:39-87](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L39-L87)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:161-181](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L161-L181)

### Kernel Definition Patterns
Common templates and patterns:
- Typed meta_data: Define pointer types, tensor types, sub-tensor views, and tile buffer types with memory spaces.
- Config-driven tuning: Use tuned_int environment variables to drive tile sizes and block dimensions.
- Section selection: vector_section for routing and elementwise; cube_section for matmul pipelines.
- Iteration and slicing: Use range loops and slice_view to partition tensors into tiles.
- Conditional compute: Use conditionals for first-iteration initialization versus accumulation.

Example references:
- Config and schedule for grouped matmul: [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:26-144](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L26-L144)
- Meta data for MoE permute: [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:39-87](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L39-L87)
- Attention pipeline wrapper: [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:35-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L35-L36)

**Section sources**
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L277)
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:111-167](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L111-L167)
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:17-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L36)

### Compilation Pipeline: PTO-DSL to PTO-ISA
The repository documents the full pipeline and highlights where failures commonly occur.

```mermaid
flowchart TD
A["kernel.py<br/>PTO-DSL"] --> B["PTODSL Build"]
B --> C[".pto IR"]
C --> D["PTOAS Lowering"]
D --> E["backend lowering<br/>kernel.cpp"]
E --> F["bisheng<br/>.so"]
F --> G["Adapter Invocation"]
G --> H["report.json"]
```

**Diagram sources**
- [tutorial/01_architecture_overview.md:11-31](file://tutorial/01_architecture_overview.md#L11-L31)

Common failure points:
- Control flow not supported inside sections.
- Lowering blocked due to unsupported constructs.
- Missing or incorrect memory space declarations.

**Section sources**
- [tutorial/01_architecture_overview.md:52-83](file://tutorial/01_architecture_overview.md#L52-L83)

### Memory Layout and Tiling Strategies
- Tile shapes: Defined in meta_data; align with PTO-ISA tile op capabilities.
- Memory spaces: MAT for loaded tiles, LEFT/RIGHT for streaming, ACC for accumulation, VEC for vectorized loads/stores.
- Swizzling: Traversal schedules can be tuned to improve locality; see grouped matmul schedule logic.
- Block distribution: Distribute tiles across cores using block index and iteration ranges.

Example references:
- Tile buffer memory spaces in grouped matmul: [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:161-165](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L161-L165)
- Vector memory space in MoE: [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:58-74](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L58-L74)
- Schedule generation and lookup: [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:80-130](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L80-L130)

**Section sources**
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:80-130](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L80-L130)
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:58-74](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L58-L74)

### Practical Examples: Kernel Implementation Patterns
- Grouped Matmul: Demonstrates cube section matmul/acc loop, block distribution, and schedule mapping.
  - Reference: [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:202-275](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L202-L275)
- Flash Attention Score: Uses a staged pipeline wrapper; staged builders are shared for dense attention.
  - Reference: [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:17-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L36)
- MoE Token Permute: Two-stage pipeline: permute + copy indices; vector section for routing-like operations.
  - Reference: [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:111-167](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L111-L167)

**Section sources**
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:202-275](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L202-L275)
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:17-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L36)
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:111-167](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L111-L167)

### Relationship Between Python Kernel Definitions and Generated C++ Implementations
- Python kernel.py defines the PTO-DSL logic and metadata.
- The JIT emits PTO IR (.pto) and triggers backend lowering to C++.
- The resulting C++ code is compiled into .so and invoked by adapters.

References:
- End-to-end flow: [tutorial/01_architecture_overview.md:11-31](file://tutorial/01_architecture_overview.md#L11-L31)
- Trace flow script for preserving artifacts: [scripts/trace_flow.py](file://scripts/trace_flow.py)

**Section sources**
- [tutorial/01_architecture_overview.md:11-31](file://tutorial/01_architecture_overview.md#L11-L31)
- [scripts/trace_flow.py](file://scripts/trace_flow.py)

### Benchmarking and Validation Against PyTorch Baselines
- Baseline adapters call torch_npu/torch.ops.npu.
- PTO adapters call the generated wrapper and collect timing.
- Benchmark runner supports warmup, iterations, and aggregation.

References:
- Baseline adapter example paths: [bench/adapters/ops_transformer/gmm/grouped_matmul.py](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py), [bench/adapters/ops_transformer/attention/flash_attention_score.py](file://bench/adapters/ops_transformer/attention/flash_attention_score.py), [bench/adapters/ops_transformer/moe/moe_token_permute.py](file://bench/adapters/ops_transformer/moe/moe_token_permute.py)
- PTO adapter example paths: [bench/adapters/ptodsl/gmm/grouped_matmul.py](file://bench/adapters/ptodsl/gmm/grouped_matmul.py), [bench/adapters/ptodsl/attention/flash_attention_score.py](file://bench/adapters/ptodsl/attention/flash_attention_score.py), [bench/adapters/ptodsl/moe/moe_token_permute.py](file://bench/adapters/ptodsl/moe/moe_token_permute.py)
- Benchmark runner: [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

**Section sources**
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py)
- [bench/adapters/ops_transformer/attention/flash_attention_score.py](file://bench/adapters/ops_transformer/attention/flash_attention_score.py)
- [bench/adapters/ops_transformer/moe/moe_token_permute.py](file://bench/adapters/ops_transformer/moe/moe_token_permute.py)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py](file://bench/adapters/ptodsl/gmm/grouped_matmul.py)
- [bench/adapters/ptodsl/attention/flash_attention_score.py](file://bench/adapters/ptodsl/attention/flash_attention_score.py)
- [bench/adapters/ptodsl/moe/moe_token_permute.py](file://bench/adapters/ptodsl/moe/moe_token_permute.py)

### Kernel Lifecycle and Migration Framework
- Minimum files per kernel: kernel.py, meta.py, spec.yaml, baseline adapter, PTO adapter, and generated report.
- Inventory and gap board track migration status and blockers.
- Tutorial explains the lifecycle from writing PTODSL to generating reports.

References:
- Minimum files: [tutorial/02_repo_layout_and_workflow.md:23-31](file://tutorial/02_repo_layout_and_workflow.md#L23-L31)
- Kernel inventory and gap board: [python/pto_kernels/registry.py:14-41](file://python/pto_kernels/registry.py#L14-L41), [bench/kernel_inventory.yaml](file://bench/kernel_inventory.yaml), [bench/gap_board.yaml](file://bench/gap_board.yaml)
- Lifecycle steps: [tutorial/02_repo_layout_and_workflow.md:36-72](file://tutorial/02_repo_layout_and_workflow.md#L36-L72)

**Section sources**
- [tutorial/02_repo_layout_and_workflow.md:23-31](file://tutorial/02_repo_layout_and_workflow.md#L23-L31)
- [python/pto_kernels/registry.py:14-41](file://python/pto_kernels/registry.py#L14-L41)
- [bench/kernel_inventory.yaml](file://bench/kernel_inventory.yaml)
- [bench/gap_board.yaml](file://bench/gap_board.yaml)
- [tutorial/02_repo_layout_and_workflow.md:36-72](file://tutorial/02_repo_layout_and_workflow.md#L36-L72)

## Dependency Analysis
The kernel ecosystem connects Python definitions, benchmarks, adapters, and native artifacts.

```mermaid
graph LR
KPY["kernel.py (PTO-DSL)"] --> META["meta.py (types/metadata)"]
KPY --> SPEC["spec.yaml (benchmark spec)"]
SPEC --> ADPT["adapters (baseline/PTO)"]
ADPT --> REP["report.json"]
ADPT --> INV["inventory.yaml / gap_board.yaml"]
TOOL["scripts/*"] --> ENV["check_env.py / bootstrap_workspace.sh"]
ENV --> TOOL
```

**Diagram sources**
- [tutorial/02_repo_layout_and_workflow.md:23-31](file://tutorial/02_repo_layout_and_workflow.md#L23-L31)
- [python/pto_kernels/registry.py:14-41](file://python/pto_kernels/registry.py#L14-L41)

**Section sources**
- [tutorial/02_repo_layout_and_workflow.md:23-31](file://tutorial/02_repo_layout_and_workflow.md#L23-L31)
- [python/pto_kernels/registry.py:14-41](file://python/pto_kernels/registry.py#L14-L41)

## Performance Considerations
- Tile-first design: Prefer tile-centric loops and memory spaces to match PTO-ISA constraints.
- Schedule tuning: Adjust block_dim and tile sizes via tuned_int environment variables.
- Staged pipelines: Separate compute stages (QK, softmax, PV) to isolate numerical stability and reduce complexity.
- Swizzle traversal: Tune traversal order to improve data locality and reduce stalls.
- Validation: Compare against baseline outputs and latencies; use aggregated timing units and warmup iterations.

References:
- Staged attention and softmax importance: [tutorial/05_attention_kernels.md:64-76](file://tutorial/05_attention_kernels.md#L64-L76)
- Benchmark runner configuration: [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

**Section sources**
- [tutorial/05_attention_kernels.md:64-76](file://tutorial/05_attention_kernels.md#L64-L76)
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

## Troubleshooting Guide
- Environment setup: Use bootstrap and environment checker scripts to validate toolchain.
- Flow tracing: Preserve kernel.pto, kernel.cpp, and compiled artifacts for debugging.
- Tests: Run unit tests to validate environment and basic kernels.
- Inventory and gap board: Inspect kernel counts and statuses to understand migration state.

References:
- Bootstrap and environment checks: [scripts/bootstrap_workspace.sh](file://scripts/bootstrap_workspace.sh), [scripts/check_env.py](file://scripts/check_env.py)
- Flow tracing: [scripts/trace_flow.py](file://scripts/trace_flow.py)
- Tests: [tests/test_env_utils.py](file://tests/test_env_utils.py), [tests/test_ascend_utils.py](file://tests/test_ascend_utils.py), [tests/test_registry_inventory.py](file://tests/test_registry_inventory.py), [tests/test_bench_specs.py](file://tests/test_bench_specs.py), [tests/test_simple_matmul.py](file://tests/test_simple_matmul.py), [tests/test_batch_matrix_square.py](file://tests/test_batch_matrix_square.py), [tests/test_tri_inv_col_sweep.py](file://tests/test_tri_inv_col_sweep.py), [tests/test_tri_inv_rec_unroll.py](file://tests/test_tri_inv_rec_unroll.py), [tests/test_tri_inv_trick.py](file://tests/test_tri_inv_trick.py), [tests/test_abs.py](file://tests/test_abs.py)

**Section sources**
- [scripts/bootstrap_workspace.sh](file://scripts/bootstrap_workspace.sh)
- [scripts/check_env.py](file://scripts/check_env.py)
- [scripts/trace_flow.py](file://scripts/trace_flow.py)
- [tests/test_env_utils.py](file://tests/test_env_utils.py)
- [tests/test_ascend_utils.py](file://tests/test_ascend_utils.py)
- [tests/test_registry_inventory.py](file://tests/test_registry_inventory.py)
- [tests/test_bench_specs.py](file://tests/test_bench_specs.py)
- [tests/test_simple_matmul.py](file://tests/test_simple_matmul.py)
- [tests/test_batch_matrix_square.py](file://tests/test_batch_matrix_square.py)
- [tests/test_tri_inv_col_sweep.py](file://tests/test_tri_inv_col_sweep.py)
- [tests/test_tri_inv_rec_unroll.py](file://tests/test_tri_inv_rec_unroll.py)
- [tests/test_tri_inv_trick.py](file://tests/test_tri_inv_trick.py)
- [tests/test_abs.py](file://tests/test_abs.py)

## Conclusion
This framework provides a structured path to develop PTO-DSL kernels for Ascend NPUs, compile them to PTO-ISA, and validate performance against PyTorch baselines. By following the patterns demonstrated in grouped matmul, attention, and MoE kernels, and leveraging the benchmarking and inventory tooling, developers can systematically port and optimize kernels for the 910B environment.

## Appendices
- Example specs for kernels:
  - [bench/specs/gmm/grouped_matmul.yaml](file://bench/specs/gmm/grouped_matmul.yaml)
  - [bench/specs/attention/flash_attention_score.yaml](file://bench/specs/attention/flash_attention_score.yaml)
  - [bench/specs/moe/moe_token_permute.yaml](file://bench/specs/moe/moe_token_permute.yaml)