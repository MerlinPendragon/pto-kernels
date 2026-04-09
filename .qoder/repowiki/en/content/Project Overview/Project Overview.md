# Project Overview

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [docs/pto_910b_migration.md](file://docs/pto_910b_migration.md)
- [tutorial/01_architecture_overview.md](file://tutorial/01_architecture_overview.md)
- [tutorial/02_repo_layout_and_workflow.md](file://tutorial/02_repo_layout_and_workflow.md)
- [scripts/source_env.sh](file://scripts/source_env.sh)
- [scripts/bootstrap_workspace.sh](file://scripts/bootstrap_workspace.sh)
- [CMakeLists.txt](file://CMakeLists.txt)
- [pyproject.toml](file://pyproject.toml)
- [requirements.txt](file://requirements.txt)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- [bench/specs/gmm/grouped_matmul.yaml](file://bench/specs/gmm/grouped_matmul.yaml)
- [bench/specs/attention/flash_attention_score.yaml](file://bench/specs/attention/flash_attention_score.yaml)
- [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)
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
PTO Kernels is a high-performance custom kernel collection for Ascend NPUs, built on top of the PTO-ISA architecture. It enables composable, tile-centric kernel development targeting Huawei’s Ascend AI processors. The project provides a structured multi-stage compilation pipeline: PTO-DSL (domain-specific kernel specification) → PTOAS (compile-time lowering and synchronization) → PTO-ISA (tile-level instruction set and backend contracts) → Bisheng (Ascend compiler backend) → shared library artifacts consumable by PyTorch via torch-npu. In addition, the repository hosts the PTO 910B bring-up superproject that migrates ops-transformer AI Core kernels to this modern PTO-DSL → PTOAS → PTO-ISA → Bisheng flow on the Ascend 910B1 environment.

Target audience:
- Beginners: gain conceptual understanding of PTO-DSL, PTOAS, PTO-ISA, and the end-to-end compilation flow.
- Experienced developers: leverage the repository’s benchmarks, adapters, and structured workflows to port, validate, and optimize NPU kernels.

Key benefits:
- Unified, reproducible compilation and benchmarking pipeline.
- Side-by-side baseline vs. PTO validation to ensure correctness and performance transparency.
- Structured kernel lifecycle from specification to production-grade artifacts.

**Section sources**
- [README.md:1-122](file://README.md#L1-L122)
- [docs/pto_910b_migration.md:1-340](file://docs/pto_910b_migration.md#L1-L340)

## Project Structure
At a high level, the repository organizes code and artifacts into distinct areas:
- csrc/: C++ kernel implementations and host-side PyTorch operator registration.
- python/pto_kernels/: Python bindings, kernel families (ops), and utilities.
- examples/jit_cpp/: JIT compilation examples for learning and experimentation.
- tests/: Unit tests validating kernels and environment.
- scripts/: Bootstrap, environment setup, and tooling for bring-up.
- bench/ and bench/specs/: Benchmark specifications, adapters, and aggregated reports.
- docs/ and tutorial/: Migration and architecture documentation.
- doxygen/: API documentation configuration.
- CMakeLists.txt and pyproject.toml: Build and packaging configuration.

```mermaid
graph TB
subgraph "Repository Roots"
A["csrc/"]
B["python/pto_kernels/"]
C["examples/jit_cpp/"]
D["tests/"]
E["scripts/"]
F["bench/ and bench/specs/"]
G["docs/ and tutorial/"]
H["doxygen/"]
I["CMakeLists.txt"]
J["pyproject.toml"]
end
A --> B
B --> F
F --> G
E --> G
I --> B
J --> B
```

**Diagram sources**
- [README.md:89-100](file://README.md#L89-L100)
- [CMakeLists.txt:1-166](file://CMakeLists.txt#L1-L166)
- [pyproject.toml:1-63](file://pyproject.toml#L1-L63)

**Section sources**
- [README.md:89-100](file://README.md#L89-L100)
- [CMakeLists.txt:1-166](file://CMakeLists.txt#L1-L166)
- [pyproject.toml:1-63](file://pyproject.toml#L1-L63)

## Core Components
- PTO-DSL kernel sources: Python-based specifications under python/pto_kernels/ops/<family>/<op>/kernel.py define tile shapes, sections, loads/stores, and operations.
- Meta and benchmark specs: meta.py and YAML specs under bench/specs/<family>/<op>.yaml define shapes, dtypes, tiling, launch configuration, and correctness thresholds.
- Adapters: baseline adapters under bench/adapters/ops_transformer and PTO adapters under bench/adapters/ptodsl connect kernels to torch_npu and PTO build outputs.
- Build and packaging: CMake and scikit-build-core orchestrate PTO-ISA headers, Ascend toolchains, and wheel generation.
- Environment and bring-up: scripts/source_env.sh and scripts/bootstrap_workspace.sh unify toolchain discovery and workspace bootstrapping.

Practical example references:
- Grouped MatMul seed kernel: [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- Flash Attention Score seed kernel: [python/pto_kernels/ops/attention/flash_attention_score/kernel.py](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- Benchmark specs: [bench/specs/gmm/grouped_matmul.yaml](file://bench/specs/gmm/grouped_matmul.yaml), [bench/specs/attention/flash_attention_score.yaml](file://bench/specs/attention/flash_attention_score.yaml)
- Benchmarking harness: [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)

**Section sources**
- [tutorial/02_repo_layout_and_workflow.md:21-72](file://tutorial/02_repo_layout_and_workflow.md#L21-L72)
- [bench/specs/gmm/grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [bench/specs/attention/flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)
- [python/pto_kernels/benchmarking.py:1-44](file://python/pto_kernels/benchmarking.py#L1-L44)

## Architecture Overview
The PTO Kernels pipeline transforms Python-defined kernels into deployable artifacts through a multi-stage compilation process aligned with PTO-DSL, PTOAS, PTO-ISA, and Bisheng.

```mermaid
flowchart TD
Start(["Kernel Specification<br/>PTO-DSL"]) --> Build["PTO-DSL Build<br/>Generate PTO IR"]
Build --> PTOAS["PTOAS Lowering<br/>Sync Insertion, Memory Planning"]
PTOAS --> ISA["PTO-ISA Backend Contracts<br/>Tile Ops & Arch Constraints"]
ISA --> Bisheng["Bisheng Compiler<br/>NPU Binary Generation"]
Bisheng --> Artifact[".so Artifact<br/>Python Binding"]
Artifact --> Bench["Benchmark Harness<br/>Baseline vs PTO"]
Bench --> Report["Aggregated Reports<br/>Kernel State Matrix"]
```

**Diagram sources**
- [tutorial/01_architecture_overview.md:9-31](file://tutorial/01_architecture_overview.md#L9-L31)
- [docs/pto_910b_migration.md:38-46](file://docs/pto_910b_migration.md#L38-L46)

**Section sources**
- [tutorial/01_architecture_overview.md:9-31](file://tutorial/01_architecture_overview.md#L9-L31)
- [docs/pto_910b_migration.md:38-46](file://docs/pto_910b_migration.md#L38-L46)

## Detailed Component Analysis

### Compilation Workflow: From PTO-DSL to .so
This sequence illustrates a typical end-to-end flow for a PTO kernel, from specification to benchmark comparison.

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant DSL as "PTO-DSL Kernel<br/>kernel.py"
participant PTOAS as "PTOAS Tool"
participant ISA as "PTO-ISA Headers"
participant BSH as "Bisheng Compiler"
participant Py as "Python Binding<br/>pybind11 module"
participant Bench as "Benchmark Harness"
Dev->>DSL : Write tile ops, sections, load/store
DSL->>PTOAS : Emit PTO IR and lower
PTOAS->>ISA : Align to tile capabilities and arch constraints
ISA->>BSH : Produce NPU binary
BSH-->>Py : Build shared library (.so)
Py->>Bench : Invoke baseline and PTO adapters
Bench-->>Dev : Aggregated report and state matrix
```

**Diagram sources**
- [tutorial/01_architecture_overview.md:11-31](file://tutorial/01_architecture_overview.md#L11-L31)
- [docs/pto_910b_migration.md:38-46](file://docs/pto_910b_migration.md#L38-L46)

**Section sources**
- [tutorial/01_architecture_overview.md:11-31](file://tutorial/01_architecture_overview.md#L11-L31)
- [docs/pto_910b_migration.md:38-46](file://docs/pto_910b_migration.md#L38-L46)

### Kernel Lifecycle: From Specification to Regression Greenlight
A kernel’s journey through the repository involves coordinated files and steps.

```mermaid
flowchart TD
A["Write PTO-DSL Kernel<br/>kernel.py"] --> B["Define Meta & Launch Config<br/>meta.py"]
B --> C["Create Benchmark Spec<br/>bench/specs/<family>/<op>.yaml"]
C --> D["Implement Adapters<br/>baseline and PTO"]
D --> E["Build & Run Benchmarks<br/>collect report.json"]
E --> F["Update Inventory & Reports<br/>kernel state matrix"]
```

**Diagram sources**
- [tutorial/02_repo_layout_and_workflow.md:36-72](file://tutorial/02_repo_layout_and_workflow.md#L36-L72)

**Section sources**
- [tutorial/02_repo_layout_and_workflow.md:36-72](file://tutorial/02_repo_layout_and_workflow.md#L36-L72)

### Practical Examples: Seed Kernels and Benchmarks
- Grouped MatMul seed kernel demonstrates staged compute and sync-free PTOAS insertion, with BF16 inputs and F32 accumulation.
  - Reference: [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- Flash Attention Score seed kernel showcases a staged dense attention path (scores, softmax, outputs) with reusable helpers.
  - Reference: [python/pto_kernels/ops/attention/flash_attention_score/kernel.py](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- Benchmark specs define adapter mappings and correctness tolerances.
  - References: [bench/specs/gmm/grouped_matmul.yaml](file://bench/specs/gmm/grouped_matmul.yaml), [bench/specs/attention/flash_attention_score.yaml](file://bench/specs/attention/flash_attention_score.yaml)
- Benchmark harness provides standardized timing and aggregation.
  - Reference: [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)

**Section sources**
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:1-277](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L1-L277)
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:1-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L1-L37)
- [bench/specs/gmm/grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [bench/specs/attention/flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)
- [python/pto_kernels/benchmarking.py:1-44](file://python/pto_kernels/benchmarking.py#L1-L44)

## Dependency Analysis
The build and runtime stack integrates Python, PyTorch, PTO-ISA headers, Ascend toolchains, and Bisheng.

```mermaid
graph LR
PyProj["pyproject.toml"] --> Skbuild["scikit-build-core"]
Skbuild --> CMake["CMakeLists.txt"]
CMake --> PTOISA["PTO-ISA Headers<br/>FetchContent"]
CMake --> Torch["Torch + torch_npu"]
CMake --> Bisheng["Bisheng Compiler<br/>ascendc.cmake"]
CMake --> Wheel["Wheel Packaging<br/>pybind11 module"]
```

**Diagram sources**
- [pyproject.toml:1-63](file://pyproject.toml#L1-L63)
- [CMakeLists.txt:79-120](file://CMakeLists.txt#L79-L120)

**Section sources**
- [pyproject.toml:1-63](file://pyproject.toml#L1-L63)
- [CMakeLists.txt:79-120](file://CMakeLists.txt#L79-L120)

## Performance Considerations
- Correctness-first validation: Side-by-side baseline and PTO runs ensure numerical parity before performance tuning.
- Staged vs fused kernels: Some seeds remain staged (e.g., attention stages) to validate correctness; later waves focus on fused lowering and performance closure.
- Tuning knobs: Many kernels expose tunable parameters (e.g., tile sizes, block dimensions) to explore launch and memory trade-offs.
- Benchmarking: Standardized warmup, synchronization, and aggregation produce reliable latency metrics for regression tracking.

**Section sources**
- [docs/pto_910b_migration.md:129-141](file://docs/pto_910b_migration.md#L129-L141)
- [docs/pto_910b_migration.md:198-210](file://docs/pto_910b_migration.md#L198-L210)
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

## Troubleshooting Guide
Environment and toolchain:
- Source environment variables and toolchain discovery via the bootstrap script.
  - Reference: [scripts/source_env.sh:1-82](file://scripts/source_env.sh#L1-L82)
- Bootstrap pinned upstream repositories for deterministic bring-up.
  - Reference: [scripts/bootstrap_workspace.sh:1-33](file://scripts/bootstrap_workspace.sh#L1-L33)
- Validate environment and toolchain readiness.
  - Reference: [docs/pto_910b_migration.md:24-27](file://docs/pto_910b_migration.md#L24-L27)

Build and packaging:
- Confirm PIP_INSTALL mode and SOC/NPU targets align with your hardware.
  - Reference: [CMakeLists.txt:21-40](file://CMakeLists.txt#L21-L40)
- Verify scikit-build-core and pybind11 versions.
  - Reference: [pyproject.toml:1-20](file://pyproject.toml#L1-L20)
- Review requirements for pytest, numpy, scipy, and matplotlib if running benchmarks.
  - Reference: [requirements.txt:1-23](file://requirements.txt#L1-L23)

Common issues:
- Missing Ascend toolkit or incorrect ASCEND_CANN_PACKAGE_PATH.
  - Reference: [CMakeLists.txt:37-75](file://CMakeLists.txt#L37-L75)
- PTOAS not found in PATH; ensure ptoas is available or adjust PATH.
  - Reference: [scripts/source_env.sh:69-75](file://scripts/source_env.sh#L69-L75)
- Incorrect kernel meta or spec causing benchmark mismatches.
  - Reference: [tutorial/02_repo_layout_and_workflow.md:86-98](file://tutorial/02_repo_layout_and_workflow.md#L86-L98)

**Section sources**
- [scripts/source_env.sh:1-82](file://scripts/source_env.sh#L1-L82)
- [scripts/bootstrap_workspace.sh:1-33](file://scripts/bootstrap_workspace.sh#L1-L33)
- [docs/pto_910b_migration.md:24-27](file://docs/pto_910b_migration.md#L24-L27)
- [CMakeLists.txt:21-75](file://CMakeLists.txt#L21-L75)
- [pyproject.toml:1-20](file://pyproject.toml#L1-L20)
- [requirements.txt:1-23](file://requirements.txt#L1-L23)
- [tutorial/02_repo_layout_and_workflow.md:86-98](file://tutorial/02_repo_layout_and_workflow.md#L86-L98)

## Conclusion
PTO Kernels provides a robust, reproducible framework for Ascend NPU kernel development centered on PTO-DSL, PTOAS, PTO-ISA, and Bisheng. It supports both correctness-driven validation and performance-focused optimization through structured benchmarks and adapters. The 910B bring-up superproject accelerates ops-transformer migration by aligning toolchains, pinning dependencies, and standardizing workflows across seed kernels. Whether you are new to NPU kernel development or an experienced contributor, this repository offers clear pathways to write, compile, benchmark, and iterate on high-performance kernels.