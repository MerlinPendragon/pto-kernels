# PTO-DSL Syntax and Semantics

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [01_architecture_overview.md](file://tutorial/01_architecture_overview.md)
- [02_repo_layout_and_workflow.md](file://tutorial/02_repo_layout_and_workflow.md)
- [03_your_first_kernel.md](file://tutorial/03_your_first_kernel.md)
- [04_matmul_and_grouped_matmul.md](file://tutorial/04_matmul_and_grouped_matmul.md)
- [05_attention_kernels.md](file://tutorial/05_attention_kernels.md)
- [kernel.py (grouped_matmul)](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- [kernel.py (flash_attention_score)](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- [common.py (attention)](file://python/pto_kernels/ops/attention/common.py)
- [kernel.py (moe_token_permute)](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py)
- [kernel.pto (grouped_matmul)](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto)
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
This document explains the PTO-DSL syntax and semantics used to define high-performance kernels targeting Ascend NPUs via the PTO-ISA instruction set. PTO-DSL is a tile-centric domain-specific language embedded in Python that describes:
- Tensor views and slices
- Tile allocation and movement
- Load, compute, and store operations
- Control flow and synchronization

Unlike traditional tensor libraries that operate on whole tensors, PTO-DSL operates at the tile level, enabling precise control over memory movement, compute scheduling, and synchronization. The resulting PTO-DSL program is compiled through PTOAS into PTO-ISA IR and then lowered to backend artifacts.

## Project Structure
The repository organizes PTO-DSL kernels by operation families (e.g., grouped matmul, attention, MoE) under python/pto_kernels/ops. Each kernel is accompanied by:
- A Python kernel definition (PTO-DSL)
- Optional meta and runtime adapters
- Bench specs and adapters for baseline and PTO comparisons
- Generated artifacts (e.g., .pto IR) for verification and performance tracking

```mermaid
graph TB
subgraph "PTO-DSL Kernels"
GMM["ops/gmm/grouped_matmul/kernel.py"]
ATT["ops/attention/flash_attention_score/kernel.py"]
MOE["ops/moe/moe_token_permute/kernel.py"]
end
subgraph "Bench & Reports"
SPECS["bench/specs/*/*.yaml"]
ADAPTERS["bench/adapters/*/*/*.py"]
REPORTS["bench/reports/*.*"]
end
GMM --> SPECS
ATT --> SPECS
MOE --> SPECS
GMM --> ADAPTERS
ATT --> ADAPTERS
MOE --> ADAPTERS
ADAPTERS --> REPORTS
```

**Section sources**
- [README.md: 89–100:89-100](file://README.md#L89-L100)
- [02_repo_layout_and_workflow.md: 11–19:11-19](file://tutorial/02_repo_layout_and_workflow.md#L11-L19)

## Core Components
PTO-DSL kernel definitions revolve around a small set of constructs:
- Sections: vector_section and cube_section define the compute scope and control flow constraints.
- Tensor views: as_tensor and slice_view describe global tensor shapes and partitioning.
- Tiles: alloc_tile declares per-stage tile buffers with shape, dtype, and memory space.
- Memory ops: load, store move data between global memory and tiles.
- Compute ops: matmul, matmul_acc, and vector ops (e.g., row-wise reductions) perform computations.
- Control and synchronization: range loops, cond branching, and explicit sync events.

These constructs collectively express a tile-based programming model that mirrors PTO-ISA capabilities and backend constraints.

**Section sources**
- [01_architecture_overview.md: 35–83:35-83](file://tutorial/01_architecture_overview.md#L35-L83)
- [03_your_first_kernel.md: 13–46:13-46](file://tutorial/03_your_first_kernel.md#L13-L46)

## Architecture Overview
The PTO-DSL workflow transforms Python kernels into executable artifacts through a layered pipeline aligned with PTO-ISA capabilities.

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant DSL as "PTO-DSL Kernel"
participant JIT as "JIT Builder"
participant PTOAS as "PTOAS Lowering"
participant ISA as "PTO-ISA IR"
participant Backend as "Backend Artifact"
participant Host as "Host Adapter"
Dev->>DSL : Write PTO-DSL kernel
DSL->>JIT : Define meta_data, block_dim, arch
JIT-->>DSL : Compiled wrapper
DSL->>PTOAS : Emit PTO IR (.pto)
PTOAS-->>ISA : Lower to PTO-ISA IR
ISA->>Backend : Generate backend code
Backend-->>Host : Produce .so / artifacts
Host-->>Dev : Benchmark and parity reports
```

**Diagram sources**
- [01_architecture_overview.md: 11–31:11-31](file://tutorial/01_architecture_overview.md#L11-L31)
- [kernel.pto (grouped_matmul): 1–53:1-53](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto#L1-L53)

**Section sources**
- [01_architecture_overview.md: 35–83:35-83](file://tutorial/01_architecture_overview.md#L35-L83)
- [kernel.pto (grouped_matmul): 1–53:1-53](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto#L1-L53)

## Detailed Component Analysis

### Tile-Based Programming Model vs Traditional Tensor Operations
- Tile-first: PTO-DSL partitions tensors into tiles and schedules tile traversal across blocks and iterations. This enables fine-grained control over memory movement and compute overlap.
- Persistent-kernel pattern: A single kernel loop iterates tiles across cores, reducing synchronization overhead and improving occupancy.
- Memory spaces: Tiles are placed in specialized memory spaces (e.g., MAT, LEFT, RIGHT, ACC, VEC) that map to backend registers and buffers.

```mermaid
flowchart TD
Start(["Start"]) --> Slice["Slice global tensors into sub-tensors"]
Slice --> Alloc["Allocate tiles per stage (MAT/LEFT/RIGHT/ACC/VEC)"]
Alloc --> LoopBlocks["Loop over tiles with block stride"]
LoopBlocks --> LoopK["Iterate K-dimension within tile"]
LoopK --> Load["Load tiles from global memory"]
Load --> Mov["Move tiles to appropriate buffers"]
Mov --> Compute{"First iteration?"}
Compute --> |Yes| Matmul["Tile matmul"]
Compute --> |No| MatmulAcc["Tile matmul-accumulate"]
Matmul --> Store["Store accumulator tile to global memory"]
MatmulAcc --> Store
Store --> Next["Next tile"]
Next --> LoopBlocks
LoopBlocks --> End(["End"])
```

**Section sources**
- [04_matmul_and_grouped_matmul.md: 22–54:22-54](file://tutorial/04_matmul_and_grouped_matmul.md#L22-L54)
- [kernel.py (grouped_matmul): 202–274:202-274](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L202-L274)

### PTO-DSL Keywords, Operators, and Syntax Constructs
- Sections
  - vector_section: For vectorized row-wise operations and data movement.
  - cube_section: For cube-shaped tile matmul pipelines.
- Tensor and view
  - as_tensor: Creates a tensor view with shape and strides.
  - slice_view: Extracts a sub-tensor view for a tile region.
- Tiles
  - alloc_tile: Allocates a tile buffer with shape, dtype, and memory space.
  - TileBufType: Declares tile type with memory space and optional config.
- Memory ops
  - load: Moves data from a slice view into a tile.
  - store: Writes a tile back to a slice view.
- Compute ops
  - matmul: Performs tile matrix multiplication.
  - matmul_acc: Performs accumulate-style tile matmul.
  - mov: Moves tiles between memory spaces (e.g., MAT to LEFT/RIGHT).
  - Vector ops: row_max, row_sum, exp, div, gather, etc. (via tile module).
- Control and synchronization
  - range: Iteration constructs for blocks and K-dimension.
  - cond: Branching based on condition.
  - record_event/wait_event: Explicit synchronization points in generated IR.

**Section sources**
- [03_your_first_kernel.md: 28–78:28-78](file://tutorial/03_your_first_kernel.md#L28-L78)
- [kernel.pto (grouped_matmul): 3–48:3-48](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto#L3-L48)

### Tile Dimension Specifications, Memory Layout Declarations, and Data Types
- Tile dimensions: Defined by shape tuples in TileBufType and SubTensorType. These specify rows, columns, and valid shapes for partial tiles.
- Memory spaces: Tiles declare memory_space attributes (e.g., MAT, LEFT, RIGHT, ACC, VEC) that map to backend buffer types and layouts.
- Data types: Scalar and tensor dtypes are declared via MLIR-like types (e.g., BF16Type, F32Type) and passed through pto types.
- Layouts and tiling: PTO-ISA IR shows detailed tile descriptors including block layout (e.g., row_major, col_major), stride layout, fractal parameters, and padding.

```mermaid
classDiagram
class TileBufType {
+shape
+dtype
+memory_space
+valid_shape
+config
}
class SubTensorType {
+shape
+dtype
}
class TensorType {
+rank
+dtype
}
TileBufType --> SubTensorType : "used in slice_view"
TileBufType --> TensorType : "maps to global tensor"
```

**Diagram sources**
- [kernel.py (grouped_matmul): 157–181:157-181](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L157-L181)
- [kernel.pto (grouped_matmul): 16–20:16-20](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto#L16-L20)

**Section sources**
- [kernel.py (grouped_matmul): 147–181:147-181](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L147-L181)
- [kernel.pto (grouped_matmul): 16–20:16-20](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto#L16-L20)

### Practical Examples: PTO-DSL Kernel Definitions
- Minimal vector kernel pattern
  - as_tensor -> slice_view -> alloc_tile -> load -> compute -> store
  - Demonstrated in the “your first kernel” tutorial.
- Grouped matmul (cube)
  - Uses cube_section, persistent-kernel traversal, and matmul/matmul_acc accumulation.
  - See the grouped_matmul kernel for block scheduling and K-dimension iteration.
- Flash attention score (staged)
  - Uses DenseAttentionPipelineWrapper to compose QK, softmax, and PV stages.
  - Softmax uses vector_section for row-wise operations.

**Section sources**
- [03_your_first_kernel.md: 13–46:13-46](file://tutorial/03_your_first_kernel.md#L13-L46)
- [kernel.py (grouped_matmul): 202–274:202-274](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L202-L274)
- [kernel.py (flash_attention_score): 35–36:35-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L35-L36)
- [common.py (attention): 146–218:146-218](file://python/pto_kernels/ops/attention/common.py#L146-L218)

### Relationship Between PTO-DSL and PTO-ISA Instructions
PTO-DSL constructs map to PTO-ISA operations in the generated IR:
- pto.make_tensor_view -> tensor view creation
- pto.slice_view -> partition view extraction
- pto.alloc_tile -> tile buffer allocation
- pto.tload/tstore -> tile load/store
- pto.tmatmul/pto.tmatmul.acc -> tile matmul and accumulate
- pto.tmov -> tile movement between memory spaces
- record_event/wait_event -> synchronization barriers

```mermaid
sequenceDiagram
participant DSL as "PTO-DSL"
participant IR as "PTO IR (.pto)"
participant ISA as "PTO-ISA"
DSL->>IR : emit section.cube/vector
DSL->>IR : emit alloc_tile/load/store/matmul/mov
IR->>ISA : lower to tile ops and sync
ISA-->>IR : enforce memory space and layout
```

**Diagram sources**
- [kernel.pto (grouped_matmul): 3–48:3-48](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto#L3-L48)

**Section sources**
- [kernel.pto (grouped_matmul): 3–48:3-48](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto#L3-L48)

### Common Patterns for Parallel Operations, Memory Access, and Synchronization
- Parallelism
  - Block-level parallelism: range(bid, total_tiles, num_blocks) distributes tiles across blocks.
  - Vector-level parallelism: vector_section for row-wise operations.
- Memory access
  - Persistent-kernel tiling: reuse tiles across K-dimension iterations with mov between MAT and LEFT/RIGHT.
  - Partition views: slice_view extracts sub-tensors for tiles.
- Synchronization
  - Implicit autosync insertion by PTOAS.
  - Explicit record_event/wait_event for precise control in generated IR.

**Section sources**
- [kernel.py (grouped_matmul): 237–274:237-274](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L237-L274)
- [kernel.pto (grouped_matmul): 27–47:27-47](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto#L27-L47)

### Compilation Targets and Hardware Mapping
- Compilation targets
  - PTO-DSL -> PTOAS -> PTO-ISA IR -> backend artifacts -> .so
- Hardware mapping
  - Memory spaces (MAT, LEFT, RIGHT, ACC, VEC) align with backend buffer types and register sets.
  - Tile descriptors encode block layout, stride layout, fractal, and padding to match backend tiling contracts.

**Section sources**
- [01_architecture_overview.md: 68–83:68-83](file://tutorial/01_architecture_overview.md#L68-L83)
- [kernel.pto (grouped_matmul): 16–20:16-20](file://bench/results/gmm/grouped_matmul/20260311T153351Z/kernel.pto#L16-L20)

## Dependency Analysis
PTO-DSL kernels depend on:
- ptodsl.jit and pto namespaces for DSL constructs
- pto_kernels.utils.tuning for tunable parameters
- pto_kernels.ops.attention.common for staged attention pipelines

```mermaid
graph LR
PTODSL["ptodsl (jit, pto, tile)"] --> GMM["grouped_matmul kernel.py"]
PTODSL --> ATT["flash_attention_score kernel.py"]
ATT --> COMMON["attention common.py"]
UTILS["pto_kernels.utils.tuning"] --> GMM
UTILS --> ATT
```

**Diagram sources**
- [kernel.py (grouped_matmul): 18–20:18-20](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L18-L20)
- [kernel.py (flash_attention_score): 13](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L13)
- [common.py (attention): 6](file://python/pto_kernels/ops/attention/common.py#L6)

**Section sources**
- [kernel.py (grouped_matmul): 18–20:18-20](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L18-L20)
- [kernel.py (flash_attention_score): 13](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L13)
- [common.py (attention): 6](file://python/pto_kernels/ops/attention/common.py#L6)

## Performance Considerations
- Tile sizing: balance arithmetic intensity and memory bandwidth; tune base_m/base_n/base_k to match problem size and backend constraints.
- Schedule: use block-stride loops and row-major traversal to improve locality and reduce synchronization.
- Pipeline: overlap loading, computation, and storing using matmul and matmul_acc to hide latency.
- Vectorization: leverage vector_section for row-wise reductions and elementwise ops to maximize throughput.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
- Compilation failures
  - PTOAS lowering blocked: indicates unsupported control flow or missing synchronization in sections.vector/cube.
  - Missing .cpp after .pto: check meta_data and memory space declarations.
- Runtime mismatches
  - Shape mismatch: verify slice_view sizes and tile shapes.
  - Incorrect memory space usage: ensure tiles are allocated in the intended memory space (MAT/LEFT/RIGHT/ACC/VEC).
- Synchronization issues
  - Use explicit record_event/wait_event in generated IR to debug ordering problems.

**Section sources**
- [01_architecture_overview.md: 62–67:62-67](file://tutorial/01_architecture_overview.md#L62-L67)

## Conclusion
PTO-DSL offers a powerful tile-centric model for designing high-performance kernels on Ascend NPUs. By composing sections, views, tiles, and operations, developers can express complex compute pipelines while adhering to PTO-ISA constraints. The provided examples and patterns demonstrate how to structure kernels for matmul, attention, and MoE workloads, and how to map DSL constructs to PTO-ISA instructions for optimal performance.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Appendix A: Example Workflows
- Minimal vector kernel: as_tensor -> slice_view -> alloc_tile -> load -> compute -> store
- Grouped matmul: cube_section with persistent-kernel traversal, matmul/matmul_acc accumulation, and store
- Staged attention: QK -> softmax -> PV using DenseAttentionPipelineWrapper

**Section sources**
- [03_your_first_kernel.md: 13–46:13-46](file://tutorial/03_your_first_kernel.md#L13-L46)
- [kernel.py (grouped_matmul): 202–274:202-274](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L202-L274)
- [kernel.py (flash_attention_score): 35–36:35-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L35-L36)
- [common.py (attention): 146–218:146-218](file://python/pto_kernels/ops/attention/common.py#L146-L218)