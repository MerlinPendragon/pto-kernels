# Attention Kernels

<cite>
**Referenced Files in This Document**
- [kernel.py](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- [meta.py](file://python/pto_kernels/ops/attention/flash_attention_score/meta.py)
- [runtime.py](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py)
- [common.py](file://python/pto_kernels/ops/attention/common.py)
- [tuning.py](file://python/pto_kernels/utils/tuning.py)
- [flash_attention_score.yaml](file://bench/specs/attention/flash_attention_score.yaml)
- [flash_attention_score.py (ops_transformer)](file://bench/adapters/ops_transformer/attention/flash_attention_score.py)
- [flash_attention_score.py (ptodsl)](file://bench/adapters/ptodsl/attention/flash_attention_score.py)
- [report.json (20260406T194701Z)](file://bench/results/attention/flash_attention_score/20260406T194701Z/report.json)
- [05_attention_kernels.md](file://tutorial/05_attention_kernels.md)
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
This document focuses on the flash attention score kernel and related attention mechanisms in the repository. It explains the staged pipeline architecture, tiling strategies, memory optimization, and performance characteristics of the flash attention score kernel. It also covers input/output tensor layouts, configuration parameters, compilation flags, kernel selection logic, and practical guidance for performance tuning and troubleshooting.

## Project Structure
The attention kernel implementation is organized around a staged pipeline that separates the QK matmul, row-wise softmax, and PV matmul stages. The shared dense-attention building blocks are centralized in a common module, enabling reuse across different attention variants. Benchmarking adapters provide both PyTorch NPU baseline and PTO-DSL compiled kernel comparisons.

```mermaid
graph TB
subgraph "Flash Attention Score"
K["kernel.py<br/>Defines DenseAttentionConfig and builder"]
M["meta.py<br/>Kernel metadata and seed variant limits"]
R["runtime.py<br/>Input generation, reference computation, invocation"]
end
subgraph "Common Stages"
C["common.py<br/>DenseAttentionConfig, stage builders,<br/>DenseAttentionPipelineWrapper"]
end
subgraph "Benchmark Adapters"
OT["ops_transformer adapter<br/>flash_attention_score.py"]
PT["ptodsl adapter<br/>flash_attention_score.py"]
end
subgraph "Specs & Reports"
S["flash_attention_score.yaml"]
RP["report.json (20260406T194701Z)"]
end
K --> C
R --> K
R --> OT
R --> PT
OT --> RP
PT --> RP
S --> OT
S --> PT
```

**Diagram sources**
- [kernel.py:17-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L37)
- [meta.py:4-31](file://python/pto_kernels/ops/attention/flash_attention_score/meta.py#L4-L31)
- [runtime.py:139-157](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L139-L157)
- [common.py:146-371](file://python/pto_kernels/ops/attention/common.py#L146-L371)
- [flash_attention_score.py (ops_transformer):20-120](file://bench/adapters/ops_transformer/attention/flash_attention_score.py#L20-L120)
- [flash_attention_score.py (ptodsl):24-138](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L24-L138)
- [flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)
- [report.json (20260406T194701Z):1-811](file://bench/results/attention/flash_attention_score/20260406T194701Z/report.json#L1-L811)

**Section sources**
- [kernel.py:1-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L1-L37)
- [meta.py:1-31](file://python/pto_kernels/ops/attention/flash_attention_score/meta.py#L1-L31)
- [runtime.py:1-157](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L1-L157)
- [common.py:1-371](file://python/pto_kernels/ops/attention/common.py#L1-L371)
- [flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)
- [flash_attention_score.py (ops_transformer):1-120](file://bench/adapters/ops_transformer/attention/flash_attention_score.py#L1-L120)
- [flash_attention_score.py (ptodsl):1-138](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L1-L138)
- [report.json (20260406T194701Z):1-811](file://bench/results/attention/flash_attention_score/20260406T194701Z/report.json#L1-L811)

## Core Components
- DenseAttentionConfig: Encapsulates attention dimensions and tile bases for QK, softmax, and PV stages, plus validation rules ensuring divisibility constraints.
- Stage builders: QK matmul, row-wise softmax, and PV matmul are built as separate JIT-compiled stages with configurable block dimensions.
- Pipeline wrapper: Orchestrates the three-stage pipeline and exposes a callable interface for execution.
- Runtime helpers: Provide deterministic input generation, reference computation via PyTorch NPU fused attention, and invocation loops over batch/head axes.
- Tuning utilities: Environment-driven configuration for tile sizes and dimensions.

Key configuration parameters exposed by the kernel:
- seq_len, head_dim, scores_dim
- qk_base_m/n/k, qk_block_dim
- pv_base_m/n/k, pv_block_dim
- softmax_block_dim

These parameters are tunable via environment variables and validated for divisibility.

**Section sources**
- [common.py:13-50](file://python/pto_kernels/ops/attention/common.py#L13-L50)
- [common.py:146-371](file://python/pto_kernels/ops/attention/common.py#L146-L371)
- [kernel.py:17-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L37)
- [runtime.py:139-157](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L139-L157)
- [tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)

## Architecture Overview
The flash attention score kernel implements a classic staged attention pipeline:
1. QK matmul: Compute attention scores by multiplying query and key^T with blocked tiling.
2. Row-wise softmax: Numerically stable softmax per row using vectorized sections and block-dimensioned row processing.
3. PV matmul: Multiply scores with values to produce the output.

```mermaid
sequenceDiagram
participant Host as "Host Runtime"
participant Wrapper as "DenseAttentionPipelineWrapper"
participant QK as "QK Stage"
participant Softmax as "Row Softmax Stage"
participant PV as "PV Stage"
Host->>Wrapper : prepare inputs (query_pto, key_t, value, scores)
Wrapper->>QK : compute scores = QK^T
QK-->>Wrapper : scores buffer
Wrapper->>Softmax : row-wise softmax on scores
Softmax-->>Wrapper : softmax(scores)
Wrapper->>PV : multiply softmax(scores) with value
PV-->>Host : output
```

**Diagram sources**
- [common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)
- [runtime.py:139-157](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L139-L157)

## Detailed Component Analysis

### Flash Attention Score Kernel
- Purpose: Provides a staged, seed implementation of dense attention with BNSD layout and fp16 inputs.
- Configuration: Uses environment-driven tuning for tile sizes and dimensions.
- Builder: Returns a pipeline wrapper that compiles and orchestrates the three stages.

Implementation highlights:
- Environment variables drive tile sizes and dimensions.
- Validation ensures dimensions divide evenly by base tiles.
- The wrapper exposes a callable interface that executes QK, softmax, and PV in sequence.

**Section sources**
- [kernel.py:17-37](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L37)
- [tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- [common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)

### Meta and Seed Variant Limits
- Metadata defines kernel family, wave, and archetype.
- Seed variant specifies the dense BNSD layout, no masks/rope/dropout, sparse_mode=0, float16 only, and staged pipeline behavior.
- Benchmarks note pre-scaling of queries by 1/sqrt(head_dim) to match the scaled dot-product attention contract.

**Section sources**
- [meta.py:4-31](file://python/pto_kernels/ops/attention/flash_attention_score/meta.py#L4-L31)
- [flash_attention_score.yaml:6-16](file://bench/specs/attention/flash_attention_score.yaml#L6-L16)

### Runtime Inputs, Reference, and Invocation
- Input generation: Creates BNSD tensors with optional pre-scaling and device placement.
- Reference: Uses PyTorch NPU fused attention when shapes permit, otherwise CPU SDPA reference.
- Invocation loop: Iterates over batch and head dimensions to call the compiled pipeline wrapper.

**Section sources**
- [runtime.py:64-120](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L64-L120)
- [runtime.py:139-157](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L139-L157)

### Shared Dense-Attention Pipeline
- DenseAttentionConfig: Holds dimensions and validates divisibility.
- Stage builders:
  - QK: Blocked tiling over MxK and KxN with accumulation across K.
  - Softmax: Vectorized row-wise max/sum/exp/normalize per row.
  - PV: Blocked tiling over S1xS2 and S1xD with accumulation across scores dimension.
- Pipeline wrapper: Compiles and sequences the three stages, exposing a callable interface.

```mermaid
classDiagram
class DenseAttentionConfig {
+int seq_len
+int head_dim
+int scores_dim
+int qk_base_m
+int qk_base_n
+int qk_base_k
+int qk_block_dim
+int pv_base_m
+int pv_base_n
+int pv_base_k
+int pv_block_dim
+int softmax_block_dim
+qk_iters() int
+pv_iters() int
+validate() void
}
class DenseAttentionPipelineWrapper {
-config DenseAttentionConfig
-output_dir Path
-qk JITModule
-softmax JITModule
-pv JITModule
+library_path
+output_dir
+__call__(out_ptr, scores_ptr, query_ptr, key_t_ptr, value_ptr, stream_ptr)
}
DenseAttentionPipelineWrapper --> DenseAttentionConfig : "uses"
```

**Diagram sources**
- [common.py:13-50](file://python/pto_kernels/ops/attention/common.py#L13-L50)
- [common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)

**Section sources**
- [common.py:13-50](file://python/pto_kernels/ops/attention/common.py#L13-L50)
- [common.py:146-371](file://python/pto_kernels/ops/attention/common.py#L146-L371)

### Tiling Strategies and Memory Optimization
- Tile buffers:
  - MAT: Large tile buffers for loaded sub-matrices.
  - LEFT/RIGHT: Per-tile buffers for matmul operations.
  - VEC: Vector tile for row-wise softmax.
  - ACC: Accumulator tile for matmul results.
- Block dimensions:
  - QK/PV block_dim controls logical block count and distribution across cores.
  - Softmax block_dim controls number of rows processed per core.
- Ownership and slicing:
  - Row-major tile indices map logical blocks to spatial offsets.
  - Slice views target sub-tensors for each tile.

```mermaid
flowchart TD
Start(["Stage Entry"]) --> Alloc["Allocate tile buffers<br/>Q/K/P/V/ACC/ROW"]
Alloc --> Tiles["Compute total tiles<br/>M/N/K iterations"]
Tiles --> LoopBlocks["Iterate logical blocks"]
LoopBlocks --> Offsets["Compute m/n/k offsets"]
Offsets --> Load["Load tiles from global memory"]
Load --> Matmul["Matmul or Matmul-Acc"]
Matmul --> Store["Store accumulator to global memory"]
Store --> NextBlock["Next logical block"]
NextBlock --> |More| LoopBlocks
NextBlock --> End(["Stage Exit"])
```

**Diagram sources**
- [common.py:146-218](file://python/pto_kernels/ops/attention/common.py#L146-L218)
- [common.py:267-339](file://python/pto_kernels/ops/attention/common.py#L267-L339)

**Section sources**
- [common.py:60-143](file://python/pto_kernels/ops/attention/common.py#L60-L143)
- [common.py:146-218](file://python/pto_kernels/ops/attention/common.py#L146-L218)
- [common.py:221-264](file://python/pto_kernels/ops/attention/common.py#L221-L264)
- [common.py:267-339](file://python/pto_kernels/ops/attention/common.py#L267-L339)

### Softmax Numerical Stability
- Row-wise max subtraction to center logits before exp.
- Row-wise sum normalization to compute probabilities.
- Vectorized row tiles enable efficient per-row processing.

```mermaid
flowchart TD
S0(["Row View"]) --> S1["Load row tile"]
S1 --> S2["Compute row max"]
S2 --> S3["Subtract max from row"]
S3 --> S4["Exp of centered row"]
S4 --> S5["Compute row sum"]
S5 --> S6["Divide exp by sum"]
S6 --> S7["Store normalized row"]
```

**Diagram sources**
- [common.py:221-264](file://python/pto_kernels/ops/attention/common.py#L221-L264)

**Section sources**
- [common.py:221-264](file://python/pto_kernels/ops/attention/common.py#L221-L264)

### Tensor Layouts and Shapes
- Input layout: BNSD (Batch, Heads, SeqLen, HeadDim) for Q, K, V.
- Scores: [Batch, Heads, SeqLen, SeqLen].
- Output: [Batch, Heads, SeqLen, HeadDim].
- Reference contract: Scaled dot-product attention with dropout_p=0 and is_causal=False.

**Section sources**
- [runtime.py:34-42](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L34-L42)
- [runtime.py:64-77](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L64-L77)

### Compilation Flags and Kernel Selection
- Environment-driven tuning via tuned_int with valid value sets.
- PTO-DSL compilation produces per-stage artifacts (QK, Softmax, PV).
- Runtime selection:
  - Ops-transformer baseline uses torch_npu.npu_fusion_attention_v2.
  - PTO-DSL path compiles and runs the staged pipeline.

**Section sources**
- [tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- [flash_attention_score.py (ptodsl):32-45](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L32-L45)
- [flash_attention_score.py (ops_transformer):32-45](file://bench/adapters/ops_transformer/attention/flash_attention_score.py#L32-L45)

### Performance Characteristics and Benchmarks
- Baseline: torch_npu.npu_fusion_attention_v2 with BNSD layout and fp16.
- PTO-DSL: Staged pipeline with configurable tile sizes and block dimensions.
- Benchmarks include warmup, repeat counts, and correctness thresholds.

Example performance observations from the latest report:
- Baseline median timing across variants.
- PTO-DSL median timing across variants.
- Correctness metrics with absolute tolerance.

Note: The tutorial chapter highlights comparative performance ranges across attention kernels, emphasizing that different contracts and constraints yield significantly different difficulty and performance.

**Section sources**
- [report.json (20260406T194701Z):109-113](file://bench/results/attention/flash_attention_score/20260406T194701Z/report.json#L109-L113)
- [report.json (20260406T194701Z):543-547](file://bench/results/attention/flash_attention_score/20260406T194701Z/report.json#L543-L547)
- [05_attention_kernels.md:77-89](file://tutorial/05_attention_kernels.md#L77-L89)

## Dependency Analysis
The kernel depends on:
- PTO-DSL JIT constructs for staged compilation.
- Torch and Torch-NPU for reference and runtime execution.
- Environment variables for tuning.

```mermaid
graph LR
Env["Environment Variables"] --> Tuning["tuned_int()"]
Tuning --> Config["DenseAttentionConfig"]
Config --> Wrapper["DenseAttentionPipelineWrapper"]
Wrapper --> QK["QK Stage"]
Wrapper --> Softmax["Softmax Stage"]
Wrapper --> PV["PV Stage"]
Runtime["runtime.py"] --> Wrapper
Runtime --> Baseline["torch_npu.npu_fusion_attention_v2"]
```

**Diagram sources**
- [tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- [common.py:13-50](file://python/pto_kernels/ops/attention/common.py#L13-L50)
- [common.py:342-371](file://python/pto_kernels/ops/attention/common.py#L342-L371)
- [runtime.py:139-157](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L139-L157)

**Section sources**
- [tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- [common.py:13-50](file://python/pto_kernels/ops/attention/common.py#L13-L50)
- [runtime.py:139-157](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L139-L157)

## Performance Considerations
- Tile size selection:
  - qk_block_dim, pv_block_dim, softmax_block_dim influence occupancy and synchronization overhead.
  - Launch block dimensions are capped by total tiles to avoid oversubscription.
- Memory hierarchy:
  - MAT buffers maximize data reuse for large tiles.
  - LEFT/RIGHT buffers minimize reloads during matmul.
  - VEC buffers enable vectorized row-wise operations.
- Numerical stability:
  - Subtract row max before exp to prevent overflow.
  - Normalize by row sum to maintain probability constraints.
- Batch/head iteration:
  - Host loop iterates over batch and head dimensions to invoke the pipeline.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- Memory alignment and layout:
  - Ensure inputs are in BNSD layout and contiguous where required (e.g., key transpose).
  - Verify device placement and dtype (fp16) match the seed variant constraints.
- Dimension mismatches:
  - Confirm seq_len, head_dim, scores_dim divide evenly by base tile sizes.
  - Adjust PTO_ATTENTION_* environment variables to satisfy divisibility.
- Numerical instability:
  - Softmax uses row-wise max subtraction and sum normalization; verify head_dim scaling matches the reference.
- Large shapes and reference cost:
  - For very large shapes, the CPU reference may be too expensive; the runtime switches to NPU reference automatically when appropriate.
- Synchronization:
  - Ensure torch.npu.synchronize() is called around timing boundaries in benchmarks.

**Section sources**
- [common.py:36-49](file://python/pto_kernels/ops/attention/common.py#L36-L49)
- [runtime.py:80-84](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L80-L84)
- [runtime.py:116-120](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L116-L120)

## Conclusion
The flash attention score kernel demonstrates a modular, staged approach to attention computation with explicit tiling and memory optimization. Its design leverages shared dense-attention building blocks, environment-driven tuning, and robust runtime helpers for correctness and performance. Benchmarks show competitive performance against a strong baseline, while the seed variant constraints ensure reproducibility and controlled testing.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Implementation Examples and Usage
- Configure environment variables for tile sizes and dimensions before compiling the kernel.
- Build the pipeline wrapper and optionally trigger a build to emit artifacts.
- Prepare inputs using the provided runtime helpers and run either the baseline or PTO-DSL pipeline.

**Section sources**
- [flash_attention_score.py (ptodsl):54-66](file://bench/adapters/ptodsl/attention/flash_attention_score.py#L54-L66)
- [runtime.py:87-120](file://python/pto_kernels/ops/attention/flash_attention_score/runtime.py#L87-L120)