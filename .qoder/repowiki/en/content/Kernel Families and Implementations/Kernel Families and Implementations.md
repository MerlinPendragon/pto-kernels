# Kernel Families and Implementations

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [python/pto_kernels/__init__.py](file://python/pto_kernels/__init__.py)
- [python/pto_kernels/registry.py](file://python/pto_kernels/registry.py)
- [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)
- [bench/kernel_inventory.yaml](file://bench/kernel_inventory.yaml)
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py)
- [python/pto_kernels/ops/attention/flash_attention_score/meta.py](file://python/pto_kernels/ops/attention/flash_attention_score/meta.py)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- [python/pto_kernels/ops/ffn/ffn/kernel.py](file://python/pto_kernels/ops/ffn/ffn/kernel.py)
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py)
- [python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py)
- [python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py](file://python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py)
- [python/pto_kernels/utils/tuning.py](file://python/pto_kernels/utils/tuning.py)
- [python/pto_kernels/utils/distributed.py](file://python/pto_kernels/utils/distributed.py)
- [python/pto_kernels/ops/common.py](file://python/pto_kernels/ops/common.py)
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
This document describes the kernel families and implementations currently present in the PTO Kernels repository, focusing on attention kernels (flash attention score, prompt attention, and sparse attention variants), grouped matrix multiplication (GMM) kernels (basic, add variants, and routing variants), feed-forward network (FFN) kernels (standard and Swin transformer variants), mixture-of-experts (MoE) kernels (token permutation, routing, and gating), multi-communication (MC2) kernels (all-gather, reduce-scatter, all-reduce), and posembdding kernels (rotary position embeddings). For each kernel family, we explain implementation details, configuration options, performance characteristics, and usage examples. We also compare against baseline PyTorch implementations and summarize performance benchmarking capabilities.

## Project Structure
The repository is organized around:
- Python bindings and utilities under python/pto_kernels
- Benchmarks and kernel inventory under bench
- C++ kernel sources under csrc
- Examples and tutorials under examples and tutorial

```mermaid
graph TB
A["Repository Root"] --> B["python/pto_kernels"]
A --> C["bench"]
A --> D["csrc"]
A --> E["examples"]
A --> F["tutorial"]
B --> B1["ops/* (kernel families)"]
B --> B2["utils/* (tuning, distributed)"]
B --> B3["benchmarking.py"]
B --> B4["registry.py"]
B --> B5["__init__.py"]
C --> C1["kernel_inventory.yaml"]
C --> C2["specs/* (yaml)"]
C --> C3["reports/* (parity, audits)"]
D --> D1["kernel_*.cpp"]
E --> E1["jit_cpp/*"]
F --> F1["*.md"]
```

**Section sources**
- [README.md:89-100](file://README.md#L89-L100)

## Core Components
- Kernel inventory and registry: Kernel inventory defines families, statuses, and paths; registry loads and exposes counts and records.
- Benchmarking utilities: Timing and synchronization helpers for NPU kernels.
- Tuning utilities: Environment-driven configuration for seed kernels.
- Distributed helpers: Local multi-rank orchestration for MC2-style kernels.

**Section sources**
- [python/pto_kernels/registry.py:18-68](file://python/pto_kernels/registry.py#L18-L68)
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)
- [python/pto_kernels/utils/tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- [python/pto_kernels/utils/distributed.py:87-178](file://python/pto_kernels/utils/distributed.py#L87-L178)

## Architecture Overview
The kernels are implemented as PTO-DSL JIT wrappers that generate PTOAS/PTO-ISA code for Ascend NPUs. Each kernel exposes a build_jit_wrapper function returning a callable wrapper that compiles and executes on the target device. Configuration is driven by environment variables via tuned_int, and benchmarking uses torch_npu events with optional cache flushing.

```mermaid
graph TB
subgraph "Host Runtime"
PY["Python Bindings<br/>python/pto_kernels/ops/*"]
TUNE["Tuning Utils<br/>utils/tuning.py"]
BENCH["Benchmarking<br/>benchmarking.py"]
DIST["Distributed Helpers<br/>utils/distributed.py"]
end
subgraph "PTO Compilation"
PTODSL["PTODSL JIT"]
PTOAS["PTOAS Backend"]
ISA["PTO-ISA IR"]
end
subgraph "Device"
NPU["Ascend NPU"]
end
PY --> PTODSL
TUNE --> PY
BENCH --> NPU
DIST --> NPU
PTODSL --> PTOAS --> ISA --> NPU
```

**Diagram sources**
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:35-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L35-L36)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-276](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L276)
- [python/pto_kernels/ops/ffn/ffn/kernel.py:35-36](file://python/pto_kernels/ops/ffn/ffn/kernel.py#L35-L36)
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:242-243](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L242-L243)
- [python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py:88-179](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py#L88-L179)
- [python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py:58-192](file://python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py#L58-L192)

## Detailed Component Analysis

### Attention Kernels
- Flash Attention Score (dense baseline): Staged pipeline with dense QK matmul, row-wise softmax, and dense PV matmul. Configuration includes sequence length, head dimension, block dimensions, and base tile sizes. The seed variant enforces a dense BNSD layout, FP16, and no masks or RoPE in this baseline.
- Prompt Attention: Present in inventory as prompt_flash_attention.
- Sparse Attention Variants: Present in inventory as sparse variants including sparse_flash_attention, nsa_* and kv_quant_sparse_flash_attention.

Implementation highlights:
- Configuration is environment-driven via tuned_int.
- Pipeline wrappers encapsulate dense attention stages.
- Meta definitions track blockers and seed variants.

Usage example paths:
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:17-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L36)
- [python/pto_kernels/ops/attention/flash_attention_score/meta.py:4-30](file://python/pto_kernels/ops/attention/flash_attention_score/meta.py#L4-L30)

Performance and comparisons:
- Baseline adapters and parity checks are tracked in inventory and reports.
- Benchmarking uses torch_npu events and optional cache flush.

**Section sources**
- [bench/kernel_inventory.yaml:62-87](file://bench/kernel_inventory.yaml#L62-L87)
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:17-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L36)
- [python/pto_kernels/ops/attention/flash_attention_score/meta.py:4-30](file://python/pto_kernels/ops/attention/flash_attention_score/meta.py#L4-L30)
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

#### Sequence Diagram: Flash Attention Score Pipeline
```mermaid
sequenceDiagram
participant Host as "Host"
participant Wrapper as "DenseAttentionPipelineWrapper"
participant JIT as "PTODSL JIT"
participant NPU as "NPU"
Host->>Wrapper : "build_jit_wrapper(output_dir)"
Wrapper->>JIT : "configure DenseAttentionConfig"
JIT-->>Wrapper : "compiled kernel"
Host->>Wrapper : "invoke with tensors"
Wrapper->>NPU : "launch staged pipeline"
NPU-->>Host : "results"
```

**Diagram sources**
- [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:17-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L36)

### GMM (Grouped Matmul) Kernels
- Basic grouped matmul: Follows ops-transformer tiling with baseM/baseN/baseK blocks, diagonal distribution, and cube pipeline shape. Validates divisibility and computes schedules for tile distribution.
- Add variants and routing variants: Present in inventory as grouped_matmul_add, grouped_matmul_finalize_routing, and others.

Implementation highlights:
- GroupedMatmulConfig encapsulates shapes and derived properties.
- Tile scheduling uses a threshold-based diagonal pattern.
- Memory spaces include MAT, LEFT, RIGHT, and ACC.

Usage example paths:
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:26-144](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L26-L144)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-276](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L276)

Performance and comparisons:
- Inventory lists variants including quantized and SwiGLU variants.
- Benchmark reports capture performance across variants.

**Section sources**
- [bench/kernel_inventory.yaml:26-31](file://bench/kernel_inventory.yaml#L26-L31)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:26-144](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L26-L144)
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-276](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L276)

#### Flowchart: Tile Scheduling in Grouped Matmul
```mermaid
flowchart TD
Start(["Start"]) --> Compute["Compute total tiles and thresholds"]
Compute --> LoopBlocks["For each logical block"]
LoopBlocks --> ThresholdCheck{"Threshold conditions met?"}
ThresholdCheck --> |Yes| AssignTile["Assign (m_idx, n_idx)"]
ThresholdCheck --> |No| Fallback["Fallback assignment"]
AssignTile --> Validate["Validate indices"]
Fallback --> Validate
Validate --> NextBlock["Next block or Done"]
NextBlock --> LoopBlocks
Validate --> End(["End"])
```

**Diagram sources**
- [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:80-120](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L80-L120)

### FFN (Feed-forward Networks) Kernels
- Standard FFN: Staged pipeline with two dense matmul layers and a vector ReLU in between. Configuration includes tokens, hidden dims, intermediates, and block dimensions for both stages.
- Swin Transformer variants: Present in inventory as swin_attention_ffn and related LN-QKV variants.

Implementation highlights:
- DenseReluFfnConfig drives configuration.
- Pipeline wrapper encapsulates the staged computation.

Usage example paths:
- [python/pto_kernels/ops/ffn/ffn/kernel.py:17-36](file://python/pto_kernels/ops/ffn/ffn/kernel.py#L17-L36)

Performance and comparisons:
- Inventory tracks Swin variants for attention and LN-QKV ops.
- Benchmarking supports measuring stage-wise performance.

**Section sources**
- [bench/kernel_inventory.yaml:32-35](file://bench/kernel_inventory.yaml#L32-L35)
- [python/pto_kernels/ops/ffn/ffn/kernel.py:17-36](file://python/pto_kernels/ops/ffn/ffn/kernel.py#L17-L36)

### MoE (Mixture of Experts) Kernels
- Token permutation (top-1): Phase-1 seed focuses on data movement using flattened gather maps. Includes a two-stage wrapper: permute tokens and copy indices.
- Routing and gating: Multiple variants present in inventory (moe_init_routing, moe_gating_top_k, moe_finalize_routing, etc.).

Implementation highlights:
- MoeTokenPermuteWrapper composes two JIT kernels.
- Indices are copied via a dedicated kernel.

Usage example paths:
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:206-243](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L206-L243)

Performance and comparisons:
- Inventory enumerates routing and gating kernels across waves/phases.
- Distributed helpers support multi-rank bring-up.

**Section sources**
- [bench/kernel_inventory.yaml:36-61](file://bench/kernel_inventory.yaml#L36-L61)
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:206-243](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L206-L243)
- [python/pto_kernels/utils/distributed.py:87-178](file://python/pto_kernels/utils/distributed.py#L87-L178)

#### Sequence Diagram: MoE Token Permute (Two-Stage)
```mermaid
sequenceDiagram
participant Host as "Host"
participant Wrapper as "MoeTokenPermuteWrapper"
participant Perm as "Perm Kernel"
participant Copy as "Copy Indices Kernel"
participant NPU as "NPU"
Host->>Wrapper : "build_jit_wrapper(output_dir)"
Wrapper->>Perm : "compile stage1_permute"
Wrapper->>Copy : "compile stage2_copy_indices"
Host->>Wrapper : "__call__(out_ptr, sorted_indices_out_ptr, tokens_ptr, indices_ptr, gather_ptr)"
Wrapper->>Perm : "permute(out_ptr, tokens_ptr, gather_ptr)"
Perm->>NPU : "launch"
Wrapper->>Copy : "copy(sorted_indices_out_ptr, indices_ptr)"
Copy->>NPU : "launch"
NPU-->>Host : "results"
```

**Diagram sources**
- [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:206-243](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L206-L243)

### MC2 (Multi-Communication) Kernels
- Reduce-scatter (local matmul): Phase-1 seed covers dense local matmul; collective all-reduce and chunking are handled by the benchmark harness to satisfy reduce-scatter semantics.
- All-gather and all-reduce variants: Present in inventory as all_gather_matmul, matmul_all_reduce, matmul_all_reduce_add_rms_norm, and grouped variants.

Implementation highlights:
- MatmulReduceScatterConfig includes world_size and rank_id.
- Local chunking and row-offset computation are explicit.

Usage example paths:
- [python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py:43-179](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py#L43-L179)

Performance and comparisons:
- Distributed orchestration via run_local_ranked_job.
- Inventory tracks MC2 kernels across waves/phases.

**Section sources**
- [bench/kernel_inventory.yaml:88-98](file://bench/kernel_inventory.yaml#L88-L98)
- [python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py:43-179](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py#L43-L179)
- [python/pto_kernels/utils/distributed.py:87-178](file://python/pto_kernels/utils/distributed.py#L87-L178)

#### Sequence Diagram: Matmul Reduce-Scatter (Local MM)
```mermaid
sequenceDiagram
participant Host as "Host"
participant Wrapper as "MatmulReduceScatter Config"
participant JIT as "PTODSL JIT"
participant NPU as "NPU"
Host->>Wrapper : "build_jit_wrapper(output_dir)"
Wrapper->>JIT : "configure world_size, rank_id, shapes"
JIT-->>Wrapper : "compiled kernel"
Host->>Wrapper : "invoke with x1, x2"
Wrapper->>NPU : "launch local matmul over chunks"
NPU-->>Host : "local_mm results"
```

**Diagram sources**
- [python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py:88-179](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py#L88-L179)

### Posembedding Kernels (Rotary Position Embedding)
- Apply Rotary Position Embedding: Flattened row-wise execution over contiguous chunks; applies rotation to full half-dimension tiles. Execution shape aligns with upstream ops-transformer kernel.

Implementation highlights:
- Fixed-size rows and half-dimension tiles.
- Vector section execution with per-chunk loading.

Usage example paths:
- [python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py:58-192](file://python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py#L58-L192)

Performance and comparisons:
- Inventory includes additional RoPE variants (dequant_rope, interleave_rope, etc.) across waves/phases.

**Section sources**
- [bench/kernel_inventory.yaml:17-25](file://bench/kernel_inventory.yaml#L17-L25)
- [python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py:58-192](file://python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py#L58-L192)

## Dependency Analysis
Kernel families depend on shared utilities:
- Tuning: Environment-driven configuration for shapes and block dimensions.
- Benchmarking: Timing and synchronization for performance measurement.
- Distributed: Multi-rank orchestration for MC2 kernels.
- Registry and inventory: Kernel catalog and status tracking.

```mermaid
graph LR
Tune["utils/tuning.py"] --> Att["ops/attention/*"]
Tune --> GMM["ops/gmm/*"]
Tune --> FFN["ops/ffn/*"]
Tune --> MoE["ops/moe/*"]
Tune --> MC2["ops/mc2/*"]
Tune --> RoPE["ops/posembedding/*"]
Bench["benchmarking.py"] --> Att
Bench --> GMM
Bench --> FFN
Bench --> MoE
Bench --> MC2
Bench --> RoPE
Dist["utils/distributed.py"] --> MC2
Reg["registry.py"] --> Inv["bench/kernel_inventory.yaml"]
Inv --> Att
Inv --> GMM
Inv --> FFN
Inv --> MoE
Inv --> MC2
Inv --> RoPE
```

**Diagram sources**
- [python/pto_kernels/utils/tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)
- [python/pto_kernels/utils/distributed.py:87-178](file://python/pto_kernels/utils/distributed.py#L87-L178)
- [python/pto_kernels/registry.py:36-68](file://python/pto_kernels/registry.py#L36-L68)
- [bench/kernel_inventory.yaml:17-98](file://bench/kernel_inventory.yaml#L17-L98)

**Section sources**
- [python/pto_kernels/utils/tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)
- [python/pto_kernels/utils/distributed.py:87-178](file://python/pto_kernels/utils/distributed.py#L87-L178)
- [python/pto_kernels/registry.py:36-68](file://python/pto_kernels/registry.py#L36-L68)
- [bench/kernel_inventory.yaml:17-98](file://bench/kernel_inventory.yaml#L17-L98)

## Performance Considerations
- Environment-driven tuning: Use PTO_* environment variables to adjust shapes and block dimensions for different workloads.
- Warmup and synchronization: do_bench flushes cache and synchronizes NPU events to obtain accurate timings.
- Multi-rank orchestration: run_local_ranked_job manages ranks and devices for MC2 kernels.
- Inventory parity and benchmarks: Kernel inventory and reports track parity and performance across variants.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
- Environment setup: Ensure torch-npu and Ascend toolkit are configured; use provided setup and bootstrap scripts.
- Device availability: run_local_ranked_job checks local NPU count and returns a blocked status if insufficient devices are present.
- Timeout handling: Distributed jobs enforce a configurable timeout; partial reports are saved on timeouts.
- Kernel build failures: Verify environment variables and ensure PTO-DSL/PTOAS toolchain is available.

**Section sources**
- [README.md:16-25](file://README.md#L16-L25)
- [python/pto_kernels/utils/distributed.py:87-178](file://python/pto_kernels/utils/distributed.py#L87-L178)

## Conclusion
This repository provides a comprehensive set of PTO-DSL kernels targeting Ascend NPUs, covering attention, GMM, FFN, MoE, MC2, and posembedding families. Kernels are configured via environment variables, compiled through PTODSL/PTOAS/PTO-ISA, and benchmarked with torch_npu timing. The kernel inventory catalogs variants and tracks parity and performance across waves and phases.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Appendix A: Kernel Inventory Highlights
- Attention: flash_attention_score, prompt_flash_attention, sparse variants.
- GMM: grouped_matmul, grouped_matmul_add, grouped_matmul_finalize_routing, SwiGLU and quant variants.
- FFN: ffn, swin_attention_ffn, LN-QKV variants.
- MoE: token permutation, init/gating/finalize routing variants.
- MC2: all_gather_matmul, matmul_all_reduce, matmul_reduce_scatter, grouped variants.
- Posembedding: apply_rotary_pos_emb and additional RoPE variants.

**Section sources**
- [bench/kernel_inventory.yaml:17-98](file://bench/kernel_inventory.yaml#L17-L98)

### Appendix B: Configuration Options Reference
- Tuning knobs: PTO_* environment variables drive shapes and block dimensions for each kernel family.
- Example paths:
  - [python/pto_kernels/utils/tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
  - [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:17-32](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L17-L32)
  - [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:133-144](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L133-L144)
  - [python/pto_kernels/ops/ffn/ffn/kernel.py:17-32](file://python/pto_kernels/ops/ffn/ffn/kernel.py#L17-L32)
  - [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:31-36](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L31-L36)
  - [python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py:43-54](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py#L43-L54)
  - [python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py:27-35](file://python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py#L27-L35)

### Appendix C: Usage Examples (Paths)
- Flash Attention Score:
  - [python/pto_kernels/ops/attention/flash_attention_score/kernel.py:35-36](file://python/pto_kernels/ops/attention/flash_attention_score/kernel.py#L35-L36)
- Grouped Matmul:
  - [python/pto_kernels/ops/gmm/grouped_matmul/kernel.py:184-276](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L276)
- FFN:
  - [python/pto_kernels/ops/ffn/ffn/kernel.py:35-36](file://python/pto_kernels/ops/ffn/ffn/kernel.py#L35-L36)
- MoE Token Permute:
  - [python/pto_kernels/ops/moe/moe_token_permute/kernel.py:242-243](file://python/pto_kernels/ops/moe/moe_token_permute/kernel.py#L242-L243)
- Matmul Reduce-Scatter:
  - [python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py:88-179](file://python/pto_kernels/ops/mc2/matmul_reduce_scatter/kernel.py#L88-L179)
- Apply Rotary Position Embedding:
  - [python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py:58-192](file://python/pto_kernels/ops/posembedding/apply_rotary_pos_emb/kernel.py#L58-L192)