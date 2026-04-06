# Benchmarking and Performance Analysis

<cite>
**Referenced Files in This Document**
- [bench/kernel_inventory.yaml](file://bench/kernel_inventory.yaml)
- [bench/gap_board.yaml](file://bench/gap_board.yaml)
- [bench/canonical_compile_flags.yaml](file://bench/canonical_compile_flags.yaml)
- [bench/specs/gmm/grouped_matmul.yaml](file://bench/specs/gmm/grouped_matmul.yaml)
- [bench/specs/attention/flash_attention_score.yaml](file://bench/specs/attention/flash_attention_score.yaml)
- [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)
- [python/pto_kernels/bench/runner.py](file://python/pto_kernels/bench/runner.py)
- [python/pto_kernels/bench/specs.py](file://python/pto_kernels/bench/specs.py)
- [python/pto_kernels/bench/adapter_utils.py](file://python/pto_kernels/bench/adapter_utils.py)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py](file://bench/adapters/ptodsl/gmm/grouped_matmul.py)
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py)
- [scripts/measure_seed_parity.py](file://scripts/measure_seed_parity.py)
- [scripts/generate_inventory.py](file://scripts/generate_inventory.py)
- [python/pto_kernels/ops/gmm/grouped_matmul/runtime.py](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py)
- [tutorial/08_performance_guide.md](file://tutorial/08_performance_guide.md)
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
This document explains the PTO Kernels benchmarking and performance analysis framework. It covers the methodology for comparing PTO kernels against PyTorch/NPU baseline implementations, performance measurement techniques, regression tracking, parity validation, the YAML-based benchmark specification system, automated reporting, the kernel inventory and gap board systems, and practical guidance for optimization, memory usage, and hardware-specific considerations. It also provides examples of execution, result interpretation, and profiling techniques tailored for NPU kernels.

## Project Structure
The benchmarking system is organized around:
- YAML specifications that define per-kernel benchmarking intent and defaults
- Adapters that implement side-by-side baseline vs PTO execution
- A runner that orchestrates compilation and benchmarking, and produces structured reports
- Scripts that automate parity measurement and inventory generation
- Inventory and gap board YAMLs that track migration progress and blockers

```mermaid
graph TB
subgraph "Specifications"
SPEC_GMM["bench/specs/gmm/grouped_matmul.yaml"]
SPEC_ATT["bench/specs/attention/flash_attention_score.yaml"]
FLAGS["bench/canonical_compile_flags.yaml"]
end
subgraph "Runner"
RUNNER["python/pto_kernels/bench/runner.py"]
SPECS_MOD["python/pto_kernels/bench/specs.py"]
end
subgraph "Adapters"
AD_PTODSL["bench/adapters/ptodsl/gmm/grouped_matmul.py"]
AD_OPST["bench/adapters/ops_transformer/gmm/grouped_matmul.py"]
AD_UTILS["python/pto_kernels/bench/adapter_utils.py"]
end
subgraph "Runtime Helpers"
RT_GMM["python/pto_kernels/ops/gmm/grouped_matmul/runtime.py"]
end
subgraph "Automation"
MEASURE["scripts/measure_seed_parity.py"]
GEN_INV["scripts/generate_inventory.py"]
end
subgraph "Tracking"
INV["bench/kernel_inventory.yaml"]
GAP["bench/gap_board.yaml"]
end
SPEC_GMM --> RUNNER
SPEC_ATT --> RUNNER
FLAGS --> SPECS_MOD
RUNNER --> AD_PTODSL
RUNNER --> AD_OPST
AD_PTODSL --> AD_UTILS
AD_OPST --> AD_UTILS
AD_PTODSL --> RT_GMM
AD_OPST --> RT_GMM
MEASURE --> RUNNER
GEN_INV --> INV
INV --> GAP
```

**Diagram sources**
- [bench/specs/gmm/grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [bench/specs/attention/flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)
- [bench/canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)
- [python/pto_kernels/bench/runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [python/pto_kernels/bench/specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py:1-145](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L1-L145)
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py:1-125](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L1-L125)
- [python/pto_kernels/bench/adapter_utils.py:1-90](file://python/pto_kernels/bench/adapter_utils.py#L1-L90)
- [python/pto_kernels/ops/gmm/grouped_matmul/runtime.py:1-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L1-L104)
- [scripts/measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)
- [scripts/generate_inventory.py:1-63](file://scripts/generate_inventory.py#L1-L63)
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)

**Section sources**
- [bench/specs/gmm/grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [bench/specs/attention/flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)
- [bench/canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)
- [python/pto_kernels/bench/runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [python/pto_kernels/bench/specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py:1-145](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L1-L145)
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py:1-125](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L1-L125)
- [python/pto_kernels/bench/adapter_utils.py:1-90](file://python/pto_kernels/bench/adapter_utils.py#L1-L90)
- [python/pto_kernels/ops/gmm/grouped_matmul/runtime.py:1-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L1-L104)
- [scripts/measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)
- [scripts/generate_inventory.py:1-63](file://scripts/generate_inventory.py#L1-L63)
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)

## Core Components
- Benchmark specification loader: Loads per-kernel YAML specs and merges canonical defaults for device, bench, correctness, and compile flags.
- Benchmark runner: Orchestrates adapter invocation for baseline and PTO, compiles artifacts, runs benchmarks, and writes JSON reports.
- Adapters: Implement describe, compile_kernel, and benchmark for baseline (PyTorch/NPU) and PTO (PTODSL/PTOAS).
- Runtime helpers: Provide deterministic inputs, reference computation, and device selection for reproducible benchmarks.
- Automation scripts: Run repeated parity measurements across seed kernels and generate human-readable summaries.
- Inventory and gap board: Track kernel inclusion/exclusion, migration phases, and blockers affecting porting progress.

Key responsibilities:
- Consistent benchmarking protocol across kernels via YAML specs and shared defaults
- Side-by-side comparison of baseline and PTO with correctness checks and timing aggregation
- Automated reporting and parity summaries for regression tracking
- Migration visibility through inventory and gap board

**Section sources**
- [python/pto_kernels/bench/specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [python/pto_kernels/bench/runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [python/pto_kernels/bench/adapter_utils.py:1-90](file://python/pto_kernels/bench/adapter_utils.py#L1-L90)
- [python/pto_kernels/ops/gmm/grouped_matmul/runtime.py:1-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L1-L104)
- [scripts/measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)

## Architecture Overview
The benchmarking pipeline follows a specification-driven, adapter-based design. Each kernel’s spec defines baseline and PTO adapters, device settings, and benchmark parameters. The runner loads the spec, invokes adapters to compile and benchmark, aggregates results, and persists structured reports. Parity automation runs multiple rounds to compute robust statistics and publish summary reports.

```mermaid
sequenceDiagram
participant User as "User"
participant Spec as "KernelBenchmarkSpec"
participant Runner as "BenchmarkRunner"
participant Baseline as "Baseline Adapter"
participant PTO as "PTO Adapter"
participant Report as "Report JSON"
User->>Runner : run(spec_path, dry_run, capture_msprof)
Runner->>Spec : load_spec(spec_path)
Spec-->>Runner : KernelBenchmarkSpec
Runner->>Baseline : describe()/compile_kernel()/benchmark()
Runner->>PTO : describe()/compile_kernel()/benchmark()
Baseline-->>Runner : {status, timings, correctness}
PTO-->>Runner : {status, timings, correctness}
Runner->>Report : write report.json and latest symlink
Report-->>User : paths to report and latest
```

**Diagram sources**
- [python/pto_kernels/bench/specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98)
- [python/pto_kernels/bench/runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py:25-144](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L25-L144)
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py:20-124](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L20-L124)

## Detailed Component Analysis

### Benchmark Specification System (YAML)
- Purpose: Define kernel identity, family, wave, inventory reference, status, adapter paths, device, bench settings, correctness thresholds, and notes.
- Defaults: Canonical compile flags provide device, bench warmup/repeat/statistic, parity threshold, correctness tolerances, and compiler flags.
- Example specs:
  - Grouped matmul: links baseline and PTO adapters and references kernel/meta modules.
  - Flash attention score: includes a tighter correctness tolerance override.

```mermaid
flowchart TD
A["Load spec YAML"] --> B["Merge canonical defaults"]
B --> C["Build KernelBenchmarkSpec"]
C --> D["Baseline AdapterSpec"]
C --> E["PTO AdapterSpec"]
C --> F["BenchSettings (warmup, repeat, statistic, parity_threshold)"]
C --> G["CorrectnessSettings (atol, rtol, shape_sets)"]
C --> H["Device settings"]
```

**Diagram sources**
- [python/pto_kernels/bench/specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98)
- [bench/canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)
- [bench/specs/gmm/grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [bench/specs/attention/flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)

**Section sources**
- [python/pto_kernels/bench/specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [bench/canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)
- [bench/specs/gmm/grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [bench/specs/attention/flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)

### Benchmark Runner Orchestration
- Loads spec, creates timestamped artifacts directory, and prepares report metadata.
- Invokes baseline and PTO adapters for describe, compile_kernel, and benchmark.
- Writes report.json and maintains a latest symlink for convenience.
- Supports dry-run and optional msprof capture flag.

```mermaid
flowchart TD
Start(["run()"]) --> Load["load_spec()"]
Load --> Mkdir["create artifacts_dir"]
Mkdir --> Describe["adapter.describe()"]
Describe --> Compile["adapter.compile_kernel()"]
Compile --> Bench["adapter.benchmark()"]
Bench --> Write["write report.json and latest symlink"]
Write --> End(["return report"])
```

**Diagram sources**
- [python/pto_kernels/bench/runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)

**Section sources**
- [python/pto_kernels/bench/runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)

### Adapters: Baseline vs PTO
- Baseline adapter (ops-transformer):
  - Describes baseline availability and runtime entrypoint.
  - Reports whether the baseline is built-in or blocked.
  - Executes the baseline kernel multiple times, measures latency, and validates correctness against a reference.
- PTO adapter (ptodsl):
  - Uses runtime helpers to construct inputs and reference.
  - Iterates variants, JIT-compiles wrappers, executes kernel, measures latency, and validates correctness.

```mermaid
sequenceDiagram
participant Runner as "BenchmarkRunner"
participant Baseline as "Ops-Transformer Adapter"
participant PTO as "PTO-DSL Adapter"
participant Helper as "Runtime Helpers"
Runner->>Baseline : benchmark(repo_root, spec, artifacts_dir)
Baseline->>Helper : make inputs and reference
Baseline->>Baseline : warmup + repeat timing loop
Baseline-->>Runner : {status, timings_ms, correctness}
Runner->>PTO : benchmark(repo_root, spec, artifacts_dir)
PTO->>Helper : make inputs and reference
PTO->>PTO : warmup + repeat timing loop
PTO-->>Runner : {status, timings_ms, correctness}
```

**Diagram sources**
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py:47-124](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L47-L124)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py:45-144](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L45-L144)
- [python/pto_kernels/ops/gmm/grouped_matmul/runtime.py:51-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L51-L104)

**Section sources**
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py:1-125](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L1-L125)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py:1-145](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L1-L145)
- [python/pto_kernels/ops/gmm/grouped_matmul/runtime.py:1-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L1-L104)

### Performance Measurement and Timing Utilities
- Timing utility:
  - Provides a configurable warmup, repeat count, aggregation mode, and unit conversion.
  - Uses NPU events to measure elapsed time and optionally flush caches between runs.
- NPU synchronization ensures accurate wall-clock timing.

```mermaid
flowchart TD
W["Warmup iterations"] --> S["Synchronize NPU"]
S --> Loop["Repeat iterations"]
Loop --> T["Record start/end events"]
T --> Sync["Synchronize NPU"]
Sync --> Agg["Aggregate times (mean or list)"]
Agg --> U["Convert units"]
U --> R["Return measured time(s)"]
```

**Diagram sources**
- [python/pto_kernels/benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

**Section sources**
- [python/pto_kernels/benchmarking.py:1-44](file://python/pto_kernels/benchmarking.py#L1-L44)

### Parity Validation and Automated Reporting
- Repeated parity measurements:
  - Runs the same spec multiple times, aggregates median latencies per variant, and computes baseline/PTO ratios.
  - Produces JSON and Markdown summaries with latest symlinks for quick review.
- Variant alignment:
  - Matches baseline and PTO variants by variant keys to compute paired ratios.

```mermaid
flowchart TD
Start(["measure_seed_parity"]) --> Rounds["Run rounds of benchmark"]
Rounds --> Extract["Extract variant reports"]
Extract --> Aggregate["Compute medians per variant"]
Aggregate --> Ratios["Compute baseline/pto percentages"]
Ratios --> Summarize["Write JSON and Markdown reports"]
Summarize --> Latest["Update latest symlinks"]
Latest --> End(["Done"])
```

**Diagram sources**
- [scripts/measure_seed_parity.py:104-240](file://scripts/measure_seed_parity.py#L104-L240)

**Section sources**
- [scripts/measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)

### Kernel Inventory and Gap Board
- Kernel inventory:
  - Lists included kernels, excluded categories (AI CPU scheduler ops, A3-only MC2 ops), and default checklist items.
  - Tracks wave, phase, status, and ops-transformer path for each kernel.
- Gap board:
  - Documents open/mitigated/resolved gaps across PTODSL, PTOAS, pto-isa, and ops-transformer components.
  - Identifies blocking kernels for each gap category to guide prioritization.

```mermaid
graph LR
INV["kernel_inventory.yaml"] --> |includes/excludes| INV2["Included kernels"]
INV --> |default_checklist| CL["Default checklist"]
GAP["gap_board.yaml"] --> |blocks| BLK["Blocking kernels"]
INV2 --> GAP
```

**Diagram sources**
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)

**Section sources**
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)

### Practical Examples

- Running a single kernel benchmark:
  - Use the runner CLI with a spec path to produce a timestamped report and a latest symlink.
  - Example invocation path: [python/pto_kernels/bench/runner.py:117-134](file://python/pto_kernels/bench/runner.py#L117-L134)

- Running parity across seed kernels:
  - Use the parity script to run multiple rounds and generate aggregated reports.
  - Example invocation path: [scripts/measure_seed_parity.py:104-245](file://scripts/measure_seed_parity.py#L104-L245)

- Interpreting results:
  - Review report.json for per-adapter status, timings, and correctness.
  - Use parity summaries for ratio comparisons and regression tracking.
  - Reference tutorial guidance for interpreting ratios and statuses.
  - Example guidance path: [tutorial/08_performance_guide.md:1-142](file://tutorial/08_performance_guide.md#L1-L142)

**Section sources**
- [python/pto_kernels/bench/runner.py:117-134](file://python/pto_kernels/bench/runner.py#L117-L134)
- [scripts/measure_seed_parity.py:104-245](file://scripts/measure_seed_parity.py#L104-L245)
- [tutorial/08_performance_guide.md:1-142](file://tutorial/08_performance_guide.md#L1-L142)

## Dependency Analysis
- Runner depends on spec loader and adapters to execute side-by-side benchmarks.
- Adapters depend on runtime helpers for deterministic inputs and references.
- Parity script depends on runner and report parsing to aggregate results.
- Inventory and gap board inform which kernels are in scope and what blockers exist.

```mermaid
graph TB
RUN["runner.py"] --> SPECS["specs.py"]
RUN --> AD_PTODSL["adapters/ptodsl/*"]
RUN --> AD_OPST["adapters/ops_transformer/*"]
AD_PTODSL --> RT["ops/*/runtime.py"]
AD_OPST --> RT
MEASURE["scripts/measure_seed_parity.py"] --> RUN
INV["bench/kernel_inventory.yaml"] --> GAP["bench/gap_board.yaml"]
```

**Diagram sources**
- [python/pto_kernels/bench/runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [python/pto_kernels/bench/specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py:1-145](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L1-L145)
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py:1-125](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L1-L125)
- [python/pto_kernels/ops/gmm/grouped_matmul/runtime.py:1-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L1-L104)
- [scripts/measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)

**Section sources**
- [python/pto_kernels/bench/runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [python/pto_kernels/bench/specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py:1-145](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L1-L145)
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py:1-125](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L1-L125)
- [python/pto_kernels/ops/gmm/grouped_matmul/runtime.py:1-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L1-L104)
- [scripts/measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)

## Performance Considerations
- Warmup and repeat counts:
  - Warmup stabilizes caches and driver state; repeat enables robust statistics.
  - Adjust via spec or canonical defaults.
- Aggregation and units:
  - Median is commonly used for robust latency estimates; mean is also supported.
  - Unit conversion ensures consistent reporting across microsecond/nanosecond scales.
- Correctness thresholds:
  - Absolute and relative tolerances define pass/fail criteria; tighten for sensitive kernels.
- Memory usage patterns:
  - Inputs and references are allocated on NPU; consider device memory limits and reuse strategies.
- Hardware-specific considerations:
  - Device settings (SOC, PTO arch, NPU arch, toolkit version) influence compilation and runtime behavior.
  - Compiler flags impact codegen quality and stack sizing; ensure flags match target platform.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and remedies:
- Adapter blocked:
  - Baseline blocked: baseline entrypoint unavailable or environment mismatch.
  - PTO blocked: missing JIT wrapper, unsupported variant, or compilation failure.
- Variants mismatch:
  - Ensure variant sets align between baseline and PTO adapters; mismatches prevent paired ratio computation.
- Environment blockers:
  - Use gap board to identify component-level blockers (PTODSL, PTOAS, pto-isa, ops-transformer).
- Inventory discrepancies:
  - Verify kernel inclusion/exclusion and ops-transformer path mapping.

**Section sources**
- [bench/adapters/ops_transformer/gmm/grouped_matmul.py:31-44](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L31-L44)
- [bench/adapters/ptodsl/gmm/grouped_matmul.py:111-120](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L111-L120)
- [bench/gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)

## Conclusion
The PTO Kernels benchmarking framework provides a standardized, specification-driven approach to side-by-side performance evaluation of PTO versus PyTorch/NPU baselines. Through YAML specs, adapters, and runners, it enables reproducible measurements, automated parity reporting, and migration tracking via inventory and gap boards. By following the documented methodology and leveraging the provided scripts and utilities, teams can maintain performance regressions, validate parity, and drive kernel optimization effectively on NPU platforms.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Best Practices for Benchmark Execution
- Use canonical defaults for device and bench settings to ensure comparability.
- Align variant sets between baseline and PTO to enable meaningful ratios.
- Perform adequate warmup and repeat counts; prefer median for robustness.
- Tighten correctness tolerances for numerically sensitive kernels.
- Keep reports organized by timestamp and maintain latest symlinks for quick access.

**Section sources**
- [bench/canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)
- [scripts/measure_seed_parity.py:104-245](file://scripts/measure_seed_parity.py#L104-L245)

### Statistical Significance and Profiling Techniques
- Statistical significance:
  - Increase repeat count for noisy kernels; use multiple rounds and median aggregation.
  - Track variance across rounds to assess stability.
- Profiling:
  - Enable msprof capture during runs when supported by the environment.
  - Inspect variant-level breakdowns to identify hotspots and regressions.

**Section sources**
- [python/pto_kernels/bench/runner.py:64-65](file://python/pto_kernels/bench/runner.py#L64-L65)
- [scripts/measure_seed_parity.py:104-245](file://scripts/measure_seed_parity.py#L104-L245)

### Kernel Inventory and Gap Board Usage
- Inventory:
  - Use to confirm inclusion/exclusion and track migration phases.
- Gap board:
  - Prioritize gaps by component and blocking kernels to focus optimization efforts.

**Section sources**
- [bench/kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [bench/gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)