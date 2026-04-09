# Performance Measurement Methodology

<cite>
**Referenced Files in This Document**
- [benchmarking.py](file://python/pto_kernels/benchmarking.py)
- [runner.py](file://python/pto_kernels/bench/runner.py)
- [specs.py](file://python/pto_kernels/bench/specs.py)
- [canonical_compile_flags.yaml](file://bench/canonical_compile_flags.yaml)
- [grouped_matmul.yaml](file://bench/specs/gmm/grouped_matmul.yaml)
- [flash_attention_score.yaml](file://bench/specs/attention/flash_attention_score.yaml)
- [grouped_matmul.py (ops_transformer adapter)](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py)
- [grouped_matmul.py (ptodsl adapter)](file://bench/adapters/ptodsl/gmm/grouped_matmul.py)
- [runtime.py](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py)
- [kernel.py](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py)
- [adapter_utils.py](file://python/pto_kernels/bench/adapter_utils.py)
- [report.json](file://bench/results/gmm/grouped_matmul/20260311T151340Z/report.json)
- [measure_seed_parity.py](file://scripts/measure_seed_parity.py)
- [tune_seed_kernels.py](file://scripts/tune_seed_kernels.py)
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
This document describes the performance measurement methodology implemented in the repository. It covers the benchmarking framework, timing and aggregation strategies, YAML-based benchmark specifications, automated execution pipeline, result collection, and statistical analysis. It also details memory flushing, cache management, and NPU synchronization requirements, and provides practical examples and best practices for accurate performance evaluation on Ascend NPUs.

## Project Structure
The performance measurement system is organized around:
- A lightweight timing utility for microbenchmarks
- A YAML-driven benchmark specification loader
- An orchestrator that coordinates compilation and benchmarking across adapters
- Adapter modules that implement baseline and PTO-DSL kernels
- Runtime helpers and kernel sources for specific operations
- Scripts for parity measurement and tuning

```mermaid
graph TB
subgraph "Benchmark Orchestration"
Runner["BenchmarkRunner<br/>runner.py"]
SpecLoader["Spec Loader<br/>specs.py"]
YAML["YAML Specs<br/>*.yaml"]
Flags["Canonical Flags<br/>canonical_compile_flags.yaml"]
end
subgraph "Adapters"
OTF["Ops-Transformer Adapter<br/>ops_transformer/gmm/grouped_matmul.py"]
PTO["PTO-DSL Adapter<br/>ptodsl/gmm/grouped_matmul.py"]
end
subgraph "Kernel Runtime"
Runtime["Runtime Helpers<br/>ops/gmm/grouped_matmul/runtime.py"]
Kernel["PTO Kernel Source<br/>ops/gmm/grouped_matmul/kernel.py"]
end
subgraph "Timing & Utils"
Timing["do_bench<br/>benchmarking.py"]
Utils["Adapter Utils<br/>adapter_utils.py"]
end
YAML --> SpecLoader
Flags --> SpecLoader
SpecLoader --> Runner
Runner --> OTF
Runner --> PTO
OTF --> Runtime
PTO --> Runtime
PTO --> Kernel
OTF --> Timing
PTO --> Timing
Utils --> Runner
```

**Diagram sources**
- [runner.py:28-109](file://python/pto_kernels/bench/runner.py#L28-L109)
- [specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98)
- [grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)
- [grouped_matmul.py (ops_transformer adapter):47-124](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L47-L124)
- [grouped_matmul.py (ptodsl adapter):45-144](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L45-L144)
- [runtime.py:51-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L51-L104)
- [kernel.py:184-276](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L276)
- [benchmarking.py:8-43](file://python/pto_kernels/benchmarking.py#L8-L43)
- [adapter_utils.py:47-70](file://python/pto_kernels/bench/adapter_utils.py#L47-L70)

**Section sources**
- [runner.py:28-109](file://python/pto_kernels/bench/runner.py#L28-L109)
- [specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98)
- [grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)

## Core Components
- do_bench: A timing utility that supports warmup iterations, per-iteration event recording, optional cache flushing, and aggregation (mean or raw samples).
- BenchmarkRunner: Orchestrates spec loading, adapter invocation, and artifact generation, producing structured reports.
- Spec loader: Loads YAML specs and merges canonical defaults for device, bench, correctness, and compile settings.
- Adapters: Implement baseline and PTO-DSL benchmarking flows, including environment setup, warmup, synchronization, and timing.
- Runtime helpers: Provide deterministic input generation and reference computation for correctness checks.
- Scripts: Support parity measurement across multiple runs and environment configurations.

**Section sources**
- [benchmarking.py:8-43](file://python/pto_kernels/benchmarking.py#L8-L43)
- [runner.py:28-109](file://python/pto_kernels/bench/runner.py#L28-L109)
- [specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98)
- [adapter_utils.py:47-70](file://python/pto_kernels/bench/adapter_utils.py#L47-L70)

## Architecture Overview
The benchmarking pipeline executes as follows:
- Load spec from YAML and merge defaults
- Create artifacts directory timestamped under bench/results
- Invoke baseline adapter to compile and benchmark
- Invoke PTO-DSL adapter to compile and benchmark
- Aggregate results and write report.json

```mermaid
sequenceDiagram
participant CLI as "CLI"
participant Runner as "BenchmarkRunner"
participant Spec as "Spec Loader"
participant OTF as "Ops-Transformer Adapter"
participant PTO as "PTO-DSL Adapter"
CLI->>Runner : run(spec_path, dry_run, capture_msprof)
Runner->>Spec : load_spec(spec_path)
Spec-->>Runner : KernelBenchmarkSpec
Runner->>Runner : create artifacts_dir
Runner->>OTF : compile_kernel(...)
OTF-->>Runner : compile result
Runner->>OTF : benchmark(...)
OTF-->>Runner : baseline report
Runner->>PTO : compile_kernel(...)
PTO-->>Runner : compile result
Runner->>PTO : benchmark(...)
PTO-->>Runner : pto report
Runner->>Runner : write report.json
Runner-->>CLI : report
```

**Diagram sources**
- [runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)
- [specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98)
- [grouped_matmul.py (ops_transformer adapter):31-44](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L31-L44)
- [grouped_matmul.py (ptodsl adapter):29-30](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L29-L30)

## Detailed Component Analysis

### do_bench Function Implementation
The do_bench utility encapsulates a robust timing loop:
- Warmup iterations: Executes the target function without timing to prime caches and drivers
- Synchronization: Calls NPU synchronization after warmup and around each timed iteration
- Event-based timing: Uses NPU events to measure elapsed time per iteration
- Memory flushing: Optionally allocates and zeros a large tensor to flush caches
- Aggregation: Returns either mean of timings or the full list depending on configuration

```mermaid
flowchart TD
Start(["do_bench(fn, warmup, repeat, agg, unit, flush_cache)"]) --> Warmup["Run warmup_iters times<br/>fn()"]
Warmup --> Sync1["torch.npu.synchronize()"]
Sync1 --> LoopInit["Prepare start/end events"]
LoopInit --> Loop{"Repeat i = 1..repeat?"}
Loop --> |Yes| Flush{"flush_cache?"}
Flush --> |Yes| Zero["cache.zero_()"]
Flush --> |No| RecordStart["start_events[i].record()"]
Zero --> RecordStart
RecordStart --> CallFn["fn()"]
CallFn --> RecordEnd["end_events[i].record()"]
RecordEnd --> Loop
Loop --> |No| Sync2["torch.npu.synchronize()"]
Sync2 --> Convert["Convert to unit (factor)"]
Convert --> Agg{"aggregation == 'mean'?"}
Agg --> |Yes| Mean["Return mean of times"]
Agg --> |No| List["Return list of times"]
```

**Diagram sources**
- [benchmarking.py:8-43](file://python/pto_kernels/benchmarking.py#L8-L43)

**Section sources**
- [benchmarking.py:8-43](file://python/pto_kernels/benchmarking.py#L8-L43)

### Benchmark Specification System (YAML)
Specifications define kernel families, variants, device settings, and benchmarking parameters. The loader merges per-spec overrides with canonical defaults.

Key elements:
- Kernel identity: name, family, wave, inventory_ref, status
- Baseline vs PTO adapters: adapter paths and optional kernel/meta metadata
- Bench settings: warmup, repeat, statistic, parity_threshold
- Correctness settings: absolute and relative tolerances, shape sets
- Device: SoC, PTO/arch, NPU arch, toolkit version
- Notes: contextual remarks

```mermaid
classDiagram
class KernelBenchmarkSpec {
+string name
+string family
+string wave
+string inventory_ref
+string status
+AdapterSpec baseline
+AdapterSpec pto
+BenchSettings bench
+CorrectnessSettings correctness
+dict device
+list notes
}
class AdapterSpec {
+string adapter
+string kernel
+string meta
}
class BenchSettings {
+int warmup
+int repeat
+string statistic
+float parity_threshold
}
class CorrectnessSettings {
+float atol
+float rtol
+list shape_sets
}
KernelBenchmarkSpec --> AdapterSpec : "has baseline/pto"
KernelBenchmarkSpec --> BenchSettings : "uses"
KernelBenchmarkSpec --> CorrectnessSettings : "uses"
```

**Diagram sources**
- [specs.py:17-52](file://python/pto_kernels/bench/specs.py#L17-L52)

**Section sources**
- [specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98)
- [canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)
- [grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)

### Automated Execution Pipeline
The runner coordinates the end-to-end benchmarking workflow:
- Loads spec and creates timestamped artifacts directory
- Invokes adapter methods for compile and benchmark
- Captures msprof when requested
- Writes a consolidated report including bench and correctness settings, device info, and adapter summaries

```mermaid
sequenceDiagram
participant User as "User"
participant Runner as "BenchmarkRunner"
participant FS as "Filesystem"
participant OTF as "Baseline Adapter"
participant PTO as "PTO Adapter"
User->>Runner : run(spec, dry_run, capture_msprof)
Runner->>FS : mkdir artifacts_dir
Runner->>OTF : compile_kernel(repo_root, spec, artifacts_dir)
OTF-->>Runner : compile result
Runner->>PTO : compile_kernel(repo_root, spec, artifacts_dir)
PTO-->>Runner : compile result
Runner->>OTF : benchmark(repo_root, spec, artifacts_dir)
OTF-->>Runner : baseline report
Runner->>PTO : benchmark(repo_root, spec, artifacts_dir)
PTO-->>Runner : pto report
Runner->>FS : write report.json
Runner-->>User : report
```

**Diagram sources**
- [runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)

**Section sources**
- [runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)

### Adapter Implementations and Timing Strategies
- Ops-Transformer adapter:
  - Validates runtime availability
  - Performs warmup and synchronization
  - Measures wall-clock time per iteration using perf_counter
  - Aggregates timings via median/min/max
  - Computes correctness against a reference

- PTO-DSL adapter:
  - Builds JIT wrappers with environment-controlled parameters
  - Warms up and synchronizes around each timed call
  - Records timings and correctness metrics
  - Collects artifact paths for diagnostics

```mermaid
sequenceDiagram
participant Bench as "Benchmark Function"
participant Env as "Env Manager"
participant K as "Kernel Wrapper"
participant Dev as "NPU Device"
Bench->>Env : set variant env vars
Env-->>Bench : context applied
Bench->>Dev : synchronize()
loop repeat times
Bench->>Dev : synchronize()
Bench->>K : run(inputs)
K-->>Bench : output tensor
Bench->>Dev : synchronize()
end
Bench-->>Bench : compute timings and correctness
```

**Diagram sources**
- [grouped_matmul.py (ops_transformer adapter):47-87](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L47-L87)
- [grouped_matmul.py (ptodsl adapter):45-88](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L45-L88)

**Section sources**
- [grouped_matmul.py (ops_transformer adapter):47-124](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L47-L124)
- [grouped_matmul.py (ptodsl adapter):45-144](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L45-L144)

### Runtime Helpers and Kernel Sources
- Runtime helpers:
  - Define deterministic variants and shape summaries
  - Generate inputs on NPU with controlled seeds
  - Provide reference computations for correctness

- Kernel source:
  - Defines configuration parameters and validates divisibility
  - Builds tile schedules and JIT wrapper with sync insertion
  - Exposes a function that performs the computation

```mermaid
classDiagram
class DenseSingleWeightVariant {
+int batch
+int m
+int k
+int n
+int seed
+string input_dtype
+string output_dtype
+as_dict() dict
+label string
+shape_summary dict
}
class GroupedMatmulConfig {
+int m
+int k
+int n
+int base_m
+int base_n
+int base_k
+int max_block_dim
+k_iters() int
+m_tiles() int
+n_tiles() int
+total_tiles() int
+launch_block_dim() int
+validate() void
}
DenseSingleWeightVariant <.. GroupedMatmulConfig : "used by"
```

**Diagram sources**
- [runtime.py:11-44](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L11-L44)
- [kernel.py:26-66](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L26-L66)

**Section sources**
- [runtime.py:51-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L51-L104)
- [kernel.py:184-276](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L276)

### Result Collection and Statistical Analysis
- Reports include per-variant timings (median/min/max) and correctness metrics
- Scripts support repeated runs and parity calculations across variants
- Efficiency ratios and pass/fail criteria are derived from aggregated values

```mermaid
flowchart TD
A["Load report.json"] --> B["Extract variant_reports"]
B --> C{"Has variant_reports?"}
C --> |Yes| D["Compute per-variant stats"]
C --> |No| E["Fallback to single variant fields"]
D --> F["Aggregate across variants"]
E --> F
F --> G["Write parity/efficiency metrics"]
```

**Diagram sources**
- [report.json:1-63](file://bench/results/gmm/grouped_matmul/20260311T151340Z/report.json#L1-L63)
- [measure_seed_parity.py:114-162](file://scripts/measure_seed_parity.py#L114-L162)

**Section sources**
- [report.json:1-63](file://bench/results/gmm/grouped_matmul/20260311T151340Z/report.json#L1-L63)
- [measure_seed_parity.py:114-162](file://scripts/measure_seed_parity.py#L114-L162)

## Dependency Analysis
The following diagram shows key dependencies among components:

```mermaid
graph LR
Spec["specs.py"] --> Runner["runner.py"]
YAML["*.yaml"] --> Spec
Flags["canonical_compile_flags.yaml"] --> Spec
Runner --> OTF["ops_transformer adapter"]
Runner --> PTO["ptodsl adapter"]
OTF --> Runtime["runtime.py"]
PTO --> Runtime
PTO --> Kernel["kernel.py"]
OTF --> Timing["do_bench"]
PTO --> Timing
Runner --> Report["report.json"]
Scripts["measure_seed_parity.py"] --> Report
```

**Diagram sources**
- [specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98)
- [runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)
- [grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)
- [grouped_matmul.py (ops_transformer adapter):47-124](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L47-L124)
- [grouped_matmul.py (ptodsl adapter):45-144](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L45-L144)
- [runtime.py:51-104](file://python/pto_kernels/ops/gmm/grouped_matmul/runtime.py#L51-L104)
- [kernel.py:184-276](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L184-L276)
- [benchmarking.py:8-43](file://python/pto_kernels/benchmarking.py#L8-L43)
- [report.json:1-63](file://bench/results/gmm/grouped_matmul/20260311T151340Z/report.json#L1-L63)
- [measure_seed_parity.py:114-162](file://scripts/measure_seed_parity.py#L114-L162)

**Section sources**
- [specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98)
- [runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)

## Performance Considerations
- Warmup and synchronization:
  - Warmup iterations reduce cold-start effects and prime caches
  - Synchronization before and after timed sections ensures accurate measurements
- Timing mechanism:
  - Event-based timing minimizes overhead and aligns with NPU profiling
  - Wall-clock timing via perf_counter is used in adapters for comparison
- Aggregation:
  - Median is often preferred for robustness against outliers
  - Mean is available for parametric analysis when distributions are approximately normal
- Memory and cache:
  - Optional cache flushing reduces interference from prior allocations
- Hardware specifics:
  - Device settings (SoC, NPU arch, toolkit) influence achievable performance
  - Compile flags enable sync insertion and stack sizing for stability

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and remedies:
- Missing runtime entrypoints:
  - Baseline adapter may report blocked status if the NPU op is unavailable
- Compilation failures:
  - PTO-DSL compilation errors surface as blocked reports with reasons
- Environment mismatches:
  - Variant environment variables must match kernel expectations
- Incorrect shapes or divisibility:
  - Kernel config validation raises errors for incompatible dimensions
- Synchronization gaps:
  - Ensure synchronize calls surround timed regions in both adapters

**Section sources**
- [grouped_matmul.py (ops_transformer adapter):32-44](file://bench/adapters/ops_transformer/gmm/grouped_matmul.py#L32-L44)
- [grouped_matmul.py (ptodsl adapter):111-120](file://bench/adapters/ptodsl/gmm/grouped_matmul.py#L111-L120)
- [kernel.py:56-66](file://python/pto_kernels/ops/gmm/grouped_matmul/kernel.py#L56-L66)

## Conclusion
The repository provides a comprehensive, YAML-driven benchmarking framework with robust timing, synchronization, and reporting. The adapters isolate baseline and PTO-DSL execution, while the orchestrator standardizes artifact generation and result consolidation. By combining event-based timing, careful synchronization, and configurable aggregation, the system yields reliable performance insights suitable for kernel development and parity validation.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Practical Examples

- Example: Running a benchmark spec
  - Use the runner to execute a YAML spec and produce a timestamped report
  - Reference: [runner.py:117-129](file://python/pto_kernels/bench/runner.py#L117-L129)

- Example: Defining a benchmark spec
  - Create a YAML file specifying baseline and PTO adapters, bench settings, and correctness thresholds
  - Reference: [grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14), [flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)

- Example: Using canonical defaults
  - Merge per-spec overrides with canonical compile and bench flags
  - Reference: [specs.py:66-98](file://python/pto_kernels/bench/specs.py#L66-L98), [canonical_compile_flags.yaml:1-46](file://bench/canonical_compile_flags.yaml#L1-L46)

- Example: Interpreting results
  - Extract per-variant timings and correctness from the report
  - Reference: [report.json:1-63](file://bench/results/gmm/grouped_matmul/20260311T151340Z/report.json#L1-L63)

- Example: Measuring parity across runs
  - Aggregate multiple rounds and compute efficiency ratios
  - Reference: [measure_seed_parity.py:114-162](file://scripts/measure_seed_parity.py#L114-L162)

### Best Practices
- Prefer median aggregation for robustness; use mean for parametric tests
- Always synchronize around timed sections and warm up adequately
- Use cache flushing sparingly; reserve for controlled experiments
- Keep device and compiler flags consistent across runs
- Validate shapes and divisibility early to avoid runtime errors
- Capture msprof when diagnosing performance regressions

[No sources needed since this section provides general guidance]