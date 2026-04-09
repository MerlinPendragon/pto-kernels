# API Reference and Utilities

<cite>
**Referenced Files in This Document**
- [__init__.py](file://python/pto_kernels/__init__.py)
- [benchmarking.py](file://python/pto_kernels/benchmarking.py)
- [config.py](file://python/pto_kernels/config.py)
- [registry.py](file://python/pto_kernels/registry.py)
- [utils/__init__.py](file://python/pto_kernels/utils/__init__.py)
- [utils/distributed.py](file://python/pto_kernels/utils/distributed.py)
- [utils/env.py](file://python/pto_kernels/utils/env.py)
- [utils/tuning.py](file://python/pto_kernels/utils/tuning.py)
- [utils/ops_transformer.py](file://python/pto_kernels/utils/ops_transformer.py)
- [bench/__init__.py](file://python/pto_kernels/bench/__init__.py)
- [bench/adapter_utils.py](file://python/pto_kernels/bench/adapter_utils.py)
- [bench/runner.py](file://python/pto_kernels/bench/runner.py)
- [bench/specs.py](file://python/pto_kernels/bench/specs.py)
- [ops/common.py](file://python/pto_kernels/ops/common.py)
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
This document provides a comprehensive API reference and utilities guide for the PTO Kernels Python interfaces and tooling. It covers:
- Kernel definitions and metadata helpers
- Parameter specifications and configuration options
- Utility functions for distributed computing, environment management, and tuning
- Benchmarking API including specification parsing, result reporting, and performance analysis
- Configuration management, environment variable handling, and system integration APIs
- Command-line tools and automation interfaces

The goal is to enable developers to integrate PTO Kernels into their workflows, configure environments, run benchmarks, and manage kernel inventories effectively.

## Project Structure
The Python package exposes entry points and utilities under the pto_kernels namespace. Key areas:
- Entry and extension detection
- Benchmarking utilities
- Configuration and inventory helpers
- Distributed execution helpers
- Environment detection and compatibility
- Tuning via environment variables
- Benchmark runner and spec loader
- Ops-transformer integration helpers
- Shared metadata for planned kernels

```mermaid
graph TB
subgraph "pto_kernels"
A["__init__.py"]
B["benchmarking.py"]
C["config.py"]
D["registry.py"]
E["utils/__init__.py"]
F["utils/distributed.py"]
G["utils/env.py"]
H["utils/tuning.py"]
I["utils/ops_transformer.py"]
J["bench/__init__.py"]
K["bench/adapter_utils.py"]
L["bench/runner.py"]
M["bench/specs.py"]
N["ops/common.py"]
end
A --> B
A --> C
A --> D
A --> E
E --> F
E --> G
E --> H
E --> I
J --> L
J --> M
J --> K
L --> M
L --> C
M --> C
D --> C
N --> C
```

**Diagram sources**
- [__init__.py:1-23](file://python/pto_kernels/__init__.py#L1-L23)
- [benchmarking.py:1-44](file://python/pto_kernels/benchmarking.py#L1-L44)
- [config.py:1-46](file://python/pto_kernels/config.py#L1-L46)
- [registry.py:1-69](file://python/pto_kernels/registry.py#L1-L69)
- [utils/__init__.py:1-26](file://python/pto_kernels/utils/__init__.py#L1-L26)
- [utils/distributed.py:1-182](file://python/pto_kernels/utils/distributed.py#L1-L182)
- [utils/env.py:1-163](file://python/pto_kernels/utils/env.py#L1-L163)
- [utils/tuning.py:1-30](file://python/pto_kernels/utils/tuning.py#L1-L30)
- [utils/ops_transformer.py:1-311](file://python/pto_kernels/utils/ops_transformer.py#L1-L311)
- [bench/__init__.py:1-7](file://python/pto_kernels/bench/__init__.py#L1-L7)
- [bench/adapter_utils.py:1-90](file://python/pto_kernels/bench/adapter_utils.py#L1-L90)
- [bench/runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [bench/specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [ops/common.py:1-37](file://python/pto_kernels/ops/common.py#L1-L37)

**Section sources**
- [__init__.py:1-23](file://python/pto_kernels/__init__.py#L1-L23)
- [bench/__init__.py:1-7](file://python/pto_kernels/bench/__init__.py#L1-L7)

## Core Components
- Entry and extension detection: Exposes availability of compiled extensions and optional benchmarking function.
- Benchmarking utilities: Provides a timing function for NPU workloads with warmup, iteration counts, aggregation, and unit conversion.
- Configuration and inventory: Resolves repository roots, loads manifests, and reads kernel inventory and gap board YAMLs.
- Distributed helpers: Launches local multi-rank jobs with environment setup, process group initialization, and per-rank reporting.
- Environment detection: Detects toolkit, device, and tool presence; parses device model; aggregates warnings.
- Tuning via environment variables: Validates and normalizes tunable integer parameters with bounds and allowed values.
- Benchmark runner and spec loader: Loads YAML specs, merges defaults, constructs typed specs, orchestrates adapter compilation and benchmarking, and writes reports.
- Ops-transformer integration: Inspects runtime state, prepares compatibility packages, discovers runfiles and vendor configs, and validates version info.
- Shared metadata for planned kernels: Generates standardized metadata for planned kernels.

**Section sources**
- [__init__.py:1-23](file://python/pto_kernels/__init__.py#L1-L23)
- [benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)
- [config.py:15-46](file://python/pto_kernels/config.py#L15-L46)
- [registry.py:18-69](file://python/pto_kernels/registry.py#L18-L69)
- [utils/distributed.py:87-179](file://python/pto_kernels/utils/distributed.py#L87-L179)
- [utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
- [utils/tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- [bench/runner.py:28-134](file://python/pto_kernels/bench/runner.py#L28-L134)
- [bench/specs.py:17-99](file://python/pto_kernels/bench/specs.py#L17-L99)
- [utils/ops_transformer.py:155-311](file://python/pto_kernels/utils/ops_transformer.py#L155-L311)
- [ops/common.py:18-37](file://python/pto_kernels/ops/common.py#L18-L37)

## Architecture Overview
The benchmarking pipeline integrates YAML specs, adapter modules, and the runner to produce structured reports. Distributed execution supports multi-NPU bring-up with per-rank reporting and timeouts.

```mermaid
sequenceDiagram
participant CLI as "CLI"
participant Runner as "BenchmarkRunner"
participant Spec as "Spec Loader"
participant Adapters as "Adapter Modules"
participant FS as "Filesystem"
CLI->>Runner : run(spec_path, dry_run, capture_msprof)
Runner->>Spec : load_spec(spec_path)
Spec-->>Runner : KernelBenchmarkSpec
Runner->>FS : create artifacts_dir and latest_dir
Runner->>Adapters : describe() for baseline and pto
Adapters-->>Runner : adapter summaries
alt not dry_run
Runner->>Adapters : compile_kernel() for baseline and pto
Adapters-->>Runner : compile reports
Runner->>Adapters : benchmark() for baseline and pto
Adapters-->>Runner : benchmark reports
end
Runner->>FS : write report.json and latest symlink
Runner-->>CLI : final report
```

**Diagram sources**
- [bench/runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)
- [bench/specs.py:66-99](file://python/pto_kernels/bench/specs.py#L66-L99)

## Detailed Component Analysis

### Benchmarking API
Provides a single function to time callable workloads on NPU with configurable warmup, iterations, aggregation, and units. Returns either a single aggregated time or per-iteration timings.

Key elements:
- Function signature and parameters
- Timing event creation and synchronization
- Optional cache flush for isolation
- Unit conversion and aggregation

```mermaid
flowchart TD
Start(["Call do_bench(fn, ...)"]) --> Warmup["Run warmup_iters times"]
Warmup --> Sync1["Synchronize NPU"]
Sync1 --> Flush{"flush_cache?"}
Flush --> |Yes| FillCache["Allocate and zero cache tensor"]
Flush --> |No| LoopStart["Loop over benchmark_iters"]
FillCache --> LoopStart
LoopStart --> RecordStart["Record start event"]
RecordStart --> RunFn["Execute fn()"]
RunFn --> RecordEnd["Record end event"]
RecordEnd --> NextIter{"More iterations?"}
NextIter --> |Yes| LoopStart
NextIter --> |No| Sync2["Synchronize NPU"]
Sync2 --> Convert["Convert elapsed times by unit"]
Convert --> Agg{"aggregation == 'mean'?"}
Agg --> |Yes| Mean["Return mean of times"]
Agg --> |No| List["Return list of times"]
```

**Diagram sources**
- [benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

**Section sources**
- [benchmarking.py:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)

### Configuration Management and Inventory
- repo_root(): Returns repository root path.
- manifest_path(): Returns manifest lock path.
- load_manifest(): Loads and validates manifest YAML.
- resolve_workspace_repo(name): Resolves external workspace repo path via manifest or defaults.
- load_inventory(), load_gap_board(): Load kernel inventory and gap board YAMLs.
- included_kernel_records(), kernel_counts(): Parse and summarize inventory entries.

```mermaid
flowchart TD
A["repo_root()"] --> B["MANIFEST_PATH"]
B --> C["load_manifest()"]
C --> D["resolve_workspace_repo(name)"]
D --> E{"path exists?"}
E --> |Yes| F["return resolved path"]
E --> |No| G["default external/src/name or sibling"]
G --> H{"exists?"}
H --> |Yes| F
H --> |No| I["return None"]
```

**Diagram sources**
- [config.py:15-46](file://python/pto_kernels/config.py#L15-L46)
- [registry.py:36-69](file://python/pto_kernels/registry.py#L36-L69)

**Section sources**
- [config.py:15-46](file://python/pto_kernels/config.py#L15-L46)
- [registry.py:18-69](file://python/pto_kernels/registry.py#L18-L69)

### Distributed Computing Utilities
Launches local multi-rank jobs with automatic port selection, environment variable setup, process group initialization, and per-rank JSON reporting. Supports timeouts and failure aggregation.

Key elements:
- Port picking and device mapping
- Environment propagation and device selection
- Process spawning and joining with timeout
- Per-rank report writing and validation
- Failure handling and partial progress reporting

```mermaid
sequenceDiagram
participant Host as "Host"
participant Launcher as "run_local_ranked_job"
participant Worker as "_spawn_worker"
participant Dist as "dist.init_process_group"
participant FS as "Output Dir"
Host->>Launcher : call with worker_fn, world_size, output_dir
Launcher->>Launcher : pick free port
loop for each rank
Launcher->>Worker : start process(rank, ...)
end
Worker->>Worker : set MASTER_ADDR/PORT, RANK/WORLD_SIZE, LOCAL_RANK
Worker->>Worker : set_device(rank) if npu
Worker->>Dist : initialize process group
Worker->>Worker : call worker_fn(rank, world_size, output_dir, device, ...)
Worker->>FS : write rank_<r>.json
Launcher->>Launcher : wait with timeout
alt timeout or missing report
Launcher-->>Host : blocked with partial reports
else success
Launcher-->>Host : ok with rank_reports
end
```

**Diagram sources**
- [utils/distributed.py:87-179](file://python/pto_kernels/utils/distributed.py#L87-L179)

**Section sources**
- [utils/distributed.py:18-179](file://python/pto_kernels/utils/distributed.py#L18-L179)

### Environment Management
Detects environment and tooling for Ascend NPU bring-up. Provides parsed device model, counts, toolkit metadata, and tool presence checks. Aggregates warnings for diagnostics.

Key elements:
- npu-smi invocation and model parsing
- Toolkit home discovery and version extraction
- Tool presence checks (ptoas, bisheng)
- Torch NPU availability detection
- Warning aggregation and structured output

```mermaid
flowchart TD
Start(["detect_env()"]) --> SMI["Run npu-smi info"]
SMI --> Parse["Parse model and count"]
Parse --> Map["Map model to targets"]
Map --> Toolkit["Find toolkit home"]
Toolkit --> Version["Read toolkit version"]
Version --> Tools["Check ptoas/bisheng on PATH"]
Tools --> Torch["Check torch_npu import"]
Torch --> Build["Build DetectedEnv with warnings"]
Build --> End(["Return DetectedEnv"])
```

**Diagram sources**
- [utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)

**Section sources**
- [utils/env.py:20-163](file://python/pto_kernels/utils/env.py#L20-L163)

### Tuning Operations
Provides a validated integer getter from environment variables with minimum bounds and optional discrete choices.

Key elements:
- Name lookup and default fallback
- Type coercion and validation
- Minimum bound enforcement
- Allowed values constraint
- Error messages for invalid inputs

**Section sources**
- [utils/tuning.py:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)

### Benchmark Runner and Specification Parsing
The runner orchestrates adapter modules to describe, compile, and benchmark kernels, then writes a consolidated report. Specs are loaded from YAML with defaults merged.

Key elements:
- Spec dataclasses: AdapterSpec, BenchSettings, CorrectnessSettings, KernelBenchmarkSpec
- Spec loading: load_spec() merges defaults and validates types
- Runner orchestration: describe, compile_kernel, benchmark per adapter
- Report generation: artifacts_dir, latest symlink, and JSON serialization

```mermaid
classDiagram
class AdapterSpec {
+string adapter
+string? kernel
+string? meta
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
+string[] shape_sets
}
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
+string[] notes
}
class BenchmarkRunner {
+Path results_dir
+Path generated_dir
+run(spec_path, dry_run, capture_msprof) dict
-_adapter_summary(adapter_path, spec) dict
-_call_adapter(adapter_path, method_name, spec, artifacts_dir) dict
-_refresh_latest_artifacts(source_dir, latest_dir) void
}
BenchmarkRunner --> KernelBenchmarkSpec : "loads"
KernelBenchmarkSpec --> AdapterSpec : "contains"
KernelBenchmarkSpec --> BenchSettings : "contains"
KernelBenchmarkSpec --> CorrectnessSettings : "contains"
```

**Diagram sources**
- [bench/specs.py:17-99](file://python/pto_kernels/bench/specs.py#L17-L99)
- [bench/runner.py:28-134](file://python/pto_kernels/bench/runner.py#L28-L134)

**Section sources**
- [bench/specs.py:17-99](file://python/pto_kernels/bench/specs.py#L17-L99)
- [bench/runner.py:28-134](file://python/pto_kernels/bench/runner.py#L28-L134)

### Ops-Transformer Integration
Inspects and prepares compatibility packages for ops-transformer bring-up. Discovers runfiles, vendor configurations, and version info; renders normalized version info; and reports runtime status.

Key elements:
- Seed ops list and required packages
- Compatibility package preparation and symlinking
- Version info rendering and normalization
- Runtime status dataclass with presence flags
- Vendor config discovery and uninstall script resolution

**Section sources**
- [utils/ops_transformer.py:15-311](file://python/pto_kernels/utils/ops_transformer.py#L15-L311)

### Shared Metadata for Planned Kernels
Generates standardized metadata for planned kernels, including checklist items and blockers.

**Section sources**
- [ops/common.py:18-37](file://python/pto_kernels/ops/common.py#L18-L37)

### Adapter Utilities
Provides shared helpers for dynamic module loading, adapter description, PTO kernel compilation, and temporary environment manipulation.

Key elements:
- Dynamic module loading from filesystem paths
- Baseline and PTO description builders
- PTO kernel compilation via JIT wrapper
- Temporary environment context manager

**Section sources**
- [bench/adapter_utils.py:12-90](file://python/pto_kernels/bench/adapter_utils.py#L12-L90)

## Dependency Analysis
High-level dependencies among core modules:

```mermaid
graph LR
Runner["bench/runner.py"] --> Specs["bench/specs.py"]
Runner --> Config["config.py"]
Runner --> AdapterUtils["bench/adapter_utils.py"]
Specs --> Config
Registry["registry.py"] --> Config
Env["utils/env.py"] --> Config
OpsTr["utils/ops_transformer.py"] --> Config
Tuning["utils/tuning.py"] --> UtilsInit["utils/__init__.py"]
Dist["utils/distributed.py"] --> UtilsInit
EnvMod["utils/env.py"] --> UtilsInit
OpsTr --> UtilsInit
BenchInit["bench/__init__.py"] --> Runner
BenchInit --> Specs
BenchInit --> AdapterUtils
Init["__init__.py"] --> BenchInit
Init --> Config
Init --> Registry
Init --> UtilsInit
```

**Diagram sources**
- [bench/runner.py:14-16](file://python/pto_kernels/bench/runner.py#L14-L16)
- [bench/specs.py:11](file://python/pto_kernels/bench/specs.py#L11)
- [bench/__init__.py:3-6](file://python/pto_kernels/bench/__init__.py#L3-L6)
- [__init__.py:8-22](file://python/pto_kernels/__init__.py#L8-L22)

**Section sources**
- [bench/runner.py:14-16](file://python/pto_kernels/bench/runner.py#L14-L16)
- [bench/specs.py:11](file://python/pto_kernels/bench/specs.py#L11)
- [bench/__init__.py:3-6](file://python/pto_kernels/bench/__init__.py#L3-L6)
- [__init__.py:8-22](file://python/pto_kernels/__init__.py#L8-L22)

## Performance Considerations
- Use appropriate warmup and repeat counts to reduce noise in do_bench.
- Prefer flushing cache only when necessary to avoid overhead.
- Aggregate timings using mean for stability; use per-iteration list for outlier inspection.
- For distributed runs, ensure sufficient local NPU count and monitor timeouts.
- Prepare compatibility packages once and reuse to minimize repeated symlink operations.

## Troubleshooting Guide
Common issues and remedies:
- Manifest or inventory YAML malformed: Ensure mappings and correct keys; validation raises explicit errors.
- Missing toolkit or tools: Use environment detection to diagnose toolkit home, version, and tool presence; address warnings.
- Distributed launch failures: Verify NPU count meets world_size; inspect per-rank reports for exceptions; adjust timeouts.
- PTO compilation failures: Confirm adapter exposes a JIT wrapper builder and that artifacts are produced; check environment during temporary_env blocks.
- Tuning parameter errors: Validate environment variable types and bounds; correct invalid values.

**Section sources**
- [config.py:23-28](file://python/pto_kernels/config.py#L23-L28)
- [registry.py:28-33](file://python/pto_kernels/registry.py#L28-L33)
- [utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
- [utils/distributed.py:97-103](file://python/pto_kernels/utils/distributed.py#L97-L103)
- [bench/adapter_utils.py:47-70](file://python/pto_kernels/bench/adapter_utils.py#L47-L70)
- [utils/tuning.py:15-29](file://python/pto_kernels/utils/tuning.py#L15-L29)

## Conclusion
The PTO Kernels Python APIs provide a cohesive framework for environment detection, kernel benchmarking, distributed execution, and system integration. By leveraging typed specs, adapter modules, and robust utilities, teams can streamline performance analysis, kernel porting, and bring-up workflows for Ascend NPU platforms.

## Appendices

### API Index
- Entry and extension detection
  - [__init__.py:1-23](file://python/pto_kernels/__init__.py#L1-L23)
- Benchmarking
  - [do_bench:8-44](file://python/pto_kernels/benchmarking.py#L8-L44)
- Configuration
  - [repo_root:15-16](file://python/pto_kernels/config.py#L15-L16)
  - [manifest_path:19-20](file://python/pto_kernels/config.py#L19-L20)
  - [load_manifest:23-28](file://python/pto_kernels/config.py#L23-L28)
  - [resolve_workspace_repo:31-45](file://python/pto_kernels/config.py#L31-L45)
- Inventory
  - [load_inventory:36-37](file://python/pto_kernels/registry.py#L36-L37)
  - [load_gap_board:40-41](file://python/pto_kernels/registry.py#L40-L41)
  - [included_kernel_records:44-58](file://python/pto_kernels/registry.py#L44-L58)
  - [kernel_counts:61-68](file://python/pto_kernels/registry.py#L61-L68)
- Distributed
  - [run_local_ranked_job:87-179](file://python/pto_kernels/utils/distributed.py#L87-L179)
- Environment
  - [DetectedEnv:20-36](file://python/pto_kernels/utils/env.py#L20-L36)
  - [detect_env:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
  - [parse_npu_smi_output:38-44](file://python/pto_kernels/utils/env.py#L38-L44)
- Tuning
  - [tuned_int:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30)
- Benchmark Runner
  - [BenchmarkRunner:28-134](file://python/pto_kernels/bench/runner.py#L28-L134)
  - [main:117-134](file://python/pto_kernels/bench/runner.py#L117-L134)
- Specs
  - [KernelBenchmarkSpec:40-52](file://python/pto_kernels/bench/specs.py#L40-L52)
  - [AdapterSpec:18-22](file://python/pto_kernels/bench/specs.py#L18-L22)
  - [BenchSettings:25-30](file://python/pto_kernels/bench/specs.py#L25-L30)
  - [CorrectnessSettings:33-37](file://python/pto_kernels/bench/specs.py#L33-L37)
  - [load_spec:66-99](file://python/pto_kernels/bench/specs.py#L66-L99)
  - [load_default_flags:62-64](file://python/pto_kernels/bench/specs.py#L62-L64)
- Ops-Transformer Integration
  - [OpsTransformerRuntimeStatus:208-235](file://python/pto_kernels/utils/ops_transformer.py#L208-L235)
  - [inspect_ops_transformer_runtime:237-299](file://python/pto_kernels/utils/ops_transformer.py#L237-L299)
  - [prepare_compat_package_path:161-205](file://python/pto_kernels/utils/ops_transformer.py#L161-L205)
  - [SEED_OPS:15-22](file://python/pto_kernels/utils/ops_transformer.py#L15-L22)
- Shared Metadata
  - [planned_meta:18-37](file://python/pto_kernels/ops/common.py#L18-L37)

### Practical Usage Patterns
- Environment diagnostics
  - Call [detect_env:118-163](file://python/pto_kernels/utils/env.py#L118-L163) and review warnings for toolkit and device readiness.
- Benchmark timing
  - Wrap workload in a callable and call [do_bench:8-44](file://python/pto_kernels/benchmarking.py#L8-L44) with desired warmup and repeat counts.
- Distributed bring-up
  - Implement a worker function returning a dict report and call [run_local_ranked_job:87-179](file://python/pto_kernels/utils/distributed.py#L87-L179) with world_size and output_dir.
- Spec-driven benchmarking
  - Load a spec via [load_spec:66-99](file://python/pto_kernels/bench/specs.py#L66-L99) and run [BenchmarkRunner.run:59-109](file://python/pto_kernels/bench/runner.py#L59-L109) to orchestrate adapters and produce a report.
- Tuning parameters
  - Use [tuned_int:8-30](file://python/pto_kernels/utils/tuning.py#L8-L30) to read environment-driven integers with validation.
- Inventory and counts
  - Use [included_kernel_records:44-58](file://python/pto_kernels/registry.py#L44-L58) and [kernel_counts:61-68](file://python/pto_kernels/registry.py#L61-L68) to track migration progress.