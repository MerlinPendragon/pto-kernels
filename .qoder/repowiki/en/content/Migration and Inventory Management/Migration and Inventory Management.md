# Migration and Inventory Management

<cite>
**Referenced Files in This Document**
- [kernel_inventory.yaml](file://bench/kernel_inventory.yaml)
- [gap_board.yaml](file://bench/gap_board.yaml)
- [phase1_seed_kernels.md](file://checklists/phase1_seed_kernels.md)
- [910b_ai_core_migration.md](file://checklists/910b_ai_core_migration.md)
- [registry.py](file://python/pto_kernels/registry.py)
- [generate_inventory.py](file://scripts/generate_inventory.py)
- [audit_phase1_seeds.py](file://scripts/audit_phase1_seeds.py)
- [measure_seed_parity.py](file://scripts/measure_seed_parity.py)
- [runner.py](file://python/pto_kernels/bench/runner.py)
- [specs.py](file://python/pto_kernels/bench/specs.py)
- [benchmarking.py](file://python/pto_kernels/benchmarking.py)
- [pto_910b_migration.md](file://docs/pto_910b_migration.md)
- [kernel_parity_latest.md](file://bench/reports/kernel_parity_latest.md)
- [phase1_seed_audit.md](file://bench/reports/phase1_seed_audit.md)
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
This document explains the migration and inventory management workflow for moving ops-transformer kernels to PTO-DSL on Ascend 910B. It covers the kernel registry system, gap analysis, status reporting, migration checklists, seed kernel identification, phase-based strategies, and the gap board. It also documents the inventory management workflow, kernel categorization, priority assignment, and progress monitoring. Finally, it describes the 910B bring-up migration process, practical planning and execution examples, and validation strategies.

## Project Structure
The repository organizes migration assets around three pillars:
- Inventory and gap tracking: YAML manifests in bench/
- Execution and reporting: Python benchmarking harness and scripts
- Planning and checklists: markdown checklists and documentation

```mermaid
graph TB
subgraph "Inventory and Planning"
INV["bench/kernel_inventory.yaml"]
GAP["bench/gap_board.yaml"]
CL1["checklists/phase1_seed_kernels.md"]
CL2["checklists/910b_ai_core_migration.md"]
DOC["docs/pto_910b_migration.md"]
end
subgraph "Execution and Reporting"
RUN["python/pto_kernels/bench/runner.py"]
SPEC["python/pto_kernels/bench/specs.py"]
BENCH["python/pto_kernels/benchmarking.py"]
AUDIT["scripts/audit_phase1_seeds.py"]
PARITY["scripts/measure_seed_parity.py"]
GENINV["scripts/generate_inventory.py"]
end
subgraph "Registry"
REG["python/pto_kernels/registry.py"]
end
INV --> REG
GAP --> REG
CL1 --> AUDIT
CL2 --> AUDIT
DOC --> RUN
SPEC --> RUN
RUN --> AUDIT
RUN --> PARITY
GENINV --> INV
```

**Diagram sources**
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)
- [phase1_seed_kernels.md:1-37](file://checklists/phase1_seed_kernels.md#L1-L37)
- [910b_ai_core_migration.md:1-98](file://checklists/910b_ai_core_migration.md#L1-L98)
- [pto_910b_migration.md:1-340](file://docs/pto_910b_migration.md#L1-L340)
- [runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [benchmarking.py:1-44](file://python/pto_kernels/benchmarking.py#L1-L44)
- [audit_phase1_seeds.py:1-122](file://scripts/audit_phase1_seeds.py#L1-L122)
- [measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)
- [generate_inventory.py:1-63](file://scripts/generate_inventory.py#L1-L63)
- [registry.py:1-69](file://python/pto_kernels/registry.py#L1-L69)

**Section sources**
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)
- [phase1_seed_kernels.md:1-37](file://checklists/phase1_seed_kernels.md#L1-L37)
- [910b_ai_core_migration.md:1-98](file://checklists/910b_ai_core_migration.md#L1-L98)
- [pto_910b_migration.md:1-340](file://docs/pto_910b_migration.md#L1-L340)

## Core Components
- Kernel inventory and gap board: Centralized YAML manifests that define included/excluded kernels, waves, phases, statuses, and blockers.
- Registry: Loads and parses inventory and gap board into structured records and counts.
- Benchmarking runner: Orchestrates side-by-side baseline vs PTO runs, compiles adapters, benchmarks, and writes reports.
- Scripts: Generate inventory from ops-transformer, audit phase-1 seeds, and measure parity across variants.

Key responsibilities:
- Inventory: Track kernel families, waves, phases, statuses, and ops-transformer paths.
- Gap Board: Track component-level blockers and their impact on specific kernels.
- Runner: Standardize benchmarking, correctness, and timing collection.
- Scripts: Automate generation, auditing, and parity measurement.

**Section sources**
- [registry.py:1-69](file://python/pto_kernels/registry.py#L1-L69)
- [runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [benchmarking.py:1-44](file://python/pto_kernels/benchmarking.py#L1-L44)
- [generate_inventory.py:1-63](file://scripts/generate_inventory.py#L1-L63)
- [audit_phase1_seeds.py:1-122](file://scripts/audit_phase1_seeds.py#L1-L122)
- [measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)

## Architecture Overview
The migration workflow integrates planning, execution, and reporting:

```mermaid
sequenceDiagram
participant Planner as "Planner"
participant Inventory as "Kernel Inventory"
participant GapBoard as "Gap Board"
participant Spec as "Benchmark Spec"
participant Runner as "BenchmarkRunner"
participant Baseline as "Baseline Adapter"
participant PTO as "PTO Adapter"
participant Auditor as "Audit Script"
participant Parity as "Parity Script"
Planner->>Inventory : Load included kernels and counts
Planner->>GapBoard : Review blockers and wave priorities
Planner->>Spec : Create spec per kernel with canonical flags
Spec->>Runner : Initialize runner with spec
Runner->>Baseline : compile_kernel()
Runner->>PTO : compile_kernel()
Runner->>Baseline : benchmark()
Runner->>PTO : benchmark()
Runner-->>Planner : Write report.json and latest artifacts
Planner->>Auditor : Run phase-1 audit
Auditor-->>Planner : Aggregate seed audit
Planner->>Parity : Measure parity across variants
Parity-->>Planner : Generate parity summary
```

**Diagram sources**
- [registry.py:36-68](file://python/pto_kernels/registry.py#L36-L68)
- [specs.py:66-99](file://python/pto_kernels/bench/specs.py#L66-L99)
- [runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)
- [audit_phase1_seeds.py:100-117](file://scripts/audit_phase1_seeds.py#L100-L117)
- [measure_seed_parity.py:104-240](file://scripts/measure_seed_parity.py#L104-L240)

## Detailed Component Analysis

### Kernel Registry System
The registry loads inventory and gap board YAML files and exposes typed records and counts. It supports:
- Loading inventory and gap board
- Converting included entries to KernelRecord objects
- Counting included, excluded AI CPU, excluded A3-only, and seed kernels

```mermaid
classDiagram
class KernelRecord {
+string name
+string family
+string wave
+string phase
+string status
+string ops_transformer_path
}
class Registry {
+load_inventory() dict
+load_gap_board() dict
+included_kernel_records() KernelRecord[]
+kernel_counts() dict
}
Registry --> KernelRecord : "creates"
```

**Diagram sources**
- [registry.py:18-68](file://python/pto_kernels/registry.py#L18-L68)

**Section sources**
- [registry.py:1-69](file://python/pto_kernels/registry.py#L1-L69)

### Inventory Management Workflow
The inventory defines kernel families, waves, phases, statuses, and ops-transformer paths. It distinguishes:
- Included kernels: targets for migration
- Excluded categories: AI CPU scheduler ops and A3-only MC2 ops
- Seed kernels: the initial set for phase-1 validation

Practical steps:
- Generate inventory from ops-transformer using the generator script
- Review included kernels and counts via registry
- Use included kernels to drive benchmarking and parity checks

**Section sources**
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [generate_inventory.py:1-63](file://scripts/generate_inventory.py#L1-L63)
- [registry.py:36-68](file://python/pto_kernels/registry.py#L36-L68)

### Gap Board System
The gap board tracks component-level blockers and their impact on specific kernels:
- Components: PTODSL, PTOAS, pto-isa, ops-transformer
- Statuses: open, mitigated, resolved
- Blocking kernels: lists of affected kernels per gap

Use cases:
- Prioritize feature development by component and kernel scope
- Monitor resolution progress across iterations
- Inform checklist updates and migration planning

**Section sources**
- [gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)

### Migration Checklist Process
Two checklists guide execution:
- Phase 1 Seed Kernels: validates baseline adapter, PTO-DSL source, correctness, benchmark, parity, and sync ownership
- 910B AI Core Migration: organizes wave-based kernel migration tasks

Checklist-driven actions:
- Confirm environment and package installation
- Verify PTO sync insertion ownership
- Archive artifacts and correctness/benchmark reports
- Update gap board and canonical flags

**Section sources**
- [phase1_seed_kernels.md:1-37](file://checklists/phase1_seed_kernels.md#L1-L37)
- [910b_ai_core_migration.md:1-98](file://checklists/910b_ai_core_migration.md#L1-L98)

### Phase-Based Migration Strategies
The migration is organized into waves:
- Wave 1: posembedding, gmm, ffn
- Wave 2: moe
- Wave 3: attention core
- Wave 4: attention advanced
- Wave 5: ascend910b MC2 subset

Strategy:
- Start with seed kernels to validate the pipeline
- Expand by wave, aligning feature gaps with component readiness
- Use parity and correctness audits to gate progression

**Section sources**
- [pto_910b_migration.md:333-339](file://docs/pto_910b_migration.md#L333-L339)
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)

### Benchmarking and Reporting Pipeline
The runner orchestrates side-by-side baseline vs PTO runs:
- Loads spec and canonical flags
- Compiles and benchmarks adapters
- Writes structured reports and latest artifacts
- Supports dry-run and profiling capture

Scripts:
- Audit phase-1 seeds: aggregates latest reports into a single audit
- Measure seed parity: repeats runs across variants and generates parity summaries

```mermaid
flowchart TD
Start(["Start Benchmark"]) --> LoadSpec["Load spec and canonical flags"]
LoadSpec --> CompileBaseline["Compile baseline adapter"]
LoadSpec --> CompilePTO["Compile PTO adapter"]
CompileBaseline --> RunBaseline["Run baseline benchmark"]
CompilePTO --> RunPTO["Run PTO benchmark"]
RunBaseline --> WriteReport["Write report.json and latest artifacts"]
RunPTO --> WriteReport
WriteReport --> Audit["Run phase-1 audit"]
WriteReport --> Parity["Measure parity across variants"]
Audit --> End(["End"])
Parity --> End
```

**Diagram sources**
- [runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)
- [specs.py:66-99](file://python/pto_kernels/bench/specs.py#L66-L99)
- [audit_phase1_seeds.py:100-117](file://scripts/audit_phase1_seeds.py#L100-L117)
- [measure_seed_parity.py:104-240](file://scripts/measure_seed_parity.py#L104-L240)

**Section sources**
- [runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [benchmarking.py:1-44](file://python/pto_kernels/benchmarking.py#L1-L44)
- [audit_phase1_seeds.py:1-122](file://scripts/audit_phase1_seeds.py#L1-L122)
- [measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)

### 910B Bring-Up Migration Process
The 910B bring-up document outlines:
- Target platform and toolchain
- Phase 0 deliverables (dependencies, environment, canonical settings)
- Phase 1 seed kernels and executable slices
- Baseline bring-up procedures and current state
- Phase 1 status and phase 2 focus areas

Practical outcomes:
- Side-by-side benchmark harness validating baseline vs PTO
- Identified gaps for rope generalization, MoE routing, attention primitives, MC2 collectives, and FFN fusion

**Section sources**
- [pto_910b_migration.md:1-340](file://docs/pto_910b_migration.md#L1-L340)

## Dependency Analysis
The following diagram shows how core components depend on each other:

```mermaid
graph LR
INV["kernel_inventory.yaml"] --> REG["registry.py"]
GAP["gap_board.yaml"] --> REG
REG --> AUDIT["audit_phase1_seeds.py"]
REG --> PARITY["measure_seed_parity.py"]
SPEC["specs.py"] --> RUN["runner.py"]
RUN --> AUDIT
RUN --> PARITY
GEN["generate_inventory.py"] --> INV
```

**Diagram sources**
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)
- [registry.py:36-68](file://python/pto_kernels/registry.py#L36-L68)
- [specs.py:66-99](file://python/pto_kernels/bench/specs.py#L66-L99)
- [runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)
- [audit_phase1_seeds.py:100-117](file://scripts/audit_phase1_seeds.py#L100-L117)
- [measure_seed_parity.py:104-240](file://scripts/measure_seed_parity.py#L104-L240)
- [generate_inventory.py:46-58](file://scripts/generate_inventory.py#L46-L58)

**Section sources**
- [registry.py:1-69](file://python/pto_kernels/registry.py#L1-L69)
- [runner.py:1-134](file://python/pto_kernels/bench/runner.py#L1-L134)
- [specs.py:1-99](file://python/pto_kernels/bench/specs.py#L1-L99)
- [audit_phase1_seeds.py:1-122](file://scripts/audit_phase1_seeds.py#L1-L122)
- [measure_seed_parity.py:1-245](file://scripts/measure_seed_parity.py#L1-L245)
- [generate_inventory.py:1-63](file://scripts/generate_inventory.py#L1-L63)

## Performance Considerations
- Parity measurement: Repeated runs across variants enable robust median latency comparisons and statistical confidence.
- Canonical flags: Consistent compiler and benchmark settings across kernels minimize confounding variables.
- Staged vs fused: Some PTO implementations are staged initially; fusion reduces inter-GM traffic and improves throughput.
- Distributed contracts: Host-orchestrated collectives in early PTO seeds simplify validation but require true PTODSL collectives for production.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and remedies:
- Environment and toolchain: Validate CANN, ptoas, torch_npu, and npu-smi using the environment checker script.
- Package installation: Ensure the ops-transformer seed package installs under the toolkit root; synthetic package roots are supported when metadata is missing.
- Adapter completeness: If an adapter method is not implemented, the runner marks the run as blocked with a reason.
- Report availability: If no report.json is found for a seed, the audit script raises an error indicating missing results.
- Gap board updates: After resolving blockers, update the gap board and re-run audits to reflect progress.

**Section sources**
- [pto_910b_migration.md:252-277](file://docs/pto_910b_migration.md#L252-L277)
- [runner.py:42-58](file://python/pto_kernels/bench/runner.py#L42-L58)
- [audit_phase1_seeds.py:41-47](file://scripts/audit_phase1_seeds.py#L41-L47)

## Conclusion
The migration and inventory management system provides a structured approach to transitioning ops-transformer kernels to PTO-DSL on Ascend 910B. The kernel registry, inventory, and gap board offer visibility into scope and blockers. The benchmarking runner and scripts enable reproducible validation, parity measurement, and progress tracking. By following phase-based strategies and checklist-driven execution, teams can systematically address gaps, improve performance, and achieve reliable parity across kernels.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Practical Examples

- Migration planning
  - Use the inventory to identify included kernels and counts.
  - Review the gap board to prioritize components and kernels by status and scope.
  - Align kernel selection with wave-based planning.

- Execution tracking
  - Run the benchmark runner with a spec to produce side-by-side reports.
  - Use the audit script to aggregate phase-1 seed results.
  - Generate parity summaries across variants to monitor performance trends.

- Completion verification
  - Confirm that all phase-1 seeds pass correctness and show acceptable parity.
  - Update the gap board to reflect resolved blockers.
  - Archive artifacts and reports for traceability.

**Section sources**
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)
- [runner.py:59-109](file://python/pto_kernels/bench/runner.py#L59-L109)
- [audit_phase1_seeds.py:100-117](file://scripts/audit_phase1_seeds.py#L100-L117)
- [measure_seed_parity.py:104-240](file://scripts/measure_seed_parity.py#L104-L240)
- [kernel_parity_latest.md:1-23](file://bench/reports/kernel_parity_latest.md#L1-L23)
- [phase1_seed_audit.md:1-11](file://bench/reports/phase1_seed_audit.md#L1-L11)