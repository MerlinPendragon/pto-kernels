# Kernel Registry System

<cite>
**Referenced Files in This Document**
- [registry.py](file://python/pto_kernels/registry.py)
- [generate_inventory.py](file://scripts/generate_inventory.py)
- [kernel_inventory.yaml](file://bench/kernel_inventory.yaml)
- [gap_board.yaml](file://bench/gap_board.yaml)
- [test_registry_inventory.py](file://tests/test_registry_inventory.py)
- [config.py](file://python/pto_kernels/config.py)
- [flash_attention_score.yaml](file://bench/specs/attention/flash_attention_score.yaml)
- [ffn.yaml](file://bench/specs/ffn/ffn.yaml)
- [grouped_matmul.yaml](file://bench/specs/gmm/grouped_matmul.yaml)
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
This document describes the kernel registry system responsible for centralized kernel inventory management in the PTO 910B migration project. It explains the KernelRecord data structure and its attributes, the YAML-based inventory storage, kernel counting mechanisms, categorization by family and wave, and how the registry integrates with migration workflows. Practical examples show how to query kernel records, filter by criteria, and generate inventory reports.

## Project Structure
The kernel registry system spans Python utilities, YAML inventory files, and test assertions that validate inventory counts and seed kernel coverage. The key elements are:
- Python registry module that defines KernelRecord and loads inventory data
- Inventory YAML files that enumerate included kernels, excluded categories, and seed kernels
- Gap board YAML that tracks migration blockers scoped to seed kernels
- Scripts that generate the inventory from upstream sources
- Tests that assert counts and seed coverage

```mermaid
graph TB
subgraph "Python Registry"
R["registry.py<br/>KernelRecord, loaders, counts"]
CFG["config.py<br/>repo_root()"]
end
subgraph "Inventory Data"
INV["kernel_inventory.yaml<br/>included, excluded, seed_kernels"]
GAP["gap_board.yaml<br/>seed_kernel_scope, gaps"]
end
subgraph "Scripts"
GEN["generate_inventory.py<br/>generate from ops-transformer"]
end
subgraph "Tests"
TST["test_registry_inventory.py<br/>counts & seed checks"]
end
CFG --> R
R --> INV
R --> GAP
GEN --> INV
TST --> R
```

**Diagram sources**
- [registry.py:1-69](file://python/pto_kernels/registry.py#L1-L69)
- [config.py:15-46](file://python/pto_kernels/config.py#L15-L46)
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)
- [generate_inventory.py:1-63](file://scripts/generate_inventory.py#L1-L63)
- [test_registry_inventory.py:1-24](file://tests/test_registry_inventory.py#L1-L24)

**Section sources**
- [registry.py:1-69](file://python/pto_kernels/registry.py#L1-L69)
- [config.py:15-46](file://python/pto_kernels/config.py#L15-L46)
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)
- [generate_inventory.py:1-63](file://scripts/generate_inventory.py#L1-L63)
- [test_registry_inventory.py:1-24](file://tests/test_registry_inventory.py#L1-L24)

## Core Components
- KernelRecord: frozen dataclass representing a kernel entry with attributes:
  - name: kernel identifier
  - family: category such as attention, gmm, ffn, moe, mc2, posembedding
  - wave: migration wave assignment (wave1–wave5)
  - phase: migration phase (phase1–phase3)
  - status: operational status (planned)
  - ops_transformer_path: path reference to the upstream ops-transformer location
- Inventory loaders:
  - load_inventory(): reads the central YAML inventory
  - load_gap_board(): reads the gap tracking YAML
  - included_kernel_records(): constructs KernelRecord instances from included entries
- Counting:
  - kernel_counts(): returns counts for included kernels, excluded AI CPU kernels, excluded A3-only kernels, and seed kernels

Practical usage patterns:
- Load inventory and iterate KernelRecord instances
- Filter by family, wave, phase, or status
- Aggregate counts per category for reporting

**Section sources**
- [registry.py:18-69](file://python/pto_kernels/registry.py#L18-L69)
- [kernel_inventory.yaml:10-16](file://bench/kernel_inventory.yaml#L10-L16)
- [kernel_inventory.yaml:17-115](file://bench/kernel_inventory.yaml#L17-L115)
- [gap_board.yaml:2-8](file://bench/gap_board.yaml#L2-L8)

## Architecture Overview
The registry system orchestrates three primary data sources:
- Central inventory: lists included kernels, exclusions, and seed kernels
- Gap board: enumerates migration gaps and their blocking kernels, scoped to seed kernels
- Generation script: synthesizes the inventory from upstream ops-transformer sources

```mermaid
sequenceDiagram
participant Script as "generate_inventory.py"
participant OpsT as "ops-transformer (upstream)"
participant YAML as "kernel_inventory.yaml"
Script->>OpsT : "Read op_list.md and parse entries"
Script->>OpsT : "Scan op_host/CMakeLists.txt for A2/A3 markers"
Script->>Script : "Classify into included vs excluded"
Script->>YAML : "Write generated YAML"
```

**Diagram sources**
- [generate_inventory.py:13-43](file://scripts/generate_inventory.py#L13-L43)
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)

**Section sources**
- [generate_inventory.py:13-63](file://scripts/generate_inventory.py#L13-L63)
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)

## Detailed Component Analysis

### KernelRecord Data Model
KernelRecord encapsulates a single kernel’s identity and migration metadata. It is constructed from the included list in the inventory and exposed via included_kernel_records().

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
```

**Diagram sources**
- [registry.py:18-26](file://python/pto_kernels/registry.py#L18-L26)

**Section sources**
- [registry.py:18-26](file://python/pto_kernels/registry.py#L18-L26)

### Inventory Loading and Processing
- YAML loading: _read_yaml() safely parses YAML and enforces mapping type
- Inventory loader: load_inventory() returns the parsed inventory dictionary
- Gap board loader: load_gap_board() returns the parsed gap board dictionary
- Record construction: included_kernel_records() iterates the included list and creates KernelRecord instances

```mermaid
flowchart TD
Start(["Load Inventory"]) --> Read["Read YAML via _read_yaml()"]
Read --> Parse["Parse 'included' list"]
Parse --> ForEach{"More entries?"}
ForEach --> |Yes| Build["Construct KernelRecord(name,family,wave,phase,status,ops_transformer_path)"]
Build --> ForEach
ForEach --> |No| Return["Return list of KernelRecord"]
```

**Diagram sources**
- [registry.py:28-58](file://python/pto_kernels/registry.py#L28-L58)
- [kernel_inventory.yaml:17-115](file://bench/kernel_inventory.yaml#L17-L115)

**Section sources**
- [registry.py:28-58](file://python/pto_kernels/registry.py#L28-L58)
- [kernel_inventory.yaml:17-115](file://bench/kernel_inventory.yaml#L17-L115)

### Kernel Counting Mechanisms
The kernel_counts() function aggregates counts from the inventory:
- included: total number of included kernels
- excluded_ai_cpu: kernels excluded because they target AI CPU scheduler
- excluded_a3_only: kernels excluded because they are A3-only and not yet ported to A2/A3
- seed_kernels: number of seed kernels defined in the inventory

```mermaid
flowchart TD
S(["kernel_counts()"]) --> L["load_inventory()"]
L --> Acc["Accumulate counts"]
Acc --> Inc["len(included)"]
Acc --> AiCPU["len(excluded.ai_cpu)"]
Acc --> A3Only["len(excluded.a3_only)"]
Acc --> Seeds["len(seed_kernels)"]
Inc --> Out(["Return counts"])
AiCPU --> Out
A3Only --> Out
Seeds --> Out
```

**Diagram sources**
- [registry.py:61-68](file://python/pto_kernels/registry.py#L61-L68)
- [kernel_inventory.yaml:10-16](file://bench/kernel_inventory.yaml#L10-L16)
- [kernel_inventory.yaml:99-115](file://bench/kernel_inventory.yaml#L99-L115)

**Section sources**
- [registry.py:61-68](file://python/pto_kernels/registry.py#L61-L68)
- [kernel_inventory.yaml:10-16](file://bench/kernel_inventory.yaml#L10-L16)
- [kernel_inventory.yaml:99-115](file://bench/kernel_inventory.yaml#L99-L115)

### Kernel Categorization by Family
The inventory assigns kernels to families:
- attention: kernels implementing attention logic
- gmm: grouped matrix multiplication and routing-heavy kernels
- ffn: feed-forward network kernels
- moe: mixture-of-experts routing and permutation kernels
- mc2: multi-core collective and distributed kernels
- posembedding: rotary positional embedding kernels

These families appear in the included list and are used for filtering and reporting.

**Section sources**
- [kernel_inventory.yaml:17-115](file://bench/kernel_inventory.yaml#L17-L115)

### Wave Assignments and Migration Phases
- Wave: wave1–wave5 indicate migration waves; wave assignments appear in the included list
- Phase: phase1–phase3 indicate migration phases; phase appears in the included list
- Status: planned indicates intended operational status

Examples of wave and phase usage are visible in the included list entries.

**Section sources**
- [kernel_inventory.yaml:17-115](file://bench/kernel_inventory.yaml#L17-L115)

### Status Tracking Throughout Migration
Status is maintained as planned across the inventory. Tests validate that seed kernels are present and that wave assignments are correct for selected kernels.

**Section sources**
- [kernel_inventory.yaml:17-115](file://bench/kernel_inventory.yaml#L17-L115)
- [test_registry_inventory.py:12-18](file://tests/test_registry_inventory.py#L12-L18)

### Practical Examples

#### Example: Query kernel records and filter by criteria
- Load included records: use included_kernel_records() to obtain a list of KernelRecord
- Filter by family: select records where family matches a target family
- Filter by wave: select records matching a specific wave
- Filter by phase: select records matching a specific phase
- Filter by status: select records matching planned
- Filter by name: select a specific kernel by name

Reference paths:
- [registry.py:44-58](file://python/pto_kernels/registry.py#L44-L58)
- [kernel_inventory.yaml:17-115](file://bench/kernel_inventory.yaml#L17-L115)

#### Example: Generate inventory counts report
- Use kernel_counts() to compute totals for included, excluded AI CPU, excluded A3-only, and seed kernels
- Validate counts via tests

Reference paths:
- [registry.py:61-68](file://python/pto_kernels/registry.py#L61-L68)
- [test_registry_inventory.py:4-10](file://tests/test_registry_inventory.py#L4-L10)

#### Example: Seed kernel scope and gap tracking
- Seed kernel scope: seed_kernel_scope in gap_board.yaml lists seed kernels driving gap analysis
- Gaps: each gap entry lists component, status, summary, and blocking_kernels scoped to seed kernels

Reference paths:
- [gap_board.yaml:2-8](file://bench/gap_board.yaml#L2-L8)
- [gap_board.yaml:9-123](file://bench/gap_board.yaml#L9-L123)

#### Example: Relationship between registry data and migration workflows
- Kernel specs: per-family spec YAMLs (e.g., flash_attention_score.yaml, ffn.yaml, grouped_matmul.yaml) include inventory_ref and status, aligning with registry entries
- Phase 1 seed audit: phase1_seed_audit.md reports baseline vs PTO results for seed kernels

Reference paths:
- [flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)
- [ffn.yaml:1-14](file://bench/specs/ffn/ffn.yaml#L1-L14)
- [grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [phase1_seed_audit.md:1-11](file://bench/reports/phase1_seed_audit.md#L1-L11)

**Section sources**
- [registry.py:44-68](file://python/pto_kernels/registry.py#L44-L68)
- [test_registry_inventory.py:4-24](file://tests/test_registry_inventory.py#L4-L24)
- [gap_board.yaml:2-123](file://bench/gap_board.yaml#L2-L123)
- [flash_attention_score.yaml:1-16](file://bench/specs/attention/flash_attention_score.yaml#L1-L16)
- [ffn.yaml:1-14](file://bench/specs/ffn/ffn.yaml#L1-L14)
- [grouped_matmul.yaml:1-14](file://bench/specs/gmm/grouped_matmul.yaml#L1-L14)
- [phase1_seed_audit.md:1-11](file://bench/reports/phase1_seed_audit.md#L1-L11)

## Dependency Analysis
The registry depends on:
- config.py for locating repository roots
- YAML inventory files for structured kernel data
- Tests for validating counts and seed coverage

```mermaid
graph LR
CFG["config.py: repo_root()"] --> REG["registry.py: INVENTORY_PATH, GAP_BOARD_PATH"]
REG --> INV["kernel_inventory.yaml"]
REG --> GAP["gap_board.yaml"]
TST["test_registry_inventory.py"] --> REG
```

**Diagram sources**
- [config.py:15-46](file://python/pto_kernels/config.py#L15-L46)
- [registry.py:14-15](file://python/pto_kernels/registry.py#L14-L15)
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)
- [test_registry_inventory.py:1](file://tests/test_registry_inventory.py#L1)

**Section sources**
- [config.py:15-46](file://python/pto_kernels/config.py#L15-L46)
- [registry.py:14-15](file://python/pto_kernels/registry.py#L14-L15)
- [kernel_inventory.yaml:1-115](file://bench/kernel_inventory.yaml#L1-L115)
- [gap_board.yaml:1-123](file://bench/gap_board.yaml#L1-L123)
- [test_registry_inventory.py:1](file://tests/test_registry_inventory.py#L1)

## Performance Considerations
- Inventory parsing is lightweight and performed on demand
- KernelRecord is a frozen dataclass, minimizing overhead during iteration
- Filtering and counting are linear in the number of included/excluded entries
- For large inventories, consider caching parsed data or deferring parsing until needed

## Troubleshooting Guide
Common issues and resolutions:
- YAML parsing errors: ensure inventory files are valid mappings and encoded properly
- Missing inventory keys: verify that included, excluded, and seed_kernels exist as expected
- Unexpected counts: confirm that excluded categories are correctly populated and that seed kernels are listed
- Gap board mismatches: validate that seed_kernel_scope aligns with included entries and that blocking_kernels are accurate

Validation references:
- [registry.py:28-33](file://python/pto_kernels/registry.py#L28-L33)
- [test_registry_inventory.py:4-24](file://tests/test_registry_inventory.py#L4-L24)
- [kernel_inventory.yaml:10-16](file://bench/kernel_inventory.yaml#L10-L16)
- [kernel_inventory.yaml:99-115](file://bench/kernel_inventory.yaml#L99-L115)

**Section sources**
- [registry.py:28-33](file://python/pto_kernels/registry.py#L28-L33)
- [test_registry_inventory.py:4-24](file://tests/test_registry_inventory.py#L4-L24)
- [kernel_inventory.yaml:10-16](file://bench/kernel_inventory.yaml#L10-L16)
- [kernel_inventory.yaml:99-115](file://bench/kernel_inventory.yaml#L99-L115)

## Conclusion
The kernel registry system provides a centralized, YAML-backed inventory of kernels for the PTO 910B migration. KernelRecord offers a compact representation of kernel identity and migration metadata. The inventory supports counting, filtering, and reporting, while the gap board ties inventory data to migration blockers. Together, these components enable disciplined kernel porting and progress tracking across waves and phases.

## Appendices

### Appendix A: Inventory Generation Workflow
The generation script scans upstream ops-transformer sources to classify kernels into included or excluded categories based on platform support and presence of kernel implementations.

```mermaid
flowchart TD
A["Start"] --> B["Read op_list.md"]
B --> C["Find entries via regex"]
C --> D["For each entry: compute family and name"]
D --> E["Check op_host/CMakeLists.txt for A2/A3 markers"]
E --> F{"Has kernel impl?"}
F --> |No| G["Add to ai_cpu exclusion"]
F --> |Yes| H{"A3-only?"}
H --> |Yes| I["Add to a3_only exclusion"]
H --> |No| J["Add to included"]
G --> K["Next entry"]
I --> K
J --> K
K --> L{"Done?"}
L --> |No| C
L --> |Yes| M["Write kernel_inventory.yaml"]
```

**Diagram sources**
- [generate_inventory.py:13-53](file://scripts/generate_inventory.py#L13-L53)

**Section sources**
- [generate_inventory.py:13-53](file://scripts/generate_inventory.py#L13-L53)