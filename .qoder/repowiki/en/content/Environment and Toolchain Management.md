# Environment and Toolchain Management

<cite>
**Referenced Files in This Document**
- [scripts/check_env.py](file://scripts/check_env.py)
- [scripts/install_codex_skills.sh](file://scripts/install_codex_skills.sh)
- [scripts/build.sh](file://scripts/build.sh)
- [scripts/source_env.sh](file://scripts/source_env.sh)
- [python/pto_kernels/utils/env.py](file://python/pto_kernels/utils/env.py)
- [python/pto_kernels/utils/ops_transformer.py](file://python/pto_kernels/utils/ops_transformer.py)
- [.github/workflows/build.yml](file://.github/workflows/build.yml)
- [.github/workflows/pre_commit_check.yml](file://.github/workflows/pre_commit_check.yml)
- [requirements.txt](file://requirements.txt)
- [external/manifest.lock](file://external/manifest.lock)
- [Makefile](file://Makefile)
- [CMakeLists.txt](file://CMakeLists.txt)
- [pyproject.toml](file://pyproject.toml)
- [skills/pto-env-910b/SKILL.md](file://skills/pto-env-910b/SKILL.md)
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
This document provides comprehensive guidance for setting up and maintaining the PTO Kernels development environment, validating toolchains, installing PTO Codex skills, configuring CI/CD pipelines, managing dependencies, and integrating with the Ascend CANN toolchain and hardware-specific requirements. It consolidates environment validation scripts, toolchain verification, CI/CD workflows, dependency pinning, and troubleshooting practices to streamline development and ensure reproducible builds.

## Project Structure
The repository organizes environment and toolchain management across dedicated scripts, Python utilities, CI/CD workflows, dependency manifests, and build configuration files. Key areas include:
- Environment validation and toolchain detection in Python utilities and shell scripts
- Skills installation for PTO Codex
- CI/CD workflows for linting, formatting, secret detection, and Dockerized builds
- Dependency pinning via requirements.txt and external manifest.lock
- Build orchestration via Makefile and CMakeLists.txt

```mermaid
graph TB
subgraph "Environment Scripts"
A["scripts/source_env.sh"]
B["scripts/check_env.py"]
C["scripts/install_codex_skills.sh"]
end
subgraph "Python Utilities"
D["python/pto_kernels/utils/env.py"]
E["python/pto_kernels/utils/ops_transformer.py"]
end
subgraph "CI/CD Workflows"
F[".github/workflows/build.yml"]
G[".github/workflows/pre_commit_check.yml"]
end
subgraph "Dependencies & Config"
H["requirements.txt"]
I["external/manifest.lock"]
J["pyproject.toml"]
K["CMakeLists.txt"]
L["Makefile"]
end
A --> D
B --> D
B --> E
F --> H
F --> J
F --> K
L --> A
L --> B
L --> C
```

**Diagram sources**
- [scripts/source_env.sh:1-82](file://scripts/source_env.sh#L1-L82)
- [scripts/check_env.py:1-71](file://scripts/check_env.py#L1-L71)
- [scripts/install_codex_skills.sh:1-23](file://scripts/install_codex_skills.sh#L1-L23)
- [python/pto_kernels/utils/env.py:1-163](file://python/pto_kernels/utils/env.py#L1-L163)
- [python/pto_kernels/utils/ops_transformer.py:1-311](file://python/pto_kernels/utils/ops_transformer.py#L1-L311)
- [.github/workflows/build.yml:1-127](file://.github/workflows/build.yml#L1-L127)
- [.github/workflows/pre_commit_check.yml:1-36](file://.github/workflows/pre_commit_check.yml#L1-L36)
- [requirements.txt:1-23](file://requirements.txt#L1-L23)
- [external/manifest.lock:1-25](file://external/manifest.lock#L1-L25)
- [pyproject.toml:1-63](file://pyproject.toml#L1-L63)
- [CMakeLists.txt:1-166](file://CMakeLists.txt#L1-L166)
- [Makefile:1-44](file://Makefile#L1-L44)

**Section sources**
- [scripts/source_env.sh:1-82](file://scripts/source_env.sh#L1-L82)
- [scripts/check_env.py:1-71](file://scripts/check_env.py#L1-L71)
- [scripts/install_codex_skills.sh:1-23](file://scripts/install_codex_skills.sh#L1-L23)
- [python/pto_kernels/utils/env.py:1-163](file://python/pto_kernels/utils/env.py#L1-L163)
- [python/pto_kernels/utils/ops_transformer.py:1-311](file://python/pto_kernels/utils/ops_transformer.py#L1-L311)
- [.github/workflows/build.yml:1-127](file://.github/workflows/build.yml#L1-L127)
- [.github/workflows/pre_commit_check.yml:1-36](file://.github/workflows/pre_commit_check.yml#L1-L36)
- [requirements.txt:1-23](file://requirements.txt#L1-L23)
- [external/manifest.lock:1-25](file://external/manifest.lock#L1-L25)
- [pyproject.toml:1-63](file://pyproject.toml#L1-L63)
- [CMakeLists.txt:1-166](file://CMakeLists.txt#L1-L166)
- [Makefile:1-44](file://Makefile#L1-L44)

## Core Components
- Environment validation script: Validates local 910B PTO bring-up environment, prints environment and ops-transformer runtime details, and supports strict mode checks against expected targets.
- Toolchain sourcing script: Sources Ascend toolkit environment, exports PTO/NPU architecture variables, sets PYTHONPATH, and ensures ptoas availability.
- PTO Codex skills installer: Installs repository skills into the user’s Codex skills directory.
- CI/CD workflows: Enforce shellcheck, formatting, linting, secret detection, and Dockerized builds across Python versions with CANN toolchain images.
- Dependency management: Pin Python packages in requirements.txt and external repositories with commits in external/manifest.lock.
- Build orchestration: Makefile targets wrap environment sourcing, validation, building, wheel creation, and testing; CMakeLists.txt integrates CANN toolchain and AscendC compiler.

**Section sources**
- [scripts/check_env.py:16-71](file://scripts/check_env.py#L16-L71)
- [scripts/source_env.sh:1-82](file://scripts/source_env.sh#L1-L82)
- [scripts/install_codex_skills.sh:1-23](file://scripts/install_codex_skills.sh#L1-L23)
- [.github/workflows/build.yml:13-127](file://.github/workflows/build.yml#L13-L127)
- [.github/workflows/pre_commit_check.yml:12-36](file://.github/workflows/pre_commit_check.yml#L12-L36)
- [requirements.txt:8-23](file://requirements.txt#L8-L23)
- [external/manifest.lock:1-25](file://external/manifest.lock#L1-L25)
- [Makefile:10-44](file://Makefile#L10-L44)
- [CMakeLists.txt:14-166](file://CMakeLists.txt#L14-L166)

## Architecture Overview
The environment and toolchain management architecture centers on three pillars:
- Local environment validation and toolchain discovery
- CI/CD enforcement and reproducible builds
- Dependency pinning and build configuration

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant Env as "scripts/source_env.sh"
participant Check as "scripts/check_env.py"
participant Utils as "python/pto_kernels/utils/env.py"
participant OT as "python/pto_kernels/utils/ops_transformer.py"
Dev->>Env : Source environment
Env-->>Dev : Export toolkit paths and PTO/NPU vars
Dev->>Check : Run validation (--strict optional)
Check->>Utils : detect_env()
Utils-->>Check : DetectedEnv
Check->>OT : inspect_ops_transformer_runtime(toolkit_home)
OT-->>Check : OpsTransformerRuntimeStatus
Check-->>Dev : Print environment/runtime details and exit code
```

**Diagram sources**
- [scripts/source_env.sh:1-82](file://scripts/source_env.sh#L1-L82)
- [scripts/check_env.py:16-66](file://scripts/check_env.py#L16-L66)
- [python/pto_kernels/utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
- [python/pto_kernels/utils/ops_transformer.py:237-298](file://python/pto_kernels/utils/ops_transformer.py#L237-L298)

## Detailed Component Analysis

### Environment Validation and Toolchain Verification
- Purpose: Validate local 910B bring-up environment and ops-transformer runtime presence and compatibility.
- Key behaviors:
  - Parses DetectedEnv fields including toolkit home/version, ptoas/bisheng presence, torch_npu availability, NPU model/count, and SOC/PTO/NPU architecture.
  - Inspects ops-transformer runtime for build dependency metadata, effective package path, and installed vendor packages.
  - Supports JSON output and strict mode checks against expected targets (ascend910b, a3, dav-2201).
- Integration points:
  - Called by Makefile target to enforce environment readiness before building.
  - Used by PTO Codex skill “pto-env-910b” as part of the recommended workflow.

```mermaid
flowchart TD
Start(["Run scripts/check_env.py"]) --> Detect["Detect environment via python/pto_kernels/utils/env.py"]
Detect --> Runtime["Inspect ops-transformer runtime via python/pto_kernels/utils/ops_transformer.py"]
Runtime --> Output{"--json flag?"}
Output --> |Yes| JSONOut["Print JSON payload"]
Output --> |No| HumanOut["Print human-readable details"]
HumanOut --> Strict{"--strict flag?"}
JSONOut --> Strict
Strict --> |Yes| StrictCheck["Check SOC/PTO/NPU/arch targets"]
Strict --> |No| End(["Exit"])
StrictCheck --> AllReq{"All required conditions met?"}
AllReq --> |Yes| End
AllReq --> |No| ExitNonZero["Exit with code 1"]
```

**Diagram sources**
- [scripts/check_env.py:16-66](file://scripts/check_env.py#L16-L66)
- [python/pto_kernels/utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
- [python/pto_kernels/utils/ops_transformer.py:237-298](file://python/pto_kernels/utils/ops_transformer.py#L237-L298)

**Section sources**
- [scripts/check_env.py:16-71](file://scripts/check_env.py#L16-L71)
- [python/pto_kernels/utils/env.py:20-163](file://python/pto_kernels/utils/env.py#L20-L163)
- [python/pto_kernels/utils/ops_transformer.py:15-311](file://python/pto_kernels/utils/ops_transformer.py#L15-L311)
- [skills/pto-env-910b/SKILL.md:10-25](file://skills/pto-env-910b/SKILL.md#L10-L25)

### Toolchain Sourcing and Environment Setup
- Purpose: Source Ascend toolkit, export PTO/NPU architecture variables, set PYTHONPATH, and ensure ptoas availability.
- Key behaviors:
  - Locates toolkit via environment variables or common paths and sources set_env.sh or setenv.bash.
  - Exports PTO_KERNELS_SOC, PTO_KERNELS_PTO_ARCH, PTO_KERNELS_NPU_ARCH.
  - Sets PTO_ISA include paths and prepends repository Python modules to PYTHONPATH.
  - Prepends Conda library path to LD_LIBRARY_PATH for consistent runtime resolution.
  - Adds ptoas to PATH if not found, preferring local PTOAS build locations.

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant Src as "scripts/source_env.sh"
participant Toolkit as "Ascend Toolkit"
participant Env as "Environment Vars"
Dev->>Src : Execute sourcing
Src->>Toolkit : Source set_env.sh or setenv.bash
Toolkit-->>Src : Export toolkit paths
Src->>Env : Set PTO_KERNELS_* and PYTHONPATH
Src->>Env : Prepend Conda libs to LD_LIBRARY_PATH
Src->>Env : Add ptoas to PATH if missing
Src-->>Dev : Echo exported variables
```

**Diagram sources**
- [scripts/source_env.sh:7-82](file://scripts/source_env.sh#L7-L82)

**Section sources**
- [scripts/source_env.sh:1-82](file://scripts/source_env.sh#L1-L82)

### PTO Codex Skills System and Installation
- Purpose: Install repository skills into the user’s Codex skills directory for guided workflows.
- Key behaviors:
  - Creates destination directory under ~/.codex/skills/pto-kernels.
  - Iterates over skills/ subdirectories, skipping those without SKILL.md.
  - Copies each skill directory, preserving overwrite semantics.
  - Prints final destination path.

```mermaid
flowchart TD
Start(["Run scripts/install_codex_skills.sh"]) --> CreateDst["Ensure ~/.codex/skills/pto-kernels exists"]
CreateDst --> Iterate["Iterate skills/ subdirectories"]
Iterate --> CheckMD{"Has SKILL.md?"}
CheckMD --> |No| Skip["Skip directory"]
CheckMD --> |Yes| RemoveOld["Remove existing skill dir in destination"]
RemoveOld --> Copy["Copy skill dir to destination"]
Copy --> Next["Next skill"]
Skip --> Next
Next --> Done(["Print destination path"])
```

**Diagram sources**
- [scripts/install_codex_skills.sh:9-23](file://scripts/install_codex_skills.sh#L9-L23)

**Section sources**
- [scripts/install_codex_skills.sh:1-23](file://scripts/install_codex_skills.sh#L1-L23)
- [skills/pto-env-910b/SKILL.md:10-25](file://skills/pto-env-910b/SKILL.md#L10-L25)

### CI/CD Pipeline Configuration
- Build workflow:
  - Runs ShellCheck, Black, Prospector, and Gitleaks checks.
  - Builds inside Docker images based on quay.io/ascend/cann with Python 3.11/3.12 matrices.
  - Sources toolkit and ATB environments, installs requirements, installs torch-npu, and executes make targets for CMake build and wheel build.
- Pre-commit checks:
  - Uses Ruff for linting.
  - Installs pre-commit hooks and runs all-file checks.

```mermaid
sequenceDiagram
participant GH as "GitHub Actions"
participant SC as "ShellCheck Job"
participant BL as "Black Job"
participant PR as "Prospector Job"
participant GL as "Gitleaks Job"
participant CB as "CMake Build Job"
participant WB as "Wheel Build Job"
GH->>SC : Run shellcheck on scripts/*.sh
GH->>BL : Run black --check
GH->>PR : Run prospector
GH->>GL : Run gitleaks detect
GH->>CB : Build inside quay.io/ascend/cann (py3.11/3.12)
GH->>WB : Build wheel inside quay.io/ascend/cann (py3.11/3.12)
```

**Diagram sources**
- [.github/workflows/build.yml:13-127](file://.github/workflows/build.yml#L13-L127)
- [.github/workflows/pre_commit_check.yml:12-36](file://.github/workflows/pre_commit_check.yml#L12-L36)

**Section sources**
- [.github/workflows/build.yml:1-127](file://.github/workflows/build.yml#L1-L127)
- [.github/workflows/pre_commit_check.yml:1-36](file://.github/workflows/pre_commit_check.yml#L1-L36)

### Dependency Management and External Manifest
- Python dependencies:
  - requirements.txt pins setuptools, packaging, wheel, scikit-build-core, pytest, numpy, scipy, decorator, psutil, pybind11, PyYAML, attrs, matplotlib.
- External repositories:
  - external/manifest.lock pins target SoC (ascend910b), PTO arch (a3), NPU arch (dav-2201), CANN version (9.0.0-beta.1), and upstream repos (pto-dsl, PTOAS, pto-isa, ops-transformer) with specific commits and workspace paths.

```mermaid
graph LR
A["requirements.txt"] --> B["Local Python Environment"]
C["external/manifest.lock"] --> D["External Repositories<br/>pto-dsl / PTOAS / pto-isa / ops-transformer"]
D --> E["Workspace Sync / Build"]
```

**Diagram sources**
- [requirements.txt:8-23](file://requirements.txt#L8-L23)
- [external/manifest.lock:1-25](file://external/manifest.lock#L1-L25)

**Section sources**
- [requirements.txt:1-23](file://requirements.txt#L1-L23)
- [external/manifest.lock:1-25](file://external/manifest.lock#L1-L25)

### Build Orchestration and Ascend CANN Integration
- Makefile targets:
  - setup_once: installs requirements and torch-npu.
  - build_cmake: invokes scripts/build.sh after cleaning.
  - build_wheel: builds a wheel with Unix Makefiles generator.
  - install: reinstalls the built wheel.
  - test: runs pytest on tests/.
  - check-env: sources environment and runs scripts/check_env.py --strict.
  - sync-skills: installs Codex skills.
  - bench-dry-run: runs a benchmark spec via PYTHONPATH.
- scripts/build.sh:
  - Resolves ASCEND install path via environment or common defaults, sources set_env.sh or setenv.bash, sets TORCH_DEVICE_BACKEND_AUTOLOAD and CMAKE_PREFIX_PATH, configures CMake with SOC_VERSION and ASCEND_CANN_PACKAGE_PATH, and builds with parallel jobs.
- CMakeLists.txt:
  - Defines minimum CMake version, Python and pybind11 discovery, Torch integration, SOC_VERSION cache variable, and install prefix.
  - Selects compiler as bisheng and includes ascendc.cmake from CANN toolchain.
  - Fetches pto-isa headers and links the host module with no_workspace_kernel and torch_npu libraries.
  - Configures RPATH differently for pip vs non-pip installs.

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant MK as "Makefile"
participant BS as "scripts/build.sh"
participant CM as "CMakeLists.txt"
participant TK as "Ascend CANN Toolchain"
Dev->>MK : make build_cmake
MK->>BS : bash scripts/build.sh
BS->>TK : Source set_env.sh / setenv.bash
BS->>CM : cmake -S . -B build -DSOC_VERSION=... -DASCEND_CANN_PACKAGE_PATH=...
CM->>TK : Include ascendc.cmake and fetch pto-isa
CM-->>BS : Configure complete
BS->>CM : cmake --build build -j
CM-->>Dev : Build artifacts
```

**Diagram sources**
- [Makefile:17-18](file://Makefile#L17-L18)
- [scripts/build.sh:30-73](file://scripts/build.sh#L30-L73)
- [CMakeLists.txt:23-166](file://CMakeLists.txt#L23-L166)

**Section sources**
- [Makefile:10-44](file://Makefile#L10-L44)
- [scripts/build.sh:1-73](file://scripts/build.sh#L1-L73)
- [CMakeLists.txt:14-166](file://CMakeLists.txt#L14-L166)

## Dependency Analysis
- Internal dependencies:
  - scripts/check_env.py depends on python/pto_kernels/utils/env.py and python/pto_kernels/utils/ops_transformer.py.
  - scripts/source_env.sh exports variables consumed by CMakeLists.txt and Makefile targets.
  - Makefile targets orchestrate scripts/build.sh and scripts/check_env.py.
- External dependencies:
  - CI/CD relies on Docker images from quay.io/ascend/cann and Python tooling (black, prospector, ruff, gitleaks).
  - Build configuration depends on CANN toolchain and AscendC compiler discovery.

```mermaid
graph TB
CE["scripts/check_env.py"] --> UE["python/pto_kernels/utils/env.py"]
CE --> UOT["python/pto_kernels/utils/ops_transformer.py"]
SE["scripts/source_env.sh"] --> CM["CMakeLists.txt"]
MK["Makefile"] --> BS["scripts/build.sh"]
MK --> CE
WF1["build.yml"] --> REQ["requirements.txt"]
WF1 --> PY["pyproject.toml"]
WF1 --> CM
WF2["pre_commit_check.yml"] --> PY
```

**Diagram sources**
- [scripts/check_env.py:11-13](file://scripts/check_env.py#L11-L13)
- [python/pto_kernels/utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
- [python/pto_kernels/utils/ops_transformer.py:237-298](file://python/pto_kernels/utils/ops_transformer.py#L237-L298)
- [scripts/source_env.sh:37-82](file://scripts/source_env.sh#L37-L82)
- [Makefile:17-37](file://Makefile#L17-L37)
- [scripts/build.sh:30-73](file://scripts/build.sh#L30-L73)
- [.github/workflows/build.yml:89-92](file://.github/workflows/build.yml#L89-L92)
- [.github/workflows/pre_commit_check.yml:17-35](file://.github/workflows/pre_commit_check.yml#L17-L35)

**Section sources**
- [scripts/check_env.py:11-13](file://scripts/check_env.py#L11-L13)
- [python/pto_kernels/utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
- [python/pto_kernels/utils/ops_transformer.py:237-298](file://python/pto_kernels/utils/ops_transformer.py#L237-L298)
- [scripts/source_env.sh:37-82](file://scripts/source_env.sh#L37-L82)
- [Makefile:17-37](file://Makefile#L17-L37)
- [scripts/build.sh:30-73](file://scripts/build.sh#L30-L73)
- [.github/workflows/build.yml:89-92](file://.github/workflows/build.yml#L89-L92)
- [.github/workflows/pre_commit_check.yml:17-35](file://.github/workflows/pre_commit_check.yml#L17-L35)

## Performance Considerations
- Parallel builds: scripts/build.sh and CMakeLists.txt support parallel compilation via -j and CMAKE_BUILD_PARALLEL_LEVEL where applicable.
- Optimized link-time flags: CMake adds linker hardening and security flags suitable for production builds.
- Wheel packaging: scikit-build-core and pyproject.toml define build-dir and wheel.packages to optimize distribution size and loading.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common environment and toolchain issues and resolutions:
- Toolkit not found:
  - Ensure ASCEND_TOOLKIT_HOME or ASCEND_HOME_PATH is set, or place toolkit under common paths. scripts/source_env.sh locates toolkit automatically.
- ptoas or bisheng missing:
  - Verify PATH includes ptoas; scripts/source_env.sh attempts to prepend local PTOAS build paths if available.
- NPU model/arch mismatch:
  - scripts/check_env.py --strict enforces expected targets (ascend910b, a3, dav-2201). Review DetectedEnv warnings and npu-smi output.
- ops-transformer runtime issues:
  - Use scripts/check_env.py to inspect ops-transformer runtime status and verify build dependency metadata presence and effective package path.
- CI/CD failures:
  - ShellCheck failures indicate non-executable or shellcheck-invalid scripts; fix permissions and shell syntax.
  - Formatting/lint errors require black/ruff fixes; run locally before pushing.
  - Dockerized builds failing often relate to missing toolkit environment variables; ensure ASCEND_CANN_PACKAGE_PATH is set or passed to CMake.

**Section sources**
- [scripts/source_env.sh:7-28](file://scripts/source_env.sh#L7-L28)
- [scripts/check_env.py:56-66](file://scripts/check_env.py#L56-L66)
- [python/pto_kernels/utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
- [python/pto_kernels/utils/ops_transformer.py:237-298](file://python/pto_kernels/utils/ops_transformer.py#L237-L298)
- [.github/workflows/build.yml:13-127](file://.github/workflows/build.yml#L13-L127)
- [.github/workflows/pre_commit_check.yml:12-36](file://.github/workflows/pre_commit_check.yml#L12-L36)

## Conclusion
The PTO Kernels environment and toolchain management system provides robust validation, deterministic builds, and CI/CD enforcement tailored for Ascend CANN toolchains. By leveraging scripts/check_env.py, scripts/source_env.sh, and Makefile targets, developers can consistently reproduce environments, integrate PTO Codex skills, and maintain dependency pinning across Python and external repositories. CI/CD workflows further guarantee code quality and cross-version compatibility.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices
- Best practices:
  - Always source the environment via scripts/source_env.sh before building or benchmarking.
  - Run scripts/check_env.py --strict prior to committing changes.
  - Keep external/manifest.lock updated with pinned commits for upstream dependencies.
  - Use CI/CD matrices to validate builds across supported Python versions.
- Version compatibility:
  - Python >= 3.10, torch-npu 2.8.0.post2, CANN toolchain aligned with quay.io/ascend/cann images.
- Development workflow optimization:
  - Use Makefile targets to automate setup, build, wheel creation, and testing.
  - Integrate pre-commit hooks via .github/workflows/pre_commit_check.yml to catch issues early.

[No sources needed since this section provides general guidance]