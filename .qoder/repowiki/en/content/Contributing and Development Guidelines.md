# Contributing and Development Guidelines

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [CONTRIBUTING.md](file://CONTRIBUTING.md)
- [MAINTAINERS.md](file://MAINTAINERS.md)
- [Makefile](file://Makefile)
- [CMakeLists.txt](file://CMakeLists.txt)
- [pyproject.toml](file://pyproject.toml)
- [requirements.txt](file://requirements.txt)
- [.pre-commit-config.yaml](file://.pre-commit-config.yaml)
- [.github/workflows/build.yml](file://.github/workflows/build.yml)
- [.github/workflows/pre_commit_check.yml](file://.github/workflows/pre_commit_check.yml)
- [scripts/build.sh](file://scripts/build.sh)
- [scripts/check_env.py](file://scripts/check_env.py)
- [scripts/source_env.sh](file://scripts/source_env.sh)
- [scripts/bootstrap_workspace.sh](file://scripts/bootstrap_workspace.sh)
- [tests/conftest.py](file://tests/conftest.py)
- [pytest.ini](file://pytest.ini)
- [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)
- [python/pto_kernels/bench/runner.py](file://python/pto_kernels/bench/runner.py)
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
This document consolidates contribution and development workflows for the project. It covers environment setup, coding standards, testing and benchmarking, continuous integration, release and version management, documentation requirements, kernel submission and performance verification, community collaboration, and onboarding guidance for new contributors.

## Project Structure
The repository is organized around:
- C++ kernels and host bindings under csrc/
- Python bindings and utilities under python/pto_kernels/
- Benchmarks and adapters under bench/ and python/pto_kernels/bench/
- Tests under tests/
- Scripts for environment and build under scripts/
- Top-level build and packaging configuration via CMake and pyproject.toml
- CI workflows under .github/workflows/

```mermaid
graph TB
A["Repository Root"] --> B["csrc/"]
A --> C["python/pto_kernels/"]
A --> D["bench/"]
A --> E["tests/"]
A --> F["scripts/"]
A --> G[".github/workflows/"]
A --> H["CMakeLists.txt"]
A --> I["pyproject.toml"]
A --> J["Makefile"]
B --> B1["kernel/"]
B --> B2["host/"]
C --> C1["ops/"]
C --> C2["bench/"]
C --> C3["utils/"]
D --> D1["adapters/"]
D --> D2["specs/"]
D --> D3["reports/"]
F --> F1["build.sh"]
F --> F2["check_env.py"]
F --> F3["source_env.sh"]
F --> F4["bootstrap_workspace.sh"]
```

**Diagram sources**
- [CMakeLists.txt](file://CMakeLists.txt)
- [pyproject.toml](file://pyproject.toml)
- [Makefile](file://Makefile)

**Section sources**
- [README.md](file://README.md)
- [CMakeLists.txt](file://CMakeLists.txt)
- [pyproject.toml](file://pyproject.toml)
- [Makefile](file://Makefile)

## Core Components
- Build and packaging: CMake and scikit-build-core produce a Python wheel and installable shared libraries.
- Environment setup: scripts/source_env.sh and scripts/check_env.py validate and configure the Ascend toolchain and related environment variables.
- Testing: pytest-driven test suite with fixtures and device configuration.
- Benchmarking: a structured runner orchestrating baseline vs PTO adapters and capturing artifacts.
- CI: GitHub Actions validating shell scripts, Python formatting/linting, static analysis, secrets detection, and Dockerized builds/wheel generation.

**Section sources**
- [CMakeLists.txt](file://CMakeLists.txt)
- [pyproject.toml](file://pyproject.toml)
- [scripts/source_env.sh](file://scripts/source_env.sh)
- [scripts/check_env.py](file://scripts/check_env.py)
- [tests/conftest.py](file://tests/conftest.py)
- [pytest.ini](file://pytest.ini)
- [python/pto_kernels/bench/runner.py](file://python/pto_kernels/bench/runner.py)
- [.github/workflows/build.yml](file://.github/workflows/build.yml)
- [.github/workflows/pre_commit_check.yml](file://.github/workflows/pre_commit_check.yml)

## Architecture Overview
The development lifecycle integrates environment setup, kernel compilation, Python binding assembly, testing, benchmarking, and CI checks.

```mermaid
graph TB
Dev["Developer"] --> Env["scripts/source_env.sh<br/>scripts/check_env.py"]
Env --> Build["scripts/build.sh<br/>CMakeLists.txt"]
Build --> Wheel["pyproject.toml<br/>Makefile build_wheel"]
Wheel --> Test["pytest<br/>tests/"]
Test --> Bench["python/pto_kernels/bench/runner.py"]
Bench --> Reports["bench/results/<family>/<name>/<timestamp>"]
Dev --> CI["GitHub Actions<br/>.github/workflows/*"]
CI --> Build
CI --> Test
CI --> Bench
```

**Diagram sources**
- [scripts/source_env.sh](file://scripts/source_env.sh)
- [scripts/check_env.py](file://scripts/check_env.py)
- [scripts/build.sh](file://scripts/build.sh)
- [CMakeLists.txt](file://CMakeLists.txt)
- [pyproject.toml](file://pyproject.toml)
- [Makefile](file://Makefile)
- [tests/conftest.py](file://tests/conftest.py)
- [python/pto_kernels/bench/runner.py](file://python/pto_kernels/bench/runner.py)
- [.github/workflows/build.yml](file://.github/workflows/build.yml)
- [.github/workflows/pre_commit_check.yml](file://.github/workflows/pre_commit_check.yml)

## Detailed Component Analysis

### Contribution Workflow and Code Standards
- Pre-commit hooks enforce formatting and basic checks; install and run locally before submitting.
- CI enforces shellcheck, black, prospector, and secret detection.
- Ruff is used in CI for linting; pre-commit uses ruff-action.

Recommended steps:
- Install pre-commit hooks and run against staged changes.
- Ensure CI passes locally by running the same checks as GitHub Actions.

**Section sources**
- [CONTRIBUTING.md](file://CONTRIBUTING.md)
- [.pre-commit-config.yaml](file://.pre-commit-config.yaml)
- [.github/workflows/pre_commit_check.yml](file://.github/workflows/pre_commit_check.yml)
- [.github/workflows/build.yml](file://.github/workflows/build.yml)

### Development Environment Setup
- One-time setup installs Python dependencies and torch-npu.
- Environment sourcing script sets toolchain paths and exports PTO-related variables.
- Environment checker validates the 910B bring-up target and prints metadata.

```mermaid
flowchart TD
Start(["Start"]) --> Setup["make setup_once"]
Setup --> SourceEnv["source_env.sh"]
SourceEnv --> CheckEnv["scripts/check_env.py --strict"]
CheckEnv --> Ready{"Environment OK?"}
Ready --> |Yes| Build["make build_wheel or make build_cmake"]
Ready --> |No| Fix["Adjust toolkit paths and retry"]
Fix --> CheckEnv
```

**Diagram sources**
- [Makefile](file://Makefile)
- [scripts/source_env.sh](file://scripts/source_env.sh)
- [scripts/check_env.py](file://scripts/check_env.py)

**Section sources**
- [README.md](file://README.md)
- [Makefile](file://Makefile)
- [scripts/source_env.sh](file://scripts/source_env.sh)
- [scripts/check_env.py](file://scripts/check_env.py)

### Coding Standards and Formatting
- Python formatting via black.
- C++ formatting via clang-format.
- CMake formatting via cmake-format.
- YAML/JSON/AST checks and merge conflict detection via pre-commit hooks.
- Linting via Ruff in CI; prospector static analysis in CI.

**Section sources**
- [.pre-commit-config.yaml](file://.pre-commit-config.yaml)
- [.github/workflows/build.yml](file://.github/workflows/build.yml)
- [.github/workflows/pre_commit_check.yml](file://.github/workflows/pre_commit_check.yml)

### Testing Framework and Unit Tests
- Test discovery and execution via pytest.
- Fixture configures NPU device and torch.npu settings.
- Test targets are executed with make test.

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant PyTest as "pytest"
participant Fixture as "tests/conftest.py"
participant Torch as "torch.npu"
Dev->>PyTest : make test
PyTest->>Fixture : Load session fixture
Fixture->>Torch : Configure device and format
PyTest-->>Dev : Test results
```

**Diagram sources**
- [Makefile](file://Makefile)
- [tests/conftest.py](file://tests/conftest.py)
- [pytest.ini](file://pytest.ini)

**Section sources**
- [Makefile](file://Makefile)
- [tests/conftest.py](file://tests/conftest.py)
- [pytest.ini](file://pytest.ini)

### Continuous Integration Processes
- Shellcheck validates shell scripts.
- Black and Ruff validate formatting and linting.
- Prospector static analysis.
- Secret detection via gitleaks.
- Dockerized CMake build and wheel build jobs across Python versions aligned with the project’s Python support.

```mermaid
sequenceDiagram
participant PR as "Pull Request"
participant SC as "ShellCheck Job"
participant BLK as "Black Job"
participant RF as "Ruff Job"
participant PS as "Prospector Job"
participant GL as "Secret Detection Job"
participant CB as "CMake Build Job"
participant WB as "Wheel Build Job"
PR->>SC : Trigger on push/schedule/manual
PR->>BLK : Trigger on push/schedule/manual
PR->>RF : Trigger on push/schedule/manual
PR->>PS : Trigger on push/schedule/manual
PR->>GL : Trigger on push/schedule/manual
PR->>CB : Trigger on push/schedule/manual
PR->>WB : Trigger on push/schedule/manual
```

**Diagram sources**
- [.github/workflows/build.yml](file://.github/workflows/build.yml)
- [.github/workflows/pre_commit_check.yml](file://.github/workflows/pre_commit_check.yml)

**Section sources**
- [.github/workflows/build.yml](file://.github/workflows/build.yml)
- [.github/workflows/pre_commit_check.yml](file://.github/workflows/pre_commit_check.yml)

### Build and Packaging
- CMake defines compiler toolchain, include/link paths, and library targets.
- scikit-build-core and pyproject.toml configure wheel packaging and Python dependencies.
- Makefile targets wrap environment sourcing, CMake configuration, and wheel generation.

```mermaid
flowchart TD
M["Makefile"] --> S["scripts/source_env.sh"]
M --> B["scripts/build.sh"]
B --> CMake["CMakeLists.txt"]
CMake --> Lib["no_workspace_kernel (shared)"]
CMake --> PyBind["pybind11_add_module(pyo_kernels_ops)"]
PyBind --> Wheel["pip wheel via pyproject.toml"]
```

**Diagram sources**
- [Makefile](file://Makefile)
- [scripts/build.sh](file://scripts/build.sh)
- [CMakeLists.txt](file://CMakeLists.txt)
- [pyproject.toml](file://pyproject.toml)

**Section sources**
- [Makefile](file://Makefile)
- [scripts/build.sh](file://scripts/build.sh)
- [CMakeLists.txt](file://CMakeLists.txt)
- [pyproject.toml](file://pyproject.toml)

### Benchmarking and Performance Verification
- Benchmark runner orchestrates adapter-based compilation and benchmarking, generating per-run artifacts and a consolidated report.
- Timing utilities leverage torch.npu events with optional cache flushing and configurable aggregation units.
- Dry-run mode allows validating specs and adapters without executing kernels.

```mermaid
sequenceDiagram
participant CLI as "CLI"
participant Runner as "bench/runner.py"
participant Spec as "KernelBenchmarkSpec"
participant Adapters as "Baseline/PTO Adapters"
participant Report as "report.json"
CLI->>Runner : run(spec.yaml, [--dry-run])
Runner->>Spec : load_spec()
Runner->>Adapters : compile_kernel()
Runner->>Adapters : benchmark()
Runner-->>Report : write artifacts and latest symlink
CLI-->>CLI : Print report path
```

**Diagram sources**
- [python/pto_kernels/bench/runner.py](file://python/pto_kernels/bench/runner.py)

**Section sources**
- [python/pto_kernels/bench/runner.py](file://python/pto_kernels/bench/runner.py)
- [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)

### Kernel Submission and Porting (Ops Transformer 910B Migration)
- Workspace bootstrapping clones pinned upstream repositories defined in external/manifest.lock.
- Environment sourcing exports PTO-related variables and resolves toolchain paths.
- The bring-up workflow ties together PTO-DSL, PTOAS, pto-isa, and ops-transformer.

```mermaid
flowchart TD
Boot["scripts/bootstrap_workspace.sh"] --> Manifest["external/manifest.lock"]
Boot --> Clone["Clone repos at pinned commits"]
Env["scripts/source_env.sh"] --> Export["Export PTO_* and PYTHONPATH"]
Export --> Toolchain["Resolve ptoas, include dirs, libs"]
```

**Diagram sources**
- [scripts/bootstrap_workspace.sh](file://scripts/bootstrap_workspace.sh)
- [scripts/source_env.sh](file://scripts/source_env.sh)

**Section sources**
- [README.md](file://README.md)
- [scripts/bootstrap_workspace.sh](file://scripts/bootstrap_workspace.sh)
- [scripts/source_env.sh](file://scripts/source_env.sh)

### Community Guidelines, Issue Reporting, and Collaboration
- Maintainers are listed for contact and review responsibilities.
- Contributors should follow code conventions and pre-commit checks prior to opening pull requests.

**Section sources**
- [MAINTAINERS.md](file://MAINTAINERS.md)
- [CONTRIBUTING.md](file://CONTRIBUTING.md)

### Pull Request Procedures
- Ensure pre-commit hooks pass locally.
- Verify CI jobs succeed (shellcheck, black, ruff, prospector, secret detection, Dockerized build/wheel).
- Keep diffs scoped and add tests or benchmarks as appropriate.

**Section sources**
- [CONTRIBUTING.md](file://CONTRIBUTING.md)
- [.github/workflows/build.yml](file://.github/workflows/build.yml)
- [.github/workflows/pre_commit_check.yml](file://.github/workflows/pre_commit_check.yml)

### Release Procedure and Version Management
- Version is defined in pyproject.toml; wheel build targets are configured accordingly.
- Release artifacts are Python wheels produced by the build pipeline.

Recommendations:
- Increment version in pyproject.toml for releases.
- Tag commits appropriately and publish wheels from CI where applicable.

**Section sources**
- [pyproject.toml](file://pyproject.toml)
- [Makefile](file://Makefile)

### Documentation Requirements
- API documentation generation via Doxygen is supported by the Makefile target.
- Tutorial materials guide developers through the end-to-end workflow.

**Section sources**
- [Makefile](file://Makefile)
- [README.md](file://README.md)

### Onboarding Guidance for New Contributors
- Start with the tutorial materials for architecture and workflow.
- Complete one-time setup and environment validation.
- Follow contribution workflow and CI expectations.

**Section sources**
- [README.md](file://README.md)
- [CONTRIBUTING.md](file://CONTRIBUTING.md)

## Dependency Analysis
The build and runtime depend on:
- CMake and pybind11 for Python bindings and shared library linkage.
- Torch and torch-npu for device computation and integration.
- Ascend CANN toolchain and PTO toolchain components (resolved via environment scripts and manifests).

```mermaid
graph LR
CMake["CMakeLists.txt"] --> PyBind["pybind11_add_module"]
CMake --> Libs["no_workspace_kernel"]
PyBind --> Torch["Torch Libraries"]
PyBind --> TorchNPU["torch_npu"]
Env["scripts/source_env.sh"] --> Toolchain["Ascend CANN + PTO Toolchain"]
Toolchain --> CMake
```

**Diagram sources**
- [CMakeLists.txt](file://CMakeLists.txt)
- [scripts/source_env.sh](file://scripts/source_env.sh)

**Section sources**
- [CMakeLists.txt](file://CMakeLists.txt)
- [scripts/source_env.sh](file://scripts/source_env.sh)

## Performance Considerations
- Benchmark utilities support warmup iterations, event-based timing, cache flushing, and aggregation modes.
- Use dry-run to validate specs and adapters before running heavy benchmarks.
- Prefer consistent device configuration and environment across runs for reliable comparisons.

**Section sources**
- [python/pto_kernels/benchmarking.py](file://python/pto_kernels/benchmarking.py)
- [python/pto_kernels/bench/runner.py](file://python/pto_kernels/bench/runner.py)

## Troubleshooting Guide
Common issues and remedies:
- Environment mismatch: run environment checker with strict mode to validate toolchain and target architecture.
- Toolkit path resolution: ensure Ascend toolkit set_env.sh is discoverable or set ASCEND_TOOLKIT_HOME.
- Missing dependencies: install requirements and torch-npu as per setup targets.
- CI failures: reproduce locally using the same Docker images and Python versions as CI.

**Section sources**
- [scripts/check_env.py](file://scripts/check_env.py)
- [scripts/source_env.sh](file://scripts/source_env.sh)
- [Makefile](file://Makefile)
- [requirements.txt](file://requirements.txt)
- [.github/workflows/build.yml](file://.github/workflows/build.yml)

## Conclusion
This guide consolidates the end-to-end development lifecycle: environment setup, coding standards, testing, benchmarking, CI, and release practices. Following these procedures ensures reliable contributions and maintainable kernel submissions for Ascend NPUs.

## Appendices

### Quick Reference: Local Development Commands
- One-time setup: make setup_once
- Build wheel: make build_wheel
- Build CMake: make build_cmake
- Test: make test
- Docs: make docs
- Bootstrap bring-up workspace: make bootstrap
- Check environment: make check-env
- Sync skills: make sync-skills
- Dry-run benchmark: make bench-dry-run

**Section sources**
- [Makefile](file://Makefile)