# Getting Started

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [Makefile](file://Makefile)
- [requirements.txt](file://requirements.txt)
- [pyproject.toml](file://pyproject.toml)
- [CMakeLists.txt](file://CMakeLists.txt)
- [scripts/build.sh](file://scripts/build.sh)
- [scripts/source_env.sh](file://scripts/source_env.sh)
- [scripts/check_env.py](file://scripts/check_env.py)
- [scripts/bootstrap_workspace.sh](file://scripts/bootstrap_workspace.sh)
- [scripts/install_codex_skills.sh](file://scripts/install_codex_skills.sh)
- [python/pto_kernels/utils/env.py](file://python/pto_kernels/utils/env.py)
- [python/pto_kernels/utils/__init__.py](file://python/pto_kernels/utils/__init__.py)
- [external/manifest.lock](file://external/manifest.lock)
- [tutorial/README.md](file://tutorial/README.md)
</cite>

## Table of Contents
1. [Introduction](#introduction)
2. [Prerequisites](#prerequisites)
3. [Quick Start](#quick-start)
4. [Development Environment Setup](#development-environment-setup)
5. [Build System Overview](#build-system-overview)
6. [Bootstrap Workspace for 910B Bring-Up](#bootstrap-workspace-for-910b-bring-up)
7. [Verification and Validation](#verification-and-validation)
8. [Troubleshooting Guide](#troubleshooting-guide)
9. [Next Steps and Learning Resources](#next-steps-and-learning-resources)
10. [Appendices](#appendices)

## Introduction
This guide helps you set up the PTO Kernels environment, install the package, and start developing or using high-performance custom kernels for Ascend NPUs. It covers prerequisites, environment setup, installation (pip and from source), build system details, and verification steps tailored for both quick start and development workflows.

## Prerequisites
Before installing or building PTO Kernels, ensure:
- A working torch-npu environment is configured.
- Ascend toolkit is installed at a recognized location. The repository expects either:
  - `/usr/local/Ascend/ascend-toolkit`, or
  - `/usr/local/Ascend/cann`, or
  - `${HOME}/Ascend/ascend-toolkit`, or
  - `${HOME}/Ascend/cann`.

These locations are probed during environment setup and build processes.

**Section sources**
- [README.md:16-25](file://README.md#L16-L25)
- [scripts/source_env.sh:7-28](file://scripts/source_env.sh#L7-L28)
- [CMakeLists.txt:37-43](file://CMakeLists.txt#L37-L43)

## Quick Start
Follow these steps to quickly get up and running:

1) One-time setup
- Run the one-time setup to install Python dependencies and configure torch-npu:
  ```bash
  make setup_once
  ```

2) Source the environment
- Source the environment script to configure Ascend toolkit and related environment variables:
  ```bash
  bash scripts/source_env.sh
  ```

3) Verify environment
- Validate your environment against the 910B bring-up target:
  ```bash
  make check-env
  ```

4) Bootstrap workspace (optional)
- Clone pinned sibling repositories for the 910B bring-up project:
  ```bash
  make bootstrap
  ```

5) Check environment with strict mode
- Run environment validation with strict checks:
  ```bash
  PYTHONPATH=python python3 scripts/check_env.py --json
  ```

**Section sources**
- [README.md:21-25](file://README.md#L21-L25)
- [README.md:80-87](file://README.md#L80-L87)
- [Makefile:13-15](file://Makefile#L13-L15)
- [Makefile:36-37](file://Makefile#L36-L37)
- [Makefile:33-34](file://Makefile#L33-L34)
- [scripts/check_env.py:16-66](file://scripts/check_env.py#L16-L66)

## Development Environment Setup
This section explains how to prepare a development-friendly environment for building and contributing to PTO Kernels.

- Install Python dependencies and torch-npu
  - The one-time setup installs required Python packages and ensures a compatible torch-npu version:
    ```bash
    make setup_once
    ```
  - Under the hood, this runs:
    - Installing Python requirements from requirements.txt
    - Installing torch-npu at a specific post-release version

- Source environment variables
  - The environment script detects Ascend toolkit installation and sets:
    - Toolkit home and version
    - PTO-related targets (SOC, PTO arch, NPU arch)
    - Paths for PTO DSL, PTOAS, pto-isa, and ops-transformer if available
    - PATH and LD_LIBRARY_PATH adjustments for toolchain compatibility
  - Example invocation:
    ```bash
    bash scripts/source_env.sh
    ```

- Build from source (development)
  - After sourcing the environment, install Python requirements and build a wheel:
    ```bash
    bash scripts/source_env.sh
    pip3 install -r requirements.txt
    make build_wheel
    ```
  - The build uses CMake and scikit-build-core, targeting the Ascend toolkit and torch-npu.

- Install the built wheel
  - Reinstall the generated wheel:
    ```bash
    make install
    ```

- Run tests
  - Execute the test suite:
    ```bash
    make test
    ```

**Section sources**
- [Makefile:13-15](file://Makefile#L13-L15)
- [requirements.txt:8-23](file://requirements.txt#L8-L23)
- [scripts/source_env.sh:7-82](file://scripts/source_env.sh#L7-L82)
- [Makefile:20-24](file://Makefile#L20-L24)
- [Makefile:30-31](file://Makefile#L30-L31)

## Build System Overview
PTO Kernels uses CMake and scikit-build-core to build Python extensions backed by C++ kernels and Ascend toolchains.

- Build backend and requirements
  - The build system is declared in pyproject.toml with scikit-build-core and required Python packages.
  - Torch-NPU is included as a build requirement to locate headers and libraries.

- CMake configuration
  - Minimum CMake version and standards are set.
  - The build defines:
    - PIP_INSTALL flag for pip-based installs
    - SOC_VERSION and ASCEND_CANN_PACKAGE_PATH defaults
  - Compiler selection:
    - Uses the Ascend compiler wrapper (bisheng) for C/C++.
  - Includes:
    - Ascend toolkit include paths and driver headers
    - Fetches pto-isa headers via FetchContent
  - Links:
    - Python interpreter and pybind11
    - Torch and torch_npu libraries
    - The custom kernel library (no_workspace_kernel)

- scikit-build-core integration
  - The project is configured to build into a per-wheel build directory and package the Python module pto_kernels.
  - When building via pip (PIP_INSTALL), the extension is installed under the package path with appropriate RPATH settings.

- Build scripts
  - scripts/build.sh:
    - Detects Ascend toolkit installation (with fallbacks)
    - Sources toolkit environment
    - Sets CMAKE_PREFIX_PATH to torch’s cmake configuration
    - Configures and builds with CMake

- Makefile targets
  - Provides convenient targets for setup, building wheels, testing, and environment checks.

```mermaid
flowchart TD
Start(["Developer invokes build"]) --> Env["Source environment<br/>scripts/source_env.sh"]
Env --> SB["scikit-build-core reads pyproject.toml"]
SB --> CMakeCfg["CMake configures with<br/>SOC_VERSION, ASCEND_CANN_PACKAGE_PATH,<br/>Torch and pybind11"]
CMakeCfg --> Compile["Compile C++ kernels and Python bindings"]
Compile --> Link["Link against torch_npu and pto-isa headers"]
Link --> Wheel["Package as Python wheel"]
Wheel --> Install["Install wheel into environment"]
Install --> End(["Ready for use"])
```

**Diagram sources**
- [pyproject.toml:1-63](file://pyproject.toml#L1-L63)
- [CMakeLists.txt:14-166](file://CMakeLists.txt#L14-L166)
- [scripts/build.sh:30-73](file://scripts/build.sh#L30-L73)
- [Makefile:17-24](file://Makefile#L17-L24)

**Section sources**
- [pyproject.toml:1-63](file://pyproject.toml#L1-L63)
- [CMakeLists.txt:14-166](file://CMakeLists.txt#L14-L166)
- [scripts/build.sh:30-73](file://scripts/build.sh#L30-L73)
- [Makefile:17-24](file://Makefile#L17-L24)

## Bootstrap Workspace for 910B Bring-Up
The 910B bring-up project coordinates several upstream repositories. The bootstrap process clones and pins them according to external/manifest.lock.

- Manifest-driven bootstrap
  - external/manifest.lock lists pinned repositories (pto-dsl, PTOAS, pto-isa, ops-transformer) with URLs and commits.
  - scripts/bootstrap_workspace.sh:
    - Reads the manifest
    - Clones or updates each repository under external/src
    - Checks out the specified commit
    - Prints progress for each repository

- Environment integration
  - scripts/source_env.sh exports PTO_*_ROOT variables pointing to the bootstrapped repositories when present, enabling seamless tooling integration.

- Typical workflow
  - Source environment, check environment, bootstrap workspace, then validate again:
    ```bash
    bash scripts/source_env.sh
    make check-env
    make bootstrap
    PYTHONPATH=python python3 scripts/check_env.py --json
    ```

**Section sources**
- [external/manifest.lock:1-25](file://external/manifest.lock#L1-L25)
- [scripts/bootstrap_workspace.sh:1-33](file://scripts/bootstrap_workspace.sh#L1-L33)
- [scripts/source_env.sh:42-49](file://scripts/source_env.sh#L42-L49)
- [README.md:69-87](file://README.md#L69-L87)

## Verification and Validation
Use the following steps to verify your environment and build:

- Environment validation
  - scripts/check_env.py inspects:
    - Ascend toolkit home and version
    - Presence of ptoas and bisheng on PATH
    - torch-npu availability
    - NPU model and count via npu-smi
    - Target architecture mapping for 910B bring-up
  - Strict mode enforces expected targets (SOC, PTO arch, NPU arch) and tool presence.

- Makefile targets
  - make check-env: Sources environment and runs scripts/check_env.py with strict mode.
  - make test: Executes pytest on the test suite.

- JSON output
  - scripts/check_env.py supports JSON output for machine-readable validation in CI or automation.

```mermaid
sequenceDiagram
participant Dev as "Developer"
participant Make as "Makefile"
participant Env as "scripts/source_env.sh"
participant Check as "scripts/check_env.py"
participant Utils as "python/pto_kernels/utils/env.py"
Dev->>Make : make check-env
Make->>Env : source environment
Make->>Check : run with --strict
Check->>Utils : detect_env()
Utils-->>Check : DetectedEnv
Check-->>Dev : validation result (JSON or human-readable)
```

**Diagram sources**
- [Makefile:36-37](file://Makefile#L36-L37)
- [scripts/check_env.py:16-66](file://scripts/check_env.py#L16-L66)
- [python/pto_kernels/utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)

**Section sources**
- [scripts/check_env.py:16-66](file://scripts/check_env.py#L16-L66)
- [python/pto_kernels/utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
- [Makefile:30-37](file://Makefile#L30-L37)

## Troubleshooting Guide
Common setup issues and resolutions:

- Ascend toolkit not found
  - Symptom: Environment setup fails to locate toolkit set_env.sh.
  - Resolution: Ensure Ascend toolkit is installed at one of the supported paths and rerun environment sourcing.

- Missing torch-npu
  - Symptom: Environment validation reports torch-npu unavailable.
  - Resolution: Run the one-time setup to install the required torch-npu version.

- Toolchain binaries not on PATH
  - Symptom: ptoas or bisheng not found.
  - Resolution: Source the environment script to set PATH and ensure toolkit installation is correct.

- CMake configuration failures
  - Symptom: CMake cannot find ascendc_kernel_cmake or Ascend headers.
  - Resolution: Verify ASCEND_CANN_PACKAGE_PATH and toolkit installation; ensure the correct directory layout exists.

- NPU model mismatch
  - Symptom: Detected NPU model does not match expected 910B family.
  - Resolution: Confirm hardware and driver installation; check npu-smi output.

- Wheel installation issues
  - Symptom: Import errors after pip install.
  - Resolution: Re-run make install with force-reinstall; confirm Python version and wheel compatibility.

- Codex skills installation
  - Symptom: Skills not available in Codex.
  - Resolution: Run scripts/install_codex_skills.sh to copy skills into the user’s Codex skills directory.

**Section sources**
- [scripts/source_env.sh:7-28](file://scripts/source_env.sh#L7-L28)
- [Makefile:13-15](file://Makefile#L13-L15)
- [CMakeLists.txt:61-75](file://CMakeLists.txt#L61-L75)
- [python/pto_kernels/utils/env.py:118-163](file://python/pto_kernels/utils/env.py#L118-L163)
- [scripts/install_codex_skills.sh:1-23](file://scripts/install_codex_skills.sh#L1-L23)

## Next Steps and Learning Resources
- Explore the tutorial for a guided walkthrough of the PTO-DSL to PTO-ISA workflow, kernel development, and benchmarking.
- Review the repository structure to understand where kernels, Python bindings, examples, and benchmarks live.
- Use the bootstrap workspace to align with the 910B bring-up project and leverage pinned upstreams.

**Section sources**
- [tutorial/README.md:1-61](file://tutorial/README.md#L1-L61)
- [README.md:89-100](file://README.md#L89-L100)

## Appendices

### Appendix A: Installation Methods
- Pip install from repository
  - Export the CMake generator and install directly from the Git repository.
  - Example invocation:
    ```bash
    export CMAKE_GENERATOR="Unix Makefiles" && pip install -v git+https://github.com/huawei-csl/pto-kernels.git
    ```

- Build and install a wheel
  - Source environment, install requirements, build wheel, then reinstall:
    ```bash
    bash scripts/source_env.sh
    pip3 install -r requirements.txt
    make build_wheel
    make install
    ```

**Section sources**
- [README.md:27-57](file://README.md#L27-L57)
- [Makefile:20-24](file://Makefile#L20-L24)

### Appendix B: Environment Variables and Toolchain Paths
- scripts/source_env.sh sets:
  - Toolkit home detection and sourcing
  - PTO_KERNELS_ROOT, PTO_KERNELS_SOC, PTO_KERNELS_PTO_ARCH, PTO_KERNELS_NPU_ARCH
  - PTO_*_ROOT for pto-dsl, PTOAS, pto-isa, ops-transformer when present
  - PATH and LD_LIBRARY_PATH adjustments for conda toolchain compatibility
  - Optional ptoas path resolution from sibling or external/src directories

**Section sources**
- [scripts/source_env.sh:37-82](file://scripts/source_env.sh#L37-L82)