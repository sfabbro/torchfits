# Installation

`torchfits` is distributed as prebuilt binary wheels for **Linux (x86_64,
aarch64, glibc 2.28+)** and **macOS 14+ (Apple Silicon arm64)** supporting
**Python 3.11–3.15** and **PyTorch 2.12 or newer**. CFITSIO is vendored
directly into the wheels, so no C++ compiler, system libraries, or manual build
steps are required.

## Quick install

### 1. Standard install (recommended)

For standard environments (Linux with NVIDIA GPU, CPU-only Linux, or macOS Apple Silicon):

```bash
pip install torchfits
```

- **On Linux with an NVIDIA GPU:** `device="cuda"` copies the host-decoded tensor onto the GPU.
- **On Linux without a GPU:** reads stay on the CPU (`device="cpu"`, the default). There is no automatic fallback: `device="cuda"` raises without a usable GPU.
- **On macOS (Apple Silicon):** `device="mps"` copies the host-decoded tensor onto the GPU through Metal.

### 2. CPU-only install (minimal footprint)

On headless servers, CI runners, or containers where CUDA runtime libraries are
not needed, install a CPU build of PyTorch from its CPU index, then torchfits:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torchfits
```

### 3. Specific CUDA toolkit versions

To match a specific CUDA version installed on your system (e.g. `cu126`, `cu130`),
install that PyTorch build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install torchfits
```

The same torchfits wheel serves every PyTorch build flavour (CPU, any CUDA, MPS).

---

## PyTorch version compatibility

torchfits supports **PyTorch 2.12 and newer** (`torch>=2.12`, no upper bound).
The native extension does not link libtorch: decoded buffers are handed to
PyTorch through DLPack, its public zero-copy exchange protocol, so a torchfits
wheel keeps working when you upgrade PyTorch. CI tests the floor (2.12) and the
newest tested minor (2.15), which `scripts/torch_support.json` records, and a
nightly job runs the suite against the newest PyTorch release.

The extension also targets the CPython stable ABI: one `cp312-abi3` wheel per
platform serves Python 3.12 and every later CPython, and Python 3.11 has its
own wheel. Platform notes (Windows, Python 3.15 on macOS) are under
[Compatibility → Known limitations](compatibility.md#known-limitations).

---

## Verify your installation

```python
import torchfits
import torch

print(f"torchfits {torchfits.__version__} with torch {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```

```bash
torchfits info --help
```

Then continue with the [Quick Start](quickstart.md).

---

## Building from source

Building from source is only needed when developing torchfits or using a
platform without a published wheel. The build itself needs no PyTorch.

### Prerequisites
- Python 3.11+
- C++20 compiler (GCC 10+, Clang 14+)
- [CMake](https://cmake.org/) 3.21+ and [Ninja](https://ninja-build.org/)
- At runtime: [PyTorch](https://pytorch.org/) ≥ 2.12, [NumPy](https://numpy.org/) ≥ 2.4.6, and [PyArrow](https://arrow.apache.org/docs/python/) ≥ 26

=== "Linux"

    ```bash
    sudo apt install build-essential cmake ninja-build zlib1g-dev
    # optional: BZIP2_1 and .bz2 files
    sudo apt install libbz2-dev
    ```

    CFITSIO needs the zlib headers. In a conda or pixi environment, its
    `zlib` and `bzip2` packages serve instead.

    In a conda or pixi environment, prefer its own compiler (`cxx-compiler`).
    With a compiler from outside it (a cluster's `gcc` module, the system
    compiler), the build adds the environment's `lib` directory to the
    extension's `RUNPATH`, so it loads the environment's `libstdc++` (the one
    PyTorch loads) rather than an older system copy that lacks the compiler's
    `GLIBCXX` symbols.

=== "macOS"

    ```bash
    xcode-select --install
    brew install cmake ninja
    ```

=== "Windows"

    Windows is unsupported in 1.4; use WSL2.

### Build steps

```bash
git clone https://github.com/astroai/torchfits.git
cd torchfits
./extern/vendor.sh --cfitsio-version extern/VERSIONS.txt   # downloads the pinned CFITSIO

# Runtime dependencies, then the build backend (the build needs no PyTorch)
pip install torch numpy pyarrow scikit-build-core nanobind
pip install --no-deps --no-build-isolation -e .
```

To link against a system-installed CFITSIO instead of the vendored source:

```bash
pip install -e . --no-deps --no-build-isolation --config-settings=cmake.args="-DTORCHFITS_USE_VENDORED_CFITSIO=OFF"
```

A system CFITSIO lacks the bug and memory-safety fixes torchfits applies to
its vendored copy ([Vendored CFITSIO patches](architecture.md#vendored-cfitsio-patches)).

### Optional libraries

Builds link libbz2 when available (conda prefix or system via CMake), which
enables `BZIP2_1` tile compression and transparent reading of whole-file `.bz2`
FITS. Without it, `.bz2` inputs raise an actionable error.

To check what a build was compiled with, print its flag. It lives on the
private compiled module, so treat this as a diagnostic, not an API:

```bash
python -c "import torchfits._C as c; print('bzip2:', c.HAS_BZIP2)"
```

---

## Development setup (Pixi)

For local development and running the test suite, use [pixi](https://pixi.sh/):

```bash
pixi install --locked
pixi run test           # build the extension, then the full suite
pixi run lint           # ruff linter and formatter
```

`pixi run test` rebuilds the extension in the default environment. Astropy and fitsio are not installed here; comparisons against them run in [torchfits-harness](https://github.com/astroai/torchfits-harness).

---

## Optional dependencies

| Extra | Included packages | Purpose |
|---|---|---|
| `torchfits[dev]` | pytest, pytest-cov, ruff, mypy, pandas, matplotlib | Library development toolchain |
| `torchfits[test]` | pytest, pytest-cov, psutil | Unit testing extras (`pip install torchfits[test]`); PyArrow comes from the base package |
| `torchfits[docs]` | zensical | Building the documentation site |
| `torchfits[examples]` | matplotlib | Running tutorial scripts |
| `torchfits[cloud]` | obstore | `s3://`, `gs://` and `az://` sources (remote reads, cache, `torchfits.stage`) |

PyArrow is installed automatically for tabular operations (`torchfits.table`).
[Pandas](https://pandas.pydata.org/), [Polars](https://pola.rs/) and
[DuckDB](https://duckdb.org/) read the Arrow tables torchfits returns; install
them separately:

```bash
pip install pandas polars duckdb
```

---

## Licences

torchfits is [MIT](https://github.com/astroai/torchfits/blob/main/LICENSE).
Each wheel also contains code under other permissive licences, and their texts
ship in the wheel's `dist-info/licenses/` folder:

| Component | Where it ends up | Licence |
|---|---|---|
| [CFITSIO](https://heasarc.gsfc.nasa.gov/fitsio/) | compiled into `libtorchfits_core` | CFITSIO (NASA) licence, plus the H-compress and `iraffits.c` notices |
| [nanobind](https://github.com/wjakob/nanobind) and its robin-map | compiled into `_C` and `_core` | BSD-3-Clause; MIT |
| libbz2 | bundled in Linux wheels | bzip2 licence (BSD-style) |

zlib, and libcurl on macOS, come from the system. PyTorch, NumPy and PyArrow
are installed as separate packages under their own licences (BSD-3-Clause,
BSD-3-Clause, Apache-2.0). The build leaves out CFITSIO's Fortran wrappers,
which use `cfortran.h` (LGPL-2+ or its own cfortran licence).

---

## Troubleshooting

**`OMP: Error #15: Initializing libomp.dylib`**

Two OpenMP libraries are loaded in the same process — typical on macOS when PyTorch's `libomp` meets Homebrew or conda `llvm-openmp`. On macOS, importing `torchfits` sets `KMP_DUPLICATE_LIB_OK=TRUE` (unless it is already set) before PyTorch loads. Import `torchfits` first, or export that variable in the shell before `import torch`:

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
```

**`No matching distribution found for torchfits`**

Prebuilt binary wheels are available for Linux (x86_64 and aarch64, glibc
2.28+) and macOS 14+ (Apple Silicon arm64) on CPython 3.11–3.15. Windows, musl
Linux, older glibc, older macOS, x86_64 macOS and free-threaded CPython builds
are unsupported.

**`ImportError: torchfits was built for PyTorch 2.x.x but found PyTorch ...`**

An old torchfits wheel tied to one PyTorch minor. Upgrade torchfits: current
wheels work with every PyTorch from 2.12 on.

**`./extern/vendor.sh --cfitsio-version extern/VERSIONS.txt` fails**

The script requires `--cfitsio-version`; run with no arguments it prints its
usage and exits 1. Beyond that, ensure `curl`, `tar` and `patch` are installed and
reachable (a sha256 mismatch against the pinned CFITSIO tarball also fails
here, by design). If behind a proxy, set `HTTPS_PROXY`.
