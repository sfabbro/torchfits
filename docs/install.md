# Installation

`torchfits` is distributed as prebuilt binary wheels for **Linux (x86_64,
aarch64, glibc 2.28+)** and **macOS 14+ (Apple Silicon arm64)** supporting
**Python 3.11–3.15** and **PyTorch 2.12 or newer**. The wheels contain
everything that reads and writes FITS files, so no compiler, system libraries,
or manual build steps are required.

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
- C and C++20 compilers (GCC 10+, Clang 14+)
- [Rust](https://www.rust-lang.org/tools/install) 1.88+, for
  [rawlight](https://github.com/astroai/rawlight), which reads and writes the files
- Git, which fetches the source of rawlight
- [CMake](https://cmake.org/) 3.21+ and [Ninja](https://ninja-build.org/)
- At runtime: [PyTorch](https://pytorch.org/) ≥ 2.12, [NumPy](https://numpy.org/) ≥ 2.4.6, and [PyArrow](https://arrow.apache.org/docs/python/) ≥ 26

=== "Linux"

    ```bash
    sudo apt install build-essential cmake ninja-build git
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
    ```

    In a conda or pixi environment, prefer its own compiler (`cxx-compiler`).
    With a compiler from outside it (a cluster's `gcc` module, the system
    compiler), the build adds the environment's `lib` directory to the
    extension's `RUNPATH`, so it loads the environment's `libstdc++` (the one
    PyTorch loads) rather than an older system copy that lacks the compiler's
    `GLIBCXX` symbols.

=== "macOS"

    ```bash
    xcode-select --install
    brew install cmake ninja rust
    ```

=== "Windows"

    Windows is unsupported; use WSL2.

### Build steps

```bash
git clone https://github.com/astroai/torchfits.git
cd torchfits

# Runtime dependencies, then the build backend (the build needs no PyTorch)
pip install torch numpy pyarrow scikit-build-core nanobind
pip install --no-deps --no-build-isolation -e .
```

The build fetches the commit of rawlight that `extern/VERSIONS.txt` names, and the
crates that it needs. A source archive of a release contains all of that and
builds without a network.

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
| [rawlight](https://github.com/astroai/rawlight), the crates it uses and Rust's standard library | compiled into `librawlight_compat` | MIT, Zlib, and the bzip2 licence (BSD-style) |
| [nanobind](https://github.com/wjakob/nanobind) and its robin-map | compiled into `_C` and `_core` | BSD-3-Clause; MIT |

PyTorch, NumPy and PyArrow are installed as separate packages under their own
licences (BSD-3-Clause, BSD-3-Clause, Apache-2.0).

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

**`extern/vendor.sh` fails**

The build runs it to fetch rawlight with `git` and `cargo`. Make sure that both are
installed and that GitHub and crates.io can be reached (behind a proxy, set
`HTTPS_PROXY`). It also stops when the files are not the ones that
`extern/VERSIONS.txt` names.
