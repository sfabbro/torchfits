# Installation

`torchfits` runs on **Linux (x86_64, aarch64, glibc 2.28+)** and **macOS 14+
(Apple Silicon arm64)** with **Python 3.11–3.15** and **PyTorch 2.12 or newer**.
It installs [bolide](https://github.com/astroai/bolide), which reads and writes the
files and has wheels for these platforms, so no compiler, system libraries, or
manual build steps are required.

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
Neither torchfits nor bolide links libtorch: decoded buffers are handed to
PyTorch through DLPack, its public zero-copy exchange protocol, so both keep
working when you upgrade PyTorch. CI tests the floor (2.12) and the
newest tested minor (2.15), which `scripts/torch_support.json` records, and a
nightly job runs the suite against the newest PyTorch release.

Platform notes (Windows, Python 3.15 on macOS) are under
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

torchfits is written in Python, so there is nothing to compile:

```bash
git clone https://github.com/astroai/torchfits.git
cd torchfits
pip install -e .
```

On a platform that bolide has no wheel for, `pip` builds bolide from source. That
takes [Rust](https://www.rust-lang.org/tools/install) 1.89 or later and a C compiler,
and no other library.

**Before 2.0 is released,** bolide is not on PyPI, and `pip` builds it from the `main`
branch of its repository on every platform. That takes some minutes, and git has to be
able to read this repository. With a copy or a wheel of bolide, install it yourself, and
torchfits without its dependencies:

```bash
pip install torch pyarrow ../bolide
pip install --no-deps -e .
```

Windows is unsupported; use WSL2.

---

## Development setup (Pixi)

For local development and running the test suite, use [pixi](https://pixi.sh/):

```bash
pixi install --locked
pixi run test           # the full suite
pixi run lint           # ruff linter and formatter
```

Astropy and fitsio are not installed here; comparisons against them run in [torchfits-harness](https://github.com/astroai/torchfits-harness).

---

## Optional dependencies

| Extra | Included packages | Purpose |
|---|---|---|
| `torchfits[numpy]` | numpy | NumPy arrays in and out ([what needs it](#without-numpy)) |
| `torchfits[dev]` | numpy, pytest, pytest-cov, ruff, mypy, pandas, matplotlib | Library development toolchain |
| `torchfits[test]` | numpy, pytest, pytest-cov, psutil | Unit testing extras (`pip install torchfits[test]`); PyArrow comes from the base package |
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

### Without NumPy

torchfits does not need NumPy, and does not install it. Every call reads and writes
the same files without it. The difference is in what goes in and comes out:

- Data are tensors, lists, Arrow tables, or polars tables. pandas, astropy and
  matplotlib need NumPy themselves.
- A few results are arrays where NumPy is installed, and tensors where it is not,
  such as the row mask of [`where.evaluate_where()`](api-tables.md#predicate-helpers).
- PyTorch warns at its first import that it cannot initialize NumPy, which does no harm.

---

## Licences

torchfits is [MIT](https://github.com/astroai/torchfits/blob/main/LICENSE), and its
wheel contains nothing else. bolide, PyTorch and PyArrow are installed as separate
packages under their own licences (MIT, BSD-3-Clause, Apache-2.0). The wheels of bolide contain the crates that it uses, and their licences.

---

## Troubleshooting

**`OMP: Error #15: Initializing libomp.dylib`**

Two OpenMP libraries are loaded in the same process — typical on macOS when PyTorch's `libomp` meets Homebrew or conda `llvm-openmp`. On macOS, importing `torchfits` sets `KMP_DUPLICATE_LIB_OK=TRUE` (unless it is already set) before PyTorch loads. Import `torchfits` first, or export that variable in the shell before `import torch`:

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
```

**`pip` tries to build bolide, or finds no version of it**

bolide has wheels for Linux (x86_64 and aarch64, glibc 2.28+) and macOS 14+ (Apple
Silicon arm64) on CPython 3.11 and later. Elsewhere, such as on musl Linux or on
macOS with x86_64, `pip` builds it from source, which needs Rust 1.89 or later and a C
compiler, and is not tested. Windows and free-threaded CPython builds are unsupported.

**`ImportError: torchfits was built for PyTorch 2.x.x but found PyTorch ...`**

An old torchfits wheel tied to one PyTorch minor. Upgrade torchfits: current
wheels work with every PyTorch from 2.12 on.
