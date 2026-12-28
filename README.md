# torchfits

[![PyPI](https://img.shields.io/pypi/v/torchfits)](https://pypi.org/project/torchfits/)
[![GitHub release](https://img.shields.io/github/v/release/astroai/torchfits?include_prereleases&label=latest%20release)](https://github.com/astroai/torchfits/releases)
[![Docs: stable](https://img.shields.io/badge/docs-stable-brightgreen)](https://astroai.github.io/torchfits/)
[![Docs: edge](https://img.shields.io/badge/docs-edge-orange)](https://astroai.github.io/torchfits/edge/)
[![CI](https://github.com/astroai/torchfits/actions/workflows/ci.yml/badge.svg)](https://github.com/astroai/torchfits/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Read and write FITS files as PyTorch tensors and Arrow tables. Cutouts,
`where=` filters, and a shell CLI are included. The files are read and written by
code in Rust that comes with the package, and torchfits needs no CFITSIO.
Arrow columns are zero-copy views over the decoded buffers, and header or
Arrow reads do not import PyTorch.

**Python 3.11–3.15** with **PyTorch 2.12 or newer**, without a compiler: Linux (x86_64, aarch64) and macOS Apple Silicon.

## Install

```bash
pip install torchfits
```

Files are decoded on the CPU, and `device="cuda"` / `"mps"` copies the tensor to the GPU. `pip install "torchfits[cloud]"` adds `s3://`, `gs://` and `az://` sources. For CPU-only installs, custom CUDA builds, or other PyTorch versions, see the [Installation guide](docs/install.md). Windows is unsupported; use WSL2.

## At a glance

| Task | API |
|---|---|
| Image → tensor | `torchfits.read("img.fits", device="cuda")` |
| Many cutouts → one tensor | `torchfits.read_cutouts("img.fits", 0, corners, 64)` |
| Cutouts from an open image, for PyTorch, JAX or NumPy | `torchfits.open_image("img.fits").cutouts(corners, 64, 64)` |
| Write a tensor | `torchfits.write("out.fits", tensor)` |
| Filter a catalog | `torchfits.table.read(..., where="MAG < 20")` |
| Columns as tensors | `torchfits.table.read_torch(..., where=...)` |
| Header without PyTorch | `torchfits.read_header("img.fits")` |
| Open a MEF | `with torchfits.open("mef.fits") as hdul: …` |
| Train | `torchfits.data.FitsImageDataset` / `FitsCutoutDataset` / `FitsTableDataset` + `make_loader` |
| Shell | `torchfits info` / `header` / `convert` / `cutout` / … |

## Quick start

```python
import torch
import torchfits

torchfits.write("image.fits", torch.randn(1024, 1024), overwrite=True)
image = torchfits.read("image.fits")

# 64 x 64 pixels around each position (x, y), as one tensor of shape (2, 64, 64)
centers = torch.tensor([[100, 200], [1000, 40]])
stamps = torchfits.read_cutouts("image.fits", 0, centers - 32, 64, fill=0)

torchfits.table.write(
    "catalog.fits",
    {"RA": [10.1, 10.2, 10.3], "DEC": [41.0, 41.1, 41.2], "MAG_G": [18.5, 21.0, 19.7]},
    overwrite=True,
)
bright = torchfits.table.read("catalog.fits", columns=["RA", "DEC"], where="MAG_G < 20")
```

```bash
torchfits info image.fits catalog.fits
torchfits convert catalog.fits out.parquet
torchfits cutout image.fits cutout.fits --box 100,100,256,256
```

The image of a compressed `.fits.fz` file is in HDU 1: `torchfits.read("image.fits.fz", hdu=1)`.
Upgrading from 1.4? See [what changes in 2.0](docs/migrate-2.0.md).

## Learn more

| | |
|---|---|
| [Documentation](https://astroai.github.io/torchfits/) | Quick start, Python workflows, API, CLI |
| [Cookbook](https://astroai.github.io/torchfits/cookbook/) | Every common task in torchfits, the CLI, astropy and fitsio, side by side |
| [Python workflows](https://astroai.github.io/torchfits/python-workflows/) | Which API for images, tables, cutouts, training |
| [Examples](https://astroai.github.io/torchfits/examples/) | Runnable scripts + transform plots |
| [Stamps of a catalog](https://astroai.github.io/torchfits/examples-ml/#catalog-stamps) | From RA and Dec to training batches in several bands |
| [torchfits-harness](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md) | Benchmarks against astropy, fitsio and the CFITSIO tools |
| [Changelog](https://astroai.github.io/torchfits/changelog/) | Release notes |

## Develop

Pixi-first (do not use bare `python` for project work):

```bash
git clone https://github.com/astroai/torchfits.git
cd torchfits
pixi install --locked
pixi run preflight-push   # fast gate while editing
pixi run test             # full unit suite
pixi run current-source-gate  # locked environment + complete local gate
```

Agent conventions: [`AGENTS.md`](AGENTS.md). Release process: [`docs/release.md`](docs/release.md).

## License

[MIT](LICENSE)
