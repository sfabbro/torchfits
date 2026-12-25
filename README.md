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
[rawlight](https://github.com/astroai/rawlight), which is in the wheel.
Arrow columns are zero-copy views over the decoded buffers, and header or
Arrow reads do not import PyTorch.

Prebuilt wheels for **Python 3.11–3.15** with **PyTorch 2.12 or newer**: Linux (x86_64, aarch64) and macOS Apple Silicon.

## Install

```bash
pip install torchfits
```

Prebuilt wheels decode FITS on the host, then `device="cuda"` / `"mps"` copies the tensor onto the GPU when those runtimes are available. `pip install "torchfits[cloud]"` adds `s3://`, `gs://` and `az://` sources. For CPU-only installs, custom CUDA builds, or other PyTorch versions, see the [Installation guide](docs/install.md). Windows is unsupported; use WSL2.

## At a glance

| Task | API |
|---|---|
| Image → tensor | `torchfits.read_tensor("img.fits", device="cuda")` |
| Write a tensor | `torchfits.write("out.fits", tensor)` |
| Filter a catalog | `torchfits.table.read(..., where="MAG < 20")` |
| Columns as tensors | `torchfits.table.read_torch(..., where=...)` |
| Header without PyTorch | `torchfits.read_header("img.fits")` |
| Open a MEF | `with torchfits.open("mef.fits") as hdul: …` |
| Train | `torchfits.data.FitsImageDataset` + `make_loader(..., num_workers=4)` |
| Shell | `torchfits info` / `header` / `convert` / `cutout` / … |

## Quick start

```python
import torchfits

tensor = torchfits.read_tensor("image.fits", hdu=0, device="cpu")

table = torchfits.table.read(
    "catalog.fits",
    columns=["RA", "DEC", "MAG_G"],
    where="MAG_G < 20.0",
)
```

```bash
torchfits info science.fits
torchfits convert catalog.fits out.parquet --hdu 1
torchfits cutout 'science.fits[100:256,100:256]' cutout.fits
```

## Learn more

| | |
|---|---|
| [Documentation](https://astroai.github.io/torchfits/) | Quick start, Python workflows, API, CLI |
| [Cookbook](https://astroai.github.io/torchfits/cookbook/) | Every common task in torchfits, the CLI, astropy and fitsio, side by side |
| [Python workflows](https://astroai.github.io/torchfits/python-workflows/) | Which API for images, tables, cutouts, training |
| [Examples](https://astroai.github.io/torchfits/examples/) | Runnable scripts + transform plots |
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
