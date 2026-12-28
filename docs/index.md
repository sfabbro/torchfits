---
template: home.html
title: FITS I/O for PyTorch Tensors and Tables
---

<div class="tf-below" markdown>

**torchfits** reads and writes FITS files as PyTorch tensors and Arrow tables. Cutouts and `where=` filters do not have to load the whole file.

---

## Core Capabilities

<div class="grid cards" markdown>

-   :material-cube-outline:{ .lg .middle } **N-D arrays**

    ---

    `torchfits.read` returns a tensor of any rank. `device="cuda"` or `"mps"` places it after the file is read.

    [:octicons-arrow-right-24: Core I/O Workflows](python-workflows.md#images-and-hdus)

-   :material-database-search:{ .lg .middle } **Tables**

    ---

    `where="MAG < 20"` returns an Arrow table. Polars, Pandas, and DuckDB can
    read it. The columns are zero-copy views over the decoded buffers, and this
    path does not import PyTorch.

    [:octicons-arrow-right-24: Table Workflows](python-workflows.md#tables-as-dataframes)

-   :material-telescope:{ .lg .middle } **Cutouts and training**

    ---

    Read a box from a large image without loading the rest. `Dataset` and `make_loader` feed a training loop.

    [:octicons-arrow-right-24: Machine Learning with FITS](examples-ml.md)

</div>

---

## At a Glance

=== "Images to Tensors"

    ```python
    import torchfits

    # Read an image HDU by EXTNAME. device= places the tensor after the read.
    tensor = torchfits.read_tensor("science.fits", hdu="SCI", device="cuda")
    print(f"Loaded tensor on {tensor.device} with shape {tensor.shape}")

    # The same HDU with its header cards
    data, header = torchfits.read("science.fits", hdu="SCI", return_header=True)
    print("Object:", header.get("OBJECT"))
    ```

=== "Stamps around Positions"

    ```python
    import torch

    import torchfits

    # 64 x 64 pixels around each (x, y); zeros where a stamp leaves the image
    centers = torch.tensor([[100, 200], [1000, 40]])
    stamps = torchfits.read_cutouts("science.fits", "SCI", centers - 32, 64, fill=0)
    print(stamps.shape)  # torch.Size([2, 64, 64])
    ```

    From RA and Dec to training batches: [Stamps of a catalog](examples-ml.md#catalog-stamps).

=== "Catalogs to DataFrames"

    ```python
    import polars as pl

    import torchfits

    table = torchfits.table.read("catalog.fits", where="MAG_G < 20.0")
    df = pl.from_arrow(table)
    ```

---

## Why torchfits?

| Capability | Astropy (`io.fits`) / `fitsio` | `torchfits` |
|---|---|---|
| **GPU Tensor Placement** | Manual host read $\rightarrow$ `.to(device)` copy | Host decode, then `device="cuda"` / `"mps"` places the tensor |
| **Catalog Query & Slicing** | astropy: load the table $\rightarrow$ boolean mask; fitsio: `where()` row indices $\rightarrow$ second read | One `where=` read returns an Arrow table; numeric comparisons are filtered while the rows are read |
| **Mosaic Cutouts** | Section indexing or full-frame slicing | `read_subset` reads only what a box covers, `read_cutouts` a batch of boxes in one call |
| **Machine Learning Pipelines** | Custom boilerplate wrapper classes | Native `FitsImageDataset` + multi-worker `make_loader` |
| **Command-Line Suite** | Disparate tools (`fitsinfo`, `fitsverify`, `fpack`) | One multi-core CLI: `torchfits info *.fits`, `torchfits verify --strict *.fits`, `torchfits compress *.fits --out-dir packed` |
| **Packaging & Installation** | May require local C compilation | Prebuilt wheels that need no FITS library |

Moving from astropy or fitsio? The [Cookbook](cookbook.md) shows each task
side by side. Benchmarks against them are in
[torchfits-harness](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md).

---

## Documentation Pathways

<div class="grid cards" markdown>

-   **Getting Started**

    ---

    - [Installation Guide](install.md) — Prebuilt wheels, CPU-only, CUDA builds, and source.
    - [Quick Start](quickstart.md) — Install, read an image and a table, the CLI.
    - [Cookbook](cookbook.md) — The common FITS tasks as runnable recipes, with the CLI, astropy and fitsio equivalents.
    - [Coming from astropy](migrate-astropy.md) / [fitsio, CFITSIO and the FITS tools](migrate-fitsio.md) — What changes besides the calls.
    - [Upgrading to 2.0](migrate-2.0.md) — What changes, and what replaces the names and URLs that 1.4 passed on to CFITSIO.
    - [Compatibility Matrix](compatibility.md) — Python, PyTorch, platforms, FITS format coverage, upgrading.

-   **User Guides**

    ---

    - [Python Workflows](python-workflows.md) — Best practices for images, tables, and datasets.
    - [CLI Guide](cli.md) — Every command and flag.
    - [CLI Recipes](cli-recipes.md) — The classic FITS tool commands and their `torchfits` equivalents.
    - [Open Images](open-images.md) — Cutouts from images that stay open, for PyTorch, JAX or NumPy: from a catalog to a training.
    - [Performance Guide](performance.md) — Which call for which access pattern.
    - [Transforms Gallery](examples-transforms.md) — Astronomical stretch and normalization gallery.

-   **Reference & Internals**

    ---

    - [API Reference](api.md) — Full signatures, parameters, and return types.
    - [Core I/O](api-core-io.md) & [Tables API](api-tables.md) — Detailed class & function docs.
    - [Evaluation](evaluation.md) — Where benchmarks and parity runs live.

</div>

<br>

<small>Docs channels: [stable](https://astroai.github.io/torchfits/) (latest release) · [edge](https://astroai.github.io/torchfits/edge/) (`main` tip).</small>

</div>
