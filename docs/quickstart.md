# Quick Start

The blocks on this page run as they stand, one after the other, in an empty
directory.

## Install

<!-- recipe: compile-only -->
```bash
pip install torchfits
```

`pip` also installs bolide, which reads and writes the files, so nothing needs
compiling. For CPU-only or specific CUDA builds of PyTorch, and the optional
`cloud` extra for `s3://`, `gs://` and `az://` URLs, see
[Installation](install.md).

## Write an image and a table

```python
import numpy as np
import torch

import torchfits

image = torch.randn(1024, 1024)
torchfits.write("science.fits", image, header={"OBJECT": "M31"}, overwrite=True)
torchfits.write("science.fits.fz", image, compress="RICE_1", overwrite=True)

rng = np.random.default_rng(0)
catalog = {
    "RA": rng.uniform(10, 11, 5000),
    "DEC": rng.uniform(41, 42, 5000),
    "MAG_G": rng.uniform(15, 25, 5000).astype("float32"),
    "TYPE": rng.choice(["STAR", "GALAXY"], 5000),
}
torchfits.table.write("catalog.fits", catalog, overwrite=True)
```

## Read an image

```python
image, header = torchfits.read("science.fits", return_header=True)
print(image.shape, image.dtype, header["OBJECT"])  # rows, then columns

# 64 x 64 pixels around each of three positions (x, y), as one tensor
centers = torch.tensor([[100, 200], [512, 512], [1000, 40]])
stamps = torchfits.read_cutouts("science.fits", 0, centers - 32, 64, fill=0)
print(stamps.shape)  # torch.Size([3, 64, 64])
```

A file has one or more HDUs, which hold an image or a table each. torchfits reads
HDU 0 unless you name another one, by its number or its `EXTNAME`. **The image of
a compressed `.fits.fz` file is in HDU 1**, and its HDU 0 is empty.
`torchfits info` shows what is where.

```python
with torchfits.open("science.fits.fz") as hdul:
    print(hdul)
compressed = torchfits.read("science.fits.fz", hdu=1)
```

`device=` copies the tensor to a GPU after the file has been read:

<!-- recipe: compile-only -->
```python
gpu_image = torchfits.read("science.fits", device="cuda")  # "mps" on Apple Silicon
```

## Read a table

```python
bright = torchfits.table.read(
    "catalog.fits", columns=["RA", "DEC"], where="MAG_G < 20 AND TYPE = 'GALAXY'"
)  # pyarrow.Table

# Columns as a dict of tensors
tensors = torchfits.table.read_torch("catalog.fits", columns=["RA", "MAG_G"])
print(tensors["MAG_G"].mean())
```

With pandas, which torchfits does not install, the pyarrow table becomes a data frame:

```python
import pandas as pd

frame: pd.DataFrame = bright.to_pandas()
```

## From the shell

```bash
torchfits info science.fits.fz catalog.fits
torchfits header science.fits -k OBJECT -k 'NAXIS*'
torchfits stats science.fits
torchfits cutout science.fits.fz cutout.fits --box 100,100,256,256
torchfits convert catalog.fits bright.parquet -w "MAG_G < 18"
torchfits verify science.fits
```

## Next

- [Cookbook](cookbook.md): every common task as a runnable recipe, with the
  CLI, astropy and fitsio equivalents.
- [Stamps of a catalog](examples-ml.md#catalog-stamps): from RA and Dec to
  training batches in several bands.
- [Machine Learning with FITS](examples-ml.md): datasets and loaders for
  training.
- [Python Workflows](python-workflows.md): multi-extension files, large tables,
  writing and transforms.
- [CLI Reference](cli.md) and [CLI Recipes](cli-recipes.md): every command,
  and the classic FITS tool each one replaces.
- [API Reference](api.md): every signature and parameter.
