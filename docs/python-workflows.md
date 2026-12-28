# Python Workflows

Practical patterns and best practices for working with FITS files in Python with PyTorch, PyArrow, and modern data science tools.

Moving from astropy or fitsio? The [Cookbook](cookbook.md) shows each task
side by side, and [Coming from astropy](migrate-astropy.md) /
[Coming from fitsio](migrate-fitsio.md) list what else changes.

---

## Workflow Selector

| Goal | Primary API | Key Benefit | Section |
|---|---|---|---|
| **Read image to Tensor** | `read_tensor(path, device="cuda")` | Host decode, then the tensor is placed on CPU/CUDA/MPS | [Images & HDUs](#images-and-hdus) |
| **Read image + Header** | `read(path, return_header=True)` | Unified access to pixel tensor and card dictionary | [Headers](#headers) |
| **Write Tensor to FITS** | `write(path, tensor, compress="RICE_1")` | Lossless / lossy tile compression & header preservation | [Writing Images](#writing-images) |
| **Filter & load catalogs** | `table.read(path, where="MAG < 20")` | PyArrow table of the matching rows and chosen columns | [Tables & Catalogs](#tables-as-dataframes) |
| **Catalog columns as Tensors** | `table.read_torch(path, columns=[...])` | Dictionary of PyTorch tensors ready for model inputs | [Tables as Tensors](#tables-as-tensors) |
| **Stream huge catalogs** | `table.scan(path, batch_size=50_000)` | Out-of-core chunked reader for datasets larger than RAM | [Streaming Large Catalogs](#streaming-large-catalogs) |
| **Write huge catalogs** | `table.writer(path)` / `table.write(path, batches)` | Out-of-core, atomic table writes (e.g. Parquet → FITS) | [Writing Large Catalogs](#writing-large-catalogs) |
| **Extract image cutouts** | `read_subset(path, hdu, x1, y1, x2, y2)` | Fast bounding box extraction without loading full frame | [Cutouts](#cutouts-and-mefs) |
| **Many cutouts** | `read_cutouts(path, hdu, corners, size)` | All stamps in one call, on all threads | [Many cutouts](#many-cutouts) |
| **Images that stay open** | `open_image(path)` | Cutouts and boxes in some µs, also from many images at once, for PyTorch, JAX or NumPy | [Open Images](open-images.md) |
| **Multi-Extension FITS (MEF)** | `with torchfits.open(path) as hdul:` | Pythonic HDUList navigation by index or EXTNAME | [HDULists](#mef) |
| **PyTorch DataLoader pipelines** | `FitsImageDataset` + `make_loader` | Multi-worker parallel data loading for deep learning | [Datasets & Loaders](#datasets-and-loaders) |
| **Image stretches & transforms** | `torchfits.transforms` | Differentiable transforms (Arcsinh, ZScale, SigmaClip) | [Transforms](#transforms) |

---

## 1. Reading and Writing Images {#images-and-hdus}

### Reading Images as PyTorch Tensors

`torchfits.read_tensor` reads an IMAGE HDU directly into a `torch.Tensor`. The file is decoded on the host; the `device` argument then copies the tensor to a GPU or Apple Silicon (MPS):

```python
import torchfits

# Read primary image HDU (HDU 0) onto CPU
image = torchfits.read_tensor("science.fits", hdu=0)
print(f"Shape: {image.shape}, Dtype: {image.dtype}, Device: {image.device}")

# Copied to the GPU after the read (device="mps" on Apple Silicon)
gpu_image = torchfits.read_tensor("science.fits", hdu=0, device="cuda")

# Select HDU by extension name (EXTNAME)
sci_image = torchfits.read_tensor("mef_survey.fits", hdu="SCI")
```

### Writing Images {#writing-images}

`torchfits.write` saves PyTorch tensors or NumPy arrays to FITS format, with optional tile compression and custom headers:

```python
import torch
import torchfits

tensor = torch.randn(1024, 1024, dtype=torch.float32)

# Write uncompressed FITS
torchfits.write("output.fits", tensor, overwrite=True)

# Write tile-compressed FITS using RICE_1 (creates smaller, fast-reading files)
torchfits.write("compressed.fits", tensor, compress="RICE_1", overwrite=True)

# fpack-style controls: tile size, quantization level, reproducible dither
torchfits.write(
    "tuned.fits",
    tensor,
    compress="RICE_1",
    tile_shape=(128, 128),
    quantize_level=16,
    dither_seed=42,
    overwrite=True,
)
```

`RICE_1`, `GZIP_2`, `HCOMPRESS_1` and `BZIP2_1` quantize float images
(lossy), `GZIP_1` keeps them exact, and `PLIO_1` takes only non-negative
integer images below 2²⁴. Integers are lossless with every codec. The
tile-compression keywords are described under
[`write()`](api-core-io.md#write); [`example_fpack_compression.py`](published-examples/example_fpack_compression.py)
runs them next to the matching `torchfits compress` flags.

### Writing Images Larger than Memory {#writing-large-images}

`torchfits.image.writer` builds a mosaic or cube one section at a time and
publishes the file only when it closes cleanly:

```python
import torch
import torchfits

ny, nx = 4096, 4096  # the same code writes images far larger than memory

with torchfits.image.writer(
    "mosaic.fits",
    (ny, nx),
    torch.float32,
    header={"OBJECT": "M31"},
    checksum=True,
    overwrite=True,
) as w:
    for y in range(0, ny, 512):
        band = torch.randn(512, nx)  # e.g. one strip of reprojected exposures
        w.write(band)

# Tile-compressed (RICE_1): the same bands, encoded on all cores
with torchfits.image.writer(
    "mosaic.fits.fz",
    (ny, nx),
    torch.float32,
    compress="RICE_1",
    tile_shape=(128, 128),
    overwrite=True,
) as w:
    for y in range(0, ny, 512):
        w.write(torch.randn(512, nx))
```

Uncompressed images also take boxes in any order (`w.write(block, start=(y, x))`);
see [`image.writer()`](api-core-io.md#imagewriter) for the rules.

---

## 2. Working with FITS Headers {#headers}

Use `torchfits.read(..., return_header=True)` or `torchfits.read_header(...)` to access metadata:

```python
import torchfits

# Read image data and header together
image, header = torchfits.read("science.fits", hdu=0, return_header=True)

# Inspect header keywords
print("Object:", header.get("OBJECT"))
print("Exposure time:", header.get("EXPTIME", 0.0))

# Iterate over keywords
for key, value in header.items():
    print(f"{key} = {value}")

# Read header only without loading pixel data
header_only = torchfits.read_header("science.fits", hdu=0)
```

To set keywords when writing a file, pass `header=`:

```python
import torch
import torchfits

image_data = torch.randn(256, 256, dtype=torch.float32)
header = {
    "OBJECT": "M31",
    "OBSERVER": "Astronomer",
    "HISTORY": "Calibrated with flat field",
}
torchfits.write("calibrated.fits", image_data, header=header, overwrite=True)
```

To edit the keywords of a file that already exists, call
`torchfits.update_header(path, {"KEY": value}, hdu=...)`; see
[Edit a header keyword](cookbook.md#edit-a-header-keyword).

---

## 3. Catalogs and Tables {#tables-as-dataframes}

### Tables as DataFrames & Astropy Tables

`torchfits.table.read` decodes binary and ASCII tables into a `pyarrow.Table`.
`columns=` decodes only the named columns and `where=` keeps only the rows that
match an SQL-like expression ([Row filters](api-tables.md#row-filters-where)):

```python
import polars as pl
import torchfits

# Four columns, only the rows that pass the filter
table = torchfits.table.read(
    "catalog.fits",
    hdu=1,
    columns=["RA", "DEC", "MAG_G", "CLASS_STAR"],
    where="MAG_G < 20.0 AND CLASS_STAR > 0.8",
)
print(f"Loaded {table.num_rows} rows.")

# Export to Pandas or Polars
df_pandas = table.to_pandas()
df_polars = pl.from_arrow(table)

# Astropy is optional and is not installed with torchfits.
# pip install astropy
astropy_table = torchfits.table.read_astropy(
    "catalog.fits", hdu=1, where="MAG_G < 20.0"
)

# Write Astropy Tables or DataFrames directly back to FITS
torchfits.table.write("filtered.fits", astropy_table, overwrite=True)
```

### Tables as Tensors {#tables-as-tensors}

If you are training models on tabular catalog features, `torchfits.table.read_torch` returns a dictionary of PyTorch tensors:

```python
import torchfits

# Load table columns directly as a dictionary of PyTorch tensors
tensors = torchfits.table.read_torch(
    "catalog.fits",
    hdu=1,
    columns=["RA", "DEC", "FLUX"],
    where="FLUX > 10.0",
)

ra_tensor = tensors["RA"]  # torch.Tensor
flux_tensor = tensors["FLUX"]  # torch.Tensor
```

`read_torch`'s `where=` takes comparisons, `BETWEEN` and `AND` only; for `OR`,
`IN`, `NOT` or `IS NULL`, use `table.read` or `table.scan_torch`.

### Streaming Large Catalogs {#streaming-large-catalogs}

For catalogs that exceed available RAM, `torchfits.table.scan` iterates over batches of rows without loading the entire catalog:

```python
import torchfits

# Stream through a multi-million row catalog in chunks of 50,000 rows
for batch in torchfits.table.scan(
    "huge_catalog.fits", hdu=1, batch_size=50_000, columns=["RA", "DEC"]
):
    # batch is a pyarrow.RecordBatch
    process_batch(batch)
```

`where=` filters each batch window as it streams, and
`table.scan_torch(path, where=...)` yields the matching rows as tensors.

### Writing Large Catalogs {#writing-large-catalogs}

`torchfits.table.writer` is the write-side counterpart: it writes a table one
batch at a time and publishes the file only when the stream completes, so a
failure leaves no partial file. `table.write` takes a stream of batches the
same way:

```python
import pyarrow.parquet as pq
import torchfits

# Filter one FITS table into another, batch by batch. With the metadata, the
# units and the nulls of the columns go along.
batches = torchfits.table.scan(
    "huge_catalog.fits", where="MAG_G < 18", include_fits_metadata=True
)
with torchfits.table.writer("bright.fits", extname="BRIGHT", overwrite=True) as w:
    for batch in batches:
        w.write(batch)

# Parquet -> FITS without loading the Parquet file
batches = pq.ParquetFile("huge_catalog.parquet").iter_batches(batch_size=100_000)
torchfits.table.write("from_parquet.fits", batches, overwrite=True)
```

See [`table.writer()`](api-tables.md#tablewriter) for the layout and null
rules, and [`example_table_streaming_write.py`](published-examples/example_table_streaming_write.py).

---

## 4. Fast Image Cutouts {#cutouts-and-mefs}

### Single Cutout

`torchfits.read_subset` extracts a rectangular sub-region without reading unneeded pixel blocks:

```python
import torchfits

# Coordinates use 0-based, half-open indexing [x1, y1, x2, y2)
cutout = torchfits.read_subset(
    "giant_mosaic.fits",
    hdu=0,
    x1=100,
    y1=100,
    x2=228,
    y2=228,
)
print(cutout.shape)  # torch.Size([128, 128])
```

### Many Cutouts {#many-cutouts}

`torchfits.read_cutouts` cuts many stamps of one size out of an image, in one call and
on several threads:

```python
import torch
import torchfits

corners = torch.tensor([[100, 100], [200, 200], [-20, 900]])  # first column, first row
stamps = torchfits.read_cutouts("survey_mosaic.fits", 0, corners, 128, fill=0)
print(stamps.shape)  # torch.Size([3, 128, 128]); zeros outside of the image
```

From RA and Dec to these corners: [Cut out sky positions](cookbook.md#cut-out-sky-positions).
In a training loop: [Stamps of a catalog](examples-ml.md#catalog-stamps).

A program that comes back to the same images keeps them open with
[`torchfits.open_image`](open-images.md). Its `cutouts()` returns arrays of PyTorch, JAX
or NumPy, and `torchfits.image.cutouts()` reads from many images in one call.

### Reusable Subset Reader {#reusable-subset-reader}

Files that were read last stay open on their own, so a loop over `read_subset` needs
no reader. `open_subset_reader` keeps one file open until you close it, whatever else
is read in between:

```python
import torchfits

with torchfits.open_subset_reader("survey_mosaic.fits", hdu=0) as reader:
    stamp = reader.read_subset(100, 100, 228, 228)
    stamps = reader.read_cutouts([(100, 100), (200, 200)], 128)
```

### Remote Files over HTTP(S) {#remote-files}

Every reader above also takes an `http://` or `https://` URL and fetches
only what the call needs, with HTTP Range requests: the headers, then the
rows a cutout covers (only the tiles it intersects, for a tile-compressed
image), the one HDU a `read` asks for, or the row window and columns of a
table read (`row_slice=`, `columns=`, `where=`). A 256 x 256 cutout of a
large compressed mosaic or a 1 % row window of a big catalog costs a few
requests and a few MB instead of the whole file, with results identical to
reading the downloaded file. Fetched bytes stay in a byte-range cache, so
repeated cutouts from the same file reuse its headers and tiles. See
[Remote files](api-core-io.md#remote-files) for the details, the cache
settings, and `TORCHFITS_HTTP_PARTIAL=0` to download whole files instead.
With the `cloud` extra the same calls read `s3://`, `gs://` and `az://`
objects ([Object stores](api-remote.md#object-stores)).

---

## 5. Multi-Extension FITS (HDUList) {#mef}

`torchfits.open` provides a context manager for navigating Multi-Extension FITS files:

```python
import torchfits

with torchfits.open("observation.fits") as hdul:
    print(f"Total HDUs: {len(hdul)}")

    # Access HDUs by integer index
    primary_header = hdul[0].header

    # Access HDUs by extension name (EXTNAME)
    science_data = hdul["SCI"].to_tensor()
    catalog_dict = hdul["CATALOG"].read()

    # Iterate through all extensions
    for i, hdu in enumerate(hdul):
        extname = hdu.header.get("EXTNAME", f"HDU_{i}")
        print(f"HDU {i}: {extname} ({type(hdu).__name__})")
```

---

## 6. Machine Learning Datasets and Loaders {#datasets-and-loaders}

The `torchfits.data` module provides native PyTorch `Dataset` implementations optimized for multi-worker DataLoaders.

```python
from torchfits.data import FitsImageDataset, make_loader
from torchfits.transforms import ArcsinhStretch, Compose, ZScaleNormalize

# Define preprocessing pipeline
pipeline = Compose(
    [
        ArcsinhStretch(a=0.05),
        ZScaleNormalize(),
    ]
)

# Create Dataset across survey image files
dataset = FitsImageDataset(
    "data/survey/*.fits",
    hdu=0,
    label_key="CLASS_ID",
    transform=pipeline,
)

loader = make_loader(dataset, batch_size=2, num_workers=4, shuffle=True)

# Multi-worker loaders need the `__main__` guard: macOS (and any `spawn`
# start method) re-imports this module in each worker, so an unguarded
# top-level loop builds a second loader there and the workers die with
# "DataLoader worker exited unexpectedly".
if __name__ == "__main__":
    for batch_images, batch_labels in loader:
        pass  # training step
```

Catalogs have their own datasets: `FitsTableDataset` for shuffled row access
(`lazy=True` reads cached row blocks on demand instead of loading the table)
and `FitsTableIterableDataset` for streaming passes; both take `where=`. See
[Data](api-data.md#fitstabledataset) and
[`example_lazy_table_dataset.py`](published-examples/example_lazy_table_dataset.py).

---

## 7. Astronomical Transforms and Preprocessing {#transforms}

The `torchfits.transforms` module provides astronomical stretch, scaling, and normalization functions designed for tensors:

```python
import torchfits
from torchfits.transforms import (
    ArcsinhStretch,
    Compose,
    LogStretch,
    PercentileClipNormalize,
    SigmaClip,
    ZScaleNormalize,
    lupton_rgb,
    rgb,
)

image = torchfits.read_tensor("science.fits", hdu=0)

# Apply Arcsinh contrast stretch
stretched = ArcsinhStretch(a=0.1)(image)

# Sigma-clip, log-stretch, then scale the 1st-99th percentile to [0, 1]
transform_pipeline = Compose(
    [
        SigmaClip(n_sigma=3.0),
        LogStretch(),
        PercentileClipNormalize(lower_pct=1.0, upper_pct=99.0),
    ]
)
processed = transform_pipeline(image)

# Combine filter images into colour RGB (shortest wavelength first)
g = r = i = image
rgb_img = rgb(g, r, i)
# Astropy-parity Lupton (reddest first)
lupton = lupton_rgb(i, r, g, Q=8.0, stretch=0.5)
```

---

## Next Steps

- [Cookbook](cookbook.md): Each common task as a runnable recipe, with its CLI, astropy and fitsio equivalents.
- [API Reference](api.md): Complete module documentation and parameter details.
- [Transform Gallery](examples-transforms.md): Visual before/after gallery of astronomical transforms.
- [CLI Reference](cli.md): Fast command-line inspection and batch processing.
