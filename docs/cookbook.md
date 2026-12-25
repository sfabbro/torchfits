# Cookbook

The common FITS tasks, each as the shortest torchfits recipe in Python and on
the command line, next to the astropy and fitsio code that does the same job.
Run the blocks top to bottom in one directory: each one works on the files
the earlier ones made. The docs test suite does exactly that
(`tests/test_docs_recipes.py`); the astropy and fitsio blocks run where those
packages are installed and are compiled everywhere else.

Moving a codebase over? [Coming from astropy](migrate-astropy.md) and
[Coming from fitsio](migrate-fitsio.md) list what changes besides the calls:
types, axis order, scaling, errors. Timings of each task against astropy,
fitsio and the CFITSIO tools are in the
[torchfits-harness scorecard](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md).

## Sample files

A 2048 × 2048 image, a 9-HDU multi-extension file, a 200,000-row catalog
with 8 columns and 64 small stamps:

```python
from pathlib import Path

import numpy as np
import torch

import torchfits
from torchfits import HDUList, TensorHDU

rng = np.random.default_rng(0)
image = torch.from_numpy(rng.normal(100.0, 5.0, (2048, 2048)).astype("float32"))
torchfits.write("image.fits", image, header={"OBJECT": "M31"}, overwrite=True)

HDUList(
    [TensorHDU(image[:16, :16], header={"TELESCOP": "CFHT"})]
    + [TensorHDU(image[:256, :256], header={"EXTNAME": f"CCD{i}"}) for i in range(8)]
).write("mef.fits", overwrite=True)

n = 200_000
torchfits.table.write(
    "catalog.fits",
    {
        "ID": np.arange(n),
        "RA": rng.uniform(0, 360, n),
        "DEC": rng.uniform(-90, 90, n),
        "MAG": rng.uniform(14, 26, n).astype("float32"),
        "MAGERR": rng.uniform(0, 0.2, n).astype("float32"),
        "FLUX": rng.lognormal(0, 1, n).astype("float32"),
        "CLASS": rng.integers(0, 3, n).astype("int16"),
        "FLAGS": rng.integers(0, 256, n).astype("int32"),
    },
    overwrite=True,
)

Path("stamps").mkdir(exist_ok=True)
for i in range(64):
    torchfits.write(f"stamps/{i:02d}.fits", image[:64, i : i + 64], overwrite=True)
```

## Open and inspect

List the HDUs of a multi-extension file and read one header.

=== "torchfits"

    ```python
    import torchfits

    with torchfits.open("mef.fits") as hdul:
        print(hdul)  # one line per HDU, like astropy's hdul.info()
        header = hdul["CCD3"].header
    assert header["NAXIS1"] == 256

    # One header or a few values, without opening the file as a whole
    header = torchfits.read_header("mef.fits", "CCD3")
    assert torchfits.read_shape("mef.fits", "CCD3") == (-32, (256, 256))  # BITPIX, shape
    assert torchfits.read_keys("image.fits", ["OBJECT"]) == {"OBJECT": "M31"}
    assert torchfits.read_nrows("catalog.fits", 1) == 200_000
    ```

=== "CLI"

    ```bash
    torchfits info mef.fits
    torchfits header mef.fits -e 4 -k EXTNAME -k 'NAXIS*'
    ```

=== "astropy"

    ```python
    from astropy.io import fits

    with fits.open("mef.fits") as hdul:
        hdul.info()
        header = hdul["CCD3"].header
    ```

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("mef.fits") as fits:
        print(fits)
        header = fits["CCD3"].read_header()
    ```

`torchfits.open()` reads every header when it opens the file, and no data
until you ask for `.data`. `read_header()`, `read_keys()`, `read_shape()` and
`read_nrows()` read only what they return.

## Read an image

A whole image as a `torch.Tensor`.

=== "torchfits"

    ```python
    import torchfits

    image = torchfits.read("image.fits")  # torch.Tensor, native byte order
    image, header = torchfits.read("image.fits", return_header=True)
    assert image.shape == (2048, 2048) and header["OBJECT"] == "M31"

    ccd = torchfits.read("mef.fits", hdu="CCD3")  # by EXTNAME or index
    ```

=== "astropy"

    ```python
    import torch
    from astropy.io import fits

    data, header = fits.getdata("image.fits", header=True)
    # FITS is big-endian; torch.from_numpy refuses a non-native byte order
    image = torch.from_numpy(data.astype(data.dtype.newbyteorder("=")))
    ```

=== "fitsio"

    ```python
    import fitsio
    import torch

    data, header = fitsio.read("image.fits", header=True)
    image = torch.from_numpy(data)
    ```

`device="cuda"` (or `"mps"`) decodes on the host, then copies the tensor to
the GPU. `read_tensor()` is the variant that only reads images, and
`raw_scale=True` returns the stored integers of a scaled image without
applying `BSCALE`/`BZERO`.

## Cut out a region

64 × 64 pixels with their corner at column 1000, row 500.

=== "torchfits"

    ```python
    import torch

    import torchfits

    # (x1, y1, x2, y2): 0-based, half-open, x = column
    stamp = torchfits.read_subset("image.fits", 0, 1000, 500, 1064, 564)
    assert stamp.shape == (64, 64)
    assert torch.equal(stamp, torchfits.read("image.fits")[500:564, 1000:1064])

    # Many cutouts of one size: the first column and row of each
    corners = [(x, 0) for x in range(0, 512, 64)]
    stamps = torchfits.read_cutouts("image.fits", 0, corners, 64)
    assert stamps.shape == (8, 64, 64)
    ```

=== "CLI"

    ```bash
    # 0-based, half-open box x1,y1,x2,y2
    torchfits cutout image.fits stamp.fits --box 1000,500,1064,564
    # 1-based, inclusive CFITSIO section: the same pixels
    torchfits cutout 'image.fits[1001:1064,501:564]' stamp_section.fits
    ```

=== "astropy"

    ```python
    from astropy.io import fits

    with fits.open("image.fits") as hdul:
        stamp = hdul[0].section[500:564, 1000:1064]  # rows, then columns
    assert stamp.shape == (64, 64)
    ```

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("image.fits") as fits:
        stamp = fits[0][500:564, 1000:1064]
    ```

`read_subset()` reads only the rows the box covers, only the tiles it
touches of a compressed image, and only those byte ranges of an `https://`
or `s3://` URL. A compressed image is in HDU 1 of its file, not in HDU 0.

## Cut out sky positions

64 × 64 pixels around each of 1,000 positions in RA and Dec. torchfits has no
world coordinates: `astropy.wcs` turns the positions into pixels, and
`read_cutouts()` reads all stamps in one call. First an image that knows where it is
on the sky, and positions on it, of which some are near an edge:

```python
import numpy as np
import torch

import torchfits

sky = {
    "CTYPE1": "RA---TAN",
    "CTYPE2": "DEC--TAN",
    "CRVAL1": 10.0,
    "CRVAL2": 41.0,
    "CRPIX1": 1024.5,
    "CRPIX2": 1024.5,
    "CD1_1": -7.3e-5,
    "CD2_2": 7.3e-5,
}
pixels = torch.randn(2048, 2048)
torchfits.write("sky.fits.fz", pixels, compress="RICE_1", header=sky, overwrite=True)
rng = np.random.default_rng(1)
ra, dec = rng.uniform(9.91, 10.09, 1000), rng.uniform(40.93, 41.07, 1000)
```

=== "torchfits"

    ```python
    import numpy as np
    from astropy.wcs import WCS

    import torchfits

    # decompress=True: the header of the image, not of the table of its tiles
    wcs = WCS(torchfits.read_header("sky.fits.fz", 1, decompress=True))
    x, y = wcs.world_to_pixel_values(ra, dec)  # counted from 0, as in Python
    corners = np.stack([x, y], axis=1).round() - 32

    # fill= is the value of pixels outside of the image; without it, a stamp
    # that reaches over an edge is an error
    stamps = torchfits.read_cutouts("sky.fits.fz", 1, corners, 64, fill=0)
    assert stamps.shape == (1000, 64, 64)  # the positions are at stamps[:, 32, 32]
    ```

=== "astropy"

    ```python
    import numpy as np
    from astropy.io import fits
    from astropy.nddata import Cutout2D
    from astropy.wcs import WCS

    with fits.open("sky.fits.fz") as hdul:
        data = hdul[1].data
        columns, rows = WCS(hdul[1].header).world_to_pixel_values(ra, dec)
    cut = [
        Cutout2D(data, center, 64, mode="partial", fill_value=0).data
        for center in zip(columns.round(), rows.round())
    ]
    assert np.stack(cut).shape == (1000, 64, 64)  # the same pixels
    ```

A position outside of the image gives a stamp of `fill`. To leave it out, keep only
the rows of `corners` that you want. (`Cutout2D` with a `SkyCoord` rounds in another
way, so its stamps can begin one pixel later.) For several bands, masks, labels and a
`DataLoader`, see [Stamps of a catalog](examples-ml.md#catalog-stamps).

## Read a table subset

Two of eight columns, rows 100,000 to 101,000.

=== "torchfits"

    ```python
    import torchfits

    subset = torchfits.table.read(
        "catalog.fits", columns=["RA", "MAG"], row_slice=(100_000, 101_000)
    )  # pyarrow.Table; rows=[...] takes explicit row indices
    assert subset.num_rows == 1000 and subset.column_names == ["RA", "MAG"]

    tensors = torchfits.table.read_torch(
        "catalog.fits", columns=["RA", "MAG"], start_row=100_001, num_rows=1000
    )  # dict[str, torch.Tensor]; start_row is 1-based, as in CFITSIO
    assert tensors["RA"].shape == (1000,)
    ```

=== "CLI"

    ```bash
    torchfits convert catalog.fits subset.parquet -c RA,MAG --row-slice 100000:101000
    ```

=== "astropy"

    ```python
    from astropy.table import Table

    cat = Table.read("catalog.fits", hdu=1)
    subset = cat["RA", "MAG"][100_000:101_000]
    ```

=== "fitsio"

    ```python
    import fitsio
    import numpy as np

    subset = fitsio.read(
        "catalog.fits", ext=1, columns=["RA", "MAG"], rows=np.arange(100_000, 101_000)
    )
    ```

torchfits reads only the requested columns and rows. Tables come back as
Arrow (`table.read`), a dict of tensors (`table.read_torch`), Polars
(`table.read_polars`) or an astropy `Table` (`table.read_astropy`, astropy
installed).

## Filter rows

Rows with `MAG < 18` and `CLASS == 1`, selected inside the reader.

=== "torchfits"

    ```python
    import torchfits

    bright = torchfits.table.read("catalog.fits", where="MAG < 18 AND CLASS == 1")
    assert all(m < 18 for m in bright["MAG"].to_pylist())

    # Larger than memory: one batch at a time
    total = 0
    for batch in torchfits.table.scan("catalog.fits", where="MAG < 18 AND CLASS == 1"):
        total += batch.num_rows
    assert total == bright.num_rows
    ```

=== "CLI"

    ```bash
    torchfits convert catalog.fits bright.fits --where "MAG < 18 AND CLASS == 1"
    ```

=== "astropy"

    ```python
    from astropy.table import Table

    cat = Table.read("catalog.fits", hdu=1)
    bright = cat[(cat["MAG"] < 18) & (cat["CLASS"] == 1)]
    ```

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("catalog.fits") as fits:
        index = fits[1].where("MAG < 18 && CLASS == 1")
        bright = fits[1].read(rows=index)
    ```

`where=` takes a SQL-style predicate (`AND`, `OR`, `NOT`, `IN`, `BETWEEN`,
`IS NULL`; `&&` and `||` are accepted too) and works the same in
`table.scan()`, `table.scan_torch()`, the table datasets and the CLI's
`convert -w`; `table.read_torch()` takes only comparisons, `BETWEEN` and
`AND`. Nulls follow SQL rules; see
[Row filters](api-tables.md#row-filters-where).

## Convert

The whole catalog to Parquet, and a Parquet file back to FITS (streamed,
one batch at a time).

=== "torchfits"

    ```python
    import pyarrow.parquet as pq

    import torchfits

    torchfits.table.write_parquet("catalog.parquet", "catalog.fits")
    torchfits.table.write(
        "roundtrip.fits", pq.ParquetFile("catalog.parquet").iter_batches()
    )
    ```

=== "CLI"

    ```bash
    torchfits convert catalog.fits catalog_cli.parquet
    torchfits convert catalog.fits catalog.csv -c ID,RA,DEC
    ```

=== "astropy"

    ```python
    from astropy.table import Table

    Table.read("catalog.fits", hdu=1).write(
        "catalog_astropy.parquet", format="parquet", overwrite=True
    )
    ```

`torchfits convert` writes Parquet, CSV, TSV, Arrow IPC, VOTable or FITS
(the format follows the output's extension, or `--to`).

## Write an image and a table

A 1024 × 1024 `float32` image with a header keyword, and a two-column table.

=== "torchfits"

    ```python
    import numpy as np
    import torch

    import torchfits

    torchfits.write(
        "out.fits", torch.zeros(1024, 1024), header={"OBJECT": "M31"}, overwrite=True
    )
    torchfits.table.write(
        "cat.fits",
        {"RA": np.array([10.0, 11.0]), "DEC": np.array([-5.0, -6.0])},
        overwrite=True,
    )
    assert torchfits.read_nrows("cat.fits", 1) == 2
    ```

=== "astropy"

    ```python
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    hdu = fits.PrimaryHDU(np.zeros((1024, 1024), dtype=np.float32))
    hdu.header["OBJECT"] = "M31"
    hdu.writeto("out_astropy.fits", overwrite=True)

    Table({"RA": [10.0, 11.0], "DEC": [-5.0, -6.0]}).write(
        "cat_astropy.fits", overwrite=True
    )
    ```

=== "fitsio"

    ```python
    import fitsio
    import numpy as np

    image = np.zeros((1024, 1024), dtype=np.float32)
    fitsio.write("out_fitsio.fits", image, header={"OBJECT": "M31"}, clobber=True)

    cat = np.zeros(2, dtype=[("RA", "f8"), ("DEC", "f8")])
    fitsio.write("cat_fitsio.fits", cat, clobber=True)
    ```

Writes take tensors (on any device) or NumPy arrays, and tables as a dict of
columns, Arrow, Polars, pandas or an astropy `Table`. Each of these is atomic
([Atomic writes](api-core-io.md#atomic-writes)) and `overwrite=False`, the
default, never replaces a file. For outputs larger than memory, `torchfits.image.writer()` and
`torchfits.table.writer()` write one section or batch at a time.

## Write several HDUs

An image, its weights and a catalog of its objects in one file, each with a header.

=== "torchfits"

    ```python
    import numpy as np
    import torch

    from torchfits import HDUList, TableHDU, TensorHDU

    objects = {
        "ID": np.arange(3),
        "NAME": ["a", "bc", "def"],  # text
        "SPECTRUM": np.zeros((3, 100), dtype="float32"),  # 100 numbers in each row
    }
    HDUList(
        [
            TensorHDU(torch.zeros(512, 512), header={"OBJECT": "M31", "EXPTIME": 300.0}),
            TensorHDU(torch.ones(512, 512), header={"EXTNAME": "WEIGHT"}),
            TableHDU(objects, header={"EXTNAME": "OBJECTS"}),
        ]
    ).write("several.fits", overwrite=True)

    with torchfits.open("several.fits") as hdul:
        print(hdul)
    spectra = torchfits.table.read_torch("several.fits", hdu="OBJECTS")["SPECTRUM"]
    assert spectra.shape == (3, 100)
    ```

=== "CLI"

    ```bash
    torchfits info several.fits
    ```

=== "astropy"

    ```python
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    primary = fits.PrimaryHDU(np.zeros((512, 512), dtype=np.float32))
    primary.header["OBJECT"] = "M31"
    weight = fits.ImageHDU(np.ones((512, 512), dtype=np.float32), name="WEIGHT")
    rows = Table({"ID": [0, 1, 2], "NAME": ["a", "bc", "def"]})
    table = fits.BinTableHDU(rows, name="OBJECTS")
    fits.HDUList([primary, weight, table]).writeto("several_astropy.fits", overwrite=True)
    ```

=== "fitsio"

    ```python
    import fitsio
    import numpy as np

    with fitsio.FITS("several_fitsio.fits", "rw", clobber=True) as fits:
        fits.write(np.zeros((512, 512), dtype="f4"), header={"OBJECT": "M31"})
        fits.write(np.ones((512, 512), dtype="f4"), extname="WEIGHT")
        rows = np.zeros(3, dtype=[("ID", "i8"), ("NAME", "S3")])
        fits.write(rows, extname="OBJECTS")
    ```

To add to a file that exists, `torchfits.insert_hdu()` puts in an HDU, and
`table.writer(path, append=True)` a table at the end.

## Compress

A 1024 × 1024 `int16` image with RICE_1 (lossless for integers), and the
float image with fpack's controls.

=== "torchfits"

    ```python
    import torch

    import torchfits

    counts = torch.randint(0, 4000, (1024, 1024), dtype=torch.int16)
    torchfits.write("counts.fits.fz", counts, compress="RICE_1", overwrite=True)
    assert torch.equal(torchfits.read("counts.fits.fz", hdu=1), counts)

    image = torchfits.read("image.fits")
    torchfits.write(
        "image_q.fits.fz",
        image,
        compress="RICE_1",
        tile_shape=(64, 64),
        quantize_level=16,
        dither_seed=42,
        overwrite=True,
    )
    assert torchfits.read("image_q.fits.fz", hdu=1).shape == image.shape
    ```

=== "CLI"

    ```bash
    torchfits compress image.fits -o image.fits.fz --algorithm RICE_1
    torchfits decompress image.fits.fz -o image_back.fits
    ```

=== "astropy"

    ```python
    from astropy.io import fits

    data = fits.getdata("image.fits")
    comp = fits.CompImageHDU(data, compression_type="RICE_1", tile_shape=(64, 64))
    fits.HDUList([fits.PrimaryHDU(), comp]).writeto("image_astropy.fits.fz", overwrite=True)
    ```

=== "fitsio"

    ```python
    import fitsio

    data = fitsio.read("image.fits")
    fitsio.write(
        "image_fitsio.fits.fz", data, compress="rice", tile_dims=[64, 64], clobber=True
    )
    ```

Integers are lossless with every codec. Float images are quantized (lossy)
by `RICE_1`, `GZIP_2`, `HCOMPRESS_1` and `BZIP2_1`, and stored exactly by
`GZIP_1`, which astropy quantizes by default
([Tile-compression controls](api-core-io.md#tile-compression-controls)).
Tiles are encoded and decoded on all cores, with output byte-identical to a
one-thread run. Tables compress too
(`table.write(..., compress=True)`, the tiled-table format of
`fpack -table`).

## Edit a header keyword

Set keywords in an existing file. The data is rewritten only when the new
cards do not fit in the header's padding.

=== "torchfits"

    ```python
    import torchfits

    torchfits.update_header(
        "image.fits", {"OBSERVER": ("Hubble", "who observed"), "EXPTIME": 300.0}
    )
    header = torchfits.read_header("image.fits")
    assert header["OBSERVER"] == "Hubble" and header["EXPTIME"] == 300.0
    ```

=== "CLI"

    ```bash
    torchfits setkey image.fits -k OBJECT --value "NGC 224"
    torchfits setkey stamps/*.fits -k OBSERVER --value Hubble -J 0
    ```

=== "astropy"

    ```python
    from astropy.io import fits

    fits.setval("image.fits", "OBJECT", value="NGC 224")
    ```

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("image.fits", "rw") as fits:
        fits[0].write_key("OBJECT", "NGC 224", comment="target")
    ```

`update_header(path, {KEY: value or (value, comment)}, hdu=...)` and
`torchfits setkey` share one code path: they write into the header's spare
space when there is room (no data byte moves), rewrite the file atomically
when it must grow, keep checksums valid, and refuse structural keywords
(`NAXIS`, `BITPIX`, ...). `update_header` also takes `delete=`, `rename=`,
`history=` and `comment=`; `setkey` takes `--delete`, `--rename` and a
`--template` file.

## Verify checksums

Stamp, then check the checksums of every HDU of a file; `--strict` adds
fitsverify's standard checks.

=== "torchfits"

    ```python
    import torchfits

    torchfits.write(
        "checked.fits", torchfits.read("image.fits"), checksum=True, overwrite=True
    )
    assert torchfits.verify_checksums("checked.fits")["ok"]

    torchfits.write_checksums("catalog.fits", hdu=1)  # stamp an existing file
    assert torchfits.verify_checksums("catalog.fits", hdu=1)["status"] == "ok"
    ```

=== "CLI"

    ```bash
    torchfits setkey mef.fits --checksum -e all
    torchfits verify mef.fits
    torchfits verify --strict mef.fits catalog.fits
    ```

=== "astropy"

    ```python
    from astropy.io import fits

    with fits.open("image.fits") as hdul:
        hdul.writeto("checked_astropy.fits", checksum=True, overwrite=True)
    # A mismatch is a warning when the file is opened with checksum=True
    with fits.open("checked_astropy.fits", checksum=True) as hdul:
        hdul[0].data
    ```

=== "fitsio"

    ```python
    import fitsio

    with fitsio.FITS("checked.fits", "rw") as fits:
        fits[0].write_checksum()
        fits[0].verify_checksum()  # raises on a mismatch
    ```

`verify_checksums()` returns a verdict instead of warning or raising.
`torchfits verify` checks every HDU of many files (`-J` in parallel) and
exits `4` on a checksum mismatch or, with `--strict`, a standard error, so
it works as a gate in scripts.

## Append rows

1000 rows to the 200,000-row catalog, in place.

=== "torchfits"

    ```python
    import numpy as np

    import torchfits

    new = {
        "ID": np.arange(200_000, 201_000),
        "RA": np.zeros(1000),
        "DEC": np.zeros(1000),
        "MAG": np.full(1000, 20.0, dtype="float32"),
        "MAGERR": np.zeros(1000, dtype="float32"),
        "FLUX": np.ones(1000, dtype="float32"),
        "CLASS": np.zeros(1000, dtype="int16"),
        "FLAGS": np.zeros(1000, dtype="int32"),
    }
    torchfits.table.append_rows("catalog.fits", new)
    assert torchfits.read_nrows("catalog.fits", 1) == 201_000
    ```

=== "astropy"

    ```python
    from astropy.table import Table, vstack

    cat = Table.read("catalog.fits", hdu=1)
    new = Table(
        {
            "ID": [201_000],
            "RA": [1.0],
            "DEC": [2.0],
            "MAG": [15.0],
            "MAGERR": [0.1],
            "FLUX": [1.0],
            "CLASS": [0],
            "FLAGS": [0],
        }
    )
    vstack([cat, new]).write("catalog_astropy.fits", overwrite=True)  # rewrites it all
    ```

=== "fitsio"

    ```python
    import shutil

    import fitsio
    import numpy as np

    shutil.copy("catalog.fits", "catalog_fitsio.fits")  # leave the tour's catalog as is
    new = np.zeros(
        1,
        dtype=[
            ("ID", "i8"),
            ("RA", "f8"),
            ("DEC", "f8"),
            ("MAG", "f4"),
            ("MAGERR", "f4"),
            ("FLUX", "f4"),
            ("CLASS", "i2"),
            ("FLAGS", "i4"),
        ],
    )
    with fitsio.FITS("catalog_fitsio.fits", "rw") as fits:
        fits[1].append(new)
    ```

Columns are matched by name. `insert_rows`, `update_rows`, `delete_rows`
and the column calls (`insert_column`, `rename_columns`, `drop_columns`,
...) edit tables the same way; see
[Table mutation](api-tables.md#table-mutation).

## Build a DataLoader

One epoch over the 64 stamp files, batch 16.

=== "torchfits"

    ```python
    from torchfits.data import FitsImageDataset, make_loader

    loader = make_loader(
        FitsImageDataset("stamps/*.fits", return_label=False),
        batch_size=16,
        num_workers=2,
    )

    if __name__ == "__main__":  # DataLoader workers re-import this module
        for batch in loader:
            assert batch.shape == (16, 1, 64, 64)  # (B, C, H, W)
    ```

=== "astropy"

    ```python
    import glob

    import torch
    from astropy.io import fits
    from torch.utils.data import DataLoader, Dataset


    class FitsImages(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            data = fits.getdata(self.paths[i])
            return torch.from_numpy(data.astype(data.dtype.newbyteorder("=")))


    loader = DataLoader(FitsImages(sorted(glob.glob("stamps/*.fits"))), batch_size=16)
    ```

=== "fitsio"

    ```python
    import glob

    import fitsio
    import torch
    from torch.utils.data import DataLoader, Dataset


    class FitsImages(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            return torch.from_numpy(fitsio.read(self.paths[i]))


    loader = DataLoader(FitsImages(sorted(glob.glob("stamps/*.fits"))), batch_size=16)
    ```

The datasets open files per worker (safe with any `num_workers` and start
method), read only what an item needs (cutouts, bands, table rows), and
`make_loader(..., device="cuda")` copies the next batch to the GPU while the
model runs the current one. `pad=` / `bucket_by=` handle ragged samples and
`stage=True` remote files; see [Data Module](api-data.md).
