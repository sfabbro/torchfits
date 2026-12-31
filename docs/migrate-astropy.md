# Coming from astropy.io.fits

The [Cookbook](cookbook.md) shows every common task with the
`astropy.io.fits` code and its torchfits equivalent side by side, and runs
both. This page lists what changes besides the calls.

| astropy | torchfits |
|---|---|
| `fits.open(path)`, `hdul.info()` | `torchfits.open(path)`, `print(hdul)` |
| `fits.getdata(path, header=True)` | `torchfits.read(path, return_header=True)` |
| `hdul["SCI", 2].data`, `fits.getdata(path, ("SCI", 2))` | `torchfits.read(path, hdu=("SCI", 2))`, or `hdul["SCI", 2].data[...]` of an open file ([Which HDU](api-core-io.md#which-hdu)) |
| `fits.getheader(path, ext)` | `torchfits.read_header(path, hdu)` |
| `hdul[0].section[y1:y2, x1:x2]` | `torchfits.read_subset(path, hdu, x1, y1, x2, y2)` |
| `Cutout2D(data, position, size)` for many positions | `torchfits.read_cutouts(path, hdu, corners, (ny, nx))`, see [Cut out sky positions](cookbook.md#cut-out-sky-positions) |
| `Table.read(path)[cols][a:b]` | `torchfits.table.read(path, columns=cols, row_slice=(a, b))` |
| `cat[(cat["MAG"] < 18) & ...]` | `torchfits.table.read(path, where="MAG < 18 AND ...")` |
| `fits.setval(path, key, value=v)` | `torchfits.update_header(path, {key: v})` |
| `hdul.writeto(path, checksum=True)` | `torchfits.write(path, data, checksum=True)`, or `torchfits.write(path, hdul, checksum=True)` for an opened file, whose HDUs [keep their bytes](api-core-io.md#copied-hdus) |
| `vstack([cat, new]).write(path)` | `torchfits.table.append_rows(path, new)`, which refuses rows in another unit |
| `fits.CompImageHDU(data, compression_type="RICE_1")` | `torchfits.write(path, data, compress="RICE_1")` |

## What else changes

- **Tensors, not arrays.** Images come back as `torch.Tensor` in native byte
  order, so no `newbyteorder` dance before `torch.from_numpy`; `.numpy()`
  gives a NumPy view on the CPU. Tables are Arrow tables or dicts of
  tensors, not `astropy.table.Table` (use `table.read_astropy` or
  `torchfits.to_astropy` when you need one).
- **Same axis order and scaling.** Shapes are `(NAXIS2, NAXIS1)` as in
  astropy. `BSCALE`/`BZERO` are applied as astropy applies them: scaled
  integer images read as `float32` (`BITPIX` 8, 16) or `float64` (32, 64),
  and the signed-byte and unsigned conventions as `int8` / `uint16` /
  `uint32` / `uint64`.
  `raw_scale=True` keeps the stored integers.
- **Pixels of an open file are lazy.** `hdul[1].data` reads nothing yet.
  `hdul[1].data[y1:y2, x1:x2]` reads a window and `hdul[1].data[...]` all of it, each as
  a tensor. `np.asarray(hdul[1].data)` works too. To compute with the pixels, take
  `hdul[1].to_tensor()`.
- **Headers go both ways.** Every `header=` takes an `astropy.io.fits.Header` as it is,
  with its comments and `HISTORY`, and so does `torchfits.Header(...)`. The way back is
  `astropy.io.fits.Header(header.cards)`. A keyword is found in any case, as in astropy.
  If one stands in a header several times, `header[key]` is the first value, and
  `header.cards` has all of them. `header.get_history()` and `header.get_comment()` give
  the lines that `header["HISTORY"]` and `header["COMMENT"]` give in astropy.
- **Cutout boxes are `(x1, y1, x2, y2)`.** `read_subset()` takes the column
  range first, 0-based and half-open; astropy's `section[...]` takes rows
  first.
- **Reads read only what they return.** `Table.read` loads the table and
  slices it afterwards; `columns=`, `row_slice=` and `where=` are applied
  inside the torchfits reader, one row window at a time. `where=` nulls
  follow SQL rules ([Row filters](api-tables.md#row-filters-where)).
- **No update mode.** `torchfits.open()` is read-oriented. Change a file in
  place with `update_header()` (or `torchfits setkey`), `write_subset()` (a
  box of pixels), the table mutations, `insert_hdu()` / `replace_hdu()` /
  `delete_hdu()`, or write a new file.
- **Writes are atomic and refuse to overwrite.** Every whole-file write goes
  to a temp file renamed into place when complete; in-place edits are the
  exceptions listed under [Atomic writes](api-core-io.md#atomic-writes).
  `overwrite=False` is the default, as in astropy. The
  [command line](cli.md#output-files) is different: it replaces its output file.
- **Names of files, not open files.** Only `torchfits.open_image()` reads from an open
  file or from bytes, such as a `BytesIO`. All others take a name, a `pathlib.Path` or a
  URL.
- **Checksums return a verdict.** `verify_checksums()` returns
  `{"ok": ..., "status": ...}` instead of emitting a warning on open.
- **Errors are typed.** A missing extension raises
  `torchfits.HDUNotFoundError` (also a `KeyError` and `IndexError`), an
  unknown column `UnknownColumnError`, a truncated file
  `TruncatedFITSError`; see [Errors](api-core-io.md#errors).
- **Units are kept, not converted.** The writers take the units and the `meta`
  of an astropy table into the file. Tensors and Arrow tables carry no units;
  `table.read_astropy` gives them back. Rows in another unit than that of their
  column raise `ValueError`, where `vstack` converts them
  ([Units, nulls and keywords](api-tables.md#units-nulls-and-keywords)).
- **Out of scope.** WCS and coordinate frames stay in astropy: read the header
  with torchfits and hand it to `astropy.wcs.WCS`.
