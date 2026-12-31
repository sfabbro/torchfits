# Coming from fitsio, CFITSIO and the FITS tools

The [Cookbook](cookbook.md) shows every common task with the
[fitsio](https://github.com/esheldon/fitsio) code and its torchfits
equivalent side by side, and runs both. This page lists what else changes,
then maps CFITSIO and CCfits calls and the command-line tools.

torchfits reads and writes the same files, keywords and compression codecs as
CFITSIO, and its pixels are equal bit for bit, but it does not contain CFITSIO: code of
its own in Rust does the work, and each reader owns its state. What changes is that data
come back as
`torch.Tensor` and Arrow tables, and that every call opens, reads and closes
on its own: no handle to manage, safe in DataLoader workers.

## What else changes

- **No handle.** `torchfits.read(path, hdu="SCI")` replaces
  `fitsio.FITS(path)["SCI"].read()`, and `hdu=("SCI", 2)` is `["SCI", 2]`.
  Names such as `"mef.fits[SCI,2]"` work in every call
  ([Which HDU](api-core-io.md#which-hdu)). Many cutouts of one
  file are one call of `torchfits.read_cutouts()`, and files that were read
  last stay open, so nothing has to be closed.
- **Cutout boxes are `(x1, y1, x2, y2)`.** `read_subset()` takes the column
  range first, 0-based and half-open; fitsio's `fits[0][y1:y2, x1:x2]` takes
  rows first.
- **`device=` and `raw_scale=`.** `device="cuda"` decodes on the host, then
  copies the decoded tensor to the GPU. `raw_scale=True` returns the stored
  integers of a scaled image without applying `BSCALE`/`BZERO`.
- **Row filters return rows.** fitsio's `where()` takes CFITSIO's row-filter
  syntax and returns indices; torchfits' `where=` takes a SQL-style predicate
  (`AND`, `OR`, `NOT`, `IN`, `BETWEEN`, `IS NULL`; `&&` and `||` are
  accepted too) and returns the matching rows in one call. Arithmetic, bit masks,
  comparisons of columns and mathematical functions are written as in CFITSIO, `angsep()`
  included. The differences: `/` of two integers is not rounded, a power is `**` and not
  `^`, integers do not overflow at 32 or 64 bits, the values of a cell count from 0
  (`MAGS[3]` of fitsio is `MAGS[2]`), `SUM(MAGS < 20)` is `count(MAGS < 20)`, and there
  are no regions (`regfilter`), time intervals (`gtifilter`) or row numbers (`#ROW`)
  ([Row filters](api-tables.md#row-filters-where)). For tables larger
  than memory, iterate `torchfits.table.scan(path, where=...)`.
- **Row numbers.** `row_slice=(a, b)` is 0-based and half-open, `rows=[...]`
  takes explicit indices, and `read_torch(start_row=, num_rows=)` is 1-based,
  as in CFITSIO.
- **Write options.** `overwrite=` is fitsio's `clobber=`. Whole-file writes are
  atomic ([Atomic writes](api-core-io.md#atomic-writes)). To add an HDU to an
  existing file use `torchfits.insert_hdu()` (fitsio:
  `FITS(path, "rw").write(...)`); for a table HDU,
  `table.writer(path, append=True)`.
- **Compression options.** `tile_shape=` is fitsio's `tile_dims=`,
  `quantize_level=` its `qlevel=`, `quantize_method=` its `qmethod=`;
  `dither_seed=` is the same. Tiles are encoded and decoded on all cores,
  with output byte-identical to a one-thread run.
- **Tables and headers go both ways.** `table.write()` takes the arrays with named
  fields that `FITS.read()` returns, and `header=` takes a `fitsio.FITSHDR`.
  `table.read(path).to_pandas().to_records()` is one way back to such an array.
- **Header edits.** `torchfits.update_header(path, {"KEY": value or (value, comment)}, hdu=...)`
  replaces `write_key()`: it edits in place when the header has room and
  keeps `CHECKSUM`/`DATASUM` valid. `torchfits.replace_hdu()` replaces one
  HDU of a multi-extension file.
- **Table edits.** Columns are matched by name. `insert_rows()`,
  `update_rows()` and `delete_rows()` are fitsio's `insert_rows`,
  `write(..., firstrow=)` and `delete_rows`; `insert_column()` /
  `rename_columns()` / `drop_columns()` its column calls.
- **Workers.** Keeping a `fitsio.FITS` handle open across forked workers
  shares CFITSIO state between processes; the torchfits datasets open per
  call (with a bounded descriptor cache), so they are safe with any
  `num_workers` and start method.

## CFITSIO and CCfits

The C and C++ calls and the torchfits call that does the same job:

| CFITSIO (C) | CCfits (C++) | torchfits |
|---|---|---|
| `fits_open_file` + `fits_get_num_hdus` + `fits_get_hdu_type` | `FITS f(path)`; `f.extension()` | `torchfits.open(path)`, `read_num_hdus()`, `read_hdu_type()` |
| `fits_movnam_hdu(f, ANY_HDU, "SCI", 2, ...)` | `f.extension("SCI", 2)` | `hdu=("SCI", 2)` on every call, and `hdu="SCI"` for any version |
| `fits_read_img` / `fits_read_pix` | `f.pHDU().read(array)` | `torchfits.read(path)` / `read_tensor()` |
| `fits_read_subset` | `ExtHDU::read(array, first, last, stride)` | `torchfits.read_subset(path, hdu, x1, y1, x2, y2)` |
| `fits_read_col` (per column) | `Column::read` | `torchfits.table.read_torch(path, columns=[...])` |
| `fits_select_rows` / `file.fits[1][MAG < 18]` | `FITS::filter` (extended syntax) | `table.read(path, where="MAG < 18")` |
| `fits_read_key` / `fits_read_record` | `HDU::readKey` | `read_keys(path, ["EXPTIME"])`, `read_header()` |
| `fits_update_key` | `HDU::addKey` | `update_header(path, {"KEY": value})` |
| `fits_write_chksum` / `fits_verify_chksum` | `HDU::writeChecksum` / `verifyChecksum` | `write_checksums()` / `verify_checksums()` |
| `fits_insert_rows` / `fits_write_col` at the end | `Table::insertRows`, `Column::write` | `table.append_rows()`, `table.insert_rows()` |
| `fits_img_compress` / `fits_set_compression_type` | -- | `write(..., compress="RICE_1", tile_shape=...)` |
| `fits_read_tblbytes` loops for out-of-core tables | -- | `table.scan()` / `table.writer()` |

There is no global lock and no shared table of open files, so threads and
DataLoader workers read in parallel. What a name in CFITSIO's extended syntax
may contain is listed in [Upgrading to 2.0](migrate-2.0.md#file-names).

## fpack, funpack, fitsverify, ftools and STILTS

```bash
torchfits compress image.fits --algorithm RICE_1 -o image_cli.fits.fz
torchfits verify --strict image_cli.fits.fz
torchfits convert catalog.fits bright.parquet --where "MAG < 18" --columns RA,DEC
```

[CLI recipes](cli-recipes.md) maps each fpack, funpack, imcopy, fitscopy,
fitsverify, fitsdiff, ftools and STILTS task to its `torchfits` command.
