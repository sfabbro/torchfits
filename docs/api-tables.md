# Table Reference

FITS tables are columnar catalogs. Read them as Arrow (`table.read`), as a
column → tensor map (`table.read_torch`), or as Polars (`table.read_polars`).

| Destination | Call | Returns |
|---|---|---|
| Arrow table | `table.read` | `pyarrow.Table` |
| Column → tensor map | `table.read_torch` | `dict[str, torch.Tensor]` (VLA columns use list/tuple values) |
| Astropy Table | `table.read_astropy` | `astropy.table.Table` |
| Polars | `table.read_polars` | `FITSPolarsFrame` wrapper around `pl.DataFrame` |

Supports `where=` filters, column projection, streaming, mutations, and
handoff to Astropy, Polars, DuckDB, Pandas, and PyArrow.

### Column errors

Table calls raise the exceptions listed in [Errors](api-core-io.md#errors).
Two are about columns.

A column name the table does not have raises `torchfits.UnknownColumnError`
from every reader's `columns=` and
`where=`, every mutation helper, and the `TableHDU` / `TableHDURef` column
accessors (`hdu[name]`, `select`, `drop_columns`, `rename_column`,
`append_rows`). The message names the file and HDU, lists the table's
columns and suggests a close match; the attributes `columns`, `path` and
`hdu` carry the same values:

```python
try:
    torchfits.table.drop_columns("catalog.fits", ["flux"])
except torchfits.UnknownColumnError as exc:
    print(exc)
    # drop_columns: Column 'flux' not found in HDU 1 of catalog.fits;
    # the table has 3 columns: RA, DEC, FLUX; did you mean 'FLUX'?
```

A new column name the table already has raises `torchfits.ColumnExistsError`
from `insert_column`, from
`rename_columns` when a target name collides with a column that is not being
renamed, and from `TableHDU.add_column` / `TableHDU.rename_column`:

```python
try:
    torchfits.table.insert_column("catalog.fits", "RA", ra, hdu=1)
except torchfits.ColumnExistsError as exc:
    print(exc)
    # Column 'RA' already exists in HDU 1 of catalog.fits; choose a new name,
    # or use torchfits.table.replace_column() to overwrite it
```

An unparseable `where=` expression raises `ValueError` quoting the
expression.

### Column names

A column is named by its `TTYPEn` card. Column `n` is named `COL<n>` instead
when it has no `TTYPEn`, an empty one, or one that repeats the name of an
earlier column. With `TTYPE1 = TTYPE2 = 'AA'`, every reader, `schema()`,
`columns=` / `where=` and the mutation helpers see `AA` (column 1) and
`COL2` (column 2), so no column is dropped and each has one name:

```python
torchfits.table.read("dup.fits").column_names  # ['AA', 'COL2', ...]
torchfits.table.read("dup.fits", columns=["COL2"])  # the second 'AA'
```

---

## `table.read()`

Read a FITS table as a `pyarrow.Table`, with optional `where=` and column
projection. `table.read_arrow` is the same function under another name.

```python
torchfits.table.read(
    path,
    hdu=1,
    columns=None,
    row_slice=None,
    rows=None,
    where=None,
    batch_size=65536,
    mmap=True,
    decode_bytes=True,
    encoding="ascii",
    strip=True,
    include_fits_metadata=False,
    apply_fits_nulls=True,
    backend="auto",
    *,
    decode_errors="strict",
    shape_cells=False,
    time_columns=None,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` | *(required)* | FITS file path or HTTP(S) URL (read partially, see below) |
| `hdu` | `int` or `str` | `1` | Table HDU index or EXTNAME |
| `columns` | `list[str]` or `None` | `None` | Columns to read (`None` = all) |
| `row_slice` | `slice` or `tuple[int,int]` or `None` | `None` | Row range |
| `rows` | `list[int]` or `None` | `None` | Specific row indices |
| `where` | `str` or `None` | `None` | SQL-like row filter (full dialect) |
| `batch_size` | `int` | `65536` | Read batch size |
| `mmap` | `bool` | `True` | Memory-mapped reads |
| `decode_bytes` | `bool` | `True` | Decode byte-string columns |
| `encoding` | `str` | `"ascii"` | Byte decoding encoding |
| `decode_errors` | `str` | `"strict"` | `"strict"`, `"replace"` or `"ignore"`; see below |
| `strip` | `bool` | `True` | Strip trailing spaces on strings |
| `include_fits_metadata` | `bool` | `False` | Attach FITS column metadata on the Arrow schema |
| `apply_fits_nulls` | `bool` | `True` | Honor `TNULL` as nulls |
| `backend` | `str` | `"auto"` | `"auto"`, `"cpp"`, or `"torch"` |
| `shape_cells` | `bool` | `False` | Read a column with a multi-axis `TDIMn` as N-D cells; see [N-D cells](#n-d-cells-tdim) |
| `time_columns` | `True`, `str`, `list[str]` or `None` | `None` | Read FITS time columns as Arrow timestamps; see [Time columns](#time-columns) |

**Returns:** `pyarrow.Table`

String (`A`) columns are decoded with `encoding` (FITS strings are ASCII).
By default a byte the encoding cannot decode raises `UnicodeDecodeError`
naming the column, on every read path and in `where=` string comparisons.
Pass the encoding the file really uses (for example `encoding="latin-1"`),
or opt into a lossy decode with `decode_errors="replace"` (U+FFFD for each
bad byte) or `decode_errors="ignore"` (bad bytes dropped). `table.scan`,
`table.reader`, `table.schema` and `TableHDU.get_string_column` take the same
`decode_errors=` keyword, and so do the converters that read a path
(`table.to_pandas`, `table.to_polars`, `table.read_polars`,
`table.read_astropy`, ...) and the tensor-dict converters `torchfits.to_arrow`,
`to_pandas`, `to_polars` and `to_astropy` (for `decode_bytes=True`).

```python
torchfits.table.read("legacy.fits", encoding="latin-1")
torchfits.table.read("legacy.fits", decode_errors="replace")
```

Runnable: [`example_decode_errors.py`](published-examples/example_decode_errors.py).

```python
df = torchfits.table.read(
    "catalog.fits",
    hdu=1,
    columns=["RA", "DEC", "MAG_G"],
    where="MAG_G < 20 AND DEC > 0",
)
print(df.num_rows, df.column_names)
```

**Remote tables.** For an `http(s)://` URL, `table.read`, `table.scan`,
`table.read_torch`, `table.scan_torch` and `torchfits.read(url, hdu=...)`
fetch the headers, then only the requested row window (`row_slice`, `rows`,
`start_row`/`num_rows`) of the requested columns: whole rows when the rows
are narrow, each column's bytes alone when a narrow projection meets wide
rows. `where=` adds its columns to what is fetched (over the window, or the
whole table without one) and filters locally, and variable-length columns
fetch the heap cells of the selected rows only. Results are identical to a
read of the downloaded file; see
[Remote files](api-core-io.md#remote-files) for the cache, the opt-out and
what falls back to a full download.

```python
rows = torchfits.table.read(
    "https://archive.example.org/dr3/catalog.fits",
    columns=["RA", "DEC", "MAG_G"],
    row_slice=(1_000_000, 1_010_000),
    where="MAG_G < 20",
)
```

---

## `table.read_torch()`

Read selected columns as `torch.Tensor` values
(`dict[str, torch.Tensor]`).

```python
torchfits.table.read_torch(
    path,
    hdu=1,
    columns=None,
    start_row=1,
    num_rows=-1,
    device="cpu",
    mmap="auto",
    cache_capacity=10,
    fast_header=True,
    return_header=False,
    where=None,
    *,
    row_slice=None,
    shape_cells=False,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` | *(required)* | FITS file path |
| `hdu` | `int` or `str` | `1` | Table HDU index or EXTNAME |
| `columns` | `list[str]` or `None` | `None` | Columns to return (`None` = all) |
| `row_slice` | `slice`, `(start, stop)` or `None` | `None` | 0-based row window, the same argument `table.read`, `table.scan`, `table.scan_torch` and `table.reader` take; a window past the last row is empty |
| `start_row` | `int` | `1` | 1-based first row; `row_slice=(a, b)` equals `start_row=a+1, num_rows=b-a`; pass one or the other |
| `num_rows` | `int` | `-1` | Row count (`-1` = through end; `0` returns every column empty, with its usual dtype, as a 0-row table does) |
| `device` | `str` | `"cpu"` | `"cpu"`, `"cuda"`, `"mps"` |
| `mmap` | `bool` or `str` | `"auto"` | `True` / `False` / `"auto"` (`"auto"` → mmap on) |
| `cache_capacity` | `int` | `10` | Read-cache capacity; `0` disables the cache (as in [`read()`](api-core-io.md#read)) |
| `fast_header` | `bool` | `True` | As in [`read()`](api-core-io.md#read) |
| `return_header` | `bool` | `False` | Also return the HDU `Header` |
| `where` | `str` or `None` | `None` | Simple numeric filter (see below) |
| `shape_cells` | `bool` | `False` | Return a multi-axis `TDIMn` column as `(N, *cell)`; see [N-D cells](#n-d-cells-tdim) |

**Returns:** `dict[str, torch.Tensor]` (scalar columns; VLA columns use
list/tuple values), or `(dict, Header)` when `return_header=True`.

#### Scalar-column shapes

FITS scalar columns (repeat == 1) are returned as rank-1 tensors of shape
`(N,)` on every access path: `table.read_torch`, `torchfits.read`,
`hdul[n].data[col]`, `hdul[n][col]`, `TableHDURef`, `iter_rows`, and
streaming chunks. Vector columns (repeat > 1) keep `(N, repeat)`; packed
string columns stay `(N, width)` uint8 matrices.

`where=` on `read_torch` accepts only **simple** predicates: comparisons
(`==`, `!=`, `<`, `<=`, `>`, `>=`), `BETWEEN`, and `AND` of those. Expressions
with `OR`, `IN`, `IS NULL`, or `NOT` raise `ValueError` — use
`table.read(..., where=...)` for the full dialect. The predicate is evaluated
one row window (about 64 MB of rows) at a time and only matching rows are
kept, so memory follows the result, not the table. With `mmap=True` (or
`"auto"`) on an uncompressed local binary table, a conjunction of integer and
float comparisons runs in the native scan, which gathers only the matching
rows of each window; logical or scaled (`TSCAL`/`TZERO`) predicate or output
columns, variable-length outputs, NaN/infinite literals and integer literals
a float column cannot hold exactly use the torch evaluator instead. Both
select the same rows (a `TNULL` cell never matches) and return the same
dtypes. Variable-length output columns are split into row tensors only for
the matching rows. When combined with a
row window (`start_row` / `num_rows`), the window selects file rows first and
the predicate filters inside it — identical to `table.read(row_slice=..., where=...)`.

```python
cols = torchfits.table.read_torch("catalog.fits", hdu=1, columns=["RA", "DEC"])
bright = torchfits.table.read_torch(
    "catalog.fits", hdu=1, columns=["MAG"], where="MAG < 20"
)
```

For many unfiltered column reads on one file, use
`torchfits.open_table_reader(path, hdu=1)` (no `where=` on the handle).

---

### Time columns

`time_columns=True` (or a column name, or a list of them) reads FITS time
columns ([FITS 4.0 section 9](https://fits.gsfc.nasa.gov/fits_standard.html))
as Arrow `timestamp("ns")` columns. It interprets the header's time keywords
only (no WCS); the default `None` leaves every column as stored.
`table.scan`, `table.reader`, `table.schema`, and `table.to_pandas` /
`table.to_polars` / `table.read_polars` of a path, take the same argument.

- `True` converts the columns named `TIME`, `MJD` or `JD`, and those whose
  `TCTYPn` is `TIME` or a time scale. A list names the columns; an unknown
  name raises `UnknownColumnError`, a non-numeric column `TypeError`.
- A column named `MJD` (or `JD`) holds absolute Modified (or plain) Julian
  Dates in days. Any other time column is an offset from the reference
  time: `MJDREFI` + `MJDREFF`, else `MJDREF`, else `JDREFI` + `JDREFF`, else
  `JDREF`, else `DATEREF`, else MJD 0, plus `TIMEZERO` and `TIMEOFFS`, in
  the unit of the column's `TUNITn`, else `TIMEUNIT`, else seconds (`s`,
  `min`, `h`, `d`, `a` = 365.25 d, `cy`).
- The time scale is the column's `TCTYPn` when it names one, else
  `TIMESYS` (default `UTC`). Arrow timestamps carry no time scale, so:
  `UTC` (and `GMT`) becomes a `tz="UTC"` timestamp, and offsets from a UTC
  reference count leap seconds as elapsed SI seconds, as astropy does (an
  instant inside a leap second reads as the next second, as in POSIX time;
  UTC before 1972 raises `ValueError`). `TT`, `TAI`, `TDB`, `TCG`, `TCB`
  and `GPS` (and `TDT`, `ET`, `IAT`) become timezone-naive timestamps that
  read the calendar of that scale: a `TT` timestamp is not a UTC one.
  `UT1`, `LOCAL` and other scales raise `ValueError`.
- Each converted field keeps its scale in the Arrow field metadata
  (`fits_timesys`, plus `fits_time_kind`, `fits_time_reference`,
  `fits_timeunit` and `TREFPOS` / `TREFDIR` / `PLEPHEM` when present);
  `to_pandas` puts the scales in `DataFrame.attrs["fits_time_scales"]`.
- Nulls and NaN read as null. A time outside 1677-2262 (the nanosecond
  range) raises `ValueError`.

```python
events = torchfits.table.read("events.fits", time_columns=True)
events.schema.field("TIME").metadata[b"fits_timesys"]  # b'TT'
df = torchfits.table.to_pandas("events.fits", time_columns=["TIME"])
df.attrs["fits_time_scales"]  # {'TIME': 'TT'}
```

For columns read as tensors, pass the header to the root converters:
`torchfits.to_arrow(cols, time_columns=True, header=hdr)` (also
`to_pandas` / `to_polars`), with `cols, hdr =
torchfits.table.read_torch(path, return_header=True)`.

---

### N-D cells (TDIM)

A vector column with a `TDIMn` card holds an N-D array per row. `TDIM` lists
the axes fastest-varying first (FITS / Fortran order), so `TDIM = '(a,b)'` on
a `TFORM = '<a*b>E'` column is a `(b, a)` array in C order (numpy, torch).

By default every reader returns such a column flat, as any vector column:
`(N, a*b)` from `read_torch`, `FixedSizeList<T>[a*b]` from `read`, with the
`TDIM` available through `include_fits_metadata=True` or `schema()`. Pass
`shape_cells=True` (on `read`, `read_torch`, `scan`, `scan_torch`, `reader`,
`schema`, and the converters that read a path) to get the cells shaped:

| Reader | `TDIM = '(3,2)'`, `TFORM = '6E'` |
|---|---|
| `read_torch`, `scan_torch` | `float32` tensor of shape `(N, 2, 3)` |
| `read`, `scan`, `reader`, `schema` | `FixedSizeList<FixedSizeList<float>[3]>[2]` (Polars: `Array(Float32, shape=(2, 3))`) |
| `to_astropy` / `read_astropy` | column of shape `(N, 2, 3)` (masked where `TNULL` matches) |

A column is shaped only when the `TDIM` has two or more axes whose product
is the column's repeat count.

**String arrays.** On a string (`A`) column, `TDIM = '(w,a,b)'` describes a
`(b, a)` array of strings of `w` characters each. By default the column
reads as one string per row (the elements back to back, blank padded). With
`shape_cells=True`:

| Call | `TDIM = '(5,2)'`, `TFORM = '10A'` |
|---|---|
| `read_torch`, `scan_torch` | `uint8` tensor of shape `(N, 2, 5)` (the raw bytes) |
| `read`, `scan`, `reader`, `schema` | `FixedSizeList<string>[2]`; each element decoded and stripped like a string cell (`FixedSizeList<fixed_size_binary[5]>[2]` with `decode_bytes=False`) |

Elements are cut from the raw bytes, so NUL-padded elements (astropy writes
them) read whole. A `where=` that compares a string column decodes the rows
first; then an element after an ASCII NUL inside the row is lost, as in a
plain string read.

Writing works the other way round, with no option: a column of shape
`(N, d1, d2, ...)` -- numpy or torch, a nested Arrow `FixedSizeList`, an
Arrow `fixed_shape_tensor`, a Polars `Array` column -- is stored with
`TFORM = '<d1*d2*...><code>'` and `TDIM = '(..., d2, d1)'`, by `table.write`,
`table.writer`, `insert_column` and `replace_column` (a `dim=` you pass must
describe the same cell, else `ValueError`). `update_rows`, `append_rows` and
`insert_rows` take `(N, d1, d2, ...)` values for such a column too. A flat
vector column whose Arrow field carries `fits_tdim` metadata (a
`read(include_fits_metadata=True)` result) keeps that `TDIM` when written.

An `(N, d1, d2, ...)` array of strings (numpy `U`/`S`, or an Arrow
`FixedSizeList` of strings at any depth) is written as
`TFORM = '<w*d1*d2*...>A'` with `TDIM = '(w, ..., d2, d1)'`, `w` being the
array's declared width (numpy) or the longest element (Arrow; at least the
`fits_tdim` width when the field carries one). A `dim=` must describe the
same cell, and its width must fit every element. A string column read back
flat with `fits_tdim` metadata keeps its `TFORM` and `TDIM` when written.
Row updates (`append_rows`, ...) of a string-array column take the joined
row strings.

```python
import numpy as np
import torchfits

cube = np.zeros((100, 2, 3), dtype=np.float32)
torchfits.table.write("cells.fits", {"img": cube}, overwrite=True)
# TFORM1 = '6E', TDIM1 = '(3,2)'
torchfits.table.read_torch("cells.fits", shape_cells=True)["img"].shape  # (100, 2, 3)
torchfits.table.read_torch("cells.fits")["img"].shape  # (100, 6)
```

Runnable: [`example_tdim_cells.py`](published-examples/example_tdim_cells.py).

---

## `table.scan()`

Streaming dataframe scanner yielding `pyarrow.RecordBatch` objects without
materializing the entire table.

```python
torchfits.table.scan(
    path,
    hdu=1,
    columns=None,
    row_slice=None,
    where=None,
    batch_size=65536,
    mmap=True,
    decode_bytes=True,
    encoding="ascii",
    strip=True,
    include_fits_metadata=False,
    apply_fits_nulls=True,
    backend="auto",
    *,
    decode_errors="strict",
    shape_cells=False,
    time_columns=None,
)
```

**Yields:** `pyarrow.RecordBatch` (`time_columns=` as in [`table.read()`](#time-columns))

```python
for batch in torchfits.table.scan("survey.fits", hdu=1, batch_size=50_000):
    print(batch.num_rows, batch.column_names)  # pyarrow.RecordBatch
```

!!! info "When to use"
    Use `scan()` when the table is too large to fit in memory, or when you
    want to process rows in streaming fashion. With `where=`, the predicate is
    evaluated **per batch as rows stream past**, so peak memory stays bounded
    by `batch_size`, not table size. For Polars-specific streaming,
    use `scan_polars()`.

---

## `table.scan_torch()`

Stream row chunks as `dict[str, torch.Tensor]`. With `where=`, each
`batch_size` window is read once and only its matching rows are yielded;
windows with no match are skipped.

```python
torchfits.table.scan_torch(
    path,
    hdu=1,
    columns=None,
    row_slice=None,
    batch_size=65536,
    mmap=True,
    device="cpu",
    non_blocking=True,
    pin_memory=False,
    *,
    where=None,
    shape_cells=False,
)
```

**Yields:** `dict[str, torch.Tensor]`

`where=` (keyword-only) takes the full `table.read` dialect and its defaults
(a `TNULL` cell never matches; character columns compare as strict ASCII). It
only selects rows: a yielded row has exactly the representation an unfiltered
`scan_torch` gives it (stored `TNULL` sentinels, `uint8` character bytes).
A malformed predicate raises `ValueError` at the call.

```python
for batch in torchfits.table.scan_torch("survey.fits", hdu=1, batch_size=10000):
    print(batch.keys())  # dict[str, torch.Tensor]

for batch in torchfits.table.scan_torch("survey.fits", where="MAG < 20"):
    ...  # only the matching rows of each window
```

Runnable: [`example_table_where_streaming.py`](published-examples/example_table_where_streaming.py)
(native `where=` on `read` / `scan` / `scan_torch` and the table datasets).

---

## `table.reader()`

Open a FITS table as a `pyarrow.RecordBatchReader` for streaming.

```python
torchfits.table.reader(
    path,
    hdu=1,
    columns=None,
    row_slice=None,
    where=None,
    batch_size=65536,
    mmap=True,
    decode_bytes=True,
    encoding="ascii",
    strip=True,
    include_fits_metadata=True,
    apply_fits_nulls=True,
    backend="auto",
    *,
    decode_errors="strict",
    shape_cells=False,
    time_columns=None,
)
```

**Returns:** `pyarrow.RecordBatchReader` (`time_columns=` as in
[`table.read()`](#time-columns))

---

## `table.write()`

Write a columnar dictionary, a table, or a stream of batches as a FITS
binary or ASCII table.

```python
torchfits.table.write(path, data, *, schema=None, header=None,
                      overwrite=False, extname=None, table_type="binary",
                      quantize=None, checksum=False, compress=False,
                      tile_rows=None, progress=None)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` | *(required)* | Output path |
| `data` | `dict`, `Table`, DataFrame, or batch stream | *(required)* | Column dictionary, Astropy Table, PyArrow Table/RecordBatch, or DataFrame; or a stream of batches -- a `pyarrow.RecordBatchReader`, or an iterable / generator of `RecordBatch`, `pyarrow.Table` or column dicts -- written incrementally (see [`table.writer()`](#tablewriter)) |
| `schema` | `dict[str, dict[str, Any]]` or `None` | `None` | Per-column FITS layout overrides: `format`/`tform` (e.g. `{"bits": {"format": "4X"}}`), `unit`/`tunit`, `null`/`tnull`, `bscale`, `bzero`, `dim`/`tdim` |
| `header` | `dict` or `None` | `None` | FITS header key-value pairs |
| `extname` | `str` or `None` | `None` | `EXTNAME` for the written table HDU (merged into `header`) |
| `overwrite` | `bool` | `False` | Overwrite existing file |
| `table_type` | `str` | `"binary"` | `"binary"` or `"ascii"`. An ASCII table holds one finite value per cell: NaN or infinite values, vector or N-D cells and `schema=` `tdim` raise `ValueError`, and `TDIMn` cards in `header=` are dropped with a `UserWarning`. |
| `quantize` | `None` or `str` or `dict` | `None` | Opt-in robust `TFORM=I` + `TSCAL`/`TZERO` for float columns (`"robust"` for all floats, `{"FLUX": "robust"}` per column, or options `{"lo_q","hi_q","keep_zero"}`). Integer columns are left alone. Default keeps native float `TFORM`. For a batch stream the first batch with rows fixes each column's scale (see [`table.writer()`](#tablewriter)). |
| `checksum` | `bool` | `False` | Stamp `DATASUM`/`CHECKSUM` on every HDU of the new file (as `torchfits.write(..., checksum=True)`) |
| `compress` | `bool`, `str` or `dict` | `False` | Write a [tile-compressed table](#tile-compressed-tables) (`ZTABLE`, what `fpack -table` writes): `True` picks fpack's codec per column, `"GZIP_1"` / `"GZIP_2"` / `"RICE_1"` applies one codec wherever the column type allows it, `{"FLUX": "GZIP_2"}` sets columns one by one. Binary tables only. |
| `tile_rows` | `int` or `None` | `None` | Rows per tile with `compress=` (default: about 10 MB of rows, as fpack) |
| `progress` | callable or `None` | `None` | Called with a [`torchfits.Progress`](api-core-io.md#progress-and-cancellation) (`done` = rows written, `unit="rows"`) after each batch of a stream (`total=None`), or once after a single table is written (`total` set). Raising from it cancels a stream: nothing is published and no temp file remains |

`schema` scaling and nulls describe **stored** values:

- With `bscale`/`bzero`, the column data you pass is written as the stored
  integers and the file's readers apply `value = stored * TSCAL + TZERO`.
  `{"F": {"format": "I", "bscale": 0.5, "bzero": 10.0}}` with data `[100, 200]`
  reads back as `[60.0, 110.0]`.
- `null`/`tnull` is written verbatim as `TNULLn`, which FITS compares with
  the stored value before `TSCAL`/`TZERO`. The exception is a column written
  from `uint16`/`uint32`/`uint64`/`int8` data: torchfits stores it with the
  standard `TZERO` offset, so give `tnull` as a value of that dtype (for
  example `65535` for `uint16`) and it is written as `65535 - 32768`.
  A `tnull` outside the dtype's range raises `ValueError`.
- A `tnull` that is not an integer (or an integer string), and a `bscale` /
  `bzero` that is not a finite number, raise `ValueError` naming the field;
  so do the `tnull=` / `tscal=` / `tzero=` arguments of `insert_column` and
  `replace_column`.

A string value longer than the width `schema` gives its column (`"8A"`, or
`"A8"` in an ASCII table) is clipped to that width with a `RuntimeWarning`,
as in the row mutations; without a `format`, the width fits the longest value.

`quantize` applies to binary tables only (`ValueError` when `table_type="ascii"`).
If it is set and no floating-point column qualifies, `QuantizeError` is raised
instead of writing those columns unpacked.

```python
torchfits.table.write("out.fits", {"RA": ra, "DEC": dec}, overwrite=True)
torchfits.table.write(
    "packed.fits",
    {"ID": ids, "FLUX": flux},
    quantize={"FLUX": "robust"},
    overwrite=True,
)
# Out-of-core: filter a large table into a new one, one batch at a time.
torchfits.table.write(
    "bright.fits", torchfits.table.reader("big.fits", where="MAG < 18")
)
```

An Arrow table or batch converts its columns as follows: a fixed-size list of
numbers or booleans (how the readers return a vector column) is written as a
fixed-width vector column (`TFORM rX`, with `TDIM` when nested); float nulls
are written as NaN and string nulls as blanks.

**Nulls in vector and N-D cells** keep that fixed layout (`table.write`):

| Column | Null element | Null cell (the whole list) |
|---|---|---|
| float | NaN | every element NaN |
| integer | `TNULLn` sentinel | every element the sentinel |
| boolean | FITS logical null (byte `0`) | every element null |

The integer sentinel is the `tnull` your `schema=` gives (a value of the
column's dtype, as for scalar columns; one that the data also holds raises
`ValueError`), else the dtype's minimum (signed) or maximum (unsigned), or
the first value the column never holds; it is written as `TNULLn`. FITS
nulls are per element, so a null cell reads back as a cell of nulls
(`[None, None, None]`, or NaN for floats), not as a null cell; integer
elements read back as nulls with `apply_fits_nulls=True` and as the stored
sentinel from `read_torch`. An integer column that uses every value of its
dtype cannot store them this way and is written as a variable-length float
column.

**Boolean nulls** -- `None`, `pandas.NA` or NaN among booleans, in a list,
an object array, a pandas `boolean` column or an Arrow column -- are
written as the FITS logical null, the byte `0` CFITSIO's
`fits_write_colnull` writes: in scalar columns, and in vector and N-D cells
of one shape (nested lists or arrays of one shape, an Arrow
`fixed_size_list` at any depth), where a null cell nulls every element.
Readers treat it the way astropy and fitsio do: `table.read`, `read_torch`,
`astropy.io.fits` and `fitsio` all read it as `False` (astropy's
`logical_as_bytes=True` shows it as `b''`), so the null is kept in the file
without changing what any reader returns. Refused, naming the column:

- booleans and nulls mixed with other values (`"False"`, `5`, `2.5`):
  `ValueError`;
- a null inside a variable-length boolean cell (ragged cells, or an Arrow
  `list` column): `ValueError` -- a whole null cell there is written as an
  empty cell;
- boolean nulls written to a bit (`X`) column, which has no null value:
  `ValueError` from `table.write` and `table.writer`, `TypeError` from the
  row mutations;
- boolean nulls written into a numeric column by the row mutations or by a
  later `table.writer` batch: `TypeError`.

A list of 1-D arrays (or an Arrow list column) is written as a
variable-length column (`TFORM 1PX`, cells in the heap). Its descriptors are
32-bit `P` unless the heap would pass 2^31 - 1 bytes (or one cell 2^31 - 1
elements): then every variable-length column of the table is written with
64-bit `Q` descriptors (`1QX`). `schema={"V": {"format": "1QJ"}}` asks for
`Q` up front; a `P` in `schema=` is widened when the heap needs it, and a
`TFORMn` card in `header=` never relabels the descriptors. A
variable-length character column (`schema={"S": {"format": "PA"}}`, or
`"QA"`) takes `str` or `bytes` cells (ASCII) as well as `uint8` arrays;
`str` cells for any other variable-length format raise `TypeError`.

---

## `table.writer()`

Open an incremental writer: the write-side counterpart of `table.reader()`.
`table.write()` uses it for batch streams.

```python
torchfits.table.writer(path, *, schema=None, header=None, overwrite=False,
                       extname=None, table_type="binary", checksum=False,
                       quantize=None, append=False,
                       compress=False, tile_rows=None)
```

**Returns:** an instance of `torchfits.table.TableWriter` (with or without
`compress=`, so the class can annotate your own code) with `write(batch)`,
`close()`, `abort()`, `path`, `num_rows`, `hdu` (the table's HDU index in
the published file) and `closed`; it is a context manager (`close()` on a clean exit,
`abort()` on an exception). A batch is anything `table.write()` accepts as a
single table: a `pyarrow.RecordBatch` or `Table`, a column dict, or a
pandas/polars/astropy table.

```python
with torchfits.table.writer("out.fits", extname="CAT", checksum=True) as w:
    for batch in torchfits.table.scan("big.fits", columns=["ID", "FLUX"]):
        w.write(batch)

# Add a second, quantized table HDU to the same file
with torchfits.table.writer(
    "out.fits", append=True, extname="BRIGHT", quantize={"FLUX": "robust"}
) as w:
    for batch in torchfits.table.scan("big.fits", where="MAG < 18"):
        w.write(batch)
```

- **Atomic.** The file is published only when `close()` succeeds; an
  exception in the producer, a batch that fails to write (which abandons
  the stream), or `abort()` publishes nothing (see
  [Atomic writes](api-core-io.md#atomic-writes)). `overwrite=False` refuses
  an existing `path` up front, before any batch is consumed.
- **Bounded memory.** One batch is converted and written at a time on a
  single open file handle (the native writes run without the GIL); `NAXIS2`
  is fixed up when the stream closes, and `checksum=True` stamps
  `DATASUM`/`CHECKSUM` then.
- **Layout.** The first batch with rows fixes the FITS layout exactly as
  `table.write()` would lay out that batch (`schema=` overrides it the same
  way); zero-row batches before it are skipped. Every later batch must have
  the same column names in the same order (`ValueError`), values whose dtype
  casts safely to the first batch's (`TypeError`; e.g. `int16` into an
  `int64` column is accepted, `float64` into it is not) and the same cell
  shape. String widths are fixed too: a longer string raises `ValueError`
  naming the column -- pass `schema={"NAME": {"format": "32A"}}` to size it
  up front.
- **Nulls.** As `table.write()`: float nulls become NaN, string nulls
  blanks. An integer column cannot widen to float mid-stream the way the
  one-shot writer widens a nullable integer column, so its nulls are stored
  as a `TNULL` sentinel and read back as nulls. `schema={"ID": {"tnull": -1}}`
  sets it (values equal to it then read as null too). Otherwise, when the
  first batch with rows has nulls in the column, the writer picks one: the
  type's most negative value (`-2**31` for `int32`; the largest value for
  unsigned types), else the other extreme, else a value just outside the
  batch's range -- the first one no value of that batch uses (`ValueError`
  if an 8- or 16-bit column uses every value). A later batch holding that
  value raises `ValueError` (it would read back as null), and so does a null
  in a column whose first batch had none (the column was laid out without a
  `TNULL`; pass `schema=` for it). Vector and N-D cells keep their fixed
  `TFORM` under the same rules: null elements (and every element of a null
  cell) are stored as NaN in float columns and as the column's `TNULL` in
  integer ones, and boolean nulls (in any batch) as FITS logical nulls,
  as `table.write()` writes them.
- **Quantize.** `quantize=` packs float columns to `TFORM=I` with
  `TSCAL`/`TZERO` as in `table.write()`: the first batch with rows gets
  exactly the robust range `table.write(quantize=)` would give it, and that
  scale is fixed for the stream -- later values outside the first batch's
  range are clipped to it. A first batch whose column holds a single value
  (a constant, or all zeros under `keep_zero`) warns (`UserWarning`): every
  later value of that column would be stored as that value. One with no
  finite value at all raises `QuantizeError`, naming the column. Start the
  stream with a representative batch. Every quantized column declares `TNULL = -32767`
  up front so NaN in any batch reads back as null. A selected column whose
  later batch is not floating-point raises `TypeError`; binary tables only.
- **Append.** `append=True` adds the table as a new HDU after the last HDU of
  an existing `path` (a missing `path` is created as with `append=False`).
  The new HDU is built in a scratch file next to `path`; at `close()` the file
  is replaced atomically by its old bytes -- byte-identical -- followed by
  the new HDU (an extra copy of the existing file, once). `checksum=True`
  stamps the new HDU only. A failed stream leaves `path` untouched.
  `append=True` with `overwrite=True` raises `ValueError`.
- **Empty streams.** A stream with no rows writes a zero-row table when a
  schema is known (a `RecordBatchReader`'s, or a zero-row batch); with no
  batches at all `close()` raises `ValueError` and nothing is written.
- **Large heaps.** A variable-length column starts with 32-bit `P`
  descriptors; the batch that would carry the heap past 2^31 - 1 bytes first
  widens every `P` column of the table to `Q` in place (one pass over the
  rows and the heap written so far), so a stream is not limited to a 2 GiB
  heap. `append_rows`, `insert_rows` and `update_rows` widen an existing
  table too, but not in place: the edit is made on a temp copy next to the
  file, widened there, and [published atomically](api-core-io.md#atomic-writes),
  so a crash or a full disk mid-widening leaves the original table as it was. That call costs a copy of the file and the free space for
  it, and the file is replaced by a new one (hard links to it keep the old
  contents); edits that need no widening stay in place.
- **Compression.** `compress=` / `tile_rows=` (as for `write()`) write a
  [tile-compressed table](#tile-compressed-tables): the rows stream into an
  uncompressed temp file next to `path`, which is compressed on `close()`
  (tiles and columns in parallel) and then published. `quantize=` works with
  `compress=`; `append=True` does not (write the compressed table to its own
  file, or append uncompressed and run `torchfits compress --table`).

Runnable: [`example_table_streaming_write.py`](published-examples/example_table_streaming_write.py)
(Parquet → FITS out of core, filtered FITS → FITS, and a failed stream).

---

## Tile-compressed tables

A tile-compressed table (`ZTABLE = T`, FITS 4.0 section 10.3) stores a binary
table as tiles of `ZTILELEN` rows, each column of a tile transposed to
column-major order and compressed on its own with `ZCTYPn`: `GZIP_1`,
`GZIP_2` (bytes shuffled by significance first) or `RICE_1`. It is what
`fpack -table` writes and `funpack` expands.

**Reading.** Every table reader -- `read`, `read_torch`, `scan`,
`scan_torch`, `reader`, `schema`, `dataset`, `torchfits.read`, `open()`'s
`TableHDURef`, `FitsTableDataset`, the interop readers and the CLI -- reads a
compressed table exactly as the table it stores, including scaled, unsigned,
`TNULL`, logical, bit, string, `TDIM`, complex and variable-length columns.
`HDUList` and `read_nrows` / `read_table_info` describe the stored table
(`NAXIS2` rows, the original `TFORMn`), while `read_header` returns the
cards as stored (`ZTABLE`, `ZFORMn`, `ZCTYPn`, ...), as for compressed images.

A read decodes only the row tiles its `row_slice` / `rows` /
`start_row`–`num_rows` window touches and the columns it projects (plus its
`where=` columns) -- reading only those tiles' compressed bytes, their
variable-length arrays included -- natively and on all cores, into an uncompressed temporary
copy (a sparse file under the system temp directory, `TMPDIR`); later reads
that need no more than a copy holds reuse it, so a scan decodes once. A row
window costs the whole tiles it touches: write with a smaller `tile_rows`
when random row access matters more than the last few percent of ratio. Copies
are dropped least recently used first and removed at exit. Mutations
(`append_rows`, `insert_column`, ...) refuse a compressed table with
`ValueError`: expand it with `torchfits decompress` first. Corrupt tiles
raise `ValueError` naming the tile and column. `fpack -table` output of a
table that has a `THEAP` card keeps that `THEAP` and writes the heap there
without counting the gap in `PCOUNT` (not standard, but what `funpack`
reads): torchfits reads it too, with the heap bounded by the end of the file.

**Writing.** `table.write(..., compress=...)` and
`table.writer(..., compress=...)`:

```python
torchfits.table.write("cat.fits", columns, compress=True)  # fpack's codecs
torchfits.table.write("cat.fits", columns, compress="GZIP_2", tile_rows=50_000)
torchfits.table.write("cat.fits", columns, compress={"ID": "RICE_1"})
```

| Column type (`TFORM`) | `compress=True` (fpack) | Allowed |
|---|---|---|
| `J` (32-bit integer) | `RICE_1` | all three |
| `I`, `K`, `E`, `D` | `GZIP_2` | `GZIP_1`, `GZIP_2`; `RICE_1` also for `I` |
| `B` | `GZIP_1` | `GZIP_1`, `RICE_1` |
| `L`, `X`, `A` | `GZIP_1` | `GZIP_1` |
| `C`, `M` (complex) | `GZIP_1` | `GZIP_1` |
| variable-length `P`/`Q` | by element type (`GZIP_2` for complex) | as their element type, plus `GZIP_2` |

A codec name applies where the column type allows it and falls back to the
default elsewhere (`GZIP_2` on a 1-byte or complex column is stored as
`GZIP_1`, the same bytes); in a dict, `RICE_1` on a column it cannot
compress raises `ValueError`. Complex columns differ from fpack, which labels
them `GZIP_2` without shuffling them and then cannot expand its own output
(torchfits reads such files). A table with no rows is written uncompressed;
variable-length bit columns (`PX`) cannot be compressed (`ValueError`; fpack
would drop their bits). The output expands with `funpack` byte for byte to
the uncompressed table, and with the default codecs and tiles it is as large
as `fpack -table`'s.

**Interoperability limits.**

- `funpack` (CFITSIO up to at least 4.6) aborts with a double free on a
  compressed table with a variable-length string column (`PA`), its own
  `fpack -table` output included. torchfits writes and reads such tables
  correctly; expand them with `torchfits decompress` rather than `funpack`.
- A `THEAP` card of the source table is not kept in the compressed header (it
  would describe the wrong heap). The decompressed table therefore lacks it --
  harmless for the data, since `THEAP` then equals its default -- but a
  `CHECKSUM` restored from `ZHECKSUM` no longer matches the restored header.
  Run `torchfits.write_checksums()` on the
  decompressed file if the source table carried both `THEAP` and `CHECKSUM`.

---

## Row filters (`where=`)

Pass `where=` to keep matching rows.

| Call | Dialect | How it filters |
|---|---|---|
| `table.read` / `table.scan` / `table.scan_torch` | Full (see operators below) | Native filtered scan when eligible (see below); otherwise read then Arrow filter. Arrow `where=` reads never import PyTorch |
| `table.read_torch` | Simple only: compare / `BETWEEN` / `AND` | Read projected columns and torch-mask them one row window at a time. `OR` / `IN` / `IS NULL` / `NOT` raise `ValueError` |

Root `torchfits.read()` has no `where=` parameter.

**Native filtered scan.** A predicate that is a conjunction (`AND`,
`BETWEEN`) of comparisons between a scalar numeric column (`B`/`I`/`J`/`K`/
`E`/`D`, including the unsigned and signed-byte `TZERO` conventions) and a
finite number is evaluated by the C++ mmap scan, which returns the selected
rows as raw NumPy/Arrow-ready buffers without importing PyTorch. It applies
inside the requested window (`row_slice=`, and each `table.scan` /
`scan_torch` batch window), so every window is read once and only its
matching rows are gathered. It needs `mmap=True` (or `backend="cpp"`), an
uncompressed local binary table, and a projection without VLA or scaled
(`TSCAL`/`TZERO`) columns. Anything else -- string, logical or vector
predicates, `OR` / `IN` / `NOT` / `IS NULL`, `rows=`, `mmap=False` -- uses
the Arrow evaluator; both give the same rows and values.

**Operators on `table.read` / `table.scan`:**

| Operator | Example |
|---|---|
| `==` / `!=` | `where="CLASS == 'star'"` |
| `<` / `>` / `<=` / `>=` | `where="MAG_G < 20"` |
| `AND` / `OR` | `where="MAG_G < 20 AND DEC > 0"` |
| `NOT` | `where="NOT CLASS == 'star'"` |
| `IN (...)` | `where="id IN (1, 2, 3)"` |
| `NOT IN (...)` | `where="id NOT IN (4, 5)"` |
| `BETWEEN ... AND ...` | `where="MAG_G BETWEEN 15 AND 20"` |
| `IS NULL` / `IS NOT NULL` | `where="DEC IS NOT NULL"` |

!!! note "Use `==` for equality"
    The WHERE dialect is Python-expression based — single `=` is not an
    operator; write `==` (also accepts `&&` / `||` / `~` C-style forms).

!!! note "String literals are literal"
    Quote strings with `'...'` or `"..."`. A doubled quote is one quote
    character (`'O''NEIL'`); a backslash is an ordinary character, so
    `'a\nb'` is four characters, not a newline. `BETWEEN` takes string
    bounds (`NAME BETWEEN 'a' AND 'm'`) as well as numbers such as `.5`.

!!! note "How null rows are filtered"
    With `apply_fits_nulls=True` (the default) a `TNULL` sentinel is a null
    and the dialect follows **SQL three-valued logic**: a null carries an
    unknown value, so no predicate — positive or negated — selects it.

    | Predicate | A `TNULL` row |
    |---|---|
    | `==`, `!=`, `<`, `>`, `<=`, `>=`, `IN`, `NOT IN`, `BETWEEN`, `NOT BETWEEN` | not selected |
    | `NOT (...)` | not selected |
    | `IS NULL` | selected |
    | `IS NOT NULL` | not selected |

    Negation therefore always agrees with the dual operator:
    `where="NOT (A == 1)"` and `where="A != 1"` return the same rows, and so
    do `NOT (A > 1)` / `A <= 1` and `NOT (A IN (...))` / `A NOT IN (...)`.
    On float columns a NaN pixel is treated the same way: IEEE makes
    `NaN != v` true, but the comparison is unknown, so the row is excluded,
    and `IS NULL` selects it. A scaled column's `TNULL` cells read as nulls
    from `table.read` and as NaN from `read_torch`.
    This holds identically on all three read backends (`auto`, `cpp`, `torch`)
    and matches the `torchfits.where` reference evaluator. Use `IS NULL` /
    `IS NOT NULL` to test for absence. `== NULL` / `!= NULL` on a numeric or
    logical column raise `ValueError`.

    `TNULLn` is the stored value, compared before `TSCALn`/`TZEROn` as in
    the FITS standard: on a `uint16` column (`TZERO = 32768`) `TNULL = 0`
    marks cells that read as `32768`. A `TNULL` outside the stored range but
    valid for the column dtype is read as a value-space null.

### `backend=` on `table.read` / `table.scan`

| Value | Behavior |
|---|---|
| `"auto"` (default) | With `where=` and `mmap=True`, the native filtered scan when eligible (see Row filters), otherwise Arrow filter. With `mmap=False`, buffered read then filter. |
| `"cpp"` | Prefer C++ column / pushdown paths when safe |
| `"torch"` | Chunked path via `table.scan_torch` |

Disk cache roots use the `TORCHFITS_*` variables in
[Environment variables](architecture.md#environment-variables).

---

## Predicate Helpers

The `torchfits.where` module provides predicate parsing and evaluation
outside of table reads.

```python
from torchfits.where import evaluate_where, parse_where_expression

ast = parse_where_expression("MAG_G < 20 AND DEC IS NOT NULL")
mask = evaluate_where(ast, {"MAG_G": magnitudes, "DEC": declinations})
# mask: np.ndarray[bool]
```

Additional public names: `parse_where_literal`, `tokenize_where_expression`,
`normalize_where_syntax`, `where_columns_from_ast`. They read quoted literals
as `where=` does: `parse_where_literal("'O''NEIL'")` is `O'NEIL`, and a
backslash is an ordinary character.

---

## Table mutation

Rewrite helpers on an existing table HDU:

```python
# torchfits.table
def append_rows(path, rows, hdu=1): ...
def insert_rows(path, rows, *, row, hdu=1): ...
def update_rows(path, rows, row_slice, hdu=1, *, mmap="auto"): ...
def delete_rows(path, row_slice, *, hdu=1): ...
def insert_column(
    path,
    name,
    values,
    *,
    hdu=1,
    index=None,
    format=None,
    unit=None,
    dim=None,
    tnull=None,
    tscal=None,
    tzero=None,
): ...
def replace_column(
    path,
    name,
    values,
    *,
    hdu=1,
    format=None,
    unit=None,
    dim=None,
    tnull=None,
    tscal=None,
    tzero=None,
): ...
def rename_columns(path, mapping, hdu=1): ...  # mapping: {"old": "new"}
def drop_columns(path, columns, hdu=1): ...
```

`row_slice` is a `slice` or `(start, stop)` tuple (0-based, Python style);
`delete_rows` also takes a single row index. `insert_rows` requires the
keyword `row=` (0-based insert index; no default).

`append_rows` / `insert_rows` accept a subset of the columns. On a binary
table an omitted column is filled with its undefined value: `TNULL` for an
integer column that has one (stored as-is, so it reads back as null whatever
its `TSCAL` / `TZERO`), NaN for a floating-point or complex column. Other
omitted columns get zeros (blank strings, empty variable-length arrays).

`update_rows`, `append_rows` and `insert_rows` raise `ValueError`, before
writing anything, when a value does not fit an integer column (for example
`70000` into a `uint16` column, or `2.0**40` into an `int32` one). Float values
are judged as they will be stored: a plain integer column truncates them
toward zero (with a `RuntimeWarning` when a fraction is dropped), while a
`TSCAL` / `TZERO` column (unsigned conventions included) stores
`(value - TZERO) / TSCAL` rounded half away from zero, and that stored value
must fit the column's `TFORM`.

Without `format=`, `insert_column` / `replace_column` infer the TFORM from
the values. As in `table.write`, `uint16` / `uint32` / `uint64` values become
`I` / `J` / `K` with `TZERO` = `2**15` / `2**31` / `2**63`, and `int8` becomes
`B` with `TZERO = -128`. On an ASCII table (`XTENSION = 'TABLE'`) the inferred format is an
ASCII one (`I6`, `I11`, `E25.15`, `A8`, ...); values an ASCII table cannot
hold (booleans, vectors, complex) raise `ValueError` asking for `format=`.

Without `format=`, `replace_column` keeps the column's TFORM unless the new
values are `uint16` / `uint32` / `uint64` / `int8` and the column does not
already use that `TZERO` convention: then the column layout is replaced too,
exactly as `insert_column` would infer it, and the old `TZERO` / `TSCAL` /
`TNULL` are dropped. With `format=` and such values, a format of the same
storage code (`I` for `uint16`, ...) gets the `TZERO` convention; any other
integer or float format stores the values plainly when they fit its range,
and raises `ValueError` otherwise.

When the column keeps its `TSCAL` / `TZERO` (no `tscal=` / `tzero=` given and
the layout is not replaced as above), `replace_column` takes **physical**
values, the ones a read returns, as `update_rows` does: `[1, 2, 3]` on a
`uint16` column reads back as `[1, 2, 3]`, and on a `TSCAL = 0.5`,
`TZERO = 10` column it is stored as `(value - 10) / 0.5` (rounded half away
from zero for an integer TFORM). A value the column cannot hold (`70000` for
`uint16`, a fraction for an unsigned column, NaN without a `TNULL`) raises
`ValueError` naming the column, before anything is written. Passing `tscal=`
or `tzero=` sets a new scaling, and the values are then the stored integers,
as with `bscale` / `bzero` in `table.write`.

```python
import numpy as np
import torchfits

torchfits.table.write(
    "s.fits",
    {"f": np.array([100, 200], dtype=np.int16)},
    schema={"f": {"format": "I", "bscale": 0.5, "bzero": 10.0}},
)
torchfits.table.replace_column("s.fits", "f", [11.5, 12.0])
assert torchfits.table.read_arrow("s.fits").column("f").to_pylist() == [11.5, 12.0]
```

```python
import numpy as np
import torchfits

torchfits.table.write("t.fits", {"a": np.arange(3, dtype=np.int64)}, overwrite=True)
u16 = np.array([0, 40000, 65535], dtype=np.uint16)
torchfits.table.replace_column("t.fits", "a", u16)  # now TFORM 'I', TZERO 32768
assert torchfits.read("t.fits", hdu=1)["a"].dtype.is_floating_point is False
torchfits.table.replace_column("t.fits", "a", u16, format="1J")  # plain int32
```

Every mutation takes the `COL<i>` name of a column with no (or a repeated)
`TTYPE` card (see [Column names](#column-names)). Column rewrites keep such a
column's original `TTYPE` card (or its absence) while it stays at position
`i`; when `insert_column` moves it, it is written with `TTYPE = 'COL<i>'` (its
old name) so reads keep returning the same name.

A mutation opens the file read-write. A table read running on another thread
at that moment holds the file open read-only; the mutation waits for it (up
to about ten seconds) instead of failing. A reader you keep open yourself
(`torchfits.open_table_reader(...)`) is not released by waiting: close it
before mutating the file, or the mutation raises `RuntimeError`.

String (`A`) columns take ASCII text in every row and column mutation:
non-ASCII `str` or `bytes` values raise `ValueError` (as `table.write` does),
`None` is written as a blank value, and a value longer than the column width
is clipped with a `RuntimeWarning`.

---

## Interop

### Convert to Parquet, CSV or Arrow

```python
# torchfits.table
def write_parquet(
    dest, data, *, stream=False, compression="zstd", row_group_size=None, **read_kwargs
): ...
def write_csv(dest, data, *, delimiter=",", stream=False, **read_kwargs): ...
def write_ipc(dest, data, *, stream=False, compression="zstd", **read_kwargs): ...
def write_votable(dest, data, *, stream=False, name=None, **read_kwargs): ...
```

`dest` is the output path. `data` is a FITS path, an Arrow table, a
record-batch reader, a batch iterable, or a column dict as `table.write`
accepts. For a FITS path, read keywords (`hdu`, `columns`, `where`, ...) are
forwarded to `table.read` (or `table.reader` with `stream=True`), the same
path as `torchfits convert`; they are rejected for any other input.
`stream=True` writes batch by batch without materializing the table.

| Function | Writes | Own options |
|---|---|---|
| `write_parquet` | Parquet | `compression="zstd"` (a pyarrow Parquet codec), `row_group_size=None` (pyarrow's default) |
| `write_csv` | CSV | `delimiter=","` (`"\t"` for TSV) |
| `write_ipc` | Arrow IPC / Feather V2 | `compression="zstd"` (`None` for uncompressed) |
| `write_votable` | VOTable 1.4 (`TABLEDATA`) | `name=None` (`<TABLE name=>`; default: a FITS input's `EXTNAME`) |

```python
torchfits.table.write_parquet("catalog.parquet", "catalog.fits")
torchfits.table.write_parquet("bright.parquet", "catalog.fits", where="MAG < 20")
torchfits.table.write_csv(
    "bright.csv", "catalog.fits", columns=["RA", "MAG"], where="MAG < 20"
)
torchfits.table.write_csv("bright.tsv", "catalog.fits", delimiter="\t")
torchfits.table.write_ipc("bright.arrow", "catalog.fits", where="MAG < 20")
torchfits.table.write_votable("bright.vot", "catalog.fits", where="MAG < 20")
torchfits.table.write_parquet("cols.parquet", {"RA": [10.0, 11.0], "ID": [1, 2]})
torchfits.table.write_parquet("big.parquet", "big.fits", stream=True)
```

A local `dest` is [published atomically](api-core-io.md#atomic-writes): a
failed export leaves an existing `dest` unchanged. The bytes are published
as written (a `.gz` name is not gzip-wrapped).

**VOTable.** `write_votable` writes a VOTable 1.4 document (`TABLEDATA`),
to a path or a text file object. Each column is declared with the
VOTable `datatype` that holds it exactly (`boolean`, `unsignedByte`, `short`,
`int`, `long`, `float`, `double`; `char` for the text of a FITS column,
`unicodeChar` for other text; timestamps as UTC ISO 8601 `char` with
`xtype="timestamp"`, a time-zone-aware one converted to UTC), with `unit`
from `TUNITn` and `arraysize` from vector cells (their `TDIMn` shape when
they have one); a null scalar is an empty cell and float NaN is `NaN`.
Inside an array cell a null boolean is `?` and a null integer is the
column's `TNULLn`, declared as `<VALUES null=...>` (an integer array with
nulls and no unscaled `TNULLn` raises `ValueError` naming the column).
Characters XML 1.0 cannot carry (control characters other than tab, line
feed and carriage return; U+FFFE, U+FFFF) are written as U+FFFD, the
replacement character. A column VOTable cannot hold (a
decimal, an array of strings -- a FITS `nA` column with a `TDIMn` of two or
more axes too) raises `TypeError` naming it before anything is written, and
a `uint64` value past `2**63 - 1` raises `ValueError` naming the column when
its batch is reached. Written to a path, a failed export publishes nothing;
a text file object keeps what was written before the error.

### Astropy

Direct reading, conversion, and writing for `astropy.table.Table`. Astropy is not a torchfits dependency; install it before calling these:

```python
# Read directly into an Astropy Table (supports SQL WHERE filters)
tbl = torchfits.table.read_astropy(
    "catalog.fits", hdu=1, where="MAG_G < 20.0 AND DEC > 0"
)

# Convert an in-memory tensor dict to an Astropy Table
tbl_from_tensors = torchfits.to_astropy(tensor_dict)

# Write an Astropy Table directly to FITS
torchfits.table.write("out.fits", tbl, overwrite=True)
```

### Polars

Native DataFrame path — FITS table → Polars dataframe in one call.

```python
# One-call FITS to Polars (preserves FITS metadata)
df = torchfits.table.read_polars("catalog.fits", hdu=1)
# df: FITSPolarsFrame — wraps pl.DataFrame with .field_meta, .table_meta

# Streaming FITS to Polars (no full materialization)
for batch in torchfits.table.scan_polars("catalog.fits", hdu=1):
    process(batch)  # pl.DataFrame

# Eager Polars then LazyFrame (materializes once)
lazy = torchfits.table.to_polars("catalog.fits", hdu=1).lazy()

# From table dict
polars_df = torchfits.to_polars(table_dict, decode_bytes=False)
```

!!! tip "True streaming"
    `scan_polars()` yields one DataFrame per batch without building the full
    table. For a LazyFrame over an already-materialized table, use
    `to_polars(...).lazy()` or `pl.concat(scan_polars(...)).lazy()`.

!!! info "rechunk=False default"
    All Polars conversion functions default to `rechunk=False`. Pass
    `rechunk=True` to concatenate chunks.

### DuckDB

```python
import duckdb

# to_duckdb registers the table and returns a DuckDB relation (DuckDBPyRelation).
# Pass connection= to run SQL against the registered name on your own connection.
con = duckdb.connect()
rel = torchfits.table.to_duckdb(
    "catalog.fits", hdu=1, relation_name="tbl", connection=con
)
bright = rel.filter("MAG < 20")
counts = con.sql("SELECT count(*) FROM tbl WHERE MAG < 20").fetchall()

# One-shot query: registers the file under relation_name on a fresh connection
result = torchfits.table.duckdb_query(
    "catalog.fits",
    "SELECT * FROM tbl WHERE MAG < 20",
    hdu=1,
    relation_name="tbl",
)
# result: pyarrow object (Table or RecordBatchReader by version);
# call result.read_all() to force a pyarrow.Table
```

### Arrow and Pandas

```python
arrow_table = torchfits.to_arrow(table_dict, decode_bytes=False)
pandas_df = torchfits.to_pandas(table_dict, decode_bytes=False)
# Decode uint8 string columns, replacing bytes ASCII cannot decode:
arrow_table = torchfits.to_arrow(table_dict, decode_bytes=True, decode_errors="replace")
# FITS time columns as timestamps (needs the table header):
cols, hdr = torchfits.table.read_torch("events.fits", return_header=True)
arrow_table = torchfits.to_arrow(cols, time_columns=True, header=hdr)
```

---

## Schema

Infer an Arrow schema from FITS `TFORM` / `TTYPE` cards (no data read when
`where=None`).

```python
torchfits.table.schema(
    path,
    hdu=1,
    columns=None,
    where=None,
    decode_bytes=True,
    encoding="ascii",
    strip=True,
    include_fits_metadata=False,
    apply_fits_nulls=False,
    backend="auto",
    *,
    decode_errors="strict",
    shape_cells=False,
    time_columns=None,
)
```

**Returns:** `pyarrow.Schema`; with `time_columns=`, the schema
[`table.read(..., time_columns=)`](#time-columns) returns

```python
schema = torchfits.table.schema("catalog.fits", hdu=1)
```

---

## Grouping tables

`table.group_members(path, hdu="GROUPING")` lists the members of a grouping
table ([HEASARC grouping convention](https://fits.gsfc.nasa.gov/registry/grouping.html)),
each resolved to the `(path, hdu)` that reads it. Read-only.

```python
torchfits.table.group_members(path, hdu="GROUPING")
```

**Returns:** `list[GroupMember]`, a named tuple per row:
`(path, hdu, xtension, name, version, position, location, uri_type)`.

- `path`: the member's file. A blank `MEMBER_LOCATION` is the grouping
  table's own file; a relative location is resolved against its directory
  (or its URL). A `MEMBER_URI_TYPE` other than `URL` raises `ValueError`.
- `hdu`: the 0-based index of the HDU whose `EXTNAME` / `EXTVER` (and
  `XTENSION`) match `MEMBER_NAME` / `MEMBER_VERSION` (and
  `MEMBER_XTENSION`); else `MEMBER_POSITION - 1` (the convention counts the
  primary HDU as 1); else the `EXTNAME`. A remote member file is not opened
  for the lookup (it would be downloaded whole), so its position is used.
- the other fields are the row as stored, `None` for a missing column or a
  blank cell. A table with none of the `MEMBER_*` columns raises
  `ValueError`.

```python
for member in torchfits.table.group_members("observation.fits"):
    data = torchfits.read(member.path, hdu=member.hdu)
```

---

## Additional Utilities

```python
# PyArrow dataset and scanner
ds = torchfits.table.dataset("catalog.fits", hdu=1)
sc = torchfits.table.scanner("catalog.fits", columns=["RA", "DEC"])

# Cache cleanup
torchfits.table.clear_cache()
```

The public constant `torchfits.table.TABLE_BACKENDS` lists recognized table
backend names for callers that select an explicit backend.
