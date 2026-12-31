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
columns and suggests a close match. The attributes `columns` (a tuple of the
unknown names, not the table's columns), `path` and `hdu` hold what the
message names (`None` when the call does not know it):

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

`ColumnExistsError` carries the same three attributes; its `columns` holds
the names that already exist.

An unparseable `where=` expression raises `ValueError` quoting the
expression.

### Column names

A column is named by its `TTYPEn` card. Column `n` is named `COL<n>` instead
when it has no `TTYPEn`, an empty one, or one that repeats the name of an
earlier column. With `TTYPE1 = TTYPE2 = 'AA'`, every reader, `schema()`,
`columns=` / `where=` and the mutation helpers see `AA` (column 1) and
`COL2` (column 2), so no column is dropped and each has one name. If another
column is called `COL2` in the file, wherever it is, that one keeps its name, and
this column is `COL2_1`:

```python
torchfits.table.read("dup.fits").column_names  # ['AA', 'COL2', ...]
torchfits.table.read("dup.fits", columns=["COL2"])  # the second 'AA'
```

---

## `table.read()`

Read a FITS table as a `pyarrow.Table`, with optional `where=` and column
projection. `table.read_arrow` is the same function under another name.

In a file, a tile-compressed image is a binary table with a row for each tile. The
functions for tables give that table, with columns such as `COMPRESSED_DATA`, and
`read_nrows` the number of its tiles. For the pixels, use
[`torchfits.read`](api-core-io.md) or `open_image`.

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
| `path` | `str` | *(required)* | FITS file path or URL (`http(s)://` and object-store URLs are read partially; see *Remote tables* below) |
| `hdu` | `int`, `str`, `(str, int)` or `None` | `1` | [Which HDU](api-core-io.md#which-hdu): its number, its name, or its name and version. `None` is the first table |
| `columns` | `str`, `list[str]` or `None` | `None` | Columns to read (`None` = all) |
| `row_slice` | `slice` or `tuple[int,int]` or `None` | `None` | Row range |
| `rows` | `list[int]` or `None` | `None` | Specific row indices |
| `where` | `str` or `None` | `None` | SQL-like row filter (full dialect) |
| `batch_size` | `int` | `65536` | Read batch size |
| `mmap` | `bool` | `True` | Has no effect any more |
| `decode_bytes` | `bool` | `True` | Decode byte-string columns |
| `encoding` | `str` | `"ascii"` | Byte decoding encoding |
| `decode_errors` | `str` | `"strict"` | `"strict"`, `"replace"` or `"ignore"`; see below |
| `strip` | `bool` | `True` | Strip trailing spaces on strings |
| `include_fits_metadata` | `bool` | `False` | Attach FITS column metadata on the Arrow schema |
| `apply_fits_nulls` | `bool` | `True` | Honor `TNULL` as nulls (in a binary table, of integer columns: a `TNULLn` on a floating-point, logical, string or bit column is not FITS and is ignored, as CFITSIO and astropy ignore it) |
| `backend` | `str` | `"auto"` | `"auto"`, `"cpp"`, or `"torch"` |
| `shape_cells` | `bool` | `False` | Read a column with a multi-axis `TDIMn` as N-D cells; see [N-D cells](#n-d-cells-tdim) |
| `time_columns` | `True`, `str`, `list[str]` or `None` | `None` | Read FITS time columns as Arrow timestamps; see [Time columns](#time-columns) |

**Returns:** `pyarrow.Table`

String columns (`A`, and `PA` or `QA`, whose cells have as many characters as they
need) are decoded with `encoding` (FITS strings are ASCII).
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

**Column dtypes.** A numeric column reads in the dtype CFITSIO gives its
`TFORM`, `TSCAL` and `TZERO` cards. The offset conventions (`TZERO` of -128,
2^15, 2^31 or 2^63, with `TSCAL` absent or 1) read as `int8`, `uint16`,
`uint32` and `uint64`, in fixed-width and variable-length columns alike.
They belong to binary tables: an ASCII table's field is decimal text, and any
`TSCAL` or `TZERO` on it is a plain linear map that reads as `float64`.
Some writers use the codes `S`, `U`, `V` and `W`, which are not in the FITS
standard: `S` reads as `int8`, `U` and `V` as `uint16` and `uint32`, and
variable-length `W` cells as `uint64`. A fixed-width `W` column is refused.
`append_rows`, `insert_rows` and `update_rows` write the values that a read
returns to `S`, `U` and `V` columns.

FITS has an offset for each unsigned type and for `int8`, which belongs to one format:
`uint16` under `I`, for example, is stored less 32768. Under any other `format` in
`schema=` the numbers are stored as they are, so that `uint16` under `J` reads as `int32`.

**Complex columns.** Arrow has no complex type: a `C` or `M` column makes
`table.read` and the other Arrow readers (`scan`, `reader`, `schema`,
`read_polars`, `read_astropy`, `to_pandas`, ...) raise `NotImplementedError`
naming it, unless `columns=` leaves it out. `table.read_torch` and
`table.scan_torch` return it as a `complex64` / `complex128` tensor. The same
holds for variable-length complex columns (`PC`, `PM` and their `Q` forms):
`table.write` writes them, and the readers for tensors give a tensor per row.
Variable-length bit columns (`PX`, `QX`) are refused by every reader; leave
them out with `columns=`. In the writers, real cells given a `PC` / `PM` format are complex cells with a zero
imaginary part, their NaN the complex null.
Every writer, column write and row mutation writes real values given a
complex `format` (`C`, `M`, in `schema=` or `format=`) as complex values
with a zero imaginary part, their nulls and NaN as the complex null, NaN
in both parts (see [Null cells](#tablewrite)), and refuses complex values
given any other fixed-width format with `TypeError` before writing
anything. torchfits 1.4.0 wrote a complex column given a real format as
two rows per row (`NAXIS2` doubled, the other columns padded with zeros),
and read the bytes of real values given a complex format as (real,
imaginary) pairs (`[1, 2]` under `C` was `1+2j` and `0`).
It refuses bool cells for a `PX` / `QX` format: without `format=` they are
written as variable-length logicals (`PL`), which every reader reads back.

**Remote tables.** For an `http(s)://` or object-store (`s3://`, `gs://`,
`az://`) URL, `table.read`, `table.scan`, `table.reader`,
`table.read_torch`, `table.scan_torch` and `torchfits.read(url, hdu=...)`
fetch the headers, then only the requested row window (`row_slice`, `rows`,
`start_row`/`num_rows`) of the requested columns: whole rows when the rows
are narrow, each column's bytes alone when a narrow projection meets wide
rows. `where=` adds its columns to what is fetched (over the window, or the
whole table without one) and filters locally, and variable-length columns
fetch the heap cells of the selected rows only. Rows that would fill the disk
[come in parts](api-remote.md#archives-without-a-download), so a table can be larger
than that. Results are identical to a read of the downloaded file. A `vos:` / `vault:` URL is downloaded whole
into the cache first. See [Remote files](api-core-io.md#remote-files) for
the byte-range cache, the opt-out and what falls back to a full download,
and [Partial reads and whole downloads](api-remote.md#partial-reads-and-whole-downloads)
for every call.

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
| `path` | `str` | *(required)* | FITS file path or URL (remote URLs as for `table.read`) |
| `hdu` | `int`, `str`, `(str, int)` or `None` | `1` | [Which HDU](api-core-io.md#which-hdu): its number, its name, or its name and version. `None` is the first table |
| `columns` | `str`, `list[str]` or `None` | `None` | Columns to return (`None` = all) |
| `row_slice` | `slice`, `(start, stop)` or `None` | `None` | 0-based row window, the same argument `table.read`, `table.scan`, `table.scan_torch` and `table.reader` take; a window past the last row is empty |
| `start_row` | `int` | `1` | 1-based first row; `row_slice=(a, b)` equals `start_row=a+1, num_rows=b-a`; pass one or the other |
| `num_rows` | `int` | `-1` | Row count (`-1` = through end; `0` returns every column empty, with its usual dtype, as a 0-row table does) |
| `device` | `str` | `"cpu"` | `"cpu"`, `"cuda"`, `"mps"` |
| `mmap` | `bool` or `str` | `"auto"` | Has no effect any more |
| `cache_capacity` | `int` | `10` | Has no effect any more. `read_torch` keeps no results |
| `fast_header` | `bool` | `True` | As in [`read()`](api-core-io.md#read) |
| `return_header` | `bool` | `False` | Also return the HDU `Header` |
| `where` | `str` or `None` | `None` | SQL-like row filter (full dialect, see below) |
| `shape_cells` | `bool` | `False` | Return a multi-axis `TDIMn` column as `(N, *cell)`; see [N-D cells](#n-d-cells-tdim) |

**Returns:** `dict[str, torch.Tensor]` (scalar columns; VLA columns use
list/tuple values), or `(dict, Header)` when `return_header=True`.

`TNULL` is not applied to the returned values: an integer cell holding its
column's `TNULLn` comes back as that stored sentinel, and a scaled
(`TSCAL`/`TZERO`) column's `TNULL` cells read as NaN. Use `table.read` to get
nulls.

In an ASCII table, `TNULLn` is the string that stands for a null field
(FITS 4.0, section 7.2.2). In an integer (`Iw`) field whose `TNULLn` is an
integer of the field's dtype, the fields holding that integer are null and
`read_torch` returns that integer, as in a binary table. Under any other
`TNULLn` (a word such as `'NULL'`, `''` for a blank field, a number in an `F`,
`E` or `D` field) a field is null when its text, leading and trailing blanks
aside, is the `TNULLn`'s; `read_torch` gives it NaN in a floating-point
column and the dtype's minimum in an integer one (`-2**15` for an `I1`–`I4`
field, `-2**31` for `I5`–`I9`, `-2**63` for a wider one). A null field of a
scaled (`TSCAL`/`TZERO`) column is NaN. `table.read`, `table.scan` and the
`where=` filters read these fields as nulls. CFITSIO matches the `TNULLn` as
a prefix of the field instead (`TNULLn = '-9'` makes `-99` null); torchfits
does not. An `Iw` field of 10 or more digits reads as `int64`, exactly.

`where=` takes the same dialect as `table.read`
([Row filters](#row-filters-where)) and selects the same rows: a `TNULL` cell never
matches. The predicate is evaluated on small pieces of rows, and only the matching rows
are kept, so memory follows the result, not the table. Variable-length output columns
are split into row tensors only for the matching rows. When combined with a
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

### Scalar-column shapes

FITS scalar columns (repeat == 1) are returned as rank-1 tensors of shape
`(N,)` on every access path: `table.read_torch`, `torchfits.read`,
`hdul[n].data[col]`, `hdul[n][col]`, `TableHDURef`, `iter_rows`, and
streaming chunks. Vector columns (repeat > 1) keep `(N, repeat)`; packed
string columns stay `(N, width)` uint8 matrices.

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
  `min`, `h`, `d`, `a` = 365.25 d, `cy`). A unit with a date, as in light curves of
  Kepler (`BJD - 2454833`) and TESS (`BJD - 2457000, days`), means days from that date.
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
  `to_pandas` puts the scales in `DataFrame.attrs["fits_time_scales"]`,
  `to_astropy` and `read_astropy` put them in the `meta` of the column (a
  `datetime64[ns]`, without a unit), and `write_votable` writes them as
  `TIMESYS` elements.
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
reads as one string per row: the elements back to back, each one filled up with
blanks to its width, whether the file has blanks or NUL bytes there (Astropy
and fitsio write NUL). With `shape_cells=True`:

| Call | `TDIM = '(5,2)'`, `TFORM = '10A'` |
|---|---|
| `read_torch`, `scan_torch` | `uint8` tensor of shape `(N, 2, 5)` (the raw bytes) |
| `read`, `scan`, `reader`, `schema` | `FixedSizeList<string>[2]`; each element decoded and stripped like a string cell (`FixedSizeList<fixed_size_binary[5]>[2]` with `decode_bytes=False`) |

A `where=` compares the string that a plain read gives: `NAMES = 'ab   cd'`
for the elements `ab` and `cd`. `decode_bytes=False` and `read_torch` give the
bytes of the file as they are.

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
same cell, and its width must fit every element. A `format` in `schema=`
gives each element its share of the characters (`'4A'` for an `(N, 2)` array:
`TDIM = '(2,2)'`), and raises `ValueError` if the elements cannot share them
equally, or if one does not fit into its share. A string column read back
flat with `fits_tdim` metadata keeps its `TFORM` and `TDIM` when written.

`append_rows`, `insert_rows`, `update_rows`, and later batches of
`table.writer` take such cells in any of these forms, as lists of lists too,
and put each element into its place in the cell. So do they take the joined
row strings. Another number of elements than the column has is a `ValueError`.
A null or masked element is a blank one.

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
| `data` | `dict`, `Table`, DataFrame, NumPy array with named fields, or batch stream | *(required)* | Column dictionary (NumPy arrays, tensors, lists, pandas or polars Series, Arrow arrays), NumPy array with named fields such as fitsio's, Astropy Table or `FITS_rec`, PyArrow Table/RecordBatch, or DataFrame; or a stream of batches -- a `pyarrow.RecordBatchReader`, or an iterable / generator of `RecordBatch`, `pyarrow.Table` or column dicts -- written incrementally (see [`table.writer()`](#tablewriter)) |
| `schema` | `dict[str, dict[str, Any]]` or `None` | `None` | Per-column FITS layout overrides, each by its short or its card name: `format`/`tform` (e.g. `{"bits": {"format": "4X"}}`), `unit`/`tunit`, `null`/`tnull`, `bscale`/`tscal`, `bzero`/`tzero`, `dim`/`tdim`. A setting given as `None` is no setting. Any other key raises `ValueError` naming the column and the key, as does one setting given under both its names with different values; an entry that is not a `dict` raises `TypeError`. An entry for a column the data does not have warns (`UserWarning`; names match exactly) and is not applied |
| `header` | `dict` or `None` | `None` | FITS header key-value pairs (a repeated keyword is written as [`write()`](api-core-io.md#write) writes it) |
| `extname` | `str` or `None` | `None` | `EXTNAME` for the written table HDU (merged into `header`, overriding an `EXTNAME` there). With neither, the HDU is named `Table` |
| `overwrite` | `bool` | `False` | Overwrite existing file |
| `table_type` | `str` | `"binary"` | `"binary"` or `"ascii"`. An ASCII table holds one value per cell, or a null, which it stores as the column's `TNULLn` text (see [Nulls in an ASCII table](#nulls-in-an-ascii-table)): infinite values, vector, N-D or variable-length cells (or a `P`/`Q` `schema=` format), `schema=` `tdim` and integers past `2**53` in magnitude (ASCII numbers are written through float64, which rounds them) raise `ValueError`, and `TDIMn` cards in `header=` are dropped with a `UserWarning`. A float column is written as `E24.16` (`float64`) or `E16.8` (`float32`), whose 17 and 9 significant digits give every value back; both read as `float64`. |
| `quantize` | `None` or `str` or `dict` | `None` | Opt-in robust `TFORM=I` + `TSCAL`/`TZERO` for float columns (`"robust"` for all floats, `{"FLUX": "robust"}` per column, or options `{"lo_q","hi_q","keep_zero"}`). Integer columns are left alone, those with nulls too (stored as `float64` with NaN or under a `TNULLn`); naming one raises `TypeError`. Default keeps native float `TFORM`. For a batch stream the first batch with rows fixes each column's scale (see [`table.writer()`](#tablewriter)). |
| `checksum` | `bool` | `False` | Stamp `DATASUM`/`CHECKSUM` on every HDU of the new file (as `torchfits.write(..., checksum=True)`) |
| `compress` | `bool`, `str` or `dict` | `False` | Write a [tile-compressed table](#tile-compressed-tables) (`ZTABLE`, what `fpack -table` writes): `True` picks fpack's codec per column, `"GZIP_1"` / `"GZIP_2"` / `"RICE_1"` applies one codec wherever the column type allows it, `{"FLUX": "GZIP_2"}` sets columns one by one. Binary tables only. |
| `tile_rows` | `int` or `None` | `None` | Rows per tile with `compress=` (default: about 10 MB of rows, as fpack) |
| `progress` | callable or `None` | `None` | Called with a [`torchfits.Progress`](api-core-io.md#progress-and-cancellation) (`done` = rows written, `unit="rows"`) after each batch of a stream (`total=None`), or once after a single table is written (`total` set). Raising from it cancels a stream: nothing is published and no temp file remains |

#### Units, nulls and keywords {#units-nulls-and-keywords}

What *data* says about its columns goes into the file with it, unless `schema=`
or `header=` says something else:

| Data | Units (`TUNITn`) | Nulls (`TNULLn`) | Keywords |
|---|---|---|---|
| astropy `Table`, `QTable` | of its columns | | its `meta`, if there is no `header=` |
| dict with astropy `Column` or `Quantity` values | of its values | | |
| `FITS_rec` of `astropy.io.fits` | of its columns | its masked integers become nulls | |
| Arrow table, batch or stream that was read with `include_fits_metadata=True` | of its fields | of its fields | |
| anything else, such as tensors, pandas and polars | | | |

`torchfits.write()`, `TableHDU`, `insert_hdu()`, `replace_hdu()` and
[`table.writer()`](#tablewriter) do the same, but the writer takes no `meta`.
`insert_column()` and `replace_column()` take the unit of the values if `unit=`
is not given. Nothing is converted: `append_rows()`, `insert_rows()` and
`update_rows()` raise `ValueError` for values in another unit than that of their
column. The lines of `meta["comments"]` become `COMMENT` cards, of another list
only the first value is written, and what no card can hold is left out.

```python
import torchfits
from astropy import units as u
from astropy.table import Table

stars = Table({"FLUX": [1.5, 2.5] * u.mJy}, meta={"OBSERVER": "Leavitt"})
torchfits.table.write("fluxes.fits", stars, overwrite=True)
assert torchfits.read_header("fluxes.fits", 1)["TUNIT1"] == "mJy"

more = Table({"FLUX": [3500.0] * u.uJy})
more["FLUX"] = more["FLUX"].to("mJy")  # without this line, an error
torchfits.table.append_rows("fluxes.fits", more)
```

#### Scales and nulls of `schema=`

`schema` scaling and nulls describe **stored** values:

- With `bscale`/`bzero`, the column data you pass is written as the stored
  integers and the file's readers apply `value = stored * TSCAL + TZERO`.
  `{"F": {"format": "I", "bscale": 0.5, "bzero": 10.0}}` with data `[100, 200]`
  reads back as `[60.0, 110.0]`. `int8` and unsigned data too: without a
  `format` they take the narrowest signed TFORM that holds their dtype
  (`J` for `uint16`), and a value the TFORM cannot hold raises `ValueError`
  naming the column. The exception is an integer `bzero` alone (no
  `bscale`, or 1) on such data: it is the column's offset, and the column
  stores `value - bzero` (see `TZEROn` below).
- `null`/`tnull` is written verbatim as `TNULLn`, which FITS compares with
  the stored value before `TSCAL`/`TZERO`. The exception is a column written
  from `uint16`/`uint32`/`uint64`/`int8` data: torchfits stores it with the
  standard `TZERO` offset, so give `tnull` as a value of that dtype (for
  example `65535` for `uint16`) and it is written as `65535 - 32768` (as
  given in a scaled column, which stores the data as given).
  A `tnull` outside the dtype's range raises `ValueError`, and so does a
  `tnull` for a binary-table column that is not an integer one (only an
  integer column has a `TNULL`; a floating-point column's null is NaN).
- A `tnull` that is not an integer (or an integer string), and a `bscale` /
  `bzero` that is not a finite number, raise `ValueError` naming the field;
  so do the `tnull=` / `tscal=` / `tzero=` arguments of `insert_column` and
  `replace_column`. An ASCII table's `tnull` is the text of its null fields
  and may be any text, such as `'NULL'`.
- A `TZEROn` card in `header=` is the offset of an `int8` or unsigned
  column in a binary table, as `bzero` is: the column stores
  `value - TZERO`, so `uint16` under `TZERO1 = 0` is written as `J`. A
  header that also gives the column's `TFORMn` describes the column as a
  file stores it (a header read from a file does), so its `TZEROn` is no
  offset: the column is stored with its own dtype's convention, and a
  `uint64` column written in place of a `uint32` one under the source's
  header is `K` under `TZERO = 2**63`, not under the `2**31` of the
  `uint32`. To set the offset of a column under such a header, give
  `bzero` in `schema=`, or delete the header's `TFORMn`: a `TZEROn`
  changed in a header that keeps the `TFORMn` is still the card of the
  stored column. The `TZEROn` card of any other column, and
  of an ASCII table's, is dropped, and its values are written as given.
  Every table writer takes the card so.
- An integer `bzero`, or a `TZEROn` card on a column it offsets, that a
  float64 cannot hold, such as `2**63 + 1`, raises `ValueError` naming the
  column: FITS readers read `TZERO` as a float64, so every value would read
  back shifted.
- A `K` column under a `TZERO` other than 0 or `2**63` (a `bzero`, or a
  `TZEROn` card on a `uint64` column) reads back as float64 in torchfits:
  the file holds its values exactly, but those beyond 2^53 in magnitude
  lose their low bits when read. Other readers may not read such a column
  at all (astropy 8.0.3 raises an error).

**Column cards in `header=`.** A header that names its columns (`TTYPEn`,
as a header read from a file does) annotates the written columns of those
names: the `TUNITn`, `TNULLn`, `TDISPn`, `TZEROn` and other column cards of
a header column go to the written column of its name, wherever it is
written, in column order, and those of a named column that is not written
are dropped. Every `TTYPEn` names a column, past the header's `TFIELDS`
too, as for a column added to a header read from a file. A subset or a
reordering of the columns keeps each column's cards with it. A renamed
column loses the cards of its old name: rename it in the header too (its
`TTYPEn`), or with `TableHDU.rename_column`, which renames both. A column
card of a column the header does not name (`TUNIT3` with no `TTYPE3`, or
any card of a hand-built `{"TUNIT1": "m"}`) annotates the written column in
its place, unless that column is another header column's by name. Names
compare as the readers give them (`COLn` for a column without a name, or
with the name of an earlier column), and without case or outer blanks when
that singles out one column. Every table writer applies `header=` so:
`table.write`, `table.writer`, `torchfits.write`, `TableHDU.to_fits`,
`HDUList.write`, `insert_hdu` and `replace_hdu`.

A header column's `TNULLn` is a stored value of the column as the header's
file stored it, so every table writer writes it only where it is still the
null of the written column:

- A null in `schema=` (`null`/`tnull`), and the null `table.writer` picks
  for a column with nulls, is the column's `TNULLn`: the header's card does
  not replace it. For the other column cards, the header's card is written
  over the same card from `schema=` (a `TUNITn` over `unit`).
- In a binary table, a column stored as floating point takes none (FITS
  gives `TNULLn` to integer columns only): a float column, or an integer
  column with nulls that `table.write` or `torchfits.write` stores as
  `float64`, is written without the header's card.
- A header that gives the column's `TFORMn` (a header read from a binary
  table) keeps its `TNULLn` on a column stored with that type and cell and
  under that `TZEROn`, and drops it on any other: an `int16` column's
  `TNULL1 = -1` made a valid -1 null in an `int32` column written in its
  place, and 32767 null in a `uint16` one (stored under `TZERO = 32768`).
  In a header with the cards of a compressed table as they are in the file
  (`decompress=False`), `ZFORMn` is the column's type.
  A header without `TFORMn` gives an integer column its `TNULLn` as is.
- An ASCII table's `TNULLn` is the string a null field holds and goes with
  any field, except that the integer `TNULLn` of a header integer column
  (`-1`) is dropped on a column written as a floating-point field (`E`, `F`,
  `D`), where it would make a valid `-1.0` null. A null string such as
  `'NULL'` is no value of the field and stays.
- A binary table's `TNULLn` is an integer (FITS 4.0, section 7.3.2), and
  every writer writes it as one: the header's `'-5'` or `-5.0` as -5, and
  the null string of a header read from an ASCII table (`'NULL'`, `'*'`),
  on a signed integer column the header does not scale, as the value
  `read_torch` reads the null fields as (the dtype's smallest value,
  `-2147483648` for an `I6` field), when the column holds it. Any other
  card is dropped. So an ASCII table read with `read_torch` and written to
  a binary table under its header, or through an `HDUList`, keeps its
  nulls. torchfits 1.4.0 wrote a text card as text, which CFITSIO and
  astropy take for no null; torchfits reads such a card holding an integer
  (`'-5'`) as that integer, and a rewrite gives every reader the null.

A value an integer `format` in `schema=` cannot hold -- `70000` for `I`,
`-1` for `B`, `1000` for an ASCII `I3` field, which holds `-99` to `999` --
raises `ValueError` naming the column, before anything is written, as in
the row mutations; so does a value of variable-length cells (`1PJ`). The
values are the stored integers, under `bscale` / `bzero` too, except `int8`
and unsigned data stored under its offset convention, and the error says
so. A fraction
the format drops warns (`RuntimeWarning`): a binary column truncates it
toward zero, and an ASCII `Iw` field rounds it (CFITSIO prints the value
with no decimals, ties to even: `1.5` and `2.5` as `2`). `table.writer`
checks each batch so. torchfits 1.4.0 failed with CFITSIO's `RuntimeError`
("datatype conversion overflow") and dropped fractions silently.

A string value longer than the width `schema` gives its column (`"8A"`, or
`"A8"` in an ASCII table) is clipped to that width with a `RuntimeWarning`,
as in the row mutations; without a `format`, the width fits the longest value.

**Values under a format.** A column's format takes values of its kind:
booleans for a logical (`L`) column; booleans, or `uint8` values one per
bit, for a bit (`X`) column; numbers for `B`, `I`, `J`, `K`, `E`, `D` and
an ASCII table's `I`, `F`, `E`, `D` fields; numbers and complex values for
`C` and `M`; text (`str` or `bytes`) for a character (`A`) column. The
format is the one `schema=` gives (`table.write`, `table.writer`,
compressed tables), the type a `table.writer` stream's first batch laid
out, the `format=` of `insert_column` / `replace_column`, or the column a
row mutation or `replace_column` writes into. A fixed-width format takes a
value per row, or a cell of its repeat per row (cells of one length are its
rows, as one `(rows, r)` array). Cells of different lengths go only in a
variable-length (`P`/`Q`) column, whose cells take elements of the kind its
code takes (a `PA` cell `uint8` bytes too, a `PB` cell text too). A
character format also takes a `(rows, w)` `uint8` byte matrix of text, how
`read_torch` returns a string column; so does the column's character
`TFORMn` in `header=` (a binary `wA`, an ASCII `Aw`) on `table.write`,
`torchfits.write`, `table.writer` and an `HDUList`, so a table read with
`read_torch` and written back under its header keeps its strings (bytes
that are not printable ASCII stay a `wB` byte column under a header's
`TFORMn`). The same goes for lists of bytes where the header says `PA` or `QA`. torchfits 1.4.0 wrote such a matrix as a `wB` byte column, and
failed on it in an ASCII table, a column write and a row mutation. Under a
variable-length format, a value per row is a cell of one value, the rows of
a 2-D array or tensor are its cells, and a masked, `None` or `pandas.NA`
value is an empty cell. An ASCII
table takes no cells. Nulls are of no kind. Under a fixed-width format, `None` in a list
of numbers (`[[1, None], [3, 4]]` under `2J`), and in place of a whole list, is a null as
in a column of single values. Without a format, such lists make a variable-length column,
in which integers beside a null become `float64`, and those that `float64` does not hold
raise `ValueError`; nested lists of one shape make an N-D column with nulls. A list of values of several
kinds is of the kind NumPy makes of it: text with anything is text
(`[1, "a"]` under `4A` is `"1"` and `"a"`), complex values with real ones
complex, booleans with numbers numbers, and integers with a floating-point number
`float64`, which rounds those above `2**53` (`[2**60 + 1, 1.0]`). Values of another kind raise
`TypeError` naming the column, what it holds and its format, before
anything is written: `Column 'x' holds booleans, which its FITS format '1E'
cannot store (booleans are written only to a logical (L) or bit (X)
column); nothing was written`. The error is also a `ValueError` and a
`RuntimeError`, which some of these values raised before. torchfits 1.4.0
wrote cells of different lengths under a fixed-width format as extra rows
(`NAXIS2` grown, the other columns padded with zeros), cells of one length
under a format of another repeat as rows too, or as complex pairs, text in
an ASCII number field as a file neither torchfits nor astropy reads, real
cells under `PC` / `PM` as complex pairs (`[1.5]` read as an empty cell),
and booleans into a complex or variable-length numeric column, and a later
`table.writer` batch of booleans into a numeric column, as 1 and 0. Its
row mutations wrote numbers, booleans and cells into a character column as
their text (`True` as `"Tr"`) and anything into a variable-length logical
column as `True`. It refused the other values with an opaque error
(`std::bad_cast`, "Failed to write table column"), and failed on a flat
array of values for a variable-length column, now a cell of one value per
row.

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

**List columns.** A list or tuple of numbers is written as the array NumPy
makes of it (`numpy.asarray`), its integers kept exact: an `int64` column
when `int64` holds every one, else a `uint64` one (stored under
`TZERO = 2**63`) when every one is between 0 and `2**64 - 1`; integers no
64-bit column holds (`[-1, 2**63]`) raise `ValueError` naming the column and
their range (convert them to float64 to store them rounded). A bool among
the integers counts as the integer it is, as NumPy takes `[True, 2]`. A
float among them makes the column float64, as NumPy does, also where NumPy
gives up and makes an object array (`[1.5, 2**64]`). The Python-list cells
of a variable-length column are typed together, as one list of all their
numbers would be (`[[1.5, 2], [3]]` is two `float64` cells); array and
tensor cells keep their own dtypes. Every table writer types a list so, and
so does `insert_column`; the row mutations and `replace_column` type it for
the column it goes into (a NumPy scalar in it as the number it holds), whose
checks then apply. torchfits 1.4.0 wrote
`[1, 2**64 - 1]` and `[-1, 2**63 + 1]` as float64, rounding them.

**Null cells** are the same on every writer: a masked element (a NumPy
masked array, an astropy `MaskedColumn`), `None` or `pandas.NA` among
numbers (real or complex) in a list or object array, `None`, `pandas.NA`
or NaN among strings (how pandas marks a missing string), a null of a
pandas nullable, pandas `string` or polars column, a NaN of a pandas
complex column (how pandas marks a missing complex value), and an Arrow
null. A floating-point column stores them as NaN, a complex one as NaN in
both parts (`nan+nanj`), a boolean one as the FITS logical null (see
below), a string one as blanks. An integer column stores them as its `TNULLn`: the `null`/`tnull`
in `schema=`; without one, a column of one value per row whose values
float64 holds exactly is written as float64 with NaN (as an Arrow integer
column with nulls always was), and any other keeps its integers under a
`TNULLn` it never holds, picked as [`table.writer`](#tablewriter) picks one
(an `int64` column with values past `2**53` is not rounded). A
floating-point column given an integer `format` in `schema=` stores its NaN
elements as that column's `TNULLn` (given, else picked), and an infinity
there raises `ValueError`; CFITSIO stored a NaN as an arbitrary integer
(`-2147483648` in a `J` column) whatever the `TNULLn`. A complex NaN given
as a value (`complex(nan, 0)` in a NumPy array) is written as given.
torchfits 1.4.0 wrote a masked element as its underlying value and
`pandas.NA` among strings as the text `<NA>`, and refused a pandas
`string` column with nulls and a list of complex numbers with `None`
among them.

**A column of nulls only** -- every cell `None` or `pandas.NA`, in a list,
tuple, object array or pandas `object` or `string` column, or an Arrow
`null` or polars `Null` column -- has no type of its own. It is the nulls of
the `format` its `schema=` entry gives (NaN, an integer column's `TNULLn`,
given or picked as above, the logical null, blanks, empty variable-length
cells; a bit column, `X`, has no null and raises `ValueError`), and without
one a column of blank one-character strings (`1A`; `A1` in an ASCII table),
on every writer. A column whose dtype says what it holds (a pandas
`Float32` or an Arrow `int16` column of nulls) keeps it, and a column with
no rows and no type raises `ValueError`. torchfits 1.4.0 wrote
`[None, None]` under an integer, floating-point or vector `format` as
zeros (in an ASCII table, an object array or Arrow column of nulls as
well), raised `RuntimeError` for an object array or Arrow column of nulls
under a binary-table `format` ("not an ASCII (A) column", or
`std::bad_cast`), wrote a list of nulls with no `format` as
variable-length cells (`1PE`; an ASCII table failed) and a polars `Null`
column as `float32` NaN, and refused a pandas `string` column of nulls.

An Arrow table or batch converts its columns as follows: a fixed-size list of
numbers or booleans (how the readers return a vector column) is written as a
fixed-width vector column (`TFORM rX`, with `TDIM` when nested), and its
nulls as above. Categories (`dictionary`), runs (`run_end_encoded`) and the
types of views are written as the values that they stand for, with their
nulls. Every way to write a column raises `ValueError` for a type that FITS
does not have: `timestamp`, `date`, `time`, `duration`, `decimal`, `map`,
`struct`, unions and `float16`. Write times as texts of ISO 8601 or as
numbers with a unit, and decimals as `float64` (`column.cast(pa.float64())`).

**Nulls in vector and N-D cells** keep that fixed layout (`table.write`):

| Column | Null element | Null cell (the whole list) |
|---|---|---|
| float | NaN | every element NaN |
| integer | `TNULLn` sentinel | every element the sentinel |
| boolean | FITS logical null (byte `0`) | every element null |

The integer sentinel is the `tnull` your `schema=` gives (a value of the
column's dtype, as for scalar columns; one that the data also holds raises
`ValueError`), else the one [`table.writer`](#tablewriter) picks for a
scalar column; it is written as `TNULLn`. FITS
nulls are per element, so a null cell reads back as a cell of nulls
(`[None, None, None]`, or NaN for floats), not as a null cell; integer
elements read back as nulls with `apply_fits_nulls=True` and as the stored
sentinel from `read_torch`. An integer column that uses every value of its
dtype cannot store them this way and is written as a variable-length float
column.

**Boolean nulls** -- a masked element, `None`, `pandas.NA` or NaN among
booleans in a list or an object array, a null of a pandas `boolean` or
polars `Boolean` column, and an Arrow null -- are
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
- a null inside a variable-length boolean cell (ragged cells, an Arrow
  `list` column, or cells under a `PL` format): `ValueError` on every
  writer, column write and row mutation -- a whole null cell there is
  written as an empty cell;
- boolean nulls written to a bit (`X`) column, which has no null value:
  `ValueError` from `table.write` and `table.writer`, `TypeError` from the
  row mutations;
- booleans, with nulls or without, written to a format that is neither
  logical nor bit, by any writer: `TypeError`, before anything is written
  (see Values under a format, above; torchfits 1.4.0 raised an opaque
  `RuntimeError` in the row mutations, and its `table.writer` wrote a
  later batch's booleans, masked or not, as 1 and 0).

A list of 1-D arrays (or an Arrow list column) is written as a
variable-length column (`TFORM = '1P<code>'`, such as `1PD` for `float64`
cells; cells in the heap). Its descriptors are
32-bit `P` unless the heap would pass 2^31 - 1 bytes (or one cell 2^31 - 1
elements): then every variable-length column of the table is written with
64-bit `Q` descriptors (`1Q<code>`). `schema={"V": {"format": "1QJ"}}` asks for
`Q` up front; a `P` in `schema=` is widened when the heap needs it, and a
`TFORMn` card in `header=` never relabels the descriptors. A
variable-length character column (`schema={"S": {"format": "PA"}}`, or
`"QA"`) takes `str` or `bytes` cells (ASCII) as well as `uint8` arrays;
`str` cells for any other variable-length format raise `TypeError`.
`int8`, `uint16`, `uint32` and `uint64` cells are stored in their dtype's
offset convention, as a fixed-width column is (`1PB` with `TZERO = -128`;
`1PI`, `1PJ`, `1PK` with `TZERO` = 2^15, 2^31, 2^63), and read back in
that dtype. Not every program knows this convention for variable-length
cells: astropy 7 gives large `uint16` values as negative numbers, and fitsio
refuses them. For files that others read, write `int32` cells instead. An Arrow, polars or pandas (Arrow-backed) list column of no
rows -- a table read with no rows, or sliced to none -- is the column of
cells of its element type, on every writer and column write (a list of
`uint16` is `1PI` with `TZERO = 32768`); a list of an element type no FITS
format holds (strings, `float16`) still asks for `schema=` or `format=`.
torchfits 1.4.0 raised `ValueError` ("cannot infer a FITS format from an
empty sequence") on the writers and `TypeError` on `insert_column` and
`replace_column`.

A variable-length cell is 1-D, on every writer (`table.write`,
`table.writer`, `torchfits.write`, an `HDUList`, `insert_column`,
`replace_column`): a number (a NumPy scalar, a 0-d array or tensor, a
Python number) is a cell of one value, `None` an empty cell, and a cell of
more dimensions raises `ValueError` naming the column (flatten the cells,
or give cells of one shape as one `(rows, ...)` array, a fixed-shape
column). Cells of different dtypes take NumPy's promotion of them
(`numpy.result_type`: `[1, 2]` and `[3.5]` make a `1PD` column), except
that integer cells stay exact: `int64` when it holds them all, else
`uint64`, else `ValueError` (NumPy makes `int64` and `uint64` cells
float64). Python-list cells are typed together by their numbers, as a list
column is. Under a TFORM -- a `schema=` format, the `format=` of
`insert_column`, the column `replace_column` replaces -- the cells are
converted to it: a value its cells cannot hold raises `ValueError` before
anything is written, and a fraction an integer cell drops warns
(`RuntimeWarning`).

A null element inside a variable-length cell -- `None`, `pandas.NA` or NaN
in a list cell, a masked element of a masked-array cell (or of a masked
2-D array's row under a variable-length format), an Arrow null inside a
`list` cell -- is written as an Arrow `list` column's always was, on every
writer, column write and row mutation: NaN in a floating-point cell, the
complex null (NaN in both parts) in a complex one, and an integer cell
with one is a `float64` cell (`[[1, None, 3], [4]]` is a `1PD` column;
`ValueError` when `float64` does not hold its integers). An integer
variable-length format (`1PJ`) has no NaN and refuses it (`ValueError`,
before anything is written), as a logical one does (see the boolean nulls
below). A masked cell with nothing masked is its data. torchfits 1.4.0
refused list cells holding `None` (`std::bad_cast`, or "Dictionary table
writes currently require CFITSIO-native column types"), raised "iteration
over a 0-d array" for masked cells, and wrote a masked element's hidden
value in `insert_column`, `append_rows` and under a variable-length format.

### Nulls in an ASCII table

An ASCII table (`table_type="ascii"`) stores a null as its column's
`TNULLn` text, left-justified in the field and padded with blanks, as
CFITSIO's `fits_write_col_null` writes it (FITS 4.0, section 7.2.2). Every
writer of an ASCII table writes the null cells of a numeric column so:
`table.write`, `table.writer`, `append_rows`, `insert_rows` and
`update_rows` (and an omitted column of `append_rows` / `insert_rows`),
`insert_column` and `replace_column`. A cell is null when the input marks
it (a NaN, or a null cell as [above](#tablewrite): a masked element, `None`
among numbers, an Arrow null) or holds what the readers return for a null
field: the column's `TNULLn` when it is an integer, or
under any other `TNULLn` a signed dtype's minimum, which
[`read_torch`](#tableread_torch) gives such a field in an integer column. A
table read with `read_torch` or `table.read` and written back under its
header keeps its null fields.

The `TNULLn` is the column's `null`/`tnull` in `schema=` (or the `tnull=`
of `insert_column` / `replace_column`), else the column's `TNULLn` card in
`header=`, else, for the row mutations, the column's card in the file.

- An integer column with nulls and no `TNULLn` gets one from `table.write`,
  `table.writer` and `insert_column` (without `format=`), as
  [`table.writer`](#tablewriter) picks it, among the integers its `Iw`
  field holds (whose text fits the field, of the dtype
  [`read_torch`](#tableread_torch) reads the field as): the dtype's most
  negative value (the largest for an unsigned dtype), else the other
  extreme, else the smallest value no cell holds whose text does not begin
  a full-width field (CFITSIO takes `TNULLn` for a prefix of the field:
  `'1'` would make `199` null in an `I3` field). It keeps its `Iw` field: a
  `uint64` column (written in `I20`) gets `2**63 - 1`, an `int16` one in
  `schema={"N": {"format": "I3"}}` gets `-99`. The row mutations and
  `replace_column` do not make one up: they raise `ValueError` (give
  `replace_column` a `tnull=`).
- A floating-point column with nulls and no `TNULLn` gets `'NULL'`
  (`'*'` in a field narrower than four characters), which no number's text
  begins with, from `table.write`, `table.writer` and `insert_column`; the
  row mutations and `replace_column` raise `ValueError`, as for an integer
  column, and so does a later `table.writer` batch with nulls in a column
  its first batch wrote without them. A header's integer `TNULLn` (`'-99'`)
  is no `TNULLn` of a column written as a floating-point field, such as a
  scaled integer field read as floats: CFITSIO takes it for a prefix of the
  field's text. torchfits 1.4.0 refused any NaN, so such a table could not
  be written back under its header.
- A `TNULLn` longer than the column's field (`'NULL'` in an `I3` field)
  raises `ValueError`.
- An infinite value raises `ValueError`: no ASCII field reads back as one.

Each refusal comes before anything is written. `astropy.io.fits` reads a
null field as NaN in a floating-point column and as 0 in an integer one.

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
  the same column names in the same order (`ValueError`), values (and
  variable-length cells) whose dtype casts safely to the first batch's
  (`TypeError`; e.g. `int16` into an `int64` column is accepted, `float64`
  into it is not) and the same cell shape. The numbers of a list have no dtype: they go
  into the column if it can hold every one of them, and so do 64-bit integers for a
  `float64` column. Under a floating-point `format` in `schema=`, each batch is rounded
  to it, as in `table.write()`. A first batch without a number in a variable-length column
  leaves it the type of its cells, or of `schema=`; an empty list has none, and makes a
  `float64` column. String widths are fixed too: a longer string raises `ValueError`
  naming the column -- pass `schema={"NAME": {"format": "32A"}}` to size it
  up front.
- **Nulls.** The null cells of `table.write()` (masked elements, `None`
  among numbers, pandas / polars / Arrow nulls): float nulls become NaN,
  string nulls blanks. An integer column cannot widen to float mid-stream the
  way the one-shot writer widens a nullable integer column, so its nulls are
  stored as a `TNULL` sentinel and read back as nulls; so are the NaN of a
  floating-point column given an integer `format` in `schema=`. `schema={"ID": {"tnull": -1}}`
  sets it (values equal to it then read as null too). Otherwise, when the
  first batch with rows has nulls in the column, the writer picks one: the
  type's most negative value (`-2**31` for `int32`; the largest value for
  unsigned types; the type of the column's integer `format` in `schema=`
  when that is narrower, `-32768` for `I`, as `table.write()` picks it),
  else the other extreme, else the smallest value no value
  of that batch holds (`ValueError` if an 8- or 16-bit column holds every
  value); every writer that makes up a `TNULL` picks it so. A later batch
  holding that value raises `ValueError` (it would read back as null), and
  so does a null in a column whose first batch had none (the column was laid
  out without a `TNULL`; pass `schema=` for it). In an ASCII table nulls are the
  column's `TNULLn` text (see
  [Nulls in an ASCII table](#nulls-in-an-ascii-table)). Vector and N-D cells keep their fixed
  `TFORM` under the same rules: null elements (and every element of a null
  cell) are stored as NaN in float columns and as the column's `TNULL` in
  integer ones, and boolean nulls (in any batch) as FITS logical nulls,
  as `table.write()` writes them. A later batch whose column holds nulls
  only -- in any form, typed or not, as it has no value to lose -- is the
  nulls of the column's type (a column laid out without a `TNULL` raises
  `ValueError`, as for any integer null); a first batch of nulls only lays
  the column out as `table.write()` does, as blank `1A` strings without a
  `format` in `schema=`, so give the column's format there when later
  batches hold other values. torchfits 1.4.0 refused most later batches of
  nulls (`TypeError`) and failed with `std::bad_cast` in a variable-length
  column.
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
`read_header`, `HDUList` and `read_nrows` / `read_table_info` describe the table
that you read (`NAXIS2` rows, the original `TFORMn`).
`read_header(..., decompress=False)` gives the cards that are in the file
(`ZTABLE`, `ZFORMn`, `ZCTYPn`, ...), as for compressed images.

A read decodes only the row tiles its `row_slice` / `rows` /
`start_row`–`num_rows` window touches and the columns it projects (plus its
`where=` columns) -- reading only those tiles' compressed bytes, their
variable-length arrays included -- on all cores and in memory. The table keeps up to
256 MiB of what it has decoded while its file stays open
([`TORCHFITS_UNPACKED_CACHE_BYTES`](architecture.md#environment-variables)), so a scan in small batches
decodes a tile once or twice, and not for every batch. A row
window costs the whole tiles it touches: write with a smaller `tile_rows`
when random row access matters more than the last few percent of ratio. Mutations
(`append_rows`, `insert_column`, ...) refuse a compressed table with
`ValueError`: expand it with `torchfits decompress` first. Corrupt tiles
raise `FITSFormatError`, which is a `ValueError` too, naming the file, the tile and
the column. `fpack -table` output of a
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

`table.read`, `read_torch`, `scan`, `scan_torch`, `reader` and the table datasets all
take the operators below, and give the same rows. Native code evaluates the predicate while
it reads the columns that it names, and then gathers only the matching rows, so a filter
never imports PyTorch or NumPy, and needs memory only for its result. That holds for
binary, ASCII and tile-compressed tables. It applies
inside the requested window (`row_slice=`, `rows=`, and each batch of a scan).
A vector or N-D column takes part [with one of its values](#values-in-cells) or
[with all of them](#whole-cells), and a variable-length column raises `ValueError`.

Root `torchfits.read()` has no `where=` parameter.

**Operators:**

| Operator | Example |
|---|---|
| `=` or `==` / `!=` | `where="CLASS = 'star'"` |
| `<` / `>` / `<=` / `>=` | `where="MAG_G < 20"` |
| `AND` / `OR` | `where="MAG_G < 20 AND DEC > 0"` |
| `NOT` | `where="NOT CLASS == 'star'"` |
| `IN (...)` | `where="ID IN (1, 2, 3)"` |
| `NOT IN (...)` | `where="ID NOT IN (4, 5)"` |
| `BETWEEN ... AND ...` / `NOT BETWEEN` | `where="MAG_G BETWEEN 15 AND 20"` |
| `IS NULL` / `IS NOT NULL` | `where="DEC IS NOT NULL"` |
| another column | `where="PSF_MAG < AUTO_MAG"` |
| `+` `-` `*` `/` `%` `**` | `where="FLUX / FLUX_ERR > 5"` |
| `&` and `\|`, the bits of integers | `where="FLAGS & 4 == 0"` |
| a function | `where="angsep(RA, DEC, 150.1, 2.2) < 0.5"` |
| a logical column alone | `where="IS_STAR AND MAG_G < 20"` |
| one value of a cell with several | `where="MAGS[2] < 20"` |
| a condition for all values of a cell | `where="any(MAGS < 20)"` |
| how many of them pass | `where="count(MAGS < 20) >= 2"` |
| one number of a whole cell | `where="mean(MAGS) < 20"` |

Keywords are case-insensitive; column names are case-sensitive. `&&`, `||`, and `!` or
`~` stand for `AND`, `OR` and `NOT`. So do `&` and `|` behind a comparison, as in
`(MAG_G < 20) & (DEC > 0)`.

A number can stand on either side (`20 > MAG_G`), and a formula wherever a column can:

```python
clean = torchfits.table.read("catalog.fits", where="FLAGS & 0b110 == 0")
detected = torchfits.table.read_torch(
    "catalog.fits",
    columns=["RA", "DEC"],
    where="FLUX > 5 * FLUX_ERR AND FLUX IS NOT NULL",
)
near = torchfits.table.read("catalog.fits", where="angsep(RA, DEC, 150.1, 2.2) < 0.05")
```

<a id="values-in-cells"></a>
**One value of a cell:** `NAME[2]` stands for a value of a vector column wherever a column
can stand, and reads nothing else of the cell. It counts as the arrays of `read_torch` do,
**from 0**, and `-1` is the last one:

```python
bright = torchfits.table.read("catalog.fits", where="MAGS[2] < 20")  # r of ugriz
red = torchfits.table.read("catalog.fits", where="MAGS[1] - MAGS[2] > 0.6")
flagged = torchfits.table.read("catalog.fits", where="FLAG_BITS[0] OR FLAGS[1] & 4 != 0")
```

For an N-D cell (`TDIMn`), give one place for each axis in the order of `shape_cells=True`,
as in `IMAGE[1, 2]`, or one that counts through the flat cell, as a plain read returns it.
In a cell of several texts, `NAMES[1]` is the second text.

!!! warning "CFITSIO counts from 1"
    `MAGS[3]` in a filter of CFITSIO or `fitsio` is `MAGS[2]` here, and their
    `IMAGE[3,2]` is `IMAGE[1, 2]`: they have the axes in the order of `TDIMn`.

<a id="whole-cells"></a>
**All values of a cell:** inside `any(...)`, `all(...)` and `count(...)`, a condition has an
answer for each value of a cell. `sum`, `mean` (or `average`), `median`, `stddev`, `min` and
`max` make one number of a cell or of a formula with it:

```python
seen = torchfits.table.read("catalog.fits", where="any(MAGS < 20)")
red = torchfits.table.read("catalog.fits", where="count(MAGS > MAGS[0]) >= 2")
quiet = torchfits.table.read("catalog.fits", where="max(MAGS) - min(MAGS) < 0.1")
clean = torchfits.table.read("catalog.fits", where="NOT any(FLAGS & 4 != 0)")
```

A column with one value in a row goes with each value of the cell, as in
`any(MAGS < LIMIT)`. Two vector columns go together value by value, and need the same
number of them. Texts and bits work too: `any(NAMES = 'M31')`, `sum(FLAG_BITS) > 3`.

!!! note "Cells with missing values"
    - `count` counts the values that pass, so a null or NaN is not among them.
      `count(MAGS IS NOT NULL)` is how many a cell has.
    - `sum`, `mean`, `median`, `stddev`, `min` and `max` leave missing values out. They are
      null if none is left.
    - `any` and `all` follow SQL: if the values that are there do not decide, the answer is
      unknown, and neither `any(...)` nor `NOT any(...)` selects the row.
    - `stddev` divides by n - 1, and is null for a single value. `median` of an even number
      is the mean of the two in the middle.

!!! note "Names in CFITSIO"
    `SUM(MAGS < 20)` is `count(MAGS < 20)` here, `NVALID(MAGS)` is
    `count(MAGS IS NOT NULL)`, and `AVERAGE`, `MEDIAN`, `STDDEV`, `MIN` and `MAX` have the
    same names. CFITSIO takes the lower one of two values in the middle for its median, and
    has 0 as the deviation of a single value.

**Functions:** `abs`, `sqrt`, `exp`, `log` (natural), `log10`, `sin`, `cos`, `tan`,
`arcsin`, `arccos`, `arctan`, `arctan2(y, x)`, `sinh`, `cosh`, `tanh`, `floor`, `ceil`,
`round`, `min(a, b)`, `max(a, b)`, and `angsep(ra1, dec1, ra2, dec2)`, the angle between
two places on the sky. `asin`, `acos`, `atan` and `atan2` are other names of the arcs. `angsep`
takes and gives degrees, and all others radians.

!!! note "How formulas count"
    - Integers stay integers with `+`, `-`, `*`, `%`, `abs`, `min` and `max`, and are exact
      up to 128 bits. A larger one raises `ValueError`. `/`, `**` and the other functions
      make `float64` numbers, so `1 / 2` is 0.5.
    - `**` binds closest, then `*`, `/` and `%`, then `+` and `-`, then `&`, then `|`, then
      a comparison: `FLAGS & 4 == 0` means `(FLAGS & 4) == 0`, as in Python. Behind a
      comparison, bits need the parentheses: `4 == (FLAGS & 4)`.
    - `%` has the sign of the first number, as in C, and `round` takes a half up.
    - Where a number has no result, the formula is null, and no predicate selects the row:
      with a null or NaN in it, and also for `x / 0`, `x % 0`, `sqrt(-1)`, `log(0)` and
      `arcsin(2)`. `FLUX / FLUX_ERR IS NULL` finds such rows.
    - A logical column counts as 1 and 0.

!!! note "Words and columns"
    A word without quotes beside a column with numbers is another column, if the table has
    one with this name. Beside a text or logical column it is a text, as in
    `CLASS = star`. Quotes always make a text.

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
    from `table.read` and as NaN from `read_torch`, and so does an ASCII
    table's null field (its text is the column's `TNULLn`) in a
    floating-point column.
    This holds identically on all three read backends (`auto`, `cpp`, `torch`)
    and matches the `torchfits.where` reference evaluator. Use `IS NULL` /
    `IS NOT NULL` to test for absence. `== NULL` / `!= NULL` on a numeric or
    logical column raise `ValueError`.

    `TNULLn` is the stored value, compared before `TSCALn`/`TZEROn` as in
    the FITS standard: on a `uint16` column (`TZERO = 32768`) `TNULL = 0`
    marks cells that read as `32768`. A `TNULL` outside the stored range but
    valid for the column dtype is read as a value-space null.

### `backend=` on `table.read` / `table.scan`

It has no effect any more. `"auto"`, `"cpp"` and `"torch"` are accepted, and any other
value raises `ValueError`.

Disk cache roots use the `TORCHFITS_*` variables in
[Environment variables](architecture.md#environment-variables).

---

## Predicate Helpers

The `torchfits.where` module provides predicate parsing and evaluation
outside of table reads.

```python
from torchfits.where import evaluate_where, parse_where_expression

expr = parse_where_expression("MAG_G < 20 AND DEC IS NOT NULL")
mask = evaluate_where(expr, {"MAG_G": magnitudes, "DEC": declinations})
# mask: one bool per row, a NumPy array, or a tensor where NumPy is not installed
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
def append_rows(path, rows, hdu=1, *, atomic=False): ...
def insert_rows(path, rows, *, row, hdu=1, atomic=False): ...
def update_rows(path, rows, row_slice, hdu=1, *, mmap="auto", atomic=False): ...
def delete_rows(path, row_slice, *, hdu=1, atomic=False): ...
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
# mapping: {"old": "new"}
def rename_columns(path, mapping, hdu=1, *, atomic=False): ...
def drop_columns(path, columns, hdu=1, *, atomic=False): ...
```

`row_slice` is a `slice` or `(start, stop)` tuple (0-based, Python style);
`delete_rows` also takes a single row index. `insert_rows` requires the
keyword `row=` (0-based insert index; no default).

`rows` is a dict of columns (lists, NumPy arrays, tensors, pandas or polars
Series, Arrow arrays), an Arrow table or record batch, a pandas or polars
DataFrame, or an astropy `Table`; torchfits 1.4.0 refused a DataFrame, and
took a Series or Arrow array given for a string column as one row.
`append_rows` / `insert_rows` accept a subset of the columns. On a binary
table an omitted column is filled with its undefined value: `TNULL` for an
integer column that has one (stored as-is, so it reads back as null whatever
its `TSCAL` / `TZERO`), NaN for a floating-point or complex column. On an
ASCII table an omitted numeric column that has a `TNULLn` gets null fields
(its `TNULLn` text), and a NaN written to an ASCII column is a null field
too (see [Nulls in an ASCII table](#nulls-in-an-ascii-table)). Other
omitted columns get zeros (blank strings, empty variable-length arrays).

**Null cells** in `append_rows`, `insert_rows` and `update_rows` -- masked
elements, `None` or `pandas.NA` among numbers, `None`, `pandas.NA` or NaN
among strings, Arrow, pandas and polars nulls, and a NaN for an integer
or complex column -- are written as the column's null:
NaN in a floating-point column, NaN in both parts in a complex one, the
logical null in a logical one, blanks in a string one, the `TNULLn` text
in an ASCII table, and in an
integer column its `TNULL`, stored as is (it reads back as null whatever the
column's `TSCAL` / `TZERO`). An integer column without a `TNULL` has no
null: the call raises `ValueError` and writes nothing
(`torchfits.update_header(path, {"TNULL3": -1}, hdu=1)` gives column 3
one). An infinity for an integer column raises `ValueError`. A null inside a
variable-length cell raises `ValueError`. A column of nulls only (`[None]`,
an Arrow `null` array) is the column's nulls whatever its form: empty cells
in a variable-length column, every element null in a vector one, and a
bit column (`X`), which has no null, raises `ValueError`. torchfits 1.4.0
wrote a masked element as its underlying value (and so, in a complex
column, did 1.4.1's development series) and `pandas.NA` among strings as
the text `<NA>`, refused `None` and Arrow nulls, raised `TypeError` for
`pandas.NA` among complex numbers and for a real tensor written to a
complex column, and wrote a NaN into an integer column as an arbitrary
integer (`-2147483648` for `J`) with a warning.

Values of a kind the column's format does not take (booleans for a
numeric column, numbers for a character one, cells of different lengths for
a fixed-width one) raise `TypeError` before anything is written, as in
`table.write` (see [Values under a format](#tablewrite)); a value per row
written to a variable-length column is a cell of one value, and the rows
of a 2-D array its cells.

`update_rows`, `append_rows`, `insert_rows`, `insert_column` and
`replace_column` raise `ValueError`, before writing anything, when a value
does not fit an integer column (for example `70000` into a `uint16` column,
or `2.0**40` into an `int32` one). Float values
are judged as they will be stored: a plain integer column truncates them
toward zero (with a `RuntimeWarning` when a fraction is dropped), while a
`TSCAL` / `TZERO` column (unsigned conventions included) stores
`(value - TZERO) / TSCAL` rounded half away from zero, and that stored value
must fit the column's `TFORM`. An ASCII table's `Iw` field holds the integers
whose text fits in `w` characters, up to `2**53` in magnitude.

Without `format=`, `insert_column` / `replace_column` infer the TFORM from
the values. As in `table.write`, `uint16` / `uint32` / `uint64` values become
`I` / `J` / `K` with `TZERO` = `2**15` / `2**31` / `2**63`, and `int8` becomes
`B` with `TZERO = -128`. On an ASCII table (`XTENSION = 'TABLE'`) the inferred format is an
ASCII one (`I6`, `I11`, `E24.16`, `A8`, ...); values an ASCII table cannot
hold (booleans, vectors, complex) raise `ValueError` asking for `format=`.
An ASCII field has no `TZERO` convention: as in `table.write`, `int8` values
take `I6`, `uint16` `I11` and `uint32` / `uint64` `I20`, holding the values
themselves (values past `2**53` raise `ValueError`).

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
`uint16`, a fraction for an unsigned column, an infinity for an integer
TFORM) raises `ValueError` naming the column, before anything is written.
Passing `tscal=` or `tzero=` sets a new scaling, and the values are then the
stored integers, as with `bscale` / `bzero` in `table.write`: `int8` and
unsigned values too (without `format=`, in the TFORM `table.write` gives
them, `J` for `uint16`), except under an integer `tzero=` alone, which is
their offset (`value - tzero` is stored).

`insert_column` and `replace_column` take null cells as the row mutations
do, NaN for an integer column included. An integer column's null is its
`TNULL`: `tnull=`, else (`replace_column`) the column's card, in the domain
of the values (a value of an unsigned convention, a stored integer of any
other scaled column); without one the call raises `ValueError` -- except
`insert_column` with neither `tnull=` nor `format=`, which writes integers
with nulls as `table.write` does: float64 with NaN when float64 holds the
values, else (and always in an ASCII table) the integers under the `TNULL`
`table.write` picks. A `tnull=` outside the column's range, or for a column
that is not an integer one, raises `ValueError`. Values of nulls only are
the nulls of the column's format, as in the row mutations: `insert_column`
takes `format=`'s, and without one writes blank strings (`1A`), as
`table.write` writes a column of nulls only.

```python
import numpy as np
import torchfits

torchfits.table.write(
    "s.fits",
    {"f": np.array([100, 200], dtype=np.int16)},
    schema={"f": {"format": "I", "bscale": 0.5, "bzero": 10.0}},
    overwrite=True,
)
torchfits.table.replace_column("s.fits", "f", [11.5, 12.0])
assert torchfits.table.read_arrow("s.fits").column("f").to_pylist() == [11.5, 12.0]
```

```python
import numpy as np
import torchfits

torchfits.table.write("t.fits", {"a": np.arange(3, dtype=np.int64)}, overwrite=True)
u16 = np.array([0, 40000, 65535], dtype=np.uint16)
torchfits.table.replace_column("t.fits", "a", u16)  # now TFORM '1I', TZERO 32768
torchfits.table.read_torch("t.fits")["a"].dtype  # torch.uint16
torchfits.table.replace_column("t.fits", "a", u16, format="1J")  # plain int32
```

Every mutation takes the `COL<i>` name of a column with no (or a repeated)
`TTYPE` card (see [Column names](#column-names)). Column rewrites keep such a
column's original `TTYPE` card (or its absence) while it stays at position
`i`; when `insert_column` moves it, it is written with `TTYPE = 'COL<i>'` (its
old name) so reads keep returning the same name.

A mutation does not wait for readers, and a reader that is open meanwhile
(`torchfits.open_table_reader(...)`) sees the change at its next read. A read
that runs on another thread at the same moment can return rows from before and
from after a change that is made in place. `atomic=True` prevents that, because the
change happens in a copy, which then replaces the file. Changes of one file wait for each
other, also in different programs, and one that raises an error leaves the file as it
was: see [Changes in place](api-core-io.md#changes-in-place).

`append_rows`, `insert_rows`, `update_rows`, `delete_rows`, `rename_columns`
and `drop_columns` edit the file in place, which a file compressed as a whole
(`.gz`, `.bz2`, `.Z`, `.zip`, ...) cannot be: they raise `ValueError` naming
the compression before anything is written, as
[`update_header()`](api-core-io.md#update_header) and
[`write_subset()`](api-core-io.md#write_subset) do. `insert_column` and
`replace_column` rewrite the file, so they take a gzip or bzip2 file and
compress the result again.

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
`unicodeChar` for other text; timestamps as ISO 8601 `char` with
`xtype="timestamp"`, a time-zone-aware one converted to UTC). A column that
[`time_columns=`](#time-columns) has converted refers to a `TIMESYS` element
with its time scale and, from `TREFPOS`, its reference position; other
timestamps are in UTC for a reader. Columns come with `unit`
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
# df: FITSPolarsFrame, not a pl.DataFrame subclass: df.frame is the DataFrame,
# df.field_meta / df.table_meta the FITS metadata; other attributes (df.height,
# df.filter(...)) are the DataFrame's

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
# result: a pyarrow.Table or pyarrow.RecordBatchReader, depending on the DuckDB
# version; pyarrow.table(result) gives a Table either way.
# return_arrow=False returns the DuckDB relation instead.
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

pandas makes `float64` of an integer column with nulls, and `float64` does not have every
integer beyond 2**53. A column with such numbers and nulls gets the nullable type `Int64`
or `UInt64` from `table.to_pandas()`, so that identifiers of sources stay what they are.
If its cells have several integers, they are arrays of Python's integers with `None`.
With `stream=True`, each frame chooses its types alone, by the rows that are in it. So
`pandas.concat()` can make `float64` of the frames: use `to_pandas(scan(...))` instead,
which joins the rows first.
With `types_mapper=` or `integer_object_nulls=`, which go to pandas, you choose yourself.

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
- `hdu`: the 0-based index of the HDU whose `EXTNAME` (or `HDUNAME`) /
  `EXTVER` (and `XTENSION`) match `MEMBER_NAME` / `MEMBER_VERSION` (and
  `MEMBER_XTENSION`); else `MEMBER_POSITION - 1` (the convention counts the
  primary HDU as 1); else the `MEMBER_NAME` string, or `None` when the row
  gives neither a name nor a position. A remote or missing member file is
  not opened for the lookup (a remote one would be downloaded whole), so
  its position is used.
- the other fields are the row as stored, `None` for a missing column or a
  blank cell (and for a `MEMBER_VERSION` or `MEMBER_POSITION` of 0). A table
  with none of the `MEMBER_*` columns raises `ValueError`.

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

- `table.dataset(path, **kwargs)` reads the whole table into memory
  (through `table.reader`, which takes the keywords) and returns it as an
  in-memory `pyarrow.dataset.Dataset`.
- `table.scanner(path, *, columns=None, where=None, filter=None,
  batch_size=65536, use_threads=True, **kwargs)` streams
  `table.reader(path, where=where, **kwargs)` through a
  `pyarrow.dataset.Scanner`, which applies `columns=` and the Arrow `filter=`
  expression to each batch. A list of column names without `filter=` is read
  alone (as `scan(columns=...)` reads it), with any column `time_columns=`
  names; with `filter=`, which may test any column, every column is read.
- `table.clear_cache()` calls [`torchfits.cache.clear_cache()`](api-core-io.md#cache-utilities).

The public constant `torchfits.table.TABLE_BACKENDS` lists recognized table
backend names for callers that select an explicit backend.
