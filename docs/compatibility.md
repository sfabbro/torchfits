# Environment & Platform Compatibility

Supported Python versions, PyTorch versions, CUDA flavors, and operating systems for **torchfits**.

Supported FITS structures and conventions are listed under [FITS format coverage](#fits-format-coverage) below.

---

## Supported Environments

| Component | Supported |
|---|---|
| **Python** | **3.11 or newer** (tested to 3.15) |
| **PyTorch** | **2.12 or newer** (`torch>=2.12`, no upper bound) |
| **Hardware & CUDA** | **CPU**, **any CUDA build of a supported PyTorch**, **Apple Silicon MPS** |
| **Operating Systems** | **Linux** (`x86_64`, `aarch64`, glibc 2.28+)<br>**macOS 14+** (`arm64` Apple Silicon) |
| **Core Libraries** | **PyArrow ≥ 26.0.0** |
| **Optional** | **NumPy ≥ 2.4.6** ([what needs it](install.md#without-numpy)) |

The operating systems above have wheels, one for every Python from 3.11 on. Elsewhere
`pip` builds torchfits from source, with Rust 1.89 or later and a C compiler.

---

## PyTorch Version Support

torchfits links no libtorch. It decodes FITS data into its own buffers and hands them
to PyTorch through DLPack (zero copy), using only PyTorch's public Python API. So it is
not tied to the PyTorch C++ ABI of any one minor release, and works with every PyTorch
from the floor up.

| PyTorch Version | Status |
|---|---|
| **2.12 – 2.15** | Tested in CI (floor and newest), `pip install torchfits` |
| **Newer releases** | Supported (no upper bound); report regressions |
| **Older than 2.12** | Unsupported (below the tested floor) |

The floor and the newest tested minor live in `scripts/torch_support.json`.

---

## CUDA & Accelerator Compatibility

- **Universal CUDA / CPU Wheels:** A single `torchfits` wheel functions with every CUDA flavor of every supported PyTorch (`cu126`, `cu128`, `cu130`, ...) as well as CPU-only (`+cpu`) installations. Decoding runs on the CPU; `device=` moves the result with PyTorch.
- **Apple Silicon (MPS):** PyTorch's `arm64` wheels for macOS leverage Metal Performance Shaders (`device="mps"`).
- **No GPU needed to read:** decoding runs on the CPU, so a CUDA build of PyTorch reads files on a machine without a GPU as long as `device=` stays `"cpu"` (the default). There is no automatic fallback: `device="cuda"` on such a machine raises PyTorch's error.
- **MPS dtype handling:** `device="mps"` (and `mps:N`) downcasts `float64 → float32` and `complex128 → complex64` before the host-to-device transfer because MPS has no native 64-bit float/complex. Each downcast emits a `UserWarning` (Python's default filter shows it once per call site): `MPS does not support float64; downcasting to float32 (precision loss)` and `MPS does not support complex128; downcasting to complex64 (precision loss)`. The result keeps its shape and lands on the requested device; CPU and CUDA paths keep 64-bit.
- **Scaled images:** A real `BSCALE`/`BZERO` on BITPIX=8 or 16 is read as float32. The same on BITPIX=32 or 64 is read as float64, so integers above 2^24 are not rounded. `BLANK` on a plain integer image uses that same float dtype so the blank pixel can be NaN. Signed-byte and unsigned integer conventions (`BZERO` of -128, 32768, 2^31 or 2^63 with `BSCALE=1`) stay integers unless the image has an integer `BLANK`; then they read as that same float dtype, with NaN at the blank pixels. A `BSCALE` or `BZERO` that is no number is read as CFITSIO reads it (see [Upgrading from 1.4.0](#upgrading-from-140)). Native `BITPIX=-32` images stay float32. Table `TSCAL`/`TZERO` on real columns is float64.

### Known limitations

- **Windows is unsupported; use WSL2.**
- **Python 3.15 on macOS needs PyTorch 2.15+:** PyTorch 2.14's cp315 macOS wheels were built against CPython 3.15.0b3 headers and segfault on the first tensor operation outside the main thread ([pytorch/pytorch#200779](https://github.com/pytorch/pytorch/issues/200779)). torchfits requires `torch>=2.15` there, so `pip` installs a working pair.
- **Runtime env knobs:** every `TORCHFITS_*` variable the library reads, with its default and effect, is listed under [Environment variables](architecture.md#environment-variables). Those knobs are not a stable public API and may change without notice.
- **`KMP_DUPLICATE_LIB_OK`:** on macOS, importing `torchfits` runs `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` before PyTorch loads; other platforms leave the variable alone. macOS otherwise aborts when PyTorch's `libomp` and a second OpenMP runtime (Homebrew or conda) are both mapped. An existing value is left alone. See [Install](install.md) if you import `torch` first.
- **Hosts of URLs:** the host of an `http`/`https` URL is classified before each request: any address that is not globally routable (private, loopback, link-local, shared `100.64.0.0/10`, reserved) is blocked, and a numeric host must be canonical dotted-decimal IPv4 (`0177.0.0.1`, `127.1` or `2130706433` are refused because resolvers disagree on them). torchfits dials the addresses from that lookup, so a DNS answer that changes afterwards has no effect, or, when `http_proxy`/`https_proxy` applies, connects to the proxy, which resolves the (still guarded) target itself. Every redirect is checked the same way.

---

## Upgrading from 1.4 to 2.0 {#upgrading-from-14}

See [Upgrading to 2.0](migrate-2.0.md).

---

## Upgrading from 1.4.1 to 1.4.2 {#upgrading-from-141}

1.4.2 is a bug-fix release with CFITSIO 4.8.0, and code needs no change. These
results differ:

- A header text that does not fit on its card, because the name is long or the
  text has quotes, goes on in `CONTINUE` cards. 1.4.1 cut it without an error.
  A name so long that its card has no room for a text raises `ValueError`.
- A tensor whose sign PyTorch keeps in a flag, such as `x.conj().imag`, is
  written with that sign.
- A file that another program replaces is read as one version of it. In 1.4.1 a
  read of an HDU by name, of several HDUs, of data with their header or with
  `where=` could take the header of one version and the data of the other, also
  for a second after the change. When this happens to a scan after its first
  batch, `table.scan` without `where=` goes on with the file it started with,
  and the other scans raise `RuntimeError`.
- The data of an HDU from `torchfits.open()` belong to the header that the list
  has. When another program has replaced the file since, and the HDU has another
  header now, the read raises `RuntimeError`: open the file again. 1.4.1 returned
  the new data next to the old header. A command that reads its input in several
  steps stops without an output when the input changes in between.
- A tile-compressed image with a damaged tile that holds more or fewer pixels than
  it should raises `RuntimeError`. 1.4.1 could crash, or return pixels that were
  never set.
- A gzip-compressed `int64` image with a `BSCALE` or `BZERO` has its values.
  1.4.1 returned pixels that were never set.
- Compressed images of 64-bit integers, of 4 or 5 dimensions, and with
  `ZCMPTYPE = 'NOCOMPRESS'` can be read, and 4 or 5 dimensions can be written. 1.4.1
  raised an error for them.
- Some compressed float images have other values, because 1.4.1 read them wrongly:
  those that astropy wrote with `RICE_1` and `quantize_level=0`, which came back as
  values near 1e-43, and those with a `BSCALE` or `BZERO`, which was not applied to
  every tile.
- A table that has a column without elements (`TFORMn = '0A'`) can be read. That
  column is an `(n, 0)` tensor, or empty strings or lists in Arrow. 1.4.1 raised an
  error for every read of the table, also for its other columns.
- A string column with several texts in each cell (`TFORMn = '12A'` with
  `TDIMn = '(4,3)'`), as astropy and fitsio write it, reads as all its texts in
  one string, each filled up with blanks: `'ab  cdefg'`. 1.4.1 returned only the
  first text, `'ab'`, also to `where=`. An array of texts given to `append_rows`,
  `insert_rows` or `update_rows` is stored as its texts; 1.4.1 stored how Python
  prints the array.
- A function that reads or changes a table raises `ValueError` for a file name such
  as `cat.fits[T2]` when `hdu=`, which is 1 by default, is not that HDU. 1.4.1 took
  HDU 1. Pass the plain name and `hdu="T2"`.
- `append_rows`, `insert_rows`, `update_rows` and `replace_column` raise `ValueError`
  for astropy values in another unit than their column. 1.4.1 stored the numbers as
  they were.
- A column of lists of integers with a null, for which torchfits writes floats,
  raises `ValueError` when an integer is too large for them. 1.4.1 rounded it.
  Give cells of one length as a NumPy masked array, which is stored exactly.
- `update_rows` with a null in a `uint64` column stores the right values, and floats
  with a NaN go into unsigned columns as they are. 1.4.1 stored other numbers, such
  as 0 for 9.0. Tables changed this way with 1.4.1 are worth a check.
- A `None` among the lists of a column with a format such as `3E` or `3J` is written
  as nulls. 1.4.1 wrote zeros, and for a `None` in another list of that column 0 or
  the lowest integer.
- `uint16`, `uint32`, `uint64` and `int8` values with a floating-point `format` in
  `schema=` are stored as they are, without a `TZEROn`. 1.4.1 took the offset of
  their type from them, so that small numbers in `uint64` and `uint32` columns read
  back as 0. Files written this way with 1.4.1 have lost those numbers.
- `table.writer` keeps 64-bit integers in a variable-length column whose first batch
  has only empty cells, and raises `TypeError` for those that a `float64` column does
  not hold. 1.4.1 rounded both.
- `append_rows`, `insert_rows` and `update_rows` store negative `int8` values as they
  are in a column of another type. 1.4.1 stored -1 as 255. Tables changed this way
  with 1.4.1 are worth a check.
- A list column of an Arrow or polars table in which every row is null or empty keeps
  its type. 1.4.1 wrote `1PE`, or blank strings.
- A download that was cut begins again when the server has another version of the
  file by then. With a server that ignores `If-Range`, 1.4.1 could put the parts
  of two versions together.
- `stage(refresh=True)` fetches a file again when its server sends neither `ETag`
  nor `Last-Modified`. In 1.4.1, a new version of equal size was not noticed.
- A map-style dataset over URLs fetches the files of a batch together, and looks
  ahead only while items are read in order. In 1.4.1 every item also fetched the
  next 16 to 64 files of the list, whatever the sampler picked. A loader that
  shuffles gets its files sooner with `num_workers`, or with `stage()` before.
- Files of your own in the folder that `TORCHFITS_RANGE_CACHE` names stay there.
  1.4.1 removed FITS files from it when the cache was over its budget.
- A read of a URL in several steps (several HDUs, or variable-length columns) has
  all of its data when another program evicts parts of the range cache meanwhile.
  1.4.1 could return zeros for the first steps on a slow connection.
- An object store that the environment names (`AWS_ENDPOINT_URL`, `GOOGLE_BASE_URL`,
  `AZURE_STORAGE_ACCOUNT_NAME` and the like) has its own entries in the cache, so
  such objects are fetched once more. 1.4.1 returned the copy from the first server
  after a change of these variables.
- Masked arrays in the list of a column, and `None` for a row of `table.writer`,
  need a `TNULL` if the column has integers: `append_rows`, `insert_rows`,
  `update_rows`, `insert_column`, `replace_column` and the later batches of a
  stream raise `ValueError` without one. 1.4.1 wrote the numbers below the
  masks, and `-2**63` for the row.
- With `HCOMPRESS_1`, images of 16-bit integers with more than 32768 columns have
  narrower tiles, and a `tile_shape=` with a longer side raises `ValueError`. Files
  that 1.4.1 wrote from such images can have wrong pixels, as can those of more than
  8192 columns whose two halves differ by much: write them again from their source.
- `ZSCALE` and `ZZERO` in the header of a compressed image are left out, as `ZBLANK`
  and the other cards that describe the tiles are.
- A tile of a compressed float image is stored without loss if its steps would be
  finer than its floats, or if it has values close to the largest float. 1.4.1 could
  give 0, NaN or infinity for some of its pixels.
- A compressed image whose tiles can need more than 2 GiB has the column format
  `1QB` instead of `1PB`. CFITSIO, fitsio and astropy read both.
- A cutout or image section keeps its place on the sky when the header has no
  `CRPIXn`, and a section with a step or a reversed axis also when it has `PCi_j` or
  SIP. 1.4.1 left these cards as they were. A section keeps infinite pixels, which
  were NaN, and a pixel 0, as in `[0:3,*]`, is an error: 1.4.1 took it for the last
  pixel and returned the rest of the axis in reverse.
- A null in an Arrow dictionary column is a blank text or a null. 1.4.1 wrote the last
  category in its place, such as `GALAXY` for an object without a class. Tables that
  1.4.1 wrote from such columns are worth a check.
- `torchfits convert` of several tables stops with an error when a column has another
  unit, time scale, reference date, place on the sky or wavelength than in one before
  it. 1.4.1 put mJy behind Jy without a word. `convert -e 0` of a file whose primary
  HDU has no data is an error, too, and no longer an empty table.
- `torchfits transform` without `-e` takes the first image of the file, as a compressed
  file has nothing in HDU 0. An image without pixels is an error. 1.4.1 wrote an empty
  image.
- An integer column with nulls and values beyond 2^53 is a nullable `Int64` or
  `UInt64` column in pandas, and cells with several such values have Python's
  integers. 1.4.1 gave `float64`, which rounds them. Other
  integer columns with nulls are `float64` as before.
- Transforms return the `ivar` of integer weight maps as `float32` (`float64` for `int64`), and
  `ivar_from()` and `sigma_from()` do the same with integers. The results had been cut to integers.
- Iterable datasets shuffle and cut in another order for the same seed if they have DataLoader workers
  or a `rank` above 0. Two workers could draw the same random numbers. One process keeps its order.
- Random groups of integers with a parameter that they cannot hold (NaN, infinite, or with fractions
  and no `PSCALn`) raise `ValueError`. 1.4.1 wrote 0 or rounded.
- An `Ew.d` field of an ASCII table is always `float64`, as in astropy. 1.4.1 read one with up to 6
  decimals as `float32`, in which `1.2E+45` is infinite and `2455197.12345` is 2455197.
- `TableHDU.append_rows()` raises for values that the column cannot hold. 1.4.1 stored
  40000 in a 16-bit column as -25536 and 1.9 in an integer column as 1.
- HDUs of an open list are found again after this process has inserted or deleted
  HDUs or has written the file again. One that is gone, or whose place an HDU with
  another name or shape has taken, raises `RuntimeError`. 1.4.1 gave the data of
  another HDU.
- A file that was open when the process forked gives each process its own bytes
  now: cutouts from `hdul[n].data`, and from `open_subset_reader` of a
  compressed image, had pixels of other places after a fork.
- A streaming writer (`table.writer`, `image.writer`) belongs to the process
  that made it. In a forked child, `write()` and `close()` raise
  `RuntimeError`, and `abort()` leaves the unfinished file to the parent.
- An iterable dataset takes the rank and the number of processes from the process
  group of `torch.distributed` first, and then from the environment. Slurm counts
  for processes of `srun` only, and `mpirun` counts, too. 1.4.1 asked the
  environment first: a script under `sbatch --ntasks=4` without `srun` read a
  quarter of the data. DataLoader workers of the start methods `spawn` and
  `forkserver` read the part of their rank, and no longer all of the data.
- An image dataset raises `HDUTypeError` for an HDU without pixels, such as the
  first one of a `.fits.fz` file, and the message says which HDU has the image.
  1.4.1 returned empty tensors. Cutouts raise it, too; it is a `RuntimeError`, as
  before.

---

## Upgrading from 1.4.0 to 1.4.1 {#upgrading-from-140}

1.4.1 is a bug-fix release and most code needs no change. Some reads of valid
files return different values or dtypes, because 1.4.0 read them wrongly.
Check the items below if you read ASCII tables, unsigned images that have a
`BLANK` card, images with a negative `BSCALE`, random groups, uncommon
binary-table formats, time columns or header values.

1.4.1 adds `read_header(..., decompress=True)`, `torchfits.set_num_threads()`
and `get_num_threads()`, and `transforms.ivar_from()` and `sigma_from()`.
`read_hdus()` now defaults to `mmap="auto"`, as `read()` does, instead of
`True`; its results are the same.

**Tables**

- ASCII table fields are typed by their width, as CFITSIO types them. `Iw` is
  `int16` up to 4 digits, `int32` up to 9 and `int64` beyond. `Fw.d` and
  `Ew.d` fields too wide for `float32` are `float64` (in 2.0, all `Ew.d`
  fields are). `table.schema`, empty
  reads and full reads now agree. `I10` and wider fields, read as `int32` in
  1.4.0 (which refused values past it), read exactly as `int64`.
- `TSCAL` and `TZERO` on an ASCII field are a plain linear map, never an
  unsigned convention: the field reads as `float64`. 1.4.0 read an `I1` to
  `I4` field with `TZERO = 32768` as `uint16` and an `I5` or wider field with
  `TZERO = 2**31` as `uint32`, and `table.read` wrapped `I5`-and-wider values
  past 65535 into `uint16`.
- An ASCII field is null when its text is its column's `TNULLn` (an integer
  `TNULLn` of an `Iw` field matches the fields holding that integer). 1.4.0
  read null fields as whatever the cell's memory held, and CFITSIO's own test
  took a field for null when it began with the `TNULLn`: `TNULLn = '-9'` made
  `-99` null, and a valid `-99.00` read as null under `TNULLn = '-99'`.
- Writing an integer larger than 2^53 in magnitude to an ASCII table raises
  `ValueError`. CFITSIO writes ASCII numbers through `float64`, so 1.4.0
  stored a rounded value (2^63 - 1 read back as -2^63).
- An ASCII table's `Fw.d`, `Ew.d` and `Dw.d` fields read as the float
  nearest the number they spell. 1.4.0 read them through CFITSIO's
  converters, which sum the digits in a double and multiply by a power of
  ten, rounding up to three times: `-2.03D+02` read as -202.99999999999997
  and `0.0D+400` as NaN. Values can change in the last bit; they now match
  astropy's.
- A float column written to an ASCII table reads back exactly: `float64`
  goes to `E24.16` and `float32` to `E16.8`, 17 and 9 significant digits.
  1.4.0 wrote `E25.15` and `E15.7`, 16 and 8 digits, so -130.90103234796914
  read back as -130.9010323479691 and 12.33 as 12.330000000000002. Both
  fields read as `float64`, as `E15.7` did (CFITSIO and astropy read an
  `Ew.d` field with more than 6 decimals as double precision).
- A null written to an ASCII table is its column's `TNULLn` text, on every
  writer (see [Nulls in an ASCII table](api-tables.md#nulls-in-an-ascii-table)):
  `schema=` and `insert_column` take a text `TNULLn` such as `'NULL'`, an
  integer column with nulls and no `TNULLn` gets one from `table.write`,
  `table.writer` and `insert_column` (the row mutations and
  `replace_column` raise `ValueError`), as does a floating-point column,
  whose `TNULLn` is `'NULL'` (`'*'` in a field narrower than four
  characters). An infinite value raises `ValueError`. 1.4.0 refused a text
  `TNULLn`, wrote a NaN from `append_rows` or `update_rows` as the text
  `nan`, after which the table no longer read, and refused NaN in
  `table.write`; so an ASCII table whose scaled integer field held nulls,
  read as floats, could not be written back to an ASCII table under its
  header.
- The `TNULL` a writer picks for an integer column with nulls is the
  dtype's most negative value (the largest for an unsigned dtype), else the
  other extreme, else the smallest value the column does not hold; in an
  ASCII table, one the column's `Iw` field holds, and whose text begins no
  full-width field (CFITSIO reads `TNULLn` as a prefix of the field). 1.4.0's
  `table.writer` raised `ValueError` ("uses every int64 value") for a 32- or
  64-bit column holding both ends of its type's range.
- Null cells are nulls on every table writer (`table.write`,
  `torchfits.write`, an `HDUList`'s tables, `table.writer`, the row
  mutations, `insert_column`, `replace_column`): a masked element (NumPy
  masked array, astropy `MaskedColumn`), `None` or `pandas.NA` among
  numbers, `None`, `pandas.NA` or NaN among strings, a pandas / polars null
  and an Arrow null (see [Null cells](api-tables.md#tablewrite)). 1.4.0
  wrote a masked element as its underlying value (a masked boolean too: it
  is now the logical null, which every reader reads as `False`), wrote
  `pandas.NA` among strings as the text `<NA>`, refused a pandas `string`
  column with nulls, and its row mutations refused `None` and Arrow nulls.
  An integer column stores them as its `TNULL`; the mutations raise
  `ValueError` for a column without one, and `table.write` keeps an `int64`
  column with values past 2^53 as integers under a `TNULL` it picks (1.4.0
  rounded them through float64). `table.write` writes a polars integer
  column with nulls as float64, as a pandas or Arrow one (1.4.0: float32
  for 8- and 16-bit ones), and `table.writer` writes a pandas or polars one
  as integers under a `TNULL` it picks, as an Arrow one (1.4.0: float).
- A complex column's null (a masked element, `None` or `pandas.NA` among
  numbers, a NaN of a pandas complex column or of real values written to a
  complex format) is NaN in both parts on every writer, column write and
  row mutation. 1.4.0 wrote a masked complex element as its underlying
  value, refused a list of complex numbers with `None` among them, and
  raised `TypeError` for `pandas.NA` among complex numbers in a row
  mutation. Real values given a complex `format` are complex values with a
  zero imaginary part (1.4.0 read their bytes as (real, imaginary) pairs),
  and complex values given another fixed-width format raise `TypeError`
  (1.4.0 wrote two rows per row; see
  [Complex columns](api-tables.md#tableread)).
- A string column read with `read_torch` (a `(rows, w)` `uint8` byte
  matrix) is written as text under a character format: its `schema=` or
  `format=` one, or the column's `TFORMn` in `header=`, on every writer,
  column write and row mutation. 1.4.0 wrote it as a `wB` byte column
  (`table.write`, `torchfits.write`, `table.writer`, an `HDUList`), and
  failed on it in an ASCII table, a column write ("string dtype is not
  supported") and a row mutation; so a table read with `read_torch` and
  written back under its header lost its strings.
- A column of nulls only (`None` or `pandas.NA` in a list, tuple, object
  array or pandas `object` or `string` column; an Arrow `null` or polars
  `Null` column) is the nulls of its column's format on every writer: the
  `schema=` / `format=` format, a stream's laid-out type, the existing
  column's type in a replacement or row mutation, and else blank `1A`
  strings (`A1` in an ASCII table; see
  [Null cells](api-tables.md#tablewrite)). 1.4.0 wrote `[None, None]` under
  an integer, floating-point or vector `format` as zeros (in an ASCII
  table, an object array or Arrow column of nulls as well), raised
  `RuntimeError` for an object array or Arrow column of nulls under a
  binary-table format ("not an ASCII (A) column", or `std::bad_cast`),
  wrote a list of nulls with no format as `1PE` variable-length cells (an
  ASCII table failed with "Failed to create table") and a polars `Null`
  column as `float32` NaN, refused a pandas `string` column of nulls and
  most later `table.writer` batches of nulls, and its row mutations
  refused `None`.
- Values of a kind their column's format does not take raise `TypeError`
  (also a `ValueError` and a `RuntimeError`) before anything is written, on
  every table writer, column write and row mutation and in a later
  `table.writer` batch (see
  [Values under a format](api-tables.md#tablewrite)): booleans for a
  numeric or character column, numbers for a logical or character one, text
  for a numeric one, complex values for a real one, cells of different
  lengths for a fixed-width one. 1.4.0 wrote cells of different lengths
  under a fixed-width format as extra rows, cells of another repeat as rows
  or complex pairs, text in an ASCII number field as a file neither
  torchfits nor astropy reads, real cells under `PC` / `PM` as complex
  pairs, booleans into a complex or variable-length numeric column (and a
  later `table.writer` batch of booleans, masked or not, into a numeric
  one) as 1 and 0, and, in the row mutations, numbers, booleans and cells
  into a character column as their text and anything into a
  variable-length logical column as `True`; it raised an opaque error
  (`RuntimeError`, `std::bad_cast`) for the others. A flat array for a
  variable-length column is a cell of one value per row, the rows of a 2-D
  tensor are its cells, and a later `table.writer` batch's cells of a
  fixed-width column's repeat are its rows; 1.4.0 failed on each.
- The row mutations take what `table.write` takes: `rows=` may be a pandas
  or polars DataFrame or an astropy `Table`, and a column a pandas or polars
  Series or an Arrow array. 1.4.0 refused a DataFrame, and took a Series or
  Arrow array given for a string column as a single row.
- Every table writer takes the tables `table.write` takes. 1.4.0 refused a
  dict holding pandas or polars Series or Arrow arrays on `table.write`,
  `torchfits.write`, `insert_hdu`, `replace_hdu` and `TableHDU`, and a
  DataFrame or an Arrow table on `insert_hdu`, `replace_hdu` and `TableHDU`.
  In such a dict, `table.writer` writes a Series or an Arrow array as an
  Arrow batch's column: 1.4.0 wrote an integer one with nulls as float64,
  rounding its values past 2^53, an Arrow boolean one of nulls as strings
  and an Arrow fixed-size list as variable-length cells. An `HDUList`
  writes a polars or Arrow boolean column with nulls as a logical column
  (1.4.0: variable-length cells). `insert_hdu` and `replace_hdu` take a
  NumPy image, as `write()` does; 1.4.0 refused it.
- A null element inside a variable-length cell (`None` in a list cell, a
  masked element) is written as an Arrow list column's: NaN in a float
  cell, the complex null in a complex one, a `float64` cell for an integer
  one; an integer or logical variable-length format refuses it. 1.4.0
  refused list cells holding `None`, raised "iteration over a 0-d array"
  for masked cells, and wrote a masked element's hidden value in
  `insert_column`, `append_rows` and under a variable-length format.
- An offset convention (`TZERO = 32768` on `I` as `uint16`, and the
  others) needs `TSCAL` exactly 1 on every reader, as CFITSIO and the native
  reader decide: `table.read` took a `TSCAL` within 1e-5 of 1 for one, and
  cast the column's scaled values into the unsigned type (`TSCAL =
  1.000001` read -0.0328 as 0). 1.4.0 does the same.
- An Arrow, polars or pandas list column of no rows (a table read with no
  rows, or sliced to none) is written as the variable-length column of its
  element type, by every writer, `insert_column` and `replace_column`.
  1.4.0 raised `ValueError` ("cannot infer a FITS format from an empty
  sequence") on the writers and `TypeError` on the column writes.
- A list of integers keeps them exact on every table writer and in
  `insert_column`: an `int64` column when `int64` holds them, else a
  `uint64` one (under `TZERO = 2**63`), else `ValueError` naming the column.
  A float among them makes the column float64, also where NumPy makes an
  object array (`[1.5, 2**64]`), and the Python-list cells of a
  variable-length column are typed together. 1.4.0 wrote `[1, 2**64 - 1]`
  and `[-1, 2**63 + 1]` as float64, rounding them (`insert_column` too, and in
  variable-length cells); refused `[2**64 - 1]` on `table.write`,
  `torchfits.write`, `insert_hdu` and an `HDUList`, and `[1.5, 2**64]` on
  every writer; and refused variable-length cells mixing integers and
  floats in `table.write` ("VLA column rows must share a single dtype").
- A NaN written to an integer column is a null: its `TNULL`.
  `table.write` with an integer `format` in `schema=`, the row mutations
  and `replace_column` stored it in 1.4.0 as an arbitrary integer
  (`-2147483648` for `J`) whatever the `TNULL`, the row mutations with a
  warning that it "will become undefined". An infinity for an integer
  column raises `ValueError` (1.4.0 warned, wrote it as the `TNULL` in a
  scaled `replace_column`, or failed with an opaque `RuntimeError`).
- `insert_column` and `replace_column` check the values they write into an
  integer column as the row mutations do: a value the column cannot hold
  raises `ValueError` naming the column, before anything is written, and a
  fraction a plain integer column drops warns. 1.4.0 passed them to CFITSIO,
  which failed with `RuntimeError` ("datatype conversion overflow"), stored
  `[-1, 2**63]` in a `K` column as `[-1, -2**63]`, and dropped fractions
  without a warning.
- `table.write` and `table.writer` check the values they write into an
  integer `format` of `schema=` the same way (`B`, `I`, `J`, `K`, an ASCII
  `Iw` field, variable-length cells): a value the format cannot hold raises
  `ValueError` naming the column, before anything is written, and a
  fraction it drops warns. `int8` and unsigned data whose offset convention
  the format cannot hold says so (`uint32` under `format="I"`; `bzero=0`
  stores the values as they are). 1.4.0 failed with `RuntimeError`
  ("datatype conversion overflow") and dropped fractions silently.
  `table.writer` picks the null of a signed integer column with nulls among
  the values of a narrower `format` (`-32768` for `I`), as `table.write`
  does; it picked one of the column's dtype (`-2**63` for `int64`), which
  failed the same way.
- A fraction written to an ASCII `Iw` field is rounded, not truncated:
  CFITSIO prints the value with no decimals (`1.5` as `2`). The warning of
  every writer now says so; the row mutations said "truncated toward zero"
  (as in 1.4.0), and `insert_column` / `replace_column` said nothing.
- A variable-length cell is 1-D on every writer, and cells of different
  dtypes take one: NumPy's promotion of them (`[1, 2]` and `[3.5]` make a
  `1PD` column), integers kept exact (`int64`, else `uint64`, else
  `ValueError`). A number is a cell of one value. Under a TFORM a value the
  cells cannot hold raises `ValueError`, and a dropped fraction warns.
  1.4.0 refused cells of different dtypes on `table.write`, `table.writer`
  and `torchfits.write`, while `insert_column` took the first cell's dtype:
  `[3.5]` after `[1, 2]` was stored as `[3]`, `[2**40]` after `int32` cells
  as `[0]`, `[2**64 - 1]` after `int64` cells as `[-1]`, `[3]` after a
  boolean cell as `True`, and list cells `[1, 2**64 - 1]` and `[-1]` as
  rounded `float64`. It flattened an N-D cell in `insert_column`
  (refused elsewhere) and took a number as a cell only there and in an
  `HDUList`.
- A `schema=` entry of `table.write` and `table.writer` takes each setting
  by its short or its card name (`format`/`tform`, `unit`/`tunit`,
  `null`/`tnull`, `bscale`/`tscal`, `bzero`/`tzero`, `dim`/`tdim`), and a
  setting given as `None` is no setting. Any other key raises `ValueError`
  naming the column and the key, as does one setting given under both its
  names with different values, and an entry that is not a `dict` raises
  `TypeError`. An entry for a column the table does not have warns
  (`UserWarning`) and is not applied. 1.4.0 checked `tscal` and `tzero`
  and then wrote no `TSCALn`/`TZEROn` for them, failed with
  `std::bad_cast` on a `None` setting and on text cells under a `tform` of
  `PA` (which `format` took), and ignored any other key, such as a typo
  (`nul`), and an entry for a missing column, without a word.
- `int8` and unsigned data in a column scaled by `bscale` / `tscal=` (or
  by a `bzero` / `tzero=` that is no integer) is the column's stored
  integers, as any other dtype's (`table.write`, `table.writer`,
  `insert_column`, `replace_column`). 1.4.0 shifted it by its
  offset convention first, which the `TSCAL` then multiplied: `uint16`
  `[100, 1]` under `bscale = 2` read back as `[-32568, -32766]` (in an `E`
  column too), and variable-length cells were refused.
- `TFORM U` and `TFORM V` columns are 2- and 4-byte unsigned integers and
  read as `uint16` and `uint32` on every path; `where=` filters compare them
  unsigned. 1.4.0 read a `U` value of 40000 as -25536. `PU`, `PV` and `PW`
  cells read as `uint16`, `uint32` and `uint64`; 1.4.0 read `PV` cells as
  `float32` and refused `PU` cells. `TFORM S` columns read as the signed
  bytes they store, and `where=` filters compare them as `int8`.
  Variable-length `1PK` columns with `TZERO = 2**63` read as `uint64`, like
  fixed `K` columns.
- Variable-length columns with an offset convention read in their integer
  dtype: `1PB` with `TZERO = -128` as `int8`, `1PI` with `TZERO = 32768` as
  `uint16`, `1PJ` with `TZERO = 2**31` as `uint32`. 1.4.0 read them as
  `float64`.
- `int8` variable-length cells (lists, Arrow `list<int8>`, object arrays,
  pandas or polars columns) are written with `TZERO = -128` and read back
  signed. 1.4.0 stored them as `uint8`, so -1 read back as 255. `uint16`,
  `uint32` and `uint64` cells are written with their offset conventions,
  which 1.4.0 refused.
- A table HDU read from a file and written again (`HDUList`, `insert_hdu`,
  `replace_hdu`; since 2.0 [with all of its bytes](api-core-io.md#copied-hdus),
  unless only a part of it is written) keeps its string columns as
  strings; 1.4.0 wrote them as byte vectors. It keeps the `TNULL` of a
  variable-length column with 64-bit `Q` descriptors, which it writes with
  `P` descriptors when its heap allows; 1.4.0 dropped it with the `Q`
  `TFORM`, so the column's nulls read back as numbers.
- Row edits store a scaled integer variable-length cell as
  `(value - TZERO) / TSCAL` rounded half away from zero, as `table.write`
  does; 1.4.0 truncated before scaling and refused some valid values.
- Bit (`X`) columns ignore `TNULL`, which applies to integer columns. 1.4.0
  read zero bits as nulls from `table.read`, and every bit as `True` when
  `TSCAL` was also present. Floating-point, complex, logical and string
  columns of a binary table ignore it too: 1.4.0's `table.read` read a
  float column's values equal to its `TNULLn` card as nulls (`read_torch`
  and astropy did not). The writers refuse a `tnull` for such a column, and
  a rewrite (`insert_column`, `replace_column`, ...) drops the card.
- Every binary-table writer writes a `TNULLn` as an integer card: a
  header's `'-5'` or `-5.0` as -5, and the null string of a header read
  from an ASCII table (`'NULL'`) on a signed integer column as the value
  `read_torch` reads the null fields as (`-2147483648` for an `I6` field);
  any other card goes. An ASCII table read with `read_torch` and written to
  a binary table under its header, or through an `HDUList`, so keeps its
  nulls. 1.4.0 wrote a text card as text, which CFITSIO and astropy take for
  no null (torchfits reads `'-5'` as -5), and the ASCII table's nulls read
  back as numbers.
- String cells with blanks before trailing NULs (`'ab '` and a NUL) read
  trimmed, as `'ab'`, on the ASCII and UTF-8 paths too, so `where=`
  equality matches them.
- A column with no, an empty or a repeated `TTYPE` gets a name no other
  column has (`COL2`, then `COL2_1`). 1.4.0 could give two columns one name
  and return only one of them.
- `time_columns=` adds `TIMEOFFS` (1.4.0 ignored it), uses a split
  `MJDREFI`/`MJDREFF` or `JDREFI`/`JDREFF` pair only when it is complete or
  the single `MJDREF`/`JDREF` is absent (1.4.0 took `MJDREFI` alone), and
  reads the time keywords from the table HDU a name selects (1.4.0 used the
  first HDU of that name).
- `to_arrow(..., vla_policy="drop")` keeps a column of strings; 1.4.0
  dropped it with the variable-length columns.
- A `None` element of a string array is written as a blank cell; 1.4.0
  stored the text `'None'`.

**Images**

- An integer image with an unsigned offset (`BZERO` of 32768, 2^31 or 2^63,
  or -128 for `int8`) and an integer `BLANK` reads as float, with NaN at
  the blank pixels, on every read path. 1.4.0 returned the blank pixel as a
  valid unsigned value. `BLANK` is compared with the stored integer, and a
  logical `BLANK = T` is not a blank.
- A `BSCALE` or `BZERO` value that is no number (`F`, a quoted `'2.0'`) is
  read as CFITSIO reads it, on every read path: it counts as 1 (`BSCALE`)
  or 0 (`BZERO`), and the other card still applies, so `BSCALE = F` with
  `BZERO = 5` adds 5. The image metadata warns, naming the value it used.
  1.4.0 applied `BZERO` on some paths and not on others. Tile-compressed
  images keep CFITSIO's reading of their cards (`F` is 0, `'2.0'` is 2).
- When `BSCALE` or `BZERO` repeats, `read()` scales by the card CFITSIO
  and astropy apply: the last, or the first in a tile-compressed image.
  1.4.0 read the image with the first. `DataView` dtypes, the image
  metadata, `FITSHeaderScale`, `FITSHeaderNormalize`, the random-groups
  decoder and every rewrite of the image use the same card. A repeated
  `BLANK` nulls by its last card, as CFITSIO and astropy do, and only an
  integer is a code: with `BLANK = 'x'` then `BLANK = 2` the 2s read as
  NaN, and with `BLANK = 2` then `BLANK = 'x'` the image reads as integers.
  1.4.0 took the first card to decide whether the image had a code at all.
  A `BLANK` card with no value marks no pixel (CFITSIO reads it as 0, which
  turned the stored 0s of a scaled image into NaN). `read_header` and
  `read_keys` still show the first card.
- Random groups take a `BSCALE` or `BZERO` that is no number (a quoted
  `'2.0'`) as an image read does: it counts as 1 or 0, with a warning.
- Remote cutouts and `write_subset` of an image with random-groups
  parameters (`PCOUNT`) before its pixels address the pixels after them;
  1.4.0 shifted the box by the parameters.
- `write_subset` inverts the scale the read applies: a quoted `BSCALE`, a
  `BSCALE = F` and a repeated `BSCALE` are taken as the read takes them, so
  the values written read back. A `BSCALE` of 0 raises `ValueError`. NaN is
  stored only as a `BLANK` inside the stored range; with a `BLANK` outside
  it, NaN raises `ValueError`, as with no `BLANK`, where 1.4.0 stored a
  wrapped number.
- An `int16` or `int32` image with a negative or zero `BSCALE` reads as
  scaled floats, like any other scaled image. 1.4.0's `read()` and
  `read_subset()` returned the stored integers.
- A `.fits.gz` image is decompressed as a whole on every read path. 1.4.0
  could take the pixels of some images, and `raw_scale=True` reads, from the
  gzip bytes, which gave wrong values.
- Random groups data follow the image dtype rules: the unsigned and
  signed-byte `BZERO` conventions read as integers (`BITPIX = 64` with
  `BZERO = 2**63` as `uint64`) where 1.4.0 returned `float32` or `float64`,
  and a logical `BLANK = T` no longer turns pixels into NaN.
- The dtype that an HDU's `repr()`, `dtype_str`, `hdul.info()` and
  `torchfits info` show is the one `to_tensor()` returns (`float32` for a
  scaled image, `uint16`, `int8`), not the storage type.

**Headers**

- `read_header`, `open()` and `read(..., return_header=True)` now map every
  card the same way. When a keyword repeats, `read(..., return_header=True)`
  keeps its first value, as `read_header` already did, and maps blank-keyword
  cards and `CONTINUE` cards without a string before them as `read_header`
  does.
- An unquoted `+inf` or `nan` value stays text. Only the characters a FITS
  number is written with are parsed as a number.
- HIERARCH values have the same type on every read path. A HIERARCH value in
  double quotes reads without them from `read_header` and `open()` too, as
  `read()` already returned it.
- `COMMENT` and `HISTORY` cards with `=` in column 9 are commentary, as in
  CFITSIO. A `CONTINUE= 'x'` card, with `=` in column 9, is a value card
  named `CONTINUE`, not a continuation of the string before it.
- `read_keys` returns what `read_header` returns for each key: a repeated
  keyword's first value, a complex value as `complex`, `5 junk` as text, an
  unquoted `EXTNAME = 12` as the text `'12'`, and the latest `COMMENT` or
  `HISTORY` line. 1.4.0 used CFITSIO's lookup, which differed on all of these.
- `read(..., fast_header=False)` returns the same typed header as the
  default; 1.4.0 returned every value as text.
- Every writer writes a repeated keyword once, with its first value, the one
  `read_header` shows; 1.4.0 wrote the last. Every `HISTORY` and `COMMENT`
  card is still written.
- In 1.4.1 (version 2.0 has no such entries), a `KEY_COMMENT` entry of `read(..., return_header=True)` holds the comment
  of the card the mapping shows, with a long string's `CONTINUE` comments
  joined. Every writer takes such an entry back as the comment of its
  `KEY` card; a comment the card has of its own comes first, and the entry
  then goes, so `header[key] = (value, comment)` replaces the comment.
  1.4.0 wrote each entry as a `HIERARCH KEY_COMMENT` card and dropped the
  comments. An entry is spelled as that reader spells one (no padding, no
  `HIERARCH` token) and holds text with no comment of its own; any other
  card so named, such as a real `OBS_COMMENT` keyword with a comment, is
  written as a card, as in 1.4.0.
- A card indented by a blank (its name in column 2) is commentary, as in
  CFITSIO; 1.4.0 read `' BSCALE = 99.0'` as a keyword that could take the
  place of the real `BSCALE` in the mapping.
- A complex value with `D` exponents, `(1.0D0, -2.5D-1)`, reads as
  `complex`; 1.4.0 returned the text.
- A header byte above `0x7F` reads as a blank. 1.4.0 removed it, which
  shifted every later card and garbled their keywords.
- A long string whose `&` is followed by blanks inside the quotes drops the
  `&` when its `CONTINUE` cards are joined, on every path.
- A header given to `TensorHDU` or `TableHDU` as a dict is read into a
  `Header` when the HDU is built. 1.4.0 kept the dict, so a key added to it
  afterwards was written; set such a key on `hdu.header`.
- The writers take a header card under the keyword they write it as:
  `bzero`, `BZERO   ` and `HIERARCH BZERO` all write `BZERO`, and each is
  dropped, replaced or applied as `BZERO` is. 1.4.0 kept such a card past
  the cards it owns, so it could shift an unsigned image, rescale a column
  or random groups, or leave a compressed image unreadable.
- `update_header` checks a `HIERARCH` keyword short enough for a plain card
  as that card, which is how it is written: `"HIERARCH NAXIS1"` raises as
  `NAXIS1` does, and `"HIERARCH HISTORY"` as `HISTORY` does.
- `update_header` refuses a keyword that is not printable ASCII and names
  the byte, as the writers do. 1.4.0 stripped a tab or a no-break space
  from it, so `"OBJECT\t"` set, deleted or renamed `OBJECT`.

**Reads and writes**

- `read([a, b], hdu=None)` autodetects the HDU of each file. 1.4.0 read
  every file at the HDU it found in the first.
- `write(path, x, compress="NONE")` writes `x` as the primary HDU, as
  `compress=False` does; 1.4.0 wrote an empty primary and put `x` in HDU 1.
- `uint16`, `uint32` and `int8` data written with a caller's `BZERO` or
  `TZERO` of 0 read back unchanged: a table column stores the values with
  that offset in a wider signed column, and an image keeps its convention's
  offset. 1.4.0 read both back shifted by the convention's offset.
- An edit that rewrites a `.fits.bz2` file (`delete_hdu`, `insert_column`,
  ...) keeps it bzip2-compressed; 1.4.0 wrote plain FITS under the `.bz2`
  name.
- `torchfits.open` lists the HDUs of the file it opens. 1.4.0 took their
  count from what it had seen up to a second before: a file another program
  replaced within that time raised, or had its last HDUs left out.

**Datasets**

- `fits_collate_fn(pad=True)` pads in the samples' promoted dtype, so a
  batch that mixes `int32` and `int64` samples is `int64`.
- A `FitsMultiBandDataset` flux that combines a float band with an integer
  band wider than 2 bytes is `float64`, so large integer values stay exact.
- A `uint16` band (`BZERO = 32768`) stacks beside `int16` and `uint8` bands
  in `FitsMultiBandDataset` and `FitsImageDataset.from_bands`, as `int32` by
  NumPy's promotion rule (`uint64` with `int64` gives `float64`). 1.4.0
  raised `RuntimeError`.
- `FitsSpectrumDataset` and `FitsSpectrumIterableDataset` with a named
  `hdu=` read `label_key` from that HDU; 1.4.0 read it from the primary.
- `FitsImageDataset.from_bands` reads a band by `EXTNAME` only when that
  name is unique, else by index, so repeated `SCI` extensions return their
  own pixels; 1.4.0 read the first `SCI` for each.

**Transforms**

- `FITSHeaderScale` and `FITSHeaderNormalize` read `BSCALE` and `BZERO` as
  the image read does. A card the read takes as no number (`BSCALE = F`)
  raises `ValueError` naming the value the read applies. 1.4.0 took `F` as
  0, so `FITSHeaderNormalize` mapped every pixel to 0.
- `FITSHeaderNormalize` of a tile-compressed image uses its `ZBITPIX`;
  1.4.0 used the table's `BITPIX` of 8 and mapped an `int16` image by the
  `uint8` range.
- `LogStretch`, `ArcsinhStretch` and the inverse-variance weights compute
  in float64 (float32 on MPS) and return the input dtype, so large
  `float32` or `float16` values no longer overflow to `inf` or 0.
- `InterquantileScale(weighted=True, zero_preserving=False)` is centred on
  the weighted median; 1.4.0 used the unweighted median.
- `mask_from_dq` tests signed DQ codes in their stored width (`bad_bits=16`
  on `int16` matches nothing), `apply_mask` keeps a complex dtype,
  `TNullToNan.from_header` compares stored codes, and a transform of a dict
  payload sets `ivar` to 0 where it blanks the flux.
- `TNullToNan.from_header` takes an ASCII table's nulls as `read_torch`
  stores them: its `TNULLn` is the text of the null fields, and 1.4.0
  raised `ValueError` on one such as `'NULL'`.

**CLI**

- `transform` computes integer images wider than 16 bits in float64, not
  float32, so `int32` pixels stay exact, and `arith` keeps `int64` pixels
  past 2^53 exact; 1.4.0 rounded them.
- A `cutout` of a scaled float image drops `BSCALE`/`BZERO`, and `convert`
  (like `table.insert_column`) no longer scales a scaled variable-length
  column twice; 1.4.0's output read back scaled twice.
- `header` text output quotes every string value and prints `HIERARCH`
  keywords as such, and `diff` reports cards whose values differ only in
  type.

**Paths and staging**

- A name with leading spaces reads, writes and edits the file CFITSIO
  opens, which skips the spaces. 1.4.0 read `x.fits` for `" x.fits"` while
  `open()` found no file, and writers created a file whose name began with
  spaces.
- Editors (`update_header`, `write_subset`, appending writers) open
  `"!x.fits"` as a file of that name, as CFITSIO opens a name to edit it. A
  write that creates its file still refuses a leading `!`.
- `stage()` copies a file again when another file with the same size and
  modification time took the source's place (`cp -p`, `rsync -t`, `tar x`),
  and after a `chmod` of the source: it compares the source's inode change
  time too.
- Edits open a plain local name as reads open it. 1.4.0 edited `x.fits`
  for `"x.fits "`, `"file:x.fits"` and `"x.fits+1"`, and HDU 1 of it for
  the last.
- A URL after leading spaces (`" s3://b/k.fits"`) is read as that URL; 1.4.0
  passed it to CFITSIO as a local name. Only a scheme at the start makes a
  URL: `d/http://x.fits` is a local file, which 1.4.0 handed to CFITSIO's
  URL parser. A `/` inside a filter section is part of the filter, not a
  directory separator: `"t.fits[1][X/2 > 3]"` names `t.fits`, where 1.4.0
  raised `FITSFileNotFoundError` (CFITSIO row filters in a name are
  otherwise unsupported; use `where=`).

**Files cut short**

- A file that ends inside the fill after its last data unit holds every
  byte its headers declare, and it reads on every path. Such a file is
  usually a copy cut inside its padding, or the output of a writer that
  leaves the fill out. 1.4.0 read the larger images of such a file, but
  failed on small float images, scaled images and cutouts with
  `RuntimeError` (`status=108`).
- The table readers raise `TruncatedFITSError`, with its `hdu` set, for a
  table whose data unit is cut short, as `read` and `read_torch` already
  did. This covers `table.read`, `read_arrow`, `read_polars`,
  `read_astropy`, `scan`, `scan_torch`, `reader`, and `where=` and `rows=`
  reads. 1.4.0 raised a bare `RuntimeError`. `TruncatedFITSError` is a
  `RuntimeError`, and its message still contains "Invalid table geometry".
- A cutout (`read_subset`) of a tile-compressed image whose tiles run past
  the end of the file raises `TruncatedFITSError`, as a cutout of an
  uncompressed image does. 1.4.0 returned the cutout when the tiles it
  needed were whole.
- A read through an open handle (`torchfits.open`) that follows a failed
  read of the same bytes reads the file again. This happens when a file is
  rewritten in place while the handle has it open, or when a network file
  system fails a read once. 1.4.0 could return the bytes the failed read
  left, without an error, or fail the next read of the bytes that follow.
- An edit made in place (`write_subset`, `update_header`, row edits) that
  fails on such a read, or partway through a long write (a full disk),
  changes only the bytes it wrote before the failure; it still raises. 1.4.0
  could also overwrite the rest of the 2880-byte record the edit failed in,
  with the bytes the failed read left or bytes read from the wrong place,
  when it closed the file. Since 2.0, the file
  [stays as it was](migrate-2.0.md#changes-of-files).
- An edit made in place (`update_header`, `write_checksums`, row and
  column edits) of an HDU whose data unit is cut short raises
  `TruncatedFITSError` and leaves the file unchanged; an edit of an HDU
  before it is made, and the file ends as early as before. 1.4.0 made the edit, or raised, and in either case
  could write zeros for the missing bytes, out of place, when it closed the
  file: a cut table then read without an error, with zeros for the rows it
  had lost.

**Errors**

- A `vos:` or `vault:` transfer, or the node lookup before it, that makes no
  progress for `TORCHFITS_HTTP_TIMEOUT` seconds (default 120) is abandoned
  and retried. Dropped connections, timeouts and `5xx` answers are retried
  like those of other sources, and what still fails raises
  `TransientFetchError` naming the URI and the host. A missing node raises
  `FileNotFoundError` and a refused credential `SourceAuthError` (a
  `PermissionError`). 1.4.0 raised the `vos` client's or cadcutils' own
  exception, or waited on cadcutils' own retries, which take many minutes
  on a dead service.
- `write_subset` on a zip-, pack- or LZH-compressed file raises
  `ValueError` naming the compression, as `update_header` does; 1.4.0
  raised `RuntimeError("Failed to open FITS file")`. Reading such a file
  raises `FITSFormatError`, still a `RuntimeError` and an `OSError`.
- A destination that starts with `!` raises `ValueError` for the Parquet,
  CSV, IPC, VOTable and PNG exports and in `torchfits convert` (exit 3), as
  it already did for FITS writers. 1.4.0 wrote a file whose name began with
  `!`. Pass `overwrite=True` to replace a file.
- `table.writer(compress=...)` checks its target when it is created, as
  every writer does, and refuses a `.bz2` name, which CFITSIO cannot write.
- A variable-length column in an ASCII table raises `ValueError` before
  anything is written.
- Row edits (`append_rows`, `insert_rows`, `update_rows`, `delete_rows`,
  `rename_columns`, `drop_columns`) on a `.gz`, `.bz2`, zip, pack or LZH
  file raise `ValueError` naming the compression, as `update_header` does.
- A table stream batch whose variable-length cells do not fit the column's
  dtype raises `TypeError` naming the column. 1.4.0 checked only the first
  non-empty cell, and stored 2.5 as 2 in an `int16` column.

---

## Upgrading from 1.3 to 1.4 {#upgrading-from-13}

Most code needs no change. Check the items below if you read non-ASCII or
tile-compressed tables, wrote quantized float images with NaN pixels, catch
errors by type, read remote files, or script the CLI.

**Strings decode strictly.** A byte the column's encoding cannot decode
raises `UnicodeDecodeError` naming the column, on every table read path and
in `where=` string comparisons (1.3 dropped it silently). Pass the encoding
the file really uses (`encoding="latin-1"`), or `decode_errors="replace"` /
`"ignore"`; see [`table.read()`](api-tables.md#tableread). Tensor reads
(`read_torch`, `scan_torch`, the table datasets) return raw `uint8` bytes
and are unaffected.

**Quantized float images with NaN.** NaN pixels of a float image written
with a quantizing codec (`RICE_1`, `GZIP_2`, `HCOMPRESS_1`, `BZIP2_1`, or
any `quantize_level`) are now kept as NaN. Files 1.3 wrote this way hold
garbage where the NaN were: rewrite them from their source data.

**Tables**

- A tile-compressed table (`ZTABLE`, `fpack -table`) reads as the table it
  stores, not as its raw tile columns; table mutations refuse it. See
  [Tile-compressed tables](api-tables.md#tile-compressed-tables), including
  two interoperability limits with `funpack`.
- A column whose `TTYPE` repeats an earlier name is named `COL<n>` on every
  path ([Column names](api-tables.md#column-names)).
- A column with an explicit repeat of 1 (`TFORM = '1E'`) reads as a scalar
  Arrow array, not `FixedSizeList[1]`.
- `append_rows` / `insert_rows` fill an omitted float or complex column with
  NaN and an omitted integer column with its `TNULL`, so it reads as null.
- `table.write` / `table.writer` with `table_type="ascii"` raise
  `ValueError` for NaN or infinite values, vector or N-D cells and a `tdim`
  in `schema=`: use a binary table for such data.
- `read_torch` rows of a variable-length column are views of one buffer per
  column; `.clone()` a row you keep on its own. `FitsTableDataset` returns
  such rows as 1-D tensors.
- `TableHDU.num_rows` raises on a malformed `NAXIS2` instead of reporting 0.

**Images**

- A `BZERO` / `BSCALE` in `header=` no longer applies to an `int8` image,
  and `BLANK` in `header=` is dropped from a float image with a
  `UserWarning`.
- `compress="PLIO_1"` on a floating-point image raises `ValueError` (a
  `RuntimeError` subclass) before anything is written.

**Datasets and transforms**

- `float16` / `bfloat16` input returns `float16` / `bfloat16` from every
  transform. Cast the output if your model expects `float32`.
- Medians, MADs and percentiles of an image larger than 131,072 pixels come
  from a fixed, seeded subsample (see
  [Accuracy of the robust statistics](api-transforms.md#accuracy-of-the-robust-statistics));
  pass `exact=True` for full-frame values.
- `fits_collate_fn` raises `ValueError` naming the field for a ragged batch
  ([`fits_collate_fn`](api-data.md#fits_collate_fn)), and
  `read_batch(strict=True)` raises the failing file's own error.
- `FitsStagedCutoutIterableDataset` raises `ValueError` when a file's bands
  or `ivar_hdu` / `mask_hdu` companions differ in shape.
- `InterquantileNormalize` is gone, from `torchfits.transforms` and from
  `torchfits transform`; use `InterquantileScale`, the class it named.

**Remote files and the cache** (see [Remote sources and caching](api-remote.md))

- `http(s)://` reads fetch only the byte ranges a call needs
  ([Remote files](api-core-io.md#remote-files)). A failure raises
  `FileNotFoundError` (404), `PermissionError` (401/403) or `OSError` naming
  the status, not `urllib.error.HTTPError`: update `except` clauses.
  `TORCHFITS_HTTP_PARTIAL=0` downloads whole files instead.
- Transient fetch failures are retried 3 times and resume
  (`TORCHFITS_FETCH_RETRIES=0` turns this off).
- A fetched file whose `DATASUM` does not match is not cached and raises
  `torchfits.cache.IntegrityError` (`TORCHFITS_CACHE_VERIFY=0` caches it).
- Inside a Slurm, PBS, LSF or SGE job or a CANFAR session, remote files are
  also copied to node-local storage (`TORCHFITS_LOCAL_CACHE=off` keeps one
  cache), and `clear_cache(disk=True)` clears that tier too.
- Downloads are not `fsync`ed; set `TORCHFITS_FSYNC=1` for durability
  against power loss. `TORCHFITS_OFFLINE=1` makes every network fetch raise
  `torchfits.cache.OfflineError`.

**CLI** (see [CLI](cli.md))

- Outputs are written to a temp file and renamed into place. An OUTPUT that
  is a hard link to an INPUT is refused (exit `2`); one that is a directory,
  FIFO, socket or device is refused (exit `3`).
- `convert --to fits` keeps the table HDU's cards (`TFORM`, `TSCAL`/`TZERO`,
  `TNULL`, `TDIM`, `TUNIT`, `EXTNAME`, ...).
- `arith` saturates instead of wrapping on integer images; a NaN result into
  an integer image, or adding or subtracting images with different `BUNIT`,
  is a usage error (exit `2`).
- `verify` reports a truncated file as an I/O error (exit `3`).
- `copy` refuses an INPUT with a `[...]` filter (exit `2`); use `copy -e` or
  `cutout`.
- `compress --out-dir` writes `NAME.fz` and `decompress --out-dir` drops the
  `.fz`, as fpack and funpack do. `compress` keeps checksums, copies table
  HDUs byte for byte unless `--table` / `--table-only` is given, and refuses
  `--table-rows` without them (exit `2`).
- `table` previews are strict JSON: complex values are `{"re", "im"}`
  objects and undecodable bytes become U+FFFD.

---

## FITS format coverage

FITS 4.0 structures and registered conventions, each with the tests that
exercise it. This table is generated from `scripts/format_coverage.py`, and
`tests/test_format_coverage.py` fails if a listed test disappears or the
table drifts from the script, so a row cannot claim support its tests do not
show. Tests marked `performance` (`test_scale_large.py`) run with
`pixi run test-scale`.

<!-- format-coverage:begin (generated by scripts/format_coverage.py; do not edit) -->
| Feature | Status | Notes | Tests |
|---|---|---|---|
| Images, every `BITPIX` (8, 16, 32, 64, -32, -64), 1-D to N-D | Supported | Read and written as tensors in `(NAXISn, ..., NAXIS1)` order | `test_dataview_dtype_parity.py::test_dataview_dtype_matches_read`<br>`test_image_writer.py::test_every_dtype_matches_write`<br>`test_image_metadata.py::test_the_shape_is_that_of_the_tensor_not_of_the_header` |
| Scaled images (`BSCALE` / `BZERO`, `BLANK`) | Supported | Physical values by default, stored integers with `raw_scale=True`; writes go through the inverse scaling | `test_image_metadata.py::test_the_scaling_of_the_header_is_the_one_a_read_applies`<br>`test_write_subset.py::test_scaled_image_inverse_scaling_and_blank`<br>`test_write_header_conformance.py::test_blank_kept_on_integer_images` |
| Unsigned and signed-byte conventions (`uint16`/`uint32`/`uint64`, `int8`) | Supported | Images and table columns, including the `BZERO`/`TZERO` = 2^63 `uint64` convention | `test_uint64_convention.py::test_image_roundtrip`<br>`test_uint64_convention.py::test_table_roundtrip`<br>`test_table_signed_byte.py::test_int8_column_roundtrip`<br>`test_write_header_conformance.py::test_int8_header_bzero_does_not_override_signed_byte_convention` |
| Tile-compressed images (RICE, GZIP_1/2, HCOMPRESS, PLIO, BZIP2) | Supported | Read and written with fpack's controls (tile shape, quantization, dither, `-i2f`); tiles coded on all cores | `test_tile_parallel.py::test_parallel_read_matches_serial`<br>`test_tile_parallel.py::test_parallel_write_is_byte_identical`<br>`test_compress_fpack_controls.py::test_tile_shape_sets_ztile_and_round_trips`<br>`test_compress_fpack_controls.py::test_hcompress_tile_shape`<br>`test_write_plio_unsigned.py::test_uint16_plio_roundtrip` |
| Quantized float compression (`ZQUANTIZ`, `ZDITHER0`) | Supported | `SUBTRACTIVE_DITHER_1/2`, `NO_DITHER`, fixed seeds give byte-identical files; NaN pixels kept | `test_tile_parallel.py::test_parallel_write_quantization_controls`<br>`test_compress_fpack_controls.py::test_default_gzip_float_stays_lossless`<br>`test_compress_float_nan.py::test_nan_survives_quantized_compression` |
| Streaming image writer (out-of-core mosaics and cubes) | Supported | `torchfits.image.writer()`: sections in any order (uncompressed) or tile-row bands (compressed), checksums, atomic publish | `test_image_writer.py::test_row_bands_match_write_byte_for_byte`<br>`test_image_writer.py::test_boxes_in_any_order`<br>`test_image_writer.py::test_checksum_and_header_cards`<br>`test_image_writer.py::test_nothing_is_published_before_close` |
| In-place image section updates | Supported | `write_subset()` on uncompressed images: inverse scaling, checksum refresh, `atomic=True` for a published copy | `test_write_subset.py::test_box_update_matches_rewrite`<br>`test_write_subset.py::test_checksums_stay_valid_without_full_recompute`<br>`test_write_subset.py::test_atomic_copy_on_write` |
| Random groups (`GROUPS = T`, UVFITS) | Supported | `read(path, hdu=0)` returns `RandomGroups`; `open()`, `read_shape()`, `read_hdu_type()` and `torchfits info` describe it; `write()` writes a `RandomGroups` (or an opened UVFITS `HDUList`) that passes fitsverify. See [Random groups](api-core-io.md#random-groups) | `test_random_groups.py::test_read_returns_random_groups`<br>`test_random_groups.py::test_scaled_integer_groups_and_blank`<br>`test_random_groups.py::test_open_lists_a_groups_hdu`<br>`test_random_groups.py::test_write_round_trips_a_read_uvfits`<br>`test_random_groups.py::test_write_an_opened_uvfits_with_its_extensions` |
| Binary tables, every `TFORM` type (`L X B I J K A E D C M`) | Supported | Scalar, vector and N-D (`TDIMn`) cells; scaled columns (`TSCAL`/`TZERO`) and `TNULL` | `test_table_bit_read.py::test_bit_column_roundtrip`<br>`test_table_vla_heap_decode.py::test_logical_cells_and_theap_gap`<br>`test_fits_schema.py::test_complex_tform_schema_and_bignum_repeat`<br>`test_table_tdim_cells.py::test_write_nd_cells_emits_tform_and_tdim`<br>`test_identity_scaled_tnull.py::test_schema_matches_read_for_identity_scaled_tnull` |
| ASCII tables | Supported | Read on every path and written with `table_type="ascii"` (scalars; a null is its column's `TNULLn` text) | `test_cli_convert_fits.py::test_convert_fits_ascii_table`<br>`test_ascii_table_null_write.py::test_read_then_write_under_the_source_header_keeps_nulls`<br>`test_write_header_conformance.py::test_ascii_table_of_finite_scalars_still_writes`<br>`test_damaged_files.py::test_ascii_string_column_ignores_narrower_tdisp` |
| `XTENSION = 'A3DTABLE'` / `'3DTABLE'` | Supported | Read as a binary table on every path | `test_a3dtable.py::test_type_and_metadata`<br>`test_a3dtable.py::test_table_reads_match_bintable` |
| Variable-length arrays (`P` and `Q` descriptors) | Supported | Read on every path; writers switch to 64-bit `Q` when a heap passes 2 GiB (or on request with `1QJ`) | `test_table_vla_q_descriptors.py::test_q_column_reads_on_every_path`<br>`test_table_vla_q_descriptors.py::test_write_keeps_schema_q_descriptor`<br>`test_table_vla_q_descriptors.py::test_append_and_insert_rows_on_q_column`<br>`test_scale_large.py::test_vla_heap_past_2_gib_writes_q_descriptors` |
| String arrays (`TFORM = 'nA'` with `TDIM`) | Supported | `shape_cells=True` reads nested lists of strings / `uint8` cells; written from `(N, ...)` string arrays; `TDIM` survives an Arrow round trip. See [N-D cells](api-tables.md#n-d-cells-tdim) | `test_table_tdim_cells.py::test_tnull_and_string_tdim_columns`<br>`test_table_tdim_cells.py::test_fits_arrow_fits_round_trip_keeps_tdim` |
| Nulls in vector / N-D cells | Supported | Written in the fixed `TFORM` as NaN (floats) or a `TNULL` sentinel (integers); nulls are per element | `test_table_nested_nulls.py::test_integer_vector_nulls_use_tnull`<br>`test_table_nested_nulls.py::test_float_vector_nulls_are_nan`<br>`test_table_nested_nulls.py::test_nd_cells_with_nulls_keep_tform_and_tdim` |
| Tile-compressed tables (`ZTABLE`, `fpack -table`) | Supported | Read on every table path (only the row tiles and columns a read needs), written by `table.write(compress=...)` and `table.writer()`; `torchfits compress --table` / `decompress` | `test_ztable.py::test_arrow_reads_match_uncompressed`<br>`test_ztable.py::test_tile_boundaries_and_partial_decode`<br>`test_ztable.py::test_decompress_is_byte_exact`<br>`test_ztable.py::test_streaming_writer_compresses` |
| Streaming table writes (append as HDU, `quantize=`, integer nulls) | Supported | `table.writer()` and `table.write()` of batches: `append=True`, quantization fixed by the first batch, automatic `TNULL` | `test_table_write_stream.py::test_append_adds_a_table_hdu_atomically`<br>`test_table_write_stream.py::test_quantized_stream_first_batch_matches_one_shot`<br>`test_table_write_stream.py::test_integer_nulls_get_an_automatic_tnull`<br>`test_table_write_stream.py::test_many_batches_bounded_memory` |
| `HIERARCH` keywords | Supported | Written for keywords longer than 8 characters or with spaces; read back under the bare name | `test_header_conventions.py::test_hierarch_and_long_strings_round_trip` |
| Long strings (`CONTINUE`, `LONGSTRN`) | Supported | Read and written; a write declares `LONGSTRN` | `test_header_conventions.py::test_hierarch_and_long_strings_round_trip`<br>`test_header_conventions.py::test_long_string_in_a_table_header` |
| `INHERIT` convention | Supported (opt-in) | `read_header(..., inherit=True)`, `open(..., inherit=True)`, `torchfits header --inherit`; off by default. See [`read_header()`](api-core-io.md#read_header) | `test_header_inherit.py::test_read_header_inherit_merges_primary`<br>`test_header_inherit.py::test_open_inherit`<br>`test_header_inherit.py::test_cli_header_inherit` |
| In-place header edits | Supported | `write_checksums()`, `update_header()` and `torchfits setkey` reuse header padding; a header that must grow is rewritten to a copy published atomically | `test_header_conventions.py::test_setkey_reuses_padding_in_place`<br>`test_header_conventions.py::test_setkey_republishes_when_the_header_must_grow`<br>`test_update_header.py::test_one_call_sets_a_keyword_in_place` |
| Checksums (`DATASUM`, `CHECKSUM`) | Supported | Written by `checksum=True` and `write_checksums()`, kept valid by edits, checked by `verify_checksums()` / `torchfits verify` | `test_checksum.py::test_file_checksum_roundtrip_and_corruption`<br>`test_checksum.py::test_write_checksum_kwarg_covers_every_path`<br>`test_cli_setkey_integrity.py::test_setkey_checksum_stamps_selected_hdus` |
| Standard conformance checks (fitsverify) | Supported | `torchfits verify --strict`: mandatory keywords and order, value types, fill bytes, table consistency; also inside `.gz` / `.bz2` and on URLs | `test_cli_verify_strict.py::test_each_standard_error_fails_strict`<br>`test_cli_verify_strict.py::test_valid_files_pass_strict`<br>`test_cli_verify_strict.py::test_strict_checks_run_inside_gzip` |
| Whole-file compression (`.gz`, `.bz2`) | Supported | Read on every path; `.gz` is also written, `.bz2` is read only | `test_gz_header_index.py::test_a_packed_file_says_what_the_plain_one_says`<br>`test_bz2.py::test_bz2_read_tensor_matches_plain`<br>`test_bz2.py::test_write_rejects_bz2_output_name`<br>`test_table_write_stream.py::test_gzip_target_is_gzip` |
| Remote files (HTTP(S), `s3://`, `gs://`, `az://`) | Supported (read) | Byte-range reads of only the headers, rows, tiles or columns a call needs. See [Remote files](api-core-io.md#remote-files) | `test_remote_partial.py::test_headers_of_every_hdu_come_from_ranged_fetches`<br>`test_remote_partial.py::test_cutout_of_a_large_image_fetches_only_its_rows`<br>`test_remote_partial.py::test_compressed_cutout_fetches_only_the_tiles_it_needs` |
| Time columns (`TIMESYS`, `MJDREF`, `TIMEUNIT`) as timestamps | Supported (opt-in) | `time_columns=` on `table.read` / `scan` / `reader` / `schema` / `to_pandas` / `to_polars` and the root `to_arrow`: Arrow timestamps from the FITS 4.0 time keywords (metadata only, no WCS); UTC is `tz="UTC"` with leap seconds counted, other uniform scales are naive with the scale in the field metadata; `UT1` and `LOCAL` are refused. See [Time columns](api-tables.md#time-columns) | `test_table_time_columns.py::test_relative_tt_times_use_the_split_reference_and_timezero`<br>`test_table_time_columns.py::test_utc_offsets_count_leap_seconds`<br>`test_table_time_columns.py::test_matches_astropy_fits_time_reader` |
| Grouping tables (`GROUPING` convention) | Supported (read) | `table.group_members()` lists the members, each resolved to `(path, hdu)` by `EXTNAME`/`EXTVER` or `MEMBER_POSITION`; groups are not written or edited. See [Grouping tables](api-tables.md#grouping-tables) | `test_table_grouping.py::test_members_resolve_to_path_and_hdu`<br>`test_table_grouping.py::test_hdu_argument_and_not_a_grouping_table` |
| WCS, units, coordinate frames | Out of scope | torchfits reads and writes the header cards; evaluate them with astropy | -- |
<!-- format-coverage:end -->

---

## Scale limits

Supported platforms are 64-bit Linux and macOS: file offsets, row counts and
element counts are 64-bit throughout. These cases run in
`pixi run test-scale` (`tests/test_scale_large.py`, sparse files) and probes
on a shared 4-core Linux host; memory figures are orders of magnitude.
Timings for these cases are in
[torchfits-harness](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md).

| Case | Tested | Result |
|---|---|---|
| Image HDU larger than 4 GiB | 4.46 GB int16 primary + extension past the 4 GiB offset | extension read, cutout at the last pixel, `write_checksums` and `verify_checksums` work |
| Image with more than 2^31 pixels | 2.15 GB uint8, `mmap=True` and `False` | full read at peak RSS ≈ image size |
| Tile compression of a > 2 GiB image | `torchfits compress --algorithm RICE_1` / `decompress` | peak RSS ≈ image size + 0.2 GB |
| Table with more than 2^31 rows | 2^31 + 1000 one-byte rows | `row_slice` / `rows=` / `start_row` at the end, `where=` and `scan(where=)` over every row |
| Table larger than 4 GiB | 600 M rows × 12 bytes (7.2 GB) | last-row reads, `scan` of the last rows, `where=` on a trailing slice |
| Streaming write across 2^31 rows | `table.writer()` in 16 Mi-row batches, then `append_rows`, checksums | rows past 2^31 and the appended rows read back; checksums verify |
| Variable-length heap past 2 GiB | 17 × 128 MiB `PJ` cells: `table.write`; `table.writer()` and `append_rows` crossing 2 GiB | written with `Q` descriptors; widening a 2 GiB `P` table to `Q` mid-stream or on append rewrites its heap once |
| Streaming image write past 4 GiB | `image.writer()`: 33,000 × 32,768 `float32` (4.3 GB) in 512-row bands; the same mosaic with `compress="RICE_1"` | peak RSS 0.14 GB above the interpreter's (one 64 MB band in flight) |
| Tile-compressed table past 2^31 rows | `table.writer(compress=True)`: 2^31 + 5 one-byte rows in 16 Mi-row batches | 9.4 MB `ZTABLE` at 0.6 GB peak RSS; rows past 2^31 decode only their tiles |
| Remote cutout of a 4.46 GB image | 64 × 64 cutout at the far corner of an `int16` image over HTTP (loopback server) | 2 Range requests, 6 MB fetched: the header, then the 64 rows the cutout crosses as one range, not the file |
| Many HDUs | 10,000-extension file | `torchfits.open`, any HDU, `torchfits info` / `verify` / `stats`; `insert_hdu` / `replace_hdu` / `delete_hdu` rewrite the file |
| Many files | 10,000 files under `ulimit -n 256` | `read`, `read_batch`, datasets and a 4-worker `DataLoader` keep a handful of descriptors open |
| Repeated calls | 10,000 reads / writes / `where=` / `scan` / streaming writes / compressed reads | no RSS or descriptor growth |

Memory follows the result, not the file, except where a whole object is
materialized:

- `table.scan()` / `scan_torch()` (with or without `where=`) and
  `table.writer()` hold one batch at a time; use them for tables larger
  than RAM.
- `image.writer()` holds the section being written (for a compressed
  image, the band of whole tile rows being encoded); use it for mosaics and
  cubes larger than RAM.
- A remote read keeps only the byte ranges it fetched, in the byte-range
  cache (`TORCHFITS_RANGE_CACHE_BYTES`, 256 MiB by default), never the
  whole file.
- `table.read(where=)` and `table.read_torch(where=)` keep the matching rows
  only, and the numbers of these rows while they read. The predicate is
  evaluated on pieces of at most 256 KiB for each thread.
- `FitsTableDataset` loads the table at construction; `lazy=True` keeps
  `cache_blocks × block_rows` rows per process (per `DataLoader` worker). With
  4 workers over a 5 M-row table: ~100 MB PSS per worker eager (copy-on-write
  shares the table), ~80 MB lazy.
- `torchfits stats` peaks at about twice the image; `compress` /
  `decompress` hold the decoded image once.
- Mapped reads of tables count the pages of the file in RSS; the kernel
  reclaims them like page cache.

Open descriptors are bounded by `TORCHFITS_MAX_CACHED_FDS` (at most 256 files, and
at most a quarter of the descriptors that the process may have, see
[Environment variables](architecture.md#environment-variables)).
`clear_all_caches()` closes all of them.

Threads: reads, cutouts, table reads, checksums, file opens and writes run
without the GIL. A write (`write`, `write(compress=...)`, `insert_hdu` /
`replace_hdu`, `table.write`, `append_rows` and the other table mutations,
`table.writer()`) converts its input with the GIL held and releases it for
the create, the data (including tile compression) and the close; four
threads writing separate images run in parallel. Header cards are still
written with the GIL, and calls on headers or tiny images are bound by
Python overhead and do not speed up with more threads. Because the payload is
written without a copy, do not resize, `set_()` or otherwise mutate a tensor
from another thread while it is being written (the same contract as torch's
own operations): a resize frees the buffer being written and can crash the
process.

---

## Defaults

Every default below is chosen so that a call without options is correct
first and fast second; the reason is given with each. The environment
variables are listed with their effect under
[Environment variables](architecture.md#environment-variables).

### Reading

| Setting | Default | Why |
|---|---|---|
| `mmap=` on image reads | `"auto"` | Has no effect. The pixels are read, converted and decoded piece by piece into the memory of the tensor. |
| `mmap=` on table reads | `"auto"` (on) / `True` | Has no effect. Tables are read in pieces of rows, in parallel, and only looked at in place when a read wants few of the bytes in each row. |
| `decode_errors=` | `"strict"` | A byte the encoding cannot decode raises `UnicodeDecodeError` naming the column instead of changing string values silently; `"replace"` / `"ignore"` opt into a lossy decode. |
| `shape_cells=` | `False` (through 1.x) | A `TDIMn` column reads as `(N, prod(cell))`; `shape_cells=True` gives each cell its `TDIM` shape. |
| `apply_fits_nulls=` | `True` | `TNULL` cells read as nulls (Arrow) or NaN (scaled columns), never as the sentinel value. `where=` follows SQL three-valued logic, `NOT (...)` included: a null row is never selected by a negated predicate, so `NOT (A == 1)` and `A != 1` agree (see [How null rows are filtered](api-tables.md#row-filters-where)). |
| `cache_capacity=` (read cache) | `10` results | `read()` keeps a table, or a compressed image with its header, when it is read a second time, and serves further reads from memory; entries are dropped when the file changes, and `0` turns the cache off. Images that are not compressed and tables whose rows have different lengths are read again, because that is faster than a copy. |
| `TORCHFITS_MAX_CACHED_FDS` | `256` files, or a quarter of the descriptors that the process may have | Files that stay open after a read, so that the next cutout, header or column does not start from the beginning again. Each one takes a descriptor, and other libraries in the process need some too. |

### Threads

| Setting | Default | Why |
|---|---|---|
| `TORCHFITS_NUM_THREADS` | the CPUs the process may use (on Linux the affinity mask and cgroup CPU quota, so a container's share, not its node's), capped at 64 | Sizes the one native pool for column decode, row filters, byte swaps and tile (de)compression; tile coding scales with cores. One pool per process, which CLI `-J` shares instead of multiplying threads; torchfits' datasets cap it in each `DataLoader` worker at that worker's share of the CPUs, and [`set_num_threads()`](api-core-io.md#threads) lowers the cap at run time. |
| CLI `-j` / `--jobs` | `0` = all cores | Intra-file threads for one file at a time. Output does not depend on it (byte-identical compressed files). |
| CLI `-J` / `--file-jobs` | `0` = all cores when 2+ files, else 1 | Files are independent; each worker caps PyTorch to one intra-op thread so the two knobs do not oversubscribe. |

### Datasets, loaders and remote files

| Setting | Default | Why |
|---|---|---|
| `make_loader(prefetch_factor=)` | `2` | PyTorch's own default: two batches per worker in flight. |
| `make_loader(prefetch_depth=)` | `1` | One batch copied to the device ahead of the one in use is enough to overlap the copy with a training step; more only holds more pinned memory. |
| `FitsTableDataset(lazy=True)` `block_rows=` / `cache_blocks=` | `256` / `64` | 16,384 rows cached per process (per worker): ~9 MB on a 2M-row, 8-column table, with sequential access near eager speed. Uniformly random access misses on most rows whatever the block size, so the small block keeps each miss cheap; raise `block_rows` for windowed shuffles (see [lazy tables](api-data.md)). |
| Remote dataset look-ahead | the batch, then up to 16 files in order, 64 once files are small | Per-file latency dominates small files; large files are bandwidth-bound and need fewer in flight. Behind a random item, nothing is known, and nothing is fetched. |
| `TORCHFITS_HTTP_RANGE_WORKERS` | `8` | Concurrent ranged GETs per partial read: enough to fill a high-latency link without opening more keep-alive connections per host than servers usually allow. |
| `TORCHFITS_RANGE_CACHE_BYTES` / `_TTL` | 256 MiB / 60 s | Partial-read bytes kept on disk, LRU-evicted; a cached file's version is trusted for a minute before one small request re-validates it. |
| `TORCHFITS_CACHE_MAX_BYTES` | unset (no limit) | The managed cache never evicts unless a budget is set: a silent eviction mid-job would refetch a training set. |
| `TORCHFITS_HTTP_TIMEOUT` / `TORCHFITS_FETCH_RETRIES` | 120 s / 3 | A stalled transfer fails instead of hanging a job; transient failures (dropped connection, 429, 5xx) retry with backoff and resume. |

### Writing

| Setting | Default | Why |
|---|---|---|
| `overwrite=` | `False` | An existing file is never replaced by accident. |
| Atomic publish | always | Every whole-file write goes to a temp file renamed into place when complete, so a failure or Ctrl-C never leaves a partial file. Edits made in place are listed under [Atomic writes](api-core-io.md#atomic-writes). |
| `TORCHFITS_FSYNC` | unset | Atomic but not synced: an `fsync` per write costs a disk flush; set it to `1` for durability against power loss. |
| `checksum=` | `False` | `DATASUM` / `CHECKSUM` cost a pass over the data; opt in when the file is archived or shared. |
