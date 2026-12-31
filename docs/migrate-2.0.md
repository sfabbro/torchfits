# Upgrading to 2.0

torchfits 2.0 does not contain CFITSIO any more. Code of its own, written in Rust,
reads and writes the files. Pixels, tables and headers are the same as before.

The public calls, their arguments and the environment variables are those of 1.4.2,
apart from what this page lists.

torchfits 2.0 opens local files only, and fetches remote ones with its own
code. Some file names and URLs that 1.4 passed on to CFITSIO now raise an error
that names the replacement. Nothing changes for plain file names, for
`file.fits[2]`, `file.fits[SCI]`, `file.fits[SCI,1]` and image sections such as
`file.fits[SCI][1:100,1:200]`, or for reads of `http(s)://`, `s3://`, `gs://`,
`az://` and `vos:` URLs.

## File names

These raise `ValueError`:

| 1.4 | 2.0 |
|---|---|
| Rows by an expression: `cat.fits[1][MAG < 18]` | `table.read(path, hdu=1, where="MAG < 18")` |
| Columns: `cat.fits[1][col RA;DEC]` | `table.read(path, hdu=1, columns=["RA", "DEC"])`; compute new columns from the result |
| Histograms: `cat.fits[1][bin X,Y]` | `torch.histogramdd` of the columns |
| Pixel expressions: `img.fits[pix X*2]` | read the image and compute with the tensor |
| An image in a table cell: `cat.fits[CAT;IMG(3)]` | `table.read(path, hdu="CAT", columns=["IMG"], rows=[2])` |
| A copy on opening: `in.fits(copy.fits)[1]` | `torchfits copy in.fits copy.fits` |
| Compression in a name: `img.fits[compress]` | `write(path, data, compress="RICE_1")` |
| A section after `+2`: `img.fits+2[1:10,1:10]` | `img.fits[2][1:10,1:10]` |
| Raw binary arrays: `data.bin[b512,512]` | `numpy.fromfile` |
| An extension whose name looks like such an array: `img.fits[R1]` | `hdu="R1"` |
| IRAF images: `x.imh` | convert to FITS first, with IRAF's `wfits` |
| An edit of a section: `table.append_rows("img.fits[1:5,1:5]", ...)` | the name of the file; [`write_subset()`](api-core-io.md#write_subset) changes a window of an image |

An edit of a section seemed to work in 1.4, but changed a copy in memory.

A section on a table (`cat.fits[1][1:100]`) is still an error; use
`table.read(path, hdu=1, row_slice=(0, 100))`.

`-`, `stdin` and names that start with `mem:` are the names of files. The
command-line tools still read lists of paths from standard input
([`--stdin`](cli.md#global-options-flags)).

`~` is the home folder in every function now. Those that write looked for a folder with
the name `~`, and so did `open()`.

## Which HDU

There is [one rule](api-core-io.md#which-hdu) now for all functions that take a path and
an `hdu`:

- `read()` without `hdu=` returns the first image that has pixels, or else the first
  table. It took HDU 0, which gave an empty tensor for a file from `fpack` or for one
  whose images are in extensions. `hdu=0` still means that one.
- `hdu=("SCI", 2)` is the HDU with this `EXTNAME` and `EXTVER = 2`, in every function
  and in `torchfits.open(path)["SCI", 2]`. Only `from_bands()` and `open_image()` took
  that before, and the others read it as two HDUs or refused it.
- `cat.fits[1]` and `mef.fits[SCI,2]` work in every function, those for tables and those
  that change files included. In 1.4, the numbers in `hdu=` counted from the HDU in the
  name, some functions failed, and others changed another HDU. Now a call that names two
  different HDUs is a `ValueError`.
- `torchfits.open("mef.fits[SCI]")` is a `ValueError`, too. It shows all HDUs of a file,
  so open `mef.fits` and take `["SCI"]`.
- `hdu=None` in the functions for tables, and `read(path, mode="table")` without an
  HDU, take the first table.
- The error for a name that no HDU has lists the names that there are.

## URLs

| 1.4 | 2.0 |
|---|---|
| `ftp://`, `ftps://`, `root://`, `gsiftp://` | `UnsupportedURLSchemeError` (a `ValueError`): download the file first |
| `mem://`, `shmem://`, `stdin://`, `httpmem://` and CFITSIO's other schemes | the same error: pass a file name or the `http(s)://` URL |
| `torchfits.open(url)`, and reads that cannot fetch parts of the file, downloaded an `http(s)://` file at every call | downloaded once, into the [remote cache](api-remote.md#cache-layout-and-tiers); `stage(url, refresh=True)` fetches it again |
| `url[1][1:100,1:200]` for `http(s)://` only | for `s3://`, `gs://`, `az://` and `vos:` URLs too |
| `s3://b/a%20b.fits` was the object `a b.fits`, and `s3://b/a#1.fits` the object `a` | an object's name is taken as it is, as `aws s3` and `gsutil` do. Only `?versionId=` at its end, and the parameters of a signature, are no part of it |
| `https://` needed a build with libcurl | works in every build |
| An `@` anywhere in an `http(s)://` URL was refused | only credentials (`https://user:password@host/`) are refused: set [`TORCHFITS_HTTP_AUTHORIZATION`](architecture.md#environment-variables) |

## Files

- Tiles that are compressed with GZIP have other bytes than those that 1.4 wrote,
  because another library compresses them. They expand to the same numbers, and
  every program that read them before still does.
- Every build reads `.fits.bz2` files, and reads and writes `BZIP2_1` tiles.

- A change of a header or of some table rows computes the new `DATASUM` from the old
  one and from the bytes that change, as `write_subset()` did before. 1.4 read all
  data of the HDU again, so data that were damaged already got a checksum that fits.
  `write_checksums()` still does that.
- A `.gz` or `.bz2` file whose end is missing is read, with a `UserWarning` that nobody
  could check its content. 1.4 said nothing for `.gz`, and refused `.bz2`.

## Changes of files

- A change that ends with an error, such as a full disk or a value that does not fit,
  leaves the file as it was. In 1.4, a change in place could stop halfway. There is
  one exception: some file systems, such as Btrfs, write changed bytes to a new place, so
  that a change in place needs room for all that it writes again. If they run out of it, or
  a quota does, the file can be damaged, and the error says which bytes. `atomic=True` is
  safe there, too.
- Every function that changes a file in place takes `atomic=True`, as `write_subset()`
  did: the row and column functions of `torchfits.table`, `update_header()` and
  `write_checksums()`. The change happens in a copy then, so that not even a program that
  is stopped in the middle leaves half of it. See
  [Changes in place](api-core-io.md#changes-in-place).
- Programs that change the same file wait for each other, for up to ten seconds, and
  no change is lost. In 1.4, one of two programs that appended rows could lose them.
- `write_subset()` stores floats in an image of `uint64` exactly: 1000.0 became 1024.
  A finite value that would be infinite in an image of `float32`, and one that would
  read as NaN because it is `BLANK`, raise `ValueError`.

## Headers

- `COMMENT` and `HISTORY` lines keep the blanks before their text, as in Astropy, so a
  table in them keeps its form in a new file with the same header. 1.4 cut them off. The
  same holds for the text of a card without a value.
- The header of `read(..., return_header=True)` has every `COMMENT` and `HISTORY` line,
  and every card of a keyword that repeats, as that of `read_header()`. It had the last
  line only, and a file that was written with it lost the others.
- `torchfits header` shows these lines as they are in the file. It put one more blank
  before the text.
- The header of a compressed image or table is the one that it had before, for
  `read_header()`, `read_keys()`, `read(..., return_header=True)`, `open()` and
  `torchfits header`. In 1.4 it was that of the table that holds the tiles, so
  `header["NAXIS1"]` was the width of that table, and a WCS had a wrong size.
  `read_header(..., decompress=False)` and `torchfits header --compressed` show the cards
  about the compression, such as `ZCMPTYPE`.
- `read(..., return_header=True)` and `table.read_torch(..., return_header=True)` give the
  same header as `read_header()`. Theirs had one more entry for each comment, such as
  `EXPTIME_COMMENT`: that is `header.comments("EXPTIME")[0]` now. The writers took such an
  entry for the comment of `EXPTIME`, and now it is a keyword like any other.
- `header["EXPTIME"] = 600.0` keeps the comment of the card, as in Astropy.
- `header["exptime"]` finds `EXPTIME`, also with `get()`, `in`, `del` and `pop()`, and
  `header["HIERARCH ESO DET TEMP"]` finds `ESO DET TEMP`. In 1.4 these were other
  keywords.
- `COMMENT`, `HISTORY` and blank cards stay between the same two keywords when a header is
  written. 1.4 put all of them behind the last keyword.
- `header=` takes a header of Astropy or fitsio with its comments. In 1.4 it failed, or
  lost the comments and all but one line of `HISTORY`.
- A table without `EXTNAME` stays without one when its file is changed or copied. In 1.4
  it got the name `Table`. A table in a new file still has that name.

## Errors

- A file that you may not read or change raises `PermissionError`, whichever function
  meets it, and one that ends too early `TruncatedFITSError`, also if it is a `.fits.gz`.
  Both were a bare `RuntimeError` in some functions. They are still a `RuntimeError`, so
  that `except RuntimeError` keeps working.
- An open file or a `BytesIO` instead of a name raises `TypeError`, which says so. Only
  `open_image()` reads from them.

## Reading images

- `read_subset()`, `open_subset_reader()` and `FitsCutoutDataset` raise
  [`HDUTypeError`](api-core-io.md#errors) for a table and for an HDU without data, and
  so does `read_tensor()` for a table. It is a `RuntimeError`, as before, and names the
  HDU that has the first image.
- `FitsImageDataset` and its relatives raise it too for an HDU without data. In 1.4
  their items were empty tensors, for example for `hdu=0` of a `.fits.fz` file.
- A dataset for a pattern that no file matches, such as `FitsImageDataset("night1/*.fits")`,
  raises `FileNotFoundError` at once. It had one item, whose read failed later.
- `mmap=` has no effect any more, neither on images nor on tables. It is still accepted.
- `TORCHFITS_NETWORK_FS` and `TORCHFITS_READ_BLOCK` are gone. torchfits finds out
  by itself how fast a file system answers.
- New: [`read_cutouts()`](api-core-io.md#read_cutouts) reads many cutouts of one
  size in one call, and [`FitsCutoutDataset(fill=)`](api-data.md#fitscutoutdataset)
  takes windows that reach over the edges of an image.
- `torchfits cutout in.fits.fz out.fits --box 0,0,64,64` takes the first image of the
  file unless `-e` names an HDU. It took HDU 0, and failed when that was empty.
- Compressed images with more than three axes are read whole, and written with up to
  five. 1.4.1 read them only with `read_subset()`.
- A section with steps backwards through a compressed image, such as
  `img.fits.fz[1][13:4:2,*]`, begins with pixel 13, as in an image that is not
  compressed. 1.4 began with pixel 12 here.

## Tables

- `where=` takes `=` as well as `==`, compares columns with columns, and computes:
  `FLAGS & 4 = 0`, `FLUX / FLUX_ERR > 5` and
  [functions](api-tables.md#row-filters-where). A word without quotes beside a column with
  numbers is now a column, if the table has it; 1.4 raised an error.
- `table.write()`, `append_rows()` and the others take NumPy arrays with named fields,
  such as those of fitsio, and a `FITS_rec` of Astropy with its units and nulls. 1.4
  refused them.
- Text columns whose cells have as many characters as they need (`PA`, `QA`) are strings
  in the readers for Arrow, as those of fixed width. In 1.4 they were lists of numbers.
- The [units, nulls and keywords](api-tables.md#units-nulls-and-keywords) of an astropy
  table, and of an Arrow table that was read with `include_fits_metadata=True`, go into
  the file. 1.4 left them out without a word.
- `append_rows()`, `insert_rows()` and `update_rows()` raise `ValueError` for values
  whose unit is not that of their column in the file. 1.4 took 3500 uJy for 3500 mJy.
- A table can be changed while `open_table_reader()` has the file open, which
  raised an error before. The reader sees the change at its next read.
- `mmap=True` of `table.update_rows()` refused columns with a scale or with arrays
  of variable length, which now work.
- Rows can be changed, added and inserted in tables with columns of the types
  `S`, `U` and `V`, which are not in the FITS standard.
- Arrays of variable length can hold complex numbers (`PC`, `PM`), which raised an
  error before.
- A name in the file always belongs to its own column. Where the first column has no
  name and the second one is called `COL1`, they are `COL1_1` and `COL1`. 1.4 called
  them `COL1` and `COL2`.
- An `Ew.d` field of an ASCII table is always read as `float64`, as Astropy reads it: an
  `E12.4` field has room for `1.0000E+300`. In 1.4 it was `float32` if it was narrow, and
  numbers beyond 3.4e38 were infinite. An `Fw.d` field of up to 7 characters is still
  `float32`, and a number that has no room there is an error.
- A number that would be infinite in a column of `float32`, such as 1e300, is an error
  that names the column and the row. 1.4 wrote infinity. So is a text with a newline or
  another control character, which `append_rows()` and `update_rows()` accepted.
- `columns="RA"` is one column. It was taken for the columns R and A.
- A scan of a table raises `RuntimeError` if the header claims more than 33,554,432 rows
  that have no bytes. It would hardly ever end.
- `TORCHFITS_TABLE_BUFFERED` is gone. There is one way to read tables.

## Files that stay open

- Files stay open after a read, and not images only: up to 256 of them, or a quarter
  of the descriptors that the process may have. `TORCHFITS_MAX_CACHED_FDS` sets
  another number. It was 32 images, and tables besides.
- A file that another program has changed is noticed at the next read.
  `TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS`, which was the time that this could
  take, is gone, and so is `TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES`.

## Internal names

`torchfits._C`, `torchfits._core` and `torchfits._cpp` were private, and are gone.
`torchfits.read()`, `torchfits.table` and `torchfits.open()` do their work. So is the
argument `cpp_module=` of `clear_file_cache()`, and the helpers of
`torchfits.http_util` that knew the names of CFITSIO.

## Installation

- There are wheels for the platforms of 1.4, and each serves every Python from 3.11 on.
- NumPy is not installed with torchfits any more, and is not needed. Install it
  yourself, or `torchfits[numpy]`, to give or take NumPy arrays. See
  [Without NumPy](install.md#without-numpy).
- Building from source needs Rust 1.89 or later and a C compiler, and no CMake, zlib,
  bzip2 or libcurl. See [Building from source](install.md#building-from-source).
- `TORCHFITS_USE_VENDORED_CFITSIO` and the other options of the build are gone.
  torchfits cannot be linked to a CFITSIO of the system.
