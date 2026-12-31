# Core I/O Reference

Fundamental read and write operations for FITS images, tables, headers,
multi-extension files, checksums, and caching.

---

## Errors

Every error a user can trigger names the file, the HDU and the column or
keyword involved, and says what to do. Each typed exception also subclasses
the built-in types shown, so an `except` clause on any of them catches it:

| Exception | Raised when | Also a |
|---|---|---|
| `FileNotFoundError` | a local path does not exist, or a write's directory does not | `OSError`, `RuntimeError`, `TorchFitsError` |
| `PermissionError` | you may not read or change the file, or make new ones in the directory of a write | `OSError`, `RuntimeError`, `TorchFitsError` |
| `torchfits.HDUNotFoundError` | an EXTNAME or index the file does not have | `KeyError`, `IndexError`, `ValueError`, `RuntimeError`, `TorchFitsError` |
| `torchfits.HDUTypeError` | an image HDU given to a table call (`read_nrows`, `read_colnames`, `read_table_info`, `table.*`, `read(mode="table")`) or a table HDU given to an image call (`read_shape`, `read_tensor`, `read_subset`, `read_cutouts`, `read(mode="image")`), or an HDU without data given to a cutout or an image dataset | `TypeError`, `RuntimeError`, `TorchFitsError` |
| `torchfits.KeywordNotFoundError` | `read_keys`, `header[key]` or `update_header(delete=/rename=)` names a keyword the HDU does not carry | `KeyError`, `RuntimeError`, `TorchFitsError` |
| `torchfits.FITSFormatError` | the file is empty, does not start with `SIMPLE`, has an unparseable header or damaged tiles, or is compressed as a whole with something else than gzip, bzip2 or `compress` (zip, pack, LZH), or is a directory | `OSError`, `RuntimeError`, `TorchFitsError` |
| `torchfits.TruncatedFITSError` | the file ends inside a header or data unit (an interrupted download or copy); an edit made in place of such a data unit raises it before it writes. A file that ends inside the fill after its last data unit holds all its data, reads and takes edits | `FITSFormatError` |
| `torchfits.FileChangedError` | another program changes the file for two seconds while torchfits reads it, or it has changed since a scan, a stream or `open()` gave the first part of it: see [Files that stay open](architecture.md#files-that-stay-open). `path` names the file | `OSError`, `RuntimeError`, `TorchFitsError` |
| `torchfits.UnknownColumnError` / `torchfits.ColumnExistsError` | see [Column errors](api-tables.md#column-errors) | `KeyError`, `ValueError`, `TorchFitsError` |
| `UnsupportedURLSchemeError` | a `scheme://` path that torchfits does not read (`ftp://`, `sftp://`, a typo); the message names the scheme and the supported ones. Not exported: catch `ValueError` | `ValueError`, `OSError`, `RuntimeError`, `TorchFitsError` |
| `torchfits.TorchFitsError` | the base of every exception on this page; catches whatever is wrong with a file | `Exception` |
| `torchfits.QuantizeError` | an invalid `quantize=` specification, or a column `quantize=` cannot apply to | `ValueError`, `TorchFitsError` |
| `torchfits.TransientFetchError` | a remote read still failing after its retries (a dropped connection, a timeout, or a retryable status such as `429` or `503`: see [Integrity and failures](api-remote.md#integrity-and-failures)); `retry_after` holds a server-requested delay | `OSError`, `TorchFitsError` |
| `torchfits.SourceAuthError` | a remote source rejected the credentials (missing or expired) | `PermissionError`, `TorchFitsError` |
| `torchfits.HttpBlockedError` | a URL or redirect that targets a blocked (internal) host | `OSError`, `TorchFitsError` |
| `torchfits.OfflineError`, `torchfits.CacheFullError`, `torchfits.IntegrityError` | remote sources and the cache (also importable from `torchfits.cache`); see [Errors of remote reads](api-remote.md#errors-of-remote-reads) | `OSError`, `TorchFitsError` |

Every exception above and `torchfits.transforms.DataStateError` subclass
`torchfits.TorchFitsError`, so one clause catches what can be wrong with a file or a
server. Mistakes in a call are Python's own exceptions: `ValueError` and `TypeError` for
an argument, `FileExistsError` for a file that a write would replace. So is an error of
the disk while it is read, which is an `OSError`. The exceptions pickle, so they cross `DataLoader` worker
processes intact.

```python
import torchfits

try:
    data = torchfits.read("https://example.org/survey/tile.fits")
except torchfits.TorchFitsError as exc:
    print(f"torchfits could not read the tile: {exc}")
```

```python
import torchfits

try:
    torchfits.read("download.fits", hdu=1)
except torchfits.TruncatedFITSError as exc:
    print(exc)
    # download.fits is truncated (HDU 1: data truncated (1000 of 40000 bytes);
    # the file has 9640 bytes): it is shorter than its headers declare, usually
    # an interrupted download or copy; fetch or copy it again
```

Writing an image whose dtype FITS cannot store (`complex64`, `bool`,
`float16`, ...) raises `RuntimeError` naming the dtype and the conversion to
use.

### Which HDU: `hdu=` {#which-hdu}

Every function that takes a path and an `hdu` understands it in the same way:

| `hdu` | Which HDU that is |
|---|---|
| `2` | The one with this number, counted from 0 |
| `"SCI"` | The first one with this `EXTNAME`, or with this `HDUNAME` and another or no `EXTNAME`. The case and blanks at the end do not count |
| `("SCI", 2)` | The one with this name and `EXTVER = 2`. An HDU without `EXTVER` has version 1 |
| `"PRIMARY"` | The first HDU, unless another one has this name |
| `None`, `"auto"` | In functions that read: the first HDU with data for images and headers, and the first table for tables. A function that changes a file wants to know which HDU you mean |

The path can name the HDU, too, as in CFITSIO and fitsio: `cat.fits[1]`,
`mef.fits[SCI]`, or `mef.fits[SCI,2]`, for local files and for URLs. That is
the same as `hdu=1`, `hdu="SCI"` and `hdu=("SCI", 2)`. If a call has both, and
they are different, that is a `ValueError`; only the usual `hdu=0`, or `hdu=1`
for tables, with an extension in the path means the HDU in the path.

```python
import torchfits

path = "mef.fits"
second = torchfits.read(path, hdu=("SCI", 2))
assert torch.equal(torchfits.read(f"{path}[SCI,2]"), second)

with torchfits.open(path) as hdul:
    assert ("SCI", 2) in hdul
    assert torch.equal(hdul["SCI", 2].data[...], second)
```

A table can have the same name as an image. The functions for tables take the
first table with the name, and all others the first HDU with it.

### Missing files and HDUs

Every route that takes a path and an `hdu` (the readers on this page,
`open()[...]`, the skinny metadata calls, checksums, HDU mutation, the
[table](api-tables.md) readers and mutators, and the
[datasets](api-data.md)) fails the same way:

| Failure | Exception |
|---|---|
| Local path does not exist | `FileNotFoundError` |
| Name that no HDU has, or not with this version | `torchfits.HDUNotFoundError` |
| Integer `hdu` that is negative or past the last HDU | `torchfits.HDUNotFoundError` |

The message names the request and the file, and for a name the HDUs that have
one. The attributes `hdu`, `path`
and `n_hdus` carry the same values (`n_hdus` is `None` when the count is
unknown):

```python
import torchfits

try:
    sci = torchfits.read("mef.fits", hdu="SCI")
except torchfits.HDUNotFoundError as exc:
    print(exc)
    # HDU 'SCI' not found in mef.fits (3 HDUs). The HDUs with names are
    # 1 'IMAGE', 2 'MASK'
except FileNotFoundError as exc:
    print(exc)  # FITS file not found: mef.fits
```

An `hdu` of the wrong type, such as a float, is a `TypeError` or
`ValueError`. `HDUList` indexing keeps Python
sequence rules: `hdul[-1]` is the last HDU, and only an index outside
`-len(hdul)..len(hdul)-1` raises `HDUNotFoundError`. Remote URLs keep the
errors of their transport.

---

## Progress and cancellation

Long operations take an optional `progress=` callable. It is called on the
calling thread after each unit of work with a `torchfits.Progress` event
(or a subclass of it that adds what that operation knows) whose `done` and
`total` (`None` when unknown) count that work in `unit`s, and it may raise to
cancel; a callback typed `Callable[[torchfits.Progress], None]` serves every
operation:

| Operation | `unit` | `done` counts | Other fields |
|---|---|---|---|
| [`table.write(..., progress=)`](api-tables.md#tablewrite) | `"rows"` | rows written | `path`: the file being written |
| [`stage(..., progress=)`](api-remote.md#stage) | `"sources"` | sources staged | a `torchfits.staging.StageProgress`: `path` (local copy, `""` on failure), `source`, `fetched`, `bytes_done`, `error` |
| CLI `--progress` (`compress`, `decompress`, `verify`, ...) | one `[k/N] INPUT` line on stderr | inputs finished |

An exception raised from the callback -- `KeyboardInterrupt` (Ctrl-C)
included -- and a Ctrl-C anywhere in a write leave no partial output and no
temp file; see [Atomic writes](#atomic-writes). A streaming writer
(`image.writer`, `table.writer`) is its own progress loop: the caller writes
each section and can stop between them (leaving the `with` block by an
exception discards the file).

```python
import torchfits


def report(p: torchfits.Progress) -> None:
    print(f"{p.done:,} rows -> {p.path}")


batches = torchfits.table.reader("big.fits", where="MAG < 18")
torchfits.table.write("bright.fits", batches, progress=report)
```

---

## `read()`

Unified FITS reader. Auto-detects image or table HDUs.

```python
torchfits.read(
    path,
    hdu=None,
    device="cpu",
    mmap="auto",
    mode="auto",
    return_header=False,
    *,
    fp16=False,
    bf16=False,
    raw_scale=False,
    scale_on_device=True,
    use_cache=None,
    columns=None,
    start_row=1,
    num_rows=-1,
    cache_capacity=10,
    fast_header=True,
    row_slice=None,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str`, `PathLike`, or sequence | *(required)* | One FITS path or a list/tuple of paths; a sequence returns one result per path |
| `hdu` | `int`, `str`, `(str, int)`, list, or `None` | `None` | [Which HDU](#which-hdu), or a list of them from one path. `None` or `"auto"` is the first one with an image that has pixels, or else the first table; with `mode="table"` or options for rows, it is the first table |
| `device` | `str` or `torch.device` | `"cpu"` | `"cpu"`, `"cuda"`, `"cuda:1"`, `"mps"`, `"xpu"`, or any other device of PyTorch |
| `mmap` | `bool` or `str` | `"auto"` | Has no effect any more |
| `mode` | `str` | `"auto"` | `"auto"`, `"image"`, or `"table"` |
| `return_header` | `bool` | `False` | Return `(data, Header)` tuple |
| `fp16` | `bool` | `False` | Convert image results to `torch.float16`; if both precision flags are true, `fp16` takes precedence |
| `bf16` | `bool` | `False` | Convert image results to `torch.bfloat16` |
| `raw_scale` | `bool` | `False` | Return image storage values without applying BSCALE/BZERO |
| `scale_on_device` | `bool` | `True` | For non-CPU image reads, transfer logical values directly; `False` selects the host scaling path before transfer |
| `use_cache` | `bool` or `None` | `None` | `False` disables the read cache; `True` enables it (using capacity 10 when `cache_capacity <= 0`); `None` follows `cache_capacity` |
| `columns` | `str`, `list[str]` or `None` | `None` | Table columns to return; invalid with `mode="image"` |
| `start_row` | `int` | `1` | 1-based first table row; invalid with `mode="image"` |
| `num_rows` | `int` | `-1` | Number of table rows (`-1` reads through the end; `0` returns every column empty, with its usual dtype); invalid with `mode="image"` |
| `cache_capacity` | `int` | `10` | How many results the read cache keeps, each from its second read on; `0` disables it |
| `fast_header` | `bool` | `True` | `False` reads through the unified-reader fallback; the header is that of `read_header()` either way |
| `row_slice` | `slice`, `(start, stop)` or `None` | `None` | 0-based table row window, the same `row_slice=` as `table.read` and the table datasets (`(a, b)` is `start_row=a + 1, num_rows=b - a`; a window past the last row is clipped, a negative start or a step other than 1 is a `ValueError`); pass it or `start_row`/`num_rows`, not both (`ValueError`). It selects the rows of one table HDU: an image HDU or a list of HDUs is a `ValueError` |

**Returns:** `torch.Tensor` (images), a column mapping for tables (scalar
columns are tensors; VLA columns may use list/tuple values), a
[`RandomGroups`](#random-groups) for a random-groups primary HDU, or a tuple
if `return_header=True`. Multiple paths or HDUs return results in input order.

The options after `return_header` are keyword-only. Unknown keywords raise
`TypeError`; a `use_cache` that is not a boolean or `None` raises
`ValueError`.

!!! info "When to use"
    Use `read()` for quick exploration: without `hdu=`, it finds the first
    HDU with data, such as the image in a file from `fpack`. Prefer `read_tensor()` for images and `table.read()` for
    catalogs with `where=` / Arrow. Root `read()` on a table HDU returns a
    column → tensor dict and has no `where=` parameter.

```python
# Image with header
data, hdr = torchfits.read("image.fits", return_header=True)

# A table gives a dict of its columns
columns = torchfits.read("catalog.fits", hdu=1)
```

### Random groups (UVFITS) {#random-groups}

A primary HDU with `GROUPS = T` and `NAXIS1 = 0` (the random-groups format
radio interferometry writes as UVFITS) holds `GCOUNT` groups, each made of
`PCOUNT` parameters and an array of shape `(NAXIS2, ..., NAXISn)`.
`read(path, hdu=0)` (or autodetection) returns it as
`torchfits.hdu.RandomGroups`:

| Attribute | Value |
|---|---|
| `data` | Tensor `(GCOUNT, NAXISn, ..., NAXIS2)`, `BSCALE`/`BZERO` applied and integer `BLANK` as NaN, with the image dtype rules |
| `par_array` | Tensor `(GCOUNT, PCOUNT)`; column `i` is `PTYPE{i+1}` with its own `PSCALn`/`PZEROn` (float64 once any parameter is scaled, else the stored dtype) |
| `parnames` | The `PTYPEn` names in order (`PAR<n>` for a blank one); names may repeat |
| `params` | `{name: (GCOUNT,) tensor}`, one entry per distinct name |
| `par(key)` | One parameter by 0-based index, or by name: parameters sharing a name are summed in float64 (the convention UVFITS uses to split `DATE` for precision) |
| `header` | The primary `Header` |

```python
uv = torchfits.read("vis.uvfits", hdu=0)
uu, vv = uv.par("UU---SIN"), uv.par("VV---SIN")
jd = uv.par("DATE")  # both DATE parameters, summed
vis = uv.data  # (GCOUNT, NAXISn, ..., NAXIS2), e.g. complex/stokes/freq axes
```

`read_hdu_type()` reports `"RANDOM_GROUPS"`, `read_shape()` the shape of
`data`, `torchfits.open()` lists the HDU as a `torchfits.hdu.GroupsHDU`
(`.header`, `.shape`, lazy `.data` returning `RandomGroups`,
`.to_tensor()`), and `torchfits info` prints `type=RANDOM_GROUPS` with the
group count and parameter names. Image-only calls (`read_tensor()`,
`read_subset()`) refuse the HDU and name `read()`. Row and column options do
not apply. Remote (`http(s)://`) and `.gz`/`.bz2` files are read like local
ones.

`write(path, groups)` writes a `RandomGroups` as a random-groups primary
HDU (`GROUPS = T`, `NAXIS1 = 0`, `PCOUNT`, `GCOUNT`, `PTYPEn`), and
`write(path, hdul)` / `hdul.write(path)` an `HDUList` opened from a UVFITS
file, its extensions included. `BITPIX` follows the dtype of `data`
(`uint8`, `int16`, `int32`, `int64`, `float32`, `float64`; `int8`, `uint16`,
`uint32` and `uint64` take the image `BZERO` conventions, so they read back
as the same dtype; anything else raises `TypeError`) and the parameters are
stored in the same type, after inverting the header's `PSCALn` / `PZEROn`,
so a file read and written back keeps its stored parameter values. A parameter that the
type cannot hold is a `ValueError`: NaN, or fractions without a `PSCALn`, next to integer
`data`. `data` is
written as given: the header's `BSCALE`, `BZERO` and `BLANK` are dropped (a
read applied them), and the only `BZERO` written is such a convention's
offset. The other header cards, `header=` and `checksum=True` work as for
images; `compress=` raises `ValueError`.

```python
from torchfits.hdu import RandomGroups

groups = RandomGroups(vis, uvw, ("UU---SIN", "VV---SIN", "WW---SIN"))
torchfits.write("synth.uvfits", groups, header={"TELESCOP": "VLA"})
```

### Remote files (HTTP/HTTPS, object stores, VOSpace) {#remote-files}

`path` may be an `http://` or `https://` URL, or an object-store URL
(`s3://bucket/key`, `gs://`, `az://`; needs `torchfits[cloud]`, see
[Object stores](api-remote.md#object-stores)). `read()`, `read_tensor()`,
`read_hdus()`, `read_subset()`, `open_subset_reader()`, `read_header()` and
the other header readers below, and the [table readers](api-tables.md)
fetch only the bytes the call needs, with Range requests:

- the HDU headers up to the one read (every header for an HDU count or an
  `EXTNAME` lookup; one request covers a run of small HDUs);
- for an image read, that HDU's data unit only -- not the other HDUs;
- for a cutout, only the image rows the window covers, in every plane of a
  cube, as one request per plane while the bytes skipped between two row
  segments are at most 256 KiB (only the row segments, fetched
  concurrently, when rows are wider); for a tile-compressed image only the
  tiles the window intersects. The first request for a cutout fetches 256 KiB,
  which mostly bring the places of the tiles along with the headers;
- for a table, only the requested rows, and in rows that have more than 256 KiB in other
  columns only the requested ones (plus the `where=` columns), with the heap cells of
  variable-length columns. A table that is too large for the disk
  [comes in parts](api-remote.md#archives-without-a-download).

The result is identical to reading the downloaded file: the fetched bytes
land in a sparse local copy (the byte-range cache in `TORCHFITS_RANGE_CACHE`,
with a disk budget of `TORCHFITS_RANGE_CACHE_BYTES`, 256 MiB by default) and
the ordinary local reader reads it. Requests run concurrently over
keep-alive connections; a file whose `ETag`,
`Last-Modified` or size changed is fetched afresh, never mixed with the
cached bytes (object-store ranges are pinned to the ETag with `If-Match`).
Failed requests are retried like [remote fetches](api-remote.md#integrity-and-failures).
A file partial reads cannot serve -- gzip-wrapped, from a server that does not say which
version it sends, or from one without Range support -- is downloaded whole into the
[remote cache](api-remote.md), and
`TORCHFITS_HTTP_PARTIAL=0` forces that for every read. A list of URLs
passed to `read()` or `read_batch()` is read partially, URL by URL;
`torchfits.open()` (`HDUList`) downloads the whole file (see
[Partial reads and whole downloads](api-remote.md#partial-reads-and-whole-downloads)).
The variables are listed in
[Environment variables](architecture.md#environment-variables).

```python
url = "https://archive.example.org/survey/tile_0421.fits"
hdr = torchfits.read_header(url, "SCI")  # headers only
stamp = torchfits.read_subset(url, "SCI", 1000, 2000, 1064, 2064)  # a few tiles
```

---

## `read_tensor()`

Read any N-dimensional FITS array directly as a PyTorch Tensor.

```python
torchfits.read_tensor(
    path,
    hdu=0,
    device="cpu",
    mmap=True,
    fp16=False,
    bf16=False,
    raw_scale=False,
    return_header=False,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` | *(required)* | FITS file path |
| `hdu` | `int`, `str` or `(str, int)` | `0` | [Which HDU](#which-hdu) |
| `device` | `str` or `torch.device` | `"cpu"` | `"cpu"`, `"cuda"`, `"cuda:1"`, `"mps"`, `"xpu"`, or any other device of PyTorch |
| `mmap` | `bool` | `True` | Has no effect any more. A string such as `"auto"` raises `ValueError` |
| `fp16` | `bool` | `False` | Read as float16 |
| `bf16` | `bool` | `False` | Read as bfloat16 |
| `raw_scale` | `bool` | `False` | Skip BSCALE/BZERO, return native storage dtype |
| `return_header` | `bool` | `False` | Return `(tensor, Header)` |

**Returns:** `torch.Tensor` (or tuple if `return_header=True`).

The live signature also has a `fallback_get_header=None` parameter: an
internal hook that builds the returned header. Do not pass it.

!!! info "When to use"
    Read an IMAGE HDU as a single tensor (spectrum, image, or cube). For
    multi-extension files use `read_hdus()`; for cutouts use `read_subset()`,
    and for many of them `read_cutouts()`.

!!! tip "Dtypes and GPU reads"
    Pass `device="cuda"` or `device="mps"` to place the result on a device.
    An image scaled by `BSCALE`/`BZERO` reads as `float32` for BITPIX 8 and
    16 and as `float64` for BITPIX 32 and 64. The unsigned and signed-byte
    conventions read as `uint16`, `uint32`, `uint64` and `int8`.
    `raw_scale=True` returns the stored values in the storage dtype instead:
    `int16` for a `uint16` image, `uint8` for an `int8` one.

```python
# Read to GPU
tensor = torchfits.read_tensor("image.fits", hdu=0, device="cuda")

# Stored values in the storage dtype, without BSCALE/BZERO
tensor = torchfits.read_tensor("image.fits", hdu=0, raw_scale=True)

# 3D cube
cube = torchfits.read_tensor("cube.fits", hdu=0)
# cube.shape = (nz, ny, nx)
```

---

## `read_subset()`

Read a rectangular pixel subset from an image HDU. On **3D+ cubes**, the
window applies to the trailing `(y, x)` axes; every leading axis is kept in
full.

```python
torchfits.read_subset(path, hdu, x1, y1, x2, y2)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` | *(required)* | FITS file path or HTTP(S) URL |
| `hdu` | `int`, `str` or `(str, int)` | *(required)* | [Which HDU](#which-hdu) |
| `x1, y1, x2, y2` | `int` | *(required)* | Half-open pixel window `[x1,x2)×[y1,y2)` |

**Returns:** `torch.Tensor`

The window is clipped to the image without an error: a negative `x1` or `y1`
starts at 0, an edge past the image stops at it, and an empty or inverted
window returns a tensor with a zero-length axis. On a 500-pixel-wide image,
`(400, 0, 600, 10)` returns shape `(10, 100)`.

An HTTP(S) URL is read partially (see [Remote files](#remote-files)): the
headers, then only the rows the window covers -- or, for a tile-compressed
image, only the tiles it intersects -- whatever the BITPIX, scaling or
number of axes. `vos:` / `vault:` paths, and files partial reads cannot
serve, download into the remote cache first, then cut out locally.

```python
stamp = torchfits.read_subset("mosaic.fits", hdu=0, x1=0, y1=0, x2=256, y2=256)
```

Only the rows or the tiles that a window needs are read, and what is close
together in one request. How many requests are made at the same time follows
from how long the last ones took: one when the file is in the page cache, up to
8 on a disk, and up to 64 on a network file system (CephFS such as CANFAR's
`/arc`, NFS, Lustre, GPFS).

The images that were read last stay open, so a loop of `read_subset` over a few
files costs little more than the pixels. For a compressed image, torchfits also
remembers where decoding can start inside its tiles, so that later windows in
the same tile are much faster than the first ones, and it keeps the rows that
were wanted often
([`TORCHFITS_UNPACKED_CACHE_BYTES`](architecture.md#environment-variables)). For many windows of one
size, [`read_cutouts()`](#read_cutouts) is faster still.

Image sections on the path (1-based inclusive) work the same way
users expect from `imcopy` / CFITSIO, e.g.
`read_tensor("mosaic.fits[1:256,1:256]")` or
`torchfits cutout 'mosaic.fits[1:256,1:256]' out.fits`. For Python /
NumPy-style windows use `read_subset` or CLI `--box` (0-based half-open).
Do not stack a path section with `read_subset` / `--box` on the same call.

An extension and one image section are all that a name may end with
(`file.fits[2]`, `file.fits[SCI,1]`, `file.fits[SCI][1:100,1:200]`), and the
section needs an image. CFITSIO's filters (`[X > 3]`, `[col ...]`,
`[bin ...]`, `[pix ...]`), an output file in the name (`file.fits(copy.fits)`)
and `file.fits+2[1:10,1:10]` raise a `ValueError` that names the option to use:
see [Upgrading to 2.0](migrate-2.0.md#file-names).

A section is recognised only when it ends the file name. A `[` elsewhere, for
example in a directory such as `/data/[run1]/img.fits`, is part of the path and
every read and write works there; a section on such a path
(`/data/[run1]/img.fits[1:10,1:10]`) raises `ValueError`: use `hdu=` and
`read_subset`.

Write paths take no section: `write("c.fits[compress]", x)` (or a trailing
`(template.fits)`) raises `ValueError`. Use `write("c.fits", x,
compress="RICE")` for tile compression.

---

## `read_cutouts()`

Read many cutouts of one size from an image HDU in one call, on several threads.

```python
torchfits.read_cutouts(
    path, hdu, corners, size, *, out=None, fill=None, device="cpu", threads=None
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` | *(required)* | FITS file path or URL |
| `hdu` | `int`, `str` or `(str, int)` | *(required)* | [Which HDU](#which-hdu) |
| `corners` | tensor, array or list | *(required)* | `n` pairs `(x, y)`: the first column and the first row of each cutout, counted from 0. A fraction is cut off, as in `read_subset()` |
| `size` | `int` or `(int, int)` | *(required)* | `(height, width)` of all cutouts, or one number for squares |
| `out` | `Tensor` or `None` | `None` | Read into this tensor of the shape `(n, ..., height, width)` instead of a new one. Any type; `float32` and `float64` are filled without a detour for every image, other types when they are the type of the image |
| `fill` | number or `None` | `None` | The value of pixels outside of the image. Without it a cutout that reaches over an edge is a `ValueError` |
| `device` | `str` | `"cpu"` | Where the new tensor goes; not used with `out` |
| `threads` | `int` or `None` | `None` | At most so many threads; by default as many as [`get_num_threads()`](#threads) says |

**Returns:** a `torch.Tensor` of the shape `(n, height, width)` with the type
that `read_subset()` returns, or `out`. The leading axes of a cube come after
`n`: `(n, planes, height, width)`.

```python
import torch

import torchfits

x = torch.tensor([1200, 80, 3500])  # columns and rows of three stars
y = torch.tensor([340, 77, 2100])
corners = torch.stack([x, y], dim=1) - 32
stamps = torchfits.read_cutouts("mosaic.fits.fz", 1, corners, 64)
# stamps.shape = (3, 64, 64), with the stars at stamps[:, 32, 32]

# Near an edge, with zeros where the image ends
stamps = torchfits.read_cutouts("mosaic.fits.fz", 1, corners, 128, fill=0)

# Into a batch that is used again, as float32 whatever the file stores
batch = torch.empty(256, 64, 64, pin_memory=torch.cuda.is_available())
torchfits.read_cutouts("mosaic.fits.fz", 1, corners, 64, out=batch[:3])
```

Unlike `read_subset()`, it does not clip: all cutouts have one size, so one that
reaches over an edge is an error that names it, or gets `fill` there. `fill=nan`
needs a floating point image, or a floating point `out`.

!!! info "When to use"
    A batch of stamps around the objects of a catalog. For cutouts of different
    sizes use `read_subset()`. In a `DataLoader`,
    [`FitsCutoutDataset`](api-data.md#fitscutoutdataset) reads its batches in
    this way. For batches from many images, or for JAX or NumPy, keep the images
    open with [`open_image()`](open-images.md), whose corners are (y, x).

---

## `open_subset_reader()`

Reusable reader for repeated cutout access on a single image HDU. Opens the
file once; each call reads a region without re-opening.

```python
torchfits.open_subset_reader(path, hdu=0, device="cpu")
```

`hdu` says [which HDU](#which-hdu), as in `read_subset`;
`device` places each cutout.

**Returns:** a `SubsetReader`, which is also a context manager. Call
`reader(x1, y1, x2, y2)` (or `reader.read_subset(...)`) for each cutout, or
`reader.read_cutouts(corners, size, out=None, fill=None, threads=None)` for many
of one size;
`reader.shape` is the `(height, width)` of the image plane (a cube's
leading axes are left out). Close it with the `with` block or
`reader.close()`.

```python
with torchfits.open_subset_reader("mosaic.fits", hdu=0) as reader:
    stamp1 = reader(0, 0, 256, 256)
    stamp2 = reader(128, 128, 256, 256)
    stamps = reader.read_cutouts([(0, 0), (512, 40)], 256)
```

!!! info "When to use"
    Many cutouts from the same large mosaic. A reader keeps its file open
    until you close it, and once that pays off, it keeps the compressed image
    in memory.
    Several threads may use one reader at the same time. It goes on reading
    the file that it opened, also when another file takes its name.

---

## `read_hdus()`

Read multiple image HDUs from a single FITS file as a list of tensors.

```python
torchfits.read_hdus(path, hdus, *, device="cpu", mmap="auto", return_header=False)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` | *(required)* | FITS file path |
| `hdus` | list or tuple | *(required)* | [Which HDUs](#which-hdu), each a number, a name, or a name and a version. A single `("SCI", 2)` is one HDU |
| `device` | `str` | `"cpu"` | Target device |
| `mmap` | `bool` or `str` | `"auto"` | Has no effect any more |
| `return_header` | `bool` | `False` | Also return a parallel list of `Header` objects |

**Returns:** `list[torch.Tensor]`, or `(list[torch.Tensor], list[Header])`
when `return_header=True`.

```python
sci, wht, msk = torchfits.read_hdus("mef.fits", hdus=["SCI", "WHT", "MASK"])
```

---

## `read_batch()`

Read the same HDU from multiple FITS files.

```python
torchfits.read_batch(file_paths, hdu=0, device="cpu", *, strict=False)
```

**Returns:** `list[torch.Tensor]` — one tensor per input file (not a stacked
batch), in input order. A path that cannot be read always raises, so the result
list is never silently short. A missing file (`FileNotFoundError`), a missing HDU
(`HDUNotFoundError`), or a file that ends too early (`TruncatedFITSError`) keeps its
type, with a note giving how many files read before it. With the default ``strict=False`` any other failure surfaces as a
`RuntimeError` naming the path and how many files read before it;
``strict=True`` lets the original exception propagate unchanged.

```python
tensors = torchfits.read_batch(["img1.fits", "img2.fits"], hdu=0)
```

---

## `read_batch_info()`

Count how many of the given paths exist before a batch read. It does not
open the files or compare shapes and dtypes.

```python
torchfits.read_batch_info(file_paths)
```

**Returns:** `dict` with two integers: `num_files` (paths supplied) and
`existing_files` (how many of them exist on disk).

---

## `open()`

Multi-HDU context manager for low-level HDU/header access.

```python
torchfits.open(path, mode="r", *, inherit=False)
```

**Returns:** `HDUList` context manager. `mode` accepts only `"r"`; any other
value raises `ValueError`. `inherit=True` merges the primary header into
every extension header that has `INHERIT = T` (the same rule as
[`read_header(inherit=True)`](#read_header)); the default leaves headers as
stored.

Header and HDU inspection (`hdul[i].header`, `hdul.info()`, `TableHDURef`
metadata) uses a metadata-only reader that does not import PyTorch. Reading
pixels or tensors (`.data`, `.to_tensor()`) opens the tensor-backed reader on
first use.

```python
with torchfits.open("mef.fits") as hdul:
    primary = hdul[0]  # TensorHDU
    sci = hdul["SCI"]  # TensorHDU by EXTNAME
    data = sci.data  # DataView (lazy)
    header = sci.header  # Header (dict-like)
```

Indexing a `DataView` reads only what it selects, with the dtype and scaling
of `read()`: `data[...]` is the whole image, `data[y1:y2, x1:x2]` a window
(on a cube, the window of every plane), and on a 1-D image such as a
spectrum `data[i:j]` a range. An integer index keeps its axis with length 1
(`data[0]` has shape `(1, n)`), and slices take no step; use `read()` for
NumPy indexing. `data.shape`, `data.ndim`, `data.dtype` and `len(data)` come from the
header. `np.asarray(data)` and `torch.from_dlpack(data)` read all pixels. To compute with
them, take `sci.to_tensor()`: `data + 1` is an error that says so.

The headers are those at the time of `open()`. If another program gives an HDU another
header before its data are read, reading them raises `FileChangedError`. See
[Files that stay open](architecture.md#files-that-stay-open).

An open list, or one of its HDUs, can go to another process with `pickle`, such as to the
workers of a `DataLoader` that Python starts fresh (`spawn` on macOS, `forkserver`). Each
process opens the file for itself, by its name, and the same rule holds there: the data
belong to the headers in the list, or reading them raises `FileChangedError`.
`copy.deepcopy()` gives a list that can be closed on its own.

In a notebook or REPL every object describes itself in one line or one
table: `hdul` shows the `hdul.info()` listing, an HDU shows its kind,
geometry and dtype, and a header shows its cards in the `torchfits header`
layout (`repr` stops after 40 cards; `print(header)` shows all). A
tile-compressed image shows the image's shape and dtype, not the binary table
that stores its tiles, plus its codec:

```text
>>> hdul
Filename: mef.fits
No.    Name         Type       Cards   Dimensions   Format
0      PRIMARY      PrimaryHDU 8       (4, 4)       float32
1      CAT          TableHDU   13      (3R x 2C)    Table
2      SCI          ImageHDU   31      (10, 30)     float32 (RICE_1)
>>> hdul["SCI"]
TensorHDU(name='SCI', shape=(10, 30), dtype=float32, compression='RICE_1')
>>> hdul["CAT"]
TableHDURef(name='CAT', rows=3, cols=2)
```

Paths may include an **image section** (`file.fits[10:100,20:200]`);
existence checks use the base path before `[`. An extension in the path
(`file.fits[1]`) has no effect on `open()`, which shows all HDUs.

!!! warning "The open model is read-oriented"
    `TensorHDU.data` is a read-oriented `DataView`; `HDUList` has no
    `flush()` method or in-place write protocol (`mode="update"` is refused).
    Edit header keywords in place with [`update_header()`](#update_header);
    to create a modified file, construct the desired HDUs and call
    `hdul.write(output_path, overwrite=...)`.

<a id="copied-hdus"></a>
`hdul.write()` and `write(path, hdul)` copy the data of each HDU that comes from an opened
file, whichever file that is, with the bytes that they have there. So tiles stay compressed,
columns keep their scale, and an ASCII table stays one. `hdul[1].header["OBSERVER"] = "me"`
changes this card, and all others stay as they are in the file. What the data say, such as
`NAXIS1`, `TFORM1` or `TSCAL1`, follows from the data, whatever the header has. An HDU is
written anew if it is only a part of the one in the file (`hdul[1].head(10)`), if `BSCALE`,
`BZERO` or `BLANK` of a compressed image or `TNULLn` or `TDIMn` of a table have changed, and
with `compress=`: `"NONE"` unpacks the images, and any other codec packs them again.

A `TensorHDU` built with a header and no data writes a header-only HDU
(`NAXIS = 0`), for example a primary that carries only metadata. A header
that declares axes (`NAXIS` > 0) without data raises `ValueError`.

A header given to `TensorHDU` or `TableHDU` as a dict or a list of cards is
read into a `Header` when the HDU is built, so a key added to that dict
afterwards is not written. A non-empty `Header` is kept as given and an empty
one is replaced by a new `Header`: set later keys on `hdu.header`.

```python
hdul = torchfits.HDUList(
    [
        torchfits.TensorHDU(header=torchfits.Header({"OBJECT": "M31"})),
        torchfits.TensorHDU(image, header=torchfits.Header({"EXTNAME": "SCI"})),
    ]
)
hdul.write("m31.fits", overwrite=True)
```

A name finds the same HDU as [`hdu=`](#which-hdu) does. If several have the
name, `hdul["SCI"]` is the first one, and `hdul["SCI", 2]` the one with
`EXTVER = 2`.

---

## `read_header()`

Read only the FITS header from an HDU.

```python
torchfits.read_header(path, hdu=0, *, inherit=False, decompress=True)
```

**Returns:** `Header` (dict-like). Default `hdu=0`; pass `hdu=None` / `"auto"`
to autodetect.

```python
header = torchfits.read_header("image.fits", hdu=0)
print(header["EXPTIME"])  # e.g. 300.0
print(header.comments("EXPTIME"))  # e.g. ['exposure time in seconds']
header["EXPTIME"] = 600.0  # keeps its comment
header["EXPTIME"] = (600.0, "sum of two exposures")
```

A header is a `dict` with the cards of the file as `header.cards`. Changing it does not
change the file: hand it to [`write()`](#write), or see
[`update_header()`](#update_header).

The case of a keyword does not count: `header["exptime"]`, `"exptime" in header` and
`header.get("ExpTime")` find `EXPTIME`. Nor does `HIERARCH` in front of it. Of a keyword
that a file repeats, `header[key]` is the first value, and `header.cards` has every card.
`header.get_history()` and `header.get_comment()` are the lines of `HISTORY` and `COMMENT`.

`Header(...)` and every `header=` take a header of Astropy or fitsio, too:

```python
from astropy.io import fits

header = torchfits.Header(fits.getheader("image.fits"))  # with comments and HISTORY
back = fits.Header(header.cards)
```

**`INHERIT` convention.** With `inherit=True`, an extension header that has
`INHERIT = T` also carries the primary header's keywords, appended after its
own cards ([FITS registry convention](https://fits.gsfc.nasa.gov/registry/inherit.html)).
A keyword the extension defines keeps the extension's value. Never inherited:
the mandatory and structural primary keywords (`SIMPLE`, `BITPIX`, `NAXIS`,
`NAXISn`, `EXTEND`, `GROUPS`, `PCOUNT`, `GCOUNT`, `PTYPEn`/`PSCALn`/`PZEROn`),
`CHECKSUM`/`DATASUM`, the primary array's `BSCALE`/`BZERO`/`BLANK`, and
`COMMENT`/`HISTORY`/blank cards. The merged header reads `INHERIT = F`, as
the convention asks, so writing it out does not merge twice. The default
(`inherit=False`) returns the extension header as stored; the primary, an
extension without `INHERIT = T`, and the data read are unaffected.
`torchfits header --inherit` prints merged headers.

```python
hdr = torchfits.read_header("hst_flt.fits", "SCI", inherit=True)
hdr["TELESCOP"]  # from the primary header
```

**Compressed images and tables.** The header is that of the image or the table that you
read, as funpack restores it, and as `astropy.io.fits.getheader` gives it for an image:
`BITPIX` and `NAXISn` belong to the pixels, and nothing in it is about the compression.
`open(path)[1].header`, `read(..., return_header=True)` and `read_keys()` have the same
one, and a WCS or the size of a cutout can be made from it. In the file, the image is a
`BINTABLE` of tiles with keywords of its own. `decompress=False` gives these cards, such
as `ZCMPTYPE`, `ZTILE1` or `ZQUANTIZ`.

```python
hdr = torchfits.read_header("calexp.fits.fz", 1)
hdr["NAXIS1"], hdr["NAXIS2"]  # the image's width and height
stored = torchfits.read_header("calexp.fits.fz", 1, decompress=False)
stored["ZCMPTYPE"], stored["NAXIS1"]  # its codec, and the bytes of a row of the table
```

For bloated headers when you only need a few cards or the row count, prefer
the skinny helpers below — they skip the full header dump.

## `read_nrows()`

The number of rows of a table, without building its header.

```python
torchfits.read_nrows(path, hdu=1)
```

**Returns:** `int`. Default `hdu=1`. Raises `HDUTypeError` if the HDU is not
a table.

```python
n = torchfits.read_nrows("catalog.fits", hdu=1)
```

## `read_keys()`

Selected header keywords, without building the whole header in Python.

```python
torchfits.read_keys(path, keys, hdu=0)
```

**Returns:** `dict[str, Any]`. A missing key raises `KeywordNotFoundError`.
Default `hdu=0`.

Each key gets the value `read_header` gives it: the native code reads the
same header text by the same rules, so a repeated keyword gives its first
value (`COMMENT` and `HISTORY` their latest line), a long string is joined
across its `CONTINUE` cards, and values are typed alike (`(1.0, 2.0)` is a
complex number, `5 junk` stays text). A name `read_header` does not hold is
matched regardless of case, and `"HIERARCH ESO DET TEMP"` names
`"ESO DET TEMP"`.

The scale of a repeated `BSCALE` or `BZERO` is its last card, as CFITSIO
applies it to an image (a tile-compressed image takes its first card), while
the header mapping and `read_keys` show the first. Everything that derives a
scale takes the card the pixels are read with: `read()`, `DataView.dtype`,
`FITSHeaderScale` and `FITSHeaderNormalize`, `write_subset`, and the writes
that copy an HDU's stored pixels (`write()` of an opened `HDUList`,
`torchfits compress --split hdu`).

```python
meta = torchfits.read_keys("image.fits", ["BITPIX", "NAXIS1", "NAXIS2"], hdu=0)
```

## `read_shape()`

`BITPIX` and shape of an image, without building its header.

```python
torchfits.read_shape(path, hdu=0)
```

**Returns:** `(bitpix, shape)` with torch / row-major `shape` (for a
random-groups primary, the `(GCOUNT, NAXISn, ..., NAXIS2)` shape of its
`data`). `bitpix` is the stored `BITPIX`, not the dtype `read()` returns:
`16` for a scaled or `uint16` image, and the image's `ZBITPIX` and
`ZNAXISn` for a tile-compressed one.

## Skinny HDU type / count / EXTNAME

`read_hdu_type()` / `read_num_hdus()` / `read_extname()`

```python
torchfits.read_hdu_type(path, hdu=0)  # "IMAGE" / "BINARY_TABLE" / "RANDOM_GROUPS" / ...
torchfits.read_num_hdus(path)
torchfits.read_extname(path, hdu=0)  # EXTNAME or None
```

## Skinny colnames / table info

`read_colnames()` / `read_table_info()`

```python
torchfits.read_colnames(path, hdu=1)
torchfits.read_table_info(path, hdu=1)  # {nrows, colnames, tforms}
```

One open each; no full header dump. Prefer these over `read_header` for
counts, dims, and a handful of cards.

## `open_table_reader()`

Open one table HDU once; call `read_torch` repeatedly without reopening.

```python
torchfits.open_table_reader(path, hdu=1)
```

**Returns:** a handle, which is also a context manager, with:

- `num_rows()` → `int`
- `read_torch(columns=None, start_row=1, num_rows=-1, device="cpu")` →
  `dict[str, torch.Tensor]`; `start_row` is 1-based and `num_rows=-1` reads
  through the end
- `hdu` → the HDU index; `close()` releases the file (the `with` block calls
  it)

No `where=` on the handle — use `table.read_torch(..., where=...)` for
filtered reads (each call opens the file).

```python
with torchfits.open_table_reader("catalog.fits", hdu=1) as reader:
    n = reader.num_rows()
    cols = reader.read_torch(columns=["RA", "DEC"])
```

---

## Writes

### `write()`

Write a tensor, numpy array, table or HDUList to a new FITS file.

```python
torchfits.write(
    path,
    data,
    header=None,
    overwrite=False,
    compress=False,
    quantize=None,
    checksum=False,
    *,
    tile_shape=None,
    quantize_level=None,
    quantize_method=None,
    dither_seed=None,
    int_to_float=False,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` or `PathLike` | *(required)* | Output path |
| `data` | `Tensor`, numpy array, `dict`, table, `HDUList` or `RandomGroups` | *(required)* | Data to write. A tensor or numpy array writes an image HDU, and a list of tensors one HDU each (the first is the primary). A `dict` of columns, a numpy array with named fields (such as fitsio's), an Arrow table or record batch, a pandas or polars DataFrame, or an astropy `Table` writes a binary table after an empty primary; a `dict` with a `"data"` key is instead the image form `{"data": tensor, "header": ...}`. An `HDUList` writes its HDUs; a [`RandomGroups`](#random-groups), a random-groups primary. |
| `header` | `dict`, `Header`, list of cards or `None` | `None` | FITS header cards: a dict of values or `(value, comment)` pairs, a `Header`, a header of astropy or fitsio, or a list of `Card`s or `(key, value, comment)` tuples. Cards that would contradict the data are not written: `BSCALE`/`BZERO` on an unsigned or `int8` image (its storage convention's own cards win) and `BLANK` on a float image (not allowed by FITS; dropped with a `UserWarning`); in a table, a copied `TDIMn` that does not describe its column's cells, and the `TDIMn`, `TNULLn`, `TUNITn` and other per-column cards of a column past the last one written. A table header that names its columns (`TTYPEn`) gives each written column the cards of the header column of its name, as [`table.write()`](api-tables.md#tablewrite) does. A keyword a `Header` repeats is written once, with its first value (the one `read_header` and `header[key]` give); every `HISTORY`, `COMMENT` and blank-keyword card is written, between the same keywords as in the `Header`. |
| `overwrite` | `bool` | `False` | Overwrite an existing file. With `False`, an existing file, or one that appears while writing, is left untouched and `FileExistsError` is raised. A leading `!` (CFITSIO clobber syntax) in `path` raises `ValueError`. |
| `compress` | `bool` or `str` | `False` | codec name or `True` (`RICE_1`) for the image HDUs; see [Tile-compression controls](#tile-compression-controls). A table is written uncompressed, as `fpack` leaves one without `-table`: [`table.write(compress=)`](api-tables.md#tile-compressed-tables) writes a tile-compressed table. With `False`, the HDUs of an opened file [stay as they are](#copied-hdus), compressed or not; `"NONE"` unpacks the images |
| `quantize` | `None` or `str` or `dict` | `None` | Opt-in robust `BITPIX=16` pack for float images (`"robust"` or `{"lo_q", "hi_q", "keep_zero"}`). Default keeps native float. |
| `checksum` | `bool` | `False` | Stamp `DATASUM`/`CHECKSUM` on every HDU of the new file (see [Checksums](#checksums)) |
| `tile_shape` | sequence of `int` or `None` | `None` | Compression tile size per image axis, in **tensor axis order** (`(rows, cols)` for a 2-D image), like `fpack -t`. It covers the trailing axes; leading axes it leaves out get size 1. `-1` (or a size past the axis length) means the whole axis. Default: one image row per tile (16 rows for `HCOMPRESS_1`, or up to 30 where 16 leave too few for the last tile). `HCOMPRESS_1` tiles must span exactly two axes of at least 4 pixels, and at most 32768 for 16-bit integers. Applies to every image HDU written; requires `compress=`. Keyword-only. |
| `quantize_level` | `float` or `None` | `None` | How float images are quantized in a tile-compressed write, like `fpack -q`. `> 0`: step = tile noise sigma / level (larger = finer); `< 0`: absolute step `abs(level)`; `0`: lossless (only `GZIP_1`/`GZIP_2`). `None`: lossless for `GZIP_1`, `4.0` for the other codecs. Not the same as `quantize=`. Keyword-only. |
| `quantize_method` | `str` or `None` | `None` | `"subtractive_dither_1"` (the default), `"subtractive_dither_2"` (also keeps exact zeros; not with `HCOMPRESS_1`) or `"no_dither"` (default level `16`). Recorded as `ZQUANTIZ`. Keyword-only. |
| `dither_seed` | `int` or `None` | `None` | Dither seed `1..10000`, recorded as `ZDITHER0`; fixing it makes repeated writes byte-identical. `None`: one is taken from the clock. Keyword-only. |
| `int_to_float` | `bool` | `False` | Compress integer images as quantized `float32`, like `fpack -i2f`: physical values (`BSCALE`/`BZERO` applied, `BLANK` pixels as NaN) are quantized at `quantize_level` (default `4.0`, even with `GZIP_1`), so the image is stored and read back as `float32` (`ZBITPIX = -32`, no `BSCALE`/`BZERO`/`BLANK`). Lossy. Float images are unaffected. Not with `PLIO_1` or `quantize_level=0`; requires `compress=`. Keyword-only. |

`write()` publishes the file atomically; see [Atomic writes](#atomic-writes).

!!! tip "Skewed float → int16"
    Linear min→max packing onto int16 wastes codes on rare extremes. Prefer
    native float (`quantize=None`). When size forces int16, use
    `quantize="robust"` (default percentiles `lo_q=0.1`, `hi_q=99.9` + clip)
    or a dict `{"lo_q", "hi_q", "keep_zero"}` — not global min/max. Same helper
    packs table columns via `table.write(..., quantize=)`. See
    [`example_quantize_int16.py`](published-examples/example_quantize_int16.py).

!!! note "Errors from `write()`"
    Invalid arguments raise `ValueError` or `TypeError` unchanged (for
    example `compress=3` raises `TypeError`). A failure inside the writer
    raises `RuntimeError("Failed to write FITS file '<path>': ...")`, including
    a failure to flush the last buffered blocks when the file is closed
    (disk full, quota, `RLIMIT_FSIZE`). Either way nothing is created or
    replaced at `path`.

!!! warning "Do not mutate a tensor while it is being written"
    The pixel data is written without the GIL and without a copy. Another
    thread must not resize, `set_()` or modify a tensor (or the array it
    came from) while `write()`, `write_tensor()`, `insert_hdu()` or
    `replace_hdu()` is writing it: a resize frees the buffer that is
    being written and can crash the process. This is the same contract as
    PyTorch's own operations. NumPy arrays refuse a resize while exported.

!!! note "The `write()` data-type convention"
    `write()` dispatches on the *type* of `data`: a `dict` (of tensors or
    arrays) writes a **table**, a `Tensor`/numpy array always writes
    an **image**, and an `HDUList` writes its HDUs verbatim. A `dict` with
    a `"data"` key is the exception: it is the image form
    `{"data": tensor, "header": ...}` and may hold no other key. A dict of
    1-D equal-length columns and a 1-D image tensor are therefore easy to
    confuse — prefer `write_tensor()` for images and `table.write()` for
    tables when the payload shape is ambiguous.

!!! note "Duplicate header keywords"
    `header=` given as a `dict` holds each keyword once. To write several
    `HISTORY`/`COMMENT` lines, pass a `torchfits.Header` built with
    `add_history()`/`add_comment()`, or append them later with
    `update_header(path, history=[...])`.

    ```python
    hdr = torchfits.Header({"OBJECT": "M31"})
    hdr.add_history("bias subtracted")
    hdr.add_history("flat-fielded")
    torchfits.write("m31.fits", image, header=hdr, overwrite=True)
    torchfits.update_header("m31.fits", history=["photometry calibrated"])
    ```

!!! note "Header value types"
    A header value may be `str`, `bool`, `int` (any size: an integer beyond
    64 bits is written as its exact literal), `float`, `complex`, or `None`
    (an undefined-value card) — every type `read_header` returns, so
    `write(path, data, header=read_header(src))` keeps every keyword, its
    value and its comment, apart from the later cards of a keyword that
    repeats. Anything else raises `RuntimeError: Unsupported FITS header value type`.

!!! note "Header text must be printable ASCII"
    FITS restricts header values, comments and keywords to codes 32–126.
    Non-ASCII text is rejected with a `ValueError` naming the offending byte
    rather than silently stripped. The same applies to table
    column names and string column values. Reading stays forgiving — stray
    bytes already on disk are dropped so the file still opens.

!!! note "Keyword names"
    A keyword uses letters, digits, `-`, `_` and `.`; lower case is written
    upper case. A name longer than 8 characters, one with a space or a `.`,
    or one spelled `HIERARCH ...` is written with the `HIERARCH` convention
    (`"ab.c"` becomes `HIERARCH AB.C`). An empty name, a `=` in a name and any
    other character in a short one (`A*B`) raise a `ValueError` with the
    keyword. If you mean it, write `"HIERARCH A*B"`. A `Header` can have such
    names from an old file (`IPPS-B/P`), and they are written with `HIERARCH`.

!!! note "Byte order"
    Big-endian numpy arrays and table columns (what astropy returns) are
    written as their values: they are converted to native byte order (one
    copy) before they are stored big-endian.

!!! note "Unsigned integers"
    `uint16`, `uint32` and `uint64` images and table columns are written with
    the FITS standard convention: signed storage plus `BZERO`/`TZERO` of
    `2**15`, `2**31` or `2**63` (the `uint64` offset is written as the exact
    integer card `9223372036854775808`; files carrying the older float
    spelling still read as `uint64`). Reading such a file returns the unsigned
    dtype with exact values, the same as astropy and fitsio. `int8` images
    and table columns use the signed-byte convention (unsigned byte storage
    plus `BZERO`/`TZERO` of `-128`) and read back as `int8`.

    ```python
    import torch, torchfits

    x = torch.tensor([0, 2**63, 2**64 - 1], dtype=torch.uint64)
    torchfits.write("u64.fits", x, overwrite=True)
    assert torch.equal(torchfits.read("u64.fits"), x)
    ```

#### Tile-compression controls {#tile-compression-controls}

`compress=` takes a codec name, case-insensitive: `RICE_1` (also `"rice"`
or `"r"`), `GZIP_1` (`"gzip"`, `"g"`), `GZIP_2`, `HCOMPRESS_1`
(`"hcompress"`, `"h"`), `PLIO_1` (`"plio"`, `"p"`) or `BZIP2_1` (`"bzip2"`,
`"b"`). `True` is
`RICE_1`, and `"NONE"` writes uncompressed, as `False` does.

- Integer images are lossless with every codec.
- Float images are lossless only with `GZIP_1` (or `GZIP_2` with
  `quantize_level=0`); float `GZIP_2`, `BZIP2_1`, `RICE_1` and `HCOMPRESS_1`
  use fpack's default quantization (lossy) unless `quantize_level=` says
  otherwise. astropy quantizes `GZIP_1` floats as well by default, so a
  float image it writes with that codec is lossy.
- Compressed images have up to five axes. Those of other programs with more are read.
- `HCOMPRESS_1` with 16-bit integers has tiles of at most 32768 pixels along an
  axis. CFITSIO adds such pixels in 32 bits, and longer tiles come back as
  other numbers. The usual tiles of a wider image are therefore not as wide as the
  image, and a longer `tile_shape=` raises `ValueError`.
- A tile of `HCOMPRESS_1` or `BZIP2_1` has at most 268,435,456 pixels (2^28), and one of
  any codec at most 536,870,911 bytes when it is compressed.
- A row of more than 33,554,432 pixels (2^25) is cut into several tiles by default, also
  that of an image with one axis.
- A floating-point tile whose steps would be finer than its numbers, which a very
  high `quantize_level=` can ask for, is stored losslessly.
- `ZSCALE`, `ZZERO` and `ZBLANK` in `header=` are left out, as all keywords that
  describe the tiles: other programs would multiply every pixel by them.
- An image whose tiles can need more than 2 GiB has places of 64 bits for them
  (`1QB` in `TFORM1`), so that Astropy can read it.
- NaN pixels survive every codec (quantized codecs store them as `ZBLANK`
  nulls).
- `PLIO_1` stores integers only, with pixel values `0..2**24-1`: a
  floating-point image, or one whose stored values fall outside (negative
  pixels, or a `uint32` image, stored offset by `-2**31`), raises
  `ValueError`.

With `compress=`, `tile_shape=` picks the tile geometry (`fpack -t`) and
`quantize_level=`, `quantize_method=` and `dither_seed=` control how
floating-point images are quantized (`fpack -q`). Integer images are
compressed losslessly and ignore the quantization options (a write whose
image HDUs are all integer refuses them) unless `int_to_float=True`
turns them into quantized floats (`fpack -i2f`). Validation happens before
anything is written; a bad value or combination (for example
`quantize_level=0` with `RICE_1`, which cannot store floats losslessly)
raises `ValueError` or `TypeError`.

```python
import torch, torchfits

x = torch.randn(512, 512)
# 128x128-pixel tiles (tensor axis order: rows, cols)
torchfits.write(
    "tiled.fits", x, compress="GZIP_1", tile_shape=(128, 128), overwrite=True
)
assert torch.equal(torchfits.read("tiled.fits", hdu=1), x)

# Lossy RICE_1 with an absolute step of 1e-3, reproducible dither
torchfits.write(
    "rice.fits",
    x,
    compress="RICE_1",
    quantize_level=-1e-3,
    dither_seed=42,
    overwrite=True,
)
assert (torchfits.read("rice.fits", hdu=1) - x).abs().max() <= 1e-3

# Lossless floats with byte-shuffled GZIP_2
torchfits.write("gz2.fits", x, compress="GZIP_2", quantize_level=0, overwrite=True)
assert torch.equal(torchfits.read("gz2.fits", hdu=1), x)

# fpack -i2f: integer counts stored as quantized float32 (step 0.5)
counts = (x * 30 + 1000).round().to(torch.int32)
torchfits.write(
    "i2f.fits",
    counts,
    compress="RICE_1",
    int_to_float=True,
    quantize_level=-0.5,
    overwrite=True,
)
restored = torchfits.read("i2f.fits", hdu=1)  # float32
assert (restored - counts).abs().max() <= 0.25 + 1e-3
```

Runnable, with the matching `torchfits compress` flags:
[`example_fpack_compression.py`](published-examples/example_fpack_compression.py).

!!! note "No tile compression for 64-bit integers"
    No codec for tiles takes `BITPIX = 64`, as in CFITSIO. `write()`, `write_tensor()`,
    `HDUList` writes and `insert_hdu()`/`replace_hdu()` with `compress=` raise
    `ValueError("tile compression does not support 64-bit integer images; ...")`
    for an `int64` or `uint64` image, before anything is written. Write it
    uncompressed, or convert it first:

    ```python
    import torch, torchfits

    x = torch.arange(16, dtype=torch.int64).reshape(4, 4)
    torchfits.write("i32.fits", x.to(torch.int32), compress="GZIP_1", overwrite=True)
    ```

!!! note "`uint16` images and `PLIO_1`"
    CFITSIO stores a `uint16` image compressed with `PLIO_1` as unsigned
    tile values without the `BZERO = 32768` offset applied. torchfits,
    fitsio and other CFITSIO readers read it back exactly; astropy reads
    every value 32768 off. For files astropy users will open, compress
    `uint16` images with `RICE_1` or `GZIP_1` instead:

    ```python
    import torch, torchfits

    x = torch.tensor([[0, 1, 40000, 65535]], dtype=torch.uint16)
    torchfits.write("u16.fits", x, compress="RICE_1", overwrite=True)
    assert torch.equal(torchfits.read("u16.fits", hdu=1), x)
    ```

### `write_tensor()`

Write a single PyTorch Tensor as the primary image of a new FITS file (with
`compress=`, as a compressed image extension after an empty primary).

```python
torchfits.write_tensor(
    path,
    tensor,
    header=None,
    overwrite=False,
    compress=False,
    quantize=None,
    checksum=False,
    *,
    tile_shape=None,
    quantize_level=None,
    quantize_method=None,
    dither_seed=None,
    int_to_float=False,
)
```

`tensor` must be a `torch.Tensor` (`TypeError` otherwise); every other
argument, including the keyword-only tile-compression options, behaves as in
[`write()`](#write).

```python
torchfits.write_tensor("out.fits", tensor, header={"OBJECT": "M31"}, overwrite=True)
torchfits.write_tensor("packed.fits", tensor, quantize="robust", overwrite=True)
torchfits.write_tensor("checked.fits", tensor, checksum=True, overwrite=True)
```

### `image.writer()`

Write an image larger than memory -- a mosaic, a cube -- one section at a
time: the image counterpart of [`table.writer()`](api-tables.md#tablewriter).

```python
torchfits.image.writer(
    path,
    shape,
    dtype,
    *,
    header=None,
    compress=False,
    tile_shape=None,
    quantize_level=None,
    quantize_method=None,
    dither_seed=None,
    int_to_float=False,
    checksum=False,
    overwrite=False,
)
```

`shape` is in tensor axis order (`(ny, nx)`, `(nz, ny, nx)`); `dtype` is a
torch or NumPy dtype (or its name): `uint8`, `int8`, `int16`, `uint16`,
`int32`, `uint32`, `int64`, `uint64`, `float32`, `float64`. `header=`,
`checksum=`, `overwrite=` and the tile-compression keywords behave as in
[`write()`](#write), `int_to_float=True` included (fpack `-i2f`: an integer
image is stored as quantized `float32`, each band converted as it is
written). `quantize=` is not available: its robust scale needs the whole
image.

**Returns:** an `ImageWriter` with `write(block, start=None)`, `close()`,
`abort()`, `rows_written`, `tile_rows`, `shape`, `dtype`, `path`,
`compressed` and `closed`; it is a context manager (`close()` on a clean
exit, `abort()` on an exception).

```python
import torch
import torchfits

ny, nx = 8192, 8192
with torchfits.image.writer("mosaic.fits", (ny, nx), torch.float32) as w:
    for y in range(0, ny, 512):
        w.write(torch.zeros(512, nx))  # the next 512 rows

# Boxes anywhere, in any order (uncompressed images only)
with torchfits.image.writer("tiles.fits", (4096, 4096), "int16") as w:
    w.write(torch.ones(512, 512, dtype=torch.int16), start=(1024, 2048))

# Tile-compressed: bands of whole tile rows, in order
with torchfits.image.writer(
    "mosaic.fits.fz", (ny, nx), torch.float32, compress="RICE_1", tile_shape=(64, 64)
) as w:
    for y in range(0, ny, 512):
        w.write(torch.zeros(512, nx))
```

- **Sections.** `write(block)` with `start=None` continues after the rows
  written so far: `block` holds whole rows along the first axis
  (`block.shape[1:] == shape[1:]`), or is one plane of a cube
  (`block.shape == shape[1:]`). `start=(z, y, x)` (one start index per axis,
  tensor order) places a box of any shape; a block with fewer axes than the
  image gets leading axes of length 1. Blocks are cast to `dtype` when that is
  safe (`int16` into `int32`, `bool` into any integer) or a float narrowing
  (`float64` into `float32`); anything that could wrap or truncate raises
  `TypeError`. A block that cannot be written raises and abandons the image.
- **Uncompressed images** are written as the primary HDU, with exactly the
  header and pixel storage [`write()`](#write) would give the whole array
  (unsigned and `int8` conventions included): the data unit is pre-sized as a
  sparse file and each section's big-endian bytes are written in place, so
  sections may come in any order and may overwrite each other. Pixels never
  written hold the stored value 0: they read as zero in signed-integer and
  float images, but as the storage offset in `int8` / unsigned images
  (`-128`, `32768`, `2**31`, `2**63`) -- write every pixel of those.
- **Tile-compressed images** (`compress=`) are written as `write(compress=)`
  lays them out (an empty primary plus one compressed image extension).
  Sections must be bands of whole tile rows along the first axis
  (`tile_rows` rows, the tile height; only the last band may be shorter),
  written in order -- anything else raises `ValueError`. Each band's tiles
  are encoded on several threads like a whole-image write; the compressed
  data are byte-identical to `write()` of the whole array for a fixed
  `dither_seed`. 1-3 dimensional images only; `close()` refuses an image
  that is not complete.
- **Bounded memory.** One block (plus its big-endian copy, or one band of
  tiles) is in memory at a time. An 8192 x 8192 `float32` mosaic (256 MiB)
  written in 512-row bands peaks about 35 MiB above the interpreter (about
  20 MiB with `RICE_1`); `write()` needs the whole 256 MiB array in memory.
- **Atomic.** The image is published only when `close()` succeeds; an
  exception, a failed `write()` or `abort()` publishes nothing (see
  [Atomic writes](#atomic-writes)). `checksum=True` stamps
  `DATASUM`/`CHECKSUM` at `close()`, which reads the data unit once.

To change part of an image that is already on disk, use
[`write_subset()`](#write_subset).

### `write_subset()`

Overwrite a box of an uncompressed image HDU in an existing file, in place:
the write-side counterpart of [`read_subset()`](#read_subset).

```python
torchfits.write_subset(path, data, start, hdu=0, *, atomic=False)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` or `os.PathLike` | *(required)* | Local FITS file (not gzip-wrapped, not a URL) |
| `data` | `torch.Tensor` or array | *(required)* | New physical values, as `read()` returns them; fewer axes than the image get leading axes of length 1 |
| `start` | sequence of `int` | *(required)* | First pixel of the box, one index per axis in tensor order (`(y, x)`, `(z, y, x)`) |
| `hdu` | `int`, `str` or `(str, int)` | `0` | [Which HDU](#which-hdu) |
| `atomic` | `bool` | `False` | Copy the file, update the copy and publish it atomically instead of writing in place |

```python
# Mask a satellite trail in HDU "SCI" of an existing exposure
cut = torchfits.read_subset("exp.fits", "SCI", x1=1000, y1=200, x2=1200, y2=260)
cut[:] = float("nan")
torchfits.write_subset("exp.fits", cut, (200, 1000), hdu="SCI")
```

`write_subset(path, cut, (y1, x1), hdu)` puts back
`cut = read_subset(path, hdu, x1, y1, x2, y2)` (note the tensor order of
`start`).

- **Values.** The pixels are stored the way the HDU stores them: through
  `BSCALE`/`BZERO` (rounded to the nearest stored integer, ties to even, as
  `write(quantize=)` rounds; NaN becomes `BLANK`, and NaN in an integer image
  without `BLANK` raises `ValueError`), the unsigned (`BZERO = 2**(n-1)`) and
  signed-byte (`BZERO = -128`) conventions, big-endian. A value that does not
  fit the stored type raises `ValueError` and nothing is written. Integer
  values in an integer image with an integral `BZERO` are converted exactly;
  other values go through `float64`. The scale is the one `read()` applies:
  the last card of a repeated name, a `BSCALE`/`BZERO` that is no number
  (`F`, a quoted `'2.0'`) as 1 / 0, a `BLANK` only when it is an integer;
  `BSCALE = 0` (every pixel reads as `BZERO`) raises `ValueError`.
- **Checksums.** When the HDU has `DATASUM`, it is updated from the bytes the
  box replaced (the rest of the data unit is not read again), and `CHECKSUM`
  is re-derived from the header. An HDU with only `CHECKSUM` gets both
  computed again (one pass over its data).
- **Caches.** Every in-process cache of the file (headers, read plans, cached
  data, native metadata) is dropped, and so are cached and decoded copies of
  it in the managed cache tiers.
- **Not atomic.** The bytes are written [in place](#changes-in-place): a reader of the
  same file during the update (or after a crash mid-update) can see some new and some
  old pixels, and `DATASUM`/`CHECKSUM` are only valid once the call returns.
  `atomic=True` makes the update in a copy.
- **Refused.** Tile-compressed image HDUs (rewrite them with
  [`replace_hdu(..., compress=...)`](#hdu-mutation) or stream a new file with
  [`image.writer(compress=...)`](#imagewriter)), tables, random groups,
  whole-file compressed files (`.gz`, `.bz2`, `.Z`, `.zip`) and URLs raise
  `ValueError`.

---

## Atomic writes

Every whole-file writer writes a hidden temp file next to the target and
publishes it in one step (a rename, or on Linux a swap of the two names) only
once it is complete. Readers see the old file or the new one, never a
partial one. A failed write, an exception from a `progress=` callback,
Ctrl-C, or `abort()` on a streaming writer leaves an existing target
byte-identical and no partial file behind. An existing directory, FIFO,
socket or device at the target is refused, not replaced.

Writers that publish this way:

- `write()`, `write_tensor()`, `HDUList.write()`, `image.writer()`;
- `insert_hdu()`, `replace_hdu()`, `delete_hdu()`;
- `table.write()`, `table.writer()` (including `append=True`);
- `table.write_parquet()`, `write_csv()`, `write_ipc()` and
  `write_votable()` to a local path (the bytes are published as written: a
  `.gz` name is not gzip-wrapped);
- every CLI output, the PNG of `convert --to png` included;
- every function with `atomic=True` (see [Changes in place](#changes-in-place));
- a header edit that needs more header blocks (see
  [`update_header()`](#update_header)), and a row mutation that widens a
  table's heap descriptors (see [`table.writer()`](api-tables.md#tablewriter),
  "Large heaps").

Other edits of an existing file (`write_subset()`, the table mutations, a
header edit that fits the header's padding) are made in place, so they refuse
a file compressed as a whole (`ValueError`); `insert_column()` and
`replace_column()` rewrite one and compress it again (see
[Table mutation](api-tables.md#table-mutation)).

**Temp files.** The temp file is named `.<name>.<16 hex digits>.tmp.fits`
(`.gz` or `.bz2` appended once it is compressed for a gzip target or for an
edit of a gzip- or bzip2-compressed file). A writer killed mid-write, or
between publishing and removing the old file, leaves it behind; the first
write into the same directory by a later process removes such files once
they are more than a day old.

**Durability.** By default a publish does not `fsync`: as with a plain
`open(path, "wb")`, the bytes reach the disk when the OS flushes them, so a
power loss shortly after an overwrite can leave the target empty **and** the
old contents gone. Set `TORCHFITS_FSYNC=1` (read at each write, so
`os.environ` works too) to `fsync` the new file before publishing it and its
directory after: the target then holds the old or the new contents across a
power loss, at the cost of a disk flush per write.

```python
import os
import torchfits

os.environ["TORCHFITS_FSYNC"] = "1"  # durable publishes from here on
torchfits.write("frame.fits", image, overwrite=True)
```

### Changes in place

`write_subset()`, the row functions of [`torchfits.table`](api-tables.md#table-mutation),
`rename_columns()`, `drop_columns()`, `update_header()` and `write_checksums()` change
the bytes of the file itself. Such a change

- leaves the file as it was if it raises an error. Everything that can be wrong is
  checked first, and the disk gets room for all of the change before the first old byte
  is overwritten. The one exception is a disk that breaks meanwhile; the error says so.
- can stay unfinished if the program is stopped in the middle of it, or if the power
  fails. `atomic=True` makes the change in a copy, which then replaces the file as
  described above. That takes the time and the disk space of a copy, and the file gets a
  new inode, so hard links keep the old content.

Changes of one file wait for each other, in threads and in different programs, whether
they are made in place or in a copy. After ten seconds, one that still waits raises
`RuntimeError`. Whoever only reads the file waits at most until a change in its place
is complete. On Linux, the lock for that is one of an open file (`F_OFD_SETLK`, from byte
2⁶³ − 3 on), and elsewhere `flock`. Where a file system has neither, only the threads of
one process wait for each other.

---

## HDU Mutation

```python
torchfits.insert_hdu(path, data, index=1, header=None, compress=False, *,
                     tile_shape=None, quantize_level=None, quantize_method=None,
                     dither_seed=None, int_to_float=False)
```

```python
torchfits.replace_hdu(path, hdu, data, header=None, compress=False, *,
                      tile_shape=None, quantize_level=None, quantize_method=None,
                      dither_seed=None, int_to_float=False)
```

```python
torchfits.delete_hdu(path, hdu, compress=False)
```

`data` is one HDU of what [`write()`](#write) writes: a tensor or NumPy
image, a `TensorHDU` or `TableHDU`, an HDU of an opened file, which [keeps its
bytes](#copied-hdus), or a table -- a dict of columns (NumPy
arrays, tensors, lists, pandas or polars Series, Arrow arrays), an Arrow
table or record batch, a pandas or polars DataFrame, or an astropy `Table`.
torchfits 1.4.0 refused a NumPy image, a DataFrame, an Arrow table and a
dict holding Series or Arrow arrays here.

`hdu` is an index or an EXTNAME (matched case-insensitively, as in `read()`).
Every other HDU keeps its index. An `hdu` (or insert `index`) that is not in
the file raises `HDUNotFoundError` and leaves the file unchanged; `insert_hdu`
accepts positions `0..len(file)`, the last one appending.

Only the inserted or replacing HDU is written. Every other HDU is copied
byte for byte, so it keeps the structure it had
before the edit: tile compression, storage `BITPIX`, `BSCALE`/`BZERO`/`BLANK`,
scaled table columns with `TSCAL`/`TZERO`, and all other cards. `compress=`
and the keyword-only tile-compression options (`tile_shape=`,
`quantize_level=`, `quantize_method=`, `dither_seed=`, `int_to_float=`; same
meaning and validation as in [`write()`](#write), and they likewise require
`compress=`) apply to the new HDU only. If the file carries `CHECKSUM`/`DATASUM`, the new
HDU is stamped too. Bytes after the last HDU that do not start an extension
(junk, zero or blank padding, which readers ignore) stay at the end of the file.

`replace_hdu()` without `header=` keeps the replaced HDU's header (`EXTNAME`,
WCS and the other cards) for the new data, minus the cards that described
the old pixels' storage: `BSCALE`, `BZERO`, `BLANK`, `DATAMIN`, `DATAMAX`,
`CHECKSUM`, `DATASUM` and the tile-compression cards. A `header=`, or a
`TensorHDU`/`TableHDU` passed as `data`, replaces the header entirely.

They need a writable file and publish the result atomically (see
[Atomic writes](#atomic-writes)): a file you cannot write (for example mode
`0444`) raises `PermissionError` and is left unchanged. `write(path, ...,
overwrite=True)` instead replaces the whole file, which needs only a writable
directory, and keeps the old file's mode.

```python
# Add a RICE-compressed extension; HDUs 0 and 1 are left exactly as they were.
torchfits.insert_hdu(
    "mef.fits", image, index=2, header={"EXTNAME": "SCI2"}, compress="RICE"
)
```

HDU 0 changes structure only when the edit itself moves it:

- `insert_hdu(..., index=0)` turns the old primary into an `IMAGE` extension
  (`SIMPLE` becomes `XTENSION`, `PCOUNT`/`GCOUNT` added, `EXTEND` dropped);
- `delete_hdu(path, 0)` turns an `IMAGE` extension at index 1 into the primary
  (`XTENSION` becomes `SIMPLE`, `EXTEND = T` added, `PCOUNT`/`GCOUNT` dropped).

Data bytes are unchanged in both cases; only that HDU's checksum is restamped.

An edit that cannot land where asked raises `ValueError` and leaves the file
unchanged:

- a table at index 0 (`insert_hdu(..., index=0)`, `replace_hdu(path, 0, table)`,
  or `delete_hdu(path, 0)` when HDU 1 is a table) — a table cannot be the
  primary HDU;
- `compress=` at index 0, or `delete_hdu(path, 0)` when HDU 1 is a
  tile-compressed image — a compressed image is a binary-table extension and
  cannot be the primary HDU;
- `insert_hdu(..., index=0)` when the primary holds random groups;
- `delete_hdu(..., compress=...)` — a delete writes no HDU, so there is
  nothing to compress.

---

## `update_header()`

Edit one HDU's header keywords in place: the Python form of
[`torchfits setkey`](cli.md#setkey), on the same code path.

```python
torchfits.update_header(path, updates=None, *, hdu=0, delete=(), rename=None,
                        history=(), comment=(), checksum="keep", atomic=False)
```

```python
torchfits.update_header("science.fits", {"OBJECT": "NGC 1234"})
torchfits.update_header(
    "mef.fits",
    {"EXPTIME": (30.0, "[s] exposure time"), "ESO DET CHIP NAME": "CCD-44"},
    hdu="SCI",
    delete=["OLDKEY"],
    rename={"FILTNAME": "FILTER"},
    history="flat-fielded with flat_r.fits",
)
```

- `updates` maps keyword to value (`str`, `int`, `float`, `bool`, `complex`,
  `None` for an undefined value, or a NumPy scalar), or to
  `(value, comment)`. A bare value keeps the card's existing comment. A
  string over 68 characters becomes a `CONTINUE` chain (with `LONGSTRN`
  declared once); a keyword longer than 8 characters or containing spaces
  is written as an upper-cased `HIERARCH` card.
- `delete` removes keywords (of `HISTORY` and `COMMENT` all lines), `rename` maps `OLD` to `NEW` (value and
  comment kept), and `history` / `comment` append `HISTORY` / `COMMENT`
  lines (one string or a list). The edits run in that order: delete,
  rename, set, history, comment.
- `hdu` is an index or an EXTNAME (case-insensitive, as in `read()`).
- `checksum="keep"` (default) brings `CHECKSUM` up to date on an HDU that
  carried it and `DATASUM`, without reading the data, so `verify_checksums` keeps
  passing; `checksum="write"` computes both from the data, and also adds them
  where absent.
- `atomic=True` makes the edit in a copy, which then replaces the file: see
  [Changes in place](#changes-in-place).

The whole request is checked before any byte is written, so a refused call
leaves the file unchanged:

| Request | Raises |
|---|---|
| a structural keyword (`SIMPLE`, `XTENSION`, `BITPIX`, `NAXIS`/`NAXISn`, `EXTEND`, `PCOUNT`, `GCOUNT`, `TFIELDS`, `TFORMn`, `TBCOLn`, `THEAP`, `END`), or a tile-compression card (`ZCMPTYPE`, `ZBITPIX`, `ZTILEn`, ...) on a compressed HDU | `ValueError` naming the file, HDU and keyword |
| deleting or renaming a keyword the HDU does not carry | `KeywordNotFoundError` (attributes `keywords`, `path`, `hdu`) |
| renaming onto a keyword that exists; deleting or renaming `CHECKSUM`/`DATASUM` | `ValueError` |
| `HISTORY`/`COMMENT` in `updates` (use `history=` / `comment=`), a keyword that a card cannot hold (`BAD=K`) or that is not printable ASCII, a non-finite float, non-ASCII text | `ValueError` |
| a value of another type (a list, bytes, ...) | `TypeError` |
| an HDU the file does not have | `HDUNotFoundError` |
| an HDU whose data unit the file ends inside of (an interrupted download or copy) | `TruncatedFITSError` (attribute `hdu`) |
| a whole-file compressed file (`.gz`, `.bz2`, `.Z`, `.zip`), a remote URL, or a path that ends in `[...]` | `ValueError`: decompress or download the file first |

`update_header()`, [`write_checksums()`](#checksums) and
[`torchfits setkey`](cli.md#setkey) edit a header the same way. When the new
cards fit in the header's blank padding only header bytes change: the file
keeps its inode and size. Otherwise the file is rewritten to a copy whose
header grows by the 2880-byte blocks the new cards need, and the copy
replaces it [atomically](#atomic-writes) (the file gets a new inode; hard
links keep the old content), so an interrupted call never leaves a
half-shifted file. Reads made after the call (`read_header`, `read_keys`,
`read`, `open`) see the new cards.

---

## Checksums

Stamp `DATASUM`/`CHECKSUM` while writing with `checksum=True`
(applies to every HDU), or add them afterwards per HDU:

```python
torchfits.write("img.fits", data, checksum=True)  # stamped at write time
torchfits.write_checksums(path, hdu=0)
torchfits.write_checksums(path, hdu="SCI")  # EXTNAME, case-insensitive as in read()
torchfits.write_checksums(path, atomic=True)  # in a copy, which replaces the file
result = torchfits.verify_checksums(path, hdu=0)
# result: dict with "datastatus", "hdustatus", "ok", "present", and "status"
# ("ok" / "no_checksums" / "fail"). Missing stamps set present=False; ok
# stays True only because there was nothing to verify.
```

`write_checksums()` edits the header like [`update_header()`](#update_header).

Changes of a header, of pixels and of table rows keep the checksums of an HDU that
has them up to date. The new `DATASUM` follows from the old one and from the bytes
that change. So a small change of a large table takes little time, and data that
were damaged before it still fail `verify_checksums()`.

---

## Cache Utilities

| Layer | Entry points | Role |
|---|---|---|
| Disk downloads | `torchfits.cache.clear_cache(disk=True)` / `clear_all_caches()` | Everything under the configured cache root; in a `TORCHFITS_REMOTE_CACHE` or `TORCHFITS_RANGE_CACHE` directory set elsewhere, only the files torchfits named there |
| Aggregate statistics | `torchfits.cache.get_cache_stats()` | In-process I/O cache counters, plus remote-cache hits, fetches, bytes, retries and evictions ([Remote](api-remote.md#observability)) |
| I/O metadata | `get_cache_performance()`, `clear_file_cache(...)` | In-process header / meta / data caches |
| Native metadata | `clear_file_cache(..., cpp=True)` | The files that stay open, and what is known about them |

```python
torchfits.clear_file_cache(data=True, meta=True, hdu_types=True, stats=True, cpp=True)
torchfits.get_cache_performance()

torchfits.cache.get_cache_stats()
torchfits.cache.clear_cache()  # in-process only (default)
torchfits.clear_all_caches()  # in-process + configured disk cache
```

`clear_file_cache()` takes keyword-only flags, all `True` by default:
`data`, `meta`, `hdu_types`, `stats`, `cpp`. It clears every file's entries;
it takes no path.

`torchfits.cache.clear_cache()` clears in-process data and metadata caches.
Pass `disk=True` (or call root `clear_all_caches()`) to also remove
downloaded files under the configured disk cache root.

### Disk cache directories

Remote downloads and example samples use
`TORCHFITS_CACHE_DIR` / `TORCHFITS_REMOTE_CACHE` / `TORCHFITS_SAMPLE_CACHE`
([Environment variables](architecture.md#environment-variables)). Those roots
are separate from `clear_file_cache` / `get_cache_performance`.
`clear_cache(disk=True)` and `clear_all_caches()` remove the whole cache root
(`TORCHFITS_CACHE_DIR`, by default `$XDG_CACHE_HOME/torchfits` or
`~/.cache/torchfits`) and torchfits' entries in the
[node-local tier](api-remote.md#cache-layout-and-tiers). A
`TORCHFITS_REMOTE_CACHE` or `TORCHFITS_SAMPLE_CACHE` directory outside that
root is never deleted: from
the remote one only torchfits' own download files (`<hash>.<ext>` and their
`.partial` / `.lock` siblings, and a `vos` transfer's `.partial.work`
directory) are removed, and the sample one is left
untouched, so pointing either at a shared directory such as `$HOME` cannot
lose your files. Remote-capable image, tensor, cube, and spectrum datasets
accept `cache_dir=` to override the remote root; see
[Data module](api-data.md#cache-how-and-when).

## Threads

`set_num_threads(n)` caps the threads torchfits' native pool uses in this
process, like `torch.set_num_threads` does for PyTorch's (which does not size
torchfits' pool). The pool runs the tile decode and encode of compressed
images and the parallel table decodes. The cap applies to every call that
starts afterwards and never raises the pool above the size fixed at its first
use (`TORCHFITS_NUM_THREADS`, else the CPUs the process may use, at most 64).
`n` must be an integer >= 1 (`ValueError` otherwise). `get_num_threads()`
returns the threads a call started now may use.

```python
import torchfits
from torch.utils.data import DataLoader

workers = 8
share = max(1, torchfits.get_num_threads() // workers)


def init_worker(_):
    torchfits.set_num_threads(share)


loader = DataLoader(dataset, num_workers=workers, worker_init_fn=init_worker)
```

`TORCHFITS_NUM_THREADS` is read once per process, so a worker forked after
the parent has read cannot lower it; `set_num_threads` in the worker's
initializer can. In a `DataLoader` worker torchfits applies a share of the
CPUs on its own ([Workers and threads](performance.md#datasets-and-loaders)); once
`set_num_threads` has been called, that share is left alone.

A child of `os.fork()` can read and write files with torchfits, whatever its
parent did. It can go on with the files that its parent has open for reading, but not with
a writer (`table.writer()`, `image.writer()`): the unfinished file belongs to the parent,
and `close()` in the child is an error.

PyTorch with several threads and Polars cannot promise that much: if the parent has used
them, the same step can hang in the child. The workers of a `DataLoader` give PyTorch one
thread and are safe. Python has the same limit for its own files: if another thread is
writing to `sys.stderr`, or to any other file with a buffer, at the moment of the fork,
the child hangs when it uses that file. For Polars, or for processes of your own, use
`multiprocessing.get_context("spawn")`.
