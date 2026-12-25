# Architecture

How `torchfits` is built: its layers, how it reads and writes images and
tables, what it caches, how it uses threads, and every environment variable.

---

## Layer structure

```mermaid
flowchart TB
  py["Python API<br/>torchfits.io · hdu · table · data"]
  eng["_io_engine · _table<br/>dispatch · edits · remote files · caches"]
  core_mod["torchfits._core<br/>headers and file structure"]
  c_mod["torchfits._C<br/>pixels and rows as tensors"]
  core["libtorchfits_core<br/>what is known about files · thread pool"]
  raw["librawlight_compat<br/>rawlight: FITS files, codecs"]
  py --> eng
  eng --> core_mod --> core
  eng --> c_mod --> core
  core --> raw
  c_mod --> raw
```

- **Python** decides what a call means. `torchfits.io` holds the public read,
  write and header functions, and imports its data modules inside the functions
  that need them. `_io_engine/` and `_table/` do the rest: images, tables,
  HDU edits, atomic writes, partial remote reads and the in-process caches.
- **`torchfits._core` and `torchfits._C`** are nanobind extensions for the
  CPython stable ABI: `_core` for metadata by path, `_C` for data.
- **`libtorchfits_core`** is C++ that both share: what is known about each file,
  the images that stay open, and the thread pool. It is one library because two
  caches would both return correct answers and quietly disagree after a file is
  rewritten.
- **`librawlight_compat`** is [rawlight](https://github.com/astroai/rawlight),
  written in Rust. It reads and writes the files: headers, HDUs, tables, tiles
  and all codecs. It has two C interfaces. `rawlight_core.h` reads images.
  `fitsio.h` has those functions of CFITSIO that torchfits calls, under the same
  names, with the same results and the same bytes in the files.

torchfits contains no CFITSIO, and needs no zlib, bzip2 or libcurl from the
system. `extern/VERSIONS.txt` names the commit of rawlight, and wheels, conda
packages and builds from source all compile that one, so files read and write the
same however torchfits was installed. None of the libraries links libtorch
(see [PyTorch version compatibility](#pytorch-version-compatibility)).

`_core`, `_C` and `libtorchfits_core` carry the same build id. A pair that does
not match is refused with an `ImportError` instead of misreading data.

---

## The torch boundary

**PyTorch is loaded at exactly one boundary: the first call whose documented
return type is a `torch.Tensor`, or that takes `device=`.** Nothing before it.

The rule exists because the cost of violating it is invisible to an
operation-level benchmark: a header peek takes microseconds, while importing
the Python tensor runtime costs about a second. The first tensor result imports
`torch.utils.dlpack` to adopt the decoded buffer.
`tests/test_package_isolation.py` and `tests/test_cli_startup.py` pin the
boundary.

| Entry point | Loads torch | Why |
|---|---|---|
| `read` / `read_tensor` / `read_hdus` / `read_subset` / `read_cutouts` / `read_batch` | yes | returns tensors; also `device=` |
| `write_tensor`, image `write` | yes | takes tensors / applies BSCALE |
| `table.read_torch`, `table.scan_torch`, `open_table_reader` | yes | returns tensors |
| `transforms.*`, `data.*` | yes | tensors in, tensors out |
| `read_header`, `read_keys`, `read_colnames`, `read_extname`, `read_nrows`, `read_num_hdus`, `read_shape`, `read_hdu_type`, `read_table_info` | no | structural metadata |
| `Header`, `Card`, `HDUList` metadata (`open`, `hdul[i].header`) | no | header cards are plain Python |
| `verify_checksums`, `write_checksums` | no | byte arithmetic |
| `insert_hdu` / `replace_hdu` | yes | the new HDU goes through the tensor/table writers |
| `delete_hdu`, header writes (`update_header`, CLI `setkey`) | no | file structure |
| `table.read` → Arrow, `table.schema`, `table.scan` | no | Arrow destination, no Python tensor needed |

The Arrow path crosses the extension without creating a Python tensor at all:
the native reader exports each decoded column as a read-only buffer, and
`pyarrow` wraps that memory with `Array.from_buffers`. Clean numeric and
fixed-width byte columns therefore go buffer → Arrow with no copy and no NumPy
hop; null masks, unsigned widening, string decoding and bit packing still go
through NumPy.

---

## Images

### Reading

Every image is read in one way, whatever its codec, type, scaling or size:

```mermaid
flowchart LR
  file["a file, or its bytes in memory,<br/>and the place of the HDU"] --> open["rl_open_file<br/>rl_open_memory"]
  open --> about["rl_describe<br/>type and shape"]
  about --> tensor["a new tensor"]
  tensor --> read["rl_read<br/>fills it on several threads"]
```

`rl_read` takes any box, or many boxes of one size, and writes values (scaled,
with NaN for missing pixels) or the numbers that the file stores into memory
that the caller owns. Whole images, cutouts (`read_subset`, `read_cutouts`,
`open_subset_reader`) and batches are the same call with other boxes. Only the
tiles that a box touches are read, and only the part of a tile that is needed is
decoded. Pixels equal those of CFITSIO bit for bit.

- The tensor owns its memory, and changing it never touches the file.
- The numbers of a plain image are copied from a mapping of the file when that is
  faster: from the second read on, and at once when a read takes 4 MB or more.
- An open image may be used by all threads at once, without a lock.
- An open image learns where decoding can start inside its tiles, so later
  cutouts from the same tile are much faster than the first ones. That is why
  the images that were read last stay open (`core/image.cpp`), if their files did
  not change for three seconds before, and until they change.
- A file that is packed as a whole (`.fits.gz`, `.fits.bz2`) is unpacked into
  memory first, and read from there.
- With `device=`, the finished tensor moves in one transfer.

### Writing

`write`, `write_tensor`, HDU edits and `torchfits compress` create the header
with `fits_create_img`, and store the pixels with `fits_write_pixels`: rawlight
swaps the bytes of plain images, and quantizes and compresses the tiles of
compressed ones, on several threads. The tiles are stored in their order, so a
file has the same bytes for any number of threads.

Whole files are written under a temporary name and renamed when they are
complete (see [Atomic writes](api-core-io.md#atomic-writes)).

---

## Tables

### Reading binary tables

| Path | Used for |
|---|---|
| Pieces of rows | All columns of fixed width. The row window is split into pieces of 128 KiB of whole rows, and each pool thread `pread`s a piece and gathers all requested columns out of it. The pieces of a file that is packed as a whole come through rawlight, as they do with `TORCHFITS_TABLE_BUFFERED=0` |
| Mapped rows | The same with `mmap=True`, when the requested columns take at most a quarter of each row: the pieces are parts of a mapping. The result is a copy, never a view |
| Heap | Variable-length columns |

`TSCALn` and `TZEROn` are applied after the read.

**Variable-length columns** come out as flat values and `int64` offsets.
`read_vla_column_flat` checks every descriptor against the heap, and reads the
heap in runs: cells within 64 KiB of each other are one read of up to 16 MiB.
Arrow builds its `ListArray` from the result without copying, `read_torch`
splits it into views of one storage, and a device gets one transfer.

### ASCII tables

`table_reader_ascii.cpp` reads the row window once and converts each field from
its text. 64-bit integers are parsed exactly, where CFITSIO sums their digits in
a double. A field is null when its text, blanks aside, is the text of `TNULLn`
(FITS 4.0, section 7.2.2). It reads as NaN in a column of floats, and as the
smallest number of the type in one of integers, which `table.read` and `where=`
turn into nulls. Writing takes the same rule back (`ascii_null_write.h`): a null
cell gets the `TNULLn` text.

### Filtered reads (`where=`)

`torchfits.where` parses the predicate. Comparisons of plain numeric columns
with constants, joined by `AND`, run in C++ while the rows are read
(`_native_where_filters`), and only the matching rows are gathered: the scan
compares raw bytes where it can, and swaps them otherwise.

- `table.read`, `table.scan` and `table.scan_torch` accept the full dialect.
  What the native scan cannot do is filtered with Arrow after a wider read.
- `table.read_torch` accepts comparisons, `BETWEEN` and `AND`, and masks in torch
  what the native scan cannot do, a window of about 64 MB of rows at a time.

### Writing and changing rows

Columns of fixed width are packed into rows and written ~1 MiB at a time, the
others column by column. A variable-length column gets 64-bit descriptors (`Q`)
when its heap passes 2^31 - 1 bytes. A new table picks them up front. When rows
that are added need them, `append_rows`, `insert_rows` and `update_rows` widen
the column in a copy of the file and publish that, because a crash in the middle
would leave the table broken.

### Tile-compressed tables

`cpp_src/ztable.cpp` compresses and expands tables (`ZTABLE`, as `fpack -table`
writes them) with the codecs of rawlight.

- **Reading** turns the compressed table into a *decoded copy*: an uncompressed
  file with the table at the same HDU index, under the header that `funpack`
  restores. The ordinary reader runs on that, so every column convention behaves
  as for an uncompressed table. Only the row tiles and columns that the read
  needs are expanded. Every descriptor, length and size is checked against the
  heap and the declared shape. Copies are kept per file version (16 entries /
  4 GiB) and removed at exit.
- **Writing** (`table.write(compress=)`, `table.writer(compress=)`,
  `torchfits compress --table`) writes the uncompressed table first and
  compresses it into a new file, whose other HDUs are copied byte for byte.
  `decompress` is the exact inverse.

---

## Caching

| Layer | Where | What |
|---|---|---|
| Downloads | `torchfits.cache` | Remote files and samples on disk, see [Remote sources and caching](api-remote.md) |
| Python | `_io_engine/caches.py` | Headers, metadata and results by path, and the registry of open `HDUList`s that a write closes first |
| Native | `core/fits_core.cpp`, `core/image.cpp`, `table_bindings.cpp` | What is known about each file, and the images and tables that stay open |

`clear_file_cache()` clears what is in the process, `clear_all_caches()` also
what is on disk, and `get_cache_performance()` counts hits. See
[Cache Utilities](api-core-io.md#cache-utilities).

### Files that stay open

A read opens the file by its name, and closes it afterwards. Two things stay open
for the next read, because opening them takes longer than reading a few pixels or
rows:

- **Images** (`TORCHFITS_MAX_CACHED_FDS`). Any number of threads use one at the
  same time.
- **Tables**, at most 32 in a process (`IdleReaders`). A read takes one out and
  puts it back at the end. A second read of the same table meanwhile opens the
  file for itself, so reads never wait for each other.

Both are used again only if the name still leads to the same version of the file,
and a write in this process closes them.

Each read returns one version of a file as a whole, also when another program
replaces the file at that moment: an image with its header, a list of images or
many cutouts, by the number or the name of the HDU, and the rows of a table.
`table.scan`, `table.scan_torch`, `read_torch(where=)` and what is built on them
keep their table open from the header to the last batch (`_C.OpenTable`), and so go
on with the version that they began with. These look at a file twice, and can join
two versions:

- `torchfits.open` reads all headers at once, but the pixels and rows of an HDU
  only when they are asked for, from the file that has the name then.
- `table.read` takes null values, units and other metadata from the header, which
  it reads before the rows.
- The number of a table that is asked for by name is looked up before the table is
  read.

A program that changes a file in place, instead of replacing it, can be seen
halfway. If it makes the file shorter while this process copies from a mapping of
it, the system ends the process with SIGBUS, as with `numpy.memmap`. Plain images
are mapped as described above, and tables with `mmap=True`.

### What is known about a file

`SharedReadMeta` is an entry per file, by its real path: shapes, types, scaling,
the names of HDUs, and where their headers start, so that reaching HDU *n* does
not take a walk over the *n*-1 headers before it. One lock protects all entries,
and nobody opens or reads a file while holding it. An entry describes exactly one
version of the file (device, inode, size, mtime and ctime):

- A reader uses an entry only if the file that it has opened has that version,
  and publishes only under that version. So it does not matter whether a writer
  publishes a file before or after it drops the entry.
- A probe that does not open the file trusts the last `stat()` for
  `TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS`. Writes in this process are seen
  at once.
- The places of HDUs are kept only for files that are older than three seconds,
  because a file system with coarse time stamps could give two versions the same
  ones. They are never kept on FUSE and FAT, which have no true ctime, or after
  the clock went backwards.

Not covered: a clock that went backwards before the process started, on a file
system with coarse time stamps; a server whose clock is far behind; and a single
`write()` that is still going on after three seconds.

---

## Threads

**The GIL is released** while native code reads, decodes, compresses or writes.
Writers convert the Python payload first, and keep references to the arrays.

**Reads** share nothing that they would have to wait for. A `FITSFile`, an open
`HDUList` or a table reader that several threads use lets one of them read at a
time.

**Changes.** Functions that change a file (`append_rows`, `update_header`,
`write_subset`, `insert_hdu`, ...) wait for each other when they get the same
file (`one_change_at_a_time` in `_io_engine/_file_ops.py`): handles that write to
one file share its state in rawlight, as in CFITSIO. Changes of other files go on
at the same time. Nothing keeps two *processes* apart that change one file.

**Forks.** A child has only the thread that forked, and a lock that another
thread held at that moment would stay locked in it for ever. So every lock of the
library is taken before a fork and released on both sides (`pthread_atfork` in
C++ and in rawlight, `_posix.hold_over_fork` in Python), and a child can read and
write whatever the other threads did. It begins without open images and with a pool of its own.
Only an object that another thread was just using (a `SubsetReader`, an open
`HDUList`) is of no use in the child: open the file again there.

**One number of threads.** `libtorchfits_core` has a pool of threads
(`core/parallel.cpp`) for tables, for batches of files, and for whatever else is
split. For the tiles of one image rawlight starts threads itself, as many as
torchfits tells it to. PyTorch's pool is not used, and `torch.set_num_threads`
has no influence:

- `TORCHFITS_NUM_THREADS` sets the size of the pool. The default is the CPUs that
  the process may use.
- `torchfits.set_num_threads(n)`, or `-j N` on the command line, caps how many
  threads one call may use.
- In a `DataLoader` worker, a call may use the worker's share of the CPUs, at
  least one, unless one of the two above says otherwise.

The calling thread works too, so a nested `parallel_for` cannot wait for workers
that the outer call owns. Work that is too small runs on the calling thread
alone. Idle workers look for work for about 2 ms before they sleep, because
waking a thread for every column of a table costs more than the column.

`read_images_batch` spreads the files over the pool. When there are fewer files
than threads, it reads one after the other, each with all threads. The first file
that fails, in input order, raises.

### Tile-compressed images

The tiles of a compressed image are decoded and compressed at the same time on
several threads, with every codec. `BZIP2_1`, `HCOMPRESS_1` and `PLIO_1` are no
exceptions. The pixels and the bytes in the file do not depend on the number of
threads.

---

## Remote files

```mermaid
flowchart LR
  remote["Source: HTTP(S), vos, s3/gs/az, shared FS"] --> shared["Shared tier<br/>TORCHFITS_CACHE_DIR/remote"]
  shared --> localtier["Node-local tier<br/>SLURM_TMPDIR, /scratch"]
  localtier --> worker["DataLoader worker"]
  shared -.->|no local tier| worker
  worker --> train["Train step"]
  local["Local paths"] --> worker
```

Native code opens local files only. Python fetches everything else first:

- **Sources** (`torchfits._sources`) give `stat()`, `read_range()` and a
  resumable `download()` for HTTP(S), VOSpace, object stores and file systems.
- **The store** (`torchfits._cache_store`) owns the layout of the cache, a lock
  per entry, completeness and `DATASUM` checks, atomic promotion, retries, the
  two tiers, the size budget and offline mode.
- **Partial reads** (`_io_engine/remote_partial.py`): the read of a URL walks the
  headers with Range requests, works out which bytes it needs (a data unit, the
  rows or tiles of a window, the rows and heap cells of a table), and fetches
  them into a sparse local file (`_io_engine/range_cache.py`), which is then read
  like any other. `If-Range` keeps the bytes of two versions apart. Files that
  are packed as a whole, and servers without Range support, are downloaded.
- **Decoded entries** (`torchfits._decoded`) hold uncompressed copies of what is
  in the cache: FITS files, or blocks of native-endian arrays at page-aligned
  offsets, with a checksum per band, which readers map or read into pinned
  memory.

See [Remote sources and caching](api-remote.md) for how to use them.

---

## Data type mapping

| FITS BITPIX | torch dtype | Notes |
|---|---|---|
| 8 (BYTE_IMG) | `uint8` | `int8` only with the signed-byte convention BZERO=-128 (XOR 0x80) |
| 16 | `int16` | Byte-swapped from big-endian |
| 32 | `int32` | Byte-swapped |
| 64 | `int64` | Byte-swapped; `uint64` with BZERO=2**63 |
| -32 | `float32` | IEEE 754, byte-swapped |
| -64 | `float64` | IEEE 754, byte-swapped |

Unsigned integers (BZERO=32768 for uint16, BZERO=2147483648 for uint32,
BZERO=2**63 for uint64) are
handled by applying the offset rather than promoting to a wider signed type.
This preserves the narrow dtype for GPU transfer.

The integer conventions (an unsigned `BZERO`, and `BZERO=-128` for signed
bytes) keep an integer dtype. Any other `BSCALE`/`BZERO`, or a `BLANK`, gives
`float32` for 8-bit, 16-bit and `float32` images and `float64` for 32-bit,
64-bit and `float64` images. Scaled pixels equal CFITSIO's bit for bit.

---

## Security

Files and URLs are untrusted input.

- **Names.** Native code opens local files and memory, never a URL, a pipe or
  standard input. `check_open_name` (`cpp_src/security.h`) refuses every name but
  a plain file name, optionally followed by an extension and an image section.
  There are no expressions in names, and a file called `stdin.fits` or
  `mem:x.fits` is just a file. Names that start or end with `|` are refused.
- **Writing.** A leading `!`, with which CFITSIO replaces an existing file, is
  refused with `ValueError` (CLI: exit 3); pass `overwrite=True` instead. Leading
  spaces are skipped, as CFITSIO skips them: `" x.fits"` reads, writes and edits
  `x.fits`. An edit of an existing file (`update_header`, `write_subset`,
  `append_rows`, ...) opens the name as a read does, where `!` has no meaning:
  `"!x.fits"` edits the file `!x.fits`.
- **Contents.** rawlight is written in Rust, and checks every offset, count and
  size from a file before it uses it. The C++ of torchfits does the same for
  table rows and heaps. A damaged file raises an exception, and never crashes,
  hangs, or takes memory that its size does not explain.
  `tests/test_damaged_files.py` holds crafted files,
  `tests/data/fuzz_regressions/` what fuzzing found, and
  `.github/workflows/fuzz-nightly.yml` looks for more.
- **URLs** pass the SSRF guard, see [Remote sources and caching](api-remote.md).

---

## Environment variables

This is the canonical list: other pages link here instead of repeating rows.
`tests/test_docs_integrity.py` checks that every `TORCHFITS_*` variable read
by `src/torchfits` (Python and `cpp_src`) is documented in one of the tables
below.

### User-facing

All settings are optional. Start with `TORCHFITS_CACHE_DIR` to select a disk,
`TORCHFITS_CACHE_MAX_BYTES` to cap its use, and `TORCHFITS_NUM_THREADS` to
share CPU cores with other work. The settings below cover deployment needs.
Set them before starting workers, so every process inherits the same policy.

| Variable | Default | Description |
|---|---|---|
| `TORCHFITS_CACHE_DIR` | `$XDG_CACHE_HOME/torchfits` or `~/.cache/torchfits` | Disk cache root (remotes + samples) |
| `TORCHFITS_REMOTE_CACHE` | `{CACHE_DIR}/remote` | HTTP/vos Dataset prefetch directory |
| `TORCHFITS_SAMPLE_CACHE` | `{CACHE_DIR}/samples` | Example/gallery sample downloads |
| `TORCHFITS_RANGE_CACHE` | `{CACHE_DIR}/ranges` | Byte-range cache of partial HTTP(S) reads: one sparse file per remote file and version, plus an index of the fetched ranges. Needs a filesystem with sparse files (otherwise reads download whole files) |
| `TORCHFITS_RANGE_CACHE_BYTES` | `268435456` (256 MiB) | Disk budget of the range cache; least-recently used entries are evicted after a read (never one in use). A single read larger than the budget still completes |
| `TORCHFITS_RANGE_CACHE_TTL` | `60` | Seconds a cached remote file's version (size, `ETag`, `Last-Modified`) is trusted before the next read re-validates it with one small request; `0` re-validates on every read. Every ranged fetch also carries `If-Range` |
| `TORCHFITS_HTTP_PARTIAL` | `1` | `0` turns partial HTTP(S) reads off: reads of an `http(s)://` URL download the whole file into the remote cache |
| `TORCHFITS_HTTP_RANGE_WORKERS` | `8` | Concurrent ranged GETs one partial read issues (keep-alive connections per host) |
| `TORCHFITS_HTTP_TIMEOUT` | `120` | HTTP(S) download / Range timeout in seconds, and how long a `vos:` / `vault:` transfer or node lookup may go without progress. Must be a positive, finite number; anything else (a typo like `30s`, or `0`, a negative, `nan`, `inf`) is ignored with a `UserWarning` naming the value and the fallback |
| `TORCHFITS_HTTP_AUTHORIZATION` | unset | Full `Authorization` header value for remotes (wins over `_TOKEN`) |
| `TORCHFITS_HTTP_TOKEN` | unset | Sent as `Authorization: Bearer <token>` when `_AUTHORIZATION` is unset |
| `TORCHFITS_LOCAL_CACHE` | auto-detected | Node-local fast cache tier for remote files. Unset: `$SLURM_TMPDIR/torchfits-cache`, the per-job `$TMPDIR` under PBS/LSF/SGE, or CANFAR `/scratch/torchfits-cache`, else none. A path forces one; `off` disables it (see [Remote sources and caching](api-remote.md)) |
| `TORCHFITS_CACHE_MAX_BYTES` | unset (no limit) | Size budget for each managed cache tier (`500G`, `2T`, or bytes); least recently used unpinned entries are evicted after each fetch |
| `TORCHFITS_OFFLINE` | unset | `1` serves remote files from the cache only: a miss raises `torchfits.cache.OfflineError` and nothing is fetched |
| `TORCHFITS_CACHE_VERIFY` | `1` | `0` skips the `DATASUM` check of fetched FITS files (the completeness walk always runs) |
| `TORCHFITS_ALLOW_PRIVATE_HOSTS` | unset | Test and benchmark opt-in: `1` lets the SSRF guard pass loopback, private and link-local addresses (a local fixture server or MinIO). Read on every request, warned about once, never on by default; do not set it in production |
| `TORCHFITS_CACHE_KEY_IGNORE_PARAMS` | unset | Comma-separated query parameters left out of remote cache keys besides the URL-signing ones (AWS, GCS, Azure SAS), which are always dropped so a re-signed URL hits. Any other parameter (`token=`, `id=`) may select the object and stays in the key unless named here |
| `TORCHFITS_LOCK_TIMEOUT` | `3600` | Seconds a process waits for a cache lock another process holds (a remote-cache entry being fetched, a range-cache index) before raising `TimeoutError` naming the lock file; `0` waits forever |
| `TORCHFITS_FETCH_RETRIES` | `3` | Retries after a transient fetch failure (dropped connection, timeout, 429, 5xx), with exponential backoff and jitter; a server `Retry-After` is honoured |
| `TORCHFITS_FSYNC` | unset | `1`, `true`, `yes`, or `on` makes every whole-file write durable: the new file is `fsync`ed before it is published and its directory after (see [Atomic writes](api-core-io.md#atomic-writes)); remote-cache and staged files are `fsync`ed before promotion too |

### Expert

Controls for profiling, resource limits, and filesystems. Cache validation
always runs. The shared-metadata interval can be set to `0` to revalidate
on every lookup. HDU offsets use a fixed three-second minimum file age to
protect readers on filesystems with coarse timestamps. Byte-swap thresholds
are internal constants. Use `mmap=` on reads of tables to select an I/O path, and
Python logging to diagnose scaling.

| Variable | Default | Description |
|---|---|---|
| `TORCHFITS_TABLE_BUFFERED` | `1` | `0`: read the rows of tables through rawlight's table functions, in one thread, and not from the file itself |
| `TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS` | `1000` | SharedReadMeta validation interval |
| `TORCHFITS_MAX_CACHED_FDS` | `32` | Images that stay open after a read, with a descriptor each. The one that was not used for the longest time is closed first, and earlier if they take more than 128 MiB of memory together. Every process has its own. `0` removes the limit on their number |
| `TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES` | `67108864` (64 MiB) | Process-wide budget for the HDU header offsets read-only handles learn (8 bytes per HDU, one table per path); a table that does not fit is not recorded. `0` disables the cache, so reaching HDU *n* always walks the *n*-1 headers before it |
| `TORCHFITS_BLOCK_CACHE_BYTES` | `67108864` (64 MiB) | Bytes of freed tensor storage the extension keeps for reuse. Storage of 1 MiB and more is mapped directly; when its last tensor dies it is kept, oldest dropped first, and the next tensor of about its size (at most a quarter smaller) reuses it, already faulted in. `0` unmaps every block when its tensor dies. Per process: a forked worker starts with none |
| `TORCHFITS_NUM_THREADS` | CPUs the process may use: affinity mask and cgroup CPU quota on Linux (capped at 64) | Worker threads for `libtorchfits_core`'s pool, which runs every native parallel decode (table columns, row filters, sign-bit XOR) and the tile decode/encode of compressed images. `torch.set_num_threads` does not size it; set this when the pool and PyTorch's intra-op threads would otherwise oversubscribe. Read once per process: in a worker forked after the parent read, use `torchfits.set_num_threads` |

### Debug / bench-only

Not for production use — they exist to reproduce bugs or force a code path
during benchmarking.

| Variable | Default | Description |
|---|---|---|
| `TORCHFITS_TEST_VLA_WIDEN_AT` | unset (2^31 - 1) | Test hook: a heap size in bytes below the `P` descriptor limit at which the row writers already widen `P` columns to `Q`, so small tables exercise the widening path |
| `TORCHFITS_EXAMPLE_FAST` | unset | `examples/` runner + sample-data helper: skip network downloads and fail fast, and bound the `example_megacam_cr_denoise.py` training run. `examples/test_examples.py` sets it for every example under CI and unconditionally for the denoise example; that runner also refuses to start under `PYTHONOPTIMIZE` |

### Build / docs / bench-only

Not part of the runtime env-var surface; only relevant when building the C++
extension, generating docs, or verifying wheels on CANFAR. Not enforced by
the docs-completeness test above. Benchmark variables belong to
torchfits-harness, not this repository.

- **CMake** (`-DTORCHFITS_...=` at build time): `TORCHFITS_PGO`,
  `TORCHFITS_FINITE_MATH_ONLY`, `TORCHFITS_COVERAGE`.
- **Docs build** (`scripts/build_docs_pages.sh`): `TORCHFITS_DOCS_OUT`,
  `TORCHFITS_DOCS_URL`.
- **CANFAR CUDA wheel check** (`scripts/verify_wheel_cuda_canfar.sh`):
  `TORCHFITS_CANFAR_CPU`, `TORCHFITS_CANFAR_IMAGE`,
  `TORCHFITS_CANFAR_MAX_WAIT_SECS`, `TORCHFITS_CANFAR_MEMORY`,
  `TORCHFITS_CANFAR_POLL_SECS`, `TORCHFITS_CU_FLAVORS`,
  `TORCHFITS_CUDA_VERIFY_STRICT`, `TORCHFITS_GIT_REF`, `TORCHFITS_GIT_URL`,
  `TORCHFITS_JOBS`, `TORCHFITS_LANES`, `TORCHFITS_WHEEL_URL`.

---

## C++ extension surface (`torchfits._C` & `torchfits._cpp`)

The native extension is internal. User-facing code should use `torchfits.read`,
`torchfits.table`, and `torchfits.open`. Within the package, `torchfits._cpp` is
the private stability boundary that wraps raw `torchfits._C` symbols with SSRF
path guards: `torchfits._cpp.__all__` lists what the package may use, and a new
native symbol stays out of it until it is needed.

### Type stub (`torchfits/_C.pyi`)

The wheel ships a type stub for the extension, so `mypy --strict` type-checks
the C++/Python boundary instead of typing it as `Any`. It is generated —
`nanobind.stubgen` derives the signatures from the live module, and
`scripts/gen_native_stub.py` supplies what introspection cannot know:

- return types of the tensor/array/dict-returning functions (the C++ side
  returns an `nb::object` holding a tensor adopted from a DLPack capsule,
  which stubgen can only render as `object`), and
- the occasional signature nanobind emits that is not legal Python.

```bash
pixi run gen-stub      # regenerate after changing the C++ bindings
pixi run check-stub    # fail if the committed stub is stale
```

`tests/test_native_stub.py` runs both halves of the contract in CI: the stub
must equal a fresh generation, and every *declared* return type is verified
against a real call, so a read that starts returning numpy where the stub
promises `torch.Tensor` fails the build.

## PyTorch version compatibility

The extension includes and links no libtorch, so it has no PyTorch C++ ABI to
match. It decodes into its own buffers (`native_tensor.h`) and hands each
result to `torch.utils.dlpack.from_dlpack` as a DLPack capsule (`native_py.h`,
zero copy), so importing it never loads torch. Device moves (`device="cuda"`,
`"mps"`) happen in Python with `Tensor.to`. One wheel therefore serves every
PyTorch from the supported floor (`torch>=2.12`) up, with no upper bound. `scripts/torch_support.json` records
the floor and the newest minor CI tests; `scripts/release_lane.py` renders the
floor into `pyproject.toml`, `pixi.toml` and the conda recipe.
