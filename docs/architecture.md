# Architecture

How `torchfits` is built: its layers, how it reads and writes images and
tables, what it caches, how it uses threads, and every environment variable.

---

## Layer structure

```mermaid
flowchart TB
  py["Python API<br/>torchfits.io · hdu · table · data"]
  eng["_io_engine · _table<br/>dispatch · edits · remote files · caches"]
  native["torchfits._native<br/>Rust, with bindings for Python"]
  fits["rust/fits · rust/image · rust/text<br/>headers · tables · writing · changes · statistics"]
  engine["rust/tiles<br/>images and their codecs"]
  base["bolide<br/>files · memory · threads · compression"]
  py --> eng --> native --> fits
  fits --> engine
  fits --> base
  engine --> base
```

- **Python** decides what a call means. `torchfits.io` holds the public read,
  write and header functions, and imports its data modules inside the functions
  that need them. `_io_engine/` and `_table/` do the rest: images, tables,
  HDU edits, atomic writes, partial remote reads and the in-process caches.
- **Rust** does the work on the files. The crates in `rust/` hold the rules of the
  FITS format, and what CFITSIO does where the format leaves a choice. They are
  compiled into the module `torchfits._native`. Its functions take the name of a
  file, read or write without the GIL, and return arrays that PyTorch, NumPy and
  Arrow take over without a copy.
- **[bolide](https://github.com/astroai/bolide)** is the part that knows nothing of
  FITS: files that stay open and are watched for changes, new files that replace old
  ones as a whole, memory, threads, the exchange of arrays, and DEFLATE and BZIP2. It is
  a library of its own in Rust, because readers of other formats need the same, and is
  compiled into the module too.

`torchfits._native` contains no CFITSIO, needs no zlib, bzip2 or libcurl from the
system, and does not link libtorch
(see [PyTorch version compatibility](#pytorch-version-compatibility)).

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

The Arrow path creates no Python tensor at all: native code decodes the columns, with
their null masks and texts, into the layout of Arrow, and `pyarrow` takes that
memory over without a copy (`__arrow_c_array__`).

---

## Images

### Reading

Every image is read in one way, whatever its codec, type, scaling or size:

```mermaid
flowchart LR
  file["a file, or its bytes in memory"] --> open["the HDU<br/>type and shape"]
  open --> tensor["a new array"]
  tensor --> read["the engine<br/>fills it on several threads"]
```

The engine takes any box, or many boxes of one size, and writes values (scaled,
with NaN for missing pixels) or the numbers that the file stores into memory
that the caller owns. Whole images, cutouts (`read_subset`, `read_cutouts`,
`open_subset_reader`) and batches are the same call with other boxes. Only the
tiles that a box touches are read, and only the part of a tile that is needed is
decoded. Pixels equal those of CFITSIO bit for bit.

- The tensor owns its memory, and changing it never touches the file.
- The numbers of a plain image are copied from a mapping of the file when that is
  faster: from the second read on, and at once when a read takes 4 MB or more.
  Compressed tiles are always read.
- On Linux, a large part of a file that is not in memory is read past the page cache
  (`O_DIRECT`) if it would not stay in memory anyway, or if the disk is faster than the
  page cache. Large new files are written like that where the disk is faster. See
  [Performance](performance.md).
- An open image may be used by all threads at once, without a lock.
- An open image learns where decoding can start inside its tiles, so later
  cutouts from the same tile are much faster than the first ones. That is why
  the files that were read last stay open, if they did not change for three seconds before, and until they change.
- A file that is packed as a whole (`.fits.gz`, `.fits.bz2`) is unpacked into
  memory first, and read from there.
- With `device=`, the finished tensor moves in one transfer.

### Writing

`write`, `write_tensor`, HDU edits and `torchfits compress` hand the header and
the pixels to native code, which swaps the bytes of plain images, and quantizes and
compresses the tiles of compressed ones, on several threads. The tiles are stored in
their order, so a file has the same bytes for any number of threads.

Whole files are written under a temporary name and renamed when they are
complete (see [Atomic writes](api-core-io.md#atomic-writes)).

---

## Tables

### Reading binary tables

| Path | Used for |
|---|---|
| Pieces of rows | Columns of fixed width. The row window is split into pieces of 256 KiB of whole rows, and each thread reads a piece and gathers all requested columns out of it. The pieces of a file that is packed as a whole come from memory |
| Mapped rows | The same when the requested columns take at most a quarter of each row: the pieces are parts of a mapping. The result is a copy, never a view |
| Heap | Variable-length columns |

`TSCALn` and `TZEROn` are applied while the numbers are converted.

**Variable-length columns** come out as flat values and `int64` offsets.
Every descriptor is checked against the heap, and arrays that lie near each other
in the heap are read at once. Arrow builds its `ListArray` from the result without copying, `read_torch`
splits it into views of one storage, and a device gets one transfer.

### ASCII tables

The row window is read once, and each field is converted from its text. 64-bit integers are parsed exactly, where CFITSIO sums their digits in
a double. A field is null when its text, blanks aside, is the text of `TNULLn`
(FITS 4.0, section 7.2.2). It reads as NaN in a column of floats, and as the
smallest number of the type in one of integers, which `table.read` and `where=`
turn into nulls. Writing takes the same rule back: a null
cell gets the `TNULLn` text.

`TBCOLn` can put the fields into any order, with bytes between them, and even two fields
into the same bytes. So a column that is dropped takes only the bytes with it that no
other column has, and new rows get blanks where no field is.

### Filtered reads (`where=`)

`torchfits.where` parses the predicate, and native code evaluates it: piece by piece on the
columns that it names, with the three answers of SQL (a comparison with a null is
neither true nor false). Then only the matching rows are gathered. Python helps only
where a text has to be decoded in another encoding than ASCII before it is compared.

### Writing and changing rows

Columns of fixed width are packed into rows and written ~1 MiB at a time, the
others column by column. A variable-length column gets 64-bit descriptors (`Q`)
when its heap passes 2^31 - 1 bytes. A new table picks them up front. When rows
that are added need them, `append_rows`, `insert_rows` and `update_rows` widen
the column in a copy of the file and publish that, because a crash in the middle
would leave the table broken.

### Tile-compressed tables

Tables can be compressed as well (`ZTABLE`, as `fpack -table` writes them).

- **Reading** expands only the row tiles and columns that a read needs, in memory,
  and gathers the rows out of them like those of an uncompressed table, under the
  header that `funpack` restores. So every column convention behaves the same. Every
  descriptor, length and size is checked against the heap and the declared shape. What
  has been expanded stays with the open file, as described
  [below](#files-that-stay-open).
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
| Native | `files` in `bolide-base` | The files that stay open, with what is known about each |

`clear_file_cache()` clears what is in the process, `clear_all_caches()` also
what is on disk, and `get_cache_performance()` counts hits. See
[Cache Utilities](api-core-io.md#cache-utilities).

### Files that stay open

It takes longer to open a file, and to find out where everything is in it, than to
read a few pixels or rows. So the files that were read last stay open, up to
`TORCHFITS_MAX_CACHED_FDS` of them, and any number of threads use one at the same
time. What is known about a file belongs to the open file: where its HDUs are, their
headers, the columns of its tables, and the places inside compressed tiles from which
decoding can start. When a process with several threads has opened its first files, it
makes room for more of them in the background, because Linux would make a read wait for
that. For about 20 ms, not all files that are read stay open.

What was unpacked stays with an open file too, as soon as that pays off: the tiles of a
compressed table, once a read has taken some of their rows, or has unpacked the same
tile a second time, and rows of a compressed image, once small cutouts have taken as
many pixels as these rows have. All of it together takes up to 256 MiB in a process, or
what `TORCHFITS_UNPACKED_CACHE_BYTES` says.

Each read asks the file system first which version of the file the name leads to
(device, inode, size, mtime and ctime), and an open file is used only if it has that
version. So a change by another program is seen at the next read, and a write in this
process closes the file besides.

A file stays open only if it did not change for three seconds before, because a file
system with coarse time stamps could give two versions the same ones. On servers (NFS,
Ceph and others), where another computer may give a file its times, that is a minute. On FUSE and FAT,
which have no true ctime, and after the clock went backwards, no file stays open. Not
covered: a clock that went backwards before the process started, on a file system with
coarse time stamps; a server whose clock is far behind; and a single `write()` that is
still going on after that time.

Each call returns one version of a file as a whole, also when another program replaces
the file at that moment or writes into it: an image with its header, a list of HDUs,
many cutouts, a table with its units, and an item of a dataset with its `ivar` and
`mask`. What takes more than one read is watched (`_io_engine/one_version.py`), and done
again from the beginning if the file has changed meanwhile. If it keeps changing for two
seconds, that raises `FileChangedError`.

Some results come out in parts, and nobody can take back those that somebody has
already:

- `table.scan`, `table.scan_torch`, `table.reader`, streams of a table, and the
  `chunks()` of an image begin again if the file changes before the first part. After
  it, they go on with their table if only the name of its file leads to another one now,
  and raise `FileChangedError` if another program has written into the file.
- `FitsTableDataset(lazy=True)` counts its rows first, and raises that error if the file
  has changed when it reads them. Each worker of a `DataLoader` that streams a table opens
  it by itself, so workers can begin with two versions if the file changes at that moment.
- `torchfits.open` reads all headers at once, and the pixels and rows of an HDU when they
  are asked for. If another program has given that HDU another header meanwhile, reading
  it raises the error, and the other HDUs can still be read.
- `open_subset_reader()` keeps the file that it has opened, also if its name leads to
  another one now, and sees what another program writes into it. The datasets of images
  look at the name again for each item or batch. Each cutout is of one version, but a loop
  or an epoch over a file that changes meanwhile can give the pixels of both, without an
  error.

Changes that this process makes with torchfits are known to it. A scan goes on after them
with the new values, unless rows were inserted or deleted, and so does an open file. The
HDUs of an open file stay the same ones if others in front of them are inserted or
deleted. One that is deleted or replaced raises `FileChangedError` when more of it is
read, and so do all of them if the whole file is written again. So
`hdul.write(path, overwrite=True)` can put the HDUs in another order into their own file,
and reads all of them first. A second open file of the same name goes on with the HDUs
that were written again as they are. A change by torchfits does not hide one that another
program has made before or after it. A child after a fork notices what its parent changes,
as if it was another program.

The times of the file tell what has changed, and some ways of writing do not always
show there, so nobody can notice them:

- changes in memory to which a program has mapped the file, such as `mode="update"` of
  Astropy with `memmap`;
- writes with `O_DIRECT` over old bytes;
- on macOS and Windows, a long write over old bytes until it ends.

A program that changes files in one of these ways while others read them has to write a
new file and give it the old name, as torchfits does with `overwrite=True`.

A mapping of your own, such as `numpy.memmap`, ends the process with SIGBUS if another
program makes the file shorter. torchfits reads the file again then, or raises an error.

---

## Threads

**The GIL is released** while native code reads, decodes, compresses or writes.
Writers convert the Python payload first, and keep references to the arrays.

**Reads** share nothing that they would have to wait for, also when several threads
use the same open file.

**Changes.** Functions that change a file (`append_rows`, `update_header`,
`write_subset`, `insert_hdu`, ...) wait for each other when they get the same
file (`one_change_at_a_time` in `_io_engine/_file_ops.py`): two changes of one
file at the same time would undo each other. Changes of other files go on
at the same time. Processes that change one file wait for each other, too: whoever
changes it locks it, and so does whoever makes a copy that takes its place
(`_file_ops.locked`).

**Forks.** A child has only the thread that forked, and a lock that another thread held
at that moment would stay locked in it for ever. So every lock of the library can be
opened by a child that finds it locked (`lock` in `bolide-base`), or the fork waits
until the other thread has released it (`_posix.hold_over_fork` in Python), or the child
gives an object a new one (`_posix.new_locks_in_child`). A child can read and write
whatever the other threads did. It begins without open images and with a pool of its own.
A fork also waits until no other thread loads a module of
torchfits, PyTorch, NumPy, Arrow or obstore, because Python never frees the lock of a
half-loaded module in a child. It waits for a minute at the most, and then goes on
without that. A thread that begins to load one between that wait and the fork is
forgotten in the child, which loads the module from the beginning. Lock files of the cache that are open at that moment do not stay open in
the child (`_sources/base.py`). All of this is one pair of hooks (`_posix._Forks`),
because Python runs a hook that is registered while a fork waits only after that fork.
`_posix` imports `logging` and `concurrent.futures` so that their hooks are there first.
Otherwise a fork would hold their locks while it waits for a thread that needs them.
An open `HDUList`, a `SubsetReader` and an open image can be used in the child, also if
another thread was just using them. A new file belongs to the process that writes it: a
child leaves the unfinished file as it is, however it lets go of the writer, and cannot
close it (`_file_ops.only_in_process`).

**One number of threads.** One pool of threads (`pool` in `bolide-base`) works on
images, tables, batches of files, and whatever else is split. PyTorch's pool is not
used, and `torch.set_num_threads` has no influence:

- `TORCHFITS_NUM_THREADS` sets the size of the pool. The default is the CPUs that
  the process may use.
- `torchfits.set_num_threads(n)`, or `-j N` on the command line, caps how many
  threads one call may use.
- In a `DataLoader` worker, a call may use the worker's share of the CPUs, at
  least one, unless one of the two above says otherwise.

The calling thread works too, so a call inside another one cannot wait for workers
that the outer one owns. Work that is too small runs on the calling thread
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
  standard input. It refuses every name but a plain file name, optionally followed by
  an extension and an image section (`rust/fits/src/names.rs`).
  There are no expressions in names, and a file called `stdin.fits` or
  `mem:x.fits` is just a file. Names that start or end with `|` are refused.
- **Writing.** A leading `!`, with which CFITSIO replaces an existing file, is
  refused with `ValueError` (CLI: exit 3); pass `overwrite=True` instead. Leading
  spaces are skipped, as CFITSIO skips them: `" x.fits"` reads, writes and edits
  `x.fits`. An edit of an existing file (`update_header`, `write_subset`,
  `append_rows`, ...) opens the name as a read does, where `!` has no meaning:
  `"!x.fits"` edits the file `!x.fits`.
- **Contents.** Native code is written in Rust, and checks every offset, count and
  size from a file before it uses it. A damaged file raises an exception, and never crashes,
  hangs, or takes memory that its size does not explain.
  `tests/test_damaged_files.py` holds crafted files,
  `tests/data/fuzz_regressions/` and `rust/fuzz/corpus/` what fuzzing found, and
  `.github/workflows/fuzz-nightly.yml` looks for more.
- **URLs** pass the SSRF guard, see [Remote sources and caching](api-remote.md).

---

## Environment variables

This is the canonical list: other pages link here instead of repeating rows.
`tests/test_docs_integrity.py` checks that every `TORCHFITS_*` variable read
by `src/torchfits` is documented in one of the tables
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
| `TORCHFITS_RANGE_CACHE` | `{CACHE_DIR}/ranges` | Byte-range cache of partial HTTP(S) reads: one sparse file per remote file and version, plus an index of the fetched ranges. Needs a filesystem with sparse files (otherwise reads download whole files). In a folder of another user, each user has an own one: `ranges/{uid}`, `ranges-{uid}`, or `ranges` in the node-local tier, the first that can be written |
| `TORCHFITS_RANGE_CACHE_BYTES` | `268435456` (256 MiB) | Disk budget of the range cache; least-recently used entries are evicted after a read (never one in use), and only files with names that torchfits gave. A single read larger than the budget still completes: the rows of a table then come [in parts](api-remote.md#archives-without-a-download), unless this variable and `TORCHFITS_CACHE_MAX_BYTES` are not set and the rows take less than a tenth of what is free on the disk. So they do if they would take more than half of the room on the disk. Several processes together can exceed it for ten seconds, because each looks only then at what the others have added |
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
always runs. Use Python logging to diagnose scaling.

| Variable | Default | Description |
|---|---|---|
| `TORCHFITS_MAX_CACHED_FDS` | `256`, or a quarter of the descriptors that the process may have if that is less | Files that stay open after a read, with a descriptor each. The one that was not used for the longest time is closed first, and earlier if what is known about them takes more than 128 MiB of memory together. When almost all places are taken, a new file of less than 1 MiB stays open only for a moment, unless it is read again soon: so a pass over thousands of small files does not close those that are read again and again. Every process has its own. `0` removes the limit on their number |
| `TORCHFITS_BLOCK_CACHE_BYTES` | `268435456` (256 MiB) | Bytes of freed tensor storage that are kept for reuse. Storage of 256 KiB and more is kept when its last tensor dies, for at most ten seconds, and the next tensor of about its size reuses it, which saves the system the work of handing out empty pages. Without a value of your own, storage in large pages that has no room there waits as well on Linux. That can be up to an eighth of the free memory, or up to half of it for a single tensor, and the system can take it back when it needs it. `0` gives all storage back at once. Per process: a forked worker starts with none |
| `TORCHFITS_UNPACKED_CACHE_BYTES` | `268435456` (256 MiB) | Bytes of unpacked rows and tiles that stay in memory for the next reads of compressed images and tables ([Files that stay open](#files-that-stay-open)). What was not used for the longest time goes first. `0` keeps nothing. Every process has its own, so set less when many `DataLoader` workers cut from large compressed images |
| `TORCHFITS_NUM_THREADS` | CPUs the process may use: affinity mask and cgroup CPU quota on Linux (capped at 64) | Threads of the pool that decodes and encodes images and tables. `torch.set_num_threads` does not size it; set this when the pool and PyTorch's intra-op threads would otherwise oversubscribe. Read once per process: in a worker forked after the parent read, use `torchfits.set_num_threads` |

### Debug / bench-only

Not for production use — they exist to reproduce bugs or force a code path
during benchmarking.

| Variable | Default | Description |
|---|---|---|
| `TORCHFITS_TEST_VLA_WIDEN_AT` | unset (2^31 - 1) | Test hook: a heap size in bytes below the `P` descriptor limit at which the row writers already widen `P` columns to `Q`, so small tables exercise the widening path |
| `TORCHFITS_EXAMPLE_FAST` | unset | `examples/` runner + sample-data helper: skip network downloads and fail fast, and bound the `example_megacam_cr_denoise.py` training run. `examples/test_examples.py` sets it for every example under CI and unconditionally for the denoise example; that runner also refuses to start under `PYTHONOPTIMIZE` |

### Build / docs / bench-only

Not part of the runtime env-var surface; only relevant when generating docs or
verifying wheels on CANFAR. Not enforced by
the docs-completeness test above. Benchmark variables belong to
torchfits-harness, not this repository.

- **Docs build** (`scripts/build_docs_pages.sh`): `TORCHFITS_DOCS_OUT`,
  `TORCHFITS_DOCS_URL`.
- **CANFAR CUDA wheel check** (`scripts/verify_wheel_cuda_canfar.sh`):
  `TORCHFITS_CANFAR_CPU`, `TORCHFITS_CANFAR_IMAGE`,
  `TORCHFITS_CANFAR_MAX_WAIT_SECS`, `TORCHFITS_CANFAR_MEMORY`,
  `TORCHFITS_CANFAR_POLL_SECS`, `TORCHFITS_CU_FLAVORS`,
  `TORCHFITS_CUDA_VERIFY_STRICT`, `TORCHFITS_GIT_REF`, `TORCHFITS_GIT_URL`,
  `TORCHFITS_JOBS`, `TORCHFITS_LANES`, `TORCHFITS_WHEEL_URL`.

---

## The native module

`torchfits._native` is internal, and its functions can change in every version.
User-facing code should use `torchfits.read`, `torchfits.table`, and `torchfits.open`.
`src/torchfits/_native.pyi` describes its functions, and `mypy --strict` checks the calls
of the Python part against it.

## PyTorch version compatibility

The native module links no libtorch, so it has no PyTorch C++ ABI to match. It decodes
into its own buffers, and each result goes to `torch.utils.dlpack.from_dlpack` as a
DLPack capsule (zero copy), so importing the module never loads torch. Device moves
(`device="cuda"`, `"mps"`) happen in Python with `Tensor.to`. One wheel therefore serves every
PyTorch from the supported floor (`torch>=2.12`) up, with no upper bound. `scripts/torch_support.json` records
the floor and the newest minor CI tests; `scripts/release_lane.py` renders the
floor into `pyproject.toml`, `pixi.toml` and the conda recipe.
