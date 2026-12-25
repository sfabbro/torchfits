# Architecture

Internal architecture and design of `torchfits` — covering C++/Python layering, I/O paths, memory-mapping, cache hierarchy, and the multi-threaded execution model.

---

## Layer structure

```mermaid
flowchart TB
  py["Python API<br/>read / table.read / Dataset"]
  eng["_io_engine<br/>dispatch · cache · pipeline"]
  ext["torchfits._core · torchfits._C<br/>nanobind extensions"]
  cfitsio["Vendored CFITSIO"]
  raw["Raw fd pread / mmap"]
  py --> eng --> ext
  ext --> cfitsio
  ext --> raw
```

`torchfits.io` holds the public read, write and header functions and owns
`read()` dispatch: HDU-type routing, the mmap policy, and the small-read fast
path that replays a plan an identical earlier read resolved. It imports its
data modules inside the functions that need them. `_io_engine/` (36 modules)
does the rest: the read pipeline, image, subset and table readers, writes and
HDU edits, checksums, the in-process caches, and partial remote reads. Both
call into two nanobind extensions, built by scikit-build-core against the
CPython stable ABI: `torchfits._core` for path-based metadata (through
`_core_api`) and `torchfits._C` for data. Both sit over `libtorchfits_core`,
which links the vendored CFITSIO statically, and none of them links libtorch
(see [PyTorch version compatibility](#pytorch-version-compatibility)).

---

## The torch boundary

**PyTorch is loaded at exactly one boundary: the first call whose documented
return type is a `torch.Tensor`, or that takes `device=`.** Nothing before it.

The rule exists because the cost of violating it is invisible to an
operation-level benchmark: a header peek reads a 2880-byte block in
microseconds, while importing the Python tensor runtime costs about a second.
The first tensor result imports `torch.utils.dlpack` to adopt the decoded
buffer. `tests/test_package_isolation.py` and `tests/test_cli_startup.py` pin
the boundary.

| Entry point | Loads torch | Why |
|---|---|---|
| `read` / `read_tensor` / `read_hdus` / `read_subset` / `read_batch` | yes | returns tensors; also `device=` |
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
the native reader exports each decoded column as a read-only buffer (a
capsule-owned native tensor behind a minimal buffer-protocol type), and
`pyarrow` wraps that memory with `Array.from_buffers`. Clean numeric and
fixed-width byte columns therefore go buffer → Arrow with no `bytearray` copy
and no NumPy hop; TNULL masks, unsigned widening, string decoding and bit
packing still go through NumPy.

The native stack is two modules over one shared library, and neither links
libtorch:

```mermaid
flowchart TB
  py["torchfits.io / torchfits.hdu / torchfits.table"]
  meta["torchfits._core<br/>metadata bindings"]
  tensor["torchfits._C<br/>tensor bindings"]
  core["libtorchfits_core<br/>CFITSIO + SharedReadMeta + inspection + pool"]
  cfitsio["Vendored CFITSIO"]
  py -->|metadata path| meta
  py -->|tensor path| tensor
  meta --> core
  tensor --> core
  core --> cfitsio
```

`libtorchfits_core` is a single shared library rather than sources linked into
both modules, for three reasons:

1. **CFITSIO carries process-wide state.** Its error stack and internal buffers
   are global, so two statically linked copies would let a status code produced
   by one be resolved by the other. The core links the *whole* CFITSIO archive
   (`-force_load` / `--whole-archive`) and `_C` resolves every `fits_*` symbol
   against it; `src/torchfits/cpp_src/check_core_link.cmake` fails the build if
   any of them is left unbound.
2. **`SharedReadMeta` and the handle registry must be one instance.** Two caches
   would both return correct answers and quietly disagree after a file is
   rewritten. `tests/test_core_library.py` asserts a single registry.
3. **No native target may link libtorch** (see
   [PyTorch version compatibility](#pytorch-version-compatibility)): a
   configure-time guard refuses a Torch target, the test suite reads the
   library's own dependency list with `otool -L` / `ldd`, and the release
   validator rejects a wheel whose binaries name a libtorch library.

The core carries a build-id constant stamped into the library, into `_core`,
and into `_C`; a mismatched pair is rejected with an `ImportError` at the
boundary instead of misreading data.

---

## Image read paths

Three distinct paths, selected automatically:

```mermaid
flowchart LR
  call["read_tensor / read"] --> decide{"uncompressed,<br/>raw or unsigned?"}
  decide -->|yes| raw["raw fast path<br/>pread or mmap + byte-swap"]
  decide -->|no| cfitsio["CFITSIO fallback<br/>fits_read_img"]
  raw --> tensor["torch.Tensor"]
  cfitsio --> tensor
```

### 1. Raw fast path (uncompressed images)

Used for every uncompressed image whose pixels need at most a byte swap
and an unsigned offset: `pread` into the tensor by default (`mmap="auto"`
or `False`), a mapping of the file with `mmap=True`. Float images under
2 MiB, read on one thread, or with `BSCALE`/`BZERO` go to CFITSIO instead,
which needs no scale or compression lookup first (a data loader's small
stamps would pay for one).

1. Open raw fd (`O_RDONLY | O_CLOEXEC`)
2. Call `fits_get_hduaddrll` to get the data offset within the file
3. Copy the data region into a freshly allocated tensor — CFITSIO is
   **not** used for pixel reads: one `pread`, or from 2 MiB up 512 KiB
   pieces spread over the core thread pool (the copies, the new tensor's
   page faults and the conversions then run in parallel); with `mmap=True`
   a page-aligned `mmap()`
4. Byte-swap (SIMD) and add an unsigned `BZERO` offset (2^15, 2^31 or
   2^63): each pool piece while it is still in cache, otherwise one pass
5. For a non-CPU `device=`, move the finished tensor in one host-to-device
   transfer
6. Return the tensor. It owns its memory: no mapping stays alive, and
   mutating it never touches the file

This path bypasses `fits_read_img` entirely. The performance advantage comes
from avoiding CFITSIO's per-row overhead and enabling parallel byte-swapping.

### 2. Signed-byte path

Special case for `BYTE_IMG` with `BSCALE=1`, `BZERO=-128` and no `BLANK`
(the signed-byte convention). The bytes take the raw fast path's `pread`
whatever `mmap=` says, and `xor_sign_bit_u8` flips the top bit of each one
(XOR `0x80`), each pool piece while it is still in cache. Flipping the top
bit is the same as adding `BZERO` to the stored unsigned byte, so the tensor
is `int8` without an arithmetic pass. `read_subset` applies the same XOR to
the bytes it copies.

### 3. CFITSIO fallback

Used when:

- Image is compressed (`fits_is_compressed_image` returns true)
- The name ends in an extension or an image section (`file.fits[2]`,
  `file.fits[1:100,1:200]`); a `[` in a directory name does not count
- A float image under 2 MiB, read on one thread, or with `BSCALE`/`BZERO`
  (see above)
- An integer image scaled other than by an unsigned or signed-byte `BZERO`,
  under 2 MiB or read on one thread (see below)
- The raw read cannot be used or fails: a `.gz` file (CFITSIO decompresses
  it into memory), an image whose `PCOUNT` puts parameters before its
  pixels, no descriptor, a short file
- `read_subset` on a compressed image

Calls `fits_read_img` in 128 MB chunks for large images. For compressed
images, CFITSIO handles decompression internally.

A scaled integer image (`BSCALE`/`BZERO`, or a `BLANK` read as NaN) of
2 MiB or more of stored pixels, uncompressed, is read in pieces on the core
thread pool instead (`read_scaled_image_pieces`): each thread `pread`s a
piece and converts it with the routines `fits_read_img` itself calls
(`fffi2r4` and its siblings), with the HDU's own scale, zero and null value,
so the pixels are bit for bit CFITSIO's.

---

## Table read paths

### Buffered row path

Serves every fixed-width binary-table projection (full rows, a few columns, or
a single column). For a plain local file the row window is split into ~128 KiB
tiles of whole rows; each pool thread `pread`s a tile into its own
cache-resident scratch and gathers every requested column out of it. Without a
raw fd (compressed or borrowed inputs) it reads whole rows with
`fits_read_tblbytes` a chunk at a time instead. Controlled by
`TORCHFITS_TABLE_BUFFERED`.

### ASCII-table rows

Every column of an ASCII table is read by `read_ascii_columns`
(`table_reader_ascii.cpp`). The row window is read once (`pread` on a raw
fd, else `fits_read_tblbytes`, 8 MiB of rows at a time;
`TORCHFITS_TABLE_BUFFERED=0` takes `fits_read_tblbytes`) and each field is
converted from its text: 16- and 32-bit integer and floating-point fields
with CFITSIO's own ASCII converters, the ones `fits_read_col` applies, and
64-bit integer fields (`I10` and wider) by an exact parse, because CFITSIO's
converter sums the digits in a double. `TSCAL`/`TZERO` are a plain linear
map on an ASCII field (no unsigned convention); `ensure_column_scale`
leaves an ASCII column's `TNULLn` alone.

The same file owns the null rule (FITS 4.0 section 7.2.2). In an integer
field whose `TNULLn` is an integer of the field's dtype, the fields holding
that integer are null and keep it. Under any other `TNULLn` a field is null
when its text, blanks aside, is the `TNULLn`'s: it is blanked before the
conversion and reads as NaN in a floating-point column and as the dtype's
minimum in an integer one. The reader returns each column's null flags, and
`read_columns` writes NaN into them once `TSCAL`/`TZERO` made a column
float. `fits_schema.decoded_tnull` gives the Python side the same values, so
`table.read`, `table.scan` and `where=` read the null fields as nulls.
CFITSIO's own test, a prefix compare with the first 17 characters of the
`TNULLn`, is not used.

Writes take the same rule back (`ascii_null_write.h`). The Python side
(`_write_helpers._ascii_null_cells`) finds a column's null cells (NaN,
masked or Arrow nulls, and the values a null field reads as), picks a
`TNULLn` for an integer column that has none, refuses what cannot be
written, and hands the writer a `float64` payload with NaN at each null.
`write_table_hdu` and the row writes (`table_ops.cpp`) write the values,
then overwrite each null cell's field with the `TNULLn` text, left-justified
and blank-padded (`fits_write_tblbytes`), as `fits_write_col_null` lays it
out. CFITSIO alone would format the NaN as the text `nan`, which no reader
parses back.

### Column-by-column path

Uses `fits_read_col` per binary-table column. Handles VLA, BIT and complex
columns with type-specific dispatch, and every column when
`TORCHFITS_TABLE_BUFFERED=0`.

### Variable-length (VLA) columns

`read_vla_column_flat` reads a row window's descriptors from the row bytes
(`fits_read_tblbytes`, a chunk of rows at a time), validates every cell
against the heap extent, then reads the heap in coalesced runs (rows whose
cells lie within 64 KiB of each other, up to 16 MiB per read; a larger cell
is read in place) with `ffmbyt` + `ffgbyt`, the same call on local, gzip,
memory and remote handles. Each run splits into rows by their own
descriptors (any order, shared or overlapping cells) with a vectorised byte
swap. The column comes out as flat values + int64 offsets: Arrow builds its
`ListArray` from them without copying, `read_torch` gets row views from one
`split` of the values (one storage, no per-row export), and a non-CPU
`device=` moves the values once and splits them on the device. 'P' and 'Q'
descriptors decode alike.

### mmap table path

Opens raw fd, mmaps the file, uses `fits_get_hduaddrll` for the data offset,
then does parallel byte-swapping on the mmap region. Uses
`posix_madvise(POSIX_MADV_SEQUENTIAL)`. Creates tensor copies (not views).
Activated when `mmap=True` and the table layout permits it.

### Filtered read (`where=`)

- **`table.read_torch(..., where=)`:** simple compare / `BETWEEN` / `AND` only.
  Evaluated one row window (about 64 MB of rows) at a time, keeping only
  matching rows. With mmap on, `_read_where_native` sends each window to the
  native mmap-filtered scan (`read_fits_table_filtered`) when
  `_native_where_filters` (with TNULL exclusion) accepts the predicate and the
  outputs, plus one rule of the torch dialect: an integer literal on a float
  column is pushed down only when the column type holds it exactly (torch
  rounds it once, the scan through float64). Otherwise -- `mmap=False`,
  compressed or remote files, scaled/logical/VLA columns -- each window is
  read and masked in torch; VLA outputs are read as flat values + offsets and
  only the matching rows are split out. Unsupported expressions raise
  `ValueError`.
- **`table.read` / `table.scan` / `table.scan_torch` (`where=`):** full
  dialect. When `choose_where_read_plan` selects pushdown (readable header, no
  VLA in the projection, and `backend="cpp"` or `backend="auto"` with
  `mmap=True`) and the predicate is a conjunction of numeric comparisons the
  native scan supports (`_native_where_filters`), the C++ mmap-filtered scan
  runs over the requested row window -- the whole `row_slice=`, or each
  `scan` / `scan_torch` batch window -- and gathers only the selected rows.
  Arrow reads take them as torch-free raw buffers
  (`read_fits_table_filtered_raw`) converted like an unfiltered raw read;
  `scan_torch` takes tensors. TNULL exclusion is pushed down as an extra
  `!= TNULL` comparison. Everything else is Arrow filtering after a wider read;
  the torch mask path for `mmap=False` runs only when torch is already
  imported, so an Arrow-only `where=` read stays torch-free.

`read_columns_mmap_filtered` (C++ Arrow/mmap path) implements row filtering
in-process:

1. mmap the file
2. Pre-byte-swap filter target values to match raw FITS bytes
3. Scan the rows of the requested window (one sequential pass)
4. For EQ/NE on integers: compare raw bytes directly (zero bswap per row)
5. For GT/LT/GE/LE: byte-swap per row then compare

The SQL-like `where=` string is parsed in Python (`torchfits.where`,
implemented in `_where.py`) into an expression tree. For both entry points
above, `_native_where_filters` lowers a predicate the native scan supports to
the `(column, operator, value)` triples it takes.

---

## Caching

Caches sit in three places:

| Layer | Where | Role |
|---|---|---|
| Disk downloads | `torchfits.cache` | On-disk remote and sample roots, clearing, and statistics |
| Python I/O metadata | engine caches (via `clear_file_cache`) | Path-keyed header / meta / data LRU |
| Shared metadata (C++) | native extension | Per-path image / scale / HDU-name metadata shared across private CFITSIO opens |

Header and metadata probes go through `torchfits._core` and do not load
PyTorch. `torchfits.open()` lists HDUs and reads headers through the same core;
the torch-linked reader is opened lazily when an HDU first touches its data.

The two Python modules are layers, not rival caches:

- `torchfits.cache` (`src/torchfits/cache.py`) is the public, torch-free
  façade. It owns only the disk layer: where downloads and samples live
  (`TORCHFITS_CACHE_DIR`, `TORCHFITS_REMOTE_CACHE`, `TORCHFITS_SAMPLE_CACHE`)
  and how they are removed. The remote downloader takes its directory from
  here. `clear_cache()` and `get_cache_stats()` delegate the in-process part
  to the engine.
- The engine caches (`src/torchfits/_io_engine/caches.py`) hold every piece
  of in-process state: cached read results (keyed on the exact version --
  device, inode, size, mtime, ctime -- of the file the read handle opened, and
  served only while the path still names that version), header/meta and
  HDU-type LRUs validated against the file's size, mtime and inode, the open-`HDUList`
  registry that mutations close before writing, and the counters behind
  `get_cache_performance()`. `clear_file_cache(...)` clears them and the
  native shared metadata; `invalidate_path_caches(path)` drops one file's
  entries after every write.

So `torchfits.cache.clear_cache()` is `clear_file_cache()` (in-process
only), `clear_all_caches()` (or `clear_cache(disk=True)`) is that plus the
disk layer, and `torchfits.cache.get_cache_stats()` returns the same
counters as `get_cache_performance()`. There is no shared pool of open FITS
handles for any of them to drain. `clear_all_caches()` removes `cache_root()`;
override directories outside it are never removed wholesale. See
[Cache Utilities](api-core-io.md#cache-utilities).

Native in-process tiers:

### L0 — Per-Read `fitsfile*` (Thread Safety)

Concurrent reads **do not** share `fitsfile*` handles across threads. Each image,
table, cutout, or header resolution opens a private handle (`fits_open_diskfile`
/ `fits_open_file`) and closes it when the call (or owning `FITSFile` /
`TableReader`) finishes. This guarantees safe multi-threading across multi-worker
DataLoaders and concurrent reads without lock contention.

### L1 — SharedReadMeta

Per-path shared metadata: image_info, compressed status, scale info, HDU name
resolution, raw fd, and the HDU header offsets a read-only handle learned
(seeded into the next private handle so reaching HDU *n* is one seek instead
of a walk over the *n*-1 headers before it). Keyed by the canonical
(`realpath()`) file, so every spelling of a path shares one entry; what a name
resolves to is remembered for the same validation interval as the `stat()`
snapshot (a retargeted symlink is noticed when the interval runs out, an
in-process write at once), so a cached probe costs a hash lookup rather than a
`readlink()` per path component (a first sight of a name is resolved through
`/proc/self/fd` on Linux, three syscalls at any depth). Validated via `stat()`
of the whole file version (device, inode, size, mtime, ctime). The window only
bounds how stale a probe answered *without* opening the file can be: every
per-HDU entry (image shape, compression, BSCALE/BZERO, EXTNAME index, table
probes) describes the one version the entry holds, a reader that opened a
handle uses an entry only when its descriptor's `fstat()` is that version, and
it publishes only under that version. A handle that opened another version (a
rewrite inside the window, a replace a writer has published but not yet
invalidated) re-reads its parameters from the handle and, when the path names
the version it opened, moves the entry over to it; raw `pread`/`mmap` go
through the handle's own descriptor. So the order of a writer's publish and
its invalidation does not matter to readers. The small-read fast path in
`torchfits.io.read`, when it replays an EXTNAME, checks that the native read vouches for the generation the
name was resolved under (`last_read_generation`). The HDU
offsets are tied to the exact file version they were read from (device, inode,
size, mtime and ctime of the file the handle opened: `fstat()` of the
descriptor CFITSIO reads through, or with an environment CFITSIO a `stat()` of
the path before and after the open) rather than to the validation window: a handle is
only seeded from offsets recorded for its own version, and a handle only
records them if the path still names that version when it closes and no
in-process writer invalidated the path meanwhile. (With the descriptor
accessor the version is read once, at close, and must have been settled at the
moment of the open; a handle that never reaches a third HDU pays no extra
syscall.) A version is recorded only
once its file version is at least three seconds old, so a rewrite within the
filesystem's timestamp granularity cannot keep its ctime; a file younger than
that is read with the plain header walk. Files on FUSE mounts (sshfs and
others report ctime = mtime, so `rsync --inplace -t` can restore a version)
and on FAT/exFAT (no ctime, 2 s mtime) are never cached, and a backwards
wall-clock step (an NTP step or a manual date change, seen as `CLOCK_REALTIME`
falling more than 1 s behind `CLOCK_BOOTTIME`) turns the cache off for the rest
of the process. Not covered: a backwards clock step that happened before the
process started, on a filesystem with coarse (1–2 s) timestamps; other
filesystems that do not maintain ctime (some network filesystems); a network
filesystem whose server clock runs behind the client by more than the age
threshold; and a single `write()` (or a shared mapping) still modifying the
file longer than that threshold while it is opened. Set `TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES=0` to turn the offset cache off. Lives in a global map protected
by per-entry mutexes. Safe to share across threads — maps are mutex-guarded,
and the shared raw `fd` is only used with `pread` (offset-explicit). Avoids
repeated header probing for hot files without sharing CFITSIO CHDU state.

| Env var | Default | Description |
|---|---|---|
| `TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS` | `1000` | Validation interval |
| `TORCHFITS_MAX_CACHED_FDS` | `32` | Raw descriptors kept open across reads (LRU); `0` keeps one per path, which is unbounded |
| `TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES` | `67108864` | Process-wide budget for learned HDU offsets (8 bytes per HDU); `0` disables the offset cache |

### L2 — Thread-local metadata

`static thread_local` `LocalHduMeta` map in `read_full_cached`, keyed by
`(meta_uid, hdu)`. Eliminates cross-thread mutex contention in hot loops.
An LRU of at most 4096 entries per thread: a new key evicts the least
recently used one.

---

## Threading model

### GIL release

Every major I/O operation (`read_full`, `read_fits_table`,
`read_fits_table_filtered`, `read_hdus_batch`) releases the GIL during the
CFITSIO/raw-fd call and re-acquires before returning to Python. Safe for
multi-worker DataLoader usage. Writers (`write_fits_file`,
`write_fits_file_compressed_images`, `write_fits_table`, the table mutation
bindings, `TableStreamWriter`) convert the Python payload with the GIL held,
keep owning references to the arrays, and run CFITSIO's create/write/close
without it; header cards are written with the GIL. A `FITSFile` write holds
the handle's I/O lock across that release, so Python-side callers take the
lock with `lock_io_holding_gil()`, which never waits for it with the GIL held.

```mermaid
flowchart LR
  remote["Source: HTTP(S), vos, s3/gs/az, shared FS"] --> shared["Shared tier<br/>TORCHFITS_CACHE_DIR/remote"]
  shared --> localtier["Node-local tier<br/>SLURM_TMPDIR, /scratch"]
  localtier --> worker["DataLoader worker"]
  shared -.->|no local tier| worker
  worker --> train["Train step"]
  local["Local paths"] --> worker
```

Every fetch goes through one byte-source interface (`torchfits._sources`:
`stat()` for the version, `read_range()`, and a resumable `download()`) with
implementations for HTTP(S), VOSpace, object stores (`obstore`, optional) and
filesystems. The cache store (`torchfits._cache_store`) owns the layout, the
per-entry lock, completeness and `DATASUM` checks, atomic promotion, retries,
the node-local and shared tiers, the size budget and offline mode;
`data/remote.py` keeps the per-process prefetch pool on top of it, and
`torchfits.stage()` drives it in parallel. Small objects (1 MiB or less)
take a split path in both: a transfer thread fetches the body into memory
under the entry lock (`Source.fetch_small`), and one thread -- the stage
caller, or the prefetch committer -- validates, promotes and records it, so
the per-file filesystem work of many small files runs on one thread instead
of contending across dozens. See
[Remote sources and caching](api-remote.md).

Decoded cache entries (`torchfits._decoded`) are derived from a raw entry or
a local file and live beside it as ordinary cache entries (lock, sidecar,
atomic promotion, budget, LRU), keyed by the source's cache key and stamped
with the version they were derived from. The `fits` layout is written at the
byte level: untouched HDUs are copied, each tile-compressed image is read
once with `raw_scale=True` (the native parallel tile decoder) and written
back big-endian under a header translated from the compressed one. The
`blocks` layout writes, per image HDU, the tensor `read()` returns as a
page-aligned native-endian array with a CRC-32 per row band and a JSON index
at the end; readers `mmap` it copy-on-write (`torch.frombuffer`, zero copy)
or `pread` it into pinned memory, so the hot path is page cache → (pinned)
host tensor → device with no decode, scaling or byte swap. This file layout
is what a 2.0 GPU-direct (`cuFile`) reader will consume: arrays are
contiguous at 4 KiB (2 MiB for large ones) offsets with their shapes and
checksums in the index. A dataset resolves an item's entry once per process
and re-checks it on later reads with two `stat` calls (the entry and the file
it was derived from). Workers forked from a process with prefetch threads
start with fresh in-process entry locks (`os.register_at_fork`); the
cross-process `flock` still makes one process per node derive an entry.

HTTP(S), vos/vault and object-store paths on Dataset classes download into
the remote cache (`TORCHFITS_CACHE_DIR` / `TORCHFITS_REMOTE_CACHE`, or
`cache_dir=` on the Dataset). Remote-capable datasets materialize URLs in the configured cache on
access; `FitsCutoutDataset` prefers HTTP Range cutouts instead. Short forms
`vos:<user>/...` and `vault:<user>/...` normalize to
`vos://cadc.nrc.ca~vault/<user>/...` via the optional `vos` client.

Reads of an HTTP(S) URL are partial (`_io_engine/remote_partial.py`): the
planner walks the headers by Range requests (as far as the HDU read, or all
of them for a count or a name), works out the bytes the read
needs (an HDU's data unit, a window's image rows, the tiles a window of a
tile-compressed image intersects and their heap spans, a table's row window
narrowed to the projected columns plus their heap cells), and fetches them
into the byte-range cache (`_io_engine/range_cache.py`): one sparse local
file per remote file and version, plus an index of the ranges it holds.
CFITSIO and the native table reader then read that sparse file like any
local file, so results match a full download bit for bit. Fetches are
coalesced, chunked and run on a bounded thread pool over keep-alive
connections pinned by the SSRF guard (`_io_engine/range_fetch.py`, whose
`RangeSource` -- `key`, `stat()`, `read_range()` -- is the seam another
transport plugs into); `If-Range` and the stored size/`ETag`/`Last-Modified`
keep bytes of two versions apart. To save round trips, a whole-HDU read
of the primary HDU (or of HDU 1 behind an empty primary) opens with an
open-ended Range request and reads on from it, and the last header hop of a
whole-extension read reads ahead by the previous extension's size. An entry
checked within `TORCHFITS_RANGE_CACHE_TTL` serves a warm read with no
request at all. gzip-wrapped files and servers without
Range support fall back to a download of the whole file into the remote cache
(`remote_partial.whole_file`), as does
`TORCHFITS_HTTP_PARTIAL=0`. Dataset classes still stage whole files. Native
code opens local files only. Auth:
`TORCHFITS_HTTP_AUTHORIZATION` or `TORCHFITS_HTTP_TOKEN`. Credentials in the
URL (`user:pass@host`) are not supported and raise `HttpBlockedError`; an `@`
in the path or the query is fine.

### Batch image reads

`read_images_batch` reads the first file on the calling thread. If that read
took longer than creating a thread, the other files go to a pool of at most
one thread per CPU the process may use, each taking every *k*-th file (strided
dispatch); otherwise they are read in order on the calling thread. Each read
opens its own `FITSFile`, and the first failing file, in input order, raises.

### Parallel byte-swapping

Table column decoding and the sign-bit XOR for signed-byte images run on
`libtorchfits_core`'s own thread pool (`core/parallel.cpp`); the extension does
not use PyTorch's intra-op pool. Column decodes split a range the way
`at::parallel_for` did -- at most one chunk per pool thread, each at least one
grain (`native::parallel_for` in `native_tensor.h`). Work smaller than one grain
runs inline on the calling thread. Otherwise the caller claims chunks alongside
the workers (so a nested `parallel_for` on the calling thread cannot deadlock
on workers the outer call owns, and a slow or late worker just takes fewer
chunks), and idle workers poll for about 2 ms before sleeping, so the
one-call-per-column pattern of a table decode, and the scan-then-gather of a
filtered read, do not pay a thread wake-up per call (on a busy shared host a
wake-up costs more than the work). The XOR parallel branch starts at 256 KiB and uses 1 MiB chunks.
`TORCHFITS_NUM_THREADS` sizes the core pool; `torch.set_num_threads` does not
affect it. `torchfits.set_num_threads(n)` (`n >= 1`) caps how many of its
threads one call may use at run time by calling
`torchfits._core.set_thread_limit(n)`, where `0` removes the cap. The CLI's
`-j N` sets the same limit, and `-j 0` sets it to the CPUs the process may
use.

### Tile-compressed images

CFITSIO decodes and encodes the tiles of one compressed HDU one after another,
and a `fitsfile*` cannot be shared between threads. `core/tile_parallel.cpp`
spreads both directions over the core pool without changing a pixel or a byte:

- **Reads** (`read`, the read cache, `raw_scale=True`, `read_subset`,
  `open_subset_reader`, HDU objects) split the requested box into bands of
  whole tiles along its slowest axis that spans more than one pixel, so each
  band is one contiguous slice of the output. Each band is decoded by
  `fits_read_subset` on a read-only *sibling* handle: a second open of the
  same file, used only when its descriptor has the same file version (device,
  inode, size, mtime, ctime) as the caller's handle, seeded with the caller's
  HDU offsets and moved to the same HDU with the same pixel scaling. Every
  pixel is therefore produced by the same CFITSIO code as a serial read,
  including ZBLANK/NaN handling, dithered unquantization and lossless tiles.
  A band that gets no sibling (the path now names another file, a non-disk
  driver) is decoded on the caller's handle after the others.
- **Writes** (`write(compress=...)`, `write_tensor`, HDU edits, `torchfits
  compress`) run the compute half of CFITSIO's `imcomp_compress_tile`
  (quantization with the tile-indexed dither offset, NaN to ZBLANK, the codec)
  on pool threads and store the compressed tiles strictly in tile order on the
  caller's handle, so the heap layout and output are byte-identical to the
  serial write. Tile 1 runs first on the live handle, where a clock- or
  data-derived `ZDITHER0` is chosen and recorded as in a serial write; the other
  tiles read a private copy of the settled compression parameters. This path
  mirrors CFITSIO 4.7.0 and is compiled only against the vendored CFITSIO;
  BZIP2 and NOCOMPRESS stay serial.

A request fans out only when it decodes or encodes at least 64 Ki pixels and
spans two or more tile bands; smaller reads, single-tile reads and calls made
from a pool thread stay on the calling thread.
`_core.set_tile_parallel_min_pixels()` and `_core.tile_parallel_stats()`
exist for tests and benchmarks. On a 4-core host, full reads and large cutouts
of RICE / GZIP / PLIO images run 2.5-3.5x faster and compressed writes
2-3.5x. HCOMPRESS tiles are coded concurrently too, since the patched coder
keeps its state per call (see "Vendored CFITSIO patches"): a 4096x4096
`int16` HCOMPRESS read takes 120 ms and a write 90 ms. In a `DataLoader`
worker, torchfits' datasets cap the pool at that worker's share of the CPUs
(the CPUs the process may use divided by `num_workers`, at least one), as
PyTorch runs its workers on one intra-op thread: the workers are the
parallelism. Every public read applies the share, so a dataset of your own
gets it too. An explicit `TORCHFITS_NUM_THREADS`, or a cap set with
`torchfits.set_num_threads`, is left alone; other worker pools can call
`set_num_threads` in their initializer so the workers do not each fan out
over every core.

### Tile-compressed tables

A tile-compressed table (`ZTABLE`, `fpack -table`) is not decoded by CFITSIO:
`fits_uncompress_table` expands the whole table in one thread and trusts every
length in the file (an oversized gzip stream reallocs a pointer into the
middle of its tile buffer), and `fits_compress_table` labels complex columns
`GZIP_2` without shuffling them, so funpack cannot expand its own output.
`cpp_src/ztable.cpp` implements the layout itself, with the same codecs
(zlib, and CFITSIO's `fits_rdecomp*` / `fits_rcomp*` for `RICE_1`):

- **Reads** go through `_table/ztable.py`: every table entry point (and
  `torchfits.read`, `TableHDURef`, the datasets, the CLI) first turns a
  `(path, hdu)` naming a compressed table into a *decoded copy* -- an
  uncompressed FITS file with the table at the same HDU index behind empty
  placeholder HDUs, under the header `funpack` restores -- and then runs the
  ordinary reader on it, so every column convention behaves as for the
  uncompressed table. `ztable_decode` expands only the row tiles the read's
  window touches and the columns it projects (plus its `where=` columns): the
  compressed blocks are read serially through CFITSIO, decoded per (tile,
  column) on the core pool into calloc'd tile buffers and written with
  `pwrite` (holes elsewhere, so a window or a projection of a large table
  costs its own tiles; `ENOSPC` is an error, never a `SIGBUS`). Every
  descriptor, length and decoded size is checked against the heap and the
  declared geometry, and a header whose geometry no codec ratio explains is
  refused before anything is allocated. Copies are cached per file version
  (16 entries / 4 GiB, least recently used dropped first; datasets pin
  theirs) and removed at exit. Remote partial reads fetch a compressed HDU
  whole.
- **Writes** (`table.write(compress=)`, `table.writer(compress=)`,
  `torchfits compress --table`) write the uncompressed table first, then
  `ztable_encode` compresses it into a new file whose other HDUs are copied
  byte for byte: tiles are read a batch at a time (about 256 MB), each (tile,
  column) block is transposed, shuffled and compressed on the pool, and the
  blocks are stored in tile order. `decompress` is the byte-exact inverse.

On a 4-core host a 1 M-row, 59 MB catalog compresses in about 0.35 s
(`fpack -table`: 0.85 s, same output size) and expands in 0.11 s (`funpack`:
0.3 s).

### Handle / metadata thread safety

Each concurrent read owns a private `fitsfile*`. `SharedReadMeta` uses a
per-entry `std::shared_mutex`. Thread-local `LocalHduMeta` avoids cross-thread
contention on hot image metadata.

---

## CFITSIO function mapping

### File open/close

`fits_open_diskfile`, `fits_open_file` (names that end in an extension or an
image section), `fits_create_file`, `fits_close_file`

### HDU navigation

`fits_movabs_hdu`, `fits_movnam_hdu`, `fits_get_hdu_num`,
`fits_get_num_hdus`, `fits_get_hdu_type`

### Image I/O

`fits_get_img_paramll`, `fits_get_img_dim`, `fits_get_img_size`,
`fits_get_img_type`, `fits_get_img_equivtype`,
`fits_read_img`, `fits_read_pixll`, `fits_read_subset`,
`fits_create_img`, `fits_write_img` (int8 only), `ffmbyt` + `ffpbyt`
(uncompressed image data, big-endian in ~1 MiB chunks)

### Table I/O

`fits_get_num_rows`, `fits_get_num_cols`, `fits_get_coltype`,
`fits_read_col`, `fits_read_tblbytes`,
`fits_create_tbl`, `fits_write_col` (VLA, bit and converted columns),
`fits_write_tblbytes` (fixed-width columns, row-packed in ~1 MiB chunks)

Variable-length columns get 64-bit `Q` descriptors when the heap passes
2^31 - 1 bytes: `write_table_hdu` knows the whole heap and picks `Q` up
front; the row writers (stream batches, appends) widen an existing `P` table
before the write that would overflow it, the way `fits_insert_col` makes
room (`ffiblk` + `ffshft` of the heap, rows rewritten back to front with
16-byte descriptors, `TFORMn` / `NAXIS1` updated, header re-parsed). That
rewrite is not crash-safe, so it only runs on a file nothing else depends on
yet: the stream writer's temp file, or, for `append_rows` / `insert_rows` /
`update_rows`, a temp copy. The native mutators return `False` without
touching the file when the payload needs widening (`widen_in_place=False`);
`_table/mutation.py` (`_commit_rows`) then copies the file, repeats the call
on the copy with widening allowed and publishes it with
`_atomic_replace_target`. `TORCHFITS_TEST_VLA_WIDEN_AT=<bytes>` lowers the
2^31 - 1 threshold, a test hook that makes small tables take this path.

### Header I/O

`fits_get_hdrspace`, `fits_read_keyn`, `fits_read_key`,
`fits_update_key`, `fits_write_history`, `fits_write_comment`,
`fits_hdr2str`

### Compression

`fits_is_compressed_image`, `fits_set_compression_type`, `fits_set_tile_dim`

### Checksums

`ffpcks` (write), `ffvcks` (verify)

### Metadata / mmap support

`fits_get_hduaddrll` — data offset for raw fd reads,
`fits_set_bscale`, `fits_free_memory`

### CFITSIO iterators and row selectors

CFITSIO's iterator (`fits_iterate_data`) streams chunks into a C callback for
whole-image / whole-table scans. torchfits needs **random-access** cutouts
(`fits_read_subset`), full-plane tensors for PyTorch, and Arrow/table filters
with its own chunking (`table.scan`). Prefer extending `fits_read_subset` /
open-once `SubsetReader` for cutout work, and the table scanners for catalogs.
For **uncompressed 2D** images, `SubsetReader` maps the data segment once and
copies cutouts with endian swap (CFITSIO remains the path for compressed /
scaled / nD).

`fits_calculator` / `fits_select_rows` / `fits_find_first_row` are unused:
torchfits implements its own `where=` grammar and filtering so projection +
gather land directly in tensors/Arrow buffers.

Vendored CFITSIO is pinned in `extern/VERSIONS.txt` (**4.7.0**); wheels,
source builds, and conda packages all compile the same sha256-pinned,
patched CFITSIO, so behavior is identical across install channels.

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
bytes) are applied by torchfits' own SIMD code and keep an integer dtype. Any
other `BSCALE`/`BZERO`, or a `BLANK`, gives `float32` for 8-bit, 16-bit and
`float32` images and `float64` for 32-bit, 64-bit and `float64` images,
converted by CFITSIO's own routines (`fits_read_img`, or its `fffi2r4`-family
converters on the core pool; see the CFITSIO fallback above), so scaled
pixels are bit for bit CFITSIO's. Table `TSCALn`/`TZEROn` are applied by
torchfits' own code after the read.

---

## Security

Native code opens local files and memory, never a URL, standard input or
another CFITSIO driver: `check_open_name` (`cpp_src/security.h`) refuses every
name but a plain file name, optionally followed by an extension and an image
section, before CFITSIO sees it, and `as_file_name` keeps CFITSIO from taking
a file called `stdin.fits` or `mem:x.fits` for something else. CFITSIO's
expression parser is not reachable from a name.

Filenames starting or ending with `|` (pipe character) are rejected to
prevent CFITSIO command execution via shell pipes. Every writer, library or
CLI, rejects a leading `!` (CFITSIO clobber syntax) with `ValueError` (CLI:
exit 3) in `atomic_write_target`; pass `overwrite=True` instead. Leading
spaces are skipped, as CFITSIO skips them: `" x.fits"` reads, writes and
edits `x.fits`.

An edit of an existing file (`update_header`, `write_checksums`,
`write_subset`, `insert_hdu` / `replace_hdu` / `delete_hdu`, the table
mutations, `table.writer(append=True)`) opens its name as CFITSIO opens a
file to edit, where `!` has no meaning: `"!x.fits"` edits the file named
`!x.fits`.

### Vendored CFITSIO patches

`extern/vendor.sh` applies the 43 `extern/patches/<tag>-*.patch` files to the
pinned CFITSIO in file-name order. Each header says what the patch fixes and
either names the upstream `develop` commit it backports or says it is a
torchfits fix, with its drafted report in `extern/patches/UPSTREAM.md`. The
vendor stamp hashes every patch, so a tree vendored before a patch changed is
re-vendored (git checkout) or refused by the build.

**Backports of upstream commits** (dropped with the first CFITSIO release
that carries them): `copy-image-section-naxis` and `getcol-ndim` (images with
more than 9 axes), `getcols-vla-strings` (variable-length string bounds),
`getkey-tfields` (ASCII tables with `TFIELDS` above 999), `group-grplc-length`
(`GRPLCn` length), `hdecompress-input-bounds` and `ricecomp-input-bounds`
(truncated or corrupt `HCOMPRESS_1` and `RICE_1` tiles), and `iraffits-bounds`
(IRAF `.imh` header and pixel-size bounds).

**torchfits fixes for untrusted files**, which now raise `RuntimeError` (or
`OSError` from header-only calls) instead of crashing or hanging the process:

- tile decoding: `zcompress-truncated-input` (a truncated `GZIP_1`/`GZIP_2`
  tile looped forever), `znaxis-zero-tiles` (`ZNAXISn = 0` divided by zero on
  open), `zdither0-range` (a `ZDITHER0` near `INT32_MAX` read before the
  dither table);
- tile encoding: `hcompress-bounds` (the `HCOMPRESS_1` encoder wrote past its
  tile buffer), `hcompress-bufsize` (a buffer large enough for lossless
  `HCOMPRESS_1` of full-range noise), `plio-cbuf` (the `PLIO_1` buffer),
  `quantize-tile-extrema` and `quantize-tile-ngood` (absolute quantization
  of huge or all-null tiles, and the good-pixel count those depend on);
- headers: `image-naxis-cache` (`NAXIS` above 99), `getkey-naxes-status` (a
  non-integer `NAXIS1`/`NAXIS2` left `TFIELDS` uninitialised);
- the IRAF `.imh` converter CFITSIO runs for names such as `x.imh[0]`:
  `iraffits-header-limits` (long paths, long headers) and
  `iraffits-terminate-card` (an unterminated card copy);
- the `http://` driver: `http-redirect-host` (redirects that leave the host),
  `http-userinfo-authority` (`@` in the path or query), `http-header-recbuf`
  (responses without a status line).

`tests/test_cfitsio_backports.py` holds the crafted inputs, and
`tests/data/fuzz_regressions/` the fuzz finds.

**Reads:** `partial-final-record` reads a read-only file that ends inside a
2880-byte record, such as a copy cut inside the fill after its last data
unit. CFITSIO's I/O buffers load whole records, so a read of fewer than
three records near the end of such a file failed with `READ_ERROR`, while a
larger read of the same bytes succeeded. A read that needs a byte past the
end of the file still fails.
`read-error-record` stops serving a record whose read failed: CFITSIO kept
it as loaded, so a read retried after the error returned whatever the buffer
held without an error, and a write into the record wrote those bytes over it.

**Writes:** `flush-write-error` makes `ffflsh()` report a failed system
flush. The disk driver writes through `fwrite()`, so a full disk or a
file-size limit usually surfaces only at the flush, whose result was ignored:
closing the file reported success with its last blocks never written.
`write-failure-position` makes the access after a failed write of a modified
buffer seek: CFITSIO counted the record as written, so the next read or write
went where the failed write began. `write-partial-final-record` edits a file
that ends inside a record as `partial-final-record` reads one: CFITSIO had
loaded that record with a read that failed, and appended records after it
out of place. `insert-block-failure` leaves a header's layout alone when it
cannot grow: CFITSIO moved the data unit's address even when moving the
blocks failed, and the close wrote the end of the header over the data.

**Threads.** These make CFITSIO safe to call from several threads at once,
which the tile-parallel paths and multi-threaded data loaders do:

- `hcompress-reentrant`, `hdecompress-reentrant`: the `HCOMPRESS_1` encoder
  and decoder kept their bit-stream state in file-scope statics and held the
  global CFITSIO lock for a whole tile; the state is now per call and the
  lock is gone, so HCOMPRESS tiles are coded concurrently. Output bytes and
  pixels are unchanged (a differential check of the two coders over 17k
  random tiles, all scales, smoothing on and off, found no difference);
- `randoms-publish`: the dither random-number table was published before it
  was filled, so a thread starting to (de)quantize while another initialised
  it could use zeros;
- `pthread-status`: the `FFLOCK` macro stored every lock result in a shared
  global, a data race on every locked call;
- `file-close-lock`: the disk driver released a handle-table slot outside the
  lock that concurrent opens scan the table under;
- `mem-close-lock`: the same for the memory driver (memory, `mem://` and
  gzip files), whose gzip-writing close also read the slot's file pointer
  after releasing the slot;
- `thread-safe-lazy-init`: the "initialised" flag, the stream driver number
  and the decimal-point cache, computed on first use and read without the
  lock, are published with release/acquire atomics;
- `drvrfile-outfile-tls`: an `in.fits(out.fits)` copy request is kept per
  thread, so a plain open on another thread cannot consume it;
- `net-address-alignment`: network opens resolve hosts with `getaddrinfo()`
  instead of the non-reentrant `gethostbyname()`.

`tests/cpp/test_cfitsio_open_close_threads.cpp` (concurrent first opens,
opens, creates and closes) and `tests/cpp/test_tile_parallel_threads.cpp`
are the ThreadSanitizer harnesses for these: built with CFITSIO compiled
with `-fsanitize=thread`, they report 956 and 376 races without the patches
and none with them.

**Decoding speed:** `ricecomp-word-decode` makes the `RICE_1` decoders
read the bit stream a 64-bit word at a time instead of a byte at a time, with
one count-leading-zeros per code instead of a table lookup per byte. Noisy
tiles decode 1.5-1.7x as fast on x86_64 and 1.8-2x on aarch64 (GCC and Clang
builds; other compilers keep CFITSIO's decoders). The last bytes of a tile,
long codes and corrupt FS codes take a checked path that never reads past the
tile. On every stream, valid or corrupt, the decoders return the same status,
queue the same messages and write the same pixels as CFITSIO's:
`tests/cpp/test_rice_decode_reference.cpp` compares them on about 250k
streams.

**Build and API:** `bzip2` enables `BZIP2_1` tile compression (and fixes its
buffer size for float images and its unchecked tile length), `niobuf-guards`
lets the build set `NIOBUF` and `MINDIRECT`, and `diskfile-fd` adds
`fits_get_diskfile_fd()`, which ties cached metadata to the open file's
version.

**Performance:** `readonly-read-ahead` (torchfits-only) reads read-only disk
files on file systems that prefer large I/O (`st_blksize` above 8 KiB) with
`pread` through four read-ahead windows per handle, instead of through stdio,
whose buffer glibc caps at 8 KiB. Each window follows one sequential stream,
sized as the kernel's on-demand read-ahead sizes its own (`mm/readahead.c`):
a miss opens four times the request (16 KiB for a FITS record) and a stream
read on past its end grows four-fold, then two-fold, up to the file system's
block (at most 4 MiB). A compressed-image decode interleaves the tile table,
the heap and headers, which a single stdio buffer turned into about one
`read()` per tile (narval, 2026-12-13: 13,500 per HSC coadd through stdio,
78 through the windows). The windows are private to a handle, so
`fits_set_diskfile_read_ranges()` tells a handle the byte ranges it reads
next and a window stops at their end: `tile_parallel.cpp` gives each band of
a parallel decode its rows of the tile table and its tiles' heap bytes, and
each serial image read its HDU's data, so the windows read no more bytes
than stdio. `fits_set_read_block_policy()` (and `TORCHFITS_READ_BLOCK`)
choose stdio or force a block; local file systems keep stdio, and a build
against an environment CFITSIO has no windows.

`src/torchfits/cpp_src/core/tile_parallel.cpp` mirrors CFITSIO 4.7.0's
`imcomp_compress_tile()` and re-declares CFITSIO internals, so a CFITSIO
update re-checks it along with the patch set.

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
are internal constants. Use `mmap=` on reads to select an I/O path and Python
logging to diagnose scaling.

| Variable | Default | Description |
|---|---|---|
| `TORCHFITS_TABLE_BUFFERED` | `1` | Enable buffered row reads for fixed-width table columns |
| `TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS` | `1000` | SharedReadMeta validation interval |
| `TORCHFITS_MAX_CACHED_FDS` | `32` | Raw descriptors SharedReadMeta keeps open across reads, LRU-evicted. The table is per-process, so an unbounded cache starves every other library in it (measured: 90 reads at `RLIMIT_NOFILE=64` left 64/64 descriptors held and 199/200 further opens failing with EMFILE). `0` restores unbounded retention |
| `TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES` | `67108864` (64 MiB) | Process-wide budget for the HDU header offsets read-only handles learn (8 bytes per HDU, one table per path); a table that does not fit is not recorded. `0` disables the cache, so reaching HDU *n* always walks the *n*-1 headers before it |
| `TORCHFITS_BLOCK_CACHE_BYTES` | `67108864` (64 MiB) | Bytes of freed tensor storage the extension keeps for reuse. Storage of 1 MiB and more is mapped directly; when its last tensor dies it is kept, oldest dropped first, and the next tensor of about its size (at most a quarter smaller) reuses it, already faulted in. `0` unmaps every block when its tensor dies. Per process: a forked worker starts with none |
| `TORCHFITS_NETWORK_FS` | detected (`statfs`, once per device) | `1` (or `true`, `yes`, `on`): read cutouts (`read_subset`, `open_subset_reader`) with concurrent preads, as on a network file system (CephFS, NFS, SMB, Lustre, GPFS, BeeGFS, PanFS, AFS, 9p, FUSE), on every file system; `0` (or `false`, `no`, `off`): through a memory mapping everywhere |
| `TORCHFITS_NUM_THREADS` | CPUs the process may use: affinity mask and cgroup CPU quota on Linux (capped at 64) | Worker threads for `libtorchfits_core`'s pool, which runs every native parallel decode (table columns, row filters, sign-bit XOR) and the tile decode/encode of compressed images. `torch.set_num_threads` does not size it; set this when the pool and PyTorch's intra-op threads would otherwise oversubscribe. Read once per process: in a worker forked after the parent read, use `torchfits.set_num_threads` |
| `TORCHFITS_READ_BLOCK` | from `st_blksize` (read-ahead windows when it exceeds 8 KiB, at most 4 MiB) | How read-only disk files are read, for files opened afterwards. On a file system that prefers large I/O (Lustre, CephFS, NFS) CFITSIO's reads go through `pread` read-ahead windows that grow from 16 KiB to that block instead of stdio's 8 KiB buffer (vendored patch `cfitsio-4.7.0-readonly-read-ahead`). Each open read-only handle holds up to four windows, each at most that block. `0` or `off`: stdio for every file; a byte count: force that block (rounded down to a power of two) on every file system |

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
  `TORCHFITS_FINITE_MATH_ONLY`, `TORCHFITS_USE_VENDORED_CFITSIO`,
  `TORCHFITS_AUTO_VENDOR_DEPS`, `TORCHFITS_USE_BZIP2`, `TORCHFITS_NIOBUF`,
  `TORCHFITS_MINDIRECT`, `TORCHFITS_COVERAGE`.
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
path guards — new native symbols remain private until promoted to
`torchfits._cpp.__all__`. The class and function lists below are that
`__all__`, grouped by role.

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

### Classes

| Class | Purpose |
|---|---|
| `FITSFile` | RAII wrapper around `fitsfile*`. Holds per-handle scale/compressed/image_info caches, raw fd, shared metadata. |
| `SubsetReader` | Reusable RAII reader for repeated cutout access from a single file. |
| `HDUInfo` | Struct: HDU index, type string, header as a list of `(key, value, comment)` triples (repeatable HISTORY/COMMENT cards are not collapsed). |
| `TableReader` | Column-oriented reader with mmap, buffered, and filtered paths. |

### Image functions

`read_full` (2 overloads: a path or a `FITSFile`), `read_full_cached`,
`read_full_nocache`, `read_full_unmapped_raw`, `read_full_raw` (2 overloads),
`read_full_raw_with_scale`,
`read_images_batch`, `read_hdus_batch`

### Header and metadata functions

`read_header`, `read_header_string`, `read_header_dict`,
`resolve_hdu_name_cached`, `get_num_hdus`, `get_hdu_type`, `read_keys`,
`read_colnames`, `read_nrows`, `read_num_hdus`, `read_shape`, `read_hdu_type`,
`read_table_info`

### Table functions

`read_fits_table` (2 overloads), `read_fits_table_from_handle`,
`read_fits_table_rows`, `read_fits_table_rows_from_handle`,
`read_fits_table_rows_numpy`, `read_fits_table_rows_numpy_from_handle`,
`read_fits_table_filtered`,
`write_fits_table`, `append_fits_table_rows`, `insert_fits_table_rows`,
`update_fits_table_rows`, `update_fits_table_rows_mmap`,
`rename_fits_table_columns`, `drop_fits_table_columns`,
`delete_fits_table_rows`

### Write functions

`write_fits_file`, `write_fits_file_compressed_images`,
`write_hdu_checksums`, `verify_hdu_checksums`, `write_hdu_header_cards`,
`delete_hdu_header_key`

### Cache functions

`clear_shared_read_meta_cache`

### Utilities

`open_and_read_headers`, `open_fits_file`

---

## PyTorch version compatibility

The extension includes and links no libtorch, so it has no PyTorch C++ ABI to
match. It decodes into its own buffers (`native_tensor.h`) and hands each
result to `torch.utils.dlpack.from_dlpack` as a DLPack capsule (`native_py.h`,
zero copy), so importing it never loads torch. Device moves (`device="cuda"`,
`"mps"`) happen in Python with `Tensor.to`. One wheel therefore serves every
PyTorch from the supported floor (`torch>=2.12`) up, with no upper bound. `scripts/torch_support.json` records
the floor and the newest minor CI tests; `scripts/release_lane.py` renders the
floor into `pyproject.toml`, `pixi.toml` and the conda recipe.
