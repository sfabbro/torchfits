# Remote sources and caching

torchfits reads FITS files from HTTP(S) archives, VOSpace, object stores
(S3 and S3-compatible endpoints such as MinIO, Ceph or CANFAR/Arbutus object
storage, Google Cloud Storage, Azure Blob) and shared filesystems (`$PROJECT`,
Lustre, GPFS, CephFS, CANFAR `/arc`). Datasets fetch remote files into a disk
cache on first use; `torchfits.stage()` fetches a whole working set to fast
node-local storage before training starts.

| Source | Written as | Backend | Credentials |
|---|---|---|---|
| HTTP(S) | `https://host/path.fits` | torchfits' own client (SSRF-guarded) | `TORCHFITS_HTTP_AUTHORIZATION` / `TORCHFITS_HTTP_TOKEN`, or a presigned URL |
| VOSpace | `vos:user/path.fits`, `vault:path.fits`, `vos://...` | the optional `vos` client | the `vos` client's certificate / token |
| S3, S3-compatible | `s3://bucket/key.fits` | `obstore` (`pip install 'torchfits[cloud]'`) | `AWS_*` environment, instance role, web identity |
| Google Cloud Storage | `gs://bucket/key.fits` | `obstore` | `GOOGLE_APPLICATION_CREDENTIALS`, workload identity |
| Azure Blob / ADLS | `az://container/key.fits`, `abfss://...` | `obstore` | `AZURE_STORAGE_*` environment, managed identity |
| Filesystem | `/arc/projects/x/a.fits`, `file:///...` | `copy_file_range` / `sendfile`, parallel streams | file permissions |

Public and presigned object-store HTTPS URLs need no extra package: they go
through the HTTP client.

---

## Quick start

```python
import torchfits
from torchfits.data import FitsImageDataset, make_loader

urls = [f"s3://survey/tiles/{i:05d}.fits" for i in range(1000)]

# Fetch on first use (each DataLoader worker reads the cached copy) ...
ds = FitsImageDataset(urls)

# ... or stage the whole working set before the first epoch.
loader = make_loader(ds, batch_size=64, num_workers=8, stage=True)

# The same, explicitly: 16 transfers at a time, pinned against eviction.
staged = torchfits.stage(urls, workers=16, pin=True, manifest="staged.json")
local_paths = list(staged)  # staged.mapping[url] for one source
```

From the shell: `torchfits cache stage @files.txt -j 16 --pin` (see
[`torchfits cache`](cli.md#cache)).

Without staging, a dataset over remote URLs fetches the files of a batch at the
same time, whichever items the sampler picks. Where the items follow each other in
order (`shuffle=False`, one shard of a `DistributedSampler`, an iterable dataset), it
prefetches the next ones in the background as well: up to 16 ahead, or 64 once the
files turn out to be small (1 MiB or less, where the link's latency rather than its
bandwidth sets the pace). At most 64 transfers run per process. Files that no sampler
asks for are not fetched, but for a few behind items that are neighbours by chance.
The program can end, also with Ctrl-C, while transfers run: the next one resumes them.
HTTP(S) files reuse keep-alive connections (no TCP/TLS handshake per file),
each still dialled at the addresses the SSRF guard checked.

---

## `stage()`

```python
torchfits.stage(
    sources,
    to=None,
    *,
    workers=32,
    pin=False,
    refresh=False,
    manifest=None,
    progress=None,
    cleanup=False,
    decode=False,
)
```

Fetches remote URLs and copies filesystem paths (a directory stands for
every file under it) to local storage in parallel, and returns a
`StageResult`: the list of local paths, in source order with duplicates
once. Every transfer is the
cache's own: one fetch per node under a file lock, retried on transient
failures, proven complete and `DATASUM`-checked before it becomes visible.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `sources` | `str`, path, or iterable of them | *(required)* | URLs (`http(s)://`, `vos:`, `vault:`, `s3://`, `gs://`, `az://`) or filesystem paths; a directory stages every file under it |
| `to` | `str`, path or `None` | `None` | Staging directory. `None` uses the cache: the node-local tier when one is detected, else the shared cache, so datasets over the same URLs hit the staged copies. With a directory, pass it as the dataset's `cache_dir` too, or use the returned paths |
| `workers` | `int` | `32` | Concurrent remote transfers (small remote files are latency-bound); large objects are also split into parallel parts, at most 32 in flight per process. A remote file of 1 MiB or less is fetched into memory under its entry lock and promoted by the calling thread. Filesystem copies of 4 MiB or more run up to four side by side, smaller ones one at a time (a very large file as parallel in-kernel streams) |
| `pin` | `bool` | `False` | Pin the entries, each before its transfer begins: the cache budget never evicts them |
| `refresh` | `bool` | `False` | Revalidate cache hits against the source version (one metadata request each) and fetch changed sources again, as well as those whose server names no version (no `ETag` and no `Last-Modified`). The copy so far and its pin stay until the new one is complete. Filesystem sources are always revalidated |
| `manifest` | path, `True` or `None` | `None` | Write a JSON manifest (source with credentials redacted, local path, size, version, `DATASUM` result, fetched or cached, pinned); `True` writes `torchfits-manifest.json` in the staging directory |
| `progress` | callable or `None` | `None` | Called with a `StageProgress` (a `torchfits.Progress`) after each source finishes |
| `cleanup` | `bool` | `False` | Remove the files this call fetched when the result's `with` block exits, or at interpreter exit otherwise (job-scoped staging). Entries that were already cached are never removed |
| `decode` | `"fits"`, `"blocks"` or `False` | `False` | Also derive a [decoded cache entry](#decoded-cache-layouts) from each staged file (beside it, pinned with it when `pin=True`), so warm reads do no decompression: `"fits"` is an uncompressed FITS copy, `"blocks"` native-endian arrays for datasets built with `cache_layout="blocks"`. Any other value raises `ValueError` |

**Returns:** `StageResult`, a `list` of local paths in source order;
`result.mapping[source]` is one source's local path; `fetched` lists the
sources this call transferred,
`bytes_fetched` their size, `seconds` the wall time, `manifest` the manifest
path, and with `decode=` `decoded[source]` the decoded entry (the manifest
records it as `decoded` with its `layout`). `cleanup()` removes what this
call fetched or derived.

**Raises:** after every transfer has finished, the first failure (an
`OSError` such as `FileNotFoundError`, `PermissionError`, or one of the cache
errors below), with a note counting the failures when there are several; its
`failures` attribute maps each failed source (redacted) to its exception and
`stage_result` holds what did stage.

The event is a `torchfits.staging.StageProgress`, a `torchfits.Progress`
with `unit="sources"`: `done`, `total`, `path` (the local copy, `""` when
that source failed), plus `source` (redacted), `fetched`, `bytes_done`
(bytes this call transferred so far) and `error` (the failure, or `None`).
The callback runs after each source finishes. Raising from it (or Ctrl-C)
stops the call: sources already staged stay as complete cache entries, and a
transfer in progress never leaves a partial entry (see
[Progress and cancellation](api-core-io.md#progress-and-cancellation)).

```python
def report(p):
    print(f"[{p.done}/{p.total}] {p.bytes_done / 2**30:.1f} GiB {p.source}")


with torchfits.stage(urls, to="/tmp/job", cleanup=True, progress=report) as staged:
    train(staged)
# files fetched by this call are gone here
```

In a multi-rank job every rank may call `stage()` on the same list: ranks on
one node start at different offsets (`LOCAL_RANK`, `SLURM_LOCALID`), each
file is fetched once per node, and the others wait for it and reuse it. With
`cleanup=True`, the rank that has fetched a file removes it when its `with` block ends.
Let all ranks come to that end together, so that none still reads the file: make
`torch.distributed.barrier()` the last line of the block.

`make_loader(ds, stage=True)` stages `ds.files` (pinned) before the first
epoch and points the dataset at the local copies: remote URLs go to the cache
(or the dataset's `cache_dir`), and filesystem paths are copied when a
node-local tier is detected. `stage="/path/to/nvme"` stages every file into
that directory. For a dataset built with `cache_layout=`, the decoded entries
are derived (pinned) at the same time, including for files read in place.

---

## Decoded cache layouts

A FITS file in the cache still has to be decoded on every read: tile
decompression (RICE, GZIP, HCOMPRESS), `BSCALE`/`BZERO` scaling and the
big-endian byte swap. A *decoded* cache entry does that work once, so warm
epochs only move bytes.

```python
import torchfits
from torchfits.data import FitsImageDataset, make_loader

urls = [f"s3://survey/cutouts/{i:06d}.fits.fz" for i in range(100_000)]

# Stage and decode before the first epoch ...
torchfits.stage(urls, decode="blocks", pin=True)
# ... or let the dataset derive each entry on first use.
ds = FitsImageDataset(urls, hdu=1, cache_layout="blocks")
loader = make_loader(ds, batch_size=256, num_workers=8, device="cuda")
```

| Layout | What it holds | Read by | Use it for |
|---|---|---|---|
| `"fits"` | An uncompressed FITS copy: each tile-compressed image HDU becomes a plain IMAGE extension at the same HDU index, with the original `BITPIX`, `BSCALE`/`BZERO`, `BLANK` and big-endian stored values (header translated as `funpack` does, a fresh `DATASUM`); each tile-compressed table (`ZTABLE`) becomes the table it stores, as `funpack` restores it (in a gzip- or bzip2-wrapped file it stays compressed); every other HDU is copied byte for byte, and a gzip- or bzip2-wrapped file is unwrapped | any FITS tool; torchfits reads it with `mmap` | portability: the decoded copy is still a FITS file. Scaling and the byte swap still happen on each read |
| `"blocks"` | Native-endian, C-contiguous arrays, one per image HDU, holding exactly what `torchfits.read(path, hdu)` returns (scaled `int16` → `float32`, `BLANK` → NaN, `BZERO = 32768` → `uint16`), and one per fixed-width table column, page-aligned, with a small index and a CRC-32 per block | torchfits datasets with `cache_layout="blocks"` | the fastest warm epoch, with no decode, scaling or byte swap: an image read maps the file's pages (zero copy), a table read copies out only the rows it serves |

Both are cache entries like the raw downloads: named
`<sha256(uri)[:32]>.decoded.fits` or `<sha256(uri)[:32]>.phys.tfblocks`
beside the raw entry (or in the dataset's `cache_dir`, or the cache for a
local file read in place), listed by `torchfits cache ls` with their layout,
counted in the budget, evicted least recently used first, pinned with
`stage(pin=True)` or `torchfits cache pin`. One process per node derives an
entry (under the entry's lock; the others wait and reuse it), and a derived
entry is published with an atomic rename. The sidecar records the source
version it was derived from: a changed local file, or a raw entry fetched
again at a new version (`stage(..., refresh=True)`), makes it stale, and the
next use derives it again. Keeping the raw download is optional: a decoded
entry serves its source on its own, offline included (a table's `"blocks"`
entry keeps the table's header for that), so the raw entry can be pruned
(`torchfits cache prune --layout raw`). Only a read the entry cannot serve
-- a variable-length table column -- needs the source's copy, which is then
fetched again (offline: `torchfits.OfflineError`).

**Datasets.** `FitsTensorDataset`, `FitsImageDataset`, `FitsCubeDataset`,
`FitsMultiBandDataset`, `FitsTableDataset` and their iterable peers take
`cache_layout="blocks"` or `"fits"`. A table's `blocks` entry holds each
fixed-width column as it is read (stored `TNULL` values, character columns
as bytes); variable-length columns are read from the file. Items are bit
for bit what a plain read returns. An HDU the entry does not hold as asked
(a table HDU read as an image, a name its index does not carry) is read from
the source; a source that cannot be decoded into the layout (a
`.bz2` file for `"fits"`) is read as usual with a warning. With
`make_loader(..., device="cuda", num_workers=0)` each batch is stacked from
the mapped pages straight into pinned memory and copied to the GPU with
`non_blocking=True` (one host copy); a dataset with `device="cuda"` reads each
array into pinned memory directly.

**The `blocks` format** (version 1), for tools that read it directly:

| Bytes | Field |
|---|---|
| 0–7 | magic `TFBLOCKS` |
| 8–11 | format version (`uint32`, little-endian) |
| 12–15 | index length |
| 16–23 | file size (`uint64`) |
| 24–27 | CRC-32 of the index |
| 28–31 | reserved |
| 32–39 | index offset (`uint64`) |

The arrays start at byte 4096; each starts on a 4096-byte boundary (2 MiB
for arrays of 64 MiB or more) and is split into row bands (slices along the
first axis) of about 4 MiB. The index (UTF-8 JSON, after the last array) has
`format` (`"torchfits-blocks"`), `version`, `byteorder`, `values`
(`"physical"`), `checksum` (`"crc32"`), `page` (4096), `created`, the
source's `uri` (redacted), `key_sha256` and `origin` version, and `hdus`,
one entry per HDU with its `index`, `names` (`EXTNAME`, `HDUNAME`),
`extname`, `extver` and `kind`:

| `kind` | Further fields |
|---|---|
| `image` | `dtype` (a `torch` dtype name), `shape`, `offset`, `nbytes`, `block_rows`, `blocks` (`[offset, nbytes, crc32]` each) |
| `table` | `columns` (column name → the same `dtype`, `shape` (`[nrows, *cell]`), `offset`, `nbytes`, `block_rows`, `blocks` fields), `nrows`, `complete` (`false` when a column is not stored: variable-length columns, or a table the reader refuses), `column_order` (every column name, in table order), `header` (the table's header cards; the uncompressed header of a `ZTABLE`) |
| `unreadable` | none: the HDU is not stored, and reads of it go to the source |

The file is padded to a multiple of 4096 bytes.

**Integrity.** Every block's CRC-32 is checked the first time an entry is
used and the result is recorded in its sidecar, so later processes (each
epoch's DataLoader workers) do not re-check; `TORCHFITS_CACHE_VERIFY=0`
skips the check. A truncated entry or a failed check drops the entry, the
read falls back to the source, and the next use derives it again.
`torchfits cache verify` re-checks every block.

---

## Cache layout and tiers

The *shared* tier is `TORCHFITS_REMOTE_CACHE`, or `remote/` under
`TORCHFITS_CACHE_DIR` (default `$XDG_CACHE_HOME/torchfits`, or
`~/.cache/torchfits` when `XDG_CACHE_HOME` is unset). Point it at a project
filesystem on a cluster (`TORCHFITS_CACHE_DIR=$PROJECT/torchfits-cache`) so
every job and node reuses what one of them fetched.

The *node-local* tier is the fast copy reads come from:

| Detected from | Local tier directory |
|---|---|
| `TORCHFITS_LOCAL_CACHE=/path` | that path (`off` disables the tier) |
| `$SLURM_TMPDIR` (Slurm, e.g. the Alliance clusters) | `$SLURM_TMPDIR/torchfits-cache` |
| `$TMPDIR` inside a PBS, LSF or SGE job | `$TMPDIR/torchfits-cache` |
| CANFAR session (`/arc` mounted, `/scratch` writable) | `/scratch/torchfits-cache` |

Cloud instance NVMe has no portable marker: set
`TORCHFITS_LOCAL_CACHE=/mnt/nvme/torchfits-cache` (or wherever the instance
disk is mounted). With a local tier, a miss is fetched once into the shared
tier and copied to the local one; a shared-tier hit is only copied. Without
one, the shared tier is read directly. A dataset's explicit `cache_dir=` is a
single directory with neither tiers nor budget.

Each tier holds flat entries named `<sha256(uri)[:32]><suffix>`, keyed by the source URI
without credentials or URL signatures (a re-signed presigned URL hits the same entry;
see [Security](#security) for what is dropped). Beside a remote entry, a hidden
`.<entry>.json` records the source URI (redacted), the version fetched (size plus ETag,
`Last-Modified` or VOSpace MD5), the fetch time, the `DATASUM` result and the pin flag;
its modification time is the entry's last use. If a server names the version only when
it is asked for it, and not with the file, the answer to that question is there too. Two
names of one kind are compared with each other, and a `W/` in front of an ETag does not
count. Apache puts the number of the file's inode before its size and time in some ETags,
which is another one on each machine behind an address. It does not count either. Remote entries are trusted until `stage(..., refresh=True)`.

A copy of a filesystem file is stamped with its source's mtime. A FITS copy
under 4 MiB has no sidecar unless it is pinned, and its access time is its
last use. Filesystem sources are revalidated on every use (a `stat` of the
source and of the copy): the copy is current while its size and mtime are the
source's and the source's inode change time is earlier than the copy's. A
different file put in the source's place, as `cp -p`, `rsync -t` or `tar x`
do with the old size and mtime, has a later change time and is copied again,
as is a source whose permissions changed. Inode times advance in steps of a
few milliseconds, so a copy made within the step in which its source last
changed is stamped again once the step has passed (a wait of at most 50 ms):
a source rewritten right after it was staged is still seen as changed. A
vanished source keeps serving its copy.

## Budget, pinning, offline

```python
import torchfits

torchfits.cache.set_cache_policy(max_bytes="500G")  # per tier
torchfits.cache.set_cache_policy(local_dir="/mnt/nvme/torchfits-cache")
torchfits.cache.set_cache_policy(offline=True)  # cache only, never fetch
```

`set_cache_policy(*, max_bytes, local_dir, offline, verify)` sets the
matching environment variables (`TORCHFITS_CACHE_MAX_BYTES`,
`TORCHFITS_LOCAL_CACHE`, `TORCHFITS_OFFLINE`, `TORCHFITS_CACHE_VERIFY`) for
this process and every worker or subprocess it starts; an omitted argument is
left unchanged and `None` restores the default (`local_dir=False` disables the
local tier).

- **Budget.** After each fetch, the least recently used unpinned entries of
  that tier are evicted until it fits `TORCHFITS_CACHE_MAX_BYTES` (unset by
  default: no limit). From 1000 entries on, a twentieth of them goes at once, and a
  process may take up to ten seconds to notice what the others have fetched, as it would
  spend its time with the sizes of files otherwise. Entries
  being fetched are never evicted. A reader that already opened an evicted
  file keeps reading it; pin a working set (`stage(pin=True)`,
  `torchfits cache pin`) so eviction never removes it from under a job.
  A pin holds until `torchfits cache unpin`, also when the file is fetched again.
  `stage()` without `pin=` warns when the files that it staged do not all fit the
  budget. Datasets then fetch a file again when they want it. Pinned entries count in
  the budget: if they alone are over it, every other entry goes when the next one has
  arrived.
- **Versions.** Datasets, `open()` and the other functions that need the whole file
  trust an entry until `stage(refresh=True)` or `torchfits cache prune` replaces or
  removes it. Partial reads ask the server for the version again after
  `TORCHFITS_RANGE_CACHE_TTL` seconds. They read the entry of a file that is whole in
  the cache, unless the server has another version, and transfer the ranges of that one.
  Two nodes can copy an entry of the shared tier while a third one replaces it: they
  then copy the new one. A server that does not answer leaves the entry in use, with a
  warning in the log. A server without `ETag` and `Last-Modified` has another version if
  the size is another one.
- **Damaged entries.** Each resolve checks an entry's size and modification
  time, and walks its headers again when they changed. A torchfits dataset
  skips that check on warm epochs while the entry's directory is unchanged.
  Instead, when its read finds the entry gone (`FileNotFoundError`) or cut
  short in place (`TruncatedFITSError`), it resolves the entry again, which
  fetches it again, and retries the read once. So does a scan or a reader of a
  remote table or image whose byte ranges another program has removed.
- **Full disk.** `ENOSPC`/`EDQUOT` during a fetch removes the partial file, those that
  killed programs have left, and then least recently used entries, and retries as long as
  that makes room. After that it raises `torchfits.CacheFullError`. So a dataset can be
  larger than the disk, if it has room for a few of its files at a time. What a dataset
  fetches ahead evicts nothing. `stage()` evicts older entries, but none of its own call:
  if they do not all fit, it raises `CacheFullError`. Partial reads evict byte ranges that
  no read in this process uses, and then whole files that are not pinned, if both are on
  one disk. Whole files evict byte ranges, too.
- **Quotas.** The system often does not say how much is left of a quota, on bytes or on
  the number of files. So torchfits finds out when a write fails, and makes room as on a
  full disk. A scan of a large table goes on with fewer rows at a time then, without those
  that it has read.
- **On macOS**, byte ranges can take more room than was fetched. The system writes zeros to
  the disk where a gap between them is small: gaps of 8 MB were filled, and those of 20 MB
  were not. The budget counts what is on the disk.
- **A shared cache without room or rights.** If the shared cache is full of what cannot be
  evicted, or this user may not write or even look into it, files go into the node-local
  tier only, with a warning in the log.
- **Killed jobs.** The partial files that a killed program leaves are the first to go when
  the budget or the disk is full. Those of another computer count as left after a minute
  without a new byte. `torchfits cache prune` removes all that are older than a day.
- **Offline.** With `TORCHFITS_OFFLINE=1`, cached entries are served (a
  shared-tier hit is still copied to an empty local tier), and any fetch --
  dataset, `stage()`, `torchfits.read()` of a URL, `torchfits probe` -- raises
  `torchfits.OfflineError` instead of touching the network. What `stage()` has fetched
  serves every function that reads the URL: also `read()`, `read_subset()`, the header
  readers and the readers of tables. The budget does not evict from the local tier what
  is nowhere else then, as nobody could fetch it again.

## Observability

When an epoch is slow, `torchfits.cache.get_cache_stats()` says whether it is
waiting on the network and on which source. Next to the I/O engine's
counters it returns this process's remote-cache counters (cleared by
`clear_cache()`):

| Key | Meaning |
|---|---|
| `remote_hits` | Lookups served from a complete cache entry |
| `remote_misses` | Lookups that had to start a transfer |
| `remote_fetches`, `remote_bytes_fetched`, `remote_fetch_seconds` | Completed whole-object transfers, their bytes and wall time (retries included) |
| `remote_ttfb_seconds` | Summed time to first byte of those transfers (divide by `remote_fetches` for the mean; filesystem copies under 4 MiB add a fetch but no time) |
| `remote_retries`, `remote_errors`, `remote_evictions` | Retried transient failures, failed transfers, entries evicted for the budget |
| `decoded_hits`, `decoded_derivations` | [Decoded cache entries](#decoded-cache-layouts) served and derived |
| `range_requests`, `range_bytes_fetched`, `range_lookups`, `range_hits`, `range_retries` | [Partial remote reads](api-core-io.md#remote-files): ranged requests, their bytes, byte-range lookups, lookups already cached, retries |
| `remote_sources` | Per source (`scheme://host`; `"file"` for filesystem sources): `transfers`, `bytes`, `seconds`, `bytes_per_second` and `mean_ttfb_seconds` (`None` when no transfer of that source measured one: ranged reads, filesystem copies under 4 MiB), over whole-object and ranged transfers |

```python
import torchfits

stats = torchfits.cache.get_cache_stats()
hit_rate = stats["remote_hits"] / max(1, stats["remote_hits"] + stats["remote_misses"])
for source, row in stats["remote_sources"].items():
    print(source, row["bytes_per_second"] / 1e6, "MB/s", row["mean_ttfb_seconds"])
```

The counters are per process (each DataLoader worker keeps its own) and cost
nothing measurable on a warm epoch: a hit bumps one counter, the
per-source table is written once per transfer. Source keys carry no path,
credential or signature.

Every completed transfer is also logged at `DEBUG` on the `torchfits.cache`
logger, with the redacted URI, bytes, seconds, throughput and time to first
byte; retries and evictions log at `WARNING`/`INFO` there too:

```python
import logging

logging.basicConfig()
logging.getLogger("torchfits.cache").setLevel(logging.DEBUG)
# DEBUG:torchfits.cache:fetched https://data.example/x.fits: 8640 bytes in
#   0.120 s (0.1 MB/s, first byte 95.3 ms)
```

## Integrity and failures

A transfer writes `<entry>.<host>.partial` (without the host in the local tier) under
an exclusive `flock` on the entry, then promotes it with an atomic rename only
once it is proven complete: the transfer length matched (Content-Length,
Content-Range, object size, file size), every HDU its headers declare is
present, and every `DATASUM` in the file matches its data. A body that fails
is never cached; a `DATASUM` mismatch raises `torchfits.IntegrityError`
(`TORCHFITS_CACHE_VERIFY=0` skips that check). A process killed at any point
leaves the previous state or a resumable partial file, never a corrupt entry.
Like torchfits' writes, a promoted file is atomic but not synced to disk
unless `TORCHFITS_FSYNC=1`; after a power loss, `torchfits cache verify
--remove` drops anything the crash cut short.

Refused and dropped connections, timeouts, name servers that do not answer, the HTTP
statuses `408`, `425`, `429`, `500`, `502`, `503`, `504`, `507` and `509`, and
object-store throttling and server errors are retried `TORCHFITS_FETCH_RETRIES` times
(default 3) with
exponential backoff and full jitter, honouring `Retry-After`; HTTP and
object-store transfers resume from the partial file (`If-Range` / `If-Match` on the
ETag, and the size, `ETag` and `Last-Modified` of the answer are compared too, so a
changed source restarts instead of mixing versions). If a server sends the whole file
because it knows it by another ETag, but with the same size and time, the request is made
again with the `Last-Modified` in `If-Range`. Missing objects,
`401`/`403` (including expired credentials) and other client errors fail at
once with `FileNotFoundError` or `PermissionError`. VOSpace (`vos:`,
`vault:`) copies follow the same policy: the `vos` client's transfer errors,
dropped connections, timeouts and `5xx` are retried, a missing node raises
`FileNotFoundError` and refused credentials `SourceAuthError`, and what still
fails after the retries raises `torchfits.TransientFetchError` naming the URI
and the host that failed. The `vos` client and cadcutils set no overall
deadline and retry a `503` for minutes on their own, so torchfits also bounds
a `vos:` or `vault:` transfer, and the node lookup before it: one that makes
no progress for `TORCHFITS_HTTP_TIMEOUT` seconds is abandoned and retried.
The client writes its own partial file, and resumes it where the service
allows: each attempt keeps it in a directory of its own beside the entry
(`.<entry>.partial.work/`), so a transfer that failed, or whose process was
killed, resumes on the next attempt, and one that was abandoned, which may
still be writing, is never resumed.
The byte-range requests of partial reads (`torchfits.read(url)`,
`read_subset`, the header readers, table reads and scans) follow the same
policy: a dropped connection, a truncated or stalled body and the statuses
above are retried (an interrupted streamed body continues with ranged requests
from where it stopped), and what remains raises
`torchfits.TransientFetchError` (an `OSError`; see [Errors of remote reads](#errors-of-remote-reads)),
`FileNotFoundError` or `PermissionError` naming the redacted URL.

### Errors of remote reads

A mistake with a file on a server, such as an HDU, a column or a row that it does not
have, raises the same exception as with a local file, with the URL in place of the name.
So does a file that is no FITS file, or a damaged one: `FITSFormatError`, or
`TruncatedFITSError` if the end is missing.

What goes wrong on the way raises one of these. All of them name the redacted URL, but for
the `TimeoutError` of a lock. Those with a name of torchfits can be imported from
`torchfits`.

| Exception | Raised when | Also a |
|---|---|---|
| `torchfits.OfflineError` | `TORCHFITS_OFFLINE=1` and the source is not in the cache | `OSError`, `TorchFitsError` |
| `torchfits.CacheFullError` | the cache disk is full (`ENOSPC`/`EDQUOT`), for a whole file or for the byte ranges of a partial read, and nothing is left that can be evicted: all entries are pinned or in use | `OSError`, `TorchFitsError` |
| `torchfits.IntegrityError` | a fetched file's `DATASUM` or size does not match (`TORCHFITS_CACHE_VERIFY=0` skips the checksum) | `OSError`, `TorchFitsError` |
| `FileNotFoundError` | the server has no such file (`404`, `410`) | `OSError` |
| `torchfits.TransientFetchError` | a refused or dropped connection, a name server that does not answer, a stalled or truncated body, or a retryable status (see [Integrity and failures](#integrity-and-failures)) that is still failing after `TORCHFITS_FETCH_RETRIES` retries | `OSError`, `TorchFitsError` |
| `torchfits.SourceAuthError` | the source refused the credentials (`401` / `403`, expired tokens) | `PermissionError`, `TorchFitsError` |
| `torchfits.HttpBlockedError` | the SSRF guard refused a host or a redirect target (a private or loopback address without `TORCHFITS_ALLOW_PRIVATE_HOSTS=1`), or no host has this name | `OSError`, `TorchFitsError` |
| `TimeoutError` | a cache lock was not acquired within `TORCHFITS_LOCK_TIMEOUT` seconds (default 3600; `0` waits forever); the message names the lock file | `OSError` |

On a filesystem that refuses `flock` (Lustre mounted with `noflock`, NFSv3
without `lockd`, some FUSE mounts) torchfits logs one warning per directory
and carries on without cross-process locks: each transfer writes its own
per-attempt partial file, so concurrent processes may fetch the same object
twice but never share or corrupt a partial, and the byte-range cache of
partial reads keeps its atomic index updates.

## Partial reads and whole downloads

Single reads fetch only the bytes they need (see
[Remote files](api-core-io.md#remote-files)); the calls that hand a whole
file to a reader, or to a training loop, download it:

| Call | `http(s)://` | `s3://`, `gs://`, `az://` | `vos:`, `vault:` |
|---|---|---|---|
| `read()`, `read_tensor()`, `read_hdus()`, `read_subset()`, `open_subset_reader()`, `read_header()` and the other header readers, `table.read()` / `read_torch()` / `scan()` / `scan_torch()` / `reader()`, `torchfits cutout` | Partial | Partial | Whole, into the cache |
| `read([url, ...])`, `read_batch([url, ...])` | Partial, per URL | Partial, per URL | Whole, into the cache |
| `torchfits.open()` (`HDUList`), `verify_checksums()`, `stream_table()` | Whole, into the cache | Whole, into the cache | Whole, into the cache |
| `FitsTableDataset`, `FitsTableIterableDataset` | [Partial for few rows](#rows-of-a-large-table-for-training), otherwise whole | Partial for few rows, otherwise whole | Whole, into the cache |
| Other datasets, `stage()`, `make_loader(stage=...)`, `torchfits cache stage` | Whole, into the cache | Whole, into the cache | Whole, into the cache |

A file partial reads cannot serve -- gzip-wrapped (`.fits.gz`), from a
server without `Range` support, from one that does not say which version of the
file it sends, a URL that ends in an extension or an
image section (`url[1][1:10,1:10]`), or any URL with
`TORCHFITS_HTTP_PARTIAL=0` -- is downloaded whole into the cache, where the
next read finds it. What says the version is a strong `ETag`, or, without one, a
`Last-Modified` that is more than a minute before the `Date` of the answer: a file that
has just changed can change again within the same second. A service that makes a file for
each request, such as one for cutouts, and does not know `Range` is asked once. The
functions in the first line of the table above notice a new
version of such a file as they do for any other one, and download it. For the datasets,
and for the functions that always need the whole file, the copy stays in use until
`stage(url, refresh=True)`.
`torchfits.open()` downloads because an `HDUList` reads every
HDU through one open file handle, which cannot fetch byte ranges on demand;
to read one HDU, a cutout or some rows of a large remote file, call the
single-read functions above instead. A remote file is only read: an edit
(`update_header()`, `table.append_rows()`, ...) of a URL raises `ValueError`.

A tile-compressed table (`ZTABLE`) is read partially too: a row window
fetches the table's per-tile descriptors and the compressed blocks of the
tiles and columns the read needs. A column that was variable-length before
compression stores its arrays inside its blocks, so a read of one fetches
the whole table.

### Archives without a download

Most archives serve byte ranges, so what a read costs depends on what it asks for and
hardly on the size of the file:

```python
import torchfits
from torchfits import table

MER = "https://nasa-irsa-euclid-q1.s3.amazonaws.com/q1/MER/102018211/VIS/"
mosaic = MER + (
    "EUC_MER_BGSUB-MOSAIC-VIS_TILE102018211-ACBD03_20241018T142710.276838Z_00.00.fits"
)
stamps = torchfits.read_cutouts(mosaic, 0, [(9000, 9000), (12000, 8000)], 64)

redshifts = (
    "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/"
    "zall-pix-iron.fits"
)
rows = table.read_torch(redshifts, columns=["TARGETID", "Z"], row_slice=slice(0, 1000))
```

- Give all cutouts of an image in one call. Their bytes are fetched together, up to
  eight requests at a time, where one call after the other waits for the server each time.
- The rows of a FITS image lie one behind the other, so a narrow cutout from a wide image
  brings the bytes between its rows too, when that is quicker than one request for each
  row. Tile-compressed images need only the tiles that a cutout touches.
- A table lies in its file row by row. `row_slice=` brings those rows, with all of their
  columns unless the others take more than 256 KiB in each row. `where=` has to look at
  every row, so it reads the whole table, or all rows of a `row_slice=`.
- A table can be larger than the disk. If its rows take more than the budget of partial
  reads (`TORCHFITS_RANGE_CACHE_BYTES`, 256 MiB) or half of the room on the disk, they
  come in parts, and each part goes when the next ones need its room. If you have set
  neither this budget nor `TORCHFITS_CACHE_MAX_BYTES`, more rows may stay, up to a tenth of
  what is free on the disk. `table.scan(url, where=...)` needs little memory as well. The
  rows are gone afterwards, so `stage()` the file if you read it again and again. If the
  file changes on the server between the first rows and the last ones, that is a
  `RangeSourceChanged`.
- Ask for a small part first, such as `read_header(url, hdu)` or `torchfits probe URL`:
  neither brings the data.

#### Rows of a large table for training

A dataset of a table on a server looks at the size of the file first. The whole file
comes into the cache if there is room for it, and a file of up to 8 MiB always does then.
From a larger one, only the rows come in these cases:

- `row_slice=` keeps less than half of the file. For `FitsTableIterableDataset` they also
  have to fit in `TORCHFITS_RANGE_CACHE_BYTES` (256 MiB), so that the next epochs need
  the server no more.
- The file does not fit in `TORCHFITS_CACHE_MAX_BYTES` or on the disk. All rows go through
  in parts then, in each epoch again.

```python
from torchfits.data import FitsTableIterableDataset

data = FitsTableIterableDataset(
    redshifts, columns=["TARGETID", "Z"], row_slice=(0, 100_000), as_batches=True
)
```

A file that is whole in the cache is read from there, so `stage()` it to have it for all
rows. As for every dataset, that is the version that was staged, until
`stage(refresh=True)`. With `lazy=True`, `cache_layout=`, and for tile-compressed tables, the whole file
always comes. If the file changes on the server during an epoch, that is a
`RangeSourceChanged`; the next epoch reads the new version.

[`example_archive_in_parts.py`](published-examples/example_archive_in_parts.py) finds the
galaxies of a field in the catalog of Euclid and reads their cutouts.

## Object stores

Install the extra and configure the store the way its own tools are
configured; torchfits passes nothing but the bucket to `obstore`.

```bash
pip install 'torchfits[cloud]'

# AWS S3: keys, a profile's exported keys, an instance role, or web identity
export AWS_REGION=us-west-2
# S3-compatible endpoints (MinIO, Ceph RGW, CANFAR/Arbutus object storage)
export AWS_ENDPOINT_URL=https://object-arbutus.cloud.computecanada.ca
export AWS_ACCESS_KEY_ID=...  AWS_SECRET_ACCESS_KEY=...
# public buckets: no credentials, unsigned requests
export AWS_SKIP_SIGNATURE=true
# plain-HTTP endpoints (a local MinIO) must be allowed explicitly
export AWS_ALLOW_HTTP=true

# Google Cloud Storage / Azure
export GOOGLE_APPLICATION_CREDENTIALS=$HOME/key.json
export AZURE_STORAGE_ACCOUNT_NAME=...  AZURE_STORAGE_ACCOUNT_KEY=...
```

The name of an object is all that follows the bucket, letter by letter, as for
`aws s3` and `gsutil`: write `s3://survey/night 1#2.fits`, without `%20`.
`?versionId=...` at the end asks for one version of it. An Azure URL has the
account in it, `abfss://container@account.dfs.core.windows.net/key.fits`, or
takes the one from the environment, `az://container/key.fits`. The cache keeps
objects from different endpoints and accounts apart, so set the same variables
where a job runs without a network.

DataLoader workers can be forked from a process that has read objects. obstore
works with threads that a fork does not copy, so each worker loads a copy of it
once, which takes some 6 ms.

Every read API also accepts these URLs and reads them partially -- only
the headers, HDU, rows, columns or compressed tiles a call needs, by ranged
GETs pinned to the object's ETag -- exactly as for
[HTTP(S) URLs](api-core-io.md#remote-files):

```python
stamp = torchfits.read_subset("s3://survey/deep/tile-042.fits.fz", 1, 0, 0, 256, 256)
cat = torchfits.table.read("s3://survey/cat.fits", columns=["RA", "DEC"])
```

VOSpace (`vos:` / `vault:`) files are fetched whole into the cache by the
read APIs (the `vos` client negotiates a transfer per request, so ranged
reads would cost more round trips than they save).

A whole-object fetch starts with one GET for the first 32 MiB, streamed to
disk (`stage()` and dataset prefetching read an object of 1 MiB or less
into memory and write it in one go). A larger object's remaining bytes come
as concurrent 16 MiB Range GETs pinned to its ETag (`If-Match`), requested
as soon as the first response gives the size: up to 8 per object, 32 in
flight per process. Credentials changed in the environment (rotated keys, a
refreshed session token) are picked up on the next fetch.

## Shared filesystems

A filesystem path given to `stage()` (or to a dataset staged with
`make_loader(stage=...)`) is copied with `copy_file_range` (in-kernel, and
server-side where the filesystem supports it), falling back to `sendfile` and
then to large `pread`/`pwrite` buffers; files of 256 MiB or more are copied as
four concurrent 64 MiB streams, and files of 4 MiB or more up to four at a
time. A smaller file is read once, checked in memory, written under a
temporary name and renamed into place. It takes no lock of its own: one lock
on the staging directory makes ranks that stage the same files take turns,
so each file is still copied once per node. A copy is published only whole,
and is rejected and retried if the file changes while it is being copied.

A copy carries its source's modification time and stays current while the
source has the same size and modification time and an inode change time no
later than the copy's (see [Cache layout and tiers](#cache-layout-and-tiers)),
so a warm `stage()` costs two `stat` calls per file and reads no metadata
file. A changed file is copied again. Filesystem copies go straight to the
node-local tier, never also into the shared cache: the source already sits
on a shared filesystem. 128 small files (64 × 64 `float32` FITS) stage in
about the time `cp -r` takes on an M2 Mac (33 ms), and in about three times
it on a 4-core Linux VM with ext4 (17 ms against 6 ms).

## Security

- **HTTP** keeps the SSRF guard: every hop (redirects included) must resolve
  to public addresses and is dialled at exactly those addresses;
  credential headers are dropped on a cross-origin redirect.
- **Local test servers.** `TORCHFITS_ALLOW_PRIVATE_HOSTS=1` lets the guard
  pass loopback and private addresses for tests and benchmarks against a
  local server; it warns when used and must not be set in production.
- **Secrets stay out of cache paths, sidecars, manifests, logs and error
  messages.** Cache keys drop URL user-info and the URL-signing parameters
  (`X-Amz-*`, `X-Goog-*`, SigV2 `Signature`, Azure SAS `sig` and its
  companions), so a re-signed URL hits the same entry. Any other parameter
  -- `token=` and `access_token=` included, since it may select the object
  -- stays in the key (entry names are hashes, so it never appears in a
  path) unless `TORCHFITS_CACHE_KEY_IGNORE_PARAMS` names it (for example
  `token` for a service whose tokens are per-session credentials).
  Sidecars, manifests, logs and errors show user-info, signatures and
  token-like parameters (`token`, `access_token`, `api_key`, `password`, ...)
  as `***`, and the values of credential environment variables
  (`AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `TORCHFITS_HTTP_TOKEN`, ...)
  are scrubbed from any message a backend returns.
- **Credential scopes.** torchfits only reads: give it read-only credentials
  scoped to the buckets or prefixes it needs (`s3:GetObject` plus
  `s3:ListBucket` if you list; GCS `roles/storage.objectViewer`; an Azure SAS
  with `r` permission or the Storage Blob Data Reader role). Prefer instance
  roles, workload identity or short-lived session tokens over long-lived keys,
  and presigned URLs for sharing a few objects. Never put credentials in a
  URL's user-info; use the environment.
- **Endpoints come from the operator.** Object-store endpoints are set by
  environment, not by the URL, so the SSRF guard does not apply to them.
