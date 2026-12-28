# Performance guide

Which call to use for which access pattern. The defaults are chosen to be
correct first and fast second ([Defaults](compatibility.md#defaults) gives
the reason for each), so a plain call is rarely slow; this page is about
choosing between calls. Each piece of advice names the case of the
[torchfits-harness scorecard](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md)
that measures it, against astropy, fitsio and the command-line tools on one
machine; the timings live there. Memory bounds are from
[Scale limits](compatibility.md#scale-limits).

The blocks below run top to bottom (`tests/test_docs_recipes.py`); the
ones that need a network or a GPU are only compiled. Sample files:

```python
import numpy as np
import torch

import torchfits

rng = np.random.default_rng(0)
image = torch.from_numpy(rng.normal(0, 1, (2048, 2048)).astype("float32"))
torchfits.write("mosaic.fits", image, overwrite=True)
torchfits.write("mosaic.fits.fz", image, compress="RICE_1", overwrite=True)
n = 200_000
torchfits.table.write(
    "catalog.fits",
    {
        "RA": rng.uniform(0, 360, n),
        "DEC": rng.uniform(-90, 90, n),
        "MAG": rng.uniform(14, 24, n).astype("float32"),
    },
    overwrite=True,
)
```

## At a glance

| You want | Use | Not | Evidence |
|---|---|---|---|
| A whole image | `read()` / `read_tensor()` | `open()` then `.data` | harness: image `read_full` cases, [highlights](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md#performance-highlights) |
| A few cutouts | `read_subset()` | `read()` then slicing | harness: `cutout_*` cases |
| Many cutouts of one size | `read_cutouts()` | `read_subset()` in a loop | harness: "Repeated cutouts (50x 100x100)" |
| Cutouts from the same images again and again | [`open_image()`](open-images.md) and its `cutouts()` | one of these per file and epoch | [Open images](#open-images) |
| A table that fits in memory | `table.read()` (Arrow) / `table.read_torch()` | `scan()` | harness: table `read_full` cases |
| Some columns or rows | `columns=`, `row_slice=` / `rows=`, `where=` | reading all, then selecting | harness: `projection`, `row_slice`, `predicate_filter` cases |
| A table larger than memory | `table.scan()` / `scan_torch()` | `read()` | [Scale limits](compatibility.md#scale-limits) |
| A catalog for shuffled training | `FitsTableDataset` (eager), `lazy=True` past RAM | a per-row `read()` | [Lazy mode](api-data.md#lazy-mode) table |
| One cutout or header of a big remote file | the same calls on the URL (partial reads) | `stage()` / a download | harness: `http_cutout_rice_cold`, `http_header_cold`, `http_table_rows_cold` |
| A remote working set read every epoch | `stage()` or `make_loader(..., stage=True)` | partial reads per item | harness: `http_loader_epoch_cold` / `_warm`, `http_small_files_cold` |
| Compressed inputs, many epochs | `stage(..., decode="blocks")` / `cache_layout="blocks"` | decoding every epoch | [Decoded cache layouts](api-remote.md#decoded-cache-layouts) |

## Images

**Whole images.** `read()` (or `read_tensor()`, which only reads images)
is the fast path. `torchfits.open()` is for exploring a file:
it parses every header when it opens the file, and `.data` adds a dispatch
per access. Evidence: the image `read_full` cases of the harness scorecard
([scorecard](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md#scorecard)).

```python
full = torchfits.read("mosaic.fits")
also_full = torchfits.read_tensor("mosaic.fits", hdu=0)
```

`mmap=` has no effect any more. Images are read into the memory of the tensor
([Defaults → Reading](compatibility.md#reading)).

**Cutouts.** `read_subset()` reads only the rows a box covers (only the
tiles it intersects on a compressed image). `read_cutouts()` reads many boxes of
one size in one call, on all threads. Evidence: harness
"Repeated cutouts (50x 100x100)" in the
[highlights](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md#performance-highlights).

```python
stamp = torchfits.read_subset("mosaic.fits", 0, 100, 100, 164, 164)

corners = [(x, x) for x in range(0, 1024, 64)]
stamps = torchfits.read_cutouts("mosaic.fits", 0, corners, 64)
```

To cut something out of a tile that is compressed with `RICE_1`, all pixels before
it in that tile must be decoded. An image that stays open remembers places from
which decoding can start: the first 64 × 64 cutout of an image of the Legacy
Surveys takes 0.4 ms, and one takes 0.02 ms after a thousand others, both from the
page cache. The files that were read
last, up to 256 of them, stay open on their own
([`TORCHFITS_MAX_CACHED_FDS`](architecture.md#environment-variables)), so this
helps a loop of `read_subset()` calls as well. A loop over more files than that
gains little from it: sort the cutouts by file, or keep them in blocks of files.
[Stamps of a catalog](examples-ml.md#catalog-stamps) has a recipe for training, and
compares it with astropy and fitsio.

**Compressed images.** Tiles are decoded and encoded on all cores
(`TORCHFITS_NUM_THREADS`, default: every CPU the process may use, up to 64;
[Defaults → Threads](compatibility.md#threads)), and output is
byte-identical to a one-thread run. Evidence: harness compressed-image cases
([scorecard](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md#scorecard)).
Tiles that lie close together in the file are read in one request, and on
network file systems several requests are made at the same time.

**Files that are not in memory.** Reads go through the page cache of the system, so that
the next read of the same data comes from memory. On Linux, large images and tables go
from the disk straight to the tensor in two cases: when one request is larger than half
of the memory, and when the disk delivers bytes faster than the page cache can take
them, as some fast local disks do. torchfits measures that with the first 4 MB of the
first large read of a process, and again after a minute. Files on a network always go
through the page cache, and torchfits tells the system beforehand which parts of them a
read needs.

**Many files on the storage of a cluster.** `read_batch()` and the loaders read several
files of a batch at the same time. If threads spend more time waiting for the storage than
working, up to 24 files are on their way at once, however few cores there are, so a job
or a worker with one core does not wait for one file after the other. On CANFAR's `/arc`,
a batch of 32 images of 20 MB takes 0.5 s like that when nobody has read them before, and
2 to 5 s one by one. Labels from the headers (`label_key=`) come in the same way when a
dataset is made: those of 500 new files take 1 s with one core, and 17 to 22 s one by one.
So do the headers for `torchfits header`, `info` and `table`, which take 1.7 s for 500 new
files instead of 14 to 25.

**Large new files.** The page cache takes the bytes of one file from one thread at a time,
so more threads do not write a plain image or table faster. On Linux, torchfits sends the
first megabyte of a new image or table of 8 MB or more through the page cache, and the
second one straight to the disk. If the disk has its bytes first, the rest goes there too,
and the next read of the file comes from the disk. A disk that was slower is tried again
after a second, and then less and less often, up to once a minute. Set
`TORCHFITS_FSYNC=1` if a file has to survive a power failure right after the
write: neither way promises that.

**On the GPU.** `device="cuda"` reads into host memory and copies once;
there is no GPU decode. For training, prefer a loader that copies
batches ahead of the model (below). Evidence: harness
[Disk to GPU](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md#disk-to-gpu).

## Open images

[`open_image()`](open-images.md) keeps an image open, and remembers where in its
compressed bytes a decoder can start. So later cutouts cost only a little more than
their own pixels:

```python
with torchfits.open_image("mosaic.fits.fz") as opened:
    stamps = opened.cutouts([(100, 200), (1500, 40)], 64, 64)  # corners are (y, x)
```

Microseconds for a cutout of 64 x 64 pixels at a random place, from images that are open
and in the page cache, and from which somebody has taken many cutouts already:

| | Pan-STARRS | MegaCam | Legacy Survey | DES | ZTF | mask | not compressed |
|---|---|---|---|---|---|---|---|
| `open_image()`, 2,000 in a call | 2.8 | 2.4 | 2.1 | 6.1 | 1.3 | 2.3 | 5.8 |
| `open_image()`, one in a call | 7.7 | 7.9 | 7.7 | 15 | 6.8 | 7.8 | 9.5 |
| torchfits 1.4.1 | 1,720 | 520 | 97 | 2,790 | 2,650 | 117 | 9.3 |
| rustfits 0.2.0 | 30 | 18 | 72 | 2,820 | 93,800 | 53 | 46 |
| astropy 8.0.3, `section` | 4,570 | 2,270 | 500 | 6,880 | 155,000 | 424 | 413 |
| fitsio 1.4.2 (CFITSIO) | 6,140 | 1,970 | 401 | 10,700 | 2,660 | 531 | 129 |

These are medians on one thread of an Intel Xeon with AVX-512. The first five images are
compressed with `RICE_1`, in tiles of one row, of 100 x 100 pixels (Legacy Survey), or
in a single one (ZTF). The mask is one of the Legacy Survey, in `HCOMPRESS_1`, and the
last image has the pixels of the DES one as float32. torchfits keeps pixels that it has
unpacked, up to [256 MB for all images](api-images.md#torchfitsimagekeep_unpacked), and
rustfits up to the size of the file. `lab/benchmarks/times.py` in the repository makes
such tables on any machine.

A first cutout, a cold disk and a network take longer, and an index that you save helps
with some of them: [Slow storage, and an index](slow-storage.md#how-long-it-takes).

## Tables

**Read what you need.** `columns=`, `row_slice=` / `rows=` and `where=`
are applied inside the reader, so unread columns and rows cost nothing.
Evidence: harness `projection`, `row_slice` and `predicate_filter` cases
([scorecard](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md#scorecard)).

```python
window = torchfits.table.read(
    "catalog.fits", columns=["RA", "DEC"], row_slice=(0, 1000)
)
bright = torchfits.table.read("catalog.fits", where="MAG < 15")
```

**`where=` memory.** A filtered read evaluates the predicate on small pieces of rows
and keeps only the matching rows, so it needs memory for its result, not for the
table ([Scale limits](compatibility.md#scale-limits)).

**read or scan.** `table.read()` / `read_torch()` build the whole result;
`table.scan()` / `scan_torch()` yield one batch at a time and hold one batch
in memory, which is what a table larger than RAM needs
([Scale limits](compatibility.md#scale-limits)). `table.writer()` is the
same on the write side.

```python
total = 0
for batch in torchfits.table.scan("catalog.fits", where="MAG < 20", batch_size=50_000):
    total += batch.num_rows
```

**Arrow or tensors.** `table.read()` returns Arrow and never imports
PyTorch; `read_torch()` returns tensors (`device=` moves each column in one
transfer). Pick the one your next step consumes; converting afterwards
copies.

## Datasets and loaders

**Eager or lazy tables.** An eager `FitsTableDataset` loads the table once
and serves rows from memory; `num_workers=0` is usually fastest for it,
with `fits_collate_fn` to build batches
([`FitsTableDataset`](api-data.md#fitstabledataset)). `lazy=True` holds
`cache_blocks x block_rows` rows per process instead of the whole table,
near eager speed for sequential or windowed
access and slower for uniformly random access
([Lazy mode](api-data.md#lazy-mode)). Raise `block_rows` for windowed
shuffles.

```python
from torchfits.data import FitsTableDataset

eager = FitsTableDataset("catalog.fits", columns=["RA", "DEC", "MAG"])
lazy = FitsTableDataset("catalog.fits", columns=["RA", "DEC", "MAG"], lazy=True)
row, _label = lazy[123]  # (columns, label), as in eager mode
assert torch.equal(row["MAG"], eager[123][0]["MAG"])
```

**Workers and threads.** Each `DataLoader` worker has its own native pool.
torchfits' datasets cap it at the worker's share of the CPUs (the CPUs the
process may use divided by `num_workers`, at least one), so four workers on
four CPUs decode on one thread each instead of four; an explicit
`TORCHFITS_NUM_THREADS` is left alone. Every public read applies the same
share, so a dataset of your own that reads with torchfits in workers gets it
too. Other worker pools (`multiprocessing`, `concurrent.futures`) can call
`torchfits.set_num_threads(n)` in their initializer
([Threads](api-core-io.md#threads),
[Tile-compressed images](architecture.md#tile-compressed-images)).

**Device prefetch.** `make_loader(dataset, device="cuda")` pins host
batches and copies the next one on a side stream while the model runs the
current one. [`bench_training_loop.py`](published-examples/bench_training_loop.py)
measures a training step fed this way against an in-memory loader on four
reference workloads ([Is the GPU waiting for data?](examples-ml.md#gpu-never-idle)).

<!-- recipe: compile-only -->
```python
from torchfits.data import FitsImageDataset, make_loader

loader = make_loader(
    FitsImageDataset(["mosaic.fits"] * 64), batch_size=8, num_workers=4, device="cuda"
)
```

## Remote files

**Partial reads for a little of a big file.** `read()`, `read_subset()`,
the header readers and the table readers fetch only the byte ranges a call
needs from `https://` and `s3://` / `gs://` / `az://` URLs, and keep them in
the byte-range cache ([Remote files](api-core-io.md#remote-files)).
Evidence: harness remote lane cases `http_header_cold`,
`http_cutout_rice_cold`, `http_cutout_rice_warm`, `http_table_rows_cold`,
`http_table_columns_cold` and `s3_cutout_rice_cold`
([Remote lane](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md#remote-lane)).

**Stage a working set.** For files read in full, every epoch, copy them to
node-local storage once: `torchfits.stage()` or
`make_loader(..., stage=True)` fetch in parallel, one fetch per node;
`stage(..., manifest=True)` also writes a JSON manifest of what it staged
([`stage()`](api-remote.md#stage),
[Defaults → Datasets, loaders and remote files](compatibility.md#datasets-loaders-and-remote-files)).
Harness cases `http_small_files_cold`, `s3_small_files_cold`,
`http_loader_epoch_cold` / `_warm` and `fs_stage_small_files` compare it with
fsspec, s5cmd, rclone, `cp` and `rsync`.

<!-- recipe: compile-only -->
```python
urls = [f"https://archive.example.org/tiles/{i:05d}.fits" for i in range(1000)]
staged = torchfits.stage(urls, workers=16, pin=True)
```

**Decode once.** For compressed inputs read for many epochs, keep a decoded
copy in the cache: `stage(..., decode="blocks")` or
`cache_layout="blocks"` on the image datasets. Warm epochs then skip tile
decompression ([Decoded cache layouts](api-remote.md#decoded-cache-layouts)).

## Writes

- **Large outputs.** `torchfits.image.writer()` and `table.writer()` write
  one section or batch at a time; memory stays at one batch
  ([Scale limits](compatibility.md#scale-limits)).
- **Compression** encodes tiles on all cores, like reads.
- **Threads.** Writes release the GIL while files are written, so threads
  writing separate files run in parallel
  ([Scale limits](compatibility.md#scale-limits)).
- **Durability costs.** `checksum=True` is one more pass over the data;
  `TORCHFITS_FSYNC=1` costs a disk flush per write
  ([Defaults → Writing](compatibility.md#writing)).

## Shell or Python

Only `arith`, `transform` and `convert --to png` import PyTorch; every other
`torchfits` command starts without it
([Shell CLI vs Python API](cli.md#performance-shell-cli-vs-python-api)).
Each command still pays for starting Python, so batch files in one command
(`-J`) rather than one command per file, and use the Python API inside
loops. The harness times each command against the classic tool it replaces.
