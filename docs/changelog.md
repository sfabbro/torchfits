# Changelog

All notable changes to torchfits are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added
- `open_image(path)` opens an image that stays open, for cutouts and boxes as tensors of
  PyTorch or arrays of JAX or NumPy. `torchfits.image.cutouts()` reads from many of them
  in one call, `torchfits.image.info()` lists the HDUs of a file, and an index that can
  be saved makes the first cutouts from slow storage quick. New guides begin with
  [Open images](open-images.md), and `examples/open_images/` has programs to copy.
- `read_cutouts(path, hdu, corners, size)` reads many cutouts of one size in one
  call, without the GIL and on several threads: into a new tensor or into `out=`,
  and with `fill=` also where a cutout reaches out of the image. The reader of
  `open_subset_reader()` has the same method. The batches of `FitsCutoutDataset`
  and `FitsStagedCutoutIterableDataset` use it.
- `FitsCutoutDataset(fill=)` takes windows that reach over the edges of an image.
- `where=` takes the `=` of SQL as well as `==`.
- `where=` compares columns with each other, and computes: `FLAGS & 4 == 0`,
  `FLUX / FLUX_ERR > 5`, `angsep(RA, DEC, 150.1, 2.2) < 0.05`, with 21 functions as in
  the row filters of CFITSIO. A logical column is a condition by itself, a number can stand
  on the left side, and columns with names such as `class` need nothing special.
- `where="MAGS[2] < 20"` tests one value of a vector column, and `IMAGE[1, 2]` or
  `NAMES[0]` one of an N-D cell or of several texts. It counts from 0, as the arrays do
  that a read gives. CFITSIO counts from 1.
- `where="any(MAGS < 20)"` asks for all values of a cell, as do `all(...)` and
  `count(...) >= 2`. `sum`, `mean`, `median`, `stddev`, `min` and `max` make one number of a
  cell, as in `max(MAGS) - min(MAGS) < 0.1`.
- `table.read_torch(where=)` takes every operator of `table.read`: also `OR`, `NOT`,
  `IN` and `IS NULL`, and comparisons of texts.
- `TORCHFITS_UNPACKED_CACHE_BYTES` limits what stays unpacked in memory of the compressed
  images and tables that are open. It is 256 MiB by default.
- `FileChangedError` says that another program has changed a file that torchfits reads.
- `hdu=("SCI", 2)` means the HDU with `EXTNAME = 'SCI'` and `EXTVER = 2` in every
  function that takes `hdu=`, and in `torchfits.open(path)["SCI", 2]`.
  [Which HDU](api-core-io.md#which-hdu) has the one rule for all of them.
- Every build reads `.fits.bz2` files, and reads and writes `BZIP2_1` tiles.
- `atomic=True` makes any change of rows, columns, a header or checksums in a copy of the
  file, which then replaces it. Until now, only `write_subset()` had it.
- The `HDUList` of `torchfits.open()`, its HDUs and their `data`, and the reader of
  `open_subset_reader()` can go to other processes with `pickle`, such as to workers of a
  `DataLoader` that are started with `spawn`, as on macOS. That was a `TypeError`. A table
  of the list went there without the version of its file; now it raises
  `FileChangedError` if the table is another one meanwhile.
- `set_epoch()` of the iterable datasets says which epoch comes next, so a job that goes on
  at a later epoch has the order that it would have had without the interruption.
- `ShapeBucketBatchSampler(rank=, world_size=)` divides the batches among the ranks of a
  distributed run, the same number for each.
- `device=` takes every device that PyTorch knows, such as `"xpu"` for the GPUs of Intel,
  in the functions for images too, and `"cpu:0"`. They refused all but `"cpu"`, `"cuda"`
  and `"mps"`.
- Programs that change the same file at the same time wait for each other, for up to ten
  seconds, so that no change is lost.
- **Breaking:** Read and write all files with bolide, without CFITSIO
- **Breaking:** io: Open only files by name, and fetch every URL with torchfits' own sources

### Changed
- `hdul.write()` copies each HDU of an opened file as it is in the file. Of a header, only
  the cards that somebody has changed are new ones. It read all of them and wrote them
  again: compressed images came out unpacked, ASCII tables as binary ones, scaled columns
  as `float64`, and of a keyword that was there twice, one card was left. It refused files
  with columns of zero width, with tables without columns, and with keywords such as
  `IRAF-B/P`. `insert_hdu()` and `replace_hdu()` do the same for an HDU of an opened file.
  `compress="NONE"` writes compressed images unpacked, as before.
- A column of integers with a `TNULLn` stays one of integers if `TSCALn = 1` and
  `TZEROn = 0`, as in astropy and fitsio. It became `float64`, with NaN for the missing
  cells. The housekeeping tables of Swift and NuSTAR are full of such columns.
- `verify --strict` finds the errors in a header that `fitsverify` finds: dates, display
  formats, exponents in lower case, keywords without a value, coordinates, `PCOUNT` in a
  primary array, unregistered extensions, and more. A blank `TDIMn` is no error any more.
- `~` in a name is the home folder in every function, those that write included.
- The header of a compressed image or table is the one that it had before, in every
  function. `read_header(..., decompress=False)` and `torchfits header --compressed` give
  the cards that are in the file.
- The header of `read(..., return_header=True)` is that of `read_header()`, without
  entries such as `EXPTIME_COMMENT` for the comments.
- A new value for a keyword of a `Header` keeps the comment of its card.
- The case of a keyword of a `Header` does not count, and neither does `HIERARCH` in
  front of it: `header["exptime"]` is `EXPTIME`.
- `COMMENT`, `HISTORY` and blank cards stay between the same two keywords when a header is
  written, also into compressed images and by `table.writer()`. All of them went behind
  the last keyword.
- Every `header=` takes a header of Astropy or fitsio with its comments and `HISTORY`.
- Tables can be NumPy arrays with named fields, such as those of fitsio, and a `FITS_rec`
  of Astropy, for all writers and for `append_rows()` and its relatives.
- `numpy.asarray()`, `torch.from_dlpack()` and `ndim` work with `hdul[0].data`, and so do
  `len()` and a loop over the rows of an image. An image HDU has `shape`, `dtype` and
  `name`.
- `"PRIMARY"` is the first HDU in every function, unless another one has this name. `None`
  and `"auto"` work in all functions that read images.
- `append_rows()`, `insert_rows()`, `update_rows()` and `table.writer()` take cells with
  several texts as arrays, as lists of lists, and as Arrow or Astropy have them.
- `torchfits.write()` keeps vectors of Arrow with nulls as they are, with a `TNULLn` for
  integers. They became cells of any length with the type `float64`.
- A table without `EXTNAME` stays without one when its file is changed or copied. It got
  the name `Table`, which only tables in new files have now.
- Text columns whose cells have as many characters as they need (`PA`, `QA`) are strings in
  the readers for Arrow, and not lists of numbers. `append_rows()` and its relatives
  take strings for them.
- One kind of trouble with a file gives one exception in every function: `PermissionError`
  for a file that you may not read or change, `TruncatedFITSError` for one that ends too
  early, also in a `.fits.gz`, and `FITSFormatError` for damaged tiles. Each is still a
  `RuntimeError`, and for a damaged table a `ValueError`. All of them name the file.
- `torchfits diff` pairs the cards of two headers by their keywords. A card that only one
  of them has is one line, and not a difference of each card behind it.
- `torchfits info` and the other commands leave the name of an HDU empty that has none
  (it was `HDU2`), and the type of an HDU without data is `EMPTY` and not `UNKNOWN`.
- `update_header(delete="HISTORY")` removes all lines of `HISTORY`, and `"COMMENT"` those
  of `COMMENT`.
- `FitsSpectrumDataset(column=)` takes the name of an HDU, too.
- An open file or a `BytesIO` instead of the name of a file raises a `TypeError` that says
  what to do.
- The datasets take `pathlib` names. A pattern that no file matches raises
  `FileNotFoundError` when the dataset is made, and `night1/*.fits[SCI]` is the
  extension SCI of all files.
- `columns="RA"` is the column RA, and not the columns R and A.
- The `seed=` of the iterable datasets repeats a run. Until now a run was only the same
  after `torch.manual_seed()`, whatever the `seed`. Without a `seed`, whose default is
  `None` now, that is still so. The orders are other ones than before.
- An initialized process group says the rank of a process, before the variables of Slurm
  and others. Of Slurm, only a process that `srun` has started has a rank: the script of a
  job with `--ntasks=4` read a quarter of the samples. Processes of `mpirun` have one, too.
- `read(path)` without `hdu=` returns the first image that has pixels, or else the
  first table. It took HDU 0, which gave an empty tensor for a file from `fpack`.
- An extension in the name of a file (`cat.fits[1]`, `mef.fits[SCI,2]`) works in every
  function, those for tables and those that change files included. A call that names
  another HDU besides raises `ValueError`.
- The error for a name that no HDU has lists the names that there are.
- torchfits does not contain CFITSIO any more: code of its own, written in Rust, reads
  and writes all files. [Upgrading to 2.0](migrate-2.0.md) lists the file names
  and URLs that are refused now.
- NumPy is not required any more: `pip install torchfits` does not install it, and
  every call works without it. `torchfits[numpy]` installs it.
- torchfits is written in Python and Rust, and has no C++ any more. One wheel for each
  platform serves all versions of Python from 3.11 on.
- `torchfits cutout` takes the first image of a file unless `-e` names an HDU. It
  took HDU 0, which is empty in a `.fits.fz` file.
- An HDU without data raises `HDUTypeError` in `read_subset()`,
  `open_subset_reader()` and the image datasets, whose items were empty tensors
  before. The message names the HDU that has the first image.
- A table can be changed while `open_table_reader()` has its file open, which
  raised an error before. The reader sees the change at its next read.
- Images and tables that are compressed with GZIP have other bytes than in 1.4,
  and expand to the same numbers.
- Compressed images with more than three axes can be read as a whole now, and any
  `ZDITHER0` that is an integer is accepted.
- Compressed images are read faster. On a machine with AVX-512, those of eight
  surveys are read 3 to 8 times as fast, and 1,000 cutouts from one of them in one
  call 13 to 800 times. Cutouts from images that are not compressed take as long
  as before one by one, and 40 % of the time in one call.
- Files stay open after a read (`TORCHFITS_MAX_CACHED_FDS`), so `read_subset()` in a
  loop is as fast as a persistent reader.
- `mmap=` makes no difference any more, neither for images nor for tables. It is
  still accepted.
- Large images and tables that are not in memory are read past the page cache of the
  system where the disk is faster than that, and cold files on a network with fewer and
  larger requests: see [Performance](performance.md).
- Large new files are written past the page cache too, where the disk is faster than
  that. On a server with a fast local disk, a table of 45 MB takes 12 ms instead of 44.
- Damaged compressed images raise where CFITSIO returned pixels that made no
  sense, for example when `ZTILEn` or `ZVALn` is not an integer.
- Compressed images are written faster. On one thread, a `float32` image of
  2048 x 2048 pixels takes 30 ms with `RICE_1` instead of 154 ms, and 43 ms with
  `HCOMPRESS_1` instead of 207 ms. `BZIP2_1` takes 7 to 14 % longer on one thread,
  but is encoded on several now.
- Tables with many columns are read faster: a million rows of 50 columns take a
  sixth of the time, 20,000 of 400,000 rows that `rows=` names a fortieth, and the
  rows that `where=` finds about half.
- Loaders make each batch at once. A dataset sees that a `DataLoader` collates with
  `fits_collate_fn`, reads all images of the batch straight into it, and gathers the rows
  of a table for all columns together. That holds for datasets of both kinds, with `ivar`,
  `mask` and labels, in workers, and for pinned memory. The batches are the same as before.
  On one thread, an epoch over images takes a fifth to a third of the time that 1.4 took,
  over the rows of a table a third, or two fifths when they are shuffled, and over
  `FitsTableIterableDataset` a sixth to a fiftieth.
- With a `transform`, the files of a batch are still read together, and every item has
  memory of its own.
- The files of a batch are read side by side where the storage takes its time, also with
  one core: see [Performance](performance.md). `FitsCutoutDataset` reads the windows of
  different files at the same time, and `label_key=` the headers of all files. So do
  `torchfits header`, `info` and `table`.
- `make_loader(shuffle=True)` draws the same order as PyTorch, without a step in Python for
  each number.
- `FitsTableIterableDataset(shuffle_buffer_size=)` keeps the numbers of rows in its buffer
  and not the rows. The order is the same.
- Streams of files with a shuffle buffer keep the numbers of files in it and no pixels. The
  order is the same. A `transform` sees the items in the order in which they come out now,
  so a random one draws other numbers for the same seed than in 1.4. They are still the
  same in every run.
- `FitsCubeDataset` reads the planes that it gives out and not the whole cube, and
  `FitsSpectrumDataset` the rows. One plane or one row takes less than a thirtieth of the
  time. With `pad=True`, images of different sizes are read straight into the batch, in
  half the time.
- With `num_workers > 0` on Linux, batches reach the main process in memory that goes back
  to the worker when nobody has the batch any more, and not in the shared memory of
  PyTorch. Images take a seventh to a quarter of the time with two workers. Such a tensor
  cannot be resized, `is_shared()` is False, and it is copied if it goes on to a third
  process. `/dev/shm` is not needed after the first batches. Where that way is closed,
  batches go as PyTorch sends them.
- `read_batch()` and tables reach a GPU sooner: threads read the next images or rows while
  the GPU fetches those before them.
- `read()` keeps a result in its cache when it is read a second time, and not at the
  first read, where the copy took longer than the read. The first read of a table
  takes a fifth of the time, and `get_cache_performance()` counts hits from the third
  read on. It does not keep images that are not compressed any more, because reading one
  again is quicker than a copy.
- The `shape` and `dtype` of `hdul[0].data` are those of the header in the list, also when
  another program has changed the file since. The pixels are not: reading them raises
  `FileChangedError` if they do not belong to that header.
- `torchfits stats` and `torchfits diff` take a tenth of the time and less for files in
  memory. They do not load NumPy, and `diff` looks at the values of an HDU only where the
  bytes of two files differ. Every command starts in two thirds of the time.
- The standard deviation of `torchfits stats` can differ from 1.4 in its last digits.
- The empty primary HDU in front of a new table has `BITPIX = 8`, as CFITSIO and Astropy
  write it, and not 16.
- `torchfits compress --table` takes two fifths of the time, and writes no second file.
- `table.write_csv` and `torchfits convert` to CSV and TSV take a fifth of the time, with the
  same text, and VOTables take a twentieth.
- `filter()` of a table takes a quarter of the time, and `get_string_column()` an eighth.
  `table.to_astropy()` of a file takes a tenth to three fifths. The memory of the rows
  goes to Astropy without a copy.
- A table in memory goes to Arrow in a fifth to three fifths of the time, to Polars in a
  third to a tenth, and to Astropy in a quarter to a half. `iter_rows()` of an open
  table takes a third to three fifths. The memory of the columns is shared as before.
- `torchfits arith` takes half the time for an image of floating point numbers.
- The transforms of images take a half to a fortieth of the time on the CPU, and turned or
  mirrored images even less. For a sky of 2048 x 2048 pixels, `ZScaleNormalize` takes
  1.2 ms instead of 9, `RobustNormalize` 1 ms instead of 6.6, `ArcsinhStretch` 3 ms
  instead of 22, and `RandomDihedral` 0.3 ms instead of 22. The background of a mesh takes
  a quarter of the time, images with colours a quarter to a tenth, the way back from a
  stretch a half to a thirteenth, and statistics with weights less than a tenth.
- `SqrtStretch`, the sums of `Rebin` and the means that `SigmaClip` fills in are the exact
  numbers, rounded once, on the CPU. 1.4 could be off in the last digits there. For
  `Rebin` that was more where pixels of both signs nearly cancel. Images with colours,
  statistics with weights and an `ivar` that follows a stretch can also differ from 1.4 in
  the last digits. All other results of the transforms are the same as before, bit for bit.
- `LogStretch` and `SqrtStretch` with `propagate_ivar=True` take `uint16` images.
- `lupton_rgb` gives the right colours for bands whose sum has no room in `float32`. They
  were NaN before.
- `.fits.gz` files are written about 15 times as fast, and are up to 12 % larger.
- New keywords that need more room than a header has take 40 % of the time. The data
  behind the header are copied once instead of twice.
- `insert_hdu()` and `replace_hdu()` write a new HDU straight into the file. Before, it
  went to the folder for temporary files first. Compressed images still do.
- `table.writer()` and `write_batches()` take Arrow batches with texts 4 times as fast.
- `table.write()` takes a table of Arrow in a ninth to a third of the time, and does not
  copy columns that are in one piece.
- `table.read_polars()` takes half the time.
- Columns of texts are written twice as fast from NumPy arrays, 5 times as fast from
  arrays of objects, and 20 times as fast from lists.
- Columns whose rows are arrays of different lengths are written 10 to 300 times as
  fast from tensors, NumPy arrays, lists and Arrow, also in batches, and rows are
  appended to them 4 to 14 times as fast. Tensors that require grad are taken too.
- An error for integers that do not fit a column of such arrays names the range of the
  values that do not fit, and not that of the array they are in.
- A section with steps backwards through a compressed image, such as
  `img.fits.fz[1][13:4:2,*]`, begins with pixel 13, as in an image that is not
  compressed. 1.4 began with pixel 12 here.
- `COMMENT` and `HISTORY` lines keep the blanks before their text, as in Astropy, so a
  table in them keeps its form in a new file. `torchfits header` shows them as they are
  in the file.
- A name in the file always belongs to its own column. A column without a name that comes
  before one called `COL1` is `COL1_1`, and not the other way round.
- A finite number that would be infinite in a column or an image of `float32` is an error,
  and so are control characters in the texts of new rows.
- A `.gz` or `.bz2` file whose end is missing is read with a `UserWarning`.

### Fixed
- Tables and batches arrive on the GPU of a Mac (`"mps"`) with their own numbers.
  `table.read_torch()`, `table.scan_torch()`, `make_loader(device=)` and
  `DevicePrefetcher` could give those of the rows or images that were read next. PyTorch 2.12
  does not hold the memory that such a copy comes from, so torchfits waits for the copy.
- Statistics of images with an `ivar` are computed on MPS too, which has no `float64`.
- `read("old.fits[1:100,1:100]")` works for files with keywords that the standard does not
  allow, such as `IPPS-B/P`. The `Header` of such a file can be written again, too, with
  `HIERARCH` before these names.
- `HIERARCH` lets any name through that has no `=`, as the error for `X/Y` has always said.
- Arrays of bits (`PX`, `QX`) can be written, appended and changed, as they could be read. A
  table with one, such as the events of Hitomi, could not be written again.
- Images in random groups are rounded once, as other images are. With a `BSCALE`, the last
  bit of a `float32` could be another.
- Remote files whose servers do not agree on the `ETag`, such as those of
  `fits.gsfc.nasa.gov`, can be read in parts. Most reads ended with a `RangeSourceChanged`.
- `HCOMPRESS_1` takes images of any height by default. It took none with 241 rows, or 257,
  or 513, whose tiles of 16 rows leave less than 4 for the last one.
- `image.writer()` takes blocks of 16 rows, or of what `tile_shape=` says, where the tiles of
  a file with `HCOMPRESS_1` are longer.
- An image with one axis and more than 268,435,456 pixels can be read after it was written
  with `compress=`. All its pixels were one tile, which torchfits refused.
- A `tile_shape=` for `HCOMPRESS_1` whose tiles get longer than a side can be for integers of
  16 bits is a `ValueError` before there is a file.
- A name that CFITSIO takes for a program to run, such as `"| gzip"`, is refused by every write
  and every edit, as by every read. Nothing ran, but `insert_hdu()`, `delete_hdu()`,
  `HDUList.write()` and writes with `compress=` made or changed a file with that name.
- A masked array of NumPy that became a list keeps its integers. `[masked, 2**60 + 1]`
  was stored as `[0, 2**60]`, also by `append_rows()` and `update_rows()`.
- Compressed images with four or five axes can be written.
- Floating-point images that Astropy has compressed with `quantize_level=0` and `RICE_1`,
  `HCOMPRESS_1` or `PLIO_1` are read. Their tiles hold integers without a scale.
- Pixels that are exactly 0 in tiles with `SUBTRACTIVE_DITHER_2` have the `BZERO` of the image,
  as its other pixels do.
- A read of a large image ends while other threads of the program change its file all the
  time. An HDU of `torchfits.open()` was read again and again, without an end.
- The file of a lock in a shared cache that belongs to another user gives a `PermissionError`
  with its name on NFS, which wants to write to it. It was a `Bad file descriptor`.
- `torchfits probe URL` reads the header to its end. It gave up after two blocks, and the
  headers of most archives are longer. It also takes `.fits.gz` and `.fits.bz2`, and says
  what a page begins with that is not a FITS file. `--header-bytes` is only a limit now.
- Two computers that stage the same file into a shared folder write a file each, also with
  `stage(to=)` and `cache_dir=`. On a file system whose locks do not go from one computer
  to the other, both wrote into one, and wrong pixels could stay in the cache when one
  of them was killed. A file that is longer or shorter than the server has said is
  fetched again.
- The partial files of killed jobs do not take the budget of the cache away from good
  files, which were then fetched again and again. They are the first to go.
- `TORCHFITS_CACHE_MAX_BYTES` with many files: a cache with 30,000 of them, as full as it
  may be, took 1.3 s for each new file on a local disk, and takes 6 ms now. So did
  `TORCHFITS_RANGE_CACHE_BYTES` with parts of 5,000 files: half a second for each new part.
  What is evicted does not leave the file of its lock any more.
- A table on a server can be larger than the disk. A read or scan of it, also one with
  `where=`, kept all rows in the range cache until its end, whatever the budget was. Rows
  that would take much of the disk come in parts now: a search through 8 GB takes 160 MB
  of disk and 280 MB of memory.
- `FitsTableDataset` and `FitsTableIterableDataset` with a few rows (`row_slice=`) of a
  large table on a server fetch only these rows, and the latter goes through a table that
  has no room on the disk in parts. They fetched the whole file first: 22 GB for 20,000
  redshifts of DESI, which take 4 seconds and 16 MB of disk now.
- A forked child that went on with a scan of its parent of a table on a server could wait
  forever for a lock that a thread of the parent had held.
- Many rows of a table on a server that are far apart (`rows=`), and arrays of variable
  length that are in another order than their rows, bring only their bytes. With more than
  256 pieces, all that lies between them came along.
- Without `hdu=`, or with `hdu="auto"`, the readers of tables take the first table of a URL
  from a few parts of the file. The one brought the whole file, the other was an error.
- Two servers behind one name that give a file without an `ETag` and with different times
  do not make its reads fail. It is read as a whole then.
- `torchfits probe URL` does not put a header together from two versions of a file that
  changes meanwhile, and reads `.gz` and `.bz2` files of several members, as `bgzip` and
  `pbzip2` write them.
- `torchfits cache prune` keeps an entry that somebody pins while it runs, and says so. An
  entry whose sidecar cannot be read counts as pinned.
- A file that another process evicts and fetches again in the moment in which a dataset
  opens it is read. It was a `RuntimeError` that ended the training.
- With `TORCHFITS_OFFLINE=1`, a full local disk makes room for the next file as it does
  otherwise, and the budget does not evict the only copy of a file.
- A pinned entry stays pinned when it is damaged and has to be fetched again, and so does
  a decoded copy (`decode=`) when its file has changed.
- A decoded copy that another process has evicted is not reported as corrupt, and the one
  that another process has made in its place is not removed.
- Pinned entries that are over the budget alone do not make every fetch look at all
  entries of the cache.
- A URL that does not exist leaves no lock file in the cache.
- A dataset can be larger than the disk of the cache. The files that it fetched ahead took
  the room that was made for the next one, and `CacheFullError` ended the training at a
  random place.
- Several computers can share a cache whose budget is smaller than what they read at the
  same time. One could evict a file before the other one had copied it, four times in a
  row, and a `FileNotFoundError` ended the training.
- A disk of the node (`TORCHFITS_LOCAL_CACHE`) can be smaller than the dataset, too. It was
  an `OSError` at the first file without room, and nothing was evicted.
- The cache works under a quota that the system does not show, on bytes or on the number
  of files. Whole files and byte ranges make room for each other, a file can be evicted
  without room for its lock, a scan of a large table goes on with fewer rows at a time,
  and a pin that cannot be written is an error.
- Workers that share a full disk wait for each other. If one had evicted everything and
  not yet begun to write, another one raised `CacheFullError`.
- `stage()` does not evict files that it has just staged when the disk is full. It
  returned paths of files that were not there any more. Now it raises `CacheFullError`.
- A shared cache works for all of its users. Who could not write into it could not even
  copy its files to a disk of the node, a lock belonged to the first user for ever, and
  `read_subset(url)` was a `PermissionError` for everybody but the first one. With a disk
  of the node, jobs go on also if the shared one is full.
- `clear_all_caches()` also removes the byte ranges that a user has in the node-local tier.
- `FitsStagedCutoutIterableDataset` removes the mosaics that killed processes have left.
- `DataLoader` workers that start with `spawn` or `forkserver`, as on macOS and with
  Python 3.14, know the rank of the process group. Without variables such as `RANK` in the
  environment, every rank read all samples of an iterable dataset.
- `table.delete_rows()` with too little memory for the places of all arrays of variable
  length leaves a gap in the heap. It ended the program when the rows had already moved,
  so that they had the arrays of others. Rows that share an array go on sharing it.
- A child of `os.fork()` cannot write into the image of an `image.writer()` of its parent.
  It could, even when the file was in its place already.
- A missing value in a column of categories (`dictionary`) of an Arrow table is a null in
  the file, as in a column of the same texts or numbers. `table.write()` wrote one of the
  other categories in its place, without a word. `append_rows()`, `insert_rows()` and
  `insert_column()` refused such columns
- A column of objects that are all numbers or booleans, as pandas has them after some
  merges, is written as a list of them would be. `table.write()` refused it unless a value
  was missing, and `insert_column()` made `float64` of integers beyond 2**53
- A column of the Arrow type `map` is an error, and no longer texts such as `a1` or wrong
  numbers. The errors for dates, decimals and other types that FITS does not have name the
  column and its type
- `torchfits convert` with several inputs refuses to join columns that do not mean the
  same: another unit, times with another reference, scale or unit, or an event list with
  other places on the sky. It put a flux in mJy behind one in Jy, and seconds since 1998
  behind seconds since 2001, without a word
- The `inverse()` of `ArcsinhStretch`, `LogStretch` and `SqrtStretch` with
  `propagate_ivar=True` gives the `ivar` of the pixels back. It left the one of the
  stretched pixels, which can be thousands of times off
- A cutout with a step or a reversed axis keeps its place on the sky when the header has
  a matrix `PCi_j` or the polynomials of SIP, and every cutout when `CRPIXn` or `CDELTn`
  are missing, which means 0 and 1. CFITSIO leaves these headers wrong
- A section in a file name keeps infinite and very small pixels, which became NaN and 0,
  and refuses pixel 0, which meant the last one: `image.fits[0:3,*]` was most of the image
  upside down
- `torchfits transform` takes the first image of a file without `-e`. It took HDU 0, and
  wrote an empty image for each `.fits.fz` file. An image without pixels is an error now
- `torchfits convert` of an HDU that is no table is an error for every format. An empty
  primary HDU became an empty CSV, Parquet, Arrow or VOTable file
- `torchfits diff` compares columns of complex numbers. It ended with an error if one of
  their rows was another one
- `table.write_votable(time_columns=True)` says in which time scale the times are
  (`TIMESYS`). Without it, readers take times in TT for UTC, which is 69 seconds off
- `table.read_astropy(time_columns=True)` gives dates without the unit of the numbers in
  the file, with their time scale in the `meta` of the column, and also as `datetime64`
  when some are missing. Those were Python objects
- `table.to_pandas()` keeps integers beyond 2**53 in columns with nulls. pandas makes
  `float64` of them, and 9007199254740993 became 9007199254740992
- The comments of `TTYPEn` stay when a header goes with the data into `table.write()` and
  its relatives, and those of all column cards in `torchfits convert`, which also lost
  keywords such as `TNULLX`
- The gradient beside a missing pixel is a number in every transform. One NaN in an image
  made the gradients of a whole network NaN
- `lupton_rgb()` gives no color to a pixel that lacks one of its bands. It was black, or
  had two channels of three
- `GlobalScalarNorm(stat="mean")` and `"rms"` raise `ValueError` for a `dim` that is not
  there, as the others do
- `table.group_members()` finds a member whose relative URL has escapes, such as
  `raw%20data/a.fits`
- `torchfits verify --strict` accepts `BSCALE`, `BZERO`, `BUNIT`, `BLANK`, `DATAMIN` and
  `DATAMAX` in the header of a compressed image, as `fitsverify` does. It called files of
  `torchfits compress` and of `fpack` invalid
- All commands take `HIERARCH ESO TEL ALT` as the name of a keyword, and say which `-e` to
  use for a name such as `image.fits[2]`. `convert` takes it as it is
- Images of 16-bit integers that are wider than 32768 pixels keep their pixels with
  `HCOMPRESS_1`. CFITSIO adds them in 32 bits, and with the usual tiles of 16 whole rows
  bright pixels became other ones, without an error. The tiles are narrower there now,
  and a `tile_shape=` that is too long raises `ValueError`. Such files of Astropy, which
  are right, are read right
- `ZSCALE` and `ZZERO` in `header=` are left out of a compressed image. All of its pixels
  were multiplied by them when it was read
- Pixels that a very high `quantize_level=` gave steps finer than the numbers themselves
  came back as 0 or NaN where they were the lowest of their tile. Such tiles are stored
  losslessly
- Astropy reads compressed images with more than 2 GiB of tiles, and there can be more
  than 4 GiB of them
- Partial reads of files on servers work with the cache on CephFS, such as `/arc` of
  CANFAR. CephFS says of every file that all of it is stored, so 1.4 took it for a file
  system without sparse files, and fetched the whole file for each cutout or header
- Files on CephFS and Lustre are no longer read in pieces of 4 MiB where a few bytes are
  enough, such as to see if a file in the cache is a FITS file
- `torchfits convert` joins light curves of Kepler and of TESS, and `time_columns=` reads
  their times: the unit of these is `BJD - 2457000, days`, which was an error
- `table.to_pandas(self_destruct=True)` ended the process
- `LogStretch.inverse()` can be differentiated. For the gradients of
  `MeshBackgroundSubtract`, the background is a constant, as in all other transforms
- A child of `os.fork()` could wait for ever if another thread loaded a module of torchfits
  for the first time at that moment
- A child of `os.fork()`, such as a worker of a `DataLoader`, could wait for ever for the
  pixels of an HDU of an open `HDUList` if another thread was reading the first ones of
  this HDU at that moment
- A child of `os.fork()` that let go of a `table.writer()` or `image.writer()` of its
  parent removed the unfinished file, and `close()` in the child put it in place half
  written. The same happened to the staged files of a `FitsStagedCutoutIterableDataset`,
  and to those of `stage(cleanup=True)` when a child ended with `sys.exit()`.
  Now all of these files belong to the parent, and `close()` in a child is an error
- `table.delete_rows()` of a table with columns of variable length needs a few MB of
  memory, whatever these hold. It took as much as all of their arrays together, and could
  end the process if there was not enough. The arrays keep their order in the file now,
  and those before the first gap do not move
- A child of `os.fork()` keeps all modules of torchfits that are complete, also if the fork
  has waited 60 seconds for a thread that loads another one. It loaded all of them again,
  and a `FITSFileNotFoundError` of the parent was another class there
- An `HDUList` can be written over its own file with its HDUs in another order, and keeps
  the right data when HDUs are inserted or deleted in front of them. Two images of one
  shape could get the pixels of each other
- Weight maps of integers keep their values in all transforms. Their scaled weights were
  cut to integers, mostly 0, which means that there is no data
- Workers and ranks of the iterable datasets draw different random numbers. Two of four
  workers often drew the same cutouts
- `TableHDU.append_rows()` refuses values that a column cannot hold: 40000 became -25536 in
  a column of `int16`, NaN became an integer, and complex numbers lost a part. It takes
  texts for a text column
- Text columns of any length (`PA`, `QA`) stay text when an `HDUList` or a table with its
  header is written again. They became columns of bytes
- The WCS cards of a pair of columns, or of images in a column (`TPn_k`, `TCn_k`, `iCTYPn`
  and others), and long names in their short forms follow their columns when a table gets
  others or loses some
- pandas: large integers stay exact in categories with missing cells, in cells with
  several integers, and in `to_pandas()` of a scan or of batches
- `torchfits convert` compares the meaning of columns with all inputs before, also
  rotations, matrices and the frame of the coordinates. With a first input that says no
  unit, the others could have different ones
- `torchfits cache prune` leaves files that are not of torchfits, such as `.settings.json`
  in a folder of `stage --to`
- Random groups are written with all digits of `PSCALn` and `PZEROn`, and a parameter that
  integers cannot hold is an error. NaN became 0
- Every read of a remote file goes on when another program cleans the cache meanwhile, or
  has no more room for it, and also when `cache.clear_cache(disk=True)` runs in another
  thread. `table.scan()`, `open_subset_reader()` and `read_cutouts()` gave zeros, and other
  functions ended with an error about a file in the cache. The budget evicts no file into
  which bytes arrive at that time. A change of the file on the server raises
  `RangeSourceChanged`
- Rows of a remote table without `hdu=` come from the first table, as for a local file.
  They were read from an image in front of it, or refused
- A download that was interrupted never goes on with another version of the file, also
  from servers that send no `ETag` or do not know `If-Range`
- Loaders with workers do not wait for ever for a transfer that the parent process had
  begun, and a program ends at once, also with Ctrl-C, while transfers run. It waited for
  all of them
- Datasets of remote files fetch the files of a batch at the same time, and ahead of it
  only what comes next in order. Every item had fetched the 16 or 64 files that stand
  behind it in the list, so that each part of a distributed job downloaded nearly all of
  them, and a shuffled epoch with a small `TORCHFITS_CACHE_MAX_BYTES` most of them many
  times
- Every dataset fetches a remote file again that has left the cache, or was cut short
  there, before it is read. Iterable, multi-band and decoded ones ended with an error
- `stage(pin=True)` pins each file before it arrives. With a budget smaller than the
  files, some were evicted before the pin. Without `pin=`, a warning says that not all of
  them fit
- `stage(refresh=True)` keeps the copy and its pin until the new one is complete, and
  fetches again what comes from a server that names no version. For an object store that
  gives neither an `ETag` nor a time, it kept the old copy
- A node that copies a file from the shared tier while another one replaces it gets the
  new version. It could keep the old one under the name of the new one, so that even
  `stage(refresh=True)` left it there, or end with `short copy`
- A file that has not changed is not fetched again with each read when the server names
  its version in one way with the file, and in another way when it is asked for it (an
  `ETag` in one of the two answers only, or one with `W/`), or, as VOSpace, only when it
  is asked
- `stage(refresh=True)` and reads of a URL that is signed for `GET` only: the question for
  the version of the file, which such a URL refuses, is asked with `GET`
- A transfer, a partial read, or a file that is decoded for the cache, begins again when
  somebody removes the whole folder of the cache in the meantime, up to three times. It
  ended with a `FileNotFoundError`, or two processes wrote the same entry
- A child of `os.fork()` can read when another thread of its parent loads a part of
  torchfits at that moment, reads the certificates for `https://`, or waits for a file
  of the cache. The child waited for ever, and in the last case the parent, too
- Edits with `atomic=True` leave a file alone that you may not write, as others do. If you
  may not make files beside it, the `PermissionError` says so, and does not name a hidden
  file
- Partial reads close the files of the cache that they do not need any more, keep to
  `TORCHFITS_RANGE_CACHE_BYTES` also for the first bytes of each file, never remove files
  of others from a `TORCHFITS_RANGE_CACHE` directory, and raise `CacheFullError` for a
  full disk after they have made what room they can. `clear_cache(disk=True)` clears
  this cache as well
- The name of an object is taken as it is after the bucket, as `aws s3` and `gsutil` do:
  `s3://b/a%20b.fits` and `s3://b/a#1.fits` were read as the objects `a b.fits` and `a`
- An object of the same name on another server (`AWS_ENDPOINT_URL`), or for another Azure
  account, has a place of its own in the cache. The copy from the first server was read for
  the second one, too
- Workers that are forked can read `s3://`, `gs://` and `az://` files after their parent
  has read some. They waited for ever
- `abfss://container@account.dfs.core.windows.net/key.fits` works
- Files called `m31-403.fits` or `timeout.fits` do not change what an error of an object
  store means: a busy server had refused the credentials, it seemed, so that nothing tried
  again. An object without any bytes is a `FITSFormatError`, and one whose server names no
  `ETag` can be read
- A connection that a server has closed in the meantime does not cost a retry
- Every function that reads a URL uses the copy that `stage()` or a dataset has fetched,
  also without a network, or when the server does not answer. `read()`, `read_subset()`,
  the header readers and the readers of tables transferred the same bytes once more, and
  failed with `TORCHFITS_OFFLINE=1`. From a server without names for its versions they
  transferred them with every call
- They fetch the new version of a `.fits.gz` file, or of one on a server that does not
  give parts of files. The first version was used for ever. A copy whose version has no
  name is fetched again once the server names its versions
- A change of `AWS_ENDPOINT_URL` or of the current folder in a running program counts for
  `stage()` and for datasets with a `cache_layout`, too. They gave the file of the same
  name from the server or folder before
- `stage()` fetches the new version of an object that changes while its transfer breaks
- Datasets, `stage()` and `make_loader(stage=...)` take a URL that ends with an extension,
  such as `https://.../a.fits[SCI]`, and fetch the file once for all of its extensions.
  They asked the server for a file with the brackets in its name
- A mistake with a file on a server, such as a wrong HDU, column, row or cutout, raises the
  same exception as with a local file, and the message has the URL. Some were a
  `RuntimeError`, or named a file in the cache
- Every error of a transfer names its URL. Refused connections, name servers that do not
  answer and timeouts at the start of a connection are tried again, as the document says.
  A file that is gone for good (`410`) is a `FileNotFoundError`, and a download that is no
  FITS file is a `FITSFormatError`
- URLs with blanks, accents and other letters beyond ASCII work
- `make_loader()` takes `sampler=` without `shuffle=False`
- `append_rows()`, `update_rows()` and their relatives find a column by the name that
  readers give it, also where two cards name it or a byte in the card is not allowed
- Unsigned integers and `int8` under a floating-point `format` are written as the numbers
  that they are. They were stored less the offset of their type, so that small `uint64`
  and `uint32` numbers beside it lost all of their digits: 3 was read as 0
- `uint16` numbers under `J`, `uint32` ones under `K`, and their like in any integer
  `format` that is not the one for their type are written as they are, too. With the
  offset of their type, Astropy could not read the column, and torchfits read `float64`
- Floating-point numbers beside a NaN go into columns of unsigned integers as they are.
  `append_rows()`, `insert_rows()` and `update_rows()` stored 9.0 as 0 or 16
- A fraction that `table.write()` drops for an integer `format` is warned about beside a
  NaN, too
- An integer that is too large for `float64` is a `ValueError` in a variable-length column
  with a null, also if the null is in another cell. It was rounded. Cells of one length
  keep it with a `TNULLn`
- `table.writer()` writes masked values as missing in a variable-length column, and not
  what is under the mask
- A column of polars or pandas in which all lists are missing goes into a column with
  cells of a fixed length. That was a `RuntimeError`
- `table.writer()` keeps every digit of the integers that follow a first batch in which
  all cells of a variable-length column are empty, and refuses integers that a column of
  floating-point numbers does not hold, also in lists. They were rounded
- The keywords of a column that `drop_columns()` and `insert_column()` left with the next
  one go with it: `TCNAMn`, `TCRDEn`, `TCSYEn`, `TRPOSn`, those with the letter of another
  coordinate system, such as `TCTYP2A`, and what VizieR and STILTS write, `TUCDn`,
  `TCOMMn` and `TUTYPn`
- `table.writer()` takes batches of lists of Python, Arrow, pandas and polars one after the
  other, and integers with nulls for a column of floating-point vectors
- Lists of booleans of Arrow, pandas or polars go into a column with a fixed number of
  them. `append_rows()` and its relatives took them for integers
- A mask of a row that is a masked array is kept in every function that writes rows or
  columns. The values under it were written
- A variable-length column without a single number has the type that Arrow, polars or an
  empty array says, in every function that writes rows or columns
- Missing cells and numbers in variable-length and complex columns are taken in every form,
  and complex ones are NaN in both parts
- A file that was cut off stays one when an HDU before the cut is changed. The missing
  bytes became zeros, and the file looked complete. A cut-off `.fits.gz` file is not
  written anew by `insert_hdu()`, `replace_hdu()` and `delete_hdu()`
- `table.read()` gives all texts of a cell that has several of them (`TDIMn`), also where
  NUL bytes end each one, as Astropy and fitsio write them. It gave only the first one
- `table.writer()` puts the texts of every batch into the places of the first one. Shorter
  ones moved to the left
- `replace_column()` with another number of texts in each cell writes the `TDIMn` for
  them, and with `dim=` a format that has room for it. A `dim=` that does not fit the
  `format=` of a new column is an error, and was written
- A copy of a table with such texts from Astropy or fitsio has texts, and not their bytes
  as numbers, and other columns of the table can be added and replaced. That holds for
  formats such as `12A4` without a `TDIMn`, too, and for `TableHDU.to_fits()`, which lost
  all but the first one
- `filter()` and `get_string_column()` of an opened table see the texts that `table.read()`
  gives: a NUL byte ends each one, and what is behind it means nothing. `to_arrow()` and
  `to_pandas()` do so with `header=`, and have a blank for a NUL without it
- The empty first HDU of an opened file stays without axes when `torchfits.write()` gets
  the file with a `header=`. It got `NAXIS = 1` and `NAXIS1 = 0`
- `append_rows()` and its relatives take the cells of an Arrow table with several axes,
  such as those of `table.read(shape_cells=True)`
- Integers above 2^53 beside a null in the lists of an Arrow or polars column keep all of
  their digits, or raise `ValueError` where only `float64` can hold the null. They were
  rounded
- `None` in a list of numbers is a null wherever the column has cells of a fixed length:
  in every function that writes rows or columns, and also for whole lists and for nested
  ones, whether they are lists of Python or a column of Arrow, pandas or polars.
  `insert_column()` and `replace_column()` take the vector and N-D columns of Arrow and
  polars with nulls. A row that is missing in them is an empty cell in a column of
  variable length
- The value for the nulls of a vector column fits the integer `format` of `schema=`. It
  was one for the integers in memory, and the write failed
- A later batch of a `table.writer()` can have lists of numbers for a column of any type
  that holds them, and `uint8` bytes for one with several texts in each cell
- `append_rows()` and `insert_rows()` take a table of pandas without rows
- Masked texts are blank in a new table. They were written as they were
- Tables in ASCII: `drop_columns()` leaves the bytes of all other columns alone, whatever
  order `TBCOLn` has and also where two columns share bytes. It could cut into the next
  column. `append_rows()` and `insert_rows()` work for such tables too, and nulls go into
  fields of one and two characters
- An `Ew.d` field of an ASCII table is `float64`. Numbers beyond 3.4e38 in narrow ones were
  infinite. An `Fw.d` field that is read as `float32` and holds such a number is an error
- `LONPn`, `RADEn`, `EQUIn`, `MJDOBn` and the other cards for the frame of a column follow it
  when a table gets others or loses some, and so do those of images in columns from 100 on,
  in their short forms (`1CTY100A`)
- Text columns of any length stay text when a table without rows is written again, or a
  stream begins with a batch without rows. They are also text in tables that are read with
  `shape_cells=True`, `read_astropy()` and others when another column has a `TDIMn`
- `TableHDU.append_rows()` takes lists and other tensors for `bfloat16`, and refuses NumPy
  arrays with masked values. The numbers under the mask became rows
- pandas: an index with large integers and nulls stays the index, with all digits
- `torchfits convert` compares the frame of single columns, the axes of images and spectra
  in cells, and `HJD` with `BJD`. The time for thousands of inputs does not grow with the
  square of their number any more
- An open file goes on with its HDUs, or says that they have changed, when another program
  and this one have changed it one after the other, or when it was replaced twice. It could
  give the pixels of another HDU
- `stage(refresh=True)` asks a busy server again
- An error of an object store is what its status says. The ids and times in its text could
  look like another status, so that a busy server was not asked again
- `torchfits cache prune` leaves the lock files of processes that are at work, is quick with
  thousands of files as well, and makes no files with `--dry-run`
- `Header.update()` keeps all blank cards of the other header
- An HDU without data (`NAXIS = 0`) stays one when an `HDUList` is written, compressed or
  not
- Keywords of an Astropy table such as `TEMP1` and `TIME3` are written. They were taken for
  descriptions of a column
- `append_rows()` can leave out a text column whose cells have any length
- Tables keep their units, nulls and keywords when they are written, as far as they have
  them: astropy tables, and Arrow tables that were read with metadata. Rows whose values
  are in another unit than their column are an error, and were appended as they were
- `write(compress=)` writes the `COMMENT` and `HISTORY` lines of a table once, not twice
- The header of `read(..., return_header=True)` has all `COMMENT` and `HISTORY` lines, and
  not only the last one. A file that was written with it lost the others
- A change of a file that ends with an error leaves the file as it was, also when the disk
  is full
- `write_subset()` keeps all digits of floats that go into an image of `uint64`
- A scan of a table whose header claims endless rows without any bytes is an error at once
- cache: Keep pinned and offline entries in cleanup_downloaded_file
- cache: Remove the older of two entries first when both were made within one step of
  the clock of the file system
- data: Ask the `__getitem__` of a subclass of `FitsTableDataset` for each row in loaders
  too. Before, they gathered the rows without it
- data: Give a `transform` rows of its own. Before, one that worked in place could change a
  table in memory, and with it the next epoch
- A read returns one version of a file when another program replaces the file at
  that moment. Before, a table could have the rows of one version and the length or
  types of the other, an image the header of the other, and an HDU that was asked
  for by its name could be another one. The HDUs of one call, such as
  `read(path, hdu=[1, 2])`, are of one version too.
- A read is done again if another program writes into the file meanwhile, and raises
  `FileChangedError` if what it reads keeps changing for two seconds. Before, it could
  return a mix of old and new bytes. A scan of a table, and a file from
  `torchfits.open()`, raise it if their next part would be of another version than the
  first one. [Files that stay open](architecture.md#files-that-stay-open) has the details.
- The commands of `torchfits` do not join two versions of a file either. `convert`,
  `compress`, `decompress`, `copy`, `arith` and `setkey` end with exit code 3, and write
  nothing, if another program changes the file meanwhile.
- Threads that change one file wait for each other. Before, changes could get lost.
- Children of a process that has read files can read after `os.fork()`, also when
  other threads were reading at that moment.
- io: Return one version of a file that is replaced while it is read
- core: Count the HDUs of a file with an absurd size without an overflow
- io: Let threads that change one file wait for each other
- io: Take odd arguments of read_cutouts, or say what is wrong with them
- core: Let forked children read, and keep one file open over a scan
- table: Read the rows of a table through the handle that read its header
- cli: Name a missing file or a table when cutout looks for the image
- table: Name the column that cannot be written
- errors: Say where the image is when a cutout or a dataset gets no image
- io: Read a list with tables from one version of a file
- io: Read an image with its header on macOS
- io: Move more than 2 GiB at once on macOS
- header: Keep the end of a text that has no room in one card because of its quotes, which
  take two characters each, or because of a `HIERARCH` name. It was lost without a word.
  Where a name leaves no room for its text at all, that is a `ValueError`
- io: On macOS, a worker of a `DataLoader` made by a `fork` can unpack large `.gz` files, and
  open images on shared storage, if its parent has done so too. A signal could end it

### Performance
- Reads of a table on a server whose rows are in the cache already take the cards of its
  header apart once, and not each time: 100 rows of a table with 207 columns take half as
  long as before.
- Partial reads work for servers that give a `Last-Modified` and no `ETag`, if the file is
  older than a minute. The images of WISE at IRSA are such files: a header of an atlas
  image brought all 67 MB in 18 s, and takes 0.8 s now.
- `read_cutouts()` of an image on a server fetches all cutouts at the same time, and not
  one after the other: 32 of a Euclid mosaic of 1.5 GB take 1.7 s, where 8 took 3 s.
- Scans of a table on a server fetch more rows at a time, the longer they go on. 200,000
  rows of the DESI catalog in small batches take 17 s instead of 29 s.
- `table.scan(url, where=...)` gives its first rows before all of them are here.
- A server that does not know `Range` and sends the whole file is asked for it once, and
  not twice. Services that make a cutout for each request need seconds for it.
- Read an image and its header in one step. That takes a sixth of the time for a small
  image, and a fifteenth if its header has 150 cards
- Take a window of an open image, as in `hdul[0].data[3:9, 4:9]`, in half the time
- Write each keyword of a new header once, and look at the cards of a header together. A
  small image with a header of 150 cards takes a sixth of the time, and a table a quarter
- Change a card of a header in half the time
- Copy an HDU to a new file past the page cache with `torchfits copy`, in a third of the
  time where the disk is fast
- Read a cutout from an open image without a second look at the file
- Keep the rows of an open compressed image unpacked that small cutouts want often. One
  cutout after the other can then be as fast as from a plain image
- Read an image or cutouts for a GPU by the short way that an image on the CPU takes
- Find the free room of a header without a walk through all HDUs before it, so that a new
  keyword in a late HDU takes half the time
- Read a small table from the read cache with less work around the copy
- Fetch parts of remote files as fast with many files in the range cache as with few. Each
  fetch looked at all of them, which took 31 ms with 5,000 files
- Cut windows out of a compressed image on a server with two requests instead of three:
  the first one mostly brings the places of the tiles along
- Move the data of a file once instead of twice when its checksums need another
  block of the header
- Keep the checksums of an HDU up to date from the bytes that a change replaces,
  instead of reading all its data again: header edits, and appended, inserted,
  updated and deleted table rows

### Docs
- `example_archive_in_parts.py` reads galaxies of Euclid and redshifts of DESI from files
  of 1.5 GB and 22 GB that stay in their archives, and
  [Archives without a download](api-remote.md#archives-without-a-download) says what such
  reads cost.
- Say that bolide's lock is held over a fork too
- io: Say how far bolide keeps threads apart
- Give the speed of the stamps under heavy load too
- Say which files stay open, and what threads and forks may do
- Point to read_cutouts() and to the stamps of a catalog
- examples: Cut many stamps with read_cutouts()
- Say what is true of 2.0
- Go from RA and Dec to stamps and training batches
- Begin with pages that run as they stand
- Describe the file names and URLs of 2.0

## [1.4.2] — 2026-12-30

Final release of 1.4.2rc1, with no code changes. It fixes bugs of 1.4.1 and
bundles CFITSIO 4.8.0 with 46 local patches (1.4.1: 4.7.0 with 43). The public
API is unchanged.

See **1.4.2rc1** below for the fixes. The
[upgrade guide](compatibility.md#upgrading-from-141) describes the results that
change.

The full wheel matrix was built and tested from the candidate, with PyTorch
2.12 and 2.15:
- Linux x86_64 and aarch64, and macOS arm64;
- one `cp311` wheel and one `cp312-abi3` wheel per platform.

## [1.4.2rc1] — 2026-12-30

1.4.2 is a bug-fix release of 1.4.1 with a newer CFITSIO. The public API is
unchanged. It bundles CFITSIO 4.8.0 with 46 local patches (1.4.1: 4.7.0 with
43); `extern/patches/UPSTREAM.md` lists the reports drafted for upstream.
The [upgrade guide](compatibility.md#upgrading-from-141) describes the results
that change.

### Fixed

- io: Let threads that change one file wait for each other

  Appending rows from several threads could end the process or lose rows, and
  inserting HDUs could lose HDUs or fail. This holds for every edit of a file
  by its path (`append_rows` and the other table edits, `update_header`,
  `insert_hdu`, `replace_hdu`, `delete_hdu`, `write_subset`, checksums).
  Changes of different files still run side by side.
- core: Let forked children read while the threads of the parent did

  The workers of a `DataLoader` could wait for ever for a lock that a thread
  of the parent held when they were forked, or for a download it had begun.
- header: Continue a text that a HIERARCH card cannot hold

  A text too long for its card, because the keyword is a long one or the text
  has quotes, was cut without an error. It goes on in `CONTINUE` cards now. A
  keyword so long that its card has no room for a text raises `ValueError`.
- io: Write tensors with the signs PyTorch keeps in a flag

  Images and columns made with `x.conj()` or `x.conj().imag` were written with
  the other sign, or refused.
- data: Read a FitsTableDataset subclass and keep its table unchanged

  A loader calls the `__getitem__` of a subclass, and a `transform` that
  changes its row in place no longer changes the table in memory.
- cfitsio: Compare the pixels in a tile with the size of the tile

  A damaged compressed image could write past the buffer of a tile, crash the
  read, or return memory that was never set as pixels. It raises
  `RuntimeError` now. A gzip-compressed `int64` image with a `BSCALE` or
  `BZERO` returned such memory, too, and has its values now.
- cfitsio: Do not write past the buffer of an HCOMPRESS tile with one row
- cfitsio: Refuse an HCOMPRESS tile with too many bit planes

  It gave wrong pixels without an error.
- cfitsio: Stop the size of a data unit from overflowing
- cfitsio: Keep reads apart in the cache of decompressed tiles

  Only users of the C++ library could get the null value or the scaling of the
  read before.
- cfitsio: Read valid compressed images that it refused or misread

  Images of 4 or 5 dimensions, `int64` tiles, tiles stored without
  compression, and float images with a `BSCALE` or with integer tiles. An
  image of 6 dimensions raises an error; it gave memory that was never set.
- cfitsio: Keep the message about a too large number in its buffer

  Only users of the C++ library could get there: a keyword above 2^64 read as
  an unsigned 64-bit integer wrote up to 10 bytes past a buffer.
- ztable: Refuse a compressed table whose heap size overflows
- io: Read one version of a file that another program replaces

  A read of several HDUs, of an HDU by name, of data with their header or with
  `where=` could join the header of one version with the data of the other.
- io: Keep a scan to its file when a link goes to another one

  With a symbolic link that another program kept changing, a scan could go on
  with rows of the file that the link had named before.
- io: Keep open files, datasets and commands to one version of a file
- errors: Say where the image is when a cutout or a dataset gets no image

  An image dataset returned empty tensors for the first HDU of a `.fits.fz`
  file. It raises `HDUTypeError` now, which names the HDU with the image.
- table: Name the column that cannot be written
- table: Write cells of many numbers without taking each one in Python

  A variable-length column given as NumPy arrays took seconds: 11 s for 8
  cells of a million integers. It takes 0.1 s now.
- table: Read tables that have a column without elements

  None of the columns could be read when one of them had a width of 0, as in
  `TFORM3 = '0E'`.
- table: Read and copy every text of a cell that holds several

  A string column with `TDIMn = '(4,3)'`, as Astropy and fitsio write it, gave
  only the first text of each cell, also to `where=`. It gives all of them in
  one string now, each filled up with blanks. Such a column was copied as
  bytes, and a change of any column of its table failed.
- table: Store the texts of an array, not how Python prints it

  `append_rows`, `insert_rows` and `update_rows` wrote `['m', 'nn'` into a
  string column with several texts in each cell. A masked text was written with
  what the mask hides, or blanked the others of its row, and `replace_column`
  cut texts that are wider than those before.
- table: Keep the places of shorter texts in a later batch

  `table.writer` laid out each batch of a column with several texts in each cell
  by its own longest text, so that `['x', 'y', 'zz']` after wider texts read as
  `['x y ', 'zz', '']`. A batch with another number of texts raises
  `ValueError`.
- table: Refuse a file name that selects another HDU than hdu=

  `delete_rows("cat.fits[T2]", 0)` deleted a row of HDU 1, and the reads and other
  edits of tables took HDU 1, too. They raise `ValueError`, which says what to
  pass. Threads that edit a file under several such names wait for each other.
- io: Refuse an edit that would fill up a file that was cut off

  Rows or header cards that needed more space moved the HDUs behind them. When
  the last of these ended early, as after an interrupted copy, its missing data
  became zeros and the file read as whole. It raises `TruncatedFITSError` now.
- table: Refuse astropy values in another unit than their column

  `append_rows`, `insert_rows`, `update_rows` and `replace_column` stored 5000 m/s
  in a column in km/s as 5000.
- header: Keep every blank card in Header.update
- hdu: Write the empty primary of an opened file with NAXIS = 0

  A file opened and written again had NAXIS = 1 and NAXIS1 = 0 there.
- table: Add and change rows of a table with a PA column

  This raised TypeError, also for rows without a value for that column.
- table: Refuse integers that a null in their list would round

  2^60 + 1 became 2^60 in Arrow, pandas and polars columns of lists.
- table: Keep 64-bit integers of Arrow lists exact in added rows
- table: Keep the values beside a null in an unsigned column

  `update_rows` stored 5 as 2^63 + 5 in a `uint64` column, and floats with a NaN
  became 0 or were rounded in `uint32` and `uint64` columns.
- table: Replace a signed-byte or unsigned column by nulls only
- table: Write a missing cell of a vector column as nulls, not as zeros

  This is for lists with `None` under a format such as `3E`. A masked value in a
  later batch of `table.writer` was written as the value under the mask.
- table: Take booleans in the lists of an object column for changes of rows

  `update_rows` raised RuntimeError after it had changed a part of the file.
- table: Store unsigned integers under a floating-point format as they are

  `schema={"v": {"format": "D"}}` with `uint64` values, or `"E"` with `uint32`
  ones, read back 100 as 0.
- table: Keep or refuse 64-bit integers in later batches of a stream

  `table.writer` rounded 2^60 + 1 to 2^60 after a first batch of empty lists or of
  floating-point numbers.
- table: Keep the sign of int8 values in rows added to other columns

  `append_rows`, `insert_rows` and `update_rows` stored -1 as 255 in columns of
  larger integers and of floating-point numbers, and in ASCII tables.
- table: Keep large unsigned integers beside small ones in added lists

  `append_rows` and its relatives rounded `[2**63 + 1, 3]` in a variable-length
  column.
- table: Write missing complex numbers in lists as NaN in both parts
- table: Keep the type of an Arrow or polars list column without a value

  It became `float32` or text, and `uint32` rows that were appended were rounded.
- remote: Begin a download again when the server has another version of the file

  A download that was cut and went on later could have the first part of one
  version and the rest of another, if the server ignores `If-Range`. The copy
  went into the cache as good.
- data: Let forked workers begin without the locks and slots of their parent

  A worker of a `DataLoader` could wait for ever when a thread of the parent
  marked a file as complete, or when 64 downloads ran there, at the moment of
  the fork.
- remote: Open a new connection when the server has closed the idle ones

  After a pause of some seconds, a download or a read of a URL could fail with
  "Remote end closed connection without response", because every try took the
  next old connection.
- cache: Keep the copy and the pin of a file while a refresh fetches it

  When the download failed, `stage(refresh=True)` had already removed the good
  copy, and after a download that worked the file was no longer pinned. A file
  from a server that sends neither `ETag` nor `Last-Modified` is fetched again
  now: one of equal size counted as unchanged.
- cache: Keep every file that `stage(pin=True)` fetches

  With more files than the budget of the cache, a file could be evicted between
  its arrival and its pin. `stage` then returned names of files that did not
  exist.
- cache: Pin a decoded entry that another process has just made

  `stage(decode=..., pin=True)` waited for ever when it had waited for another
  process that made the same entry.
- data: Fetch the files that the sampler picks, not their neighbours

  Each item of a map-style dataset over URLs also began the download of the next
  16 to 64 files of the list. A shuffled loader, a `Subset` or a
  `DistributedSampler` downloaded files that nobody asked for, and with a cache
  smaller than the set the same file many times. Now the files of a batch are
  fetched together, and those after it only while items are read in order.
- data: Fetch a file again that left the cache before a dataset read it

  Iterable datasets, `FitsMultiBandDataset` and datasets with `cache_layout`
  stopped with `FITSFileNotFoundError` when another worker or job had evicted
  the file in between. Map-style image datasets already did this. A table
  dataset also fetches its file again between two epochs.
- remote: Leave other files in the folder of `TORCHFITS_RANGE_CACHE` alone

  When that folder also held FITS files of its owner, the budget of the cache
  removed them, as entries that nobody had used for longest.
- remote: Close the files of the range cache, and keep it to its budget

  Every URL that was read in parts kept a file open until the process ended, so
  about 1000 URLs ended in "Too many open files". Files that had been evicted
  still took room on the disk. The cache also passed its budget
  (`TORCHFITS_RANGE_CACHE_BYTES`) after reads of many small files.
- remote: Go on with a scan of a URL when its local copy is evicted

  `table.scan(url)`, `scan_torch` and `table.reader` stopped with "Could not
  open FITS file" when another program, or a read of other files in the same
  one, had removed the parts that were here. A long scan now also keeps them
  from eviction while it uses them.
- remote: Read a URL again when its local copy was evicted between two steps

  A read of several HDUs, or of a table with variable-length columns, fetches
  its parts in steps. If another program evicted the parts of the first step
  meanwhile, which takes a step of more than 30 seconds, their pixels or rows
  could be zeros, without an error.
- remote: Try again after a server error, whatever the object is called

  A "503" from an object store counted as a refused key when the name of the
  object had a "403" in it, or a word such as "forbidden", and was not tried
  again.
- remote: Keep objects of the same name on other servers apart in the cache

  After a change of `AWS_ENDPOINT_URL`, or of the endpoint or account for `gs://`
  and `az://`, a read returned the copy that the cache had from the first server.
- remote: Read from object stores in workers that were forked

  When the parent process had read an `s3://`, `gs://` or `az://` object, forked
  workers of a `DataLoader` waited for ever on their first one: the threads of
  `obstore` do not exist in a child. The child now loads a copy of the library.
- remote: Try again when a server refuses or resets a connection

  Only connections that broke later were tried again (`TORCHFITS_FETCH_RETRIES`),
  so one refusal by a busy server ended a read, a download or an epoch.
- table: Keep all keywords of a column with it when `drop_columns` removes others

  `TCNAMn`, `TRPOSn`, `TCRDEn`, `TCSYEn`, every keyword with the letter of a
  second coordinate system (`TCTYPnA`), and `TUCDn`, `TCOMMn` and `TUTYPn` of
  VizieR and STILTS kept their number, and were then about the next column.
  `insert_column` left the last three behind, too.
- table: Keep the masks of masked arrays in a list

  `append_rows`, `insert_rows`, `update_rows`, `insert_column` and
  `replace_column` wrote the numbers below the masks. In every function that
  writes, `numpy.ma.masked` in a list, as `list()` of a masked array has it,
  rounded integers above 2**53 beside it, and `table.write` stored 0 for it.
- table: Refuse a missing row in a stream whose column has no `TNULL`

  `None` for a row of `table.writer`, in a column with several integers in each
  row whose first batch had no such row, was stored as `-2**63`.
- data: Look for a relative path in the current folder

  After `os.chdir()`, a dataset with `cache_layout="fits"` or `"blocks"` gave
  the image of the folder in which it had read this name before.
- remote: Try again when an object changes while its transfer breaks

  `stage()` and the reads of `s3://`, `gs://` and `az://` objects ended with
  "request or response body error".
- cfitsio: Keep the pixels of wide 16-bit images in HCOMPRESS_1

  In tiles of more than 8192 columns whose two halves differ by much (-32768
  and 32767, or 0 and 32767 beyond 16384 columns), CFITSIO's encoder read
  outside of a table. Pixels came back as others, without an error, or the
  process crashed. The default tiles are 16 whole rows.
- compress: Keep the 16-bit pixels of very wide images in HCOMPRESS_1

  CFITSIO adds up such pixels in 32 bits, which are not enough for tiles with
  a side of more than 32768 pixels. In an image of 70,000 columns, all pixels
  with values around 10,000 came back as others, without an error. The default
  tiles of such images are narrower now, and a longer `tile_shape=` raises
  `ValueError`. Files of astropy with long tiles, which are right, are read
  right.
- compress: Leave ZSCALE and ZZERO out of a compressed image

  These cards hold for the pixels of all tiles. A header that had them, such
  as `header={"ZSCALE": 2.0}`, made every reader multiply all pixels of the
  compressed image by the value. Other images keep them.
- cfitsio: Keep the pixels of tiles that cannot be quantized

  With steps finer than the floats themselves (values of 1e13 and
  `quantize_level=1e5`), the lowest pixels of a tile came back as NaN or 0.
  In a tile with values close to the largest float, pixels came back as
  infinity or NaN. Such tiles are stored without loss now.
- compress: Write compressed images with more than 4 GiB of tiles

  They failed with "datatype conversion overflow" at 4 GiB, because the
  offsets of the tiles had 32 bits. astropy crashed for the tiles after the
  first 2 GiB of a file. An image that can need more than 2 GiB has offsets
  of 64 bits now (`1QB`).
- compress: Take images of any height in HCOMPRESS_1

  With the default tiles, images of some heights, such as 257, 513 or 2721
  rows, failed with "error compressing image": tiles of 16 rows, or of 17,
  left fewer than the 4 rows that HCOMPRESS_1 needs for the last tile. Such
  images have tiles of up to 30 rows now.
- image: Quantize the pixels of a compressed stream once

  CFITSIO makes some HCOMPRESS_1 tiles longer than the 16 rows of the default,
  or than `tile_shape=`, so that the last one is not too short: 17 rows for an
  image of 2049. `image.writer` wrote such tiles in two parts, which quantized
  the pixels of float images twice and wasted space in the file. `tile_rows`
  gives the height of the tiles in the file now.
- io: Keep undefined pixels of images quantized with huge steps

  In a compressed `float32` image of astropy whose steps are 1.6e29 or more,
  such as one with values around 1e30, the undefined pixels came back as
  minus infinity. They are NaN now, as in astropy.
- transforms: Keep the gradients beside a missing pixel

  One NaN or masked pixel could make the gradients of a whole network NaN,
  with `SigmaNormalize(stat="std")`, `ArcsinhStretch` and the inverses of the
  stretches. The gradient of `LogStretch.inverse()` was an error.
- transforms: Take the ivar back in the inverse of a stretch

  With `propagate_ivar=True`, `inverse()` left the `ivar` of the stretched
  pixels, which can be thousands of times off.
- transforms: Leave a pixel that lacks a band without a color

  `lupton_rgb` gave such a pixel the values 0, NaN and 0. All three are NaN now.
- image: Keep the place on the sky of every cutout and section

  A section with steps or a reversed axis had the wrong coordinates if the header
  has `PCi_j` or SIP, and every cutout if `CRPIXn` or `CDELTn` is missing. A
  section made NaN of infinite pixels, and `[0:3,*]` was most of the image in
  reverse; it is an error now.
- table: Write a missing category as a null and not as the last one

  A null in an Arrow dictionary column (`pyarrow` makes them of categories in
  Parquet files) became the last category of the table with `table.write` and
  `table.writer`, in columns of texts and of numbers. Columns of runs, string
  views and binary values of a fixed size can be written, too.
- table: Keep large integers that insert_column gets as Python objects

  An array of objects with integers beyond `int64` became a rounded `float64`
  column.
- cli: Refuse to convert tables into one whose columns mean other things

  `torchfits convert a.fits b.fits all.fits` put fluxes in mJy behind fluxes in
  Jy, times behind those of another reference date, and pixels of an event list or
  spectra behind those of other places or wavelengths. It names the column now.
  An HDU without a table, as with `-e 0`, is an error and no longer an empty file.
- cli: Compare each table of convert with all before it

  Two tables in Jy and mJy were joined behind a first one without a unit. The same
  unit in other words, such as `sec` and `s`, is no longer refused.
- cli: Transform the first image of a file

  `torchfits transform image.fits.fz` took the empty primary HDU and wrote an image
  without pixels.
- table: Keep the value of large integers beside nulls in pandas

  pandas makes `float64` of an integer column with nulls, which rounds integers
  beyond 2^53, such as identifiers of Gaia. Such a column is `Int64` or `UInt64`
  in the frame of `to_pandas` now. `self_destruct=True` ended the process.
- table: Tell the scale of the dates in a VOTable and in astropy

  With `time_columns=`, a VOTable had dates in TT or TDB without their scale, and
  its readers take such dates for UTC, 69 seconds off. It has a `TIMESYS` element
  now. In an astropy table, the dates had the unit `s` and were Python objects when
  one was missing; they are dates with their scale in `meta` now.
- table: Find the members of a group whose location has escapes

  `group_members` took `raw%20data/a.fits` for the name of the file.
- cache: Keep parts of remote files on CephFS too

  With the cache on CephFS, such as CANFAR's `/arc`, each partial read of a file on
  a server fetched the whole file: CephFS counts the parts of a sparse file that
  nobody has written. The limit of the cache counts the fetched parts there.
- transforms: Keep weight maps of integers

  The `ivar` that a transform scales was cut to integers, mostly to 0, which means
  that there is no data. `ivar_from()` and `sigma_from()` squared integers in their
  own type, so that 20 became 144 in `uint8`.
- data: Give each worker and rank its own random numbers

  Two of four DataLoader workers of `FitsStagedCutoutIterableDataset` had the same
  seed in every epoch, and all ranks had it. They drew the same cutouts.
- cli: Remove only files of the cache with cache prune

  In a folder of `stage --to`, it removed files such as `.settings.json`, and every
  old file with `.partial` in its name.
  The command stopped halfway where a folder lists a partial before its `.meta`, as
  on macOS.
- remote: Ask a busy server again before stage(refresh=True) gives up

  One 503 for the version of one file made the call fail.
- io: Write the parameters of random groups exactly, or not at all

  `PSCALn` and `PZEROn` lost their last digits. A parameter that integers cannot
  hold became 0, or was rounded.
- table: Keep large integers in categories of pandas with missing cells

  `to_numpy` of pandas makes `float64` of them, which rounds integers beyond 2^53,
  also in `append_rows`, `update_rows`, `replace_column` and `insert_column`.
- table: Keep large integers of scans and of cells with several in pandas

  `to_pandas` of a scan or of a list of batches chose the type of a column for each
  batch alone, and rounded integers beyond 2^53. In cells with several integers
  (`2K`, `PK`) and in an index they were rounded beside nulls.
- table: Drop a column of an ASCII table without bytes of other columns

  The columns can have any order in the rows and share bytes, such as a date and its
  month. `drop_columns` could take a sign, a letter or more of another column.
- table: Keep the texts of new rows where another column has the same bytes

  `append_rows` and `insert_rows` wrote the default of a column that the rows leave
  out over the value of the column that has its bytes, in ASCII tables such as those
  with a date and its month.
- table: Read all numbers of Ew.d fields in ASCII tables

  With up to 6 decimals they were `float32`, as CFITSIO has it. Luminosities such as
  `1.2E+45` were infinite, numbers below 1e-45 were 0, and dates lost their digits.
- table: Let every card of a column go with it

  Cards such as `TPCn_k`, `TCDn_k`, `TPVn_m`, `1CTYPn`, `LONPn` and `RADEn` stayed at the
  number that they had when columns were dropped, inserted or written in another
  order, so that an event list had other places on the sky.
- table: Keep texts of any length when a table is written again

  A column with the format `PA` or `QA` became one of bytes (`PB`) when an open table, or
  one with the header that it was read with, was written. Without rows, such columns
  and lists of numbers became `D`.
- table: Refuse values that a column in memory cannot hold in append_rows

  `TableHDU.append_rows()` stored 40000 in a 16-bit column as -25536, NaN and 1.9 in an
  integer column as other numbers, 1e300 in `float32` as infinity, and cut the texts of
  NumPy to the width of the first ones. The first of these is a `ValueError` now, and
  texts are kept.
- hdu: Keep the HDUs of open lists right when this process changes the file

  An open `HDUList` found its data by the numbers that the HDUs had at first. After
  `insert_hdu` or `delete_hdu` it gave the pixels of another HDU, and a list in
  another order that was written twice over its own file swapped two of them.
  `hdul[1].data[...]` failed with "FITSFile is closed" after any change of the file.
- remote: Ask a busy object store again whatever numbers are in its answer

  A `403` in the id of a request or in a time (`in 403.2ms`) turned "503 Service
  Unavailable" into a refusal, which nobody asks again.
- cfitsio: Read the right pixels from a file that was open at a fork

  A process and its forked children, such as the workers of a `DataLoader` on
  Linux, shared one position in a file that was open before the fork, if it is
  on a local disk. Cutouts from `hdul[n].data`, and from `open_subset_reader`
  of a compressed image, then had pixels of other places, without an error, or
  failed to decompress.
- core: Let a forked child read files that a thread of its parent was reading

  A child waited for ever for an open file (an `HDUList`, a cutout reader or a
  table reader) that a thread of the parent was reading at the moment of the
  fork. The fork waits for these reads now.
- io: Leave the unfinished files of a process to it alone

  A forked child that dropped, left or closed a `table.writer()` or an
  `image.writer()` of its parent removed the unfinished file, or published it,
  and what it wrote went into the file of the parent. Its `write()` and
  `close()` raise `RuntimeError` now. A child that ended removed the files that
  `stage(cleanup=True)` had fetched for the parent.
- data: Give each rank its own part however it and its workers start

  Without a rank in the environment, DataLoader workers of the start methods
  `spawn` (macOS) and `forkserver` (Python 3.14) did not know the process group,
  so each rank read all samples of an iterable dataset. A script under
  `sbatch --ntasks=4` without `srun` read a quarter of them, and all processes
  of `mpirun` in such a job read the same quarter.
- cache: Write one download from two computers into two files

  Two computers that staged the same file into one folder, with `stage(to=)` or a
  dataset's `cache_dir=`, wrote into the same unfinished file if the file system
  keeps locks to one computer, and what came of it could be taken for whole. Such a
  file has the name of the computer now, as in the shared cache, and a file must
  have the size that the server has named.
- cache: Let several users share a cache folder

  Where a node has its own disk, the second user got `PermissionError` for each file
  that another one had fetched, and also when they read a part of such a file from
  the web. Their job can copy the file now, take the lock of another user, and
  begin a download again that a killed job of another user has left.
- cache: Keep the shared copy of a file until a node has copied it

  With a shared cache folder and a disk of its own in each computer, another
  computer that made room for its own files could remove a file from the shared
  folder before it had been copied. That was a `FileNotFoundError`, and in a
  DataLoader worker the end of the training.
- data: Read an item again that another process has just fetched again

  If a cached file was gone when a dataset opened it, and another process had
  fetched it again a moment later, that was a `RuntimeError` and the end of the
  training. Only a file that stayed away was read again.
- cli: Keep files in cache prune that were pinned after it had looked
- cli: Read long headers with torchfits probe

  It fetched two header blocks, which have room for 72 cards, and gave up on any
  longer header, as most files of archives have. The default of `--header-bytes`
  is 115,200 now, for 1,440 cards.
- transforms: Move and blank unsigned integers with PyTorch 2.12

  Crops, flips, turns and cutouts of `uint16`, `uint32` and `uint64` images raised
  `NotImplementedError` with PyTorch 2.12, the oldest supported one, and so did
  most transforms with a weight map of these types.
- warnings: Name the line of the program in every warning about a value

  Python shows a warning once for each line. Warnings about texts that were
  cut and about a dropped `BLANK` named a line of torchfits, so that a program
  saw the first one only.
- cache: Remove the older of two entries first within one clock step
- cache: Keep pinned and offline entries in cleanup_downloaded_file
- io: Move more than 2 GiB at once on macOS

  Reads and writes of table rows, compressed tables and cached files failed
  there. On Linux, a range of more than 2 GiB of a cached remote file came
  back short.

### Dependencies

- cfitsio: Bundle CFITSIO 4.8.0

  4.8.0 has the fixes of nine patches that torchfits carried. By itself it
  cannot write a quantized float image with the default dither seed; the
  bundled one can. A build against your own CFITSIO 4.8.0 has that fault.

## [1.4.1] — 2026-12-15

Final release of 1.4.1rc1, with no code changes. The full wheel matrix was
built and validated from the candidate:
- Linux x86_64 and aarch64, and macOS arm64;
- one `cp311` wheel and one `cp312-abi3` wheel per platform.

The candidate wheels were installed and tested on PyTorch 2.12 and 2.15.
See **1.4.1rc1** below for the fixes, the results that change and the three
additions. The benchmark scorecards of the candidate against 1.4.0 and peer
libraries are in
[torchfits-harness](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md).

## [1.4.1rc1] — 2026-12-15

### Changes from 1.4.0

1.4.1 fixes the bugs found by a full audit of 1.4.0 and by independent
reviews of those fixes: 383 fixes, 358 of them with a test shown to fail
without the fix. The public API is unchanged but for three additions,
listed under **Added**. Some reads and writes of valid files now give
different values, dtypes or cards. Those changes are listed under
**Results that change** below.
It bundles CFITSIO 4.7.0, as 1.4.0 did, with 43 local patches (37 in
1.4.0); `extern/patches/UPSTREAM.md` lists the reports drafted for upstream.

### Results that change

- ASCII table fields are typed by their width, as CFITSIO does: `Iw` is
  int16 up to 4 digits, int32 up to 9 and int64 beyond, and wide `Fw.d` and
  `Ew.d` fields are float64. `I10` and wider fields, read as int32 before,
  read as int64, exactly: CFITSIO's converter summed the digits in a double
  (1234567890123456789 read as 1234567890123456768). `F`, `E` and `D`
  fields read as the float nearest the number they spell, where CFITSIO's
  converters could be 2 ulps off (`-2.03D+02` read as -202.99999999999997),
  and floats written to an ASCII table are `E24.16` (float64) or `E16.8`
  (float32), which give every value back; `E25.15` and `E15.7` did not.
  The schema and empty reads, which typed a field by its binary-table code,
  now agree with full reads.
- `TSCALn` and `TZEROn` on an ASCII field are a plain linear map, whatever
  their values: `table.read` returns float64, as tensor reads did. 1.4.0 read
  an `I4` field under `TZERO = 32768` as a uint16, an `I5`–`I9` field under
  2^31 as a uint32 (`I20` under 2^63 as a uint64), and wider fields under
  32768 as a uint16 that wrapped values past 65535. Integers beyond 2^53 in
  magnitude are refused for ASCII tables, which CFITSIO stores through
  float64.
- Integer images with an unsigned offset (`BZERO` of 32768, 2^31, 2^63 or
  -128) and an integer `BLANK` read as float with NaN at the blank pixels.
  `BLANK` is compared with the stored code. Previously the blank pixel came
  back as a valid unsigned value.
- An image's null code is its last `BLANK` card, as CFITSIO and astropy
  read it, and only when that card holds an integer. 1.4.0 decided from the
  first card: `BLANK = 'x'` then `BLANK = 2` kept the 2s, and `BLANK = 2`
  then `BLANK = 'x'` read as float with nothing nulled.
- `TFORM U` columns read as uint16 and `TFORM V` columns as uint32 on
  every path, and filters compare them unsigned: 1.4.0 read 40000 in a `U`
  column as -25536. `PU`, `PV` and `PW` cells read as uint16, uint32 and
  uint64; 1.4.0 read `PV` cells as float32 and refused `PU` cells.
  `TFORM S` columns read as the int8 bytes they store, and filters compare
  them as int8. `1PK` columns with `TZERO = 2**63` read as uint64, like
  fixed `K` columns.
- Variable-length columns with an offset convention read in their integer
  dtype (`1PB` with `TZERO = -128` as int8, `1PI` with 32768 as uint16,
  `1PJ` with 2^31 as uint32), not float64. int8 variable-length cells are
  written with `TZERO = -128` and read back signed; 1.4.0 stored them as
  uint8, so -1 read back as 255.
- A `BSCALE` or `BZERO` that is no number (`BSCALE = F`, a quoted `'2.0'`)
  is read as CFITSIO reads it on every path: it counts as 1 or 0, and the
  other card still applies. 1.4.0 applied `BZERO` on some paths only.
- Headers: `read_header`, `open()` and `read(..., return_header=True)` map
  every card alike. A repeated keyword keeps its first value everywhere, an
  unquoted `+inf` or `nan` stays text, HIERARCH values are typed the same on
  every path, `COMMENT =` cards are commentary and a `CONTINUE=` card is a
  value card, as in CFITSIO. `read_keys` returns what `read_header` returns
  for every key, `read(..., fast_header=False)` returns the same typed
  header as the default, and every writer writes a repeated keyword with
  the first value, the one `read_header` shows. Every writer takes the
  `KEY_COMMENT` entries of a header from `read(..., return_header=True)`
  back as the comments of their cards, and drops the entry of a card it
  drops; 1.4.0 wrote each as a `HIERARCH KEY_COMMENT` card. A repeated `BSCALE` or
  `BZERO` scales an image by the card CFITSIO and astropy apply (the last,
  or the first in a tile-compressed image); 1.4.0 read the image with the
  first. `DataView.dtype`, the image metadata, the header transforms and
  copies of the image use the same card, and copies and random groups null
  pixels by the last of a repeated `BLANK`, as reads do.
- Writes: a `header=` that declares axes (`NAXIS` > 0, as a header copied
  from an image with `read_header` does) given for an HDU with no data,
  such as the `TensorHDU(header=Header())` primary of a list, raises
  `ValueError`, as that HDU's own header did in 1.4.0. 1.4.0 wrote the list
  form as an empty HDU with the other cards, and failed on an `HDUList`
  with "No file handle available". Drop the `NAXIS` cards to write such a
  header on an empty HDU.
- Table writes: a `TZEROn` card in `header=` is the offset of an int8 or
  unsigned column of a binary table on every table writer, as a schema
  `bzero` is. The column stores `value - TZERO`, so uint16 under
  `TZERO1 = 0` is written as `J` and reads back as int32 with the same
  values. 1.4.0's `table.write` kept the card but stored the values
  shifted, so 32768 read back as 0, and `table.writer`, `write(dict)` (a
  list of tables with `compress=` too), `HDUList`, `insert_hdu` and
  `replace_hdu` dropped the card, so the column read back as uint16. A
  header that also gives the column's `TFORMn`, as one read from a file
  does, describes the column as it was stored: its `TZEROn` is no offset,
  and the column is stored with its own dtype's convention, as 1.4.0 did on
  every writer but `table.write`. A `TZEROn` on any other column is
  dropped, as 1.4.0 did in binary tables; ASCII tables drop it too, where
  1.4.0 kept it and read the column back offset by it.
- Table writes: a header that names its columns (`TTYPEn`, as one read
  from a file does) annotates the written columns of those names on every
  table writer: the `TUNITn`, `TNULLn`, `TDISPn`, `TZEROn` and other column
  cards of a header column go to the written column of its name, in column
  order, and those of a named column not written are dropped. Every
  `TTYPEn` names a column, past the header's `TFIELDS` too. 1.4.0's
  `table.write`, `table.writer` and `torchfits.write` gave the cards by
  position, so a subset or reordered table took another column's cards:
  under the source's `TNULL1 = 7`, the valid 7s of the column written first
  read back as null. `HDUList`, `insert_hdu` and `replace_hdu` dropped the
  cards of a column not written in its place, and `TableHDU.to_fits` those
  of a column named past `TFIELDS` or not named at all. A renamed column no
  longer takes the cards of its old name: rename its `TTYPEn` in the header
  too, or use `TableHDU.rename_column`. A card of a column the header does
  not name (`TUNIT3` with no `TTYPE3`) still annotates the written column
  in its place, unless that column is another header column's by name, and
  so does every card of a header without `TTYPEn` cards.
- Table writes: a header's `TNULLn` is written only where it is still the
  null the column is stored with. A `schema=` null, and the null
  `table.writer` picks for a column with nulls, win over it; a binary
  table's floating-point column takes none; and a header that gives the
  column's `TFORMn` (one read from a binary table) keeps it only on a
  column stored with that type and cell, under that `TZEROn`. 1.4.0 wrote
  the card over whatever column took the name: an `int16` column's
  `TNULL1 = -1` made a valid -1 null in an `int32` or float column written
  in its place (`HDUList`, `insert_hdu` and `replace_hdu` dropped it when
  the `TFORMn` changed), and `table.writer` stored its nulls as -32768
  under the header's -1. A binary table takes an ASCII table header's
  `TNULLn` only when it is an integer, and an ASCII table drops the card
  of a header integer column written as a floating-point field.
- ASCII tables: a null field reads as
  a null from `table.read`, `table.scan` and `where=`, and from
  `read_torch` as NaN in a floating-point column and, in an integer one,
  as the `TNULLn` when the column's dtype holds it, else the dtype's
  minimum. 1.4.0 read whatever the cell's memory held, which changed from
  run to run. A field is null when its text, leading and trailing blanks
  aside, is the `TNULLn`'s, or, in an `Iw` field whose `TNULLn` is an
  integer of the field's dtype, when it holds that integer. CFITSIO's
  prefix match (`TNULLn = '-9'` made `-99` null) is not used.
- Table writes: a null the input marks -- a masked element, None,
  `pandas.NA` or an Arrow null, also inside a variable-length cell, and NaN
  for an integer column -- is written as its column's null on every table
  writer, column write and row mutation: the `TNULLn` of an integer column
  (picked when the column has none), NaN in a floating-point cell (in both parts of a
  complex one), the logical null (byte 0) in a logical column, blanks in a
  string one, and the `TNULLn` text in an ASCII table. 1.4.0 wrote a masked
  element as its hidden value, `pandas.NA` among strings as `'<NA>'`, a NaN
  for a `J` column as -2147483648 whatever its `TNULLn`, and a column of
  nulls only under a `J`, `K`, `B`, `E` or `D` format as zeros. A binary
  table's `TNULLn` is written as an integer (`'-5'` as -5), and the HDU
  rewrites keep the `TNULLn` of a `Q`-descriptor column and of a
  tile-compressed table's columns, which 1.4.0 dropped.
- Table writes check values against their column before anything is
  written, and raise `ValueError` naming the column. A list of Python
  integers is int64 when int64 holds them, else uint64 (stored under
  `TZERO = 2^63`): 1.4.0 wrote `[1, 2**64 - 1]` as float64, rounding it.
  A value an integer column cannot hold raises (1.4.0's `replace_column`
  stored 2^63 as -2^63 in a `K` column); a fraction an integer column drops
  warns. A value of another kind than the format's (text under `J`, a
  number under `A`) raises, and so do a `schema=` key torchfits does not
  know and a setting given under both its names with different values;
  1.4.0 ignored them, and
  wrote some of those values wrong. int8 and unsigned data in a column the
  caller scales (`bscale` other than 1, or a fractional `bzero`) are stored
  as given: 1.4.0 shifted them by their offset convention before the scale
  (uint16 `[100, 1]` under `bscale = 2` read back as `[-32568, -32766]`).
  A byte matrix (a string column as `read_torch` returns it) under a
  character format is written as text; 1.4.0 wrote it as a `wB` byte
  column. A table with two columns of one name raises: 1.4.0 kept the
  last Arrow column of the name and joined pandas' into one vector column.
  A string array of two or more dimensions under an `A` format narrower
  than its cells gives each element its share of the format, under a
  `TDIM` that says so, and raises when a string does not fit that share;
  1.4.0 wrote the cells under a larger `TDIM` and lost every element past
  the first. `replace_column` types a list of NumPy scalars for the column
  it goes into, as a list of the numbers they hold: 1.4.0 took
  `[np.uint16(1), ...]` as uint16 values, which put `TZERO = 32768` on an
  `E`, `D` or `J` column (read back as float64) and failed on a `B`
  column, and made a `B` column signed under int8 scalars.
- Table writes: `quantize=` leaves an integer column with nulls alone, as
  it does one without (`Integer columns are left alone`); naming one in
  `quantize=` raises `TypeError`. 1.4.0 packed one given in a pandas
  DataFrame or an Arrow table into int16 under a scale, rounding its
  values (2000000000 read back as 1994370370.37).
- An offset-convention `TZEROn` (32768 on `I`, 2^31 on `J`, 2^63 on `K`,
  -128 on `B`) makes an unsigned or int8 column only under a `TSCALn` of
  exactly 1, as CFITSIO reads it: `TSCAL1 = 1.000001` is a scaled column,
  read as float64. 1.4.0 read it as uint16 and dropped the scale.
- Paths: a name with leading spaces reads, writes and edits the one file
  CFITSIO opens. 1.4.0 read `x.fits` for `" x.fits"`, while writers
  created a file whose name began with the spaces. Edits open a plain local
  name as reads do: 1.4.0 edited `x.fits` for `"x.fits "`, `"file:x.fits"`
  and `"x.fits+1"` (HDU 1 of it for the last).
- Data loading: `fits_collate_fn(pad=True)` pads in the samples' promoted
  dtype. A multiband flux with an integer band wider than 2 bytes is
  float64, so large integers stay exact. `FitsCubeDataset` and
  `FitsCubeIterableDataset` take `slice_index` / `spectral_slice` before
  `transform=` runs, so the transform sees the item they return; 1.4.0
  transformed the whole cube first, so a per-channel normalisation used
  every channel's statistics. An ivar or mask companion without the
  spectral axis, an image every plane shares, is returned whole; 1.4.0 cut
  it like the cube, so `slice_index=2` gave the weights of image row 2.
- Transforms: `lupton_rgb` computes bands given as lists or Python numbers
  in float64, as documented, and returns float64; 1.4.0 used float32.
- Files cut short: a file that ends inside the fill after its last data
  unit holds every byte its headers declare, and it reads on every path;
  1.4.0 failed on its small float images, scaled images and cutouts with
  `RuntimeError` (`status=108`) (#296). A table whose data unit is cut short
  raises `TruncatedFITSError` naming the HDU, as a cut image does; it is
  still a `RuntimeError`. A cutout of a tile-compressed image cut inside its
  tiles raises it too, as an uncompressed cutout does; 1.4.0 returned the
  tiles the file still held. A read retried through an open handle after a
  read failed, as on a file rewritten in place, reads the file again; 1.4.0
  could return the bytes the failed read left, without an error. An edit
  made in place that fails on such a read, or partway through a long write
  (a full disk), changes only the bytes it wrote before the failure; 1.4.0
  could also overwrite the rest of the 2880-byte record it failed in when
  it closed the file. An edit made in place (`update_header`,
  `write_checksums`, row and column edits) of an HDU whose data unit is cut
  short raises `TruncatedFITSError` and changes nothing; 1.4.0 made the
  edit, or raised, and could write zeros for the missing bytes, out of
  place, when it closed the file: a cut table then read without an error,
  with zeros for the rows it had lost.

### Highlights

- Tables: Fixed TNULL and bit-column handling, time-column references
  (`TIMEOFFS`, `DATEREF` leap seconds, split `MJDREF`/`JDREF`), cut
  compressed heaps, and `THEAP` checks. Fixed variable-length int8, ASCII
  `uint16`/`int8` widths, and None or zero-size strings on write. Schema
  repeats that differ from the payload are now refused. Row updates keep
  Python ints beyond int64 exact and check a binary `I8` column as int16.
  A caller's `TZERO` holds for every batch of a table stream and for int8
  variable-length cells, and `insert_column` takes int8 and unsigned columns
  into ASCII tables as `table.write` does. `uint16`, `uint32` and `uint64`
  variable-length cells are written with their offset conventions, and
  `table.writer` honours a header `TZEROn` as `table.write` does. Table
  streams check every variable-length cell of every batch against the
  column's dtype; 1.4.0 checked the first non-empty cell, so 2.5 was stored
  as 2 in an `int16` column. Row edits round scaled integer cells as
  `table.write` does and take read-only NumPy arrays and Arrow columns. A
  table HDU read from a file keeps its string columns when written again,
  and an all-null Arrow list column is written as variable-length cells.
- Headers: Indented cards, LONGSTRN continuations, complex values with `D`
  exponents, high-bit bytes and card comments are read as FITS defines them.
  `KEY_COMMENT` entries hold the comment of the card the mapping shows, and
  `torchfits probe` reads a remote header as `read_header` does.
- Images and HDUs: `.fits.gz` images are read through CFITSIO, not as gzip
  bytes. Random groups now follow the image dtype and BLANK rules and can be
  written with zero groups. `write(compress="NONE")` is a plain write.
  `TensorHDU` dtypes and chunks match `to_tensor`. A mapped file that
  shrinks raises instead of crashing with SIGBUS. An image with
  random-groups parameters is checked for truncation with them counted, and
  its remote cutouts and `write_subset` boxes start after them.
  `write_subset` inverts the scale the read applies, whatever form the
  `BSCALE`, `BZERO` and `BLANK` cards take, and stores NaN only as a
  `BLANK` the read can null; 1.4.0 wrapped an out-of-range `BLANK` to a
  number.
- Compressed files: An edit that rewrites a `.fits.bz2` file keeps it
  bzip2-compressed; 1.4.0 wrote plain FITS under the `.bz2` name.
  `stage(decode="fits")` and `cache_layout="fits"` accept bzip2 files.
  In-place edits (`write_subset`, `update_header` and row edits) refuse every
  whole-file compression with a `ValueError` naming it, and reading a zip,
  pack or LZH file names the compression in its error. Header transforms
  normalize a tile-compressed image by its `ZBITPIX`, not its table's
  `BITPIX` of 8.
- Paths and remote reads: A name is read as CFITSIO reads it: leading spaces
  are skipped, a tab is part of the name, at most one `!` replaces a file,
  and only a leading scheme makes a URL (`d/http://x.fits` is a local file);
  a URL after leading spaces is read as that URL. A `/` inside a filter
  section is part of the filter, so `t.fits[1][X/2 > 3]` reads `t.fits`.
  Caches follow the file CFITSIO opens, and every export refuses a leading
  `!`. Fixed `file:` URLs and filtered names. Range reads now refuse short or
  invalid bodies, pin cached ranges to strong ETags only, and keep
  object-store and VOSpace credentials, version ids and signed query
  parameters intact. Staged and cached copies compare mtimes to the
  nanosecond and include ctime in the file identity, so `stage()` copies a
  source again when a file with the same size and mtime takes its place.
  Editors open `"!x.fits"` as a file of that name, as CFITSIO does, and
  `table.writer(compress=...)` checks its target like every writer. A
  DataLoader worker forked during a VOSpace transfer no longer deadlocks.
  A `vos:` or `vault:` transfer, or its node lookup, that makes no progress
  for `TORCHFITS_HTTP_TIMEOUT` seconds is abandoned and retried; the vos
  client's dropped connections, timeouts and `5xx` answers are retried and
  raise `TransientFetchError` naming the host, a missing node raises
  `FileNotFoundError` and a refused credential `SourceAuthError`, and a
  failed transfer resumes on the next attempt (#290).
- Data loading and transforms: A uint16 band stacks beside int16 and uint8
  bands. Fixed multiband EXTVER selection, image companions, cutouts, labels
  from named HDUs, uint4 batches, masked complex data, DQ bits, Lupton RGB
  shapes and weighted interquantile scaling. `FITSHeaderScale` and
  `FITSHeaderNormalize` read `BSCALE` and `BZERO` as the image read does.
  Inverse-variance weights and the log and arcsinh stretches are computed in
  float64, so large float32 values no longer overflow. Outputs keep their
  input dtype. A dataset fetches again a cached copy that another program
  cut short in place, instead of failing on it until it is removed (#298).
- CLI: `transform` and `arith` keep int64 pixels exact. `diff`, header
  output, cutouts of scaled images, `setkey`, `compress`/`decompress`
  output names, cache pruning and DATASUM checks of cache entries are fixed.
  `cache verify` judges an entry by its source, so `--remove` keeps good
  copies of non-FITS files and catches a zeroed `x.fits.gz` or `x.fits.fz`.
  `probe` reports a missing `vos` package before it starts a worker.
- Build and release tooling: A source build in a conda or pixi environment
  with a compiler from outside it loads the environment's libstdc++, not an
  older system one. The sdist, wheel-matrix and changelog checks are
  stricter, and stable docs publish from the release commit.
- Performance: ASCII tables are read a row block at a time and converted as
  CFITSIO does. Binary-table row windows are read in 128 KiB tiles. A list
  of HDUs is read with one open under `mmap="auto"`. Read-only files on
  Lustre, CephFS and NFS are read through `pread` read-ahead windows instead
  of stdio's 8 KiB buffer: a tile-compressed image takes tens of read calls
  instead of about one per tile, and reads no more bytes. Data loader
  workers send a batch's small tensors in one buffer and stack large ones in
  shared memory. VOSpace clients are pooled, and small local files are
  staged without a lock or sidecar each. A table stream extends its table
  once per batch: with a variable-length column first, 200,000 cells took
  24 s in 1.4.0 and take 2 s now. `read_header` and `open()` parse a header
  20 to 30% faster: each card is typed once. A string column is written
  without a cast per cell: a 2000-row table write with one string column
  took 0.60 ms in 1.4.0 and takes 0.35 ms now. Writes check each header card
  and column at the write boundary, so a 2000-row numeric table write takes
  about 30 µs more than in 1.4.0, about 60 µs more with a `header=`.

The [upgrade guide](compatibility.md#upgrading-from-140) describes the
results that change. The benchmark evidence for this release is published in
[torchfits-harness](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md).

### Added
- header: Read a tile-compressed image's own header with read_header(decompress=True)
- transforms: Convert uncertainty planes with ivar_from and sigma_from
- threads: Cap native threads per process with set_num_threads

### Performance
- staging: Copy small filesystem files without a lock or sidecar each
- remote: Pool VOSpace clients instead of making one per file
- table: Read ASCII table rows at once and convert them as CFITSIO does
- table: Read binary-table row windows in 128 KiB tiles
- table: Gather logical columns without a branch per byte
- Read a list of HDUs with one open under mmap="auto"
- data: Carry a batch's small tensors from workers in one buffer
- data: Stack a worker's large batch tensors in shared memory
- io: Skip the magic table for a file that is not compressed
- io: Cache the offset convention of each column dtype
- header: Test for a value card first in both text parsers
- io: Read files on Lustre, CephFS and NFS through read-ahead windows
- io: Keep read-ahead windows to the bytes a read needs
- table: Extend a stream's table once per batch
- table: Encode an ASCII numpy string column without a cast per cell
  (numpy casts a `U` column to bytes one cell at a time: a 2000-row table
  write with one string column took 0.60 ms in 1.4.0, 0.35 ms now)
- write: Find a header keyword without a scan of every card
- write: Find header keywords in one pass over the keys
- table: Skip the written-name fold of a header spelled as written
- write: Replay a header in one pass unless a keyword has two spellings
- table: Look up a stream's header TZEROn once, not per batch
- write: Merge a header's keyword spellings in the replay's one pass
- table: Realign only a header's column cards, in column order
- write: Build the write boundary's header without parsing cards
- table: Name a header's columns once a table write
- write: Type list and string columns by the set of their item types
- table: Read ASCII float fields without strtod where exact

### Docs
- architecture: Describe the ASCII-table row read
- io: Document the two trailing-byte rules of the HDU walkers in one place
- write: Put the write-open retry comment above open_fits_for_write
- cli: Correct the -e, -o and --out-dir rows for each command
- transforms: State the proxy zscale limits as median ± 1.4826 × MAD / contrast
- tables: A scaled TNULL cell is a null from table.read, NaN from read_torch
- extern: Give BAD_NAXES its status code 213 in UPSTREAM.md
- data: Correct FitsMultiBandDataset mmap default and ivar_hdu arity
- compatibility: Drop unmeasured RSS and warm-epoch figures
- performance: Drop unmeasured RSS figures and fix the where= window size
- paper: Start the JOSS paper
- table: Describe int8 and unsigned variable-length cells
- io: List the convention dtypes random groups are written with
- tables: Name the dtypes the unsigned and signed-byte codes read as
- compatibility: Add the upgrade notes for 1.4.0 to 1.4.1
- paper: Update the JOSS paper's counts and AI disclosure
- paper: Count the tests of the 1.4.1 suite
- paper: Give the software references a year, a version and a link
- readme: Add an edge-docs badge and trim the wheel line
- assets: Ship KaTeX's MIT licence beside the vendored copy
- guides: Correct where=, codec, open() and install claims
- api: Fix stale table and remote-cache reference details
- ml: Correct data/transform API details and ML example notes
- api: Correct core I/O reference and 1.4.1 upgrade notes
- Correct the GPU fallback, retry and GZIP_1 notes
- examples: Correct claims, add data credits, fix MaNGA H-alpha
- examples: Credit the gallery images and name their scripts
- dev: Correct architecture, release and CLI pages
- release: Merge the release PR with a merge commit
- dev: Give macOS the CPython 3.15 cell in the build-script notes
- api: Correct five docstrings that misstated behaviour
- hdu: Say that an HDU reads a dict or list header when it is built
- hdu: Note that an empty Header given to an HDU is replaced
- write: Say that compress= leaves a table HDU uncompressed
- table: Say how a header TZEROn offsets a column
- tables: Say where a header's column cards and TZEROn go
- tables: Say where a header's unnamed column cards go
- tables: Say how to give an offset under a header with TFORMn

### Fixed
- io: Read a file cut inside its last fill through CFITSIO's buffers (#296)
- io: Report end of file for a byte past a file cut inside its last record
- io: Read a record again after a failed read instead of serving stale bytes
- io: Stop a failed write from rewriting the record it failed in
- io: Make the write after a failed one seek to its record
- io: Edit in place a file that ends inside a 2880-byte record
- io: Refuse an edit in place of a data unit cut short
- table: Raise TruncatedFITSError for a cut table data unit
- io: Check a compressed cutout against its table's extent
- data: Fetch again a cached copy cut short in place (#298)
- remote: Bound vos transfers and type their transient errors (#290)
- docs: Publish stable docs from the release commit when its tag is not visible yet
- paths: Decode file URLs once, in file_url_local_path
- transforms: Square the delta-method ivar slope in float64
- cli: Check DATASUM in zipped cache entries too
- io: Check truncation from any HDU selector in Metadata.num_hdus
- write: Strip the clobber prefix of a literal name like every caller
- table: Resolve an integer column's range once in the coercion check
- hdu: Read random groups with the integer-BLANK image rule
- io: Do not count one trailing byte as a cut-off HDU header
- table: Range-check an ASCII Iw field by its width, not as int16
- data: Read a spectrum label_key from the selected named HDU
- header: Sanitize card comments in read_header_dict
- transforms: Compare TNullToNan sentinels with stored codes
- header: Blank a high-bit header byte instead of deleting it
- table: Type ASCII fields by their width in schema and reader
- io: Number HDUs from the one a filtered name opened
- io: Raise instead of SIGBUS when a mapped image file shrinks
- io: Check an HDU selector's file for a truncated header too
- io: Read a filter section that has trailing whitespace
- table: Read TFORM V as a 4-byte unsigned field
- io: Read a handle's raw uint8 image from the file it opened
- write: Handle CFITSIO's '!' prefix in one place
- table: Read the blocks of a cut compressed heap that are present
- table: Drop cached metadata when a native stream writer closes
- io: Pin cached remote ranges to a strong ETag only
- io: Treat '://' as a URL only when a scheme starts the path
- table: Scale integer payloads of a 'K' column exactly
- io: Raise when a range-cache fetch returns a short body
- table: Name a column without a usable TTYPE with a free name
- io: Keep a range-cache entry's never-validated clock unset
- table: Bound a cut compressed table by the tiles a read decodes
- table: Read and filter TFORM S bytes as stored int8
- io: Apply the filename check to stream writers and generation lookups
- table: Check a tile-compressed table's THEAP against its stored rows
- data: Rescan a multiband file's EXTVER directory when it changes
- table: Store variable-length int8 cells with TZERO = -128
- cache: Compare a staged copy's mtime to the nanosecond
- table: Keep time scales when an in-memory table goes to pandas
- io: Include ctime in the header and gzip-index file identity
- Read a .fits.gz image through CFITSIO, not the gzip bytes
- Write random groups with zero groups
- table: Parse a DATEREF leap second and a signed year
- io: Keep one sizing GCOUNT when an HDU moves to or from the primary
- table: Keep MJDREF and JDREF over half of a split reference
- vos: Treat a negative VOSpace node length as unknown
- table: Write ASCII uint16/int8 columns as wide-enough Iw fields
- vos: Raise when a VOSpace range body is cut short
- io: Reject a negative GCOUNT in the FITS structure walk
- vos: Key pooled VOSpace clients on VOSPACE_CERTFILE
- table: Add TIMEOFFS to relative time columns
- sources: Raise an object-store range error inside the object
- sources: Match object-store status codes as whole numbers
- interop: Keep a string column under to_arrow(vla_policy='drop')
- io: Resolve file URLs to the local path they name
- table: Take time keywords from the table HDU a name reads
- table: Write zero-size string arrays without np.char.ljust
- sources: Pass an object-store URL's versionId to every request
- http: Send a URL with a malformed port through http_open
- table: Refuse a schema repeat that differs from the payload's
- http: Refuse a 206 range body shorter than its Content-Range
- table: Write a None string element as a blank cell
- table: Infer a 2-D uint8 column as bytes, not characters
- header: Leave an unquoted +inf as text
- sources: Keep URL userinfo out of an object-store bucket name
- table: Keep an ASCII null string through a column rewrite
- http: Do not cache the body of a 2xx other than 200 or 206
- io: Resolve an HDU name by EXTNAME or HDUNAME in place edits
- header: Keep a repeated keyword's first value in read(return_header=True)
- read: Apply BLANK before the unsigned offset and store a value BLANK as its code
- read: Check row_slice against the autodetected HDU
- data: Require an image companion to have the image's shape
- header: Do not read an indented card as a keyword
- read: Do not replay a vos:/vault: read from a same-named local file
- http: Read Content-Length as ASCII digits only
- table: Trim blanks before trailing NULs on the ascii/utf-8 path
- data: Select from_bands HDUs by EXTVER and by index when unnamed
- errors: Keep the message of an errno-first FITSFormatError
- header: Type HIERARCH values the same on every read path
- table: Add a sliced child's offset when unnesting N-D cells
- sources: Never write a resume record through a symlink
- read: Autodetect the HDU of each file in a list read
- transforms: Keep inverse-variance weights in float64
- data: Refuse a bare tensor in a batch of labeled pairs
- verify: Reject a binary TFORM with text after the type code
- header: Read a complex pair with D exponents as complex
- verify: Report a negative GCOUNT and walk past it
- data: Pad a collated batch in the samples' promoted dtype
- io: Refuse a .bz2 output name that ends in a space
- sources: Decode a file URL's path in FileSource
- header: Drop a LONGSTRN '&' that blanks follow inside the quotes
- data: Read a staged cutout file after make_loader(stage=)
- where: Keep a placeholder-spelled word out of literal binding
- io: Keep an edited gzip file gzip when its name has no .gz
- data: Refuse a cutout window that truncates to no pixel
- transforms: Test DQ bits in the stored integer width
- sources: Keep a signed URL's other query parameters as spelled
- data: Read a string multi-band sample from its own path
- table: Map write_ipc stream compression like the file path
- data: Promote a wide integer band to float64 beside a float band
- transforms: Keep a complex dtype in apply_mask
- data: Pack a uint4 batch tensor by its bytes
- transforms: Compute LogStretch and ArcsinhStretch in float64
- stub: Declare read_header_dict as (keyword, value, comment) string triples
- io: Strip every leading '!' and space before the URL scheme check
- table: Write a RecordBatch to parquet without stream=True
- sources: Strip whitespace around a URL before the scheme check
- transforms: Require lupton_rgb bands of one shape
- table: Reject a fractional schema TNULL in the native table writer
- transforms: Center weighted InterquantileScale on the weighted median
- transforms: Label forward and inverse output with the state it is in
- release: Keep --python to abi3 wheels and wheel paths whole in the matrix
- release: Read every torch requirement and the Name in wheel METADATA
- vendor: Stop calling a patched tree unpatched when other-tag patches exist
- release: Reject sonames, nested .git, and resolve .. in sdist links
- release: Mask rc and stable versions as whole tokens on both sides
- release: Read changelog headings dated with a hyphen or en dash
- table: Read 'PK' columns with TZERO 2**63 as uint64
- table: Keep the quantizer's TNULL and scale over caller header cards
- hdu: Label a TensorHDU with the dtype to_tensor returns
- table: Refuse a null inside an Arrow cell on row updates
- transforms: Square the ivar factor in float64
- quantize: Mark non-finite samples blank in quantize_int16_minmax
- write: Honor a caller TZERO/BZERO of 0 on unsigned and int8 data
- hdu: Count TensorHDU.chunks axes as to_tensor does
- cli: Keep int32 and int64 pixels exact through transform
- table: Ignore TNULL on bit columns
- hdu: Give TableHDURef.materialize its own header copy
- transforms: Zero a dict payload's ivar where the flux is blanked
- hdu: Build a selected TableHDU's schema from the columns it holds
- hdu: Write the kept row count to NAXIS2 after head and filter
- core: Skip PCOUNT parameters in the parallel scaled image read
- hdu: Make TableHDU.filter compare what table.read compares
- cli: Do not scale a scaled VLA column twice in convert
- table: Keep Python ints past int64 exact in row writes
- cli: Keep arith exact for int64 pixels just past 2**53
- cli: Drop BSCALE/BZERO from a cutout of a scaled float image
- io: Make write(compress="NONE") the plain uncompressed write
- table: Treat TSCAL 0 as a zero scale when checking row writes
- header: Insert a multi-line HISTORY at a negative index in order
- HDUList.validate notices a deleted random-groups source
- transforms: Undo a zero-span FITSHeaderNormalize without dividing by zero
- table: Stream J/TZERO 32768 and I/TZERO -32768 columns as scaled under mmap
- examples: Center MegaPipe collage stamps on the source pixel
- examples: Keep the transit when sigma-clipping the time-series example
- cli: Keep the column-9 space of template COMMENT and HISTORY lines
- cli: Refuse a setkey output that is a hard link to its input
- cli: Quote strings and keep HIERARCH in header text output
- cli: Report header cards whose values differ only in type in diff
- cli: Refuse a compress or decompress output that starts with '!'
- io: Parse BSCALE and BZERO as FITS numbers in image metadata
- cli: Report an unparsable cache prune --max-bytes as a usage error
- cli: Check DATASUM of gzip cache entries and fail non-FITS entries
- hdu: Decode random groups with the image dtype rules
- write: Apply the filename policy before the clobber check in the image writers
- transforms: Refuse a storage-transform inverse of a payload it did not produce
- table: Read ASCII integer fields with TZERO = 32768 as scaled, not uint16
- release: Append a changelog bullet before the blank line ending its section
- io: Keep a bzip2 file compressed when an edit rewrites it
- cache: Derive the fits layout from a bzip2-wrapped file
- io: Refuse every whole-file compression before an in-place edit
- io: Name a zip, pack or LZH file in the read error
- cli: Judge a cache entry by its source in cache verify
- table: Check a binary I8 column as a 16-bit integer
- table: Honour a caller TZERO on int8 variable-length cells
- table: Keep a caller's TZERO on every batch of a table stream
- table: Insert int8 and unsigned columns into ASCII tables
- table: Refuse ASCII integers that CFITSIO cannot store exactly
- header: Map text, blank-keyword and orphan CONTINUE cards as read_header
- header: Parse open() headers once, as read_header does
- header: Close a LONGSTRN chain at a blank CONTINUE card in read()
- header: Type HIERARCH values in read() as read_header does
- header: Read COMMENT and HISTORY cards with '=' as commentary
- header: Read a CONTINUE= card as a value card on every path
- header: Unquote double-quoted HIERARCH values on every path
- header: Drop a repeated keyword's CONTINUE cards in read()
- header: Type native card values for CONTINUE as the text parsers
- header: Name keywords with a leading tab as read_header does
- header: Keep a last '&' when header text has no END card
- header: Show the latest card named COMMENT or HISTORY in read()
- io: Classify names by the prefix CFITSIO reads
- io: Key native metadata by the file CFITSIO opens
- io: Index only gzip names that open() and CFITSIO read alike
- io: Validate Python caches against the file CFITSIO opens
- io: Treat only a leading scheme as a URL on the read side
- io: Treat only a leading scheme as a URL on the write side
- io: Refuse a leading '!' in atomic_write_target
- io: Invalidate a file named '!' under its own name
- read: Keep raw_scale reads of a .fits.gz off its compressed bytes
- Read PCOUNT image pixels after their parameters
- read: Apply a negative or zero BSCALE to int16 and int32 images
- hdu: Count only an integer BLANK as a code in the dtype label
- remote: Retry transient vos client failures; type missing and refused ones
- read: Resolve read_hdus mmap like read, "auto" by default
- build: Load the environment's libstdc++ when the compiler is outside it
- io: Validate cached headers of a file URL against the file it opens
- staging: List a vanished filesystem source's copy in the manifest
- data: Stack a uint16 band beside int16 and uint8 bands
- staging: Copy again a file put in a filesystem source's place
- vos: Give a forked child a fresh client-pool lock
- table: Store int8 and unsigned VLA cells in their offset convention
- table: Keep a streamed VLA column's cell dtype across batches
- table: Write int8 and unsigned VLA cells through row and column edits
- table: Honour a header TZEROn in table.writer as table.write does
- table: Read offset-convention VLA columns in their integer dtype
- table: Refuse variable-length cells in an ASCII table up front
- table: Refuse a TZERO that float64 cannot hold
- image: Read a BSCALE or BZERO that is no number as CFITSIO does
- image: Count PCOUNT parameters in the image size check
- remote: Plan image cutouts after the PCOUNT parameters
- write: Place write_subset boxes after the PCOUNT parameters
- table: Guard a compressing table writer's path at construction
- table: Refuse a .bz2 name for a tile-compressed table
- io: Ignore only spaces after a trailing filter section
- table: Read and update the table file CFITSIO opens
- io: Read, write and edit the file a spaced name opens
- io: Edit a file named "!x.fits" in every editor
- io: Classify object-store and stdin names after the open prefix
- core: Answer read_keys as read_header does
- core: Blank high-bit bytes in native card keyword names
- io: Give read(fast_header=False) the header fast_header=True gives
- Write a repeated header keyword with its first value
- header: Give KEY_COMMENT the comment read_header's card holds
- cli: Read a remote probe's header as read_header does
- table: Compare TFORM V cells as unsigned in the filtered scan
- table: Gather TFORM V columns on the buffered table read
- table: Accept read-only arrays in append, insert and update rows
- table: Store scaled variable-length row edits as their stored codes
- table: Judge every cell of a stream's variable-length batch
- table: Check a stream's VLA cells after a first batch of None cells
- io: Keep string columns as strings when a table HDU is written
- io: Write an all-null Arrow list column as variable-length cells
- cli: Refuse a vos: probe before spawning when vos is missing
- table: Refuse in-place table edits of a file compressed as a whole
- table: Read TFORM V cells from raw rows on the per-column path
- table: Read TFORM U columns as uint16 on every path
- table: Read 'PU', 'PV' and 'PW' cells in their unsigned dtype
- io: Read a '/' inside a filter section as part of the filter
- table: Write back 'U' and 'V' cells in the dtype reads return
- transforms: Read BSCALE and BZERO in header transforms as the read does
- io: Invert in write_subset the scale the image read applies
- io: Store NaN in write_subset only as a BLANK the read can null
- io: Open a plain local name for an edit as a read opens it
- io: Read a remote URL after the open prefix as that URL
- transforms: Normalize a compressed image by its ZBITPIX
- io: Scale a repeated BSCALE or BZERO by the card the read applies
- io: Null by the BLANK the read applies in copies and random groups
- packaging: Ship every bundled licence and leave out the cfortran wrappers
- staging: See a source rewritten in the clock tick of its copy
- table: Check where= columns in read_torch and scan_torch
- table: Keep table.write headers to the write boundary on every path
- Write a table column named data as a column
- write: Refuse an unknown compress= codec up front
- table: Report an image HDU to open_table_reader as HDUTypeError
- hdu: Do not call an out-of-range negative HDUList index invalid
- write: Name both 64-bit dtypes in the tile-compression refusal
- hdu: List an unnamed extension with a blank name, not PRIMARY
- data: Select the cube channel or window before the transform
- transforms: Pick the lupton_rgb working dtype from all three bands
- table: Refuse bool cells for a variable-length bit column up front
- table: Read only the projected columns in table.scanner
- write: Explain the uint32 offset only for a uint32 PLIO_1 image
- cli: Spell a bare keyword as its flag in compress usage errors
- cli: Keep compress -T free of PyTorch
- cli: Report an out-of-range arith --hdu2 as a usage error
- table: Drop a copied header's TBCOL and tile-compressed-table cards
- table: Keep a copied TDIM from relabeling N-D cells
- table: Keep every HISTORY card when extname= is given
- table: Write a column named data as a column in TableHDU.to_fits
- hdu: Explain the refusal of {"data": ...} in insert_hdu and replace_hdu
- transforms: Accept big-endian and flipped NumPy bands in lupton_rgb and rgb
- hdu: Keep keywords that only start like a compression card
- table: Read a time_columns iterable once for all batches
- transforms: Compute lupton_rgb on list bands in float64
- data: Leave a cube companion without a spectral axis whole
- data: Hold only the selected channels in a cube shuffle buffer
- table: Drop a copied TDIM that does not fit its flat column
- Write a read header's KEY_COMMENT entries as card comments
- write: Drop a KEY_COMMENT entry along with the card a writer drops
- table: Drop a TDIM that does not fit on a compressed table write too
- table: Drop the column cards of columns past the last one written
- write: Read (value, comment) pairs and lists of cards as cards
- table: Keep each comment on its column when TableHDU renumbers them
- write: Fold a skipped empty primary's comment entries on a compressed write
- write: Drop a caller TNULLn over a quantized column in write(dict) too
- table: Take every column card stale with its column, alternates included
- write: Create a path with parentheses literally
- header: Read a card in a list as its tuple and append() read it
- header: Read a None comment in a (value, comment) pair as no comment
- write: Drop a padded key at the write boundary as its bare name
- hdu: Read a dict or list header given to an HDU as cards
- write: Apply a padded or lowercase scale card on int_to_float writes
- header: Unfold an array of HISTORY lines and refuse bytes as text
- write: Append CONTINUE and padded COMMENT/HISTORY cards on write
- write: Drop a stale scale card in any key spelling
- write: Pick header cards by the keyword the writers write
- write: Let the writer's offset cards replace the header's in any spelling
- header: Check a short HIERARCH name in update_header as the card it writes
- write: Keep the base CONTINUE cards under a header= overlay
- write: Fold a KEY_COMMENT entry onto its keyword in any spelling
- write: Keep the stored-code BZERO of an int8 BLANK beside a stale one
- table: Take a caller's TZEROn card in any key spelling
- table: Let extname= replace an EXTNAME card in any key spelling
- write: Refuse a non-ASCII BSCALE/BZERO/BLANK key instead of dropping it
- write: Keep a KEY_COMMENT card that is not the comment of its KEY card
- hdu: List the HDUs of the file torchfits.open opened, not a cached count
- write: Match table and groups card filters on the keyword written
- header: Refuse an update_header keyword that is not printable ASCII
- write: Overlay header= on an image HDU built from a header alone
- write: Apply PSCALn and PZEROn of random groups in any key spelling
- Write a convention card in place of its keyword in any spelling
- write: Read a header-only HDU's NAXIS and XTENSION in any key spelling
- write: Let the later spelling of a repeated keyword win, as 1.4.0 did
- table: Keep a hand-built TableHDU header's column cards by position
- table: Find a table keyword in any spelling the writers write as it
- write: Read a TableHDU header's TTYPEn and TFORMn in any key spelling
- table: Write the later spelling of a column card from TableHDU.to_fits
- write: Keep a compressed image whose header says NAXIS = 0
- write: Read PLIO_1 BZERO and BSCALE in any key spelling
- table: Read TFIELDS in any key spelling
- Write a long HIERARCH column key with the other header cards
- Write a keyword given in two spellings as its later value alone
- write: Judge an int8 image's scale cards by the value they write
- table: Take a header's TZEROn on every table writer path
- table: Take a header's TZEROn by column name when it names its columns
- table: Check a header's TZEROn only on a column it offsets
- write: Keep a respelled BZERO in place when BLANK becomes a stored code
- table: Leave a read header's TZEROn to the column it was read with
- table: Give a header's column cards to the written columns of their names
- write: Store a compressed list's first table under its header= TZEROn
- table: Read a header's (value, comment) pairs and cards before naming
- table: Name a header's columns past TFIELDS; keep cards set by index
- schema: Count at most 999 columns from a header's TFIELDS
- table: Read an ASCII field that matches its TNULLn as a null
- table: Write a header's TNULLn only as its column's stored null
- table: Rename a column's TTYPEn wherever the writers find it
- hdu: Read a 1-D image through its DataView
- read: Null an image by its last BLANK card, and only an integer one
- table: Keep a compressed table header's TNULLn on its columns
- table: Null an ASCII field by its whole TNULLn, and never read it unsigned
- table: Read 64-bit ASCII integer fields exactly
- table: Write an ASCII table's null cells as its TNULLn text, on every writer
- table: Write null cells as each column's null on every table writer
- table: Write a header's TNULLn as each table kind stores it
- table: Read ASCII float fields as the numbers they spell, and write every float back
- table: Take every table form table.write takes on every writer
- table: Keep the integers of a list exact on every table writer
- table: Pick a writer's TNULL by one rule, for any integer width
- table: Check column writes against an integer column's range
- table: Store int8 and unsigned data in a scaled column as given
- table: One rule for VLA cells and integer formats on every writer
- table: Check schema= keys and columns on table.write and writer
- table: One rule for columns of nulls only on every writer
- table: One rule for complex nulls and complex formats on every writer
- table: One rule for values of another kind under a column's format
- table: An ASCII float column with nulls gets a null text
- table: Write a string column given as bytes as text under a character format
- io: Keep a Q-descriptor column's TNULL through an HDU rewrite
- table: Write a list column of no rows as its element type's cells
- table: Write a null element inside a variable-length cell as NaN
- table: Take an offset convention under TSCAL exactly 1 only
- transforms: Read an ASCII table's null text in TNullToNan.from_header
- table: A replaced column drops the TNULL and scale its format cannot hold
- write: Move a compressed table's ZFORMn and ZCTYPn with their column
- write: Refuse an Arrow or DataFrame table with two columns of one name
- write: Take pandas extension arrays in a dict of columns
- write: Store string arrays of two or more dimensions as cells
- write: Store an integer column's nulls as NaN under a float format
- write: Take big-endian masked columns in table.writer
- write: Take an integer TNULL text for an ASCII float column
- write: Leave integer columns with nulls out of quantize
- write: Keep string cells' TDIM when compress= is given
- table: Type a list of NumPy scalars as its numbers in replace_column

## [1.4.0] — 2026-12-06

Final release of 1.4.0rc4, with no code changes. The full wheel matrix was
built and validated from the candidate:
- Linux x86_64 and aarch64, and macOS arm64;
- one `cp311` wheel and one `cp312-abi3` wheel per platform.

The candidate wheels were installed and tested on PyTorch 2.12 and 2.15.
See **1.4.0rc1** below for what 1.4 adds, and **1.4.0rc2** to **1.4.0rc4** for
the fixes and speed-ups found while the candidates were evaluated. The
benchmark evidence for this release is published in
[torchfits-harness](https://github.com/astroai/torchfits-harness/blob/main/docs/benchmarks.md).

## [1.4.0rc4] — 2026-12-03

### Changed
- Gather filtered rows on the calling thread unless there are many
  (the revert of the Performance entry below, before release: it did not
  change filtered-read timings on CANFAR or macOS, so 1.4.0 does not have it)
- Store only the matching rows of a where= scan
  (the revert of the Fixed entry below, before release: on a CANFAR Xeon the
  match mask was no faster than rc4's scan at 5-95% keep on 200k- and 1M-row
  tables, and up to 1.35x slower on dense float64 filters of 1M rows, so
  1.4.0 keeps rc4's scan, which reads those filters 1.6-4.4x faster than 1.3.3)
### Fixed
- read: Apply BSCALE/BZERO to float images read by _C.read_full_cached
  (it read a scaled BITPIX -32 or -64 image raw, like an unscaled one; it now
  reads it through CFITSIO, as read_full_nocache and torchfits.read do)
- read: Apply BSCALE/BZERO to cutouts of scaled float images
  (read_subset, open_subset_reader and FitsCutoutDataset returned the stored
  values of a BITPIX -32 or -64 image with BSCALE/BZERO, as 1.3.3 did, where
  torchfits.read returns the scaled ones; such an image's cutouts now go
  through CFITSIO)
- staging: Report an unopenable source among warm hits after the rest
  (stage() raised at once, with no failures attribute and nothing staged,
  when a list of cached sources held one it could not open)
- staging: Record the sidecar on disk in a manifest after a refetch
  (stage(manifest=True) could record the size and version of an older copy
  this thread had fetched, when another thread fetched the entry again)
- staging: Serve warm stage() hits with one stat each
  (a warm stage([url]) cost ~160 us against 8 us for 1.3.3's
  resolve_local_path, and a cached two-column table read over HTTP was 1.17x
  slower than in 1.3.3)
- staging: Copy into a new file instead of truncating one
  (ext4 writes a file truncated to length 0 back to disk at close(), so each
  staged file of 1 MiB or more waited on the disk: staging four files of 55 MB
  took 135-185 ms against 14-20 ms for cp on GitHub runners, and 7-11 ms with
  the fix)
- data: Decode on each DataLoader worker's share of the CPUs
  (every worker ran a native pool as large as the CPUs the process may use:
  four workers on a 4-CPU runner decoded RICE frames on sixteen threads and
  an epoch was 1.09-1.16x slower than in 1.3.3, which decoded them on one
  thread; with the cap it is 1.01x on aarch64 and 0.96-0.98x on x86_64)
- data: Cap the native threads of a DataLoader worker on any read
  (only torchfits' datasets applied the cap above: a Dataset whose
  __getitem__ calls torchfits.read() ran a pool as large as the CPUs in
  every worker, and eight such workers in an 8-CPU CANFAR session read
  2048x2048 RICE frames at 0.58x of fitsio's rate and uncompressed ones at
  0.87x)
- table: Store only the matching rows of a where= scan
  (a 64-row match mask in place of an index per scanned row; reverted
  before release, see Changed)
- parallel: Size the native pool by the CPUs the process may use
  (on Linux the affinity mask and the cgroup CPU quota, not every CPU of the
  node: an 8-CPU container on a 192-CPU node ran a 64-thread pool, the cap, and
  tile-compressed cutouts there were 1.7x slower than in 1.3.3)
- build: Link the conda libbz2 when the system has none
  (a source build in a conda or pixi environment on Linux without
  libbz2-dev failed to configure the vendored CFITSIO)
### Performance
- table: Gather filtered rows on the calling thread unless there are many
- parallel: Idle pool workers spin 2 ms before sleeping
  (on a busy shared host a 100 us spin made each call of a table decode or
  filtered read pay a thread wake-up: `where` filters on CANFAR were 1.2x
  slower than in 1.3.3, and are level with it now)
- transforms: SigmaClip over a stack's frames without vector_norm
  (the norm over the strided frame axis of a stack was 25x slower than a sum
  of squares: reject_clip on a 10x1024x2048 stack took 633 ms against 411 ms
  for astropy, 219 ms now)
- table: Cut read_torch(where=) overhead on small tables
  (a filtered read of a narrow 10k-row table took 115 us against 220 us for
  fitsio, 50 us now)
- read: Pread multi-byte images with SIMD convert; "auto" never maps
  (unmapped uint16/uint32 images went through CFITSIO's scalar BZERO
  conversion: a 2048x2048 uint16 read took 3.0 ms on arm64, 1.17 ms now; and
  mmap="auto" mapped files that a read beats, 3-26% slower below 1 MB on
  macOS and at every size on CANFAR)
- read: Replay planned image reads for a device too
  (read(device=...) ran the whole dispatcher on every call: a small CUDA read
  took 0.13-0.19 ms against 0.11-0.14 ms for fitsio)
- read: One-shot cutouts map the image without advice
  (mapping a 16 MiB image with MADV_WILLNEED cost 17 us per cutout on a
  CANFAR host, where a 64x64 cutout lost to fitsio 1.24-1.32x; the 64 rows
  of such a cutout read through an unadvised map in 2.5-8 us on GitHub
  runners, 14-44 us as row preads)
- read: One-shot cutouts pread their window instead of mapping the image
  (one pread per row of the window; replaced before release by the entry
  above, as the row preads made cutout_large_64 slower than 1.3.3 on GitHub's
  aarch64 runner: 31.5 against 24.7 us)
- read: Subset readers map the image without advice
  (open_subset_reader set MADV_RANDOM, so a cold cutout faulted in one page
  per round trip: an 88 MiB band of a mosaic on CANFAR's /arc (CephFS) took
  75 s, against 0.72 s for fitsio, and 0.44 s on local ext4, against 0.06 s;
  1.3.3's read_subset did the same on every call)
- read: Cutouts on network file systems read with concurrent preads
  (a page fault there is a round trip to a server: on CANFAR's /arc
  (CephFS), cold, a 2048x2048 window of a mosaic took 1.0 s through a
  mapping and 1.7 s with fitsio, a 256x256 one 223 ms and 100 ms; eight
  concurrent reads take 0.20 s and 50-64 ms)
- data: Batched fetches read remote items without the per-item dispatch
  (a warm DataLoader epoch over 128 remote 64x64 stamps spent 8.6-26.6 us
  per item more than over local files on GitHub runners, 6.6-18.6 us now:
  0.80-0.85x of fitsio reading staged copies, from 0.85-0.92x)
- native: Reuse the storage of large tensors once they die
  (glibc served a large block from fresh pages whenever it had mapped the
  block or trimmed its heap, which depends on everything else the process
  allocated: a warm 16 MB image read over HTTP on a GitHub x86_64 runner
  took 3.3-4.5 ms instead of 1.5 ms in two calls of three, slower than
  astropy's 2.5-2.8 ms, and is 1.46 ms now; a 3 MB int16 cube read to MPS
  took 0.69 ms, 0.50 ms now. Storage of 1 MiB and more is mapped directly,
  kept for the next tensor of about its size up to
  TORCHFITS_BLOCK_CACHE_BYTES, and advised as huge pages on Linux from
  4 MiB, as numpy does)
- remote: Fetch a large missing span in one round of even pieces
  (a cold read of a 75 MB HDU of an HST file on S3 rode the response
  opened for its headers alone: 4.8 s from a CANFAR session, where staging
  the whole 224 MB file with concurrent ranged GETs took 4.1 s; past
  32 MiB the open response now serves the first piece and the rest is
  split so every worker takes one, at least 8 MiB and at most 32 MiB each:
  1.6 s in the harness's CANFAR remote lane, where fitsio reading a staged
  copy takes 3.5 s)
- remote: Keep spans up to 32 MiB on the open response
  (splitting every span of 8 MiB and more cost a cold 16 MB image over the
  harness's simulated WAN 219 ms against 188 ms on the one response: on a
  shared link more connections only add their handshakes and slow starts)
- Read scaled integer images in pieces on the core pool
  (a 1024x1024 int16 image with BSCALE/BZERO, read as float32, was one
  CFITSIO read and conversion on the calling thread, 1.17x slower than
  fitsio and 1.5-1.6x slower than CFITSIO called directly in a CANFAR
  session; from 2 MiB of stored pixels up, every pool thread now preads a
  piece and converts it with CFITSIO's own routines, the same pixels bit
  for bit: 0.86 ms to 0.40 ms on an Apple M2, 3.45 ms to 1.4 ms at
  2048x2048)
- Read large uncompressed images in pieces on the core pool
  (a 16 MiB image was one pread and one byte-swap pass, floats a CFITSIO
  read and swap, on the calling thread: 2.3-2.6 ms on GitHub's x86_64
  runners and 1.1-1.3 ms on aarch64, slower there than converting a mapping
  of the file, 0.6 ms; from 2 MiB up, 512 KiB pieces are now read and
  swapped in cache by every pool thread: 1.8-2.2x as fast on x86_64 and
  2.3x on aarch64 with four threads, 2.7-3x at 64 MiB)
- data: Trust a dataset's verified cached copies without a stat per item
  (a warm DataLoader epoch over 128 remote 64x64 stamps still spent 6.3-10.9
  us per item more than over local files on GitHub's x86_64 runners and
  19-20 us on aarch64; 3.7-5.7 us and 13.4 us now, 0.71-0.83x of fitsio
  reading staged copies)
- cfitsio: Decode RICE_1 tiles a 64-bit word at a time
  (CFITSIO's decoders refill their bit buffer a byte at a time: a 16-bit
  tile of noise decoded at 410-530 MB/s on GitHub's x86_64 runners and
  440-590 MB/s on aarch64; with GCC and Clang builds the vendored decoders
  now run 1.5-1.7x and 1.8-2x as fast, and return the same pixels, status
  and messages on every stream, valid or corrupt)
### Docs
- install: List the zlib headers a Linux source build needs
- changelog: Rc4 carries the build fix and the pool spin

## [1.4.0rc3] — 2026-12-02

### Changed
- **Breaking:** transforms: Remove the InterquantileNormalize alias

### Fixed
- transforms: Compute the mesh median without sorting on MPS
- cache: Preserve quoted decoded FITS extension names
- image: Preserve stored pixels and scaling in lossless rewrites
- cfitsio: Guard network resolution and quantization
- table: Wait for slow readers before mutating
- cfitsio: Terminate IRAF header cards before parsing
- cli: Avoid loading HTTP modules for local writes
- hdu: Bound header axis counts before looping over them
- cfitsio: Count every good pixel of a short quantized tile row

### Docs
- changelog: Curate the 1.4 release highlights
- Consolidate the guides around a tabbed cookbook and trim the references
- work: Record the rc2 to rc3 state in the 1.4.0 handoff
- work: Draft CFITSIO reports for the four patches added in rc3
- changelog: Fold the cleanup into the 1.4.0rc3 notes

## [1.4.0rc2] — 2026-11-30

### Fixed
- packaging: Verify offline rebuilds and gate release promotion
- ci: Run native and spawned-worker checks portably
- table: Honor CFITSIO drivers and the writer retry budget
- cli: Protect batch inputs and preserve copied table bytes
- io: Retain FITS metadata and unrelated cached readers
- header: Validate blank commentary before writing
- http: Keep range reads usable when TCP_NODELAY is refused

## [1.4.0rc1] — 2026-11-30

### Changes from 1.3.3

1.4 completes the FITS features planned for the 1.x series. The 1.4.x series
will receive bug fixes and bundled CFITSIO updates. Larger changes are planned
for 2.0.

### Added

- Tile-compressed binary tables, including reads of selected columns and row
  tiles, streaming writes, and CLI compression and expansion.
- Streaming image writers, writes into image subsets, in-place header updates,
  random-groups support, grouping-table members, and VOTable output.
- `torchfits.stage()` for local files and remote sources, cache budgets,
  resumable transfers, offline reads, and optional decoded FITS or array caches.
  Object stores use the optional `torchfits[cloud]` extra.
- HTTP range reads for images, cutouts, headers, and tables, so small reads can
  fetch the required parts of a large remote file.
- Dataset row windows, lazy table reads, multiband decoded caches, and batch-aware
  transforms for masks, inverse variance, background subtraction, and RGB images.
- CLI header templates, FITS conformance checks, compression trials, in-place
  compression, and progress reporting.

### Fixed

- NaN preservation in quantized floating-point images, signed and unsigned
  scaling, nested table nulls, variable-length arrays, and string decoding.
- Stale readers after file replacement, concurrent readers and writers,
  descriptor exhaustion, and failed or interrupted output publication.
- Bounds checks and thread-safety fixes in bundled CFITSIO for compressed
  images, compressed tables, and malformed files.

### Performance and wheels

- Parallel image tile encoding and decoding, faster table projections and
  filters, and lazy CLI imports. Measurements and their host details live in
  [torchfits-harness](https://github.com/astroai/torchfits-harness).
- The native extension exchanges buffers through DLPack and targets the CPython
  stable ABI. Python 3.12 and later share one wheel per platform, and Python 3.11
  has its own wheel. Linux x86_64 and aarch64 and macOS 14+ arm64 are supported.
- Bundled CFITSIO remains 4.7.0 with local fixes. PyTorch 2.12+ is supported,
  with PyTorch 2.15+ required on macOS with Python 3.15.

### Upgrading from 1.3

- Python 3.11+, NumPy 2.4.6+, and PyArrow 26+ are required.
- String decoding is strict by default. Use `encoding=` for the source encoding
  or `decode_errors="replace"` when replacement is acceptable.
- Recreate quantized image files written by 1.3 from input images containing
  NaNs. Those pixels could have been stored incorrectly.
- New exception classes retain the built-in base classes callers already catch.
  Code matching error-message text may need adjustment.
- `shape_cells=False` and SQL three-valued null filtering remain the defaults
  through 1.x. Reads, writes, and device transfers keep their established
  defaults.

The [upgrade guide](compatibility.md#upgrading-from-13) describes the behavior
changes. The [format coverage table](compatibility.md#fits-format-coverage)
lists the tests for each supported FITS feature.

## [1.3.3] — 2026-11-20

Final release of 1.3.3rc1, with no code changes. The full wheel matrix was
built and validated from the candidate:
- Linux x86_64 and aarch64, and macOS arm64;
- one `cp311` wheel and one `cp312-abi3` wheel per platform.

The candidate wheel was installed and smoke-tested on PyTorch 2.12.1 and
2.15.0. See **1.3.3rc1** below for the highlights and behaviour changes: the
native extension no longer links libtorch, and one wheel serves `torch>=2.12`.

## [1.3.3rc1] — 2026-11-20

### Highlights
The native extension no longer links libtorch. It decodes into its own
buffers and hands each result to PyTorch through DLPack (zero copy, public
Python API only), and it is built against the CPython stable ABI. One wheel per
platform (`cp312-abi3`, plus `cp311`) now works with **PyTorch 2.12 and every
later release** (`torch>=2.12`, no upper bound) instead of one torchfits
release per PyTorch minor. Dtypes, zero-copy behaviour, scaling, string,
variable-length and NULL handling are unchanged.

### Behaviour changes
- **PyTorch range.** The runtime requirement is `torch>=2.12` (was
  `>=2.14,<2.15`). CI tests the floor and the newest release (2.15);
  `scripts/torch_support.json` records both.
- **No `[cpu]` / `[cuda]` extras.** They pinned one PyTorch minor's build
  flavour. Install the PyTorch build you want first
  (`pip install torch --index-url https://download.pytorch.org/whl/cpu`, or a
  `cuXXX` index), then `pip install torchfits`.
- **No import-time PyTorch version check.** `import torchfits._C` loads no
  libtorch and no longer raises "built for PyTorch X.Y"; the first tensor result
  imports `torch.utils.dlpack`.
- **Threads.** Native table decoding runs on torchfits's own pool, sized by
  `TORCHFITS_NUM_THREADS`, instead of PyTorch's intra-op pool, so
  `torch.set_num_threads` no longer limits it.
- **Building from source needs no PyTorch.**

### Changed
- **Breaking:** native: Link no libtorch; one abi3 wheel serves torch>=2.12

### Fixed
- data: Select where= rows by advanced indexing, not index_select
  (torch before 2.14 has no `index_select` for uint16/uint32/uint64, so
  `where=` on a table dataset with an unsigned column fell back to the Arrow
  representation)

### Performance
- core: Let the caller claim parallel_for chunks; idle workers spin briefly
  (buffered table reads of 50k-100k rows are 20-40% faster than 1.3.2 on an
  8-core arm64 Mac; 2k-10k-row windows and image reads are within ~5%). Each
  returned tensor costs about 0.3-0.6 us more to hand over (DLPack import
  instead of a libtorch wrap), visible only on many tiny reads: a 64x64 cutout
  +0.3 us (+20-30%), a 100-column 1k-row table +60 us (+15-25%).

### Docs
- backlog: Drop r7c-22, commentary replay is fixed in 1.3.2

## [1.3.2] — 2026-11-03

Final release of 1.3.2rc1 with no code changes: the full wheel matrix
(Linux x86_64/aarch64 for Python 3.11–3.15, macOS arm64 for 3.11–3.14) was
built and validated from the candidate. See **1.3.2rc1** below for the
highlights, behaviour changes, security fixes and the complete list.

## [1.3.2rc1] — 2026-11-03

### Highlights
A correctness and safety release from a full audit of the library. Many
fixes change results that were silently wrong in 1.3.1 (BIT columns, `where=`
on integer and NULL columns, uint64 and int8 data, scaled-column edits, stale
handles after a file replace), close four ways around the remote-URL SSRF
guard, and make every write atomic. Read **Behaviour changes** before
upgrading.

### Behaviour changes
- **Exceptions.** A missing HDU (unknown EXTNAME, out-of-range or negative
  index) raises `torchfits.HDUNotFoundError` on every route; it is also a
  `KeyError`, `IndexError`, `ValueError` and `RuntimeError`, so existing
  `except` clauses keep working. A missing local file raises
  `FileNotFoundError` (also a `RuntimeError`) on every route. `write()` raises
  `ValueError` / `TypeError` for bad arguments instead of wrapping them in
  `RuntimeError`. `read_extname` raises for a missing file or HDU (it still
  returns `None` when the HDU has no EXTNAME); `read_batch(strict=False)` keeps
  those two error types.
- **TNULL** is compared with the raw stored value (FITS standard), and
  torchfits now writes it that way. Files written by 1.3.1 with a value-domain
  unsigned TNULL still read their nulls.
- **uint64 and int8.** uint64 images and columns (BZERO/TZERO = 2**63) read as
  `torch.uint64` instead of float64 and can be written. int8 table columns are
  written with TZERO = -128 and read back as int8 (1.3.1 stored them as uint8).
- **`where=`:** `IS NULL` also matches NaN; `== NULL` / `!= NULL` on numeric
  columns raise; quoted literals are taken literally (only `''` escapes);
  predicates on vector columns raise on every backend.
- **Refused operations** (they used to corrupt or silently misbehave):
  - HDU edits that would renumber other HDUs, edits on a read-only file, and
    `delete_hdu(..., compress=...)`;
  - `update_rows` with out-of-range integers, non-ASCII strings in table
    mutations, `delete_rows(path, None)`;
  - a leading `!` or a CFITSIO `[...]` / `(...)` section in a write path;
  - tile compression of 64-bit integer images;
  - remote URLs containing `@`, non-canonical numeric hosts, non-global
    addresses, and redirects to another host.
- **HDU edits** (`insert_hdu`, `replace_hdu`, `delete_hdu`) copy untouched
  HDUs byte for byte, so they keep their tile compression and scaled storage;
  `compress=` applies only to the HDU being written.
- **Table datasets** return the same torch-native values with and without
  `where=` (nulls as stored sentinels; use `TNullToNan`).
- **`replace_column`** takes physical values on scaled or unsigned columns,
  and an unsigned dtype without `format=` replaces the column layout.
- **Transforms:** `rgb()` returns float32; `MeshBackgroundSubtract` now really
  sigma-clips each tile with `n_sigma` / `max_iter` (`max_iter=0` restores the
  plain tile median).
- **CLI:** `diff` compares pixels and table rows exactly (exit 0 means
  identical data); `stats` skips NaN/BLANK pixels, reports them as `nbad`,
  uses float64 and a midpoint median, and gives exact integer min/max for
  integer images; `convert` to PNG puts pixel (1,1) bottom-left by default
  (`--origin upper` for the 1.3.1 orientation); `setkey` refuses structural
  keywords and refreshes existing checksums; `cutout --box` shifts CRPIX.
- **`clear_cache(disk=True)`** removes the cache root and only torchfits'
  own download files from a `TORCHFITS_REMOTE_CACHE` directory set outside it.

### Security
- The remote-URL guard covers every CFITSIO network driver and refuses
  non-canonical numeric hosts (e.g. `0177.0.0.1`), non-global addresses
  (including CGNAT) and `@` anywhere in the URL. Patched CFITSIO no longer
  follows redirects to another host, honours `@` only in the authority, and
  no longer reports uninitialised memory in HTTP errors.

### Added
- io: Read and write uint64 with the FITS BZERO/TZERO = 2**63 convention
- io: Accept an EXTNAME in write_checksums and verify_checksums
- data: Add return_label= to the image, cube, tensor and table datasets
- data: Accept labels= and label_key= on the image and cube iterable datasets
- io: Add HDUNotFoundError for unknown or out-of-range HDUs
### Fixed
- http: Block IANA special-purpose ranges on every Python version
- io: Serve Python-fetched https cutouts on builds without libcurl
- table: Allow update_rows/append_rows on unsigned columns
- table: Gather complex columns at full width in filtered mmap reads
- table: Convert VLA row payloads to the column type on append/update
- io: Validate every HDU header before the native writers create a file
- table: Skip caller cards that would rewrite a written table's layout
- table: Read an ASCII schema 'Aw' width after the code letter
- io: Refuse non-CPU arrays in native image and table writes
- table: Refuse a foreign capsule as an mmap TableReader
- table: Stop reading stride(0) of a 0-d BIT or byte-string payload
- table: Flush a borrowed handle before reading a table through it
- io: Stop handles opened before a file replace using the new file's metadata
- table: Read 'PA' VLA columns as bytes and reject 'PC'/'PM'/'PX'
- table: Write rAw sub-string columns one row per value
- table: Validate the whole rename_columns mapping before writing TTYPEn
- io: Keep FITSFile handles safe across get_num_hdus, table reads and close
- io: Reset the compression quantize level for every HDU
- table: Stop truncating float literals in integer-column pushdown filters
- table: Read BIT columns row by row when the repeat is not byte-aligned
- stats: Promote float32 to float64 for quantiles over > 2**24 elements
- build: Apply NIOBUF/MINDIRECT to every target via a vendored-header patch
- build: Require the core to define every CFITSIO symbol _C imports on ELF
- build: Ship the bzip2 license with wheels that bundle libbz2
- build: Drop the dead CFITSIO_HAVE_SSSE3 define and document SSSE3
- build: Clear a cached USE_BZIP2 when TORCHFITS_USE_BZIP2 is OFF
- core: Bound the shared per-path metadata registry
- core: Keep started pool workers when a worker thread cannot start
- core: Create the core thread pool once under concurrent first use
- core: Re-validate extended-syntax paths and stop caching URLs
- core: Publish path-level probe answers only for the current generation
- core: Type read_keys values the way read_header does
- table: Reject a schema bit repeat that disagrees with the payload width
- build: Size BZIP2 float tiles correctly and reject short bzip2 tiles
- build: Keep the vendored CFITSIO tree when vendor.sh fails
- io: Compress uint16 images with PLIO_1
- io: Refuse HDU edits that would renumber the other HDUs
- io: Keep untouched scaled images' stored codes across HDU edits
- cache: Clear overridden remote and sample roots with clear_cache(disk=True)
- io: Take the read-cache file signature before reading
- io: Invalidate path caches after write_checksums
- io: Write numpy images with negative strides
- io: Match EXTNAME case-insensitively in replace_hdu and delete_hdu
- io: Stop rewrites from stacking CFITSIO's standard COMMENT block
- io: Keep x.fits.gz gzip-compressed on overwrite and HDU edits
- io: Drop BSCALE/BZERO copied onto an integer tensor of another BITPIX
- io: Let write() raise the documented ValueError for invalid input
- io: Reject CFITSIO's '!' clobber prefix in write paths
- io: Never clobber or delete a file that appears during overwrite=False
- io: Keep a source TFORM on rewrite only for the same column layout
- table: Write and read int8 columns with the signed-byte convention
- table: Write uint64 TZERO = 2**63 exactly on every path
- io: Honor mode= and EXTNAMEs on every read route
- io: Refuse HTTP range cutouts of table HDUs
- io: Validate cached reads of file.fits[N] and file:// paths against the file
- where: Take string literals literally and align read_torch literals
- table: Key cached native table readers by the resolved path
- hdu: Resolve TableHDURef column-file edits against the file's columns
- hdu: Renumber column cards when TableHDU.to_fits writes a subset
- table: Carry typed header cards through insert/replace_column
- table: Re-stamp CHECKSUM/DATASUM after row and column edits
- where: Refuse vector-column predicates on every backend
- where: Resolve cpp-backend string predicates with the caller's decoding
- table: Check ASCII and width for strings in every row mutation
- table: Write None in string columns as a blank value
- table: Reject delete_rows(path, None) instead of deleting every row
- table: Compare TNULL with the stored value before TSCAL/TZERO
- table: Refuse out-of-range integers in update_rows before writing
- table: Keep scaled columns' stored values across insert/replace_column
- where: Compare integer columns exactly against float and wide literals
- where: Keep NULL OR TRUE rows with Kleene and/or
- table: Write signed payloads into uint64 columns as physical values
- table: Infer ASCII TFORMs for column edits on ASCII tables
- table: Write 0-row numpy string columns with their dtype width
- hdu: Give refreshed TableHDURef views typed header cards
- where: Read quoted literals literally in the public parse helpers
- hdu: Keep untouched HDUs byte-identical across insert/replace/delete
- table: Size numpy string columns from their dtype width
- table: Read scaled cells of gzip tables from the decompressed stream
- io: Write None, complex and big-int header values read_header returns
- header: Keep orphan CONTINUE cards off earlier string values
- hdu: Report the DataView dtype with the native reader's exact rule
- hdu: Look up HDUList names like CFITSIO and support "in"
- hdu: Keep Header.copy, | and |= on the card list
- hdu: Rebuild Header from its cards under pickle and copy
- http: Connect to the configured proxy instead of the pinned target
- data: Never cache a non-FITS HTTP body as a download
- http: Guard every CFITSIO network driver scheme
- io: Report missing libcurl and CFITSIO's reason on open failures
- http: Stop CFITSIO following redirects to unguarded hosts
- http: Refuse non-canonical numeric hosts and non-global addresses
- scripts: No --user cibuildwheel install; fail CFHT fetch on missing frames
- release: Refuse Unreleased notes for a final release
- scripts: Make ci-local build first and run mypy, changelog-check, full tests
- scripts: Never pick a pre-release tag for the stable docs root
- scripts: Count launcher failures in the CANFAR CUDA verify summary
- scripts: Report failing wheel build/verify cells as FAIL
- scripts: Parse breaking and revert subjects; reject non-conventional ones
- data: Collate nested per-arm dicts in fits_collate_fn
- data: Keep table dataset rows torch-native under where=
- transforms: Broadcast spatial masks in weighted stats and IRAF zscale
- transforms: Ignore empty tiles in the mesh background 3x3 filter
- transforms: Run IRAF zscale on MPS in float32
- transforms: Keep NaN/masked pixels out of the IRAF zscale fit
- cli: Decompress restores a compressed primary image as the primary
- cli: Setkey coerces only plain numeric literals
- cli: Convert reports bad --columns/--where as usage errors
- cli: Cutout --box shifts CRPIX to the cutout origin
- cli: Arith keeps huge integral scalars as floats
- cli: Arith output dtype no longer follows a float64 operand B
- cli: Arith stacks HDUs only when their dtypes match
- cli: Setkey validates before copying to -o/--out-dir
- cli: Setkey refreshes CHECKSUM/DATASUM in edited HDUs that had them
- cli: Setkey refuses structural and tile-compression keywords
- cli: Setkey --delete/--rename find HIERARCH keywords
- cli: Report compressed image shapes row-major like uncompressed ones
- cli: Cutout checks compressed image size and refuses -e with a section
- cli: Stats over finite pixels in float64 with midpoint median
- cli: Diff compares pixels and table rows exactly
- transforms: Compose accepts plain callables
- hdu: TableHDURef reads its header lazily and validates every window
- table: Keep where= reads torch-free unless torch is already imported
- transforms: Sigma-clip mesh background tiles with n_sigma and max_iter
- table: Accept pathlib.Path in table.write cache invalidation
- io: Let remote cutouts of tile-compressed HDUs fall back to a download
- io: Create and open paths with '[' in a directory literally
- io: Raise argument errors from open(mode=) and table.read(hdu<0) as is
- io: Keep delete_hdu torch-free and correct the torch-free table
- hdu: Refuse insert/replace/delete_hdu on a read-only file
- hdu: Splice HDUs in files with trailing bytes after the last HDU
- write: Skip an empty in-memory primary when writing a compressed MEF
- hdu: Route HDUList.write through torchfits.write's path contract
- io: Raise a readable open error when CFITSIO's error stack holds raw bytes
- http: Refuse '@' in CFITSIO URLs and parse userinfo only in the authority
- io: Let write() raise argument TypeErrors unchanged
- table: Infer the TZERO convention for unsigned and int8 in insert_column
- table: Raise ValueError naming TNULL/TSCAL/TZERO for bad schema numerics
- table: Return typed empty columns for 0-row tables and num_rows=0
- io: Write the uint64 BZERO/TZERO offset as the exact integer 2**63
- table: Let replace_column adopt the layout of unsigned and int8 values
- io: Reject tile compression of 64-bit integer images up front
- io: Raise FileNotFoundError for a missing local file on every route
- cli: Report an out-of-range -e with the library's HDU message
- io: Raise HDUNotFoundError from table, HDU-edit and HDUList lookups
- table: Compare where= literals beyond int64 exactly in the native scan
- build: Stop the ELF link gate reading libc fflush/ffs* as CFITSIO
- write: Keep the empty primary's header cards on a compressed MEF
- io: Reject CFITSIO [..]/(..) sections on write paths
- io: Flush a write handle on close() while a TableReader borrows it
- table: Replace_column takes physical values on a scaled column
- table: Accept a uint64 tnull at or above 2**63
- table: Read 1.3.1 value-domain unsigned TNULL as a null
- errors: Keep except RuntimeError catching missing HDUs and files
- cache: Never delete user-configured cache override directories
- build: Stop the ELF link gate reading mangled C++ names as CFITSIO
### Performance
- png: Export PNG scanlines in one copy instead of per-element Python loop
- rgb: Float32 display path, in-place prep, subsampled p90; convert --origin

- io: Read a missing EXTNAME without an exception or lookup re-check
- io: Answer .fits.gz metadata from one decompression per file
- table: Read dense rows= selections through merged block reads
- io: Read EXTNAME/HDUNAME in one missing_ok call in the name scan
- io: Cache explicit mode= reads under a mode-keyed entry
### Docs
- Say the real-CFHT suites never run in CI and list both files
- Correct AGENTS.md claims about test markers, changelog-check, stubs
- examples: Say the cutout command now shifts CRPIX
- cli: Document convert --origin; align docs contract with CRPIX shift
- contributing: Make the torch-boundary audit recipe run
- architecture: Correct dtype map, image mmap ownership and env var list
- index: Say device= copies a host-decoded tensor, not native GPU decode
- examples-ml: Correct dataset output table, bash continuations and numbering
- api-transforms: Match signatures, rgb dtypes and weighted support to code
- api-data: Match zeropoint and rank lookup order to the code
- api-tables: To_duckdb returns a relation, not a connection
- install: Mark the bzip2/libcurl build flags as a diagnostic
- api-core-io: Correct read_batch_info, compression losslessness and errors
- api: Name Header.cards instead of a nonexistent read_header_cards
- io: Note that PLIO_1 uint16 images read 32768 off in astropy
- io: Document HDUNotFoundError and FileNotFoundError for lookups

## [1.3.1] — 2026-10-26

### Changed
- Make `torchfits.read` fully discoverable with explicit keyword-only options
  and remove ineffective cache-policy objects, ignored tuning arguments, and
  private compatibility exports.
- Make every CLI command self-describing, add root `--version`, register the
  supported transforms explicitly, and reject inapplicable or conflicting
  options before touching output files.

### Fixed
- Reject overflowing, truncated, or out-of-bounds binary, ASCII, and
  variable-length table geometry before allocation or I/O while preserving
  valid empty tables.
- Preserve every normalized option in multi-file reads and keep explicit mode,
  cache, scaling, dtype, row-window, and device behavior consistent across
  single-file and batch paths.
- Keep compression lossless by default, validate codec/dtype combinations,
  compare repeated header cards in order, complete multi-block remote headers,
  enforce probe deadlines, and prevent case or Unicode-equivalent output
  collisions.
- Build self-contained source archives and validate the exact wheel matrix,
  metadata, licenses, native linkage, macOS deployment floor, release-candidate
  provenance, archive safety, and artifact digests before publication.

### Performance
- Avoid redundant floating-point NaN masks and unnecessary table-read dispatch
  work without benchmark-specific routing or sampling heuristics.

### Documentation
- Synchronize the public API, CLI recipes, examples, supported Python/PyTorch
  lane, platform requirements, and guarded release procedure with the shipped
  implementation.

## [1.3.1rc3] — 2026-10-26

### Fixed
- Accept auditwheel's compound manylinux tags when they include the required
  manylinux 2.28 tag plus a compatible lower glibc floor for the same
  architecture.

## [1.3.1rc2] — 2026-10-26

### Removed
- Remove ineffective cache-policy configuration, private re-export shims,
  implementation-only exports, ignored loader tuning arguments, and ignored
  native image-write parameters instead of preserving no-op compatibility
  surfaces.
- Replace the hidden `read(options=...)` object and catch-all keyword surface
  with explicit, discoverable keyword-only read options.

### Fixed
- Reject overflowing or out-of-bounds binary, ASCII, and variable-length table
  geometry before allocation or I/O while preserving valid empty binary tables.
- Preserve every normalized read option across multi-file reads and prevent a
  top-level mode default from overriding an explicitly selected mode.
- Make every CLI option self-describing and enforce option applicability,
  destination collision checks, transform registration, lossless compression
  defaults, complete remote headers, ordered duplicate header cards, stdin-only
  `setkey`, and root version reporting.
- Require an exact release-candidate source tree, validate the complete wheel
  matrix and native platform floor, ship self-contained source archives, and
  require explicit approval before stable PyPI and GitHub publication.

### Performance
- Avoid redundant floating-point NaN masks for comparisons whose IEEE result
  already excludes NaNs, and remove redundant table-read dispatch work.

### Docs
- home: Focus the home page on arrays, tables, and cutouts
- roadmap: Drop the out-of-scope list
- Synchronize the public API, CLI, platform requirements, examples, and release
  procedure with the 1.3.1 implementation.

## [1.3.1rc1] — 2026-10-24

### Fixed
- Correct the cache docs and enforce the rc gate
  `clear_file_cache` is documented for what it actually clears, the cache
  policy is expanded in one place, `TableHDU.select` keeps its source path,
  and the wheel workflow refuses a stable tag with no `vX.Y.Zrc*` tag.
- Drop the stale handles flag and pin TableHDU header to keyword
  `cache_subsystem_policy()` no longer reports the removed `handles` flag, so
  `clear_file_cache(**cache_subsystem_policy("all"))` works again. `TableHDU`
  takes `header`, `source_path` and `source_hdu` as keyword-only, so a
  positional header can no longer bind as `source_path` and drop the header
  cards on write.

- release: Build the sdist without installing torch
  The sdist job no longer installs the torch wheel. An isolated build pulled
  that 2 GB wheel, filled the runner disk, and left the tag without an sdist.
- release: Map wheel tags with portable sed
  Wheel filenames are parsed with a sed expression that works on both GNU and
  BSD sed, so macOS can map a wheel back to its Python tag.
- release: Skip the build dependency check for the sdist
  `--no-isolation` still checks build requirements, so the sdist build passes
  `--skip-dependency-check` and does not require torch.
### Docs
- release: Require an rc tag before every stable release
  `scripts/check_release_rc.py` runs before PyPI upload and refuses a stable
  tag with no matching `vX.Y.Zrc*` tag.

### Added
- build: Add an opt-in instrumented coverage build
  `-DTORCHFITS_COVERAGE=ON` instruments the extension, the torch-free core and
  vendored CFITSIO with `--coverage` at `-O0` (IPO off) for gcovr reports; the
  option fails at configure time on a compiler without gcov support.

### Dependencies
- packaging: Require numpy 2.4.6 and pyarrow 25

## [1.3.0] — 2026-10-22

### Added
- hdu: Make open() and header inspection torch-free
  (`torchfits.open()` and header/HDU inspection never import PyTorch).
- table: `table.read` (Arrow) no longer imports PyTorch either: the native
  engine exposes column storage through a read-only buffer view, so the Arrow
  destination is torch-free even though the extension stays torch-linked.
- table: `uint16`, `uint32`, and `uint64` tensor columns keep their Arrow dtype
  instead of silently degrading to `int64`.

### Changed
- PyTorch 2.14 lane: wheels are ABI-matched to `torch>=2.14,<2.15`, and the CUDA
  flavors are `cu126` and `cu130` (`cu128` and `cu129` are not published for
  2.14). The extension now builds as C++20, which torch 2.14's headers require.
- Supported Python is now 3.11-3.15. 3.10 is dropped: PyTorch 2.14 is the last
  release that ships `cp310` wheels, and 3.15 is stable as of 3.15.0.
- Python 3.15 support is Linux-only in this release: PyTorch 2.14's cp315
  macOS/Windows wheels were built against CPython 3.15.0b3 headers and crash
  on the first tensor operation outside the main thread
  ([pytorch#200779](https://github.com/pytorch/pytorch/issues/200779)).
  macOS keeps cp311-cp314 wheels; Linux publishes cp315.

### Removed
- Deprecated no-op cache knobs: `torchfits.cache.configure_cache()`,
  `CacheManager.configure_cpp_cache()`, `clear_file_cache(handles=)`,
  `ReadOptions.handle_cache_capacity`, and `TableHDU(col_stats=...)`.

### Fixed
- scripts: Anchor the duplicate-cpp guard to the repository root
- real-data tests: Skip per dataset instead of failing on a partial corpus
- ci: Stop publishing macOS cp315 wheels for the broken torch 2.14 ABI
- table: Accept NumPy scalars as filter literals
- table: Reject NumPy bool literals on every NumPy release
- table: Return a `memoryview` for the VLA offsets fallback so the Arrow
  conversion no longer rejects it with `TypeError`.
- table: Retry a buffered read when an `mmap=True` row slice cannot use the
  mmap layout (VLA, scaled, ASCII) instead of dropping to the row-by-row scan.

### Performance
- table: Wrap native column buffers instead of copying through NumPy
  (the extension exports a read-only buffer view, so fixed columns, numeric
  vectors, and fixed-width byte strings are zero-copy end to end; Arrow keeps
  the tensor storage alive).
- table: Apply the FITS `uint16`/`uint32` offset by flipping the sign bit in
  place instead of upcasting to `int64` and allocating twice.
- table: Wrap VLA offsets and 2-D numeric columns without a second copy.

### Docs
- Finish the 2.14 lane sweep
- Note the macOS Python 3.14 wheel cap

## [1.2.3] — 2026-10-20

### Fixed
- table: Stop listing a nameless column twice in filtered and sliced reads

## [1.2.2] — 2026-10-20

### Added
- `InterquantileScale.compute_scale()` returns the scale statistic without
  changing the cached state used by `inverse()`; `eps` must be finite and positive.
- transforms: Expose interquantile scale statistic

### Fixed
- build: Avoid CUDA discovery for CPU extension
- header: Unfold HISTORY/COMMENT lists instead of a std::bad_cast
- schema: Keep nameless table columns under the readers' COL<i> name

### Docs
- Point parity and real-data evaluation at torchfits-harness

## [1.2.1] — 2026-10-14

### Fixed
- `table.read_torch(where=)` translates negative TNULL sentinels to physical
  nulls via `_tnull_in_tensor` on unsigned integer columns, matching `table.read`.
- `fits_set_bscale` errors during raw image reads now raise `RuntimeError` rather
  than silently reading scaled pixels.
- `write()` with `compress=True` raises `QuantizeError` when `quantize=` is
  passed for multi-HDU sequence inputs, matching uncompressed sequence writes.

### Removed
- Seven test-only native entry points (`read_full_numpy`, `read_full_numpy_cached`,
  `read_full_unmapped`, `read_full_scaled_cpu`, `read_tensor_from_handle`,
  `read_hdus_sequence_last`, `echo_tensor`) and 32 redundant `hasattr(cpp, ...)`
  probe branches are removed.

## [1.2.0] — 2026-10-14

### Removed
- `torchfits.cpp` legacy alias is removed. The native surface is private
  (`torchfits._cpp`); user-facing code should use `torchfits.read`,
  `torchfits.table`, and `torchfits.open`.

### Fixed
- Scaled BITPIX=8 and BITPIX=16 images are read as float32. 1.2.0rc1 returned
  float64 for every scaled image that was not an integer convention. BITPIX=32
  and 64 stay float64, so 16777217 is not rounded.

## [1.2.0rc1] — 2026-10-07

Candidate for 1.2.0. Same PyTorch requirement as 1.1.3 (`torch>=2.13,<2.14`), Python 3.10–3.14. The differences from 1.1.3:

**Results that change**

- A scaled image that is not an integer convention is read as float64. 1.1.3 used float32, so a BITPIX=32 value such as 16777217 rounded to 16777216. The signed-byte and unsigned conventions (`BSCALE=1` with `BZERO=-128`, `32768`, or `2147483648`) stay integers. `quantize="robust"` is BITPIX=16, so this candidate reads it as float64 too.
- `LogStretch` and `SqrtStretch` keep integer input in floating point. 1.1.3 cast the stretched values back to the storage dtype, so a uint16 image collapsed toward 0 and 1.
- A companion DQ extension of zeros is a mask of valid pixels. 1.1.3 treated every zero as invalid, so mask-aware stats became NaN. Decode a real bitfield with `mask_is_dq=True`.
- `table.read_torch(where=)` drops rows whose compared value is NaN, and a duplicated `TTYPE` keeps the first column. A numeric filter no longer builds a Python index of every kept row; that list is only for strings and variable-length columns.

**New since 1.1.3**

- Header and metadata calls (`read_header`, `read_keys`, `read_shape`, `read_num_hdus`, and the other path-based probes) go through `libtorchfits_core` / `torchfits._core` and do not load PyTorch. `torchfits.open()` still does.
- Arrow reads of fixed columns and flat variable-length values do not import PyTorch. `table.read_torch` and `table.scan_torch` are still the tensor APIs.
- Transforms record calibration state (`STORED`, `PHYSICAL`, `CONTINUUM_NORMALIZED`, `NORMALIZED`) and raise if they would calibrate data twice. Affine transforms propagate inverse-variance and masks. New transforms: `MeshBackgroundSubtract`, `SigmaNormalize`, `AffineTransform`, IRAF zscale (`algorithm="iraf"`).
- Datasets can take spectrum wavelengths, DQ masks, an IFU spectral window, table row shards, and a band list. `rgb(..., dtype=)` can keep a display composite in float32.
- The CLI commands `info`, `header`, `probe`, `verify`, `table`, `copy`, and `setkey` do not import PyTorch. Commands that return pixels do. `-j` / `--jobs` is applied. A repeated `-e` index is an error, and `cutout --box` must hit the image. A tile-compressed image is reported as an image, not a catalog.

**Also fixed since 1.1.3**

- `write(..., quantize="robust")` no longer flattens a sparse image to the global min/max.
- Paths may be `os.PathLike`. Non-ASCII header text is rejected instead of rewritten. A repeated keyword resolves to its first value, including `HISTORY` / `COMMENT` chains.
- A `where=` read rejects a request the same call would reject without a filter, and it no longer drops a variable-length column. `table.update_rows` does not invent rows past the end of the table.
- A failed write no longer destroys the file it was replacing, and deleting the last HDU no longer deletes the file.
- Transforms accept a `{"flux", "ivar", "mask"}` dict, not only a tensor. Non-finite pixels are left out of statistics, so one infinity no longer zeros a `SigmaClip` frame.
- `numpy>=1.26` and `pyarrow>=17`. The wheel ships `_C`, `_core`, and `libtorchfits_core` from one build; a mismatched set fails at import.

## [1.1.3] — 2026-09-09

### Fixed
- `FITSHeaderScale` / `FITSScaleColumns` keep integer inputs as float after
  `BSCALE*x+BZERO` (the unsigned convention `BZERO=32768` on int16 no
  longer wraps; fractional BSCALE is no longer truncated).
- `_median` / `_quantile` promote float16/bfloat16 to float32 (`torch.quantile`
  rejects half dtypes); `LogStretch` upcasts before `1 + a*x` so float16
  no longer overflows to inf.
- `SigmaClip(dim=(), fill="median")` fills with the global median instead
  of a per-element identity.
- `FITSHeaderNormalize` maps integer counts through float64 when the
  storage width is 32 bits or more, so values above `2**24` stay distinct.
- `table.read_torch(where=...)` with no `columns=` returns every column
  (matching Arrow `table.read`); `table.schema(columns=[...])` uses the
  requested field order.
- `FITSFile::read_subset` returns the image's true dtype for degenerate
  (zero-width/height) cutout boxes instead of always float32.
- `HDUList.fromfile` no longer reads every header twice (headers from
  the batch open are reused), and the `HDUInfo.header` binding preserves
  duplicate HISTORY/COMMENT cards.
- `TableHDURef.replace_column_file` mirrors the new `TFORM` into the
  in-memory header (matching `insert_column_file`).
- `Header` constructed from 3-tuples normalizes keys and scalar values
  like every other set path.
- HTTP Range HDU walks account for BINTABLE heap size (`PCOUNT`/`THEAP`),
  so cutouts past VLA columns or compressed images no longer fall back
  to a full-file download when the heap exceeds the scan cap.
- CLI `arith --hdu2` reads operand B once instead of per A-HDU;
  `arith`/`compress` `--out-dir` names strip CFITSIO `[section]`
  suffixes; `stats` upcasts integer images once.
- `bench_arrow_tables.py` uses the current `table.read` signature.
### Changed
- Derived `TableHDU`s (`filter`, `select`, `head`, `add_column`, ...) own
  a copy of the source header, so later mutations of the derived header
  no longer leak into the parent.
- CLI `transform` preserves safe header keys (WCS, EXTNAME, etc.) on
  float outputs instead of dropping the whole header; only scaling
  keywords (`BSCALE`/`BZERO`/`BLANK`, `DATAMIN`/`DATAMAX`) and checksum
  stamps are dropped.
- CLI `compress` resolves IO pairs through the shared batch resolver.
- `get_cache_stats` no longer reports counters that were never updated.
- Removed the unreachable `tzero is None` branch in `fits_schema`.

### Added
- `InterquantileScale` transform for robust scaling by interquantile range;
  `FitsStagedCutoutIterableDataset` can load companion HDUs (e.g. label or
  mask maps) alongside the image HDU (#241).

### Docs
- Documentation rewritten in plain user-facing language: internal tracking
  codes and process jargon removed, benchmark and install pages glossed.

## [1.1.1] — 2026-08-29

### Fixed
- `table.read_torch(where=)` drops TNULL sentinels and uses range-safe
  compares, matching Arrow `table.read`.
- Robust-quantize BLANK pixels are NaN on `torchfits.read`, including
  uncompressed scaled images. Native IEEE float/double HDUs
  keep Inf and signed zero (`fits_read_img` nulval is only for BLANK
  and compressed tiles; CFITSIO `fnan` would otherwise replace them).
- `torchfits copy` is a byte copy (`shutil.copy2`); same-path I/O is
  refused; `HDUList.write` to an existing path uses tempfile+replace.
- `TableHDURef.head` composes an existing row window.
- Header cache hits clone `Header` from cards; `raw_scale` reaches the
  fallback reader.
- `replace_hdu` strips stale `Z*` cards; checksum rewrites restamp when
  the input had stamps; `verify_checksums` reports `present`.
- Table `.fits.gz` / `.zip` refuse the buffered pread path; TSBYTE mmap
  matches CFITSIO; TFORM repeat overflow raises.
- CLI: unsigned `diff` min/max, Ctrl-C exit 130, JSON without NaN.
- HTTP Range cutouts of integer images with `BLANK` fall back to CFITSIO
  so missing pixels are NaN rather than the sentinel code.
- Writing an already-decoded float with a copied integer header drops
  `BSCALE`/`BZERO`/`BLANK` so CFITSIO does not scale twice (CLI cutout
  and arith).
- Quantized table `TNULL` values are Arrow nulls, so `where="V IS NULL"`
  matches. Native float NaN without `TNULLn` is unchanged.
- Import sets `KMP_DUPLICATE_LIB_OK` when unset (macOS libomp).
- build: Portable sha256 verification in vendor.sh (macOS runners)
- changelog: Rank final tags above prereleases in latest_tag
- build: Select sha256 tooling by OS, not binary presence

- Completed the 1.1 correctness review for silent NaN/TNULL/copy bugs (#237)
- Completed the 1.1.1 release-readiness review (19 tracked findings closed)

### Changed
- `torchfits._cpp` no longer re-exports undocumented `_C` names.
- Root `to_astropy(path)` delegates to `table.to_astropy`.
- `read(hdu=[...], mmap=False)` and path-list batch honor mmap.
- `quantize=` on `HDUList` + `compress=` raises instead of being ignored.
- Linux wheels install `bzip2-devel` in manylinux so `HAS_BZIP2` matches
  macOS.
- Sanitizer CI uses the pixi `test` env (not uv) and quotes cmake
  define flags so bash does not split on `;`.

### Docs
- Benchmark headline cites git-mirrored `exhaustive_*_20260807_013736`.
  GPU copy is host-decode then `device=`. Complex columns are Partial on
  Arrow. Release runbook uses OIDC, not a PyPI token. Windows is
  unsupported. `CacheConfig.max_files` is a no-op.

### Added
- 1.1.1 identity-check test suite and example-gallery additions

## [1.1.0] — 2026-08-26

Feature + correctness release on the same 2.13 torch ABI lane. New
capabilities: checksum-stamped writes, GIL-free hot reads, clean
truncated-file errors, high-fidelity Astropy interop, memory-bounded
streaming filters, multiprocess-safe remote downloads, auto-adaptive
FITS RGB, and native whole-file `.bz2` FITS reads — plus a
major-release-readiness review that cleared a round of silent-corruption,
thread-safety, and supply-chain fixes.

### Features

- **Native whole-file `.bz2` FITS reads** on builds with bzip2 support
  (capability flag `torchfits._C.HAS_BZIP2`; vendored CFITSIO links
  libbz2 from the conda prefix *or* the system): every reader entry point
  decompresses transparently, while direct-I/O fast paths automatically
  route through CFITSIO. Writing a `.bz2`-named output is rejected —
  CFITSIO would silently create an uncompressed file; use
  `compress="BZIP2_1"` for tile compression instead.

- **`transforms.rgb(*bands)`** auto-adaptive RGB from 1–7 aligned filters
  (shortest wavelength first): scarlet-style mix, per-band sky-median
  subtract + MAD equalize unless `calibrated=True` / `zeropoints=`,
  fitspng-style MAD stretch, coupled asinh, saturation, and sRGB.
  NaN mosaic holes stay black (they are not treated as sky).
  Scene classification is blow-out-safe: a bright extended object (planet
  disk, galaxy core) whose post-equalize p90 towers above the noise is
  stretched against its own p90 instead of the faint-feature anchor, so
  extended targets never clip while deep/star fields keep their stretch.
  `lupton_rgb` stays the Astropy-parity 3-band mapping (reddest first).
- **`write(..., checksum=True)`** stamps CFITSIO `DATASUM`/`CHECKSUM`
  keywords on every HDU at write time (all payload types, compressed
  included); verify later with `torchfits.verify_checksums`.
- **Multithreaded reads scale**: hot C++ paths (`read_full`,
  `read_full_numpy`, header/shape/HDU-count probes) now release the GIL
  for open + I/O, so DataLoader threads no longer serialize behind one
  Python thread during disk or network access.
- **Truncated files raise instead of crashing**: mmap table reads,
  filtered scans, and row updates validate the header-claimed extent
  against the real file size and raise a clear "truncated" error rather
  than SIGBUS-killing the interpreter.
- **Multi-chunk buffered reads are correct again**: tables whose rows
  span more than one 16 MiB scratch chunk (payload > ~16 MB with caching
  disabled) could read from an unsized staging buffer after a prefetch
  rewrite — slow, garbage results on wide/mixed projections. Buffer
  rotation now happens only while prefetching; regression tests pin
  >16 MB reads against astropy.
- **High-fidelity `table.to_astropy()`**: TNULL-bearing columns become
  real `MaskedColumn`s (no more object-dtype degradation), TUNIT maps to
  `.unit`, and fixed-size vector columns keep their `(N, repeat)` shape.
- **Memory-bounded streaming filters**: `scan(..., where=...)` now
  evaluates predicates per batch as rows stream past — peak RAM tracks
  `batch_size`, not table size. Hidden predicate columns are projected
  out after filtering, and a fully filtered-out scan still yields one
  typed empty batch.
- **Multiprocess-safe remote downloads**: concurrent DataLoader workers
  sharing a cache directory are serialized by an OS file lock (exactly
  one fetch per URL), interrupted transfers resume via `If-Range`
  validators (stale partials restart cleanly instead of producing hybrid
  files), and servers without `Content-Length` trigger an explicit
  completeness warning.

### Changed

- **`torchfits convert` PNG default is auto RGB** (`--recipe auto`): 1–7
  files, blue→red order, `--brightness` / `--saturation` /
  `--calibrated` / `--zeropoints`. `--recipe lupton` keeps the previous
  3-band reddest-first `--q` / `--stretch` mapping.
- **Scalar-column shapes are now rank-1 everywhere**: FITS repeat==1
  columns read as ``(N,)`` through every path — `hdul[n].data[col]`,
  `hdul[n][col]`, `TableHDURef`, `read_torch`, `iter_rows`,
  `to_tensor_dict`, streaming chunks, and buffered/mmap reads alike.
  Vector columns (repeat>1) keep their shapes; packed string columns are
  never squeezed. Completes the accessor-only squeeze shipped in #234.
- `read_torch(start_row=..., where=...)` now filters **within** the row
  window, matching `table.read(row_slice=..., where=...)` and the Arrow
  engine. Previously the two entry points returned different populations
  for the same query.
- WHERE negation follows SQL three-valued logic on every engine:
  `NOT (X == 5)`, `X NOT IN (...)`, and `X NOT BETWEEN ...` exclude NULL
  rows exactly like their unnegated counterparts.
- TNULL sentinel values can no longer satisfy numeric predicates on the
  C++ pushdown / torch-mask paths; sentinel-only matches are excluded so
  all engines return identical rows for the same query.
- Batch fast paths (`read(list_of_paths)`, list-of-HDUs) honor
  `fp16` / `bf16` / `raw_scale` instead of silently returning raw data.

- `torchfits.cpp` is deprecated in favor of private `torchfits._cpp`;
  every attribute access warns. No-op native cache stubs (`configure_cache`,
  `get_cache_size`, `clear_file_cache`) left the public surface.
- `TORCHFITS_CFITSIO_CACHE_MB/_FILES` env vars removed; they configured a
  native cache that no longer exists. `cache.configure_cache()` /
  `CacheManager.configure_cpp_cache()` remain as documented no-ops emitting
  DeprecationWarning for one cycle.
- `write_tensor()` accepts `checksum=` for parity with `write()`.
- `torchfits.open()` accepts only `mode="r"`; in-place update modes are
  rejected with an actionable error.
- `TensorHDU.chunks()` is implemented: lazy row-band slabs equal to slices
  of `to_tensor()`. It previously called a binding that never existed and
  always raised AttributeError.
- `DataView.dtype` reports convention dtypes (uint16/uint32/int8) matching
  reader output rather than raw storage BITPIX.
- TableHDU schema caches hold strong header refs so GC id-reuse cannot
  serve stale schemas; `select()` rejects unknown columns and
  `head()` validates its argument.
- Vendored CFITSIO fetches are sha256-pinned and verified; unpinned tags
  fail closed unless `TORCHFITS_VENDOR_ALLOW_UNPINNED=1`; "latest"
  resolution removed. Conda/pixi builds compile the same pinned+patched
  CFITSIO as the wheels — PLIO buffer fix + BZIP2_1 on every channel.

### Fixed

- **BIT (`'X'`) table columns wrote corrupted bits** when `repeat % 8 != 0`
  (e.g. `'12X'`): both the initial writer and the buffered row-update
  writer passed flat element runs to `fits_write_col(TBIT)`, which maps
  them onto raw data-unit bits ignoring per-row padding. Every write call
  is now confined to a single row; verified byte-exact against astropy for
  8X/12X/16X/23X across all three write paths.
- Buffered table reads no longer leak a closed fd after a transient pread
  failure — a recycled descriptor could later serve an unrelated file's
  bytes as table data.
- Cached reads are isolated from caller mutation: in-place edits of a
  returned tensor no longer poison subsequent identical reads (the default
  read cache stores/hands out private copies).
- `replace_hdu` header preservation drops stale `BSCALE` / `BZERO` /
  `DATASUM` / `CHECKSUM`; grafting an unsigned-convention BZERO onto new
  float data previously made every reader misinterpret the replacement.
- `SigmaClip`: a single NaN no longer wipes the whole frame (valid mask is
  seeded from finite values even without a user mask); median fill of
  fully-masked groups yields 0 instead of NaN.
- `GlobalScalarNorm`: negative statistics divide sign-preservingly instead
  of exploding to ~1e30 scales; `inverse()` round-trips exactly; NaN no
  longer poisons `mean` / `rms` statistics.
- WHERE string literals survive parsing: `NAME == 'AT&T'` matches `AT&T`
  (not `AT AND T`), FITS doubled-quote escapes work (`'O''NEIL'`), and
  unterminated quotes raise instead of mangling.
- Header parser: LONGSTRN chains keep assembling correctly when any card
  carries a comment, and ESO `HIERARCH` cards parse to typed values under
  their full keyword (`ESO TEL AMBI TEMP -> 12.5`).
- Thread-local HDU metadata cache rotates its generation id when an
  out-of-band file replacement is detected, so stale shape/dtype/scale
  cannot be paired with new bytes on the mmap path.
- Unsigned-convention detection tolerates floating-point imprecision in
  stored `BZERO`/`TZERO` uniformly for images *and* tables (a file whose
  offset was serialized as 32767.999… now reads as uint16/uint32 on every
  path).

- **Compressed-image null pixels decode as NaN** (was silent 0): the null
  probe targeted a CFITSIO symbol that exists in no upstream release.
  ZBLANK is probed directly and float CompImage reads always pass NaN
  nulval. Regression suite vs astropy: tests/test_compressed_nulls.py.
- **`torchfits arith` no longer wraps/truncates integer images**: ops run
  in int64/float64 with saturating cast-back plus warning; `--dtype`
  overrides; div produces floats under `auto`.
- **`torchfits stats` works on unsigned-convention images**: min/max run
  after upcast instead of raising on missing uint reduction kernels.
- **`quantize="robust"` maps NaN/Inf to BLANK sentinel codes** with the
  keyword written, instead of packing non-finite values into valid codes
  that dequantize as real data.
- **WHERE float equality is engine-independent**; **schema() stops
  lying about complex columns**; **row windows keep VLA/string
  columns aligned**; **scan(mmap=True) handles scaled tables and
  ASCII HDUs**; chunk buffers zero-initialized; read_batch
  warnings document skip semantics; interop kwargs no longer leak to
  pandas; FITS numeric parsing accepts D-exponents / rejects `1_0`.
- **Transforms are functional** (no caller-tensor mutation via `.to()`
  aliasing); medians interpolate like numpy/astropy;
  SigmaClip/AsymmetricSigmaClip gain `fill="nan"`.
- **Random Groups images fail loudly** instead of decoding garbage.
- **`torchfits diff` treats NaN == NaN**: byte-identical files containing
  NaN pixels compare clean instead of reporting spurious differences.
- `torchfits --transform -J` fan-out builds one transform instance per
  worker file, so stateful transforms never share `_last_state` across
  threads.
- **Thread-safety**: TensorHDU reads use private per-call handles; shared
  TableReader instances serialize I/O. Stale-cache windows after
  header mutations closed by invalidating SharedReadMeta/readers in the
  header-card/key/checksum writers.

<!-- Per-commit one-liners below are maintained by
     scripts/update_changelog.py; do not delete without checking
     `pixi run changelog-check`. -->
- packaging: SPDX license expression for license-files; boundary test tracks _cpp move
- tables: Engine-aligned WHERE floats, honest complex schema, aligned windows, streaming fallbacks
- cli: Integer-safe arith, uint stats, NaN-aware diff, per-worker transforms

### Security

- `read_hdus` enforces the same SSRF/path guards as every other entry
  point (loopback/link-local/private targets were reachable before).
- HTTP credentials (`TORCHFITS_HTTP_TOKEN` / `TORCHFITS_HTTP_AUTHORIZATION`)
  are stripped when a redirect crosses origins; kept only for same-origin
  hops and plain http->https upgrades.

### Performance

- Policy/meta caches (`image_meta`, cold-nommap, auto-mmap, hdu-type) are
  validated against the file's stat signature, eliminating stale dispatch
  after in-place rewrites. Measured cost of the validation: ~1.6 us per
  `os.stat` on this host.
- Cached reads now hand out private copies, so callers can mutate results.
  Measured on a 64 MiB float32 image (local NVMe): uncached read 46.5 ms
  (~1.4 GB/s) vs warm cache hit 45.3 ms including the isolation copy — a
  hit still beats the I/O it replaces, and repeated table hits stay
  sub-millisecond. If a cached-hot workload regresses measurably for you,
  `read(..., cache_capacity=0)` restores v1.0 semantics at the cost of
  re-reading.
- Full CPU + CUDA exhaustive benchmark re-runs on Linux CANFAR headless (published
  CSVs `exhaustive_cpu_20260807_013736` / `exhaustive_cuda_20260807_013736`
  under `docs/assets/bench/`; lab profile, mmap on+off matrix, 3057 + 4315
  rows): **100% of significant image comparisons won on both hosts**.
  Exactly one case family remains where a peer leads: narrow-table full
  reads with `mmap=False` trail fitsio by 21-36% on CPU and 8% on CUDA
  (buffered path stages whole rows; single-pass decode lands in 1.2).
  Image HCOMPRESS lags vs fitsio are sub-1.03× noise. A double-buffered
  chunk prefetch now overlaps the buffered path's I/O with decode for
  payloads >= 64 MB (gated from an earlier 4 MB threshold after CANFAR
  A/B showed thread handoff regressing warm-cache 13 MB tables).
  Benchmark harness fairness fixes: device synchronization on GPU timings,
  seeded interleaving order, medians over means, and cache-symmetric peer
  comparisons.
- Multi-HDU writes flush process-global caches once per operation instead
  of twice per HDU.
- BIT (`'X'`) writes now issue one `fits_write_col` call per row; only
  tables containing bit columns pay for the extra calls.

### Added

- Table mutations warn on silent value loss: float payloads into integer
  columns (truncation/non-finite counts), out-of-range integers, non-ASCII
  characters dropped from string columns, and over-width string clipping.

<!-- Auto-maintained one-liners (scripts/update_changelog.py). -->
- io: Native whole-file .bz2 FITS reads on bzip2-capable builds

### Dependencies

- Vendored CFITSIO updated to **4.7.0** for wheel, source, conda and pixi
  builds alike (`extern/VERSIONS.txt`, sha256-pinned): every channel ships
  the PLIO buffer fix and BZIP2_1 support (see [architecture](architecture.md)).

### Docs

- Scalar-column shape contract documented; architecture note reconciled
  with the wheel-vs-conda CFITSIO split.
- Corrected inaccurate benchmark and compatibility claims in the docs and
  toned down unverifiable ones
- changelog: Versionless Unreleased + generator tooling; refresh roadmap
- Changelog entries curated under Unreleased; changelog-check green
- io: Document BZIP2_1 availability, lossiness and interop caveat in write()

## [1.0.0] — 2026-08-09

Version cut on the 2.13 torch ABI lane: buffered table reads through a
thread-local reader cache (process-wide eviction, stat-identity stale guard),
single-open insert/update of table rows, and torch-mask predicate
materialization. Final pre-release checks complete; awaiting collaborator
docs/usability testing before the tag.

### Added

- `torchfits.to_astropy()`: Direct conversion of PyTorch tensor dictionary
  structures to Astropy `Table` instances via zero-copy Arrow intermediate buffers.
- Streaming ML Datasets: `FitsCubeIterableDataset`,
  `FitsSpectrumIterableDataset`, and `FitsStagedCutoutIterableDataset`
  with rank and world size sharding for distributed PyTorch training.
- MegaCam cosmic-ray denoise example (`example_megacam_cr_denoise.py`):
  Noise2Noise on real dark/bias calibration twins (zero-field N2N), with
  self-normalizing pair transforms, held-out CCD evaluation, and honest
  transfer metrics (CR suppression, star fluxes, background, noise-injection test).
  Full rationale and results: [Denoise pipeline](denoise-pipeline.md).
- `scripts/fetch_cfht_calib_frames.sh`: idempotent download of CFHT MegaCam
  darks/biases from the CADC data service.
- `scripts/canfar_denoise_incontainer.sh` + `scripts/launch_canfar_denoise.sh`:
  headless Skaha job running the denoise example on a CUDA GPU (defaults to
  the 4-epoch setting; longer fixed-LR runs diverge — see the pipeline page).
- Denoise example writes a before/after gallery figure
  (`examples/output/megacam_cr_denoise_dark.png`, rendered in the ML guide
  and the pipeline page).
- Exemplary science-pipeline benchmark (`bench_science_pipeline.py`: robust
  sigma-clipped coadd + ML cutout serving, torchfits vs astropy) with
  per-stage code-lines rows (`bench_contract.code_lines`); `bench-denoise`
  pixi task for the MegaCam CR-cleaning benchmark.

### Performance

- Cached table reader: `read_table`/`read_batch` reuse an open CFITSIO handle
  per thread instead of open/read/close per call; benchmark-host side effects
  drop from ~5861 to ~750 minor faults per read after warmup; isolated
  `narrow_1000000` `read_full` window 17.8 ms -> 6.7 ms (lab window,
  `exhaustive_cpu_20260807_082144_reader_cache`).
- `exhaustive_cpu_20260807_082931_reader_cache` run: fitstable
  `read_full` ratio vs astropy 1.365x -> 1.072x; `predicate_filter` on
  `narrow_1000000` 16.60 -> 11.01 ms (1.21x -> 1.64x vs astropy); selective
  10.68 -> 9.33 ms (1.50x -> 1.71x) via torch-gather `where=` (mmap off, lab).
  The `_082144` / `_082931` run CSVs were lost in a local workspace reset
  (noted in `benchmarks.md`); the numbers survive in the benchmarks page's
  generated tables, and the reader-cache direction was spot-verified on
  current HEAD 2026-08-09 (`narrow_1000000` `read_full`: torchfits 7.9 ms vs
  astropy 16.5 ms, mmap on).
- Insert/update rows open the table once per operation (`6d2338c`).

### Fixed

- Read-then-mutate regression: appending rows after a cached read no longer
  hits CFITSIO error 104 (reader cache eviction is now process-wide, covering
  cross-thread writers).
- Stale reads: replaced files (new inode) are re-detected via stat identity;
  cached pread handles are dropped, never serving old data.
- Schema metadata with nanobind >= 2.14 (dropped str->int coercion):
  `tnull`/`bscale`/`bzero`/null values parsed from header strings instead of
  raising `std::bad_cast` on the write path.
- Tile compression: reject unsupported floating-point payloads on PLIO_1 writes with a clean ValueError.
- Table mutation & schema: strict validation for VLA and object dictionary-table columns.
- Stats transforms accept integer dtypes (BZERO-scaled `read_subset` results
  come back as UInt16, which torch cannot reduce): helpers upcast to float32
  (int64 keeps precision as float64), masked fills use dtype-safe sentinels,
  and `SigmaClip` promotes integer inputs instead of raising.

### Dependencies

- Vendored CFITSIO at the 1.0.0 tag: **4.6.4** (`extern/VERSIONS.txt`).
  (An earlier revision of this entry claimed 4.7.0; that bump landed after
  the tag and is recorded under [Unreleased] below.)

### Packaging

- Linux wheels now cover **x86_64 and aarch64** for CPython **3.10–3.14**
  (cibuildwheel 4.1; GHA `ubuntu-24.04-arm` for aarch64). macOS arm64 is
  unchanged; run `bash scripts/cibuildwheel.sh` on a Mac to build locally.
- PyPI no longer receives an sdist — `pip install` cannot fall back to a
  source compile (the rc5 trap on Ubuntu 26.04 / Python 3.14).
- Wheel cmake args no longer point `CUDA_TOOLKIT_ROOT_DIR` at conda.
  CUDA torch at runtime is the same CPU-linked wheel; verify on CANFAR with
  `scripts/verify_wheel_cuda_canfar.sh`.

### Docs

- Benchmark tables refreshed from the 2026-08-07 exhaustive runs (CPU + CUDA);
  `docs/assets/bench/` mirrors the surviving 2026-08-07 CPU/CUDA run CSVs.
- Denoise pipeline page with honest dark-vs-bias results and stated
  limitations; MegaCam CR-cleaning section in the ML guide; examples index
  row.

## [1.0.0rc5] — 2026-08-06

Fifth release candidate on the 2.13 torch ABI lane; adds prerelease-aware release
tooling, a root cache reset entry point, and the macOS compressed-float parity fix.

### Added
- `clear_all_caches()` — root-level clear of in-process *and* disk caches
  (including `cache_root()` downloads/samples); `clear_cache()` stays
  in-process-only by default.
- CI/scripts: `release_lane.py --prerelease rc<N> --apply` renders a lane's
  release version plus a PEP 440 prerelease suffix (e.g. `1.0.0rc5` on the
  2.13 lane) across all five pinned files; `--check` / `check-lane` accept rc
  states as the lane base; unit tests cover suffix render/check/reject paths.
- Opt-in robust float→int16 packing: `write` / `write_tensor(..., quantize=)` and
  `table.write(..., quantize=)` (`"robust"` or `{"lo_q","hi_q","keep_zero"}`).
  Default remains native float (`BITPIX=-32` / float `TFORM`).
- Example: `examples/example_quantize_int16.py`.
- CLI `compress` / `decompress`: multiple inputs via `--out-dir`; `--split
  file|hdu` (one output per file or per image HDU); `-j/--jobs` = PyTorch
  intra-op threads; `-J/--file-jobs` = multi-file thread pool.
- CLI `-J/--file-jobs` on `verify` / `stats` / `arith` (and compress).
- CLI `arith`: image–image operand, multi-HDU stack+ATen, multi-file `--out-dir`.
- CLI Wave 2: batch `copy` / `transform` / `cutout` via `--out-dir` + `-J`;
  `stats` `std`/`median`; `compress --algorithm`; `header -k` wildcards;
  `setkey --delete` / `@list` via CFITSIO `fits_delete_key` (keeps compression).
- Docs: CPU-only (no CUDA libs) install recipe; “not only for ML” blurb;
  roadmap **2.0** native engine / GPU-direct (drop CFITSIO).
- Packaging: `torchfits[cpu]` / `torchfits[cuda]` extras (both **Linux-only**
  — macOS no-ops, MPS ships in the default wheel) plus one-line CUDA/CPU
  install recipes (PyPI's default torch already bundles CUDA on Linux
  x86_64; CUDA builds also run on GPU-less machines via CPU fallback).
- Docs: full docs↔code sync review — one-line pinned installs in quickstart /
  CLI docs, `write()` payload types corrected (no top-level ndarray),
  CLI-recipe transform kwargs documented, architecture freshness rc5.
- CI/scripts: `check-torch-pins` resolves the `[cpu]` / `[cuda]` extra pins
  against the PyTorch indexes on the wheel ABI lane, run as the first step of
  both CI jobs and the wheel-build workflow so lane drift fails fast (CI lint
  job, build_wheels tests + wheel jobs, `ci-local`). macOS passes vacuously
  (both flavor pins are Linux-only); the doc-drift guard now also requires
  every extra's exact pin string (e.g. `torch==2.10.0+cpu`) to appear in
  install.md / README; unit tests cover the lane guard, the marker-skip
  path, the missing-extras failure, and the exact-pin doc-drift check.
- Lossless compressed float writes: GZIP_1 and integer RICE_1 no longer
  silently quantize (`fits_set_quantize_level(0)`); float RICE_1 /
  HCOMPRESS_1 keep CFITSIO default quantization (lossless unsupported),
  matching astropy/fitsio defaults. Documented in `io.write()`.
- Compression matrix suite (48 tests): all algorithms × int dtypes with
  astropy oracles, PLIO range rejection, float quantization bound,
  per-algorithm cutouts, fpack byte-identity.
- Output-parity suite (`tests/test_output_parity.py`, 69 tests): bitwise
  cross-library read parity (torchfits == fitsio == astropy), write
  round-trips through fitsio for every compression type + quantize +
  LONGSTRN + uint64 rejection, seeded fuzz-lite sweep.
- Bit-faithful write/read fidelity suite (55 tests) with astropy as an
  independent oracle.
- `BZIP2_1` image codec (vendored CFITSIO patch, opt-in via
  `TORCHFITS_USE_BZIP2`, default ON when libbz2 is available; not part of
  the FITS standard — astropy refuses it).
- CANFAR matrix bench mode: any python × torch lane × device grid from a VOS
  wheel bundle (`scripts/launch_canfar_matrix_grid.sh`), 41-leg grid run.

### Changed
- `open_subset_reader` mmap path covers unsigned FITS conventions (BZERO/BSCALE).
- Warm `read_shape` hits shared image-info cache; `read_header` caches cards LRU.
- Landing one-liner + transparent nav/favicon logos; contributing / release
  checklists aligned with verify tiers (`preflight-push` / `ci-local` /
  `release-gate`).
- `torchfits header` text mode dumps **all HDUs** in fitsheader-style blocks.
- CLI parallelism docs: `-j` (torch) vs `-J` (file workers).
- `setkey --rename` / `--delete` remove keywords via CFITSIO delete (no
  decompressing rewrite); `--split hdu` rejects colliding stems.
- `table.read_torch(..., where=)` applies a torch mask after reading projected
  columns; dialect is simple compare / `BETWEEN` / `AND` only (full dialect on
  `table.read`).
- `write()` no longer rejects numpy arrays: torchfits.write(numpy_array)
  writes image HDUs (plain, quantized, compressed) instead of raising
  TypeError. Fixed the public-API bug where docs documented broken behavior.
- LONGSTRN/CONTINUE read+write: header values > 68 chars assemble via
  CONTINUE chains (`&` + bare CONTINUE) on read and
  `fits_update_key_longstr` on write.
- uint64 image/table writes raise `ValueError` with guidance (was an
  unsupported-column error); the rejection covers numpy table columns too.
- TSCAL/TZERO scaling applied to FLOAT/DOUBLE table columns; scaled tables
  fall back to buffered (non-mmap) reads with physical values.
- int8 images use the BZERO=-128 signed-byte convention instead of raw bytes
  without BZERO (values ≥ 128 corrupted on read); unsigned table prep
  registers untouched columns in the synthesized schema.
- ASCII string columns use code-first `Aw` tforms; `fits_schema.parse_tform`
  understands the ASCII `Aw` form so `update_rows` stops truncating ASCII
  strings.
- LOGICAL decode accepts `'T'` / `'1'` / `1` (CFITSIO returns converted 1/0
  on `fits_read_col(TBYTE)`); uint64 images (BZERO=2^63) detected as scaled
  instead of read raw.
- `Header.remove` fast path for huge HISTORY lists; 20k-delete regression
  smoke.
- TableHDU caches version-gated on the header (were stale after TTYPE/TFORM
  mutation).
- HCOMPRESS uses 2D 16-row tiles like fpack's default (1D tiles rejected by
  CFITSIO with status 413).
- Concurrency: Python FITS-cache LRUs and the thread-local metadata cache are
  lock-protected / size-bounded for concurrent reads; uint16 BZERO offset is
  fused into the SIMD bswap mmap path.
- Bench docs: multi-host GPU/CPU results from the CANFAR matrix grid.
- Bench docs: rc5 re-run snapshot — CANFAR CPU
  `exhaustive_cpu_20260806_012620`, CUDA `exhaustive_cuda_20260806_012651`,
  local CPU `exhaustive_cpu_20260806_022603`. CUDA 100% fits win rate
  (smart/specialized), fitstable ≥98.9%; only residual lags are
  table `read_full` / predicate rows (≤1.15×, fitsio/astropy) and
  HCOMPRESS_1 (≤1.03×).
- Bench labeling: the per-platform results table derives the platform from the benchmark
  data (`metadata` device field / `host` column token), not the run-id tag —
  the local bench script names every run `exhaustive_mps_*` regardless of
  platform, so a CPU run on a Linux box used to be mislabeled "macOS arm64 /
  MPS". The script now tags runs `exhaustive_cpu_*` on non-Darwin hosts.
- SSRF hardening waves: private/loopback/link-local/reserved-address guards
  on read_header, read_batch, HDU write paths, and public cpp; `scan_polars`
  guards before importing optional polars.

### Fixed
- macOS compressed-float parity: the vendored CFITSIO now builds with
  `-ffp-contract=off` (clang/aarch64 FMA contraction shifted low-ULP bits of
  decompressed float tiles, e.g. exact `0.0` read back as ~1.9e-16); the
  compressed-image parity suite additionally allows ≤1 dtype eps vs
  fitsio/astropy on macOS, staying bitwise-exact everywhere else.
- Table int16 columns with `TSCAL`/`TZERO`: disable CFITSIO auto-scale on read
  before casting, then apply scale in memory (avoids int16 overflow).
- Silent data loss / corruption fixes: compressed float writes silently
  quantized by CFITSIO defaults (documented behavior change above); int8
  images without BZERO corrupted values ≥ 128; table column ordering scrambled
  on rewrite (unordered_map → ordered vectors); ASCII string columns truncated
  to one character on `update_rows`.
- PLIO heap overflow in vendored CFITSIO (`imcomp_calc_max_elem` sizing, ASAN-
  confirmed 16-byte overwrite on incompressible data), fixed by auto-applied
  patch; bzip2 image codec re-enabled upstream.
- LOGICAL (T/F) decode accepts all of `'T'`/`'1'`/`1`.
- `scan_polars` guarded before importing optional polars.
- CI lint packaging dep fix; astropy < 6.0 uint32 tile-compression test
  failures fixed; py3.10 uint32 astropy oracle skipped below 7.0.
- `check-torch-pins` misleading pass on rc states: `main()` re-initialized the
  `failed` flag after the lane-consistency loop, so a genuine `[FAIL]` line
  never gated CI (exit 0), and `lane_for_version` rejected the `rc<N>`
  prerelease suffix — the gate re-fired a spurious FAIL on every rc cut.
  Suffix is now accepted as the lane base and lane-consistency failures
  propagate to the exit code (regression tests added).

## [1.0.0rc4] — 2026-07-20

Fourth release candidate for collaborator testing after prep / deep-review cleanup.

### Removed
- Root aliases `read_table`, `stream_table`, `read_table_rows`, `get_header`,
  `get_batch_info` — use `table.read_torch` / `table.scan_torch` / `read_header` /
  `read_batch_info`.
- Spectral and continuum transforms (`spectral.py`, `continuum.py`) — torchfits
  keeps FITS I/O–adjacent viz/ML preprocess only; spectroscopy analysis moves
  out of this package.
- Dead `core.py` / `ChecksumVerifier` — checksums go through `_C` via
  `checksum_api`.
- CLI deprecated aliases `--fitsort`, `--bytes`, `--preview` — use
  `--keyword-table`, `--header-bytes`, `-n`/`--rows`.
- Deprecated `table_module=` dual-path on cache invalidate/clear.
- `table.to_polars_lazy` — use `scan_polars` or `to_polars(...).lazy()`.
- `torchfits.cli.rgb` shim — import `lupton_rgb` / `write_rgb_image` from
  `torchfits.transforms`.
- No-op `handle_cache=` on `read_tensor` and `handle_cache_capacity=` on
  `read_subset` (persistent reuse stays on `open_subset_reader`).

### Added
- Skinny metadata: `read_nrows`, `read_keys`, `read_shape`, `read_hdu_type`,
  `read_num_hdus`, `read_colnames`, `read_extname`, `read_table_info` —
  CFITSIO structural/key queries without a full header dump.
- `open_table_reader(path, hdu=1)` — reusable table handle (mirror of
  `open_subset_reader`).
- `table.read_torch(..., where=)` — fused C++ project+predicate path.
- `FITSHeaderScale.from_path` / `FITSHeaderNormalize.from_path` via skinny keys.
- `transforms.as_module` / `AsModule` — thin `nn.Module` adapter for
  `nn.Sequential`.
- CLI `transform --name Class:key=val,...` constructor kwargs.
- HTTP Range cutouts + vos/vault remote fetch (prior unreleased work).
- Public `TensorHDU.shape_str` / `dtype_str`; optional `FitsTableDataset(labels=)`.

### Changed
- `read()` rejects unknown kwargs with `TypeError` (no silent swallow of
  leftovers like `policy=`).
- Table `read_torch` uses a thin C++ path (skips `read_unified` image probes).
- Datasets `label_key`, `get_image_meta`, benches/examples lean on skinny meta.
- Lazy root `__getattr__` uses a lock-backed attribute cache (no `globals()`
  mutation).
- Library logger uses `NullHandler` (no import-time StreamHandler).
- Bench deficit CSV always lists raw lags; `significance` is `noise` or
  `significant` (floors label only).
- Removed disconnected `benchmarks/bench_fast.py` and pixi aliases
  `bench-fast` / `bench-fast-stable` / `bench-core` (use `bench-fits`).
- Dead private `read_large_table` leftover and unused `_unsigned.py`
  (unsigned paths live in `_read_pipeline` / `write_api` / `fits_schema`).
- Table mutation: single `_mutation_cache_barrier` pre/post; dtype maps via
  `_ensure_dtype_maps()`.
- `FitsTableDataset.__getitem__` returns `(row_dict, label)` for
  `make_loader` / `fits_collate_fn` parity with image datasets.
- Lupton examples/docs use `lupton_rgb(r=..., g=..., b=...)` (reddest → R).
- Example smoke runner auto-discovers `examples/*.py` (skips `_*.py` helpers).
- DataView BITPIX 64 → `torch.int64`; C++ `write_image` supports int8/int64.

### Fixed
- HTTP Range cutouts: NumPy view `byteswap(True)` on frombuffer tensor (this
  torch build has no `Tensor.byteswap`); drop redundant cutout `.clone()`.
- SigmaClip: 0-d `new_zeros(())` fill for `torch.where(..., out=)` (no
  `zeros_like` buffer).
- Filtered table zero-match `where=`: keyed empty tensors (not `{}`).
- **`lupton_rgb`:** Astropy-parity Lupton asinh mapping (per-pixel peak clip).
  Gallery SDSS / MegaPipe figures regenerated with readable stretch.
- **`SubsetReader`:** uncompressed 2D images mmap the data segment once and
  slice+bswap into torch (MegaPipe-class mosaics); CFITSIO `fits_read_subset`
  remains the fallback for compressed / scaled / non-2D.
- Clearer `TypeError` when inferring FITS TFORM from uint16/uint32/uint64.
- `LogStretch.inverse` clamps exponents to avoid float overflow.
- Remote prefetch bookkeeping cleaned after completed downloads (locks retained).
- WHERE `BETWEEN` boundaries no longer use bare `\S+` (operators/parens).
- `fast_parse_header_cards` / `Header` keep empty comments as `""` (not `"None"`).
- Wheel builds pin torch 2.10 ABI (`--no-build-isolation` + before-build install)
  so release smoke no longer fails against a 2.13-built extension.
- Deep-review P0–P4 harden (WHERE OOM gate, batch exception narrowing, HDU close
  race, prefetch errors, mutation cache barrier, NAXIS overflow guard).

### Docs
- Removed-names table lists root `read_table` / `stream_table` /
  `read_table_rows` / `get_header` / `get_batch_info`.
- Core I/O cache section documents root vs `torchfits.cache` layers.
- Examples: `open_table_reader` + EXTNAME `table.read_torch`.
- July 2026 CANFAR/local benchmark refresh: MPS `exhaustive_mps_20260719_143706`,
  CANFAR CPU `exhaustive_cpu_20260719_144337`, CUDA
  `exhaustive_cuda_20260719_144457`; MegaCam `20260719_075555`; ML
  `ml_20260719_145743`.
- Slim transform gallery; real Lupton RGB figure; removed spectral/continuum docs.
- Core I/O docs point at `table.read_torch` / `table.scan_torch` (root aliases gone).
- User Guide [ML with FITS](examples-ml.md): Galaxy Zoo 1 + Legacy Survey one-epoch
  CNN train; MegaPipe mosaic collage + cutout timing.
- Canonical `TORCHFITS_*` env tables in [architecture](architecture.md); slimmed
  duplicates elsewhere.
- `release-gate` runs `docs-contract` (example sync + zensical build) and
  `docs-links` (internal hyperlink crawl of `site/`).

### Examples
- `example_ml_galaxyzoo_legacy.py`, `example_megapipe_cutout_collage.py`,
  `scripts/fetch_cfht_megapipe_sample.sh`.

## [1.0.0rc3] — 2026-07-18

Third release candidate for collaborator testing.

### Docs
- Readability pass on user-facing pages: rc honesty, corrected migration threading
  (private CFITSIO handles since rc2), API notes for EXTNAME / 3D `read_subset`,
  cache vs disk-cache / `make_loader` layering.
- Examples gallery: MaNGA LOGCUBE (`example_manga_logcube.py`), Lupton RGB from
  real SDSS g/r/i (`example_lupton_rgb_sdss.py`, stdlib `bz2` inflate before
  read), CFHT MegaCam MEF cutouts (`example_megacam_mef_cutouts.py`).
- Fill API / cache / loader doc gaps: `TORCHFITS_CACHE_DIR` vs in-process handle
  cache, when `optimize_cache` no-ops on table datasets, `make_loader` vs plain
  `DataLoader`.

### Developer workflow
- Added `AGENTS.md` + `JULES.md` agent configuration: weekly automation
  retargets to bug/perf-only passes; ledger in `.cursor/jules-ledger.md`;
  out-of-scope cosmetic PRs are out of scope.

### Fixed
- **String HDU / EXTNAME:** `read_tensor` and `read_subset` accept `hdu="EXTNAME"`
  (e.g. `hdu="MYDATA"`). `hdu="auto"` still raises a clear `ValueError`.
- **3D subset:** `read_subset` / `open_subset_reader` preserve the leading cube
  axis; window applies to trailing `(y, x)` only.
- **Zero-size cutout box:** a degenerate width or height keeps the other axis
  length (no longer collapses both dims to 0).
- **Table `where=` + TNULL:** filtered reads honor `apply_fits_nulls=True` so
  sentinel nulls do not leak as real values.
- **Remote prefetch race:** `resolve_local_path` waits on an in-flight prefetch
  for the same URL instead of racing a second download onto the same `.partial`.
- **Lupton RGB:** zero-size bands raise a clear error instead of a cryptic
  `RuntimeError`.
- **`.fits.bz2`:** clear `ValueError` when CFITSIO cannot read bzip2-compressed
  paths (decompress first — see Lupton example).

### Docs site
- GitHub Pages deploys **stable** (`/`, latest `v*` tag) and **edge**
  (`/edge/`, tip of `main`) from `docs.yml` — use edge to debug docs without a
  SemVer release. Docs “stable” may be an rc tag; PyPI non-prerelease can lag.

## [1.0.0rc2] — 2026-07-18

Second release candidate on the 1.0 line. CFITSIO concurrent-read correctness,
leftover API/docs/CLI, and cleanup. SemVer `1.0.0` still waits for extended testing.

### Install / compatibility
- Runtime / build metadata: `torch>=2.10` (wheels and pixi stay on the 2.10 ABI
  lane). Source builds embed the detected torch major.minor as the ABI tag.
- Docs: wheels vs source, unified GPU/accelerator install, `configure_for_environment`
  called once at import. Dropped `ipykernel` from `[dev]`.
- Disk cache root: `TORCHFITS_CACHE_DIR` (default XDG / `~/.cache/torchfits`);
  remotes and samples as subdirs; Dataset / `make_loader` honor `cache_dir=`.

### CLI
- Short options: `-e`/`--hdu`, `-f`/`--format`, `-o`/`--out`, `-w`/`--where`,
  `-c`/`--columns`, `-n`/`--rows`, `-k`/`--keyword` (and setkey `-k`/`--key`).
- `header --keyword-table` (deprecated alias `--fitsort`).
- `convert --where` / `--columns` filter+export; optional FITS table out.
- `probe --header-bytes` (alias `--bytes`) / `--timeout`.
- `probe` SSRF guard: blocks private/loopback/link-local/reserved addresses via
  `getaddrinfo` (all records) and re-validates every HTTP redirect hop.

### API / ML
- `read` / `read_header` default `hdu=0` (`hdu=None` still autodetection).
- Dataset peers: `FitsTensorDataset` (general N-D), `FitsImageDataset`,
  `FitsCubeDataset`, `FitsSpectrumDataset` (multi-arm `layout=`, IVAR companions).
- HTTP(S) remote prefetch under the configurable cache root.
- mmap guidance for DataLoader / network FS.
- Lift `_HDUInfo` / `_TableWriteProxy` to module scope with `__slots__`.
- HDU `_repr_html_` uses `scope=col` / `scope=row` for accessibility.
- Individual HDU HTML reprs: keyboard-focusable container + theme-aware borders
  (aligned with HDUList/Header).

### Correctness / bindings
- Concurrent reads open a **private** `fitsfile*` per call (CFITSIO R2); no
  shared-handle LRU across threads. SharedReadMeta + shared raw `fd` remain.
- Python table/subset paths no longer share one cpp handle across threads.
- Table writes ensure C-contiguous buffers (signed-stride safe) before
  `fits_write_col`; image writes force contiguous host tensors before
  `fits_write_img`.
- `write_table_hdu` uses RAII `vector<string>` for `fits_create_tbl` name/ttype
  pointers (no mid-throw `char**` leak).
- `evaluate_where` rejects `== NULL` / `!= NULL` on numeric arrays; prefer
  `isnull` / `notnull` or `table.read(..., where=)`.
- Remove duplicate `num_rows` binding; clean dead `analyze_table` comments.
- `append_rows` / `insert_rows` best-effort rollback via `fits_delete_rows` after
  a failed post-insert write.
- FITS header integer keys use `PyLong_Check` + overflow-checked `TLONGLONG`.
- Empty-primary MEF compressed write HDU indexing fixed.
- Automation integrations: probe SSRF (#216), hoist inner classes (#214), HDU HTML a11y
  (#213/#219).

### Benchmarks / tests
- ML loader: on-disk `size_mb` for compressed cases; pin compressed torchfits to
  `hdu=1` (matches fitsio `ext=1`); missing numeric CSV fields use `None`.
- GPU transports: pass `quick=` into table `_build_cases`.
- Table filter tests assert exact fixture row counts.
- Concurrent same-file image/table read smoke tests.
- Benchmarks: new local MPS run `exhaustive_mps_20260718_180230`; Linux CPU/CUDA
  hosts remain the rc1 benchmark runs until CANFAR is re-driven against this tag.

### Docs / transforms
- Mermaid diagrams in architecture (zensical superfences).
- Architecture: per-read handles, deliberate skip of CFITSIO iterator/`where`.
- Roadmap: CFITSIO 1.1 leftovers + permanent design choices from the design review.
- Advanced transforms frozen for 1.0; Lupton RGB wrapper in `transforms.lupton_rgb`;
  richer multi-band RGB deferred to 1.1.
- MegaCam cutout bench: ZNAXIS-aware HDU discovery; peer fitsio ranking;
  materialize-once baseline; payload-based throughput (not whole-file MB/s).
- Docs landing: lean browse grid; nav uses mark-only logo (`torchfits-logo-mark.png`).
- Vendored CFITSIO docs pin **4.6.4**; note `fits_iterate_data` intentionally unused.
- cfitsio-direct: Rice + optional MegaCam `cutout_rep` jobs.

## [1.0.0rc1] — 2026-07-17

Release candidate for the 1.0 API. SemVer `1.0.0` waits for post-rc extended testing; do
not treat this tag as the final 1.0.0 freeze.

### Changed

- **`verify` / `verify_checksums`: missing checksum keywords are success.**
  Files without `DATASUM`/`CHECKSUM` now return `ok=True`,
  `status="no_checksums"`, CLI text `OK (no checksum keywords)`, **exit 0**.
  Previously CLI exited **4** (FAIL). Aligns with `fitsverify` (missing
  keywords are not corruption). Scripts that treated any nonzero verify exit
  as “bad file” must key off `status == "fail"` / exit 4 instead.

- **Root table helpers deprecated.** `read_table`, `stream_table`, and
  `read_table_rows` emit `DeprecationWarning`. Prefer `torchfits.table.read`
  / `read_torch` / `scan_torch`.

### Fixed

- **`ArcsinhStretch` / `LogStretch`: validate `a > 0` in `__init__`.**
  Previously `a=0` silently produced `NaN` (div-by-zero in `inverse` /
  `forward`). Now raises `ValueError` with a clear message. (`transforms/stretch.py`)

- **`_normalize_row_slice`: reject negative `stop` with `ValueError`.**
  Previously `slice(0, -1)` silently returned 0 rows — the function cannot
  resolve negative indices without knowing the total row count. Now raises
  `ValueError` with an actionable message. (`_table/utils.py`)

- **Empty `WHERE` / `row_slice` / `rows` results: preserve column schema.**
  Previously all empty-result paths returned `pa.table({})`, losing all column
  names/types and causing `KeyError` on valid queries (e.g. `where="ID > 9999"`
  on a table with no matches). New `_empty_table_with_schema()` helper builds
  typed empty tables from FITS header cards, preserving requested column
  ordering. When header schema is unavailable but columns were requested,
  returns null-typed empty columns instead of `{}`. (`_table/read.py`)

- **`io.write()` header type: widen to `Header | dict[str, Any] | None`.**
  Removed `TODO(1.0)` and `type:ignore[arg-type]` in `_table/write.py`. The
  runtime already accepted dicts; only the type annotation was narrow.
  (`io.py`, `_io_engine/write_api.py`, `_table/write.py`)

- **Example runner: `REQUIRED` examples can no longer silently skip.**
  Only `OPTIONAL` examples (e.g. `example_polars.py`) may skip on missing deps.
  `REQUIRED` examples always surface failures. (`examples/test_examples.py`)

### Added

- `docs/cli.md`: `### verify` section (three labels, exit codes, fitsverify note);
  CLI cold-start / process-tax note.
- `docs/compatibility.md`: Python / PyTorch / Arrow / platform matrix.
- `scripts/clean_install_smoke.sh`: local wheel → fresh venv install smoke.
- `tests/test_http_probe_fixture.py`: Range HTTP replay for `probe`.
- HTTP probe JSON records include `"source": "http"` (matches `vos` probe).
- Tests: stretch `a<=0`, empty schema preservation, verify messaging contract,
  deprecation warnings, HTTP probe fixture.

### Benchmark evidence

- Multi-host benchmark results (from b1 same-day refresh, still current for rc1):
  `exhaustive_mps_20260717_040150`, `exhaustive_cpu_20260717_040146`,
  `exhaustive_cuda_20260717_042840`.
- Local release-suite (`20260717_212321`, Mac MPS, mmap matrix, `--no-gpu`):
  2,825 rows, 3 deficit rows, exit 0. No domain failures.

### Validation

848+ tests; mypy / ruff clean; docs integrity; examples runner REQUIRED green;
`bash scripts/clean_install_smoke.sh`; HTTP probe fixture.

## [1.0b1] — 2026-07-17

Beta freeze of the public FITS → tensor / dataframe story. Not a SemVer 1.0.0
API freeze (rc line followed for extended testing + blockers).

### Added

- `torchfits.table.read_torch` (tensor-column dataframe path) and
  `table.read_arrow` (synonym of `table.read`).
- Docs gallery: KaTeX math, transform before/after figures, CLI recipes,
  real-sample cache helpers (merged via docs gallery work).
- Release reviews: rendered docs, API adoption, deep code, real-data CLI vs
  astropy/fitsio/gnuastro/CFITSIO (FITSH skipped).

### Changed

- Docs teach FITS tables as dataframes while keeping the `torchfits.table`
  namespace; which-reader box demotes compatibility aliases.
- Landing / site_description: tensors and dataframes (columnar catalogs).

### Fixed

- `torchfits transform` on integer HDUs: promote to float before transform and
  write float outputs without reusing integer BITPIX headers.

## [0.9.3] — 2026-07-17

### Added

- `torchfits header --fitsort --keyword …` multi-file keyword table (same idea
  as qfits `dfits | fitsort`).
- Optional `vos:` / `vos://` probe when the `vos` package is installed.
- Invalid `--hdu` values exit with usage code 2 instead of a traceback.
- Lean `_repr_html_` on `TensorHDU`, `TableHDU`, and `TableHDURef` for notebooks.
- `torchfits convert --to png` Lupton RGB preview via stdlib PNG (no Pillow /
  NumPy). PPM removed.
- Table convert formats: **parquet**, **csv**, **tsv**, and **arrow** (Arrow
  IPC / Feather V2). Streaming writers for large catalogs (CSV/TSV: flat
  columns only).

### Changed

- `torchfits.transforms` is a package split by domain (`stretch`, `normalize`,
  `fits_meta`, `spectral`, `continuum`, `clip`) with the same public `__all__`.
- Transforms docs: not `nn.Module`; instance-local inverse state; Advanced notes
  for `BandMath`, `PhaseFold`, `AsymmetricLeastSquares`, `AlphaShapeContinuum`;
  invertibility + helpers tables.
- Parquet convert uses streaming `write_parquet(..., stream=True)` (out-of-core).
- Multi-host benchmark refresh (`exhaustive_mps_20260717_040150`,
  `exhaustive_cpu_20260717_040146`, `exhaustive_cuda_20260717_042840`): CUDA **0**
  deficits, CPU **1**, MPS **16**.
- `scripts/gpu-bootstrap.sh` pins `torch>=2.10,<2.11` so CANFAR cu128 installs
  do not pull PyTorch 2.11 and fail the ABI gate.

### Fixed

- Block CFITSIO `sh://` filenames (command injection via `/bin/sh`), extending
  the existing `|` checks.

## [0.9.2] — 2026-07-16

### Added

- **`torchfits` CLI** — MEF-aware shell tools: `info`, `header`, `verify`,
  `diff`, `stats`, `table`, `convert`, `copy`, `arith`, `cutout`, `compress`,
  `decompress`, `transform`, `probe`, `setkey`. JSON/JSONL output and stable
  exit codes. Guide: [`docs/cli.md`](cli.md).

### Changed

- **Public imports** — root is I/O + HDU only. Import transforms from
  `torchfits.transforms`. `torchfits.hdu` is a documented namespace.
- **Removed** `read_fast` and `read_image` (use `read` / `read_tensor`).
  Deleted the unused `_fastio` module.
- Table policy helpers (`can_use_*`, …) are no longer listed in `table.__all__`.

### Fixed

- Signed-byte (`BZERO=-128`) and unsigned smart device reads convert on the
  host then copy once to CUDA/MPS.
- `read_subset` / `SubsetReader` keep signed-byte and unsigned integer
  conventions as narrow dtypes (int8/uint16/uint32) instead of float-promoting
  every cutout.
- Automatic table `where=` with `mmap=True` uses native mmap-scan pushdown when
  safe; `mmap=False` reads then filters in Arrow/tensor space.
- CFITSIO `MINDIRECT` reset to 8640 so ~13 KB HCOMPRESS tiles use direct tile
  I/O.
- Multi-byte mmap image reads use NEON/SSSE3 endian convert for all sizes.
- Uncompressed BYTE_IMG reads use direct `pread` for mmap on and off.
- One-shot image reads use thin `cpp.read_full` instead of handle-cache
  scaffolding on the cold path.
- Repeated cutout benches use the persistent subset reader (open once).
- Deficit table: images any lag above ε; Arrow tables allow ≤1.05×; fitsio
  excluded from mmap-on peers. Linux CPU/CUDA strict-gate **0** deficits; Mac
  MPS **4** on `exhaustive_mps_20260717_000853`.

### Docs

- Site logo/favicon: `torchfits-logo.png`.
- README / benchmark run IDs aligned with [`docs/benchmarks.md`](evaluation.md).

## [0.9.1] - 2026-07-14

### Fixed

- Native wheel metadata now constrains PyTorch to the 2.10 ABI used to build
  the extension. Torchfits 0.9.0 incorrectly allowed newer incompatible
  libtorch releases, which could segfault during image or table conversion.
- Native builds and imports now reject mismatched PyTorch ABIs, and every CI
  build path installs the same PyTorch minor used by the release wheels.

## [0.9.0] - 2026-07-14

### Fixed

- Writing one FITS file no longer invalidates borrowed native handles for
  unrelated files. Native cache clearing now defers closing in-use handles,
  preventing a subsequent read from dereferencing a closed CFITSIO handle.
- Atomic table-column rewrites now close every managed `HDUList` borrower for
  the target path, so nested open contexts cannot retain an old inode and erase
  an earlier mutation.
- `write()` normalizes `os.PathLike` targets before native cache invalidation.
- Wheels no longer include the C++ build-source directory.
- Numeric tensor-to-Arrow conversion now shares the tensor's NumPy buffer
  instead of iterating through PyTorch storage one byte at a time.
- Automatic table predicates use the fast native full-read path followed by
  Arrow filtering; native row-wise pushdown remains available through the
  explicit `backend="cpp"` policy.

### Added

- **`read_polars()`** — one-call FITS-to-Polars convenience function. Calls `read()`
  with `include_fits_metadata=True`, converts via `pl.from_arrow(rechunk=False)`,
  and returns a `FITSPolarsFrame` wrapper that preserves FITS column metadata
  (TFORM, TUNIT, TDIM, TNULL, TSCAL, TZERO) alongside the `pl.DataFrame`.
  Delegates `__getattr__`, `__getitem__`, `__len__` to the wrapped DataFrame.
- **`scan_polars()`** — genuine streaming Polars path. Yields `pl.DataFrame` batches
  via `pl.from_arrow(batch, rechunk=False)` over `scan()`, without materializing
  the entire Arrow table. Unlike `to_polars_lazy()`, no full table is built.
- **`FITSPolarsFrame`** — lightweight dataclass wrapper around `pl.DataFrame` with
  `field_meta` and `table_meta` dicts for FITS metadata preservation.
- Transform masks now thread through FITS-aware normalization and clipping;
  spectral resampling uses torch-native interpolation with parity references for
  vectorized continuum, phase-folding, wavelet, and sigma-clipping paths.
- **CANFAR CUDA exhaustive (`exhaustive_cuda_0.9.0_20260714_065950`)** — 3,648
  normalized rows across the mmap on/off and CUDA matrix; 7 deficits, all at or
  below 1.439×, with no large-N deficit.

### Changed

- Removed the never-implemented `TensorHDU.stats()` and its empty native result
  from the supported `torchfits.cpp` inventory instead of inventing statistics
  semantics during the 0.8 API freeze.
- `ci-local` now runs its pre-build package-isolation checks against `src/`, so
  a clean Linux clone no longer depends on a pre-existing editable install.
- Native cache environment limits are validated before loading Torch or the
  extension module, preserving useful configuration errors in clean installs.
- Scoped extension-only visibility and semantic-interposition optimizations to
  `_C`; applying them directory-wide also changed vendored CFITSIO's C ABI and
  aborted Linux ASCII-table writes.
- Raw, unmapped image reads now support FITS `BITPIX=64` images as
  `torch.int64`, matching the mapped and scaled readers.
- GitHub workflows use the Node 24-based `actions/checkout@v5` and
  `actions/setup-python@v6`, and pin Apple Silicon testing to `macos-15`
  instead of following the rolling `macos-latest` migration.
- Removed the environment-dependent optional `torch_frame` inheritance from
  `TableHDU` and the `torchfits.hdu.TensorFrame` alias. FITS table columns stay
  as tensor/list mappings, Arrow is the interchange boundary, and Polars is the
  dataframe surface. Any legacy dataframe bridge remains outside torchfits.

- **`rechunk=False` default** on `to_polars()`, `to_polars_lazy()`, `scan_polars()`,
  `read_polars()`, and top-level `to_polars()`. Avoids Polars' unnecessary chunk
  concatenation when Arrow data is already single-chunk (the common case from
  `read()`). Pass `rechunk=True` explicitly to restore the old behavior.
- **`to_polars_lazy()` docstring** — clarified that it materializes the entire Arrow
  table eagerly before wrapping as `LazyFrame`. Users seeking true streaming should
  use `scan_polars()` instead.

### Removed

- **`"cpp_numpy"` table backend alias** — the deprecation alias introduced in
  0.7.0 is removed. Pass `backend="cpp"` instead of `"cpp_numpy"`. The
  `DeprecationWarning` is now a hard `ValueError`.
- **`should_skip_cpp_numpy_for_where`** — internal alias removed from
  `torchfits._table_engine`. Use `should_skip_cpp_for_where`.

## [0.7.0] - 2026-07-11

### Added

- **`FitsTableIterableDataset`** — constant-memory table streaming via `table.scan`
  with worker sharding by scan batch index.
- **`FitsCutoutDataset`** — map-style patch training from `(path, hdu, x, y, …)`
  cutout specs.
- **Zensical documentation site** — `zensical.toml`, `docs/index.md`, GitHub Pages
  workflow, and `pixi run docs-build` / `docs-serve`.
- **`migration_datasets.md`** — breaking-change guide for removed legacy datasets.
- **`transforms.__all__`** — explicit public transform catalog.
- **CI `release-gate` job** — upstream parity, docs contract, data, transforms,
  and security smokes on Python 3.13.
- **Lab benchmark refresh (`exhaustive_0.7.0_20260711_022156`)** — full exhaustive
  lab run (3516 rows, mmap matrix + MPS); CPU performance floor unchanged (core
  deficits ≤1.33×).
- **CANFAR CUDA exhaustive (`exhaustive_cuda_0.7.0_20260711_055635`)** — 3626 rows,
  11 deficits on staging GPU; artifacts archived to `vos:sfabbro/torchfits-gpu-bench/`.
- **CANFAR bench launcher** — headless GPU sessions on staging with VOS persistence
  via `vcp` (`scripts/launch_canfar_gpu_bench.sh`, `scripts/fetch_canfar_bench_vos.sh`).

### Changed

- **Torch-first `table.read` C++ path** — `backend="cpp"` reads via `read_fits_table_rows`
  / `TableReader.read_rows` (torch tensors) instead of the numpy hop; Arrow conversion
  stays at the PyArrow boundary only.
- **Table backend rename** — public backend `"cpp_numpy"` renamed to `"cpp"`; the old
  name still accepted with `DeprecationWarning`.
- **Legacy datasets removed** — `torchfits.FITSDataset` and
  `torchfits.IterableFITSDataset` deleted; use `torchfits.data` typed datasets.
- **`table.py` trim** — re-exports public API only (private `_` helpers no longer
  re-exported from `torchfits.table`).
- **Package description** — PyPI/README positioning for ML datasets + transforms.

### Removed

- **`src/torchfits/datasets.py`** — superseded by `torchfits.data`.

## [0.6.0] - 2026-07-09

### Changed

- **Unified C++ table chunk reads:** Refactored `_read_cpp_numpy_table` to clean up the 7-deep C++ dispatch fallback chain and `hasattr` checks, delegating directly to the modern C++ `TableReader` and `read_fits_table_rows_numpy` APIs. This successfully resolves Roadmap Track B1.
- **Version synchronization:** Unified package version triplet to `0.6.0` across `pyproject.toml`, `pixi.toml`, and package source.
- **Blocking mypy in CI** — the `mypy src/` step in GitHub Actions is now a hard gate (previously non-blocking via `|| echo`). All 103 type errors have been resolved across 18+ source files. Added `[[tool.mypy.overrides]]` in `pyproject.toml` for `pyarrow.compute` (`attr-defined`) and `pyarrow.*` (`ignore_missing_imports`).

## [0.6.0b2] - 2026-07-09

### Added

- **Predicate filter improvements (all sizes now use C++ pushdown):** The
  `predicate_filter` path delegates to C++ for all table sizes, eliminating the
  Python fallback for narrow tables.  The `read_policy.py` size threshold is
  removed — safe non-VLA tables always use C++ pushdown.  Narrow-table
  predicate_filter lag vs fitsio reduced from ~2.86× (smallest) to ≤1.07×.
- **Lightweight is_compressed check:** Compressed images use a fast O(1) header
  probe instead of opening and parsing the full HDU, reducing overhead on
  batched compressed-image reads.
- **Thread-safe caches:** CacheManager internal data structures use
  `std::shared_mutex` for concurrent reader access, safe under multi-worker
  DataLoader patterns without global GIL serialisation.
- **Parallel scan with sequential fallback:** The C++ mmap pushdown scan is now
  parallelised via `at::parallel_for` when `torch::get_num_threads() > 1`,
  with a zero-overhead sequential path when single-threaded.  Added
  `posix_madvise(POSIX_MADV_SEQUENTIAL)` to the filtered scan path for kernel
  prefetch hints.
- **Lab benchmark refresh (mmap-on+off, 0.6.0b2):** 2754 rows, **3 deficits**
  in `20260709_163739` — *down* from 0.6.0b1's 14 deficits and 0.5.0b4's 22
  deficits.  Remaining 3-deficit breakdown:
  - 3 fitstable (narrow): `predicate_filter` on `narrow_{10000,100000,1000000}`
    (1.07–1.25× behind fitsio; `narrow_1000` dropped below the deficit
    threshold).  The gap is now dominated by Python dispatch + Arrow
    conversion overhead, not the C++ scan itself (which reaches near-parity
    with fitsio at ~11.4 ms vs ~11.0 ms for 1 M rows).
  All compressed-image deficits eliminated.  The uint16/uint32 mmap-on
  regression that motivated 0.5.0b4's bswap+BZERO merge is no longer in
  the deficit table.
- **Multi-worker DataLoader coverage:** `tests/test_data.py` now exercises
  ``make_loader(..., num_workers=2)`` for both ``FitsImageDataset`` and
  ``FitsImageIterableDataset``.  Tests fork a subprocess to keep CFITSIO's
  threadpool away from pytest's own threadpool, and verify that every file is
  seen exactly once regardless of ``num_workers`` and shuffle seed.
- **End-to-end FITS round-trip coverage** in `tests/test_transforms_e2e.py`:
  - `TestEndToEndImageRoundTrip` — write / read / scale / inverse for INT16
    with custom BSCALE/BZERO, BZERO=32768 unsigned convention, and INT32 with
    rescaling.
  - `TestEndToEndTableRoundTrip` — FITS binary tables with TSCAL/TZERO use
    real on-disk encoding (via astropy), then ``FITSScaleColumns.from_header`` +
    ``TNullToNan.from_header`` round-trip is verified to within the storage
    precision.
  - `TestEndToEndFITSHeaderNormalize` — full int16 BZERO=32768 round-trip
    through the header-driven normaliser.
- **Release-gate now includes** `tests/test_data.py`, `tests/test_transforms.py`,
  and `tests/test_transforms_e2e.py`.  This closes the *torchfits.data
  documented with multi-worker test coverage* and *torchfits.transforms
  round-trip tests for scaled images and tables* gate items.
- **`AsymmetricLeastSquares(lam, p, max_iter, dim)`** — Eilers 2003 penalised
  baseline correction with asymmetric weights. Iteratively solves the Whittaker
  smoother `(W + λD^T D)z = Wy` with differential weighting (p above baseline,
  1-p below). Standard in Raman/NIR spectroscopy. D^T D penalty matrix built in
  float64 for numerical stability at large λ. Additive decomposition (invertible).
- **`AlphaShapeContinuum(half_window, iterations, dim)`** — Morphological closing
  (dilation→erosion) via `unfold` + max/min. Produces a guaranteed upper envelope
  (always ≥ signal). Practical approximation to the full alpha-shape algorithm
  (RASSINE). Additive decomposition (invertible).
- **`AsymmetricSigmaClip(n_low, n_high, dim)`** — Simple one-pass asymmetric
  sigma-clipping outlier rejection using `estimate_background` (median + MAD).
  Supports different lower/upper sigma thresholds; replaces outliers with per-group
  median. Lossy (no inverse).
- `_build_d2_matrix` internal helper for the n×n pentadiagonal second-difference
  penalty matrix D^T D used by the Whittaker smoother / AsLS.
- 27 new tests for the three transforms (201 transforms tests total, all passing).
- Example coverage for `AsymmetricLeastSquares`, `AlphaShapeContinuum`, and
  `AsymmetricSigmaClip` (later removed with the spectral/continuum hard-cut).
- All three transforms exported to the root package for direct
  `from torchfits import AsymmetricLeastSquares` access.
- Documentation for all three transforms in `docs/api.md` and `README.md`
  transform tables.

## [0.6.0b1] - 2026-07-08

### Removed

- Removed deprecated `read_large_table` function (use `stream_table` or `read_table` instead).
- **Custom WHERE AST evaluator runtime** (~120 lines) from `_where.py`: `_evaluate_cmp`,
  `_evaluate_in`, `_evaluate_between`, `_evaluate_isnull`, `_evaluate_where`, and the
  `evaluate_where` public alias. Replaced with `pyarrow.compute` native predicates via
  `_where_mask_for_table`. The parser, tokenizer, normalizers, and `where_columns_from_ast`
  stay for C++ pushdown path compatibility.
- **Compressed parallel decompression path** (~350 lines): `try_read_compressed_rows_parallel`,
  `compressed_parallel_enabled/min_pixels/min_rows_per_thread/max_threads/hcompress_enabled`
  helpers, `load_bswap` templates, `FitsHandleGuard` local class, `is_parallel_compressed_codec_cached`,
  `compressed_parallel_cache`, and `hardware_concurrency` dependency. CFITSIO's built-in decompression
  already covers this serially — the 2-thread cap meant the heuristic rarely activated.
- **Unused `read_rice_parallel`** (~320 lines) from `compression.cpp` — vendored Rice
  decompression, nanobind binding, and the entire `compression.cpp`/`compression.h` files.
  Dead after compressed parallel path removal.
- `bind_compression` from `bindings.cpp` — only bound `read_rice_parallel`.

### Changed

- **3→1 C++ read path merge:** Extracted a single `read_tensor_canonical()` in `fits_detail.h`
  and converted three read paths (`read_full_cached`, `read_full_nocache`, `FITSFile::read_tensor`)
  into thin wrappers, eliminating ~455 lines of duplication.
- **API naming consistency:** Renamed `read_image_canonical` → `read_tensor_canonical` and
  `FITSFile::read_image` → `FITSFile::read_tensor`, aligning C++ with the Python `read_tensor`/`write_tensor` API.
- **bswap+BZERO merge:** Merged the two-pass byte-swap and BZERO offset into a single `parallel_for`
  in the multi-byte mmap fast path. For unsigned images (uint16 with BZERO=32768, uint32 with
  BZERO=2147483648), `bswap + add` executes in one traversal instead of two.
- **Unsigned mmap fast path unlocked:** `_read_unsigned_image_if_needed` now defers to the C++
  path when `mmap=True`, letting `read_tensor_canonical` handle unsigned conventions natively
  (single-pass bswap+BZERO returning uint16/uint32 directly). Previously Python preempted C++
  by calling `read_full_raw` and doing a second offset pass — making the bswap+BZERO merge dead code.
  **uint32_2d: 8.3× faster (now beats fitsio); uint16_2d: 3.5× faster; 5 deficits eliminated.**
- **Vectorized string decode:** Replaced per-row Python `for` loops in `interop.py`
  (`to_pandas`, `to_arrow`), `table_hdu.py` (`get_string_column`, `to_fits`), and
  `table_hdu_ref.py` (`get_string_column`) with `np.char.decode()` + `np.char.rstrip()`
  for significant speedup on large string columns.
- **Deduplicated `fits_schema.py`:** `column_tnull_map()` delegates to `_iter_tfields_indexed()`
  instead of reimplementing the TTYPE/TNULL iteration loop.
- **Deduplicated unsigned dtype and TFORM parsing:** `_table/read.py` now delegates to
  `fits_schema.unsigned_column_dtypes_from_header()` and `fits_schema.iter_table_columns()`
  instead of reimplementing TZERO/unsigned detection and TTYPE/TFORM header walks.
- **Table schema fast path:** `table.schema()` skips data reads when `where=None`,
  inferring the Arrow schema directly from FITS TFORM header cards (≤1 header pass).
- **C++ source extraction:** Split `fits.cpp` (4552 lines) into `fits_detail.h`,
  `fits_file.h`/`.cpp`, `fits_rw.h`; split `table.cpp` (3432 lines) into
  `table_types.h`, `table_reader.h` (header-only), `table_mutation.h`/`.cpp`.
  Removed `extern "C"` linkage from table mutation functions to fix UB from
  C++ exceptions crossing C ABI boundaries. Removed dead declarations,
  unused types, stale comments, and double includes.
- **Merged cache stats:** `CacheManager.get_stats()` now pulls I/O engine metrics
  (`io_hits`, `io_misses`, `io_total_requests`) from the cache subsystem.
- **WHERE evaluator → Arrow compute:** `TableHDU.filter()` now builds a minimal Arrow
  table and delegates to `_where_mask_for_table` (pyarrow.compute native predicates)
  instead of running the old NumPy-based custom evaluator. The parser stays for
  C++ pushdown path compatibility.
- **Table read unification:** Extracted `_read_ranges_as_chunk` from `_read_cpp_numpy_table`
  into shared `_table/engine.py`, removing ~50 lines of duplicated code.
- **CI:** Added non-blocking `mypy src/` step to the GitHub Actions lint job.
- **Benchmark fairness fix:** fitsio is no longer unconditionally skipped — runs when
  `mmap=off` for fair buffered-read comparisons (449 fitsio OK rows in fits domain,
  180 in fitstable).
- `examples/example_image_dataset.py`: `optimize_for_dataset` + correct `pin_memory` when
  reading directly to CUDA.
- `scripts/run_exhaustive_bench_and_patch_docs.sh` skips rebuild when extension imports.

### Fixed

- Root I/O attributes now resolve to the actual public functions, preserving
  inspectable signatures, tracebacks, and identity while keeping bare
  `import torchfits` free of PyTorch, NumPy, Arrow, and the native extension.
- `torchfits.cpp` now has an explicit FITS-native `__all__`; future compiled
  symbols no longer become public accidentally. Direct attribute delegation is
  retained for pre-1.0 compatibility.
- Every lazy root export now has a matching `TYPE_CHECKING` declaration, so the
  shipped `py.typed` marker covers the complete documented root API.
- Removed the empty, misleading `cache` extra: adaptive cache sizing uses the
  standard library. Documentation now states that PyArrow is the core table
  runtime while Pandas, Polars, and DuckDB are optional.
- Runtime initialization no longer swallows native-load or invalid cache
  configuration errors and then marks the failed initialization as complete.
- Header-card write failures and HDU header-preservation failures are no longer
  silently ignored; callers now receive the native error instead of a
  successful return with lost metadata. A dead duplicate header helper was
  removed.
- Overwriting an existing FITS file is now transactional: the complete
  replacement is written beside the target and atomically installed only after
  success. Validation or native-write failures preserve the original bytes and
  file mode instead of deleting the user's file.
- HDU insert, replace, and delete operations use the same transactional rewrite
  rule, so a partial multi-HDU rewrite cannot replace the original file.
- Iterable HDU writes reject empty sequences, unsupported objects, header-only
  dictionaries, and non-tensor image payloads instead of silently emitting
  empty HDUs.
- Image datasets now route through the unified image reader, so their documented
  `mmap="auto"` policy works instead of reaching the bool-only `read_tensor`
  boundary. Remaining immutable column tuples are normalized at public list
  boundaries.
- `TableHDU` validates its trust boundary: non-mapping inputs and columns with
  inconsistent row counts fail immediately instead of creating an internally
  inconsistent table.
- `TableHDU.from_fits()` now uses the public `read_table()` pipeline instead of
  opening a separate native table/header path, keeping cache, validation, and
  runtime initialization behavior consistent with the rest of the package.
- Removed the duplicate `where` entry from the package root `__all__` contract.
- Scoped mypy's missing-import exceptions to optional dataframe integrations
  and the compiled extension, allowing real Python type errors to
  surface. Mypy now checks untyped function bodies and is a blocking local
  preflight and CI check; the resulting `TableHDURef` column-sequence mismatch
  was fixed at the Arrow boundary.
- Release wheels now run image and table round-trip tests against the installed
  artifact, and macOS arm64 wheels use the platform's real minimum deployment
  target (11.0). Platform documentation now matches the wheel matrix. Vendored
  CFITSIO remains statically linked but its development headers, archive, and
  CMake/pkg-config metadata are no longer copied into wheels.
- Multi-worker DataLoader tests now use a real `__main__` guard, matching the
  macOS `spawn` contract instead of recursively creating workers from
  `python -c`; timeout failures preserve worker stderr for diagnosis.
- **Vectorized NULL evaluation:** `_where.py` replaced Python-loop `np.array([v is None for v in val])`
  with vectorized `(val == None)` for element-wise null checks.
- Fixed unused imports in `tests/test_cache_config.py`.
- **Security:** Block CFITSIO pipe injection bypass via leading `!` prefix (`!|command`) in
  `check_fits_filename_security`; also enforced on unified cache open path.
- GPU `scale_on_device` preserves narrow integer H2D for FITS signed-byte (int8) and
  unsigned uint16/uint32 conventions instead of promoting through float32 or int64 on CPU.

### Added

- **Header:** O(N) construction for large dict inputs via keyed fast-path in `_set_card`
  (2000 keys ~0.002s locally vs ~2.5s pre-fix).
- **Jupyter:** Scrollable, sticky-header HTML repr for `Header` and `HDUList`.
- `tests/test_scale_on_device.py` — signed-byte, unsigned, and fitsio parity checks.
- Release gate includes `test_scale_on_device.py`.
- `.cursor/skills/release-api-freeze-review/` — pre-tag API/feature freeze review workflow.
- **`_table/engine.py`** — shared C++ table read dispatch module with extracted
  `_read_ranges_as_chunk` helper (de-duplicated from `_read_cpp_numpy_table`).

### Performance notes

- Local `bench_ml_loader.py` diagnostic (30×512² float32, CPU, 2 epochs): Rice-compressed
  **1.12×** vs fitsio; uncompressed within ~4% (tune handle cache for your file count).
- Lab exhaustive refresh (`exhaustive_mmap_0.5.0b4_20260630_162835`, H100 MIG): **3626 rows**,
  **13 deficits** (down from 22). Integer CUDA gaps closed; remaining are marginal int8 (≤1.2×)
  and cold `large_uint32_2d` CPU vs astropy (~1.5×).
- User-profile refresh (`unsigned_mmap_fix_20260708`, CPU, mmap=on): **1,377 rows**,
  **25 deficits**. `torchfits_specialized` uint32_2d now beats fitsio (was 5–10× behind);
  uint16_2d at ~1.6× vs fitsio (was ~5×). Remaining deficits dominated by medium-size
  unsigned reads and compressed HCOMPRESS.
  Torchfits dominates table I/O (886×–2,318× vs astropy), image reads (7.92× vs astropy,
  1.76× vs fitsio on large float32), and repeated cutouts (17× vs astropy, 1.09× vs fitsio).

## [0.5.0b4] - 2026-06-30

### Changed

- Centralized FITS binary-table header parsing in `fits_schema` (TFORM/VLA/string/bit/unsigned).
- `table.read` no longer recurses for `where=`; strategy lives in `_table_engine.read_policy`.
- Table C++ handle caches moved to `_table.cache`; I/O cache invalidation no longer depends on
  importing `torchfits.table`.
- README highlights 0.5.0 features and published benchmark speedups; API docs document table
  backends and `where=` tuning environment variables.

### Added

- Unit tests for `fits_schema`, table where-read policy, and runnable example scripts.
- Public `torchfits.table.TABLE_BACKENDS` constant.
- `pixi run release-gate` task matching the release checklist parity/docs/examples gates.

## [0.5.0b3] - 2026-06-30

### Changed

- Refocused torchfits as a FITS I/O package: images, HDUs, headers, checksums,
  compression, FITS tables, caching, and table interop.
- Removed stale public claims that torchfits owns WCS, sphere geometry, HEALPix,
  sky-domain simulation, or training pipelines. Those domains belong outside
  torchfits.
- Added a roadmap and compatibility matrix that distinguish supported, partial,
  unsupported, and out-of-scope behavior.
- Replaced broad parity claims with test-backed parity tiers for common fitsio,
  Astropy, and selected CFITSIO-backed workflows.

### Added

- Extended benchmark matrix: native **uint16/uint32** 2D image fixtures, **typed**
  binary tables (BIT/complex/string columns), and **ASCII** table fixtures.
- `bench_all.py --mmap-matrix` runs mmap-on and mmap-off passes in one CSV so the
  I/O transport table can populate both `disk→CPU` and `disk→RAM→CPU` (plus GPU
  `disk→CPU→GPU` / `disk→RAM→GPU` when CUDA/MPS is available).
- `scripts/run_exhaustive_bench_and_patch_docs.sh` for lab-profile `bench-all` on
  CUDA/MPS hardware with automatic `docs/benchmarks.md` refresh.
- Lab CUDA benchmark snapshot `exhaustive_mmap_0.5.0b3_20260630_063118` (3474 rows,
  mmap on+off matrix, 720 GPU transport rows on H100).
- `docs/parity.md` for the public compatibility matrix.
- Astropy upstream smoke coverage for common image, HDU, compressed-image,
  table, ASCII table, VLA, complex column, and scaled-image workflows.
- Documentation integrity checks for stale WCS/sphere/HEALPix ownership claims.
- Supported-status promotion for in-place mmap table updates on COMPLEX
  (`1C`/`1M`), BIT (`8X`), and fixed-width STRING (`12A`-style) columns.
  `torchfits.table.update_rows(..., mmap=True)` now writes these column
  types correctly on disk. Verified via raw byte inspection and an astropy
  upstream-reader roundtrip. VLA columns remain explicitly unsupported in the mmap
  fast path by design.
- Astropy and fitsio upstream smoke coverage that exercises the
  COMPLEX / BIT / fixed-width STRING mmap-update parity shift,
  including right-padding to the declared column width and verification
  vs the upstream readers. The 8A-string assertion falls back to
  astropy because the local fitsio upstream misdecodes updated `8A`
  rows (the on-disk bytes are bit-exact to the expected layout; this
  is an upstream-reader limitation, not a torchfits writer bug).
- `tests/test_astropy_upstream_smoke.py::test_astropy_compimage_compression_variants_match_torchfits`
  exercising additional `astropy.io.fits.CompImageHDU` compression
  variants (RICE / HCOMPRESS / PLIO) round-tripped against torchfits.

### Fixed

- API docs and install guide now reference `torchfits.cache` for cache tuning
  (`configure_for_environment`, `get_cache_stats`, `clear_cache`) and the root
  I/O helpers `get_cache_performance` / `clear_file_cache` where appropriate.
- Roadmap mmap limitations updated to match the parity matrix (BIT and
  fixed-width STRING mmap updates are supported; VLA and scaled columns remain
  partial).

### Removed

- Dataset/training helper namespace from the torchfits package contract.

## [0.5.0b2] - 2026-06-30

### Fixed

- Patched `fitstable` specialised column projection and row slicing benchmark errors due to invalid `policy` argument.
- Cleaned up C++ build flags in `bench-gpu` to remove strict CUDA and Torch pins.
- Reviewed C++ codebase for potential memory leaks, redundant hardware heuristics, and API bounds.

### Added

- Restored core FITS benchmarks from v0.3.2: ML DataLoader performance (`bench_ml_loader.py`) and GPU Memory usage/leak validator (`bench_gpu_memory.py`).
- Added exhaustive progress print logging during benchmark execution.
- Added persistent cutout / multi-cutout repeated read benchmarks (`SubsetReader` / `open_subset_reader`) for both CPU and GPU.
- Added `read_tensor` for reading N-dimensional arrays (1D spectra, 2D images, 3D cubes, xD arrays) directly to a single PyTorch `Tensor`.
- Added `write_tensor` as the specialized PyTorch-native writer for writing single PyTorch `Tensor`s directly to FITS files.

### Deprecated

- Deprecated `read_image` in favor of the more general and PyTorch-native `read_tensor`.

## [0.5.0b1] - 2026-06-29

### Changed

- Repository home: `github.com/astroai/torchfits`.
- Default development Python is **3.13** (pixi); supported install range remains **3.10+**.
- Development Status classifier promoted to **Beta**.
- Removed obsolete diagnostic benchmarks, scratch scripts, and legacy HEALPix/WCS artifacts.
- CI rewritten: ruff-only lint, multi-OS/Python test matrix, CFITSIO vendoring via `extern/VERSIONS.txt`.
- Wheel builds: portable flags (no `-march=native`), `cp310`–`cp313` on macOS and Linux.

### Added

- GPU I/O transport benchmark rows (`bench_gpu_transports.py`) with **MPS** on Apple Silicon and **CUDA** on Linux.
- `pixi run bench-mps` for Apple Silicon accelerator benchmarks.
- Automated benchmark report workflow (`.github/workflows/bench-report.yml`).
- `scripts/render_bench_deficits.py` for documenting performance deficits without fixing them.

### Fixed

- Table mutations now invalidate FITS path caches via internal `io` helper (fixes `torchfits._invalidate_path_caches` AttributeError).

## Earlier releases

Earlier 0.1.x through 0.3.x releases included broader experimental astronomy
domains. The current package contract is FITS I/O only; consult the current
README, API reference, roadmap, and parity matrix for supported behavior.

[0.1.0]: https://github.com/astroai/torchfits/releases/tag/v0.1.0
[0.1.1]: https://github.com/astroai/torchfits/releases/tag/v0.1.1
[0.2.0]: https://github.com/astroai/torchfits/releases/tag/v0.2.0
[0.2.1]: https://github.com/astroai/torchfits/releases/tag/v0.2.1
[0.3.0]: https://github.com/astroai/torchfits/releases/tag/v0.3.0
[0.3.1]: https://github.com/astroai/torchfits/releases/tag/v0.3.1
[Unreleased]: https://github.com/astroai/torchfits/compare/v1.4.2...HEAD
[1.4.2]: https://github.com/astroai/torchfits/compare/v1.4.1...v1.4.2
[1.4.2rc1]: https://github.com/astroai/torchfits/compare/v1.4.1...v1.4.2rc1
[1.4.1]: https://github.com/astroai/torchfits/compare/v1.4.0...v1.4.1
[1.4.1rc1]: https://github.com/astroai/torchfits/compare/v1.4.0...v1.4.1rc1
[1.4.0]: https://github.com/astroai/torchfits/compare/v1.3.3...v1.4.0
[1.4.0rc4]: https://github.com/astroai/torchfits/compare/v1.3.3...v1.4.0rc4
[1.4.0rc3]: https://github.com/astroai/torchfits/compare/v1.3.3...v1.4.0rc3
[1.4.0rc2]: https://github.com/astroai/torchfits/compare/v1.3.3...v1.4.0rc2
[1.4.0rc1]: https://github.com/sfabbro/torchfits/tree/v1.4.0rc1
[1.3.3]: https://github.com/astroai/torchfits/compare/v1.3.2...v1.3.3
[1.3.3rc1]: https://github.com/astroai/torchfits/compare/v1.3.2...v1.3.3rc1
[1.3.2]: https://github.com/astroai/torchfits/compare/v1.3.1...v1.3.2
[1.3.2rc1]: https://github.com/astroai/torchfits/compare/v1.3.1...v1.3.2rc1
[1.3.1]: https://github.com/astroai/torchfits/compare/v1.3.0...v1.3.1
[1.3.1rc3]: https://github.com/astroai/torchfits/compare/v1.3.0...v1.3.1rc3
[1.3.1rc2]: https://github.com/astroai/torchfits/compare/v1.3.0...v1.3.1rc2
[1.3.1rc1]: https://github.com/astroai/torchfits/compare/v1.3.0...v1.3.1rc1
[1.3.0]: https://github.com/astroai/torchfits/compare/v1.2.3...v1.3.0
[1.2.3]: https://github.com/astroai/torchfits/compare/v1.2.2...v1.2.3
[1.2.2]: https://github.com/astroai/torchfits/compare/v1.2.0...v1.2.2
[1.2.0]: https://github.com/astroai/torchfits/compare/v1.1.3...v1.2.0
[1.2.0rc1]: https://github.com/astroai/torchfits/compare/v1.1.3...v1.2.0rc1
[1.1.3]: https://github.com/astroai/torchfits/compare/v1.1.1...v1.1.3
[1.1.1]: https://github.com/astroai/torchfits/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/astroai/torchfits/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/astroai/torchfits/compare/v1.0.0rc5...v1.0.0
[1.0.0rc5]: https://github.com/astroai/torchfits/compare/v1.0.0rc4...v1.0.0rc5
[1.0.0rc4]: https://github.com/astroai/torchfits/compare/v1.0.0rc3...v1.0.0rc4
[1.0.0rc3]: https://github.com/astroai/torchfits/compare/v1.0.0rc2...v1.0.0rc3
[1.0.0rc2]: https://github.com/astroai/torchfits/compare/v1.0.0rc1...v1.0.0rc2
[1.0.0rc1]: https://github.com/astroai/torchfits/releases/tag/v1.0.0rc1
[1.0b1]: https://github.com/astroai/torchfits/releases/tag/v1.0b1
[0.9.0]: https://github.com/astroai/torchfits/compare/v0.7.0...v0.9.0
[0.7.0]: https://github.com/astroai/torchfits/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/astroai/torchfits/releases/tag/v0.6.0
[0.6.0b1]: https://github.com/astroai/torchfits/releases/tag/v0.6.0b1
[0.5.0b3]: https://github.com/astroai/torchfits/releases/tag/v0.5.0b3
[0.5.0b2]: https://github.com/astroai/torchfits/releases/tag/v0.5.0b2
[0.5.0b1]: https://github.com/astroai/torchfits/releases/tag/v0.5.0b1
[0.3.2]: https://github.com/astroai/torchfits/releases/tag/v0.3.2
