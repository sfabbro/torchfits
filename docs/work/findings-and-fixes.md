# Proven defects and the change that fixes each one

Recorded on this machine: 37 of 99 slices, 141 proven results, 5 not re-run here, 1 design note. The other 62 slices are not in this list. Each item names the edit and the result that must come back.

## 1. A caller offset of 0 must mean zero

`setdefault("bzero")` and `setdefault("tzero")` run after the unsigned shift, so a caller value of 0 is kept and the stored codes are still shifted.

- In the image writer and `fits_file.cpp`, if the caller set `BZERO=0` on uint16 `[0, 1, 32768, 65535]`, store those values and write `BZERO=0`. The read must return `[0, 1, 32768, 65535]`, not `[-32768, -32767, 0, 32767]`.
- Same for a uint16 column written with `TZERO1=0`.
- Same for int8 `[-128, -1, 0, 127]` with `bzero=0`. The read must return those four values, not `[0, 127, 128, 255]`.
- Apply the unsigned shift only when the caller did not supply the keyword. Then write the offset you actually used (`32768`, `-128`, `2147483648`).

## 2. Blank is the stored code, in the physical domain

- int8 `[-1, 7]` with `BLANK=-1` must read as `[nan, 7]`, including `integer_values_as_float` and `write(int_to_float=True)`. int16, uint8, and int32 already do this.
- uint16 `[0, 1, 32768, 65535]` with `BLANK=0` and `int_to_float=True` must read the 0 as NaN. Today the stored code is `-32768` and `BLANK` stays 0. Write `BLANK` as the code you stored, or test blank before the shift.
- A quantized stream that writes `[0.0, 1.0]` then `[nan]` with `TNULL1=0` must read the NaN as null. Today it reads `0.0009847705666020112` and leaves `TNULL1` at 0. Without that header the NaN already reads as `None` and `TNULL1` is `-32767`.
- A fixed int32 cell `[1, None]` must write a `TNULL` and read back as null. Today it stores `-2147483648` and `TNULL1` is absent.
- `quantize_int16_minmax([1.0, nan, 5.0])` must set `blank_code` and dequantize the blank pixel to NaN. Today both finite ends use `-32766` and the NaN dequantizes to `1.0`.

## 3. Unsigned and scaled columns must use the TFORM they belong to

- `TFORM J` with `TSCAL 1` and `TZERO 32768` is a scaled int32, not a uint16. `stream_table(mmap=True)` must return `[32768.0, 32769.0, 32767.0, 32868.0]`, which `mmap=False` already returns. Do not take the mmap path just because `TZERO` is `±32768`.
- `TFORM I` with `TZERO -32768` is the same kind of scale. `mmap=False` returns `[-32768.0, -32767.0, -32769.0, -32668.0]`. The mmap path must return that, not `Scaled columns not supported for mmap`.
- A real uint16 (`TFORM I`, `TZERO 32768`) already streams as `[0, 1, 32768, 65535]`. Leave that path.
- `float(col.tscal or 1.0)` turns `TSCAL 0` into 1. Use `1.0` only when `TSCAL` is absent. A `1J` column with `TSCAL 0` and `TZERO 5` must not scale appends as `(1.0, 5.0)`. `TSCAL 0` and `TZERO 0` is already unscaled.
- `replace_column` of `2**62` into a `1K` column with `TSCAL 0.5` stores int64 min. The scaled integer does not fit. Raise before the write. An in-range value must still read back as 4.0.
- Python ints `[9223372036854775809, 2]` on uint64 must not pass through float64. Store `9223372036854775809`, not `9223372036854775808`.
- A `1PK` cell with `TZERO=9223372036854775808` and values `0, 1, 2**63+1` must return those uint64 values. The fixed `K` column already does. The variable-length path must use that integer path, not float64.
- An `8X` column, byte `0xAC`, with `TNULL=0`, must not become eight `True` values. With no `TNULL` it already reads `True, False, True, False, True, True, False, False`.
- `TNullToNan.from_header` must test `TNULL` on the stored integer, before adding `TZERO`. For `TFORM I`, `TZERO 32768`, `TNULL -32768`, stored `[-32768, 0, 1, 100]` must become `[nan, 0, 1, 100]`, not `[−32768, nan, 1, 100]`.
- `TFORM B`, `TZERO -128`, `TNULL 0` must turn stored 0 into NaN. Today stored 128 becomes NaN and stored 0 stays 0.
- A sentinel of 32768 on int16 wraps onto `-32768`. Compare in a wider integer.
- `TFORM J`, `TSCAL 0.01`, `TNULL -999`: `int(nan)` must not be how the null is applied. int32 `[1, -999, 3]` must return `[0.01, nan, 0.03]`. The float path must not return `-999.0` unchanged.
- Schema `null=1.9` on an int32 column must be rejected. It is stored as `TNULL1 = 1`.
- A 1-d int32 `[1, 2, 3, 4, 5, 6]` written with format `3J` must not come back as shape `(6, 3)` with four zero rows. Raise when the length is not divisible by the repeat, or write two rows of three.

## 4. ASCII columns are not binary TFORM

- An ASCII uint16 column must not be given binary `TFORM I`. An ASCII int8 column must not be given binary `TFORM B`. Both raise `Failed to create table`. Write an ASCII `TFORM` (`Iw` / `Aw`) wide enough for the values.
- `append_rows` of `100000` into ASCII `I8` must not use the int16 range `[-32768, 32767]`. A direct CFITSIO append already reads `[1, 2, 3, 100000]`.
- ASCII `I6` value 40000: `table.schema` and `table.read(row_slice=(0, 0))` report int16, and `table.read` returns int32. Both must be int32. Same split for ASCII `E15.7` (schema float32, read float64). `I4`, `E10.3`, `D25.17`, and binary `1J` already agree.
- ASCII `I10` value `2147483648` is typed int32 and the fast path raises `unknown error status` because CFITSIO status `-11` is not mapped. Map `-11` to the overflow message, and read the value as int64. The width is wider than int32.
- `TFORM 1V` must not use `sizeof(long)` as the field width. On this host that is 8, so a 4-byte column plus a following `1I` (`NAXIS1` 6) is rejected as storage 10. Use the FITS descriptor width.
- ASCII `TNULL 'NULL'` must not be passed to `float()`. `insert_column` on that `I6` column raises `could not convert string to float: 'NULL'` and leaves the file unchanged.
- A `(3, 4)` uint8 array must not be inferred as `TFORM 4A`. Infer a numeric form (`4B`). A 1-d uint8 already infers `1B`. A 2-d uint16 already infers `4I`.
- Writing `[["ab", None], ["cd", "ef"]]` must store a blank cell, not the text `None`.
- `table.write` of a `U4` array shaped `(2, 0)` hits `np.char.ljust` on a zero-size array. Skip the pad when a dimension is 0.
- Variable-length int8 `[[-1, 0, 127], [5]]` is written as `1PB` with no `TZERO` and reads back `[[255, 0, 127], [5]]`. Apply the same unsigned conversion as a fixed int8 column.

## 5. Do not delete bytes inside an 80-column card

`drop_non_ascii_bytes` removes bytes `≥ 0x80` and the following cards slide left.

- Replace the byte in place, or reject the card. Do not shorten the 80-column record.
- `OBJECT` value `José` (byte `0xE9`) must still be followed by `EXPTIME=12.5`. Today `read_header` returns `OBJECT='Jos'` and a keyword `XPTIME`, and the header string is 479 bytes. `read_header_dict` still has `EXPTIME`.
- The same byte in the comment `OBJECT = 'M31' / José` must not shift the header, and `read_header_dict` must not raise `UnicodeDecodeError` on `0xe9`.
- A `SIMPLE` card ending in `0xFF`, then `BITPIX=16`, `NAXIS=1`, `NAXIS1=4`, must still expose `BITPIX`. Today the keys are `ITPIX`, `AXIS`, `AXIS1`, and `ND`. The pixels stay `[1, 2, 3, 4]`.

## 6. One byte is not an HDU, and a negative GCOUNT is not a size

- `b"XTENSION=".startswith(block[:9])` is true for any prefix, including a single `X`. Require the card to be `XTENSION=` or `SIMPLE`.
- A valid primary plus a trailing `X` must not be a second HDU. `read_num_hdus` raises `TruncatedFITSError` and the walk says the header ended before `END`. The file still reads. A trailing `Y` or a trailing space is reported as one HDU. A trailing `S` or `X` is truncation and a trailing `Z` is one HDU. One trailing byte is one HDU with one trailing byte, for every byte.
- `cut.fits` (a complete primary plus 120 bytes of the next header) raises truncation at byte 5760, and `cut.fits[0]` returns 1 HDU. The extension filter and the whole-file read must agree.
- `hdu_data_size` multiplies by `GCOUNT` without rejecting a negative count. `GCOUNT=-1`, `BITPIX` 16, `NAXIS1` 6 gives size `-12`, and the next image is omitted (`n=2`). `GCOUNT=1` is 3 HDUs, sizes `0, 12, 12`. Negative `GCOUNT` must raise.
- `delete_hdu(path, 0)` on a primary plus an image with `GCOUNT=2` drops `GCOUNT` and the file goes from 3 HDUs to 1. `GCOUNT=1` still returns the following image. Keep the byte count consistent with CFITSIO's HDU count.
- `insert_hdu` at index 0 on a primary that already has `GCOUNT=2` writes a second `GCOUNT=1` and keeps `GCOUNT=2`. Write one `GCOUNT` card.
- `primary_as_image_extension` always writes `GCOUNT=1` and also keeps an existing `GCOUNT`. `image_extension_as_primary` drops `PCOUNT` and `GCOUNT`. Preserve a single copy of each.
- `torchfits.write` of `RandomGroups` data shaped `(0, 2, 2)` raises `cannot reshape array of size 0 into shape (0,newaxis)`. Use an explicit second dimension so zero groups write an empty file.

## 7. Tile-compressed tables that inflate must be read

- A GZIP_1 table of 85 rows by 4000 bytes, `ZTILELEN` 80, cut 40 bytes before the declared heap end, refuses the first 80 rows with `heap extends past the end of the file`. That tile's block is inside the file and gunzips to the original rows. If the tile block inflates, return the rows.
- A GZIP_1 table of 49152 rows by 2048 zeros, `ZTILELEN` 1024, cut inside the second tile, refuses the first 1024 rows because 100663296 uncompressed bytes "cannot come from" 17280 compressed bytes. That tile's 9180-byte block gunzips to 2097152 zeros and the native decoder returns them. Cap the check by the tile block that is present, not by a product that ignores a successful inflate.
- A GZIP_1 table of 85 rows, `ZTILELEN` 40, with `THEAP` 96 equal to the compressed `NAXIS1*NAXIS2`, raises `invalid ZNAXISn/ZPCOUNT`. `_geometry` compares `THEAP` with the uncompressed product. Compare it with the compressed data size. The native decoder returns the 85 rows.

## 8. Gzip bytes are not pixels

- `read` and `read_subset` of a `.fits.gz` image must not `pread` the decompressed data offset out of the compressed file. A 48×64 uint8 `store.fits.gz` cutout at `(3, 2)-(9, 6)` returns gzip bytes (`116…`) from offset 2880. The decompressed window is `131…`. `read` of that file returns 32 as the first pixel, which is also the gzip file at offset 2880. In `fits_detail.h`, skip the raw `pread`/`mmap` path when the file is gzip (`fits_get_diskfile_fd` is `-1` unless the driver is `file://`).
- `delete_hdu` on a gzip body named `gzipped.fits`, and on `link.fits.gz` pointing at a gzip file whose real path does not end in `.gz`, writes plain FITS starting with `SIMPLE`. Gzip the replacement when the original body is gzip, not only when the path string ends in `.gz`.

## 9. Paths

- `guard_fits_path` accepts `! !zz://host/a` because `lstrip("!")` and `lstrip()` run once each. Strip every leading `!` and space, then check the scheme. `zz://host/a` already raises `UnsupportedURLSchemeError`. The stripped form must raise the same error.
- `path.find("://")` treats a filesystem path as a URL. The image `[[0, 1], [2, 3]]` under a directory named `http:` reads from `/tmp/tf-proof/http:/x.fits` and raises `Name of urltype is too long` when spelled `/tmp/tf-proof/http://x.fits`. Treat `://` as a URL only when a scheme sits at the start of the path, after the `!` and space strip.
- `file:/tmp/.../flat.fits` with `MEMBER_URI_TYPE=URL` is joined onto the parent directory. Resolve `file:/abs` as the absolute path `/tmp/.../flat.fits` (it reads as 9.0 when written with three slashes).
- `file://not-a-host/tmp/.../decoy.fits` ignores the host and reads the local file as 42.0. A non-empty host that is not `localhost` must not be opened as a local path.
- `stream_table` and `table.scan(backend="torch")` on `file:///tmp/.../rows.fits` raise `FITSFileNotFoundError` because `os.path.exists` is called on the URL. `torchfits.read` of that URL returns `[0, 1, 2, 3, 4]`. Resolve `file://` to a local path before `exists`.
- `image.writer` publishes a plain FITS file for a path ending in `.bz2 `. Reject the trailing space the same way the name without the space raises `ValueError`.
- `cfitsio_stat_path` keeps a leading `!` and a leading space. `write_fits_file('!'+path)` leaves `read_num_hdus` at 1 after the file has 2 HDUs. `write_fits_file(' '+path, overwrite=True)` leaves it at 2 after the file has 1. Stat and open the path with the clobber prefix removed. A trailing space makes `path+"[1] "` fail to open while `path+"[1]"` returns the extension keyword. Treat the trailing space as extended syntax, or reject it.
- `write_fits_file` and `write_fits_file_compressed_images` replace an existing file when the path starts with `!` and `overwrite` is false (`MARK=old` becomes `MARK=new`). If `overwrite` is false, do not pass a leading `!` through to CFITSIO.
- `create_fits_file` unlinks a clobber path before `fits_create_diskfile`. A path that contains `[` and is longer than 1024 bytes is deleted and the call returns 105. A space after `!` leaves the existing file in place with status 105. Unlink only after the create is accepted, and reject a space between `!` and the path.
- `ImageStreamWriter` calls `create_fits_file` without `check_fits_filename_security`, which `FITSFile::FITSFile` calls first. Call that check before create. This one was not re-run as its own program on this machine. The constructor at `fits_file.cpp` line 1417 is the call.
- `shared_meta_generation("|not-a-file")` returns a generation id, while `read_num_hdus` on that path raises `Security Error`. Run the same check in both.
- Opening `mef.fits[1]` (primary ones, SCI twos, ERR threes) makes `resolve_hdu_name("SCI")` return 1, and reading that index returns the ERR image. A name lookup on a file opened with an HDU filter must use the filtered numbering, or the filter must be removed before the index is used.
- `read([file_a, file_b], hdu=None)` keeps the HDU chosen for the first file. A primary of ones, then an empty primary plus a 2×2 of nines, returns shape `(0,)` for the second file. Reading that file alone returns the nines. Choose the HDU per file.
- A file opened as `file.fits[1]` with `hdu=0` applies header, checksum, datasum, verify, and delete to the primary HDU. `hdu=0` on an already-filtered URL must mean the HDU the URL opened.

## 10. Cache identity is not size plus mtime

- `path_signature` and the gzip index use `(size, mtime_ns, ino)` and ignore `ctime`. After an in-place rewrite that keeps size and mtime, `read_header` still returns `OBJECT` `AAA` (the new card is `BBB`). Include `ctime_ns`, or a hash of the header bytes.
- `read_num_hdus` stays 3 after a cached 3-HDU `.fits.gz` is replaced by a same-size 1-HDU gzip with the mtime restored. Invalidating the gzip index returns 1. The index key needs the same identity change.
- `_same_mtime`: if the cache stamp is a whole second and equals `source_ns` truncated to that second, it matches. `stage()` of an 8×8 of zeros is a hit after the source becomes ones at `+0.5 s` (cached sum 0, source sum 64). Compare the full nanosecond value. The next second is already stale.
- `FitsMultiBandDataset._directories` is keyed only by path. After SCI `EXTVER` 2 moves from HDU 2 (pixel 9) onto HDU 1 and `EXTVER` 1 moves onto HDU 2 (pixel 8), the same object’s `sci=("SCI", 2)` returns 8. A new dataset returns 9. Key the directory by `(path, size, mtime_ns)`.
- Range-cache TTL: `time.monotonic() - _validated_at` with `_validated_at == 0` is the process uptime. With `TORCHFITS_RANGE_CACHE_TTL=86400`, an index validated 200000 seconds ago and a new entry whose clock is 0 still return `AAAAAAAAAAAAAAAA` after the object changes to etag `v2` and bytes `B`. Store “never validated” as unset. TTL 60 already refetches and returns `BBBBBBBBBBBBBBBB`.
- `fetch` returns the requested length when `read_range` returned fewer bytes. `read_range(100, 132)` returning 8 bytes makes `read(100, 32)` return `defghijk` plus 24 zero bytes, and the next read does not fetch. Raise when the range is short. The HTTP fetcher already raises `TransientFetchError` for a short Range response.
- `SourceStat.same_version` treats same size plus the same `Last-Modified`, and no ETag, as the same object. A loopback body with `Last-Modified: Tue, 15 Nov 1994 12:45:26 GMT` serves a 300×300 primary plus `OLD` at offset 95040, then a 10×10 primary plus `NEW` at offset 5760, both padded to 100800 bytes. The cache keeps the old prefix and the new tail. Require an ETag, or treat a missing ETag as a different body. The same switch with etags `v1` and `v2` already raises `RangeSourceChanged`.
- `read_full_raw(handle, 0, False)` returns the old ones after the file is replaced with nines. `read_full_raw(handle, 0, True)` returns the nines. The cached raw read must notice the new file identity.
- `SubsetReader` on an 8×8 uint8 image dies with `SIGBUS` (exit 135) on `read(0, 0, 2, 2)` after the file is truncated to 0. Check the mapped length and raise a normal error.

## 11. Strings, names, and column shape

- A 4A column with cells `ab` then space then NUL, `c` then three NULs, two spaces then two NULs, and `wxyz` reads as `['ab ', 'c', '  ', 'wxyz']`. `where="S == 'ab'"` and `where="S == ''"` return no rows. The latin1 path reads `['ab', 'c', '', 'wxyz']`. Strip trailing NULs and then trailing spaces on the S path too. Space-only cells already trim.
- `TTYPE1=COL2` and a nameless second column report colnames `['COL2', 'COL2']`. `torchfits.read` returns only `[10, 11]` and drops `[20, 21]`. A missing `TTYPE` must not reuse a name that is already taken.
- `read_fits_table_filtered` on that file with `COL2 > 1` returns `[20, 30]`. The raw filtered read returns `[2, 3]`. The name must select the first column of that name.
- `arrow_unnest` of a sliced nested fixed-size list, logical rows `[[[3, 4], [5, 6]], [[7, 8], [9, 10]]]`, returns `[[1, 2, 3, 4], [5, 6, 7, 8]]`. Add the child’s offset before indexing.
- `TableStreamWriter.close` leaves `read_nrows` at 2 after the file contains rows `[1, 2, 3, 4]`. Flush the buffered rows and write `NAXIS2` before close returns.
- `write_table_hdu` applies a schema repeat only for bit columns. Apply it for every `TFORM`. The function also parses, creates, and writes in one place (`fits_bindings.cpp` line 1258). That split is the design note. The repeat is the defect.

## 12. Time keywords belong to the HDU that holds the rows

- `table.read(path, hdu="EVENTS", time_columns=True)` returns `1995-10-11T00:00:00`. HDU 2 by index returns `2020-05-31T00:00:01`. Image HDU 1 and table HDU 2 are both named `EVENTS`. The keywords must come from the table (`MJDREF` 59000, `TIMEUNIT` s, `TIME=1`), not the image (`MJDREF` 50000, `TIMEUNIT` d).
- `TIMEOFFS=12.5` is ignored. `TIME=0` returns `2000-01-01T00:00:00`. The same value in `TIMEZERO` returns `2000-01-01T00:00:12.5`. Add `TIMEOFFS` the same way.
- If `MJDREF=51544.5` is present, do not let `MJDREFI=51544` replace it. The result must be `2000-01-01T12:00:00`, not midnight. Same for `JDREF=2451545.0` against `JDREFI=2451544`: the result must be `2000-01-01T12:00:00`, not `1999-12-31T12:00:00`.
- `DATEREF='2016-12-31T23:59:60'` with `TIMESYS=UTC` raises `second must be in 0..59`. Accept a leap second instead of handing second 60 to `datetime`.
- `DATEREF='+02000-01-01T12:00:00'` raises because the year pattern is exactly four digits. Allow a sign and more than four year digits.
- `to_pandas(table.read(path, time_columns=True))` on a TT `TIME` column returns `attrs {}`. `to_pandas(path, time_columns=True)` returns `fits_time_scales: {TIME: TT}`. The in-memory path must call the same time-scale copy. Both values are `2001-01-01 00:00:00`.

## 13. Arrow and IPC

- `write_parquet` of a `RecordBatch` with `stream=False` iterates the batch as columns and raises `Cannot convert pyarrow.lib.Int64Array to pyarrow.lib.RecordBatch`. Write the batch. `write_csv` of the same batch already writes the three rows.
- `write_ipc(stream=True, compression=None)` writes 13626 bytes, the same size as `compression='uncompressed'` with `stream=False`. `stream=True` with `compression='uncompressed'` raises `Invalid value for compression: 'uncompressed'`. `stream=False` with `compression=None` writes 4778 bytes, the same size as `lz4`. Run the stream path through the same compression map the file path uses (`None` → lz4, `'uncompressed'` → no compression).

## 14. Header scale text

- `BSCALE = F` must not become `float(False) == 0.0`. `get_image_meta` reports scale 0 and zero 5 for `BSCALE = F` and `BZERO = 5.0`. `torchfits.read` returns the stored integers 1, 2, 3, 4. Reject a non-numeric scale, or leave the pixels unscaled and say so.
- `BSCALE = 2.5D0` and `BZERO = 1.0D1` become 1.0 and 0.0 in `read_header_dict` because `float()` does not accept a D exponent. Parse the FITS float. `get_image_meta` on that file already returns 2.5 and 10.0, and `read` returns 12.5, 15.0, 17.5, and NaN.
- `FITSHeaderNormalize` with `BSCALE 0` and `BZERO 5` maps every pixel to 0, and `inverse` divides by zero. If the scale is 0, inverse must raise a clear error or return the zero point, not `ZeroDivisionError`.
- With `BITPIX -32` and `scale_floats=True`, constant flux 5 and ivar 2 become flux 0 and ivar 2, and inverse returns flux 5 and ivar `inf`. A zero span must leave ivar unchanged.
- `write(compress="NONE")` of a 2×2 float image reads at HDU 0 as shape `(0,)`. The pixels are in HDU 1. `write(compress=False)` reads `[0, 1, 2, 3]` from HDU 0. `"NONE"` must take the same path as `False`, or be rejected before a file is written.
- A 1200×1031 int16 image with `PCOUNT=4`, samples 11, 22, 33, 44, `BSCALE=2.5`, `BZERO=-3`, and `BLANK=-32768` returns pixel `[0, 0]` as 24.5 on 4 threads and as NaN on 1 thread. Both must apply blank, then `stored * BSCALE + BZERO`, and neither may treat the `PCOUNT` bytes as pixels.

## 15. Dataset and collate dtypes

- `_float_dtype` returns `torch.promote_types` as soon as the result is floating, so a float32 band forces an int32 band through float32. `[[16777217, 16777219], [3001, -16777217]]` becomes `[[16777216.0, 16777220.0], [3001.0, -16777216.0]]`. The int32 image alone stays the exact float64 values. If any integer dtype is wider than 2 bytes, the result must be float64. The class docstring says integers are promoted, never truncated.
- `FitsMultiBandDataset([path, {"only": path}], [Band("a", sci=0)])` sets `files=[]` because `files` is filled only when every sample is a string. Index 0 then calls `_item_read_path` and raises `IndexError`. Index 1 returns pixel 4. A string sample must use that string as its path.
- `make_loader(stage=dir)` on `FitsCutoutDataset` rewrites `ds.files` and `__getitem__` still opens `cutouts[i][0]`. After the original file is removed, `ds[0]` raises `FITSFileNotFoundError`. The staged file still holds `[[0, 1], [4, 5]]`. Read the staged path, which `FitsImageDataset` already does.
- `FitsCutoutDataset([(path, 0, 0, 0, 0.9, 0.9)])` is accepted and `ds[0]` has shape `(1, 0, 0)`. The empty check is `x2 <= x1` on the floats, so a window that truncates to no pixel must raise.
- `pack_batch` of uint4 plus int32 raises `copy_kernel not implemented for UInt4`. `ForkingPickler` round-trips that batch. Copy uint4 by the path the pickler uses.
- `fits_collate_fn` of int32 `[1, 2]` and int64 `[3000000001]` with `pad=True` allocates the pad in the first dtype and returns `[[1, 2], [-1294967295, 0]]`, and the mask says the wrapped value is valid. Allocate the promoted dtype.
- A labeled pair followed by a bare image makes row 1 of the image the label: labels `[[1, 0, 0], [4, 5, 6]]`. A bare tensor is the image.
- `from_bands` on SCI EXTVER 1 (value 1) and SCI EXTVER 2 (value 2) returns `[1, 1]`. Passing `hdu=[1, 2]` returns `[1, 2]`. Keep `EXTVER` in the HDU selector.
- An unnamed 3×4 image is stored as HDU name `HDU0` and `__getitem__` raises `HDUNotFoundError`. An extension with `FILTER g` and no `EXTNAME` is stored as `g` and raises the same error. Use the HDU index when there is no `EXTNAME`.
- `FitsSpectrumDataset(path, hdu="B", label_key="CLS")` returns 1 from the primary header when extension B has `CLS` 7. Read `CLS` from HDU B.
- A length-4 mask on a `(3, 4)` image is accepted and `masked_fill` writes `-1` in columns 1 and 2 of every row. Require the mask shape to equal the image shape.
- `write_subset` of nines at `(0, 0)` with `hdu='SCI'` updates the HDU whose `EXTNAME` is `SCI` and leaves the HDU whose `HDUNAME` is `SCI` unchanged. `read` of `'SCI'` still returns the old value. Resolve the name the same way `read` does (`HDUNAME` and `EXTNAME`).

## 16. Transforms

- `MeshBackgroundSubtract` on a dict leaves ivar `9.0` on a NaN pixel. The same call on a `Payload` returns ivar `0` there. Zero the dict ivar too.
- `scale_ivar` and `divide_ivar` square the factor in the ivar dtype. float16 `256 * 256` overflows. `scale_ivar(float16 [1.0], 256)` must be `1.52587890625e-05`, not `0`. `divide_ivar(float16 [0.01], 256)` must be `655.5`, not `inf`. Square in float64, then cast back.
- `forward()` returns normalized numbers and leaves `state` physical. `inverse()` restores the flux and leaves `state` normalized. Set the state to the domain of the numbers just returned. `MinMaxNormalize` of 0 and 1 becomes 0 and 0.1. After inverse the payload must be physical again.
- `GlobalScalarNorm(stat="max").inverse` on a still-physical tensor of ones, after fitting `[[1, 2], [4, 8]]`, returns all 8s. Inverse of a physical tensor must be a no-op.
- Weighted `InterquantileScale` subtracts the unweighted median 20, so flux `[0, 10, 20, 30, 40]` and ivar `[1, 1, 1, 1, 8]` returns `[-1, -0.5, 0, 0.5, 1]`. The weighted 0.5-quantile is 40. Use that center: `[-2, -1.5, -1, -0.5, 0]`.
- `lupton_rgb` of a 2×2, a 1×2 green band, and a 2×2 copies green 0.209 into both rows. Require the bands to have the same shape.
- `LogStretch` on float32 `3.5e35` returns `inf`. The float64 result is 12.846. Do the log in float64. `LogStretch().inverse(LogStretch()(float32 1e35))` returns `7.943e34` because the exponent is clamped to 37.9. Float32 can hold `1e35`. Clamp at the dtype’s max finite value.
- `ArcsinhStretch(a=10)` on float32 `-1e38` returns `-inf`. The float64 result is `-30.183`. Same: compute in float64.
- `apply_mask` on complex `[1+2j, 3+4j]` with mask `[True, False]` returns float64 `[1.0, nan]`. Keep the complex dtype. The masked sample is a complex NaN.
- `mask_from_dq` on int16 `[-32768, 1, -1]` casts to int64 before the bit test, so `bad_bits=16` matches `bad_bits=15` and both return `[False, True, False]`. Test the bits in the original width.
- `estimate_background` casts ivar to the flux dtype. float32 cannot hold `1e39`, so the weight becomes 0 and the median of `[10, 0, 1]` is 0. ivar `1e38` returns 10. The same `1e39` weight on float64 flux returns 10. Weight in float64.

## 17. Errors and a signed-byte filter

- `str(FITSFormatError(2, "the disk is full"))` is `"2"`. `str(UnsupportedURLSchemeError(2, "real failure"))` is `"2"`. `str(OSError(2, "the disk is full"))` keeps the text. Use the message argument, not `args[0]`, when the first argument is an errno.
- A `TFORM 1S` column stored as signed bytes `-128, 0, 127, -1` reads back as `0, -128, -1, 127`. Filters `S == -1`, `S == -128`, and `S < 0` return no rows. `S == 0` returns the zero row. The same values as `1B` with `TZERO=-128` filter correctly. Stop swapping a one-byte field.

## 18. Not re-run on this machine

These are in the ledger as open because this host is little-endian, or because the writer check was not executed as its own program. The edit is visible in the source.

- `fits_detail.h` around line 556: the big-endian branch copies bytes and does not add the unsigned offset. A stored 0 with `BZERO 32768` (or `2147483648`) must become 32768 (or 2147483648) on a big-endian host too. `SubsetReader::convert_pixels` already adds it. Add the offset in this branch as well.
- `table_pack.h` line 128: `pack_column_rows` byte-swaps 2-, 4-, and 8-byte values on every host. On a big-endian host an int16 value 1 would be stored as `01 00` and read back as 256. Swap only when the host is little-endian.
- `table_reader_filter.cpp` line 455: integer cells are byte-swapped on every host. On a big-endian host the FITS bytes `00 00 00 01` would compare as 16777216. Swap only when the host is little-endian.
- `ImageStreamWriter` (item 9) still needs `check_fits_filename_security` before `create_fits_file`.

## 19. Table and image HDU views

`TableHDU.filter` builds the predicate from the stored array. A 2-d uint8 column is decoded as ASCII, so byte 255 raises `UnicodeDecodeError` while `table.read(where="ID > 1")` returns rows `[2, 3, 4]`. Compare the column as bytes. uint16 `[1, 65535, 3]` with `TZERO 32768` and `TNULL 32767` makes `filter("U > 10")` return `[65535]` while `read_torch` returns `[]`. Apply `TZERO` and drop `TNULL` before the comparison. int32 `[1, -999, 5, -3]` with `TNULL -999` makes `filter("X < 0")` return `[-999, -3]` while `read_torch` returns `[-3]`. A complex64 column makes `filter("ID > 1")` raise `ArrowNotImplementedError` for numpy type 14. Skip columns the predicate does not name, or convert complex before building the Arrow array.

`head(2)` keeps `[0, 1]` and then `drop_columns(["ID"])` reports `num_rows` 5 because the copied header still has `NAXIS2` 5. `filter("ID > 3")` keeps `[4]` and the same drop reports 5. Write `NAXIS2` from the rows actually kept. `select(["ID"])` still builds the schema from the original header, so the schema lists `ID` and `NAME` while `.columns` is `[ID]`. Build the schema from the columns that remain.

`TableHDURef.materialize` passes `header=self.header`, the same object. Setting `NAXIS2` to 0 on the materialized table makes the ref report 0 rows while `read_nrows` is 5. Copy the header.

`TensorHDU.chunks` reads `NAXIS` and, for a compressed cube, that is 2 while `ZNAXIS` is 3. `chunks((2,))` then yields `(3, 2, 5)` slabs. The uncompressed cube of shape `(3, 4, 5)` already yields `(2, 4, 5)` and `(1, 4, 5)`. Use the axis count `to_tensor()` uses. A file-backed 7-element vector raises `SubsetReader requires at least 2D image HDU`. The in-memory HDU of that vector yields `[0, 1, 2]`, `[3, 4, 5]`, and `[6]`. Take the in-memory path for a 1-d image.

`dtype_str`, `repr`, and `HDUList.info` report the `BITPIX` storage kind. A `BLANK` image whose pixels are float32 `[1, 2, 3, NaN]` is labeled int16. `BSCALE 2.5` pixels `[[12.5, 15], [17.5, 20]]` are labeled int16. uint16 `[[0, 1], [65535, 2]]` is labeled int16. int8 `[[-128, -1], [0, 127]]` is labeled uint8. Report the dtype of `to_tensor()`.

## 20. The arith, cache, and compress commands

`arith` subtracts in float64. int64 pixels `9007199254740993` and `-9007199254740993` minus float64 `±9007199254740992` write `0`. The exact differences are `1` and `-1`. The neighboring values `9007199254740991 - 9007199254740992` and `9007199254740994 - 9007199254740992` already write `-1` and `2`. When both sides are integers, add and subtract in that integer width. Use float64 only when a value is fractional.

`cache verify` of the plain file exits 4: `DATASUM mismatch (header 786448, data sums to 4278976528)`. The gzip of that file exits 0 and prints `OK`. Decompress, then run the same datasum check. A cache entry whose bytes are the text `not fits content!!!!!!!` also exits 0 and prints `OK`. That entry must fail.

`cache prune --max-bytes nope` exits 5 and prints a `ValueError` traceback (`could not convert string to float: 'NOPE'`). `--older-than bogus` exits 2 with `--older-than: cannot parse 'bogus'`. Catch the size parse and exit 2 with a usage line.

`compress src.fits !cbang.fits` exits 0 and writes a file named `!cbang.fits`. `decompress src.fits !dbang.fits` writes `!dbang.fits`. `arith` with `-o !abang.fits` exits 3. Reject a destination that starts with `!` on compress and decompress too.

`tests-other-07` was read and has no defect. The uint64 edges, the where filters, the big-endian uint16 `[0, 1, 2]`, and compressed `u1`/`u2`/`u4` come back as written. `TZERO`/`BZERO` for those uint64 writes is `9223372036854775808`.

## 21. Names, where-literals, and the standard check

A table written as `COL2=[10, 20, 30]` and `B=[1, 2, 3]`, after `TTYPE2` is set to `COL2`, is named `['COL2', 'COL2']` and `table.read` returns only `[10, 20, 30]`. Give the second column a name that is not already used, and return both columns.

`parse_where_expression("CODE == __tf_where_lit0__ AND NAME == 'hi'")` compares `CODE` to `'hi'`, and `table.read` returns that row. `parse_where_expression("A == __tf_where_lit0__")` raises `IndexError`. Bind each placeholder to its own literal. A missing literal must be a parse error.

`check_standard` on a primary, an IMAGE with `GCOUNT=-1`, and a following IMAGE reports non-zero data fill and 8628 extraneous bytes. Those bytes are the first extension's pixels and the next HDU. Report `GCOUNT=-1` and keep walking. A one-column table with `TFORM1='1Jjunk'` and `NAXIS1=4` returns no issues. Reject a `TFORM` with trailing junk. `GCOUNT=1` on the same bytes already returns no issues.

## 22. read, stage, and a file URL

`read("vault:img.fits")` returns the localized image of nines (sum 144) on the first call and the local file named `vault:img.fits` (sum 16) on the second and third. The second call must return the same image as the first. Do not let the localized path become the cache key for the original URI.

`read(image, hdu="auto", row_slice=slice(0, 1))`, `read(image, hdu=None, row_slice=slice(1, 3))`, and `read(image, hdu="auto", row_slice=slice(5, 5))` each return the whole 4×4 image (sum 120). `read(image, row_slice=slice(0, 1))` already raises `ValueError` because `row_slice` selects table rows. `hdu="auto"` and `hdu=None` must raise that same error on an image.

`stage("file://" + directory)` copies the one FITS file inside it. `stage("file://localhost" + directory)` raises `FileNotFoundError` for a path ending in `localhost/tmp/.../dir`. `stage("FILE://" + directory)` raises `IsADirectoryError`. Treat `localhost` and any case of `file` as the local directory, and stage the FITS file inside it.

## 23. convert, cutout, diff, and header text

`convert` of a variable-length column stored as `1PI` with `TSCAL=2` and `TZERO=10` reads back `[[34, 38], [42], [46, 50, 54]]`. The source values are `[[12, 14], [16], [18, 20, 22]]`. The output keeps `TSCAL` and `TZERO`, so the physical values are scaled again. Write `TSCAL=1` and `TZERO=0` when the stored numbers are already physical.

`cutout` of float32 `[[1, 2], [3, 4]]` with `BSCALE=2` and `BZERO=10` reads back `[[34, 38], [42, 46]]`. The source values are `[[12, 14], [16, 18]]`. A one-pixel box reads `38` and the section `[2:2,2:2]` reads `46`. Clear `BSCALE` and `BZERO` on the cutout, or store the raw codes.

`diff` of `FLAG = T` against `FLAG = 1` exits 0 and prints nothing. `diff` of integer `EXPTIME = 30` against real `EXPTIME = 30.` does the same. Print both cards and exit non-zero. The integer and the real are the same number. The cards are not the same text, and `T` is not the integer `1`.

`header` text prints `OBJECT = '123'` as unquoted `123`, `EXTNAME = 'T'` as logical `T`, `NOTE = 'nan'` as unquoted `nan`, and `OBSERVER = 'O''Brien'` as `'O'Brien'`. `HIERARCH ESO DET DIT = 2.5` prints as `ESO DET DIT= 2.5`. Quote strings, escape an embedded quote as `''`, and keep the `HIERARCH` keyword.

`src-table-engine-01` was read and has no defect. Unsigned `TZERO`, `TSCAL`, `TNULL`, and ASCII tables matched across `auto`, `cpp`, and `torch`.

## 24. Random groups, file URLs, and a header insert

Random groups with `BITPIX=64`, `BSCALE=1`, and `BZERO=9223372036854775808` return one float64 for physical pixels `9223372036854775807`, `9223372036854775808`, and `9223372036854775809`. The same cards on an image return three distinct uint64 values. `BITPIX=16` with `BZERO=32768` returns float32 from groups and uint16 from the image. Read groups with the same dtype the image path uses.

`BITPIX=16` random groups with `BLANK=T` return NaN where the stored pixel is 1. The image with that card returns 1.0. `BLANK=T` is not a blank code. Ignore a logical blank, which the image path already does.

`torchfits.read("file:///tmp/audit-u16-groups.fits")` raises `FileNotFoundError` for a file that is on disk. `HDUList.fromfile("file:///tmp/audit-blankt-image.fits")` raises `FITSFileNotFoundError` while `torchfits.read` of that URL returns the image. Resolve `file://` before the existence check.

`HDUList.validate()` returns true for a `GroupsHDU` after its source file is deleted. The following data read raises `FileNotFoundError`. Validate must notice the file is gone.

`Header.insert(-1, ("HISTORY", ["x", "y"]))` on cards A, B, C stores `HISTORY y`, A, B, `HISTORY x`, C. Insert the two lines in order, `x` then `y`, at the requested position. A single string already lands between B and C.

## 25. The fast header parser and a short HTTP range

A continued string `SVALUE='This is a long string value &'` plus `CONTINUE 'extending& '` plus `CONTINUE ' over 3 lines.'` must be `'This is a long string value extending over 3 lines.'`. `read_header` and `read()` keep the ampersand. `read_keys` already drops it. Drop the continuation ampersand in the fast parser too.

`CPLXD=(1.0D0, -2.5D-1)` must be `complex(1.0, -0.25)`. It stays the string `'(1.0D0, -2.5D-1)'`. The same pair with an E exponent is already complex. Parse a D exponent inside a complex pair.

`HIERARCH TELESCOP X = 1.5` makes `read_header` return the string `'1.5'`. `read_keys` returns the float `1.5`. Parse that value as a float. `HIERARCH FOO=(1.0, 2.0)` makes `read(return_header=True)` return the string `'(1.0, 2.0)'` while `read_header` returns `complex(1, 2)`. Both paths must return the complex value.

A card with a column-1 space, `' BSCALE = 99.0'`, before a real `BSCALE=2.0`, makes `read_header` return `99.0`. `read_keys` returns `2.0`. A card that does not start in column 1 is not a keyword. A second real `BSCALE=99.0` after `BSCALE=2.0` makes `read(return_header=True)` return `99.0` while `read_header` and `read_keys` return `2.0`. Keep the first value on every path. `BSCALE=+inf` makes `read_header` return infinity. `read_keys` returns the token `'+inf'`. Leave that token as text.

`http_read_range` of `bytes=0-99`, answered with HTTP 206, `Content-Range: bytes 0-99/1000`, and a 10-byte body, returns those 10 bytes. Raise when the body is shorter than the range. `http_open_keepalive('http://127.0.0.1:99999/x.fits')` raises `ValueError: Port out of range 0-65535` from the URL parser. Turn that into the same class of error `http_open` already raises for a bad URL.

`to_arrow({'name': ['a', 'b']}, vla_policy='drop')` returns a table with no columns. A list of strings is not a variable-length FITS cell. Keep column `name`. `vla_policy='list'` already does.

## 26. A test that locks the primary-header label

`tests/test_data_collate_nested.py` expects labels `[0, 1, 0, 1]` from `FitsSpectrumDataset(hdu=["B", "R"], label_key="CLS")` when those `CLS` values are only on the primary header. HDU B has no `CLS`, and `FitsSpectrumDataset(hdu=1)` raises `KeywordNotFoundError`. With B `CLS` values `[10, 11, 12, 13]`, the named dataset still returns `[0, 1, 0, 1]` and `hdu=1` returns `[10, 11, 12, 13]`. Change the expected labels to the selected HDU's `CLS` when that read is fixed. Do not keep asserting the primary values.

These test slices were read and have no locked-in wrong number: `tests-table-01`, `tests-table-02`, `tests-table-03`, `tests-read-01`, `tests-hdu-01`, `tests-header-01`, `tests-image-01`, `tests-write-01`, `tests-compress-01`, `tests-transforms-01`, `tests-other-03`, `tests-other-06`, `tests-tile-01`, `tests-http-01`, `tests-where-01`, `tests-public-01`, `tests-cpp-01`, `tests-core-01`, `tests-remote-01`, `tests-decoded-01`, `tests-release-01`, `tests-other-01`, and `tests-other-05`. The MegaCam HDU 1 reads match `raw + BZERO`. The transform tests do not expect the float32 stretch overflow. `tests-table-02` matches the extension on the Fermi and UTC timestamps, `TDIM`, uint16 `TNULL` 32767, signed-byte `TZERO` -128, and the scale `10 + 0.5 * raw`.

## 27. The integer image oracle drops BLANK

`tests/test_fuzz_images.py` accepts `stored + BZERO` when `BSCALE` is 1. A stored int16 `5` with `BZERO 32768` and `BLANK 5` reads back as uint16 `32773`, and the oracle accepts that sum. Astropy reads that pixel as NaN. The same file with `BZERO 0` is NaN in torchfits too. The int32 case (`BZERO 2**31`) accepts `2147483653`. The int64 case (`BZERO 2**63`) accepts `9223372036854775813`. `BSCALE 2` stays on the float path and keeps the NaN. Apply `BLANK` before the unsigned offset, and change the oracle so a stored pixel equal to `BLANK` is not a count.

## 28. The stub test accepts a pair for a triple

`read_header_dict` of a 3×4 float image returns eight `(keyword, value, comment)` triples of strings. The first is `('SIMPLE', 'T', 'file does conform to FITS standard')`. `test_declared_return_types_are_accurate` still accepts the declared `list[tuple[str, Any]]`, which is a pair, because the predicate only checks that each item is a tuple. Declare `list[tuple[str, str, str]]` and check that each card has three strings.

## 29. stats and AffineTransform drop a blank and a low bit

`stats` on `BITPIX 16`, `BZERO 32768`, `BLANK 0`, stored `[-32768, -32767, 0, 32767]`, prints `nbad 0`, dtype uint16, and mean `24576.0`. The stored `0` is undefined and is counted as pixel `32768`. The uint32 case (`BZERO 2147483648`, `BLANK 0`) prints mean `1610612736.0` and counts stored `0` as `2147483648`. The int8 case (`BZERO -128`, `BLANK 0`, stored `[0, 127, 128, 255]`) prints `nbad 0` and min `-128`. Count the blank pixel as bad and leave it out of the mean.

`AffineTransform scale=1 offset=0` on int32 `[[16777217, -16777217], [3, -3]]` writes float32 `[[16777216, -16777216], [3, -3]]`. Do the identity scale in a dtype that holds those integers. The same transform on the uint16 blank image writes `[0, 1, 32768, 65535]` and the output header has neither `BLANK` nor `BZERO`. Keep the blank pixel undefined.

`cmds_setkey.py`, `cmds_table.py`, `cmds_verify.py`, `common.py`, and `main.py` had no defect.

## 30. Sources: URLs, cache keys, and sidecars

Strip whitespace before the scheme check. `open_source(" https://example.com/a.fits")` raises `UnsupportedURLSchemeError` for scheme `https`. A supported scheme with a leading space must be that URL, not an unknown scheme.

`canonical_cache_key` must not treat `file=a%20b` as `file=a+b`, and a signature query is part of the object. `ensure()` of `X-Amz-Signature=sig2` returns `AAAAAAAA` from the `sig1` body with `fetched False`. The second URL must be fetched.

`FileSource` must decode a `file://` path. `Path('my file.fits').as_uri()` keeps `%20`, and `read_range(0, 8)` raises `FileNotFoundError` while the file exists. `file://localhost` plus an absolute path resolves under the working directory as `localhost/<absolute>`. `file://not-a-host` plus that path resolves as `not-a-host/<absolute>`. `file:` plus an absolute path resolves as `file:<absolute>`. `localhost` and `file:/abs` are the local absolute path. A host that is not local must not be opened under the working directory.

Do not follow a symlink when writing the `.meta` sidecar. `FileSource.download`, `HttpSource.download`, and `ObjectStoreSource.download` replace the symlink target. The original text (`FS-ORIGINAL`, the HTTP victim, `OBJ-ORIGINAL`) must stay.

Parse `Content-Length` as ASCII digits. A 200 and a HEAD whose length is the latin-1 byte `0xB2` raise `ValueError: invalid literal for int() with base 10: '²'`. Reject that header.

An HTTP 202 is not a payload. `HttpSource.download` of a 202 whose body is a 5760-byte FITS file returns it with `framed True`, and `ensure()` caches it. Do not cache that body.

An `s3://` URL with userinfo must not use `user:secret@bucket` as the bucket name, and the secret must not appear in the `OSError` or the cache key. `s3://bucket/data.fits?versionId=7` must pass the version id to `get`. The download writes `b'LATE'` and calls `get` on `data.fits` with `{'range': (0, 33554432)}` and no version id.

Match status codes as tokens. `_map_error(RuntimeError('read failed at offset 4012'), ...)` returns `SourceAuthError` because `4012` contains `401`. `_map_error(RuntimeError('short body, got 1500 bytes'), ...)` returns `TransientFetchError`. An offset is not an auth failure. `read_range(50, 10)` returns `b''` when `get_range` raises `Requested range 50-60 is not valid`. Raise.

After `VOSPACE_CERTFILE` changes from `old-cert` to `new-cert`, `_client()` must use the new cert. It returns the same client, still on `old-cert`. `VosSource.read_range(100, 10)` returns `b'AA'` for `bytes=100-109`. A short body must raise. `stat()` on a node whose length is `'-1'` returns `SourceVersion(size=-1, tag='abc')`. A negative length is not a size.

`root-01` was read and has no defect. The repo configs name paths and commands that exist.

## 31. Two dataset rows in the data API page

`docs/api-data.md` says `FitsMultiBandDataset` `mmap` defaults to `"auto"`. The constructor default is `True`. Change the table to `True`.

The same page says `ivar_hdu` and `mask_hdu` accept one shared HDU. `FitsSpectrumDataset(hdu=["B", "R"], ivar_hdu="IVAR")` raises `ValueError: ivar_hdu must match hdu arity`. The same call with `mask_hdu="MASK"` constructs. Either accept one shared `ivar_hdu` the way `mask_hdu` does, or say `ivar_hdu` needs one entry per arm.

`tests-cache-01` and `tests-remote-02` were read and have no defect. A same-second rewrite is not the expected cache result. A 2880-byte partial resumes with `Range: bytes=2880-`.

## 32. Performance numbers and a reversed Parquet call

`docs/performance.md` states RSS figures that are not in `src/` or `scripts`: a 7.2 GB table at 0.2–0.3 GB, a where-scan at 0.26 GB, a lazy table at about 9 MB instead of 89–162 MB, warm epochs at 55 ms and 3.4 GiB/s, and a 2^31-row stream peaking at 0.3 GB. The scale test builds a sparse 600000000-row table and scans the last two rows. It records no RSS, and the module expects up to about 2.5 GB for that file as a whole. Drop those figures or cite a measurement that is in the repo.

The same page calls the `read_torch(where=)` window about 64 MB for a 1-byte column of 2100000000 rows. The step is 4194304 rows, which is 4 MiB. Say 4 MiB.

`docs/python-workflows.md` says `torchfits.table.write_parquet("huge_catalog.parquet", "huge_catalog.fits")` converts Parquet to FITS without loading the Parquet file. That call reads the FITS path and writes a Parquet file (magic `PAR1`). Passing the Parquet path as the data argument raises `FITSFormatError` because it is opened as FITS. Delete that line. The batch loop already under it is the Parquet-to-FITS recipe.

## 33. The vendor warning after a patch applies

`extern/vendor.sh` applies every `cfitsio-4.7.0-*.patch`, then warns if any other patch file remains. With `cfitsio-4.7.0-mark.patch` and `cfitsio-4.6.2-other.patch`, the 4.7.0 patch is applied (`imcompress.c` ends with `/* patched */`) and the script still prints that `cfitsio-4.7.0` has no matching patch and that `extern/cfitsio` is NOT patched. Exit 0. Say that the other-version patches were skipped. Say the tree is not patched only when no matching patch was applied.

## 34. CLI flag rows

`docs/cli.md` says `-e` is on every subcommand except `diff` and shows `-e 1,2`. `cache ls -e 0` exits 2 with `unrecognized arguments: -e`. `cutout -e 0,1` exits 2 with `invalid int value: '0,1'`. `transform` and `convert` do the same. Say which commands take `-e`, and that a comma list is not an int.

The `-o` row calls that flag an alias of a positional OUTPUT on `setkey`. `setkey a.fits b.fits -k OBSERVER --value Hubble` exits 0 and writes `OBSERVER=Hubble` into both files. Help says `-o` is optional and the default is in place. The `--out-dir` row says the flag is required for multi-input batches on `setkey`. That same command has no `--out-dir`. Say `setkey` edits inputs in place.

`docs/compatibility.md` says a hard-link OUTPUT is refused with exit 2. `setkey hl_in.fits -o hl_out.fits` exits 0 and stores the keyword in the shared file. `copy` of a hard-link pair exits 2. Make `setkey` refuse the link the way `copy` does, or say `setkey` writes through it.

`tests-vendor-01` and `tests-cfitsio-01` were read and have no defect. The vendor tests match `extern/vendor.sh`. Integer tiles, `ZDITHER0`, and quantization agree with the written values.

## 35. The patched status code

`extern/patches/UPSTREAM.md` says a failed open returns `BAD_NAXES` (212). `fitsio.h` defines `BAD_NAXIS` as 212 and `BAD_NAXES` as 213. The patch returns `BAD_NAXES`. Change the parenthetical to 213.

`tests-other-02`, `tests-other-04`, `tests-cli-01`, `tests-docs-01`, and `extern-patches-02` were read and have no defect. The CLI arith tests do not expect `9007199254740993 - 9007199254740992` to be 0. The second patch set applies.

## 36. Integer scaling goes through float64

`update_rows`, `append_rows`, and `insert_rows` of `2**62 - 1` into a `1K` column with `TSCAL` `0.5` raise `ValueError` and leave `[0.0, 0.0, 0.0]`. The exact stored code is `(2**62 - 1) / 0.5` = `9223372036854775806`, which fits in int64. The check in `_check_numeric_coercion` casts the value to float64 first. `2**62 - 1` rounds to `2**62`, division by `0.5` lands on `2**63`, and the `K` window treats `2**63` as out of range.

`replace_column` of the same value does not raise. It reads back `-2**62`. `_physical_to_stored_column` does the same float64 division, then compares with `stored > info.max`. float64 cannot tell `2**63` from `2**63 - 1`, so the comparison passes, and `astype(int64)` of `2**63` wraps to `-2**63`. Times `0.5`, that is `-2**62`. `replace_column` of `2**62` (stored code `2**63`, which does not fit) writes the same `-2**62` and emits `RuntimeWarning: invalid value encountered in cast`. The file is already changed.

Compute `(value - TZERO) / TSCAL` in integer arithmetic when the result is an integer. Accept `2**62 - 1` and write stored code `9223372036854775806`, which reads back as `2**62 - 1`. Refuse `2**62` from `replace_column` before writing, the way the other three calls already refuse it.

## 37. A scaled null is not a NaN, and the stored sentinel is 0

`docs/api-tables.md` says a scaled column's `TNULL` cells read as NaN. `table.read` of stored `[1, -999, 3]` with `TFORM` `J`, `TSCAL` `0.01`, and `TNULL` `-999` returns `[0.01, None, 0.03]` on `auto`, `cpp`, and `torch`, and the middle cell is null. `read_torch` returns `[0.01, nan, 0.03]`. A column that actually contains NaN returns `nan` with `is_null` false. Say `table.read` returns a null and `read_torch` returns NaN.

`TNullToNan` expects stored codes. `from_header` calls `column_null_sentinel_map`, which returns the decoded sentinel. On `TFORM` `I`, `TZERO` `32768`, `TNULL` `-32768` the factory's nulls are `{'A': 0}`. Stored codes `[-32768, 0, 1, 100]` become `[-32768.0, nan, 1.0, 100.0]`. Comparing those codes with the header `TNULL` `-32768` gives `[nan, 0.0, 1.0, 100.0]`. Use `column_tnull_map` in `from_header`, and drop the comment that says the tensors are already decoded.

## 38. The proxy zscale row drops 1.4826

`docs/api-transforms.md` gives

`z1 = median - (MAD × 1.4826) / contrast`

and the parameter table says `"proxy"` is `median ± MAD/contrast`. On a 64 by 64 `N(0, 1)` field, `zscale_limits(algorithm="proxy")` returns `z1` `-4.065409183502197`, which equals median minus `(1.4826 × MAD) / 0.25`. Median minus `MAD / 0.25` is `-2.753726005554199`. The code does `estimate_background`'s `std` (MAD times 1.4826) divided by contrast. The formula is the one that matches. Change the table cell, and the same phrase in the `zscale_limits` docstring, to `median ± (1.4826 × MAD) / contrast`.

## 39. Two examples center or clip the wrong samples

`examples/example_megapipe_cutout_collage.py` subtracts 1 from `X_IMAGE` and then takes `int`. `X_IMAGE` `51.6` is inside 0-based pixel 51 (SExtractor centers pixel 1 at 1.0). `int(50.6)` is 50. The 64-pixel stamp is centered on `(50, 79)`, and `read_subset` puts the source at offset `(33, 33)`. The center pixel is 0. `X_IMAGE` `51.2` truncates onto the right pixel. Round the 0-based coordinate with `floor(x + 0.5)` so `51.6` centers on pixel 51 and the stamp center is the source.

`examples/example_time_series.py` plants a transit of depth `0.02` on noise `0.001` (96 samples) and 10 spikes of `0.015` to `0.03`. `AsymmetricSigmaClip(n_low=3, n_high=3)` replaces values outside median ± 3 times the MAD-derived std. The transit is about 20 of those std below the continuum, so all 96 in-transit samples are clipped, plus the 10 spikes and 2 other samples. The example prints `108` as outlier spikes. The cleaned minimum is `0.9969`, and the cleaned in-transit minimum is `0.99995`. The transit is gone. Set `n_low` above that depth (greater than 20) and keep `n_high=3`, which still catches the spikes. The in-transit samples must stay near `0.98` and must not be in the clipped count.

## 40. Hyphen headings and a version substring

`scripts/release_notes.py` matches `## [version]` only when the date is separated by an em dash. `docs/changelog.md` headings before 1.0 use a hyphen: `## [0.9.1] - 2026-07-14`. `extract(..., "0.9.1")` raises `SystemExit` even though that section starts with `### Fixed`. The same happens for `0.9.0`, `0.7.0`, and `0.6.0`. A prerelease falls through to `## Unreleased`: `extract(..., "0.5.0b4")` returns label `Unreleased` and a body starting with `### Performance`, while the `0.5.0b4` section starts with `### Changed`. `0.6.0b2` does the same. Accept a hyphen and an en dash as well as the em dash. `extract(..., "0.9.1")` must return the `### Fixed` section, and `extract(..., "0.5.0b4")` must return the `### Changed` section.

`scripts/check_release_rc.py` masks a version with `str.replace`. The rc file `version = "1.2.0rc1"\n# series 1.2.0 notes\n` becomes `version = "<VERSION>"\n# series 1.2.0 notes\n`. The stable file `version = "1.2.0"\n# series 1.2.0 notes\n` becomes `version = "<VERSION>"\n# series <VERSION> notes\n`, because `1.2.0` is also inside the comment. `validate_source_tree("v1.2.0rc1")` then raises `ValueError: non-version content changed after v1.2.0rc1: pyproject.toml`. Mask both the rc token and the stable token on both sides, longest first, and only as a whole token so `1.2.0` does not match inside `1.2.0rc1`. Those two files must compare equal. A dependency line that actually changes must still raise.

## 41. A template comment drops the column-9 space

`tests/test_cli_setkey_template.py` says the template is applied as CFITSIO applies it, then requires the cards `COMMENT first`, `HISTORY second`, and `COMMENT third` for the lines `COMMENT  first`, `HISTORY  second`, and `COMMENT  third`. `setkey --template` stores those stripped cards. CFITSIO `ffgthd` keeps the second space: `COMMENT  first`, `HISTORY  second`, `COMMENT  third`. The blank-keyword line `        OBJECT NGC1` matches both.

`_read_template` takes `text[8:].strip()`. Column 9 is a space, and `strip` removes it. The keyword field is the first 8 characters (`COMMENT `), so the text starts at column 9. Keep `line[8:].rstrip()`, the way the blank-keyword branch already does. Change the test to require the two-space cards.

## 42. The sdist checker misses a library and a nested git directory

The published `torchfits-1.4.0.tar.gz` passes `validate_release_sdist.py`. These extra members do not.

`extern/cfitsio/libcfitsio.so.10` is accepted. The same member named `libcfitsio.so` is rejected. `PurePosixPath.suffix` of the soname is `.10`, and `.so` is checked only as the last suffix. Reject a member when any suffix is `.so`, `.dylib`, `.dll`, `.pyd`, `.pyc`, or `.pyo`.

`extern/cfitsio/.git/HEAD` is accepted. `torchfits-1.4.0/.git/HEAD` is rejected. `.git` is checked only as the first directory under the sdist root. Reject a member when any path component is in `FORBIDDEN_ROOTS`.

`torchfits-1.4.0/src/link` with target `../README.md` resolves to `torchfits-1.4.0/README.md`, a regular member, and `validate()` rejects it as an unsafe link. `_safe_path` rejects `..` before `_link_target` resolves it. The same link with target `torchfits/__init__.py` is accepted. Resolve `..` first. Keep rejecting a link that leaves the root (`../../escape`). Accept one that stays inside and names a member.

## 43. The wheel checker reads one torch line and one library prefix

The six published 1.4.0 wheels pass `validate_release_wheels.py`. These METADATA and native-member edits do not get caught.

`_torch_requirement` returns the first `Requires-Dist` named torch that has no marker. A matrix with `torch>=2.12` plus a second line `torch<2.16`, `torch==2.12.0`, or `torch<2.16; python_version >= "3.11"` is accepted. One line `torch>=2.12,<2.16` is rejected with `torch requirement is '>=2.12,<2.16', not >=2.12 with no upper bound`. Read every torch requirement. A second requirement that pins torch or adds an upper bound must be rejected the way the single capped line is.

`Name: not-torchfits` is accepted when the filename and `Version` are still torchfits 1.4.0. Require `Name` to be `torchfits`, as the sdist checker requires it in `PKG-INFO`.

`LIBTORCH_NAMES` matches `libtorch_cpu` and misses `libtorch_global_deps.so` and `libc10d.so`. A native member containing either name is accepted. The same member containing `libtorch_cpu.so` is rejected. Add those two names. `libtorchfits_core` must still pass.

## 44. The wheel-matrix script splits a path and overrides every interpreter

The header of `verify_wheel_matrix.sh` says `--python` overrides the interpreter a cp312-abi3 wheel is tested on. `--python 3.13` also prints `fresh venv py3.13` for the cp311 wheel. That tag cannot install on 3.13, so the cell fails and the script exits 123. Without the flag the cp311 cell uses 3.11 and the abi3 cell uses 3.12. Apply `--python` only to an abi3 wheel.

Each cell is `"$wheel $torch_minor"` fed to `xargs -n2`. A wheel in a directory named `my wheels` is split into the tags `my` and `2.12`. The script exits 123 and does not call uv. The same file in a path without a space is one cell. Pass the wheel path and the torch minor as separate NUL-terminated fields.

`verify_wheel_cuda_canfar.sh` and `verify_wheel_cuda_canfar_incontainer.sh` were read and have no defect.

## What this list does not cover

All 99 slices are recorded. A slice whose notes say `found: none` is not repeated here. `docs/api.md` shows `cutouts_per_file=500` for a survey mosaic. The constructor default is 100, and `docs/api-data.md` already says so. That call is an example, not a wrong default.
