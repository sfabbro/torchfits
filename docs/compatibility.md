# Environment & Platform Compatibility

Supported Python versions, PyTorch versions, CUDA flavors, and operating systems for **torchfits**.

Supported FITS structures and conventions are listed under [FITS format coverage](#fits-format-coverage) below.

---

## Supported Environments

| Component | Prebuilt Wheels | Source Builds |
|---|---|---|
| **Python** | **3.11** (`cp311` wheel), **3.12–3.15** (one `cp312-abi3` wheel) | **3.11+** |
| **PyTorch** | **2.12 or newer** (`torch>=2.12`, no upper bound) | Same; the build needs no PyTorch |
| **Hardware & CUDA** | **CPU**, **any CUDA build of a supported PyTorch**, **Apple Silicon MPS** | All PyTorch-supported compute devices |
| **Operating Systems** | **Linux** (`x86_64` with SSSE3, `aarch64`, glibc 2.28+)<br>**macOS 14+** (`arm64` Apple Silicon) | Linux with glibc 2.28+, macOS 14+; `x86_64` builds require an SSSE3 CPU |
| **Core Libraries** | **NumPy ≥ 2.4.6**, **PyArrow ≥ 26.0.0** | Same |

---

## PyTorch Version Support

The native extension includes and links no libtorch. It decodes FITS data into
its own buffers and hands them to PyTorch through DLPack (zero copy), using
only PyTorch's public Python API. A wheel is therefore not tied to the PyTorch
C++ ABI of any one minor release, and the same wheel works with every PyTorch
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
- **Apple Silicon (MPS):** Native `arm64` wheels for macOS leverage Metal Performance Shaders (`device="mps"`).
- **Graceful Fallback:** CUDA-built environments run seamlessly on CPU-only machines via automatic CPU fallback.
- **MPS dtype handling:** `device="mps"` (and `mps:N`) downcasts `float64 → float32` and `complex128 → complex64` before the host-to-device transfer because MPS has no native 64-bit float/complex. Each downcast emits a `UserWarning` (Python's default filter shows it once per call site): `MPS does not support float64; downcasting to float32 (precision loss)` and `MPS does not support complex128; downcasting to complex64 (precision loss)`. The result keeps its shape and lands on the requested device; CPU and CUDA paths keep 64-bit.
- **Scaled images:** A real `BSCALE`/`BZERO` on BITPIX=8 or 16 is read as float32. The same on BITPIX=32 or 64 is read as float64, so integers above 2^24 are not rounded. `BLANK` on a plain integer image uses that same float dtype so the blank pixel can be NaN. Signed-byte and unsigned integer conventions (`BZERO` of -128, 32768, or 2147483648 with `BSCALE=1`) stay integers. Native `BITPIX=-32` images stay float32. Table `TSCAL`/`TZERO` on real columns is float64.

### Known limitations

- **Windows is unsupported in 1.4; use WSL2.**
- **Python 3.15 on macOS needs PyTorch 2.15+:** PyTorch 2.14's cp315 macOS wheels were built against CPython 3.15.0b3 headers and segfault on the first tensor operation outside the main thread ([pytorch/pytorch#200779](https://github.com/pytorch/pytorch/issues/200779)). torchfits requires `torch>=2.15` there, so `pip` installs a working pair.
- **Runtime env knobs:** every `TORCHFITS_*` variable the library reads, with its default and effect, is listed under [Environment variables](architecture.md#environment-variables). Those knobs are not a stable public API and may change without notice.
- **`KMP_DUPLICATE_LIB_OK`:** importing `torchfits` runs `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` before PyTorch loads. macOS otherwise aborts when PyTorch's `libomp` and a second OpenMP runtime (Homebrew or conda) are both mapped. An existing value is left alone. See [Install](install.md) if you import `torch` first.
- **CFITSIO DNS:** `http`/`https`/`ftp`/`ftps` paths (and CFITSIO's `httpmem://`, `httpfile://`, `root://`, `gsiftp://` and similar driver variants) are classified at guard time: any address that is not globally routable (private, loopback, link-local, shared `100.64.0.0/10`, reserved) is blocked, and a numeric host must be canonical dotted-decimal IPv4 (`0177.0.0.1`, `127.1` or `2130706433` are refused because resolvers disagree on them). Python fetches (`http_open`) dial the addresses from that lookup, or, when `http_proxy`/`https_proxy` applies, connect to the proxy, which resolves the (still guarded) target itself. A URL that CFITSIO opens itself is only checked then; the driver re-resolves the host afterwards (residual TOCTOU, DNS rebinding). CFITSIO follows an `http` 301/302 redirect only when it stays on the same host; a redirect to another host fails the open instead of reaching an unchecked target (libcurl `https` opens never follow redirects). Pinning those connections would need a custom CFITSIO driver and is not implemented.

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
| Images, every `BITPIX` (8, 16, 32, 64, -32, -64), 1-D to N-D | Supported | Read and written as tensors in `(NAXISn, ..., NAXIS1)` order | `test_dataview_dtype_parity.py::test_dataview_dtype_matches_read`<br>`test_image_writer.py::test_every_dtype_matches_write`<br>`test_core_library.py::test_shape_and_image_info_state_their_axis_order` |
| Scaled images (`BSCALE` / `BZERO`, `BLANK`) | Supported | Physical values by default, stored integers with `raw_scale=True`; writes go through the inverse scaling | `test_core_library.py::test_scaled_image_metadata_round_trips`<br>`test_write_subset.py::test_scaled_image_inverse_scaling_and_blank`<br>`test_write_header_conformance.py::test_blank_kept_on_integer_images` |
| Unsigned and signed-byte conventions (`uint16`/`uint32`/`uint64`, `int8`) | Supported | Images and table columns, including the `BZERO`/`TZERO` = 2^63 `uint64` convention | `test_uint64_convention.py::test_image_roundtrip`<br>`test_uint64_convention.py::test_table_roundtrip`<br>`test_table_signed_byte.py::test_int8_column_roundtrip`<br>`test_write_header_conformance.py::test_int8_header_bzero_does_not_override_signed_byte_convention` |
| Tile-compressed images (RICE, GZIP_1/2, HCOMPRESS, PLIO, BZIP2) | Supported | Read and written with fpack's controls (tile shape, quantization, dither, `-i2f`); tiles coded on all cores | `test_tile_parallel.py::test_parallel_read_matches_serial`<br>`test_tile_parallel.py::test_parallel_write_is_byte_identical`<br>`test_compress_fpack_controls.py::test_tile_shape_sets_ztile_and_round_trips`<br>`test_compress_fpack_controls.py::test_hcompress_tile_shape`<br>`test_write_plio_unsigned.py::test_uint16_plio_roundtrip` |
| Quantized float compression (`ZQUANTIZ`, `ZDITHER0`) | Supported | `SUBTRACTIVE_DITHER_1/2`, `NO_DITHER`, fixed seeds give byte-identical files; NaN pixels kept | `test_tile_parallel.py::test_parallel_write_quantization_controls`<br>`test_compress_fpack_controls.py::test_default_gzip_float_stays_lossless`<br>`test_compress_float_nan.py::test_nan_survives_quantized_compression` |
| Streaming image writer (out-of-core mosaics and cubes) | Supported | `torchfits.image.writer()`: sections in any order (uncompressed) or tile-row bands (compressed), checksums, atomic publish | `test_image_writer.py::test_row_bands_match_write_byte_for_byte`<br>`test_image_writer.py::test_boxes_in_any_order`<br>`test_image_writer.py::test_checksum_and_header_cards`<br>`test_image_writer.py::test_nothing_is_published_before_close` |
| In-place image section updates | Supported | `write_subset()` on uncompressed images: inverse scaling, checksum refresh, `atomic=True` for a published copy | `test_write_subset.py::test_box_update_matches_rewrite`<br>`test_write_subset.py::test_checksums_stay_valid_without_full_recompute`<br>`test_write_subset.py::test_atomic_copy_on_write` |
| Random groups (`GROUPS = T`, UVFITS) | Supported | `read(path, hdu=0)` returns `RandomGroups`; `open()`, `read_shape()`, `read_hdu_type()` and `torchfits info` describe it; `write()` writes a `RandomGroups` (or an opened UVFITS `HDUList`) that passes fitsverify. See [Random groups](api-core-io.md#random-groups) | `test_random_groups.py::test_read_returns_random_groups`<br>`test_random_groups.py::test_scaled_integer_groups_and_blank`<br>`test_random_groups.py::test_open_lists_a_groups_hdu`<br>`test_random_groups.py::test_write_round_trips_a_read_uvfits`<br>`test_random_groups.py::test_write_an_opened_uvfits_with_its_extensions` |
| Binary tables, every `TFORM` type (`L X B I J K A E D C M`) | Supported | Scalar, vector and N-D (`TDIMn`) cells; scaled columns (`TSCAL`/`TZERO`) and `TNULL` | `test_table_bit_read.py::test_bit_column_roundtrip`<br>`test_table_vla_heap_decode.py::test_logical_cells_and_theap_gap`<br>`test_fits_schema.py::test_complex_tform_schema_and_bignum_repeat`<br>`test_table_tdim_cells.py::test_write_nd_cells_emits_tform_and_tdim`<br>`test_identity_scaled_tnull.py::test_schema_matches_read_for_identity_scaled_tnull` |
| ASCII tables | Supported | Read on every path and written with `table_type="ascii"` (finite scalars only) | `test_cli_convert_fits.py::test_convert_fits_ascii_table`<br>`test_write_header_conformance.py::test_ascii_table_of_finite_scalars_still_writes`<br>`test_cfitsio_backports.py::test_ascii_string_column_ignores_narrower_tdisp` |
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
| Whole-file compression (`.gz`, `.bz2`) | Supported | Read on every path; `.gz` is also written, `.bz2` is read only | `test_gz_header_index.py::test_index_matches_per_call_cfitsio`<br>`test_bz2.py::test_bz2_read_tensor_matches_plain`<br>`test_bz2.py::test_write_rejects_bz2_output_name`<br>`test_table_write_stream.py::test_gzip_target_is_gzip` |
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
  only. `read_torch` scans one row window at a time, natively where it can
  (only the matching rows are gathered), else reading and masking the
  window. The window is 64 MiB of rows, clamped to 65,536-4,194,304 rows,
  so a 1-byte column of 2.1 billion rows is scanned 4 MiB at a time.
- `FitsTableDataset` loads the table at construction; `lazy=True` keeps
  `cache_blocks × block_rows` rows per process (per `DataLoader` worker). With
  4 workers over a 5 M-row table: ~100 MB PSS per worker eager (copy-on-write
  shares the table), ~80 MB lazy.
- `torchfits stats` peaks at about twice the image; `compress` /
  `decompress` hold the decoded image once.
- `mmap=True` reads count mapped file pages in RSS; the kernel reclaims them
  like page cache.

Open descriptors are bounded by `TORCHFITS_MAX_CACHED_FDS` (default 32 raw
descriptors, see [Environment variables](architecture.md#environment-variables))
plus up to 8 cached table readers per thread (two descriptors each).
`clear_all_caches()` closes all of them.

Threads: reads, cutouts, table reads, checksums, file opens and writes run
without the GIL. A write (`write`, `write(compress=...)`, `insert_hdu` /
`replace_hdu`, `table.write`, `append_rows` and the other table mutations,
`table.writer()`) converts its input with the GIL held and releases it for
CFITSIO's create, data write (including tile compression) and close; four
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
| `mmap=` on image reads | `"auto"` | Reads an uncompressed image with one `pread` into the output tensor and converts it in place (byte swap, unsigned offset). Tile-compressed images are decoded from CFITSIO reads and never mapped. `True` maps an uncompressed image and converts while copying; `False` is the same as `"auto"`. |
| `mmap=` on table reads | `"auto"` (on) / `True` | Tables are read by column runs over the mapped file with a parallel byte swap; `mmap=False` reads the projection in parallel tiles instead (for filesystems where mapping is slow). |
| `decode_errors=` | `"strict"` | A byte the encoding cannot decode raises `UnicodeDecodeError` naming the column instead of changing string values silently; `"replace"` / `"ignore"` opt into a lossy decode. |
| `shape_cells=` | `False` (through 1.x) | A `TDIMn` column reads as `(N, prod(cell))`; `shape_cells=True` gives each cell its `TDIM` shape. |
| `apply_fits_nulls=` | `True` | `TNULL` cells read as nulls (Arrow) or NaN (scaled columns), never as the sentinel value. `where=` follows SQL three-valued logic, `NOT (...)` included: a null row is never selected by a negated predicate, so `NOT (A == 1)` and `A != 1` agree (see [How null rows are filtered](api-tables.md#row-filters-where)). |
| `cache_capacity=` (read cache) | `10` results | Repeated reads of the same small HDU are served from memory; entries are dropped when the file changes, and `0` turns the cache off. |
| `TORCHFITS_MAX_CACHED_FDS` | `32` descriptors | Raw descriptors kept open across reads. Unbounded retention starved every other library in the process (measured: 90 reads at `RLIMIT_NOFILE=64` held all 64 descriptors). Up to 8 table readers per thread are cached on top. |
| `TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES` | 64 MiB | Header offsets of visited HDUs (8 bytes each), so reaching HDU *n* of a 10,000-HDU file does not walk *n* - 1 headers again. |
| `where=` window (`read_torch`) | 64 MiB of rows, clamped to 65,536-4,194,304 rows | Bounds peak memory of a filtered read to the matching rows plus one window (4 MiB for a 1-byte column). |

### Threads

| Setting | Default | Why |
|---|---|---|
| `TORCHFITS_NUM_THREADS` | the CPUs the process may use (on Linux the affinity mask and cgroup CPU quota, so a container's share, not its node's), capped at 64 | Sizes the one native pool for column decode, row filters, byte swaps and tile (de)compression; tile coding scales with cores. One pool per process, which CLI `-J` shares instead of multiplying threads; torchfits' datasets cap it in each `DataLoader` worker at that worker's share of the CPUs. |
| CLI `-j` / `--jobs` | `0` = all cores | Intra-file threads for one file at a time. Output does not depend on it (byte-identical compressed files). |
| CLI `-J` / `--file-jobs` | `0` = all cores when 2+ files, else 1 | Files are independent; each worker caps PyTorch to one intra-op thread so the two knobs do not oversubscribe. |

### Datasets, loaders and remote files

| Setting | Default | Why |
|---|---|---|
| `make_loader(prefetch_factor=)` | `2` | PyTorch's own default: two batches per worker in flight. |
| `make_loader(prefetch_depth=)` | `1` | One batch copied to the device ahead of the one in use is enough to overlap the copy with a training step; more only holds more pinned memory. |
| `FitsTableDataset(lazy=True)` `block_rows=` / `cache_blocks=` | `256` / `64` | 16,384 rows cached per process (per worker): ~9 MB on a 2M-row, 8-column table, with sequential access near eager speed. Uniformly random access misses on most rows whatever the block size, so the small block keeps each miss cheap; raise `block_rows` for windowed shuffles (see [lazy tables](api-data.md)). |
| Remote dataset look-ahead | 16 files, 64 once files are small | Per-file latency dominates small files; large files are bandwidth-bound and need fewer in flight. |
| `TORCHFITS_HTTP_RANGE_WORKERS` | `8` | Concurrent ranged GETs per partial read: enough to fill a high-latency link without opening more keep-alive connections per host than servers usually allow. |
| `TORCHFITS_RANGE_CACHE_BYTES` / `_TTL` | 256 MiB / 60 s | Partial-read bytes kept on disk, LRU-evicted; a cached file's version is trusted for a minute before one small request re-validates it. |
| `TORCHFITS_CACHE_MAX_BYTES` | unset (no limit) | The managed cache never evicts unless a budget is set: a silent eviction mid-job would refetch a training set. |
| `TORCHFITS_HTTP_TIMEOUT` / `TORCHFITS_FETCH_RETRIES` | 120 s / 3 | A stalled transfer fails instead of hanging a job; transient failures (dropped connection, 429, 5xx) retry with backoff and resume. |

### Writing

| Setting | Default | Why |
|---|---|---|
| `overwrite=` | `False` | An existing file is never replaced by accident. |
| Atomic publish | always | Every write goes to a temp file renamed into place when complete, so a failure or Ctrl-C never leaves a partial file. |
| `TORCHFITS_FSYNC` | unset | Atomic but not synced: an `fsync` per write costs a disk flush; set it to `1` for durability against power loss. |
| `checksum=` | `False` | `DATASUM` / `CHECKSUM` cost a pass over the data; opt in when the file is archived or shared. |
