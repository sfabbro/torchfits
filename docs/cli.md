# torchfits CLI

After installing `torchfits`, the `torchfits` command line interface lets you
inspect, manipulate, and transform FITS files directly from your shell, with the same native code as the Python library.

Run `torchfits --help` or `torchfits <subcommand> --help` anytime for the complete list of options.
Run `torchfits --version` to print the installed torchfits version.

---

## Quick Tour

```bash
# Inspection & metadata
torchfits info science.fits
torchfits header science.fits -k OBJECT -k 'NAXIS*'
torchfits header *.fits --keyword-table -k OBJECT -k FILTER
torchfits stats science.fits -e 0 -f json
torchfits table catalog.fits -e 1 -n 5
torchfits verify science.fits

# File comparison & copies
torchfits diff file_a.fits file_b.fits
torchfits copy science.fits science_copy.fits

# Transformations & arithmetic
torchfits cutout 'science.fits[101:256,101:256]' cutout.fits
torchfits arith science.fits --op mul --value 2.0 -o doubled.fits
torchfits arith science.fits flat.fits --op div -o calibrated.fits
torchfits transform science.fits --name ArcsinhStretch -o stretched.fits

# Format conversions & previews
torchfits convert catalog.fits catalog.parquet -e 1
torchfits convert catalog.fits bright.parquet -e 1 -w "MAG_G < 18.0" -c RA,DEC,MAG_G
torchfits convert g.fits r.fits i.fits -o rgb.png --to png

# Compression
torchfits compress science.fits science.fits.fz
torchfits decompress science.fits.fz science_decomp.fits

# Header modification
torchfits setkey science.fits -k OBJECT --value "NGC 1234"
torchfits setkey science.fits --rename OLDNAME=NEWNAME

# Remote peeking (HTTP/HTTPS/VOSpace)
torchfits probe https://example.edu/survey/image.fits
```

---

## Global Options & Flags

Shared flags (availability varies by subcommand):

| Flag | Name | Purpose | Default | Available on |
|---|---|---|---|---|
| `-e` | `--hdu` | Target HDU: an index or a comma list (`-e 0`, `-e 1,2`; `-e all` on `setkey`); a repeated index (`-e 0,0`) is a usage error | All HDUs or 0/1 depending on command | a comma list on `info`, `header`, `verify`, `stats`, `table`, `arith`, `setkey`, `probe` and `copy` (local files only), and `compress`/`decompress` (with `--split hdu`); one integer only on `convert` (table HDU), `cutout` and `transform`, where `-e 0,1` is a usage error; not on `diff` or `cache` |
| `-f` | `--format` | Output format: `text`, `json`, or `jsonl` (aliases `--json`, `--jsonl`) | `text` | `info`, `header`, `verify`, `stats`, `table`, `probe`, `compress` (with `-T`) |
| `-o` | `--out` | Output path (alias of the positional `OUTPUT`); on `setkey`, where an edited copy of the single INPUT is written | positional `OUTPUT`; on `setkey`, unset (edit in place) | `convert`, `copy`, `arith`, `cutout`, `compress`, `decompress`, `transform`, `setkey` |
| `--out-dir` | `--out-dir` | Output directory for batch file processing; on `setkey`, where edited copies are written | unset (required for multi-input batches; `setkey` without it edits every INPUT in place) | `copy`, `arith`, `cutout`, `compress`, `decompress`, `transform`, `setkey` |
| `--stdin` | `--stdin` | Read input file paths from standard input (stdin is also read implicitly when no paths are given and stdin is not a terminal) | `False` | `info`, `header`, `verify`, `stats`, `table`, `probe`, `setkey` |
| `-j` | `--jobs` | CPU threads for PyTorch ops (`torch.set_num_threads`) and for torchfits' tile compression/decompression | `0` (all CPU cores) | `stats`, `arith`, `compress`, `decompress`, `transform` |
| `-J` | `--file-jobs` | Parallel worker thread pool across multiple files | `0` (all CPU cores if $\ge 2$ files, else 1) | `verify`, `stats`, `copy`, `arith`, `cutout`, `compress`, `decompress`, `transform`, `setkey` |
| `--progress` | `--progress` | Print `[k/N] INPUT` to stderr as each input finishes (stdout stays machine-readable); `compress` and `verify` also report progress while an input runs (see below). The output files are the same with and without it | off | `verify`, `stats`, `copy`, `arith`, `cutout`, `compress`, `decompress`, `transform`, `setkey`, `cache stage` |

With `--progress`, `compress` and `verify` also print a line to stderr every
second while an input runs:

- `compress`, per image, whatever the codec and `-j`:
  `  INPUT: P% (DONE/TOTAL tiles)`, labelled `INPUT (part k)` from the second
  image on;
- `verify`, per HDU: `  INPUT:HDU: P% (DONE/TOTAL bytes)`.

With `-J` workers there is one such line per input in flight.

### Parallelism & Multi-Core Execution

The CLI provides two orthogonal parallelism knobs:

1. **`-j` / `--jobs` (Intra-file parallelism):** Controls the number of PyTorch internal threads used for tensor computations (`arith`, `transform`) and the number of threads torchfits uses to compress or decompress the tiles of one image (`compress`, `decompress`, and every command that reads a tile-compressed image). This is the setting that applies whenever a single file (or `-J 1`) is processed. The output of `compress` does not depend on it: tiles are encoded concurrently but stored in order, byte-identical to a one-thread run for a fixed `--dither-seed`.
2. **`-J` / `--file-jobs` (Inter-file batch parallelism):** Spawns a thread pool to process multiple independent FITS files concurrently. When batching files with `-J`, each worker automatically sets PyTorch intra-op threads to 1 to prevent CPU oversubscription — under fan-out the `-j` value yields to that cap, because `-J` alone already occupies the cores. Tile compression is not capped per worker: all workers share torchfits' single native thread pool (at most `-j` threads), so it cannot oversubscribe.

So `-j 8 one.fits out.fits` runs with 8 intra-op threads, while `-j 8 -J 4 a.fits b.fits c.fits d.fits --out-dir out/` runs 4 workers of 1 thread each.

### Performance: Shell CLI vs Python API

Importing PyTorch can take longer than the whole job of a typical
`fpack`-style command. Only `arith`, `transform` and `convert --to png`
import it; every other command (`info`, `header`, `probe`, `verify`,
`table`, `copy`, `setkey`, `diff`, `stats`, `cutout`, `compress`,
`decompress`, `cache`, and `convert` to FITS, Parquet, CSV/TSV, Arrow or
VOTable) starts without it. Their pixels move as NumPy arrays over the same
decoded buffers, and the tile codecs run natively, so the files they write
are byte-identical to what a tensor round trip produces. Batch many files
into one command (`-J`) rather than one command per file, and use the
in-process Python API ([Python workflows](python-workflows.md)) inside
loops such as dataset iterators.

### Output files {#output-files}

A command that writes a file replaces one that has this name already, without a
question: `copy`, `cutout`, `convert`, `arith`, `transform`, `compress` and `decompress`
do that, and those with `--out-dir` do it for each file. The new file takes the place of
the old one when it is complete, so a command that fails or is interrupted leaves the old
one as it was. In a script that must not replace anything, test for the file first:
`[ -e out.fits ] || torchfits copy in.fits out.fits`. The functions of the
[Python library](api-core-io.md#write) refuse to replace a file unless they get
`overwrite=True`.

---

## Exit Codes

| Code | Meaning | Example |
|---|---|---|
| `0` | Success | Command completed successfully |
| `1` | Difference found | `torchfits diff` found header, pixel, or table-data discrepancies |
| `2` | Usage error | Missing arguments, invalid flags, or unknown syntax; an `-e`/`--hdu` (or `--bands`) index the file does not have, in every subcommand |
| `3` | I/O error | File not found, permission denied, download failed, or invalid FITS structure (a truncated file, or a `.gz` / `.bz2` stream that ends early, is reported as such) |
| `4` | Verification failure | `torchfits verify` detected an invalid `DATASUM` or `CHECKSUM`, or (with `--strict`) a FITS standard error; also `torchfits cache verify` / `cache derive` failures |
| `5` | Internal error | Unexpected exception; traceback printed to stderr |
| `130` | Interrupted | `KeyboardInterrupt` / Ctrl-C |

An interrupted command (Ctrl-C, exit `130`) leaves only complete outputs:
every output file is written to a temp file next to it and renamed into place
when finished, so the files already done are whole and the one in progress is
discarded. The exception is an in-place [`setkey`](#setkey) edit that fits in
the header's blank padding, which rewrites those header bytes in the file
itself.

A downstream consumer that closes the pipe early (`torchfits info many.fits | head -1`) is **not** an error: the output is truncated and the command exits `0`.

---

## Subcommand Reference

| Subcommand | Description |
|---|---|
| [`info`](#info) | Summary of HDUs (extension index, name, type, dimensions, data type) |
| [`header`](#header) | Display header cards, filter keywords, or build multi-file summary tables |
| [`verify`](#verify) | Validate file structure and `DATASUM` / `CHECKSUM` integrity across HDUs; `--strict` adds fitsverify-style standard checks |
| [`diff`](#diff) | Compare header keywords, image pixels, and table data between two FITS files |
| [`stats`](#stats) | Compute image statistics (min, max, mean, standard deviation, median) |
| [`table`](#table) | Inspect binary/ASCII table schemas and preview rows |
| [`cutout`](#cutout) | Extract sub-regions by pixel coordinates or a `[x1:x2,y1:y2]` section |
| [`convert`](#convert) | Export tables to Parquet, CSV, TSV, Arrow, VOTable or FITS, or render 1–7 band RGB PNGs |
| [`copy`](#copy) | Byte-identical copy of a FITS file or of selected HDUs (CompImage tiles stay compressed) |
| [`arith`](#arith) | Perform scalar or image-to-image arithmetic (+, -, *, /) |
| [`compress`](#compress) | Tile-compress images with `GZIP_1` (default), `GZIP_2`, `RICE_1`, `HCOMPRESS_1`, `PLIO_1` or `BZIP2_1`, and binary tables with `--table` |
| [`decompress`](#decompress) | Uncompress tile-compressed FITS files (images and tables) to standard FITS |
| [`transform`](#transform) | Apply astronomical stretch and normalization transforms |
| [`setkey`](#setkey) | Insert, update, rename, or delete header keywords |
| [`probe`](#probe) | Peek at local or remote HTTP(S) / VOSpace FITS headers without downloading |
| [`cache`](#cache) | Stage remote or shared-filesystem files into the cache; list, verify, prune and pin entries |

---

### `info`

Lists all HDU extensions in one or more FITS files, showing HDU index, name, extension type, dimensions, and data type.

```bash
# Inspect a single file
torchfits info science.fits

# Inspect multiple files with JSON Lines output
torchfits info file1.fits file2.fits -f jsonl

# Read paths from standard input
find . -name "*.fits" | torchfits info --stdin -f jsonl
```

---

### `header`

Prints the header cards of one or more HDUs, one `KEYWORD = value / comment` line per card, with support for keyword filtering and multi-file summary catalogs.
`-k` / `--keyword` (repeatable, wildcards allowed) keeps only the matching
cards and is required by `--keyword-table`.

```bash
# Print all headers in all HDUs
torchfits header science.fits

# Select specific HDUs
torchfits header science.fits -e 0,1

# Filter for specific keywords (supports wildcards)
torchfits header science.fits -k OBJECT -k 'NAXIS*'

# Export header cards to structured JSON
torchfits header science.fits -e 0 -f json

# Build a tabular summary across multiple files
torchfits header *.fits --keyword-table -k OBJECT -k FILTER -k EXPTIME

# Show extensions with INHERIT = T merged with the primary header
torchfits header science.fits -e 1 --inherit

# Show how an image is compressed: ZCMPTYPE, ZTILEn, ZQUANTIZ, ...
torchfits header science.fits.fz -e 1 -k 'Z*' --compressed
```

The header of a compressed image or table is the one that it had before, as in Astropy's
`fitsheader`. `-c` / `--compressed` shows the cards that are in the file instead.

---

### `verify`

Validates FITS `DATASUM` and `CHECKSUM` keywords with a fast
verification engine, after checking that the file holds every HDU its headers
declare; `--strict` adds the FITS-standard checks `fitsverify` makes on headers
and file structure. It is deliberately self-contained: `fitsverify` is never
invoked. Cross-checking the two verdicts lives in
[torchfits-harness](https://github.com/astroai/torchfits-harness).

```bash
# Verify checksums for all HDUs
torchfits verify science.fits

# Batch verify multiple files in parallel
torchfits verify *.fits -J 0 -f jsonl

# fitsverify-style standard checks as well (gzip, bzip2 and http(s) too)
torchfits verify --strict science.fits.gz
torchfits verify --strict https://example.edu/survey/image.fits
```

Output statuses (one line per HDU: `FILE:HDU NAME STATUS data=D hdu=H`, where
`D` / `H` are CFITSIO's data / header checksum states: `1` correct, `0` absent,
`-1` wrong):

- `OK`: Checksums are present and valid.
- `OK (no checksum keywords)`: The HDU has no checksum keywords (exit code 0).
- `FAIL`: A checksum does not match the data (exit code 4).
- `INVALID` (`--strict` only): the checksums are fine or absent but the HDU
  breaks the FITS standard (exit code 4).

**Structure.** Before the checksums, `verify` walks the file header by header:
every header and every data unit must be present (a missing final 2880-byte
pad is tolerated, as CFITSIO tolerates it). This covers plain files, gzip
(`.gz`) and bzip2 (`.bz2`) files, which are decompressed on the fly, and
`http://` / `https://` URLs, which are downloaded once to a temporary file
(removed afterwards; the SSRF guard and redirect checks of [`probe`](#probe)
apply) so the walk and the checksums read the same bytes. A truncated file, or
a compressed stream that ends early or is corrupt, is an I/O error (exit code
3) naming the HDU that is cut short, even when it carries no checksum keywords
or `--hdu` selects a different HDU. VOSpace files and Unix compress (`.Z`)
files are read without this walk; a zip, pack or LZH file cannot be read (exit
code 3).

**`--strict`** reports, per HDU, what `fitsverify` reports as errors and
warnings about headers and file structure:

| Severity | Condition |
|---|---|
| error | A mandatory keyword (`SIMPLE`/`XTENSION`, `BITPIX`, `NAXIS`, `NAXISn`, `PCOUNT`, `GCOUNT`, `TFIELDS`) is missing, out of order, duplicated, not in fixed format, of the wrong type or has an illegal value (`GCOUNT`/`PCOUNT` of an `IMAGE` or `TABLE` extension, `BITPIX`/`NAXIS` of a table, `NAXISn` beyond `NAXIS`) |
| error | A card has a character outside ASCII 32-126, an illegal keyword name, a value that does not parse (string without closing quote, malformed number or complex), an exponent in lower case (`1e-5`), or a comment not separated by `/` |
| error | A reserved keyword has a value of the wrong type, or none (`BSCALE`, `BZERO`, `BLANK`, `EXTNAME`, `EXTVER`, `INHERIT`, `TFORMn`, `TTYPEn`, `TSCALn`, `TNULLn`, `DATE`, `CRPIXj`, ...); `XTENSION`, `TFORMn`, `TDISPn` or `TDIMn` has leading spaces |
| error | A keyword that begins with `DATE` has no date such as `2027-01-31`, `2027-01-31T23:59:59.5` or `31/01/99` |
| error | An `XTENSION` that is not registered, or that has anything behind its 8 characters |
| error | Coordinates: `CDELTi = 0`; a negative `CRDERi` or `CSYERi`; an axis past `WCSAXES`; `WCSAXES` behind another keyword of the same coordinates; `PCi_j` together with `CDi_j` or `CROTA2` |
| error | A keyword in the wrong HDU: `XTENSION` in the primary; `SIMPLE`, `EXTEND` or `BLOCKED` in an extension; table keywords in an image; `BSCALE`, `BZERO`, `BUNIT`, `BLANK`, `DATAMIN`, `DATAMAX` in a table that is not a compressed image; `TDIMn`/`THEAP` in an ASCII table; `TBCOLn` in a binary table; `THEAP` with `PCOUNT = 0`; `BLANK` in a floating-point image; `PCOUNT`, `GCOUNT`, `PTYPEn`, `PSCALn` or `PZEROn` without random groups; `EXTEND = F` in a file with extensions |
| error | Table columns: a missing or invalid `TFORMn` (or `TBCOLn`), a column keyword whose index exceeds `TFIELDS`, `TFORMn` widths that do not add up to `NAXIS1`, an ASCII column that does not fit in `NAXIS1`, `TNULLn` on a column that has no integers, `TSCALn`/`TZEROn` on a character, logical or bit column, a `TDIMn` larger than the column, a `TDISPn` that is no display format or one for another type |
| error | Fill bytes: an `END` card not blank in columns 9-80, header fill after `END` not all blanks, data fill not all zeros (blanks for ASCII tables), a missing final 2880-byte pad, bytes after the last HDU |
| warning | `SIMPLE = F`; deprecated `BLOCKED` / `EPOCH`; `BSCALE` or `TSCALn` = 0; a duplicated keyword; a missing `TTYPEn` or one with characters other than letters, digits and `_`; a `rAw` `TFORMn` whose `r` is not a multiple of `w`; two HDUs with the same `EXTNAME`, `EXTVER` and `EXTLEVEL` (compared case-insensitively, as HDU lookup by name is); a keyword without a value; two columns with the same name; a `TNULLn` out of the range of its column; `TLMINn`, `TLMAXn`, `TDMINn` or `TDMAXn` past `TFIELDS`; `PCOUNT` without a column of variable length; `CONTINUE` without `LONGSTRN`; `INHERIT` beside an image in the primary HDU; an axis past `NAXIS`, axes without `CTYPEi`, `CRPIXi` or `CRVALi`, and a `RADESYS` or `SPECSYS` that names no known frame |

An error makes the HDU `INVALID` and the command exit `4`; warnings are listed
but do not change the exit code (`fitsverify` counts both in its exit status).
Findings about the bytes after the last HDU belong to the last HDU, so `-e`
reports them only when it selects that HDU. In text output each finding is an
indented `  error: ...` / `  warning: ...` line under its HDU; with
`-f json` / `jsonl` each record gains an `issues` list of
`{"severity", "message"}` objects and its `ok` is false when there is an
error. A file that cannot be opened at all is still an I/O error (exit `3`); with
`--strict` the message also lists the standard violations that explain it
(for example a mandatory keyword out of order).

The strict checks read only the headers and the fill bytes of a plain file (no
data unit is read), so they cost about as much as the default walk. Not
covered: `fitsverify`'s data-content checks (ASCII-table cell syntax, logical
and bit cell values, variable-length array descriptors) and `HIERARCH` keyword
syntax (its option `-H`). A checksum mismatch, which `fitsverify`
reports as a warning, is a `FAIL` (exit `4`) here.

---

### `diff`

Compares two FITS files HDU by HDU. Header card order, repeated cards, values,
and comments must match (transient `CHECKSUM`/`DATASUM` cards are ignored).
Image HDUs are compared pixel by pixel (shape, dtype, and every value exactly;
`NaN`, including `BLANK` pixels read as `NaN`, equals `NaN`), and table HDUs
row by row in every column. Returns exit code `0` only if headers and data are
identical, `1` if anything differs; each difference is listed on stderr. A card
that only one header has is one line, and one with another value or comment is
one, too:

```text
HDU 0 card 7: ('EXPTIME', 30.0, 's') vs ('EXPTIME', 60.0, 's')
HDU 0 card 9: None vs ('AIRMASS', 1.2, '')
```

```bash
# Compare two files
torchfits diff image_v1.fits image_v2.fits

# fitsdiff -k DATE,ORIGIN -c '*' -r 1e-6: skip keywords, comments, and
# tolerate small floating-point differences
torchfits diff a.fits b.fits --ignore-keyword DATE,ORIGIN --ignore-comment '*' --rtol 1e-6

# fitsdiff -u WHT -f FLUX_ERR: skip an HDU and a table column
torchfits diff a.fits b.fits --ignore-hdus WHT --ignore-fields FLUX_ERR
```

| Flag | Purpose |
|---|---|
| `--ignore-keyword KEY` | Leave these header keywords out of the comparison (comma list, `fnmatch` wildcards, case-insensitive; repeatable). Like `fitsdiff -k` |
| `--ignore-comment KEY` | Do not compare the comments of these keywords' cards (`'*'` for every card). Like `fitsdiff -c` |
| `--ignore-hdus EXTNAME` | Leave these HDUs out, matched by `EXTNAME` (the primary HDU without one is `PRIMARY`; comma list, wildcards, case-insensitive; repeatable). They are dropped from both files before the remaining HDUs are paired in order, so an HDU present in only one file can be skipped. Like `fitsdiff -u` |
| `--ignore-fields COLUMN` | Do not compare these table columns' data (comma list, wildcards, `'*'` for every column; repeatable). Their header cards (`TTYPEn`, `TFORMn`, ...) are still compared; add `--ignore-keyword` for those. Like `fitsdiff -f` |
| `--rtol R` / `--atol A` | Floating-point header values, pixels and table cells are equal when `abs(a - b) <= A + R * abs(b)` (numpy `isclose`; NaN equals NaN). Default `0`: exact. Integer values are always compared exactly. A negative or non-finite tolerance is a usage error (exit `2`) |

Ignored keywords are removed before the cards are compared position by
position, so a keyword present in only one file does not shift the rest.

---

### `stats`

Computes pixel statistics for image HDUs: minimum, maximum, mean, standard deviation, and median.

- Only finite pixels count: `NaN`, `±Infinity`, and integer `BLANK` pixels are excluded, and their number is reported as `nbad`.
- Statistics are computed in float64; integer images report exact integer `min` / `max`.
- `std` is the population standard deviation, and `median` is the conventional midpoint median (as in numpy and IRAF `imstat`): the mean of the two middle values for an even pixel count.

```bash
# Compute statistics for primary HDU
torchfits stats science.fits -e 0

# Output in JSON format
torchfits stats science.fits -e 0 -f json

# Process multiple files in parallel
torchfits stats *.fits -e 0 -J 0 -f jsonl
```

HDUs without image data (an empty primary, a table) are skipped: they print
nothing.

Non-finite values in JSON output: `stats` and `table` serialize `NaN`/`±Infinity` floats as `null` in `-f json` / `-f jsonl` (`--json` / `--jsonl`) — JSON has no NaN or Infinity literals. An image with no pixels (a zero-length axis), or with no finite pixel, therefore reports `null` for `min`, `max`, `mean`, `std`, and `median`.

---

### `table`

Inspects binary or ASCII table extensions, displaying the PyArrow schema, column types, and a preview of rows.

```bash
# Preview table schema and first 5 rows
torchfits table catalog.fits -e 1 -n 5

# Output rows in JSON format
torchfits table catalog.fits -e 1 -n 5 -f json

# Schema only, no preview rows
torchfits table catalog.fits -e 1 -n 0

# Only some columns, in this order (ftlist columns=RA,DEC)
torchfits table catalog.fits -e 1 -c RA,DEC -n 10
```

`-c` / `--columns` limits the schema and the preview to the named columns, in
the order given; every listed table must have them (select it with `-e`), else
the command is a usage error (exit `2`).

`-n` / `--rows` takes a non-negative count; a negative value is a usage error (exit `2`).

The preview (in every output format) is strict JSON:

- non-finite floats (`NaN`, `±inf`) are `null`;
- complex values (`TFORM` `C` / `M`) are objects `{"re": 1.0, "im": -2.0}`
  (a non-finite part is `null`); the schema lists them as `complex64` /
  `complex128` (Arrow has no complex type, so these columns are read with
  `torchfits.table.read_torch`);
- strings decode as ASCII like `torchfits.table.read`, but a byte that does
  not decode becomes U+FFFD (`"\ufffd"`) instead of failing the listing;
  any raw `bytes` value is emitted as its UTF-8 decoding with the same
  replacement.

---

### `cutout`

Extracts a sub-region from an image HDU and writes it to a new FITS file. The output header is a copy of the source header with the reference pixel moved to the cutout origin: `CRPIX1` / `CRPIX2` (and alternate-WCS `CRPIX1a` / `CRPIX2a`) are shifted by the cutout's offset in both coordinate formats, so the stamp stays on the sky. Other WCS cards are copied unchanged, except that a section with a step or a reversed axis (`[1:200:2,-*]`) rescales or flips `CDELTn` / `CDi_j` and the reference pixel to match, as `imcopy` does. `DATAMIN` / `DATAMAX` describe the full source image and are dropped.

`imcopy` leaves some headers with wrong coordinates, and `cutout` does not. With a step
or a reversed axis, it changes the matrix `PCi_j` and the polynomials of SIP (`A_p_q`,
`B_p_q`, `AP_p_q`, `BP_p_q`) as well. It adds the `CRPIXn` (0 by default) and `CDELTn`
(1 by default) that a header leaves out if the cutout needs other ones. Every pixel
keeps its value, too: `imcopy` makes missing pixels of infinite ones, and zeros of those
below 1.2e-38. Lookup tables of a distortion (`CPDISn`, `D2IMDISn`) stay as they are, so
cut images that have them without a step, and with care.

Supports two coordinate formats:

1. **Section in the file name (1-based inclusive):**
   ```bash
   torchfits cutout 'science.fits[101:256,101:256]' cutout.fits
   # A section of extension 1: put the extension in the path
   torchfits cutout 'science.fits[1][101:256,101:256]' cutout.fits
   ```
   The first pixel is 1; a section with pixel 0 is an error. A section without an
   extension belongs to the first HDU with data, so combining it with `-e N` (N ≠ 0) is
   a usage error (exit 2).
2. **Bounding Box Syntax (0-based half-open `x1,y1,x2,y2`):**
   ```bash
   torchfits cutout science.fits -o cutout.fits --box 100,100,256,256
   ```
   Without `-e` it takes the first image of the file: HDU 0, or HDU 1 of a
   compressed `.fits.fz` file. For a URL, name the HDU.

`--box` values must be integers with non-negative `x1,y1` and `x1 < x2`, `y1 < y2` (0-based, half-open); an empty, inverted, or negative-origin box is a usage error (exit 2). A box that extends past the image edge is clamped to the image, so the output region is the box intersected with the image. A box that misses the image entirely — `x1 >= NAXIS1` or `y1 >= NAXIS2` — selects no pixels and is also a usage error (exit 2) rather than a silently written 0x0 image. On 3D+ cubes the box addresses the trailing `(y, x)` axes, so it is checked against `NAXIS2 x NAXIS1`. For a tile-compressed image HDU the check uses the image size (`ZNAXIS2 x ZNAXIS1`), not the tile table's `NAXIS*`.

```bash
# Batch extract cutouts across multiple files
torchfits cutout *.fits --box 100,100,256,256 --out-dir /tmp/cutouts -J 0
```

---

### `convert`

Converts FITS binary/ASCII tables to modern data science formats (Parquet, CSV, TSV, Arrow IPC), VOTable or FITS with optional in-engine row filtering, or renders 1–7 band RGB PNG images.

#### Table Conversion & Filtering
```bash
# Convert to Apache Parquet (format inferred from .parquet suffix)
torchfits convert catalog.fits catalog.parquet -e 1

# Convert to CSV selecting specific columns
torchfits convert catalog.fits -o catalog.csv -e 1 -c RA,DEC,MAG_G

# Pushdown row filtering (STILTS-style SQL predicate)
torchfits convert catalog.fits -o filtered.parquet -e 1 -w "MAG_G < 19.5 AND DEC > 0" -c RA,DEC,MAG_G

# First 100 rows; rows 1000-1999 (0-based, half-open)
torchfits convert catalog.fits head.fits --row-slice :100
torchfits convert catalog.fits part.csv --row-slice 1000:2000

# Append the rows of several tables into one (ftmerge / STILTS tcat)
torchfits convert tile1.fits tile2.fits tile3.fits merged.fits -e 1

# VOTable for Virtual Observatory tools (TOPCAT, Aladin, TAP uploads)
torchfits convert catalog.fits catalog.vot -c RA,DEC,MAG_G
```

`--to votable` (or a `.vot`, `.votable` or `.xml` OUTPUT) writes a VOTable 1.4
document with `TABLEDATA` rows, streamed batch by batch: each column's
`datatype` holds its values exactly (`boolean`, `unsignedByte`, `short`,
`int`, `long`, `float`, `double`, `char` for FITS text, `unicodeChar` for
other text), `TUNITn` becomes `unit`, vector cells get `arraysize` (their
`TDIMn` shape when they have one), nulls are empty cells (inside an array of
an Arrow input: `?` for booleans, the column's `TNULLn` for integers,
declared as `<VALUES null=...>`; FITS input has no null array elements to
write) and the table is named after the HDU's `EXTNAME`. A column or value
VOTable cannot hold (an array of strings -- a FITS `nA` column with a `TDIMn`
of two or more axes too --, a complex column, a `uint64` past `2**63 - 1`, a
null integer array element without a `TNULLn`) is a usage error (exit `2`)
naming the column.

`--row-slice START:STOP` exports the 0-based, half-open row range
`[START, STOP)`; either end may be left out (`:100` is the first 100 rows,
`500:` everything from row 500), and a `STOP` past the last row is clamped. It
is the same range as `table.read(row_slice=...)` and is applied before
`--where`, which then filters the rows inside the range. A bound that is not a
non-negative integer, or a range that selects no rows (`STOP <= START`), is a
usage error (exit `2`).

Several INPUT tables (the `-e` HDU of each) are written as one table, their
rows appended in the order given: every input must have the selected columns
with the same Arrow types (and, for a FITS output, the same stored `TFORMn`,
`TSCALn`/`TZEROn`, `TNULLn` and `TDIMn`), otherwise the command is a usage
error (exit `2`) naming the file and column; project common columns with
`--columns`. The columns have to mean the same as well, for every output format, or
nobody could tell which rows are in which unit. So it is also a usage error if a column
has another `TUNITn` than in one of the inputs before (`Msun` and `solMass` are the same),
or, for `X` and `Y` of an event list, other places on the sky (`TCRPXn`, `TCRVLn`,
`TCDLTn`, `TCROTn`, `TPn_k`, `TCn_k`, `LONPn`, `LATPn`, and the frame of `RADEn` and
`EQUIn` or `RADESYS` and `EQUINOX`), or, for images and spectra in its cells, other axes
(`1CRVLn` and its relatives). A card that one of the inputs lacks is no contradiction. Times (columns named `TIME`, `MJD`
or `JD`, those with a time scale as `TCTYPn`, and the `START` and `STOP` of intervals)
need the same scale (`TIMESYS`), unit, reference (`MJDREF`, `TIMEZERO`, ...) and place
(`TREFPOS`, or the `BJD` or `HJD` of a unit), however the header spells them; without
`TIMESYS` they are in UTC. The
message names the file, the column and both meanings. Bring the tables to the same first,
or leave the column out with `--columns`.

`--where` applies to every input. A FITS output takes its header
(EXTNAME, column cards, other keywords) from the first input and streams the
stored rows like a single-input convert; it does not accept variable-length
(`P`/`Q`) columns from several inputs (convert to Parquet or Arrow instead).
`--row-slice` takes a single input.

`--to fits` (or a `.fits` OUTPUT) copies the table HDU in its stored form:
column formats (`TFORMn`), `TSCALn`/`TZEROn`, `TNULLn` sentinels, `TDIMn`,
`TUNITn` and other per-column cards (renumbered for `--columns`) with their comments,
`EXTNAME`, and the HDU's other non-structural keywords are kept.

An INPUT can name its HDU itself (`catalog.fits[2]`, `catalog.fits[EVENTS]`), instead of
`-e`. An HDU that is no table, such as an empty primary HDU, is an error (exit `3`).

Output is streamed batch by batch, with or without `--columns`/`--where`, so
memory stays bounded by the batch size. FITS output copies the stored row bytes
of the selected columns chunk by chunk through `torchfits.table.writer()`
(every cell byte-identical); a selection that includes a variable-length
(`P`/`Q`) column is the exception and is rewritten from the table read into
memory.

An unknown `--columns` name or an invalid `--where` predicate (unknown column,
syntax error, type mismatch) is a usage error (exit `2`), as is an `-e` index
the file does not have; an unreadable file or a corrupt HDU stays an I/O error
(exit `3`).

CSV/TSV cells hold one value each: a selection that includes a vector
(`repeat > 1`, `TDIMn`) or variable-length (`P`/`Q`) column is refused as a
usage error (exit `2`) naming those columns, before the output is touched.
Select scalar columns with `--columns`, or convert to Parquet or Arrow, which
store array cells natively.

An OUTPUT that names the same file as an INPUT — the same path, a symlink, or
a hard link — is refused (exit `2`) before anything is written.

#### RGB PNG Rendering
```bash
# Auto RGB (default): files in blue → red order
torchfits convert g.fits r.fits i.fits -o preview.png --to png

# Four filters, photometric zeropoints (AB mag of 1 count)
torchfits convert u.fits g.fits i.fits z.fits -o preview.png --zeropoints 30,30,30,30

# Astropy-parity Lupton (reddest file first)
torchfits convert r.fits g.fits b.fits -o preview.png --to png --recipe lupton --q 8.0 --stretch 0.5

# One file with a band per HDU: list the HDUs blue → red (default 0,1,2)
torchfits convert multi_band.fits -o preview.png --bands 0,1,2 --to png

# A (C, H, W) cube in a single HDU, planes blue → red: no --bands
torchfits convert cube.fits -o preview.png --to png

# Keep array row 0 at the top of the PNG instead of the bottom
torchfits convert g.fits r.fits i.fits -o preview.png --origin upper
```

`--origin {lower,upper}` sets the PNG row order. `lower` (default) puts FITS
pixel (1,1) at the bottom-left, so standard WCS images display north up as in
ds9; `upper` puts array row 0 on top.

With several input files, `--bands` is one HDU index **per input file** and its length must match the number of inputs. An index a file does not have is a usage error (exit `2`) naming it (`HDU index 1 out of range for g.fits (1 HDU)`); any other band read that fails names the file and HDU it was reading (for example `catalog.fits: HDU 1: Could not read image parameters` for a table HDU) and exits `3`.

Table-only flags (`--hdu`, `--where`, `--columns`, `--row-slice`) are rejected
for PNG output. PNG-only flags (`--bands`, `--recipe`, `--brightness`,
`--saturation`, `--calibrated`, `--zeropoints`, `--q`, `--stretch`) are rejected
for table output instead of being silently ignored. Within PNG output, `--q`
and `--stretch` apply only to `--recipe lupton`, and `--zeropoints`,
`--calibrated`, `--brightness` and `--saturation` only to the default `auto`
recipe; the others are usage errors (exit `2`).

---

### `copy`

Performs an exact byte-for-byte copy of a FITS file (`shutil.copy2` locally).
CompImage tiles stay compressed. Same-path `INPUT OUTPUT` is refused
(exit `2`), including an OUTPUT that is a hard link to INPUT.
Private/loopback `http`/`https` URLs are blocked; public `http`/`https`
are fetched with the same redirect checks as `probe`.

```bash
# Copy single file
torchfits copy science.fits backup.fits

# Batch copy multiple files
torchfits copy *.fits --out-dir /backup/fits -J 0

# Extract HDUs into a new file (imcopy 'mef.fits[3]', ftcopy)
torchfits copy mef.fits ccd3.fits -e 3
torchfits copy mef.fits subset.fits -e 0,2,5
```

`-e` / `--hdu` copies only the listed HDUs of a local file, in the order
given. Every data unit, and every header that keeps its role, is copied byte
for byte. An image extension that becomes the output's first HDU is rewritten
as a primary header (`XTENSION` -> `SIMPLE = T`, `PCOUNT`/`GCOUNT` dropped,
`EXTEND = T` added), like `imcopy 'mef.fits[3]'`; a table (or a tile-compressed
image, which stays compressed) gets an empty primary HDU in front of it; and a
primary image listed after another HDU becomes an `IMAGE` extension. A rewritten
header's `CHECKSUM`/`DATASUM` are recomputed. With `-e`, a `.gz` OUTPUT is
gzip-compressed; a whole-file copy (no `-e`) writes the input's bytes
unchanged, whatever the OUTPUT is named. An index the file does not have, or a
remote INPUT with `-e`, is a usage error (exit `2`).

`copy` copies whole files: an INPUT ending in a `[...]` section
(`'mef.fits[1]'`) is a usage error (exit `2`). Select HDUs with `-e`, an image
section with [`cutout`](#cutout), and rows or columns with
[`convert`](#convert).

---

### `arith`

Performs scalar and image-to-image arithmetic (`add`, `sub`, `mul`, `div`). Same-shape HDUs are stacked for accelerated PyTorch vector execution.
`--hdu2` is valid only with an image operand B. `--split hdu` requires
`--out-dir` and rejects `--out`. Every generated destination is checked before
processing so it cannot overwrite either input operand.
The output keeps operand A's header except `DATAMIN` / `DATAMAX`, which no
longer describe the result and are dropped (as `transform` does).
`BUNIT` is handled conservatively (torchfits does no unit algebra): `add` /
`sub` keep it, and adding or subtracting two images whose `BUNIT` values are
both set and differ is a usage error (exit `2`); `mul` / `div` by an image, or
by a scalar other than 1, drop it.

| Flag | Purpose |
|---|---|
| `--value NUMBER` | Scalar operand B; an integer literal (`--value 9223372036854775807`) is kept exact |
| `--operand2 PATH` | Image operand B; required for several A inputs with `--out-dir`, otherwise an alternative to the second positional path |
| `--hdu2 N` | HDU of image operand B (default: the same index as each A HDU, else 0) |
| `--dtype {auto,float32,float64}` | `auto` (default) keeps each A HDU's dtype (`div` on an integer A gives float64); integer results are saturated to the dtype's range and fractional parts truncated, with a warning. `float32` / `float64` cast both operands to that dtype, compute, and store in it |

```bash
# Add scalar value
torchfits arith science.fits --op add --value 50.0 -o offset.fits

# Multiply image by calibration factor
torchfits arith science.fits --op mul --value 1.25 -o scaled.fits

# Image-to-image subtraction (science - dark)
torchfits arith science.fits dark.fits --op sub -o dark_subtracted.fits

# Batch process multiple files against a shared scalar
torchfits arith *.fits --op mul --value 2.0 --out-dir /tmp/scaled -J 0
```

Integer `add` / `sub` / `mul` are exact for every integer width, including
64-bit (`int64`, `uint64`) images and operands: results outside the output
dtype saturate to its minimum or maximum with a `RuntimeWarning` naming how
many pixels were clamped, instead of wrapping or being rounded through
float64. A fractional scalar or a floating-point image B on an integer A (with
`--dtype auto`) is applied exactly too: each pixel's exact result is truncated
toward zero (warning how many pixels lost a fraction) and saturated to A's
dtype, so 64-bit pixels near `2**63` are never rounded through float64.
Non-finite results into an integer output: `+inf` / `-inf` (an infinite
operand) saturate to the dtype's maximum / minimum; a NaN result (a NaN
operand, or `0 * inf`) has no integer value and is refused as a usage error
(exit `2`, nothing written) — use `--dtype float32/float64` to keep it. (An
integer A with a `BLANK` keyword already reads as floating point, with NaN at
its blank pixels, so its results are floating point.)

`div` by `--value 0`, or by an image B with any zero pixel, is a usage error
(`division by zero`, exit `2`, nothing written), floating-point images
included.

---

### `compress`

Tile-compresses image HDUs as fpack does. Preserves non-image HDUs and table extensions; with `--table` / `--table-only` it also tile-compresses binary tables, like `fpack -table` / `fpack -tableonly` (see [Tile-compressed tables](api-tables.md#tile-compressed-tables)). A table that is already tile-compressed stays compressed.

The default `GZIP_1` codec is lossless for integer and floating-point images.
Lossless compression and expansion preserve stored pixels and their
`BSCALE`, `BZERO`, and `BLANK` keywords.
Also available: `RICE_1`, `GZIP_2`, `HCOMPRESS_1`, `PLIO_1` and `BZIP2_1`.
The non-default codecs quantize floats, as fpack does, and are lossy for floating-point images (tune it with
`--quantize-level`, or pass `-q 0` with `GZIP_2` for lossless floats);
`PLIO_1` rejects floats. Integer images are always compressed losslessly:
quantization flags on an input file with no floating-point image HDU are a
usage error (exit `2`) unless `--int-to-float` is given, and in a mixed file
they apply to its float HDUs only.
No codec handles 64-bit integer images (`BITPIX = 64`): `compress` reports
`tile compression does not support 64-bit integer images` and exits `3`
without writing the output.
`--hdu` applies only with `--split hdu`.

| Flag | Default | Description |
|---|---|---|
| `--algorithm` | `GZIP_1` | Codec: `GZIP_1`, `GZIP_2`, `RICE_1`, `HCOMPRESS_1`, `PLIO_1`, `BZIP2_1` |
| `-t`, `--tile N1,N2,...` | one image row per tile (16 rows for `HCOMPRESS_1`) | Tile size per axis in **FITS axis order** (`NAXIS1` first), like `fpack -t`. Axes left out get size 1; `-1` (or a size past the axis length) means the whole axis — write it as `--tile=-1,-1`. `HCOMPRESS_1` tiles must span exactly two axes of at least 4 pixels. A tile with more axes than an image is a usage error (exit `2`). |
| `-q`, `--quantize-level Q` | lossless for `GZIP_1`, `4` otherwise | Quantization of floating-point images, like `fpack -q`: `Q > 0` makes the step the tile's noise sigma divided by `Q` (larger = finer, bigger files); `Q < 0` is an absolute step of `abs(Q)`; `0` is lossless and needs `GZIP_1` or `GZIP_2`. |
| `--quantize-method` | `subtractive_dither_1` | `subtractive_dither_1`, `subtractive_dither_2` (also keeps exact zeros; not with `HCOMPRESS_1`) or `no_dither` (default level `16`). |
| `--dither-seed N` | picked from the clock | Dither seed `1..10000`; fixes the quantization so repeated runs write identical files. |
| `--int-to-float` | off | Compress integer images as quantized floats, like `fpack -i2f` (lossy; default level `4` even with `GZIP_1`). Physical values (`BSCALE`/`BZERO` applied, `BLANK` pixels as NaN) are stored, so `decompress` writes them as `BITPIX = -32`. Not with `PLIO_1` or `-q 0`. |
| `--table` | off | Also tile-compress every binary table with rows (lossless; fpack's per-column codecs: `RICE_1` for 32-bit integers, `GZIP_2` for other numbers, `GZIP_1` for the rest). Not with `--split hdu`. |
| `--table-only` | off | Tile-compress binary tables only; every other HDU is copied byte for byte (images stay as they are). |
| `--table-rows N` | about 10 MB of rows | Rows per table tile; requires `--table` or `--table-only` (alone it is a usage error, exit `2`) |
| `-F`, `--in-place` | off | Rewrite each INPUT under its own name, like `fpack -F`: the compressed file replaces it atomically once complete. Takes one or more INPUTs and no output (`-o`/`--out-dir` are a usage error, exit `2`); a gzip- or bzip2-wrapped INPUT is a usage error too (rewritten under its own `.gz` / `.bz2` name, the file would no longer be what the name says): use `-D` or `-o` |
| `-D`, `--delete-input` | off | Delete each INPUT once its output is complete, like `fpack -D`; an INPUT whose output failed, or that was still running when the command was interrupted, is kept. Every path is an INPUT: without `-o`/`--out-dir` each is written beside itself as `NAME.fz`. Not with `-F` |
| `-T`, `--test` | off | Write nothing: compress each INPUT with every codec, exactly as `compress` would (honouring `-t`, `-q`, `--table`, `--table-only` and the other options), in a scratch directory and report the ratio (input bytes / output bytes, where the input is a gzip/bzip2 one unwrapped and its compressed images expanded; tile-compressed tables stay as they are, as `compress` copies them), output size and time, like `fpack -T`; `-f json`/`--json`/`--jsonl` emit records (`file`, `algorithm`, `ratio`, `bytes`, `seconds`, or `error` for a codec the input cannot use). `-e`, `--split` and a section in the file name are usage errors; an input no codec can compress is exit `3` |

```bash
# Compress losslessly with default GZIP_1
torchfits compress science.fits science.fits.fz

# Compress using GZIP algorithm
torchfits compress science.fits science.fits.fz --algorithm GZIP_1

# 100x100-pixel tiles; one tile for the whole image
torchfits compress science.fits science.fits.fz --algorithm RICE_1 --tile 100,100
torchfits compress science.fits science.fits.fz --tile=-1,-1

# fpack-like lossy float compression: finer quantization, reproducible dither
torchfits compress science.fits science.fits.fz --algorithm RICE_1 -q 16 --dither-seed 42

# Absolute quantization step of 0.01, zeros kept exact
torchfits compress science.fits science.fits.fz --algorithm RICE_1 -q -0.01 --quantize-method subtractive_dither_2

# Lossless floats with the byte-shuffled GZIP_2
torchfits compress science.fits science.fits.fz --algorithm GZIP_2 -q 0

# fpack -i2f: quantize an integer (e.g. raw counts) image for higher compression
torchfits compress raw.fits raw.fits.fz --algorithm RICE_1 --int-to-float -q 4

# fpack -table / -tableonly: compress catalogs too, or only them
torchfits compress --table survey.fits survey.fits.fz
torchfits compress --table-only catalog.fits catalog.fits.fz --table-rows 100000

# Split MEF file into individual compressed HDU files
torchfits compress mef.fits --split hdu --out-dir /tmp/compressed_hdus

# Batch compress all files in a directory in parallel (writes NAME.fz)
torchfits compress *.fits --out-dir /tmp/compressed -J 0

# fpack -T: which codec suits this file? (writes nothing)
torchfits compress -T science.fits

# fpack -F / -D: compress in place, or delete the inputs once compressed
torchfits compress -F *.fits
torchfits compress -D *.fits --out-dir packed
```

`-F`, `-D` (here and on `decompress`) act on local files only: a URL or a
name with an extension (`file.fits[1]`), or either flag with `--split hdu`, is
a usage error (exit `2`).

With `--out-dir`, each output is named like `fpack` names it: the input's file
name with `.fz` appended (`science.fits` -> `science.fits.fz`; a name that
already ends in `.fz` is kept). Two inputs whose output names would collide are
a usage error (exit `2`).

Checksums are kept as `fpack` keeps them: every output HDU whose input HDU
carried `CHECKSUM`/`DATASUM` gets fresh ones, and a compressed HDU also stores
the original HDU's values as `ZHECKSUM`/`ZDATASUM`, which `decompress` (and
`funpack`) use to restore checksums on the expanded HDU. The empty primary put
in front of a moved primary image is stamped when that image had checksums.
HDUs without checksums do not gain them (`fpack` stamps every HDU; run
`torchfits setkey OUT --checksum -e all` for that).

The same controls are keyword arguments of [`torchfits.write()`](api-core-io.md#write)
(`tile_shape=`, `quantize_level=`, `quantize_method=`, `dither_seed=`,
`int_to_float=`); note that `tile_shape` is in tensor axis order (rows first)
while `--tile` is in FITS order. Runnable side by side:
[`example_fpack_compression.py`](published-examples/example_fpack_compression.py).

---

### `decompress`

Expands tile-compressed `.fits.fz` files back into standard uncompressed FITS files.
Tile-compressed tables (`ZTABLE`, from `fpack -table` or `compress --table`)
are restored byte for byte as `funpack` restores them (header and data; a
`.gz` input too) and every other HDU is copied unchanged; compressed images
are then expanded as below.

A FITS primary HDU cannot hold a compressed image, so `compress` moves a
primary image into HDU 1 behind an empty primary and marks it with `ZSIMPLE = T`
(as `fpack` does). `decompress` restores such an image as the primary, like
`funpack`, so HDU indices round-trip; files whose primary was already empty
keep it. Compression bookkeeping cards (`ZSIMPLE`, `ZTENSION`, `ZPCOUNT`, …)
are not copied into the uncompressed output.

```bash
# Decompress single file
torchfits decompress science.fits.fz science.fits

# Batch decompress in parallel (writes NAME without .fz)
torchfits decompress *.fits.fz --out-dir /tmp/uncompressed -J 0

# funpack -F / -D: expand in place, or delete the inputs once expanded
torchfits decompress -F science.fits.fz
torchfits decompress -D *.fits.fz --out-dir unpacked
```

`-F`/`--in-place` rewrites each INPUT expanded under its own name, and
`-D`/`--delete-input` deletes each INPUT once its output is complete, as
`funpack -F` / `funpack -D` do (local files only; see [`compress`](#compress);
`-F` refuses a bzip2-wrapped INPUT, whose `.bz2` name would then hold
plain FITS).
With `-D` every path is an INPUT; without `-o`/`--out-dir` each is written
beside itself with its `.fz` dropped (a name without `.fz` is a usage error).

With `--out-dir`, a trailing `.fz` is dropped from each output name, as
`funpack` does (`science.fits.fz` -> `science.fits`; other names are kept).

An expanded HDU gets fresh `CHECKSUM`/`DATASUM` when the original carried them
(`ZHECKSUM`/`ZDATASUM` on a compressed HDU, `CHECKSUM`/`DATASUM` on a copied
one), and fpack's default `EXTNAME = 'COMPRESSED_IMAGE'` is dropped, as
`funpack` drops it.

---

### `transform`

Applies a registered astronomical normalization or stretch transform directly
from the shell. Supported names are `AffineTransform`, `ArcsinhStretch`,
`AsymmetricSigmaClip`, `BackgroundSubtract`, `GlobalScalarNorm`,
`InterquantileScale`, `LogStretch`, `MeshBackgroundSubtract`,
`MinMaxNormalize`, `PercentileClipNormalize`, `RobustNormalize`, `SigmaClip`,
`SigmaNormalize`, `SqrtStretch`, and `ZScaleNormalize`. Without `-e` it takes the first
image of the file, which is HDU 1 in a compressed `.fits.fz` file. Constructor values after `:` are parsed as booleans,
integers, floats, or strings; duplicate and unknown names are usage errors.

```bash
# Apply Arcsinh stretch
torchfits transform science.fits --name ArcsinhStretch -o stretched.fits

# Apply ZScale normalization
torchfits transform science.fits --name ZScaleNormalize -o zscale.fits

# Pass custom parameters via Name:key=val syntax
torchfits transform science.fits --name PercentileClipNormalize:lower_pct=2.0,upper_pct=98.0 -o clipped.fits
torchfits transform science.fits --name ArcsinhStretch:a=0.05 -o custom_arcsinh.fits

# Batch transform multiple files
torchfits transform *.fits --name LogStretch --out-dir /tmp/log_images -J 0
```

The output keeps the source header except storage and range cards (`BSCALE`,
`BZERO`, `BLANK`, `DATAMIN`, `DATAMAX`, checksums). `BUNIT` is kept only by
transforms whose output stays in the input unit — `BackgroundSubtract`,
`MeshBackgroundSubtract`, `SigmaClip`, `AsymmetricSigmaClip`, and
`AffineTransform` with `scale=1`; every normalization or stretch drops it.

---

### `setkey`

Inserts, updates, renames, or deletes header keywords in place. Preserves tile compression on compressed files.
Set a keyword with `-k` / `--key KEY` and `--value VALUE`, rename it with
`--rename OLD=NEW`, delete it with `--delete KEY`.

`--template FILE` applies a batch of edits from a file, one per line, in the
syntax of `fthedit @file` and CFITSIO header templates (combinable with the
flags above; every edit is validated before anything is written):

```text
# blank lines and lines starting with '#' are skipped
OBJECT  = 'NGC 224'   / target name    # set, with a comment
EXPTIME = 30.5                         # T/F, integers, floats (1.5D0 too)
FILTER  r                              # '=' is optional; a bare word is a string
HIERARCH ESO DET CHIP = 'CCD1'
-JUNK                                  # delete
-OLDKEY NEWKEY                         # rename
HISTORY  reprocessed with torchfits    # append HISTORY / COMMENT cards
        free text                      # 8 leading blanks: a blank-keyword card
```

(The `#` notes above are for this page; in a template a `#` only starts a
comment line.) The lines apply one after another, as CFITSIO applies a
template: `FOO = 3` then `-FOO` deletes `FOO`, `OLD = 5` then `-OLD NEW`
renames the new value, and HISTORY / COMMENT cards keep their order. The
template's lines apply before `--key`/`--rename`/`--delete` given with it.
A template with no edits is a usage error (exit `2`). A line the syntax does
not allow -- an unterminated string, text after a string value, `-A B C` --
or that edits a structural keyword is a usage error (exit `2`) naming the
file and line, and nothing is written.

Structural keywords describe the data layout and cannot be set, renamed, or
deleted: `SIMPLE`, `XTENSION`, `BITPIX`, `NAXIS`, `NAXISn`, `PCOUNT`, `GCOUNT`,
`TFIELDS`, `TFORMn`, `TBCOLn`, `EXTEND`, `THEAP`, and, on tile-compressed HDUs,
the compression cards (`ZIMAGE`, `ZBITPIX`, `ZNAXISn`, `ZTILEn`, `ZCMPTYPE`,
`ZNAMEn`, `ZVALn`, `ZQUANTIZ`, …). Such an edit is a usage error (exit `2`)
and leaves the file untouched.

An edited HDU that already carries `CHECKSUM`/`DATASUM` has `CHECKSUM` brought up
to date, so `torchfits verify` keeps passing; HDUs without them do not gain them. Setting `CHECKSUM` or `DATASUM` itself is applied as written;
deleting or renaming them is a usage error (exit `2`).

A keyword of up to 8 characters uses `A-Z`, `0-9`, `-` and `_`; a longer one,
or one with spaces, is written as an upper-cased `HIERARCH` card. Other
characters in a short one (`-k A*B`) are a usage error, unless you write `HIERARCH A*B`. A
whole-file-compressed input (`.gz`, `.bz2`, ...) cannot be edited in place
(exit `3`). The Python form is
[`torchfits.update_header()`](api-core-io.md#update_header), on the same code
path.

`--checksum` writes (or updates) `CHECKSUM` and `DATASUM` on every selected
HDU, whether or not it had them, after any other edit in the same command;
it may be the only edit. Combined with an edit of `CHECKSUM` or `DATASUM`
itself it is a usage error (exit `2`). The default `-e 0` stamps the primary
HDU only; pass `-e all` for every HDU, as `fitscheck --write` does.

With `-o` / `--out-dir` the edit is validated against the input before the
copy is made, so a rejected edit (missing keyword, structural keyword, …)
leaves no output file behind.

An in-place edit that fits in the header's blank padding rewrites only header
bytes. One that needs another 2880-byte header block (a full header) is made
on a copy that atomically replaces the file, never by shifting the data
inside it; the replaced file has a new inode.

!!! note "Card comments"
    `-k`/`--value` keeps the existing comment; set one with `--template` or
    `update_header(path, {K: (v, comment)})`.

```bash
# Set or update keyword
torchfits setkey science.fits -k OBJECT --value "NGC 1234"

# Values are coerced: true/false become booleans, plain numeric literals
# (12, -3, 300.0, 1.5e3) become int or float; anything else stays a string
torchfits setkey science.fits -k OKFLAG --value true
torchfits setkey science.fits -k EXPTIME --value 300.0
# A leading-zero ID such as 007 stays the string '007'
torchfits setkey science.fits -k OBSID --value 007

# Set HIERARCH / long keyword (--delete and --rename accept the same spelling)
torchfits setkey science.fits -k "ESO DET CHIP1 ID" --value 42
torchfits setkey science.fits --delete "ESO DET CHIP1 ID"

# Apply across all HDUs
torchfits setkey science.fits -k OBSERVER --value "astronomer" -e all

# Rename a keyword card
torchfits setkey science.fits --rename OBJECT=TARGET

# Delete a keyword card
torchfits setkey science.fits --delete TEMPKEY

# Add or update CHECKSUM/DATASUM on every HDU (fitscheck --write)
torchfits setkey science.fits --checksum -e all

# Batch update files from a text file list (@list syntax)
torchfits setkey @file_list.txt -k PROCESSED --value "TRUE" --out-dir /tmp/updated -J 0

# Standard input may be the only path source
printf '%s\n' a.fits b.fits | torchfits setkey --stdin -k PROCESSED --value true
```

---

### `probe`

Inspects local files or peeks at remote FITS headers over HTTP(S) and VOSpace using HTTP Range requests without downloading the full file.
A local probe is the same as [`info`](#info). A remote probe reads the primary
header only and reports one record per URL: `SIMPLE`, `BITPIX`, `NAXIS`,
`NAXIS1` / `NAXIS2` and the source (`http` or `vos`). Local paths and URLs
cannot be mixed in one command (exit `2`).
`--hdu` is local-only, `--header-bytes` and `--timeout` (default 30 seconds) are
remote-only. The first request asks for 28,800 bytes, ten header blocks, and further
ones for the rest of a longer header. `--header-bytes` is the most to read of it, between
2880 and 16777216 (the default). A header that has no `END` card within that limit is an
I/O error rather than a partial result.

```bash
# Probe local file
torchfits probe science.fits

# Peek at remote HTTP header
torchfits probe https://example.edu/survey/galaxy.fits --timeout 15 -f json

# Probe CADC VOSpace URI
torchfits probe vos:username/data/sample.fits
```

---

### `cache`

Manages the disk cache that remote sources (HTTP(S), VOSpace, `s3://`,
`gs://`, `az://`) and staged files land in; see
[Remote sources and caching](api-remote.md) for the layout, the node-local
tier and the budget. `PATTERN` is a glob matched against the source URI or the
entry file name. `--dir DIR` points `ls`, `du`, `derive`, `verify`, `prune`,
`pin` and `unpin` at one cache directory (such as a `stage --to` target).
Without it they act on every managed tier, and all of them but `du` take
`--tier local` or `--tier shared` to pick one.

| Action | Purpose |
|---|---|
| `ls [PATTERN...] [--layout L] [--json]` | List entries: tier, layout (`raw`, `fits`, `blocks`), size, last use, pin flag, source URI |
| `du [--json]` | Bytes, entries, pinned bytes, decoded-entry bytes and budget per tier, and which node-local tier was detected |
| `stage SOURCE... [--to DIR] [-j/--workers N] [--pin] [--refresh] [--manifest PATH] [--decode LAYOUT] [--progress]` | Fetch URLs and copy filesystem paths in parallel (`-j`: transfers at a time, default 32; `--progress`: one `[k/N] fetched SIZE SOURCE` line, `cached` for a hit or `failed`, on stderr per source, where SIZE is the bytes transferred so far by the whole run); prints `SOURCE<TAB>LOCAL-PATH` per source (the decoded entry with `--decode fits` or `--decode blocks`). `@FILE` reads sources from a file |
| `derive LAYOUT [PATTERN...] [--pin]` | Derive the [decoded layout](api-remote.md#decoded-cache-layouts) `fits` or `blocks` from each cached raw entry; prints `SOURCE<TAB>DECODED-PATH`; current entries are reused; exit code 4 when any fails |
| `verify [PATTERN...] [--layout L] [--remove]` | Re-check entries are complete FITS with a matching `DATASUM` (`blocks` entries: every block's CRC-32); exit code 4 when any fails. An entry that is not FITS fails only when its source is (an HTTP download, or a name such as `.fits`, `.fits.gz` or `.fz`), so a staged README or catalog passes |
| `prune [PATTERN...] [--layout L] [--max-bytes SIZE] [--older-than AGE] [--all] [-n/--dry-run]` | Remove unpinned entries, least recently used first; with no criterion, apply `TORCHFITS_CACHE_MAX_BYTES`. `--layout` alone removes every unpinned entry of that layout (`raw` drops downloads whose decoded entries stay usable). What transfers that were cut short have left for more than a day is always cleaned, and so are sidecars and locks without an entry. Files that torchfits did not make stay, for example in a folder of `stage --to` |
| `pin PATTERN...` / `unpin PATTERN...` | Protect entries from eviction (or release them) |

```bash
# Stage a working set to node-local storage before a job's first epoch
torchfits cache stage @files.txt -j 16 --pin --manifest staged.json

# What is cached, and how much space it takes
torchfits cache ls '*legacysurvey*'
torchfits cache du

# Keep the cache under 500 GiB; drop entries unused for two weeks
torchfits cache prune --max-bytes 500G
torchfits cache prune --older-than 2w

# Re-check every entry (exit code 4 on a corrupt one) and drop the bad ones
torchfits cache verify --remove

# Decode once so warm epochs skip tile decompression; drop the downloads
torchfits cache stage @files.txt --decode blocks --pin
torchfits cache derive fits '*legacysurvey*'
torchfits cache prune --layout raw
```

---

## Familiar-Tool Mapping

[CLI recipes](cli-recipes.md) maps the commands of fpack, funpack, imcopy,
fitscopy, fitsverify, fitsdiff, ftools, astropy scripts, STILTS, IRAF and
Gnuastro to the `torchfits` command that does the same job.

## Scripting notes

- No prompts; stable exit codes.
- Every output file (FITS, Parquet, CSV/TSV, Arrow, VOTable, PNG, `copy`,
  `setkey -o`) is written to a hidden temp file beside it and renamed into
  place only when complete, so a failed command leaves an existing OUTPUT
  unchanged and no partial file behind.
- Prefer `-f json` / `jsonl` (or `--json` / `--jsonl`) for automation.
