# CLI Recipes

Every common task of the classic FITS command-line tools, with the
`torchfits` command that replaces it. Paths are examples; `cat.fits` is a
catalog with its table in HDU 1, `mef.fits` a multi-extension image file.
Every flag is in the [CLI reference](cli.md); the same tasks from Python are
in the [Cookbook](cookbook.md).

Unlike the tools of CFITSIO, which refuse a name that exists unless it begins with `!`,
`torchfits` [replaces an output file](cli.md#output-files) without a question.

## fpack / funpack (CFITSIO)

| Task | Classic command | torchfits |
|---|---|---|
| Rice-compress images | `fpack -r img.fits` | `torchfits compress img.fits img.fits.fz --algorithm RICE_1` |
| GZIP, shuffled GZIP, Hcompress, PLIO | `fpack -g` / `-g2` / `-h` / `-p` | `--algorithm GZIP_1` / `GZIP_2` / `HCOMPRESS_1` / `PLIO_1` |
| Tile shape; whole image as one tile | `fpack -t 100,100` / `fpack -w` | `--tile 100,100` / `--tile=-1,-1` |
| Float quantization; fixed dither seed | `fpack -q 16`; `fpack -qN 16` (seed `N`) | `-q 16`; `-q 16 --dither-seed N` |
| Keep zeros exact; no dither | `fpack -qz 4` / `fpack -q0 4` | `--quantize-method subtractive_dither_2` / `no_dither` |
| Lossless floats | `fpack -g2 -q 0` | `torchfits compress img.fits img.fits.fz --algorithm GZIP_2 -q 0` |
| Integer image as quantized floats | `fpack -i2f -q 4` | `--int-to-float -q 4` |
| Compress tables too / only tables | `fpack -table` / `fpack -tableonly` | `--table` / `--table-only` |
| Batch, writing `NAME.fz` | `fpack *.fits` | `torchfits compress *.fits --out-dir packed -J 0` |
| List the contents | `fpack -L img.fits.fz` | `torchfits info img.fits.fz` |
| Uncompress | `funpack img.fits.fz` | `torchfits decompress img.fits.fz img.fits` |
| Batch uncompress, writing `NAME` | `funpack *.fz` | `torchfits decompress *.fz --out-dir unpacked -J 0` |
| Uncompress only some HDUs | `funpack -E 2 mef.fits.fz` | `torchfits cutout 'mef.fits.fz[2]' ccd2.fits` or `torchfits decompress mef.fits.fz --split hdu -e 2 --out-dir out` |
| Compression test statistics | `fpack -T img.fits` | `torchfits compress -T img.fits` (`--json` for records) |
| Replace the input / delete it afterwards | `fpack -F img.fits` / `fpack -D img.fits` | `torchfits compress -F img.fits` / `torchfits compress -D img.fits` (`-D` writes `img.fits.fz`) |
| The same when uncompressing | `funpack -F` / `funpack -D` | `torchfits decompress -F` / `torchfits decompress -D` |

An HDU that carries checksums gets fresh ones, and a compressed HDU keeps the
original's as `ZHECKSUM`/`ZDATASUM`, which `decompress` restores as funpack
does. Unlike fpack, `compress` does not add checksums to HDUs that have none
(see [`compress`](cli.md#compress)).

## imcopy and fitscopy (CFITSIO)

| Task | Classic command | torchfits |
|---|---|---|
| Copy a file | `imcopy in.fits out.fits` | `torchfits copy in.fits out.fits` |
| Image section (1-based, inclusive) | `imcopy 'in.fits[101:200,1:50]' out.fits` | `torchfits cutout 'in.fits[101:200,1:50]' out.fits` |
| Section of an extension | `imcopy 'in.fits[1][101:200,1:50]' out.fits` | `torchfits cutout 'in.fits[1][101:200,1:50]' out.fits` |
| Binned or flipped section | `imcopy 'in.fits[1:400:2,-*]' out.fits` | `torchfits cutout 'in.fits[1:400:2,-*]' out.fits` |
| Extract one extension as a file | `imcopy 'mef.fits[3]' ccd3.fits` | `torchfits copy mef.fits ccd3.fits -e 3` (bytes kept; a compressed image stays compressed) or `torchfits cutout 'mef.fits[3]' ccd3.fits` (expanded) |
| Keep some HDUs, drop others | `ftcopy` / `ftdelhdu` | `torchfits copy mef.fits subset.fits -e 0,2,5` |
| Compress or expand while copying | `imcopy in.fits 'out.fits[compress R]'` | `torchfits compress` / `torchfits decompress` |
| Row filter | `fitscopy 'cat.fits[1][MAG < 18]' out.fits` | `torchfits convert cat.fits out.fits -w "MAG < 18"` |
| Column projection | `fitscopy 'cat.fits[1][col RA;DEC]' out.fits` | `torchfits convert cat.fits out.fits -c RA,DEC` |
| Row range | `fitscopy 'cat.fits[1][#row <= 1000]' out.fits` | `torchfits convert cat.fits out.fits --row-slice :1000` |
| Filter + projection to Parquet/CSV | `fitscopy` then another tool | `torchfits convert cat.fits out.parquet -w "MAG < 18" -c RA,DEC,MAG` |

`fitscopy` keeps the other HDUs of the file around the filtered table;
`convert` writes the selected table only (with its `EXTNAME`, column cards and
other keywords). `copy` never interprets a `[...]` filter: it refuses one
instead of copying the whole file.

## fitsverify, fitscheck and fitsdiff

| Task | Classic command | torchfits |
|---|---|---|
| Check FITS standard conformance | `fitsverify in.fits` | `torchfits verify --strict in.fits` |
| Short verdict for many files | `fitsverify -q *.fits` | `torchfits verify --strict *.fits -J 0` (one line per HDU; exit `4` on any error) |
| Errors only | `fitsverify -e in.fits` | `torchfits verify --strict in.fits` (warnings are listed but never fail) |
| Verify checksums | `fitscheck in.fits` / `ftchecksum in.fits` | `torchfits verify in.fits` |
| Write or update checksums | `fitscheck --write in.fits` / `ftchecksum in.fits update+` | `torchfits setkey in.fits --checksum -e all` |
| Compressed or remote files | `fitsverify in.fits.gz` | `torchfits verify --strict in.fits.gz` (also `.bz2` and `https://` URLs) |
| Compare two files | `fitsdiff a.fits b.fits` | `torchfits diff a.fits b.fits` |
| Ignore keywords / comments | `fitsdiff -k DATE,ORIGIN -c '*' a.fits b.fits` | `torchfits diff a.fits b.fits --ignore-keyword DATE,ORIGIN --ignore-comment '*'` |
| Numerical tolerance | `fitsdiff -r 1e-6 -a 1e-9 a.fits b.fits` | `torchfits diff a.fits b.fits --rtol 1e-6 --atol 1e-9` |
| Ignore HDUs / table columns | `fitsdiff -u WHT -f FLUX_ERR a.fits b.fits` | `torchfits diff a.fits b.fits --ignore-hdus WHT --ignore-fields FLUX_ERR` |

`verify --strict` makes fitsverify's header and file-structure checks, not its
data-content checks; [`verify`](cli.md#verify) lists both, and the verdict
(pass/fail) matched fitsverify's on the torchfits-harness corpus and on every
deliberately broken test fixture. `fitsdiff` counts an ignored keyword in the
number of header cards; `diff` removes it before comparing.

## ftools and astropy scripts

| Task | Classic command | torchfits |
|---|---|---|
| HDU summary | `fitsinfo in.fits` / `fstruct in.fits` | `torchfits info in.fits` |
| Header listing | `ftlist in.fits H` / `fitsheader in.fits` | `torchfits header in.fits` |
| Some keywords of some HDUs | `fitsheader -e 1 -k OBJECT -k 'NAXIS*' in.fits` | `torchfits header in.fits -e 1 -k OBJECT -k 'NAXIS*'` |
| Keyword table across files | `fitsheader -t -k OBJECT *.fits` / `dfits` piped to `fitsort` | `torchfits header *.fits --keyword-table -k OBJECT` |
| Table columns | `ftlist cat.fits C` / `fstruct` | `torchfits table cat.fits -n 0` |
| Table rows, some columns | `ftlist 'cat.fits[1]' T columns=RA,DEC rows=1-10` | `torchfits table cat.fits -c RA,DEC -n 10` |
| Table rows as CSV | `ftlist ... T > out.txt` / `stilts tcopy ofmt=csv` | `torchfits convert cat.fits out.csv -c RA,DEC --row-slice :10` |
| Add, change, rename, delete keywords | `fthedit 'in.fits[1]' OBJECT a M31` / `... OBJECT d` | `torchfits setkey in.fits -e 1 -k OBJECT --value M31` / `--delete OBJECT` / `--rename OLD=NEW` |
| Select rows | `ftselect 'cat.fits[1]' out.fits 'MAG < 18'` | `torchfits convert cat.fits out.fits -w "MAG < 18"` |
| Append the rows of several tables | `ftmerge a.fits[1],b.fits[1] out.fits` | `torchfits convert a.fits b.fits out.fits` |
| Image arithmetic | `ftimgcalc` / IRAF `imarith` | `torchfits arith a.fits b.fits --op sub -o diff.fits` |

`fthedit 'in.fits[1]' @edits.txt` applies many edits from a template file;
`torchfits setkey in.fits -e 1 --template edits.txt` reads the same syntax
(`KEY = value / comment`, `-KEY`, `-OLD NEW`, `HISTORY text`,
`COMMENT text`; see [`setkey`](cli.md#setkey)).

## STILTS (`tcopy`, `tpipe`, `tcat`)

| Task | Classic command | torchfits |
|---|---|---|
| Format conversion | `stilts tcopy in=cat.fits out=cat.csv` | `torchfits convert cat.fits cat.csv` (also `.parquet`, `.arrow`, `.tsv`, `.vot`, `.fits`) |
| VOTable output | `stilts tcopy in=cat.fits out=cat.vot ofmt=votable` | `torchfits convert cat.fits cat.vot` |
| Row selection | `stilts tpipe in=cat.fits cmd='select "MAG < 18"' out=b.fits` | `torchfits convert cat.fits b.fits -w "MAG < 18"` |
| Keep columns | `stilts tpipe in=cat.fits cmd='keepcols "RA DEC"' out=c.fits` | `torchfits convert cat.fits c.fits -c RA,DEC` |
| First N rows | `stilts tpipe in=cat.fits cmd='head 100' out=h.fits` | `torchfits convert cat.fits h.fits --row-slice :100` |
| Row range (1-based, inclusive) | `stilts tpipe in=cat.fits cmd='rowrange 101 200' out=r.fits` | `torchfits convert cat.fits r.fits --row-slice 100:200` (0-based, half-open) |
| Concatenate tables | `stilts tcat in=a.fits in=b.fits out=ab.fits` | `torchfits convert a.fits b.fits ab.fits` |
| Metadata, row count | `stilts tpipe in=cat.fits omode=meta` / `omode=count` | `torchfits table cat.fits -n 0` |

STILTS's `head` applies after a preceding `select`; `--row-slice` applies
before `--where` (as `table.read(row_slice=, where=)` does).

## IRAF, Gnuastro and WCSTools

| Task | Classic command | torchfits |
|---|---|---|
| Image statistics | IRAF `imstat` / `aststatistics` | `torchfits stats in.fits` |
| Crop a region | `astcrop` / IRAF `imcopy in.fits[x1:x2,y1:y2]` | `torchfits cutout 'in.fits[101:200,1:50]' out.fits` |
| Stretch or rescale pixels | IRAF `imfunction` | `torchfits transform in.fits --name LogStretch -o out.fits` |
| Edit keywords | IRAF `hedit` / WCSTools `modhead` | `torchfits setkey in.fits -k OBJECT --value M31` |
| Table schema and rows | `asttable` | `torchfits table cat.fits -n 10` |
| Render a colour image | `astconvertt` | `torchfits convert g.fits r.fits i.fits -o rgb.png --to png` |
| Peek at a remote header | -- | `torchfits probe https://example.edu/image.fits` |

## Not in the CLI: use Python

These tasks have no torchfits command on purpose: they are one or two lines of
Python on the arrays and Arrow tables torchfits returns.

- **Pixel expressions (`imexpr`, `ftimgcalc` expressions, `fitscopy` image
  calculator).** The CLI has no expression language: `torchfits.read`
  returns a tensor, so the expression is PyTorch code:

  ```bash
  python -c "import torchfits as tf; a, b = tf.read('a.fits').float(), tf.read('b.fits').float(); tf.write('ratio.fits', (a - b) / b.clamp(min=1), header=tf.read_header('a.fits'), overwrite=True)"
  ```

  ```python
  import torchfits

  a = torchfits.read("a.fits").float()
  torchfits.write("masked.fits", a.where(a > 100, float("nan")), overwrite=True)
  ```

  `.float()` makes integer images safe to compute on: an unsigned 16-bit
  image reads as `torch.uint16`, for which PyTorch implements few operations
  (use `.double()` to keep float64 precision).

- **Computed columns, sorting, column joins (`fitscopy [col X = ...]`,
  `ftsort`, `ftpaste`, STILTS `addcol` / `sort`).** Read Arrow tables, combine
  them with `pyarrow.compute`, and write the result:

  ```python
  import pyarrow.compute as pc
  import torchfits

  a = torchfits.table.read("a.fits")
  b = torchfits.table.read("b.fits", columns=["FLUX"])  # same rows as a
  t = a.append_column("FLUX", b.column("FLUX"))
  t = t.append_column("COLOR", pc.subtract(t["MAG_G"], t["MAG_R"]))
  torchfits.table.write("ab.fits", t.sort_by("RA"), overwrite=True)
  ```

- **Histograms and binned images (`fitscopy [bin X,Y]`)**: `torch.histogramdd`
  or `numpy.histogram2d` on the columns, written with `torchfits.write`.
- **Cross-matching and joins on keys (STILTS `tmatch2`, `tjoin`)**: out of
  scope for torchfits; use astropy, pandas or polars on the Arrow tables.
- **VOTable, ECSV or other input formats**: torchfits reads FITS; write FITS
  from astropy (`Table.read(...).write("x.fits")`) first.
