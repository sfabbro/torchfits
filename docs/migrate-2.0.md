# Upgrading to 2.0

torchfits 2.0 opens local files only, and fetches remote ones with its own
code. Some file names and URLs that 1.4 passed on to CFITSIO now raise an error
that names the replacement. Nothing changes for plain file names, for
`file.fits[2]`, `file.fits[SCI]`, `file.fits[SCI,1]` and image sections such as
`file.fits[SCI][1:100,1:200]`, or for reads of `http(s)://`, `s3://`, `gs://`,
`az://` and `vos:` URLs.

## File names

These raise `ValueError`:

| 1.4 | 2.0 |
|---|---|
| Rows by an expression: `cat.fits[1][MAG < 18]` | `table.read(path, hdu=1, where="MAG < 18")` |
| Columns: `cat.fits[1][col RA;DEC]` | `table.read(path, hdu=1, columns=["RA", "DEC"])`; compute new columns from the result |
| Histograms: `cat.fits[1][bin X,Y]` | `torch.histogramdd` of the columns |
| Pixel expressions: `img.fits[pix X*2]` | read the image and compute with the tensor |
| An image in a table cell: `cat.fits[CAT;IMG(3)]` | `table.read(path, hdu="CAT", columns=["IMG"], rows=[2])` |
| A copy on opening: `in.fits(copy.fits)[1]` | `torchfits copy in.fits copy.fits` |
| Compression in a name: `img.fits[compress]` | `write(path, data, compress="RICE_1")` |
| A section after `+2`: `img.fits+2[1:10,1:10]` | `img.fits[2][1:10,1:10]` |
| Raw binary arrays: `data.bin[b512,512]` | `numpy.fromfile` |
| An extension whose name looks like such an array: `img.fits[R1]` | `hdu="R1"` |
| IRAF images: `x.imh` | convert to FITS first, with IRAF's `wfits` |
| An edit of a section: `table.append_rows("img.fits[1:5,1:5]", ...)` | the name of the file; [`write_subset()`](api-core-io.md#write_subset) changes a window of an image |

An edit of a section seemed to work in 1.4, but changed a copy in memory.

A section on a table (`cat.fits[1][1:100]`) is still an error; use
`table.read(path, hdu=1, row_slice=(0, 100))`.

`-`, `stdin` and names that start with `mem:` are the names of files. The
command-line tools still read lists of paths from standard input
([`--stdin`](cli.md#global-options-flags)).

## URLs

| 1.4 | 2.0 |
|---|---|
| `ftp://`, `ftps://`, `root://`, `gsiftp://` | `UnsupportedURLSchemeError` (a `ValueError`): download the file first |
| `mem://`, `shmem://`, `stdin://`, `httpmem://` and CFITSIO's other schemes | the same error: pass a file name or the `http(s)://` URL |
| `torchfits.open(url)`, and reads that cannot fetch parts of the file, downloaded an `http(s)://` file at every call | downloaded once, into the [remote cache](api-remote.md#cache-layout-and-tiers); `stage(url, refresh=True)` fetches it again |
| `url[1][1:100,1:200]` for `http(s)://` only | for `s3://`, `gs://`, `az://` and `vos:` URLs too |
| `https://` needed a build with libcurl | works in every build |
| An `@` anywhere in an `http(s)://` URL was refused | only credentials (`https://user:password@host/`) are refused: set [`TORCHFITS_HTTP_AUTHORIZATION`](architecture.md#environment-variables) |
