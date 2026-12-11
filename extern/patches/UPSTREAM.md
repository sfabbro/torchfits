# CFITSIO upstream reports

Draft bug reports for HEASARC's CFITSIO issue tracker
(github.com/HEASARC/cfitsio): one per CFITSIO defect that a patch in this
directory fixes and upstream `develop` does not, plus three `fpack -table` /
`funpack` defects torchfits works around without a patch. None has been
sent yet. Each torchfits-only patch header names its report (`§N`). When an
upstream release carries a fix, the 1.4.x release that vendors it drops the
patch ([`docs/release.md`](../../docs/release.md)).

Every reproducer below was run on 2026-11-29 against an **unpatched
cfitsio-4.7.0** (the tarball `extern/VERSIONS.txt` pins, built with
`-fsanitize=address,undefined`, or `-fsanitize=thread` for section 13) and
against torchfits' patched tree; the "4.7.0" and "patched" lines quote those
runs. Upstream `develop` was checked at 6b69524 (2026-11-23) by reading the
code. The three `fpack`/`funpack` reports were also run with conda-forge
cfitsio 4.6.4.

Build a reproducer with, for example:

```bash
cc -g repro.c -I<cfitsio> -L<cfitsio> -lcfitsio -lz -lm -lpthread -o repro
```

## Index

| # | Report | torchfits patch | Kind |
|---|---|---|---|
| 1 | NAXIS >= 100 overflows `imgnaxis[]` in `ffpinit` | `cfitsio-4.7.0-image-naxis-cache.patch` | heap overflow |
| 2 | Truncated gzip tile: `uncompress2mem_from_mem` loops forever | `cfitsio-4.7.0-zcompress-truncated-input.patch` | hang |
| 3 | HCOMPRESS encoder writes past its output buffer | `cfitsio-4.7.0-hcompress-bounds.patch` | heap overflow |
| 4 | HCOMPRESS tile buffer too small for noisy data | `cfitsio-4.7.0-hcompress-bufsize.patch` | spurious error 413 |
| 5 | PLIO tile buffer too small for incompressible data | `cfitsio-4.7.0-plio-cbuf.patch` | heap overflow |
| 6 | BZIP2_1: negative buffer size for float images; unchecked tile length | `cfitsio-4.7.0-bzip2.patch` | bug + feature |
| 7 | IRAF `.imh` path of 66+ characters crashes `iraftofits` | `cfitsio-4.7.0-iraffits-header-limits.patch` | crash |
| 8 | `ffflsh` drops the error of the final flush | `cfitsio-4.7.0-flush-write-error.patch` | silent data loss |
| 9 | `in.fits(out.fits)` output name races with other opens | `cfitsio-4.7.0-drvrfile-outfile-tls.patch` | wrong output file |
| 10 | `http://` URL with `@` in the path or query goes to another host | `cfitsio-4.7.0-http-userinfo-authority.patch` | wrong host |
| 11 | HTTP redirect: `strstr` finds a URL inside a relative `Location` | `cfitsio-4.7.0-http-redirect-host.patch` | wrong host |
| 12 | HTTP error message formats an uninitialised buffer | `cfitsio-4.7.0-http-header-recbuf.patch` | uninitialised read |
| 13 | Data races in the reentrant build (five patches) | `-pthread-status`, `-file-close-lock`, `-mem-close-lock`, `-randoms-publish`, `-thread-safe-lazy-init` | data races |
| 14 | HCOMPRESS coder serialised by the global lock | `cfitsio-4.7.0-hcompress-reentrant.patch`, `-hdecompress-reentrant.patch` | performance |
| 15 | Build: `NIOBUF` / `MINDIRECT` cannot be overridden | `cfitsio-4.7.0-niobuf-guards.patch` | build |
| 16 | API: file descriptor of a disk-file handle | `cfitsio-4.7.0-diskfile-fd.patch` | feature request |
| 17 | `funpack` corrupts the heap on a compressed `PA` column | none (documented limit) | heap overflow |
| 18 | PCOUNT does not count a `THEAP` gap (writer and `fpack -table`) | none (reader tolerates it) | invalid output |
| 19 | `fpack -table` labels complex columns `GZIP_2` without shuffling | none (documented limit) | unreadable output |
| 20 | `ZNAXISn = 0` with `ZTILEn = 1` divides by zero on open | `cfitsio-4.7.0-znaxis-zero-tiles.patch` | crash (SIGFPE) |
| 21 | Undefined behaviour in the RICE and HCOMPRESS coders (UBSan) | none (suppressed in the sanitizer lane) | undefined behaviour |
| 22 | `ffgttb` returns 0 for a non-integer NAXIS1/NAXIS2: `ffbinit` uses uninitialised TFIELDS | `cfitsio-4.7.0-getkey-naxes-status.patch` | huge allocation, uninitialised read |
| 23 | `ZDITHER0` near `INT32_MAX` (or negative) reads before the dither table | `cfitsio-4.7.0-zdither0-range.patch` | heap out-of-bounds read (SIGSEGV) |
| 24 | Absolute quantization: out-of-range casts for large values and all-null tiles; `FnNoise3` miscounts good pixels | `cfitsio-4.7.0-quantize-tile-extrema.patch`, `-quantize-tile-ngood.patch` | wrong pixel values, undefined behaviour |
| 25 | `hputcom()` parses an unterminated copy of an IRAF header card | `cfitsio-4.7.0-iraffits-terminate-card.patch` | stack out-of-bounds read |
| 26 | `NET_SetSocketAddress` resolves hosts with `gethostbyname` | `cfitsio-4.7.0-net-address-alignment.patch` | not thread-safe |
| 27 | RICE_1 decoders read the bit stream one byte at a time | `cfitsio-4.7.0-ricecomp-word-decode.patch` | performance |

Backports of upstream `develop` commits need no report; drop each with the
first release that contains its commits (listed in each patch header):
`copy-image-section-naxis`, `getcol-ndim`, `getcols-vla-strings`,
`getkey-tfields`, `group-grplc-length`, `hdecompress-input-bounds`,
`iraffits-bounds`, `ricecomp-input-bounds`.

---

## 1. NAXIS >= 100 overflows `FITSfile.imgnaxis[]` in `ffpinit()`

**Patch:** `extern/patches/cfitsio-4.7.0-image-naxis-cache.patch`
(the bug is still in `develop` 6b69524).

**Symptom.** `ffpinit()` accepts up to 999 NAXISn values (the FITS limit) and
caches every one in `FITSfile.imgnaxis[]`, which holds 99. An image HDU with
NAXIS >= 100 writes past the array over the following `FITSfile` members
(`tfield`, ..., `tableptr`): heap corruption on `fits_open_file`, before the
caller can check NAXIS. NAXIS = 999 overruns the allocation.

**Reproducer** (`./naxis 100`, `./naxis 999`):

```c
/* NAXIS >= 100 overflows FITSfile.imgnaxis[99] in ffpinit(): the values past
   index 98 overwrite the following FITSfile members (tfield ... tableptr).
   NAXIS = 999 crashes in fits_open_file (SIGSEGV). Usage: ./naxis [NAXIS] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fitsio.h"

int main(int argc, char **argv) {
    static char block[2880 * 30];
    int naxis = argc > 1 ? atoi(argv[1]) : 999;
    int n = 0, i, status = 0;
    fitsfile *f;
    FILE *out;
    memset(block, ' ', sizeof block);
#define CARD(...) (snprintf(block + 80 * n, 81, __VA_ARGS__), block[80 * n + strlen(block + 80 * n)] = ' ', n++)
    CARD("%-8s= %20s", "SIMPLE", "T");
    CARD("%-8s= %20d", "BITPIX", 8);
    CARD("%-8s= %20d", "NAXIS", naxis);
    for (i = 1; i <= naxis; i++) {
        char key[16];
        snprintf(key, sizeof key, "NAXIS%d", i);
        CARD("%-8s= %20d", key, 1);
    }
    CARD("%-80s", "END");
    out = fopen("naxis.fits", "wb");
    fwrite(block, 1, ((n * 80 + 2879) / 2880) * 2880, out);
    for (i = 0; i < 2880; i++) fputc(0, out);  /* 1 data byte, padded */
    fclose(out);

    fits_open_file(&f, "naxis.fits", READONLY, &status);
    printf("fits_open_file status = %d\n", status);
    if (!status) fits_close_file(f, &status);
    return 0;
}
```

- 4.7.0, NAXIS = 100: `fitscore.c:4622: runtime error: index 99 out of bounds for type 'LONGLONG [99]'` (UBSan), then `status = 0`.
- 4.7.0, NAXIS = 999: `AddressSanitizer: heap-buffer-overflow ... fitscore.c:4622 in ffpinit`.
- patched: `fits_open_file status = 212` (`BAD_NAXIS`).

**Suggested fix.** Reject `naxis > 99` with `BAD_NAXIS` in `ffpinit()` (the
patch), or size `imgnaxis[]` for 999 axes.

## 2. A truncated gzip stream makes `uncompress2mem_from_mem()` loop forever

**Patch:** `extern/patches/cfitsio-4.7.0-zcompress-truncated-input.patch`
(the bug is still in `develop` 6b69524).

**Symptom.** `uncompress2mem_from_mem()` treats `Z_BUF_ERROR` as "output
buffer full" and grows the buffer by `BUFFINCR`, but zlib also returns it when
the input ends before the stream does. A truncated `GZIP_1`/`GZIP_2` tile (or
any truncated in-memory gzip stream) therefore never returns while its
address space grows without bound. The file-based `uncompress2mem()` already
stops when `avail_in` reaches 0.

**Reproducer:**

```c
/* A truncated gzip stream decompressed from memory never terminates:
   uncompress2mem_from_mem() grows the output buffer forever on Z_BUF_ERROR. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "fitsio.h"
#include "fitsio2.h"

int main(void) {
    size_t n = 100000, zsize = n, outsize = 1000, filesize = 0;
    char *src = malloc(n), *z = malloc(n), *out = malloc(outsize);
    int status = 0, i;
    setvbuf(stdout, NULL, _IONBF, 0);
    for (i = 0; i < (int) n; i++) src[i] = (char) (i * 7);
    compress2mem_from_mem(src, n, &z, &zsize, realloc, &filesize, &status);
    printf("compressed %zu -> %zu bytes, status %d\n", n, filesize, status);
    alarm(10);  /* SIGALRM after 10 s: the call below does not return,
                   its output buffer grows by BUFFINCR every pass */
    uncompress2mem_from_mem(z, filesize / 2, &out, &outsize, realloc, &filesize, &status);
    printf("uncompress2mem_from_mem(truncated) status = %d\n", status);
    return 0;
}
```

- 4.7.0: prints the first line, then hangs until `SIGALRM` kills it.
- patched: `uncompress2mem_from_mem(truncated) status = 414`.

**Suggested fix.** When `inflate` returns `Z_BUF_ERROR` with
`avail_in == 0` and `avail_out > 0`, end the stream and return
`DATA_DECOMPRESSION_ERR` (414) instead of growing the buffer.

## 3. The HCOMPRESS encoder writes past its output buffer

**Patch:** `extern/patches/cfitsio-4.7.0-hcompress-bounds.patch`.

**Symptom.** `output_nbits()`, `output_nybble()` and `done_outputing_bits()`
clamp the byte counter at `noutmax` but still store `outfile[noutchar]`, one
byte past the buffer once it is reached, and `output_nnybble()` (the
bit-plane bitmap) has no bound at all. HCOMPRESS of a small tile of
high-entropy 32-bit integers (a 4x4 tile of full-range `int32`) runs past the
`nx*4.4+26`-byte tile buffer and corrupts the heap.

**Reproducer** (also covers report 4):

```c
/* HCOMPRESS_1 of full-range noise: the encoder writes past its tile buffer
   (4x4 int32 tiles) and the buffer is too small for 16x16 int16 tiles. */
#include <stdio.h>
#include <stdlib.h>
#include "fitsio.h"

static int run(const char *name, int bitpix, int dtype, long tile) {
    long naxes[2] = {64, 64}, tiles[2] = {tile, tile};
    int status = 0, i;
    fitsfile *f;
    void *pix = malloc(64 * 64 * 4);
    srand(1);
    for (i = 0; i < 64 * 64; i++) {
        if (dtype == TINT) ((int *) pix)[i] = (int) (((unsigned) rand() << 16) ^ (unsigned) rand());
        else ((short *) pix)[i] = (short) rand();
    }
    remove(name);
    fits_create_file(&f, name, &status);
    fits_set_compression_type(f, HCOMPRESS_1, &status);
    fits_set_tile_dim(f, 2, tiles, &status);
    fits_create_img(f, bitpix, 2, naxes, &status);
    fits_write_img(f, dtype, 1, 64 * 64, pix, &status);
    fits_close_file(f, &status);
    printf("%s: status = %d\n", name, status);
    free(pix);
    return status;
}

int main(void) {
    run("h_int32_4x4.fits", LONG_IMG, TINT, 4);     /* heap overflow (ASan) */
    run("h_int16_16x16.fits", SHORT_IMG, TSHORT, 16); /* status 413 / overflow */
    return 0;
}
```

- 4.7.0: `AddressSanitizer: heap-buffer-overflow ... fits_hcompress.c:1148 in output_nybble` on the first image.
- patched (with report 4's patch too): `h_int32_4x4.fits: status = 0`, `h_int16_16x16.fits: status = 0`. This patch alone turns the overflow into a clean status 413.

**Suggested fix.** Drop writes at or past `noutmax` in every output routine
(the encoder already reports the full buffer as status 413).

## 4. The HCOMPRESS tile buffer is too small for noisy data

**Patch:** `extern/patches/cfitsio-4.7.0-hcompress-bufsize.patch` (applies on
top of report 3's).

**Symptom.** `imcomp_calc_max_elem()` sizes the compressed-tile buffer as
`nx*2.2+26` (8/16-bit) or `nx*4.4+26` bytes, from "empirical evidence" of at
most 10% growth. Lossless HCOMPRESS of full-range noise needs more (measured:
up to 2.3 / 4.5 bytes per pixel on 16x16 tiles, about 6 / 10 on 4x4 tiles), so
such images fail to compress: with report 3 fixed, cleanly with status 413;
without it, by overrunning the buffer.

**Reproducer:** the second image of report 3's program (16x16 tiles of
full-range `int16`).

**Suggested fix.** Size the buffer `nx*3+1024` (8/16-bit) / `nx*5.5+2048`
(32-bit) bytes, as the patch does; a tile that still does not fit keeps
failing cleanly through report 3's checks.

## 5. The PLIO tile buffer is too small for incompressible data

**Patch:** `extern/patches/cfitsio-4.7.0-plio-cbuf.patch`.

**Symptom.** `imcomp_calc_max_elem()` has no `PLIO_1` case and returns
`nx * sizeof(int)`. `pl_p2li()` writes up to three shorts per pixel (a 2-word
value change when `|delta| > 4095`, then a run word) plus an 8-word header,
so a line whose every pixel changes by more than 4095 overflows the buffer.

**Reproducer:**

```c
/* PLIO_1 overflows its compressed-tile buffer on incompressible data:
   imcomp_calc_max_elem() sizes it nx * sizeof(int), but pl_p2li() writes up
   to 3 shorts per pixel (a 2-word value change when |delta| > 4095, then a
   run word) plus an 8-word header. Pixels alternating between 100 and 9000
   hit that worst case on every pixel. */
#include <stdio.h>
#include "fitsio.h"

int main(void) {
    static int pix[1024];
    long naxes[2] = {1024, 1};
    int status = 0, i;
    fitsfile *f;
    for (i = 0; i < 1024; i++) pix[i] = (i % 2) ? 9000 : 100;
    remove("plio.fits");
    fits_create_file(&f, "plio.fits", &status);
    fits_set_compression_type(f, PLIO_1, &status);
    fits_create_img(f, LONG_IMG, 2, naxes, &status);
    fits_write_img(f, TINT, 1, 1024, pix, &status);
    fits_close_file(f, &status);
    printf("status = %d\n", status);
    return 0;
}
```

- 4.7.0: `AddressSanitizer: heap-buffer-overflow ... pliocomp.c:104 in pl_p2li`.
- patched: `status = 0`.

**Suggested fix.** Add `else if (comptype == PLIO_1) return nx * sizeof(short) * 3 + 32;`.

## 6. `BZIP2_1`: a negative buffer size for float images, and unchecked tile lengths

**Patch:** `extern/patches/cfitsio-4.7.0-bzip2.patch`.

**Symptom.** `BZIP2_1` is a registered `ZCMPTYPE`, but the calls to
`BZ2_bzBuffToBuffCompress` / `BZ2_bzBuffToBuffDecompress` are commented out
("not supported in the public release"), so CFITSIO can neither write nor
read it. Re-enabling them (torchfits builds with bzip2) exposes two bugs:
`imcomp_calc_max_elem()` computes the `BZIP2_1` buffer as
`nx * 1.01 * zbitpix / 8. + 601`, negative for a float image (`zbitpix < 0`);
and the decompressor does not check that the stream filled the tile, so a
short stream leaves uninitialised pixels.

**Reproducer** (not run: it needs the calls re-enabled). With them,
`fits_set_compression_type(f, BZIP2_1, ...)`, `fits_create_img(f,
FLOAT_IMG, ...)` and `fits_write_img` size the tile buffer from
`zbitpix = -32`: a negative size.

**Suggested fix.** Use `abs(zbitpix)` in the size formula; compare the
decompressed length with `tilelen * bytes_per_pixel` and fail with
`DATA_DECOMPRESSION_ERR` otherwise; guard the calls with `HAVE_BZIP2` (a
CMake/configure option) instead of comments, as the patch does.

## 7. An IRAF `.imh` path of 66 characters or more crashes `iraftofits()`

**Patch:** `extern/patches/cfitsio-4.7.0-iraffits-header-limits.patch`
(the bug is still in `develop` 6b69524).

**Symptom.** `hputcom()` puts a keyword comment after the quoted value. When
the value reaches column 78 or 79 (`hputs` truncates strings to 67
characters) the comment start is past the end of the card, `lcom = v2 - c1`
is negative and `strncpy()` gets a huge `size_t` length. `iraftofits()`
stores the `.imh` path in `IMHFILE` and the `.pix` path in `PIXFILE` this
way, so opening any IRAF image whose path is 66 characters or longer crashes.
Second bug in the same patch: `iraftofits()` finds the end of the converted
header with `ksearch(fitsheader, "END")`, which scans only the first 57600
bytes; a user area of more than about 700 lines puts END past them and
`NULL + 80` is used as the end of the header.

**Reproducer:**

```c
/* Opening an IRAF image whose .imh path is 66 characters or longer crashes
   iraftofits(): hputcom() computes a negative comment length for the
   IMHFILE/PIXFILE cards and strncpy()s with it. Writes a 3x4 TY_SHORT IRAF
   v2 image named n...n.imh (62 'n') and opens it as "<name>.imh[0]". */
#include <stdio.h>
#include <string.h>
#include "fitsio.h"

static void be32(unsigned char *p, int v) {
    p[0] = (unsigned char) (v >> 24); p[1] = (unsigned char) (v >> 16);
    p[2] = (unsigned char) (v >> 8);  p[3] = (unsigned char) v;
}

int main(void) {
    char base[63], imh[80], pixname[80], open_name[96];
    unsigned char hdr[2046] = {0}, pixhdr[1024] = {0}, pix[24];
    int status = 0, i;
    fitsfile *f;
    FILE *out;
    memset(base, 'n', 62);
    base[62] = '\0';
    snprintf(imh, sizeof imh, "%s.imh", base);      /* 66 characters */
    snprintf(pixname, sizeof pixname, "%s.pix", base);
    memcpy(hdr, "imhv2", 5);
    be32(hdr + 10, 3);                               /* TY_SHORT */
    be32(hdr + 18, 2);                               /* naxis */
    be32(hdr + 22, 3); be32(hdr + 26, 4);            /* axis lengths */
    be32(hdr + 50, 3); be32(hdr + 54, 4);            /* physical lengths */
    be32(hdr + 86, 513);                             /* pixel offset */
    memcpy(hdr + 126, pixname, strlen(pixname));
    out = fopen(imh, "wb"); fwrite(hdr, 1, sizeof hdr, out); fputc(0, out); fclose(out);
    memcpy(pixhdr, "impv2", 5);
    for (i = 0; i < 12; i++) { pix[2 * i] = 0; pix[2 * i + 1] = (unsigned char) i; }
    out = fopen(pixname, "wb"); fwrite(pixhdr, 1, 1024, out); fwrite(pix, 1, 24, out); fclose(out);

    snprintf(open_name, sizeof open_name, "%s[0]", imh);
    fits_open_file(&f, open_name, READONLY, &status);
    printf("fits_open_file(%zu-character .imh) status = %d\n", strlen(imh), status);
    if (!status) fits_close_file(f, &status);
    return 0;
}
```

- 4.7.0: `AddressSanitizer: negative-size-param: (size=-1) ... in strncpy`.
- patched: `fits_open_file(66-character .imh) status = 0`.

**Suggested fix.** In `hputcom()`, leave the comment out when the card has no
room for it; in `iraftofits()`, use the END card it has just written instead
of searching for it.

## 8. `ffflsh()` ignores the result of the final system flush

**Patch:** `extern/patches/cfitsio-4.7.0-flush-write-error.patch`.

**Symptom.** `ffflsh()` calls `ffflushx()` and drops its result. The disk-file
driver writes with `fwrite()`, which usually only fills the stdio buffer, so a
write that fails (`EFBIG`, `ENOSPC`, `EIO`) surfaces at `fflush()`: the error is
lost and `fits_close_file()` returns success for a file whose last blocks were
never written.

**Reproducer:**

```c
/* A write that fails at the stdio flush is not reported by ffclos(). */
#include <signal.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include "fitsio.h"

int main(void) {
    static int pix[1000 * 1000];
    long naxes[2] = {1000, 1000};
    /* Files may not exceed the final size minus 1000 bytes: every write
       but the last stdio flush succeeds. */
    const long full = 2880 + ((4000000L + 2879) / 2880) * 2880;
    struct rlimit lim = {full - 1000, full - 1000};
    struct stat st;
    fitsfile *f;
    int status = 0;
    signal(SIGXFSZ, SIG_IGN);              /* write() fails with EFBIG instead */
    setrlimit(RLIMIT_FSIZE, &lim);
    remove("flush.fits");
    fits_create_file(&f, "flush.fits", &status);
    fits_create_img(f, LONG_IMG, 2, naxes, &status);
    fits_write_img(f, TINT, 1, 1000 * 1000, pix, &status);
    fits_close_file(f, &status);
    stat("flush.fits", &st);
    printf("status = %d, file size = %lld of %ld\n", status,
           (long long) st.st_size, full);
    return 0;
}
```

- 4.7.0: `status = 0, file size = 4002200 of 4003200` (truncated, no error).
- patched: `status = 106, file size = 4002200 of 4003200` (`WRITE_ERROR`).

**Suggested fix.** `if (ffflushx(fptr->Fptr) && *status <= 0) *status = WRITE_ERROR;`.

## 9. `in.fits(out.fits)`: the output name is consumed by another thread's open

**Patch:** `extern/patches/cfitsio-4.7.0-drvrfile-outfile-tls.patch`.

**Symptom.** The output name of `"in.fits(out.fits)"` travels from
`file_checkfile()` (called by `ffopen()` outside `FFLOCK`) to `file_open()` /
`file_compress_open()` (called inside it) through the static
`file_outfile[]`. A concurrent plain open on another thread can consume the
request: `out.fits` is missing, or a copy of the other thread's file. Both
calls run on the opening thread, so a thread-local buffer fixes it.

**Reproducer** (a reentrant build):

```c
/* "in.fits(out.fits)" passes the output name from file_checkfile() (called
   by ffopen() outside FFLOCK) to file_open() through one static buffer, so a
   plain open on another thread can consume it: out.fits is missing or a
   copy of the wrong file. Build: cc outfile_race.c -lcfitsio -lpthread */
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include "fitsio.h"

static volatile int stop;

static void make(const char *name, short value) {
    short pix[16];
    long naxes[2] = {4, 4};
    int status = 0, i;
    fitsfile *f;
    for (i = 0; i < 16; i++) pix[i] = value;
    remove(name);
    fits_create_file(&f, name, &status);
    fits_create_img(f, SHORT_IMG, 2, naxes, &status);
    fits_write_img(f, TSHORT, 1, 16, pix, &status);
    fits_close_file(f, &status);
}

static void *plain_opens(void *arg) {
    (void) arg;
    while (!stop) {
        int status = 0;
        fitsfile *f;
        fits_open_file(&f, "b.fits", READONLY, &status);
        if (!status) fits_close_file(f, &status);
    }
    return NULL;
}

int main(void) {
    pthread_t t[3];
    int k, bad = 0;
    make("a.fits", 1);
    make("b.fits", 2);
    for (k = 0; k < 3; k++) pthread_create(&t[k], NULL, plain_opens, NULL);
    for (k = 0; k < 2000; k++) {
        int status = 0, anynul;
        short pix[16] = {0};
        fitsfile *f;
        remove("out.fits");
        fits_open_file(&f, "a.fits(out.fits)", READONLY, &status);
        if (!status) fits_close_file(f, &status);
        status = 0;
        fits_open_file(&f, "out.fits", READONLY, &status);
        if (!status) {
            fits_read_img(f, TSHORT, 1, 16, NULL, pix, &anynul, &status);
            fits_close_file(f, &status);
        }
        if (status || pix[0] != 1) bad++;
    }
    stop = 1;
    for (k = 0; k < 3; k++) pthread_join(t[k], NULL);
    printf("%d of 2000 copies missing or wrong\n", bad);
    return bad != 0;
}
```

- 4.7.0: `27 of 2000 copies missing or wrong` (varies per run; 4 cores).
- patched: `0 of 2000 copies missing or wrong`.

**Suggested fix.** Make `file_outfile` thread-local (`_Thread_local` /
`__thread` / `__declspec(thread)`), as the patch does.

## 10. An `@` in an `http://` path or query is taken as `user:password@`

**Patch:** `extern/patches/cfitsio-4.7.0-http-userinfo-authority.patch`.

**Symptom.** `http_open_network()` splits `user:password@host` with
`strchr(url, '@')` over the whole URL, so an `@` in the path or query (signed
URLs, e-mail addresses in query strings) is taken as the end of a userinfo
prefix and the request goes to whatever follows it.

**Reproducer** (with `http_server.py`, below report 12):

```bash
python3 http_server.py 8001 &
./http_client userinfo
```

- 4.7.0: `status = 0`; server: `request to 127.0.0.2: GET /elsewhere.fits` (the URL named 127.0.0.1).
- patched: server: `request to 127.0.0.1: GET /x.fits?sig=a@127.0.0.2:8001/elsewhere.fits`.

**Suggested fix.** Only an `@` inside the authority (before the first `/`,
`?` or `#` after `//`) separates userinfo.

## 11. HTTP redirects: `strstr()` finds a URL inside a relative `Location`

**Patch:** `extern/patches/cfitsio-4.7.0-http-redirect-host.patch`.

**Symptom.** On a 30x response, `http_open_network()` looks for the target
with `strstr(location, "http://")` (and `"ftp://"`, `"https://"`), so a
relative `Location: /x.fits?next=http://other/...` is followed to `other`.
Separately, a redirect to another host is followed silently; an application
that validated the original host (torchfits does) cannot stop it.

**Reproducer:** `./http_client redirect` with `http_server.py` running.

- 4.7.0: `status = 0`; server: `request to 127.0.0.2: GET /elsewhere.fits` (from the query of the relative Location).
- patched: `status = 104`, `HTTP redirect from host 127.0.0.1 to another host refused: /x.fits?next=http://127.0.0.2:8001/elsewhere.fits`.

**Suggested fix.** Match the scheme at the start of `Location` only
(`strncmp`), resolve relative locations against the request, and offer a way
to refuse cross-host redirects (the patch refuses any redirect that leaves
the host).

## 12. The "http header short" message formats an uninitialised buffer

**Patch:** `extern/patches/cfitsio-4.7.0-http-header-recbuf.patch`.

**Symptom.** When the server closes before sending a status line, `fgets()`
fails and `recbuf` is formatted into the error message without ever having
been written (uninitialised stack bytes in the message; valgrind/MSan report
the read).

**Reproducer:** `./http_client close` with `http_server.py` running (`/close`
accepts the request and closes). Patched: the message ends after
`(http_open_network)`.

**Suggested fix.** `recbuf[0] = '\0';` before the `fgets()`.

Client and server for reports 10-12:

```c
/* drvrnet.c reproducers; run `python3 http_server.py 8001` first.
     ./http_client close     server closes without a status line: the error
                             message formats the uninitialised recbuf
                             (valgrind: "uninitialised value" in vsnprintf)
     ./http_client redirect  a relative redirect whose query contains
                             "http://": strstr() finds it and CFITSIO follows
                             it to 127.0.0.2 (another host)
     ./http_client userinfo  an '@' in the query is taken as user:password@:
                             CFITSIO connects to 127.0.0.2 instead           */
#include <stdio.h>
#include <string.h>
#include "fitsio.h"

int main(int argc, char **argv) {
    const char *url = "http://127.0.0.1:8001/x.fits";
    char msg[FLEN_ERRMSG];
    int status = 0;
    fitsfile *f;
    if (argc > 1 && !strcmp(argv[1], "close")) url = "http://127.0.0.1:8001/close";
    if (argc > 1 && !strcmp(argv[1], "redirect")) url = "http://127.0.0.1:8001/redirect";
    if (argc > 1 && !strcmp(argv[1], "userinfo")) url = "http://127.0.0.1:8001/x.fits?sig=a@127.0.0.2:8001/elsewhere.fits";
    fits_open_file(&f, url, READONLY, &status);
    printf("%s: status = %d\n", url, status);
    while (fits_read_errmsg(msg)) printf("  %s\n", msg);
    if (!status) fits_close_file(f, &status);
    return 0;
}
```

```python
"""Tiny HTTP server for the drvrnet.c reproducers (python3 http_server.py PORT).

/close          accepts the request and closes without a status line
/redirect       302 to a *relative* Location whose query holds an http:// URL
anything else   a 1-block FITS file (404 for the .gz/.Z names CFITSIO tries)
Every request is printed with the address it was sent to (the server
listens on 127.0.0.1 and 127.0.0.2), so a request that changed host shows.
"""

import socket
import sys

FITS = b"SIMPLE  =                    T".ljust(
    80
) + b"BITPIX  =                    8".ljust(80)
FITS += b"NAXIS   =                    0".ljust(80) + b"END".ljust(80)
FITS = FITS.ljust(2880, b" ")

s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", int(sys.argv[1])))  # 127.0.0.1 and 127.0.0.2
s.listen()
while True:
    c, _ = s.accept()
    req = c.recv(65536).decode("latin-1")
    line = req.split("\r\n", 1)[0]
    print("request to", c.getsockname()[0] + ":", line, flush=True)
    if line.startswith("GET /close"):
        c.close()
        continue
    if line.startswith("GET /redirect "):
        port = sys.argv[1]
        c.sendall(
            b"HTTP/1.0 302 Found\r\nLocation: /x.fits?next=http://127.0.0.2:"
            + port.encode()
            + b"/elsewhere.fits\r\n\r\n"
        )
    elif line.split()[1].split("?")[0].endswith((".gz", ".Z")):
        c.sendall(b"HTTP/1.0 404 Not Found\r\n\r\n")  # CFITSIO tries these first
    else:
        c.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: 2880\r\n\r\n" + FITS)
    c.close()
```

## 13. Data races in the reentrant build

**Patches:** `cfitsio-4.7.0-pthread-status.patch`,
`cfitsio-4.7.0-file-close-lock.patch`, `cfitsio-4.7.0-mem-close-lock.patch`,
`cfitsio-4.7.0-randoms-publish.patch`,
`cfitsio-4.7.0-thread-safe-lazy-init.patch` (the bugs are still in
`develop` 6b69524).

**Symptoms** (each reported by ThreadSanitizer):

- `FFLOCK` / `FFUNLOCK` store the `pthread_mutex_lock` / `_unlock` result in
  the global `Fitsio_Pthread_Status` from every thread, the unlock store after
  the mutex is released. Nothing reads it. Fix: discard the result.
- `file_close()` releases its `handleTable` slot (`fileptr = 0`) without the
  lock while `file_open()` / `file_create()` scan the slots under `FFLOCK`.
  Fix: release the slot under `FFLOCK` (recursive mutex).
- `stdout_close()`, `mem_close_free()`, `mem_close_keep()` and
  `mem_close_comp()` release their `memTable` slot without the lock while
  `mem_openmem()` / `mem_createmem()` scan under it; `mem_close_comp()` also
  reads the slot's `fileptr` after releasing the slot, so a thread that
  claimed it meanwhile can have its file closed. Fix: as for `file_close`,
  and read `fileptr` first.
- `fits_init_randoms()` assigns `fits_rand_value` as soon as `calloc` returns
  and fills it afterwards, while every (de)quantizer tests the pointer
  unlocked: a thread that starts dithering while another initialises the
  table can quantize with zeros or a half-filled table. Fix: fill a local
  table, publish it with a release store, and test it with an acquire load.
- `need_to_initialize` (tested unlocked by `ffopen` / `ffinit` /
  `fits_open_diskfile`, cleared under `FFLOCK`), `STREAM_DRIVER` (written by
  every `ffgcprll()` that finds it unset) and the decimal-point cache of
  `ffc2rr()` / `ffc2dd()` are first-use globals read without the lock. Fix:
  acquire loads and release stores.

**Reproducer** (build CFITSIO and this file with `-fsanitize=thread`,
`-DUSE_PTHREADS=ON`):

```c
/* Concurrent first use, open, read, write and close from 8 threads.
   Build CFITSIO and this file with -fsanitize=thread (CFITSIO configured
   with --enable-reentrant / -DUSE_PTHREADS=ON) and run it: ThreadSanitizer
   reports data races on Fitsio_Pthread_Status (FFLOCK/FFUNLOCK),
   need_to_initialize, STREAM_DRIVER, the ffc2rr/ffc2dd decimal-point cache,
   fits_rand_value (published before it is filled), the drvrfile handleTable
   slot released by file_close() and the drvrmem memTable slot released by
   mem_close_*() outside FFLOCK. */
#include <pthread.h>
#include <stdio.h>
#include "fitsio.h"

#define NT 8
static pthread_barrier_t go;

static void *work(void *arg) {
    long id = (long) arg, naxes[2] = {32, 32}, tiles[2] = {32, 8};
    float pix[32 * 32], back[32 * 32];
    char name[64];
    int status, i, k, anynul;
    fitsfile *f;
    for (i = 0; i < 32 * 32; i++) pix[i] = (float) (i % 97) * 0.37f;
    pthread_barrier_wait(&go);  /* first CFITSIO calls start together */
    for (k = 0; k < 20; k++) {
        /* disk file, dithered RICE_1 (fills the dither table on first use) */
        status = 0;
        snprintf(name, sizeof name, "!t%ld.fits", id);
        fits_create_file(&f, name, &status);
        fits_set_compression_type(f, RICE_1, &status);
        fits_set_tile_dim(f, 2, tiles, &status);
        fits_create_img(f, FLOAT_IMG, 2, naxes, &status);
        fits_write_key_dbl(f, "EXPTIME", 12.5, 6, "", &status);
        fits_write_img(f, TFLOAT, 1, 32 * 32, pix, &status);
        fits_close_file(f, &status);
        fits_open_file(&f, name + 1, READONLY, &status);
        fits_movabs_hdu(f, 2, NULL, &status);
        fits_read_img(f, TFLOAT, 1, 32 * 32, NULL, back, &anynul, &status);
        fits_close_file(f, &status);
        /* memory file and gzip file (drvrmem) */
        snprintf(name, sizeof name, "mem://m%ld", id);
        fits_create_file(&f, name, &status);
        fits_create_img(f, FLOAT_IMG, 2, naxes, &status);
        fits_write_img(f, TFLOAT, 1, 32 * 32, pix, &status);
        fits_close_file(f, &status);
        snprintf(name, sizeof name, "!t%ld.fits.gz", id);
        fits_create_file(&f, name, &status);
        fits_create_img(f, FLOAT_IMG, 2, naxes, &status);
        fits_write_img(f, TFLOAT, 1, 32 * 32, pix, &status);
        fits_close_file(f, &status);
        fits_open_file(&f, name + 1, READONLY, &status);
        fits_close_file(f, &status);
        if (status) fprintf(stderr, "thread %ld: status %d\n", id, status);
    }
    return NULL;
}

int main(void) {
    pthread_t t[NT];
    long i;
    pthread_barrier_init(&go, NULL, NT);
    for (i = 0; i < NT; i++) pthread_create(&t[i], NULL, work, (void *) i);
    for (i = 0; i < NT; i++) pthread_join(t[i], NULL);
    puts("done");
    return 0;
}
```

- 4.7.0: `ThreadSanitizer: reported 1357 warnings`, on `Fitsio_Pthread_Status` (1281), `memTable` (57), `handleTable` (16), `file_outfile` (2, report 9) and `need_to_initialize` (1).
- patched: no warnings.

The races on `fits_rand_value`, `STREAM_DRIVER` and the decimal-point cache
need dithered reads and table reads at first use; torchfits' own harness
(`tests/cpp/test_cfitsio_open_close_threads.cpp`) reports about 950 races
before these patches and none after.

## 14. The HCOMPRESS coder is serialised by the global lock

**Patches:** `cfitsio-4.7.0-hcompress-reentrant.patch`,
`cfitsio-4.7.0-hdecompress-reentrant.patch` (on top of reports 3 and the
`hdecompress-input-bounds` backport).

**Symptom.** The encoder's output position and bit buffers (`noutchar`,
`noutmax`, `buffer2`, `bits_to_go2`, `bitcount`, `bitbuffer`, `bits_to_go3`)
and the decoder's input position and bit buffer (`nextchar`,
`inputBuffSize`, `inputBuffErr`, `buffer2`, `bits_to_go`) are file-scope
statics, so `fits_hcompress*` and `fits_hdecompress*` hold `FFLOCK` for the
whole tile (`fits_hcompress.c:115`, `fits_hdecompress.c:108`). Threads that
compress or read HCOMPRESS images, even different files, run one tile at a
time.

**Reproducer.** Time N threads each writing (or reading) its own 4096x4096
HCOMPRESS_1 image: with 4.7.0 the wall time grows linearly with N.

**Suggested fix.** Move the state into a per-call struct passed through the
internal routines and drop the lock, as the patches do (output bytes and
decoded pixels unchanged, public signatures untouched).

## 15. Build: `NIOBUF` and `MINDIRECT` cannot be overridden

**Patch:** `extern/patches/cfitsio-4.7.0-niobuf-guards.patch`.

**Request.** Wrap `#define NIOBUF 40` (`fitsio.h`) and `#define MINDIRECT 8640`
(`fitsio2.h`) in `#ifndef` so a build can tune the buffer count and the
direct-I/O threshold with `-D` instead of editing the headers.

## 16. API: the file descriptor behind a disk-file handle

**Patch:** `extern/patches/cfitsio-4.7.0-diskfile-fd.patch`.

**Request.** `int fits_get_diskfile_fd(fitsfile *fptr)`: the OS descriptor
behind a handle opened through the `file://` driver, or -1 for any other
driver. Callers may `fstat()` it (torchfits uses it to tie cached metadata to
the open file's identity) but must not read, seek or close it. The patch adds
it with a `file_fileno()` helper in `drvrfile.c`.

## 17. `funpack` / `fits_uncompress_table` overrun the heap on a `PA` column

**No torchfits patch** (torchfits reads and writes such tables itself;
documented in `docs/api-tables.md`, "Interoperability limits").

**Symptom.** `fits_uncompress_table()` computes each column's row-major width
from its `TFORM`. For a variable-length string column (`1PA`), `coltype` is
`-TSTRING`, so the `abs(coltype[ii]) == TSTRING` branch sets `width = 1`
before the variable-length branch (`coltype[ii] < 0`, width 8 or 16, plus the
`addspace` for the second set of descriptors) is reached. The descriptors are
then decompressed into a 1-byte-wide column: `inflate` writes past the
buffer. Every `fpack -table` output of such a table hits it.

**Reproducer** (`ztable_inputs.c` writes `pa.fits`, `theap.fits` and
`cplx.fits`, used by reports 17-19):

```c
/* Inputs for the three fpack -table / funpack issues:
     pa.fits     a table with a variable-length string column (1PA)
     theap.fits  a table whose heap starts after a gap (THEAP > NAXIS1*NAXIS2)
     cplx.fits   a table with complex columns (C and M)                        */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "fitsio.h"

int main(int argc, char **argv) {
    fitsfile *f;
    int status = 0, i;
    long n = argc > 1 ? atol(argv[1]) : 5000;  /* fpack keeps small tables as they are */
    char *ttype[] = {"S", "ID"}, *tform[] = {"1PA(16)", "J"};
    char *ctype[] = {"Z", "W"}, *cform[] = {"C", "M"};
    char *vtype[] = {"V"}, *vform[] = {"1PJ(3)"};

    remove("pa.fits");
    fits_create_file(&f, "pa.fits", &status);
    fits_create_tbl(f, BINARY_TBL, n, 2, ttype, tform, NULL, "PA", &status);
    for (i = 1; i <= n; i++) {
        char text[17], *p = text;
        int id = i;
        snprintf(text, sizeof text, "row%.*s", i % 12, "xxxxxxxxxxxx");
        fits_write_col(f, TSTRING, 1, i, 1, 1, &p, &status);
        fits_write_col(f, TINT, 2, i, 1, 1, &id, &status);
    }
    fits_close_file(f, &status);

    remove("theap.fits");
    fits_create_file(&f, "theap.fits", &status);
    fits_create_tbl(f, BINARY_TBL, n, 1, vtype, vform, NULL, "GAP", &status);
    /* Start the heap 2880 bytes past the end of the main table. */
    {
        long theap = 8 * n + 2880;
        fits_write_key(f, TLONG, "THEAP", &theap, "heap offset", &status);
        fits_set_hdustruc(f, &status);
    }
    for (i = 1; i <= n; i++) {
        int v[3] = {i, i + 1, i + 2};
        fits_write_col(f, TINT, 1, i, 1, 1 + i % 3, v, &status);
    }
    fits_close_file(f, &status);

    remove("cplx.fits");
    fits_create_file(&f, "cplx.fits", &status);
    fits_create_tbl(f, BINARY_TBL, n, 2, ctype, cform, NULL, "CPLX", &status);
    for (i = 1; i <= n; i++) {
        float c[2] = {(float) i, (float) -i};
        double m[2] = {i * 0.5, -i * 0.25};
        fits_write_col(f, TCOMPLEX, 1, i, 1, 1, c, &status);
        fits_write_col(f, TDBLCOMPLEX, 2, i, 1, 1, m, &status);
    }
    fits_close_file(f, &status);
    printf("status = %d\n", status);
    return status;
}
```

```bash
./ztable_inputs
fpack -table -O pa.fz pa.fits
funpack -O pa.un.fits pa.fz
```

- 4.7.0 (ASan): `heap-buffer-overflow ... in inflate ... uncompress2mem_from_mem zcompress.c:223 ... fits_uncompress_table imcompress.c:9014`.
- 4.6.4 (conda-forge, no sanitizer): `realloc(): invalid next size`, `Aborted` (other inputs: `double free`).

**Suggested fix.** Test `coltype[ii] < 0` (variable length) before the
`TSTRING` / `TBIT` special cases.

## 18. `PCOUNT` does not count a `THEAP` gap (writer and `fpack -table`)

**No torchfits patch** (torchfits reads such heaps the way CFITSIO does,
bounded by the end of the file, and drops `THEAP` when it compresses).

**Symptom.** FITS 4.0 section 7.3.5: `PCOUNT` is the size of the whole
supplemental data area, the gap between the main table and `THEAP` included.
CFITSIO's heap model ignores the gap: a table written with a `THEAP` gap gets
`PCOUNT` = heap size alone, so the heap runs past the data unit that
`NAXIS1*NAXIS2 + PCOUNT` declares (a following HDU would overlap it).
`fits_compress_table()` copies the source header, `THEAP` included, writes the
compressed heap at that offset, and again sets `PCOUNT` to the heap size
alone (the source `THEAP` is meaningless for the compressed table anyway).

**Reproducer** (`theap.fits` from report 17's program: `THEAP` = 42880,
`NAXIS1*NAXIS2` = 40000):

```bash
./ztable_inputs
fpack -table -O theap.fz theap.fits
```

- source (written by CFITSIO): `PCOUNT = 40004`, heap at 42880..82884, declared data unit 80004 bytes.
- `theap.fz` (4.7.0): `NAXIS1 = 16`, `NAXIS2 = 1`, `THEAP = 42880`, `PCOUNT = 46861`: heap at 42880..89741, declared data unit 46877 bytes.
- `fitsverify` reports both files as OK.

**Suggested fix.** Count the gap (`PCOUNT = THEAP - NAXIS1*NAXIS2 + heap
size`) when updating `PCOUNT`; in `fits_compress_table()`, do not copy
`THEAP` to the compressed header (write the compressed heap right after the
tile table).

## 19. `fpack -table` labels complex columns `GZIP_2` without shuffling them

**No torchfits patch** (torchfits reads such files, and compresses complex
columns as `GZIP_2` with the bytes shuffled; documented in
`docs/api-tables.md`).

**Symptom.** `fits_compress_table()` writes `ZCTYPn = 'GZIP_2'` for `C` and
`M` columns but compresses their bytes unshuffled; `fits_uncompress_table()`
then refuses its own output.

**Reproducer:**

```bash
./ztable_inputs
fpack -table -O cplx.fz cplx.fits
funpack -O cplx.un.fits cplx.fz
```

- 4.7.0 and 4.6.4: `FITSIO status = 414: error uncompressing image`, `Error: unexpected attempt to use GZIP_2 to compress a column unsuitable data type`.

**Suggested fix.** Either shuffle complex columns as their component type
(4- or 8-byte) and keep `GZIP_2`, or label them `GZIP_1`.

## 20. `ZNAXISn = 0` with `ZTILEn = 1` divides by zero when the HDU is opened

**Patch:** `extern/patches/cfitsio-4.7.0-znaxis-zero-tiles.patch` (the bug
is still in `develop` 6b69524). Found by torchfits' fuzz lane.

**Symptom.** `imcomp_get_compressed_image_par()` (called by `ffbinit` on every
move to a tile-compressed image HDU) computes the tiles along an axis as
`rowFactor = (ZNAXISn - 1) / ZTILEn + 1` and then tests
`expect_nrows > LONG_MAX / rowFactor`. `ZNAXISn = 0` with `ZTILEn = 1` (or a
negative `ZNAXISn`) gives `rowFactor = 0`: SIGFPE on x86 as soon as the HDU
is reached, so even `fits_get_num_hdus` or `fitsverify` crash. A negative
`ZTILEn` is accepted too (only 0 is refused).

**Reproducer.** Take any RICE_1 tile-compressed image (`fpack img.fits`) and
change two cards of its compressed HDU to `ZNAXIS1 = 0` and `ZTILE1 = 1`
(same width, 80-column cards), then:

```bash
fitsverify img.fits.fz
```

- 4.6.4 (conda-forge `fitsverify`) and 4.7.0: `Floating point exception` (exit 136).
- patched: `fits_movabs_hdu` fails with `DATA_DECOMPRESSION_ERR` (414),
  "invalid ZNAXISn or ZTILEn in compressed image".

**Suggested fix.** Refuse `rowFactor < 1` and `ZTILEn < 0` with
`DATA_DECOMPRESSION_ERR`.

## 21. Undefined behaviour in the RICE_1 and HCOMPRESS_1 coders

**No torchfits patch**; `tests/sanitizer/ubsan.supp` suppresses exactly
these checks in exactly these files for the sanitizer workflow.

**Symptom** (UndefinedBehaviorSanitizer, GCC and Clang):

- `ricecomp.c:207: runtime error: signed integer overflow: 1345485432 - -1394716357 cannot be represented in type 'int'`
  -- `fits_rcomp` takes pixel differences in `int` (`pdiff = nextpix -
  lastpix`), which overflows for full-range `int32` images; the format needs
  the modulo-2^32 difference the decoder undoes.
- `ricecomp.c:436: runtime error: left shift of negative value -1081` and
  `fits_hcompress.c:225: runtime error: left shift of negative value -2`
  -- the coders zigzag-map signed values with `(x << 1)` on negative ints.

Both rely on two's-complement wrapping that C leaves undefined; an
optimiser is entitled to miscompile them.

**Reproducer.** Build with `-fsanitize=undefined` and compress a random
full-range `int32` image with RICE_1 (or any image with negative pixel
differences with HCOMPRESS_1), e.g. `fpack -r` / `fpack -h` of such a file.

**Suggested fix.** Compute differences and shifts in `unsigned int` /
`unsigned long long` and convert back, which produces the same bytes.

## 22. `ffgttb()` returns 0 for a bad NAXIS1/NAXIS2, and `ffbinit()` carries on

**Patch:** `extern/patches/cfitsio-4.7.0-getkey-naxes-status.patch` (the bug
is still in `develop` 6b69524). Found by torchfits' fuzz lane under
AddressSanitizer.

**Symptom.** In `ffgttb()` (`getkey.c`), a NAXIS1 or NAXIS2 that is not a
non-negative integer is meant to fail with `BAD_NAXES`, but the code
compares instead of assigning:

```c
    else if (*status == NOT_POS_INT)
        return(*status == BAD_NAXES); /* bad NAXIS1 value */
```

so it returns 0 with `*status` left at `NOT_POS_INT`. `ffbinit()` and
`ffainit()` test the return value (`if (ffgttb(...) > 0) return`), so they
continue with `tfield`, `pcount` and `nrows` never assigned -- uninitialised
stack values -- and `calloc(tfield, sizeof(tcolumn))`. Depending on the stack
contents that is a refused petabyte request, a multi-gigabyte allocation the
following loop then initialises (an out-of-memory kill from a 8 kB file), or
a table built from garbage. The same typo on the TFIELDS line was fixed
upstream in 97f255f.

**Reproducer.** A binary table whose header has `NAXIS2 = '-1J'` (a string),
opened with `fits_open_file(&f, "bad.fits[1]", READONLY, &status)` in a
`-fsanitize=address` build:

- 4.7.0: `AddressSanitizer: requested allocation size 0x35b5b9c08f1a00 ... in calloc ... in ffbinit` (the size varies with the stack).
- patched: `fits_open_file` fails with `BAD_NAXES` (213).

**Suggested fix.** `return(*status = BAD_NAXES);` on both lines.


## 23. `ZDITHER0` near `INT32_MAX` reads before the dither table

**Patch:** `extern/patches/cfitsio-4.7.0-zdither0-range.patch` (the bug is
still in `develop` 6b69524). Found by torchfits' fuzz lane, 2026-11-30
(`tests/data/fuzz_regressions/fuzz-hostile-s2026113000117-10-comp_gz2-read1-segv.fits`).

**Symptom.** A tile's subtractive-dither offsets start at
`fits_rand_value[(tile + ZDITHER0 - 2) % N_RANDOM]`. `imcomp_decompress_tile()`
passes `nrow + dither_seed - 1` to the `unquantize_*` routines with both
operands `int`, and `ZDITHER0` comes from the file. `ZDITHER0 = 2147483647`
overflows to a negative row (undefined behaviour); `(row - 1) % N_RANDOM` is
then negative, `fits_rand_value` (heap) is read before its start, and the
value read becomes the next index: a segfault whenever that memory makes it
wild (about one read in twenty in torchfits, every read under ASan). A
negative `ZDITHER0` reaches the same index without any overflow. The FITS
standard asks for 1..10000, but a reader must not crash on a file that does
not comply.

**Fix.** Sum the row in `long` at the six call sites, and bring every table
index into `0..N_RANDOM-1` in the `unquantize_*` routines (and in
`quantize.c`, which computes it the same way on write). A seed in 1..10000
decodes exactly as before; any other value decodes as the in-range seed with
the same index, and nothing is read outside the table.

**Reproducer** (`./zdither`, `./zdither -5`):

```c
/* A ZDITHER0 near INT32_MAX: imcomp_decompress_tile() adds the tile number
   and ZDITHER0 in int, and the overflowed (negative) row indexes the heap
   array fits_rand_value[] before its start. Usage: ./zdither [ZDITHER0] */
#include <stdio.h>
#include <stdlib.h>
#include "fitsio.h"

int main(int argc, char **argv) {
    int status = 0, anynul = 0, seed = argc > 1 ? atoi(argv[1]) : 2147483647;
    long naxes[2] = {64, 64};
    static float img[64 * 64], out[64 * 64];
    fitsfile *f;
    for (int i = 0; i < 64 * 64; i++) img[i] = (float) ((i * 7919) % 1000) / 7.0f;
    remove("zdither.fits");
    fits_create_file(&f, "zdither.fits", &status);
    fits_set_compression_type(f, GZIP_2, &status);
    fits_set_quantize_level(f, 4.0, &status);
    fits_set_dither_seed(f, 1, &status);
    fits_create_img(f, FLOAT_IMG, 2, naxes, &status);
    fits_write_img(f, TFLOAT, 1, 64 * 64, img, &status);
    fits_close_file(f, &status);
    /* Store the hostile ZDITHER0 in the compressed HDU's table header. */
    fits_open_file(&f, "zdither.fits", READWRITE, &status);
    fits_movabs_hdu(f, 2, NULL, &status);
    fits_update_key(f, TINT, "ZDITHER0", &seed, NULL, &status);
    fits_close_file(f, &status);
    fits_open_file(&f, "zdither.fits", READONLY, &status);
    fits_movabs_hdu(f, 2, NULL, &status);
    fits_read_img(f, TFLOAT, 1, 64 * 64, NULL, out, &anynul, &status);
    fits_close_file(f, &status);
    if (status) fits_report_error(stderr, status);
    printf("ZDITHER0=%d status=%d\n", seed, status);
    return status;
}
```

4.7.0 (ASan + UBSan):

```text
imcompress.c:6619:32: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int'
ERROR: AddressSanitizer: SEGV on unknown address 0x52dfffffcafc
    #0 unquantize_i4r4 imcompress.c:7669
    #1 imcomp_decompress_tile imcompress.c:6619
    #2 fits_read_compressed_img imcompress.c:4660
```

The distribution's `libcfitsio.so.10` (Ubuntu 24.04) crashes the same way.
Patched (`ZDITHER0` = 2147483647, -5, 1, 10000): status 0, no sanitizer
report.

## 24. Absolute quantization: out-of-range casts, all-null tiles, and `FnNoise3`'s good-pixel count

**Patches:** `extern/patches/cfitsio-4.7.0-quantize-tile-extrema.patch` and
`cfitsio-4.7.0-quantize-tile-ngood.patch` (still in `develop` d462c7e,
checked 2026-12-02). Run on 2026-12-02. Report them together: the second
only matters once the first is applied.

**Symptom.** With a negative quantize level (an absolute step,
`fits_set_quantize_level(f, -q)`), `fits_quantize_double()` /
`fits_quantize_float()`:

- cast `zeropt / delta + 0.5` to `LONGLONG` without a range check, so a tile
  of large finite values (1e30 with step 0.5) is stored as garbage: it reads
  back as 4.6e18, with status 0;
- for a tile with no good pixels, take `minval = DBL_MAX` and
  `maxval = -DBL_MAX` from `FnNoise3` (the noise-estimate branch sets dummy
  extrema; the absolute branch does not), and convert `-inf` to `int` for
  `*iminval` / `*imaxval`;
- pass `FnNoise5` / `FnNoise3` an uninitialised `status` and ignore it
  afterwards, so a `MEMORY_ALLOCATION` from `FnNoise5` is lost.

Also, `FnNoise3_short/int/float/double` skip the good pixels of a row that
ends before its fourth good pixel. The `continue` statements jump past
`ngoodpix += nvals + 4`, so `[x, null, y, null, null]` reports `ngood = 0`.
In 4.7.0 this only means a wrong count. But a fix for the all-null case
that tests `ngood == 0` (torchfits' first version did) then resets the
extrema of a tile that has good pixels, and finite pixels read back as NaN.
torchfits found this with its nightly fuzz run (2026-12-01).

**Reproducer** (`fits_write_imgnull` with a sentinel null, as for any image
with NaNs):

```c
/* Absolute quantization (negative quantize level) of GZIP_1 tiles. */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "fitsio.h"

static int roundtrip(const char *what, double *img, long nx, long ny, float qlevel)
{
    fitsfile *f;
    int status = 0, anynul = 0, bad = 0;
    long naxes[2] = {nx, ny}, tile[2] = {nx, 1};
    double out[64], nan = NAN;
    remove("q.fits");
    fits_create_file(&f, "q.fits", &status);
    fits_set_compression_type(f, GZIP_1, &status);
    fits_set_tile_dim(f, 2, tile, &status);
    fits_set_quantize_level(f, qlevel, &status);
    fits_create_img(f, DOUBLE_IMG, 2, naxes, &status);
    double in[64], null = -9999.;   /* nulls are written as ZBLANK */
    for (long i = 0; i < nx * ny; i++) in[i] = isnan(img[i]) ? null : img[i];
    fits_write_imgnull(f, TDOUBLE, 1, nx * ny, in, &null, &status);
    fits_close_file(f, &status);
    fits_open_file(&f, "q.fits", READONLY, &status);
    fits_movabs_hdu(f, 2, NULL, &status);
    fits_read_img(f, TDOUBLE, 1, nx * ny, &nan, out, &anynul, &status);
    fits_close_file(f, &status);
    printf("%s (status %d):\n", what, status);
    for (long i = 0; i < nx * ny; i++) {
        int lost = isnan(out[i]) != isnan(img[i]) ||
                   (!isnan(img[i]) && fabs(out[i] - img[i]) > fabs(qlevel));
        bad += lost;
        printf("  %12.4g -> %-12.4g%s\n", img[i], out[i], lost ? "  <-- wrong" : "");
    }
    return bad;
}

int main(void)
{
    double n = NAN;
    /* A tile row with three good pixels among two nulls. */
    double few[5] = {-9.5455, -8.5650, n, n, -13.6726};
    /* A tile of finite values too large for an integer zero point. */
    double huge[5] = {1e30, 1e30, 1e30, 1e30, 1e30};
    double none[5] = {n, n, n, n, n};
    int bad = roundtrip("few good pixels, quantize_level -1", few, 5, 1, -1.0f);
    bad += roundtrip("huge values, quantize_level -0.5", huge, 5, 1, -0.5f);
    bad += roundtrip("all nulls, quantize_level -1", none, 5, 1, -1.0f);
    printf("%d wrong pixel(s)\n", bad);
    return bad != 0;
}
```

4.7.0 (ASan + UBSan):

```text
quantize.c:382:14: runtime error: 2e+30 is outside the range of representable values of type 'long long'
quantize.c:397:18: runtime error: 2e+30 is outside the range of representable values of type 'int'
quantize.c:451:21: runtime error: 2e+30 is outside the range of representable values of type 'int'
quantize.c:453:21: runtime error: -inf is outside the range of representable values of type 'int'
huge values, quantize_level -0.5 (status 0):
         1e+30 -> 4.612e+18     <-- wrong   (x5)
5 wrong pixel(s)
```

Patched: no sanitizer report, `0 wrong pixel(s)`; the 1e30 tile is stored
unquantized and reads back exactly.

**Suggested fix.** Initialise `status` and return it when set. Set the dummy extrema for an all-null
tile in both modes. Store the tile unquantized (return 0) when `delta` or the
extrema are not finite or `zeropt / delta` does not fit a `LONGLONG`. In
`FnNoise3_*`, count the good pixels found before each early `continue`.

## 25. `hputcom()` parses an unterminated copy of an IRAF header card

**Patch:** `extern/patches/cfitsio-4.7.0-iraffits-terminate-card.patch`
(still in `develop` d462c7e). Run on 2026-12-02.

**Symptom.** `hputcom()` in `iraffits.c` copies a card with
`strncpy(line, v1, 80)` into `char line[100]`. The FITS header it builds
from an `.imh` file is a run of 80-character cards with no NUL between them,
so `line` is left unterminated, and `strchr(line, '\'')` and the following
`strchr` / `strlen` calls read the uninitialised tail and then past the
array. `iraftofits()` calls `hputcom()` for `BITPIX`, `NAXIS`, `NAXISn`,
`OBJECT` and more, so every `.imh` open goes through it. `hgets()` in the
same file already sets `line[80] = 0` after the same copy.

**Reproducer:**

```c
/* Open a minimal IRAF v2 image (3x4 TY_SHORT); CFITSIO converts its header
   with iraftofits(), which calls hputcom() for BITPIX, NAXIS, ... */
#include <stdio.h>
#include <string.h>
#include "fitsio.h"

static void be32(unsigned char *p, int v)
{
    p[0] = (unsigned char)(v >> 24); p[1] = (unsigned char)(v >> 16);
    p[2] = (unsigned char)(v >> 8);  p[3] = (unsigned char)v;
}

int main(void)
{
    unsigned char hdr[2047] = {0}, pix[1024 + 24] = {0};
    fitsfile *f;
    short img[12];
    int status = 0, anynul = 0;
    memcpy(hdr, "imhv2", 5);
    be32(hdr + 10, 3);               /* TY_SHORT */
    be32(hdr + 18, 2);               /* naxis */
    be32(hdr + 22, 3); be32(hdr + 26, 4);   /* naxis[1..2] */
    be32(hdr + 50, 3); be32(hdr + 54, 4);   /* physical naxis */
    be32(hdr + 86, 513);             /* pixel offset, 2-byte units */
    memcpy(hdr + 126, "x.pix", 5);
    FILE *fp = fopen("x.imh", "wb"); fwrite(hdr, 1, sizeof hdr, fp); fclose(fp);
    memcpy(pix, "impv2", 5);
    for (int i = 0; i < 12; i++) pix[1024 + 2 * i + 1] = (unsigned char)i;
    fp = fopen("x.pix", "wb"); fwrite(pix, 1, sizeof pix, fp); fclose(fp);

    fits_open_file(&f, "x.imh[0]", READONLY, &status);
    fits_read_img(f, TSHORT, 1, 12, NULL, img, &anynul, &status);
    fits_close_file(f, &status);
    if (status) fits_report_error(stderr, status);
    printf("status=%d last pixel=%d\n", status, img[11]);
    return status;
}
```

4.7.0 built with ASan + UBSan and `-ftrivial-auto-var-init=pattern` (which
fills the uninitialised tail with a non-NUL pattern, making the overread
deterministic):

```text
ERROR: AddressSanitizer: stack-buffer-overflow ... READ of size 101
    #0 strchr
    #1 hputcom iraffits.c:2074
    #2 iraf2mem iraffits.c:240
    #3 mem_iraf_open drvrmem.c:819
    #4 ffopen cfileio.c:836
```

A plain ASan build reads the file without a report (the stack tail held a
NUL), so the bug shows up only under MSan, valgrind, or the pattern build.
Patched: `status=0 last pixel=11` in every build.

**Suggested fix.** `line[80] = '\0';` after the `strncpy`, as in `hgets()`.

## 26. `NET_SetSocketAddress` resolves hosts with `gethostbyname`

**Patch:** `extern/patches/cfitsio-4.7.0-net-address-alignment.patch`
(still in `develop` d462c7e; the patch dates from 2026-12-01). This report
comes from reading the code and is not reproduced: macOS's
`gethostbyname` keeps its result per thread, and there is no Linux TSan run
of it yet.

**Symptom.** `NET_SetSocketAddress()` in `drvrnet.c`, used by every `http://`,
`ftp://` and `root://` connection, resolves names with `gethostbyname()`.
POSIX does not require it to be reentrant, and glibc returns a pointer to
static storage. Two threads opening network files with CFITSIO's
reentrant build race on that storage, and one can connect to the other's
host. The function also `strcpy`s `host` into a local before its
`host == NULL` test. That is a NULL dereference for `INADDR_ANY`; no caller
in `drvrnet.c` passes NULL today, and `NET_ParseUrl` caps a host at
`SHORTLEN` (100), so the copy cannot overflow from a URL.

**Suggested fix.** Use `getaddrinfo()` (`AF_INET`, `SOCK_STREAM`), copy
`sin_addr` from the first result, and `freeaddrinfo()` it. Drop the local
copy and test `host == NULL` first.

## 27. The RICE_1 decoders read the bit stream one byte at a time

**Patch:** `cfitsio-4.7.0-ricecomp-word-decode.patch` (on top of the
`ricecomp-input-bounds` backport). Not a defect: a speed-up, measured on
2026-12-04 on GitHub-hosted runners with `-O3`.

**Symptom.** `fits_rdecomp`, `fits_rdecomp_short` and `fits_rdecomp_byte`
keep a bit buffer of at most one byte past the current code. Every code
needs a loop that refills it a byte at a time, and the leading zeros of a
code are counted with the `nonzero_count[]` table one byte at a time. Each
step waits on the previous one, so decoding a noisy tile is bound by load
latency: 16-bit tiles of Gaussian noise (sigma 10) decode at 410-530 MB/s
on x86_64 (Xeon 6975P, EPYC 9V74) and 440-590 MB/s on aarch64 (Neoverse N2,
V3). Reading a RICE_1 image spends most of its time in these loops.

**Measurements.** Median speedups of the patched decoders on 10000-pixel
tiles of Gaussian noise, sigma 1 to 30000, all three pixel widths:

| Compiler | x86_64 | aarch64 |
|---|---|---|
| GCC 13 | 1.45-1.64x | 1.79-2.02x |
| Clang 18 | 1.51-1.63x (Xeon 6975P), about 1.25x (EPYC 7763) | 1.65-1.94x |
| MSVC (Windows) | 0.8x: not enabled | |

Constant tiles, already decoded at 10-50 GB/s, run 0.9-1.3x.

**Correctness.** `tests/cpp/test_rice_decode_reference.cpp` decodes about
250k streams with both the patched decoders and a copy of 4.7.0's (valid
streams of 9 kinds of data at 9 sizes and 6 block sizes, every prefix of
each, trailing bytes, 100k random and corrupt streams, long zero runs) and
requires the same status, the same queued messages, the same pixels
(including those written before an error) and an unchanged input buffer.
It ran clean under ASan and UBSan with GCC and Clang on x86_64 and aarch64.

**Suggested change.** Keep up to 63 bits of the stream in a 64-bit
register, refilled with one unaligned big-endian load (`memcpy` plus a byte
swap) while 8 whole bytes remain, and find each code's leading one with
`__builtin_clzll` (`_BitScanReverse64` / C23 `stdc_leading_zeros` where
available). Decode the last 8 bytes, codes longer than the register and
FS values above the maximum on a checked byte-wise path, which keeps
4.7.0's messages and its handling of corrupt streams. Raw (FS = max)
blocks read each pixel with its own load. Leave the coders' output format
unchanged.
