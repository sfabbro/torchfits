// Tiled table compression (FITS 4.0 section 10.3; fpack -table / funpack).
//
// A compressed table (ZTABLE = T) stores a binary table as row tiles of
// ZTILELEN rows. Each tile is one row of the compressed BINTABLE, with one
// variable-length byte column (1QB, or 1PB) per original column: the tile's
// bytes of that column transposed to column-major order, optionally
// byte-shuffled (GZIP_2), and compressed with ZCTYPn (GZIP_1, GZIP_2 or
// RICE_1). Variable-length columns compress every array on its own and store,
// per tile, the original descriptors followed by one 64-bit (length, offset)
// pair per row locating the compressed array in the compressed heap.
//
// The layout and codec rules here follow CFITSIO's fits_compress_table /
// fits_uncompress_table (imcompress.c), which is what fpack and funpack run,
// with two deliberate differences:
//
// * Every length and offset read from the file is validated before use, and a
//   corrupt tile raises instead of writing outside its buffers (CFITSIO trusts
//   them: an oversized gzip stream reallocs a pointer into the middle of its
//   tile buffer).
// * GZIP_2 on a column type CFITSIO never shuffles (L, X, A, B, C, M) is read
//   as unshuffled bytes. That is exactly what fits_compress_table writes for
//   complex columns (it labels them GZIP_2 but does not shuffle them), which
//   funpack itself then refuses to expand. The encoder below never writes
//   GZIP_2 for those types; the Python layer maps such requests to GZIP_1.
//
// decode_ztable() expands any subset of row tiles and columns into the data
// unit of an uncompressed copy of the table (a file the caller laid out, its
// header written and its size set), so that every table reader works on the
// result unchanged. encode_ztable() compresses a binary table HDU into the
// data unit of a compressed HDU. Both decode/encode the (tile, column) blocks
// on the core pool; file I/O stays on the calling thread.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <fitsio.h>
#include <zlib.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/fits_core.h"
#include "core/parallel.h"
#include "fits_handle.h"

namespace nb = nanobind;

// CFITSIO internals (fitsio2.h has no C++ linkage guards).
extern "C" {
int ffgbyt(fitsfile* fptr, LONGLONG nbytes, void* buffer, int* status);
int fits_rcomp(int a[], int nx, unsigned char* c, int clen, int nblock);
int fits_rcomp_short(short a[], int nx, unsigned char* c, int clen, int nblock);
int fits_rcomp_byte(signed char a[], int nx, unsigned char* c, int clen, int nblock);
int fits_rdecomp(unsigned char* c, int clen, unsigned int array[], int nx, int nblock);
int fits_rdecomp_short(unsigned char* c, int clen, unsigned short array[], int nx, int nblock);
int fits_rdecomp_byte(unsigned char* c, int clen, unsigned char array[], int nx, int nblock);
}
#ifndef REPORT_EOF
#define REPORT_EOF 0
#endif

namespace torchfits {
namespace ztable {
namespace {

enum Codec { kGzip1 = 1, kGzip2 = 2, kRice1 = 3 };
constexpr int kRiceBlock = 32;

[[noreturn]] void corrupt(const std::string& what) {
    // std::invalid_argument surfaces in Python as ValueError.
    throw std::invalid_argument("corrupt tile-compressed table: " + what);
}

[[noreturn]] void fits_fail(const std::string& what, int status) {
    char text[FLEN_STATUS];
    fits_get_errstatus(status, text);
    throw std::runtime_error(what + ": CFITSIO status " + std::to_string(status) + " (" + text + ")");
}

int64_t checked_mul(int64_t a, int64_t b, const char* what) {
    int64_t out = 0;
    if (a < 0 || b < 0 || __builtin_mul_overflow(a, b, &out)) corrupt(std::string(what) + " overflows");
    return out;
}

int64_t checked_add(int64_t a, int64_t b, const char* what) {
    int64_t out = 0;
    if (a < 0 || b < 0 || __builtin_add_overflow(a, b, &out)) corrupt(std::string(what) + " overflows");
    return out;
}

uint64_t load_be(const uint8_t* p, int nbytes) {
    uint64_t v = 0;
    for (int i = 0; i < nbytes; ++i) v = (v << 8) | p[i];
    return v;
}

void store_be64(uint8_t* p, uint64_t v) {
    for (int i = 7; i >= 0; --i) {
        p[i] = static_cast<uint8_t>(v & 0xff);
        v >>= 8;
    }
}

// Value of a big-endian descriptor field. 'P' fields (32-bit) are unsigned,
// as CFITSIO writes them and the table readers read them (a heap between 2
// and 4 GiB); 'Q' fields (64-bit) are signed, so a negative one is refused.
int64_t load_descriptor(const uint8_t* p, int nbytes) {
    const uint64_t v = load_be(p, nbytes);
    if (nbytes == 4) return static_cast<int64_t>(static_cast<uint32_t>(v));
    return static_cast<int64_t>(v);
}

// One column of the uncompressed table, as the compressed layout sees it.
struct Column {
    int index = 0;           // 0-based
    char code = 0;           // type letter after the repeat count (P/Q for VLA)
    char elem = 0;           // element letter (the type for fixed columns)
    int64_t repeat = 0;      // elements per row (bits -> bytes, rAw -> chars)
    int64_t width = 0;       // bytes per element (descriptor size for VLA)
    int64_t row_bytes = 0;   // repeat * width
    int64_t row_offset = 0;  // offset of the field in the uncompressed row
    bool vla = false;
    int64_t vla_elem_bytes = 0;  // bytes per VLA element (0 for bits)
    int codec = kGzip2;
};

// Bytes per element of a type letter (fixed column or VLA element).
int64_t letter_bytes(char letter) {
    switch (letter) {
        case 'L': case 'B': case 'A': case 'X': return 1;
        case 'I': return 2;
        case 'J': case 'E': return 4;
        case 'K': case 'D': case 'C': return 8;
        case 'M': return 16;
        default: return -1;
    }
}

// Parse a TFORM/ZFORM value: "rT", "rAw", "rPT(max)", "rQT(max)".
Column parse_form(const std::string& raw, int index) {
    std::string form = raw;
    form.erase(std::remove(form.begin(), form.end(), ' '), form.end());
    for (auto& ch : form) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    size_t pos = 0;
    int64_t repeat = 1;
    if (pos < form.size() && std::isdigit(static_cast<unsigned char>(form[pos]))) {
        repeat = 0;
        while (pos < form.size() && std::isdigit(static_cast<unsigned char>(form[pos]))) {
            if (repeat > (INT64_MAX - 9) / 10) corrupt("TFORM repeat overflows: " + raw);
            repeat = repeat * 10 + (form[pos] - '0');
            ++pos;
        }
    }
    if (pos >= form.size()) corrupt("bad column format '" + raw + "'");
    Column col;
    col.index = index;
    col.code = form[pos];
    if (col.code == 'P' || col.code == 'Q') {
        if (pos + 1 >= form.size()) corrupt("bad variable-length format '" + raw + "'");
        col.vla = true;
        col.elem = form[pos + 1];
        const int64_t eb = letter_bytes(col.elem);
        if (eb < 0) corrupt("bad variable-length element type in '" + raw + "'");
        col.vla_elem_bytes = col.elem == 'X' ? 0 : eb;
        // One descriptor per row (CFITSIO ignores the repeat of a P/Q column).
        col.repeat = repeat > 0 ? 1 : 0;
        col.width = col.code == 'P' ? 8 : 16;
    } else {
        col.elem = col.code;
        const int64_t eb = letter_bytes(col.code);
        if (eb < 0) corrupt("unknown column type in '" + raw + "'");
        if (col.code == 'X') {
            col.repeat = (repeat + 7) / 8;
            col.width = 1;
        } else {
            col.repeat = repeat;
            col.width = eb;  // 'rAw': the sub-width is ignored (width 1)
        }
    }
    col.row_bytes = checked_mul(col.repeat, col.width, "column width");
    return col;
}

int parse_codec(const std::string& text, bool present) {
    if (!present) return kGzip2;  // CFITSIO's default when ZCTYPn is absent
    std::string t = text;
    t.erase(std::remove(t.begin(), t.end(), ' '), t.end());
    for (auto& ch : t) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    if (t == "GZIP_1" || t == "GZIP") return kGzip1;
    if (t == "GZIP_2") return kGzip2;
    if (t == "RICE_1") return kRice1;
    corrupt("unsupported column compression ZCTYP '" + text + "'");
}

// Shuffle width of a fixed column under GZIP_2 (0 = not shuffled).
int shuffle_width(char letter) {
    switch (letter) {
        case 'I': return 2;
        case 'J': case 'E': return 4;
        case 'K': case 'D': return 8;
        default: return 0;
    }
}

bool rice_ok(char letter) { return letter == 'B' || letter == 'I' || letter == 'J'; }

// --- codecs ----------------------------------------------------------------

// Inflate a gzip (or zlib) stream into exactly `want` bytes.
void gunzip_exact(const uint8_t* src, size_t n, uint8_t* dst, size_t want, const char* what) {
    z_stream zs;
    std::memset(&zs, 0, sizeof(zs));
    if (inflateInit2(&zs, 15 + 32) != Z_OK) throw std::runtime_error("zlib inflateInit2 failed");
    struct Guard {
        z_stream* z;
        ~Guard() { inflateEnd(z); }
    } guard{&zs};
    uint8_t scratch[64];
    bool in_scratch = false;
    size_t in_left = n, out_left = want;
    const uint8_t* in = src;
    uint8_t* out = dst;
    for (;;) {
        if (zs.avail_in == 0 && in_left > 0) {
            const uInt chunk = static_cast<uInt>(std::min<size_t>(in_left, 1u << 30));
            zs.next_in = const_cast<Bytef*>(in);
            zs.avail_in = chunk;
            in += chunk;
            in_left -= chunk;
        }
        if (zs.avail_out == 0) {
            if (out_left > 0) {
                const uInt chunk = static_cast<uInt>(std::min<size_t>(out_left, 1u << 30));
                zs.next_out = out;
                zs.avail_out = chunk;
                out += chunk;
                out_left -= chunk;
            } else {
                // Every declared byte is out: the stream may only end now.
                zs.next_out = scratch;
                zs.avail_out = sizeof(scratch);
                in_scratch = true;
            }
        }
        const int ret = inflate(&zs, Z_NO_FLUSH);
        if (in_scratch && zs.avail_out != sizeof(scratch))
            corrupt(std::string(what) + " expands past its declared size");
        if (ret == Z_STREAM_END) {
            if (!in_scratch && (zs.avail_out != 0 || out_left != 0))
                corrupt(std::string(what) + " is shorter than its declared size");
            return;
        }
        if (ret == Z_BUF_ERROR) {
            if (zs.avail_in == 0 && in_left == 0) corrupt(std::string(what) + " is a truncated gzip stream");
            continue;
        }
        if (ret != Z_OK)
            corrupt(std::string(what) + " is not a valid gzip stream (zlib: " + (zs.msg ? zs.msg : "error") + ")");
    }
}

// gzip-compress (level 1, gzip wrapper: what CFITSIO writes).
std::vector<uint8_t> gzip(const uint8_t* src, size_t n) {
    z_stream zs;
    std::memset(&zs, 0, sizeof(zs));
    if (deflateInit2(&zs, Z_BEST_SPEED, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK)
        throw std::runtime_error("zlib deflateInit2 failed");
    struct Guard {
        z_stream* z;
        ~Guard() { deflateEnd(z); }
    } guard{&zs};
    std::vector<uint8_t> out(static_cast<size_t>(deflateBound(&zs, static_cast<uLong>(std::min<size_t>(n, ULONG_MAX)))) + 64);
    size_t in_left = n, produced = 0;
    const uint8_t* in = src;
    while (true) {
        if (zs.avail_in == 0 && in_left > 0) {
            const uInt chunk = static_cast<uInt>(std::min<size_t>(in_left, 1u << 30));
            zs.next_in = const_cast<Bytef*>(in);
            zs.avail_in = chunk;
            in += chunk;
            in_left -= chunk;
        }
        if (produced == out.size()) out.resize(out.size() * 2 + 1024);
        const size_t room = std::min<size_t>(out.size() - produced, 1u << 30);
        zs.next_out = out.data() + produced;
        zs.avail_out = static_cast<uInt>(room);
        const int ret = deflate(&zs, in_left == 0 ? Z_FINISH : Z_NO_FLUSH);
        produced += room - zs.avail_out;
        if (ret == Z_STREAM_END) break;
        if (ret != Z_OK && ret != Z_BUF_ERROR) throw std::runtime_error("zlib deflate failed");
    }
    out.resize(produced);
    return out;
}

// RICE_1-decode `nelem` values of `elem_bytes` (1, 2, 4) into big-endian bytes.
void rice_decode(const uint8_t* src, size_t n, uint8_t* dst, int64_t nelem, int elem_bytes, const char* what) {
    if (n > static_cast<size_t>(INT_MAX) || nelem > INT_MAX) corrupt(std::string(what) + " is too large for RICE_1");
    const int nx = static_cast<int>(nelem);
    const int clen = static_cast<int>(n);
    auto* c = const_cast<unsigned char*>(src);
    int rc = 0;
    if (elem_bytes == 1) {
        rc = fits_rdecomp_byte(c, clen, dst, nx, kRiceBlock);
    } else if (elem_bytes == 2) {
        std::vector<unsigned short> tmp(static_cast<size_t>(nx));
        rc = fits_rdecomp_short(c, clen, tmp.data(), nx, kRiceBlock);
        for (int i = 0; i < nx; ++i) {
            dst[2 * i] = static_cast<uint8_t>(tmp[i] >> 8);
            dst[2 * i + 1] = static_cast<uint8_t>(tmp[i]);
        }
    } else {
        std::vector<unsigned int> tmp(static_cast<size_t>(nx));
        rc = fits_rdecomp(c, clen, tmp.data(), nx, kRiceBlock);
        for (int i = 0; i < nx; ++i) {
            dst[4 * i] = static_cast<uint8_t>(tmp[i] >> 24);
            dst[4 * i + 1] = static_cast<uint8_t>(tmp[i] >> 16);
            dst[4 * i + 2] = static_cast<uint8_t>(tmp[i] >> 8);
            dst[4 * i + 3] = static_cast<uint8_t>(tmp[i]);
        }
    }
    if (rc != 0) corrupt(std::string(what) + " is not a valid RICE_1 stream");
}

// RICE_1-encode big-endian values; empty result when the codec cannot.
std::vector<uint8_t> rice_encode(const uint8_t* src, int64_t nelem, int elem_bytes) {
    if (nelem > INT_MAX / 4) throw std::invalid_argument("tile too large for RICE_1 (use fewer rows per tile)");
    const int nx = static_cast<int>(nelem);
    const int64_t cap64 = nelem * elem_bytes * 2 + 64;
    if (cap64 > INT_MAX) throw std::invalid_argument("tile too large for RICE_1 (use fewer rows per tile)");
    std::vector<uint8_t> out(static_cast<size_t>(cap64));
    int rc = -1;
    if (elem_bytes == 1) {
        rc = fits_rcomp_byte(reinterpret_cast<signed char*>(const_cast<uint8_t*>(src)), nx, out.data(),
                             static_cast<int>(cap64), kRiceBlock);
    } else if (elem_bytes == 2) {
        std::vector<short> tmp(static_cast<size_t>(nx));
        for (int i = 0; i < nx; ++i)
            tmp[i] = static_cast<short>(static_cast<uint16_t>((src[2 * i] << 8) | src[2 * i + 1]));
        rc = fits_rcomp_short(tmp.data(), nx, out.data(), static_cast<int>(cap64), kRiceBlock);
    } else {
        std::vector<int> tmp(static_cast<size_t>(nx));
        for (int i = 0; i < nx; ++i)
            tmp[i] = static_cast<int>(static_cast<uint32_t>(load_be(src + 4 * static_cast<size_t>(i), 4)));
        rc = fits_rcomp(tmp.data(), nx, out.data(), static_cast<int>(cap64), kRiceBlock);
    }
    if (rc < 0) throw std::runtime_error("RICE_1 compression failed");
    out.resize(static_cast<size_t>(rc));
    return out;
}

// --- reading the compressed HDU --------------------------------------------

struct Layout {
    int ncols = 0;
    int64_t naxis1 = 0;      // uncompressed row width
    int64_t naxis2 = 0;      // uncompressed rows
    int64_t tile_rows = 0;   // ZTILELEN (clamped to naxis2)
    int64_t ntiles = 0;
    std::vector<Column> cols;
    // compressed table
    int64_t c_naxis1 = 0, c_naxis2 = 0;
    LONGLONG data_start = 0;
    int64_t c_heap_start = 0;  // offset of the heap from data_start
    int64_t c_heap_size = 0;   // heap bytes (PCOUNT minus the gap)
    std::vector<int64_t> c_desc_offset;  // per column, in the compressed row
    std::vector<int> c_desc_width;       // 8 (P) or 16 (Q)
    bool heap_clipped = false;  // THEAP gap: the file ends before THEAP + PCOUNT
};

bool read_key_string(fitsfile* f, const std::string& key, std::string* out) {
    char value[FLEN_VALUE] = {0};
    int status = 0;
    fits_read_key(f, TSTRING, key.c_str(), value, nullptr, &status);
    if (status != 0) return false;
    *out = value;
    return true;
}

int64_t read_key_ll(fitsfile* f, const std::string& key, bool required, int64_t dflt = 0) {
    LONGLONG v = 0;
    int status = 0;
    fits_read_key(f, TLONGLONG, key.c_str(), &v, nullptr, &status);
    if (status != 0) {
        if (required) corrupt("missing or invalid " + key + " keyword");
        return dflt;
    }
    return static_cast<int64_t>(v);
}

Layout read_layout(fitsfile* f) {
    Layout L;
    int status = 0;
    int hdutype = 0;
    fits_get_hdu_type(f, &hdutype, &status);
    if (status) fits_fail("cannot read the HDU type", status);
    if (hdutype != BINARY_TBL) throw std::invalid_argument("not a binary table HDU");
    int ztable = 0;
    fits_read_key(f, TLOGICAL, "ZTABLE", &ztable, nullptr, &status);
    if (status || !ztable) throw std::invalid_argument("not a tile-compressed table (ZTABLE is not T)");

    L.ncols = static_cast<int>(read_key_ll(f, "TFIELDS", true));
    if (L.ncols < 0 || L.ncols > 999) corrupt("TFIELDS out of range");
    L.naxis1 = read_key_ll(f, "ZNAXIS1", true);
    L.naxis2 = read_key_ll(f, "ZNAXIS2", true);
    if (L.naxis1 < 0 || L.naxis2 < 0) corrupt("negative ZNAXIS1/ZNAXIS2");
    L.tile_rows = read_key_ll(f, "ZTILELEN", true);
    if (L.tile_rows < 1 && L.naxis2 > 0) corrupt("ZTILELEN must be positive");
    if (L.tile_rows > L.naxis2) L.tile_rows = L.naxis2;  // as CFITSIO
    L.ntiles = L.naxis2 == 0 ? 0 : (L.naxis2 - 1) / L.tile_rows + 1;

    L.c_naxis1 = read_key_ll(f, "NAXIS1", true);
    L.c_naxis2 = read_key_ll(f, "NAXIS2", true);
    const int64_t pcount = read_key_ll(f, "PCOUNT", false, 0);
    const int64_t table_bytes = checked_mul(L.c_naxis1, L.c_naxis2, "compressed table size");
    L.c_heap_start = read_key_ll(f, "THEAP", false, table_bytes);
    if (pcount < 0 || L.c_heap_start < table_bytes)
        corrupt("compressed heap outside the data unit (THEAP/PCOUNT)");
    if (L.c_naxis2 < L.ntiles) corrupt("fewer compressed rows than row tiles (NAXIS2 < ZNAXIS2 / ZTILELEN)");

    LONGLONG headstart = 0, dataend = 0;
    fits_get_hduaddrll(f, &headstart, &L.data_start, &dataend, &status);
    if (status) fits_fail("cannot locate the data unit", status);

    const int64_t gap = L.c_heap_start - table_bytes;
    if (gap == 0) {
        L.c_heap_size = pcount;
    } else {
        // A THEAP gap. The standard counts it in PCOUNT (heap = PCOUNT -
        // gap); CFITSIO (fpack) keeps the uncompressed table's THEAP and
        // writes the heap there with PCOUNT = the heap alone, so its heap
        // runs past the declared data unit (funpack reads it). Accept both,
        // as CFITSIO does, but never past the end of the file.
        const int64_t heap_pos = checked_add(static_cast<int64_t>(L.data_start), L.c_heap_start, "THEAP");
        const int64_t file_size = static_cast<int64_t>(f->Fptr->logfilesize);
        if (heap_pos > file_size)
            corrupt("THEAP puts the heap past the end of the file (a THEAP gap that PCOUNT does not count?)");
        if (gap > pcount && file_size - heap_pos < pcount)
            corrupt("the heap at THEAP (a THEAP gap that PCOUNT does not count, as fpack writes "
                    "it) runs past the end of the file");
        L.c_heap_size = std::min<int64_t>(pcount, file_size - heap_pos);
        L.heap_clipped = L.c_heap_size < pcount;
        if (gap <= pcount) L.c_heap_size = std::max<int64_t>(L.c_heap_size, pcount - gap);
    }

    int64_t row_offset = 0, c_offset = 0;
    for (int i = 0; i < L.ncols; ++i) {
        const std::string n = std::to_string(i + 1);
        std::string zform, tform, zctyp;
        if (!read_key_string(f, "ZFORM" + n, &zform)) corrupt("missing ZFORM" + n);
        if (!read_key_string(f, "TFORM" + n, &tform)) corrupt("missing TFORM" + n);
        Column col = parse_form(zform, i);
        const bool has_ctyp = read_key_string(f, "ZCTYP" + n, &zctyp);
        col.codec = parse_codec(zctyp, has_ctyp);
        col.row_offset = row_offset;
        row_offset = checked_add(row_offset, col.row_bytes, "row width");
        if (col.codec == kRice1 && col.repeat > 0 && !rice_ok(col.elem))
            corrupt("RICE_1 is not valid for column " + n + " (TFORM " + zform + ")");
        L.cols.push_back(col);
        // The compressed column: a 1PB/1QB descriptor.
        Column cc = parse_form(tform, i);
        if (!cc.vla || cc.elem != 'B') corrupt("compressed column " + n + " is not a variable-length byte array");
        L.c_desc_offset.push_back(c_offset);
        L.c_desc_width.push_back(static_cast<int>(cc.width));
        c_offset += cc.repeat > 0 ? cc.width : 0;
    }
    if (row_offset != L.naxis1) corrupt("ZNAXIS1 does not match the column widths in ZFORMn");
    if (c_offset > L.c_naxis1) corrupt("compressed row narrower than its descriptors");
    return L;
}

void read_bytes(fitsfile* f, LONGLONG pos, int64_t n, uint8_t* dst) {
    if (n <= 0) return;
    int status = 0;
    ffmbyt(f, pos, REPORT_EOF, &status);
    ffgbyt(f, static_cast<LONGLONG>(n), dst, &status);
    if (status) {
        if (status == END_OF_FILE) corrupt("data unit is truncated");
        fits_fail("cannot read the compressed table", status);
    }
}

struct Block {
    int64_t len = 0;
    int64_t off = 0;  // in the compressed heap
};

// --- output ---------------------------------------------------------------


// --- decoding a (tile, column) block --------------------------------------

void pwrite_all(int fd, const uint8_t* p, size_t n, int64_t pos) {
    while (n > 0) {
        const ssize_t w = ::pwrite(fd, p, n, static_cast<off_t>(pos));
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("cannot write the decoded table: ") + std::strerror(errno));
        }
        p += w;
        n -= static_cast<size_t>(w);
        pos += w;
    }
}

struct DecodeTarget {
    uint8_t* rows = nullptr;   // the tile's rows (a buffer of trows * naxis1 bytes)
    int fd = -1;               // output file: heap arrays are written there
    int64_t heap_pos = 0;      // file offset of the uncompressed heap
    int64_t heap_size = 0;
    int64_t naxis1 = 0;
};

// Contiguous heap arrays batched into one pwrite.
class HeapRun {
  public:
    explicit HeapRun(const DecodeTarget& t) : t_(t) {}
    uint8_t* reserve(int64_t off, int64_t n) {
        if (!buf_.empty() && off != start_ + static_cast<int64_t>(buf_.size())) flush();
        if (buf_.empty()) start_ = off;
        const size_t at = buf_.size();
        buf_.resize(at + static_cast<size_t>(n));
        uint8_t* p = buf_.data() + at;
        if (buf_.size() >= (size_t(8) << 20)) pending_flush_ = true;
        return p;
    }
    void done() {
        if (pending_flush_) flush();
    }
    void flush() {
        pending_flush_ = false;
        if (buf_.empty()) return;
        pwrite_all(t_.fd, buf_.data(), buf_.size(), t_.heap_pos + start_);
        buf_.clear();
    }

  private:
    const DecodeTarget& t_;
    std::vector<uint8_t> buf_;
    int64_t start_ = 0;
    bool pending_flush_ = false;
};

// Most bytes `clen` compressed bytes can expand to: deflate tops out at
// 1032:1 and RICE_1 at about 205:1 (32 equal 32-bit values in 5 bits). A
// block claiming more is corrupt; checking first keeps a header that lies
// about the sizes from driving the allocations.
bool expands_plausibly(int64_t clen, int64_t full) {
    return full <= checked_add(checked_mul(clen, 1040, "block size"), 1024, "block size");
}

int64_t block_bytes(const Layout& L, const Column& col, int64_t tile, int64_t* fixed_out = nullptr) {
    const int64_t trows = std::min(L.tile_rows, L.naxis2 - tile * L.tile_rows);
    const int64_t fixed = checked_mul(col.row_bytes, trows, "tile size");
    if (fixed_out != nullptr) *fixed_out = fixed;
    return col.vla ? checked_add(fixed, checked_mul(16, trows, "tile size"), "tile size") : fixed;
}

// Bytes [start, start + len) of the compressed heap, held at `base`.
struct HeapView {
    const uint8_t* base = nullptr;
    int64_t start = 0;
    int64_t len = 0;
};

void decode_block(const Layout& L, const Column& col, int64_t tile, const uint8_t* src, const Block& blk,
                  const HeapView& heap, const DecodeTarget& out) {
    const int64_t first_row = tile * L.tile_rows;
    const int64_t trows = std::min(L.tile_rows, L.naxis2 - first_row);
    const std::string what = "tile " + std::to_string(tile + 1) + " of column " + std::to_string(col.index + 1);
    int64_t fixed = 0;
    const int64_t full = block_bytes(L, col, tile, &fixed);
    if (!expands_plausibly(blk.len, full)) corrupt(what + " declares more bytes than its compressed size can hold");
    std::vector<uint8_t> cm(static_cast<size_t>(full));
    if (!col.vla && col.codec == kRice1) {
        rice_decode(src, static_cast<size_t>(blk.len), cm.data(), full / col.width, static_cast<int>(col.width),
                    what.c_str());
    } else {
        gunzip_exact(src, static_cast<size_t>(blk.len), cm.data(), static_cast<size_t>(full), what.c_str());
    }
    uint8_t* rows = out.rows + col.row_offset;
    const int sw = (!col.vla && col.codec == kGzip2) ? shuffle_width(col.elem) : 0;
    if (sw > 0) {
        const int64_t n = col.repeat * trows;  // elements in the tile
        for (int64_t r = 0; r < trows; ++r) {
            uint8_t* dst = rows + r * out.naxis1;
            for (int64_t k = 0; k < col.repeat; ++k) {
                const int64_t e = r * col.repeat + k;
                for (int b = 0; b < sw; ++b) dst[k * sw + b] = cm[static_cast<size_t>(b * n + e)];
            }
        }
    } else {
        for (int64_t r = 0; r < trows; ++r)
            std::memcpy(rows + r * out.naxis1, cm.data() + r * col.row_bytes, static_cast<size_t>(col.row_bytes));
    }
    if (!col.vla) return;

    // Variable-length arrays: original descriptors, then (len, off) pairs of
    // the compressed arrays in the compressed heap.
    const int dw = static_cast<int>(col.width) / 2;  // 4 (P) or 8 (Q)
    const uint8_t* pairs = cm.data() + fixed;
    HeapRun run(out);
    for (int64_t r = 0; r < trows; ++r) {
        const int64_t clen = load_descriptor(pairs + 16 * r, 8);
        const int64_t coff = load_descriptor(pairs + 16 * r + 8, 8);
        if (clen == 0) continue;
        const uint8_t* d = cm.data() + r * col.row_bytes;
        const int64_t vlen = load_descriptor(d, dw);
        const int64_t voff = load_descriptor(d + dw, dw);
        const std::string rw = "row " + std::to_string(first_row + r + 1) + " of column " + std::to_string(col.index + 1);
        if (clen < 0 || coff < 0 || vlen < 0 || voff < 0) corrupt("negative array descriptor in " + rw);
        if (coff > L.c_heap_size || clen > L.c_heap_size - coff) corrupt("compressed array of " + rw + " lies outside the heap");
        const int64_t vbytes = col.elem == 'X' ? (vlen + 7) / 8 : checked_mul(vlen, col.vla_elem_bytes, "array size");
        if (voff > out.heap_size || vbytes > out.heap_size - voff) corrupt("array of " + rw + " lies outside the heap");
        if (clen != vbytes && !expands_plausibly(clen, vbytes))
            corrupt("array of " + rw + " declares more bytes than its compressed size can hold");
        if (coff < heap.start || clen > heap.start + heap.len - coff)
            corrupt("compressed array of " + rw + " lies outside the heap bytes read for its tile");
        const uint8_t* csrc = heap.base + (coff - heap.start);
        uint8_t* vdst = run.reserve(voff, vbytes);
        if (clen == vbytes) {
            std::memcpy(vdst, csrc, static_cast<size_t>(vbytes));  // stored uncompressed
        } else if (col.codec == kRice1) {
            rice_decode(csrc, static_cast<size_t>(clen), vdst, vlen, static_cast<int>(col.vla_elem_bytes), rw.c_str());
        } else {
            gunzip_exact(csrc, static_cast<size_t>(clen), vdst, static_cast<size_t>(vbytes), rw.c_str());
            const int64_t eb = col.vla_elem_bytes;
            if (col.codec == kGzip2 && (eb == 2 || eb == 4 || eb == 8)) {
                std::vector<uint8_t> tmp(vdst, vdst + vbytes);
                for (int64_t e = 0; e < vlen; ++e)
                    for (int64_t b = 0; b < eb; ++b) vdst[e * eb + b] = tmp[static_cast<size_t>(b * vlen + e)];
            }
        }
        run.done();
    }
    run.flush();
}

void decode_impl(const std::string& src_path, int hdu, const std::string& out_path, int64_t out_data_offset,
                 int64_t out_heap_offset, int64_t out_heap_size, const std::vector<int>& want_cols,
                 const std::vector<int64_t>& want_tiles) {
    FitsHandleGuard h;
    int status = detail::open_fits_readonly(&h.fptr, src_path);
    if (status != 0 || h.fptr == nullptr) {
        throw std::runtime_error(detail::open_failure_message(src_path, status ? status : FILE_NOT_OPENED));
    }
    fits_movabs_hdu(h.fptr, hdu + 1, nullptr, &status);
    if (status) fits_fail("cannot move to HDU " + std::to_string(hdu), status);
    const Layout L = read_layout(h.fptr);

    std::vector<int> cols;
    if (want_cols.empty()) {
        for (int i = 0; i < L.ncols; ++i) cols.push_back(i);
    } else {
        for (int c : want_cols) {
            if (c < 0 || c >= L.ncols) throw std::out_of_range("column index out of range");
            cols.push_back(c);
        }
    }
    std::vector<int64_t> tiles;
    if (want_tiles.empty()) {
        for (int64_t t = 0; t < L.ntiles; ++t) tiles.push_back(t);
    } else {
        for (int64_t t : want_tiles) {
            if (t < 0 || t >= L.ntiles) throw std::out_of_range("tile index out of range");
            tiles.push_back(t);
        }
    }

    // Output: the caller laid the file out (header written, size set);
    // decoded tiles are written into it (holes elsewhere).
    const int fd = ::open(out_path.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + out_path + ": " + std::strerror(errno));
    struct FdGuard {
        int fd;
        ~FdGuard() { ::close(fd); }
    } fd_guard{fd};
    struct stat st;
    if (fstat(fd, &st) != 0) throw std::runtime_error("cannot stat " + out_path);
    const int64_t data_bytes = checked_mul(L.naxis1, L.naxis2, "table size");
    if (out_data_offset < 0 || out_heap_offset < out_data_offset + data_bytes || out_heap_size < 0 ||
        out_heap_offset + out_heap_size > static_cast<int64_t>(st.st_size))
        throw std::invalid_argument("output layout does not fit the decoded table");
    if (tiles.empty() || cols.empty() || L.naxis1 == 0) return;

    // The compressed rows of the wanted tiles (one row per tile).
    const int64_t ctable_bytes = checked_mul(L.c_naxis1, L.ntiles, "compressed table size");
    if (ctable_bytes > 0) {
        ffmbyt(h.fptr, L.data_start + ctable_bytes - 1, REPORT_EOF, &status);
        if (status) corrupt("data unit is truncated");
    }
    std::vector<uint8_t> ctable(static_cast<size_t>(ctable_bytes));
    read_bytes(h.fptr, L.data_start, static_cast<int64_t>(ctable.size()), ctable.data());

    struct Job {
        int col;
        int64_t tile;
        Block blk;
        size_t src = 0;  // offset of the block's bytes in `buf`
        HeapView heap;   // VLA columns: the heap bytes holding its arrays
        int64_t span_lo = 0, span_hi = 0;
    };
    std::vector<Job> jobs;
    bool any_vla = false;
    for (int64_t t : tiles) {
        for (int c : cols) {
            const Column& col = L.cols[c];
            if (col.repeat == 0) continue;
            const uint8_t* d = ctable.data() + t * L.c_naxis1 + L.c_desc_offset[c];
            const int w = L.c_desc_width[c] / 2;
            Block b{load_descriptor(d, w), load_descriptor(d + w, w)};
            if (b.len <= 0 || b.off < 0 || b.off > L.c_heap_size || b.len > L.c_heap_size - b.off)
                corrupt("tile " + std::to_string(t + 1) + " of column " + std::to_string(c + 1) +
                        " has an invalid heap descriptor" +
                        (L.heap_clipped ? std::string(" (the file ends before THEAP + PCOUNT: a THEAP gap that "
                                                      "PCOUNT does not count, as fpack writes it, with the heap "
                                                      "truncated?)")
                                        : std::string()));
            if (!expands_plausibly(b.len, block_bytes(L, col, t)))
                corrupt("tile " + std::to_string(t + 1) + " of column " + std::to_string(c + 1) +
                        " declares more bytes than its compressed size can hold");
            any_vla = any_vla || col.vla;
            jobs.push_back(Job{c, t, b});
        }
    }
    if (jobs.empty()) return;

    // Read the compressed bytes: the whole heap for a read of every tile
    // with VLA columns (or when the blocks are most of it), else the
    // blocks, then the heap ranges their VLA arrays occupy.
    std::vector<uint8_t> buf;
    std::vector<std::vector<uint8_t>> spans;
    const LONGLONG heap_pos = L.data_start + L.c_heap_start;
    bool whole_heap = any_vla && static_cast<int64_t>(tiles.size()) == L.ntiles;
    if (!whole_heap) {
        // Most of the heap: one read of all of it, unless the file ends
        // before the heap does (cut after the wanted blocks, which the
        // block reads below still serve).
        int64_t total = 0;
        for (auto& j : jobs) total += j.blk.len;
        const int64_t file_size = static_cast<int64_t>(h.fptr->Fptr->logfilesize);
        whole_heap = total * 10 >= L.c_heap_size * 9 && heap_pos + L.c_heap_size <= file_size;
    }
    if (whole_heap) {
        // Probe the end first: a corrupt PCOUNT must not allocate.
        if (L.c_heap_size > 0) {
            ffmbyt(h.fptr, heap_pos + L.c_heap_size - 1, REPORT_EOF, &status);
            if (status) corrupt("heap extends past the end of the file");
        }
        buf.resize(static_cast<size_t>(L.c_heap_size));
        read_bytes(h.fptr, heap_pos, L.c_heap_size, buf.data());
        for (auto& j : jobs) {
            j.src = static_cast<size_t>(j.blk.off);
            j.heap = HeapView{buf.data(), 0, L.c_heap_size};
        }
    } else {
        std::vector<size_t> order(jobs.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return jobs[a].blk.off < jobs[b].blk.off; });
        int64_t total = 0;
        for (auto& j : jobs) total += j.blk.len;
        buf.resize(static_cast<size_t>(total));
        size_t pos = 0;
        for (size_t i : order) {
            ffmbyt(h.fptr, heap_pos + jobs[i].blk.off + jobs[i].blk.len - 1, REPORT_EOF, &status);
            if (status) corrupt("heap extends past the end of the file");
            read_bytes(h.fptr, heap_pos + jobs[i].blk.off, jobs[i].blk.len, buf.data() + pos);
            jobs[i].src = pos;
            pos += static_cast<size_t>(jobs[i].blk.len);
        }
        if (any_vla) {
            // Where each VLA block's arrays sit: its (len, off) pairs, read
            // from the block (decoded again by decode_block). Pairs that are
            // invalid are skipped here and refused by decode_block.
            core::parallel_for(0, static_cast<int64_t>(jobs.size()), 1, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    Job& j = jobs[static_cast<size_t>(i)];
                    const Column& col = L.cols[j.col];
                    if (!col.vla) continue;
                    int64_t fixed = 0;
                    const int64_t full = block_bytes(L, col, j.tile, &fixed);
                    std::vector<uint8_t> cm(static_cast<size_t>(full));
                    const std::string what =
                        "tile " + std::to_string(j.tile + 1) + " of column " + std::to_string(j.col + 1);
                    gunzip_exact(buf.data() + j.src, static_cast<size_t>(j.blk.len), cm.data(),
                                 static_cast<size_t>(full), what.c_str());
                    int64_t lo = INT64_MAX, hi = 0;
                    for (int64_t k = 0; k < (full - fixed) / 16; ++k) {
                        const int64_t clen = load_descriptor(cm.data() + fixed + 16 * k, 8);
                        const int64_t coff = load_descriptor(cm.data() + fixed + 16 * k + 8, 8);
                        if (clen <= 0 || coff < 0 || coff > L.c_heap_size || clen > L.c_heap_size - coff) continue;
                        lo = std::min(lo, coff);
                        hi = std::max(hi, coff + clen);
                    }
                    if (hi > 0) {
                        j.span_lo = lo;
                        j.span_hi = hi;
                    }
                }
            });
            // Merge the spans (gaps under 1 MiB are read through) and read them.
            std::vector<std::pair<int64_t, int64_t>> ranges;
            for (const auto& j : jobs)
                if (j.span_hi > j.span_lo) ranges.emplace_back(j.span_lo, j.span_hi);
            std::sort(ranges.begin(), ranges.end());
            std::vector<std::pair<int64_t, int64_t>> merged;
            for (const auto& r : ranges) {
                if (!merged.empty() && r.first <= merged.back().second + (int64_t(1) << 20))
                    merged.back().second = std::max(merged.back().second, r.second);
                else
                    merged.push_back(r);
            }
            spans.resize(merged.size());
            for (size_t m = 0; m < merged.size(); ++m) {
                const int64_t n = merged[m].second - merged[m].first;
                ffmbyt(h.fptr, heap_pos + merged[m].second - 1, REPORT_EOF, &status);
                if (status) corrupt("heap extends past the end of the file");
                spans[m].resize(static_cast<size_t>(n));
                read_bytes(h.fptr, heap_pos + merged[m].first, n, spans[m].data());
            }
            for (auto& j : jobs) {
                if (j.span_hi <= j.span_lo) continue;
                const auto it = std::upper_bound(
                    merged.begin(), merged.end(), std::make_pair(j.span_lo, INT64_MAX));
                const size_t m = static_cast<size_t>(it - merged.begin()) - 1;
                j.heap = HeapView{spans[m].data(), merged[m].first, merged[m].second - merged[m].first};
            }
        }
    }
    h.release();

    // Tiles in batches of row buffers (about 256 MB at most); the (tile,
    // column) blocks of a batch decode in parallel into them, then each
    // tile is written with one pwrite.
    const int64_t tile_bytes = std::max<int64_t>(1, checked_mul(L.tile_rows, L.naxis1, "tile size"));
    const size_t per_batch = static_cast<size_t>(std::max<int64_t>(1, (int64_t(256) << 20) / tile_bytes));
    size_t first = 0;
    while (first < jobs.size()) {
        // jobs are grouped by tile (tile-major order)
        std::vector<int64_t> batch_tiles;
        size_t last = first;
        while (last < jobs.size()) {
            if (batch_tiles.empty() || batch_tiles.back() != jobs[last].tile) {
                if (batch_tiles.size() == per_batch) break;
                batch_tiles.push_back(jobs[last].tile);
            }
            ++last;
        }
        // calloc: large blocks come zeroed from the kernel (no memset), and
        // the bytes of columns not decoded stay zero.
        struct Rows {
            uint8_t* p = nullptr;
            size_t n = 0;
            ~Rows() { std::free(p); }
        };
        std::vector<Rows> rows(batch_tiles.size());
        for (size_t k = 0; k < batch_tiles.size(); ++k) {
            const int64_t fr = batch_tiles[k] * L.tile_rows;
            rows[k].n = static_cast<size_t>(std::min(L.tile_rows, L.naxis2 - fr) * L.naxis1);
            rows[k].p = static_cast<uint8_t*>(std::calloc(std::max<size_t>(1, rows[k].n), 1));
            if (rows[k].p == nullptr) throw std::bad_alloc();
        }
        core::parallel_for(static_cast<int64_t>(first), static_cast<int64_t>(last), 1, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const Job& j = jobs[static_cast<size_t>(i)];
                const size_t k = static_cast<size_t>(
                    std::find(batch_tiles.begin(), batch_tiles.end(), j.tile) - batch_tiles.begin());
                DecodeTarget target{rows[k].p, fd, out_heap_offset, out_heap_size, L.naxis1};
                decode_block(L, L.cols[j.col], j.tile, buf.data() + j.src, j.blk, j.heap, target);
            }
        });
        for (size_t k = 0; k < batch_tiles.size(); ++k) {
            const int64_t fr = batch_tiles[k] * L.tile_rows;
            pwrite_all(fd, rows[k].p, rows[k].n, out_data_offset + fr * L.naxis1);
        }
        first = last;
    }
}

// --- encoding --------------------------------------------------------------

struct EncodeResult {
    int64_t ntiles = 0;
    int64_t tile_rows = 0;
    int64_t heap_size = 0;
    std::vector<int64_t> max_len;
    std::vector<std::string> codecs;
};

EncodeResult encode_impl(const std::string& src_path, int hdu, const std::string& out_path, int64_t out_data_offset,
                     const std::vector<std::string>& codecs, int64_t tile_rows) {
    FitsHandleGuard h;
    int status = detail::open_fits_readonly(&h.fptr, src_path);
    if (status != 0 || h.fptr == nullptr) {
        throw std::runtime_error(detail::open_failure_message(src_path, status ? status : FILE_NOT_OPENED));
    }
    fits_movabs_hdu(h.fptr, hdu + 1, nullptr, &status);
    if (status) fits_fail("cannot move to HDU " + std::to_string(hdu), status);
    int hdutype = 0;
    fits_get_hdu_type(h.fptr, &hdutype, &status);
    if (status || hdutype != BINARY_TBL) throw std::invalid_argument("only binary tables can be tile-compressed");

    const int ncols = static_cast<int>(read_key_ll(h.fptr, "TFIELDS", true));
    const int64_t naxis1 = read_key_ll(h.fptr, "NAXIS1", true);
    const int64_t nrows = read_key_ll(h.fptr, "NAXIS2", true);
    const int64_t pcount = read_key_ll(h.fptr, "PCOUNT", false, 0);
    const int64_t table_bytes = checked_mul(naxis1, nrows, "table size");
    const int64_t heap_start = read_key_ll(h.fptr, "THEAP", false, table_bytes);
    if (heap_start < table_bytes || heap_start - table_bytes > pcount) corrupt("heap outside the data unit");
    const int64_t heap_size = pcount - (heap_start - table_bytes);
    if (static_cast<int>(codecs.size()) != ncols) throw std::invalid_argument("one codec per column is required");
    if (ncols < 1 || nrows < 1) throw std::invalid_argument("an empty table is not tile-compressed");
    if (tile_rows < 1) throw std::invalid_argument("tile_rows must be positive");
    tile_rows = std::min(tile_rows, nrows);
    LONGLONG headstart = 0, data_start = 0, dataend = 0;
    fits_get_hduaddrll(h.fptr, &headstart, &data_start, &dataend, &status);
    if (status) fits_fail("cannot locate the data unit", status);

    std::vector<Column> cols;
    int64_t off = 0;
    for (int i = 0; i < ncols; ++i) {
        std::string tform;
        if (!read_key_string(h.fptr, "TFORM" + std::to_string(i + 1), &tform))
            throw std::invalid_argument("missing TFORM" + std::to_string(i + 1));
        Column col = parse_form(tform, i);
        col.codec = parse_codec(codecs[i], true);
        col.row_offset = off;
        off = checked_add(off, col.row_bytes, "row width");
        if (col.vla && col.elem == 'X')
            throw std::invalid_argument("variable-length bit columns (TFORM " + tform +
                                        ") cannot be tile-compressed");
        if (col.codec == kRice1 && !rice_ok(col.elem))
            throw std::invalid_argument("RICE_1 is not valid for column " + std::to_string(i + 1) + " (TFORM " +
                                        tform + ")");
        if (!col.vla && col.codec == kGzip2 && shuffle_width(col.elem) == 0) col.codec = kGzip1;
        cols.push_back(col);
    }
    if (off != naxis1) throw std::invalid_argument("NAXIS1 does not match the column widths");

    const int64_t ntiles = (nrows - 1) / tile_rows + 1;
    const int64_t ndesc = checked_mul(ntiles, static_cast<int64_t>(ncols) * 16, "descriptor table");
    std::vector<uint8_t> desc(static_cast<size_t>(ndesc), 0);
    std::vector<int64_t> maxlen(static_cast<size_t>(ncols), 0);

    const int fd = ::open(out_path.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + out_path + ": " + std::strerror(errno));
    struct FdGuard {
        int fd;
        ~FdGuard() { ::close(fd); }
    } fd_guard{fd};
    auto pwrite_all = [&](const uint8_t* p, size_t n, int64_t pos) {
        while (n > 0) {
            const ssize_t w = ::pwrite(fd, p, n, static_cast<off_t>(pos));
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("cannot write the compressed table: ") + std::strerror(errno));
            }
            p += w;
            n -= static_cast<size_t>(w);
            pos += w;
        }
    };
    const int64_t heap_base = out_data_offset + ndesc;
    int64_t cursor = 0;

    const int64_t tile_bytes = std::max<int64_t>(1, checked_mul(tile_rows, naxis1, "tile size"));
    const int64_t budget = std::max<int64_t>(tile_bytes, int64_t(256) << 20);
    const int64_t batch = std::max<int64_t>(1, std::min<int64_t>(budget / tile_bytes, 4 * core::thread_count()));

    struct Piece {
        std::vector<uint8_t> blob;                 // fixed column block / VLA descriptor block
        std::vector<std::vector<uint8_t>> arrays;  // VLA: one stored array per row
        std::vector<int64_t> raw_len;              // VLA: uncompressed bytes per row
        std::vector<int64_t> arr_off;              // VLA: heap offset per row
    };

    for (int64_t t0 = 0; t0 < ntiles; t0 += batch) {
        const int64_t t1 = std::min(ntiles, t0 + batch);
        const int64_t r0 = t0 * tile_rows;
        const int64_t r1 = std::min(nrows, t1 * tile_rows);
        std::vector<uint8_t> rows(static_cast<size_t>(checked_mul(r1 - r0, naxis1, "batch size")));
        read_bytes(h.fptr, data_start + r0 * naxis1, static_cast<int64_t>(rows.size()), rows.data());
        const int64_t nt = t1 - t0;
        std::vector<Piece> pieces(static_cast<size_t>(nt * ncols));
        // VLA arrays come from the source heap (serial reads).
        for (int64_t t = t0; t < t1; ++t) {
            const int64_t fr = t * tile_rows;
            const int64_t tr = std::min(tile_rows, nrows - fr);
            for (int c = 0; c < ncols; ++c) {
                const Column& col = cols[c];
                if (!col.vla || col.repeat == 0) continue;
                Piece& p = pieces[static_cast<size_t>((t - t0) * ncols + c)];
                p.arrays.resize(static_cast<size_t>(tr));
                p.raw_len.assign(static_cast<size_t>(tr), 0);
                p.arr_off.assign(static_cast<size_t>(tr), 0);
                const int dw = static_cast<int>(col.width) / 2;
                for (int64_t r = 0; r < tr; ++r) {
                    const uint8_t* d = rows.data() + (fr - r0 + r) * naxis1 + col.row_offset;
                    const int64_t vlen = load_descriptor(d, dw);
                    const int64_t voff = load_descriptor(d + dw, dw);
                    if (vlen < 0 || voff < 0) corrupt("negative array descriptor");
                    const int64_t vb = checked_mul(vlen, col.vla_elem_bytes, "array size");
                    if (voff > heap_size || vb > heap_size - voff) corrupt("array descriptor outside the heap");
                    p.raw_len[static_cast<size_t>(r)] = vb;
                    if (vlen == 0) continue;
                    auto& a = p.arrays[static_cast<size_t>(r)];
                    a.resize(static_cast<size_t>(vb));
                    read_bytes(h.fptr, data_start + heap_start + voff, vb, a.data());
                }
            }
        }
        // Phase 1: compress fixed blocks and VLA arrays.
        {
            core::parallel_for(0, nt * ncols, 1, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    const int64_t t = t0 + i / ncols;
                    const Column& col = cols[static_cast<size_t>(i % ncols)];
                    if (col.repeat == 0) continue;
                    Piece& p = pieces[static_cast<size_t>(i)];
                    const int64_t fr = t * tile_rows;
                    const int64_t tr = std::min(tile_rows, nrows - fr);
                    if (col.vla) {
                        const int64_t eb = col.vla_elem_bytes;
                        for (auto& a : p.arrays) {
                            if (a.empty()) continue;
                            const int64_t vlen = static_cast<int64_t>(a.size()) / eb;
                            std::vector<uint8_t> z;
                            if (col.codec == kRice1) {
                                z = rice_encode(a.data(), vlen, static_cast<int>(eb));
                            } else if (col.codec == kGzip2 && (eb == 2 || eb == 4 || eb == 8)) {
                                std::vector<uint8_t> s(a.size());
                                for (int64_t el = 0; el < vlen; ++el)
                                    for (int64_t k = 0; k < eb; ++k) s[static_cast<size_t>(k * vlen + el)] = a[static_cast<size_t>(el * eb + k)];
                                z = gzip(s.data(), s.size());
                            } else {
                                z = gzip(a.data(), a.size());
                            }
                            if (z.size() < a.size()) a.swap(z);  // else stored as is
                        }
                        continue;
                    }
                    const uint8_t* src = rows.data() + (fr - r0) * naxis1 + col.row_offset;
                    const int64_t n = col.repeat * tr;
                    std::vector<uint8_t> cm(static_cast<size_t>(col.row_bytes * tr));
                    const int sw = col.codec == kGzip2 ? shuffle_width(col.elem) : 0;
                    if (sw > 0) {
                        for (int64_t r = 0; r < tr; ++r)
                            for (int64_t k = 0; k < col.repeat; ++k)
                                for (int bb = 0; bb < sw; ++bb)
                                    cm[static_cast<size_t>(bb * n + r * col.repeat + k)] = src[r * naxis1 + k * sw + bb];
                    } else {
                        for (int64_t r = 0; r < tr; ++r)
                            std::memcpy(cm.data() + r * col.row_bytes, src + r * naxis1, static_cast<size_t>(col.row_bytes));
                    }
                    if (col.codec == kRice1) {
                        p.blob = rice_encode(cm.data(), n, static_cast<int>(col.width));
                    } else {
                        p.blob = gzip(cm.data(), cm.size());
                    }
                }
            });
        }
        // Phase 2: place the VLA arrays in the heap.
        for (auto& p : pieces) {
            for (size_t r = 0; r < p.arrays.size(); ++r) {
                if (p.arrays[r].empty()) continue;
                p.arr_off[r] = cursor;
                cursor += static_cast<int64_t>(p.arrays[r].size());
            }
        }
        // Phase 3: VLA descriptor blocks (original descriptors + (len, off)).
        {
            core::parallel_for(0, nt * ncols, 1, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    const Column& col = cols[static_cast<size_t>(i % ncols)];
                    if (!col.vla || col.repeat == 0) continue;
                    const int64_t t = t0 + i / ncols;
                    Piece& p = pieces[static_cast<size_t>(i)];
                    const int64_t fr = t * tile_rows;
                    const int64_t tr = std::min(tile_rows, nrows - fr);
                    std::vector<uint8_t> d(static_cast<size_t>((col.row_bytes + 16) * tr), 0);
                    for (int64_t r = 0; r < tr; ++r)
                        std::memcpy(d.data() + r * col.row_bytes, rows.data() + (fr - r0 + r) * naxis1 + col.row_offset,
                                    static_cast<size_t>(col.row_bytes));
                    uint8_t* pairs = d.data() + col.row_bytes * tr;
                    for (int64_t r = 0; r < tr; ++r) {
                        const auto& a = p.arrays[static_cast<size_t>(r)];
                        if (a.empty()) continue;
                        store_be64(pairs + 16 * r, static_cast<uint64_t>(a.size()));
                        store_be64(pairs + 16 * r + 8, static_cast<uint64_t>(p.arr_off[static_cast<size_t>(r)]));
                    }
                    p.blob = gzip(d.data(), d.size());
                }
            });
        }
        // Phase 4: write, in tile order.
        for (int64_t t = t0; t < t1; ++t) {
            for (int c = 0; c < ncols; ++c) {
                Piece& p = pieces[static_cast<size_t>((t - t0) * ncols + c)];
                for (size_t r = 0; r < p.arrays.size(); ++r) {
                    if (p.arrays[r].empty()) continue;
                    pwrite_all(p.arrays[r].data(), p.arrays[r].size(), heap_base + p.arr_off[r]);
                }
                if (cols[c].repeat == 0) continue;
                const int64_t len = static_cast<int64_t>(p.blob.size());
                pwrite_all(p.blob.data(), p.blob.size(), heap_base + cursor);
                uint8_t* dd = desc.data() + (t * ncols + c) * 16;
                store_be64(dd, static_cast<uint64_t>(len));
                store_be64(dd + 8, static_cast<uint64_t>(cursor));
                maxlen[static_cast<size_t>(c)] = std::max(maxlen[static_cast<size_t>(c)], len);
                cursor += len;
                std::vector<uint8_t>().swap(p.blob);
            }
        }
    }
    pwrite_all(desc.data(), desc.size(), out_data_offset);

    EncodeResult result;
    result.ntiles = ntiles;
    result.tile_rows = tile_rows;
    result.heap_size = cursor;
    result.max_len = maxlen;
    for (const auto& col : cols)
        result.codecs.push_back(col.codec == kRice1 ? "RICE_1" : (col.codec == kGzip2 ? "GZIP_2" : "GZIP_1"));
    return result;
}

}  // namespace
}  // namespace ztable
}  // namespace torchfits

void bind_ztable(nb::module_& m) {
    m.def(
        "ztable_decode",
        [](const std::string& src_path, int hdu, const std::string& out_path, int64_t out_data_offset,
           int64_t out_heap_offset, int64_t out_heap_size, const std::vector<int>& columns,
           const std::vector<int64_t>& tiles) {
            nb::gil_scoped_release nogil;
            torchfits::ztable::decode_impl(src_path, hdu, out_path, out_data_offset, out_heap_offset,
                                           out_heap_size, columns, tiles);
        },
        nb::arg("src_path"), nb::arg("hdu"), nb::arg("out_path"), nb::arg("out_data_offset"),
        nb::arg("out_heap_offset"), nb::arg("out_heap_size"), nb::arg("columns"), nb::arg("tiles"),
        "Expand row tiles of a tile-compressed table HDU (0-based) into the data unit of out_path.");
    m.def(
        "ztable_encode",
        [](const std::string& src_path, int hdu, const std::string& out_path, int64_t out_data_offset,
           const std::vector<std::string>& codecs, int64_t tile_rows) {
            torchfits::ztable::EncodeResult r;
            {
                nb::gil_scoped_release nogil;
                r = torchfits::ztable::encode_impl(src_path, hdu, out_path, out_data_offset, codecs, tile_rows);
            }
            nb::dict out;
            out["ntiles"] = r.ntiles;
            out["tile_rows"] = r.tile_rows;
            out["heap_size"] = r.heap_size;
            out["max_len"] = r.max_len;
            out["codecs"] = r.codecs;
            return out;
        },
        nb::arg("src_path"), nb::arg("hdu"), nb::arg("out_path"), nb::arg("out_data_offset"), nb::arg("codecs"),
        nb::arg("tile_rows"),
          "Tile-compress binary table HDU `hdu` (0-based) of src_path into out_path at out_data_offset.");
}
