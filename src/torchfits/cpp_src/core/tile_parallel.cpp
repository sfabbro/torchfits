#include "core/tile_parallel.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include <bit>
#include <cerrno>
#include <climits>
#include <cmath>

#include "core/fits_core.h"
#include "core/parallel.h"

// CFITSIO internals the tile encoder calls. They are ordinary (non-static)
// functions of the vendored library, declared in fitsio2.h or only inside
// imcompress.c; fitsio2.h itself has no C++ linkage guards, so the ones used
// here are declared again with C linkage.
extern "C" {
int imcomp_convert_tile_tshort(fitsfile* outfptr, void* tiledata, long tilelen, int nullcheck,
                               void* nullflagval, int nullval, int zbitpix, double scale,
                               double zero, double actual_bzero, int* intlength, int* status);
int imcomp_convert_tile_tushort(fitsfile* outfptr, void* tiledata, long tilelen, int nullcheck,
                                void* nullflagval, int nullval, int zbitpix, double scale,
                                double zero, int* intlength, int* status);
int imcomp_convert_tile_tint(fitsfile* outfptr, void* tiledata, long tilelen, int nullcheck,
                             void* nullflagval, int nullval, int zbitpix, double scale,
                             double zero, int* intlength, int* status);
int imcomp_convert_tile_tuint(fitsfile* outfptr, void* tiledata, long tilelen, int nullcheck,
                              void* nullflagval, int nullval, int zbitpix, double scale,
                              double zero, int* intlength, int* status);
int imcomp_convert_tile_tbyte(fitsfile* outfptr, void* tiledata, long tilelen, int nullcheck,
                              void* nullflagval, int nullval, int zbitpix, double scale,
                              double zero, int* intlength, int* status);
int imcomp_convert_tile_tsbyte(fitsfile* outfptr, void* tiledata, long tilelen, int nullcheck,
                               void* nullflagval, int nullval, int zbitpix, double scale,
                               double zero, int* intlength, int* status);
int imcomp_convert_tile_tfloat(fitsfile* outfptr, long row, void* tiledata, long tilelen,
                               long tilenx, long tileny, int nullcheck, void* nullflagval,
                               int nullval, int zbitpix, double scale, double zero,
                               int* intlength, int* flag, double* bscale, double* bzero,
                               int* status);
int imcomp_convert_tile_tdouble(fitsfile* outfptr, long row, void* tiledata, long tilelen,
                                long tilenx, long tileny, int nullcheck, void* nullflagval,
                                int nullval, int zbitpix, double scale, double zero,
                                int* intlength, int* flag, double* bscale, double* bzero,
                                int* status);
int imcomp_merge_overlap(char* tile, int pixlen, int ndim, long* tfpixel, long* tlpixel,
                         char* bnullarray, char* image, long* fpixel, long* lpixel,
                         int nullcheck, int* status);
int fits_rcomp(int a[], int nx, unsigned char* c, int clen, int nblock);
int fits_rcomp_short(short a[], int nx, unsigned char* c, int clen, int nblock);
int fits_rcomp_byte(signed char a[], int nx, unsigned char* c, int clen, int nblock);
int pl_p2li(int* pxsrc, int xs, short* lldst, int npix);
int compress2mem_from_mem(char* inmemptr, size_t inmemsize, char** buffptr, size_t* buffsize,
                          void* (*mem_realloc)(void* p, size_t newsize), size_t* filesize,
                          int* status);
void ffswap2(short* values, long nvalues);
void ffswap4(int* values, long nvalues);
void ffswap8(double* values, long nvalues);
// The conversions fits_read_img applies to integer pixels read as float or
// double (getcole.c, getcold.c).
int fffi1r4(unsigned char* input, long ntodo, double scale, double zero, int nullcheck,
            unsigned char tnull, float nullval, char* nullarray, int* anynull, float* output,
            int* status);
int fffi2r4(short* input, long ntodo, double scale, double zero, int nullcheck, short tnull,
            float nullval, char* nullarray, int* anynull, float* output, int* status);
int fffi4r8(int* input, long ntodo, double scale, double zero, int nullcheck, int tnull,
            double nullval, char* nullarray, int* anynull, double* output, int* status);
int fffi8r8(LONGLONG* input, long ntodo, double scale, double zero, int nullcheck, LONGLONG tnull,
            double nullval, char* nullarray, int* anynull, double* output, int* status);
}

namespace torchfits {
namespace detail {
namespace {

// imcompress.c / fitsio2.h constants (not in fitsio.h).
constexpr int kNoQuantize = 9999;            // NO_QUANTIZE
constexpr LONGLONG kDataUndefined = -1;      // DATA_UNDEFINED
constexpr int kCompressNullValue = -2147483647;  // COMPRESS_NULL_VALUE
constexpr int kMaxCompressDim = 6;           // MAX_COMPRESS_DIM

bool host_is_byteswapped() {
    const uint16_t probe = 1;
    unsigned char first = 0;
    std::memcpy(&first, &probe, 1);
    return first == 1;  // little-endian: FITS big-endian bytes need swapping
}

// Below this many decoded / encoded pixels a request stays serial. Measured on
// a 4-core host (int16, RICE_1 and GZIP_2, row tiles): a parallel read already
// breaks even at 128x128 (sibling opens cost ~10 us each), a parallel write
// only from about 256x256 (0.89 -> 0.68 ms RICE_1); 64 Ki pixels keeps every
// request below that at the serial speed and leaves small cutouts in data
// loaders on one thread.
std::atomic<int64_t> g_min_pixels{int64_t{1} << 16};
std::atomic<uint64_t> g_parallel_reads{0};
std::atomic<uint64_t> g_parallel_writes{0};
std::atomic<int64_t> g_last_write_pending_peak{0};
thread_local ProgressSlot* t_progress_slot = nullptr;

size_t datatype_bytes(int datatype) {
    switch (datatype) {
        case TBYTE:
        case TSBYTE: return 1;
        case TSHORT:
        case TUSHORT: return sizeof(short);
        case TINT:
        case TUINT: return sizeof(int);
        case TLONG:
        case TULONG: return sizeof(long);
        case TFLOAT: return sizeof(float);
        case TDOUBLE: return sizeof(double);
        default: return 0;
    }
}

// ---------------------------------------------------------------------------
// Sibling handles
// ---------------------------------------------------------------------------

// Give `sibling` the HDU start offsets `primary` has already learned, so the
// move below is one seek instead of a walk over every preceding header. Both
// handles read the same file version (checked by the caller), so these are
// exactly the offsets the sibling would find by walking (same rule as
// seed_hdu_offsets in fits_core.cpp).
void copy_hdu_offsets(fitsfile* primary, fitsfile* sibling) {
    const FITSfile* from = primary->Fptr;
    FITSfile* to = sibling->Fptr;
    if (from == nullptr || to == nullptr || to->writemode != READONLY) return;
    if (from->logfilesize != to->logfilesize || from->maxhdu <= to->maxhdu) return;
    if (from->headstart[0] != to->headstart[0] || from->headstart[1] != to->headstart[1]) return;
    const int known = from->maxhdu + 2;  // entries 0 .. maxhdu + 1
    if (known > to->MAXHDU + 1) {
        const size_t entries = static_cast<size_t>(known) + 1000;
        auto* grown = static_cast<LONGLONG*>(realloc(to->headstart, entries * sizeof(LONGLONG)));
        if (grown == nullptr) return;
        to->headstart = grown;
        to->MAXHDU = static_cast<int>(entries) - 1;
    }
    for (int i = to->maxhdu + 2; i < known; ++i) to->headstart[i] = from->headstart[i];
    to->maxhdu = from->maxhdu;
}

// The version of the regular file `fptr`'s descriptor reads, or false.
bool current_descriptor_version(fitsfile* fptr, FileVersion* out) {
    const int fd = handle_file_descriptor(fptr);
    struct stat st {};
    if (fd < 0 || ::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    *out = file_version_of(st);
    return true;
}

void close_quietly(fitsfile* fptr) {
    if (fptr == nullptr) return;
    int status = 0;
    fits_close_file(fptr, &status);
}

// A small pool of read handles for one parallel read: the caller's own handle
// plus up to `capacity - 1` siblings opened on demand by the threads that need
// them (concurrently). A thread that finds none it can use gets nullptr and
// defers its band to the caller.
class HandlePool {
public:
    HandlePool(fitsfile* primary, int capacity, const SiblingOpener& opener)
        : primary_(primary), capacity_(capacity), opener_(opener) {
        idle_.push_back(primary);
        live_ = 1;
    }
    ~HandlePool() {
        for (fitsfile* h : opened_) close_quietly(h);
    }
    HandlePool(const HandlePool&) = delete;
    HandlePool& operator=(const HandlePool&) = delete;

    fitsfile* acquire() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!idle_.empty()) {
                fitsfile* h = idle_.back();
                idle_.pop_back();
                return h;
            }
            if (open_failed_ || live_ >= capacity_) return nullptr;
            ++live_;  // reserve a slot; the open runs outside the lock
        }
        fitsfile* h = nullptr;
        try {
            h = opener_ ? opener_(primary_) : open_sibling_handle(primary_);
        } catch (...) {
            h = nullptr;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (h == nullptr) {
            open_failed_ = true;
            --live_;
            return nullptr;
        }
        opened_.push_back(h);
        return h;
    }

    void release(fitsfile* h) {
        std::lock_guard<std::mutex> lock(mutex_);
        idle_.push_back(h);
    }

private:
    fitsfile* primary_;
    int capacity_;
    const SiblingOpener& opener_;
    std::mutex mutex_;
    std::vector<fitsfile*> idle_;
    std::vector<fitsfile*> opened_;
    int live_ = 0;
    bool open_failed_ = false;
};

bool read_datatype_supported(int datatype) {
    switch (datatype) {
        case TBYTE: case TSBYTE: case TSHORT: case TUSHORT: case TINT: case TUINT:
        case TLONG: case TULONG: case TFLOAT: case TDOUBLE:
            return true;
        default:
            return false;
    }
}

// Decode [fpixel, lpixel] (1-based, inclusive, increment 1) of the compressed
// image `fptr` is on in bands of whole tiles, concurrently. False (nothing
// read, *status untouched) when the request should stay serial.
bool try_parallel_read(fitsfile* fptr, int datatype, int naxis, const long* fpixel,
                       const long* lpixel, void* nulval, void* out, int* anynul, int* status,
                       const SiblingOpener& opener) {
    if (*status > 0 || fptr == nullptr || fptr->Fptr == nullptr) return false;
    if (!read_datatype_supported(datatype)) return false;
    FITSfile* f = fptr->Fptr;
    // The cheap gates first: a single-threaded process (or a nested call on a
    // pool worker) and small requests never look further.
    const int threads = core::available_threads();
    if (threads < 2) return false;
    if (fptr->HDUposition != f->curhdu || !f->compressimg) return false;
    const int ndim = f->zndim;
    if (ndim < 1 || ndim > kMaxCompressDim || ndim != naxis) return false;
    if (!opener && (f->writemode != READONLY || handle_file_descriptor(fptr) < 0)) return false;

    long tiles_along[kMaxCompressDim];
    int64_t decoded = 1;
    int split = -1;
    for (int i = 0; i < ndim; ++i) {
        const long n = f->znaxis[i];
        const long ts = f->tilesize[i];
        if (ts <= 0 || n <= 0) return false;
        if (fpixel[i] < 1 || lpixel[i] < fpixel[i] || lpixel[i] > n) return false;
        const long t0 = (fpixel[i] - 1) / ts;
        const long t1 = (lpixel[i] - 1) / ts;
        tiles_along[i] = t1 - t0 + 1;
        const long lo = t0 * ts;
        const long hi = std::min<long>((t1 + 1) * ts, n);
        decoded *= static_cast<int64_t>(hi - lo);
        if (lpixel[i] > fpixel[i]) split = i;
    }
    if (split < 0 || tiles_along[split] < 2) return false;
    if (decoded < g_min_pixels.load(std::memory_order_relaxed)) return false;

    const size_t elem = datatype_bytes(datatype);
    // Output pixels per unit step of the split axis: the box extents of the
    // faster axes. Axes above `split` have extent 1 in the box.
    int64_t inner = 1;
    for (int i = 0; i < split; ++i) inner *= static_cast<int64_t>(lpixel[i] - fpixel[i] + 1);
    const long ts = f->tilesize[split];
    const long first_tile = (fpixel[split] - 1) / ts;
    const int64_t bands = tiles_along[split];
    const int workers = static_cast<int>(std::min<int64_t>(threads, bands));
    // A few bands per thread so a slow core (or a costly tile) claims fewer.
    const int64_t target_chunks = std::min<int64_t>(bands, static_cast<int64_t>(workers) * 4);
    const int64_t grain = (bands + target_chunks - 1) / target_chunks;

    HandlePool handles(fptr, workers, opener);
    std::mutex result_mutex;
    int64_t error_band = -1;
    int error_status = 0;
    int any_null = 0;
    std::vector<std::pair<int64_t, int64_t>> deferred;
    char* const out_bytes = static_cast<char*>(out);

    auto read_band = [&](fitsfile* h, int64_t b, int64_t e) {
        long sf[kMaxCompressDim];
        long sl[kMaxCompressDim];
        long inc[kMaxCompressDim];
        for (int i = 0; i < ndim; ++i) {
            sf[i] = fpixel[i];
            sl[i] = lpixel[i];
            inc[i] = 1;
        }
        sf[split] = std::max<long>(fpixel[split], (first_tile + static_cast<long>(b)) * ts + 1);
        sl[split] = std::min<long>(lpixel[split], (first_tile + static_cast<long>(e)) * ts);
        char* dst = out_bytes + static_cast<size_t>(sf[split] - fpixel[split]) *
                                    static_cast<size_t>(inner) * elem;
        int st = 0;
        int an = 0;
        fits_read_subset(h, datatype, sf, sl, inc, nulval, dst, &an, &st);
        std::lock_guard<std::mutex> lock(result_mutex);
        if (an) any_null = 1;
        // Report the error of the first failing band, whatever order the
        // bands ran in, so a corrupt file fails the same way every time.
        if (st > 0 && (error_band < 0 || b < error_band)) {
            error_band = b;
            error_status = st;
        }
    };

    core::parallel_for(0, bands, grain, [&](int64_t b, int64_t e) {
        fitsfile* h = handles.acquire();
        if (h == nullptr) {
            std::lock_guard<std::mutex> lock(result_mutex);
            deferred.emplace_back(b, e);
            return;
        }
        read_band(h, b, e);
        handles.release(h);
    });
    // Bands no handle was available for (a sibling could not be opened) run
    // here, on the caller's handle, now that no other thread uses it.
    for (const auto& band : deferred) read_band(fptr, band.first, band.second);

    if (anynul) *anynul = any_null;
    if (error_status > 0) *status = error_status;
    g_parallel_reads.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// ---------------------------------------------------------------------------
// Tile encoding (the compute half of imcompress.c imcomp_compress_tile)
// ---------------------------------------------------------------------------
//
// The functions below follow CFITSIO 4.7.0's imcomp_compress_tile() and
// fits_write_compressed_img() branch for branch; they differ only in where the
// compressed bytes go (a per-tile buffer here, the heap there). Small static
// helpers of imcompress.c are reproduced verbatim in spirit. The parity tests
// (tests/test_tile_parallel.py) compare every byte of the output with the
// serial CFITSIO write for each codec, pixel type and tile shape.

struct FreeDeleter {
    void operator()(void* p) const { std::free(p); }
};

struct EncodedTile {
    int status = 0;
    bool quantized = true;  // imcomp_compress_tile's `flag`
    bool shorts = false;    // PLIO: nelem 16-bit words (written with ffpcli)
    long nelem = 0;
    double bscale = 1.0;
    double bzero = 0.0;
    std::unique_ptr<unsigned char, FreeDeleter> data;
    size_t bytes = 0;  // size of `data`
    std::atomic<bool> ready{false};

    // Take `buf`, cut down to the `nbytes` the encoder produced. The encoders
    // write into a buffer sized for the worst case (about the tile's raw
    // size), and a tile can wait for its turn to be stored: without the cut
    // every waiting tile kept a raw-sized buffer.
    void keep(unsigned char* buf, size_t nbytes) {
        if (buf != nullptr && nbytes > 0) {
            if (void* small = realloc(buf, nbytes)) buf = static_cast<unsigned char*>(small);
        }
        data.reset(buf);
        bytes = buf != nullptr ? nbytes : 0;
    }
};

void float2nan(float* indata, long tilelen, int* outdata, float nullflagval) {
    for (long ii = 0; ii < tilelen; ii++) {
        if (indata[ii] == nullflagval) outdata[ii] = -1;
    }
}

void double2nan(double* indata, long tilelen, LONGLONG* outdata, double nullflagval) {
    for (long ii = 0; ii < tilelen; ii++) {
        if (indata[ii] == nullflagval) outdata[ii] = -1;
    }
}

// fits_shuffle_{2,4,8}bytes: byte-plane transpose for GZIP_2.
void shuffle_bytes(char* heap, LONGLONG length, int width) {
    std::vector<char> tmp(static_cast<size_t>(length) * static_cast<size_t>(width));
    for (LONGLONG ii = 0; ii < length; ii++) {
        for (int b = 0; b < width; ++b) {
            tmp[static_cast<size_t>(b * length + ii)] = heap[ii * width + b];
        }
    }
    std::memcpy(heap, tmp.data(), tmp.size());
}

// fits_int_to_longlong_inplace: widen in place, highest index first.
void int_to_longlong_inplace(int* intarray, long length) {
    LONGLONG* wide = reinterpret_cast<LONGLONG*>(intarray);
    std::vector<LONGLONG> tmp(static_cast<size_t>(length));
    for (long ii = 0; ii < length; ii++) tmp[static_cast<size_t>(ii)] = intarray[ii];
    std::memcpy(wide, tmp.data(), static_cast<size_t>(length) * sizeof(LONGLONG));
}

// fits_calc_tile_rows.
void calc_tile_rows(const long* tlpixel, const long* tfpixel, int ndim, long* trowsize,
                    long* ntrows) {
    *trowsize = 0;
    *ntrows = 1;
    for (int ii = 0; ii < ndim; ++ii) {
        const long np = tlpixel[ii] - tfpixel[ii] + 1;
        if (np > 1) {
            if (!(*trowsize))
                *trowsize = np;
            else
                *ntrows *= np;
        }
    }
    if (!(*trowsize)) *trowsize = 1;
}

void encode_tile(fitsfile* outfptr, long row, int datatype, void* tiledata, long tilelen,
                 long tilenx, long tileny, int nullcheck, void* nullflagval, EncodedTile* out) {
    int* status = &out->status;
    FITSfile* F = outfptr->Fptr;
    if (F->quantize_level == kNoQuantize && F->compress_type != GZIP_1 &&
        F->compress_type != GZIP_2) {
        switch (datatype) {
            case TFLOAT:
            case TDOUBLE:
            case TCOMPLEX:
            case TDBLCOMPLEX:
                ffpmsg("Lossless compression of floating point images must use GZIP (imcomp_compress_tile)");
                *status = DATA_COMPRESSION_ERR;
                return;
            default:
                break;
        }
    }

    int* idata = static_cast<int*>(tiledata);
    const int zbitpix = F->zbitpix;
    const int cn_zblank = F->cn_zblank;
    const int nullval = F->zblank;
    if (zbitpix > 0 && cn_zblank != -1) nullcheck = 0;
    const double scale = F->cn_bscale;
    const double zero = F->cn_bzero;
    const double actual_bzero = F->cn_actual_bzero;
    int intlength = 0;
    int flag = 1;
    double bscale[1] = {1.};
    double bzero[1] = {0.};

    switch (datatype) {
        case TSHORT:
            imcomp_convert_tile_tshort(outfptr, tiledata, tilelen, nullcheck, nullflagval, nullval,
                                       zbitpix, scale, zero, actual_bzero, &intlength, status);
            break;
        case TUSHORT:
            imcomp_convert_tile_tushort(outfptr, tiledata, tilelen, nullcheck, nullflagval, nullval,
                                        zbitpix, scale, zero, &intlength, status);
            break;
        case TBYTE:
            imcomp_convert_tile_tbyte(outfptr, tiledata, tilelen, nullcheck, nullflagval, nullval,
                                      zbitpix, scale, zero, &intlength, status);
            break;
        case TSBYTE:
            imcomp_convert_tile_tsbyte(outfptr, tiledata, tilelen, nullcheck, nullflagval, nullval,
                                       zbitpix, scale, zero, &intlength, status);
            break;
        case TINT:
            imcomp_convert_tile_tint(outfptr, tiledata, tilelen, nullcheck, nullflagval, nullval,
                                     zbitpix, scale, zero, &intlength, status);
            break;
        case TUINT:
            imcomp_convert_tile_tuint(outfptr, tiledata, tilelen, nullcheck, nullflagval, nullval,
                                      zbitpix, scale, zero, &intlength, status);
            break;
        case TFLOAT:
            imcomp_convert_tile_tfloat(outfptr, row, tiledata, tilelen, tilenx, tileny, nullcheck,
                                       nullflagval, nullval, zbitpix, scale, zero, &intlength,
                                       &flag, bscale, bzero, status);
            break;
        case TDOUBLE:
            imcomp_convert_tile_tdouble(outfptr, row, tiledata, tilelen, tilenx, tileny, nullcheck,
                                        nullflagval, nullval, zbitpix, scale, zero, &intlength,
                                        &flag, bscale, bzero, status);
            break;
        default:
            ffpmsg("unsupported image datatype (imcomp_compress_tile)");
            *status = BAD_DATATYPE;
            return;
    }
    if (*status > 0) return;

    const bool swapped = host_is_byteswapped();
    unsigned char* cbuf = nullptr;
    size_t clen = 0;
    if (flag) {
        clen = static_cast<size_t>(F->maxelem);
        cbuf = static_cast<unsigned char*>(calloc(clen, sizeof(unsigned char)));
        if (cbuf == nullptr) {
            ffpmsg("Memory allocation failure. (imcomp_compress_tile)");
            *status = MEMORY_ALLOCATION;
            return;
        }
        long nelem = 0;
        if (F->compress_type == RICE_1) {
            if (intlength == 2) {
                nelem = fits_rcomp_short(reinterpret_cast<short*>(idata), static_cast<int>(tilelen),
                                         cbuf, static_cast<int>(clen), F->rice_blocksize);
            } else if (intlength == 1) {
                nelem = fits_rcomp_byte(reinterpret_cast<signed char*>(idata),
                                        static_cast<int>(tilelen), cbuf, static_cast<int>(clen),
                                        F->rice_blocksize);
            } else {
                nelem = fits_rcomp(idata, static_cast<int>(tilelen), cbuf, static_cast<int>(clen),
                                   F->rice_blocksize);
            }
            if (nelem < 0) {
                free(cbuf);
                ffpmsg("error Rice compressing image tile (imcomp_compress_tile)");
                *status = DATA_COMPRESSION_ERR;
                return;
            }
        } else if (F->compress_type == PLIO_1) {
            for (long ii = 0; ii < tilelen; ii++) {
                if (idata[ii] < 0 || idata[ii] > 16777215) {
                    free(cbuf);
                    ffpmsg("data out of range for PLIO compression (0 - 2**24)");
                    *status = DATA_COMPRESSION_ERR;
                    return;
                }
            }
            nelem = pl_p2li(idata, 1, reinterpret_cast<short*>(cbuf), static_cast<int>(tilelen));
            if (nelem < 0) {
                free(cbuf);
                ffpmsg("error PLIO compressing image tile (imcomp_compress_tile)");
                *status = DATA_COMPRESSION_ERR;
                return;
            }
            out->shorts = true;
        } else if (F->compress_type == GZIP_1 || F->compress_type == GZIP_2) {
            const bool gzip2 = F->compress_type == GZIP_2;
            size_t gzip_nelem = 0;
            char* src = static_cast<char*>(tiledata);
            size_t nbytes = 0;
            if (F->quantize_level == kNoQuantize && datatype == TFLOAT) {
                if (swapped) ffswap4(static_cast<int*>(tiledata), tilelen);
                if (gzip2) shuffle_bytes(src, tilelen, 4);
                nbytes = static_cast<size_t>(tilelen) * sizeof(float);
            } else if (F->quantize_level == kNoQuantize && datatype == TDOUBLE) {
                if (swapped) ffswap8(static_cast<double*>(tiledata), tilelen);
                if (gzip2) shuffle_bytes(src, tilelen, 8);
                nbytes = static_cast<size_t>(tilelen) * sizeof(double);
            } else {
                if (swapped) {
                    if (intlength == 2)
                        ffswap2(reinterpret_cast<short*>(idata), tilelen);
                    else if (intlength == 4)
                        ffswap4(idata, tilelen);
                }
                src = reinterpret_cast<char*>(idata);
                if (intlength == 2) {
                    if (gzip2) shuffle_bytes(static_cast<char*>(tiledata), tilelen, 2);
                    nbytes = static_cast<size_t>(tilelen) * sizeof(short);
                } else if (intlength == 1) {
                    nbytes = static_cast<size_t>(tilelen) * sizeof(unsigned char);
                } else {
                    if (gzip2) shuffle_bytes(static_cast<char*>(tiledata), tilelen, 4);
                    nbytes = static_cast<size_t>(tilelen) * sizeof(int);
                }
            }
            char* cptr = reinterpret_cast<char*>(cbuf);
            compress2mem_from_mem(src, nbytes, &cptr, &clen, realloc, &gzip_nelem, status);
            cbuf = reinterpret_cast<unsigned char*>(cptr);
            nelem = static_cast<long>(gzip_nelem);
        } else if (F->compress_type == HCOMPRESS_1) {
            float hcompscale = F->hcomp_scale;
            if (hcompscale > 0.) {
                double noise2 = 0.;
                double noise3 = 0.;
                double noise5 = 0.;
                fits_img_stats_int(idata, tilenx, tileny, nullcheck, nullval, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, nullptr, &noise2, &noise3, &noise5,
                                   status);
                if (noise2 != 0. && noise2 < noise3) noise3 = noise2;
                if (noise5 != 0. && noise5 < noise3) noise3 = noise5;
                hcompscale = static_cast<float>(hcompscale * noise3);
            } else if (hcompscale < 0.) {
                hcompscale = hcompscale * -1.0F;
            }
            const int ihcompscale = static_cast<int>(hcompscale + 0.5);
            long hcomp_len = static_cast<long>(clen);
            if (zbitpix == BYTE_IMG || zbitpix == SHORT_IMG) {
                fits_hcompress(idata, static_cast<int>(tilenx), static_cast<int>(tileny),
                               ihcompscale, reinterpret_cast<char*>(cbuf), &hcomp_len, status);
            } else {
                if (*status <= 0) int_to_longlong_inplace(idata, tilelen);
                fits_hcompress64(reinterpret_cast<LONGLONG*>(idata), static_cast<int>(tilenx),
                                 static_cast<int>(tileny), ihcompscale,
                                 reinterpret_cast<char*>(cbuf), &hcomp_len, status);
            }
            nelem = hcomp_len;
        } else {
            free(cbuf);
            ffpmsg("unsupported image compression algorithm");
            *status = DATA_COMPRESSION_ERR;
            return;
        }
        out->bscale = bscale[0];
        out->bzero = bzero[0];
        out->nelem = nelem;
        out->keep(cbuf, static_cast<size_t>(std::max<long>(nelem, 0)) * (out->shorts ? 2 : 1));
        return;
    }

    // Floating-point tile that could not be quantized: lossless gzip.
    out->quantized = false;
    size_t gzip_nelem = 0;
    size_t nbytes = 0;
    if (datatype == TFLOAT) {
        clen = static_cast<size_t>(tilelen * sizeof(float) * 1.1);
        cbuf = static_cast<unsigned char*>(calloc(clen, sizeof(unsigned char)));
        if (cbuf == nullptr) {
            ffpmsg("Memory allocation error. (imcomp_compress_tile)");
            *status = MEMORY_ALLOCATION;
            return;
        }
        if (nullcheck == 1) {
            float2nan(static_cast<float*>(tiledata), tilelen, static_cast<int*>(tiledata),
                      *static_cast<float*>(nullflagval));
        }
        if (swapped) ffswap4(static_cast<int*>(tiledata), tilelen);
        nbytes = static_cast<size_t>(tilelen) * sizeof(float);
    } else {
        clen = static_cast<size_t>(tilelen * sizeof(double) * 1.1);
        cbuf = static_cast<unsigned char*>(calloc(clen, sizeof(unsigned char)));
        if (cbuf == nullptr) {
            ffpmsg("Memory allocation error. (imcomp_compress_tile)");
            *status = MEMORY_ALLOCATION;
            return;
        }
        if (nullcheck == 1) {
            double2nan(static_cast<double*>(tiledata), tilelen,
                       static_cast<LONGLONG*>(tiledata), *static_cast<double*>(nullflagval));
        }
        if (swapped) ffswap8(static_cast<double*>(tiledata), tilelen);
        nbytes = static_cast<size_t>(tilelen) * sizeof(double);
    }
    char* cptr = reinterpret_cast<char*>(cbuf);
    compress2mem_from_mem(static_cast<char*>(tiledata), nbytes, &cptr, &clen, realloc, &gzip_nelem,
                          status);
    out->nelem = static_cast<long>(gzip_nelem);
    out->keep(reinterpret_cast<unsigned char*>(cptr), gzip_nelem);
}

// The write half of imcomp_compress_tile(), on the caller's handle, in tile
// order.
void store_tile(fitsfile* fptr, long row, EncodedTile& tile, int* status) {
    if (*status > 0) return;
    if (tile.status > 0) {
        *status = tile.status;
        return;
    }
    FITSfile* F = fptr->Fptr;
    // imcomp_compress_tile drops a cached decompressed copy of this tile.
    if (F->tilerow) {
        const long tilecol = (row - 1) % (static_cast<long>((F->znaxis[0] - 1) / F->tilesize[0]) + 1);
        if (F->tilerow[tilecol] == row) {
            if (F->tiledata[tilecol]) free(F->tiledata[tilecol]);
            if (F->tilenullarray[tilecol]) free(F->tilenullarray[tilecol]);
            F->tiledata[tilecol] = nullptr;
            F->tilenullarray[tilecol] = nullptr;
            F->tilerow[tilecol] = 0;
            F->tiledatasize[tilecol] = 0;
            F->tiletype[tilecol] = 0;
            F->tileanynull[tilecol] = 0;
        }
    }
    if (tile.quantized) {
        if (tile.shorts) {
            ffpcli(fptr, F->cn_compressed, row, 1, tile.nelem,
                   reinterpret_cast<short*>(tile.data.get()), status);
        } else {
            ffpclb(fptr, F->cn_compressed, row, 1, tile.nelem, tile.data.get(), status);
        }
        if (F->cn_zscale > 0) {
            ffpcld(fptr, F->cn_zscale, row, 1, 1, &tile.bscale, status);
            ffpcld(fptr, F->cn_zzero, row, 1, 1, &tile.bzero, status);
        }
    } else {
        if (F->cn_gzip_data < 1) {
            char name[] = "GZIP_COMPRESSED_DATA";
            char qform[] = "1QB";
            char pform[] = "1PB";
            fits_insert_col(fptr, 999, name, F->request_huge_hdu != 0 ? qform : pform, status);
            if (*status <= 0) ffgcno(fptr, CASEINSEN, name, &F->cn_gzip_data, status);
        }
        ffpclb(fptr, F->cn_gzip_data, row, 1, tile.nelem, tile.data.get(), status);
        LONGLONG test_nelem = 0;
        LONGLONG test_offset = 0;
        ffgdesll(fptr, F->cn_compressed, row, &test_nelem, &test_offset, status);
        if (test_nelem) ffpclb(fptr, F->cn_compressed, row, 1, 0, nullptr, status);
    }
    tile.data.reset();
}

bool write_datatype_supported(int datatype) {
    switch (datatype) {
        case TBYTE: case TSBYTE: case TSHORT: case TUSHORT: case TINT: case TUINT:
        case TFLOAT: case TDOUBLE:
            return true;
        default:
            return false;
    }
}

bool write_codec_supported(int compress_type) {
    switch (compress_type) {
        case RICE_1: case GZIP_1: case GZIP_2: case HCOMPRESS_1: case PLIO_1:
            return true;
        default:  // NOCOMPRESS, BZIP2_1: serial CFITSIO
            return false;
    }
}

// Tile geometry of a write, in CFITSIO's row (tile) order. `first` / `last`
// are the image section the caller's array holds (1-based, inclusive): the
// whole image, or a band of whole tile rows along the slowest axis.
struct TileGrid {
    int ndim = 0;
    long naxis[kMaxCompressDim] = {1, 1, 1, 1, 1, 1};
    long tilesize[kMaxCompressDim] = {1, 1, 1, 1, 1, 1};
    long tiledim[kMaxCompressDim] = {1, 1, 1, 1, 1, 1};
    long first[kMaxCompressDim] = {1, 1, 1, 1, 1, 1};
    long last[kMaxCompressDim] = {1, 1, 1, 1, 1, 1};
    int64_t ntiles = 1;

    // 1-based row -> tile pixel bounds.
    void bounds(int64_t row, long* tfpixel, long* tlpixel) const {
        int64_t rem = row - 1;
        for (int i = 0; i < ndim; ++i) {
            const long idx = static_cast<long>(rem % tiledim[i]);
            rem /= tiledim[i];
            tfpixel[i] = idx * tilesize[i] + 1;
            tlpixel[i] = std::min<long>(tfpixel[i] + tilesize[i] - 1, naxis[i]);
        }
    }
};

// fits_write_compressed_img()'s per-tile work for one tile: zero the scratch,
// copy the tile's pixels in from the image, collapse to 2-D, encode.
void prepare_and_encode(fitsfile* encoder_view, const TileGrid& grid, int64_t row, int datatype,
                        int pixlen, char* scratch, void* array, int nullcheck, void* nullval,
                        EncodedTile* out) {
    long tfpixel[kMaxCompressDim];
    long tlpixel[kMaxCompressDim];
    long fpixel[kMaxCompressDim];
    long lpixel[kMaxCompressDim];
    grid.bounds(row, tfpixel, tlpixel);
    long thistilesize = 1;
    for (int i = 0; i < grid.ndim; ++i) {
        thistilesize *= tlpixel[i] - tfpixel[i] + 1;
        fpixel[i] = grid.first[i];
        lpixel[i] = grid.last[i];
    }
    std::memset(scratch, 0, static_cast<size_t>(pixlen) * static_cast<size_t>(thistilesize));
    imcomp_merge_overlap(scratch, pixlen, grid.ndim, tfpixel, tlpixel, nullptr,
                         static_cast<char*>(array), fpixel, lpixel, nullcheck, &out->status);
    long trowsize = 0;
    long ntrows = 0;
    calc_tile_rows(tlpixel, tfpixel, grid.ndim, &trowsize, &ntrows);
    if (out->status > 0) return;
    encode_tile(encoder_view, static_cast<long>(row), datatype, scratch, thistilesize, trowsize,
                ntrows, nullcheck, nullval, out);
}

bool try_parallel_write(fitsfile* fptr, int datatype, LONGLONG first, LONGLONG nelements,
                        void* array, void* nulval, int* status) {
#if CFITSIO_MAJOR == 4 && CFITSIO_MINOR == 7 && defined(TORCHFITS_CFITSIO_HAS_DISKFILE_FD)
    if (*status > 0 || fptr == nullptr || fptr->Fptr == nullptr || array == nullptr) return false;
    // The caller's slot: tiles are stored from pool threads, which have none.
    ProgressSlot* const slot = t_progress_slot;
    if (first < 1 || nelements < 1 || !write_datatype_supported(datatype)) return false;
    const int threads = core::available_threads();
    if (threads < 2) return false;
    if (nelements < g_min_pixels.load(std::memory_order_relaxed)) return false;
    int st = 0;
    if (!fits_is_compressed_image(fptr, &st) || st != 0) return false;
    FITSfile* F = fptr->Fptr;
    if (!write_codec_supported(F->compress_type)) return false;
    // fits_write_compressed_img() opens with this.
    if (fptr->HDUposition != F->curhdu) {
        ffmahd(fptr, fptr->HDUposition + 1, nullptr, status);
    } else if (F->datastart == kDataUndefined) {
        if (ffrdef(fptr, status) > 0) return true;
    }
    if (*status > 0) return true;

    TileGrid grid;
    grid.ndim = F->zndim;
    // fits_write_compressed_pixels() writes 1-3 D images (a whole one as a
    // single fits_write_compressed_img box); anything else stays with it.
    if (grid.ndim < 1 || grid.ndim > 3) return false;
    int64_t total = 1;
    for (int i = 0; i < grid.ndim; ++i) {
        grid.naxis[i] = F->znaxis[i];
        grid.tilesize[i] = F->tilesize[i];
        if (grid.naxis[i] <= 0 || grid.tilesize[i] <= 0) return false;
        grid.tiledim[i] = (grid.naxis[i] - 1) / grid.tilesize[i] + 1;
        grid.ntiles *= grid.tiledim[i];
        grid.first[i] = 1;
        grid.last[i] = grid.naxis[i];
        total *= grid.naxis[i];
    }
    // The whole image, or (a streamed write, torchfits.image.writer) a band
    // of whole tile rows along the slowest axis, which is one contiguous run
    // of tiles: [tile_begin, tile_end) in 0-based tile order. Nothing else
    // maps to whole tiles; CFITSIO's serial path handles it.
    const int slow = grid.ndim - 1;
    const int64_t slab = total / grid.naxis[slow];  // pixels per slowest-axis index
    const int64_t offset = first - 1;
    if (offset + nelements > total || offset % slab != 0 || nelements % slab != 0) return false;
    const long band_first = static_cast<long>(offset / slab);  // 0-based, inclusive
    const long band_end = static_cast<long>((offset + nelements) / slab);  // exclusive
    const long band_tile = grid.tilesize[slow];
    if (band_first % band_tile != 0) return false;
    if (band_end != grid.naxis[slow] && band_end % band_tile != 0) return false;
    grid.first[slow] = band_first + 1;
    grid.last[slow] = band_end;
    const int64_t tiles_per_band = grid.ntiles / grid.tiledim[slow];
    const int64_t tile_begin = static_cast<int64_t>(band_first / band_tile) * tiles_per_band;
    const int64_t tile_end =
        static_cast<int64_t>((band_end - 1) / band_tile + 1) * tiles_per_band;
    const int64_t band_tiles = tile_end - tile_begin;
    if (band_tiles < 3) return false;

    // Scratch sizing exactly as fits_write_compressed_img().
    int pixlen = 0;
    switch (datatype) {
        case TSHORT: case TUSHORT: pixlen = sizeof(short); break;
        case TINT: case TUINT: pixlen = sizeof(int); break;
        case TBYTE: case TSBYTE: pixlen = 1; break;
        case TFLOAT: pixlen = sizeof(float); break;
        case TDOUBLE: pixlen = sizeof(double); break;
        default: return false;
    }
    int buffpixsiz = pixlen;
    if (F->compress_type == HCOMPRESS_1) {
        buffpixsiz = (F->zbitpix == BYTE_IMG || F->zbitpix == SHORT_IMG) ? std::max(buffpixsiz, 4) : 8;
    } else if (F->compress_type == PLIO_1) {
        buffpixsiz = std::max(buffpixsiz, 4);
    } else if (F->zbitpix == BYTE_IMG) {
        buffpixsiz = std::max(buffpixsiz, 1);
    } else if (F->zbitpix == SHORT_IMG) {
        buffpixsiz = std::max(buffpixsiz, 2);
    } else {
        buffpixsiz = std::max(buffpixsiz, 4);
    }
    const long maxtilelen = F->maxtilelen;
    auto new_scratch = [&]() {
        return std::unique_ptr<char, FreeDeleter>(
            static_cast<char*>(calloc(static_cast<size_t>(maxtilelen), static_cast<size_t>(buffpixsiz))));
    };

    // Typed copy of the null flag, as fits_write_imgnull's per-type wrappers
    // hand fits_write_compressed_pixels() a pointer to a local.
    const int nullcheck = nulval != nullptr ? 1 : 0;
    alignas(8) unsigned char nullbuf[8] = {0};
    if (nulval != nullptr) std::memcpy(nullbuf, nulval, datatype_bytes(datatype));
    void* nullval = nullbuf;

    // tiles[i] is tile row tile_begin + i + 1.
    std::vector<EncodedTile> tiles(static_cast<size_t>(band_tiles));

    // The first tile on the live handle: tile 1 may pick the dither seed
    // (ZDITHER0) from the clock or from its own pixels, and record it in the
    // header, exactly where the serial write does. (A later band's first tile
    // only reads the settled parameters, like every other tile.)
    {
        auto scratch = new_scratch();
        if (!scratch) {
            ffpmsg("Out of memory (fits_write_compress_img)");
            *status = MEMORY_ALLOCATION;
            return true;
        }
        prepare_and_encode(fptr, grid, tile_begin + 1, datatype, pixlen, scratch.get(), array,
                           nullcheck, nullval, &tiles[0]);
        store_tile(fptr, static_cast<long>(tile_begin + 1), tiles[0], status);
        if (*status > 0) return true;
    }

    // Every later tile reads only settled compression parameters: give the
    // encoders a private copy of them, so the stores below can move the live
    // handle's state without racing a reader.
    FITSfile snapshot = *F;
    fitsfile encoder_view{fptr->HDUposition, &snapshot};

    std::mutex store_mutex;
    std::condition_variable stored_cv;
    // Index into `tiles` (row - 1) of the next tile to store; written under
    // store_mutex, read without it as a hint.
    std::atomic<int64_t> next_store{1};
    std::atomic<bool> failed{false};
    // Encoded bytes waiting to be stored, and their peak (observability).
    std::atomic<int64_t> pending{0};
    std::atomic<int64_t> pending_peak{0};
    auto drain_locked = [&]() {
        int64_t next = next_store.load(std::memory_order_relaxed);
        const int64_t first = next;
        while (next < band_tiles &&
               tiles[static_cast<size_t>(next)].ready.load(std::memory_order_acquire)) {
            pending.fetch_sub(static_cast<int64_t>(tiles[static_cast<size_t>(next)].bytes),
                              std::memory_order_relaxed);
            store_tile(fptr, static_cast<long>(tile_begin + next + 1),
                       tiles[static_cast<size_t>(next)], status);
            if (slot != nullptr) slot->done.fetch_add(1, std::memory_order_relaxed);
            if (*status > 0) failed.store(true, std::memory_order_relaxed);
            next_store.store(++next, std::memory_order_release);
        }
        if (next != first) stored_cv.notify_all();
    };
    auto drain = [&](bool wait) {
        std::unique_lock<std::mutex> lock(store_mutex, std::defer_lock);
        if (wait) {
            lock.lock();
        } else if (!lock.try_lock()) {
            return;  // another thread is storing; it will reach our tiles
        }
        drain_locked();
    };

    // Tile 0 was stored above, serially.
    if (slot != nullptr) {
        slot->planned.fetch_add(static_cast<uint64_t>(band_tiles), std::memory_order_relaxed);
        slot->done.fetch_add(1, std::memory_order_relaxed);
    }
    const int64_t remaining = band_tiles - 1;
    const int64_t target_chunks = std::min<int64_t>(remaining, static_cast<int64_t>(threads) * 16);
    const int64_t grain = (remaining + target_chunks - 1) / target_chunks;
    // Tiles are stored strictly in order, so an encoder that runs ahead
    // leaves its tiles waiting in memory. Bound how far: before encoding tile
    // i, wait (storing whatever is ready) until i is within `window` tiles of
    // the next one to store. Chunks are claimed in increasing order and run
    // to completion, so the thread owning the next tile to store is never the
    // one waiting: the wait cannot deadlock.
    const int64_t window = std::max<int64_t>(4 * grain, static_cast<int64_t>(threads) * 4);
    auto wait_for_window = [&](int64_t i) {
        if (i - next_store.load(std::memory_order_acquire) < window) return;
        std::unique_lock<std::mutex> lock(store_mutex);
        while (!failed.load(std::memory_order_relaxed)) {
            drain_locked();
            if (i - next_store.load(std::memory_order_relaxed) < window) return;
            // A tile marked ready while another thread held the lock may wait
            // for the next drain: poll instead of relying on a notify only.
            stored_cv.wait_for(lock, std::chrono::milliseconds(1));
        }
    };
    core::parallel_for(1, band_tiles, grain, [&](int64_t b, int64_t e) {
        auto scratch = new_scratch();
        for (int64_t i = b; i < e; ++i) {
            EncodedTile& tile = tiles[static_cast<size_t>(i)];
            wait_for_window(i);
            if (failed.load(std::memory_order_relaxed)) {
                tile.status = DATA_COMPRESSION_ERR;  // never stored: an earlier tile failed
            } else if (!scratch) {
                ffpmsg("Out of memory (fits_write_compress_img)");
                tile.status = MEMORY_ALLOCATION;
            } else {
                prepare_and_encode(&encoder_view, grid, tile_begin + i + 1, datatype, pixlen,
                                   scratch.get(), array, nullcheck, nullval, &tile);
                const int64_t now =
                    pending.fetch_add(static_cast<int64_t>(tile.bytes), std::memory_order_relaxed) +
                    static_cast<int64_t>(tile.bytes);
                int64_t peak = pending_peak.load(std::memory_order_relaxed);
                while (now > peak &&
                       !pending_peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
                }
            }
            tile.ready.store(true, std::memory_order_release);
            drain(false);
        }
    });
    drain(true);
    g_last_write_pending_peak.store(pending_peak.load(std::memory_order_relaxed),
                                    std::memory_order_relaxed);
    if (*status > 0) return true;

    // fits_write_compressed_img()'s epilogue: a float image written with a
    // null value gets a ZBLANK card if it has none.
    if (F->zbitpix < 0 && nullcheck != 0) {
        int tstatus = 0;
        char card[FLEN_CARD];
        ffgcrd(fptr, "ZBLANK", card, &tstatus);
        if (tstatus) {
            ffgcrd(fptr, "ZCMPTYPE", card, status);
            ffikyj(fptr, "ZBLANK", kCompressNullValue, "null value in the compressed integer array",
                   status);
            F->zblank = kCompressNullValue;
            F->cn_zblank = -1;
        }
    }
    g_parallel_writes.fetch_add(1, std::memory_order_relaxed);
    return true;
#else
    (void)fptr; (void)datatype; (void)first; (void)nelements; (void)array; (void)nulval;
    (void)status;
    return false;
#endif
}

}  // namespace

fitsfile* open_sibling_handle(fitsfile* primary) {
    // Without a recorded open version: the primary's descriptor as it is now.
    FileVersion now;
    if (primary == nullptr || !current_descriptor_version(primary, &now)) return nullptr;
    return open_sibling_handle(primary, now);
}

fitsfile* open_sibling_handle(fitsfile* primary, const FileVersion& opened) {
    if (primary == nullptr || primary->Fptr == nullptr) return nullptr;
    FITSfile* f = primary->Fptr;
    if (f->writemode != READONLY || handle_file_descriptor(primary) < 0) return nullptr;
    fitsfile* sibling = nullptr;
    int status = 0;
    fits_open_diskfile(&sibling, f->filename, READONLY, &status);
    if (status != 0 || sibling == nullptr) {
        close_quietly(sibling);
        return nullptr;
    }
    FileVersion sibling_version;
    if (!current_descriptor_version(sibling, &sibling_version) || sibling_version != opened) {
        close_quietly(sibling);
        return nullptr;
    }
    copy_hdu_offsets(primary, sibling);
    int hdunum = 0;
    fits_get_hdu_num(primary, &hdunum);
    fits_movabs_hdu(sibling, hdunum, nullptr, &status);
    if (status == 0 && f->compressimg) {
        // A caller may have overridden the image scaling on its handle (raw
        // reads set BSCALE=1, BZERO=0); decode with the same.
        FITSfile* s = sibling->Fptr;
        if (!s->compressimg) {
            status = NOT_IMAGE;
        } else if (s->cn_bscale != f->cn_bscale || s->cn_bzero != f->cn_bzero) {
            fits_set_bscale(sibling, f->cn_bscale, f->cn_bzero, &status);
        }
    }
    if (status != 0) {
        close_quietly(sibling);
        return nullptr;
    }
    return sibling;
}

int read_image_subset(fitsfile* fptr, int datatype, int naxis, long* fpixel, long* lpixel,
                      void* nulval, void* out, int* anynul, int* status,
                      const SiblingOpener& opener) {
    if (*status > 0) return *status;
    if (try_parallel_read(fptr, datatype, naxis, fpixel, lpixel, nulval, out, anynul, status,
                          opener)) {
        return *status;
    }
    long inc[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    return fits_read_subset(fptr, datatype, fpixel, lpixel, inc, nulval, out, anynul, status);
}

int read_image_pixels(fitsfile* fptr, int datatype, LONGLONG first, LONGLONG nelements,
                      void* nulval, void* out, int* anynul, int* status,
                      const SiblingOpener& opener) {
    if (*status > 0) return *status;
    // A range of whole planes along the slowest axis is a box; fits_read_img
    // decodes it as one (fits_read_compressed_pixels), so the same pixels come
    // back either way. Only 1-3 D images: fits_read_img rejects the rest.
    FITSfile* f = (fptr != nullptr) ? fptr->Fptr : nullptr;
    if (f != nullptr && f->compressimg && fptr->HDUposition == f->curhdu && f->zndim >= 1 &&
        f->zndim <= 3 && first >= 1 && nelements > 0 && core::available_threads() >= 2 &&
        nelements >= g_min_pixels.load(std::memory_order_relaxed)) {
        const int ndim = f->zndim;
        LONGLONG plane = 1;
        for (int i = 0; i < ndim - 1; ++i) plane *= f->znaxis[i];
        const LONGLONG start = first - 1;
        if (plane > 0 && start % plane == 0 && nelements % plane == 0) {
            long fpix[3];
            long lpix[3];
            for (int i = 0; i < ndim - 1; ++i) {
                fpix[i] = 1;
                lpix[i] = f->znaxis[i];
            }
            fpix[ndim - 1] = static_cast<long>(start / plane + 1);
            lpix[ndim - 1] = static_cast<long>((start + nelements) / plane);
            if (try_parallel_read(fptr, datatype, ndim, fpix, lpix, nulval, out, anynul, status,
                                  opener)) {
                return *status;
            }
        }
    }
    return fits_read_img(fptr, datatype, first, nelements, nulval, out, anynul, status);
}

namespace {

int write_pixels_serial(fitsfile* fptr, int datatype, LONGLONG first, LONGLONG nelements,
                        void* array, void* nulval, int* status) {
    if (nulval != nullptr) {
        return fits_write_imgnull(fptr, datatype, first, nelements, array, nulval, status);
    }
    return fits_write_img(fptr, datatype, first, nelements, array, status);
}

// The serial (CFITSIO) write of whole tile rows of a 1-3 D tile-compressed
// image, for a caller with a progress slot: in about 64 bands of whole tile
// rows along the slowest axis, adding each band's tiles to the slot once it is
// stored. CFITSIO stores the same tiles in the same order either way, so the
// file is byte-identical to one call. False (write in one call, unreported)
// for any other write.
bool write_serial_in_bands(fitsfile* fptr, int datatype, LONGLONG first, LONGLONG nelements,
                           void* array, void* nulval, int* status, ProgressSlot* slot) {
    if (fptr == nullptr || fptr->Fptr == nullptr || array == nullptr || first < 1 ||
        nelements < 1) {
        return false;
    }
    const size_t elem = datatype_bytes(datatype);
    int st = 0;
    if (elem == 0 || !fits_is_compressed_image(fptr, &st) || st != 0) return false;
    FITSfile* F = fptr->Fptr;
    // fits_write_compressed_img() opens with this (as try_parallel_write).
    if (fptr->HDUposition != F->curhdu) {
        ffmahd(fptr, fptr->HDUposition + 1, nullptr, status);
    } else if (F->datastart == kDataUndefined) {
        ffrdef(fptr, status);
    }
    if (*status > 0) return true;
    const int ndim = F->zndim;
    if (ndim < 1 || ndim > 3) return false;
    int64_t total = 1;
    int64_t ntiles = 1;
    long tiledim[3] = {1, 1, 1};
    for (int i = 0; i < ndim; ++i) {
        if (F->znaxis[i] <= 0 || F->tilesize[i] <= 0) return false;
        tiledim[i] = (F->znaxis[i] - 1) / F->tilesize[i] + 1;
        ntiles *= tiledim[i];
        total *= F->znaxis[i];
    }
    const int slow = ndim - 1;
    const int64_t slab = total / F->znaxis[slow];  // pixels per slowest-axis index
    const int64_t offset = first - 1;
    if (offset + nelements > total || offset % slab != 0 || nelements % slab != 0) return false;
    const int64_t row0 = offset / slab;
    const int64_t row1 = (offset + nelements) / slab;
    const int64_t tile_rows = F->tilesize[slow];
    if (row0 % tile_rows != 0 || (row1 != F->znaxis[slow] && row1 % tile_rows != 0)) {
        return false;
    }
    const int64_t tiles_per_row = ntiles / tiledim[slow];
    const int64_t write_tile_rows = (row1 - row0 + tile_rows - 1) / tile_rows;
    slot->planned.fetch_add(static_cast<uint64_t>(write_tile_rows * tiles_per_row),
                            std::memory_order_relaxed);
    const int64_t step = std::max<int64_t>(1, write_tile_rows / 64) * tile_rows;
    for (int64_t row = row0; row < row1; row += step) {
        const int64_t end = std::min(row1, row + step);
        char* band = static_cast<char*>(array) +
                     static_cast<size_t>((row - row0) * slab) * elem;
        if (write_pixels_serial(fptr, datatype, row * slab + 1, (end - row) * slab, band, nulval,
                                status) > 0) {
            return true;
        }
        const int64_t band_tile_rows = (end - row + tile_rows - 1) / tile_rows;
        slot->done.fetch_add(static_cast<uint64_t>(band_tile_rows * tiles_per_row),
                             std::memory_order_relaxed);
    }
    return true;
}

}  // namespace

int write_image_pixels(fitsfile* fptr, int datatype, LONGLONG first, LONGLONG nelements,
                       void* array, void* nulval, int* status) {
    if (*status > 0) return *status;
    if (try_parallel_write(fptr, datatype, first, nelements, array, nulval, status)) {
        return *status;
    }
    if (t_progress_slot != nullptr &&
        write_serial_in_bands(fptr, datatype, first, nelements, array, nulval, status,
                              t_progress_slot)) {
        return *status;
    }
    return write_pixels_serial(fptr, datatype, first, nelements, array, nulval, status);
}

ProgressSlot* current_progress_slot() { return t_progress_slot; }

void set_current_progress_slot(ProgressSlot* slot) { t_progress_slot = slot; }

void set_tile_parallel_min_pixels(int64_t pixels) {
    g_min_pixels.store(pixels < 1 ? 1 : pixels, std::memory_order_relaxed);
}

int64_t tile_parallel_min_pixels() { return g_min_pixels.load(std::memory_order_relaxed); }

uint64_t tile_parallel_reads() { return g_parallel_reads.load(std::memory_order_relaxed); }

uint64_t tile_parallel_writes() { return g_parallel_writes.load(std::memory_order_relaxed); }
int64_t tile_parallel_last_write_pending_peak() {
    return g_last_write_pending_peak.load(std::memory_order_relaxed);
}

bool read_scaled_image_pieces(fitsfile* fptr, int fd, LONGLONG data_offset, int bitpix,
                              int datatype, LONGLONG nelements, void* out) {
    if (fptr == nullptr || fptr->Fptr == nullptr || fd < 0 || data_offset < 0 || nelements <= 0)
        return false;
    const FITSfile* f = fptr->Fptr;
    if (f->compressimg || fptr->HDUposition != f->curhdu || f->hdutype != IMAGE_HDU ||
        f->tableptr == nullptr)
        return false;
    const bool to_float = datatype == TFLOAT && (bitpix == BYTE_IMG || bitpix == SHORT_IMG);
    const bool to_double = datatype == TDOUBLE && (bitpix == LONG_IMG || bitpix == LONGLONG_IMG);
    if (!to_float && !to_double) return false;
    const size_t in_size = static_cast<size_t>(bitpix / 8);
    const int threads = core::available_threads();
    if (static_cast<size_t>(nelements) * in_size < core::kParallelReadBytes || threads < 2)
        return false;

    // What ffgcle / ffgcld take from the HDU (the image array is its second
    // column; the first holds random-groups parameters), and when they check
    // for nulls (a NaN nulval is never 0: only a missing or impossible BLANK).
    const tcolumn* image = f->tableptr + 1;
    const double scale = image->tscale;
    const double zero = image->tzero;
    const LONGLONG tnull = image->tnull;
    // The image column starts after PCOUNT parameters (tbcol bytes), as
    // ffgcle reads it: those bytes are not pixels.
    const LONGLONG pixels_offset = data_offset + image->tbcol;
    int nullcheck = 1;
    if (tnull == 1234554321 /* NULL_UNDEFINED */) {
        nullcheck = 0;
    } else if (bitpix == SHORT_IMG && (tnull > SHRT_MAX || tnull < SHRT_MIN)) {
        nullcheck = 0;
    } else if (bitpix == BYTE_IMG && (tnull > 255 || tnull < 0)) {
        nullcheck = 0;
    }
    const float fnull = NAN;
    const double dnull = NAN;
    constexpr bool kSwap = std::endian::native == std::endian::little;

    constexpr LONGLONG kPiecePixels = 128 * 1024;  // 128-512 KiB stored
    const int64_t pieces = (nelements + kPiecePixels - 1) / kPiecePixels;
    std::atomic<bool> ok{true};
    core::parallel_for(0, pieces, (pieces + threads - 1) / threads, [&](int64_t p0, int64_t p1) {
        std::vector<unsigned char> raw(static_cast<size_t>(kPiecePixels) * in_size);
        for (int64_t p = p0; p < p1 && ok.load(std::memory_order_relaxed); ++p) {
            const LONGLONG first = p * kPiecePixels;
            const long n = static_cast<long>(std::min(kPiecePixels, nelements - first));
            unsigned char* dst = raw.data();
            size_t left = static_cast<size_t>(n) * in_size;
            off_t at = static_cast<off_t>(pixels_offset + first * static_cast<LONGLONG>(in_size));
            while (left > 0) {
                const ssize_t got = ::pread(fd, dst, left, at);
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                dst += got;
                at += got;
                left -= static_cast<size_t>(got);
            }
            int anynul = 0;
            int status = 0;
            switch (bitpix) {
                case BYTE_IMG:
                    fffi1r4(raw.data(), n, scale, zero, nullcheck, static_cast<unsigned char>(tnull),
                            fnull, nullptr, &anynul, static_cast<float*>(out) + first, &status);
                    break;
                case SHORT_IMG: {
                    auto* in = reinterpret_cast<short*>(raw.data());
                    if (kSwap) ffswap2(in, n);
                    fffi2r4(in, n, scale, zero, nullcheck, static_cast<short>(tnull), fnull, nullptr,
                            &anynul, static_cast<float*>(out) + first, &status);
                    break;
                }
                case LONG_IMG: {
                    auto* in = reinterpret_cast<int*>(raw.data());
                    if (kSwap) ffswap4(in, n);
                    fffi4r8(in, n, scale, zero, nullcheck, static_cast<int>(tnull), dnull, nullptr,
                            &anynul, static_cast<double*>(out) + first, &status);
                    break;
                }
                default: {
                    if (kSwap) ffswap8(reinterpret_cast<double*>(raw.data()), n);
                    fffi8r8(reinterpret_cast<LONGLONG*>(raw.data()), n, scale, zero, nullcheck, tnull,
                            dnull, nullptr, &anynul, static_cast<double*>(out) + first, &status);
                    break;
                }
            }
        }
    });
    return ok.load(std::memory_order_relaxed);
}

}  // namespace detail
}  // namespace torchfits
