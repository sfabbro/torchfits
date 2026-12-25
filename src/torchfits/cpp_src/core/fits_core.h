#pragma once

// Torch-free half of the FITS read stack.
//
// Everything declared here used to live inline in ``fits_detail.h``, which the
// torch-linked extension pulled in for ATen and nanobind. None of it needs
// either: it is CFITSIO calls, FITS text handling, and the shared per-path
// metadata cache. Moving it into libtorchfits_core lets the metadata entry
// points run from a library that never loads libtorch, and gives _C and _core
// one implementation instead of two that can drift.
//
// The namespace is unchanged (``torchfits::detail``) so every existing call
// site keeps compiling against this header.

#include <array>
#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <sys/stat.h>
#include <sys/types.h>

#include <fitsio.h>

#include "core/core_export.h"

namespace torchfits {
namespace detail {

// The core library's own build identity, read from the loaded shared object
// rather than from the module that was compiled alongside it. A stale
// libtorchfits_core sitting next to a fresh _core.so / _C.so passes every
// compile-time check and only fails when a struct layout disagrees; this is
// the value the process actually got.
TORCHFITS_CORE_API const char* core_library_build_id();

// ---------------------------------------------------------------------------
// Header shape helpers
// ---------------------------------------------------------------------------
TORCHFITS_CORE_API bool is_unsigned_short_offset(double offset);
TORCHFITS_CORE_API bool is_unsigned_long_offset(double offset);
TORCHFITS_CORE_API void validate_image_naxis(int naxis);

// Reject GROUPS=T and read BITPIX/NAXIS/NAXISn in one pass.
TORCHFITS_CORE_API void read_image_params_9d(
    fitsfile* fptr,
    int* bitpix,
    int* naxis,
    std::array<LONGLONG, 9>& naxes,
    int* status
);

// ---------------------------------------------------------------------------
// BSCALE/BZERO detection
// ---------------------------------------------------------------------------
struct ScaleDetectionResult {
    bool scaled = false;
    bool trusted = true;
    double bscale = 1.0;
    double bzero = 0.0;
    // The header has a BLANK card that holds an integer (a plain image's
    // last one): stored codes equal to it are undefined. Without one, an
    // integer image read as float passes no null value, so a card CFITSIO
    // reads as 0 (BLANK with no value) marks no pixel either.
    bool blank = false;
};

TORCHFITS_CORE_API ScaleDetectionResult detect_scale_info_fast(fitsfile* fptr, int bitpix);

// ---------------------------------------------------------------------------
// Shared read metadata cache
// ---------------------------------------------------------------------------
struct HduOffsetTable;

// One version of one on-disk file: (st_dev, st_ino, size, mtime, ctime). Every
// write, truncate, rename or link change moves ctime, so two equal versions
// name the same bytes, to the resolution of the filesystem's timestamps (see
// "Learned HDU offsets" in fits_core.cpp).
struct FileVersion {
    dev_t dev = 0;
    ino_t ino = 0;
    off_t size = 0;
    int64_t mtime_ns = 0;
    int64_t ctime_ns = 0;

    bool operator==(const FileVersion& o) const {
        return dev == o.dev && ino == o.ino && size == o.size && mtime_ns == o.mtime_ns &&
               ctime_ns == o.ctime_ns;
    }
    bool operator!=(const FileVersion& o) const { return !(*this == o); }
};

TORCHFITS_CORE_API FileVersion file_version_of(const struct stat& st);

struct TORCHFITS_CORE_API SharedReadMeta {
    // Rotated whenever out-of-band file changes are detected, so caches keyed
    // by uid (the images that stay open, in image.h) cannot serve entries from
    // a previous file generation. Atomic because readers sample it without
    // holding meta->mutex.
    std::atomic<uint64_t> uid{0};
    std::unordered_map<int, std::tuple<int, int, std::array<LONGLONG, 9>>> image_info_cache;
    std::unordered_map<std::string, int> hdu_name_cache;
    // Structural table metadata, keyed by HDU. These exist so the "skinny"
    // probes (read_nrows / read_colnames / read_hdu_type / read_num_hdus) can
    // answer without re-opening the file: finding a table HDU means scanning
    // the headers that precede it, so the cost grows with header size while the
    // Python-side result stays O(1). Cleared with the other caches below.
    std::unordered_map<int, long long> nrows_cache;
    std::unordered_map<int, std::vector<std::string>> colnames_cache;
    std::unordered_map<int, std::string> hdu_type_cache;
    int num_hdus = -1;
    // CFITSIO header start offsets a closed read-only handle learned, tagged
    // with the exact file version they were read from (HduOffsetTable, see
    // fits_core.cpp). A fresh handle on that same version reaches HDU n with
    // one seek instead of re-reading the n-1 headers before it, which made
    // every path-level read of HDU n O(n) and a loop over a many-HDU file
    // O(n^2). Immutable once published.
    std::shared_ptr<const HduOffsetTable> hdu_offsets;
    // The file version every cache above describes. Set by the validation
    // stat and by sync_meta_to_version(); any change clears the caches and
    // rotates uid. A reader that opened a handle may use (or publish) a cache
    // entry only while its descriptor's version equals this one under the
    // same uid -- the validation window alone is not enough, because the
    // handle may have opened a file the window has not noticed yet.
    bool has_stat = false;
    FileVersion version;
    // What `version` stats: the canonical base file of the registry key
    // (empty for an unregistered URL entry).
    std::string stat_base;
    int64_t last_stat_check_ns = 0;
    std::shared_mutex mutex;
    // Position in the bounded registry's recency list; guarded by
    // g_shared_meta_mutex and meaningful only while the entry is registered.
    std::list<std::string>::iterator lru_pos;
};

extern TORCHFITS_CORE_API std::mutex g_shared_meta_mutex;
extern TORCHFITS_CORE_API std::unordered_map<std::string, std::shared_ptr<SharedReadMeta>> g_shared_meta;
extern TORCHFITS_CORE_API std::atomic<uint64_t> g_shared_meta_uid;

extern TORCHFITS_CORE_API const int64_t kSharedMetaValidateIntervalNs;

TORCHFITS_CORE_API std::shared_ptr<SharedReadMeta> get_shared_meta_for_path(const std::string& filename);
TORCHFITS_CORE_API int open_readonly_fd(const std::string& filename);
// Prefer fits_open_diskfile for plain local paths (skips CFITSIO extended-syntax parse).
TORCHFITS_CORE_API int open_fits_readonly(fitsfile** fptr, const std::string& path);

// Publish the HDU offsets a read-only handle opened by open_fits_readonly()
// has learned, so the next open of the *same file version* can skip the header
// walk. Call it just before closing the handle (it also drops the handle's
// open-time record). It publishes nothing unless the path still names the
// version the handle opened, unchanged since before the open; it is a no-op
// for handles that saw fewer than three HDUs, URLs and extended-syntax names.
TORCHFITS_CORE_API void remember_hdu_offsets(fitsfile* fptr, const std::string& path) noexcept;
// "Could not open FITS file: <path> (<CFITSIO error stack>)". Drains CFITSIO's
// error-message stack so the cause (404, no libcurl, bad URL, ...) reaches the
// caller instead of being discarded; call it before closing a failed handle.
TORCHFITS_CORE_API std::string open_failure_message(const std::string& path, int status);
// The version of the file an open handle reads: fstat() of its descriptor
// with the vendored CFITSIO (exact), else a stat() of the file `path` names
// (an environment CFITSIO, or a handle with no descriptor such as an
// in-memory .gz). False when neither is a regular file.
TORCHFITS_CORE_API bool handle_file_version(fitsfile* fptr, const std::string& path,
                                            FileVersion* out);
// True when the handle reads a plain local file through CFITSIO's file://
// driver, so its data offsets are byte offsets into the file on disk. A
// gzip-compressed file is decompressed into memory (compress:// driver): its
// offsets are into the decompressed stream, and the bytes on disk at those
// offsets are gzip data. Raw pread/mmap must not read such a handle's file.
TORCHFITS_CORE_API bool handle_reads_disk_file(fitsfile* fptr);

// Make `meta` describe `opened`, the version a just-opened handle reads. True,
// with the generation (uid) under which meta's caches describe that version
// in *uid, when it already does or when the path still names that version
// (the caches are then cleared and the uid rotated, as a validation would).
// False when the handle read some other version (a racing replace): it must
// then neither use nor publish meta's caches.
TORCHFITS_CORE_API bool sync_meta_to_version(const std::shared_ptr<SharedReadMeta>& meta,
                                             const FileVersion& opened, uint64_t* uid);
// Where the header of an HDU (from 0) starts, if a handle on this version of the
// file has published it (remember_hdu_offsets), or -1.
TORCHFITS_CORE_API int64_t known_hdu_start(const std::shared_ptr<SharedReadMeta>& meta, int hdu,
                                           const FileVersion& version);
// Whether a version that a file had at `wall_ns` (CLOCK_REALTIME) will never
// name other bytes: it was not young any more, and the clock and the file
// system can be trusted ("Learned HDU offsets" in fits_core.cpp).
// `path` names the file.
TORCHFITS_CORE_API bool is_settled(const FileVersion& version, int64_t wall_ns, const std::string& path);
// CLOCK_REALTIME now, or false once the clock was seen to go backwards.
TORCHFITS_CORE_API bool trusted_wall_clock_now(int64_t* now_ns);
TORCHFITS_CORE_API void invalidate_shared_meta_for_path(const std::string& filename);
TORCHFITS_CORE_API void clear_shared_meta_cache();
// realpath() of `path` when it names an existing local file, remembered for the
// shared-metadata validation window (and forgotten on any invalidation). False
// when the name does not resolve; `out` is then untouched.
TORCHFITS_CORE_API bool resolve_existing_local_path(const std::string& path, std::string* out);

// ---------------------------------------------------------------------------
// FITS text handling
// ---------------------------------------------------------------------------
// Lenient: drops bytes outside printable ASCII so sloppy files stay readable.
TORCHFITS_CORE_API std::string sanitize_fits_string(const std::string& input);
// Replace each byte that cannot appear in UTF-8 (>= 0x80) with a space, keeping
// the text's length. nanobind converts a std::string to Python `str` by UTF-8
// decoding, so one stray high-bit byte in a header made read_header_string()
// raise; the caller then quietly fell back to the raw string dict, where every
// value loses its type (17 -> '17'). Removing the byte instead would shorten
// its 80-column card and shift every card after it.
TORCHFITS_CORE_API std::string blank_non_ascii_bytes(const std::string& input);

}  // namespace detail
}  // namespace torchfits
