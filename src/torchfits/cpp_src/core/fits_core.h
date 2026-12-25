#pragma once

// What _core and _C share, without libtorch: small questions to a FITS handle, what is known about files that were read
// before, and how files are opened for reading.

#include <array>
#include <atomic>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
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
// What is known about files
// ---------------------------------------------------------------------------

// One version of one file on disk. Every write, truncate, rename or link change moves ctime, so two equal versions name
// the same bytes, to the resolution of the file system's timestamps ("The places of HDUs" in fits_core.cpp).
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

// A version as Python gets it: (st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns), to compare with os.stat().
using VersionTuple = std::tuple<unsigned long long, unsigned long long, long long, long long, long long>;
inline std::optional<VersionTuple> version_tuple(const std::optional<FileVersion>& version) {
    if (!version) return std::nullopt;
    return VersionTuple(version->dev, version->ino, version->size, version->mtime_ns, version->ctime_ns);
}

// An HDU: its number, from 0, or its name.
using HduKey = std::variant<int, std::string>;

// What the header of an HDU says, as far as somebody asked.
struct HduFacts {
    std::optional<std::string> type;
    std::optional<long long> rows;
    std::optional<std::vector<std::string>> columns;
    std::optional<std::pair<int, std::vector<long>>> image;  // BITPIX, and the shape as a tensor has it
};

struct HduPlaces;

// What is known about one version of a file. It takes reading all headers up to an HDU to find that out.
struct FileFacts {
    std::optional<int> hdus_in_file;
    std::unordered_map<int, HduFacts> hdus;
    std::unordered_map<std::string, int> hdus_by_name;
    std::shared_ptr<const HduPlaces> places;
};

// The entry of a file, which all names of the file share.
struct SharedReadMeta {
    // Another number for every version of the file, and after every write of this process. Whatever is kept elsewhere
    // (images, table readers, the read plans in io.py) is kept under this number, so that nobody finds it any more
    // when the file has changed. The rest is only for who holds the lock of facts_of().
    std::atomic<uint64_t> generation;
    std::optional<FileVersion> version;
    FileFacts facts;
    // The file to look at. Empty for a URL, whose entry nobody else gets.
    std::string file;
    int64_t looked_ns = 0;
    std::list<std::string>::iterator place;
};

// The entry of the file that a name opens. It describes the file as it was at most
// TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS ago.
TORCHFITS_CORE_API std::shared_ptr<SharedReadMeta> get_shared_meta_for_path(const std::string& path);

// The facts of an entry, for one thread at a time: use them at once, and call nothing meanwhile that takes long.
struct LockedFacts {
    std::unique_lock<std::mutex> lock;
    std::shared_ptr<SharedReadMeta> entry;

    explicit operator bool() const { return entry != nullptr; }
    FileFacts* operator->() const { return &entry->facts; }
    FileFacts& operator*() const { return entry->facts; }
};
TORCHFITS_CORE_API LockedFacts facts_of(const std::shared_ptr<SharedReadMeta>& meta);
// The facts about one version, to use and to add to what somebody read from it. None when the file has another version
// by now: a handle can outlive the file that it opened, and a file can be replaced while somebody reads it.
TORCHFITS_CORE_API LockedFacts facts_of(const std::shared_ptr<SharedReadMeta>& meta, const FileVersion& version);
// The generation of that version, or 0.
TORCHFITS_CORE_API uint64_t generation_of(const std::shared_ptr<SharedReadMeta>& meta, const FileVersion& version);
// Where the header of an HDU (from 0) starts in that version, or -1 if nobody has been there.
TORCHFITS_CORE_API int64_t known_hdu_start(const std::shared_ptr<SharedReadMeta>& meta, int hdu,
                                           const FileVersion& version);
// The number of the first HDU with a name (EXTNAME or HDUNAME) in that version, if somebody has looked for it.
TORCHFITS_CORE_API std::optional<int> known_hdu(const std::shared_ptr<SharedReadMeta>& meta, const std::string& name,
                                                const FileVersion& version);
// The same in the file of a handle, which started at the HDU `first` (from 1), and may be at another one afterwards.
// Throws if there is none. `meta` and `version` describe the file, as far as something does.
TORCHFITS_CORE_API int find_hdu(fitsfile* fptr, int first, const std::string& name,
                                const std::shared_ptr<SharedReadMeta>& meta, const std::optional<FileVersion>& version);

// Whether a version that a file had at `wall_ns` (CLOCK_REALTIME) will never name other bytes: it was not young any
// more, and the clock and the file system can be trusted. `path` names the file.
TORCHFITS_CORE_API bool is_settled(const FileVersion& version, int64_t wall_ns, const std::string& path);
// CLOCK_REALTIME now, or false once the clock was seen to go backwards.
TORCHFITS_CORE_API bool trusted_wall_clock_now(int64_t* now_ns);

// Forget what is known about a file, before and after a write to it, under all its names. And about every file.
TORCHFITS_CORE_API void invalidate_shared_meta_for_path(const std::string& path);
TORCHFITS_CORE_API void clear_shared_meta_cache();
TORCHFITS_CORE_API size_t shared_meta_entry_count();

// ---------------------------------------------------------------------------
// Files that are open for reading
// ---------------------------------------------------------------------------

// A handle of its own on a file, which closes when the last one who has it lets go. Throws std::runtime_error.
TORCHFITS_CORE_API std::shared_ptr<fitsfile> open_for_reading(const std::string& path);
// "Could not open FITS file: <path> (<reason>)". Call it before closing the handle that could not open the file.
TORCHFITS_CORE_API std::string open_failure_message(const std::string& path, int status);
TORCHFITS_CORE_API int open_readonly_fd(const std::string& filename);
// The version of the file that a handle reads. If its bytes are only in memory, like those of a packed file, then that
// of the file that `path` names. Nothing for a URL.
TORCHFITS_CORE_API std::optional<FileVersion> version_of(fitsfile* fptr, const std::string& path);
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
