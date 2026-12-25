#include "core/fits_core.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <climits>
#include <fcntl.h>
#include <list>
#include <map>
#include <pthread.h>
#include <stdexcept>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <sys/mount.h>
#include <sys/param.h>
#else
#include <sys/vfs.h>
#endif
#include <unistd.h>

#include "core/image.h"
#include "core/parallel.h"
#include "internal_utils.h"
#include "security.h"

namespace torchfits {
namespace detail {

#ifndef TORCHFITS_CORE_BUILD_ID
#define TORCHFITS_CORE_BUILD_ID "unknown"
#endif

const char* core_library_build_id() {
    return TORCHFITS_CORE_BUILD_ID;
}

// FITS stores BZERO/TZERO as ASCII decimals; writers may serialize the
// canonical unsigned offsets with rounding error (e.g. 32767.99999 after a
// float32 round-trip). Match them within the same tight tolerance the table
// reader uses, so image and table paths agree on the unsigned conventions.
bool is_unsigned_short_offset(double offset) {
    return std::abs(offset - 32768.0) < 1e-5;
}
bool is_unsigned_long_offset(double offset) {
    return std::abs(offset - 2147483648.0) < 1e-5;
}

void validate_image_naxis(int naxis) {
    if (naxis < 0 || naxis > 9) {
        throw std::runtime_error(
            "torchfits supports FITS images with at most 9 axes; got NAXIS=" +
            std::to_string(naxis));
    }
}

void read_image_params_9d(
    fitsfile* fptr,
    int* bitpix,
    int* naxis,
    std::array<LONGLONG, 9>& naxes,
    int* status
) {
    // Random Groups data (GROUPS=T with PCOUNT/GCOUNT) is not an image:
    // decoding it as one would silently return wrong-shaped values. The
    // image paths fail loudly; torchfits.read() routes the HDU (typed
    // RANDOM_GROUPS by hdu_type_name) to the Python groups reader. Compressed-image HDUs are
    // unaffected — cfitsio virtualizes them as plain images and they never
    // carry a GROUPS keyword.
    {
        int groups_status = 0;
        int groups_val = 0;
        fits_read_key(fptr, TLOGICAL, "GROUPS", &groups_val, nullptr, &groups_status);
        if (groups_status == 0 && groups_val != 0) {
            throw std::runtime_error(
                "Random Groups FITS images (GROUPS=T) are not a single image: "
                "read them with torchfits.read(path, hdu=0), which returns "
                "torchfits.hdu.RandomGroups");
        }
    }
    int declared_naxis = 0;
    fits_read_key(fptr, TINT, "NAXIS", &declared_naxis, nullptr, status);
    if (*status != 0) return;
    validate_image_naxis(declared_naxis);
    fits_get_img_paramll(fptr, 9, bitpix, naxis, naxes.data(), status);
}

namespace {

// CFITSIO's tnull for an image without a usable BLANK (fitsio2.h).
constexpr LONGLONG kNullUndefined = 1234554321;

// True when the last `name` card of the current HDU's header has a value:
// text after "= " that is not blank. Scans from the end, so it stops at the
// card ffgphd kept.
bool last_card_has_value(fitsfile* fptr, const char* name) {
    int status = 0, nkeys = 0, more = 0;
    if (fits_get_hdrspace(fptr, &nkeys, &more, &status) != 0) return false;
    const size_t len = std::strlen(name);
    char card[FLEN_CARD];
    for (int i = nkeys; i >= 1; --i) {
        status = 0;
        if (fits_read_record(fptr, i, card, &status) != 0) return false;
        if (std::strncmp(card, name, len) != 0) continue;
        bool same = true;
        for (size_t k = len; k < 8 && card[k] != '\0'; ++k) same = same && card[k] == ' ';
        if (!same) continue;
        char value[FLEN_VALUE] = {0};
        char comment[FLEN_COMMENT] = {0};
        fits_parse_value(card, value, comment, &status);
        return status == 0 && value[0] != '\0';
    }
    return false;
}

}  // namespace

ScaleDetectionResult detect_scale_info_fast(fitsfile* fptr, int bitpix) {
    ScaleDetectionResult out;
    if (!fptr || bitpix == FLOAT_IMG || bitpix == DOUBLE_IMG) return out;

    // Report the scale CFITSIO reads the pixels with, not the cards read
    // again: it parsed BSCALE and BZERO when it opened the HDU (ffgphd), as
    // bare numbers, so a card that is no number (BSCALE = F, '2.0') counts
    // as 1 or 0 while the other card still applies, and an empty BSCALE is
    // 0. fits_read_key and fits_get_img_equivtype read F as 0 and '2.0' as
    // 2 instead. A tile-compressed image keeps its own pair, which CFITSIO
    // did read with fits_read_key. fits_get_hduaddrll makes Fptr describe
    // this handle's HDU.
    int pos_status = 0;
    LONGLONG headstart = 0, datastart = 0, dataend = 0;
    fits_get_hduaddrll(fptr, &headstart, &datastart, &dataend, &pos_status);
    const FITSfile* f = fptr->Fptr;

    // BLANK means undefined pixels. Identity BSCALE/BZERO is otherwise the
    // unscaled-int16 fast path, which cannot hold NaN — promote to scaled
    // float so nulval=NaN applies (quantize + integer images with BLANK).
    // Only an integer BLANK is a code: BLANK = T, 3.0 or '3' marks no pixel.
    // A plain image is nulled by its last BLANK card: ffgphd keeps the last
    // one it reads as the image column's tnull (astropy reads that card
    // too), where fits_read_keyword finds the first. It reads a card with
    // no value as 0, which marks no pixel here: an image read then passes
    // no null value (ScaleDetectionResult::blank). A tile-compressed image
    // is nulled by the first card (imcomp reads ZBLANK, else BLANK, with
    // fits_read_key).
    bool has_blank = false;
    if (pos_status == 0 && !f->compressimg && f->hdutype == IMAGE_HDU &&
        f->tableptr != nullptr) {
        const LONGLONG tnull = f->tableptr[1].tnull;
        has_blank = tnull != kNullUndefined &&
                    (tnull != 0 || last_card_has_value(fptr, "BLANK"));
    } else {
        int blank_status = 0;
        char blank_text[FLEN_VALUE] = {0};
        char blank_type = 0;
        fits_read_keyword(fptr, "BLANK", blank_text, nullptr, &blank_status);
        if (blank_status == 0) fits_get_keytype(blank_text, &blank_type, &blank_status);
        has_blank = (blank_status == 0 && blank_type == 'I');
    }
    out.blank = has_blank;
    if (pos_status == 0 && f->compressimg) {
        out.bscale = f->cn_bscale;
        out.bzero = f->cn_bzero;
    } else if (pos_status == 0 && f->tableptr != nullptr) {
        out.bscale = f->tableptr[1].tscale;
        out.bzero = f->tableptr[1].tzero;
    }
    out.scaled = has_blank || out.bscale != 1.0 || out.bzero != 0.0;
    // Untrusted: a card CFITSIO could not read as a number, so the pixels
    // are read with that card's default. Only a parse can push an error
    // message; the marks keep it off CFITSIO's stack.
    const auto unreadable = [fptr, f](const char* name) {
        int key_status = 0;
        double number = 0.0;
        if (f->compressimg) {
            fits_write_errmark();
            fits_read_key(fptr, TDOUBLE, name, &number, nullptr, &key_status);
            fits_clear_errmark();
        } else {
            char text[FLEN_VALUE] = {0};
            if (fits_read_keyword(fptr, name, text, nullptr, &key_status) == 0) {
                fits_write_errmark();
                ffc2dd(text, &number, &key_status);
                fits_clear_errmark();
            }
        }
        return key_status != 0 && key_status != KEY_NO_EXIST;
    };
    if (pos_status == 0 && ((out.bscale == 1.0 && unreadable("BSCALE")) ||
                            (out.bzero == 0.0 && unreadable("BZERO")))) {
        out.trusted = false;
    }
    return out;
}

// ---------------------------------------------------------------------------
// What is known about files
// ---------------------------------------------------------------------------

const int64_t kSharedMetaValidateIntervalNs =
    internal::env_nonnegative_int("TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS", 1000) * 1000000LL;

namespace {

// More files than this are forgotten again, the ones that were not used for longest first. A process may read any
// number of them.
constexpr size_t kMostFiles = 4096;
constexpr size_t kMostNames = 4096;

// The file that a name stood for.
struct ResolvedName {
    std::string file;
    bool exists = false;
    int64_t looked_ns = 0;
};

// The mutex guards everything in here, and in the entries. All of it stays until the process has ended, because other
// threads may run until then.
struct Registry {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<SharedReadMeta>> files;
    std::list<std::string> order;  // the file that was used last comes last
    std::unordered_map<std::string, ResolvedName> names;
    std::map<dev_t, bool> devices;  // whether is_settled() trusts their times
    uint64_t changes = 0;           // how often somebody said that a file changes
    std::atomic<uint64_t> last_generation{0};
};
Registry& g_registry = *new Registry;

// A child process has only the thread that forked. What any other thread had locked would stay locked in it for ever, so
// the thread that forks takes the locks first. forget_images() needs both of them, in this order.
[[maybe_unused]] const int g_forks = pthread_atfork(
    [] {
        g_registry.mutex.lock();
        lock_images();
    },
    [] {
        unlock_images();
        g_registry.mutex.unlock();
    },
    [] {
        unlock_images_in_child();
        g_registry.mutex.unlock();
    });

// realpath() of a name that exists. That asks for every directory in the name, but on Linux the kernel has resolved
// the name when it opens it. What is unusual (no /proc, a deleted or very long path) is left to realpath().
bool canonical_path(const std::string& path, std::string* out) {
#if defined(__linux__) && defined(O_PATH)
    const int fd = ::open(path.c_str(), O_PATH | O_CLOEXEC);
    if (fd >= 0) {
        char link[48];
        std::snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
        char buf[PATH_MAX];
        const ssize_t n = ::readlink(link, buf, sizeof(buf));
        ::close(fd);
        static constexpr char kDeleted[] = " (deleted)";
        constexpr size_t kDeletedLen = sizeof(kDeleted) - 1;
        if (n > 0 && static_cast<size_t>(n) < sizeof(buf) && buf[0] == '/' &&
            !(static_cast<size_t>(n) >= kDeletedLen &&
              std::memcmp(buf + n - kDeletedLen, kDeleted, kDeletedLen) == 0)) {
            out->assign(buf, static_cast<size_t>(n));
            return true;
        }
    } else if (errno == ENOENT || errno == ENOTDIR) {
        return false;  // realpath() would fail the same way
    }
#endif
    char buf[PATH_MAX];
    if (::realpath(path.c_str(), buf) == nullptr) return false;
    out->assign(buf);
    return true;
}

// One spelling for each file, because a writer may use another one than the readers: './x.fits', 'x.fits', the absolute
// path and a symlink name one file. Of a name that does not exist (yet), it is the directory that is resolved.
std::string resolve_local_path(const std::string& path) {
    std::string resolved;
    if (canonical_path(path, &resolved)) return resolved;
    const size_t slash = path.find_last_of('/');
    const std::string leaf = slash == std::string::npos ? path : path.substr(slash + 1);
    if (leaf.empty() || leaf == "." || leaf == "..") return path;
    const std::string dir = slash == std::string::npos
        ? std::string(".")
        : (slash == 0 ? std::string("/") : path.substr(0, slash));
    std::string out;
    if (!canonical_path(dir, &out)) return path;
    if (out.empty() || out.back() != '/') out.push_back('/');
    return out + leaf;
}

std::string absolute_spelling(const std::string& path) {
    if (!path.empty() && path[0] == '/') return path;
    char cwd[PATH_MAX];
    if (::getcwd(cwd, sizeof(cwd)) == nullptr) return std::string();
    std::string out(cwd);
    if (out.empty() || out.back() != '/') out.push_back('/');
    return out + path;
}

// It takes longer to resolve a name than to answer from the entry of the file. So what a name stood for is remembered,
// for as long as an entry is believed without a look at the file. A relative name is remembered with the current
// directory.
ResolvedName resolve_name(const std::string& path, int64_t now_ns) {
    const bool remembers = kSharedMetaValidateIntervalNs > 0 && !path.empty();
    const std::string absolute = remembers ? absolute_spelling(path) : std::string();
    const std::string& name = absolute.empty() ? path : absolute;
    uint64_t changes = 0;
    if (!absolute.empty()) {
        std::lock_guard<std::mutex> lock(g_registry.mutex);
        const auto known = g_registry.names.find(name);
        if (known != g_registry.names.end() && now_ns - known->second.looked_ns < kSharedMetaValidateIntervalNs) {
            return known->second;
        }
        changes = g_registry.changes;
    }
    ResolvedName resolved;
    resolved.looked_ns = now_ns;
    resolved.exists = canonical_path(name, &resolved.file);
    if (!resolved.exists) resolved.file = resolve_local_path(name);
    if (!absolute.empty()) {
        std::lock_guard<std::mutex> lock(g_registry.mutex);
        if (g_registry.changes == changes) {
            if (g_registry.names.size() >= kMostNames) g_registry.names.clear();
            g_registry.names[name] = resolved;
        }
    }
    return resolved;
}

// The file has another version, or none any more. The caller has the lock.
void renew(SharedReadMeta& entry, const std::optional<FileVersion>& version) {
    forget_images(entry.generation);
    entry.generation = ++g_registry.last_generation;
    entry.version = version;
    entry.facts = {};
}

}  // namespace

bool resolve_existing_local_path(const std::string& path, std::string* out) {
    if (path.empty()) return false;
    ResolvedName resolved = resolve_name(path, internal::monotonic_now_ns());
    if (!resolved.exists) return false;
    *out = std::move(resolved.file);
    return true;
}

std::shared_ptr<SharedReadMeta> get_shared_meta_for_path(const std::string& path) {
    // An extended name reads from the file at its beginning.
    const std::string name = cfitsio_stat_path(path);
    if (name.empty()) {
        // Nobody can see whether what a URL names has changed, so nothing about it is remembered.
        auto entry = std::make_shared<SharedReadMeta>();
        entry->generation = ++g_registry.last_generation;
        return entry;
    }
    const int64_t now_ns = internal::monotonic_now_ns();
    const std::string file = resolve_name(name, now_ns).file;
    // The HDUs of "f.fits[1]" have other numbers than those of "f.fits".
    const std::string key = file + path.substr(open_prefix_length(path) + name.size());
    std::shared_ptr<SharedReadMeta> entry;
    uint64_t generation = 0;
    {
        std::lock_guard<std::mutex> lock(g_registry.mutex);
        auto& files = g_registry.files;
        auto& order = g_registry.order;
        auto& known = files[key];
        if (known) {
            order.splice(order.end(), order, known->place);
        } else {
            known = std::make_shared<SharedReadMeta>();
            known->generation = ++g_registry.last_generation;
            known->file = file;
            known->place = order.insert(order.end(), key);
        }
        entry = known;
        while (files.size() > kMostFiles) {
            forget_images(files[order.front()]->generation);
            files.erase(order.front());
            order.pop_front();
        }
        if (entry->looked_ns != 0 && now_ns - entry->looked_ns < kSharedMetaValidateIntervalNs) return entry;
        generation = entry->generation;
    }
    // Look at the file without the lock, because a network can take long to answer.
    std::optional<FileVersion> version;
    struct stat st {};
    if (::stat(file.c_str(), &st) == 0) version = file_version_of(st);
    std::lock_guard<std::mutex> lock(g_registry.mutex);
    if (entry->generation != generation) {
        // Somebody else found another version meanwhile, and nobody knows which one is newer.
        entry->looked_ns = 0;
        return entry;
    }
    if (entry->version != version) renew(*entry, version);
    entry->looked_ns = now_ns;
    return entry;
}

LockedFacts facts_of(const std::shared_ptr<SharedReadMeta>& meta) {
    return {std::unique_lock<std::mutex>(g_registry.mutex), meta};
}

LockedFacts facts_of(const std::shared_ptr<SharedReadMeta>& meta, const FileVersion& version) {
    LockedFacts facts = facts_of(meta);
    if (meta->version == version) return facts;
    facts.lock.unlock();
    struct stat st {};
    if (meta->file.empty() || ::stat(meta->file.c_str(), &st) != 0 || file_version_of(st) != version) return {};
    facts.lock.lock();
    if (meta->version != version) {
        renew(*meta, version);
        meta->looked_ns = internal::monotonic_now_ns();
    }
    return facts;
}

uint64_t generation_of(const std::shared_ptr<SharedReadMeta>& meta, const FileVersion& version) {
    const LockedFacts facts = facts_of(meta, version);
    return facts ? meta->generation.load() : 0;
}

// Every entry that reads the file goes, those of its extended names as well. "!f.fits" is the file with that name for
// an edit, and f.fits for who creates it, so both go.
void invalidate_shared_meta_for_path(const std::string& path) {
    std::string files[2];
    for (const bool created : {false, true}) {
        const std::string name = cfitsio_stat_path(path, created);
        if (name.empty()) continue;
        const std::string spelled = absolute_spelling(name);
        files[created] = resolve_local_path(spelled.empty() ? name : spelled);
    }
    if (files[0].empty() && files[1].empty()) return;
    std::lock_guard<std::mutex> lock(g_registry.mutex);
    ++g_registry.changes;
    g_registry.names.clear();
    for (auto known = g_registry.files.begin(); known != g_registry.files.end();) {
        const SharedReadMeta& entry = *known->second;
        if (entry.file == files[0] || entry.file == files[1]) {
            forget_images(entry.generation);
            g_registry.order.erase(entry.place);
            known = g_registry.files.erase(known);
        } else {
            ++known;
        }
    }
}

void clear_shared_meta_cache() {
    std::lock_guard<std::mutex> lock(g_registry.mutex);
    ++g_registry.changes;
    g_registry.names.clear();
    g_registry.files.clear();
    g_registry.order.clear();
    forget_all_images();
}

size_t shared_meta_entry_count() {
    std::lock_guard<std::mutex> lock(g_registry.mutex);
    return g_registry.files.size();
}

// ---------------------------------------------------------------------------
// The places of HDUs
// ---------------------------------------------------------------------------
//
// The way to an HDU leads over the headers of all HDUs before it, unless the handle knows where it starts. So a handle
// leaves the places that it found with the facts about the file when it closes, and the next one takes them. Without
// that, a loop over n HDUs reads n * n headers.
//
// With a wrong place, a read silently gets another HDU. So places are only for the version of the file in which they
// were found, and a version is only believed when it is settled: all of its times were at least kSettledAfterNs old
// when the handle was opened. Every later write sets ctime to a later time, which no program can set back. A write
// right before that could have the same time as the one after it, because file systems count in ticks (2 s on FAT).
//
// The times can still be wrong, and then nothing is remembered:
//   * on file systems of FUSE (which may report mtime as ctime) and FAT (which has no ctime);
//   * once the clock of the system was seen to go back.
// What remains are file systems without ctime that nobody recognizes, a clock that went back before the process
// started, servers whose clock is late by more than that age, and a single write that takes longer than that age.
// TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES=0 switches all of this off.

namespace {

constexpr int64_t kSettledAfterNs = 3000 * 1000000LL;

const size_t kMostPlacesBytes = static_cast<size_t>(
    internal::env_nonnegative_int("TORCHFITS_HDU_OFFSET_CACHE_MAX_BYTES", 64LL << 20));
std::atomic<size_t> g_places_bytes{0};

// The clock went back when it lost more than this against one that nobody can set. To adjust it slowly (NTP) takes
// 0.5 ms from each second.
#if defined(__linux__)
constexpr clockid_t kElapsedClock = CLOCK_BOOTTIME;
#else
constexpr clockid_t kElapsedClock = CLOCK_MONOTONIC;
#endif
constexpr int64_t kWallClockStepToleranceNs = 1000000000LL;
std::atomic<int64_t> g_max_wall_offset_ns{INT64_MIN};
std::atomic<bool> g_wall_clock_stepped_back{false};

}  // namespace

bool trusted_wall_clock_now(int64_t* now_ns) {
    if (g_wall_clock_stepped_back.load(std::memory_order_relaxed)) return false;
    struct timespec real {};
    struct timespec elapsed {};
    if (clock_gettime(CLOCK_REALTIME, &real) != 0 ||
        clock_gettime(kElapsedClock, &elapsed) != 0) {
        return false;
    }
    const int64_t real_ns =
        static_cast<int64_t>(real.tv_sec) * 1000000000LL + static_cast<int64_t>(real.tv_nsec);
    const int64_t offset = real_ns - (static_cast<int64_t>(elapsed.tv_sec) * 1000000000LL +
                                      static_cast<int64_t>(elapsed.tv_nsec));
    int64_t seen = g_max_wall_offset_ns.load(std::memory_order_relaxed);
    while (offset > seen &&
           !g_max_wall_offset_ns.compare_exchange_weak(seen, offset, std::memory_order_relaxed)) {
    }
    if (seen != INT64_MIN && offset < seen - kWallClockStepToleranceNs) {
        g_wall_clock_stepped_back.store(true, std::memory_order_relaxed);
        return false;
    }
    if (now_ns != nullptr) *now_ns = real_ns;
    return true;
}

namespace {

// Look at the clock when the library loads, to notice every step after that.
[[maybe_unused]] const bool g_wall_clock_baseline = trusted_wall_clock_now(nullptr);

bool timestamps_trustworthy(const struct statfs& fs) {
#if defined(__APPLE__)
    const std::string type(fs.f_fstypename);
    return !(type == "msdos" || type == "exfat" || type.find("fuse") != std::string::npos);
#else
    const auto type = static_cast<unsigned long>(fs.f_type);
    constexpr unsigned long kFuseMagic = 0x65735546UL;
    constexpr unsigned long kMsdosMagic = 0x4d44UL;
    constexpr unsigned long kExfatMagic = 0x2011BAB0UL;
    return type != kFuseMagic && type != kMsdosMagic && type != kExfatMagic;
#endif
}

}  // namespace

bool is_settled(const FileVersion& version, int64_t wall_ns, const std::string& path) {
    if (wall_ns - version.ctime_ns < kSettledAfterNs || wall_ns - version.mtime_ns < kSettledAfterNs) return false;
    // Asked once for each device, because on CephFS the answer comes from the monitors of the cluster.
    {
        std::lock_guard<std::mutex> lock(g_registry.mutex);
        const auto known = g_registry.devices.find(version.dev);
        if (known != g_registry.devices.end()) return known->second;
    }
    struct statfs fs {};
    if (::statfs(path.c_str(), &fs) != 0) return false;
    std::lock_guard<std::mutex> lock(g_registry.mutex);
    return g_registry.devices.emplace(version.dev, timestamps_trustworthy(fs)).first->second;
}

FileVersion file_version_of(const struct stat& st) {
    FileVersion v;
    v.dev = st.st_dev;
    v.ino = st.st_ino;
    v.size = st.st_size;
    v.mtime_ns = torchfits::internal::mtime_ns_from_stat(st);
#if defined(__APPLE__)
    v.ctime_ns = static_cast<int64_t>(st.st_ctimespec.tv_sec) * 1000000000LL +
                 static_cast<int64_t>(st.st_ctimespec.tv_nsec);
#else
    v.ctime_ns = static_cast<int64_t>(st.st_ctim.tv_sec) * 1000000000LL +
                 static_cast<int64_t>(st.st_ctim.tv_nsec);
#endif
    return v;
}

// Where the HDUs of a file start, and where the next one would.
struct HduPlaces {
    const std::vector<LONGLONG> starts;

    HduPlaces(const LONGLONG* first, size_t n) : starts(first, first + n) { g_places_bytes += bytes(); }
    ~HduPlaces() { g_places_bytes -= bytes(); }
    HduPlaces(const HduPlaces&) = delete;
    HduPlaces& operator=(const HduPlaces&) = delete;
    size_t bytes() const { return starts.size() * sizeof(LONGLONG); }
};

namespace {

// Take over what is known about the version that the handle has open.
void take_places(fitsfile* fptr, const std::string& path) {
    // Without an entry there is nothing to take, and to make one would take longer than to read a header.
    const std::string file = resolve_name(path, internal::monotonic_now_ns()).file;
    std::shared_ptr<const HduPlaces> places;
    std::optional<FileVersion> version;
    {
        std::lock_guard<std::mutex> lock(g_registry.mutex);
        const auto known = g_registry.files.find(file);
        if (known == g_registry.files.end()) return;
        places = known->second->facts.places;
        version = known->second->version;
    }
    // The file may have grown between the open and this look at it.
    if (!places || version_of(fptr, path) != version || fptr->Fptr->logfilesize != version->size) return;
    int status = 0;
    fits_set_hdu_starts(fptr, places->starts.data(), static_cast<int>(places->starts.size()), &status);
}

// Leave what the handle found, if nobody has changed the file since `opened_ns`, when `changes` was as it is now.
void leave_places(fitsfile* fptr, const std::string& path, int64_t opened_ns, uint64_t changes) {
    const FITSfile* file = fptr->Fptr;
    // Every handle finds the first two.
    if (file->maxhdu < 2 || !trusted_wall_clock_now(nullptr)) return;
    const auto version = version_of(fptr, path);
    if (!version || !is_settled(*version, opened_ns, path) || file->logfilesize != version->size) return;
    const size_t n = static_cast<size_t>(file->maxhdu) + 2;
    const auto facts = facts_of(get_shared_meta_for_path(path), *version);
    if (!facts || g_registry.changes != changes || (facts->places && facts->places->starts.size() >= n)) return;
    auto places = std::make_shared<const HduPlaces>(file->headstart, n);
    if (g_places_bytes <= kMostPlacesBytes) facts->places = std::move(places);
}

int open_readonly(fitsfile** fptr, const std::string& path) {
    int status = 0;
    // Messages of earlier failures do not belong to this one.
    fits_clear_errmsg();
    check_open_name(path);
    if (!has_cfitsio_extended_filename_syntax(path)) return fits_open_diskfile(fptr, path.c_str(), READONLY, &status);
    fits_open_file(fptr, as_file_name(path).c_str(), READONLY, &status);
    if (status == NOT_IMAGE) {
        refuse_name(path, "a section selects pixels of an image, and this HDU is a table; "
                          "pass row_slice= to torchfits.table.read");
    }
    return status;
}

}  // namespace

std::shared_ptr<fitsfile> open_for_reading(const std::string& path) {
    int64_t opened_ns = 0;
    // An extended name may open something else than the file as it is on disk.
    const bool shares_places = kMostPlacesBytes != 0 && !has_cfitsio_extended_filename_syntax(path) &&
                               !has_url_scheme(path) && trusted_wall_clock_now(&opened_ns);
    uint64_t changes = 0;
    if (shares_places) {
        std::lock_guard<std::mutex> lock(g_registry.mutex);
        changes = g_registry.changes;
    }
    fitsfile* fptr = nullptr;
    const int status = open_readonly(&fptr, path);
    if (status != 0 || fptr == nullptr) {
        const std::string message = open_failure_message(path, status);
        int ignored = 0;
        if (fptr != nullptr) fits_close_file(fptr, &ignored);
        throw std::runtime_error(message);
    }
    const bool is_on_disk = fits_get_diskfile_fd(fptr) >= 0;
    std::shared_ptr<fitsfile> handle(fptr, [=](fitsfile* open) {
        try {
            if (shares_places && is_on_disk) leave_places(open, path, opened_ns, changes);
        } catch (...) {
            // The next handle finds them itself.
        }
        int ignored = 0;
        fits_close_file(open, &ignored);
    });
    if (shares_places && is_on_disk) take_places(fptr, path);
    return handle;
}

int64_t known_hdu_start(const std::shared_ptr<SharedReadMeta>& meta, int hdu, const FileVersion& version) {
    const LockedFacts facts = facts_of(meta, version);
    if (!facts || !facts->places || static_cast<size_t>(hdu) >= facts->places->starts.size()) return -1;
    return facts->places->starts[static_cast<size_t>(hdu)];
}

namespace {

// Names are the same without the blanks around them, and with small or capital letters.
std::string hdu_name_key(const std::string& name) {
    if (name.empty()) throw std::runtime_error("HDU name cannot be empty");
    const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
    const auto first = std::find_if_not(name.begin(), name.end(), is_space);
    const auto last = std::find_if_not(name.rbegin(), std::make_reverse_iterator(first), is_space).base();
    std::string key(first, last);
    for (char& c : key) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return key;
}

}  // namespace

std::optional<int> known_hdu(const std::shared_ptr<SharedReadMeta>& meta, const std::string& name,
                             const FileVersion& version) {
    const std::string key = hdu_name_key(name);
    const LockedFacts facts = facts_of(meta, version);
    if (!facts) return std::nullopt;
    const auto known = facts->hdus_by_name.find(key);
    if (known == facts->hdus_by_name.end()) return std::nullopt;
    return known->second;
}

int find_hdu(fitsfile* fptr, int first, const std::string& name, const std::shared_ptr<SharedReadMeta>& meta,
             const std::optional<FileVersion>& version) {
    const std::string key = hdu_name_key(name);
    if (meta && version) {
        if (const auto known = known_hdu(meta, name, *version)) return *known;
    }
    int status = 0;
    fits_movnam_hdu(fptr, ANY_HDU, const_cast<char*>(name.c_str()), 0, &status);
    if (status != 0) {
        char err_text[FLEN_STATUS];
        fits_get_errstatus(status, err_text);
        throw std::runtime_error("Could not resolve HDU name '" + name + "': " + std::string(err_text));
    }
    int current = 0;
    fits_get_hdu_num(fptr, &current);
    const int hdu = current - first;
    if (meta && version) {
        if (const auto facts = facts_of(meta, *version)) facts->hdus_by_name[key] = hdu;
    }
    return hdu;
}

int open_readonly_fd(const std::string& filename) { return ::open(filename.c_str(), O_RDONLY | O_CLOEXEC); }

std::optional<FileVersion> version_of(fitsfile* fptr, const std::string& path) {
    const int fd = fits_get_diskfile_fd(fptr);
    struct stat st {};
    if (fd >= 0) {
        if (::fstat(fd, &st) != 0) return std::nullopt;
    } else {
        const std::string name = cfitsio_stat_path(path);
        if (name.empty() || ::stat(name.c_str(), &st) != 0) return std::nullopt;
    }
    if (!S_ISREG(st.st_mode)) return std::nullopt;
    return file_version_of(st);
}

std::string open_failure_message(const std::string& path, int status) {
    std::string details;
    char msg[FLEN_ERRMSG];
    while (fits_read_errmsg(msg) != 0) {
        std::string line(msg);
        while (!line.empty() &&
               (line.back() == ' ' || line.back() == '\n' || line.back() == '\r')) {
            line.pop_back();
        }
        // CFITSIO truncates messages at a byte boundary (splitting UTF-8) and
        // may echo raw server bytes; keep printable ASCII so the exception
        // text always decodes.
        for (char& c : line) {
            const unsigned char u = static_cast<unsigned char>(c);
            if (u < 0x20 || u > 0x7e) {
                c = '?';
            }
        }
        if (line.empty()) {
            continue;
        }
        if (!details.empty()) {
            details += "; ";
        }
        details += line;
    }
    if (details.empty() && status != 0) {
        char text[FLEN_STATUS];
        fits_get_errstatus(status, text);
        details = text;
    }
    std::string out = "Could not open FITS file: " + path;
    if (!details.empty()) {
        out += " (" + details + ")";
    }
    return out;
}

std::string sanitize_fits_string(const std::string& input) {
    std::string output = input;
    output.erase(std::remove_if(output.begin(), output.end(), [](unsigned char c) {
        return c < 32 || c > 126;
    }), output.end());
    return output;
}

// Blank the bytes that cannot appear in UTF-8 (>= 0x80), in place. nanobind
// converts a std::string to Python `str` by UTF-8 decoding, so one stray
// high-bit byte in a header made read_header_string() raise; the caller then
// quietly fell back to the raw string dict, where every value loses its type
// (17 -> '17', T -> 'T'). Card text is written in printable ASCII, so a byte
// >= 0x80 is always corruption. Each becomes a space rather than being
// removed: the parser reads the text as 80-column cards, and deleting one
// byte slid every later card left (OBJECT = 'Jose' with an accented e
// followed by EXPTIME = 12.5 read back as a keyword XPTIME).
std::string blank_non_ascii_bytes(const std::string& input) {
    std::string output(input);
    for (char& c : output) {
        if (static_cast<unsigned char>(c) >= 0x80) c = ' ';
    }
    return output;
}

}  // namespace detail

// Declared, and documented, in fits_rw.h.
int create_fits_file(fitsfile** fptr, const std::string& path) {
    int status = 0;
    *fptr = nullptr;
    const size_t name_at = clobber_prefix_length(path);
    const bool clobber = path.find('!') < name_at;
    const std::string name = path.substr(name_at);
    if (has_url_scheme(path)) refuse_name(path, "files are created on disk, not at a URL");
    if (has_cfitsio_extended_filename_syntax(path)) {
        refuse_name(path, "a new file takes no [...] section; pass compress= to the writer for "
                          "tile compression");
    }
    if (needs_literal_disk_name(path)) {
        std::string aside;
        struct stat st {};
        if (clobber && ::lstat(name.c_str(), &st) == 0 && !S_ISDIR(st.st_mode)) {
            for (unsigned n = 0; aside.empty() && n < 100; ++n) {
                const std::string candidate =
                    name + ".clobber-" + std::to_string(::getpid()) + "-" + std::to_string(n);
                struct stat taken {};
                if (::lstat(candidate.c_str(), &taken) != 0 &&
                    ::rename(name.c_str(), candidate.c_str()) == 0) {
                    aside = candidate;
                }
            }
            if (aside.empty()) {
                ffpmsg("could not move the existing file aside (create_fits_file)");
                return FILE_NOT_CREATED;
            }
        }
        fits_create_diskfile(fptr, name.c_str(), &status);
        if (!aside.empty()) {
            if (status == 0) {
                ::unlink(aside.c_str());
            } else {
                ::rename(aside.c_str(), name.c_str());
            }
        }
    } else {
        fits_create_file(fptr, ((clobber ? "!" : "") + as_file_name(name)).c_str(), &status);
    }
    return status;
}

}  // namespace torchfits
