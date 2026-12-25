#include <string>
#include <algorithm>
#include <cctype>
#include <vector>
#include <thread>
#include <array>
#include <cmath>
#include <chrono>
#include <memory>
#include <optional>
#include <mutex>
#include <shared_mutex>
#include <list>
#include <iterator>
#include <atomic>
#include <limits>
#include <cerrno>
#include <exception>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/optional.h>

#include "native_tensor.h"
#include "native_py.h"
#include "security.h"
#include "internal_utils.h"
#include "nb_ndarray_utils.h"
#include "hardware.h"
#include "fits_handle.h"
#undef READONLY
#include <fitsio.h>
#include <fitsio2.h>

#include "core/metadata_api.h"
#include "fits_detail.h"
#include "fits_file.h"
#include "fits_rw.h"
#include "table_pack.h"
#include "ascii_null_write.h"

namespace nb = nanobind;

namespace torchfits {

namespace d = detail;

namespace {
// What the last path-level image read on this thread can vouch for: the
// SharedReadMeta generation whose caches describe the file version it read,
// or 0. See last_read_generation().
thread_local uint64_t tl_last_read_generation = 0;
}  // namespace


// Moves to HDU `hdu_num` counted from the HDU the open landed on: the
// primary for "f.fits", the selected HDU for "f.fits[1]" -- the numbering
// read_full_nocache and FITSFile use, so hdu 0 of "f.fits[1]" is that HDU.
static void move_to_hdu_from_opened(fitsfile* fptr, int hdu_num, int* status) {
    int opened = 1;
    fits_get_hdu_num(fptr, &opened);
    fits_movabs_hdu(fptr, hdu_num + opened, nullptr, status);
}

// ffvcks, with the data unit summed in chunks so a verification of a huge
// HDU reports progress (ffcsum accumulates: chunked sums are identical).
static int verify_checksums_chunked(fitsfile* fptr, int* datastatus, int* hdustatus,
                                    int* status) {
    if (*status > 0) return *status;
    *datastatus = -1;
    *hdustatus = -1;
    char chksum[FLEN_VALUE];
    char comm[FLEN_COMMENT];
    int tstatus = *status;
    chksum[0] = '\0';
    if (ffgkys(fptr, "CHECKSUM", chksum, comm, status) == KEY_NO_EXIST) {
        *hdustatus = 0;
        *status = tstatus;
    }
    if (chksum[0] == '\0') *hdustatus = 0;
    chksum[0] = '\0';
    if (ffgkys(fptr, "DATASUM", chksum, comm, status) == KEY_NO_EXIST) {
        *datastatus = 0;
        *status = tstatus;
    }
    if (chksum[0] == '\0') *datastatus = 0;
    if (*status > 0 || (!*hdustatus && !*datastatus)) return *status;
    const unsigned long olddatasum = static_cast<unsigned long>(atof(chksum));

    LONGLONG headstart = 0, datastart = 0, dataend = 0;
    if (ffghadll(fptr, &headstart, &datastart, &dataend, status) > 0) return *status;
    const long nrec = static_cast<long>((dataend - datastart) / 2880);
    // The caller's progress slot (the CLI's --progress): the HDU's bytes are
    // planned now and done as they are summed.
    d::ProgressSlot* const slot = d::current_progress_slot();
    if (slot != nullptr) {
        slot->planned.fetch_add(static_cast<uint64_t>(dataend - headstart),
                                std::memory_order_relaxed);
    }
    unsigned long datasum = 0;
    if (nrec > 0) {
        ffmbyt(fptr, datastart, REPORT_EOF, status);
        constexpr long kChunk = 1024;  // records (2.8 MiB) per progress step
        for (long done = 0; done < nrec && *status <= 0; done += kChunk) {
            const long n = std::min(kChunk, nrec - done);
            if (ffcsum(fptr, n, &datasum, status) > 0) return *status;
            if (slot != nullptr) {
                slot->done.fetch_add(static_cast<uint64_t>(n) * 2880, std::memory_order_relaxed);
            }
        }
    }
    ffmbyt(fptr, headstart, REPORT_EOF, status);
    const long hrec = static_cast<long>((datastart - headstart) / 2880);
    unsigned long hdusum = datasum;
    ffcsum(fptr, hrec, &hdusum, status);
    if (slot != nullptr) {
        slot->done.fetch_add(static_cast<uint64_t>(datastart - headstart),
                             std::memory_order_relaxed);
    }
    if (*status > 0) return *status;
    if (*datastatus && datasum == olddatasum) *datastatus = 1;
    if (*hdustatus && (hdusum == 0 || hdusum == 0xFFFFFFFF)) *hdustatus = 1;
    return *status;
}

void invalidate_shared_meta(const std::string& filename) {
    d::invalidate_shared_meta_for_path(filename);
}

void clear_shared_read_meta_cache() {
    d::clear_shared_meta_cache();
    // The per-thread table readers hold a CFITSIO handle and a pinned data
    // descriptor each; a cache clear must let go of the files too.
    evict_all_cached_readers();
}

// ---------------------------------------------------------------------------
// read_full_cached — fast path using cached CFITSIO handle + SharedReadMeta
// ---------------------------------------------------------------------------
native::Tensor read_full_cached(const std::string& path, int hdu_num, bool use_mmap) {
    // Every other entry point enforces the filename security policy; keep this
    // cached fast path consistent (blocks '|' and 'sh://' command execution).
    check_fits_filename_security(path);
    if (has_cfitsio_extended_filename_syntax(path)) {
        FITSFile file(path.c_str(), 0);
        return file.read_tensor(hdu_num, use_mmap);
    }

    auto meta = d::get_shared_meta_for_path(path);
    tl_last_read_generation = 0;

    // Private per-call handle (CFITSIO §4 Option A): never share one fitsfile*
    // across threads. SharedReadMeta + shared raw fd remain the shared caches.
    fitsfile* fptr = nullptr;
    int open_status = d::open_fits_readonly(&fptr, path);
    if (open_status != 0 || !fptr) {
        throw std::runtime_error(d::open_failure_message(path, open_status));
    }
    FitsHandleGuard guard;
    guard.fptr = fptr;
    guard.remember_path = path;

    // Only answers that describe the file this handle opened (its
    // descriptor's version), under one generation, may be read from or
    // published to the shared and per-thread caches (see read_full_nocache).
    uint64_t generation = 0;
    bool consistent = false;
    {
        d::FileVersion opened;
        consistent = d::handle_file_version(fptr, path, &opened) &&
                     d::sync_meta_to_version(meta, opened, &generation);
    }
    auto meta_is_current = [&]() {
        return consistent && meta->uid.load(std::memory_order_relaxed) == generation;
    };

    int status = 0;
    const int target_hdu = hdu_num + 1;
    fits_movabs_hdu(fptr, target_hdu, nullptr, &status);
    if (status != 0) {
        throw std::runtime_error("Could not move to HDU");
    }

    struct LocalKey {
        uint64_t meta_uid = 0;
        int hdu = 0;
        bool operator==(const LocalKey& o) const { return meta_uid == o.meta_uid && hdu == o.hdu; }
    };
    struct LocalKeyHash {
        size_t operator()(const LocalKey& k) const noexcept {
            size_t h = std::hash<uint64_t>()(k.meta_uid);
            h ^= (size_t) k.hdu + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct LocalHduMeta {
        std::list<LocalKey>::iterator lru_it;
        bool has_info = false;
        int bitpix = 0;
        int naxis = 0;
        std::array<LONGLONG, 9> naxes_ll{};
        bool has_compressed = false;
        bool compressed = false;
        bool has_scale = false;
        d::ScaleDetectionResult scale;
    };
    static thread_local std::unordered_map<LocalKey, LocalHduMeta, LocalKeyHash> tl_cache;
    static thread_local std::list<LocalKey> tl_lru;

    LocalKey key{generation, hdu_num};
    LocalHduMeta* local = nullptr;
    // A handle whose file the caches do not describe works from a scratch
    // entry: a per-thread entry under `generation` would otherwise pair that
    // generation with another file's metadata.
    LocalHduMeta scratch;
    auto cache_it = consistent ? tl_cache.find(key) : tl_cache.end();
    if (!consistent) {
        local = &scratch;
    } else if (cache_it != tl_cache.end()) {
        tl_lru.splice(tl_lru.end(), tl_lru, cache_it->second.lru_it);
        local = &cache_it->second;
    } else {
        constexpr size_t kTlCacheCapacity = 4096;
        if (tl_cache.size() >= kTlCacheCapacity && !tl_lru.empty()) {
            tl_cache.erase(tl_lru.front());
            tl_lru.pop_front();
        }
        auto inserted = tl_cache.emplace(key, LocalHduMeta{});
        tl_lru.push_back(key);
        inserted.first->second.lru_it = std::prev(tl_lru.end());
        local = &inserted.first->second;
    }

    auto get_image_info = [&]() -> void {
        if (local->has_info) return;
        {
            std::shared_lock<std::shared_mutex> lock(meta->mutex);
            auto it = meta->image_info_cache.find(hdu_num);
            if (meta_is_current() && it != meta->image_info_cache.end()) {
                local->bitpix = std::get<0>(it->second);
                local->naxis = std::get<1>(it->second);
                local->naxes_ll = std::get<2>(it->second);
                local->has_info = true;
                return;
            }
        }
        local->naxes_ll.fill(0);
        status = 0;
        d::read_image_params_9d(
            fptr, &local->bitpix, &local->naxis, local->naxes_ll, &status);
        if (status != 0) {
            throw std::runtime_error("Could not read image parameters");
        }
        {
            std::unique_lock<std::shared_mutex> lock(meta->mutex);
            if (meta_is_current()) {
                meta->image_info_cache[hdu_num] =
                    std::make_tuple(local->bitpix, local->naxis, local->naxes_ll);
            }
        }
        local->has_info = true;
    };

    auto get_compressed = [&]() -> bool {
        if (local->has_compressed) return local->compressed;
        {
            std::shared_lock<std::shared_mutex> lock(meta->mutex);
            auto it = meta->compressed_cache.find(hdu_num);
            if (meta_is_current() && it != meta->compressed_cache.end()) {
                local->compressed = it->second;
                local->has_compressed = true;
                return local->compressed;
            }
        }
        status = 0;
        const int comp = fits_is_compressed_image(fptr, &status);
        local->compressed = (status == 0) && (comp != 0);
        if (status != 0) {
            status = 0;
        }
        {
            std::unique_lock<std::shared_mutex> lock(meta->mutex);
            if (meta_is_current()) meta->compressed_cache[hdu_num] = local->compressed;
        }
        local->has_compressed = true;
        return local->compressed;
    };

    auto get_scale = [&]() -> void {
        if (local->has_scale) return;
        get_image_info();
        if (local->bitpix == FLOAT_IMG || local->bitpix == DOUBLE_IMG) {
            // Scaled floats are read by CFITSIO below (keeping their width).
            local->scale = d::ScaleDetectionResult{};
            local->scale.scaled = d::float_image_has_scale(fptr);
            local->has_scale = true;
            return;
        }
        {
            std::shared_lock<std::shared_mutex> lock(meta->mutex);
            auto it = meta->scale_cache.find(hdu_num);
            if (meta_is_current() && it != meta->scale_cache.end()) {
                local->scale = it->second;
                local->has_scale = true;
                return;
            }
        }
        local->scale = d::detect_scale_info_fast(fptr, local->bitpix);
        {
            std::unique_lock<std::shared_mutex> lock(meta->mutex);
            if (meta_is_current()) {
                meta->scale_cache[hdu_num] = local->scale;
            }
        }
        local->has_scale = true;
    };

    get_image_info();
    const int bitpix = local->bitpix;
    const int naxis = local->naxis;
    const std::array<LONGLONG, 9> naxes_ll = local->naxes_ll;

    if (naxis == 0) {
        native::ScalarType dtype = native::kUInt8;
        switch (bitpix) {
            case BYTE_IMG: dtype = native::kUInt8; break;
            case SHORT_IMG: dtype = native::kInt16; break;
            case LONG_IMG: dtype = native::kInt32; break;
            case LONGLONG_IMG: dtype = native::kInt64; break;
            case FLOAT_IMG: dtype = native::kFloat32; break;
            case DOUBLE_IMG: dtype = native::kFloat64; break;
            default: dtype = native::kUInt8; break;
        }
        return native::empty({0}, native::TensorOptions().dtype(dtype));
    }

    get_scale();
    if (local->scale.scaled && (bitpix == FLOAT_IMG || bitpix == DOUBLE_IMG)) {
        auto tensor = d::read_float_image_via_cfitsio(fptr, bitpix, naxis, naxes_ll);
        tl_last_read_generation = meta_is_current() ? generation : 0;
        return tensor;
    }
    const bool compressed = get_compressed();

    // Build resolved metadata and delegate to canonical read path
    d::ResolvedFITSMeta resolved;
    resolved.bitpix = bitpix;
    resolved.naxis = naxis;
    resolved.naxes_ll = naxes_ll;
    resolved.scale = local->scale;
    resolved.compressed = compressed;

    std::shared_ptr<d::RawFdHolder> fd_holder;
    const int fd = d::raw_read_fd(fptr, meta, path, fd_holder, meta_is_current);
    auto tensor =
        d::read_tensor_canonical(fptr, path, resolved, use_mmap, fd, /*use_chunking=*/true);
    tl_last_read_generation = meta_is_current() ? generation : 0;
    return tensor;
}

// ---------------------------------------------------------------------------
// resolve_hdu_name_cached
// ---------------------------------------------------------------------------
int resolve_hdu_name_cached(const std::string& path, const std::string& hdu_name) {
    if (hdu_name.empty()) {
        throw std::runtime_error("HDU name cannot be empty");
    }
    // Keep the filename security policy consistent with every other entry point.
    check_fits_filename_security(path);
    auto normalize_hdu_name = [](const std::string& s) -> std::string {
        size_t i = 0;
        size_t j = s.size();
        while (i < j && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        while (j > i && std::isspace(static_cast<unsigned char>(s[j - 1]))) --j;
        std::string out = s.substr(i, j - i);
        std::transform(out.begin(), out.end(), out.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return out;
    };
    const std::string hdu_name_key = normalize_hdu_name(hdu_name);

    if (has_cfitsio_extended_filename_syntax(path)) {
        FITSFile file(path.c_str(), 0);
        fitsfile* fptr = file.get_fptr();
        int status = 0;
        fits_movnam_hdu(
            fptr,
            ANY_HDU,
            const_cast<char*>(hdu_name.c_str()),
            0,
            &status
        );
        if (status != 0) {
            char err_text[31];
            fits_get_errstatus(status, err_text);
            throw std::runtime_error(
                "Could not resolve HDU name '" + hdu_name + "': " + std::string(err_text)
            );
        }
        // Counted from the HDU the filter selected, as reads of this name
        // count (read_full_nocache, FITSFile::ensure_hdu).
        int current_hdu = 0;
        fits_get_hdu_num(fptr, &current_hdu);
        return current_hdu - file.get_start_hdu();
    }

    auto meta = d::get_shared_meta_for_path(path);
    if (meta) {
        std::shared_lock<std::shared_mutex> lock(meta->mutex);
        auto it = meta->hdu_name_cache.find(hdu_name_key);
        if (it != meta->hdu_name_cache.end()) {
            return it->second;
        }
    }

    fitsfile* fptr = nullptr;
    int open_status = d::open_fits_readonly(&fptr, path);
    if (open_status != 0 || !fptr) {
        throw std::runtime_error(d::open_failure_message(path, open_status));
    }
    FitsHandleGuard guard;
    guard.fptr = fptr;
    guard.remember_path = path;

    int status = 0;
    fits_movnam_hdu(
        fptr,
        ANY_HDU,
        const_cast<char*>(hdu_name.c_str()),
        0,
        &status
    );
    if (status != 0) {
        char err_text[31];
        fits_get_errstatus(status, err_text);
        throw std::runtime_error(
            "Could not resolve HDU name '" + hdu_name + "': " + std::string(err_text)
        );
    }

    int current_hdu = 0;
    fits_get_hdu_num(fptr, &current_hdu);
    const int resolved = std::max(0, current_hdu - 1);
    // Publish only into a cache that describes the file this handle read (a
    // replace mid-scan, or a rewrite inside the validation window, must not
    // pin one file's index under another file's generation).
    d::FileVersion opened;
    uint64_t generation = 0;
    if (meta && d::handle_file_version(fptr, path, &opened) &&
        d::sync_meta_to_version(meta, opened, &generation)) {
        std::unique_lock<std::shared_mutex> lock(meta->mutex);
        if (meta->uid.load(std::memory_order_relaxed) == generation) {
            meta->hdu_name_cache[hdu_name_key] = resolved;
        }
    }
    return resolved;
}

// ---------------------------------------------------------------------------
// checked_num_hdus — HDU count with a completeness check
// ---------------------------------------------------------------------------
namespace {
// fits_get_num_hdus (ffthdu) walks HDU headers and silently stops at the first
// one CFITSIO cannot parse (the walk's error status is discarded), so a file
// truncated mid-header — or with a hostile HDU header tail — under-reports its
// HDU count and every caller exits 0 with the wrong inventory (astropy warns;
// we used to be silent). Detect it honestly: bytes past the last parsed HDU
// that begin an HDU header (a whole "SIMPLE  =" / "XTENSION=") mean
// the walk stopped early. Contract boundaries: trailing bytes that do not
// begin an HDU are tolerated (same as the read paths — garbage after the last
// HDU is ignored), and a file truncated after a complete header set
// under-reports nothing: that error surfaces at read time.
int checked_num_hdus(FITSFile& file) {
    // The completeness check (trailing bytes that begin another HDU header mean
    // fits_get_num_hdus stopped early) lives in the torch-free core so the
    // metadata module and the tensor extension apply the same rule.
    // Under the handle lock: the walk moves CFITSIO's current HDU, which a
    // concurrent read on the same handle would otherwise race with.
    return file.with_open_fptr([&](fitsfile* fptr) { return core::checked_num_hdus(fptr); });
}
}  // namespace

// ---------------------------------------------------------------------------
// open_and_read_headers — batch header read, returns (FITSFile*, vector<HDUInfo>)
// ---------------------------------------------------------------------------
std::pair<FITSFile*, std::vector<HDUInfo>> open_and_read_headers(const std::string& path, int mode) {
    auto file = std::unique_ptr<FITSFile>(new FITSFile(path.c_str(), mode));
    std::vector<HDUInfo> hdus;

    int num_hdus = checked_num_hdus(*file);
    hdus.reserve(num_hdus);

    for (int i = 0; i < num_hdus; ++i) {
        HDUInfo info;
        info.index = i;
        info.type = file->get_hdu_type(i);
        info.header = file->get_header(i);
        hdus.push_back(info);
    }

    return {file.release(), hdus};
}

// ---------------------------------------------------------------------------
// read_images_batch
// ---------------------------------------------------------------------------
namespace {
// Batch error vectors must always carry text: an exception with an empty
// what() (or a non-std::exception throw) previously left errors[i] empty and
// the undefined results[i] tensor was returned to Python as if the read had
// succeeded (silent fall-through).
void record_batch_error(std::vector<std::string>& errors, size_t i) {
    try {
        std::rethrow_exception(std::current_exception());
    } catch (const std::exception& e) {
        const char* what = e.what();
        errors[i] = (what != nullptr && what[0] != '\0') ? what : "unknown error";
    } catch (...) {
        errors[i] = "unknown error";
    }
}
}  // namespace

std::vector<native::Tensor> read_images_batch(const std::vector<std::string>& paths, int hdu_num, bool use_mmap) {
    size_t n = paths.size();
    std::vector<native::Tensor> results(n);
    std::vector<std::string> errors(n);

    if (n == 0) {
        return results;
    }

    auto t0 = std::chrono::steady_clock::now();
    try {
        FITSFile file(paths[0].c_str(), 0);
        results[0] = file.read_tensor(hdu_num, use_mmap);
    } catch (...) {
        record_batch_error(errors, 0);
    }
    auto t1 = std::chrono::steady_clock::now();
    auto first_read_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    if (!errors[0].empty()) {
        throw std::runtime_error("Error reading " + paths[0] + ": " + errors[0]);
    }

    if (n == 1) {
        return results;
    }

    auto t2 = std::chrono::steady_clock::now();
    std::thread overhead_thread([]() {});
    overhead_thread.join();
    auto t3 = std::chrono::steady_clock::now();
    auto thread_overhead_us = std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2).count();

    bool use_parallel = first_read_us > thread_overhead_us;

    if (!use_parallel) {
        for (size_t i = 1; i < n; ++i) {
            try {
                FITSFile file(paths[i].c_str(), 0);
                results[i] = file.read_tensor(hdu_num, use_mmap);
            } catch (...) {
                record_batch_error(errors, i);
            }
        }
    } else {
        // Cap workers: one thread per file exhausts threads/stack on large
        // batches (10k files = 10k threads). Strided dispatch over one thread
        // per usable CPU; error scan below stays index-ordered, so the
        // reported failure is identical to the serial path.
        size_t max_workers = static_cast<size_t>(core::usable_cpus());
        max_workers = std::min(max_workers, n - 1);
        std::vector<std::thread> threads;
        threads.reserve(max_workers);
        for (size_t w = 0; w < max_workers; ++w) {
            threads.emplace_back([&, w]() {
                for (size_t i = 1 + w; i < n; i += max_workers) {
                    try {
                        FITSFile file(paths[i].c_str(), 0);
                        results[i] = file.read_tensor(hdu_num, use_mmap);
                    } catch (...) {
                        record_batch_error(errors, i);
                    }
                }
            });
        }

        for (auto& t : threads) {
            t.join();
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (!errors[i].empty()) {
            throw std::runtime_error("Error reading " + paths[i] + ": " + errors[i]);
        }
    }

    return results;
}

// ---------------------------------------------------------------------------
// read_hdus_batch
// ---------------------------------------------------------------------------
std::vector<native::Tensor> read_hdus_batch(const std::string& path, const std::vector<int>& hdus, bool use_mmap) {
    tl_last_read_generation = 0;
    FITSFile file(path.c_str(), 0);
    std::vector<native::Tensor> results;
    results.reserve(hdus.size());
    for (int hdu_num : hdus) {
        try {
            results.push_back(file.read_tensor(hdu_num, use_mmap));
        } catch (const std::exception& e) {
            // Attribute the failure to its path + HDU (r4a-01 error contract):
            // the bare inner text ("Could not move to HDU") names neither.
            throw std::runtime_error(
                "Error reading " + path + " HDU " + std::to_string(hdu_num) + ": " +
                ((e.what() != nullptr && e.what()[0] != '\0') ? e.what() : "unknown error"));
        } catch (...) {
            throw std::runtime_error(
                "Error reading " + path + " HDU " + std::to_string(hdu_num) + ": unknown error");
        }
    }
    tl_last_read_generation = file.consistent_generation();
    return results;
}


// ---------------------------------------------------------------------------
// read_full_unmapped_raw
// ---------------------------------------------------------------------------
native::Tensor read_full_unmapped_raw(const std::string& path, int hdu_num) {
    FITSFile file(path.c_str(), 0);
    return file.read_image_raw(hdu_num, false);
}

// ---------------------------------------------------------------------------
// read_full_nocache — cold open/read/close (no handle pool). Float/CompImage
// stays ultra-thin; integer/scaled paths keep shared meta + raw_fd so mmap/pread
native::Tensor read_full_nocache(const std::string& path, int hdu_num, bool use_mmap) {
    // Security first: get_shared_meta_for_path stats and inserts a global-map
    // entry, so it must never run on a rejected path (cache pollution).
    check_fits_filename_security(path);
    fitsfile* fptr = nullptr;
    int status = 0;
    auto shared_meta = d::get_shared_meta_for_path(path);
    tl_last_read_generation = 0;
    status = d::open_fits_readonly(&fptr, path);
    if (status != 0 || !fptr) {
        throw std::runtime_error(d::open_failure_message(path, status));
    }
    // The shared answers may be used (and published) only while they describe
    // the file this handle opened -- its descriptor's version -- under one
    // generation. Sampling the generation before the open was not enough: a
    // rewrite inside the validation window, or a replace that a writer has
    // published but not yet invalidated, left the caches describing the old
    // file while the handle read the new one, and the read returned the old
    // shape and dtype filled with the new file's bytes.
    uint64_t generation = 0;
    bool consistent = false;
    if (shared_meta) {
        d::FileVersion opened;
        consistent = d::handle_file_version(fptr, path, &opened) &&
                     d::sync_meta_to_version(shared_meta, opened, &generation);
    }
    auto meta_is_current = [&]() {
        return consistent && shared_meta->uid.load(std::memory_order_relaxed) == generation;
    };
    auto note_read = [&]() { tl_last_read_generation = meta_is_current() ? generation : 0; };

    auto close_guard = [&]() {
        if (fptr) {
            d::remember_hdu_offsets(fptr, path);
            int close_status = 0;
            fits_close_file(fptr, &close_status);
            fptr = nullptr;
        }
    };

    try {
        status = 0;
        // Extended-syntax paths (file.fits[2]) open already positioned on the
        // selected HDU: resolve the absolute target like read_full_unmapped
        // instead of blindly adding +1 twice.
        int start_hdu = 1;
        fits_get_hdu_num(fptr, &start_hdu);
        const int target_hdu = hdu_num + start_hdu;
        if (!(hdu_num == 0 && start_hdu == 1)) {
            fits_movabs_hdu(fptr, target_hdu, nullptr, &status);
            if (status != 0) {
                close_guard();
                throw std::runtime_error("Could not move to HDU");
            }
        } else {
            status = 0;
        }

        int bitpix = 0;
        int naxis = 0;
        std::array<LONGLONG, 9> naxes_ll{};
        naxes_ll.fill(0);
        bool info_cached = false;
        if (shared_meta) {
            std::shared_lock<std::shared_mutex> lock(shared_meta->mutex);
            auto it = shared_meta->image_info_cache.find(hdu_num);
            if (meta_is_current() && it != shared_meta->image_info_cache.end()) {
                bitpix = std::get<0>(it->second);
                naxis = std::get<1>(it->second);
                naxes_ll = std::get<2>(it->second);
                info_cached = true;
            }
        }
        if (!info_cached) {
            status = 0;
            d::read_image_params_9d(fptr, &bitpix, &naxis, naxes_ll, &status);
            if (status != 0) {
                close_guard();
                throw std::runtime_error("Could not read image parameters");
            }
            if (shared_meta) {
                std::unique_lock<std::shared_mutex> lock(shared_meta->mutex);
                if (meta_is_current()) {
                    shared_meta->image_info_cache[hdu_num] = std::make_tuple(
                        bitpix, naxis, naxes_ll);
                }
            }
        }

        if (naxis == 0) {
            native::ScalarType dtype;
            switch (bitpix) {
                case BYTE_IMG:     dtype = native::kUInt8; break;
                case SHORT_IMG:    dtype = native::kInt16; break;
                case LONG_IMG:     dtype = native::kInt32; break;
                case LONGLONG_IMG: dtype = native::kInt64; break;
                case FLOAT_IMG:    dtype = native::kFloat32; break;
                case DOUBLE_IMG:   dtype = native::kFloat64; break;
                default:           dtype = native::kUInt8; break;
            }
            note_read();
            close_guard();
            return native::empty({0}, native::TensorOptions().dtype(dtype));
        }

        bool compressed = false;
        bool compressed_cached = false;
        if (shared_meta) {
            std::shared_lock<std::shared_mutex> lock(shared_meta->mutex);
            auto it = shared_meta->compressed_cache.find(hdu_num);
            if (meta_is_current() && it != shared_meta->compressed_cache.end()) {
                compressed = it->second;
                compressed_cached = true;
            }
        }
        if (!compressed_cached) {
            status = 0;
            const int is_comp = fits_is_compressed_image(fptr, &status);
            compressed = (status == 0) && (is_comp != 0);
            if (status != 0) status = 0;
            if (shared_meta) {
                std::unique_lock<std::shared_mutex> lock(shared_meta->mutex);
                if (meta_is_current()) shared_meta->compressed_cache[hdu_num] = compressed;
            }
        }

        // Float/double (incl. CompImage): direct CFITSIO→tensor, no mmap/scale probes.
        const bool float_like = (bitpix == FLOAT_IMG || bitpix == DOUBLE_IMG);
        if (float_like) {
            auto tensor = d::read_float_image_via_cfitsio(fptr, bitpix, naxis, naxes_ll);
            note_read();
            close_guard();
            return tensor;
        }

        d::ScaleDetectionResult scale;
        bool scale_cached = false;
        if (shared_meta) {
            std::shared_lock<std::shared_mutex> lock(shared_meta->mutex);
            auto it = shared_meta->scale_cache.find(hdu_num);
            if (meta_is_current() && it != shared_meta->scale_cache.end()) {
                scale = it->second;
                scale_cached = true;
            }
        }
        if (!scale_cached) {
            scale = d::detect_scale_info_fast(fptr, bitpix);
            if (shared_meta) {
                std::unique_lock<std::shared_mutex> lock(shared_meta->mutex);
                if (meta_is_current()) {
                    shared_meta->scale_cache[hdu_num] = scale;
                }
            }
        }

        d::ResolvedFITSMeta resolved;
        resolved.bitpix = bitpix;
        resolved.naxis = naxis;
        resolved.naxes_ll = naxes_ll;
        resolved.scale = scale;
        resolved.compressed = compressed;

        std::shared_ptr<d::RawFdHolder> fd_holder;
        const int fd = d::raw_read_fd(fptr, shared_meta, path, fd_holder, meta_is_current);
        auto tensor = d::read_tensor_canonical(
            fptr, path, resolved, resolved.compressed ? false : use_mmap, fd,
            /*use_chunking=*/false);
        note_read();
        close_guard();
        return tensor;
    } catch (...) {
        close_guard();
        throw;
    }
}

// ---------------------------------------------------------------------------
// write_table_hdu
// ---------------------------------------------------------------------------

namespace {

// Shared ndarray helpers live in internal_utils.h (single definition for the
// image and table write paths).
using torchfits::internal::ndarray_is_c_contiguous;
using torchfits::internal::ensure_c_contiguous_ndarray;
using torchfits::internal::require_cpu_ndarray;

// Keywords CFITSIO derives from the HDU layout. A caller-supplied copy would
// relabel the data (NAXIS2 shorter than the rows written, a different
// TFIELDS, ...), so header writers skip them.
bool is_structural_header_key(const std::string& key_upper) {
    return key_upper == "END" ||
           key_upper == "SIMPLE" ||
           key_upper == "XTENSION" ||
           key_upper == "BITPIX" ||
           key_upper == "NAXIS" ||
           key_upper == "EXTEND" ||
           key_upper == "PCOUNT" ||
           key_upper == "GCOUNT" ||
           key_upper == "TFIELDS" ||
           key_upper == "THEAP" ||
           key_upper == "DATASUM" ||
           key_upper == "CHECKSUM" ||
           d::is_indexed_header_key(key_upper, "NAXIS");
}

// 1-based column index of an indexed table keyword such as TFORM12, or 0.
// A keyword has at most 8 characters: "TTYPE1000" is a HIERARCH card of its
// own, not column 1000's (TFIELDS <= 999), and is written with the others.
long table_key_index(const std::string& key_upper, const char* prefix) {
    const size_t n = std::strlen(prefix);
    if (key_upper.size() <= n || key_upper.size() > 8 ||
        key_upper.compare(0, n, prefix) != 0) {
        return 0;
    }
    long idx = 0;
    for (size_t i = n; i < key_upper.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(key_upper[i]))) {
            return 0;
        }
        idx = idx * 10 + (key_upper[i] - '0');
    }
    return idx;
}

// True when two TFORM spellings describe the same cell layout (e.g. 'J' and
// '1J'), so a caller spelling can replace the derived one without moving data.
bool same_tform_layout(std::string a, std::string b, bool is_ascii) {
    int st_a = 0, st_b = 0, code_a = 0, code_b = 0;
    long rep_a = 0, rep_b = 0, width_a = 0, width_b = 0;
    if (is_ascii) {
        int dec_a = 0, dec_b = 0;
        fits_ascii_tform(a.data(), &code_a, &width_a, &dec_a, &st_a);
        fits_ascii_tform(b.data(), &code_b, &width_b, &dec_b, &st_b);
    } else {
        fits_binary_tform(a.data(), &code_a, &rep_a, &width_a, &st_a);
        fits_binary_tform(b.data(), &code_b, &rep_b, &width_b, &st_b);
    }
    // 'PJ' and 'QJ' parse alike but differ in descriptor width (8 vs 16
    // bytes): a header card must not relabel the descriptors written.
    return st_a == 0 && st_b == 0 && code_a == code_b && rep_a == rep_b &&
           width_a == width_b &&
           table_pack::vla_descriptor(a) == table_pack::vla_descriptor(b);
}

// The repeat a fixed-width column is written with when a schema TFORM
// (code, schema_repeat) declares it, checked against the payload's elements
// per row (payload_repeat; ndim and rows are the payload's) before the table
// exists. The table gets the schema's repeat while the write packs the
// payload's, so a mismatch would misplace every row.
long check_schema_repeat(const std::string& column, const std::string& tform, char code,
                         long schema_repeat, int ndim, long payload_repeat, long rows,
                         bool is_ascii) {
    if (code == 'X') {
        // A 2-D payload carries its own bits-per-row; a different
        // schema repeat would pack rows at the wrong stride (and
        // used to overrun the copy buffer for strided input).
        if (ndim == 2 && schema_repeat != payload_repeat) {
            throw std::runtime_error(
                "Column '" + column + "': schema format '" + tform + "' has " +
                std::to_string(schema_repeat) + " bits per row but the data has " +
                std::to_string(payload_repeat));
        }
        return schema_repeat;
    }
    if (!is_ascii && rows > 0 && schema_repeat != payload_repeat) {
        // A 1-D [1..6] under '3J' made six rows of three, the last four
        // zero. (A zero-row payload writes no element, so any shape of it
        // declares the column.)
        throw std::invalid_argument(
            "Column '" + column + "': schema format '" + tform + "' has " +
            std::to_string(schema_repeat) + " elements per row but the data has " +
            std::to_string(payload_repeat) + "; pass a (rows, repeat) array");
    }
    return payload_repeat;
}

}  // namespace

// Schema metadata values may arrive as ints/floats (user-supplied) or as
// numeric strings (reconstructed from FITS header cards, e.g. TNULLn).
// nanobind dropped implicit str->number conversion, so parse explicitly.
long long table_schema_to_ll(const nb::object& obj) {
    if (PyLong_Check(obj.ptr())) {
        return nb::cast<long long>(obj);
    }
    if (PyFloat_Check(obj.ptr())) {
        // An integral float names that integer; any other (1.9, NaN, out
        // of range) has none, and truncating it stored TNULL = 1 for 1.9.
        const double v = nb::cast<double>(obj);
        if (!(v >= -9223372036854775808.0 && v < 9223372036854775808.0) ||
            v != std::trunc(v)) {
            throw std::invalid_argument(
                "schema integer value must be a whole number, got " +
                nb::cast<std::string>(nb::repr(obj)));
        }
        return static_cast<long long>(v);
    }
    if (PyUnicode_Check(obj.ptr())) {
        try {
            const std::string s = nb::cast<std::string>(obj);
            size_t pos = 0;
            const long long v = std::stoll(s, &pos);
            while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
                ++pos;
            }
            if (pos == s.size()) {
                return v;
            }
        } catch (const std::exception&) {
        }
    }
    throw std::runtime_error("schema numeric value must be an int or a numeric string");
}

double table_schema_to_double(const nb::object& obj) {
    if (PyLong_Check(obj.ptr()) || PyFloat_Check(obj.ptr())) {
        return nb::cast<double>(obj);
    }
    if (PyUnicode_Check(obj.ptr())) {
        try {
            const std::string s = nb::cast<std::string>(obj);
            size_t pos = 0;
            const double v = std::stod(s, &pos);
            while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
                ++pos;
            }
            if (pos == s.size()) {
                return v;
            }
        } catch (const std::exception&) {
        }
    }
    throw std::runtime_error("schema numeric value must be a number or a numeric string");
}

// Text for a HISTORY/COMMENT card. Reading the value with an unchecked
// nb::cast<std::string> turned any non-str payload (a list of lines, an int)
// into a bare std::bad_cast that reached the caller as an unexplainable write
// failure. Name the keyword and the offending Python type instead.
static std::string commentary_text(nb::handle value, const std::string& comment,
                                   const char* which) {
    if (value.is_none()) return comment;
    if (!nb::isinstance<nb::str>(value)) {
        throw std::runtime_error(std::string(which) + " text must be a str, got " +
                                 torchfits::internal::python_type_name(value));
    }
    return nb::cast<std::string>(value);
}

// Which FITS card type a caller-supplied header value maps to, or 0 when this
// writer will not accept it at all. Stated once so the up-front validation in
// write_table_hdu (which must run before fits_create_tbl creates anything) and
// the card writer itself cannot disagree about what is acceptable. The order
// of the tests is the writer's precedence: None, bool, str, int, float,
// complex. An int outside long long is kBigIntCard (written as its literal).
constexpr int kNullCard = -1;
constexpr int kBigIntCard = -2;

static int fits_header_value_type(nb::handle value) {
    if (value.is_none()) return kNullCard;
    if (nb::isinstance<bool>(value)) return TLOGICAL;
    if (nb::isinstance<nb::str>(value)) return TSTRING;
    if (PyLong_Check(value.ptr())) {
        int overflow = 0;
        PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
        if (PyErr_Occurred()) PyErr_Clear();
        return overflow != 0 ? kBigIntCard : TLONGLONG;
    }
    if (nb::isinstance<double>(value) || nb::isinstance<float>(value)) return TDOUBLE;
    if (PyComplex_Check(value.ptr())) return TDBLCOMPLEX;
    return 0;
}

static const char* kHeaderTypeError =
    "': expected str, bool, int, float, complex, or None";

// FITS fixed-format integers are free-format decimal text: an int beyond
// long long is still a legal card, so write its literal digits.
static std::string big_int_literal(nb::handle value, const std::string& key) {
    std::string text = nb::cast<std::string>(nb::str(value));
    if (text.size() > 68) {
        throw std::runtime_error("FITS header integer has too many digits for one card: " + key);
    }
    return text;
}

void write_header_card_list(fitsfile* fptr, nb::handle cards) {
    int status = 0;
    for (nb::handle card_h : cards) {
        nb::object card = nb::borrow<nb::object>(card_h);
        std::string key;
        nb::object value = nb::none();
        std::string comment;

        if (nb::hasattr(card, "key")) {
            key = nb::cast<std::string>(card.attr("key"));
            value = nb::borrow<nb::object>(card.attr("value"));
            if (nb::hasattr(card, "comment")) {
                comment = nb::cast<std::string>(card.attr("comment"));
            }
        } else {
            nb::tuple tup = nb::cast<nb::tuple>(card);
            if (tup.size() < 2) {
                throw std::runtime_error(
                    "header card tuples must be (key, value[, comment])");
            }
            key = nb::cast<std::string>(tup[0]);
            value = nb::borrow<nb::object>(tup[1]);
            if (tup.size() >= 3) {
                comment = nb::cast<std::string>(tup[2]);
            }
        }

        if (key.find_first_not_of(' ') == std::string::npos) {
            // A blank-keyword commentary card (an fthedit template line that
            // starts with 8 blanks): written as records, 72 characters each.
            if (!nb::isinstance<nb::str>(value)) {
                throw std::runtime_error("a blank-keyword card holds text");
            }
            std::string text = d::require_fits_ascii(
                nb::cast<std::string>(value), "blank-keyword card text");
            size_t at = 0;
            do {
                std::string record = std::string(8, ' ') + text.substr(at, 72);
                int key_status = 0;
                fits_write_record(fptr, record.c_str(), &key_status);
                if (key_status != 0) {
                    status = key_status;
                    break;
                }
                at += 72;
            } while (at < text.size());
            if (status != 0) break;
            continue;
        }
        key = d::sanitize_fits_key(key);
        std::string key_upper = key;
        std::transform(key_upper.begin(), key_upper.end(), key_upper.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        if (is_structural_header_key(key_upper)) {
            continue;
        }
        if (const long n = table_key_index(key_upper, "TFORM");
            n > 0 && nb::isinstance<nb::str>(value)) {
            // A replayed TFORMn may respell the column's format, never
            // relabel its layout: a source '1PJ(7)' card over a column the
            // writer laid out as '1QJ' would halve its descriptors.
            int hdutype = 0, st = 0;
            fits_get_hdu_type(fptr, &hdutype, &st);
            char keyname[FLEN_KEYWORD];
            char current[FLEN_VALUE] = {0};
            fits_make_keyn("TFORM", static_cast<int>(n), keyname, &st);
            fits_read_key(fptr, TSTRING, keyname, current, nullptr, &st);
            if (st == 0 && (hdutype == BINARY_TBL || hdutype == ASCII_TBL) &&
                !same_tform_layout(nb::cast<std::string>(value), current,
                                   hdutype == ASCII_TBL)) {
                continue;
            }
            fits_clear_errmsg();
        }

        int key_status = 0;
        std::string sanitized_comment =
            d::require_fits_ascii(comment, "header comment");
        char* comment_ptr = sanitized_comment.empty() ? nullptr : sanitized_comment.data();

        if (key_upper == "HISTORY") {
            std::string text = commentary_text(value, comment, "HISTORY");
            text = d::require_fits_ascii(text, "HISTORY text");
            fits_write_history(fptr, text.c_str(), &key_status);
        } else if (key_upper == "COMMENT") {
            std::string text = commentary_text(value, comment, "COMMENT");
            text = d::require_fits_ascii(text, "COMMENT text");
            fits_write_comment(fptr, text.c_str(), &key_status);
        } else if (key_upper == "CONTINUE") {
            // A CONTINUE value card (read_header keeps a detached one so) is
            // appended: an update in place rewrote the first CONTINUE card,
            // the continuation of another key's long string.
            update_header_value(fptr, key, value, comment_ptr, &key_status, true);
        } else {
            update_header_value(fptr, key, value, comment_ptr, &key_status);
        }
        if (key_status != 0) {
            status = key_status;
            break;
        }
    }

    if (status != 0) {
        throw std::runtime_error("Failed to write FITS header cards");
    }
}

void update_header_value(fitsfile* fptr, const std::string& key, nb::handle value,
                         const char* comment, int* status, bool append) {
    switch (fits_header_value_type(value)) {
        case kNullCard:
            if (append) {
                fits_write_key_null(fptr, key.c_str(), comment, status);
            } else {
                fits_update_key_null(fptr, key.c_str(), comment, status);
            }
            return;
        case TLOGICAL: {
            int val = nb::cast<bool>(value) ? 1 : 0;
            if (append) {
                fits_write_key(fptr, TLOGICAL, key.c_str(), &val, comment, status);
            } else {
                fits_update_key(fptr, TLOGICAL, key.c_str(), &val, comment, status);
            }
            return;
        }
        case TSTRING: {
            std::string val = d::require_fits_ascii(nb::cast<std::string>(value), "header value");
            if (val.size() > 68) {
                // fits_update_key truncates at 68 chars silently;
                // fits_update_key_longstr splits into CONTINUE cards.
                if (append) {
                    fits_write_key_longstr(fptr, key.c_str(), val.c_str(), comment, status);
                } else {
                    fits_update_key_longstr(fptr, key.c_str(), val.c_str(), comment, status);
                }
                // Declare the convention (fitsverify warns without it), once.
                if (*status == 0) {
                    char existing[FLEN_VALUE];
                    int probe = 0;
                    fits_write_errmark();
                    fits_read_key(fptr, TSTRING, "LONGSTRN", existing, nullptr, &probe);
                    fits_clear_errmark();
                    if (probe == KEY_NO_EXIST) {
                        char version[] = "OGIP 1.0";
                        fits_update_key(fptr, TSTRING, "LONGSTRN", version,
                                        "The HEASARC Long String Convention may be used.",
                                        status);
                    }
                }
            } else if (append) {
                fits_write_key(fptr, TSTRING, key.c_str(), (void*)val.c_str(), comment, status);
            } else {
                fits_update_key(fptr, TSTRING, key.c_str(), (void*)val.c_str(), comment, status);
            }
            return;
        }
        case TLONGLONG: {
            long long val = PyLong_AsLongLong(value.ptr());
            if (append) {
                fits_write_key(fptr, TLONGLONG, key.c_str(), &val, comment, status);
            } else {
                fits_update_key(fptr, TLONGLONG, key.c_str(), &val, comment, status);
            }
            return;
        }
        case kBigIntCard: {
            std::string literal = big_int_literal(value, key);
            char card[FLEN_CARD];
            fits_make_key(key.c_str(), literal.data(), comment, card, status);
            if (append) {
                fits_write_record(fptr, card, status);
            } else {
                fits_update_card(fptr, key.c_str(), card, status);
            }
            return;
        }
        case TDOUBLE:
            d::update_key_double(fptr, key.c_str(), nb::cast<double>(value), comment, status,
                                 append);
            return;
        case TDBLCOMPLEX: {
            double parts[2] = {PyComplex_RealAsDouble(value.ptr()),
                               PyComplex_ImagAsDouble(value.ptr())};
            char buf[40];
            int decimals = -15;
            for (double part : parts) {
                std::snprintf(buf, sizeof(buf), "%.15G", part);
                if (std::strtod(buf, nullptr) != part) decimals = -17;
            }
            if (append) {
                fits_write_key_dblcmp(fptr, key.c_str(), parts, decimals, comment, status);
            } else {
                fits_update_key_dblcmp(fptr, key.c_str(), parts, decimals, comment, status);
            }
            return;
        }
        default:
            throw std::runtime_error(
                "Unsupported FITS header value type for key '" + key + kHeaderTypeError);
    }
}

void validate_header_values(nb::dict header) {
    // Reads only the Python objects, so it can run before anything is created.
    for (auto item : header) {
        const std::string header_key =
            d::sanitize_fits_key(nb::cast<std::string>(item.first));
        const int card_type = fits_header_value_type(item.second);
        if (card_type == 0) {
            throw std::runtime_error(
                "Unsupported FITS header value type for key '" + header_key +
                kHeaderTypeError);
        }
        if (card_type == kBigIntCard) {
            big_int_literal(item.second, header_key);
        }
        if (card_type == TSTRING) {
            // Same check the writer performs before choosing fits_update_key vs
            // fits_update_key_longstr, so a non-ASCII value is rejected here.
            d::require_fits_ascii(nb::cast<std::string>(item.second), "header value");
        }
    }
}

void validate_hdu_list_headers(nb::list hdus) {
    // Mirrors how write_hdus / write_hdus_compressed_images find each HDU's
    // header, so every value they would reject is rejected before the first
    // HDU (or, with overwrite, the replacement file) is created.
    for (auto handle : hdus) {
        nb::object hdu_obj = nb::borrow<nb::object>(handle);
        nb::object header_obj;
        if (nb::hasattr(hdu_obj, "header")) {
            header_obj = hdu_obj.attr("header");
        } else if (nb::isinstance<nb::dict>(hdu_obj)) {
            nb::dict hd = nb::cast<nb::dict>(hdu_obj);
            if (hd.contains("header")) header_obj = hd["header"];
        }
        if (header_obj.is_valid()) {
            validate_header_values(nb::cast<nb::dict>(header_obj));
        }
    }
}

void write_table_hdu(fitsfile* fptr, nb::dict tensor_dict, nb::dict header, nb::object schema_obj, bool is_ascii, bool release_gil) {
    struct ColumnWriteInfo {
        std::string name;
        bool is_vla = false;
        bool is_string = false;
        nb::ndarray<> fixed;
        std::vector<nb::ndarray<>> vla_rows;
        std::vector<std::string> string_values;
        // A fixed-width byte-string column (numpy 'S', passed by the Python
        // writers as a (rows, itemsize) uint8 view): the cells, trailing NULs
        // being padding, without a std::string per row.
        nb::ndarray<> fixed_bytes;
        size_t fixed_itemsize = 0;
        int datatype = 0;
        std::string tform;
        std::string tunit;
        std::string tdim;
        long repeat = 1;
        long width = 0;
        bool has_tnull = false;
        long long tnull = 0;
        // An ASCII table's schema null given as text (its TNULLn is a
        // string), and the rows whose payload NaN are null fields there.
        bool has_tnull_text = false;
        std::string tnull_text;
        std::vector<LONGLONG> null_rows;
        std::vector<uint8_t> null_payload;
        bool has_bscale = false;
        bool has_bzero = false;
        double bscale = 1.0;
        double bzero = 0.0;
    };

    struct TFormInfo {
        bool vla = false;
        char code = '\0';
        long repeat = 1;
    };

    auto parse_tform = [](const std::string& tform) -> TFormInfo {
        TFormInfo info;
        std::string s = tform;
        s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](unsigned char ch) { return !std::isspace(ch); }));
        s.erase(std::find_if(s.rbegin(), s.rend(), [](unsigned char ch) { return !std::isspace(ch); }).base(), s.end());
        for (auto& c : s) {
            c = std::toupper(static_cast<unsigned char>(c));
        }

        size_t i = 0;
        long repeat = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            const int digit = s[i] - '0';
            if (repeat > (std::numeric_limits<long>::max() - digit) / 10) {
                throw std::runtime_error("TFORM repeat count overflows long: " + tform);
            }
            repeat = repeat * 10 + digit;
            i++;
        }
        if (repeat > 0) {
            info.repeat = repeat;
        }
        if (i < s.size() && (s[i] == 'P' || s[i] == 'Q')) {
            info.vla = true;
            i++;
        }
        if (i < s.size()) {
            info.code = s[i];
        }
        return info;
    };

    auto dtype_to_code = [](const nb::dlpack::dtype& dt) -> std::pair<std::string, int> {
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Bool && dt.bits == 8) return {"L", TLOGICAL};
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::UInt && dt.bits == 8) return {"B", TBYTE};
        // Int8 maps to TBYTE (FITS signed-byte storage, bit-identical with
        // the unsigned interpretation) — same convention as append/update_rows.
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 8) return {"B", TBYTE};
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 16) return {"I", TSHORT};
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 32) return {"J", TINT};
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Float && dt.bits == 32) return {"E", TFLOAT};
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Float && dt.bits == 64) return {"D", TDOUBLE};
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 64) return {"K", TLONGLONG};
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Complex && dt.bits == 64) return {"C", TCOMPLEX};
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Complex && dt.bits == 128) return {"M", TDBLCOMPLEX};
        throw std::runtime_error("Unsupported table dtype in write_table_hdu");
    };

    auto ascii_tform = [](const nb::dlpack::dtype& dt, long width_hint) -> std::string {
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Bool && dt.bits == 8) {
            // CFITSIO's ASCII_TBL rejects 'L'; ASCII tables have no logical
            // format (only A/I/F/E/D), so fail loudly instead of writing an
            // unreadable TFORM.
            throw std::runtime_error(
                "ASCII table writing does not support logical (bool) columns");
        }
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::UInt && dt.bits == 8) return "I3";
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 8) return "I4";
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 16) return "I6";
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 32) return "I11";
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 64) return "I20";
        // The digits that give every value back: 9 significant ones for
        // float32, 17 for float64 (E15.7 and E25.15, 8 and 16, lost the last
        // digit of some values). Both read as float64, as an Ew.d field with
        // more than 6 decimals does in CFITSIO and astropy.
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Float && dt.bits == 32) return "E16.8";
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Float && dt.bits == 64) return "E24.16";
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Complex) {
            throw std::runtime_error("ASCII table writing does not support complex columns");
        }
        if (width_hint <= 0) {
            width_hint = 8;
        }
        return std::to_string(width_hint) + "A";
    };

    int status = 0;
    std::vector<ColumnWriteInfo> columns;
    columns.reserve(tensor_dict.size());
    long num_rows = -1;

    nb::dict schema;
    bool has_schema = !schema_obj.is_none();
    if (has_schema) {
        schema = nb::cast<nb::dict>(schema_obj);
    }

    std::vector<std::string> column_names;
    if (has_schema) {
        column_names.reserve(schema.size());
        for (auto item : schema) {
            column_names.push_back(nb::cast<std::string>(item.first));
        }
    } else {
        column_names.reserve(tensor_dict.size());
        for (auto item : tensor_dict) {
            column_names.push_back(nb::cast<std::string>(item.first));
        }
    }

    if (has_schema && tensor_dict.size() != schema.size()) {
        throw std::runtime_error("Schema/data column count mismatch in write_table_hdu");
    }

    for (const auto& col_key : column_names) {
        if (!tensor_dict.contains(col_key.c_str())) {
            throw std::runtime_error("Schema column missing data: " + col_key);
        }
        ColumnWriteInfo col;
        col.name = d::require_fits_ascii(col_key, "table column name");
        nb::handle obj = tensor_dict[col_key.c_str()];

        std::string schema_tform;
        bool has_schema_tform = false;
        if (has_schema) {
            nb::handle meta_obj = schema[col_key.c_str()];
            if (nb::isinstance<nb::dict>(meta_obj)) {
                nb::dict meta = nb::cast<nb::dict>(meta_obj);
                if (meta.contains("format")) {
                    schema_tform = nb::cast<std::string>(meta["format"]);
                    has_schema_tform = true;
                } else if (meta.contains("tform")) {
                    schema_tform = nb::cast<std::string>(meta["tform"]);
                    has_schema_tform = true;
                }
                if (meta.contains("unit")) {
                    col.tunit = nb::cast<std::string>(meta["unit"]);
                } else if (meta.contains("tunit")) {
                    col.tunit = nb::cast<std::string>(meta["tunit"]);
                }
                const char* null_key = meta.contains("null")    ? "null"
                                       : meta.contains("tnull") ? "tnull"
                                                                : nullptr;
                if (null_key != nullptr && is_ascii && nb::isinstance<nb::str>(meta[null_key])) {
                    col.has_tnull_text = true;
                    col.tnull_text = nb::cast<std::string>(meta[null_key]);
                } else if (null_key != nullptr) {
                    col.has_tnull = true;
                    col.tnull = table_schema_to_ll(meta[null_key]);
                }
                if (meta.contains("bscale")) {
                    col.has_bscale = true;
                    col.bscale = table_schema_to_double(meta["bscale"]);
                }
                if (meta.contains("bzero")) {
                    col.has_bzero = true;
                    col.bzero = table_schema_to_double(meta["bzero"]);
                }
                if (meta.contains("dim")) {
                    col.tdim = nb::cast<std::string>(meta["dim"]);
                } else if (meta.contains("tdim")) {
                    col.tdim = nb::cast<std::string>(meta["tdim"]);
                }
            }
        }

        TFormInfo schema_info;
        if (has_schema_tform) {
            schema_info = parse_tform(schema_tform);
        }

        bool force_vla = has_schema_tform && schema_info.vla;
        bool force_string = has_schema_tform && schema_info.code == 'A';

        nb::object fixed_bytes_obj;
        nb::object as_list;  // keeps a converted payload alive for `obj`
        if (nb::hasattr(obj, "_fits_fixed_bytes")) {
            if (force_vla || (has_schema_tform && schema_info.code != 'A')) {
                // A layout only the generic string path knows how to refuse
                // or convert: hand it the list of str it always took.
                as_list = obj.attr("tolist")();
                obj = as_list;
            } else {
                fixed_bytes_obj = obj.attr("_fits_fixed_bytes");
            }
        }
        if (fixed_bytes_obj.is_valid()) {
            nb::ndarray<> raw = nb::cast<nb::ndarray<>>(fixed_bytes_obj);
            const nb::dlpack::dtype rdt = raw.dtype();
            if (raw.ndim() != 2 || rdt.code != (uint8_t)nb::dlpack::dtype_code::UInt ||
                rdt.bits != 8 || !ndarray_is_c_contiguous(raw) ||
                raw.device_type() != nb::device::cpu::value) {
                throw std::runtime_error(
                    "column '" + col.name + "': fixed-width strings must be a C-contiguous "
                    "(rows, width) uint8 CPU array");
            }
            col.is_string = true;
            col.fixed_bytes = raw;
            col.fixed_itemsize = static_cast<size_t>(raw.shape(1));
            const long rows = static_cast<long>(raw.shape(0));
            if (num_rows < 0) {
                num_rows = rows;
            } else if (num_rows != rows) {
                throw std::runtime_error("String column row count mismatch in write_table_hdu");
            }
            // Same check and message as the list path's require_fits_ascii.
            const auto* cells = static_cast<const uint8_t*>(raw.data());
            long max_len = 1;
            for (long r = 0; r < rows; ++r) {
                const uint8_t* cell = cells + static_cast<size_t>(r) * col.fixed_itemsize;
                size_t len = col.fixed_itemsize;
                while (len > 0 && cell[len - 1] == 0) --len;
                for (size_t k = 0; k < len; ++k) {
                    if (cell[k] < 32 || cell[k] > 126) {
                        d::require_fits_ascii(
                            std::string(reinterpret_cast<const char*>(cell), len),
                            "table string value");
                    }
                }
                max_len = std::max(max_len, static_cast<long>(len));
            }
            if (has_schema_tform) {
                col.tform = schema_tform;
                if (is_ascii) {
                    const size_t a = schema_tform.find_first_of("Aa");
                    if (a != std::string::npos) {
                        const long w = std::strtol(schema_tform.c_str() + a + 1, nullptr, 10);
                        if (w > 0) col.width = w;
                    }
                } else if (schema_info.repeat > 0) {
                    col.width = schema_info.repeat;
                }
            } else if (is_ascii) {
                col.tform = "A" + std::to_string(max_len);
            } else {
                col.tform = std::to_string(max_len) + "A";
            }
            if (col.width <= 0) col.width = max_len;
            columns.push_back(std::move(col));
            continue;
        }

        bool treat_vla = false;
        bool treat_string = false;
        if (force_vla) {
            treat_vla = true;
        } else if (force_string) {
            treat_string = true;
        }

        if (!treat_vla && !treat_string && (nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj))) {
            nb::sequence seq = nb::cast<nb::sequence>(obj);
            for (auto elem : seq) {
                if (elem.is_none()) {
                    continue;
                }
                if (nb::isinstance<nb::str>(elem) || nb::isinstance<nb::bytes>(elem)) {
                    treat_string = true;
                    break;
                }
                if (nb::isinstance<nb::ndarray<>>(elem) ||
                    nb::isinstance<nb::list>(elem) ||
                    nb::isinstance<nb::tuple>(elem)) {
                    treat_vla = true;
                    break;
                }
            }
        }

        if (treat_vla) {
            col.is_vla = true;
            nb::sequence seq = nb::cast<nb::sequence>(obj);
            size_t seq_len = static_cast<size_t>(nb::len(seq));
            col.vla_rows.reserve(seq_len);
            nb::dlpack::dtype dt{};
            bool dtype_set = false;
            for (auto elem : seq) {
                if (elem.is_none()) {
                    throw std::runtime_error(
                        "VLA column has a None row but no dtype context: pass an empty "
                        "typed array instead (None rows are normalized upstream only "
                        "for table mutations, not creates)");
                }
                nb::ndarray<> arr = nb::cast<nb::ndarray<>>(elem);
                require_cpu_ndarray(arr, "column " + col_key);
                if (arr.ndim() > 1) {
                    throw std::runtime_error("VLA column rows must be 1D");
                }
                if (arr.size() > static_cast<size_t>(std::numeric_limits<long>::max())) {
                    throw std::runtime_error("VLA row exceeds supported element count");
                }
                if (arr.size() > 0) {
                    if (!dtype_set) {
                        dt = arr.dtype();
                        dtype_set = true;
                    } else if (arr.dtype().code != dt.code || arr.dtype().bits != dt.bits) {
                        // The column datatype is inferred from the first
                        // non-empty row; a wider/narrower row buffer would be
                        // reinterpreted byte-wise (or read out of bounds).
                        throw std::runtime_error(
                            "VLA column rows must share a single dtype");
                    }
                }
                col.vla_rows.push_back(arr);
            }
            if (!dtype_set && col.vla_rows.empty() && has_schema_tform) {
                // A zero-row VLA column (e.g. a filter that kept no row) has
                // no element to type it, but its schema TFORM does; no row is
                // written, so the datatype only has to be valid.
                static const std::pair<char, int> kVlaTypes[] = {
                    {'L', TLOGICAL}, {'X', TBIT},  {'B', TBYTE},     {'I', TSHORT},
                    {'J', TINT},     {'K', TLONGLONG}, {'E', TFLOAT}, {'D', TDOUBLE},
                    {'C', TCOMPLEX}, {'M', TDBLCOMPLEX}, {'A', TSTRING}};
                col.datatype = 0;
                for (const auto& [letter, type] : kVlaTypes) {
                    if (schema_info.code == letter) col.datatype = type;
                }
                if (col.datatype == 0) {
                    throw std::runtime_error("VLA column has no data to infer dtype");
                }
                col.tform = schema_tform;
            } else {
                if (!dtype_set) {
                    if (col.vla_rows.empty()) {
                        throw std::runtime_error("VLA column has no data to infer dtype");
                    }
                    // All rows are empty but typed (e.g. explicit empty arrays or
                    // None-normalized rows): any row's dtype names the column type.
                    dt = col.vla_rows[0].dtype();
                }
                auto code = dtype_to_code(dt);
                col.datatype = code.second;
                if (has_schema_tform) {
                    col.tform = schema_tform;
                } else {
                    col.tform = "1P" + code.first;
                }
            }

            long rows = static_cast<long>(col.vla_rows.size());
            if (num_rows < 0) {
                num_rows = rows;
            } else if (num_rows != rows) {
                throw std::runtime_error("VLA column row count mismatch");
            }
            columns.push_back(std::move(col));
            continue;
        }

        if (treat_string || nb::isinstance<nb::str>(obj) || nb::isinstance<nb::bytes>(obj)) {
            col.is_string = true;
            std::vector<std::string> values;
            if (nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj)) {
                nb::sequence seq = nb::cast<nb::sequence>(obj);
                values.reserve(static_cast<size_t>(nb::len(seq)));
                for (auto elem : seq) {
                    if (elem.is_none()) {
                        values.emplace_back("");
                    } else {
                        values.emplace_back(d::require_fits_ascii(
                            nb::cast<std::string>(elem), "table string value"));
                    }
                }
            } else if (nb::isinstance<nb::ndarray<>>(obj)) {
                // A string column with no rows normalises to an empty
                // (float) ndarray: it has no values to write. Any other
                // array cannot fill a character column.
                nb::ndarray<> arr = nb::cast<nb::ndarray<>>(obj);
                if (arr.size() != 0) {
                    throw std::invalid_argument(
                        "column '" + col.name +
                        "' has a character TFORM ('A') but non-string values");
                }
            } else {
                values.emplace_back(d::require_fits_ascii(
                    nb::cast<std::string>(obj), "table string value"));
            }
            col.string_values = std::move(values);
            long rows = static_cast<long>(col.string_values.size());
            if (num_rows < 0) {
                num_rows = rows;
            } else if (num_rows != rows) {
                throw std::runtime_error("String column row count mismatch in write_table_hdu");
            }
            long max_len = 1;
            for (const auto& s : col.string_values) {
                if (static_cast<long>(s.size()) > max_len) {
                    max_len = static_cast<long>(s.size());
                }
            }
            if (has_schema_tform) {
                col.tform = schema_tform;
                TFormInfo info = parse_tform(schema_tform);
                if (is_ascii) {
                    // An ASCII TFORM is "Aw": the width follows the code
                    // letter and there is no leading repeat count.
                    const size_t a = schema_tform.find_first_of("Aa");
                    if (a != std::string::npos) {
                        const long w = std::strtol(schema_tform.c_str() + a + 1, nullptr, 10);
                        if (w > 0) {
                            col.width = w;
                        }
                    }
                } else if (info.repeat > 0) {
                    col.width = info.repeat;
                }
            } else if (is_ascii) {
                // ASCII string columns use "Aw" with the character width
                // (CFITSIO's ASCII_TBL parser requires the code letter first).
                long width = max_len;
                if (width <= 0) {
                    width = 1;
                }
                col.tform = "A" + std::to_string(width);
            } else {
                col.tform = std::to_string(max_len) + "A";
            }
            if (col.width <= 0) {
                col.width = max_len;
            }
            columns.push_back(std::move(col));
            continue;
        }

      if (!nb::isinstance<nb::ndarray<>>(obj)) {
          // An empty list (a zero-row column of unknown type) or another
          // non-array value: say what is missing instead of std::bad_cast.
          throw std::invalid_argument(
              "column '" + col_key + "': cannot infer a FITS format from " +
              (nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj)
                   ? std::string("an empty sequence")
                   : std::string("a value of type ") +
                         nb::cast<std::string>(nb::type_name(obj.type()))) +
              "; pass a numpy array or schema={'" + col_key +
              "': {'format': ...}}");
      }
      nb::ndarray<> tensor = nb::cast<nb::ndarray<>>(obj);
      require_cpu_ndarray(tensor, "column " + col_key);
      int ndim = tensor.ndim();
      if (ndim > 2) {
          // A FITS column is 1D (scalar, TFORM '1X') or 2D (vector, TFORM 'rX').
          // Packing uses nelements = rows * repeat, where repeat is shape(1), so
          // every axis past the second would be dropped from the element count and
          // its data silently discarded — the write succeeds and the file then
          // misrepresents the array. The VLA branch above already rejects >1D for
          // the same reason; this keeps the fixed-width branch equally honest. The
          // Python mutation layer validates this too, but it is not the layer that
          // talks to CFITSIO.
          std::string shape;
          for (int d = 0; d < ndim; ++d) {
              shape += (d ? "x" : "") + std::to_string(tensor.shape(d));
          }
          throw std::runtime_error(
              "Column '" + col.name + "' must be 1D or 2D, got " +
              std::to_string(ndim) + "D (shape " + shape + ")");
      }
      long rows = 1;
        if (ndim == 0) {
            rows = 1;
        } else {
            rows = static_cast<long>(tensor.shape(0));
        }
        if (num_rows < 0) {
            num_rows = rows;
        } else if (num_rows != rows) {
            throw std::runtime_error("Column row count mismatch in write_table_hdu");
        }

        auto code = dtype_to_code(tensor.dtype());
        col.datatype = code.second;
        col.fixed = tensor;
        if (ndim > 1) {
            col.repeat = static_cast<long>(tensor.shape(1));
        } else {
            col.repeat = 1;
        }
        if (ndim > 1 && col.repeat == 0) {
            // A '0E' column is valid FITS, but CFITSIO rejects writing it
            // ("bad first element number") and torchfits' readers reject
            // a repeat of 0, so it could not round-trip either way.
            throw std::invalid_argument(
                "Column '" + col.name + "' has zero elements per row (shape (" +
                std::to_string(num_rows) + ", 0)); zero-width vector columns " +
                "are not supported: drop the column or give it at least one element");
        }
        if (has_schema_tform) {
            col.tform = schema_tform;
            if (schema_info.code == 'X') {
                col.datatype = TBIT;
            }
            col.repeat = check_schema_repeat(col.name, schema_tform, schema_info.code,
                                             schema_info.repeat, ndim, col.repeat, rows,
                                             is_ascii);
        } else if (is_ascii) {
            col.tform = ascii_tform(tensor.dtype(), col.repeat);
        } else {
            col.tform = std::to_string(col.repeat) + code.first;
        }
        // Decide here everything the write loop below would reject about this
        // payload, because at this point nothing exists on disk yet. Raising
        // from the loop instead left a table that reads back cleanly with the
        // rejected column silently all-zero -- worse than no file, since the
        // call *did* raise and the caller believes nothing was written.
        // A schema TFORM of 'rX' forces col.datatype = TBIT for any payload
        // dtype and can override col.repeat, so both checks below can fire on
        // a payload that passed everything above. The loop keeps its own copies
        // as a second line of defence; they are now unreachable.
        if (num_rows > 0 && col.repeat > 0 &&
            static_cast<uint64_t>(num_rows) >
                static_cast<uint64_t>(std::numeric_limits<long>::max()) /
                    static_cast<uint64_t>(col.repeat)) {
            throw std::runtime_error("table column element count overflows long");
        }
        const long nelements = num_rows * col.repeat;
        if (col.datatype == TLOGICAL || col.datatype == TBIT) {
            const nb::dlpack::dtype dt = tensor.dtype();
            const bool is_bool =
                dt.code == (uint8_t)nb::dlpack::dtype_code::Bool && dt.bits == 8;
            const bool is_uint8 =
                dt.code == (uint8_t)nb::dlpack::dtype_code::UInt && dt.bits == 8;
            if (!is_bool && !is_uint8) {
                throw std::runtime_error(
                    "Bit/logical table writes require bool or uint8 data");
            }
        }
        // The invariant ensure_c_contiguous_ndarray enforces for the flat read
        // below, stated with the same wording so a payload that trips it here
        // reports what it reported there.
        if (static_cast<uint64_t>(nelements) > static_cast<uint64_t>(tensor.size())) {
            throw std::runtime_error(
                "element count " + std::to_string(nelements) +
                " exceeds array size " + std::to_string(tensor.size()));
        }
        columns.push_back(std::move(col));
    }

    if (num_rows < 0) {
        num_rows = 0;
    }
    if (columns.empty()) {
        throw std::runtime_error("write_table_hdu requires at least one column");
    }

    // 64-bit heap descriptors. A 'P' descriptor stores the element
    // count and heap offset in 32 bits, so CFITSIO refuses (NUM_OVERFLOW) a
    // heap past 2^31 - 1 bytes. The whole heap is known here: when it, or a
    // row's element count, does not fit, every variable-length column is
    // written with 'Q' descriptors (rows are written column after column, so
    // any column's offsets can pass the limit). A schema 'Q' is kept as is.
    if (!is_ascii) {
        unsigned long long heap_bytes = 0;
        bool need_q = false;
        for (const auto& col : columns) {
            if (!col.is_vla) continue;
            const char code = table_pack::vla_element_code(col.tform);
            for (const auto& arr : col.vla_rows) {
                const unsigned long long n = static_cast<unsigned long long>(arr.size());
                if (n > table_pack::kMaxPDescriptorValue) need_q = true;
                heap_bytes += table_pack::vla_heap_bytes(code, n);
            }
        }
        if (need_q || heap_bytes > table_pack::kMaxPDescriptorValue) {
            for (auto& col : columns) {
                if (col.is_vla) col.tform = table_pack::tform_with_q_descriptor(col.tform);
            }
        }
    }

    // The card loop below runs *after* the data, so anything it rejects arrived
    // with a complete table already on disk: measured, a header value this
    // writer refuses left an 8640-byte file whose table read back perfectly and
    // carried none of the caller's cards. Decide all of it here, while
    // nothing exists yet.
    validate_header_values(header);

    int num_cols = static_cast<int>(columns.size());
    std::vector<std::string> ttype_store(static_cast<size_t>(num_cols));
    std::vector<std::string> tform_store(static_cast<size_t>(num_cols));
    std::vector<std::string> tunit_store(static_cast<size_t>(num_cols));
    std::vector<char*> ttype(static_cast<size_t>(num_cols));
    std::vector<char*> tform(static_cast<size_t>(num_cols));
    std::vector<char*> tunit(static_cast<size_t>(num_cols));
    for (int i = 0; i < num_cols; ++i) {
        const auto& col = columns[i];
        ttype_store[static_cast<size_t>(i)] = col.name;
        tform_store[static_cast<size_t>(i)] = col.tform;
        tunit_store[static_cast<size_t>(i)] = col.tunit;
        ttype[static_cast<size_t>(i)] = ttype_store[static_cast<size_t>(i)].data();
        tform[static_cast<size_t>(i)] = tform_store[static_cast<size_t>(i)].data();
        tunit[static_cast<size_t>(i)] = tunit_store[static_cast<size_t>(i)].data();
    }
    // Every column is converted by now: creating the table and writing its
    // data touches no Python object (the payload arrays stay referenced by
    // `columns`), so with release_gil it runs without the GIL. The header
    // cards below are Python objects again.
    std::optional<nb::gil_scoped_release> release;
    if (release_gil) {
        release.emplace();
    }
    fits_create_tbl(fptr, is_ascii ? ASCII_TBL : BINARY_TBL, num_rows, num_cols,
                    ttype.data(), tform.data(), tunit.data(), "Table", &status);

    if (status != 0) {
        throw std::runtime_error("Failed to create table");
    }

    // Fixed-width columns whose payload is the stored type go in row-packed
    // chunks; the rest (VLA, bit, converted or sub-string columns) keep
    // fits_write_col below.
    std::vector<char> packed(static_cast<size_t>(num_cols), 0);
    std::vector<std::vector<uint8_t>> pack_bufs;
    if (!is_ascii && num_rows > 0) {
        LONGLONG headstart = 0, datastart = 0, dataend = 0;
        fits_get_hduaddrll(fptr, &headstart, &datastart, &dataend, &status);  // parses the new header
        std::vector<table_pack::PackedColumn> pack;
        const tcolumn* tcols = status == 0 ? fptr->Fptr->tableptr : nullptr;
        for (int i = 0; tcols != nullptr && i < num_cols; ++i) {
            const auto& col = columns[i];
            const tcolumn& tc = tcols[i];
            table_pack::PackedColumn pc;
            pc.offset = tc.tbcol;
            pc.repeat = tc.trepeat;
            if (col.is_vla) continue;
            if (col.is_string) {
                // 'wA' only: an 'rAw' column holds r/w sub-strings per row.
                if (tc.tdatatype != TSTRING || tc.twidth != tc.trepeat ||
                    col.width != tc.trepeat) continue;
                if (col.fixed_itemsize > 0) {
                    pc.src = static_cast<const uint8_t*>(col.fixed_bytes.data());
                    pc.src_itemsize = col.fixed_itemsize;
                } else {
                    if (col.string_values.size() != static_cast<size_t>(num_rows)) continue;
                    pc.strings = &col.string_values;
                }
            } else {
                if (col.datatype == TBIT || tc.trepeat != col.repeat) continue;
                const nb::dlpack::dtype dt = col.fixed.dtype();
                const int esize = static_cast<int>(dt.bits / 8);
                int unit = esize;
                bool ok = false;
                switch (tc.tdatatype) {
                    case TLOGICAL: ok = col.datatype == TLOGICAL && esize == 1; pc.logical = true; break;
                    case TBYTE: ok = col.datatype == TBYTE && esize == 1; break;
                    case TSHORT: ok = col.datatype == TSHORT && esize == 2; break;
                    case TLONG: ok = col.datatype == TINT && esize == 4; break;
                    case TLONGLONG: ok = col.datatype == TLONGLONG && esize == 8; break;
                    case TFLOAT: ok = col.datatype == TFLOAT && esize == 4; break;
                    case TDOUBLE: ok = col.datatype == TDOUBLE && esize == 8; break;
                    case TCOMPLEX: ok = col.datatype == TCOMPLEX && esize == 8; unit = 4; break;
                    case TDBLCOMPLEX: ok = col.datatype == TDBLCOMPLEX && esize == 16; unit = 8; break;
                    default: break;
                }
                if (!ok) continue;
                const LONGLONG nelem = static_cast<LONGLONG>(num_rows) * col.repeat;
                nb::ndarray<> view = col.fixed;
                pack_bufs.emplace_back();
                pc.src = static_cast<const uint8_t*>(
                    ensure_c_contiguous_ndarray(view, static_cast<long>(nelem), pack_bufs.back()));
                pc.elem_size = esize;
                pc.swap_unit = unit;
            }
            pack.push_back(pc);
            packed[static_cast<size_t>(i)] = 1;
        }
        table_pack::write_packed_rows(fptr, pack, 1, num_rows, fptr->Fptr->rowlength, &status);
        if (status != 0) {
            char err_msg[FLEN_STATUS];
            fits_get_errstatus(status, err_msg);
            throw std::runtime_error(std::string("Failed to write table rows: ") + err_msg);
        }
    }

    for (int i = 0; i < num_cols; ++i) {
        auto& col = columns[i];
        if (packed[static_cast<size_t>(i)]) continue;
        if (col.fixed_itemsize > 0) {
            // Sub-string ('rAw') and ASCII-table columns go through
            // write_string_rows: give them the cells as strings.
            const auto* cells = static_cast<const char*>(col.fixed_bytes.data());
            const size_t nrows = static_cast<size_t>(col.fixed_bytes.shape(0));
            col.string_values.reserve(nrows);
            for (size_t r = 0; r < nrows; ++r) {
                const char* cell = cells + r * col.fixed_itemsize;
                size_t len = col.fixed_itemsize;
                while (len > 0 && cell[len - 1] == 0) --len;
                col.string_values.emplace_back(cell, len);
            }
        }
        if (col.is_vla) {
            for (long row = 0; row < num_rows; ++row) {
                const auto& arr = col.vla_rows[static_cast<size_t>(row)];
                if (arr.size() > static_cast<size_t>(std::numeric_limits<long>::max())) {
                    throw std::runtime_error("VLA row exceeds supported element count");
                }
                long nelements = static_cast<long>(arr.size());
                // A strided view (slice/transpose) must be densified first:
                // fits_write_col reads nelements packed elements.
                std::vector<uint8_t> contig_buf;
                void* data_ptr = nullptr;
                if (nelements > 0) {
                    nb::ndarray<> row_view = arr;
                    data_ptr = ensure_c_contiguous_ndarray(row_view, nelements, contig_buf);
                }
                std::vector<unsigned char> logical;
                if (col.datatype == TLOGICAL && nelements > 0) {
                    logical.resize(static_cast<size_t>(nelements));
                    nb::dlpack::dtype dt = arr.dtype();
                    torchfits::table_pack::logical_codes(
                        static_cast<const uint8_t*>(data_ptr),
                        static_cast<size_t>(nelements),
                        dt.code == (uint8_t)nb::dlpack::dtype_code::Bool,
                        torchfits::table_pack::LogicalTarget::kVariableLength, col.name,
                        logical.data());
                    data_ptr = logical.data();
                }
                fits_write_col(fptr, col.datatype, i + 1, row + 1, 1, nelements, data_ptr, &status);
                if (status != 0) {
                    break;
                }
            }
        } else if (col.is_string) {
            long width_chars = col.width > 0 ? col.width : 1;
            std::vector<std::string> padded =
                torchfits::internal::pad_fits_strings(col.string_values, width_chars);
            write_string_rows(fptr, static_cast<int>(i + 1), 1, padded, &status);
        } else {
            nb::ndarray<> tensor = col.fixed;
            if (num_rows > 0 && col.repeat > 0 &&
                static_cast<uint64_t>(num_rows) >
                    static_cast<uint64_t>(std::numeric_limits<long>::max()) /
                        static_cast<uint64_t>(col.repeat)) {
                throw std::runtime_error("table column element count overflows long");
            }
            long nelements = num_rows * col.repeat;
            if (col.datatype == TLOGICAL || col.datatype == TBIT) {
                nb::dlpack::dtype dt = tensor.dtype();
                // Densify before indexing. A strided payload (a column slice,
                // an every-N-th view) keeps its logical elements at
                // t.stride(k), not at consecutive addresses from t.data(), so
                // the flat reads below would take the base pointer's own
                // stride-1 order and silently write a different column than
                // the caller passed. Every sibling write path (populate_rows,
                // append_rows, the fixed-width branch below) packs first for
                // the same reason.
                std::vector<uint8_t> contig_buf;
                nb::ndarray<> tensor_view = tensor;
                void* packed = ensure_c_contiguous_ndarray(tensor_view, nelements, contig_buf);
                std::vector<unsigned char> logical(static_cast<size_t>(nelements));
                const bool from_bool =
                    dt.code == (uint8_t)nb::dlpack::dtype_code::Bool && dt.bits == 8;
                if (!from_bool &&
                    !(dt.code == (uint8_t)nb::dlpack::dtype_code::UInt && dt.bits == 8)) {
                    throw std::runtime_error("Bit/logical table writes require bool or uint8 data");
                }
                torchfits::table_pack::logical_codes(
                    static_cast<const uint8_t*>(packed), static_cast<size_t>(nelements),
                    from_bool,
                    col.datatype == TBIT ? torchfits::table_pack::LogicalTarget::kBit
                                         : torchfits::table_pack::LogicalTarget::kNullable,
                    col.name, logical.data());
                if (col.datatype == TBIT) {
                    // fits_write_col(TBIT) maps a flat element run onto raw
                    // data-unit bits and ignores per-row byte padding when
                    // repeat % 8 != 0 (empirically verified against astropy
                    // ground truth for 8X/12X/16X), silently shifting every
                    // row after the first. Write one row per call so the
                    // element count stays within the row.
                    for (long r = 0; r < num_rows && status == 0; ++r) {
                        fits_write_col(fptr, TBIT, i + 1, 1 + r, 1, col.repeat,
                                       logical.data() + static_cast<size_t>(r * col.repeat),
                                       &status);
                    }
                } else {
                    // Undefined logicals are stored as byte 0 (FITS null).
                    char null_code = static_cast<char>(torchfits::table_pack::kLogicalNull);
                    fits_write_colnull(fptr, TLOGICAL, i + 1, 1, 1, nelements, logical.data(),
                                       &null_code, &status);
                }
            } else {
                nb::ndarray<> tensor = col.fixed;
                std::vector<uint8_t> contig_buf;
                const void* data_ptr = ensure_c_contiguous_ndarray(tensor, nelements, contig_buf);
                if (is_ascii) {
                    // NaN are null fields: 0 here, their TNULLn text once
                    // the cards are written (below).
                    data_ptr = ascii_payload_nulls(data_ptr, col.datatype, nelements, 1, col.name,
                                                   col.null_rows, col.null_payload);
                }
                fits_write_col(fptr, col.datatype, i + 1, 1, 1, nelements,
                               const_cast<void*>(data_ptr), &status);
            }
        }
        if (status != 0) {
            // Stop at the first failed column: every later CFITSIO call
            // would return at once on the poisoned status, and the error
            // must name the column that failed.
            char err_msg[FLEN_STATUS];
            fits_get_errstatus(status, err_msg);
            throw std::runtime_error("Failed to write table column '" + col.name +
                                     "': " + err_msg);
        }
    }

    release.reset();

    for (auto item : header) {
        std::string key = nb::cast<std::string>(item.first);
        key = d::sanitize_fits_key(key);
        std::string key_upper = key;
        std::transform(key_upper.begin(), key_upper.end(), key_upper.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        // The table layout is already on disk: skip cards that would relabel
        // it. A TFORMn is kept only when it spells the same layout as the
        // derived one (callers preserve a source spelling such as 'J').
        if (is_structural_header_key(key_upper) ||
            table_key_index(key_upper, "TTYPE") > 0 ||
            table_key_index(key_upper, "TBCOL") > 0) {
            continue;
        }
        if (const long n = table_key_index(key_upper, "TFORM"); n > 0) {
            if (n > num_cols || !nb::isinstance<nb::str>(item.second) ||
                !same_tform_layout(nb::cast<std::string>(item.second),
                                   tform_store[static_cast<size_t>(n - 1)], is_ascii)) {
                continue;
            }
        }
        update_header_value(fptr, key, item.second, nullptr, &status);
    }

    for (int i = 0; i < num_cols; ++i) {
        const auto& col = columns[i];
        if (col.has_tnull) {
            long long tnull = col.tnull;
            fits_update_key(fptr, TLONGLONG, ("TNULL" + std::to_string(i + 1)).c_str(), &tnull, nullptr, &status);
        } else if (col.has_tnull_text) {
            std::string text = col.tnull_text;
            fits_update_key(fptr, TSTRING, ("TNULL" + std::to_string(i + 1)).c_str(),
                            const_cast<char*>(text.c_str()), nullptr, &status);
        }
        if (col.has_bscale) {
            double bscale = col.bscale;
            d::update_key_double(fptr, ("TSCAL" + std::to_string(i + 1)).c_str(), bscale, nullptr, &status);
        }
        if (col.has_bzero) {
            double bzero = col.bzero;
            double rounded = std::round(bzero);
            if (std::isfinite(bzero) && rounded == bzero &&
                rounded >= static_cast<double>(std::numeric_limits<long long>::min()) &&
                rounded < static_cast<double>(std::numeric_limits<long long>::max())) {
                long long bzero_int = static_cast<long long>(rounded);
                fits_update_key(fptr, TLONGLONG, ("TZERO" + std::to_string(i + 1)).c_str(), &bzero_int, nullptr, &status);
            } else if (d::is_unsigned_longlong_offset(bzero)) {
                d::update_key_uint64_offset(fptr, ("TZERO" + std::to_string(i + 1)).c_str(), nullptr, &status);
            } else {
                d::update_key_double(fptr, ("TZERO" + std::to_string(i + 1)).c_str(), bzero, nullptr, &status);
            }
        }
        if (!col.tdim.empty()) {
            std::string tdim = col.tdim;
            fits_update_key(fptr, TSTRING, ("TDIM" + std::to_string(i + 1)).c_str(), (void*)tdim.c_str(), nullptr, &status);
        }
    }

    if (status != 0) {
        throw std::runtime_error("Failed to write table data");
    }

    // ASCII null fields, now that the column's TNULLn card is the one the
    // file keeps (the header's, or the schema's over it).
    for (int i = 0; i < num_cols; ++i) {
        const auto& col = columns[i];
        if (col.null_rows.empty()) continue;
        const std::string field = ascii_null_field(fptr, i + 1, col.name);
        write_ascii_null_fields(fptr, i + 1, col.null_rows, field, &status);
        if (status != 0) {
            char err_msg[FLEN_STATUS];
            fits_get_errstatus(status, err_msg);
            throw std::runtime_error("Failed to write the null fields of table column '" +
                                     col.name + "': " + err_msg);
        }
    }
}

void write_table_hdu(fitsfile* fptr, nb::dict tensor_dict, nb::dict header) {
    write_table_hdu(fptr, tensor_dict, header, nb::none(), false, false);
}

std::shared_ptr<fitsfile> share_fptr_from_python_object(nanobind::object obj) {
    return nanobind::cast<FITSFile&>(obj).share_fptr();
}

} // namespace torchfits

// ---------------------------------------------------------------------------
// bind_fits — nanobind module bindings
// ---------------------------------------------------------------------------
void bind_fits(nb::module_& m) {
    using namespace torchfits;
    nb::class_<FITSFile>(m, "FITSFile")
        .def(nb::init<const char*, int>(), nb::arg("filename"), nb::arg("mode") = 0)
        .def("read_tensor", [](FITSFile& self, int hdu_num, bool use_mmap) {
            native::Tensor tensor;
            {
                nb::gil_scoped_release release;
                tensor = self.read_tensor(hdu_num, use_mmap);
            }
            return tensor_to_python(tensor);
        }, nb::arg("hdu_num"), nb::arg("use_mmap") = true)
        .def("read_header", [](FITSFile& self, int hdu_num) {
            auto header = std::vector<std::tuple<std::string, std::string, std::string>>();
            {
                nb::gil_scoped_release release;
                header = self.get_header(hdu_num);
            }
            return header;
        })
        .def("get_num_hdus", [](FITSFile& self) {
            long long n = 0;
            {
                nb::gil_scoped_release release;
                n = checked_num_hdus(self);
            }
            return n;
        })
        .def("get_hdu_type", [](FITSFile& self, int hdu_num) {
            std::string type;
            {
                nb::gil_scoped_release release;
                type = self.get_hdu_type(hdu_num);
            }
            return type;
        })
        .def("close", [](FITSFile& self) {
            // Flushes and closes the file: no Python object involved.
            nb::gil_scoped_release release;
            self.close();
        })
        .def("write_image", &FITSFile::write_image, nb::arg("tensor"))
        .def("write_hdus", &FITSFile::write_hdus)
        .def("get_shape", [](FITSFile& self, int hdu_num) {
            std::vector<long> shape;
            {
                nb::gil_scoped_release release;
                shape = self.get_shape(hdu_num);
            }
            return shape;
        }, nb::arg("hdu_num"))
        .def("get_dtype", [](FITSFile& self, int hdu_num) {
            int bitpix = 0;
            {
                nb::gil_scoped_release release;
                bitpix = self.get_dtype(hdu_num);
            }
            return bitpix;
        }, nb::arg("hdu_num"))
        .def("read_subset", [](FITSFile& self, int hdu_num, long x1, long y1, long x2, long y2) {
            native::Tensor tensor;
            {
                nb::gil_scoped_release release;
                tensor = self.read_subset(hdu_num, x1, y1, x2, y2);
            }
            return tensor_to_python(tensor);
        });

    nb::class_<SubsetReader>(m, "SubsetReader")
        .def(nb::init<const std::string&, int, bool>(), nb::arg("filename"), nb::arg("hdu_num") = 0,
             nb::arg("one_shot") = false)
        .def("read", [](SubsetReader& self, long x1, long y1, long x2, long y2) {
            native::Tensor tensor;
            {
                nb::gil_scoped_release release;
                tensor = self.read(x1, y1, x2, y2);
            }
            return tensor_to_python(tensor);
        }, nb::arg("x1"), nb::arg("y1"), nb::arg("x2"), nb::arg("y2"))
        .def("close", &SubsetReader::close)
        .def_prop_ro("width", &SubsetReader::width)
        .def_prop_ro("height", &SubsetReader::height)
        .def_prop_ro("hdu", &SubsetReader::hdu);

    nb::class_<ImageStreamWriter>(m, "ImageStreamWriter")
        .def(nb::init<const std::string&, const std::vector<int64_t>&, const std::string&, int,
                      nb::handle, nb::handle, int>(),
             nb::arg("path"), nb::arg("shape"), nb::arg("storage"), nb::arg("compression_type"),
             nb::arg("options").none(), nb::arg("header").none(), nb::arg("reserve_keys") = 0)
        .def("write_rows", &ImageStreamWriter::write_rows, nb::arg("block"), nb::arg("first_row"))
        .def("close", &ImageStreamWriter::close)
        .def_prop_ro("rows_written", &ImageStreamWriter::rows_written)
        .def_prop_ro("tile_rows", &ImageStreamWriter::tile_rows)
        .def_prop_ro("closed", &ImageStreamWriter::closed);

    m.def("read_full", [](const std::string& filename, int hdu_num, bool use_mmap) {
        native::Tensor tensor;
        {
            // Open + read without the GIL: network opens and disk IO must
            // not stall other Python threads.
            nb::gil_scoped_release release;
            tl_last_read_generation = 0;
            FITSFile file(filename.c_str(), 0);
            tensor = file.read_tensor(hdu_num, use_mmap);
            tl_last_read_generation = file.consistent_generation();
        }
        return tensor_to_python(tensor);
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("use_mmap") = true);

    m.def("read_full_cached", [](const std::string& filename, int hdu_num, bool use_mmap) {
        native::Tensor tensor;
        {
            nb::gil_scoped_release release;
            tensor = read_full_cached(filename, hdu_num, use_mmap);
        }
        return tensor_to_python(tensor);
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("use_mmap") = true);

    m.def("resolve_hdu_name_cached",
          [](const std::string& filename, const std::string& hdu_name) {
              int hdu_num = 0;
              {
                  nb::gil_scoped_release release;
                  hdu_num = resolve_hdu_name_cached(filename, hdu_name);
              }
              return hdu_num;
          },
          nb::arg("filename"),
          nb::arg("hdu_name"));



    m.def("read_full_raw", [](const std::string& filename, int hdu_num, bool use_mmap) {
        native::Tensor tensor;
        {
            nb::gil_scoped_release release;
            FITSFile file(filename.c_str(), 0);
            tensor = file.read_image_raw(hdu_num, use_mmap);
        }
        return tensor_to_python(tensor);
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("use_mmap") = true);

    m.def("read_full_raw_with_scale", [](const std::string& filename, int hdu_num, bool use_mmap) {
        native::Tensor tensor;
        FITSFile::ScaleInfo scale_info;
        {
            nb::gil_scoped_release release;
            FITSFile file(filename.c_str(), 0);
            tensor = file.read_image_raw(hdu_num, use_mmap);
            scale_info = file.get_scale_info_for_hdu(hdu_num);
        }
        return nb::make_tuple(
            tensor_to_python(tensor),
            scale_info.scaled,
            scale_info.bscale,
            scale_info.bzero
        );
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("use_mmap") = true);


    m.def("read_full_unmapped_raw", [](const std::string& filename, int hdu_num) {
        native::Tensor tensor;
        {
            nb::gil_scoped_release release;
            tensor = read_full_unmapped_raw(filename, hdu_num);
        }
        return tensor_to_python(tensor);
    }, nb::arg("filename"), nb::arg("hdu_num"));

    m.def("read_full_nocache", [](const std::string& filename, int hdu_num, bool use_mmap) {
        native::Tensor tensor;
        {
            nb::gil_scoped_release release;
            tensor = read_full_nocache(filename, hdu_num, use_mmap);
        }
        return tensor_to_python(tensor);
    }, nb::arg("filename"), nb::arg("hdu_num"), nb::arg("use_mmap") = true);

    m.def("read_full", [](FITSFile& file, int hdu_num, bool use_mmap) {
        native::Tensor tensor;
        {
            nb::gil_scoped_release release;
            tensor = file.read_tensor(hdu_num, use_mmap);
        }
        return tensor_to_python(tensor);
    }, nb::arg("file"), nb::arg("hdu_num"), nb::arg("use_mmap") = true);

    m.def("read_full_raw", [](FITSFile& file, int hdu_num, bool use_mmap) {
        native::Tensor tensor;
        {
            nb::gil_scoped_release release;
            tensor = file.read_image_raw(hdu_num, use_mmap);
        }
        return tensor_to_python(tensor);
    }, nb::arg("file"), nb::arg("hdu_num"), nb::arg("use_mmap") = true);

    // Atomically swap two existing directory entries (Linux renameat2
    // RENAME_EXCHANGE). The atomic publish of an overwrite uses it instead of
    // rename(): ext4 (auto_da_alloc) and btrfs start synchronous writeback of
    // the new file when rename() replaces an existing one -- milliseconds per
    // megabyte, and not a durability guarantee torchfits ever made. Returns 0
    // on success, else the errno (ENOSYS where unsupported) so the caller can
    // fall back to os.replace.
    m.def("exchange_paths", [](const std::string& a, const std::string& b) -> int {
#if defined(__linux__) && defined(SYS_renameat2)
        nb::gil_scoped_release release;
        constexpr unsigned int kRenameExchange = 1U << 1;  // RENAME_EXCHANGE
        if (::syscall(SYS_renameat2, AT_FDCWD, a.c_str(), AT_FDCWD, b.c_str(),
                      kRenameExchange) == 0) {
            return 0;
        }
        return errno != 0 ? errno : EINVAL;
#else
        (void)a;
        (void)b;
        return ENOSYS;
#endif
    }, nb::arg("a"), nb::arg("b"));

    m.def("write_fits_file", [](const std::string& path, nb::list hdus, bool overwrite,
                                bool checksum) {
        check_fits_filename_security(path);
        const std::string final_path = clobber_write_name(path, overwrite);
        validate_hdu_list_headers(hdus);
        invalidate_shared_meta(path);
        // Creating the file (deleting the old one for "!path") and the final
        // close/flush touch no Python object; write_hdus converts each HDU with
        // the GIL and writes its data without it.
        std::optional<FITSFile> file;
        {
            nb::gil_scoped_release release;
            file.emplace(final_path.c_str(), 1);
        }
        file->write_hdu_list(hdus, checksum);
        nb::gil_scoped_release release;
        file->close();
    }, nb::arg("path"), nb::arg("hdus"), nb::arg("overwrite"), nb::arg("checksum") = false);

    m.def("write_fits_file_compressed_images",
          [](const std::string& path, nb::list hdus, bool overwrite, const std::string& algorithm) {
              check_fits_filename_security(path);
              const std::string final_path = clobber_write_name(path, overwrite);

              int comptype = RICE_1;
              if (!algorithm.empty()) {
                  std::string a = algorithm;
                  std::transform(a.begin(), a.end(), a.begin(),
                                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
                  if (a == "R" || a == "RICE" || a == "RICE_1") {
                      comptype = RICE_1;
                  } else if (a == "G" || a == "GZIP" || a == "GZIP_1") {
                      comptype = GZIP_1;
                  } else if (a == "GZIP_2") {
                      comptype = GZIP_2;
                  } else if (a == "H" || a == "HCOMPRESS" || a == "HCOMPRESS_1") {
                      comptype = HCOMPRESS_1;
                  } else if (a == "P" || a == "PLIO" || a == "PLIO_1") {
                      comptype = PLIO_1;
                  } else if (a == "B" || a == "BZIP2" || a == "BZIP2_1") {
                      comptype = BZIP2_1;
                  } else if (a == "NONE") {
                      comptype = 0;
                  } else {
                      throw std::runtime_error("Unsupported compression algorithm: " + algorithm);
                  }
              }

              validate_hdu_list_headers(hdus);
              invalidate_shared_meta(path);
              std::optional<FITSFile> file;
              {
                  nb::gil_scoped_release release;
                  file.emplace(final_path.c_str(), 1);
              }
              file->write_hdus_compressed_images(hdus, comptype);
              nb::gil_scoped_release release;
              file->close();
          },
          nb::arg("path"), nb::arg("hdus"), nb::arg("overwrite"),
          nb::arg("algorithm") = std::string("RICE_1"));

    m.def("write_hdu_checksums", [](const std::string& path, int hdu_num) {
        // ffpcks reads the whole HDU to sum it and touches no Python object:
        // let other threads run meanwhile.
        nb::gil_scoped_release release;
        fitsfile* fptr = nullptr;
        int status = 0;
        check_fits_filename_security(path);
        // Header mutations must not leave stale SharedReadMeta / cached
        // readers behind (same contract as the table-mutation wrappers).
        invalidate_shared_meta(path);
        evict_cached_reader(path);
        status = open_fits_for_write(&fptr, path);
        if (status != 0 || !fptr) {
            throw std::runtime_error("Could not open FITS file for checksum writing");
        }
        FitsHandleGuard guard;
        guard.fptr = fptr;
        move_to_hdu_from_opened(fptr, hdu_num, &status);
        refuse_cut_data_unit(guard.fptr, path);
        if (status != 0) {
            throw std::runtime_error("Could not move to HDU");
        }
        ffpcks(fptr, &status);
        if (status != 0) {
            throw std::runtime_error("Failed to write FITS checksums");
        }
        guard.close_checked("writing FITS checksums");
    }, nb::arg("path"), nb::arg("hdu_num") = 0);

    // write_subset(): the data unit changed in place and the caller worked
    // out its new DATASUM from the bytes it replaced. Store it and, when the
    // HDU has a CHECKSUM, re-derive that from the header (ffupck): neither
    // reads the data unit again.
    m.def("update_hdu_datasum", [](const std::string& path, int hdu_num,
                                   const std::string& datasum) {
        nb::gil_scoped_release release;
        fitsfile* fptr = nullptr;
        int status = 0;
        check_fits_filename_security(path);
        invalidate_shared_meta(path);
        evict_cached_reader(path);
        status = open_fits_for_write(&fptr, path);
        if (status != 0 || !fptr) {
            throw std::runtime_error("Could not open FITS file for checksum writing");
        }
        FitsHandleGuard guard;
        guard.fptr = fptr;
        move_to_hdu_from_opened(fptr, hdu_num, &status);
        refuse_cut_data_unit(guard.fptr, path);
        if (status != 0) {
            throw std::runtime_error("Could not move to HDU");
        }
        char comment[] = "&";  // keep the card's comment
        fits_modify_key_str(fptr, "DATASUM", datasum.c_str(), comment, &status);
        char value[FLEN_VALUE];
        int probe = 0;
        if (status == 0 && fits_read_keyword(fptr, "CHECKSUM", value, nullptr, &probe) == 0) {
            ffupck(fptr, &status);
        }
        if (status != 0) {
            throw std::runtime_error("Failed to update FITS checksums");
        }
        guard.close_checked("updating FITS checksums");
    }, nb::arg("path"), nb::arg("hdu_num"), nb::arg("datasum"));


    m.def("verify_hdu_checksums", [](const std::string& path, int hdu_num) {
        int datastatus = -1;
        int hdustatus = -1;
        {
            // ffvcks reads the whole HDU (seconds on a multi-GB image) and
            // touches no Python object: let other threads run meanwhile.
            nb::gil_scoped_release release;
            fitsfile* fptr = nullptr;
            int status = 0;
            check_fits_filename_security(path);
            status = d::open_fits_readonly(&fptr, path);
            if (status != 0 || !fptr) {
                throw std::runtime_error("Could not open FITS file for checksum verification");
            }
            FitsHandleGuard guard;
            guard.fptr = fptr;
            guard.remember_path = path;
            move_to_hdu_from_opened(fptr, hdu_num, &status);
            if (status != 0) {
                throw std::runtime_error("Could not move to HDU");
            }
            // ffvcks sums every block the header declares, re-reading (and
            // failing on) each one past the end of the file: a header that
            // claims gigabytes on a short file kept it busy for minutes
            // before a bare "Failed to verify". Refuse an HDU whose declared
            // data unit ends at least one whole block past the end of the
            // file (a missing final pad stays tolerated, as everywhere else).
            LONGLONG headstart = 0;
            LONGLONG datastart = 0;
            LONGLONG dataend = 0;
            fits_get_hduaddrll(fptr, &headstart, &datastart, &dataend, &status);
            if (status == 0 && fptr->Fptr != nullptr &&
                dataend - fptr->Fptr->logfilesize >= 2880) {
                throw std::runtime_error(
                    "FITS file is truncated: HDU " + std::to_string(hdu_num) +
                    " declares data up to byte " + std::to_string(dataend) +
                    " but the file has " +
                    std::to_string(fptr->Fptr->logfilesize) + " bytes");
            }
            status = 0;
            verify_checksums_chunked(fptr, &datastatus, &hdustatus, &status);
            if (status != 0) {
                throw std::runtime_error("Failed to verify FITS checksums");
            }
        }
        return nb::make_tuple(datastatus, hdustatus);
    }, nb::arg("path"), nb::arg("hdu_num") = 0);

    m.def("write_hdu_header_cards", [](const std::string& path, int hdu_num, nb::list cards) {
        fitsfile* fptr = nullptr;
        int status = 0;
        check_fits_filename_security(path);
        // Header mutations must not leave stale SharedReadMeta / cached
        // readers behind (e.g. an EXTNAME rename must invalidate the
        // hdu_name_cache immediately).
        invalidate_shared_meta(path);
        evict_cached_reader(path);
        status = open_fits_for_write(&fptr, path);
        if (status != 0 || !fptr) {
            throw std::runtime_error("Could not open FITS file for header-card writing");
        }
        FitsHandleGuard guard;
        guard.fptr = fptr;
        move_to_hdu_from_opened(fptr, hdu_num, &status);
        refuse_cut_data_unit(guard.fptr, path);
        if (status != 0) {
            throw std::runtime_error("Could not move to HDU");
        }

        write_header_card_list(fptr, cards);
        guard.close_checked("writing FITS header cards");
    }, nb::arg("path"), nb::arg("hdu_num"), nb::arg("cards"));

    m.def("delete_hdu_header_key", [](const std::string& path, int hdu_num, const std::string& key) {
        fitsfile* fptr = nullptr;
        int status = 0;
        check_fits_filename_security(path);
        invalidate_shared_meta(path);
        evict_cached_reader(path);
        status = open_fits_for_write(&fptr, path);
        if (status != 0 || !fptr) {
            throw std::runtime_error("Could not open FITS file for header-key deletion");
        }
        FitsHandleGuard guard;
        guard.fptr = fptr;
        move_to_hdu_from_opened(fptr, hdu_num, &status);
        refuse_cut_data_unit(guard.fptr, path);
        if (status != 0) {
            throw std::runtime_error("Could not move to HDU for header-key deletion");
        }
        std::string sanitized = d::sanitize_fits_key(key);
        std::string key_upper = sanitized;
        std::transform(key_upper.begin(), key_upper.end(), key_upper.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        if (is_structural_header_key(key_upper)) {
            throw std::runtime_error("Refusing to delete structural FITS keyword: " + sanitized);
        }
        fits_delete_key(fptr, sanitized.c_str(), &status);
        if (status != 0) {
            throw std::runtime_error("Failed to delete FITS header keyword: " + sanitized);
        }
        guard.close_checked("deleting a FITS header keyword");
    }, nb::arg("path"), nb::arg("hdu_num"), nb::arg("key"));

    m.def("open_and_read_headers", [](const std::string& path, int mode) {
        nb::gil_scoped_release release;
        auto result = open_and_read_headers(path, mode);
        nb::gil_scoped_acquire acquire;

        nb::object file_obj = nb::cast(result.first, nb::rv_policy::take_ownership);
        nb::object infos_obj = nb::cast(result.second);

        return nb::make_tuple(file_obj, infos_obj);
    });

    m.def("open_fits_file", [](const std::string& path, const std::string& mode) {
        int mode_int = (mode == "w" || mode == "w+") ? 1 : 0;
        // An open can be slow (CFITSIO inflates a .gz file into memory) and
        // the constructor touches no Python object.
        FITSFile* file = nullptr;
        {
            nb::gil_scoped_release release;
            file = new FITSFile(path.c_str(), mode_int);
        }
        return file;
    }, nb::rv_policy::take_ownership);

    m.def("read_header", [](FITSFile& file, int hdu_num) {
        std::vector<std::tuple<std::string, std::string, std::string>> header;
        {
            nb::gil_scoped_release release;
            header = file.get_header(hdu_num);
        }
        return header;
    });
    m.def("read_header_string", [](FITSFile& file, int hdu_num) {
        std::string text;
        {
            nb::gil_scoped_release release;
            text = file.read_header_to_string(hdu_num);
        }
        // The Python fast parser consumes this text. A stray high-bit byte would
        // make nanobind's str conversion raise, silently rerouting the caller to
        // the raw-string fallback where every value loses its type. Blank only
        // the bytes that cannot be UTF-8 so the typed fast path stays available.
        return d::blank_non_ascii_bytes(text);
    });

    m.def("get_num_hdus", [](FITSFile& file) {
        long long n = 0;
        {
            nb::gil_scoped_release release;
            n = checked_num_hdus(file);
        }
        return n;
    });

    m.def("get_hdu_type", [](FITSFile& file, int hdu_num) {
        std::string type;
        {
            nb::gil_scoped_release release;
            type = file.get_hdu_type(hdu_num);
        }
        return type;
    });
    m.def("read_images_batch", [](const std::vector<std::string>& paths, int hdu_num, bool use_mmap) {
        nb::gil_scoped_release release;
        auto tensors = read_images_batch(paths, hdu_num, use_mmap);
        nb::gil_scoped_acquire acquire;

        nb::list result;
        for (const auto& t : tensors) {
            result.append(tensor_to_python(t));
        }
        return result;
    }, nb::arg("paths"), nb::arg("hdu_num"), nb::arg("use_mmap") = true);

    m.def("read_hdus_batch", [](const std::string& path, const std::vector<int>& hdus, bool use_mmap) {
        nb::gil_scoped_release release;
        auto tensors = read_hdus_batch(path, hdus, use_mmap);
        nb::gil_scoped_acquire acquire;

        nb::list result;
        for (const auto& t : tensors) {
            result.append(tensor_to_python(t));
        }
        return result;
    }, nb::arg("path"), nb::arg("hdus"), nb::arg("use_mmap") = true);

    nb::class_<HDUInfo>(m, "HDUInfo")
        .def_prop_rw("index", [](HDUInfo& t) { return t.index; }, [](HDUInfo& t, int v) { t.index = v; })
        .def_prop_rw("type", [](HDUInfo& t) { return t.type; }, [](HDUInfo& t, std::string v) { t.type = v; })
        .def_prop_ro("header", [](HDUInfo& t) {
            // Full card list (may contain duplicates like HISTORY/COMMENT).
            // A dict here would silently collapse repeated keywords.
            nb::list cards;
            for (const auto& kv : t.header) {
                cards.append(nb::make_tuple(std::get<0>(kv), std::get<1>(kv), std::get<2>(kv)));
            }
            return cards;
        });

    m.def("read_header_dict", [](const std::string& filename, int hdu_num) -> nb::list {
        // Let open/parse failures propagate: silently returning an empty list
        // turned a broken read into a seemingly-valid empty header.
        std::vector<core::HeaderCard> cards;
        {
            nb::gil_scoped_release release;
            cards = core::header_cards_path(filename, hdu_num);
        }
        nb::list result;
        for (const auto& item : cards) {
            result.append(nb::make_tuple(std::get<0>(item), std::get<1>(item), std::get<2>(item)));
        }
        return result;
    });

    // Skinny metadata: open → move HDU → structural/key query. No full header
    // dump. The implementation is the torch-free core's, so this binding and
    // the identical one in torchfits._core cannot drift.
    m.def(
        "read_nrows",
        [](const std::string& filename, int hdu_num) -> long long {
            nb::gil_scoped_release release;
            return core::nrows_path(filename, hdu_num);
        },
        nb::arg("filename"),
        nb::arg("hdu_num"));

    m.def(
        "read_keys",
        [](const std::string& filename, int hdu_num,
           const std::vector<std::string>& keys) -> nb::dict {
            std::vector<core::KeyValue> values;
            {
                nb::gil_scoped_release release;
                values = core::keywords_path(filename, hdu_num, keys);
            }
            nb::dict out;
            for (const auto& kv : values) {
                const char* key = kv.key.c_str();
                switch (kv.kind) {
                    case core::KeyValue::Kind::None:  out[key] = nb::none(); break;
                    case core::KeyValue::Kind::Bool:  out[key] = kv.bool_value; break;
                    case core::KeyValue::Kind::Int:   out[key] = kv.int_value; break;
                    case core::KeyValue::Kind::Double: out[key] = kv.double_value; break;
                    case core::KeyValue::Kind::Str:   out[key] = kv.str_value; break;
                    case core::KeyValue::Kind::BigInt:
                        out[key] = nb::steal(PyLong_FromString(kv.str_value.c_str(), nullptr, 10));
                        break;
                    case core::KeyValue::Kind::Complex:
                        out[key] = nb::steal(
                            PyComplex_FromDoubles(kv.double_value, kv.imag_value));
                        break;
                }
            }
            return out;
        },
        nb::arg("filename"),
        nb::arg("hdu_num"),
        nb::arg("keys"));

    m.def(
        "read_shape",
        [](const std::string& filename, int hdu_num) -> nb::tuple {
            std::pair<int, std::vector<long>> shape;
            {
                nb::gil_scoped_release release;
                shape = core::image_shape_path(filename, hdu_num);
            }
            nb::list dims;
            // Torch / row-major order (reverse of FITS NAXISn).
            for (long dim : shape.second) {
                dims.append(static_cast<long long>(dim));
            }
            return nb::make_tuple(shape.first, nb::tuple(dims));
        },
        nb::arg("filename"),
        nb::arg("hdu_num"));

    m.def(
        "read_hdu_type",
        [](const std::string& filename, int hdu_num) -> std::string {
            nb::gil_scoped_release release;
            return core::hdu_type_path(filename, hdu_num);
        },
        nb::arg("filename"),
        nb::arg("hdu_num"));

    m.def(
        "read_num_hdus",
        [](const std::string& filename) -> int {
            nb::gil_scoped_release release;
            return core::num_hdus_path(filename);
        },
        nb::arg("filename"));

    m.def(
        "read_colnames",
        [](const std::string& filename, int hdu_num) -> std::vector<std::string> {
            nb::gil_scoped_release release;
            return core::colnames_path(filename, hdu_num);
        },
        nb::arg("filename"),
        nb::arg("hdu_num"));

    m.def(
        "read_table_info",
        [](const std::string& filename, int hdu_num) -> nb::dict {
            core::TableInfo info;
            {
                nb::gil_scoped_release release;
                info = core::table_info_path(filename, hdu_num);
            }
            nb::dict out;
            out["nrows"] = static_cast<long long>(info.nrows);
            out["colnames"] = info.colnames;
            out["tforms"] = info.tforms;
            return out;
        },
        nb::arg("filename"),
        nb::arg("hdu_num"));

    m.def("clear_shared_read_meta_cache", &clear_shared_read_meta_cache);
    m.def("invalidate_path_caches", [](const std::string& path) {
        invalidate_shared_meta(path);
        evict_cached_reader(path);
    }, nb::arg("path"));

    // The generation the last path-level image read on this thread
    // (read_full, read_full_nocache, read_full_cached, read_hdus_batch) can
    // vouch for: the shared metadata under that generation describes exactly
    // the file version the read's bytes came from. 0 when it cannot (the file
    // changed under the read, or there is no version to compare). A plan that
    // replays an EXTNAME resolved under generation G trusts the data only
    // when this is G.
    m.def("last_read_generation", []() { return tl_last_read_generation; });

    // (st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns) of the file a
    // read-only handle opened, from its own descriptor; None when unknown.
    // Compare with os.stat() of the path to tell whether the path still
    // names the bytes the handle read.
    m.def("handle_file_version", [](FITSFile& file)
              -> std::optional<std::tuple<unsigned long long, unsigned long long, long long,
                                          long long, long long>> {
        d::FileVersion v;
        if (!file.open_version(&v)) return std::nullopt;
        return std::make_tuple(static_cast<unsigned long long>(v.dev),
                               static_cast<unsigned long long>(v.ino),
                               static_cast<long long>(v.size), static_cast<long long>(v.mtime_ns),
                               static_cast<long long>(v.ctime_ns));
    }, nb::arg("file"));

    // resolve_hdu_name_cached() answered on an open handle: the index always
    // belongs to the file this handle reads (the path's name cache is used
    // only while it describes that file).
    m.def("resolve_hdu_name_on_handle", [](FITSFile& file, const std::string& hdu_name) {
        nb::gil_scoped_release release;
        return file.resolve_hdu_name(hdu_name);
    }, nb::arg("file"), nb::arg("hdu_name"));

    // Identity of the metadata generation the native readers currently trust
    // for *filename*. It changes whenever the shared metadata is invalidated
    // (a torchfits write, clear_shared_read_meta_cache) or its stat check sees
    // the file change, so Python-side read plans keyed on it never outlive the
    // file state they were built from. A URL gets a fresh value every call.
    m.def("shared_meta_generation", [](const std::string& filename) {
        // The same filename policy as the reads the generation stands for.
        check_fits_filename_security(filename);
        uint64_t generation = 0;
        {
            nb::gil_scoped_release release;
            generation = d::get_shared_meta_for_path(filename)->uid.load(
                std::memory_order_relaxed);
        }
        return generation;
    }, nb::arg("filename"));
}
