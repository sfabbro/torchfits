#undef READONLY
#include <string>
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <cctype>
#include <vector>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <atomic>
#include <limits>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <climits>
#if defined(__linux__)
#include <sys/vfs.h>
#elif defined(__APPLE__) || defined(__FreeBSD__)
#include <sys/param.h>
#include <sys/mount.h>
#endif
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <fitsio.h>

#include "native_tensor.h"
#include "logical_nulls.h"
#include "native_py.h"
#include "core/metadata_api.h"
#include "security.h"
#include "hardware.h"
#include "fits_detail.h"
#include "fits_file.h"
#include "fits_rw.h"
#include "internal_utils.h"
#include "nb_ndarray_utils.h"
#include "core/parallel.h"

namespace torchfits {

// ---------------------------------------------------------------------------
// BScaleGuard — temporarily disable BSCALE/BZERO for raw read
// ---------------------------------------------------------------------------
struct BScaleGuard {
    fitsfile* fptr = nullptr;
    double bscale = 1.0;
    double bzero = 0.0;
    bool active = false;
    BScaleGuard() = default;
    explicit BScaleGuard(fitsfile* f) : fptr(f) {}
    ~BScaleGuard() {
        if (!active || !fptr) return;
        int status = 0;
        fits_set_bscale(fptr, bscale, bzero, &status);
    }
};

// ===========================================================================
// FITSFile implementation
// ===========================================================================
FITSFile::FITSFile(const char* filename, int mode) : filename_(filename), mode_(mode) {
    check_fits_filename_security(filename_);
    int status = 0;
    if (mode == 0) {
        // Private per-instance handle (CFITSIO §4 Option A): no shared CHDU.
        status = detail::open_fits_readonly(&fptr_, filename_);
    } else {
        fits_clear_errmsg();
        status = create_fits_file(&fptr_, filename_);
    }
    if (status != 0 || !fptr_) {
        const std::string message = detail::open_failure_message(filename_, status);
        // CFITSIO may leave a partially-initialized handle on failure; close it
        // to avoid leaking the underlying file.
        if (fptr_) {
            int close_status = 0;
            fits_close_file(fptr_, &close_status);
            fptr_ = nullptr;
        }
        throw std::runtime_error(message);
    }
    if (mode == 0) {
        fptr_owner_.reset(fptr_, [path = filename_](fitsfile* f) {
            detail::remember_hdu_offsets(f, path);
            int close_status = 0;
            fits_close_file(f, &close_status);
        });
    } else {
        write_close_status_ = std::make_shared<int>(0);
        fptr_owner_.reset(fptr_, [result = write_close_status_](fitsfile* f) {
            int close_status = 0;
            fits_close_file(f, &close_status);
            *result = close_status;
        });
    }
    if (mode == 0) {
        shared_meta_ = detail::get_shared_meta_for_path(filename_);
        capture_open_identity();
    }
    const bool has_extension = has_cfitsio_extended_filename_syntax(filename_);
    if (!has_extension) {
        // Private handle owns its own CHDU — do not seed from shared_meta_.
        start_hdu_ = 1;
        current_hdu_ = -1;
    } else {
        fits_get_hdu_num(fptr_, &start_hdu_);
        current_hdu_ = start_hdu_;
    }
}

FITSFile::~FITSFile() {
    try {
        close();
    } catch (...) {
        // Destructors never throw; an explicit close() reports the failure.
    }
}

void FITSFile::capture_open_identity() {
    // The descriptor CFITSIO reads through, not a stat() of the path: a
    // replace between the open and a path stat left the handle reading the
    // old file while it claimed the new file's identity, so it used (and
    // published) the replacement's metadata against its own bytes.
    open_identity_valid_ = detail::handle_file_version(fptr_, filename_, &open_version_);
    // A file that changed inside the validation window: bring the shared
    // caches over to the version this handle reads if the path names it.
    if (open_identity_valid_ && shared_meta_) {
        detail::sync_meta_to_version(shared_meta_, open_version_, nullptr);
    }
}

// A FITSFile may outlive the file it opened -- open_subset_reader and a reused
// handle both do -- and SharedReadMeta is shared with every other reader, whose
// handles describe the file as it is *now*. Publishing unconditionally meant a
// handle opened before an out-of-band rewrite wrote the replaced file's header
// into the slot the rewrite owns: the validator had already cleared it and
// rotated the generation, and the stale write put the old shape back, so the
// next fresh read resolved an (8, 8) shape for a (32, 32) image and returned its
// first 64 pixels with no error. Publishing only while this handle still matches
// the generation the cache names keeps the handle's own (pinned-file) answers
// and stops it corrupting everyone else's.
bool FITSFile::owns_current_generation_locked() const {
    return shared_meta_ && open_identity_valid_ && shared_meta_->has_stat &&
           shared_meta_->version == open_version_;
}

uint64_t FITSFile::consistent_generation() const {
    if (!shared_meta_) return 0;
    std::shared_lock<std::shared_mutex> lock(shared_meta_->mutex);
    return owns_current_generation_locked() ? shared_meta_->uid.load(std::memory_order_relaxed)
                                            : 0;
}

bool FITSFile::shares_current_file() const {
    if (!shared_meta_) return false;
    std::shared_lock<std::shared_mutex> lock(shared_meta_->mutex);
    return owns_current_generation_locked();
}

bool FITSFile::path_names_open_file() const {
    if (mode_ != 0 || !open_identity_valid_) return true;
    struct stat st {};
    if (::stat(filename_.c_str(), &st) != 0) return true;
    return names_open_file(st);
}

bool FITSFile::names_open_file(const struct stat& st) const {
    if (mode_ != 0 || !open_identity_valid_) return true;
    return detail::file_version_of(st) == open_version_;
}

void FITSFile::publish_image_info(
    int hdu_num, const std::tuple<int, int, std::array<LONGLONG, 9>>& info) const {
    if (!shared_meta_ || !open_identity_valid_) return;
    std::unique_lock<std::shared_mutex> lock(shared_meta_->mutex);
    if (!owns_current_generation_locked()) return;
    shared_meta_->image_info_cache[hdu_num] = info;
}

void FITSFile::publish_scale(int hdu_num, const ScaleInfo& info) const {
    if (!shared_meta_ || !open_identity_valid_) return;
    std::unique_lock<std::shared_mutex> lock(shared_meta_->mutex);
    if (!owns_current_generation_locked()) return;
    shared_meta_->scale_cache[hdu_num] = info;
}

void FITSFile::publish_compressed(int hdu_num, bool compressed) const {
    if (!shared_meta_ || !open_identity_valid_) return;
    std::unique_lock<std::shared_mutex> lock(shared_meta_->mutex);
    if (!owns_current_generation_locked()) return;
    shared_meta_->compressed_cache[hdu_num] = compressed;
}

void FITSFile::close() {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    close_raw_fd();
    const bool was_open = fptr_ != nullptr && fptr_owner_ != nullptr;
    const bool borrowed = was_open && fptr_owner_.use_count() > 1;
    // A write handle that never got an HDU: CFITSIO reports closing it as
    // an error (status 252), but no data is lost -- nothing was written.
    const bool untouched = was_open && mode_ != 0 && fptr_->Fptr != nullptr &&
        fptr_->Fptr->headend == 0 && fptr_->Fptr->datastart == -1;  // DATA_UNDEFINED (fitsio2.h)
    int flush_status = 0;
    if (borrowed) {
        // A borrower (share_fptr) defers fits_close_file, but close() must
        // still put everything written so far on disk: another process
        // reading the file after close() saw it truncated.
        fits_flush_file(fptr_, &flush_status);
    }
    fptr_ = nullptr;
    // Closes the file now, or when the last borrower (share_fptr) lets go.
    fptr_owner_.reset();
    if (!was_open || mode_ == 0 || untouched) {
        return;
    }
    // CFITSIO writes its final buffered blocks in the flush/close: a full
    // disk, quota, EIO or RLIMIT_FSIZE failure there used to be dropped, so
    // a truncated file was reported as written (and published over the
    // destination by the atomic write).
    const int failed = borrowed ? flush_status
                                : (write_close_status_ ? *write_close_status_ : 0);
    if (failed != 0) {
        char err_text[FLEN_STATUS];
        fits_get_errstatus(failed, err_text);
        throw std::runtime_error(
            "Failed to finish writing FITS file '" + filename_ + "': status=" +
            std::to_string(failed) + " msg=" + std::string(err_text) +
            " (the file is incomplete: disk full, quota or file-size limit?)");
    }
}

void FITSFile::ensure_hdu(int hdu_num, int* status) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    if (!fptr_) throw std::runtime_error("FITSFile is closed");
    int target_hdu = hdu_num + start_hdu_;
    // Ask CFITSIO where the cursor is instead of trusting current_hdu_:
    // bindings and handle-based TableReaders move it on this same fitsfile
    // (fits_get_num_hdus walks to the last HDU), so a cached value goes stale.
    int actual_hdu = 0;
    fits_get_hdu_num(fptr_, &actual_hdu);
    current_hdu_ = actual_hdu;
    if (current_hdu_ != target_hdu) {
        fits_movabs_hdu(fptr_, target_hdu, nullptr, status);
        if (*status == 0) {
            current_hdu_ = target_hdu;
        }
    }
}

void FITSFile::ensure_hdu_checked(int hdu_num, const char* what) {
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) {
        throw std::runtime_error(
            "Could not move to HDU " + std::to_string(hdu_num) + " for " + what +
            " (status " + std::to_string(status) + ")");
    }
}

const FITSFile::ScaleInfo& FITSFile::get_scale_info(int hdu_num, int bitpix) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    auto it = scale_cache_.find(hdu_num);
    if (it != scale_cache_.end()) return it->second;
    if (shared_meta_) {
        std::shared_lock<std::shared_mutex> lock(shared_meta_->mutex);
        // Only trust the shared entry while it describes the file this handle
        // opened; after an out-of-band rewrite it belongs to the new file.
        auto sit = shared_meta_->scale_cache.find(hdu_num);
        if (owns_current_generation_locked() && sit != shared_meta_->scale_cache.end()) {
            auto inserted = scale_cache_.emplace(hdu_num, sit->second);
            return inserted.first->second;
        }
    }
    ensure_hdu_checked(hdu_num, "scale lookup");
    const ScaleInfo info = detail::detect_scale_info_fast(fptr_, bitpix);
    auto inserted = scale_cache_.emplace(hdu_num, info);
    publish_scale(hdu_num, inserted.first->second);
    return inserted.first->second;
}

FITSFile::ScaleInfo FITSFile::get_scale_info_for_hdu(int hdu_num) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    const auto& info = get_image_info(hdu_num);
    return get_scale_info(hdu_num, std::get<0>(info));
}

bool FITSFile::is_compressed_image_cached(int hdu_num) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    auto it = compressed_cache_.find(hdu_num);
    if (it != compressed_cache_.end()) return it->second;
    if (shared_meta_) {
        std::shared_lock<std::shared_mutex> lock(shared_meta_->mutex);
        auto sit = shared_meta_->compressed_cache.find(hdu_num);
        if (owns_current_generation_locked() && sit != shared_meta_->compressed_cache.end()) {
            compressed_cache_[hdu_num] = sit->second;
            return sit->second;
        }
    }
    int status = 0;
    ensure_hdu_checked(hdu_num, "compression check");
    int is_compressed = fits_is_compressed_image(fptr_, &status);
    bool result = (status == 0 && is_compressed);
    compressed_cache_[hdu_num] = result;
    publish_compressed(hdu_num, result);
    return result;
}

const std::tuple<int, int, std::array<LONGLONG, 9>>& FITSFile::get_image_info(int hdu_num) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    auto it = image_info_cache_.find(hdu_num);
    if (it != image_info_cache_.end()) return it->second;
    if (shared_meta_) {
        std::shared_lock<std::shared_mutex> lock(shared_meta_->mutex);
        auto sit = shared_meta_->image_info_cache.find(hdu_num);
        if (owns_current_generation_locked() && sit != shared_meta_->image_info_cache.end()) {
            auto inserted = image_info_cache_.emplace(hdu_num, sit->second);
            return inserted.first->second;
        }
    }
    int status = 0;
    ensure_hdu_checked(hdu_num, "image info lookup");
    int bitpix = 0;
    int naxis = 0;
    std::array<LONGLONG, 9> naxes_ll{};
    naxes_ll.fill(0);
    detail::read_image_params_9d(fptr_, &bitpix, &naxis, naxes_ll, &status);
    if (status != 0) throw std::runtime_error("Could not read image parameters");
    auto inserted = image_info_cache_.emplace(hdu_num, std::make_tuple(bitpix, naxis, naxes_ll));
    publish_image_info(hdu_num, inserted.first->second);
    return inserted.first->second;
}

native::Tensor FITSFile::read_tensor(int hdu_num, bool use_mmap) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    int bitpix = 0, naxis = 0;
    std::array<LONGLONG, 9> naxes_ll{};
    naxes_ll.fill(0);
    // Direct paramll (skip shared_meta locks) — local FITSFile caches die with
    // the one-shot wrapper anyway.
    detail::read_image_params_9d(fptr_, &bitpix, &naxis, naxes_ll, &status);
    if (status != 0) throw std::runtime_error("Could not read image parameters");
    if (naxis == 0) {
        native::ScalarType dtype;
        switch (bitpix) {
            case BYTE_IMG:   dtype = native::kUInt8; break;
            case SHORT_IMG:  dtype = native::kInt16; break;
            case LONG_IMG:   dtype = native::kInt32; break;
            case LONGLONG_IMG: dtype = native::kInt64; break;
            case FLOAT_IMG:  dtype = native::kFloat32; break;
            case DOUBLE_IMG: dtype = native::kFloat64; break;
            default:         dtype = native::kUInt8; break;
        }
        return native::empty({0}, native::TensorOptions().dtype(dtype));
    }
    detail::ResolvedFITSMeta meta;
    meta.bitpix = bitpix;
    meta.naxis = naxis;
    meta.naxes_ll = naxes_ll;

    // Float/double: thin CFITSIO→tensor, without the scale and compression
    // probes a data loader's small stamps would feel. From 2 MiB up, with
    // more than one thread, an uncompressed, unscaled image takes the raw
    // pread below instead, in pieces on the core pool. (On one thread
    // CFITSIO's read and swap were 7-14% faster than one pread and a swap
    // on macOS; a scaled image stays float32 through CFITSIO.)
    const bool float_like = (bitpix == FLOAT_IMG || bitpix == DOUBLE_IMG);
    auto read_float_thin = [&] {
        meta.scaled = false;
        meta.bscale = 1.0;
        meta.bzero = 0.0;
        meta.compressed = false;
        return detail::read_tensor_canonical(
            fptr_, filename_, meta, /*use_mmap=*/false, /*raw_fd=*/-1, /*use_chunking=*/false);
    };
    if (float_like) {
        const size_t nbytes = static_cast<size_t>(detail::checked_nelements_product(naxes_ll.data(), naxis)) *
                              (bitpix == FLOAT_IMG ? sizeof(float) : sizeof(double));
        if (nbytes < core::kParallelReadBytes || core::available_threads() <= 1 ||
            is_compressed_image_cached(hdu_num) || detail::float_image_has_scale(fptr_)) {
            return read_float_thin();
        }
    }

    image_info_cache_[hdu_num] = std::make_tuple(bitpix, naxis, naxes_ll);
    publish_image_info(hdu_num, image_info_cache_[hdu_num]);

    const auto& scale_info = get_scale_info(hdu_num, bitpix);
    meta.scaled = scale_info.scaled;
    meta.bscale = scale_info.bscale;
    meta.bzero = scale_info.bzero;
    meta.blank = scale_info.blank;
    meta.compressed = is_compressed_image_cached(hdu_num);

    // Raw pread/mmap go through this read-only handle's own descriptor when
    // it has one: that is the file the geometry above came from, whatever has
    // happened to the path since. (A write handle may hold blocks CFITSIO has
    // not flushed; it reads through CFITSIO.)
    std::shared_ptr<detail::RawFdHolder> fd_holder;
    int fd = -1;
    if (mode_ == 0 && !meta.compressed && !has_cfitsio_extended_filename_syntax(filename_)) {
        fd = detail::handle_file_descriptor(fptr_);
    }
    if (fd < 0 && !meta.compressed && shared_meta_) {
        // Hold the refcounted fd for the duration of the canonical read so an
        // invalidation cannot close it underneath pread/mmap.
        fd_holder = detail::get_shared_raw_fd(shared_meta_, filename_);
        // The shared fd follows the path, so after an out-of-band replace it
        // is the new file. A handle still pinned to the old file must read
        // through its own CFITSIO handle instead (fd = -1), or it returns
        // the new file's bytes at the old data offset.
        if (!shares_current_file()) {
            fd_holder.reset();
        }
        fd = fd_holder ? fd_holder->fd : -1;
    }
    return detail::read_tensor_canonical(fptr_, filename_, meta, use_mmap, fd, /*use_chunking=*/false);
}

namespace {

// Parallel tile reads open sibling handles on the file; they must read the
// version this handle opened, not whatever its descriptor shows now (an
// in-place rewrite keeps the inode). Write handles and handles without a
// recorded version keep the default opener.
detail::SiblingOpener sibling_opener_for(const FITSFile& file) {
    detail::FileVersion opened;
    if (!file.open_version(&opened)) return {};
    return [opened](fitsfile* primary) { return detail::open_sibling_handle(primary, opened); };
}

std::string normalize_hdu_name_key(const std::string& s) {
    size_t i = 0;
    size_t j = s.size();
    while (i < j && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    while (j > i && std::isspace(static_cast<unsigned char>(s[j - 1]))) --j;
    std::string out = s.substr(i, j - i);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return out;
}

}  // namespace

int FITSFile::resolve_hdu_name(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    if (!fptr_) throw std::runtime_error("FITSFile is closed");
    if (name.empty()) throw std::runtime_error("HDU name cannot be empty");
    // Same key and same answer as resolve_hdu_name_cached(path, name); an
    // extended-syntax name never uses the cache there either.
    const std::string key = normalize_hdu_name_key(name);
    uint64_t generation = 0;
    if (shared_meta_ && mode_ == 0 && !has_cfitsio_extended_filename_syntax(filename_)) {
        std::shared_lock<std::shared_mutex> meta_lock(shared_meta_->mutex);
        if (owns_current_generation_locked()) {
            auto it = shared_meta_->hdu_name_cache.find(key);
            if (it != shared_meta_->hdu_name_cache.end()) return it->second;
            generation = shared_meta_->uid.load(std::memory_order_relaxed);
        }
    }
    int status = 0;
    fits_movnam_hdu(fptr_, ANY_HDU, const_cast<char*>(name.c_str()), 0, &status);
    if (status != 0) {
        char err_text[FLEN_STATUS];
        fits_get_errstatus(status, err_text);
        throw std::runtime_error(
            "Could not resolve HDU name '" + name + "': " + std::string(err_text));
    }
    int current = 0;
    fits_get_hdu_num(fptr_, &current);
    current_hdu_ = current;
    // Counted from the HDU the open landed on (the filter's for "f.fits[1]"),
    // as ensure_hdu counts.
    const int resolved = current - start_hdu_;
    if (generation != 0) {
        std::unique_lock<std::shared_mutex> meta_lock(shared_meta_->mutex);
        if (owns_current_generation_locked() &&
            shared_meta_->uid.load(std::memory_order_relaxed) == generation) {
            shared_meta_->hdu_name_cache[key] = resolved;
        }
    }
    return resolved;
}

native::Tensor FITSFile::read_image_raw(int hdu_num, bool use_mmap) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    const bool want_mmap = use_mmap;
    int bitpix = 0, naxis = 0;
    std::array<LONGLONG, 9> naxes_ll{};
    {
        const auto& info = get_image_info(hdu_num);
        bitpix = std::get<0>(info);
        naxis = std::get<1>(info);
        naxes_ll = std::get<2>(info);
    }
    if (naxis == 0) {
        native::ScalarType dtype;
        switch (bitpix) {
            case BYTE_IMG:   dtype = native::kUInt8; break;
            case SHORT_IMG:  dtype = native::kInt16; break;
            case LONG_IMG:   dtype = native::kInt32; break;
            case LONGLONG_IMG: dtype = native::kInt64; break;
            case FLOAT_IMG:  dtype = native::kFloat32; break;
            case DOUBLE_IMG: dtype = native::kFloat64; break;
            default:         dtype = native::kUInt8; break;
        }
        return native::empty({0}, native::TensorOptions().dtype(dtype));
    }
    native::ScalarType dtype;
    int datatype;
    switch (bitpix) {
        case BYTE_IMG:     dtype = native::kUInt8;  datatype = TBYTE;      break;
        case SHORT_IMG:    dtype = native::kInt16;  datatype = TSHORT;     break;
        case LONG_IMG:     dtype = native::kInt32;  datatype = TINT;       break;
        case LONGLONG_IMG: dtype = native::kInt64;  datatype = TLONGLONG;  break;
        case FLOAT_IMG:    dtype = native::kFloat32; datatype = TFLOAT;     break;
        case DOUBLE_IMG:   dtype = native::kFloat64; datatype = TDOUBLE;    break;
        default: throw std::runtime_error("Unsupported BITPIX");
    }
    LONGLONG nelements = 0;
    if (naxis > 0) {
        nelements = torchfits::detail::checked_nelements_product(naxes_ll.data(), naxis);
        torchfits::detail::ensure_image_data_within_file(fptr_, bitpix, nelements);
    }
    int64_t torch_shape[9];
    for (int i = 0; i < naxis; ++i) torch_shape[i] = static_cast<int64_t>(naxes_ll[naxis - 1 - i]);
    auto tensor = native::empty(torch_shape, static_cast<size_t>(naxis), native::TensorOptions().dtype(dtype));
    const bool compressed = is_compressed_image_cached(hdu_num);
    if (want_mmap && !compressed && bitpix == BYTE_IMG) {
        if (!has_cfitsio_extended_filename_syntax(filename_)) {
            LONGLONG headstart = 0, data_offset = 0, dataend = 0;
            status = 0;
            fits_get_hduaddrll(fptr_, &headstart, &data_offset, &dataend, &status);
            if (status == 0 && data_offset > 0) {
                const size_t nbytes = static_cast<size_t>(nelements);
                if (nbytes > 0) {
                    const size_t end_off = static_cast<size_t>(data_offset) + nbytes;
                    // Read the file this handle opened (the one the geometry
                    // above came from): its own descriptor, else the one
                    // opened by name only while the name still names that
                    // file -- after an out-of-band replace it is another.
                    int fd = mode_ == 0 ? detail::handle_file_descriptor(fptr_) : -1;
                    struct stat fd_sb {};
                    if (fd < 0 && ensure_raw_fd(end_off) && fstat(raw_fd_, &fd_sb) == 0 &&
                        names_open_file(fd_sb)) {
                        fd = raw_fd_;
                    }
                    if (fd >= 0 && (fstat(fd, &fd_sb) != 0 ||
                                    static_cast<size_t>(fd_sb.st_size) < end_off)) {
                        fd = -1;
                    }
                    if (fd >= 0) {
                        uint8_t* dst = static_cast<uint8_t*>(tensor.data_ptr());
                        size_t remaining = nbytes;
                        off_t off = static_cast<off_t>(data_offset);
                        bool ok = true;
                        while (remaining > 0) {
                            ssize_t got = ::pread(fd, dst, remaining, off);
                            if (got < 0) { if (errno == EINTR) continue; ok = false; break; }
                            if (got == 0) { ok = false; break; }
                            dst += static_cast<size_t>(got);
                            off += static_cast<off_t>(got);
                            remaining -= static_cast<size_t>(got);
                        }
                        if (ok) return tensor;
                        // pread failed mid-loop: mmap only the page-aligned range
                        // covering [data_offset, data_offset+nbytes), not the whole
                        // file — a whole-file map can OOM on huge files with a small HDU.
                        // Re-stat first: the file may have been truncated since the
                        // handle opened; mapping beyond EOF SIGBUSes on first touch.
                        struct stat fresh_sb {};
                        if (fstat(fd, &fresh_sb) == 0 &&
                            static_cast<size_t>(fresh_sb.st_size) >= end_off) {
                            static const long kPageSize = sysconf(_SC_PAGESIZE);
                            const off_t page_mask = kPageSize > 0 ? static_cast<off_t>(kPageSize - 1) : 0;
                            const off_t map_page_offset = static_cast<off_t>(data_offset) & ~page_mask;
                            const size_t map_len = nbytes + static_cast<size_t>(
                                static_cast<off_t>(data_offset) - map_page_offset);
                            void* map_ptr = mmap(nullptr, map_len, PROT_READ, MAP_SHARED,
                                                 fd, map_page_offset);
                            if (map_ptr != MAP_FAILED) {
                                const uint8_t* src = static_cast<const uint8_t*>(map_ptr) +
                                    (static_cast<off_t>(data_offset) - map_page_offset);
                                std::memcpy(tensor.data_ptr(), src, nbytes);
                                munmap(map_ptr, map_len);
                                return tensor;
                            }
                        }
                        // Fall through to the CFITSIO path, which reports a clean error.
                    }
                }
            } else { status = 0; }
        }
    }
    BScaleGuard guard(fptr_);
    int key_status = 0;
    fits_read_key(fptr_, TDOUBLE, "BSCALE", &guard.bscale, nullptr, &key_status);
    if (key_status != 0 && key_status != KEY_NO_EXIST) {
        char err_text[31];
        fits_get_errstatus(key_status, err_text);
        throw std::runtime_error("Error reading BSCALE: status=" + std::to_string(key_status) +
                                 " msg=" + std::string(err_text));
    }
    key_status = 0;
    fits_read_key(fptr_, TDOUBLE, "BZERO", &guard.bzero, nullptr, &key_status);
    if (key_status != 0 && key_status != KEY_NO_EXIST) {
        char err_text[31];
        fits_get_errstatus(key_status, err_text);
        throw std::runtime_error("Error reading BZERO: status=" + std::to_string(key_status) +
                                 " msg=" + std::string(err_text));
    }
    status = 0;
    fits_set_bscale(fptr_, 1.0, 0.0, &status);
    if (status != 0) {
        char err_text[31];
        fits_get_errstatus(status, err_text);
        throw std::runtime_error("Error disabling scaling for raw read: status=" +
                                 std::to_string(status) + " msg=" + std::string(err_text));
    }
    guard.active = true;
    const detail::SiblingOpener siblings = sibling_opener_for(*this);
    detail::read_float_image_pixels(
        fptr_, bitpix, datatype, tensor.data_ptr(), nelements,
        [&](void* nulval, void* out, int* st) {
            int anynul = 0;
            detail::read_image_pixels(fptr_, datatype, 1, nelements, nulval, out, &anynul, st,
                                      siblings);
        },
        &status);
    if (status != 0) {
        throw std::runtime_error("Error reading image data: " + detail::image_read_status(status, fptr_));
    }
    return tensor;
}

// CFITSIO's low-level byte writer (fitsio2.h, which this file does not
// include for its macro namespace); ffmbyt is public in fitsio.h.
extern "C" int ffpbyt(fitsfile* fptr, LONGLONG nbytes, void* buffer, int* status);

namespace {

constexpr int kCfitsioIgnoreEof = 1;  // IGNORE_EOF (fitsio2.h)

// How write_image stores one tensor dtype.
struct ImageWriteType {
    int bitpix = FLOAT_IMG;
    int datatype = TFLOAT;  // fits_write_img type (CFITSIO path only)
    int elem_size = 4;      // bytes per stored value
    bool raw = true;        // stored by write_image_data_be, not fits_write_img
    bool flip_sign = false; // unsigned: stored as signed, offset by BZERO
    const char* bzero = nullptr;  // the BZERO card an unsigned payload needs
};

ImageWriteType image_write_type(const nb::dlpack::dtype& dt) {
    using C = nb::dlpack::dtype_code;
    auto is = [&](C code, int bits) { return dt.code == (uint8_t)code && dt.bits == bits; };
    if (is(C::UInt, 8)) return {BYTE_IMG, TBYTE, 1, true, false, nullptr};
    // int8 keeps CFITSIO's SBYTE_IMG conversion (it writes BZERO = -128).
    if (is(C::Int, 8)) return {SBYTE_IMG, TSBYTE, 1, false, false, "-128"};
    if (is(C::Int, 16)) return {SHORT_IMG, TSHORT, 2, true, false, nullptr};
    if (is(C::UInt, 16)) return {SHORT_IMG, TSHORT, 2, true, true, "32768"};
    if (is(C::Int, 32)) return {LONG_IMG, TINT, 4, true, false, nullptr};
    if (is(C::UInt, 32)) return {LONG_IMG, TINT, 4, true, true, "2147483648"};
    if (is(C::Int, 64)) return {LONGLONG_IMG, TLONGLONG, 8, true, false, nullptr};
    if (is(C::UInt, 64)) return {LONGLONG_IMG, TLONGLONG, 8, true, true, "9223372036854775808"};
    if (is(C::Float, 32)) return {FLOAT_IMG, TFLOAT, 4, true, false, nullptr};
    if (is(C::Float, 64)) return {DOUBLE_IMG, TDOUBLE, 8, true, false, nullptr};
    throw std::runtime_error("Unsupported tensor dtype");
}

// An unsigned (or int8) payload is stored offset by BZERO (FITS 4.0 §5.3).
// The cards name the offset the pixels were stored with, after the caller's
// own cards (a card already there keeps its place): a caller BZERO = 0 on a
// uint16 image left the codes shifted under BZERO = 0, so [0, 1, 32768,
// 65535] read back as [-32768, -32767, 0, 32767].
void ensure_unsigned_offset_cards(fitsfile* fptr, const ImageWriteType& t, int* status) {
    if (t.bzero == nullptr || *status > 0) return;
    double one = 1.0;
    fits_update_key(fptr, TDOUBLE, "BSCALE", &one, nullptr, status);
    // The exact integer spelling, as the Python writer and FITS 4.0 give it.
    char card[FLEN_CARD];
    std::snprintf(card, sizeof(card), "BZERO   = %20s", t.bzero);
    fits_update_card(fptr, "BZERO", card, status);
}

// Write `nelem` host-order values as the big-endian data unit of the current
// image HDU, starting at its first byte. These are the CFITSIO primitives
// fits_write_img ends in (ffmbyt + ffpbyt, which keep CFITSIO's file size,
// buffers and fill bookkeeping), but fed record-aligned ~1 MiB chunks swapped
// with SIMD instead of 28.8 kB chunks memcpy'd into a scratch buffer and
// swapped by a scalar loop; 8-bit data goes straight from the caller's
// buffer. BSCALE/BZERO never apply: the bytes are the stored values. Runs
// without the GIL; the data unit must not have been written yet.
void write_image_data_be(fitsfile* fptr, const void* data, LONGLONG nelem,
                         const ImageWriteType& t, int* status) {
    LONGLONG headstart = 0, datastart = 0, dataend = 0;
    if (fits_get_hduaddrll(fptr, &headstart, &datastart, &dataend, status) > 0) return;
    const LONGLONG total = nelem * t.elem_size;
    if (total == 0) return;
    if (ffmbyt(fptr, datastart, kCfitsioIgnoreEof, status) > 0) return;
    const auto* src = static_cast<const uint8_t*>(data);
    if (t.elem_size == 1 && !t.flip_sign) {
        ffpbyt(fptr, total, const_cast<uint8_t*>(src), status);
        return;
    }
    // 364 FITS records: every chunk starts on a record boundary, so ffpbyt
    // writes all but its last record with one write() call.
    constexpr LONGLONG kChunk = 2880LL * 364;
    std::vector<uint8_t> chunk(static_cast<size_t>(std::min(total, kChunk)));
    for (LONGLONG off = 0; off < total && *status <= 0; off += kChunk) {
        const LONGLONG nbytes = std::min(kChunk, total - off);
        const size_t n = static_cast<size_t>(nbytes / t.elem_size);
        uint8_t* out = chunk.data();
        switch (t.elem_size) {
            case 1: std::memcpy(out, src + off, n); break;
            case 2: internal::bswap16_copy(src + off, out, n); break;
            case 4: internal::bswap32_copy(src + off, out, n); break;
            default: internal::bswap64_copy(src + off, out, n); break;
        }
        if (t.flip_sign) {
            // value - 2**(bits-1) == value ^ sign bit: the big-endian high byte.
            for (size_t i = 0; i < n; ++i) out[i * static_cast<size_t>(t.elem_size)] ^= 0x80;
        }
        ffpbyt(fptr, nbytes, out, status);
    }
}

void throw_image_status(const char* what, int status) {
    char err_text[FLEN_STATUS];
    fits_get_errstatus(status, err_text);
    throw std::runtime_error(std::string(what) + ": status=" + std::to_string(status) +
                             " msg=" + std::string(err_text));
}

}  // namespace

bool FITSFile::write_image(nb::ndarray<> tensor) {
    write_image_hdu(tensor, nb::handle(), nb::handle(), false);
    return true;
}

void FITSFile::write_image_hdu(nb::ndarray<> tensor, nb::handle header_obj,
                               nb::handle cards_obj, bool checksum) {
    // Called with the GIL held (the binding, write_hdus). The dtype, shape and
    // header cards are read with it; creating the HDU, packing a strided view
    // and writing the pixels touch no Python object -- `tensor` keeps the
    // payload alive -- so they run without the GIL.
    auto lock = lock_io_holding_gil();
    // Keeps the fitsfile alive even if Python code closes this handle while
    // the write runs (see require_open_for_write).
    auto keep_open = require_open_for_write();
    fitsfile* fptr = keep_open.get();
    torchfits::internal::require_cpu_ndarray(tensor, "image data");
    int status = 0;
    int naxis = tensor.ndim();
    std::vector<long> naxes(naxis);
    for (int i = 0; i < naxis; ++i) naxes[i] = tensor.shape(i);
    std::reverse(naxes.begin(), naxes.end());
    const ImageWriteType wt = image_write_type(tensor.dtype());
    long nelements = static_cast<long>(
        torchfits::detail::checked_nelements_product(naxes));
    {
        nb::gil_scoped_release release;
        fits_create_img(fptr, wt.bitpix, naxis, naxes.data(), &status);
    }
    if (status != 0) throw_image_status("Error creating image", status);
    auto write_data = [&]() {
        nb::gil_scoped_release release;
        std::vector<uint8_t> contig_buf;
        void* data_ptr = torchfits::internal::ensure_c_contiguous_ndarray(
            tensor, nelements, contig_buf);
        if (wt.raw) {
            // The checksum cards go into reserved space, so stamping them
            // after the data never moves the data unit.
            if (checksum) ffhdef(fptr, 2, &status);
            write_image_data_be(fptr, data_ptr, nelements, wt, &status);
        } else {
            fits_write_img(fptr, wt.datatype, 1, nelements, data_ptr, &status);
        }
    };
    if (!wt.raw) {
        // fits_write_img applies BSCALE/BZERO from the header it parses at the
        // first data write: write the pixels before the caller's cards.
        write_data();
        if (status != 0) throw_image_status("Error writing image", status);
    }
    // Header cards before the raw data: the header then never outgrows its
    // blocks after the data is down (which made CFITSIO shift the whole data
    // unit), and the raw writer ignores BSCALE/BZERO anyway.
    (void)require_open_for_write();
    if (header_obj.is_valid() && !header_obj.is_none()) {
        write_image_header_mapping(fptr, header_obj);
    }
    if (cards_obj.is_valid() && !cards_obj.is_none()) {
        write_header_card_list(fptr, cards_obj);
    }
    ensure_unsigned_offset_cards(fptr, wt, &status);
    if (status != 0) throw_image_status("Error writing image header", status);
    if (wt.raw) {
        write_data();
        if (status != 0) throw_image_status("Error writing image", status);
    }
    if (checksum) {
        nb::gil_scoped_release release;
        ffpcks(fptr, &status);
        if (status != 0) throw_image_status("Failed to write FITS checksums", status);
    }
}

std::vector<std::tuple<std::string, std::string, std::string>> FITSFile::get_header(int hdu_num) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    return core::header_cards(fptr_);
}

std::vector<long> FITSFile::get_shape(int hdu_num) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    return core::image_shape(fptr_);
}

int FITSFile::get_dtype(int hdu_num) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    return core::image_bitpix(fptr_);
}

native::Tensor FITSFile::read_subset(int hdu_num, long x1, long y1, long x2, long y2) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    int bitpix = 0, naxis = 0;
    long naxes[9] = {0};
    {
        const auto& info = get_image_info(hdu_num);
        bitpix = std::get<0>(info);
        naxis = std::get<1>(info);
        const auto& naxes_ll = std::get<2>(info);
        for (int i = 0; i < 9; ++i) {
            if (naxes_ll[i] < 0 || static_cast<unsigned long long>(naxes_ll[i]) >
                static_cast<unsigned long long>(std::numeric_limits<long>::max())) {
                throw std::runtime_error("FITS axis length out of range for subset read");
            }
            naxes[i] = static_cast<long>(naxes_ll[i]);
        }
    }
    if (naxis < 2) throw std::runtime_error("Subset reading requires at least 2D image");
    {
        std::vector<long> dims(naxes, naxes + naxis);
        detail::ensure_image_data_within_file(
            fptr_, bitpix, detail::checked_nelements_product(dims));
    }
    long max_x = naxes[0], max_y = naxes[1];
    if (x1 < 0) x1 = 0; if (y1 < 0) y1 = 0;
    if (x2 > max_x) x2 = max_x; if (y2 > max_y) y2 = max_y;
    const auto& scale_info = get_scale_info(hdu_num, bitpix);
    bool scaled = scale_info.scaled;
    native::ScalarType dtype;
    int datatype;
    // Mirror the dtype conventions of read_tensor_canonical: BZERO=32768 /
    // 2^31 / -128 are unsigned/signed integer conventions, not float scale.
    const auto convention = detail::integer_convention(bitpix, scale_info);
    using detail::IntConvention;
    if (convention == IntConvention::SignedByte) { dtype = native::kInt8;  datatype = TSBYTE; }
    else if (convention == IntConvention::UInt16) { dtype = native::kUInt16; datatype = TUSHORT; }
    else if (convention == IntConvention::UInt32) { dtype = native::kUInt32; datatype = TUINT; }
    else if (convention == IntConvention::UInt64) { dtype = native::kUInt64; datatype = TULONGLONG; }
    else if (scaled && (bitpix == BYTE_IMG || bitpix == SHORT_IMG)) {
        dtype = native::kFloat32; datatype = TFLOAT;
    } else if (scaled) { dtype = native::kFloat64; datatype = TDOUBLE; }
    else {
        switch (bitpix) {
            case BYTE_IMG:     dtype = native::kUInt8;  datatype = TBYTE;      break;
            case SHORT_IMG:    dtype = native::kInt16;  datatype = TSHORT;     break;
            case LONG_IMG:    dtype = native::kInt32;  datatype = TINT;       break;
            case LONGLONG_IMG: dtype = native::kInt64;  datatype = TLONGLONG;  break;
            case FLOAT_IMG:    dtype = native::kFloat32; datatype = TFLOAT;     break;
            case DOUBLE_IMG:   dtype = native::kFloat64; datatype = TDOUBLE;    break;
            default: throw std::runtime_error("Unsupported BITPIX");
        }
    }
    if (x2 <= x1 || y2 <= y1) {
        // Preserve whichever of width/height is non-degenerate instead of
        // collapsing both to 0: e.g. a zero-width, full-height box should
        // report shape (..., height, 0), not (..., 0, 0).
        long empty_width = x2 > x1 ? x2 - x1 : 0;
        long empty_height = y2 > y1 ? y2 - y1 : 0;
        std::vector<int64_t> empty_shape;
        for (int i = naxis - 1; i >= 2; --i) empty_shape.push_back(naxes[i]);
        empty_shape.push_back(empty_height);
        empty_shape.push_back(empty_width);
        return native::empty(empty_shape, native::TensorOptions().dtype(dtype));
    }
    long width = x2 - x1, height = y2 - y1;
    std::vector<int64_t> shape;
    for (int i = naxis - 1; i >= 2; --i) shape.push_back(naxes[i]);
    shape.push_back(height);
    shape.push_back(width);
    auto tensor = native::empty(shape, native::TensorOptions().dtype(dtype));
    std::vector<long> fpixel(naxis, 1), lpixel(naxis, 1);
    fpixel[0] = x1 + 1; fpixel[1] = y1 + 1;
    lpixel[0] = x2; lpixel[1] = y2;
    for (int i = 2; i < naxis; ++i) {
        lpixel[i] = naxes[i];
    }
    const detail::SiblingOpener siblings = sibling_opener_for(*this);
    detail::read_float_image_pixels(
        fptr_, bitpix, datatype, tensor.data_ptr(), tensor.numel(),
        [&](void* nulval, void* out, int* st) {
            int anynul = 0;
            detail::read_image_subset(fptr_, datatype, naxis, fpixel.data(), lpixel.data(),
                                      nulval, out, &anynul, st, siblings);
        },
        &status);
    if (status != 0) {
        throw std::runtime_error("Error reading subset: " + detail::image_read_status(status, fptr_));
    }
    return tensor;
}

int FITSFile::get_num_hdus() {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    if (!fptr_) throw std::runtime_error("FITSFile is closed");
    int status = 0, nhdus = 0;
    fits_get_num_hdus(fptr_, &nhdus, &status);
    if (status != 0) throw std::runtime_error("Could not read number of HDUs");
    return nhdus;
}

std::string FITSFile::get_hdu_type(int hdu_num) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    return core::hdu_type_name(fptr_);
}

namespace {

// An HDU payload's attribute (objects) or key (dicts), or an invalid handle.
nb::object hdu_field(nb::handle hdu_obj, const char* name) {
    if (nb::hasattr(hdu_obj, name)) return hdu_obj.attr(name);
    if (nb::isinstance<nb::dict>(hdu_obj)) {
        nb::dict d = nb::cast<nb::dict>(hdu_obj);
        if (d.contains(name)) return d[name];
    }
    return nb::object();
}

}  // namespace

void write_image_header_mapping(fitsfile* fptr, nb::handle header_obj) {
    nb::dict header = nb::cast<nb::dict>(header_obj);
    for (auto item : header) {
        std::string key = nb::cast<std::string>(item.first);
        key = detail::sanitize_fits_key(key);
        std::string key_upper = key;
        std::transform(key_upper.begin(), key_upper.end(), key_upper.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        if (key_upper == "END" || key_upper == "SIMPLE" || key_upper == "XTENSION" ||
            key_upper == "BITPIX" || key_upper == "NAXIS" || key_upper == "EXTEND" ||
            key_upper == "PCOUNT" || key_upper == "GCOUNT" || key_upper == "TFIELDS" ||
            key_upper == "THEAP" || detail::is_indexed_header_key(key_upper, "NAXIS")) continue;
        int key_status = 0;
        update_header_value(fptr, key, item.second, nullptr, &key_status);
        if (key_status != 0) {
            throw std::runtime_error("Failed to write FITS header keyword: " + key);
        }
    }
}

bool FITSFile::write_hdus(nb::list hdus, bool /*overwrite*/) {
    return write_hdu_list(hdus, false);
}

bool FITSFile::write_hdu_list(nb::list hdus, bool checksum) {
    auto lock = lock_io_holding_gil();
    auto keep_open = require_open_for_write();
    fitsfile* fptr = keep_open.get();
    validate_hdu_list_headers(hdus);
    // `_cards` (optional, either payload form): the HDU's full card list,
    // HISTORY/COMMENT included, written after the `header` mapping in this
    // same handle -- what write_hdu_header_cards did in a second open.
    auto stamp_checksum = [&]() {
        if (!checksum) return;
        nb::gil_scoped_release release;
        int status = 0;
        ffpcks(fptr, &status);
        if (status != 0) throw std::runtime_error("Failed to write FITS checksums");
    };
    for (auto handle : hdus) {
        // Python code run for the previous HDU (to_tensor(), header values,
        // a finalizer) may have closed this handle on this very thread.
        (void)require_open_for_write();
        nb::object hdu_obj = nb::cast<nb::object>(handle);
        if (nb::hasattr(hdu_obj, "_raw_data")) {
            // A boolean column's logical nulls come as their own mapping.
            nb::dict data_dict = fold_logical_nulls(nb::cast<nb::dict>(hdu_obj.attr("_raw_data")),
                                                    hdu_field(hdu_obj, "_logical_nulls"));
            nb::dict header_dict;
            if (nb::hasattr(hdu_obj, "header"))
                header_dict = nb::cast<nb::dict>(hdu_obj.attr("header"));
            nb::object schema_obj = nb::none();
            if (nb::hasattr(hdu_obj, "_schema")) {
                schema_obj = hdu_obj.attr("_schema");
                if (schema_obj.is_none()) schema_obj = nb::none();
            }
            nb::object cards_obj = hdu_field(hdu_obj, "_cards");
            (void)require_open_for_write();
            // Converts the columns with the GIL, writes them without it.
            write_table_hdu(fptr, data_dict, header_dict, schema_obj, false, true);
            if (cards_obj.is_valid() && !cards_obj.is_none()) {
                (void)require_open_for_write();
                write_header_card_list(fptr, cards_obj);
            }
            stamp_checksum();
            continue;
        }
        nb::object data_obj;
        bool has_data = false;
        if (nb::hasattr(hdu_obj, "to_tensor")) {
            data_obj = hdu_obj.attr("to_tensor")();
            has_data = true;
        }
        if (!has_data && nb::hasattr(hdu_obj, "data")) {
            data_obj = hdu_obj.attr("data"); has_data = true;
        } else if (!has_data && nb::isinstance<nb::dict>(hdu_obj)) {
            nb::dict d = nb::cast<nb::dict>(hdu_obj);
            if (d.contains("data")) { data_obj = d["data"]; has_data = true; }
        }
        nb::object header_obj = hdu_field(hdu_obj, "header");
        nb::object cards_obj = hdu_field(hdu_obj, "_cards");
        if (has_data) {
            nb::ndarray<> tensor = nb::cast<nb::ndarray<>>(data_obj);
            // Re-checks the handle itself; writes the header cards, the data
            // and the checksum.
            write_image_hdu(tensor, header_obj, cards_obj, checksum);
            continue;
        }
        (void)require_open_for_write();
        int status = 0;
        long naxes[1] = {0};
        fits_create_img(fptr, BYTE_IMG, 0, naxes, &status);
        if (status != 0) throw std::runtime_error("Failed to create empty image HDU");
        if (header_obj.is_valid() && !header_obj.is_none()) {
            write_image_header_mapping(fptr, header_obj);
        }
        if (cards_obj.is_valid() && !cards_obj.is_none()) {
            write_header_card_list(fptr, cards_obj);
        }
        stamp_checksum();
    }
    (void)require_open_for_write();
    return true;
}

namespace {

// Keys a compressed image's header mapping never sets: CFITSIO writes the
// structural, checksum and Z* (compression) cards itself.
bool skip_compressed_header_key(const std::string& key_upper) {
    if (key_upper == "END" || key_upper == "SIMPLE" || key_upper == "XTENSION" ||
        key_upper == "BITPIX" || key_upper == "NAXIS" || key_upper == "EXTEND" ||
        key_upper == "PCOUNT" || key_upper == "GCOUNT" || key_upper == "TFIELDS" ||
        key_upper == "THEAP" || key_upper == "DATASUM" || key_upper == "CHECKSUM" ||
        key_upper == "ZIMAGE" || key_upper == "ZCMPTYPE" || key_upper == "ZBITPIX" ||
        key_upper == "ZNAXIS" || key_upper == "ZPCOUNT" || key_upper == "ZGCOUNT" ||
        key_upper == "ZHECKSUM" || key_upper == "ZDATASUM" ||
        detail::is_indexed_header_key(key_upper, "NAXIS"))
        return true;
    return detail::is_indexed_header_key(key_upper, "ZNAXIS") ||
           detail::is_indexed_header_key(key_upper, "ZTILE") ||
           detail::is_indexed_header_key(key_upper, "ZNAME") ||
           detail::is_indexed_header_key(key_upper, "ZVAL");
}

// Write a compressed image HDU's header mapping (needs the GIL).
void write_compressed_header_mapping(fitsfile* fptr, nb::handle header_obj) {
    if (!header_obj.is_valid() || header_obj.is_none()) return;
    nb::dict header = nb::cast<nb::dict>(header_obj);
    for (auto item : header) {
        std::string key = nb::cast<std::string>(item.first);
        key = detail::sanitize_fits_key(key);
        std::string key_upper = key;
        std::transform(key_upper.begin(), key_upper.end(), key_upper.begin(),
                       [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        if (skip_compressed_header_key(key_upper)) continue;
        int key_status = 0;
        update_header_value(fptr, key, item.second, nullptr, &key_status);
        if (key_status != 0) {
            throw std::runtime_error("Failed to write FITS header keyword: " + key);
        }
    }
}

// Per-HDU options the Python layer validated and resolved (write(tile_shape=,
// quantize_*=, dither_seed=)); absent keys keep the defaults.
struct ImageCompressionRequest {
    std::vector<long> tile;  // FITS axis order; empty: the default tile
    bool has_qlevel = false;
    float qlevel = 0.0f;
    int quantize_method = 0;  // 0 = CFITSIO default (SUBTRACTIVE_DITHER_1)
    int dither_seed = 0;      // 0 = CFITSIO picks one from the clock
};

ImageCompressionRequest parse_image_compression(nb::handle opts_obj, int naxis) {
    ImageCompressionRequest req;
    if (!opts_obj.is_valid() || opts_obj.is_none()) return req;
    nb::dict opts = nb::cast<nb::dict>(opts_obj);
    if (opts.contains("tile_dims")) {
        req.tile = nb::cast<std::vector<long>>(opts["tile_dims"]);
        if (req.tile.size() != static_cast<size_t>(naxis))
            throw std::runtime_error("tile_dims must have one entry per image axis");
        for (long t : req.tile)
            if (t <= 0) throw std::runtime_error("tile_dims entries must be positive");
    }
    if (opts.contains("quantize_level")) {
        req.has_qlevel = true;
        req.qlevel = static_cast<float>(nb::cast<double>(opts["quantize_level"]));
    }
    if (opts.contains("quantize_method")) req.quantize_method = nb::cast<int>(opts["quantize_method"]);
    if (opts.contains("dither_seed")) req.dither_seed = nb::cast<int>(opts["dither_seed"]);
    return req;
}

// BITPIX and CFITSIO pixel type a compressed image of this dtype is written
// with. uint16 is USHORT_IMG (BZERO = 32768): PLIO cannot store the negative
// signed codes, but CFITSIO compresses TUSHORT pixels of a USHORT_IMG.
void compressed_image_type(const nb::dlpack::dtype& dt, int* bitpix, int* datatype) {
    using C = nb::dlpack::dtype_code;
    auto is = [&](C code, int bits) { return dt.code == (uint8_t)code && dt.bits == bits; };
    if (is(C::UInt, 8)) { *bitpix = BYTE_IMG; *datatype = TBYTE; }
    else if (is(C::Int, 8)) { *bitpix = SBYTE_IMG; *datatype = TSBYTE; }
    else if (is(C::Int, 16)) { *bitpix = SHORT_IMG; *datatype = TSHORT; }
    else if (is(C::UInt, 16)) { *bitpix = USHORT_IMG; *datatype = TUSHORT; }
    else if (is(C::Int, 32)) { *bitpix = LONG_IMG; *datatype = TINT; }
    else if (is(C::Int, 64)) { *bitpix = LONGLONG_IMG; *datatype = TLONGLONG; }
    else if (is(C::Float, 32)) { *bitpix = FLOAT_IMG; *datatype = TFLOAT; }
    else if (is(C::Float, 64)) { *bitpix = DOUBLE_IMG; *datatype = TDOUBLE; }
    else throw std::runtime_error("Unsupported tensor dtype for compressed write");
}

// Set the codec, quantization and tile geometry the next fits_create_img on
// `fptr` uses; returns the quantize level in effect. CFITSIO work only (no
// GIL needed).
float configure_image_compression(fitsfile* fptr, int compression_type,
                                  const ImageCompressionRequest& req, bool float_pixels,
                                  const std::vector<long>& naxes, bool empty_image) {
    const int naxis = static_cast<int>(naxes.size());
    int status = 0;
    fits_set_compression_type(fptr, empty_image ? 0 : compression_type, &status);
    if (status != 0) throw std::runtime_error("Failed to set compression type");
    // Default to lossless where CFITSIO supports it: CFITSIO quantizes
    // float/double pixels (lossy) unless explicitly disabled, which would
    // silently corrupt round-trips of compressed float images. GZIP and
    // integer RICE compress losslessly with qlevel=0; float RICE and
    // HCOMPRESS cannot be lossless (CFITSIO returns compression errors),
    // so they keep the library default quantization (lossy, matching
    // astropy and fitsio defaults).
    bool lossless_capable = false;
    if (compression_type == GZIP_1) {
        lossless_capable = true;
    } else if (compression_type == RICE_1) {
        lossless_capable = !float_pixels;
    }
    // The request is per file, not per HDU: set it on every HDU so a
    // lossless integer HDU does not leave a later float HDU at qlevel=0,
    // which float RICE rejects (status 413). 4.0 is CFITSIO's own default
    // for the default SUBTRACTIVE_DITHER_1 method (imcompress.c).
    // Method and seed are per-file requests too: set them on every HDU
    // (0 = CFITSIO's own defaults) so one HDU's choice cannot leak on.
    const float quantize_level =
        req.has_qlevel ? req.qlevel : (lossless_capable ? 0.0f : 4.0f);
    fits_set_quantize_level(fptr, quantize_level, &status);
    fits_set_quantize_method(fptr, req.quantize_method, &status);
    fits_set_dither_seed(fptr, req.dither_seed, &status);
    if (status != 0) throw std::runtime_error("Failed to set compression quantization");
    if (compression_type == PLIO_1 && !empty_image && float_pixels) {
        throw std::runtime_error("PLIO_1 compression algorithm does not support floating-point image data");
    }
    std::vector<long> tilesize(naxis, 1);
    tilesize[0] = naxes[0];
    if (!req.tile.empty()) {
        tilesize = req.tile;
    } else if (compression_type == HCOMPRESS_1 && !empty_image) {
        // HCOMPRESS requires 2D tiles; use 16-row bands like fpack's
        // default so output tiles match the reference CLI.
        if (naxis < 2)
            throw std::runtime_error(
                "HCOMPRESS compression requires a 2D or higher-dimensional image");
        tilesize[0] = naxes[0];
        tilesize[1] = naxes[1] < 16 ? naxes[1] : 16;
    }
    if (!empty_image) {
        fits_set_tile_dim(fptr, naxis, tilesize.data(), &status);
        if (status != 0) throw std::runtime_error("Failed to set tile dimensions");
    }
    return quantize_level;
}

// Write `nelements` pixels from `first` to a compressed image (tiles encoded
// on the core pool where worthwhile). fits_write_img does not flag NaNs as
// nulls, so CFITSIO quantized NaN pixels into arbitrary integers (silent
// garbage on every reader). Like fpack, write NaN as CFITSIO's null value when
// floats are quantized: the tile records it as ZBLANK and decompresses back
// to NaN. NaN-free pixels and lossless floats are written as they are.
void write_compressed_pixels(fitsfile* fptr, int datatype, LONGLONG first, LONGLONG nelements,
                             void* data_ptr, float quantize_level, int* status) {
    auto write_nan_as_null = [&](auto* src, auto null_value, int ctype) {
        using T = std::remove_const_t<std::remove_pointer_t<decltype(src)>>;
        if (!std::any_of(src, src + nelements, [](T v) { return std::isnan(v); }))
            return false;
        std::vector<T> nulled(src, src + nelements);
        for (T& v : nulled) if (std::isnan(v)) v = null_value;
        detail::write_image_pixels(fptr, ctype, first, nelements, nulled.data(), &null_value,
                                   status);
        return true;
    };
    bool wrote = nelements == 0;
    if (wrote) {
        // nothing to write
    } else if (quantize_level != 0.0f && datatype == TFLOAT)
        wrote = write_nan_as_null(static_cast<const float*>(data_ptr), FLOATNULLVALUE, TFLOAT);
    else if (quantize_level != 0.0f && datatype == TDOUBLE)
        wrote = write_nan_as_null(static_cast<const double*>(data_ptr), DOUBLENULLVALUE, TDOUBLE);
    if (!wrote) detail::write_image_pixels(fptr, datatype, first, nelements, data_ptr, nullptr, status);
}

[[noreturn]] void throw_compressed_status(const char* what, int status) {
    char err_text[31];
    fits_get_errstatus(status, err_text);
    throw std::runtime_error(std::string(what) + ": status=" + std::to_string(status) +
                             " msg=" + std::string(err_text));
}

}  // namespace

bool FITSFile::write_hdus_compressed_images(nb::list hdus, int compression_type) {
    auto lock = lock_io_holding_gil();
    auto keep_open = require_open_for_write();
    fitsfile* fptr = keep_open.get();
    validate_hdu_list_headers(hdus);
    int status = 0;
    long naxes0[1] = {0};
    fits_create_img(fptr, BYTE_IMG, 0, naxes0, &status);
    if (status != 0) throw std::runtime_error("Failed to create primary HDU for compressed file");
    auto write_header_dict = [&](nb::object hdu_obj) {
        nb::object header_obj;
        if (nb::hasattr(hdu_obj, "header"))
            header_obj = hdu_obj.attr("header");
        else if (nb::isinstance<nb::dict>(hdu_obj)) {
            nb::dict d = nb::cast<nb::dict>(hdu_obj);
            if (d.contains("header")) header_obj = d["header"];
        }
        write_compressed_header_mapping(fptr, header_obj);
    };
    for (auto handle : hdus) {
        (void)require_open_for_write();
        nb::object hdu_obj = nb::cast<nb::object>(handle);
        if (nb::hasattr(hdu_obj, "_raw_data")) {
            // A boolean column's logical nulls come as their own mapping.
            nb::dict data_dict = fold_logical_nulls(nb::cast<nb::dict>(hdu_obj.attr("_raw_data")),
                                                    hdu_field(hdu_obj, "_logical_nulls"));
            nb::dict header_dict;
            if (nb::hasattr(hdu_obj, "header"))
                header_dict = nb::cast<nb::dict>(hdu_obj.attr("header"));
            (void)require_open_for_write();
            write_table_hdu(fptr, data_dict, header_dict, nb::none(), false, true);
            continue;
        }
        nb::object data_obj;
        bool has_data = false;
        if (nb::hasattr(hdu_obj, "to_tensor")) {
            data_obj = hdu_obj.attr("to_tensor")();
            has_data = true;
        }
        if (!has_data && nb::hasattr(hdu_obj, "data")) {
            data_obj = hdu_obj.attr("data"); has_data = true;
        } else if (!has_data && nb::isinstance<nb::dict>(hdu_obj)) {
            nb::dict d = nb::cast<nb::dict>(hdu_obj);
            if (d.contains("data")) { data_obj = d["data"]; has_data = true; }
        }
        if (!has_data) throw std::runtime_error("Compressed writing requires image data");
        nb::ndarray<> tensor = nb::cast<nb::ndarray<>>(data_obj);
        torchfits::internal::require_cpu_ndarray(tensor, "image data");
        int naxis = tensor.ndim();
        if (naxis <= 0) throw std::runtime_error("Unsupported image ndim for compressed write");
        std::vector<long> naxes(naxis);
        for (int i = 0; i < naxis; ++i) naxes[i] = tensor.shape(i);
        std::reverse(naxes.begin(), naxes.end());
        ImageCompressionRequest request;
        if (nb::isinstance<nb::dict>(hdu_obj)) {
            nb::dict d = nb::cast<nb::dict>(hdu_obj);
            if (d.contains("_compression")) request = parse_image_compression(d["_compression"], naxis);
        }
        const nb::dlpack::dtype dt = tensor.dtype();
        const bool float_pixels = dt.code == (uint8_t)nb::dlpack::dtype_code::Float;
        // CFITSIO cannot tile an image with a zero-length axis: it divides by
        // the tile count and the process dies of SIGFPE. Like fpack, store
        // such an HDU uncompressed (it has no pixels to compress). 0 clears
        // the request; NOCOMPRESS (-1) would still take the compressed path.
        const bool empty_image =
            std::find(naxes.begin(), naxes.end(), 0L) != naxes.end();
        // Everything from here to the header cards is CFITSIO work on native
        // buffers (`tensor` keeps the payload alive): tile compression is the
        // slow part of a compressed write, so it runs without the GIL.
        (void)require_open_for_write();
        std::optional<nb::gil_scoped_release> release;
        release.emplace();
        const float quantize_level = configure_image_compression(
            fptr, compression_type, request, float_pixels, naxes, empty_image);
        int bitpix = FLOAT_IMG, datatype = TFLOAT;
        compressed_image_type(dt, &bitpix, &datatype);
        status = 0;
        fits_create_img(fptr, bitpix, naxis, naxes.data(), &status);
        if (status != 0) throw_compressed_status("Error creating compressed image", status);
        long nelements = static_cast<long>(
            torchfits::detail::checked_nelements_product(naxes));
        std::vector<uint8_t> contig_buf;
        void* data_ptr = torchfits::internal::ensure_c_contiguous_ndarray(
            tensor, nelements, contig_buf);
        write_compressed_pixels(fptr, datatype, 1, nelements, data_ptr, quantize_level, &status);
        if (status != 0) throw_compressed_status("Error writing compressed image", status);
        release.reset();
        (void)require_open_for_write();
        write_header_dict(hdu_obj);
    }
    (void)require_open_for_write();
    return true;
}

// ---------------------------------------------------------------------------
// ImageStreamWriter: torchfits.image.writer(compress=...)
// ---------------------------------------------------------------------------

namespace {

nb::dlpack::dtype stream_storage_dtype(const std::string& name) {
    using C = nb::dlpack::dtype_code;
    auto make = [](C code, int bits) {
        nb::dlpack::dtype dt;
        dt.code = static_cast<uint8_t>(code);
        dt.bits = static_cast<uint8_t>(bits);
        dt.lanes = 1;
        return dt;
    };
    if (name == "uint8") return make(C::UInt, 8);
    if (name == "int8") return make(C::Int, 8);
    if (name == "int16") return make(C::Int, 16);
    if (name == "uint16") return make(C::UInt, 16);
    if (name == "int32") return make(C::Int, 32);
    if (name == "float32") return make(C::Float, 32);
    if (name == "float64") return make(C::Float, 64);
    throw std::invalid_argument("Unsupported storage dtype for a compressed image stream: " + name);
}

}  // namespace

ImageStreamWriter::ImageStreamWriter(const std::string& path, const std::vector<int64_t>& shape,
                                     const std::string& storage, int compression_type,
                                     nb::handle options, nb::handle header, int reserve_keys)
    : path_(path), shape_(shape) {
    // The filename policy every FITSFile open applies (no '|' pipes, no
    // sh:// commands) before CFITSIO sees the name.
    check_fits_filename_security(path_);
    // Called with the GIL held: the options and header are Python objects.
    if (shape_.empty() || shape_.size() > 3)
        throw std::invalid_argument("a compressed image stream has 1 to 3 axes");
    for (int64_t n : shape_)
        if (n <= 0) throw std::invalid_argument("a compressed image stream needs every axis > 0");
    if (compression_type <= 0)
        throw std::invalid_argument("a compressed image stream needs a compression algorithm");
    dtype_ = stream_storage_dtype(storage);
    const int naxis = static_cast<int>(shape_.size());
    std::vector<long> naxes(naxis);
    for (int i = 0; i < naxis; ++i) naxes[i] = static_cast<long>(shape_[naxis - 1 - i]);
    const ImageCompressionRequest request = parse_image_compression(options, naxis);
    if (header.is_valid() && !header.is_none()) validate_header_values(nb::cast<nb::dict>(header));
    const bool float_pixels = dtype_.code == (uint8_t)nb::dlpack::dtype_code::Float;
    compressed_image_type(dtype_, &bitpix_, &datatype_);
    row_pixels_ = 1;
    for (int i = 1; i < naxis; ++i) row_pixels_ *= shape_[i];
    const long slow_tile = request.tile.empty()
        ? (naxis == 1 ? naxes[0] : 1)
        : request.tile[naxis - 1];
    long tile_rows = slow_tile;
    if (request.tile.empty() && compression_type == HCOMPRESS_1 && naxis == 2)
        tile_rows = naxes[1] < 16 ? naxes[1] : 16;
    tile_rows_ = std::min<int64_t>(tile_rows, shape_[0]);
    {
        nb::gil_scoped_release release;
        int status = create_fits_file(&fptr_, path_);
        if (status != 0) {
            drop_failed_open(&fptr_, status);
            throw_compressed_status("Error creating compressed image stream", status);
        }
        long naxes0[1] = {0};
        fits_create_img(fptr_, BYTE_IMG, 0, naxes0, &status);
        if (status != 0) {
            abandon();
            throw_compressed_status("Error creating primary HDU", status);
        }
        try {
            quantize_level_ = configure_image_compression(fptr_, compression_type, request,
                                                          float_pixels, naxes, false);
        } catch (...) {
            abandon();
            throw;
        }
        fits_create_img(fptr_, bitpix_, naxis, naxes.data(), &status);
        if (status != 0) {
            abandon();
            throw_compressed_status("Error creating compressed image", status);
        }
    }
    try {
        write_compressed_header_mapping(fptr_, header);
    } catch (...) {
        abandon();
        throw;
    }
    // Room for the cards written after the pixels (the caller's replayed
    // card list, ZBLANK, CHECKSUM/DATASUM), so they never move the heap.
    int status = 0;
    if (reserve_keys > 0) ffhdef(fptr_, reserve_keys, &status);
    if (status != 0) {
        abandon();
        throw_compressed_status("Error reserving header space", status);
    }
}

ImageStreamWriter::~ImageStreamWriter() { abandon(); }

void ImageStreamWriter::abandon() {
    if (fptr_ == nullptr) return;
    int status = 0;
    fits_close_file(fptr_, &status);
    fptr_ = nullptr;
}

void ImageStreamWriter::write_rows(nb::ndarray<> block, int64_t first_row) {
    // GIL held on entry (the binding): the array's metadata is read with it.
    // try_lock: blocking here with the GIL held would deadlock against a
    // writer that released it.
    std::unique_lock<std::mutex> guard(mutex_, std::try_to_lock);
    if (!guard.owns_lock()) throw std::runtime_error("ImageStreamWriter is in use by another thread");
    if (fptr_ == nullptr) throw std::runtime_error("ImageStreamWriter is closed");
    torchfits::internal::require_cpu_ndarray(block, "image block");
    const nb::dlpack::dtype dt = block.dtype();
    if (dt.code != dtype_.code || dt.bits != dtype_.bits || dt.lanes != 1)
        throw std::invalid_argument("image block dtype does not match the stream's storage dtype");
    if (block.ndim() != shape_.size())
        throw std::invalid_argument("image block must have the stream's number of axes");
    for (size_t i = 1; i < shape_.size(); ++i)
        if (static_cast<int64_t>(block.shape(i)) != shape_[i])
            throw std::invalid_argument("image block must span the full trailing axes");
    if (!torchfits::internal::ndarray_is_c_contiguous(block))
        throw std::invalid_argument("image block must be C-contiguous");
    const int64_t nrows = static_cast<int64_t>(block.shape(0));
    if (first_row != rows_written_)
        throw std::invalid_argument("compressed image rows must be written in order");
    if (nrows <= 0) return;
    if (first_row + nrows > shape_[0])
        throw std::invalid_argument("image block runs past the end of the image");
    if (first_row % tile_rows_ != 0 ||
        (nrows % tile_rows_ != 0 && first_row + nrows != shape_[0]))
        throw std::invalid_argument("compressed image bands must hold whole tile rows");
    const LONGLONG first = static_cast<LONGLONG>(first_row) * row_pixels_ + 1;
    const LONGLONG nelements = static_cast<LONGLONG>(nrows) * row_pixels_;
    void* data = block.data();
    int status = 0;
    {
        nb::gil_scoped_release release;
        write_compressed_pixels(fptr_, datatype_, first, nelements, data, quantize_level_, &status);
    }
    if (status != 0) throw_compressed_status("Error writing compressed image band", status);
    rows_written_ += nrows;
}

void ImageStreamWriter::close() {
    std::unique_lock<std::mutex> guard(mutex_, std::try_to_lock);
    if (!guard.owns_lock()) throw std::runtime_error("ImageStreamWriter is in use by another thread");
    if (fptr_ == nullptr) return;
    int status = 0;
    {
        nb::gil_scoped_release release;
        fits_close_file(fptr_, &status);
    }
    fptr_ = nullptr;
    if (status != 0) throw_compressed_status("Error closing compressed image stream", status);
}

std::string FITSFile::read_header_to_string(int hdu_num) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    return core::header_text(fptr_);
}

bool FITSFile::ensure_raw_fd(size_t required_end) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    if (has_cfitsio_extended_filename_syntax(filename_)) return false;
    if (!raw_fd_ready_) {
        raw_fd_ready_ = true;
        raw_fd_ = detail::open_readonly_fd(filename_);
        if (raw_fd_ == -1) return false;
        struct stat sb {};
        if (fstat(raw_fd_, &sb) != 0) {
            ::close(raw_fd_); raw_fd_ = -1; raw_file_size_ = 0; return false;
        }
        raw_file_size_ = sb.st_size;
    }
    return raw_fd_ != -1 && required_end <= static_cast<size_t>(raw_file_size_);
}

void FITSFile::close_raw_fd() {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    if (raw_fd_ != -1) { ::close(raw_fd_); raw_fd_ = -1; }
    raw_file_size_ = 0;
    raw_fd_ready_ = false;
}

// ===========================================================================
// SubsetReader implementation
// ===========================================================================
SubsetReader::SubsetReader(const std::string& filename, int hdu_num, bool one_shot)
    : one_shot_(one_shot), file_(filename.c_str(), 0), filename_(filename), hdu_num_(hdu_num) {
    if (hdu_num_ < 0) throw std::runtime_error("HDU index must be non-negative");
    shared_meta_ = detail::get_shared_meta_for_path(filename_);
    init_from_hdu();
}

SubsetReader::~SubsetReader() { release_data_mmap(); }

void SubsetReader::init_from_hdu() {
    int status = 0;
    file_.ensure_hdu(hdu_num_, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    const auto& info = file_.get_image_info(hdu_num_);
    const int bitpix = std::get<0>(info);
    const int naxis = std::get<1>(info);
    const auto& naxes = std::get<2>(info);
    if (naxis < 2) throw std::runtime_error("SubsetReader requires at least 2D image HDU");
    naxis_ = naxis;
    bitpix_ = bitpix;
    naxes_.resize(naxis_);
    for (int i = 0; i < naxis_; ++i) {
        if (naxes[i] < 0 || static_cast<unsigned long long>(naxes[i]) >
            static_cast<unsigned long long>(std::numeric_limits<long>::max())) {
            throw std::runtime_error("FITS axis length out of range for subset reader");
        }
        naxes_[i] = static_cast<long>(naxes[i]);
    }
    // Validate the complete logical image before consulting CFITSIO or the
    // mmap fast path. The checker permits zero dimensions (empty windows are
    // handled without a data read) and rejects products too large for any
    // supported element type or address-space mapping.
    detail::ensure_image_data_within_file(
        file_.get_fptr(), bitpix, detail::checked_nelements_product(naxes_));
    max_x_ = naxes_[0];
    max_y_ = naxes_[1];
    const auto scale = file_.get_scale_info_for_hdu(hdu_num_);
    // Match full-image logical dtypes — do not float-promote signed-byte /
    // unsigned integer conventions (that lost to fitsio int8 cutouts).
    // Keep mmap eligible for the three FITS integer conventions (same as
    // read_tensor_canonical); only arbitrary BSCALE/BZERO falls back to
    // fits_read_subset float promotion.
    const auto convention = detail::integer_convention(bitpix, scale);
    using detail::IntConvention;
    if (convention == IntConvention::SignedByte) {
        dtype_ = native::kInt8; datatype_ = TSBYTE; elem_bytes_ = 1;
        mmap_conv_ = MmapConv::SignedByte;
    } else if (convention == IntConvention::UInt16) {
        dtype_ = native::kUInt16; datatype_ = TUSHORT; elem_bytes_ = 2;
        mmap_conv_ = MmapConv::UInt16;
    } else if (convention == IntConvention::UInt32) {
        dtype_ = native::kUInt32; datatype_ = TUINT; elem_bytes_ = 4;
        mmap_conv_ = MmapConv::UInt32;
    } else if (convention == IntConvention::UInt64) {
        // uint64 convention: CFITSIO converts (TULONGLONG); no mmap path.
        dtype_ = native::kUInt64; datatype_ = TULONGLONG; return;
    } else if (scale.scaled && (bitpix == BYTE_IMG || bitpix == SHORT_IMG)) {
        dtype_ = native::kFloat32; datatype_ = TFLOAT; return;
    } else if (scale.scaled) {
        dtype_ = native::kFloat64; datatype_ = TDOUBLE; return;
    } else if ((bitpix == FLOAT_IMG || bitpix == DOUBLE_IMG) &&
               detail::float_image_has_scale(file_.get_fptr())) {
        // The scale info treats float images as unscaled, and the pread and
        // mapped paths copy stored values: CFITSIO's subset read applies
        // BSCALE/BZERO, as read() does for the whole image.
        dtype_ = bitpix == FLOAT_IMG ? native::kFloat32 : native::kFloat64;
        datatype_ = bitpix == FLOAT_IMG ? TFLOAT : TDOUBLE;
        return;
    } else {
        switch (bitpix) {
            case BYTE_IMG:     dtype_ = native::kUInt8;  datatype_ = TBYTE;      elem_bytes_ = 1; break;
            case SHORT_IMG:    dtype_ = native::kInt16;  datatype_ = TSHORT;     elem_bytes_ = 2; break;
            case LONG_IMG:     dtype_ = native::kInt32;  datatype_ = TINT;       elem_bytes_ = 4; break;
            case LONGLONG_IMG: dtype_ = native::kInt64;  datatype_ = TLONGLONG;  elem_bytes_ = 8; break;
            case FLOAT_IMG:    dtype_ = native::kFloat32; datatype_ = TFLOAT;    elem_bytes_ = 4; break;
            case DOUBLE_IMG:   dtype_ = native::kFloat64; datatype_ = TDOUBLE;   elem_bytes_ = 8; break;
            default: throw std::runtime_error("Unsupported BITPIX");
        }
    }

    // Uncompressed primary/local 2D image: row mmap + endian swap beats
    // fits_read_subset on large mosaics (page-cache + memcpy, like fitsio memmap).
    const bool compressed = file_.is_compressed_image_cached(hdu_num_);
    if (!compressed && naxis_ == 2 && elem_bytes_ > 0 &&
        !has_cfitsio_extended_filename_syntax(filename_) &&
        !has_url_scheme(filename_) &&
        detail::handle_reads_disk_file(file_.get_fptr())) {
        LONGLONG headstart = 0, data_offset = 0, dataend = 0;
        status = 0;
        fits_get_hduaddrll(file_.get_fptr(), &headstart, &data_offset, &dataend, &status);
        if (status == 0 && data_offset > 0) {
            data_offset_ = data_offset;
            raw_fast_ok_ = true;
            // A persistent reader maps at construction, a one-shot reader on
            // its read; on a network file system neither maps.
            if (!one_shot_ && ensure_raw_fd() && !network_fs_) (void)ensure_data_mmap();
        }
    }
}

namespace {

// Network file systems, where a page fault or a read is a round trip to a
// server.
bool statfs_is_network(int fd) {
#if defined(__linux__)
    struct statfs st {};
    if (fstatfs(fd, &st) != 0) return false;
    switch (static_cast<uint32_t>(st.f_type)) {
        case 0x00c36400u:  // CephFS
        case 0x00006969u:  // NFS
        case 0x0000517bu:  // SMB
        case 0xff534d42u:  // CIFS
        case 0xfe534d42u:  // SMB2
        case 0x65735546u:  // FUSE (ceph-fuse, sshfs, s3fs, ...)
        case 0x0bd00bd0u:  // Lustre
        case 0x47504653u:  // GPFS
        case 0x5346414fu:  // AFS
        case 0x6b414653u:  // kAFS
        case 0x01021997u:  // 9p
        case 0x19830326u:  // BeeGFS
        case 0xaad7aaeau:  // PanFS
            return true;
        default:
            return false;
    }
#elif defined(__APPLE__) || defined(__FreeBSD__)
    struct statfs st {};
    if (fstatfs(fd, &st) != 0) return false;
    return (st.f_flags & MNT_LOCAL) == 0;
#else
    (void)fd;
    return false;
#endif
}

// Remembered per device: statfs on CephFS asks the cluster's monitors.
// TORCHFITS_NETWORK_FS set true counts every file system as a network one,
// set false none; unset (or anything else) detects.
bool on_network_filesystem(int fd) {
    constexpr const char* kForce = "TORCHFITS_NETWORK_FS";
    if (internal::env_flag_default_false(kForce)) return true;
    if (!internal::env_flag_default_true(kForce)) return false;
    struct stat sb {};
    if (fstat(fd, &sb) != 0) return false;
    static std::mutex known_mutex;
    static std::unordered_map<dev_t, bool> known;
    {
        std::lock_guard<std::mutex> lock(known_mutex);
        auto it = known.find(sb.st_dev);
        if (it != known.end()) return it->second;
    }
    const bool network = statfs_is_network(fd);
    std::lock_guard<std::mutex> lock(known_mutex);
    known.emplace(sb.st_dev, network);
    return network;
}

bool preadv_full(int fd, struct iovec* iov, int count, off_t off) {
    while (count > 0) {
        const ssize_t got = ::preadv(fd, iov, count, off);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        off += got;
        size_t left = static_cast<size_t>(got);
        while (count > 0 && left >= iov->iov_len) {
            left -= iov->iov_len;
            ++iov;
            --count;
        }
        if (count > 0 && left > 0) {
            iov->iov_base = static_cast<uint8_t*>(iov->iov_base) + left;
            iov->iov_len -= left;
        }
    }
    return true;
}

// Concurrent preads a network-file-system cutout is split into: on CephFS
// eight in flight read windows 2-5x faster than one (probe-arc lane, CANFAR).
constexpr int64_t kPreadStreams = 8;
// Rows of a window this close together are read as one request, the bytes
// between them into a scratch sink: on CephFS reading 256 KiB more costs
// about as much as one more request.
constexpr size_t kPreadMergeGap = 256 * 1024;
#if defined(IOV_MAX)
constexpr int64_t kIovRows = (IOV_MAX + 1) / 2;
#else
constexpr int64_t kIovRows = 8;
#endif

}  // namespace

bool SubsetReader::ensure_raw_fd() {
    if (raw_fd_holder_) return true;
    if (!raw_fast_ok_ || elem_bytes_ == 0 || data_offset_ <= 0 || !shared_meta_) return false;
    raw_fd_holder_ = detail::get_shared_raw_fd(shared_meta_, filename_);
    // The shared fd follows the path; once the file was replaced it is not
    // the file this reader's handle (and data_offset_) describe.
    if (!raw_fd_holder_ || raw_fd_holder_->fd < 0 || !file_.shares_current_file()) {
        raw_fd_holder_.reset();
        return false;
    }
    network_fs_ = on_network_filesystem(raw_fd_holder_->fd);
    return true;
}

bool SubsetReader::ensure_data_mmap() {
    if (pixel_base_ != nullptr) return true;
    if (!raw_fast_ok_ || elem_bytes_ == 0 || data_offset_ <= 0) return false;
    if (!shared_meta_) return false;
    const auto& meta = shared_meta_;
    if (naxes_.size() < 2 || naxes_[0] <= 0 || naxes_[1] <= 0) return false;
    const uint64_t w = static_cast<uint64_t>(naxes_[0]);
    const uint64_t h = static_cast<uint64_t>(naxes_[1]);
    const uint64_t eb = static_cast<uint64_t>(elem_bytes_);
    if (eb == 0 || w > SIZE_MAX / eb) return false;
    if (w * eb > SIZE_MAX / h) return false;
    const size_t nbytes = static_cast<size_t>(w * h * eb);
    if (nbytes == 0) return false;
    if (!ensure_raw_fd()) return false;

    // Never map beyond the actual file: header-claimed sizes on truncated or
    // corrupt files would SIGBUS on first touch. Fall back to fits_read_subset.
    struct stat sb {};
    if (fstat(raw_fd_holder_->fd, &sb) != 0) {
        raw_fd_holder_.reset();
        return false;
    }
    static const long kPageSize = sysconf(_SC_PAGESIZE);
    const off_t page_mask = kPageSize > 0 ? static_cast<off_t>(kPageSize - 1) : 0;
    map_page_offset_ = static_cast<off_t>(data_offset_) & ~page_mask;
    const size_t page_delta = static_cast<size_t>(
        static_cast<off_t>(data_offset_) - map_page_offset_);
    if (nbytes > std::numeric_limits<size_t>::max() - page_delta) {
        throw std::runtime_error("NAXIS product overflow: image byte range exceeds addressable mmap");
    }
    map_len_ = nbytes + page_delta;
    const size_t map_page = static_cast<size_t>(map_page_offset_);
    if (map_page > std::numeric_limits<size_t>::max() - map_len_) {
        throw std::runtime_error("NAXIS product overflow: image byte range exceeds addressable mmap");
    }
    const size_t map_end = map_page + map_len_;
    if (static_cast<size_t>(sb.st_size) < map_end) {
        raw_fd_holder_.reset();
        return false;
    }
    map_ptr_ = mmap(nullptr, map_len_, PROT_READ, MAP_SHARED, raw_fd_holder_->fd, map_page_offset_);
    if (map_ptr_ == MAP_FAILED) {
        map_ptr_ = nullptr;
        map_len_ = 0;
        raw_fd_holder_.reset();
        return false;
    }
    // No advice. MADV_RANDOM turns off read-around, so a cold cutout faults
    // in one page per round trip: an 88 MiB band of a mosaic took 75 s on
    // CephFS (CANFAR /arc) and 0.44 s on local ext4, against 0.70 s and
    // 0.05 s unadvised. MADV_WILLNEED reads only the first read-ahead window
    // of the image and walks every page of it (17 us for 16 MiB).
    pixel_base_ = static_cast<const uint8_t*>(map_ptr_) +
                  (static_cast<off_t>(data_offset_) - map_page_offset_);
    return true;
}

void SubsetReader::release_data_mmap() {
    if (map_ptr_ != nullptr) {
        munmap(map_ptr_, map_len_);
        map_ptr_ = nullptr;
        map_len_ = 0;
        map_page_offset_ = 0;
        pixel_base_ = nullptr;
    }
}

void SubsetReader::convert_pixels(const uint8_t* src, uint8_t* dst, size_t n) const {
    const bool swap = host_is_little_endian() && elem_bytes_ > 1;
    if (elem_bytes_ == 1) {
        if (src != dst) std::memcpy(dst, src, n);
        if (mmap_conv_ == MmapConv::SignedByte) detail::xor_sign_bit_u8(dst, n);
    } else if (elem_bytes_ == 2) {
        auto* dst16 = reinterpret_cast<uint16_t*>(dst);
        const auto* src16 = reinterpret_cast<const uint16_t*>(src);
        if (mmap_conv_ == MmapConv::UInt16) {
            if (swap) {
                internal::bswap16_copy_u16_offset(src16, dst16, n, static_cast<uint16_t>(32768));
            } else {
                for (size_t i = 0; i < n; ++i) dst16[i] = static_cast<uint16_t>(src16[i] + 32768);
            }
        } else if (swap) {
            internal::bswap16_copy(src16, dst16, n);
        } else if (src != dst) {
            std::memcpy(dst, src, n * 2);
        }
    } else if (elem_bytes_ == 4) {
        auto* dst32 = reinterpret_cast<uint32_t*>(dst);
        const auto* src32 = reinterpret_cast<const uint32_t*>(src);
        if (mmap_conv_ == MmapConv::UInt32) {
            if (swap) {
                internal::bswap32_copy_u32_offset(src32, dst32, n, 2147483648u);
            } else {
                for (size_t i = 0; i < n; ++i) dst32[i] = src32[i] + 2147483648u;
            }
        } else if (swap) {
            internal::bswap32_copy(src32, dst32, n);
        } else if (src != dst) {
            std::memcpy(dst, src, n * 4);
        }
    } else if (swap) {
        internal::bswap64_copy(src, dst, n);
    } else if (src != dst) {
        std::memcpy(dst, src, n * 8);
    }
}

bool SubsetReader::try_read_via_mmap(
    long x1, long y1, long x2, long y2, native::Tensor& out
) {
    if (!ensure_data_mmap()) return false;
    // The mapping was sized to the file when it was made: a page past the
    // end of a file truncated since then raises SIGBUS on first touch.
    struct stat sb {};
    if (fstat(raw_fd_holder_->fd, &sb) != 0 ||
        static_cast<size_t>(sb.st_size) < static_cast<size_t>(map_page_offset_) + map_len_) {
        release_data_mmap();
        throw std::runtime_error(
            "SubsetReader: " + filename_ + " is shorter than its image data "
            "(the file was truncated after it was opened)");
    }
    const size_t naxis1 = static_cast<size_t>(naxes_[0]);
    const size_t n = static_cast<size_t>(x2 - x1);
    const size_t row_bytes = n * elem_bytes_;
    uint8_t* base = static_cast<uint8_t*>(out.data_ptr());
    for (long y = y1; y < y2; ++y) {
        const uint8_t* src =
            pixel_base_ + (static_cast<size_t>(y) * naxis1 + static_cast<size_t>(x1)) * elem_bytes_;
        convert_pixels(src, base + static_cast<size_t>(y - y1) * row_bytes, n);
    }
    return true;
}

// A cutout on a network file system: up to kPreadStreams groups of rows read
// concurrently into the output, each group converted in place once read.
// Through a mapping every page fault is a synchronous round trip; on CephFS
// (CANFAR /arc) eight concurrent reads took an 88 MiB band in 0.18-0.20 s and
// a 64x64 window in 25 ms, against 0.70 s and 81 ms unadvised-mapped and
// 0.72 s and 98 ms for fitsio.
bool SubsetReader::try_read_via_pread(
    long x1, long y1, long x2, long y2, native::Tensor& out
) {
    const int fd = raw_fd_holder_->fd;
    const size_t naxis1 = static_cast<size_t>(naxes_[0]);
    const size_t n = static_cast<size_t>(x2 - x1);
    const size_t seg = n * elem_bytes_;
    const size_t stride = naxis1 * elem_bytes_;
    const size_t gap = stride - seg;
    const int64_t rows = y2 - y1;
    uint8_t* base = static_cast<uint8_t*>(out.data_ptr());
    const off_t first = static_cast<off_t>(data_offset_) + static_cast<off_t>(
        (static_cast<size_t>(y1) * naxis1 + static_cast<size_t>(x1)) * elem_bytes_);
    const int64_t streams = std::min<int64_t>(rows, kPreadStreams);
    const int64_t per = (rows + streams - 1) / streams;
    std::atomic<bool> ok{true};
    core::parallel_for(0, streams, 1, [&](int64_t s0, int64_t s1) {
        std::vector<uint8_t> sink;
        std::vector<struct iovec> iov;
        for (int64_t s = s0; s < s1 && ok.load(std::memory_order_relaxed); ++s) {
            const int64_t r0 = s * per;
            const int64_t r1 = std::min(rows, r0 + per);
            if (r0 >= r1) continue;
            bool good = true;
            if (gap == 0) {
                // Full-width rows: one contiguous run of the file.
                good = detail::pread_full(fd, base + r0 * seg, static_cast<size_t>(r1 - r0) * seg,
                                  first + static_cast<off_t>(r0 * stride));
            } else if (gap <= kPreadMergeGap) {
                sink.resize(gap);
                for (int64_t r = r0; good && r < r1; r += kIovRows) {
                    const int64_t take = std::min<int64_t>(r1 - r, kIovRows);
                    iov.clear();
                    for (int64_t k = 0; k < take; ++k) {
                        iov.push_back({base + (r + k) * seg, seg});
                        if (k + 1 < take) iov.push_back({sink.data(), gap});
                    }
                    good = preadv_full(fd, iov.data(), static_cast<int>(iov.size()),
                                       first + static_cast<off_t>(r * stride));
                }
            } else {
                for (int64_t r = r0; good && r < r1; ++r) {
                    good = detail::pread_full(fd, base + r * seg, seg, first + static_cast<off_t>(r * stride));
                }
            }
            if (!good) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            convert_pixels(base + r0 * seg, base + r0 * seg, static_cast<size_t>(r1 - r0) * n);
        }
    });
    return ok.load();
}

native::Tensor SubsetReader::read(long x1, long y1, long x2, long y2) {
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (closed_) throw std::runtime_error("SubsetReader is closed");
    if (x1 < 0) x1 = 0; if (y1 < 0) y1 = 0;
    if (x2 > max_x_) x2 = max_x_; if (y2 > max_y_) y2 = max_y_;
    if (x2 <= x1 || y2 <= y1) {
        // See FITSFile::read_subset: keep the non-degenerate dimension's
        // extent instead of always reporting (..., 0, 0).
        long empty_width = x2 > x1 ? x2 - x1 : 0;
        long empty_height = y2 > y1 ? y2 - y1 : 0;
        std::vector<int64_t> empty_shape;
        for (int i = naxis_ - 1; i >= 2; --i) empty_shape.push_back(naxes_[i]);
        empty_shape.push_back(empty_height);
        empty_shape.push_back(empty_width);
        return native::empty(empty_shape, native::TensorOptions().dtype(dtype_));
    }
    long width = x2 - x1, height = y2 - y1;
    std::vector<int64_t> shape;
    for (int i = naxis_ - 1; i >= 2; --i) shape.push_back(naxes_[i]);
    shape.push_back(height);
    shape.push_back(width);
    auto tensor = native::empty(shape, native::TensorOptions().dtype(dtype_));
    if (ensure_raw_fd() && (network_fs_ ? try_read_via_pread(x1, y1, x2, y2, tensor)
                                        : try_read_via_mmap(x1, y1, x2, y2, tensor))) {
        return tensor;
    }
    std::vector<long> fpixel(naxis_, 1);
    std::vector<long> lpixel(naxis_, 1);
    fpixel[0] = x1 + 1;
    fpixel[1] = y1 + 1;
    lpixel[0] = x2;
    lpixel[1] = y2;
    for (int i = 2; i < naxis_; ++i) {
        lpixel[i] = naxes_[i];
    }
    int status = 0;
    fitsfile* fptr = file_.get_fptr();
    const detail::SiblingOpener siblings = sibling_opener_for(file_);
    detail::read_float_image_pixels(
        fptr, bitpix_, datatype_, tensor.data_ptr(), tensor.numel(),
        [&](void* nulval, void* out, int* st) {
            int anynul = 0;
            detail::read_image_subset(fptr, datatype_, naxis_, fpixel.data(), lpixel.data(),
                                      nulval, out, &anynul, st, siblings);
        },
        &status);
    if (status != 0) {
        throw std::runtime_error("Error reading subset: " + detail::image_read_status(status, file_.get_fptr()));
    }
    return tensor;
}

void SubsetReader::close() {
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (!closed_) {
        release_data_mmap();
        file_.close();
        closed_ = true;
    }
}

} // namespace torchfits
