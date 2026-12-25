#include <string>
#include <algorithm>
#include <cctype>
#include <vector>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <sys/stat.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <fitsio.h>

#include "logical_nulls.h"
#include "core/image.h"
#include "core/metadata_api.h"
#include "security.h"
#include "fits_detail.h"
#include "fits_file.h"
#include "fits_handle.h"
#include "fits_rw.h"
#include "internal_utils.h"
#include "nb_ndarray_utils.h"
#include "core/parallel.h"
#include "core/progress.h"

namespace torchfits {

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

// A FITSFile may outlive the file it opened, and SharedReadMeta is shared with
// every other reader, whose handles describe the file as it is *now*. So a
// handle uses and publishes answers only while it still matches the generation
// that they belong to.
bool FITSFile::owns_current_generation_locked() const {
    return shared_meta_ && open_identity_valid_ && shared_meta_->has_stat &&
           shared_meta_->version == open_version_;
}

// A path that names no file at all any more does not matter.
void FITSFile::refuse_changed_file() const {
    struct stat st {};
    if (mode_ != 0 || !open_identity_valid_ ||
        ::stat(cfitsio_stat_path(filename_).c_str(), &st) != 0 ||
        detail::file_version_of(st) == open_version_) {
        return;
    }
    throw std::runtime_error(
        "FITS file was replaced on disk after this handle was opened; "
        "reopen it to read the current file");
}

void FITSFile::close() {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    image_.reset();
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

namespace {

// Says how much is missing when the file ends in the middle of the image on
// which a handle is.
void refuse_cut_image(fitsfile* fptr, const std::string& path) {
    const FITSfile* file = fptr->Fptr;
    // Whatever the header says, these numbers cannot overflow.
    const double declared =
        file->hdutype == IMAGE_HDU
            ? static_cast<double>(file->heapstart) + static_cast<double>(file->heapsize)
            : static_cast<double>(file->rowlength) * static_cast<double>(file->numrows) +
                  static_cast<double>(file->heapsize);
    const double end = static_cast<double>(file->datastart) + declared;
    if (end <= static_cast<double>(file->logfilesize)) return;
    char text[256];
    std::snprintf(text, sizeof(text),
                  "FITS image is truncated: its header declares %.0f data bytes through offset %.0f "
                  "but the file holds only %lld bytes; the copy is incomplete or the header is corrupt",
                  declared, end, static_cast<long long>(file->logfilesize));
    throw DataUnitTruncated(text, path, file->curhdu);
}

}  // namespace

std::shared_ptr<const detail::Image> FITSFile::image(int hdu_num, bool copies) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    if (!fptr_) throw std::runtime_error("FITSFile is closed");
    if (image_ && image_hdu_ == hdu_num) {
        image_ = detail::Image::now(image_);
        if (image_) return image_;
    }
    int status = 0;
    if (mode_ != 0) fits_flush_file(fptr_, &status);
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    int bitpix = 0, naxis = 0;
    std::array<LONGLONG, 9> naxes{};
    detail::read_image_params_9d(fptr_, &bitpix, &naxis, naxes, &status);
    if (status != 0) throw std::runtime_error("Could not read image parameters");
    auto image = detail::Image::open(fptr_owner_, copies);
    if (!image) {
        const std::string reason = rl_error();
        refuse_cut_image(fptr_, filename_);
        throw std::runtime_error("Error reading image data: " + reason);
    }
    if (mode_ == 0) {
        image_ = image;
        image_hdu_ = hdu_num;
    }
    return image;
}

namespace {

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


namespace {

// How the pixels of one tensor dtype are stored. FITS has no type for some of
// them: these are stored minus BZERO (FITS 4.0 section 5.3).
struct ImageType {
    int bitpix;       // of a plain image, as fits_create_img takes it
    int tile_bitpix;  // of a compressed one, 0 when there is none
    int datatype;     // of the pixels in memory
    const char* bzero = nullptr;
};

ImageType image_type(const nb::dlpack::dtype& dt) {
    using C = nb::dlpack::dtype_code;
    auto is = [&](C code, int bits) { return dt.code == (uint8_t)code && dt.bits == bits; };
    if (is(C::UInt, 8)) return {BYTE_IMG, BYTE_IMG, TBYTE};
    if (is(C::Int, 8)) return {SBYTE_IMG, SBYTE_IMG, TSBYTE, "-128"};
    if (is(C::Int, 16)) return {SHORT_IMG, SHORT_IMG, TSHORT};
    if (is(C::UInt, 16)) return {SHORT_IMG, USHORT_IMG, TUSHORT, "32768"};
    if (is(C::Int, 32)) return {LONG_IMG, LONG_IMG, TINT};
    if (is(C::UInt, 32)) return {LONG_IMG, 0, TUINT, "2147483648"};
    if (is(C::Int, 64)) return {LONGLONG_IMG, 0, TLONGLONG};
    if (is(C::UInt, 64)) return {LONGLONG_IMG, 0, TULONGLONG, "9223372036854775808"};
    if (is(C::Float, 32)) return {FLOAT_IMG, FLOAT_IMG, TFLOAT};
    if (is(C::Float, 64)) return {DOUBLE_IMG, DOUBLE_IMG, TDOUBLE};
    throw std::runtime_error("Unsupported tensor dtype");
}

// The cards name the offset the pixels are stored with, after the caller's
// own cards (a card already there keeps its place): a caller BZERO = 0 on a
// uint16 image left the codes shifted under BZERO = 0, so [0, 1, 32768,
// 65535] read back as [-32768, -32767, 0, 32767].
void ensure_unsigned_offset_cards(fitsfile* fptr, const ImageType& type, int* status) {
    if (type.bzero == nullptr || *status > 0) return;
    double one = 1.0;
    fits_update_key(fptr, TDOUBLE, "BSCALE", &one, nullptr, status);
    // The exact integer spelling, as the Python writer and FITS 4.0 give it.
    char card[FLEN_CARD];
    std::snprintf(card, sizeof(card), "BZERO   = %20s", type.bzero);
    fits_update_card(fptr, "BZERO", card, status);
}

// Write pixels of the current image on the threads that a parallel loop could
// use. The tiles of a compressed image count in the caller's progress slot.
void write_pixels(fitsfile* fptr, int datatype, LONGLONG first, LONGLONG nelements,
                  const void* pixels, int* status) {
    detail::ProgressSlot* slot = detail::current_progress_slot();
    auto count = [](void* context, LONGLONG planned, LONGLONG done) {
        auto* its = static_cast<detail::ProgressSlot*>(context);
        its->planned.fetch_add(static_cast<uint64_t>(planned), std::memory_order_relaxed);
        its->done.fetch_add(static_cast<uint64_t>(done), std::memory_order_relaxed);
    };
    fits_write_pixels(fptr, datatype, first, nelements, pixels, core::available_threads(),
                      slot == nullptr ? nullptr : +count, slot, status);
}

[[noreturn]] void throw_image_status(const char* what, int status) {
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
    const ImageType type = image_type(tensor.dtype());
    long nelements = static_cast<long>(
        torchfits::detail::checked_nelements_product(naxes));
    {
        nb::gil_scoped_release release;
        fits_create_img(fptr, type.bitpix, naxis, naxes.data(), &status);
    }
    if (status != 0) throw_image_status("Error creating image", status);
    // The cards come before the pixels: a header that outgrows its blocks
    // later would move all of them.
    (void)require_open_for_write();
    if (header_obj.is_valid() && !header_obj.is_none()) {
        write_image_header_mapping(fptr, header_obj);
    }
    if (cards_obj.is_valid() && !cards_obj.is_none()) {
        write_header_card_list(fptr, cards_obj);
    }
    ensure_unsigned_offset_cards(fptr, type, &status);
    if (status != 0) throw_image_status("Error writing image header", status);
    nb::gil_scoped_release release;
    std::vector<uint8_t> contig_buf;
    const void* pixels = torchfits::internal::ensure_c_contiguous_ndarray(
        tensor, nelements, contig_buf);
    // The checksum cards go into reserved space for the same reason.
    if (checksum) ffhdef(fptr, 2, &status);
    // The tensor holds the stored values: the caller's BSCALE and BZERO say
    // what they mean, and do not change them.
    fits_set_bscale(fptr, 1.0, type.bzero == nullptr ? 0.0 : std::atof(type.bzero), &status);
    write_pixels(fptr, type.datatype, 1, nelements, pixels, &status);
    if (status != 0) throw_image_status("Error writing image", status);
    if (checksum) ffpcks(fptr, &status);
    if (status != 0) throw_image_status("Failed to write FITS checksums", status);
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

// An HDU payload's pixels, or an invalid object when it has none.
nb::object hdu_pixels(nb::handle hdu_obj) {
    if (nb::hasattr(hdu_obj, "to_tensor")) return hdu_obj.attr("to_tensor")();
    return hdu_field(hdu_obj, "data");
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
        nb::object data_obj = hdu_pixels(hdu_obj);
        nb::object header_obj = hdu_field(hdu_obj, "header");
        nb::object cards_obj = hdu_field(hdu_obj, "_cards");
        if (data_obj.is_valid()) {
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

// Keys a compressed image's header mapping never sets, because the image has
// its own structural, checksum and Z* (compression) cards.
bool skip_compressed_header_key(const std::string& key_upper) {
    if (key_upper == "END" || key_upper == "SIMPLE" || key_upper == "XTENSION" ||
        key_upper == "BITPIX" || key_upper == "NAXIS" || key_upper == "EXTEND" ||
        key_upper == "PCOUNT" || key_upper == "GCOUNT" || key_upper == "TFIELDS" ||
        key_upper == "THEAP" || key_upper == "DATASUM" || key_upper == "CHECKSUM" ||
        key_upper == "ZIMAGE" || key_upper == "ZCMPTYPE" || key_upper == "ZBITPIX" ||
        key_upper == "ZNAXIS" || key_upper == "ZPCOUNT" || key_upper == "ZGCOUNT" ||
        key_upper == "ZHECKSUM" || key_upper == "ZDATASUM" ||
        key_upper == "ZQUANTIZ" || key_upper == "ZDITHER0" ||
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
    int quantize_method = 0;  // 0 = the default, SUBTRACTIVE_DITHER_1
    int dither_seed = 0;      // 0 = one from the clock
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

ImageType compressed_image_type(const nb::dlpack::dtype& dt) {
    const ImageType type = image_type(dt);
    if (type.tile_bitpix == 0)
        throw std::runtime_error("Unsupported tensor dtype for compressed write");
    return type;
}

// Set the codec, quantization and tile geometry for the next fits_create_img
// on `fptr` (no GIL needed). They belong to the file, so every HDU sets all of
// them, or the choice for one HDU would leak into the next.
void configure_image_compression(fitsfile* fptr, int compression_type,
                                  const ImageCompressionRequest& req, bool float_pixels,
                                  const std::vector<long>& naxes, bool empty_image) {
    const int naxis = static_cast<int>(naxes.size());
    int status = 0;
    fits_set_compression_type(fptr, empty_image ? 0 : compression_type, &status);
    if (status != 0) throw std::runtime_error("Failed to set compression type");
    // Lossless (level 0) by default where the codec can be. Floats get the usual
    // quantization otherwise, as with astropy and fitsio.
    const bool lossless =
        compression_type == GZIP_1 || (compression_type == RICE_1 && !float_pixels);
    fits_set_quantize_level(fptr, req.has_qlevel ? req.qlevel : (lossless ? 0.0f : 4.0f), &status);
    fits_set_quantize_method(fptr, req.quantize_method, &status);
    fits_set_dither_seed(fptr, req.dither_seed, &status);
    if (status != 0) throw std::runtime_error("Failed to set compression quantization");
    if (empty_image) return;
    if (compression_type == PLIO_1 && float_pixels) {
        throw std::runtime_error("PLIO_1 compression algorithm does not support floating-point image data");
    }
    std::vector<long> tile = req.tile;
    if (tile.empty()) {
        tile.assign(naxis, 1);
        tile[0] = naxes[0];
        if (compression_type == HCOMPRESS_1) {
            // Its tiles have two sides: bands of 16 rows, like those of fpack.
            if (naxis < 2)
                throw std::runtime_error(
                    "HCOMPRESS compression requires a 2D or higher-dimensional image");
            tile[1] = std::min(naxes[1], 16L);
        }
    }
    fits_set_tile_dim(fptr, naxis, tile.data(), &status);
    if (status != 0) throw std::runtime_error("Failed to set tile dimensions");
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
            // compress= leaves tables as they are: the same schema as the
            // plain writer, or string cells lost their TDIM.
            nb::object schema_obj = nb::none();
            if (nb::hasattr(hdu_obj, "_schema")) {
                schema_obj = hdu_obj.attr("_schema");
                if (schema_obj.is_none()) schema_obj = nb::none();
            }
            (void)require_open_for_write();
            write_table_hdu(fptr, data_dict, header_dict, schema_obj, false, true);
            continue;
        }
        nb::object data_obj = hdu_pixels(hdu_obj);
        if (!data_obj.is_valid()) throw std::runtime_error("Compressed writing requires image data");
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
        // An image with a zero-length axis has no tiles. Like fpack, store
        // such an HDU uncompressed (it has no pixels to compress).
        const bool empty_image =
            std::find(naxes.begin(), naxes.end(), 0L) != naxes.end();
        // Everything but the header cards works on native buffers (`tensor`
        // keeps the payload alive), so it runs without the GIL.
        (void)require_open_for_write();
        std::optional<nb::gil_scoped_release> release;
        release.emplace();
        configure_image_compression(fptr, compression_type, request, float_pixels, naxes,
                                    empty_image);
        const ImageType type = compressed_image_type(dt);
        status = 0;
        fits_create_img(fptr, type.tile_bitpix, naxis, naxes.data(), &status);
        if (status != 0) throw_image_status("Error creating compressed image", status);
        // The cards come before the tiles: a header that outgrows its blocks
        // later would move all of them.
        release.reset();
        (void)require_open_for_write();
        write_compressed_header_mapping(fptr, hdu_field(hdu_obj, "header"));
        (void)require_open_for_write();
        release.emplace();
        long nelements = static_cast<long>(
            torchfits::detail::checked_nelements_product(naxes));
        std::vector<uint8_t> contig_buf;
        const void* pixels = torchfits::internal::ensure_c_contiguous_ndarray(
            tensor, nelements, contig_buf);
        write_pixels(fptr, type.datatype, 1, nelements, pixels, &status);
        if (status != 0) throw_image_status("Error writing compressed image", status);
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
    // sh:// commands).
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
    const ImageType type = compressed_image_type(dtype_);
    datatype_ = type.datatype;
    row_pixels_ = 1;
    for (int i = 1; i < naxis; ++i) row_pixels_ *= shape_[i];
    {
        nb::gil_scoped_release release;
        int status = create_fits_file(&fptr_, path_);
        if (status != 0) {
            drop_failed_open(&fptr_, status);
            throw_image_status("Error creating compressed image stream", status);
        }
        long naxes0[1] = {0};
        fits_create_img(fptr_, BYTE_IMG, 0, naxes0, &status);
        if (status != 0) {
            abandon();
            throw_image_status("Error creating primary HDU", status);
        }
        try {
            configure_image_compression(fptr_, compression_type, request, float_pixels, naxes,
                                        false);
        } catch (...) {
            abandon();
            throw;
        }
        fits_create_img(fptr_, type.tile_bitpix, naxis, naxes.data(), &status);
        // The tiles of HCOMPRESS_1 can be larger than what was asked for.
        const std::string slowest = "ZTILE" + std::to_string(naxis);
        LONGLONG tile_rows = 0;
        fits_read_key(fptr_, TLONGLONG, slowest.c_str(), &tile_rows, nullptr, &status);
        if (status != 0) {
            abandon();
            throw_image_status("Error creating compressed image", status);
        }
        tile_rows_ = std::min<int64_t>(tile_rows, shape_[0]);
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
        throw_image_status("Error reserving header space", status);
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
    const void* data = block.data();
    int status = 0;
    {
        nb::gil_scoped_release release;
        write_pixels(fptr_, datatype_, first, nelements, data, &status);
    }
    if (status != 0) throw_image_status("Error writing compressed image band", status);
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
    if (status != 0) throw_image_status("Error closing compressed image stream", status);
}

std::string FITSFile::read_header_to_string(int hdu_num) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    int status = 0;
    ensure_hdu(hdu_num, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    return core::header_text(fptr_);
}

} // namespace torchfits
