#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <optional>
#include <array>
#include <tuple>
#include <cstdint>
#include <sys/stat.h>
#include <sys/types.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <fitsio.h>

#include "core/fits_core.h"
#include "native_tensor.h"

namespace nb = nanobind;

namespace torchfits {
namespace detail {
class Image;
}

class FITSFile {
public:
    FITSFile(const char* filename, int mode);
    ~FITSFile();
    // Closes (or, with borrowers, flushes) the file. For a write handle a
    // failed final flush/close throws std::runtime_error: the file on disk is
    // incomplete. Read handles never throw here.
    void close();

    fitsfile* get_fptr() const { return fptr_; }

    // Take io_mutex_ from a thread that holds the GIL, waiting for it with the
    // GIL released. The write paths hold io_mutex_ while they give the GIL up
    // for the CFITSIO writes and take it back for the header cards, so a
    // thread blocking on the lock with the GIL held would deadlock against
    // them. Callers without the GIL lock io_mutex_ directly.
    std::unique_lock<std::recursive_mutex> lock_io_holding_gil() const {
        std::unique_lock<std::recursive_mutex> lock(io_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) {
            nanobind::gil_scoped_release release;
            lock.lock();
        }
        return lock;
    }
    int get_start_hdu() const { return start_hdu_; }

    // For code that drives CFITSIO on this handle directly (bindings, table
    // readers). Throws on a closed handle instead of handing out nullptr. The
    // returned owner keeps the fitsfile open until the borrower drops it, so a
    // close() while a TableReader still uses the handle is deferred, not a
    // use-after-free.
    // Called with the GIL held (share_fptr_from_python_object).
    std::shared_ptr<fitsfile> share_fptr() {
        auto lock = lock_io_holding_gil();
        if (!fptr_) throw std::runtime_error("FITSFile is closed");
        return fptr_owner_;
    }

    // Run fn(fitsfile*) under the handle lock; throws on a closed handle.
    template <class F>
    auto with_open_fptr(F&& fn) {
        std::lock_guard<std::recursive_mutex> lock(io_mutex_);
        if (!fptr_) throw std::runtime_error("FITSFile is closed");
        return fn(fptr_);
    }

    // Run fn() under the handle's I/O lock whether or not the handle is still
    // open. A persistent TableReader keeps the fitsfile alive past close()
    // (share_fptr) and must keep serializing its cursor use with every other
    // borrower of the same handle.
    template <class F>
    auto with_io_lock(F&& fn) {
        std::lock_guard<std::recursive_mutex> lock(io_mutex_);
        return fn();
    }

    // The version of the file this read-only handle opened (its descriptor's
    // fstat), or false when it has none (write handles, URLs).
    bool open_version(detail::FileVersion* out) const {
        if (mode_ != 0 || !open_identity_valid_) return false;
        *out = open_version_;
        return true;
    }

    // 0-based index of the first HDU named `name` (EXTNAME/HDUNAME, as
    // fits_movnam_hdu matches), resolved on this handle. The path's
    // hdu_name_cache is consulted and filled only while it describes the file
    // this handle opened, so the answer always belongs to this handle's file.
    int resolve_hdu_name(const std::string& name);

    // False when this read-only handle's path now names a different file than
    // the one it opened (an out-of-band replace: new inode, size or mtime).
    // Borrowers that also read the path directly -- a TableReader's pread/mmap
    // paths reopen it by name -- would then mix the replacement's bytes with
    // this handle's geometry. True for write handles, names whose identity was
    // not captured, and a path that no longer exists (nothing to mix in).
    bool path_names_open_file() const;

    // The same test for an already-resolved file: false when st (an fstat of
    // a descriptor opened on this handle's path) is not the file this
    // read-only handle opened. A TableReader on this handle vets the
    // descriptor it pins for its raw reads with it.
    bool names_open_file(const struct stat& st) const;

    void ensure_hdu(int hdu_num, int* status);

    // The image in an HDU, for reads that do not need this handle and its lock
    // any more. It is the file that the handle opened, as it is now. When it
    // `copies`, see detail::Image::open.
    std::shared_ptr<const detail::Image> image(int hdu_num, bool copies = true);
    bool write_image(nb::ndarray<> tensor);
    std::vector<std::tuple<std::string, std::string, std::string>> get_header(int hdu_num);
    std::vector<long> get_shape(int hdu_num);
    int get_dtype(int hdu_num);
    int get_num_hdus();
    std::string get_hdu_type(int hdu_num);
    bool write_hdus(nb::list hdus, bool overwrite);
    // write_hdus, optionally stamping DATASUM/CHECKSUM on every HDU in the
    // same handle (no second open and read of the file).
    bool write_hdu_list(nb::list hdus, bool checksum);
    // One image HDU: create it, write `header_obj` (a mapping) and `cards_obj`
    // (a card list), the pixels and, with `checksum`, the checksum cards.
    // Either handle may be invalid/None.
    void write_image_hdu(nb::ndarray<> tensor, nb::handle header_obj,
                         nb::handle cards_obj, bool checksum);
    bool write_hdus_compressed_images(nb::list hdus, int compression_type);
    std::string read_header_to_string(int hdu_num);

private:
    // Write paths: the open handle's owner, or throw "FITSFile is closed".
    // io_mutex_ is recursive and the writers run Python code with the GIL
    // (to_tensor(), header values, GC finalizers), so that code can close()
    // this handle on the writing thread itself. The writer holds the returned
    // owner (close() then only flushes and the fitsfile stays valid) and
    // calls this again after every point where Python could have run.
    std::shared_ptr<fitsfile> require_open_for_write() const {
        if (!fptr_ || !fptr_owner_) throw std::runtime_error("FITSFile is closed");
        return fptr_owner_;
    }
    // Identity of the file this handle opened, captured in the constructor.
    // A handle is allowed to outlive the file it opened, and the SharedReadMeta
    // it publishes into is shared with every *other* reader, whose handles
    // describe the file as it is now. Comparing the two is what keeps a stale
    // handle from writing what it knows into the slot the replacement owns.
    void capture_open_identity();
    // True when this handle still describes the generation shared_meta_ names.
    // The caller holds shared_meta_->mutex.
    bool owns_current_generation_locked() const;
    std::string filename_;
    int mode_;
    fitsfile* fptr_ = nullptr;
    // Owns fptr_; its deleter closes the file. Shared with borrowers.
    std::shared_ptr<fitsfile> fptr_owner_;
    // Write handles: the deleter's fits_close_file status. CFITSIO flushes
    // its last buffered blocks there, so a full disk, quota, EIO or
    // RLIMIT_FSIZE failure shows up only in this status (close() throws).
    std::shared_ptr<int> write_close_status_;
    int start_hdu_ = 1;
    int current_hdu_ = 1;
    bool open_identity_valid_ = false;
    detail::FileVersion open_version_;
    std::shared_ptr<detail::SharedReadMeta> shared_meta_;
    // The image that was read last through a read-only handle.
    std::shared_ptr<const detail::Image> image_;
    int image_hdu_ = -1;
    // CFITSIO exposes one mutable current-HDU cursor per fitsfile handle.
    // Persistent FITSFile objects are shared by Python threads, so every
    // public operation and close() must serialize over that cursor/cache.
    mutable std::recursive_mutex io_mutex_;
};

// Incremental tile-compressed image writer behind torchfits.image.writer(
// compress=...): one handle on a new file (an empty primary plus one
// compressed image HDU) that takes bands of whole tile rows along the slowest
// axis, in order, each encoded on several threads like a whole-image write.
// Memory stays at one band. The Python layer replays the full header card
// list and stamps checksums after close(), into the `reserve_keys` cards of
// header space kept free here.
class ImageStreamWriter {
public:
    // `shape` in tensor axis order; `storage` the pixel dtype blocks arrive
    // in (uint8, int8, int16, uint16, int32, float32, float64);
    // `options` the write(compress=) per-HDU mapping (tile_dims, ...);
    // `header` a mapping written now (scale cards excluded by the caller).
    ImageStreamWriter(const std::string& path, const std::vector<int64_t>& shape,
                      const std::string& storage, int compression_type, nb::handle options,
                      nb::handle header, int reserve_keys);
    ~ImageStreamWriter();
    ImageStreamWriter(const ImageStreamWriter&) = delete;
    ImageStreamWriter& operator=(const ImageStreamWriter&) = delete;
    // Rows [first_row, first_row + block.shape[0]) of the image; first_row
    // must equal rows_written() and the band must hold whole tile rows.
    void write_rows(nb::ndarray<> block, int64_t first_row);
    // Flush and close; throws when CFITSIO reports a failure.
    void close();
    int64_t rows_written() const { return rows_written_; }
    int64_t tile_rows() const { return tile_rows_; }
    bool closed() const { return fptr_ == nullptr; }

private:
    void abandon();
    std::string path_;
    std::vector<int64_t> shape_;
    nb::dlpack::dtype dtype_{};
    fitsfile* fptr_ = nullptr;
    int datatype_ = TFLOAT;
    int64_t row_pixels_ = 1;
    int64_t tile_rows_ = 1;
    int64_t rows_written_ = 0;
    std::mutex mutex_;
};

} // namespace torchfits
