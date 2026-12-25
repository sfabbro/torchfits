#pragma once

#include <fitsio.h>

#include <stdexcept>
#include <string>
#include <utility>

#include "core/fits_core.h"

namespace torchfits {

// A data unit that runs past the end of its file: the file was cut short,
// usually an interrupted download or copy. Bound so that Python sees
// torchfits.TruncatedFITSError with the HDU (0-based) set (table_bindings.cpp),
// as a cut header is reported (_hdu_lookup.format_error).
struct DataUnitTruncated : std::runtime_error {
    DataUnitTruncated(const std::string& what, std::string path_, int hdu_)
        : std::runtime_error(what), path(std::move(path_)), hdu(hdu_) {}
    std::string path;
    int hdu;
};

// An edit made in place stops at a data unit cut inside its data. CFITSIO
// completes the current HDU's data unit whenever a handle open for writing
// leaves it -- when it closes, or moves to another HDU (ffchdu -> ffpdfl) --
// and writes the records a cut file lacks as zeros: the file would then read
// as whole, with zeros for the data it lost. When the data unit of the HDU
// the handle is on runs past the end of the file, this closes the handle with
// an error status, which makes CFITSIO leave it alone, sets `fptr` to null,
// and throws DataUnitTruncated. Call it before anything is written, once the
// handle is on the HDU to edit, or wherever a failed move towards it stopped
// (CFITSIO steps through the HDUs it has not read yet, and stops at a cut
// one). A file that ends inside the fill after the data is whole: the close
// writes the fill.
inline void refuse_cut_data_unit(fitsfile*& fptr, const std::string& path) {
    if (fptr == nullptr || fptr->Fptr == nullptr) return;
    const FITSfile* file = fptr->Fptr;
    if (file->datastart < 0) return;  // DATA_UNDEFINED: no header read yet
    // An image's heapstart is its data size. A table's is THEAP once read,
    // which counts the gap before the heap twice with PCOUNT.
    const LONGLONG declared = file->hdutype == IMAGE_HDU
                                  ? file->heapstart + file->heapsize
                                  : file->rowlength * file->numrows + file->heapsize;
    const LONGLONG present = file->logfilesize - file->datastart;
    if (present >= declared) return;
    const int hdu = file->curhdu;
    const std::string what = "data truncated (" + std::to_string(present > 0 ? present : 0) +
                             " of " + std::to_string(declared) + " bytes)";
    int status = READ_ERROR;  // any error: ffchdu writes nothing
    fits_close_file(fptr, &status);
    fptr = nullptr;
    throw DataUnitTruncated(what, path, hdu);
}

// Owns a handle that writes. Those that only read come from detail::open_for_reading.
struct FitsHandleGuard {
    fitsfile* fptr = nullptr;

    FitsHandleGuard() = default;
    FitsHandleGuard(const FitsHandleGuard&) = delete;
    FitsHandleGuard& operator=(const FitsHandleGuard&) = delete;

    ~FitsHandleGuard() { release(); }

    // Close a handle that wrote, and throw when CFITSIO could not flush its
    // last buffered blocks (disk full, quota, EIO, RLIMIT_FSIZE): the file is
    // then incomplete. The destructor's release() ignores the status, so
    // write paths call this on success.
    void close_checked(const char* what) {
        if (!fptr) return;
        int status = 0;
        fits_close_file(fptr, &status);
        fptr = nullptr;
        if (status != 0) {
            char err_text[FLEN_STATUS];
            fits_get_errstatus(status, err_text);
            throw std::runtime_error(
                std::string("Failed to finish ") + what + ": status=" +
                std::to_string(status) + " msg=" + err_text +
                " (the file is incomplete: disk full, quota or file-size limit?)");
        }
    }

    void release() {
        if (!fptr) return;
        int status = 0;
        fits_close_file(fptr, &status);
        fptr = nullptr;
    }
};

}  // namespace torchfits
