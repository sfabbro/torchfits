#pragma once

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/function.h>
#include <fitsio.h>
#include <unistd.h>

#include "core/fits_core.h"
#include "native_tensor.h"
#include "fits_file.h"
#include "security.h"

namespace torchfits {

struct HDUInfo {
    int index;
    std::string type;
    std::vector<std::tuple<std::string, std::string, std::string>> header;
};

int resolve_hdu_name_cached(const std::string& filename, const std::string& hdu_name);
std::pair<FITSFile*, std::vector<HDUInfo>> open_and_read_headers(const std::string& path, int mode);
// Write one string per table row to string column `colnum`, starting at
// `first_row`. Each row should already be padded to the column's full width.
// A binary column with TFORM rAw (w < r) holds r/w sub-strings per row, and
// CFITSIO counts TSTRING elements in sub-strings, so passing one element per
// row put the rows into the first row's sub-strings. Split each row into its
// w-character pieces in that case.
inline void write_string_rows(fitsfile* fptr, int colnum, LONGLONG first_row,
                              const std::vector<std::string>& rows, int* status) {
    if (*status != 0 || rows.empty()) return;
    int typecode = 0;
    LONGLONG repeat = 0;
    LONGLONG width = 0;
    int type_status = 0;
    fits_get_coltypell(fptr, colnum, &typecode, &repeat, &width, &type_status);
    std::vector<std::string> pieces;
    const std::vector<std::string>* out = &rows;
    if (type_status == 0 && width > 0 && repeat > width) {
        const LONGLONG nsub = repeat / width;
        pieces.reserve(rows.size() * static_cast<size_t>(nsub));
        for (const auto& row : rows) {
            for (LONGLONG k = 0; k < nsub; ++k) {
                const size_t off = static_cast<size_t>(k * width);
                // CFITSIO blank-pads a short element to the sub-string width.
                pieces.push_back(off < row.size()
                                     ? row.substr(off, static_cast<size_t>(width))
                                     : std::string());
            }
        }
        out = &pieces;
    }
    std::vector<const char*> ptrs;
    ptrs.reserve(out->size());
    for (const auto& s : *out) {
        ptrs.push_back(s.c_str());
    }
    fits_write_col(fptr, TSTRING, colnum, first_row, 1, static_cast<LONGLONG>(out->size()),
                   const_cast<char**>(ptrs.data()), status);
}

// Reject header values the card writers refuse, before anything is written.
void validate_header_values(nb::dict header);
void validate_hdu_list_headers(nb::list hdus);
// Write one keyword value card (not HISTORY/COMMENT): bool, str (long values
// as LONGSTRN CONTINUE chains), int of any size, float, complex, or None for
// an undefined value -- every value read_header produces. Throws for any
// other type; CFITSIO failures land in *status. The card replaces the first
// card of that name, or with append=true is added after the last card.
void update_header_value(fitsfile* fptr, const std::string& key, nb::handle value,
                         const char* comment, int* status, bool append = false);
// Write a header card list (objects with key/value[/comment] attributes, or
// (key, value[, comment]) tuples) to the current HDU, as write_hdu_header_cards
// does: HISTORY/COMMENT and CONTINUE value cards are appended, other keys
// updated, structural keys skipped. Needs the GIL; throws on any failure.
void write_header_card_list(fitsfile* fptr, nb::handle cards);
// Write an image HDU's header mapping (structural keys skipped), as the
// uncompressed HDU-list writer does. Needs the GIL; throws on failure.
void write_image_header_mapping(fitsfile* fptr, nb::handle header_obj);
// release_gil: run the table creation and data writes without the GIL (the
// caller must hold it on entry and own fptr exclusively; a FITSFile caller
// holds its lock, see FITSFile::lock_io_holding_gil).
void write_table_hdu(fitsfile* fptr, nb::dict tensor_dict, nb::dict header, nb::object schema_obj, bool is_ascii,
                     bool release_gil = false);
void write_table_hdu(fitsfile* fptr, nb::dict tensor_dict, nb::dict header);
// Shared owner of a Python FITSFile's fitsfile*. Throws if the handle is
// closed; keeps it open while held (see FITSFile::share_fptr).
std::shared_ptr<fitsfile> share_fptr_from_python_object(nanobind::object obj);

// Run fn(fitsfile*) on a Python FITSFile's handle with the GIL released and the
// handle's I/O lock held for the whole call. CFITSIO keeps one current-HDU
// cursor per fitsfile, so a borrower that drives it (a TableReader moving to
// its HDU and reading rows) must not interleave with another thread's use of
// the same handle. fn must not touch Python objects; the caller's `obj`
// reference keeps the FITSFile alive, and the lock defers a concurrent close().
//
// The borrower is a TableReader, which also reads the file by *name* (pread,
// mmap, extent checks). Once the path has been replaced it would read the new
// file's bytes with the old handle's geometry and return garbage, so the call
// is refused -- before fn, and after it in case the replace landed mid-read.
template <class F>
void with_locked_fptr_from_python_object(nanobind::object obj, F&& fn) {
    FITSFile& file = nanobind::cast<FITSFile&>(obj);
    nanobind::gil_scoped_release release;
    file.with_open_fptr([&](fitsfile* fptr) {
        static const char* kReplaced =
            "FITS file was replaced on disk after this handle was opened; "
            "reopen it to read the current file";
        if (!file.path_names_open_file()) throw std::runtime_error(kReplaced);
        fn(fptr);
        if (!file.path_names_open_file()) throw std::runtime_error(kReplaced);
    });
}

void invalidate_shared_meta(const std::string& filename);
void clear_shared_read_meta_cache();

// Drop every thread's cached TableReader for `filename` (defined in
// table_bindings.cpp). Writers call this, because these readers know the rows
// and columns that the file had before, and keep it open for nothing.
void evict_cached_reader(const std::string& filename);
// Drop every thread's cached TableReaders (clear_shared_read_meta_cache).
void evict_all_cached_readers();

// Create `path` like fits_create_file, except that a name
// needs_literal_disk_name() flags is created with fits_create_diskfile. CFITSIO's leading '!' (replace an existing
// file) is honoured for those names too: the existing file is moved aside,
// and removed only once the create has succeeded (put back otherwise), so a
// name CFITSIO refuses (longer than FLEN_FILENAME - 1) deletes nothing. The
// literal name follows the clobber prefix (clobber_prefix_length).
TORCHFITS_CORE_API int create_fits_file(fitsfile** fptr, const std::string& path);

// Open the file a read of `path` opens (core::open_fits_readonly): a local
// name without a trailing [...] section is the file's literal name. Through
// fits_open_file's extended-syntax parse, "x.fits " (trailing blanks
// dropped), "x.fits+1" (HDU 1 of x.fits) and "file:x.fits" (x.fits) edited
// another file than the one every read and create of the same name uses.
inline void open_fits_readwrite_raw(fitsfile** fptr, const std::string& path, int* status) {
    if (check_open_name(path) != std::string::npos) {
        refuse_name(path, "an edit cannot be limited to the section of an image; see write_subset");
    }
    if (has_cfitsio_extended_filename_syntax(path)) {
        fits_open_file(fptr, as_file_name(path).c_str(), 1 /* READWRITE */, status);
    } else {
        fits_open_diskfile(fptr, path.c_str(), 1 /* READWRITE */, status);
    }
}

// A failed CFITSIO open can leave *fptr set (e.g. a compression spec that
// fails to parse after the file was opened); close it so no caller leaks the
// handle or reads a half-initialized one.
inline void drop_failed_open(fitsfile** fptr, int status) {
    if (status != 0 && *fptr != nullptr) {
        int close_status = 0;
        fits_close_file(*fptr, &close_status);
        *fptr = nullptr;
    }
}

// Open `path` for writing. A caller that gets a status has no handle to close.
inline int open_fits_for_write(fitsfile** fptr, const std::string& path) {
    int status = 0;
    *fptr = nullptr;
    open_fits_readwrite_raw(fptr, path, &status);
    drop_failed_open(fptr, status);
    return status;
}

} // namespace torchfits
