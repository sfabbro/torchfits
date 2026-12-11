#include <string>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_set>
#include <limits>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/unordered_map.h>
#undef READONLY
#include <fitsio.h>

#include "native_tensor.h"
#include "fits_handle.h"
#include "table_types.h"
#include "nb_ndarray_utils.h"
#include "table_reader.h"
#include "security.h"
#include "fits_rw.h"
#include "table_ops.h"
#include "table_pack.h"
#include "column_names.h"

namespace nb = nanobind;

// CFITSIO internals (fitsio2.h, which has no C++ linkage guards) used to
// rewrite a table's rows in place when its descriptors widen to 'Q'.
extern "C" {
int ffgbyt(fitsfile* fptr, LONGLONG nbytes, void* buffer, int* status);
int ffpbyt(fitsfile* fptr, LONGLONG nbytes, void* buffer, int* status);
int ffiblk(fitsfile* fptr, long nblock, int headdata, int* status);
int ffshft(fitsfile* fptr, LONGLONG firstbyte, LONGLONG nbytes, LONGLONG nshift, int* status);
}

namespace {

// Shared ndarray/string helpers live in internal_utils.h (single definition
// for the image and table write paths).
using torchfits::internal::ndarray_is_c_contiguous;
using torchfits::internal::ensure_c_contiguous_ndarray;
using torchfits::internal::require_cpu_ndarray;
using torchfits::internal::pad_fits_strings;

// CFITSIO datatype describing a numeric VLA row payload as it sits in memory,
// or 0 if unsupported. fits_write_col reads nelements * sizeof(datatype)
// bytes, so passing the column's base type for a narrower payload (int8 rows
// on a 'PD' column) reads past the buffer; passing the payload's own type lets
// CFITSIO convert to the column type instead.
int vla_payload_fits_type(const nb::dlpack::dtype& dt, int base_type) {
    using code = nb::dlpack::dtype_code;
    if (dt.code == (uint8_t)code::Bool && dt.bits == 8) return TBYTE;
    if (dt.code == (uint8_t)code::UInt) {
        switch (dt.bits) {
            case 8: return TBYTE;
            case 16: return TUSHORT;
            case 32: return TUINT;
            case 64: return TULONGLONG;
        }
    } else if (dt.code == (uint8_t)code::Int) {
        switch (dt.bits) {
            // Same bytes either way on a 'B' column (as the fixed-width path
            // writes int8); elsewhere convert by value.
            case 8: return base_type == TBYTE ? TBYTE : TSBYTE;
            case 16: return TSHORT;
            case 32: return TINT;
            case 64: return TLONGLONG;
        }
    } else if (dt.code == (uint8_t)code::Float) {
        if (dt.bits == 32) return TFLOAT;
        if (dt.bits == 64) return TDOUBLE;
    } else if (dt.code == (uint8_t)code::Complex) {
        if (dt.bits == 64) return TCOMPLEX;
        if (dt.bits == 128) return TDBLCOMPLEX;
    }
    return 0;
}

// True for a 'B' column using the signed-byte convention (TSCAL = 1,
// TZERO = -128), which CFITSIO reports as equivalent type TSBYTE.
bool column_is_signed_byte(fitsfile* fptr, int colnum) {
    int eq_type = 0;
    int st = 0;
    fits_get_eqcoltype(fptr, colnum, &eq_type, nullptr, nullptr, &st);
    return st == 0 && eq_type == TSBYTE;
}

// CFITSIO entry points (fits_close_file included) may return immediately
// when *status != 0, so unwinding with the poisoned status would leak the
// handle. Error paths close with a fresh status; only the success-path
// close reuses &status so flush failures still surface.
inline void close_file_ignore_status(fitsfile* fptr) {
    if (!fptr) return;
    int close_status = 0;
    fits_close_file(fptr, &close_status);
}

void rollback_inserted_rows(fitsfile* fptr, long start_row, long num_rows) {
    int st = 0;
    fits_delete_rows(fptr, start_row, num_rows, &st);
    int close_status = 0;
    fits_close_file(fptr, &close_status);
}

// Open ``filename`` read-write positioned on table HDU ``hdu_num`` (0-based),
// or throw. Touches no Python object, so it runs without the GIL.
fitsfile* open_table_hdu_for_write(const char* filename, int hdu_num) {
    fitsfile* fptr = nullptr;
    int status = torchfits::open_fits_for_write(&fptr, filename ? filename : "", /*wait_for_readers=*/true);
    if (status != 0) {
        char err_msg[FLEN_STATUS];
        fits_get_errstatus(status, err_msg);
        throw std::runtime_error(
            std::string("Failed to open FITS file for writing: ") + err_msg
        );
    }
    fits_movabs_hdu(fptr, hdu_num + 1, nullptr, &status);
    if (status != 0) {
        close_file_ignore_status(fptr);
        throw std::runtime_error("Failed to move to table HDU");
    }
    return fptr;
}

// ---------------------------------------------------------------------------
// Column-name resolution policy for the mutation paths
// ---------------------------------------------------------------------------
//
// append_rows, populate_rows (update_rows/insert_rows), rename_columns and
// drop_columns all resolve a caller-supplied name with resolve_column_number:
// the exact name a reader gives the column first (so COL<n> reaches a column
// with no or a repeated TTYPE), then fits_get_colnum(..., CASEINSEN, ...) --
// CFITSIO's case-INsensitive match, which is what the FITS standard asks of a
// TTYPE reference.
//
// Every torchfits READ path is exact-match instead: TableReader::read_columns
// compares `columns_[i].name == name`, and TableReader::update_rows_mmap
// builds its column_map from the same exact strings. So a name these four
// functions accept can be invisible to read_fits_table_rows and to the mmap
// writer. Measured on a legal table with TTYPE 'FLUX': _C.update_fits_table_rows
// and _C.append_fits_table_rows both accept {'flux': ...} and write it into
// FLUX, while _C.read_fits_table_rows(path, hdu, ['flux']) raises
// "Column not found: flux. Available columns: FLUX, MAG".
//
// This is contained, not user-visible: all five Python entry points
// (table.update_rows / append_rows / insert_rows / rename_columns /
// drop_columns) validate the caller's names against the header first and
// raise KeyError on a case mismatch -- _table/mutation.py:407 (update),
// :575 (rename), :610 (drop), _table/_mutation_coerce.py:201 (append/insert)
// -- so the supported API is case-sensitive on both sides and cannot reach
// the mismatch.
//
// Do not "fix" this by switching these four to EXACT: the policies would still
// disagree, only in the other direction. Any new name resolution here has to
// pick a policy deliberately and say which one it picked.

// The names the readers give the columns of the current table HDU: TTYPEn,
// or COL<n> when TTYPEn is missing, empty or repeats an earlier column's name
// (TableReader / fits_schema._reader_column_name).
std::vector<std::string> reader_column_names(fitsfile* fptr) {
    std::vector<std::string> names;
    int ncols = 0;
    int nst = 0;
    fits_get_num_cols(fptr, &ncols, &nst);
    if (nst != 0 || ncols <= 0) return names;
    names.reserve(static_cast<size_t>(ncols));
    std::unordered_set<std::string> seen;
    for (int c = 1; c <= ncols; ++c) {
        char keyname[FLEN_KEYWORD];
        char value[FLEN_VALUE] = {0};
        int kst = 0;
        fits_make_keyn("TTYPE", c, keyname, &kst);
        fits_read_key(fptr, TSTRING, keyname, value, nullptr, &kst);
        names.push_back(torchfits::reader_column_name(
            kst == 0 ? std::string(value) : std::string(), c, seen));
    }
    fits_clear_errmsg();
    return names;
}

// Resolve a caller-supplied column name to its 1-based number: the reader
// name (reader_column_names, exact match) first, then fits_get_colnum
// (CASEINSEN) as before. CFITSIO knows a TTYPE-less column only by its number
// and reports a repeated name as not unique, so without the first step every
// mutation refused the name a read returned for such a column.
// On failure sets *status like fits_get_colnum and returns 0.
int resolve_column_number(fitsfile* fptr, const std::vector<std::string>& reader_names,
                          const std::string& name, int* status) {
    if (*status != 0) return 0;
    for (size_t i = 0; i < reader_names.size(); ++i) {
        if (reader_names[i] == name) return static_cast<int>(i + 1);
    }
    int colnum = 0;
    int st = 0;
    fits_get_colnum(fptr, CASEINSEN, const_cast<char*>(name.c_str()), &colnum, &st);
    if (st == 0) return colnum;
    *status = st;
    return 0;
}

// append_rows / insert_rows pass None for a column the caller omitted that
// has an undefined value (an integer column with TNULLn, or a float column).
// fits_write_col_null stores that value as-is: TNULL is a stored value, and
// writing it as data applied TZERO / TSCAL to it (TZERO = 5, TNULL = 7 stored
// 2, which reads back as the valid 7.0 instead of null). Returns the number
// of elements to null, or throws when the column has no undefined value.
long null_fill_elements(fitsfile* fptr, int colnum, int typecode, long repeat,
                        long num_rows, const std::string& col_name) {
    if (typecode < 0 || typecode == TSTRING || typecode == TBIT || typecode == TLOGICAL) {
        throw std::runtime_error("No undefined value to fill column " + col_name);
    }
    if (typecode != TFLOAT && typecode != TDOUBLE && typecode != TCOMPLEX &&
        typecode != TDBLCOMPLEX) {
        char keyname[FLEN_KEYWORD];
        LONGLONG tnull = 0;
        int kst = 0;
        fits_make_keyn("TNULL", colnum, keyname, &kst);
        fits_read_key(fptr, TLONGLONG, keyname, &tnull, nullptr, &kst);
        if (kst != 0) {
            fits_clear_errmsg();
            throw std::runtime_error("No TNULL to fill column " + col_name);
        }
    }
    return num_rows * (repeat > 0 ? repeat : 1);
}

// ---------------------------------------------------------------------------
// 'P' -> 'Q' heap descriptors
// ---------------------------------------------------------------------------
//
// A row writer (stream batches, append/insert/update rows) cannot know the
// final heap size when the table is created, so the table starts with 32-bit
// 'P' descriptors. Before a write would carry the heap past 2^31 - 1 bytes
// (or store a row of more than 2^31 - 1 elements) in a 'P' column, every 'P'
// column of the HDU is widened to 'Q' in place, the way CFITSIO's own
// fits_insert_col makes room: blocks are inserted after the HDU if needed,
// the heap is shifted down by the extra row bytes (offsets are relative to
// the heap start, so they stay valid), and the rows are rewritten from the
// last one back, each 8-byte (length, offset) pair widened to 16 bytes.
// TFORMn and NAXIS1 change; THEAP moves with the heap when present.
// Returns true when the HDU was rewritten.
bool promote_vla_descriptors_to_q(fitsfile* fptr, int* status) {
    if (*status > 0) return false;
    // Sync NAXIS2/PCOUNT with rows and heap written on this handle so far:
    // the re-parse at the end derives the layout from the cards.
    fits_set_hdustruc(fptr, status);
    if (*status > 0) return false;
    FITSfile* f = fptr->Fptr;
    if (f->hdutype != BINARY_TBL || f->tableptr == nullptr) return false;

    struct Field {
        LONGLONG offset;  // in the old row
        LONGLONG width;   // old bytes
        bool widen;       // a 'P' descriptor
    };
    std::vector<Field> fields;
    std::vector<int> widened;
    for (int c = 0; c < f->tfield; ++c) {
        const tcolumn& tc = f->tableptr[c];
        const bool widen =
            tc.tdatatype < 0 && torchfits::table_pack::vla_descriptor(tc.tform) == 'P';
        if (widen) widened.push_back(c + 1);
        fields.push_back({tc.tbcol, 0, widen});
    }
    if (widened.empty()) return false;
    const LONGLONG naxis1 = f->rowlength;
    const LONGLONG naxis2 = f->numrows;
    // Field widths from the byte offsets (row order is column order).
    for (size_t i = 0; i < fields.size(); ++i) {
        const LONGLONG end = i + 1 < fields.size() ? fields[i + 1].offset : naxis1;
        fields[i].width = end - fields[i].offset;
        if (fields[i].widen && fields[i].width != 8) {
            *status = BAD_TFORM;
            return false;
        }
    }
    const LONGLONG extra = 8 * static_cast<LONGLONG>(widened.size());
    const LONGLONG new_naxis1 = naxis1 + extra;
    const LONGLONG nadd = extra * naxis2;

    if (nadd > 0) {
        // Room for the wider rows: same steps as fficls (editcol.c).
        const LONGLONG datasize = f->heapstart + f->heapsize;
        const LONGLONG freespace = ((datasize + 2879) / 2880) * 2880 - datasize;
        if (freespace - nadd < 0) {
            const long nblock = static_cast<long>((nadd - freespace + 2879) / 2880);
            if (ffiblk(fptr, nblock, 1, status) > 0) return false;
        }
        if (f->heapsize > 0) {
            if (ffshft(fptr, f->datastart + f->heapstart, f->heapsize, nadd, status) > 0) {
                return false;
            }
        }
        f->heapstart += nadd;
        int tstatus = 0;
        fits_modify_key_lng(fptr, "THEAP", f->heapstart, "&", &tstatus);

        // Rewrite the rows, last chunk first: new row r starts at
        // r * new_naxis1 >= r * naxis1, so a chunk never overwrites an old
        // row that is still to be read.
        constexpr LONGLONG kChunkBytes = 4LL << 20;
        const LONGLONG chunk_rows = std::max<LONGLONG>(1, kChunkBytes / new_naxis1);
        std::vector<uint8_t> in(static_cast<size_t>(std::min(chunk_rows, naxis2) * naxis1));
        std::vector<uint8_t> out(static_cast<size_t>(std::min(chunk_rows, naxis2) * new_naxis1));
        for (LONGLONG end_row = naxis2; end_row > 0 && *status <= 0;) {
            const LONGLONG first = std::max<LONGLONG>(0, end_row - chunk_rows);
            const LONGLONG n = end_row - first;
            ffmbyt(fptr, f->datastart + first * naxis1, /*REPORT_EOF*/ 0, status);
            ffgbyt(fptr, n * naxis1, in.data(), status);
            if (*status > 0) break;
            for (LONGLONG r = 0; r < n; ++r) {
                const uint8_t* src = in.data() + r * naxis1;
                uint8_t* dst = out.data() + r * new_naxis1;
                for (const Field& fd : fields) {
                    if (!fd.widen) {
                        std::memcpy(dst, src + fd.offset, static_cast<size_t>(fd.width));
                        dst += fd.width;
                        continue;
                    }
                    for (int half = 0; half < 2; ++half) {
                        // Big-endian 32-bit field -> big-endian 64-bit field.
                        const uint8_t* p = src + fd.offset + 4 * half;
                        std::memset(dst, 0, 4);
                        std::memcpy(dst + 4, p, 4);
                        dst += 8;
                    }
                }
            }
            ffmbyt(fptr, f->datastart + first * new_naxis1, /*IGNORE_EOF*/ 1, status);
            ffpbyt(fptr, n * new_naxis1, out.data(), status);
            end_row = first;
        }
    }

    for (int colnum : widened) {
        char keyname[FLEN_KEYWORD];
        char value[FLEN_VALUE] = {0};
        fits_make_keyn("TFORM", colnum, keyname, status);
        fits_read_key(fptr, TSTRING, keyname, value, nullptr, status);
        const std::string q = torchfits::table_pack::tform_with_q_descriptor(value);
        fits_modify_key_str(fptr, keyname, q.c_str(), "&", status);
    }
    fits_modify_key_lng(fptr, "NAXIS1", new_naxis1, "&", status);
    // Re-parse the header: column offsets, row length and heap start.
    fits_set_hdustruc(fptr, status);
    return *status <= 0;
}

}  // namespace



void write_fits_table(const char* filename, nb::dict tensor_dict, nb::dict header, bool overwrite, nb::object schema_obj, const std::string& table_type,
                      nb::object cards, bool checksum) {
    // The payload is converted with the GIL held; creating the file, writing
    // the table data and closing (flushing) it run without it.
    torchfits::check_fits_filename_security(filename ? filename : "");
    fitsfile* fptr;
    int status = 0;

    {
        nb::gil_scoped_release release;
        if (overwrite) {
            std::string path = filename ? filename : "";
            if (!path.empty() && path[0] != '!') {
                path = "!" + path;
            }
            status = torchfits::create_fits_file(&fptr, path);
        } else {
            status = torchfits::create_fits_file(&fptr, filename ? filename : "");
        }
    }

    if (status != 0) {
        throw std::runtime_error("Failed to open FITS file for writing");
    }

    try {
        bool is_ascii = false;
        std::string kind = table_type;
        for (auto& c : kind) {
            c = std::tolower(static_cast<unsigned char>(c));
        }
        if (kind == "ascii") {
            is_ascii = true;
        } else if (kind != "binary") {
            // Unknown table types must fail loudly (the catch below closes the
            // handle): silently treating a typo as "binary" is a write-path
            // type fallthrough.
            throw std::invalid_argument(
                std::string("Unknown table_type '") + table_type +
                "' (expected 'binary' or 'ascii')");
        }
        torchfits::write_table_hdu(fptr, tensor_dict, header, schema_obj, is_ascii, true);
        if (!cards.is_none()) {
            torchfits::write_header_card_list(fptr, cards);
        }
        if (checksum) {
            nb::gil_scoped_release release;
            // Every HDU, as write(checksum=True) stamps them: the table, then
            // the empty primary fits_create_tbl made.
            fits_write_chksum(fptr, &status);
            int hdutype = 0;
            if (status == 0) fits_movabs_hdu(fptr, 1, &hdutype, &status);
            if (status == 0) fits_write_chksum(fptr, &status);
            if (status != 0) throw std::runtime_error("Failed to write FITS checksums");
        }
    } catch (...) {
        int close_status = 0;
        fits_close_file(fptr, &close_status);
        throw;
    }

    {
        nb::gil_scoped_release release;
        fits_close_file(fptr, &status);
    }
    if (status != 0) {
        throw std::runtime_error("Failed to close FITS file after writing table (data may be incomplete)");
    }
}
long infer_num_rows_from_payload(nb::dict tensor_dict) {
    long num_rows = 0;
    if (tensor_dict.size() <= 0) {
        return 0;
    }

    // None marks an omitted column to fill with its undefined value; the
    // row count comes from the first real payload.
    nb::handle first_obj;
    for (auto item : tensor_dict) {
        if (!item.second.is_none()) {
            first_obj = item.second;
            break;
        }
    }
    if (!first_obj.is_valid()) {
        return 0;
    }
    if (nb::isinstance<nb::list>(first_obj)) {
        nb::list lst = nb::cast<nb::list>(first_obj);
        return static_cast<long>(lst.size());
    }
    if (nb::isinstance<nb::tuple>(first_obj)) {
        nb::tuple tup = nb::cast<nb::tuple>(first_obj);
        return static_cast<long>(tup.size());
    }
    if (nb::isinstance<nb::str>(first_obj) || nb::isinstance<nb::bytes>(first_obj)) {
        return 1;
    }

    nb::ndarray<> first_col = nb::cast<nb::ndarray<>>(first_obj);
    int ndim = first_col.ndim();
    if (ndim == 0) {
        return 1;
    }
    return static_cast<long>(first_col.shape(0));
}

namespace {

// A payload this function rejects must leave the file exactly as it found it.
// CFITSIO has no rollback and the caller closes the handle on the error path,
// which flushes whatever was already written -- so validating a column as the
// loop reaches it means every column before the offending one is already on
// disk by the time the exception propagates. Measured: update_rows of
// {A: 2x1 int32, B: 2x5 int32} onto two 'J' columns raised "repeat mismatch
// for B" and left A holding the new values.
//
// So the write is split in two. The plan pass below is the original body with
// each fits_write_col replaced by a recorded call: it resolves, converts and
// validates every column and writes nothing. The commit pass then issues
// those calls, and nothing it does can reject the payload -- a non-zero
// CFITSIO status from there on is an I/O failure, which no writer in this
// library rolls back.
//
// A PlannedWrite's `data` is owned by the enclosing PlannedColumn: a copied
// buffer in `owned`, an ndarray kept alive in `sources`, or the `strings` of a
// TSTRING payload, whose char* array is built during the commit pass precisely
// so that no pointer is taken before the strings have stopped moving.
struct PlannedWrite {
    int typecode = 0;
    int colnum = 0;
    long first_row = 1;
    long nelements = 0;
    void* data = nullptr;
};

struct PlannedColumn {
    std::vector<PlannedWrite> writes;
    std::vector<std::vector<uint8_t>> owned;
    std::vector<nb::ndarray<>> sources;
    std::vector<std::string> strings;
    bool is_string = false;
    bool is_null = false;  // fill with the column's undefined value
    bool stored = false;   // payload holds stored codes: no TSCAL/TZERO on write
};

std::vector<PlannedColumn> plan_rows(fitsfile* fptr, nb::dict tensor_dict, long start_row,
                                     long num_rows, const std::string& op,
                                     const std::vector<std::string>& stored_columns = {}) {
    // Plan pass of populate_rows: resolve, convert and validate every column
    // of tensor_dict for rows [start_row, start_row+num_rows) of the open
    // table HDU, writing nothing. Needs the GIL (it reads the Python payload);
    // the plan it returns can then be committed without it. The plan holds
    // ndarray references, so it must also be destroyed with the GIL held.
    int status = 0;
    std::vector<PlannedColumn> plan;
    plan.reserve(static_cast<size_t>(tensor_dict.size()));

    const std::vector<std::string> reader_names = reader_column_names(fptr);
    for (auto item : tensor_dict) {
        PlannedColumn col;
        std::string col_name = nb::cast<std::string>(item.first);
        col.stored = std::find(stored_columns.begin(), stored_columns.end(), col_name) !=
                     stored_columns.end();
        int colnum = 0;
        // CASEINSEN: see the name-resolution policy note above. Note that the
        // mmap writer this function falls back FROM (update_rows_mmap) is
        // exact-match, so the two writers of the same API disagree on a
        // case-mismatched name; the Python layer rejects those first.
        colnum = resolve_column_number(fptr, reader_names, col_name, &status);
        if (status != 0) {
            throw std::runtime_error("Column not found for " + op + ": " + col_name);
        }

        int col_status = 0;
        int typecode = 0;
        long repeat = 0;
        long width = 0;
        fits_get_coltype(fptr, colnum, &typecode, &repeat, &width, &col_status);
        if (col_status != 0) {
            throw std::runtime_error("Failed to get column type for " + op + ": " + col_name);
        }

        if (item.second.is_none()) {
            col.is_null = true;
            col.writes.push_back({typecode, colnum, start_row,
                                  null_fill_elements(fptr, colnum, typecode, repeat,
                                                     num_rows, col_name),
                                  nullptr});
            plan.push_back(std::move(col));
            continue;
        }

        if (typecode < 0) {
            int base_type = -typecode;
            nb::handle obj = item.second;
            if (!(nb::isinstance<nb::list>(obj) || nb::isinstance<nb::tuple>(obj))) {
                throw std::runtime_error(op + " VLA column expects list/tuple for " + col_name);
            }

            nb::sequence seq = nb::cast<nb::sequence>(obj);
            long seq_len = static_cast<long>(nb::len(seq));
            if (seq_len != num_rows) {
                throw std::runtime_error(op + " column length mismatch for " + col_name);
            }

            for (long row = 0; row < num_rows; ++row) {
                if (seq[row].is_none()) {
                    col.writes.push_back({base_type, colnum, start_row + row, 0, nullptr});
                    continue;
                }
                nb::ndarray<> arr = nb::cast<nb::ndarray<>>(seq[row]);
                require_cpu_ndarray(arr, "column " + col_name);
                if (arr.ndim() > 1) {
                    throw std::runtime_error(op + " VLA rows must be 1D for " + col_name);
                }
                if (arr.size() > static_cast<size_t>(std::numeric_limits<long>::max())) {
                    throw std::runtime_error(op + " VLA row too large for " + col_name);
                }
                long nelements = static_cast<long>(arr.size());
                std::vector<uint8_t> contig_buf;
                void* data_ptr = nullptr;
                if (nelements > 0) {
                    nb::ndarray<> row_view = arr;
                    data_ptr = ensure_c_contiguous_ndarray(row_view, nelements, contig_buf);
                }
                std::vector<unsigned char> logical;

                if (base_type == TLOGICAL && nelements > 0) {
                    nb::dlpack::dtype dt = arr.dtype();
                    logical.resize(static_cast<size_t>(nelements));
                    torchfits::table_pack::logical_codes(
                        static_cast<const uint8_t*>(data_ptr),
                        static_cast<size_t>(nelements),
                        dt.code == (uint8_t)nb::dlpack::dtype_code::Bool && dt.bits == 8,
                        torchfits::table_pack::LogicalTarget::kVariableLength, col_name,
                        logical.data());
                    data_ptr = logical.data();
                }

                void* planned_ptr = data_ptr;
                if (!contig_buf.empty()) {
                    col.owned.push_back(std::move(contig_buf));
                    planned_ptr = col.owned.back().data();
                }
                col.sources.push_back(arr);
                if (base_type == TLOGICAL && nelements > 0) {
                    col.owned.push_back(std::move(logical));
                    planned_ptr = col.owned.back().data();
                }
                int write_type = base_type;
                if (base_type == TSTRING) {
                    // A 'PA'/'QA' cell arrives as its bytes. fits_write_col
                    // (TSTRING) reads a char** array, so handing it the byte
                    // buffer made CFITSIO dereference text as pointers
                    // (SIGSEGV on table.writer's second batch and on
                    // append/insert/update_rows). Write the bytes as TBYTE,
                    // as write_fits_table does for the first batch.
                    const nb::dlpack::dtype dt = arr.dtype();
                    if (nelements > 0 &&
                        !(dt.bits == 8 && (dt.code == (uint8_t)nb::dlpack::dtype_code::UInt ||
                                           dt.code == (uint8_t)nb::dlpack::dtype_code::Int))) {
                        throw std::runtime_error(
                            op + " variable-length character rows must be uint8 bytes "
                                 "for " + col_name);
                    }
                    write_type = TBYTE;
                } else if (base_type != TLOGICAL && base_type != TBIT &&
                           nelements > 0) {
                    write_type = vla_payload_fits_type(arr.dtype(), base_type);
                    if (write_type == 0) {
                        throw std::runtime_error(
                            op + " unsupported VLA row dtype for " + col_name);
                    }
                }
                col.writes.push_back({write_type, colnum, start_row + row, nelements, planned_ptr});
            }
            plan.push_back(std::move(col));
            continue;
        }

        if (typecode == TSTRING) {
            std::vector<std::string> values;
            nb::handle obj = item.second;
            if (nb::isinstance<nb::list>(obj)) {
                nb::list lst = nb::cast<nb::list>(obj);
                values.reserve(lst.size());
                for (auto v : lst) {
                    values.push_back(nb::cast<std::string>(v));
                }
            } else if (nb::isinstance<nb::tuple>(obj)) {
                nb::tuple tup = nb::cast<nb::tuple>(obj);
                values.reserve(tup.size());
                for (auto v : tup) {
                    values.push_back(nb::cast<std::string>(v));
                }
            } else if (nb::isinstance<nb::str>(obj) || nb::isinstance<nb::bytes>(obj)) {
                values.push_back(nb::cast<std::string>(obj));
            } else if (nb::isinstance<nb::ndarray<>>(obj)) {
                // Python's update_rows materialises fixed-width CHAR columns
                // as a (num_rows, width) uint8 ndarray (see the
                // has_string / dtype / string_widths branch in
                // torchfits.table.update_rows). Mirror the mmap-path's
                // STRING case: copy bytes left-to-right per row and
                // right-pad with ASCII spaces (0x20) so short user
                // payloads land the same bytes as the mmap writer.
                nb::ndarray<> t_str = nb::cast<nb::ndarray<>>(obj);
                require_cpu_ndarray(t_str, "column " + col_name);
                nb::dlpack::dtype dt_str = t_str.dtype();
                if (
                    !(dt_str.code == (uint8_t)nb::dlpack::dtype_code::UInt &&
                      dt_str.bits == 8)
                ) {
                    throw std::runtime_error(
                        op + " string ndarray must be uint8 for " + col_name
                    );
                }
                int ndim_str = t_str.ndim();
                long user_repeat_str = 1;
                long rows_str = 1;
                if (ndim_str == 0) {
                    rows_str = 1;
                    user_repeat_str = 1;
                } else if (ndim_str == 1) {
                    rows_str = static_cast<long>(t_str.shape(0));
                    user_repeat_str = 1;
                } else if (ndim_str == 2) {
                    rows_str = static_cast<long>(t_str.shape(0));
                    user_repeat_str = static_cast<long>(t_str.shape(1));
                } else {
                    throw std::runtime_error(
                        op + " string ndarray must be 1D/2D for " + col_name
                    );
                }
                if (rows_str != num_rows) {
                    throw std::runtime_error(
                        op + " column length mismatch for " + col_name
                    );
                }
                long width_chars_str = repeat > 1 ? repeat : width;
                if (user_repeat_str > width_chars_str) {
                    throw std::runtime_error(
                        op + " string width " +
                        std::to_string(user_repeat_str) + " exceeds column " +
                        std::to_string(width_chars_str) + " for " + col_name
                    );
                }
                const uint8_t* src_str = static_cast<const uint8_t*>(t_str.data());
                std::vector<std::string> padded_str;
                padded_str.reserve(static_cast<size_t>(num_rows));
                // A 0-d payload is one element and has no stride(0) to read.
                const long row_stride_str =
                    ndim_str == 0 ? 0 : static_cast<long>(t_str.stride(0));
                for (long i = 0; i < num_rows; ++i) {
                    std::string row(static_cast<size_t>(width_chars_str), ' ');
                    for (long j = 0; j < user_repeat_str; ++j) {
                        long byte_off_str = (ndim_str == 2)
                            ? i * row_stride_str + j * t_str.stride(1)
                            : i * row_stride_str + j;
                        row[static_cast<size_t>(j)] =
                            static_cast<char>(src_str[byte_off_str]);
                    }
                    padded_str.push_back(std::move(row));
                }
                col.strings = std::move(padded_str);
                col.is_string = true;
                col.writes.push_back({TSTRING, colnum, start_row, num_rows, nullptr});
                plan.push_back(std::move(col));
                continue;
            } else {
                throw std::runtime_error(op + " string column expects list/tuple/str for " + col_name);
            }

            if (static_cast<long>(values.size()) != num_rows) {
                throw std::runtime_error(op + " column length mismatch for " + col_name);
            }

            // ASCII tables report repeat=1 with the field width in `width`
            // (binary tables report repeat=string-length, width=1), so a
            // `repeat > 0 ? repeat : 1` fallback truncates ASCII strings to
            // a single character.
            long width_chars = repeat > 1 ? repeat : width;
            std::vector<std::string> padded = pad_fits_strings(values, width_chars);
            col.strings = std::move(padded);
            col.is_string = true;
            col.writes.push_back({TSTRING, colnum, start_row, num_rows, nullptr});
            plan.push_back(std::move(col));
            continue;
        }

        if (typecode == TBIT) {
            // BIT ('X') columns: fits_write_col counts elements in *bits*,
            // each input byte holding one bit value (0/1). This is the same
            // convention proven by write_table_hdu (fits_bindings.cpp), whose
            // round-trip is pinned against CFITSIO by
            // test_fitsio_bit_column_read_write_workflows_match_torchfits,
            // and by the mmap writer, which packs MSB-first into file bytes
            // directly. Expand the boolean payload to one byte per bit. A
            // partial-width payload cannot be expressed as one flat element
            // run across rows, so reject it exactly like every other
            // fixed-width column below.
            nb::ndarray<> t = nb::cast<nb::ndarray<>>(item.second);
            require_cpu_ndarray(t, "column " + col_name);
            int ndim_t = t.ndim();
            long rows_t = 1;
            long user_repeat = 1;
            if (ndim_t == 0) {
                rows_t = 1;
                user_repeat = 1;
            } else if (ndim_t == 1) {
                rows_t = static_cast<long>(t.shape(0));
                user_repeat = 1;
            } else if (ndim_t == 2) {
                rows_t = static_cast<long>(t.shape(0));
                user_repeat = static_cast<long>(t.shape(1));
            } else {
                throw std::runtime_error(
                    op + " BIT only supports 1D/2D columns for " + col_name
                );
            }
            if (rows_t != num_rows) {
                throw std::runtime_error(
                    op + " column length mismatch for " + col_name
                );
            }
            if (repeat > 0 && user_repeat != repeat) {
                throw std::runtime_error(
                    op + " repeat mismatch for " + col_name +
                    ": column repeat=" + std::to_string(repeat) +
                    " payload width=" + std::to_string(user_repeat));
            }
            if (user_repeat <= 0 || user_repeat > repeat) {
                throw std::runtime_error(
                    op + " BIT repeat must be 1.." + std::to_string(repeat) +
                    " for " + col_name
                );
            }

            nb::dlpack::dtype dt_b = t.dtype();
            const bool is_bool =
                dt_b.code == (uint8_t)nb::dlpack::dtype_code::Bool && dt_b.bits == 8;
            const bool is_u8 =
                dt_b.code == (uint8_t)nb::dlpack::dtype_code::UInt && dt_b.bits == 8;
            if (!is_bool && !is_u8) {
                throw std::runtime_error(
                    op + " BIT dtype must be bool or uint8 for " + col_name
                );
            }
            // Bool payloads are read as bytes: a null travels as
            // kLogicalNull, and a bit has no undefined state (null -> 0).
            const uint8_t* src_u8_b = static_cast<const uint8_t*>(t.data());

            const long nelements_bits = num_rows * repeat;
            std::vector<unsigned char> logical(
                static_cast<size_t>(nelements_bits), 0
            );
            // A 0-d payload is one element and has no stride(0) to read.
            const long row_stride_t = ndim_t == 0 ? 0 : static_cast<long>(t.stride(0));
            for (long i = 0; i < num_rows; ++i) {
                for (long j = 0; j < repeat; ++j) {
                    long byte_off = (ndim_t == 2)
                        ? i * row_stride_t + j * t.stride(1)
                        : i * row_stride_t + j;
                    torchfits::table_pack::logical_codes(
                        src_u8_b + byte_off, 1, is_bool,
                        torchfits::table_pack::LogicalTarget::kBit, col_name,
                        &logical[static_cast<size_t>(i * repeat + j)]);
                }
            }

            // fits_write_col(TBIT) maps a flat element run onto raw data-unit
            // bits and ignores per-row byte padding when repeat % 8 != 0
            // (verified against astropy ground truth), so keep every call
            // within a single row.
            col.owned.push_back(std::move(logical));
            const unsigned char* logical_base = col.owned.back().data();
            for (long r = 0; r < num_rows; ++r) {
                col.writes.push_back({
                    TBIT, colnum, start_row + r, repeat,
                    const_cast<unsigned char*>(
                        logical_base + static_cast<size_t>(r * repeat))});
            }
            plan.push_back(std::move(col));
            continue;
        }

        nb::ndarray<> tensor = nb::cast<nb::ndarray<>>(item.second);
        require_cpu_ndarray(tensor, "column " + col_name);
        int ndim = tensor.ndim();
        long rows = 1;
        long repeat_vals = 1;
        if (ndim == 0) {
            rows = 1;
            repeat_vals = 1;
        } else if (ndim == 1) {
            rows = static_cast<long>(tensor.shape(0));
            repeat_vals = 1;
        } else if (ndim == 2) {
            rows = static_cast<long>(tensor.shape(0));
            repeat_vals = static_cast<long>(tensor.shape(1));
        } else {
            throw std::runtime_error(op + " only supports 1D/2D columns for " + col_name);
        }

        if (rows != num_rows) {
            throw std::runtime_error(op + " column length mismatch for " + col_name);
        }

        // The 2D payload width must match the column repeat: writing a
        // different element count per row interleaves cells and corrupts
        // every following row.
        if (repeat > 0 && repeat_vals != repeat) {
            throw std::runtime_error(
                op + " repeat mismatch for " + col_name + ": column repeat=" +
                std::to_string(repeat) + " payload width=" + std::to_string(repeat_vals));
        }

        if (num_rows > 0 && repeat_vals > 0 &&
            static_cast<uint64_t>(num_rows) >
                static_cast<uint64_t>(std::numeric_limits<long>::max()) / static_cast<uint64_t>(repeat_vals)) {
            throw std::runtime_error(op + " element count overflows long for " + col_name);
        }
        long nelements = num_rows * repeat_vals;
        std::vector<uint8_t> contig_buf;
        void* data_ptr = ensure_c_contiguous_ndarray(tensor, nelements, contig_buf);
        int fits_type = 0;
        std::vector<unsigned char> logical_buffer;

        nb::dlpack::dtype dt = tensor.dtype();
        if (dt.code == (uint8_t)nb::dlpack::dtype_code::Bool && dt.bits == 8) {
            fits_type = TLOGICAL;
            logical_buffer.resize(static_cast<size_t>(nelements));
            torchfits::table_pack::logical_codes(
                static_cast<const uint8_t*>(data_ptr), static_cast<size_t>(nelements),
                true, torchfits::table_pack::LogicalTarget::kNullable, col_name,
                logical_buffer.data());
            data_ptr = logical_buffer.data();
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::UInt && dt.bits == 8) {
            fits_type = TBYTE;
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 8) {
            // Int8 payloads keep their bit pattern on a plain 'B' column; on a
            // signed-byte column (TZERO = -128) CFITSIO must apply the offset.
            fits_type = column_is_signed_byte(fptr, colnum) ? TSBYTE : TBYTE;
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 16) {
            fits_type = TSHORT;
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::UInt &&
                   (dt.bits == 16 || dt.bits == 32 || dt.bits == 64)) {
            // Physical unsigned values: CFITSIO applies the column's
            // TZERO (2**15 / 2**31 / 2**63 unsigned convention) on write.
            fits_type = dt.bits == 16 ? TUSHORT : dt.bits == 32 ? TUINT : TULONGLONG;
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 32) {
            fits_type = TINT;
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::Float && dt.bits == 32) {
            fits_type = TFLOAT;
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::Float && dt.bits == 64) {
            fits_type = TDOUBLE;
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::Int && dt.bits == 64) {
            fits_type = TLONGLONG;
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::Complex && dt.bits == 64) {
            fits_type = TCOMPLEX;
        } else if (dt.code == (uint8_t)nb::dlpack::dtype_code::Complex && dt.bits == 128) {
            fits_type = TDBLCOMPLEX;
        } else {
            throw std::runtime_error("Unsupported dtype for " + op);
        }

        void* planned_ptr = data_ptr;
        if (fits_type == TLOGICAL) {
            col.owned.push_back(std::move(logical_buffer));
            planned_ptr = col.owned.back().data();
        } else if (!contig_buf.empty()) {
            col.owned.push_back(std::move(contig_buf));
            planned_ptr = col.owned.back().data();
        }
        col.sources.push_back(tensor);
        col.writes.push_back({fits_type, colnum, start_row, nelements, planned_ptr});
        plan.push_back(std::move(col));
    }
    return plan;
}

// Heap size (bytes) past which a 'P' table is widened to 'Q'. The FITS limit
// unless TORCHFITS_TEST_VLA_WIDEN_AT names a smaller one: a test hook that
// makes small tables take the widening path (widening early is always valid,
// 'Q' only costs 8 bytes per descriptor). Read per call, which is only for
// planned writes that touch a 'P' column.
unsigned long long vla_widen_threshold() {
    const unsigned long long limit = torchfits::table_pack::kMaxPDescriptorValue;
    const int64_t hook = torchfits::internal::env_nonnegative_int(
        "TORCHFITS_TEST_VLA_WIDEN_AT", static_cast<int64_t>(limit));
    return std::min(limit, static_cast<unsigned long long>(hook));
}

// Whether committing `plan` would carry the HDU's heap (or a row's element
// count) past what a 'P' descriptor holds, so its 'P' columns must be
// widened to 'Q' first. Counts every row as appended to the heap (CFITSIO
// may reuse a rewritten row's space, so this can widen early, never late).
bool vla_descriptor_widening_needed(fitsfile* fptr, const std::vector<PlannedColumn>& plan) {
    if (fptr == nullptr || fptr->Fptr == nullptr) return false;
    FITSfile* f = fptr->Fptr;
    if (f->hdutype != BINARY_TBL || f->tableptr == nullptr) return false;
    const unsigned long long limit = vla_widen_threshold();
    unsigned long long added = 0;
    bool need_q = false;
    bool writes_p = false;
    for (const PlannedColumn& col : plan) {
        if (col.is_string || col.is_null) continue;
        for (const PlannedWrite& w : col.writes) {
            if (w.colnum < 1 || w.colnum > f->tfield) continue;
            const tcolumn& tc = f->tableptr[w.colnum - 1];
            if (tc.tdatatype >= 0) break;  // not a variable-length column
            const char desc = torchfits::table_pack::vla_descriptor(tc.tform);
            const unsigned long long n = static_cast<unsigned long long>(
                std::max<long>(0, w.nelements));
            if (desc == 'P') {
                writes_p = true;
                if (n > limit) need_q = true;
            }
            added += torchfits::table_pack::vla_heap_bytes(
                torchfits::table_pack::vla_element_code(tc.tform), n);
        }
    }
    if (!writes_p) return false;
    const unsigned long long heap =
        static_cast<unsigned long long>(std::max<LONGLONG>(0, f->heapsize)) + added;
    return need_q || heap > limit;
}

// Before `plan` is committed: widen the HDU's 'P' descriptors to 'Q' when
// its variable-length writes need it (vla_descriptor_widening_needed). The
// widening rewrites every row and shifts the heap in place, so it is only
// safe on a file nobody else depends on mid-write: the stream writer's temp
// file, or the temp copy the row mutators publish atomically (see
// append_rows).
void ensure_vla_descriptor_capacity(fitsfile* fptr, const std::vector<PlannedColumn>& plan,
                                    int* status) {
    if (*status > 0) return;
    if (vla_descriptor_widening_needed(fptr, plan)) {
        promote_vla_descriptors_to_q(fptr, status);
    }
}

// The plan as one row-packed write, when it is one: every column of a
// binary table, each a single write of the same rows in its stored type
// (no TSCAL/TZERO conversion unless `stored`), strings 'wA'. Returns false,
// having written nothing, for any other plan.
bool commit_planned_rows_packed(fitsfile* fptr, const std::vector<PlannedColumn>& plan,
                                bool stored, int* status) {
    if (fptr == nullptr || fptr->Fptr == nullptr || plan.empty()) return false;
    FITSfile* f = fptr->Fptr;
    if (fptr->HDUposition != f->curhdu || f->hdutype != BINARY_TBL ||
        f->tableptr == nullptr || static_cast<size_t>(f->tfield) != plan.size()) {
        return false;
    }
    std::vector<char> seen(plan.size(), 0);
    std::vector<torchfits::table_pack::PackedColumn> pack;
    pack.reserve(plan.size());
    long first_row = -1;
    LONGLONG nrows = -1;
    for (const PlannedColumn& col : plan) {
        if (col.is_null || col.writes.size() != 1) return false;
        const PlannedWrite& w = col.writes[0];
        if (w.colnum < 1 || w.colnum > f->tfield || seen[w.colnum - 1]) return false;
        seen[w.colnum - 1] = 1;
        const tcolumn& tc = f->tableptr[w.colnum - 1];
        if (tc.trepeat <= 0) return false;
        LONGLONG rows = 0;
        torchfits::table_pack::PackedColumn pc;
        pc.offset = tc.tbcol;
        pc.repeat = tc.trepeat;
        if (col.is_string) {
            if (tc.tdatatype != TSTRING || tc.twidth != tc.trepeat) return false;
            rows = static_cast<LONGLONG>(col.strings.size());
            if (w.nelements != rows) return false;
            pc.strings = &col.strings;
        } else {
            int esize = 0, unit = 0;
            switch (w.typecode) {
                case TLOGICAL: if (tc.tdatatype == TLOGICAL) { esize = unit = 1; pc.logical = true; } break;
                case TBYTE: if (tc.tdatatype == TBYTE) esize = unit = 1; break;
                case TSHORT: if (tc.tdatatype == TSHORT) esize = unit = 2; break;
                case TINT: if (tc.tdatatype == TLONG && sizeof(int) == 4) esize = unit = 4; break;
                case TLONGLONG: if (tc.tdatatype == TLONGLONG) esize = unit = 8; break;
                case TFLOAT: if (tc.tdatatype == TFLOAT) esize = unit = 4; break;
                case TDOUBLE: if (tc.tdatatype == TDOUBLE) esize = unit = 8; break;
                case TCOMPLEX: if (tc.tdatatype == TCOMPLEX) { esize = 8; unit = 4; } break;
                case TDBLCOMPLEX: if (tc.tdatatype == TDBLCOMPLEX) { esize = 16; unit = 8; } break;
                default: break;
            }
            if (esize == 0 || w.data == nullptr) return false;
            if (!stored && !col.stored && !pc.logical &&
                (tc.tscale != 1.0 || tc.tzero != 0.0)) return false;
            if (w.nelements % tc.trepeat != 0) return false;
            rows = w.nelements / tc.trepeat;
            pc.src = static_cast<const uint8_t*>(w.data);
            pc.elem_size = esize;
            pc.swap_unit = unit;
        }
        if (nrows < 0) {
            nrows = rows;
            first_row = w.first_row;
        } else if (rows != nrows || w.first_row != first_row) {
            return false;
        }
        pack.push_back(pc);
    }
    if (nrows <= 0 || first_row < 1) return false;
    torchfits::table_pack::write_packed_rows(fptr, pack, first_row, nrows, f->rowlength, status);
    return true;
}

void commit_planned_rows(fitsfile* fptr, const std::vector<PlannedColumn>& plan,
                         const std::string& op, bool stored) {
    // Commit. Every column is resolved and converted by now, so nothing below
    // can reject the payload: a non-zero status here is a CFITSIO I/O failure.
    // Touches no Python object, so callers run it with the GIL released.
    //
    // ``stored`` writes the payload as stored values: TSCALn/TZEROn are
    // switched off for the handle first, so CFITSIO copies the numbers as
    // given instead of inverting the column's scaling (the convention
    // write_table_hdu's payload follows, since it writes before the scaling
    // cards exist).
    int commit_status = 0;
    ensure_vla_descriptor_capacity(fptr, plan, &commit_status);
    const bool packed = commit_planned_rows_packed(fptr, plan, stored, &commit_status);
    for (const PlannedColumn& col : plan) {
        if (packed) break;
        if (commit_status != 0) {
            // Stop at the first failure: CFITSIO returns at once on a
            // poisoned status, so later columns would only be skipped
            // silently.
            break;
        }
        if ((stored || col.stored) && !col.is_string && !col.writes.empty()) {
            fits_set_tscale(fptr, col.writes[0].colnum, 1.0, 0.0, &commit_status);
        }
        if (col.is_string) {
            const PlannedWrite& w = col.writes[0];
            torchfits::write_string_rows(fptr, w.colnum, w.first_row, col.strings,
                                         &commit_status);
            continue;
        }
        if (col.is_null) {
            const PlannedWrite& w = col.writes[0];
            fits_write_col_null(fptr, w.colnum, w.first_row, 1, w.nelements,
                                &commit_status);
            continue;
        }
        for (const PlannedWrite& w : col.writes) {
            if (w.typecode == TLOGICAL) {
                // Undefined logicals are stored as byte 0 (FITS null).
                char null_code = static_cast<char>(torchfits::table_pack::kLogicalNull);
                fits_write_colnull(fptr, TLOGICAL, w.colnum, w.first_row, 1,
                                   w.nelements, w.data, &null_code, &commit_status);
            } else {
                fits_write_col(fptr, w.typecode, w.colnum, w.first_row, 1,
                               w.nelements, w.data, &commit_status);
            }
            if (commit_status != 0 && w.typecode == TBIT) {
                throw std::runtime_error("Failed to " + op + " BIT column rows");
            }
            if (commit_status != 0) {
                break;
            }
        }
    }

    if (commit_status != 0) {
        char err_msg[FLEN_STATUS];
        fits_get_errstatus(commit_status, err_msg);
        throw std::runtime_error("Failed to " + op + " rows in FITS table: " +
                                 std::string(err_msg));
    }
}

}  // namespace

// forward decl: used by insert_rows below
void populate_rows(fitsfile* fptr, nb::dict tensor_dict, long start_row, long num_rows);
void delete_rows(const char* filename, int hdu_num, long start_row, long num_rows);

// The row mutators below (append/insert/update) edit the file in place. When
// the payload would need the table's 'P' descriptors widened to 'Q', that
// rewrite of every row and of the heap is not crash-safe in place, so with
// `widen_in_place` false they close the file untouched and return false; the
// caller (torchfits._table.mutation) then runs the same call on a temp copy
// with `widen_in_place` true and publishes it atomically. True: done.
namespace {
bool refuse_in_place_widening(fitsfile* fptr, const std::vector<PlannedColumn>& plan,
                              bool widen_in_place) {
    if (widen_in_place || !vla_descriptor_widening_needed(fptr, plan)) return false;
    close_file_ignore_status(fptr);
    return true;
}
}  // namespace

bool append_rows(const char* filename, int hdu_num, nb::dict tensor_dict,
                 bool widen_in_place, const std::vector<std::string>& stored_columns) {
    // Python -> native conversion (the plan) runs with the GIL; the file IO
    // (open, row insert, column writes, close) runs without it. The plan
    // resolves and validates every column before a row is inserted, so a
    // rejected payload leaves the file untouched.
    torchfits::check_fits_filename_security(filename ? filename : "");
    fitsfile* fptr = nullptr;
    long start_row = 0;
    {
        nb::gil_scoped_release release;
        fptr = open_table_hdu_for_write(filename, hdu_num);
        int status = 0;
        fits_get_num_rows(fptr, &start_row, &status);
        if (status != 0) {
            close_file_ignore_status(fptr);
            throw std::runtime_error("Failed to get table row count");
        }
        start_row++;
    }

    long num_rows = 0;
    std::vector<PlannedColumn> plan;
    try {
        num_rows = infer_num_rows_from_payload(tensor_dict);
        plan = plan_rows(fptr, tensor_dict, start_row, num_rows, "append_rows",
                         stored_columns);
    } catch (...) {
        close_file_ignore_status(fptr);
        throw;
    }

    nb::gil_scoped_release release;
    if (refuse_in_place_widening(fptr, plan, widen_in_place)) return false;
    int status = 0;
    fits_insert_rows(fptr, start_row - 1, num_rows, &status);
    if (status != 0) {
        close_file_ignore_status(fptr);
        throw std::runtime_error("Failed to insert rows for append_rows");
    }
    try {
        commit_planned_rows(fptr, plan, "append", false);
    } catch (...) {
        rollback_inserted_rows(fptr, start_row, num_rows);
        throw;
    }
    fits_close_file(fptr, &status);
    if (status != 0) {
        throw std::runtime_error("Failed to close FITS file after appending rows (data may be incomplete)");
    }
    return true;
}

bool insert_rows(const char* filename, int hdu_num, nb::dict tensor_dict, long start_row,
                 bool widen_in_place, const std::vector<std::string>& stored_columns) {
    long num_rows = infer_num_rows_from_payload(tensor_dict);
    if (num_rows <= 0) {
        return true;
    }

    torchfits::check_fits_filename_security(filename ? filename : "");
    fitsfile* fptr = nullptr;
    {
        nb::gil_scoped_release release;
        fptr = open_table_hdu_for_write(filename, hdu_num);
        int status = 0;
        long total_rows = 0;
        fits_get_num_rows(fptr, &total_rows, &status);
        if (status != 0) {
            close_file_ignore_status(fptr);
            throw std::runtime_error("Failed to get table row count");
        }
        if (start_row < 1 || start_row > (total_rows + 1)) {
            close_file_ignore_status(fptr);
            throw std::runtime_error("insert_rows start_row out of range");
        }
    }

    // Plan (GIL held) before the structural insert: a rejected payload then
    // never shifts a row.
    std::vector<PlannedColumn> plan;
    try {
        plan = plan_rows(fptr, tensor_dict, start_row, num_rows, "insert_rows",
                         stored_columns);
    } catch (...) {
        close_file_ignore_status(fptr);
        throw;
    }

    nb::gil_scoped_release release;
    if (refuse_in_place_widening(fptr, plan, widen_in_place)) return false;
    int status = 0;
    fits_insert_rows(fptr, start_row - 1, num_rows, &status);
    if (status != 0) {
        close_file_ignore_status(fptr);
        throw std::runtime_error("Failed to insert rows into FITS table");
    }

    // Populate the inserted rows on the same open handle (single CFITSIO
    // open for insert+populate). Best-effort rollback if column writes fail
    // after the structural insert.
    try {
        commit_planned_rows(fptr, plan, "update", false);
        fits_close_file(fptr, &status);
        fptr = nullptr;
        if (status != 0) {
            throw std::runtime_error("Failed to insert rows into FITS table");
        }
    } catch (...) {
        // fptr is null after a successful close above: never double-close.
        close_file_ignore_status(fptr);
        try {
            delete_rows(filename, hdu_num, start_row, num_rows);
        } catch (...) {
            // NOTE: CFITSIO status may already be poisoned; prefer original error
        }
        throw;
    }
    return true;
}

void delete_rows(const char* filename, int hdu_num, long start_row, long num_rows) {
    if (num_rows <= 0) {
        return;
    }

    fitsfile* fptr = nullptr;
    int status = 0;

    constexpr int kFitsReadWrite = 1;
    torchfits::check_fits_filename_security(filename ? filename : "");
    status = torchfits::open_fits_for_write(&fptr, filename, /*wait_for_readers=*/true);
    if (status != 0) {
        char err_msg[FLEN_STATUS];
        fits_get_errstatus(status, err_msg);
        throw std::runtime_error(
            std::string("Failed to open FITS file for writing: ") + err_msg
        );
    }

    fits_movabs_hdu(fptr, hdu_num + 1, nullptr, &status);
    if (status != 0) {
        close_file_ignore_status(fptr);
        throw std::runtime_error("Failed to move to table HDU");
    }

    long total_rows = 0;
    fits_get_num_rows(fptr, &total_rows, &status);
    if (status != 0) {
        close_file_ignore_status(fptr);
        throw std::runtime_error("Failed to get table row count");
    }

    if (start_row < 1 || start_row > total_rows) {
        fits_close_file(fptr, &status);
        throw std::runtime_error("delete_rows start_row out of range");
    }

    long max_rows = total_rows - start_row + 1;
    long ndelete = std::min(num_rows, max_rows);
    fits_delete_rows(fptr, start_row, ndelete, &status);
    fits_close_file(fptr, &status);

    if (status != 0) {
        throw std::runtime_error("Failed to delete rows from FITS table");
    }
}


void populate_rows(fitsfile* fptr, nb::dict tensor_dict, long start_row, long num_rows) {
    // Write every column of tensor_dict into rows [start_row, start_row+num_rows)
    // of an already-open table HDU. The caller owns the handle and its
    // open/close; errors propagate as exceptions (the caller closes).
    std::vector<PlannedColumn> plan =
        plan_rows(fptr, tensor_dict, start_row, num_rows, "update_rows");
    commit_planned_rows(fptr, plan, "update", false);
}

bool update_rows(const char* filename, int hdu_num, nb::dict tensor_dict, long start_row,
                 long num_rows, bool widen_in_place,
                 const std::vector<std::string>& stored_columns) {
    if (num_rows <= 0) {
        return true;
    }

    torchfits::check_fits_filename_security(filename ? filename : "");
    fitsfile* fptr = nullptr;
    {
        nb::gil_scoped_release release;
        fptr = open_table_hdu_for_write(filename, hdu_num);
    }

    std::vector<PlannedColumn> plan;
    try {
        plan = plan_rows(fptr, tensor_dict, start_row, num_rows, "update_rows",
                         stored_columns);
    } catch (...) {
        close_file_ignore_status(fptr);
        throw;
    }

    nb::gil_scoped_release release;
    if (refuse_in_place_widening(fptr, plan, widen_in_place)) return false;
    try {
        commit_planned_rows(fptr, plan, "update", false);
    } catch (...) {
        close_file_ignore_status(fptr);
        throw;
    }

    int status = 0;
    fits_close_file(fptr, &status);

    if (status != 0) {
        throw std::runtime_error("Failed to update rows in FITS table");
    }
    return true;
}

void update_rows_mmap(const char* filename, int hdu_num, nb::dict tensor_dict, long start_row, long num_rows) {
    torchfits::TableReader reader(filename ? filename : "", hdu_num);
    reader.update_rows_mmap(tensor_dict, start_row, num_rows);
}

void rename_columns(const char* filename, int hdu_num,
                    const std::vector<std::pair<std::string, std::string>>& mapping) {
    // Takes plain strings (converted by the binding), so it runs without the GIL.
    fitsfile* fptr;
    int status = 0;

    constexpr int kFitsReadWrite = 1;
    torchfits::check_fits_filename_security(filename ? filename : "");
    status = torchfits::open_fits_for_write(&fptr, filename, /*wait_for_readers=*/true);
    if (status != 0) {
        char err_msg[FLEN_STATUS];
        fits_get_errstatus(status, err_msg);
        throw std::runtime_error(
            std::string("Failed to open FITS file for writing: ") + err_msg
        );
    }

    fits_movabs_hdu(fptr, hdu_num + 1, nullptr, &status);
    if (status != 0) {
        close_file_ignore_status(fptr);
        throw std::runtime_error("Failed to move to table HDU");
    }

    // Resolve and validate the whole mapping before writing any keyword.
    // CFITSIO caches column names, so a fits_get_colnum after a TTYPEn update
    // still sees the old name: resolving rename-by-rename half-applied a valid
    // rotation ({"B": "C", "A": "B"}) before failing, and let two sources take
    // the same target.
    int ncols = 0;
    fits_get_num_cols(fptr, &ncols, &status);
    if (status != 0) {
        close_file_ignore_status(fptr);
        throw std::runtime_error("Failed to read column count for rename_columns");
    }
    std::vector<std::string> final_names(static_cast<size_t>(ncols));
    for (int c = 1; c <= ncols; ++c) {
        char keyname[FLEN_KEYWORD];
        char value[FLEN_VALUE] = {0};
        int key_status = 0;
        fits_make_keyn("TTYPE", c, keyname, &key_status);
        fits_read_key(fptr, TSTRING, keyname, value, nullptr, &key_status);
        final_names[c - 1] = key_status == 0 ? std::string(value) : std::string();
    }

    std::vector<std::pair<int, std::string>> renames;
    std::vector<bool> renamed(static_cast<size_t>(ncols), false);
    const std::vector<std::string> reader_names = reader_column_names(fptr);
    for (const auto& [old_name, new_name] : mapping) {
        if (old_name == new_name) {
            continue;
        }

        int colnum = 0;
        // CASEINSEN: see the name-resolution policy note above. Nothing has
        // been written yet, so CFITSIO's cached names are the file's names.
        colnum = resolve_column_number(fptr, reader_names, old_name, &status);
        if (status != 0 || colnum < 1 || colnum > ncols) {
            close_file_ignore_status(fptr);
            throw std::runtime_error("Column not found for rename_columns: " + old_name);
        }
        if (renamed[colnum - 1]) {
            close_file_ignore_status(fptr);
            throw std::runtime_error("Column renamed more than once: " + old_name);
        }
        renamed[colnum - 1] = true;
        final_names[colnum - 1] = new_name;
        renames.emplace_back(colnum, new_name);
    }

    auto fold = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
        return s;
    };
    for (const auto& [colnum, new_name] : renames) {
        const std::string key = fold(new_name);
        for (int c = 0; c < ncols; ++c) {
            if (c != colnum - 1 && fold(final_names[c]) == key) {
                close_file_ignore_status(fptr);
                throw std::runtime_error("Target column already exists: " + new_name);
            }
        }
    }

    for (const auto& [colnum, new_name] : renames) {
        char keyname[FLEN_KEYWORD];
        fits_make_keyn("TTYPE", colnum, keyname, &status);
        fits_update_key(fptr, TSTRING, keyname, (void*)new_name.c_str(), nullptr, &status);
        if (status != 0) {
            close_file_ignore_status(fptr);
            throw std::runtime_error("Failed to update column name for column " +
                                     std::to_string(colnum));
        }
    }

    fits_close_file(fptr, &status);

    if (status != 0) {
        throw std::runtime_error("Failed to rename FITS table columns");
    }
}

void drop_columns(const char* filename, int hdu_num, const std::vector<std::string>& columns) {
    // Takes plain strings (converted by the binding), so the column deletes --
    // CFITSIO rewrites every row -- run without the GIL.
    fitsfile* fptr;
    int status = 0;

    constexpr int kFitsReadWrite = 1;
    torchfits::check_fits_filename_security(filename ? filename : "");
    status = torchfits::open_fits_for_write(&fptr, filename, /*wait_for_readers=*/true);
    if (status != 0) {
        char err_msg[FLEN_STATUS];
        fits_get_errstatus(status, err_msg);
        throw std::runtime_error(
            std::string("Failed to open FITS file for writing: ") + err_msg
        );
    }

    fits_movabs_hdu(fptr, hdu_num + 1, nullptr, &status);
    if (status != 0) {
        close_file_ignore_status(fptr);
        throw std::runtime_error("Failed to move to table HDU");
    }

    std::vector<int> colnums;
    colnums.reserve(static_cast<size_t>(columns.size()));
    const std::vector<std::string> reader_names = reader_column_names(fptr);
    for (const std::string& name : columns) {
        int colnum = 0;
        // CASEINSEN: see the name-resolution policy note above.
        colnum = resolve_column_number(fptr, reader_names, name, &status);
        if (status != 0) {
            close_file_ignore_status(fptr);
            throw std::runtime_error("Column not found for drop_columns: " + name);
        }
        colnums.push_back(colnum);
    }

    std::sort(colnums.begin(), colnums.end(), std::greater<int>());
    colnums.erase(std::unique(colnums.begin(), colnums.end()), colnums.end());

    for (int colnum : colnums) {
        fits_delete_col(fptr, colnum, &status);
        if (status != 0) {
            close_file_ignore_status(fptr);
            throw std::runtime_error("Failed to delete column");
        }
    }

    fits_close_file(fptr, &status);

    if (status != 0) {
        throw std::runtime_error("Failed to drop FITS table columns");
    }
}

// ---------------------------------------------------------------------------
// TableStreamWriter: rows appended batch by batch on one open handle
// ---------------------------------------------------------------------------

TableStreamWriter::TableStreamWriter(const std::string& filename, int hdu_num)
    : filename_(filename) {
    torchfits::check_fits_filename_security(filename_);
    int status = torchfits::open_fits_for_write(&fptr_, filename_, /*wait_for_readers=*/true);
    if (status != 0 || fptr_ == nullptr) {
        char err_msg[FLEN_STATUS];
        fits_get_errstatus(status, err_msg);
        fptr_ = nullptr;
        throw std::runtime_error(
            std::string("Failed to open FITS file for writing: ") + err_msg);
    }
    int hdu_type = 0;
    fits_movabs_hdu(fptr_, hdu_num + 1, &hdu_type, &status);
    if (status == 0 && hdu_type != BINARY_TBL && hdu_type != ASCII_TBL) {
        close_file_ignore_status(fptr_);
        fptr_ = nullptr;
        throw std::runtime_error("TableStreamWriter: HDU " + std::to_string(hdu_num) +
                                 " is not a table");
    }
    long nrows = 0;
    long row_bytes = 0;
    fits_get_num_rows(fptr_, &nrows, &status);
    fits_read_key(fptr_, TLONG, "NAXIS1", &row_bytes, nullptr, &status);
    if (status != 0) {
        close_file_ignore_status(fptr_);
        fptr_ = nullptr;
        throw std::runtime_error("TableStreamWriter: failed to open table HDU " +
                                 std::to_string(hdu_num));
    }
    num_rows_ = nrows;
    row_bytes_ = row_bytes;
}

TableStreamWriter::~TableStreamWriter() {
    // An unclosed writer is an abandoned stream: its file is discarded by the
    // caller, so the close status does not matter.
    close_file_ignore_status(fptr_);
    fptr_ = nullptr;
}

namespace {

// Marks the writer busy for one call. Calls arrive with the GIL held, so the
// check-and-set is atomic; the IO then runs without the GIL and a second
// thread reaching the same writer meanwhile is refused instead of interleaving
// CFITSIO calls on one handle.
struct StreamWriterCall {
    bool& busy;
    explicit StreamWriterCall(bool& flag, fitsfile* fptr) : busy(flag) {
        if (fptr == nullptr) {
            throw std::runtime_error("TableStreamWriter is closed");
        }
        if (busy) {
            throw std::runtime_error("TableStreamWriter is in use by another thread");
        }
        busy = true;
    }
    ~StreamWriterCall() { busy = false; }
};

}  // namespace

void TableStreamWriter::write_rows(nb::dict tensor_dict) {
    StreamWriterCall call(busy_, fptr_);
    const long nrows = infer_num_rows_from_payload(tensor_dict);
    if (nrows <= 0) {
        return;
    }
    // Plan with the GIL (reads the Python payload), write without it. The
    // plan owns references to the payload arrays, so it outlives the
    // released region and is destroyed with the GIL held again.
    std::vector<PlannedColumn> plan =
        plan_rows(fptr_, tensor_dict, num_rows_ + 1, nrows, "write_rows");
    {
        nb::gil_scoped_release release;
        // Writing past the last row extends the table (CFITSIO updates
        // NAXIS2 on close); the payload is in stored form, like the first
        // batch write_table_hdu wrote before the scaling cards existed.
        commit_planned_rows(fptr_, plan, "write", true);
    }
    num_rows_ += nrows;
    // A batch that widened 'P' descriptors to 'Q' changed the row length.
    row_bytes_ = static_cast<long>(fptr_->Fptr->rowlength);
}

void TableStreamWriter::write_raw_rows(const uint8_t* data, long nrows) {
    // Called with the GIL released: ``data`` is nrows * row_bytes() stored
    // bytes in FITS (big-endian, padded) row layout.
    if (fptr_ == nullptr) {
        throw std::runtime_error("TableStreamWriter is closed");
    }
    if (nrows <= 0) {
        return;
    }
    if (row_bytes_ <= 0) {
        throw std::runtime_error("TableStreamWriter: table has zero-width rows");
    }
    int status = 0;
    const LONGLONG nchars = static_cast<LONGLONG>(nrows) * static_cast<LONGLONG>(row_bytes_);
    fits_write_tblbytes(fptr_, static_cast<LONGLONG>(num_rows_) + 1, 1, nchars,
                        const_cast<unsigned char*>(data), &status);
    if (status != 0) {
        throw std::runtime_error("Failed to write raw table rows");
    }
    num_rows_ += nrows;
}

void TableStreamWriter::close() {
    // Called with the GIL released. The close writes the final NAXIS2 (and
    // PCOUNT/TFORM maxima for variable-length columns) and flushes.
    if (fptr_ == nullptr) {
        return;
    }
    int status = 0;
    fits_close_file(fptr_, &status);
    fptr_ = nullptr;
    if (status != 0) {
        char err_msg[FLEN_STATUS];
        fits_get_errstatus(status, err_msg);
        throw std::runtime_error(
            std::string("Failed to close FITS table stream (data may be incomplete): ") +
            err_msg);
    }
}
