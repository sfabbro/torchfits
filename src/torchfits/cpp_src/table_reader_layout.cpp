// TableReader: opening a table HDU, its TFORM/TTYPE column layout, lazy
// TSCAL/TZERO/TNULL resolution, and the checks that keep header-derived
// extents inside the file on disk.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <sys/stat.h>

#include "table_reader.h"
#include "checked_arithmetic.h"
#include "core/metadata_api.h"
#include "fits_detail.h"
#include "security.h"
#include "column_names.h"

namespace torchfits {

namespace {

uint64_t generation_of(const std::string& filename) {
    return detail::get_shared_meta_for_path(filename)->generation;
}

}  // namespace

TableReader::TableReader(const std::string& filename, int hdu_num)
    : filename_(filename), hdu_num_(hdu_num) {
    check_fits_filename_security(filename);
    generation_ = generation_of(filename_);
    use_file(detail::open_for_reading(filename_));
}

// Takes a handle that no other thread uses, and looks at the table.
void TableReader::use_file(std::shared_ptr<fitsfile> handle) {
    handle_ = std::move(handle);
    try {
        version_ = detail::version_of(handle_.get(), filename_);
        ensure_table_hdu();
        analyze_table();
    } catch (...) {
        // The next read tries again.
        handle_.reset();
        throw;
    }
}

// Rows and columns can be added to a file and removed from it while this
// reader has it open. Then the reader must not use what it knew about them,
// and opens the file again. A file that lost its name to another one did not
// change, so the reader goes on with it.
void TableReader::follow_changes() {
    if (!handle_) {
        generation_ = generation_of(filename_);
        use_file(detail::open_for_reading(filename_));
        return;
    }
    if (data_fd() < 0 || !version_) return;
    const auto now = detail::version_of(handle_.get(), filename_);
    if (!now) return;
    const bool has_changed = now->size != version_->size || now->mtime_ns != version_->mtime_ns;
    // The time of a file is too coarse to show every change, but the writers
    // in this process also start a new generation.
    const uint64_t generation = generation_of(filename_);
    if (!has_changed && generation == generation_) return;
    generation_ = generation;
    std::shared_ptr<fitsfile> handle;
    try {
        handle = detail::open_for_reading(filename_);
    } catch (const std::runtime_error&) {
        // Nothing has the name now.
    }
    const auto named = handle ? detail::version_of(handle.get(), filename_) : std::nullopt;
    if (named && named->dev == now->dev && named->ino == now->ino) {
        use_file(std::move(handle));
    } else if (has_changed) {
        throw std::runtime_error(filename_ + " was changed, and then replaced, while its table was read");
    }
}

TableReader::TableReader(std::shared_ptr<fitsfile> handle, int hdu_num, IoGuard guard)
    : handle_(std::move(handle)), hdu_num_(hdu_num), io_guard_(std::move(guard)) {
    io_guard_([this] {
        ensure_table_hdu();
        // Rows are read without the handle, and it may have written some that
        // are not in the file yet.
        int status = 0;
        fits_flush_buffer(handle_.get(), 0, &status);
        // The name is for messages.
        char name[FLEN_FILENAME] = {0};
        status = 0;
        if (fits_file_name(handle_.get(), name, &status) == 0) filename_ = name;
        analyze_table();
    });
}

std::pair<std::string, std::optional<detail::FileVersion>> TableReader::header() {
    std::string text;
    std::optional<detail::FileVersion> version;
    run_io([&] {
        text = detail::blank_non_ascii_bytes(core::header_text(handle_.get()));
        version = version_;
    });
    return {std::move(text), version};
}

bool TableReader::is_current() const {
    struct stat st {};
    return version_ && generation_ == generation_of(filename_) &&
           ::stat(cfitsio_stat_path(filename_).c_str(), &st) == 0 && detail::file_version_of(st) == *version_;
}

void TableReader::analyze_table() {
    int status = 0;

    // Check HDU type
    int hdutype;
    fits_get_hdu_type(handle_.get(), &hdutype, &status);
    is_ascii_ = (hdutype == ASCII_TBL);

    // Get table dimensions
    fits_get_num_rows(handle_.get(), &nrows_, &status);
    fits_get_num_cols(handle_.get(), &ncols_, &status);

    if (status != 0) {
        throw std::runtime_error("Failed to get table dimensions");
    }

    // Analyze columns
    columns_.clear();
    columns_.reserve(ncols_);
    // Names already given to earlier columns: a repeated TTYPE is named
    // COL<i> like a missing one (fits_schema._reader_column_name), since
    // every result is keyed by name and the repeat used to be dropped.
    std::unordered_set<std::string> seen_names;

    for (int i = 1; i <= ncols_; i++) {
        ColumnInfo col;

        char ttype[FLEN_VALUE], tform[FLEN_VALUE], tunit[FLEN_VALUE];

        // Initialize arrays to avoid garbage values
        memset(ttype, 0, FLEN_VALUE);
        memset(tform, 0, FLEN_VALUE);
        memset(tunit, 0, FLEN_VALUE);

        // Get column name
        int col_status = 0;

        // We use fits_read_key to read TTYPEn.
        char keyname[FLEN_KEYWORD];
        snprintf(keyname, FLEN_KEYWORD, "TTYPE%d", i);
        fits_read_key(handle_.get(), TSTRING, keyname, ttype, nullptr, &col_status);

        // TTYPE is optional: a column without one (or with an empty or
        // repeated one) gets a COL<i> name no other column has.
        const std::string name = reader_column_name(
            col_status == 0 ? std::string(ttype) : std::string(), i, seen_names);
        col_status = 0; // Reset status
        snprintf(ttype, FLEN_VALUE, "%s", name.c_str());

        snprintf(keyname, FLEN_KEYWORD, "TFORM%d", i);
        fits_read_key(handle_.get(), TSTRING, keyname, tform, nullptr, &col_status);
        if (col_status != 0) {
            col_status = 0;
            tform[0] = '\0';
        }

        int typecode;
        long repeat_long, width_long;
        fits_get_coltype(handle_.get(), i, &typecode, &repeat_long, &width_long, &col_status);

        if (col_status != 0) {
             char err_msg[81];
             fits_get_errstatus(col_status, err_msg);
             throw std::runtime_error(
                 "Invalid table geometry for column " + std::string(ttype) +
                 ": " + std::string(err_msg));
        }
        // A repeat of 0 is legal in a TFORM, and astropy reads such a column
        // as zero-width (shape (nrows, 0)). torchfits refuses the table.
        if (repeat_long <= 0 ||
            repeat_long > static_cast<long>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(
                std::string("TFORM repeat count must be positive for column ") +
                ttype + " (got " + std::to_string(repeat_long) + ")");
        }
        col.repeat = static_cast<int>(repeat_long);
        col.name = std::string(ttype);
        col.width = 1;  // Will be set based on type
        col.fits_typecode = typecode;

        // Defer TSCAL/TZERO until a column is first read (ensure_column_scale).
        col.tscale = 1.0;
        col.tzero = 0.0;
        col.scaled = false;
        col.scale_resolved = false;
        col.is_unsigned_int = false;
        col.unsigned_offset = 0;

        if (typecode < 0) {
            // Variable length array
            col.type = FITSColumnType::VARIABLE;
            int abs_type = -typecode;
            switch (abs_type) {
                case TLOGICAL: col.torch_type = native::kBool; break;
                case TBYTE: col.torch_type = native::kUInt8; break;
                case TSBYTE: col.torch_type = native::kInt8; break;
                case TSHORT: col.torch_type = native::kInt16; break;
                case TINT: col.torch_type = native::kInt32; break;
                case TLONG: col.torch_type = native::kInt32; break;
                case TLONGLONG: col.torch_type = native::kInt64; break;
                // 'PU' / 'PV' / 'PW' (CFITSIO's unsigned codes): their own
                // element width and dtype; float32 decoded the bytes as
                // garbage (and overran the heap for 'PU').
                case TUSHORT: col.torch_type = native::kUInt16; break;
                case TULONG: col.torch_type = native::kUInt32; break;
                case TULONGLONG: col.torch_type = native::kUInt64; break;
                case TFLOAT: col.torch_type = native::kFloat32; break;
                case TDOUBLE: col.torch_type = native::kFloat64; break;
                // 'PA': raw bytes, like fixed-width string columns.
                case TSTRING: col.torch_type = native::kUInt8; break;
                // 'PC'/'PM'/'PX' are rejected when read (see
                // read_vla_column_flat); record the true element type
                // instead of the old silent float32 fallback.
                case TCOMPLEX: col.torch_type = native::kComplexFloat; break;
                case TDBLCOMPLEX: col.torch_type = native::kComplexDouble; break;
                default: col.torch_type = native::kFloat32;
            }
            col.width = 8;
            // P descriptors occupy 8 bytes and Q descriptors occupy 16 bytes,
            // regardless of the maximum element repeat reported by CFITSIO.
            const std::string format(tform);
            col.storage_bytes =
                (format.find('Q') != std::string::npos ||
                 format.find('q') != std::string::npos)
                ? 16
                : 8;
        } else {
            switch (typecode) {
                case TLOGICAL:
                    col.type = FITSColumnType::LOGICAL;
                    col.torch_type = native::kBool;
                    col.width = 1;
                    break;
                case TBYTE:
                    col.type = FITSColumnType::BYTE;
                    col.torch_type = native::kUInt8;
                    col.width = 1;
                    break;
                case TSBYTE:
                    // Signed bytes must stay signed: kUInt8 would turn
                    // 128..255 into -128..-1 on every read path.
                    col.type = FITSColumnType::BYTE;
                    col.torch_type = native::kInt8;
                    col.width = 1;
                    break;
                case TBIT:
                    col.type = FITSColumnType::BIT;
                    col.torch_type = native::kUInt8;
                    // Expose bit arrays as uint8[repeat] values (0/1).
                    col.width = 1;
                    break;
                case TSHORT:
                    col.type = FITSColumnType::SHORT;
                    col.torch_type = native::kInt16;
                    col.width = 2;
                    break;
                case TUSHORT:
                    // TFORM 'U' (CFITSIO's unsigned 16-bit code), read as
                    // uint16: int16 turned 40000 into -25536.
                    col.type = FITSColumnType::SHORT;
                    col.torch_type = native::kUInt16;
                    col.width = 2;
                    break;
                case TINT:
                case TUINT:
                    col.type = FITSColumnType::INT;
                    col.torch_type = native::kInt32;
                    col.width = 4;
                    break;
                case TSTRING:
                    col.type = FITSColumnType::STRING;
                    col.torch_type = native::kUInt8;
                    if (is_ascii_) {
                         col.repeat = 1; // One string per row
                         // width_long derives from the TFORM/field width and
                         // must fit int: truncation would corrupt cell sizes
                         // and offsets for absurd TFORM widths (same class as
                         // the repeat guard below).
                         if (width_long < 0 || width_long > 0x7fffffffL) {
                             throw std::runtime_error(
                                 "Column width exceeds supported range for column " + std::string(ttype));
                         }
                         col.width = (int)width_long;
                    } else {
                         // Binary table
                         col.width = 1;
                         // For binary tables, repeat_long is often the string length,
                         // but some FITS writers may populate width_long instead.
                         if (repeat_long > 1) {
        // repeat_long comes from TFORMn and must fit int: truncation would
        // corrupt cell sizes/offsets for absurd TFORM repeats.
        if (repeat_long > 0x7fffffffL) {
            throw std::runtime_error(
                "Column repeat exceeds supported range for column " + std::string(ttype));
        }
        col.repeat = (int)repeat_long;
                         } else if (width_long > 0) {
                             if (width_long > 0x7fffffffL) {
                                 throw std::runtime_error(
                                     "Column width exceeds supported range for column " + std::string(ttype));
                             }
                             col.repeat = (int)width_long;
                         }
                    }
                    break;
                case TLONG:
                    if (is_ascii_ && width_long >= 10) {
                        // An ASCII 'Iw' field of 10 or more characters holds
                        // values past int32 (I10: 2147483648): read int64,
                        // and take the TZERO conventions of a 'K' column.
                        col.type = FITSColumnType::LONG;
                        col.torch_type = native::kInt64;
                        col.width = 8;
                        col.fits_typecode = TLONGLONG;
                        break;
                    }
                    // CFITSIO reports TLONG as FITS 32-bit integer (same code as TINT32BIT).
                    col.type = FITSColumnType::INT;
                    col.torch_type = native::kInt32;
                    col.width = 4;
                    break;
                case TULONG:
                    // TFORM 'V' (CFITSIO's unsigned 32-bit code): a 4-byte
                    // field whatever sizeof(long) is, read as uint32.
                    col.type = FITSColumnType::INT;
                    col.torch_type = native::kUInt32;
                    col.width = 4;
                    break;
                case TLONGLONG:
                    col.type = FITSColumnType::LONG;
                    col.torch_type = native::kInt64;
                    col.width = 8;
                    break;
                case TFLOAT:
                    col.type = FITSColumnType::FLOAT;
                    col.torch_type = native::kFloat32;
                    col.width = 4;
                    break;
                case TDOUBLE:
                    col.type = FITSColumnType::DOUBLE;
                    col.torch_type = native::kFloat64;
                    col.width = 8;
                    break;
                case TCOMPLEX:
                    col.type = FITSColumnType::COMPLEX_FLOAT;
                    col.torch_type = native::kComplexFloat;
                    col.width = 8; // two float32 values
                    break;
                case TDBLCOMPLEX:
                    col.type = FITSColumnType::COMPLEX_DOUBLE;
                    col.torch_type = native::kComplexDouble;
                    col.width = 16; // two float64 values
                    break;
                default:
                    throw std::runtime_error(
                        "Unsupported FITS column typecode " + std::to_string(typecode) +
                        " for column " + std::string(ttype)
                    );
            }
            const std::string geometry =
                "Invalid table geometry for column " + col.name;
            if (is_ascii_) {
                col.storage_bytes = internal::checked_nonnegative_cast<long>(
                    width_long, geometry + " width");
            } else if (col.type == FITSColumnType::BIT) {
                col.storage_bytes = internal::checked_nonnegative_add<long>(
                    static_cast<long>(col.repeat), 7L, geometry + " storage") / 8L;
            } else {
                col.storage_bytes = internal::checked_nonnegative_multiply<long>(
                    static_cast<long>(col.width), static_cast<long>(col.repeat),
                    geometry + " storage");
            }
            if (col.width <= 0 || col.repeat <= 0 || col.storage_bytes <= 0) {
                throw std::runtime_error(geometry + ": non-positive width or repeat");
            }
        }


        columns_.push_back(col);
    }

    // Calculate offsets
    long current_offset = 0;
    for (size_t i = 0; i < columns_.size(); ++i) {
        auto& col = columns_[i];
        if (is_ascii_) {
            long tbcol = 0;
            int tbcol_status = 0;
            char tbcol_key[FLEN_KEYWORD];
            snprintf(tbcol_key, FLEN_KEYWORD, "TBCOL%zu", i + 1);
            fits_read_key(
                handle_.get(), TLONG, tbcol_key, &tbcol, nullptr, &tbcol_status);
            if (tbcol_status != 0 || tbcol <= 0) {
                throw std::runtime_error(
                    "Invalid table geometry for column " + col.name + ": TBCOL");
            }
            col.byte_offset = tbcol - 1;
            current_offset = std::max(
                current_offset,
                internal::checked_nonnegative_add<long>(
                    col.byte_offset, col.storage_bytes,
                    "Invalid table geometry for column " + col.name + " byte offset"));
        } else {
            col.byte_offset = current_offset;
            current_offset = internal::checked_nonnegative_add<long>(
                current_offset, col.storage_bytes,
                "Invalid table geometry for column " + col.name + " byte offset");
        }
    }
    long declared_row_width = 0;
    int row_width_status = 0;
    fits_read_key(
        handle_.get(),
        TLONG,
        const_cast<char*>("NAXIS1"),
        &declared_row_width,
        nullptr,
        &row_width_status
    );
    if (row_width_status != 0 || declared_row_width < 0 ||
        (declared_row_width == 0 && ncols_ != 0)) {
        throw std::runtime_error("Invalid table geometry: NAXIS1");
    }
    if (current_offset > declared_row_width) {
        throw std::runtime_error(
            "Invalid table geometry: aggregate column storage " +
            std::to_string(current_offset) + " exceeds NAXIS1 " +
            std::to_string(declared_row_width));
    }
    row_width_bytes_ = declared_row_width;
    validate_physical_table_extent();
}

void TableReader::ensure_column_scale(int col_idx) {
    auto& col = columns_[col_idx];
    if (col.scale_resolved) {
        return;
    }
    col.scale_resolved = true;
    int scale_status = 0;
    char scale_key[FLEN_KEYWORD];
    const int i = col_idx + 1;
    snprintf(scale_key, FLEN_KEYWORD, "TSCAL%d", i);
    fits_read_key(handle_.get(), TDOUBLE, scale_key, &col.tscale, nullptr, &scale_status);
    const bool has_tscal = (scale_status == 0);
    if (scale_status != 0) {
        scale_status = 0;
        col.tscale = 1.0;
    }
    snprintf(scale_key, FLEN_KEYWORD, "TZERO%d", i);
    fits_read_key(handle_.get(), TDOUBLE, scale_key, &col.tzero, nullptr, &scale_status);
    const bool has_tzero = (scale_status == 0);
    if (scale_status != 0) {
        scale_status = 0;
        col.tzero = 0.0;
    }
    col.scaled = (col.tscale != 1.0 || col.tzero != 0.0);
    if (is_ascii_) {
        // An ASCII field is decimal text: TSCALn / TZEROn are a plain linear
        // map (TZERO = 32768 on an I4 field is no uint16), and its TNULLn is
        // a text read_ascii_columns matches field by field.
        return;
    }
    snprintf(scale_key, FLEN_KEYWORD, "TNULL%d", i);
    long long tnull_val = 0;
    int tnull_status = 0;
    fits_read_key(handle_.get(), TLONGLONG, scale_key, &tnull_val, nullptr, &tnull_status);
    // TNULLn applies to integer columns (B/I/J/K); a bit column has no
    // undefined value, so a TNULL there must not turn bits into NaN (true).
    if (tnull_status == 0 && col.type != FITSColumnType::BIT) {
        col.has_tnull = true;
        col.tnull = tnull_val;
    }
    const int typecode = col.fits_typecode;
    if (col.tscale == 1.0) {
        if ((typecode == TSHORT || typecode == TUSHORT) && detail::is_unsigned_short_offset(col.tzero)) {
            col.is_unsigned_int = true;
            col.unsigned_offset = 32768;
            col.unsigned_target_type = native::kUInt16;
            col.scaled = false;
        } else if (
            // CFITSIO reports FITS `J` as TLONG/TINT32BIT (41), not TINT (31).
            (typecode == TINT || typecode == TUINT || typecode == TLONG ||
             typecode == TINT32BIT) &&
            detail::is_unsigned_long_offset(col.tzero)) {
            col.is_unsigned_int = true;
            col.unsigned_offset = 2147483648;
            col.unsigned_target_type = native::kUInt32;
            col.scaled = false;
        } else if (typecode == TBYTE && col.tzero == -128.0) {
            // Signed-byte convention (TFORM B, TZERO = -128): storage is
            // value XOR 0x80, read back as int8 like the image path.
            col.is_unsigned_int = true;
            col.unsigned_offset = -128;
            col.unsigned_target_type = native::kInt8;
            col.scaled = false;
        } else if (typecode == TLONGLONG && detail::is_unsigned_longlong_offset(col.tzero)) {
            // uint64 convention (TZERO = 2^63). The offset does not fit
            // int64, so unsigned_offset stays 0 and every consumer keys
            // on unsigned_target_type == kUInt64 (sign-bit flip).
            col.is_unsigned_int = true;
            col.unsigned_offset = 0;
            col.unsigned_target_type = native::kUInt64;
            col.scaled = false;
        }
    }
    // Quantize writes TSCAL/TZERO even when they are identity; TNULL on
    // that path must become NaN after the linear map (same as BLANK images).
    if (col.has_tnull && (has_tscal || has_tzero) && !col.is_unsigned_int) {
        col.scaled = true;
    }
}

// A truncated file must raise a clean error instead of SIGBUS on first
// touch: header-derived extents are validated against the real size.
void TableReader::ensure_extent_within_file(off_t file_size, LONGLONG data_offset,
                                            long long rows_before, long long nrows) const {
    const LONGLONG row_bytes = static_cast<LONGLONG>(row_width_bytes_);
    const LONGLONG needed = data_offset
        + static_cast<LONGLONG>(rows_before) * row_bytes
        + static_cast<LONGLONG>(nrows) * row_bytes;
    if (static_cast<LONGLONG>(file_size) < needed) {
        throw std::runtime_error(
            "FITS table is truncated: header claims table bytes through "
            "offset " + std::to_string(static_cast<long long>(needed))
            + " but the file holds only "
            + std::to_string(static_cast<long long>(file_size))
            + "; the copy is incomplete or corrupt");
    }
}

void TableReader::validate_physical_table_extent() const {
    struct stat st;
    if (data_fd() < 0 || ::fstat(data_fd(), &st) != 0) {
        return;
    }
    LONGLONG data_offset = 0;
    LONGLONG data_end = 0;
    int status = 0;
    fits_get_hduaddrll(handle_.get(), nullptr, &data_offset, &data_end, &status);
    if (status != 0 || data_offset < 0 || data_end < data_offset) {
        throw std::runtime_error("Invalid table geometry: HDU extent");
    }
    LONGLONG pcount = 0;
    status = 0;
    fits_read_key(
        handle_.get(), TLONGLONG, const_cast<char*>("PCOUNT"), &pcount, nullptr, &status);
    if (status != 0 || pcount < 0) {
        throw std::runtime_error("Invalid table geometry: PCOUNT");
    }
    const LONGLONG table_bytes =
        internal::checked_nonnegative_multiply<LONGLONG>(
            internal::checked_nonnegative_cast<LONGLONG>(
                row_width_bytes_, "Invalid table geometry: row width"),
            internal::checked_nonnegative_cast<LONGLONG>(
                nrows_, "Invalid table geometry: row count"),
            "Invalid table geometry: table extent");
    const LONGLONG required = internal::checked_nonnegative_add<LONGLONG>(
        data_offset,
        internal::checked_nonnegative_add<LONGLONG>(
            table_bytes, pcount, "Invalid table geometry: HDU data extent"),
        "Invalid table geometry: HDU data extent");
    const LONGLONG file_size = internal::checked_nonnegative_cast<LONGLONG>(
        st.st_size, "Invalid table geometry: physical file size");
    if (required > file_size) {
        // DataUnitTruncated (fits_handle.h): the message keeps "Invalid table
        // geometry", which the Python readers re-raise instead of falling back.
        throw DataUnitTruncated(
            "Invalid table geometry: declared HDU data extent " +
            std::to_string(required) + " exceeds physical file size " +
            std::to_string(file_size),
            filename_, hdu_num_);
    }
}

std::vector<std::string> TableReader::get_column_names() const {
    std::vector<std::string> names;
    for (const auto& col : columns_) {
        names.push_back(col.name);
    }
    return names;
}

// Only a plain disk handle has the on-disk layout used by fd/pread/mmap.
// CFITSIO detects gzip by magic even when the name has no ".gz" suffix.
void TableReader::ensure_table_hdu() {
    int status = 0;
    fits_movabs_hdu(handle_.get(), hdu_num_ + 1, nullptr, &status);
    if (status != 0) {
        char message[FLEN_STATUS];
        fits_get_errstatus(status, message);
        throw std::runtime_error("Invalid table geometry for HDU " + std::to_string(hdu_num_) +
                                 ": " + message);
    }
}

}  // namespace torchfits
