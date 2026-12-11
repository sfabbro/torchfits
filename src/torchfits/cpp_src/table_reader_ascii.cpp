// TableReader ASCII-table reads: whole rows are read at once (one pread on
// the raw fd, else fits_read_tblbytes) and each requested field is converted
// with CFITSIO's own ASCII converters, the ones fits_read_col applies.
//
// fits_read_col gathers an ASCII field row by row through CFITSIO's
// 2880-byte block buffers: one read() per block of the row span, for every
// column. A one-column filter over a 10k-row table (456 KB) on CANFAR paid
// ~100 reads and trailed fitsio, which reads the same way (1.05x); reading
// the span once makes the syscalls one per 8 MiB.

#include <cerrno>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unistd.h>

#include "table_reader.h"
#include "checked_arithmetic.h"

// CFITSIO's string-to-number converters (getcol[bijkejd].c, declared in its
// private fitsio2.h). The vendored CFITSIO is linked into this extension.
extern "C" {
int fffstri2(char* input, long ntodo, double scale, double zero, long twidth,
             double implipower, int nullcheck, char* snull, short nullval,
             char* nullarray, int* anynull, short* output, int* status);
int fffstrint(char* input, long ntodo, double scale, double zero, long twidth,
              double implipower, int nullcheck, char* snull, int nullval,
              char* nullarray, int* anynull, int* output, int* status);
int fffstri8(char* input, long ntodo, double scale, double zero, long twidth,
             double implipower, int nullcheck, char* snull, LONGLONG nullval,
             char* nullarray, int* anynull, LONGLONG* output, int* status);
int fffstrr4(char* input, long ntodo, double scale, double zero, long twidth,
             double implipower, int nullcheck, char* snull, float nullval,
             char* nullarray, int* anynull, float* output, int* status);
int fffstrr8(char* input, long ntodo, double scale, double zero, long twidth,
             double implipower, int nullcheck, char* snull, double nullval,
             char* nullarray, int* anynull, double* output, int* status);
}

namespace torchfits {

namespace {

// Rows of one chunk: at most this many bytes of whole rows.
constexpr size_t kAsciiChunkBytes = 8 * 1024 * 1024;

// fitsio2.h's ASCII_NULL_UNDEFINED: the TNULL string fits_get_acolparms
// returns for a column without TNULLn. Given as the converters' null string,
// it turns their null test off; an empty string would match every field.
constexpr char kAsciiNullUndefined = 1;

[[noreturn]] void throw_status(const std::string& what, int status) {
    char err_msg[81];
    fits_get_errstatus(status, err_msg);
    throw std::runtime_error(what + ": " + std::string(err_msg));
}

}  // namespace

std::vector<int> TableReader::read_ascii_columns(
    const std::vector<int>& col_indices,
    long start_row, long num_rows,
    std::unordered_map<int, ColumnData>& result) {

    struct Field {
        int col_idx;
        long offset;       // byte offset of the field in a row
        long width;        // field width in chars
        double power;      // 10**implied decimals (TFORM Fw.d / Ew.d / Dw.d)
        bool raw_string;   // an 'A' field copied as bytes
    };
    std::vector<Field> fields;
    std::vector<int> left;
    fields.reserve(col_indices.size());
    for (int col_idx : col_indices) {
        const auto& col = columns_[col_idx];
        const bool numeric =
            col.type == FITSColumnType::SHORT || col.type == FITSColumnType::INT ||
            col.type == FITSColumnType::LONG || col.type == FITSColumnType::FLOAT ||
            col.type == FITSColumnType::DOUBLE;
        if (!numeric && col.type != FITSColumnType::STRING) {
            left.push_back(col_idx);
            continue;
        }
        char ttype[FLEN_VALUE] = {0}, tunit[FLEN_VALUE] = {0}, tform[FLEN_VALUE] = {0};
        char tnull[FLEN_VALUE] = {0}, tdisp[FLEN_VALUE] = {0};
        long tbcol = 0;
        double tscal = 1.0, tzero = 0.0;
        int status = 0;
        fits_get_acolparms(fptr_, col_idx + 1, ttype, &tbcol, tunit, tform,
                           &tscal, &tzero, tnull, tdisp, &status);
        int code = 0, decimals = 0;
        long width = 0;
        if (status == 0) {
            fits_ascii_tform(tform, &code, &width, &decimals, &status);
        }
        // A column with a TNULLn stays on fits_read_col, which owns the
        // null-field rules (fields left unwritten, empty strings).
        if (status != 0 || width <= 0 || tbcol <= 0 ||
            tbcol - 1 + width > row_width_bytes_ || tnull[0] != kAsciiNullUndefined ||
            (!numeric && width != col.width)) {
            left.push_back(col_idx);
            continue;
        }
        double power = 1.0;
        for (int i = 0; i < decimals; ++i) {
            power *= 10.0;
        }
        fields.push_back(Field{col_idx, tbcol - 1, width, power, !numeric});
    }
    if (fields.empty() || num_rows <= 0) {
        return col_indices;
    }

    // The data offset is cached (see read_columns_buffered).
    int data_fd = -1;
    if (data_fd_ >= 0) {
        if (data_offset_ < 0) {
            LONGLONG headstart = 0, dataend = 0;
            int addr_status = 0;
            fits_get_hduaddrll(fptr_, &headstart, &data_offset_, &dataend, &addr_status);
            if (addr_status != 0 || data_offset_ <= 0) {
                data_offset_ = -1;
            }
        }
        if (data_offset_ > 0) {
            data_fd = data_fd_;
        }
    }

    const size_t row_bytes = internal::checked_nonnegative_cast<size_t>(
        row_width_bytes_, "Invalid table geometry for ASCII row width");
    const long rows_per_chunk = std::max(
        1L, std::min(num_rows, static_cast<long>(kAsciiChunkBytes / std::max<size_t>(row_bytes, 1))));
    const size_t chunk_bytes = internal::checked_nonnegative_multiply<size_t>(
        static_cast<size_t>(rows_per_chunk), row_bytes,
        "Invalid table geometry for ASCII chunk");
    if (scratch_buffer_.size() < chunk_bytes) {
        scratch_buffer_.resize(chunk_bytes);
    }
    long max_width = 0;
    for (const auto& f : fields) {
        max_width = std::max(max_width, f.width);
    }
    // Packed fields of one column for one chunk, plus a NUL for the
    // converters' last field.
    std::vector<char> packed(static_cast<size_t>(rows_per_chunk) *
                             static_cast<size_t>(max_width) + 1);
    char no_null[2] = {kAsciiNullUndefined, 0};

    for (long done = 0; done < num_rows;) {
        const long rows = std::min(rows_per_chunk, num_rows - done);
        const size_t nbytes = static_cast<size_t>(rows) * row_bytes;
        uint8_t* buffer = scratch_buffer_.data();
        if (data_fd >= 0) {
            const off_t base = static_cast<off_t>(data_offset_) +
                static_cast<off_t>(start_row - 1 + done) * static_cast<off_t>(row_bytes);
            size_t got = 0;
            while (got < nbytes) {
                const ssize_t n = ::pread(data_fd, buffer + got, nbytes - got,
                                          base + static_cast<off_t>(got));
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                if (n <= 0) {
                    throw std::runtime_error(
                        "Failed to read ASCII table rows: " +
                        std::string(n < 0 ? std::strerror(errno) : "unexpected end of file"));
                }
                got += static_cast<size_t>(n);
            }
        } else {
            int status = 0;
            fits_read_tblbytes(fptr_, start_row + done, 1, static_cast<LONGLONG>(nbytes),
                               buffer, &status);
            if (status != 0) {
                throw_status("Failed to read ASCII table rows", status);
            }
        }

        for (const auto& f : fields) {
            const auto& col = columns_[f.col_idx];
            native::Tensor tensor = result[f.col_idx].fixed_data;
            const uint8_t* src = buffer + f.offset;
            if (f.raw_string) {
                // fits_read_col returns the field up to its first NUL;
                // torchfits pads it back to the width with blanks.
                uint8_t* dst = static_cast<uint8_t*>(tensor.data_ptr()) +
                    static_cast<size_t>(done) * static_cast<size_t>(col.width);
                for (long r = 0; r < rows; ++r, src += row_bytes, dst += col.width) {
                    const void* nul = std::memchr(src, 0, static_cast<size_t>(f.width));
                    const size_t len = nul == nullptr
                        ? static_cast<size_t>(f.width)
                        : static_cast<size_t>(static_cast<const uint8_t*>(nul) - src);
                    std::memcpy(dst, src, len);
                    std::memset(dst + len, ' ', static_cast<size_t>(col.width) - len);
                }
                continue;
            }
            char* out = packed.data();
            for (long r = 0; r < rows; ++r, src += row_bytes) {
                std::memcpy(out + static_cast<size_t>(r) * static_cast<size_t>(f.width),
                            src, static_cast<size_t>(f.width));
            }
            out[static_cast<size_t>(rows) * static_cast<size_t>(f.width)] = '\0';
            // Raw storage values: what fits_read_col returns after
            // fits_set_tscale(1, 0) for a column without TNULLn. TSCAL/TZERO
            // are applied by the caller.
            int status = 0, anynull = 0;
            char nullflag = 0;
            switch (col.type) {
                case FITSColumnType::SHORT:
                    fffstri2(out, rows, 1.0, 0.0, f.width, f.power, 0, no_null, 0,
                             &nullflag, &anynull, tensor.data_ptr<int16_t>() + done, &status);
                    break;
                case FITSColumnType::INT:
                    fffstrint(out, rows, 1.0, 0.0, f.width, f.power, 0, no_null, 0,
                              &nullflag, &anynull, tensor.data_ptr<int32_t>() + done, &status);
                    break;
                case FITSColumnType::LONG:
                    fffstri8(out, rows, 1.0, 0.0, f.width, f.power, 0, no_null, 0,
                             &nullflag, &anynull,
                             reinterpret_cast<LONGLONG*>(tensor.data_ptr<int64_t>() + done),
                             &status);
                    break;
                case FITSColumnType::FLOAT:
                    fffstrr4(out, rows, 1.0, 0.0, f.width, f.power, 0, no_null, 0.0f,
                             &nullflag, &anynull, tensor.data_ptr<float>() + done, &status);
                    break;
                case FITSColumnType::DOUBLE:
                    fffstrr8(out, rows, 1.0, 0.0, f.width, f.power, 0, no_null, 0.0,
                             &nullflag, &anynull, tensor.data_ptr<double>() + done, &status);
                    break;
                default:
                    break;
            }
            if (status == OVERFLOW_ERR) {
                // The converters' internal overflow code (-11), which
                // fits_get_errstatus does not know; fits_read_col reports
                // it as NUM_OVERFLOW.
                status = NUM_OVERFLOW;
            }
            if (status != 0) {
                throw_status("Failed to read column " + col.name, status);
            }
        }
        done += rows;
    }
    return left;
}

}  // namespace torchfits
