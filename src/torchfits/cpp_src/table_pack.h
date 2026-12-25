#pragma once

// Row-packed binary-table writes, shared by the table creator
// (write_table_hdu) and the row writers (stream batches, appends).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <fitsio.h>

#include "internal_utils.h"

namespace torchfits {
namespace table_pack {

// A FITS logical null (an undefined value, stored as byte 0; CFITSIO's
// fits_write_colnull) is this code in the byte stream the packers read for a
// logical column. It comes from Python as a separate null mask, folded in at
// the binding (logical_nulls.h): numpy / torch booleans only ever hold 0 or 1.
// Read bool payloads as bytes, never as `bool` (a `bool` holding 2 is
// undefined behaviour).
constexpr uint8_t kLogicalNull = 2;

// The logical code (0 false, 1 true, kLogicalNull undefined) of one byte of a
// bool payload.
inline uint8_t logical_code(uint8_t raw) {
    return raw == 0 ? 0 : (raw == kLogicalNull ? kLogicalNull : 1);
}

// Where a logical payload goes: a fixed-width L column holds nulls; a bit
// (X) column and a variable-length L cell have no null to hold.
enum class LogicalTarget { kNullable, kBit, kVariableLength };

// The logical codes (0, 1, kLogicalNull) of n elements of a bool payload
// (read as bytes) or a uint8 one (non-zero is true), into out. A null the
// target cannot hold throws, naming the column.
inline void logical_codes(const uint8_t* src, size_t n, bool from_bool,
                          LogicalTarget target, const std::string& column,
                          unsigned char* out) {
    for (size_t i = 0; i < n; ++i) {
        const uint8_t code = from_bool ? logical_code(src[i]) : (src[i] ? 1 : 0);
        if (code == kLogicalNull && target != LogicalTarget::kNullable) {
            // invalid_argument: a ValueError in Python, as the Python-side
            // refusals of the same values are.
            throw std::invalid_argument(
                "column '" + column + "': " +
                (target == LogicalTarget::kBit
                     ? "a bit (X) column has no null value; fill the nulls or "
                       "write a fixed-width logical (L) column"
                     : "a null inside a variable-length logical cell cannot be "
                       "written; fill the nulls"));
        }
        out[i] = code;
    }
}

// The bytes of a bit (X) column, from `repeat` values for each row (see
// logical_codes). A row fills whole bytes, from the highest bit of the first.
inline std::vector<uint8_t> packed_bits(const uint8_t* src, size_t rows, size_t repeat,
                                        bool from_bool, const std::string& column) {
    const size_t row_bytes = (repeat + 7) / 8;
    std::vector<uint8_t> bytes(rows * row_bytes, 0);
    std::vector<unsigned char> codes(repeat);
    for (size_t r = 0; r < rows; ++r) {
        logical_codes(src + r * repeat, repeat, from_bool, LogicalTarget::kBit, column,
                      codes.data());
        for (size_t k = 0; k < repeat; ++k) {
            bytes[r * row_bytes + k / 8] |= static_cast<uint8_t>(codes[k] << (7 - k % 8));
        }
    }
    return bytes;
}

// ---------------------------------------------------------------------------
// Row-packed binary-table writes
// ---------------------------------------------------------------------------
// fits_write_col writes one column at a time: every element is a separate
// strided group (one ffpbyt per element for logicals), and each column pass
// re-reads and rewrites every record of the table through CFITSIO's 40
// 2880-byte buffers. A table of fixed-width columns is instead laid out row
// by row in ~1 MiB chunks (big-endian, logicals as 'T'/'F', strings blank
// padded -- the bytes fits_write_col would produce) and written with
// fits_write_tblbytes, one write() per chunk.
struct PackedColumn {
    const uint8_t* src = nullptr;          // fixed: C-contiguous payload
    const std::vector<std::string>* strings = nullptr;  // string column
    size_t src_itemsize = 0;  // fixed-width byte strings in `src`
    LONGLONG offset = 0;   // byte offset in the row
    LONGLONG repeat = 0;   // elements (chars) per row
    int elem_size = 0;     // payload bytes per element
    int swap_unit = 0;     // bytes per swapped unit (complex: half an element)
    bool logical = false;
};

inline void pack_column_rows(const PackedColumn& c, uint8_t* rows, LONGLONG rowlen,
                             LONGLONG first_row, LONGLONG nrows) {
    uint8_t* dst = rows + c.offset;
    if (c.src_itemsize > 0) {
        const size_t width = static_cast<size_t>(c.repeat);
        const uint8_t* cell = c.src + static_cast<size_t>(first_row) * c.src_itemsize;
        for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen, cell += c.src_itemsize) {
            size_t n = std::min(c.src_itemsize, width);
            const void* nul = std::memchr(cell, 0, n);
            if (nul != nullptr) n = static_cast<size_t>(static_cast<const uint8_t*>(nul) - cell);
            std::memcpy(dst, cell, n);
            std::memset(dst + n, ' ', width - n);
        }
        return;
    }
    if (c.strings != nullptr) {
        const size_t width = static_cast<size_t>(c.repeat);
        for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen) {
            const std::string& v = (*c.strings)[static_cast<size_t>(first_row + r)];
            // CFITSIO copies up to the first NUL, then blank-fills.
            size_t n = std::min(v.size(), width);
            const void* nul = std::memchr(v.data(), '\0', n);
            if (nul != nullptr) n = static_cast<size_t>(static_cast<const char*>(nul) - v.data());
            std::memcpy(dst, v.data(), n);
            std::memset(dst + n, ' ', width - n);
        }
        return;
    }
    const size_t row_bytes = static_cast<size_t>(c.repeat) * static_cast<size_t>(c.elem_size);
    const uint8_t* src = c.src + static_cast<size_t>(first_row) * row_bytes;
    if (c.logical) {
        for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen, src += row_bytes) {
            for (size_t k = 0; k < row_bytes; ++k)
                dst[k] = src[k] == kLogicalNull ? '\0' : (src[k] ? 'T' : 'F');
        }
        return;
    }
    const size_t units = row_bytes / static_cast<size_t>(c.swap_unit);
    switch (c.swap_unit) {
        case 1:
            for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen, src += row_bytes)
                std::memcpy(dst, src, row_bytes);
            break;
        case 2:
            if (units == 1) {
                for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen, src += 2)
                    torchfits::internal::store_unaligned<uint16_t>(
                        dst, torchfits::internal::bswap_16(torchfits::internal::load_unaligned<uint16_t>(src)));
            } else {
                for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen, src += row_bytes)
                    torchfits::internal::bswap16_copy(src, dst, units);
            }
            break;
        case 4:
            if (units == 1) {
                for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen, src += 4)
                    torchfits::internal::store_unaligned<uint32_t>(
                        dst, torchfits::internal::bswap_32(torchfits::internal::load_unaligned<uint32_t>(src)));
            } else {
                for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen, src += row_bytes)
                    torchfits::internal::bswap32_copy(src, dst, units);
            }
            break;
        default:
            if (units == 1) {
                for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen, src += 8)
                    torchfits::internal::store_unaligned<uint64_t>(
                        dst, torchfits::internal::bswap_64(torchfits::internal::load_unaligned<uint64_t>(src)));
            } else {
                for (LONGLONG r = 0; r < nrows; ++r, dst += rowlen, src += row_bytes)
                    torchfits::internal::bswap64_copy(src, dst, units);
            }
            break;
    }
}

// Write `cols` (all `nrows` rows of each, from table row `first_row`, 1-based)
// into the binary table at the current HDU.
// Bytes of columns not in `cols` are left zero for their own writer.
inline void write_packed_rows(fitsfile* fptr, const std::vector<PackedColumn>& cols,
                              LONGLONG first_row, LONGLONG nrows, LONGLONG rowlen,
                              int* status) {
    if (cols.empty() || nrows <= 0 || rowlen <= 0 || *status > 0) return;
    constexpr LONGLONG kChunkBytes = 1LL << 20;
    const LONGLONG chunk_rows = std::max<LONGLONG>(1, kChunkBytes / rowlen);
    std::vector<uint8_t> buf(static_cast<size_t>(std::min(chunk_rows, nrows) * rowlen), 0);
    for (LONGLONG row0 = 0; row0 < nrows && *status <= 0; row0 += chunk_rows) {
        const LONGLONG n = std::min(chunk_rows, nrows - row0);
        for (const auto& c : cols) pack_column_rows(c, buf.data(), rowlen, row0, n);
        fits_write_tblbytes(fptr, first_row + row0, 1, n * rowlen, buf.data(), status);
    }
}

// ---------------------------------------------------------------------------
// Variable-length (heap) column descriptors
// ---------------------------------------------------------------------------
// A 'P' descriptor holds the element count and heap offset as 32-bit
// integers; 'Q' holds them as 64-bit integers (FITS 4.0 section 7.3.5). The
// writers choose 'Q' when a 'P' field could not hold a value: a heap of more
// than 2^31 - 1 bytes or a row of more than 2^31 - 1 elements.
constexpr unsigned long long kMaxPDescriptorValue = 0x7FFFFFFFULL;

// Index of the descriptor letter ('P'/'Q', either case) in a binary TFORM
// such as "1PJ(7)", or npos when the TFORM is not a variable-length one.
inline size_t vla_descriptor_index(const std::string& tform) {
    size_t i = 0;
    while (i < tform.size() && (tform[i] == ' ' || (tform[i] >= '0' && tform[i] <= '9'))) ++i;
    if (i < tform.size() && (tform[i] == 'P' || tform[i] == 'p' || tform[i] == 'Q' ||
                             tform[i] == 'q')) {
        return i;
    }
    return std::string::npos;
}

// 'P' or 'Q' for a variable-length TFORM, '\0' otherwise.
inline char vla_descriptor(const std::string& tform) {
    const size_t i = vla_descriptor_index(tform);
    if (i == std::string::npos) return '\0';
    return (tform[i] == 'Q' || tform[i] == 'q') ? 'Q' : 'P';
}

// The element letter of a variable-length TFORM ("1PE(5)" -> 'E').
inline char vla_element_code(const std::string& tform) {
    const size_t i = vla_descriptor_index(tform);
    if (i == std::string::npos || i + 1 >= tform.size()) return '\0';
    const char c = tform[i + 1];
    return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c;
}

// `tform` with a 64-bit 'Q' descriptor (element code and max length kept).
inline std::string tform_with_q_descriptor(std::string tform) {
    const size_t i = vla_descriptor_index(tform);
    if (i != std::string::npos) tform[i] = 'Q';
    return tform;
}

// Heap bytes taken by `nelem` elements of a variable-length column whose
// element letter is `code` (bits for 'X', rounded up to whole bytes).
inline unsigned long long vla_heap_bytes(char code, unsigned long long nelem) {
    switch (code) {
        case 'X': return (nelem + 7) / 8;
        case 'L': case 'B': case 'A': return nelem;
        case 'I': return nelem * 2;
        case 'J': case 'E': return nelem * 4;
        case 'K': case 'D': case 'C': return nelem * 8;
        case 'M': return nelem * 16;
        default: return nelem * 8;
    }
}

}  // namespace table_pack
}  // namespace torchfits
