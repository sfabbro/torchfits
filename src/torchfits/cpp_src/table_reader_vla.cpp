// TableReader variable-length array (P/Q) columns: descriptors are read and
// validated against the heap extent, then the heap is read in coalesced runs
// and split into rows without a per-row CFITSIO call.

#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

#include "table_reader.h"

#include "checked_arithmetic.h"
#include "fits_detail.h"
#include "hardware.h"
#include "internal_utils.h"

// CFITSIO's byte reader (fitsio2.h, which has no C++ linkage guards); ffmbyt
// is public in fitsio.h.
extern "C" int ffgbyt(fitsfile* fptr, LONGLONG nbytes, void* buffer, int* status);
#ifndef REPORT_EOF
#define REPORT_EOF 0
#endif

namespace torchfits {

// A variable-length column reads in the dtype its fixed-width form has
// under an integer offset convention (TSCAL = 1): int8 for 'PB' with
// TZERO = -128, uint16 / uint32 / uint64 for 'PI' / 'PJ' / 'PK' with
// TZERO = 2^15 / 2^31 / 2^63, the types CFITSIO's fits_get_eqcoltype names.
// They read as float64, which cannot hold every uint64 (2^63 + 1 read as
// 2^63) and made an int8 column a float one. ensure_column_scale marks
// fixed-width columns only: the convention is applied once, in `finish`.
std::optional<native::ScalarType> vla_convention_dtype(const ColumnInfo& col) {
    if (col.tscale != 1.0) return std::nullopt;
    switch (-col.fits_typecode) {
        case TBYTE:
            if (col.tzero == -128.0) return native::kInt8;
            break;
        case TSHORT:
            if (detail::is_unsigned_short_offset(col.tzero)) return native::kUInt16;
            break;
        case TINT:
        case TLONG:  // FITS 'J' (TINT32BIT)
            if (detail::is_unsigned_long_offset(col.tzero)) return native::kUInt32;
            break;
        case TLONGLONG:
            if (detail::is_unsigned_longlong_offset(col.tzero)) return native::kUInt64;
            break;
        default:
            break;
    }
    return std::nullopt;
}

TableReader::ColumnData TableReader::read_vla_column(
    int col_idx, long start_row, long num_rows, const ColumnInfo& col
) {
    {
        // Complex and bit heap elements need a decode this reader does not
        // have (two swapped halves; packed bits counted in bits). Reading
        // them as float32 returned truncated, mistyped data.
        const int vla_type = -col.fits_typecode;
        if (vla_type == TCOMPLEX || vla_type == TDBLCOMPLEX || vla_type == TBIT) {
            throw std::runtime_error(
                "Variable-length complex or bit columns ('PC', 'PM', 'PX') are not "
                "supported: " + col.name);
        }
    }
    const size_t descriptor_count = internal::checked_nonnegative_cast<size_t>(
        num_rows, "Invalid VLA geometry for column " + col.name + " row count");
    std::vector<LONGLONG> repeats(descriptor_count, 0);
    std::vector<LONGLONG> heap_offsets(descriptor_count, 0);
    int status = 0;
    fits_read_descriptsll(
        handle_.get(), col_idx + 1, start_row, num_rows, repeats.data(), heap_offsets.data(), &status);
    if (status != 0) {
        char err_msg[81];
        fits_get_errstatus(status, err_msg);
        throw std::runtime_error(
            "Failed to read VLA descriptors for column " + col.name + ": " + std::string(err_msg));
    }

    size_t elem_bytes = 0;
    switch (col.torch_type) {
        case native::kBool:
        case native::kUInt8:
        case native::kInt8: elem_bytes = 1; break;
        case native::kInt16:
        case native::kUInt16: elem_bytes = 2; break;
        case native::kInt32:
        case native::kUInt32:
        case native::kFloat32: elem_bytes = 4; break;
        case native::kInt64:
        case native::kUInt64:
        case native::kFloat64: elem_bytes = 8; break;
        default:
            throw std::runtime_error("Unsupported VLA scalar type for column " + col.name);
    }

    const size_t offsets_count = internal::checked_nonnegative_add<size_t>(
        descriptor_count, 1, "Invalid VLA geometry for column " + col.name + " offsets");
    std::vector<int64_t> offsets(offsets_count, 0);
    int64_t total = 0;
    for (long i = 0; i < num_rows; i++) {
        const long row = start_row + i;
        if (repeats[i] < 0) {
            throw std::runtime_error(
                "Invalid VLA geometry for column " + col.name + " row " +
                std::to_string(row) + ": negative repeat " +
                std::to_string(repeats[i]));
        }
        if (heap_offsets[i] < 0) {
            throw std::runtime_error(
                "Invalid VLA geometry for column " + col.name + " row " +
                std::to_string(row) + ": negative heap offset " +
                std::to_string(heap_offsets[i]));
        }
        // The checked helpers build their message eagerly; call them only
        // on the (failing) slow path so a clean row costs no allocation.
        int64_t next = 0;
        if (__builtin_add_overflow(total, static_cast<int64_t>(repeats[i]), &next)) {
            total = internal::checked_nonnegative_add<int64_t>(
                total, static_cast<int64_t>(repeats[i]),
                "Invalid VLA geometry for column " + col.name + " row " +
                    std::to_string(row) + " aggregate repeat");
        }
        total = next;
        offsets[i + 1] = total;
    }

    const size_t total_size = internal::checked_nonnegative_cast<size_t>(
        total, "Invalid VLA geometry for column " + col.name + " allocation");
    internal::checked_nonnegative_multiply<size_t>(
        total_size, elem_bytes,
        "Invalid VLA geometry for column " + col.name + " allocation");

    LONGLONG datastart = 0, dataend = 0;
    status = 0;
    fits_get_hduaddrll(handle_.get(), nullptr, &datastart, &dataend, &status);
    if (status != 0 || datastart < 0 || dataend < datastart) {
        throw std::runtime_error("Invalid VLA geometry for column " + col.name + ": HDU extent");
    }
    const LONGLONG table_bytes = internal::checked_nonnegative_multiply<LONGLONG>(
        internal::checked_nonnegative_cast<LONGLONG>(
            row_width_bytes_, "Invalid VLA geometry for column " + col.name + " row width"),
        internal::checked_nonnegative_cast<LONGLONG>(
            nrows_, "Invalid VLA geometry for column " + col.name + " row count"),
        "Invalid VLA geometry for column " + col.name + " table bytes");
    LONGLONG pcount = 0;
    int pcount_status = 0;
    fits_read_key(
        handle_.get(), TLONGLONG, const_cast<char*>("PCOUNT"), &pcount, nullptr, &pcount_status);
    if (pcount_status != 0 || pcount < 0) {
        throw std::runtime_error("Invalid VLA geometry for column " + col.name + ": PCOUNT");
    }
    LONGLONG theap = table_bytes;
    int theap_status = 0;
    fits_read_key(
        handle_.get(), TLONGLONG, const_cast<char*>("THEAP"), &theap, nullptr, &theap_status);
    if (theap_status != 0) {
        theap = table_bytes;
    }
    if (theap < table_bytes) {
        throw std::runtime_error("Invalid VLA geometry for column " + col.name + ": THEAP");
    }
    const LONGLONG data_extent = internal::checked_nonnegative_add<LONGLONG>(
        datastart,
        internal::checked_nonnegative_add<LONGLONG>(
            table_bytes, pcount,
            "Invalid VLA geometry for column " + col.name + " data extent"),
        "Invalid VLA geometry for column " + col.name + " data extent");
    const LONGLONG heap_base = internal::checked_nonnegative_add<LONGLONG>(
        datastart, theap, "Invalid VLA geometry for column " + col.name + " heap base");
    if (heap_base > data_extent || data_extent > dataend) {
        throw std::runtime_error("Invalid VLA geometry for column " + col.name + ": heap extent");
    }
    for (long i = 0; i < num_rows; i++) {
        LONGLONG fast_length = 0, fast_end = 0, fast_abs = 0;
        if (!__builtin_mul_overflow(repeats[i], static_cast<LONGLONG>(elem_bytes), &fast_length) &&
            !__builtin_add_overflow(heap_offsets[i], fast_length, &fast_end) &&
            !__builtin_add_overflow(heap_base, fast_end, &fast_abs) &&
            fast_abs <= data_extent) {
            continue;
        }
        // Slow path: the same checks, raising their descriptive errors.
        const long row = start_row + i;
        const LONGLONG length = internal::checked_nonnegative_multiply<LONGLONG>(
            repeats[i], internal::checked_nonnegative_cast<LONGLONG>(
                            elem_bytes, "Invalid VLA geometry for column " + col.name),
            "Invalid VLA geometry for column " + col.name + " row " +
                std::to_string(row) + " heap length");
        const LONGLONG end = internal::checked_nonnegative_add<LONGLONG>(
            heap_offsets[i], length,
            "Invalid VLA geometry for column " + col.name + " row " +
                std::to_string(row) + " heap range");
        const LONGLONG absolute_end = internal::checked_nonnegative_add<LONGLONG>(
            heap_base, end,
            "Invalid VLA geometry for column " + col.name + " row " +
                std::to_string(row) + " file range");
        if (absolute_end > data_extent) {
            throw std::runtime_error(
                "Invalid VLA geometry for column " + col.name + " row " +
                std::to_string(row) + ": heap range exceeds HDU extent");
        }
    }
    // Each row lies inside the heap, but rows may share or overlap cells,
    // so the decoded size is bounded per row, not in sum: a small file whose
    // many descriptors all name the whole heap would make the allocation
    // below (and its fill) arbitrarily large. The rows asked for may decode
    // to at most the heap present in the HDU, or kSharedDecodeFloor bytes
    // when that is larger (legitimately shared cells in a small heap).
    {
        constexpr uint64_t kSharedDecodeFloor = 256ULL << 20;
        const uint64_t heap_present = static_cast<uint64_t>(data_extent - heap_base);
        const uint64_t decoded = static_cast<uint64_t>(total_size) * elem_bytes;
        if (decoded > std::max(heap_present, kSharedDecodeFloor)) {
            throw std::runtime_error(
                "Invalid VLA geometry for column " + col.name + " rows " +
                std::to_string(start_row) + "-" + std::to_string(start_row + num_rows - 1) +
                ": descriptors decode to " + std::to_string(decoded) +
                " bytes, more than the " + std::to_string(heap_present) +
                "-byte heap they point into (shared or overlapping cells)");
        }
    }

    native::Tensor values = native::empty(
        {total}, native::TensorOptions().dtype(col.torch_type)
    );
    native::Tensor offs = native::copy_of(
        offsets.data(), static_cast<int64_t>(offsets.size()), native::kInt64);

    // TSCAL/TZERO/TNULL follow the fixed-width convention: raw cells in,
    // float64 physical values (NaN at TNULL) out, and an offset-convention
    // column in its integer dtype. The heap decode copies raw cells, so the
    // map is applied once here.
    const auto convention = vla_convention_dtype(col);
    auto finish = [&]() {
        if (convention) {
            values = apply_unsigned_offset(std::move(values), *convention);
        } else if (col.scaled && !col.is_unsigned_int &&
                   values.scalar_type() != native::kBool) {
            values = apply_scale_and_nulls(col, values);
        }
        return ColumnData{values, offs};
    };

    if (total > 0) {
        decode_vla_heap(col, heap_base, repeats, heap_offsets, elem_bytes, offsets, values);
    }
    return finish();
}

// Copy the heap cells of the rows described by (repeats, heap_offsets) into
// `values` (row i at offsets[i]), converted from big-endian storage. Rows are
// coalesced into runs of nearby heap bytes, each read with one CFITSIO byte
// read (ffmbyt + ffgbyt: a plain pread for large runs on a local file, and
// the same call on gzip, memory or remote handles); a run then splits into
// rows in one pass per row (memcpy, a vectorised byte swap, or T/F decode).
// Descriptors may point anywhere in the heap, in any order, shared or
// overlapping: each row is located on its own, only the reads are merged.
// Values as they are stored; `finish` applies TSCAL/TZERO/TNULL.
void TableReader::decode_vla_heap(
    const ColumnInfo& col, LONGLONG heap_base, const std::vector<LONGLONG>& repeats,
    const std::vector<LONGLONG>& heap_offsets, size_t elem_bytes,
    const std::vector<int64_t>& offsets, native::Tensor& values) {
    // Bytes of heap between two rows that one read still spans, and the
    // largest read staged through the scratch buffer. A row larger than that
    // is read straight into `values` and swapped in place.
    constexpr uint64_t kMaxGap = 64 * 1024;
    constexpr uint64_t kMaxRun = 16 * 1024 * 1024;
    uint8_t* const dst_base = static_cast<uint8_t*>(values.data_ptr());
    const bool logical = values.scalar_type() == native::kBool;
    const bool swap = elem_bytes > 1 && host_is_little_endian();

    auto convert = [&](const uint8_t* src, uint8_t* dst, size_t count) {
        if (logical) {
            bool* out = reinterpret_cast<bool*>(dst);
            for (size_t k = 0; k < count; ++k) out[k] = src[k] == 'T';
        } else if (!swap) {
            if (src != dst) std::memcpy(dst, src, count * elem_bytes);
        } else if (elem_bytes == 2) {
            internal::bswap16_copy(src, dst, count);
        } else if (elem_bytes == 4) {
            internal::bswap32_copy(src, dst, count);
        } else {
            internal::bswap64_copy(src, dst, count);
        }
    };
    auto read_bytes = [&](uint64_t heap_off, uint64_t nbytes, void* out) {
        int status = 0;
        ffmbyt(handle_.get(), heap_base + static_cast<LONGLONG>(heap_off), REPORT_EOF, &status);
        ffgbyt(handle_.get(), static_cast<LONGLONG>(nbytes), out, &status);
        if (status != 0) {
            char err_msg[FLEN_STATUS];
            fits_get_errstatus(status, err_msg);
            throw std::runtime_error("Failed to read VLA data for column " + col.name + ": " +
                                     std::string(err_msg));
        }
    };

    const size_t n = repeats.size();
    std::vector<uint8_t> scratch;
    size_t i = 0;
    while (i < n) {
        if (repeats[i] <= 0) {
            ++i;
            continue;
        }
        const uint64_t first_off = static_cast<uint64_t>(heap_offsets[i]);
        const uint64_t first_len = static_cast<uint64_t>(repeats[i]) * elem_bytes;
        if (first_len > kMaxRun) {
            // One large row: read in place, convert in place.
            uint8_t* dst = dst_base + static_cast<size_t>(offsets[i]) * elem_bytes;
            read_bytes(first_off, first_len, dst);
            convert(dst, dst, static_cast<size_t>(repeats[i]));
            ++i;
            continue;
        }
        // Extend a run over the following rows while their cells stay near.
        uint64_t run_begin = first_off;
        uint64_t run_end = first_off + first_len;
        size_t j = i + 1;
        for (; j < n; ++j) {
            if (repeats[j] <= 0) continue;
            const uint64_t off = static_cast<uint64_t>(heap_offsets[j]);
            const uint64_t end = off + static_cast<uint64_t>(repeats[j]) * elem_bytes;
            const uint64_t lo = std::min(run_begin, off);
            const uint64_t hi = std::max(run_end, end);
            const bool near = off + kMaxGap >= run_begin && off <= run_end + kMaxGap;
            if (!near || hi - lo > kMaxRun) break;
            run_begin = lo;
            run_end = hi;
        }
        const uint64_t run_bytes = run_end - run_begin;
        if (scratch.size() < run_bytes) scratch.resize(static_cast<size_t>(run_bytes));
        read_bytes(run_begin, run_bytes, scratch.data());
        for (size_t k = i; k < j; ++k) {
            if (repeats[k] <= 0) continue;
            const uint8_t* src =
                scratch.data() + (static_cast<uint64_t>(heap_offsets[k]) - run_begin);
            convert(src, dst_base + static_cast<size_t>(offsets[k]) * elem_bytes,
                    static_cast<size_t>(repeats[k]));
        }
        i = j;
    }
}

}  // namespace torchfits
