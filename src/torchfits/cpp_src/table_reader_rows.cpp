// TableReader: whole rows, and the columns of fixed width in a binary table,
// whose cells are gathered out of them.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <stdexcept>
#include <string>
#include <unistd.h>

#include "table_reader.h"
#include "checked_arithmetic.h"
#include "core/parallel.h"
#include "hardware.h"
#include "internal_utils.h"
#include "table_gather.h"

namespace torchfits {

namespace {

// Rows are read in pieces of this size, which fit into the cache of a core
// together with the cells that they become. Several threads take turns, so a
// thread on a busy core holds up a small part only.
constexpr size_t kPieceBytes = size_t{128} << 10;

// A mapping is faster than reads when at most this part of each row is wanted.
constexpr size_t kMappedPart = 4;

bool read_exactly(int fd, uint8_t* out, size_t size, off_t offset) {
    while (size > 0) {
        const ssize_t got = ::pread(fd, out, std::min(size, internal::kMostBytesPerCall), offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        out += got;
        size -= static_cast<size_t>(got);
        offset += got;
    }
    return true;
}

}  // namespace

// Where the first row is in the file.
LONGLONG TableReader::data_offset() const {
    LONGLONG offset = 0;
    int status = 0;
    fits_get_hduaddrll(handle_.get(), nullptr, &offset, nullptr, &status);
    if (status != 0) {
        char message[FLEN_STATUS];
        fits_get_errstatus(status, message);
        throw std::runtime_error("Failed to get HDU data offset: " + std::string(message));
    }
    return offset;
}

// Rows as they are in the file. Those of a compressed file come through
// rawlight.
void TableReader::read_rows(long start_row, long num_rows, uint8_t* out) {
    const LONGLONG size = internal::checked_nonnegative_multiply<LONGLONG>(
        num_rows, row_width_bytes_, "Invalid table geometry for the size of rows");
    if (data_fd() >= 0 && table_buffered_read_enabled()) {
        const LONGLONG offset = data_offset() + (start_row - 1) * LONGLONG{row_width_bytes_};
        if (!read_exactly(data_fd(), out, static_cast<size_t>(size), offset)) {
            throw std::runtime_error("Failed to read table rows: the file ends before them");
        }
        return;
    }
    int status = 0;
    fits_read_tblbytes(handle_.get(), start_row, 1, size, out, &status);
    if (status != 0) {
        char message[FLEN_STATUS];
        fits_get_errstatus(status, message);
        throw std::runtime_error("Failed to read table rows: " + std::string(message));
    }
}

// Fill the outputs of columns with fixed width. With may_map, the file may be
// mapped instead of read.
void TableReader::read_fixed_columns(
    const std::vector<int>& col_indices,
    long start_row, long num_rows, bool may_map,
    std::unordered_map<int, ColumnData>& result) {
    struct Target {
        table_gather::ColumnGather gather;
        uint8_t* cells;
    };
    std::vector<Target> targets;
    const size_t row_bytes = static_cast<size_t>(row_width_bytes_);
    size_t wanted = 0;
    for (int col_idx : col_indices) {
        const ColumnInfo& col = columns_[col_idx];
        const native::Tensor& cells = result.at(col_idx).values;
        Target target{table_gather::plan_column_gather(col, row_width_bytes_),
                      static_cast<uint8_t*>(cells.data_ptr())};
        const std::string context = "Invalid table geometry for column " + col.name;
        if (internal::checked_nonnegative_multiply<size_t>(
                static_cast<size_t>(num_rows), target.gather.out_bytes, context) != cells.nbytes()) {
            throw std::runtime_error(context);
        }
        wanted += target.gather.cell_bytes;
        targets.push_back(target);
    }
    if (targets.empty()) {
        return;
    }

    const long rows_at_once = std::clamp<long>(static_cast<long>(kPieceBytes / row_bytes), 1, num_rows);
    const auto gather = [&](const uint8_t* rows, long first, long count) {
        for (const Target& target : targets) {
            table_gather::run_column_gather(
                target.gather, rows, 0, count,
                target.cells + static_cast<size_t>(first) * target.gather.out_bytes);
        }
    };

    if (data_fd() < 0 || !table_buffered_read_enabled()) {
        // Only one thread at a time can use the handle.
        std::vector<uint8_t> rows(static_cast<size_t>(rows_at_once) * row_bytes);
        for (long first = 0; first < num_rows; first += rows_at_once) {
            const long count = std::min(rows_at_once, num_rows - first);
            read_rows(start_row + first, count, rows.data());
            gather(rows.data(), first, count);
        }
        return;
    }

    const LONGLONG start = data_offset();
    MMapHandle map;
    if (may_map && wanted * kMappedPart <= row_bytes) {
        struct stat st {};
        if (::fstat(data_fd(), &st) != 0) {
            throw std::runtime_error("Failed to stat " + filename_);
        }
        ensure_extent_within_file(st.st_size, start, start_row - 1, num_rows);
        map = MMapHandle(data_fd(), static_cast<size_t>(st.st_size));
    }
    std::atomic<bool> is_cut{false};
    core::parallel_for(0, (num_rows - 1) / rows_at_once + 1, 1, [&](int64_t begin, int64_t end) {
        // The threads stay, and with them the pages of this memory.
        thread_local std::vector<uint8_t> room;
        for (int64_t piece = begin; piece < end && !is_cut; ++piece) {
            const long first = static_cast<long>(piece) * rows_at_once;
            const long count = std::min(rows_at_once, num_rows - first);
            const LONGLONG offset = start + (start_row - 1 + first) * LONGLONG{row_width_bytes_};
            if (map.data() != nullptr) {
                gather(map.data() + offset, first, count);
                continue;
            }
            const size_t size = static_cast<size_t>(count) * row_bytes;
            if (room.size() < size) {
                room.resize(size);
            }
            if (read_exactly(data_fd(), room.data(), size, offset)) {
                gather(room.data(), first, count);
            } else {
                is_cut = true;
            }
        }
    });
    if (is_cut) {
        throw std::runtime_error("Failed to read table rows: the file ends before them");
    }
}

}  // namespace torchfits
