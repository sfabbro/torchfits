// TableReader::read_columns_mmap_filtered: the rows of a window for which all
// filters hold. The filters look at the cells as the mapped file has them, and
// only the rows that are left are decoded.

#include <algorithm>
#include <bit>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <sys/stat.h>

#include "table_reader.h"
#include "hardware.h"
#include "table_gather.h"

namespace torchfits {

namespace {

// One thread at a time looks at a block of rows, whose numbers fit into the
// cache of its core.
constexpr long kBlockRows = 1L << 16;

// What one filter asks of the cells of its column.
struct Condition {
    size_t offset = 0;  // of the cell in its row
    size_t width = 0;   // bytes of the cell
    // Floating point numbers are compared with the literal.
    bool is_float = false;
    FilterOp op = FilterOp::EQ;
    double number = 0.0;
    // Integers are counted from the smallest one that the column can hold.
    // Then those that match are the ones from `first` to `first + more`, or all
    // others.
    uint64_t sign = 0;  // the sign bit, for cells that have one
    uint64_t first = 0;
    uint64_t more = 0;
    bool others = false;
};

Condition condition_for(const ColumnInfo& col, const TableFilter& filter) {
    Condition c;
    c.offset = static_cast<size_t>(col.byte_offset);
    c.width = static_cast<size_t>(col.width);
    c.op = filter.op;
    c.number = filter.number;
    c.is_float = col.type == FITSColumnType::FLOAT || col.type == FITSColumnType::DOUBLE;
    if (c.is_float) return c;

    // TFORM B, U and V are unsigned. TZERO moves the numbers so that a column
    // with a sign has none, or the other way round.
    const bool is_moved = col.is_unsigned_int;
    const int type = col.fits_typecode;
    if (type != TBYTE && type != TULONG && !(type == TUSHORT && !is_moved)) {
        c.sign = uint64_t{1} << (8 * c.width - 1);
    }
    Integer low = -static_cast<Integer>(c.sign);
    if (is_moved && col.unsigned_target_type == native::kUInt64) {
        low = 0;
    } else if (is_moved) {
        low += col.unsigned_offset;
    }
    const Integer high = low + (Integer{1} << (8 * c.width)) - 1;

    Integer from = low, to = high;
    switch (filter.op) {
        // No integer is equal to a fraction, and then `from` is after `to`.
        case FilterOp::EQ: case FilterOp::NE: from = filter.ceil; to = filter.floor; break;
        case FilterOp::GT: from = filter.floor + 1; break;
        case FilterOp::GE: from = filter.ceil; break;
        case FilterOp::LT: to = filter.ceil - 1; break;
        case FilterOp::LE: to = filter.floor; break;
    }
    from = std::max(from, low);
    to = std::min(to, high);
    c.others = filter.op == FilterOp::NE;
    if (from > to) {
        // None matches: all others of all.
        from = low;
        to = high;
        c.others = !c.others;
    }
    c.first = static_cast<uint64_t>(from - low);
    c.more = static_cast<uint64_t>(to - from);
    return c;
}

// Keep those of `n` rows whose cells pass the test, and say how many these are.
template <class Cell, class Test>
size_t keep_if(const uint8_t* cells, size_t row_bytes, long* rows, size_t n, const Test& test) {
    size_t kept = 0;
    for (size_t i = 0; i < n; ++i) {
        const long row = rows[i];
        Cell cell;
        std::memcpy(&cell, cells + static_cast<size_t>(row) * row_bytes, sizeof(Cell));
        if constexpr (std::endian::native == std::endian::little) {
            cell = table_gather::swap_bytes<sizeof(Cell)>(cell);
        }
        // Without a branch, which would be a guess for every row.
        rows[kept] = row;
        kept += test(cell);
    }
    return kept;
}

template <class Cell>
size_t keep_integers(const Condition& c, const uint8_t* cells, size_t row_bytes, long* rows, size_t n) {
    const auto sign = static_cast<Cell>(c.sign), first = static_cast<Cell>(c.first),
               more = static_cast<Cell>(c.more);
    return keep_if<Cell>(cells, row_bytes, rows, n, [=, others = c.others](Cell cell) {
        return (static_cast<Cell>((cell ^ sign) - first) <= more) != others;
    });
}

template <class Cell, class Float>
size_t keep_floats(const Condition& c, const uint8_t* cells, size_t row_bytes, long* rows, size_t n) {
    const auto number = static_cast<Float>(c.number);
    const auto keep = [&](const auto& holds) {
        return keep_if<Cell>(cells, row_bytes, rows, n, [&](Cell cell) {
            Float value;  // std::bit_cast needs headers of 2022 or later
            std::memcpy(&value, &cell, sizeof value);
            return holds(value);
        });
    };
    switch (c.op) {
        case FilterOp::EQ: return keep([=](Float x) { return x == number; });
        // As in SQL, and unlike in C++, NaN is not different from a number.
        case FilterOp::NE: return keep([=](Float x) { return (x < number) | (x > number); });
        case FilterOp::GT: return keep([=](Float x) { return x > number; });
        case FilterOp::LT: return keep([=](Float x) { return x < number; });
        case FilterOp::GE: return keep([=](Float x) { return x >= number; });
        case FilterOp::LE: return keep([=](Float x) { return x <= number; });
    }
    return 0;
}

size_t keep_matches(const Condition& c, const uint8_t* table, size_t row_bytes, long* rows, size_t n) {
    const uint8_t* cells = table + c.offset;
    switch (c.width) {
        case 1: return keep_integers<uint8_t>(c, cells, row_bytes, rows, n);
        case 2: return keep_integers<uint16_t>(c, cells, row_bytes, rows, n);
        case 4: return c.is_float ? keep_floats<uint32_t, float>(c, cells, row_bytes, rows, n)
                                  : keep_integers<uint32_t>(c, cells, row_bytes, rows, n);
        default: return c.is_float ? keep_floats<uint64_t, double>(c, cells, row_bytes, rows, n)
                                   : keep_integers<uint64_t>(c, cells, row_bytes, rows, n);
    }
}

bool is_filterable(const ColumnInfo& col) {
    switch (col.type) {
        case FITSColumnType::BYTE: case FITSColumnType::SHORT: case FITSColumnType::INT:
        case FITSColumnType::LONG: case FITSColumnType::FLOAT: case FITSColumnType::DOUBLE:
            return col.repeat == 1;
        default:
            return false;
    }
}

}  // namespace

// The window starts at row `start_row`, counted from 1, and has `num_rows` rows,
// or all that follow if that is -1. It ends with the table.
std::vector<std::pair<std::string, TableReader::ColumnData>> TableReader::read_columns_mmap_filtered(
    const std::vector<std::string>& column_names,
    const std::vector<TableFilter>& filters,
    long start_row, long num_rows) {
    ensure_table_hdu();
    if (filters.empty()) {
        throw std::runtime_error("Filters cannot be empty in read_columns_mmap_filtered");
    }
    if (is_ascii_) {
        throw std::runtime_error("ASCII tables are not supported for mmap filtered reads");
    }
    if (data_fd() < 0) {
        throw std::runtime_error(
            "filtered mmap scans require an uncompressed local file; "
            "the caller falls back to the Arrow predicate engine");
    }
    if (start_row < 1) {
        throw std::runtime_error("Invalid start row: " + std::to_string(start_row));
    }
    if (num_rows < -1) {
        throw std::runtime_error("Invalid table row count: " + std::to_string(num_rows));
    }

    std::vector<Condition> conditions;
    for (const TableFilter& filter : filters) {
        const auto col = std::find_if(columns_.begin(), columns_.end(),
                                      [&](const ColumnInfo& c) { return c.name == filter.col_name; });
        if (col == columns_.end()) {
            throw std::runtime_error("Filter column not found: " + filter.col_name);
        }
        ensure_column_scale(static_cast<int>(col - columns_.begin()));
        if (col->scaled) {
            throw std::runtime_error(
                "Filtering on scaled columns is not supported for mmap filtered reads: " + col->name);
        }
        if (!is_filterable(*col)) {
            throw std::runtime_error("Filtering on column type is not supported: " + col->name);
        }
        conditions.push_back(condition_for(*col, filter));
    }
    const std::vector<int> wanted = resolve_columns(column_names);
    for (int index : wanted) {
        ensure_column_scale(index);
        const ColumnInfo& col = columns_[index];
        if (col.scaled) {
            throw std::runtime_error("Scaled columns not supported for mmap filtered reads: " + col.name);
        }
        if (col.type == FITSColumnType::VARIABLE) {
            throw std::runtime_error("VLA columns not supported for mmap filtered reads: " + col.name);
        }
    }

    const long begin = std::min(start_row - 1, nrows_);
    const long end = num_rows == -1 || num_rows > nrows_ - begin ? nrows_ : begin + num_rows;
    struct stat about {};
    if (::fstat(data_fd(), &about) != 0) throw std::runtime_error("Failed to stat file");
    const LONGLONG start = data_offset();
    ensure_extent_within_file(about.st_size, start, begin, end - begin);
    const MMapHandle map(data_fd(), static_cast<size_t>(about.st_size));
    if (map.data() == nullptr) throw std::runtime_error("Failed to mmap");
    const uint8_t* const table = map.data() + start;
    const auto row_bytes = static_cast<size_t>(row_width_bytes_);

    const long blocks = (end - begin + kBlockRows - 1) / kBlockRows;
    std::vector<std::vector<long>> matches(static_cast<size_t>(blocks));
    native::parallel_for(0, blocks, 1, [&](long first, long last) {
        std::vector<long> rows;
        for (long block = first; block < last; ++block) {
            const long top = begin + block * kBlockRows;
            rows.resize(static_cast<size_t>(std::min(kBlockRows, end - top)));
            std::iota(rows.begin(), rows.end(), top);
            size_t n = rows.size();
            for (const Condition& c : conditions) n = keep_matches(c, table, row_bytes, rows.data(), n);
            matches[static_cast<size_t>(block)].assign(rows.begin(), rows.begin() + static_cast<long>(n));
        }
    });
    std::vector<long> rows;
    for (const auto& block : matches) rows.insert(rows.end(), block.begin(), block.end());

    const long count = static_cast<long>(rows.size());
    std::vector<std::pair<std::string, ColumnData>> result;
    for (int index : wanted) {
        const ColumnInfo& col = columns_[index];
        std::vector<int64_t> shape{count};
        if (col.type == FITSColumnType::STRING || col.repeat > 1) {
            shape.push_back(col.repeat);
        }
        native::Tensor values = native::empty(
            shape, native::TensorOptions().dtype(
                       col.type == FITSColumnType::BIT ? native::kBool : col.torch_type));
        uint8_t* const cells = static_cast<uint8_t*>(values.data_ptr());
        const auto gather = table_gather::plan_column_gather(col, row_width_bytes_);
        native::parallel_for(0, count, 2048, [&](long first, long last) {
            for (long k = first; k < last;) {
                // Rows side by side are gathered together.
                long next = k + 1;
                while (next < last && rows[next] == rows[next - 1] + 1) {
                    ++next;
                }
                table_gather::run_column_gather(
                    gather, table + static_cast<size_t>(rows[k]) * row_bytes, 0, next - k,
                    cells + static_cast<size_t>(k) * gather.out_bytes);
                k = next;
            }
        });
        if (col.is_unsigned_int) {
            values = apply_unsigned_offset(std::move(values), col.unsigned_target_type);
        }
        result.emplace_back(col.name, ColumnData{std::move(values), {}});
    }
    return result;
}

}  // namespace torchfits
