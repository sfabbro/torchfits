// TableReader::read_columns: which columns, their outputs, and the scaling, null
// and unsigned conventions that are applied to them.

#include <algorithm>
#include <complex>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "table_reader.h"
#include "checked_arithmetic.h"
#include "table_gather.h"

namespace torchfits {

// A real scalar added to a complex tensor touches only the real part.
// TZERO has to move both components.
void TableReader::scale_complex_inplace(native::Tensor& tensor, double tscale, double tzero) {
    if (tscale != 1.0) tensor.mul_(tscale);
    if (tzero == 0.0) return;
    if (tensor.scalar_type() == native::kComplexFloat) {
        tensor.add_(std::complex<float>(
            static_cast<float>(tzero), static_cast<float>(tzero)));
    } else {
        tensor.add_(std::complex<double>(tzero, tzero));
    }
}

// FITS TSCAL/TZERO applied in-memory (float64) with TNULL mapped to NaN
// after the linear map. Shared by the fixed-width post-process and the VLA
// decode so both obey one convention: raw integer TNULL without
// TSCAL/TZERO stays a sentinel (tnull-read-torch).
native::Tensor TableReader::apply_scale_and_nulls(const ColumnInfo& col, native::Tensor raw) {
    native::Tensor null_mask;
    if (col.has_tnull && native::is_integral(raw.scalar_type(), /*includeBool=*/false)) {
        const long long null_ll = col.tnull;
        bool compared = false;
        switch (raw.scalar_type()) {
            case native::kInt8:
                if (null_ll >= std::numeric_limits<int8_t>::min() &&
                    null_ll <= std::numeric_limits<int8_t>::max()) {
                    null_mask = raw.eq(static_cast<int8_t>(null_ll));
                    compared = true;
                }
                break;
            case native::kUInt8:
                if (null_ll >= 0 &&
                    null_ll <= static_cast<long long>(std::numeric_limits<uint8_t>::max())) {
                    null_mask = raw.eq(static_cast<uint8_t>(null_ll));
                    compared = true;
                }
                break;
            case native::kInt16:
                if (null_ll >= std::numeric_limits<int16_t>::min() &&
                    null_ll <= std::numeric_limits<int16_t>::max()) {
                    null_mask = raw.eq(static_cast<int16_t>(null_ll));
                    compared = true;
                }
                break;
            case native::kInt32:
                if (null_ll >= std::numeric_limits<int32_t>::min() &&
                    null_ll <= std::numeric_limits<int32_t>::max()) {
                    null_mask = raw.eq(static_cast<int32_t>(null_ll));
                    compared = true;
                }
                break;
            default:
                break;
        }
        if (!compared) {
            null_mask = raw.to(native::kInt64).eq(static_cast<int64_t>(null_ll));
        }
    }
    native::Tensor scaled = raw.to(native::kFloat64);
    if (col.tscale != 1.0) {
        scaled.mul_(col.tscale);
    }
    if (col.tzero != 0.0) {
        scaled.add_(col.tzero);
    }
    if (null_mask.defined()) {
        scaled.masked_fill_(null_mask, std::numeric_limits<double>::quiet_NaN());
    }
    return scaled;
}

// FITS stores uint16/uint32 columns as the signed value plus a 2**(b-1)
// offset (TZERO). Adding the offset modulo 2**b is exactly flipping the
// sign bit, so reinterpret the signed buffer as unsigned and XOR in place:
// no int64 upcast and no second allocation. The input is a freshly decoded
// column owned by the caller, so mutating it is safe.
native::Tensor TableReader::apply_unsigned_offset(native::Tensor raw, native::ScalarType target) {
    if (!raw.is_contiguous()) {
        raw = raw.contiguous();
    }
    if (target == native::kInt8) {
        raw.bitwise_xor_(0x80);
        return raw.view(native::kInt8);
    }
    if (target == native::kUInt16) {
        raw.bitwise_xor_(std::numeric_limits<int16_t>::min());
        return raw.view(native::kUInt16);
    }
    if (target == native::kUInt32) {
        raw.bitwise_xor_(std::numeric_limits<int32_t>::min());
        return raw.view(native::kUInt32);
    }
    if (target == native::kUInt64) {
        raw.bitwise_xor_(std::numeric_limits<int64_t>::min());
        return raw.view(native::kUInt64);
    }
    // ensure_column_scale and vla_convention_dtype only select the four
    // targets above.
    throw std::logic_error(
        std::string("unsigned-offset convention has no target ") +
        native::dtype_name(target));
}

// The columns with these names, or all of them. A repeated name counts once, and
// of several columns with one name the first is meant.
std::vector<int> TableReader::resolve_columns(const std::vector<std::string>& names) const {
    std::vector<int> found;
    if (names.empty()) {
        found.resize(columns_.size());
        std::iota(found.begin(), found.end(), 0);
        return found;
    }
    for (const std::string& name : names) {
        const auto column = std::find_if(columns_.begin(), columns_.end(),
                                         [&](const ColumnInfo& col) { return col.name == name; });
        if (column == columns_.end()) {
            std::string available;
            for (const ColumnInfo& col : columns_) {
                available += (available.empty() ? "" : ", ") + col.name;
            }
            throw std::runtime_error(
                "Column not found: " + name + ". Available columns: " + available);
        }
        const int index = static_cast<int>(column - columns_.begin());
        if (std::find(found.begin(), found.end(), index) == found.end()) {
            found.push_back(index);
        }
    }
    return found;
}

std::vector<std::pair<std::string, TableReader::ColumnData>> TableReader::read_columns(
    const std::vector<std::string>& column_names,
    long start_row, long num_rows, bool may_map) {

    ensure_table_hdu();
    if (num_rows == -1) {
        num_rows = nrows_;
    }

    // First, so that unknown names fail for empty tables too.
    const std::vector<int> col_indices = resolve_columns(column_names);

    // An empty window (0-row table, or num_rows == 0) still returns every
    // requested column, as an empty tensor of the dtype a non-empty read
    // gives, so the result's keys and dtypes do not depend on row count.
    if (num_rows < 0) {
        throw std::runtime_error("Invalid table row count: " + std::to_string(num_rows));
    }
    if (nrows_ == 0) {
        num_rows = 0;
    }
    if (num_rows > 0) {
        // Validate rows
        if (start_row < 1 || start_row > nrows_) {
            throw std::runtime_error(
                "Invalid start row: " + std::to_string(start_row) +
                ", nrows: " + std::to_string(nrows_));
        }
        // Reordered comparison: start_row + num_rows - 1 can overflow long for
        // adversarial inputs; nrows_ - start_row + 1 cannot (start_row in range).
        if (num_rows > nrows_ - start_row + 1) {
            num_rows = nrows_ - start_row + 1;
        }
    } else if (start_row < 1 || start_row > nrows_ + 1) {
        throw std::runtime_error(
            "Invalid start row: " + std::to_string(start_row) +
            ", nrows: " + std::to_string(nrows_));
    }
    for (int col_idx : col_indices) {
        ensure_column_scale(col_idx);
    }

    // By column index, because several columns can have one name.
    std::unordered_map<int, ColumnData> result;

    // The columns of fixed width, and the shapes and types of their outputs.
    std::vector<int> fixed_columns;
    std::vector<std::pair<std::vector<int64_t>, native::ScalarType>> outputs;
    for (int col_idx : col_indices) {
        const auto& col = columns_[col_idx];

        if (col.type == FITSColumnType::VARIABLE) {
            continue;
        }

        std::vector<int64_t> shape;
        shape.push_back(num_rows);
        // Handle multi-dimensional columns AND strings
        if (col.type == FITSColumnType::STRING) {
            if (is_ascii_) {
                shape.push_back(col.width);
            } else {
                shape.push_back(col.repeat);
            }
        } else if (col.repeat > 1) {
             shape.push_back(col.repeat);
        }

        const int64_t row_elements =
            col.type == FITSColumnType::STRING && is_ascii_
            ? static_cast<int64_t>(col.width)
            : static_cast<int64_t>(col.repeat);
        const int64_t allocation_elements =
            internal::checked_nonnegative_multiply<int64_t>(
            static_cast<int64_t>(num_rows), row_elements,
            "Invalid table geometry for column " + col.name + " allocation");
        const size_t allocation_element_bytes =
            col.type == FITSColumnType::BIT || col.type == FITSColumnType::LOGICAL ||
                col.type == FITSColumnType::BYTE || col.type == FITSColumnType::STRING
            ? 1
            : internal::checked_nonnegative_cast<size_t>(
                  col.width,
                  "Invalid table geometry for column " + col.name + " element width");
        internal::checked_nonnegative_multiply<size_t>(
            internal::checked_nonnegative_cast<size_t>(
                allocation_elements,
                "Invalid table geometry for column " + col.name + " allocation"),
            allocation_element_bytes,
            "Invalid table geometry for column " + col.name + " allocation");

        fixed_columns.push_back(col_idx);
        outputs.emplace_back(std::move(shape), col.torch_type);
    }
    std::vector<native::Tensor> tensors = table_gather::allocate_outputs(outputs);
    for (size_t k = 0; k < fixed_columns.size(); ++k) {
        result[fixed_columns[k]].values = std::move(tensors[k]);
    }

    // ASCII-table null fields, by column (read_ascii_columns).
    std::unordered_map<int, std::vector<char>> ascii_nulls;

    if (num_rows == 0) {
        // Nothing to read: the fixed-width tensors above are already
        // (0, ...) and go through the same dtype post-processing below.
        for (int col_idx : col_indices) {
            const auto& col = columns_[col_idx];
            if (col.type != FITSColumnType::VARIABLE) continue;
            // The dtype a non-empty read of the column has.
            const auto convention = vla_convention_dtype(col);
            native::ScalarType dtype = col.torch_type;
            if (convention) {
                dtype = *convention;
            } else if (col.scaled && !col.is_unsigned_int && col.torch_type != native::kBool) {
                dtype = native::kFloat64;
            }
            result[col_idx] = ColumnData{
                native::empty({0}, native::TensorOptions().dtype(dtype)),
                native::zeros({1}, native::TensorOptions().dtype(native::kInt64))};
        }
    } else if (is_ascii_) {
        // Every field converted from its text, with the TNULLn rule for
        // null fields (table_reader_ascii.cpp).
        read_ascii_columns(col_indices, start_row, num_rows, result, ascii_nulls);
    } else {
        read_fixed_columns(fixed_columns, start_row, num_rows, may_map, result);
        for (int col_idx : col_indices) {
            const auto& col = columns_[col_idx];
            if (col.type != FITSColumnType::VARIABLE) continue;
            result[col_idx] = read_vla_column(col_idx, start_row, num_rows, col);
        }
    }

    // Post-process with one map lookup per column. The per-column order
    // is scale -> BIT-coerce -> unsigned-offset, exactly matching the
    // three legacy passes (columns are independent, so fusing the outer
    // loop changes nothing observable). In particular a TSCAL/TZERO BIT
    // column scales first and coerces second, as before.
    // Null masks compare in the raw dtype when TNULL fits, avoiding a
    // full int64 upcast copy of the column just for the comparison.
    for (int col_idx : col_indices) {
        const auto& col = columns_[col_idx];
        auto it = result.find(col_idx);
        if (it == result.end()) {
            continue;
        }
        // (1) FITS TSCAL/TZERO in-memory (float64). FLOAT/DOUBLE columns
        // are scaled too — only complex/string/logical/VLA are exempt
        // (BIT is NOT exempt: it scales here, coerces below).
        if (col.scaled &&
            (col.type == FITSColumnType::COMPLEX_FLOAT ||
             col.type == FITSColumnType::COMPLEX_DOUBLE)) {
            // apply_scale_and_nulls casts to float64 and would drop the
            // imaginary part. Scale both components in the complex dtype.
            scale_complex_inplace(it->second.values, col.tscale, col.tzero);
        } else if (col.scaled &&
            col.type != FITSColumnType::STRING &&
            col.type != FITSColumnType::LOGICAL &&
            col.type != FITSColumnType::VARIABLE) {
            it->second.values = apply_scale_and_nulls(col, it->second.values);
        }
        // (2) BIT->bool coercion.
        if (col.type == FITSColumnType::BIT) {
            // Unscaled ones are bytes that are 0 or 1 already.
            it->second.values = col.scaled ? it->second.values.to(native::kBool)
                                               : it->second.values.view(native::kBool);
        }
        // (3) Unsigned integer offset for the uint16/uint32 convention.
        // Unsigned columns never enter block (1) (scaled == false), so
        // this only runs on unscaled integer storage, as before.
        if (col.is_unsigned_int) {
            it->second.values = apply_unsigned_offset(
                std::move(it->second.values), col.unsigned_target_type);
        }
        // (4) ASCII null fields of a column TSCAL/TZERO made float64:
        // NaN, whatever their stored value scaled to.
        if (!ascii_nulls.empty()) {
            auto nulls = ascii_nulls.find(col_idx);
            if (nulls != ascii_nulls.end()) {
                nan_ascii_null_fields(it->second.values, nulls->second);
            }
        }
    }

    std::vector<std::pair<std::string, ColumnData>> ordered;
    ordered.reserve(col_indices.size());
    for (int col_idx : col_indices) {
        ordered.emplace_back(columns_[col_idx].name, std::move(result.at(col_idx)));
    }
    return ordered;
}

}  // namespace torchfits
