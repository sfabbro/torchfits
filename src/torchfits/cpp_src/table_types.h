#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <cstdlib>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <fitsio.h>

#include "native_tensor.h"
#include "internal_utils.h"
#include "security.h"
#include "fits_handle.h"

namespace torchfits {

enum class FITSColumnType {
    LOGICAL,    // L
    BIT,        // X (bit array)
    BYTE,       // B
    SHORT,      // I
    INT,        // J
    LONG,       // K
    FLOAT,      // E
    DOUBLE,     // D
    COMPLEX_FLOAT,   // C
    COMPLEX_DOUBLE,  // M
    STRING,     // A
    VARIABLE    // P/Q - variable length arrays
};

struct ColumnInfo {
    std::string name;
    FITSColumnType type;
    int repeat;
    int width;
    native::ScalarType torch_type;
    long byte_offset; // Offset in bytes from start of row
    double tscale = 1.0;
    double tzero = 0.0;
    bool scaled = false;
    bool scale_resolved = false;  // lazy TSCAL/TZERO load
    bool has_tnull = false;
    long long tnull = 0;
    bool is_unsigned_int = false;  // uint16/uint32 FITS convention (TZERO offset)
    int64_t unsigned_offset = 0;   // 32768 or 2147483648
    native::ScalarType unsigned_target_type = native::kInt64;  // kUInt16 or kUInt32
    long storage_bytes = 0;        // Physical bytes occupied by one table row
    int fits_typecode = 0;         // CFITSIO typecode from analyze_table
};

// Filter operations
enum class FilterOp {
    EQ, NE, GT, LT, GE, LE
};

struct TableFilter {
    std::string col_name;
    FilterOp op;
    double val_d = 0.0;
    int64_t val_i = 0;
    std::string val_s;
    // 0=double, 1=int, 2=string
    int type_idx = 0;
    // A numeric literal outside int64: +1 above INT64_MAX, -1 below
    // INT64_MIN (val_i is then only a clamped proxy). When it lies in
    // [2^63, 2^64), val_u holds it exactly for uint64 columns.
    int out_of_int64 = 0;
    bool has_u64 = false;
    uint64_t val_u = 0;
};

// Whether rows are read from the file itself. If not, they come through
// rawlight, like those of a compressed file.
inline bool table_buffered_read_enabled() {
    static const bool enabled =
        internal::env_flag_default_true("TORCHFITS_TABLE_BUFFERED");
    return enabled;
}

} // namespace torchfits
