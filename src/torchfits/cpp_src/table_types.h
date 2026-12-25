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

// Holds every integer of a column with or without a sign.
__extension__ typedef __int128 Integer;

// "column op literal". The literal is a finite number.
struct TableFilter {
    std::string col_name;
    FilterOp op = FilterOp::EQ;
    double number = 0.0;
    // The next integers, for columns of integers. Both are the literal if it is
    // one itself.
    Integer floor = 0;
    Integer ceil = 0;
};

// Whether rows are read from the file itself. If not, they come through
// rawlight, like those of a compressed file.
inline bool table_buffered_read_enabled() {
    static const bool enabled =
        internal::env_flag_default_true("TORCHFITS_TABLE_BUFFERED");
    return enabled;
}

} // namespace torchfits
