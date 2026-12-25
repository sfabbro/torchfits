// TableReader ASCII-table reads. Every column of an ASCII table is read here:
// the rows are read in large pieces, and each requested field is converted
// from its text. 16- and 32-bit integer fields go through CFITSIO's own ASCII
// converters. A 64-bit integer field (Iw, w >= 10) and a floating-point field
// (Fw.d, Ew.d, Dw.d) are parsed exactly: CFITSIO's converters sum the digits
// in a double, which rounds past 2**53 and wraps at the int64 maximum, and
// scale them by a power of ten, which rounds again (parse_ascii_real). This
// file also owns the rule for null fields (AsciiNull below).

#include <algorithm>
#include <cerrno>
#include <cfloat>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>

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
}

namespace torchfits {

namespace {

// Rows of one chunk: at most this many bytes of whole rows.
constexpr size_t kAsciiChunkBytes = 8 * 1024 * 1024;

// fitsio2.h's ASCII_NULL_UNDEFINED. Given as the converters' null string, it
// turns their own null test off (they match a TNULLn as a prefix of the
// field, cut to 17 characters); an empty string would match every field.
constexpr char kAsciiNullUndefined = 1;

[[noreturn]] void throw_status(const std::string& what, int status) {
    char err_msg[81];
    fits_get_errstatus(status, err_msg);
    throw std::runtime_error(what + ": " + std::string(err_msg));
}

// The integer an ASCII TNULLn spells: blanks, an optional sign and decimal
// digits ("-5", " 42 "), as fits_schema.decoded_tnull reads it. 'NULL', '*',
// '1.5' or a number past int64 spell none.
bool ascii_integer_text(const char* text, long long* out) {
    const char* p = text;
    while (*p == ' ') ++p;
    const char* start = p;
    if (*p == '+' || *p == '-') ++p;
    if (*p < '0' || *p > '9') return false;
    while (*p >= '0' && *p <= '9') ++p;
    const char* end = p;
    while (*p == ' ') ++p;
    if (*p != '\0') return false;
    errno = 0;
    char* stop = nullptr;
    const long long value = std::strtoll(start, &stop, 10);
    if (errno == ERANGE || stop != end) return false;
    *out = value;
    return true;
}

// [first, last) of *text* without its leading and trailing blanks.
void strip_blanks(const char*& first, const char*& last) {
    while (first < last && *first == ' ') ++first;
    while (last > first && last[-1] == ' ') --last;
}

// The exact value of a 64-bit integer field: what CFITSIO's converter accepts
// as an integer (blanks anywhere, one leading sign, decimal digits), without
// its double. Returns 1 with *out set; 0 for any other text (a decimal point,
// an exponent, a NUL), which CFITSIO's converter then reads or refuses; -1
// when the integer is past int64.
int parse_ascii_int64(const char* p, const char* end, long long* out) {
    while (p < end && *p == ' ') ++p;
    bool negative = false;
    if (p < end && (*p == '-' || *p == '+')) {
        negative = *p == '-';
        ++p;
        while (p < end && *p == ' ') ++p;
    }
    const unsigned long long limit =
        negative ? static_cast<unsigned long long>(LLONG_MAX) + 1ULL
                 : static_cast<unsigned long long>(LLONG_MAX);
    unsigned long long value = 0;
    bool overflow = false;
    while (p < end && *p >= '0' && *p <= '9') {
        const unsigned long long digit = static_cast<unsigned long long>(*p - '0');
        if (value > (limit - digit) / 10ULL) {
            overflow = true;
        } else {
            value = value * 10ULL + digit;
        }
        ++p;
        while (p < end && *p == ' ') ++p;
    }
    if (p != end) return 0;
    if (overflow) return -1;
    if (!negative) {
        *out = static_cast<long long>(value);
    } else if (value == limit) {
        *out = LLONG_MIN;
    } else {
        *out = -static_cast<long long>(value);
    }
    return 1;
}

// Exact powers of ten: 10**10 is the last whose 5**10 fits a float's 24 bits,
// 10**22 the last whose 5**22 fits a double's 53, and 10**27 the last whose
// 5**27 fits the 64 of an x87 long double.
constexpr float kFloatPowersOfTen[] = {
    1e0f, 1e1f, 1e2f, 1e3f, 1e4f, 1e5f, 1e6f, 1e7f, 1e8f, 1e9f, 1e10f};
constexpr double kDoublePowersOfTen[] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
#if defined(__x86_64__)
constexpr long double kExtendedPowersOfTen[] = {
    1e0L,  1e1L,  1e2L,  1e3L,  1e4L,  1e5L,  1e6L,  1e7L,  1e8L,  1e9L,
    1e10L, 1e11L, 1e12L, 1e13L, 1e14L, 1e15L, 1e16L, 1e17L, 1e18L, 1e19L,
    1e20L, 1e21L, 1e22L, 1e23L, 1e24L, 1e25L, 1e26L, 1e27L};
#endif

// Whether the low *extra* bits of *significand*, the ones a narrower type
// drops, are a 1 and then 0s: the value is a midpoint between two values of
// the narrower type, where a second rounding can go the wrong way.
inline bool on_narrower_midpoint(uint64_t significand, int extra) {
    const uint64_t half = uint64_t{1} << (extra - 1);
    return (significand & ((half << 1) - 1)) == half;
}

// mantissa * 10**power in T, rounded once (Clinger's fast path): exact when
// both factors are exact in the type the one multiply or divide is carried
// out in, so the result is the correctly rounded value strtod and strtof
// give. A result rounded first to a wider type (a double for a float, an x87
// long double for a double) rounds again to T without error unless it fell
// exactly on a midpoint between two T values, where the first rounding may
// have come from either side: every such midpoint is a value of the wider
// type, and rounding is monotonic. Returns false where none of these apply,
// and where float and double arithmetic is carried out wider than the type
// (FLT_EVAL_METHOD != 0).
template <typename T>
bool exact_scaled(uint64_t mantissa, long long power, T* out) {
#if FLT_EVAL_METHOD == 0
    if constexpr (std::is_same_v<T, float>) {
        if (mantissa <= (uint64_t{1} << 24) && power >= -10 && power <= 10) {
            const float m = static_cast<float>(mantissa);
            *out = power >= 0 ? m * kFloatPowersOfTen[power] : m / kFloatPowersOfTen[-power];
            return true;
        }
    }
    if (mantissa <= (uint64_t{1} << 53) && power >= -22 && power <= 22) {
        const double m = static_cast<double>(mantissa);
        const double value =
            power >= 0 ? m * kDoublePowersOfTen[power] : m / kDoublePowersOfTen[-power];
        if constexpr (std::is_same_v<T, float>) {
            // |value| is within 1e-22 .. 9.1e37: a normal float.
            uint64_t bits = 0;
            std::memcpy(&bits, &value, sizeof bits);
            if (on_narrower_midpoint(bits, 52 - 23)) return false;
            *out = static_cast<float>(value);
        } else {
            *out = value;
        }
        return true;
    }
#if defined(__x86_64__)
    if constexpr (std::is_same_v<T, double> &&
                  std::numeric_limits<long double>::digits == 64) {
        if (power >= -27 && power <= 27) {
            // Any uint64 converts exactly; |value| is within 1e-27 .. 1.9e46.
            const long double m = static_cast<long double>(mantissa);
            const long double value = power >= 0 ? m * kExtendedPowersOfTen[power]
                                                 : m / kExtendedPowersOfTen[-power];
            // The x87 format's first 8 bytes are its 64-bit significand.
            uint64_t significand = 0;
            std::memcpy(&significand, &value, sizeof significand);
            if (on_narrower_midpoint(significand, 64 - 53)) return false;
            *out = static_cast<double>(value);
            return true;
        }
    }
#endif
#endif
    (void)mantissa;
    (void)power;
    (void)out;
    return false;
}

// The value of a floating-point field (Fw.d, Ew.d, Dw.d): the number its
// text spells, rounded once to T. CFITSIO's converters (fffstrr4, fffstrr8)
// sum the digits in a double and multiply by pow(10, exponent), rounding up
// to three times: '-2.03D+02' read as -202.99999999999997, and the
// '1.233000000000000E+01' 1.4.0 wrote for 12.33 as 12.330000000000002.
// The text is the one they take: blanks anywhere, a sign, digits with a '.'
// or ',' decimal point (without one, the last *decimals* digits, the TFORM's
// d, are the decimals), and an exponent after 'E' or 'D'. Returns false for
// any other text, which they refuse as well (BAD_C2D).
// Most fields (up to 19 digits and a power of ten up to 27 for a double on
// x86-64, else 15 and 22; up to 15 and 22 for a float) are scaled exactly
// (exact_scaled). The others go
// to *scratch* as [-]digits'e'power, which from_chars, strtod and strtof read
// the same way in every locale; strtod and strtof, much slower, only where
// the C++ library has no from_chars for T, and for a value past T's range,
// which they read as infinity (from_chars refuses it).
template <typename T>
bool parse_ascii_real(const char* p, const char* end, int decimals,
                      std::string& scratch, T* out) {
    auto skip_blanks = [&] {
        while (p < end && *p == ' ') ++p;
    };
    scratch.clear();
    skip_blanks();
    bool negative = false;
    if (p < end && (*p == '-' || *p == '+')) {
        negative = *p == '-';
        if (negative) scratch.push_back('-');
        ++p;
        skip_blanks();
    }
    const size_t first_digit = scratch.size();
    // The digits as an integer, while it is exact.
    uint64_t mantissa = 0;
    bool exact = true;
    auto take_digit = [&] {
        const uint64_t digit = static_cast<uint64_t>(*p - '0');
        scratch.push_back(*p++);
        if (mantissa <= (std::numeric_limits<uint64_t>::max() - digit) / 10) {
            mantissa = mantissa * 10 + digit;
        } else {
            exact = false;
        }
        skip_blanks();
    };
    long long power = 0;
    while (p < end && *p >= '0' && *p <= '9') take_digit();
    if (p < end && (*p == '.' || *p == ',')) {
        ++p;
        skip_blanks();
        while (p < end && *p >= '0' && *p <= '9') {
            take_digit();
            --power;
        }
    } else {
        power = -decimals;
    }
    if (p < end && (*p == 'E' || *p == 'D')) {
        ++p;
        skip_blanks();
        bool negative_exponent = false;
        if (p < end && (*p == '-' || *p == '+')) {
            negative_exponent = *p == '-';
            ++p;
            skip_blanks();
        }
        long long exponent = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            // Past every double's range already: more digits change nothing.
            if (exponent < 1000000) exponent = exponent * 10 + (*p - '0');
            ++p;
            skip_blanks();
        }
        power += negative_exponent ? -exponent : exponent;
    }
    if (p != end) return false;
    if (exact && mantissa == 0) {
        *out = negative ? -T(0) : T(0);
        return true;
    }
    if (exact && exact_scaled(mantissa, power, out)) {
        if (negative) *out = -*out;
        return true;
    }
    if (scratch.size() == first_digit) scratch.push_back('0');
    scratch.push_back('e');
    char exponent_text[24];
    const auto written = std::to_chars(exponent_text, exponent_text + sizeof exponent_text, power);
    scratch.append(exponent_text, written.ptr);
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    T value{};
    const char* last = scratch.data() + scratch.size();
    const auto parsed = std::from_chars(scratch.data(), last, value);
    if (parsed.ec == std::errc() && parsed.ptr == last) {
        *out = value;
        return true;
    }
#endif
    if constexpr (std::is_same_v<T, float>) {
        *out = std::strtof(scratch.c_str(), nullptr);
    } else {
        *out = std::strtod(scratch.c_str(), nullptr);
    }
    return true;
}

template <typename T>
void fill_flagged(native::Tensor& tensor, const std::vector<char>& nulls, T value) {
    T* data = tensor.data_ptr<T>();
    const size_t n = std::min(nulls.size(), static_cast<size_t>(tensor.numel()));
    for (size_t i = 0; i < n; ++i) {
        if (nulls[i]) data[i] = value;
    }
}

template <typename T>
bool fits_in(long long value) {
    return value >= static_cast<long long>(std::numeric_limits<T>::min()) &&
           value <= static_cast<long long>(std::numeric_limits<T>::max());
}

// The null fields of an ASCII column (FITS 4.0 sec. 7.2.2: TNULLn is the
// string that stands for an undefined field):
//
//  - In an integer field (Iw) whose TNULLn is an integer of the column's
//    dtype (int16 up to I4, int32 up to I9, int64 from I10), a field is null
//    when it holds that integer, as a binary table's TNULLn works; it keeps
//    that value.
//  - Under any other TNULLn ('NULL', '*', '' for a blank field, a number in
//    an F, E or D field, an integer past the dtype), a field is null when its
//    text without leading and trailing blanks is the TNULLn's, blanks
//    removed. It reads as NaN in a floating-point column and as the dtype's
//    minimum in an integer one.
//  - A null field of a scaled column (TSCALn / TZEROn) reads as NaN, which
//    read_columns writes once the column is scaled.
//
// CFITSIO instead takes a field for null when it starts with the TNULLn cut
// to 17 characters: TNULLn = '-9' made '-99' a null, and a 20-digit TNULLn
// nulled every value sharing its first 17 characters.
// fits_schema.decoded_tnull gives the Python readers the same values.
struct AsciiNull {
    enum class Kind { None, Value, Text } kind = Kind::None;
    long long value = 0;   // Kind::Value
    std::string text;      // Kind::Text, blanks stripped
};

AsciiNull ascii_null_of(fitsfile* fptr, int col_idx, const ColumnInfo& col) {
    AsciiNull rule;
    char key[FLEN_KEYWORD];
    std::snprintf(key, sizeof(key), "TNULL%d", col_idx + 1);
    char text[FLEN_VALUE] = {0};
    int status = 0;
    fits_read_key(fptr, TSTRING, key, text, nullptr, &status);
    if (status != 0) {
        return rule;  // no TNULLn, or one without a value: no null fields
    }
    long long value = 0;
    if (ascii_integer_text(text, &value)) {
        bool in_dtype = false;
        switch (col.type) {
            case FITSColumnType::SHORT: in_dtype = fits_in<int16_t>(value); break;
            case FITSColumnType::INT: in_dtype = fits_in<int32_t>(value); break;
            case FITSColumnType::LONG: in_dtype = true; break;
            default: break;
        }
        if (in_dtype) {
            rule.kind = AsciiNull::Kind::Value;
            rule.value = value;
            return rule;
        }
    }
    const char* first = text;
    const char* last = text + std::strlen(text);
    strip_blanks(first, last);
    rule.kind = AsciiNull::Kind::Text;
    rule.text.assign(first, last);
    return rule;
}

// The value a Kind::Text null field reads as before scaling.
template <typename T>
T text_null_value() {
    if constexpr (std::is_floating_point_v<T>) {
        return std::numeric_limits<T>::quiet_NaN();
    } else {
        return std::numeric_limits<T>::min();
    }
}

// Converts *rows* packed fields of *width* chars (the buffer holds one byte
// past the last field, which the converters overwrite with a NUL and restore)
// into *out*. *flags* (rows entries) marks the Kind::Text null fields, whose
// text has been blanked; they get text_null_value afterwards.
template <typename T>
void convert_fields(char* packed, long rows, long width, double power, int decimals,
                    const std::vector<char>* flags, T* out, const std::string& name) {
    char no_null[2] = {kAsciiNullUndefined, 0};
    int status = 0, anynull = 0;
    char nullflag = 0;
    if constexpr (std::is_same_v<T, int16_t>) {
        fffstri2(packed, rows, 1.0, 0.0, width, power, 0, no_null, 0,
                 &nullflag, &anynull, out, &status);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        fffstrint(packed, rows, 1.0, 0.0, width, power, 0, no_null, 0,
                  &nullflag, &anynull, out, &status);
    } else if constexpr (std::is_floating_point_v<T>) {
        std::string scratch;
        for (long r = 0; r < rows; ++r) {
            const char* field = packed + static_cast<size_t>(r) * static_cast<size_t>(width);
            // A NUL ends the field, as it ends CFITSIO's.
            const void* nul = std::memchr(field, 0, static_cast<size_t>(width));
            const char* end = nul != nullptr ? static_cast<const char*>(nul) : field + width;
            if (!parse_ascii_real(field, end, decimals, scratch, out + r)) {
                status = BAD_C2D;
                break;
            }
        }
    } else {
        static_assert(std::is_same_v<T, int64_t>, "unsupported ASCII field dtype");
        for (long r = 0; r < rows && status == 0; ++r) {
            char* field = packed + static_cast<size_t>(r) * static_cast<size_t>(width);
            long long value = 0;
            const int parsed = parse_ascii_int64(field, field + width, &value);
            if (parsed > 0) {
                out[r] = static_cast<int64_t>(value);
            } else if (parsed < 0) {
                status = NUM_OVERFLOW;
            } else {
                LONGLONG one = 0;
                fffstri8(field, 1, 1.0, 0.0, width, power, 0, no_null, 0,
                         &nullflag, &anynull, &one, &status);
                out[r] = static_cast<int64_t>(one);
            }
        }
    }
    if (status == OVERFLOW_ERR) {
        // The converters' internal overflow code (-11), which
        // fits_get_errstatus does not know.
        status = NUM_OVERFLOW;
    }
    if (status != 0) {
        throw_status("Failed to read column " + name, status);
    }
    if (flags != nullptr) {
        const T null_value = text_null_value<T>();
        for (long r = 0; r < rows; ++r) {
            if ((*flags)[static_cast<size_t>(r)]) out[r] = null_value;
        }
    }
}

// Flags the *rows* values equal to *value* (an integer of T's range, so the
// compare is exact); returns whether any is.
template <typename T>
bool flag_value(const T* values, long rows, long long value, std::vector<char>& flags) {
    const T want = static_cast<T>(value);
    bool any = false;
    for (long r = 0; r < rows; ++r) {
        const bool hit = values[r] == want;
        flags[static_cast<size_t>(r)] = hit ? 1 : 0;
        any = any || hit;
    }
    return any;
}

}  // namespace

void TableReader::read_ascii_columns(
    const std::vector<int>& col_indices,
    long start_row, long num_rows,
    std::unordered_map<int, ColumnData>& result,
    std::unordered_map<int, std::vector<char>>& nulls) {

    struct Field {
        int col_idx;
        long offset;       // byte offset of the field in a row
        long width;        // field width in chars
        double power;      // 10**implied decimals (TFORM Fw.d / Ew.d / Dw.d)
        int decimals;      // the TFORM's d
        bool raw_string;   // an 'A' field copied as bytes
        AsciiNull null;
    };
    std::vector<Field> fields;
    fields.reserve(col_indices.size());
    for (int col_idx : col_indices) {
        const auto& col = columns_[col_idx];
        const bool numeric =
            col.type == FITSColumnType::SHORT || col.type == FITSColumnType::INT ||
            col.type == FITSColumnType::LONG || col.type == FITSColumnType::FLOAT ||
            col.type == FITSColumnType::DOUBLE;
        if (!numeric && col.type != FITSColumnType::STRING) {
            // analyze_table types an ASCII field as one of the above.
            throw std::runtime_error(
                "Invalid ASCII table column " + col.name + ": no ASCII field type");
        }
        char ttype[FLEN_VALUE] = {0}, tunit[FLEN_VALUE] = {0}, tform[FLEN_VALUE] = {0};
        char tnull[FLEN_VALUE] = {0}, tdisp[FLEN_VALUE] = {0};
        long tbcol = 0;
        double tscal = 1.0, tzero = 0.0;
        int status = 0;
        fits_get_acolparms(handle_.get(), col_idx + 1, ttype, &tbcol, tunit, tform,
                           &tscal, &tzero, tnull, tdisp, &status);
        int code = 0, decimals = 0;
        long width = 0;
        if (status == 0) {
            fits_ascii_tform(tform, &code, &width, &decimals, &status);
        }
        if (status != 0) {
            throw_status("Failed to read the layout of column " + col.name, status);
        }
        // analyze_table checked the same TBCOLn and width against NAXIS1.
        if (width <= 0 || tbcol <= 0 || tbcol - 1 + width > row_width_bytes_ ||
            (!numeric && width != col.width)) {
            throw std::runtime_error(
                "Invalid table geometry for column " + col.name + ": TBCOL/TFORM");
        }
        double power = 1.0;
        for (int i = 0; i < decimals; ++i) {
            power *= 10.0;
        }
        Field field{col_idx, tbcol - 1, width, power, decimals, !numeric, AsciiNull{}};
        if (numeric) {
            field.null = ascii_null_of(handle_.get(), col_idx, col);
        }
        fields.push_back(std::move(field));
    }
    if (fields.empty() || num_rows <= 0) {
        return;
    }

    const size_t row_bytes = internal::checked_nonnegative_cast<size_t>(
        row_width_bytes_, "Invalid table geometry for ASCII row width");
    const long rows_per_chunk = std::max(
        1L, std::min(num_rows, static_cast<long>(kAsciiChunkBytes / std::max<size_t>(row_bytes, 1))));
    const size_t chunk_bytes = internal::checked_nonnegative_multiply<size_t>(
        static_cast<size_t>(rows_per_chunk), row_bytes,
        "Invalid table geometry for ASCII chunk");
    std::vector<uint8_t> chunk(chunk_bytes);
    long max_width = 0;
    for (const auto& f : fields) {
        max_width = std::max(max_width, f.width);
    }
    // Packed fields of one column for one chunk, plus a byte for the
    // converters' NUL after the last field.
    std::vector<char> packed(static_cast<size_t>(rows_per_chunk) *
                             static_cast<size_t>(max_width) + 1);
    // Kind::Text null flags of one column for one chunk.
    std::vector<char> chunk_flags(static_cast<size_t>(rows_per_chunk));

    for (long done = 0; done < num_rows;) {
        const long rows = std::min(rows_per_chunk, num_rows - done);
        read_rows(start_row + done, rows, chunk.data());

        for (const auto& f : fields) {
            const auto& col = columns_[f.col_idx];
            native::Tensor tensor = result[f.col_idx].values;
            const uint8_t* src = chunk.data() + f.offset;
            if (f.raw_string) {
                // A field ends at its first NUL. torchfits pads it back
                // to the width with blanks.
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
            const size_t width = static_cast<size_t>(f.width);
            for (long r = 0; r < rows; ++r, src += row_bytes) {
                std::memcpy(out + static_cast<size_t>(r) * width, src, width);
            }
            out[static_cast<size_t>(rows) * width] = '\0';

            // Kind::Text: flag the fields whose text, blanks aside, is the
            // TNULLn's and blank them, so the converters read them as 0
            // instead of refusing a word.
            bool any_null = false;
            if (f.null.kind == AsciiNull::Kind::Text) {
                const char* want = f.null.text.data();
                const size_t n = f.null.text.size();
                for (long r = 0; r < rows; ++r) {
                    char* field = out + static_cast<size_t>(r) * width;
                    const char* p = field;
                    const char* end = field + width;
                    while (p < end && *p == ' ') ++p;
                    // A number's first character already differs from a
                    // word's: the common case ends at this compare.
                    bool is_null = static_cast<size_t>(end - p) >= n &&
                                   std::memcmp(p, want, n) == 0;
                    if (is_null) {
                        p += n;
                        while (p < end && *p == ' ') ++p;
                        is_null = p == end;
                    }
                    chunk_flags[static_cast<size_t>(r)] = is_null ? 1 : 0;
                    if (is_null) {
                        std::memset(field, ' ', width);
                        any_null = true;
                    }
                }
            }
            const std::vector<char>* flags = any_null ? &chunk_flags : nullptr;

            // Raw storage values; read_columns applies TSCAL/TZERO.
            switch (col.type) {
                case FITSColumnType::SHORT:
                    convert_fields<int16_t>(out, rows, f.width, f.power, f.decimals, flags,
                                            tensor.data_ptr<int16_t>() + done, col.name);
                    break;
                case FITSColumnType::INT:
                    convert_fields<int32_t>(out, rows, f.width, f.power, f.decimals, flags,
                                            tensor.data_ptr<int32_t>() + done, col.name);
                    break;
                case FITSColumnType::LONG:
                    convert_fields<int64_t>(out, rows, f.width, f.power, f.decimals, flags,
                                            tensor.data_ptr<int64_t>() + done, col.name);
                    break;
                case FITSColumnType::FLOAT:
                    convert_fields<float>(out, rows, f.width, f.power, f.decimals, flags,
                                          tensor.data_ptr<float>() + done, col.name);
                    break;
                case FITSColumnType::DOUBLE:
                    convert_fields<double>(out, rows, f.width, f.power, f.decimals, flags,
                                           tensor.data_ptr<double>() + done, col.name);
                    break;
                default:
                    break;
            }

            // Kind::Value: the fields holding the TNULLn integer.
            if (f.null.kind == AsciiNull::Kind::Value) {
                switch (col.type) {
                    case FITSColumnType::SHORT:
                        any_null = flag_value(tensor.data_ptr<int16_t>() + done, rows,
                                              f.null.value, chunk_flags);
                        break;
                    case FITSColumnType::INT:
                        any_null = flag_value(tensor.data_ptr<int32_t>() + done, rows,
                                              f.null.value, chunk_flags);
                        break;
                    default:
                        any_null = flag_value(tensor.data_ptr<int64_t>() + done, rows,
                                              f.null.value, chunk_flags);
                        break;
                }
            }
            if (any_null) {
                auto& column_flags = nulls[f.col_idx];
                if (column_flags.empty()) {
                    column_flags.assign(static_cast<size_t>(num_rows), 0);
                }
                std::copy(chunk_flags.begin(), chunk_flags.begin() + rows,
                          column_flags.begin() + done);
            }
        }
        done += rows;
    }
}

void TableReader::nan_ascii_null_fields(native::Tensor& values,
                                        const std::vector<char>& nulls) {
    switch (values.scalar_type()) {
        case native::kFloat32:
            fill_flagged<float>(values, nulls, std::numeric_limits<float>::quiet_NaN());
            break;
        case native::kFloat64:
            fill_flagged<double>(values, nulls, std::numeric_limits<double>::quiet_NaN());
            break;
        default:
            break;
    }
}

}  // namespace torchfits
