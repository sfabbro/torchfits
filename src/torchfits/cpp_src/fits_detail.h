#pragma once

// What the writers of images and tables share: keywords, their values, and sizes.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <fitsio.h>

#include "core/fits_core.h"

namespace torchfits {
namespace detail {

inline bool is_indexed_header_key(const std::string& key, const char* prefix) {
    const auto length = std::strlen(prefix);
    return key.size() > length && key.compare(0, length, prefix) == 0 &&
           std::all_of(key.begin() + length, key.end(),
                       [](char c) { return c >= '0' && c <= '9'; });
}

// FITS 4.0 (§5.3) unsigned 64-bit convention: 64-bit integer storage with
// BZERO/TZERO = 2^63 and scale 1. 2^63 is exact in a double, so compare
// exactly; the next representable doubles are 1024/2048 away.
inline bool is_unsigned_longlong_offset(double offset) {
    return offset == 9223372036854775808.0;
}

// fits_update_key(TDOUBLE) prints 15 significant digits, which does not
// round-trip every double: BZERO = 2^63 became 9.22337203685478E+18, so the
// uint64 convention was lost on disk. Keep the familiar 15-digit spelling
// when it reads back exactly, otherwise write 17 digits (always exact).
inline void update_key_double(fitsfile* fptr, const char* key, double value,
                              const char* comment, int* status, bool append = false) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.15G", value);
    const int decimals = (std::strtod(buf, nullptr) == value) ? -15 : -17;
    if (append) {
        fits_write_key_dbl(fptr, key, value, decimals, comment, status);
    } else {
        fits_update_key_dbl(fptr, key, value, decimals, comment, status);
    }
}

// BZERO/TZERO for the uint64 convention: the exact integer 2^63 (FITS 4.0
// §5.3), which does not fit a long long card and would otherwise be spelled
// as a float (9.2233720368547758E+18).
inline void update_key_uint64_offset(fitsfile* fptr, const char* key,
                                     const char* comment, int* status) {
    char literal[] = "9223372036854775808";
    char card[FLEN_CARD];
    fits_make_key(key, literal, comment, card, status);
    fits_update_card(fptr, key, card, status);
}

// Checked NAXISn product — unsigned multiply with overflow detection so a
// pathological shape cannot wrap LONGLONG.
inline LONGLONG checked_nelements_product(const LONGLONG* naxes, int naxis) {
    if (naxis <= 0) {
        return 0;
    }
    unsigned long long product = 1ULL;
    for (int i = 0; i < naxis; ++i) {
        const LONGLONG dim = naxes[i];
        if (dim < 0) {
            throw std::runtime_error("NAXIS product overflow: negative axis length");
        }
        if (dim == 0) {
            return 0;
        }
        const unsigned long long udim = static_cast<unsigned long long>(dim);
        if (product > std::numeric_limits<unsigned long long>::max() / udim) {
            throw std::runtime_error("NAXIS product overflow");
        }
        product *= udim;
        // Leave headroom for element size up to 16 bytes (complex128).
        if (product > static_cast<unsigned long long>(std::numeric_limits<LONGLONG>::max() / 16)) {
            throw std::runtime_error("NAXIS product overflow");
        }
    }
    return static_cast<LONGLONG>(product);
}

template <typename DimT>
inline LONGLONG checked_nelements_product(const std::vector<DimT>& naxes) {
    if (naxes.empty()) {
        return 0;
    }
    std::array<LONGLONG, 9> buf{};
    if (naxes.size() > 9) {
        throw std::runtime_error("NAXIS product overflow: too many axes");
    }
    for (size_t i = 0; i < naxes.size(); ++i) {
        buf[i] = static_cast<LONGLONG>(naxes[i]);
    }
    return checked_nelements_product(buf.data(), static_cast<int>(naxes.size()));
}

// FITS text is restricted to printable ASCII (codes 32..126). The lenient
// sanitizer in fits_core.h is for *reading* raw CFITSIO output, where dropping stray
// bytes keeps sloppy files readable. For text the caller supplies we must not
// silently rewrite it: writing the value "l-cold" with a leading Greek lambda
// used to store "-cold", a different string with no error. Reject it loudly
// instead, the way astropy does.
inline std::string require_fits_ascii(const std::string& input, const char* what) {
    for (size_t i = 0; i < input.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(input[i]);
        if (c < 32 || c > 126) {
            throw std::invalid_argument(
                std::string(what) +
                " must contain only printable ASCII characters (32..126); "
                "unexpected byte " + std::to_string(static_cast<unsigned>(c)) +
                " at index " + std::to_string(i));
        }
    }
    return input;
}

inline std::string sanitize_fits_key(const std::string& input) {
    // The normalization loop below drops every character it does not
    // recognize, so a keyword containing non-ASCII bytes would silently
    // collapse into a different keyword. Reject it instead.
    require_fits_ascii(input, "FITS keyword");
    // Preserve long / hierarchical keywords (spaces allowed). Short FITS
    // keywords stay [A-Z0-9_-] only, uppercased.
    std::string raw = input;
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) {
        raw.erase(raw.begin());
    }
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) {
        raw.pop_back();
    }
    std::string upper;
    upper.reserve(raw.size());
    for (unsigned char c : raw) {
        upper.push_back(static_cast<char>(std::toupper(c)));
    }
    // CFITSIO adds the HIERARCH token itself for long keys — strip a leading
    // "HIERARCH " so we do not double-prefix.
    if (upper.rfind("HIERARCH ", 0) == 0) {
        raw = raw.substr(9);
        while (!raw.empty() && raw.front() == ' ') {
            raw.erase(raw.begin());
        }
        upper = upper.substr(9);
        while (!upper.empty() && upper.front() == ' ') {
            upper.erase(upper.begin());
        }
    }

    const bool allow_spaces = raw.size() > 8 || raw.find(' ') != std::string::npos;
    if (raw.empty()) {
        throw std::invalid_argument("FITS keyword '" + input + "' is empty");
    }
    std::string output;
    output.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (std::isalnum(c) || c == '_' || c == '-' || c == '.' ||
            (allow_spaces && c == ' ')) {
            output.push_back(
                allow_spaces ? static_cast<char>(c)
                             : static_cast<char>(std::toupper(c)));
            continue;
        }
        // Dropping the character would write a different keyword ('BAD=K'
        // became 'BADK') with no error.
        throw std::invalid_argument(
            "invalid FITS keyword '" + input + "': character '" +
            std::string(1, static_cast<char>(c)) +
            "' is not allowed; a keyword uses only letters, digits, '-', '_' "
            "and '.' (a HIERARCH or longer-than-8 keyword may also contain "
            "spaces)");
    }
    if (allow_spaces && !output.empty()) {
        // Uppercase alphanumeric runs but keep spaces (ESO-style keys).
        for (char& c : output) {
            if (std::isalpha(static_cast<unsigned char>(c))) {
                c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            }
        }
    }
    return output;
}

} // namespace detail
} // namespace torchfits
