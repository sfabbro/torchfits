#include "core/metadata_api.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_set>
#include <sys/stat.h>
#include <unistd.h>

#include <fitsio2.h>

#include "security.h"
#include "column_names.h"

namespace torchfits {
namespace core {
namespace {

namespace d = torchfits::detail;

// FITS string values arrive quoted: strip the quotes, the trailing padding,
// and the doubled '' escape. Applied to every card value so the Python side
// sees the same text astropy would.
void unquote_fits_string(std::string& value) {
    if (value.length() < 2 || value.front() != '\'') return;
    const size_t last_quote = value.rfind('\'');
    if (last_quote == std::string::npos || last_quote == 0) return;
    value = value.substr(1, last_quote - 1);
    const size_t last_char = value.find_last_not_of(' ');
    value = (last_char == std::string::npos) ? std::string()
                                              : value.substr(0, last_char + 1);
    size_t pos = 0;
    while ((pos = value.find("''", pos)) != std::string::npos) {
        value.replace(pos, 2, "'");
        pos += 1;
    }
}

[[noreturn]] void throw_fits_error(int status, const char* what) {
    char err_text[FLEN_ERRMSG] = {0};
    fits_get_errstatus(status, err_text);
    throw std::runtime_error(std::string(what) + ": " + err_text);
}

std::string read_tstring_card(fitsfile* fptr, const char* keyname) {
    char value[FLEN_VALUE];
    std::memset(value, 0, FLEN_VALUE);
    int status = 0;
    fits_read_key(fptr, TSTRING, keyname, value, nullptr, &status);
    if (status != 0) return std::string();
    // Drop stray non-printable bytes as every header read does: one byte
    // >= 0x80 in a TTYPE/TFORM card made read_colnames / read_table_info
    // raise UnicodeDecodeError while read_header and the readers named the
    // same column without it.
    std::string text = d::sanitize_fits_string(std::string(value, strnlen(value, FLEN_VALUE)));
    while (!text.empty() && text.back() == ' ') text.pop_back();
    return text;
}

// Open for reading, run `body`, always close. Path-level metadata must not leak
// a fitsfile* even when the query throws (a bad EXTNAME, a non-table HDU).
// The file version a with_open() handle read, for publishing what it learned.
struct OpenedVersion {
    bool known = false;
    d::FileVersion version;
};

template <typename F>
auto with_open(const std::string& path, F&& body, OpenedVersion* opened = nullptr)
    -> decltype(body(std::declval<fitsfile*>())) {
    check_fits_filename_security(path);
    fitsfile* fptr = nullptr;
    const int status = d::open_fits_readonly(&fptr, path);
    if (status != 0 || fptr == nullptr) {
        throw std::runtime_error(d::open_failure_message(path, status));
    }
    if (opened != nullptr) opened->known = d::handle_file_version(fptr, path, &opened->version);
    struct Guard {
        fitsfile* fptr;
        const std::string& path;
        ~Guard() {
            d::remember_hdu_offsets(fptr, path);
            int close_status = 0;
            fits_close_file(fptr, &close_status);
        }
    } guard{fptr, path};
    return body(fptr);
}

// CFITSIO scopes an HDU-selector filter: opening "mef.fits[1]" parks the new
// handle on an absolute HDU and treats it as the first HDU of the file. The
// selector is 0-based -- measured on a PRIMARY/SCI/ERR/CAT file,
// read("[0]")->PRIMARY, read("[1]")->SCI, read("[2]")->ERR, read("[3]")->CAT --
// so start_hdu() is the absolute 1-based HDU the filter selected.
inline int start_hdu(fitsfile* fptr) {
    int selected = 1;
    // fits_get_hdu_num is a 2-argument CFITSIO macro that supplies the status
    // itself; every other caller in this tree uses that form.
    if (fptr != nullptr) fits_get_hdu_num(fptr, &selected);
    return selected > 0 ? selected : 1;
}

// Absolute 1-based HDU for a scope-relative index. FITSFile applies exactly
// this offset for handle-based reads (fits_file.cpp:160, target_hdu =
// hdu_num + start_hdu_), so the path-based probes have to match it: before
// this, read("mef.fits[1]", hdu=0) returned SCI's pixels while
// read_header/read_shape/read_colnames/read_nrows/read_hdu_type for the very
// same path described PRIMARY, because they moved to absolute hdu + 1 and
// discarded the position CFITSIO had already given them.
inline int absolute_hdu(fitsfile* fptr, int hdu) { return hdu + start_hdu(fptr); }

// Type an unquoted card value exactly as header_parser._parse_fits_number
// does, so read_keys() and read_header() agree: a Fortran D exponent is a
// float, an integer past int64 stays an (arbitrary-precision) int, and an
// overflowing or subnormal float is still a float. std::stoll/std::stod threw
// out_of_range on the last two and left them as strings.
bool parse_fits_number(const std::string& text, KeyValue& kv) {
    const size_t first = text.find_first_not_of(' ');
    if (first == std::string::npos) return false;
    std::string t = text.substr(first, text.find_last_not_of(' ') - first + 1);
    // FITS numeric characters only: keeps strtod from accepting spellings the
    // Python parser rejects (inf, nan, hex floats).
    if (t.find_first_not_of("0123456789+-.EeDd") != std::string::npos) return false;
    if (t.find_first_of(".eE") == std::string::npos) {
        const size_t digits = (t[0] == '+' || t[0] == '-') ? 1 : 0;
        if (digits < t.size() &&
            t.find_first_not_of("0123456789", digits) == std::string::npos) {
            errno = 0;
            const long long iv = std::strtoll(t.c_str(), nullptr, 10);
            if (errno == ERANGE) {
                kv.kind = KeyValue::Kind::BigInt;
                kv.str_value = t;
            } else {
                kv.kind = KeyValue::Kind::Int;
                kv.int_value = iv;
            }
            return true;
        }
    }
    for (char& c : t) {
        if (c == 'D') c = 'E';
        if (c == 'd') c = 'e';
    }
    char* end = nullptr;
    // Overflow gives +-inf and underflow 0 or a subnormal, as float() does.
    const double dv = std::strtod(t.c_str(), &end);
    if (end == t.c_str() || *end != '\0') return false;
    kv.kind = KeyValue::Kind::Double;
    kv.double_value = dv;
    return true;
}

// A quoted value, followed through CONTINUE cards (the long-string
// convention) so a value split as 'abc&' + CONTINUE 'def' reads as "abcdef"
// like read_header(), not "abc&".
std::string read_string_value(fitsfile* fptr, const std::string& key, const std::string& raw) {
    char* longstr = nullptr;
    char comment[FLEN_COMMENT] = {0};
    int status = 0;
    fits_read_key_longstr(fptr, key.c_str(), &longstr, comment, &status);
    std::string out;
    if (status == 0 && longstr != nullptr) {
        out = d::sanitize_fits_string(std::string(longstr));
    } else {
        out = raw;
        unquote_fits_string(out);
    }
    if (longstr != nullptr) {
        int free_status = 0;
        fits_free_memory(longstr, &free_status);
    }
    return out;
}

// The path-level probes below answer from SharedReadMeta, then open the file
// and publish what they found. Publish only into caches that describe the
// version the handle read (sync_meta_to_version), under the generation that
// says so: an out-of-band replace can land while the file is open, and inside
// the validation window the handle may also have opened a newer file than the
// one the caches describe -- either way a store would pin one file's answer
// under another file's generation.
template <typename F>
void publish_if_current(const std::shared_ptr<d::SharedReadMeta>& meta,
                        const OpenedVersion& opened, F&& store) {
    if (!meta || !opened.known) return;
    uint64_t generation = 0;
    if (!d::sync_meta_to_version(meta, opened.version, &generation)) return;
    std::unique_lock<std::shared_mutex> lock(meta->mutex);
    if (meta->uid.load(std::memory_order_relaxed) != generation) return;
    store(*meta);
}

}  // namespace

// ---------------------------------------------------------------------------
// fitsfile*-level inspection
// ---------------------------------------------------------------------------

std::vector<HeaderCard> header_cards(fitsfile* fptr) {
    int status = 0;
    int nkeys = 0;
    int morekeys = 0;
    fits_get_hdrspace(fptr, &nkeys, &morekeys, &status);
    std::vector<HeaderCard> header;
    header.reserve(static_cast<size_t>(nkeys < 0 ? 0 : nkeys));
    char keyname[FLEN_KEYWORD];
    char value[FLEN_VALUE];
    char comment[FLEN_COMMENT];
    for (int i = 1; i <= nkeys; ++i) {
        status = 0;
        fits_read_keyn(fptr, i, keyname, value, comment, &status);
        if (status != 0) {
            status = 0;
            continue;
        }
        if (keyname[0] == '\0') {
            char record[FLEN_CARD];
            fits_read_record(fptr, i, record, &status);
            if (status == 0 && std::strlen(record) > 8) {
                header.emplace_back("", d::sanitize_fits_string(record + 8), "");
            }
            continue;
        }
        std::string val_str = d::sanitize_fits_string(std::string(value));
        unquote_fits_string(val_str);
        // Sanitized like the value: a stray byte >= 0x80 is not UTF-8, and
        // nanobind's str conversion raised UnicodeDecodeError on it.
        std::string com_str = d::sanitize_fits_string(std::string(comment));
        if (std::string(keyname) == "HISTORY" || std::string(keyname) == "COMMENT") {
            if (val_str.empty() && !com_str.empty()) {
                val_str = com_str;
                com_str.clear();
            }
        }
        header.emplace_back(std::string(keyname), val_str, com_str);
    }
    return header;
}

std::string header_text(fitsfile* fptr) {
    int status = 0;
    char* text = nullptr;
    int nkeys = 0;
    const int hdr_status = fits_hdr2str(fptr, 0, nullptr, 0, &text, &nkeys, &status);
    if (hdr_status != 0 || status != 0 || text == nullptr) {
        if (text != nullptr) fits_free_memory(text, &status);
        return std::string();
    }
    std::string result(text);
    fits_free_memory(text, &status);
    return result;
}

std::vector<long> image_shape(fitsfile* fptr) {
    int status = 0;
    int naxis = 0;
    fits_get_img_dim(fptr, &naxis, &status);
    if (status != 0) throw std::runtime_error("Could not read image dimensions");
    d::validate_image_naxis(naxis);
    std::vector<long> naxes(static_cast<size_t>(naxis));
    if (naxis > 0) {
        fits_get_img_size(fptr, naxis, naxes.data(), &status);
        if (status != 0) throw std::runtime_error("Could not read image size");
    }
    std::reverse(naxes.begin(), naxes.end());
    return naxes;
}

int image_bitpix(fitsfile* fptr) {
    int status = 0;
    int bitpix = 0;
    fits_get_img_type(fptr, &bitpix, &status);
    if (status != 0) throw std::runtime_error("Could not read image type");
    return bitpix;
}

std::string hdu_type_name(fitsfile* fptr) {
    int status = 0;
    int hdutype = 0;
    fits_get_hdu_type(fptr, &hdutype, &status);
    if (status != 0) throw std::runtime_error("Could not read HDU type");
    if (hdutype == IMAGE_HDU) {
        // A random-groups primary (GROUPS = T, NAXIS1 = 0) is not an image:
        // name it so callers route it to the groups reader.
        int hdunum = 0;
        fits_get_hdu_num(fptr, &hdunum);
        if (hdunum == 1) {
            int key_status = 0;
            int groups = 0;
            long naxis1 = -1;
            fits_write_errmark();
            fits_read_key(fptr, TLOGICAL, "GROUPS", &groups, nullptr, &key_status);
            if (key_status == 0 && groups != 0) {
                fits_read_key(fptr, TLONG, "NAXIS1", &naxis1, nullptr, &key_status);
            }
            fits_clear_errmark();
            if (key_status == 0 && groups != 0 && naxis1 == 0) return "RANDOM_GROUPS";
        }
        return "IMAGE";
    }
    if (hdutype == ASCII_TBL) return "ASCII_TABLE";
    if (hdutype == BINARY_TBL) return "BINARY_TABLE";
    return "UNKNOWN";
}

long table_nrows(fitsfile* fptr) {
    int status = 0;
    long nrows = 0;
    fits_get_num_rows(fptr, &nrows, &status);
    if (status != 0) throw_fits_error(status, "read_nrows (HDU must be a table)");
    return nrows;
}

std::vector<std::string> table_colnames(fitsfile* fptr) {
    int status = 0;
    int ncols = 0;
    fits_get_num_cols(fptr, &ncols, &status);
    if (status != 0) throw_fits_error(status, "read_colnames (HDU must be a table)");
    std::vector<std::string> names;
    names.reserve(static_cast<size_t>(ncols));
    std::unordered_set<std::string> seen;
    for (int i = 1; i <= ncols; ++i) {
        char keyname[FLEN_KEYWORD];
        std::snprintf(keyname, FLEN_KEYWORD, "TTYPE%d", i);
        // Missing, empty or repeated TTYPE: a free COL<i> name, as the
        // table readers name it (column_names.h).
        std::string name =
            torchfits::reader_column_name(read_tstring_card(fptr, keyname), i, seen);
        names.emplace_back(std::move(name));
    }
    return names;
}

TableInfo table_info(fitsfile* fptr) {
    TableInfo info;
    info.nrows = table_nrows(fptr);
    int status = 0;
    int ncols = 0;
    fits_get_num_cols(fptr, &ncols, &status);
    if (status != 0) throw_fits_error(status, "read_table_info (HDU must be a table)");
    info.colnames.reserve(static_cast<size_t>(ncols));
    info.tforms.reserve(static_cast<size_t>(ncols));
    std::unordered_set<std::string> seen;
    for (int i = 1; i <= ncols; ++i) {
        char keyname[FLEN_KEYWORD];
        std::snprintf(keyname, FLEN_KEYWORD, "TTYPE%d", i);
        // Missing, empty or repeated TTYPE: a free COL<i> name, as the
        // table readers name it (column_names.h).
        std::string name =
            torchfits::reader_column_name(read_tstring_card(fptr, keyname), i, seen);
        info.colnames.emplace_back(std::move(name));
        std::snprintf(keyname, FLEN_KEYWORD, "TFORM%d", i);
        info.tforms.emplace_back(read_tstring_card(fptr, keyname));
    }
    return info;
}

std::vector<KeyValue> read_keywords(
    fitsfile* fptr, const std::vector<std::string>& keys, bool missing_ok) {
    std::vector<KeyValue> out;
    out.reserve(keys.size());
    for (const auto& key : keys) {
        // CFITSIO matches keyword names as templates ('*', '?', '#'), so
        // "NAXIS*" silently returned NAXIS's value under the requested name.
        if (key.find_first_of("*?#") != std::string::npos) {
            throw std::invalid_argument(
                "read_keys: keyword names cannot contain '*', '?' or '#': " + key);
        }
        char value[FLEN_VALUE] = {0};
        char comment[FLEN_COMMENT] = {0};
        int status = 0;
        if (fits_read_keyword(fptr, key.c_str(), value, comment, &status) != 0) {
            if (status == KEY_NO_EXIST) {
                if (missing_ok) continue;
                throw std::runtime_error("read_keys: keyword not found: " + key);
            }
            char err_text[FLEN_ERRMSG] = {0};
            fits_get_errstatus(status, err_text);
            throw std::runtime_error(
                std::string("read_keys: ") + err_text + " (" + key + ")");
        }
        KeyValue kv;
        kv.key = key;
        kv.raw = d::sanitize_fits_string(std::string(value));
        const std::string& val = kv.raw;
        if (val.empty()) {
            kv.kind = KeyValue::Kind::None;
        } else if (val == "T" || val == "F") {
            kv.kind = KeyValue::Kind::Bool;
            kv.bool_value = (val == "T");
        } else if (val.front() == '\'') {
            kv.kind = KeyValue::Kind::Str;
            kv.str_value = read_string_value(fptr, key, val);
        } else if (!parse_fits_number(val, kv)) {
            kv.kind = KeyValue::Kind::Str;
            kv.str_value = val;
        }
        out.push_back(std::move(kv));
    }
    return out;
}

int checked_num_hdus(fitsfile* fptr, int start_hdu) {
    int status = 0;
    int num_hdus = 0;
    fits_get_num_hdus(fptr, &num_hdus, &status);
    if (status != 0) throw std::runtime_error("Could not read number of HDUs");
    if (num_hdus <= 0 || fptr == nullptr) {
        return num_hdus;
    }

    status = 0;
    char name[FLEN_FILENAME] = {0};
    fits_file_name(fptr, name, &status);
    if (status != 0 || name[0] == '\0') {
        return num_hdus;
    }
    std::string path(name);
    if (has_url_scheme(path)) {
        return num_hdus;  // a URL or a filtered mem:// copy: no on-disk extent
    }
    if (has_cfitsio_extended_filename_syntax(path)) {
        // An HDU selector ("cut.fits[0]") still reads the disk file itself,
        // so it gets the same check as "cut.fits". Only a plain disk file
        // ("file://") has that file's extent; a filter that builds a copy
        // is named mem://... and returned above.
        char url_type[FLEN_FILENAME] = {0};
        int ustatus = 0;
        fits_url_type(fptr, url_type, &ustatus);
        if (ustatus != 0 || std::strcmp(url_type, "file://") != 0) return num_hdus;
        path = cfitsio_stat_path(path);
        if (path.empty()) return num_hdus;
    }
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) {
        return num_hdus;
    }

    int mstatus = 0;
    fits_movabs_hdu(fptr, start_hdu + num_hdus - 1, nullptr, &mstatus);
    if (mstatus != 0) {
        return num_hdus;
    }
    LONGLONG headstart = 0;
    LONGLONG datastart = 0;
    LONGLONG dataend = 0;
    int astatus = 0;
    fits_get_hduaddrll(fptr, &headstart, &datastart, &dataend, &astatus);
    if (astatus != 0) {
        return num_hdus;
    }
    // ffghadll: dataend is the byte offset where the next HDU would begin --
    // the exclusive, record-aligned end of the last parsed HDU.
    const LONGLONG fsize = static_cast<LONGLONG>(st.st_size);
    if (dataend <= 0 || dataend >= fsize) {
        return num_hdus;  // no trailing bytes (a short file is data truncation)
    }

    unsigned char probe[9] = {0};
    const int fd = d::open_readonly_fd(path);
    if (fd == -1) {
        return num_hdus;
    }
    const ssize_t got = ::pread(fd, probe, sizeof(probe), static_cast<off_t>(dataend));
    ::close(fd);
    if (got <= 0) {
        return num_hdus;
    }
    // The whole keyword and value indicator, not a prefix of it: one trailing
    // byte such as 'X' or 'S' is trailing junk, not a cut-off HDU header.
    auto starts_hdu_header = [probe, got](const char* card_start) {
        const size_t want = std::strlen(card_start);
        return static_cast<size_t>(got) >= want && std::memcmp(probe, card_start, want) == 0;
    };
    if (starts_hdu_header("SIMPLE  =") || starts_hdu_header("XTENSION=")) {
        throw std::runtime_error(
            "FITS file appears truncated or corrupt: the HDU scan parsed " +
            std::to_string(num_hdus) + " HDU(s) but another HDU header at byte " +
            std::to_string(dataend) + " could not be parsed: " + path);
    }
    return num_hdus;
}

// ---------------------------------------------------------------------------
// Path-level entry points
// ---------------------------------------------------------------------------

std::vector<HeaderCard> header_cards_path(const std::string& path, int hdu) {
    return with_open(path, [hdu](fitsfile* fptr) {
        int status = 0;
        fits_movabs_hdu(fptr, absolute_hdu(fptr, hdu), nullptr, &status);
        if (status != 0) throw std::runtime_error("read_header_dict: could not move to HDU");
        return header_cards(fptr);
    });
}

std::string header_text_path(const std::string& path, int hdu) {
    return with_open(path, [hdu](fitsfile* fptr) {
        int status = 0;
        fits_movabs_hdu(fptr, absolute_hdu(fptr, hdu), nullptr, &status);
        if (status != 0) throw std::runtime_error("read_header_string: could not move to HDU");
        return d::blank_non_ascii_bytes(header_text(fptr));
    });
}

int num_hdus_path(const std::string& path) {
    check_fits_filename_security(path);
    auto meta = d::get_shared_meta_for_path(path);
    OpenedVersion opened;
    if (meta) {
        std::shared_lock<std::shared_mutex> lock(meta->mutex);
        if (meta->num_hdus >= 0) return meta->num_hdus;
    }
    const int num_hdus = with_open(path, [](fitsfile* fptr) {
        // checked_num_hdus() seeks to `start_hdu + num_hdus - 1` to find the
        // last HDU's byte extent, and fits_get_num_hdus() is absolute, so the
        // last HDU of the *file* is num_hdus and 1 is the argument that lands
        // on it. Passing the filter's start_hdu here instead would seek past
        // the last HDU and silently skip the truncation check.
        return checked_num_hdus(fptr, 1);
    }, &opened);
    publish_if_current(meta, opened, [&](d::SharedReadMeta& m) { m.num_hdus = num_hdus; });
    return num_hdus;
}

std::string hdu_type_path(const std::string& path, int hdu) {
    check_fits_filename_security(path);
    auto meta = d::get_shared_meta_for_path(path);
    OpenedVersion opened;
    if (meta) {
        std::shared_lock<std::shared_mutex> lock(meta->mutex);
        auto it = meta->hdu_type_cache.find(hdu);
        if (it != meta->hdu_type_cache.end()) return it->second;
    }
    const std::string hdu_type = with_open(path, [hdu](fitsfile* fptr) {
        int status = 0;
        fits_movabs_hdu(fptr, absolute_hdu(fptr, hdu), nullptr, &status);
        if (status != 0) throw std::runtime_error("read_hdu_type: could not move to HDU");
        return hdu_type_name(fptr);
    }, &opened);
    publish_if_current(meta, opened,
                       [&](d::SharedReadMeta& m) { m.hdu_type_cache[hdu] = hdu_type; });
    return hdu_type;
}

long long nrows_path(const std::string& path, int hdu) {
    // Guard before get_shared_meta_for_path: it stats the path and inserts a
    // global-map entry.
    check_fits_filename_security(path);
    auto meta = d::get_shared_meta_for_path(path);
    OpenedVersion opened;
    if (meta) {
        std::shared_lock<std::shared_mutex> lock(meta->mutex);
        auto it = meta->nrows_cache.find(hdu);
        if (it != meta->nrows_cache.end()) return it->second;
    }
    const long nrows = with_open(path, [hdu](fitsfile* fptr) {
        int status = 0;
        fits_movabs_hdu(fptr, absolute_hdu(fptr, hdu), nullptr, &status);
        if (status != 0) throw std::runtime_error("read_nrows: could not move to HDU");
        return table_nrows(fptr);
    }, &opened);
    publish_if_current(meta, opened, [&](d::SharedReadMeta& m) {
        m.nrows_cache[hdu] = static_cast<long long>(nrows);
    });
    return static_cast<long long>(nrows);
}

std::vector<std::string> colnames_path(const std::string& path, int hdu) {
    check_fits_filename_security(path);
    auto meta = d::get_shared_meta_for_path(path);
    OpenedVersion opened;
    if (meta) {
        std::shared_lock<std::shared_mutex> lock(meta->mutex);
        auto it = meta->colnames_cache.find(hdu);
        if (it != meta->colnames_cache.end()) return it->second;
    }
    const std::vector<std::string> names = with_open(path, [hdu](fitsfile* fptr) {
        int status = 0;
        fits_movabs_hdu(fptr, absolute_hdu(fptr, hdu), nullptr, &status);
        if (status != 0) throw std::runtime_error("read_colnames: could not move to HDU");
        return table_colnames(fptr);
    }, &opened);
    publish_if_current(meta, opened,
                       [&](d::SharedReadMeta& m) { m.colnames_cache[hdu] = names; });
    return names;
}

TableInfo table_info_path(const std::string& path, int hdu) {
    return with_open(path, [hdu](fitsfile* fptr) {
        int status = 0;
        fits_movabs_hdu(fptr, absolute_hdu(fptr, hdu), nullptr, &status);
        if (status != 0) throw std::runtime_error("read_table_info: could not move to HDU");
        return table_info(fptr);
    });
}

std::vector<KeyValue> keywords_path(
    const std::string& path, int hdu, const std::vector<std::string>& keys,
    bool missing_ok) {
    return with_open(path, [&](fitsfile* fptr) {
        int status = 0;
        fits_movabs_hdu(fptr, absolute_hdu(fptr, hdu), nullptr, &status);
        if (status != 0) throw std::runtime_error("read_keys: could not move to HDU");
        return read_keywords(fptr, keys, missing_ok);
    });
}

std::pair<int, std::vector<long>> image_shape_path(const std::string& path, int hdu) {
    check_fits_filename_security(path);
    // Warm SharedReadMeta: skip the CFITSIO open when image params were
    // already populated by a prior read / SubsetReader.
    auto meta = d::get_shared_meta_for_path(path);
    OpenedVersion opened;
    if (meta) {
        std::shared_lock<std::shared_mutex> lock(meta->mutex);
        auto it = meta->image_info_cache.find(hdu);
        if (it != meta->image_info_cache.end()) {
            const auto& cached = it->second;
            const int bitpix = std::get<0>(cached);
            const int naxis = std::get<1>(cached);
            const std::array<LONGLONG, 9>& naxes_ll = std::get<2>(cached);
            std::vector<long> shape;
            shape.reserve(static_cast<size_t>(naxis));
            // Torch / row-major order (reverse of FITS NAXISn).
            for (int i = naxis - 1; i >= 0; --i) {
                shape.push_back(static_cast<long>(naxes_ll[static_cast<size_t>(i)]));
            }
            return {bitpix, std::move(shape)};
        }
    }
    return with_open(path, [hdu, &meta, &opened](fitsfile* fptr) {
        int status = 0;
        fits_movabs_hdu(fptr, absolute_hdu(fptr, hdu), nullptr, &status);
        if (status != 0) throw std::runtime_error("read_shape: could not move to HDU");
        int bitpix = 0;
        int naxis = 0;
        std::array<LONGLONG, 9> naxes_ll{};
        naxes_ll.fill(0);
        d::read_image_params_9d(fptr, &bitpix, &naxis, naxes_ll, &status);
        if (status != 0) throw std::runtime_error("Could not read image parameters");
        publish_if_current(meta, opened, [&](d::SharedReadMeta& m) {
            m.image_info_cache[hdu] = std::make_tuple(bitpix, naxis, naxes_ll);
        });
        std::vector<long> shape;
        shape.reserve(static_cast<size_t>(naxis));
        for (int i = naxis - 1; i >= 0; --i) {
            shape.push_back(static_cast<long>(naxes_ll[static_cast<size_t>(i)]));
        }
        return std::make_pair(bitpix, std::move(shape));
    }, &opened);
}

// ---------------------------------------------------------------------------
// FitsReader
// ---------------------------------------------------------------------------

FitsReader::FitsReader(const std::string& path) : path_(path) {
    check_fits_filename_security(path_);
    int status = 0;
    status = d::open_fits_readonly(&fptr_, path_);
    if (status != 0 || fptr_ == nullptr) {
        const std::string message = d::open_failure_message(path_, status);
        if (fptr_ != nullptr) {
            int close_status = 0;
            fits_close_file(fptr_, &close_status);
            fptr_ = nullptr;
        }
        throw std::runtime_error(message);
    }
    if (has_cfitsio_extended_filename_syntax(path_)) {
        fits_get_hdu_num(fptr_, &start_hdu_);
        current_hdu_ = start_hdu_;
    } else {
        // Private handle owns its own CHDU -- do not seed from the shared meta.
        start_hdu_ = 1;
        current_hdu_ = -1;
    }
}

FitsReader::~FitsReader() { close(); }

void FitsReader::close() {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    if (fptr_ != nullptr) {
        d::remember_hdu_offsets(fptr_, path_);
        int status = 0;
        fits_close_file(fptr_, &status);
        fptr_ = nullptr;
    }
}

void FitsReader::move_to(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    if (fptr_ == nullptr) throw std::runtime_error("FitsReader is closed");
    const int target_hdu = hdu + start_hdu_;
    if (current_hdu_ == target_hdu) return;
    int status = 0;
    fits_movabs_hdu(fptr_, target_hdu, nullptr, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    current_hdu_ = target_hdu;
}

int FitsReader::num_hdus() {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    if (fptr_ == nullptr) throw std::runtime_error("FitsReader is closed");
    // checked_num_hdus() moves the CFITSIO cursor to the last HDU as part of
    // its truncation check, but this is a query: the caller asked how many
    // extensions there are, not to be left on one. It also never wrote
    // current_hdu_, so the cache claimed the handle was still where it was
    // while CFITSIO sat on the last extension -- and move_to() skips
    // fits_movabs_hdu when the cache matches, so the next read of that same
    // HDU returned the last extension's data instead. Measured: on a 3-HDU
    // file, shape(0) -> num_hdus() -> shape(0) answered (32, 32) both times,
    // where HDU 0 is (8, 8). Silent, and no exception anywhere.
    //
    // The restore is an RAII guard so it also runs when the truncation check
    // throws, which is the case where the handle would otherwise be left
    // pointing somewhere the cache does not describe.
    const int restore_to = current_hdu_ >= 0 ? current_hdu_ : start_hdu_;
    struct RestoreCursor {
        fitsfile* fptr;
        int target;
        int* cache;
        ~RestoreCursor() {
            int status = 0;
            // On failure, forget the position: a stale cache is what caused
            // this in the first place, and an unknown one forces the next
            // accessor to move for real.
            if (fits_movabs_hdu(fptr, target, nullptr, &status) != 0) *cache = -1;
        }
    } restore{fptr_, restore_to, &current_hdu_};
    return core::checked_num_hdus(fptr_, start_hdu_);
}

// Every accessor below takes io_mutex_ for the *whole* move-then-read, not just
// for the move. CFITSIO keeps one mutable current-HDU cursor per fitsfile, so
// releasing the lock between fits_movabs_hdu() and the fits_* query that
// depends on it lets another thread change the cursor underneath the read.
// Measured with two threads on one FitsReader before this was fixed: wrong
// answers from other HDUs, spurious "Could not read image dimensions", and a
// segfault. The lock is recursive because move_to() and image_info() take it
// again on the way through.
std::string FitsReader::hdu_type(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    return core::hdu_type_name(fptr_);
}
std::vector<long> FitsReader::shape(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    return core::image_shape(fptr_);
}
int FitsReader::bitpix(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    return core::image_bitpix(fptr_);
}
std::vector<HeaderCard> FitsReader::header(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    return core::header_cards(fptr_);
}
std::string FitsReader::header_text(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    return d::blank_non_ascii_bytes(core::header_text(fptr_));
}
long FitsReader::nrows(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    return core::table_nrows(fptr_);
}
std::vector<std::string> FitsReader::colnames(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    return core::table_colnames(fptr_);
}
TableInfo FitsReader::table_info(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    return core::table_info(fptr_);
}

std::vector<KeyValue> FitsReader::keywords(
    int hdu, const std::vector<std::string>& keys) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    return core::read_keywords(fptr_, keys);
}

std::tuple<bool, bool, double, double> FitsReader::scale_info(int hdu) {
    // Held across both halves: the BSCALE/BZERO query reads the same cursor the
    // image-parameter read just positioned, so letting go in between would let
    // a concurrent call move it out from under detect_scale_info_fast().
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    const auto info = image_info(hdu);
    const int bitpix = std::get<0>(info);
    const d::ScaleDetectionResult detected = d::detect_scale_info_fast(fptr_, bitpix);
    return std::make_tuple(detected.scaled, detected.trusted, detected.bscale, detected.bzero);
}

std::tuple<int, int, std::array<LONGLONG, 9>> FitsReader::image_info(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    int status = 0;
    int bitpix = 0;
    int naxis = 0;
    std::array<LONGLONG, 9> naxes_ll{};
    naxes_ll.fill(0);
    d::read_image_params_9d(fptr_, &bitpix, &naxis, naxes_ll, &status);
    if (status != 0) throw std::runtime_error("Could not read image parameters");
    return std::make_tuple(bitpix, naxis, naxes_ll);
}

bool FitsReader::is_compressed_image(int hdu) {
    std::lock_guard<std::recursive_mutex> lock(io_mutex_);
    move_to(hdu);
    int status = 0;
    const int is_compressed = fits_is_compressed_image(fptr_, &status);
    return status == 0 && is_compressed;
}

}  // namespace core
}  // namespace torchfits
