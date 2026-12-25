#include "core/metadata_api.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <sys/stat.h>
#include <unistd.h>

#include <fitsio.h>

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

// Let `ask` look at the file that a name opens.
template <typename Ask>
auto with_open(const std::string& path, Ask&& ask) {
    check_fits_filename_security(path);
    return ask(d::open_for_reading(path).get());
}

// Go to an HDU, counted from the one on which the name opened the file: that is another one than the first for
// "f.fits[1]". `reader` is who asks, for the message.
void move_to(fitsfile* fptr, int hdu, const char* reader) {
    int opened = 1, status = 0;
    fits_get_hdu_num(fptr, &opened);
    fits_movabs_hdu(fptr, hdu + opened, nullptr, &status);
    if (status != 0) throw std::runtime_error(std::string(reader) + ": could not move to HDU");
}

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

// ---------------------------------------------------------------------------
// header_parser.py's rules, for read_keys
// ---------------------------------------------------------------------------
// read_keys answers what read_header answers, so it reads the same header
// text (fits_hdr2str, high-bit bytes blanked) by the same rules. CFITSIO's
// keyword lookup did not: it searches on from the card it read last (a
// repeated string keyword answered its second value), its value parse reads
// `5 junk` as 5 and types no complex pair, and it names cards its own way
// (`NOSPACE =5` has no value, a tab before a keyword is part of the name).
// Each helper below follows the Python function it names;
// tests/test_header_read_paths_agree.py checks both on every key of its
// corpus.

using Text = std::string_view;
constexpr size_t kNoPos = Text::npos;

// str.isspace() for the ASCII a header holds (its high-bit bytes are blanks).
inline bool py_space(char c) {
    return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f');
}

Text py_rstrip(Text s) {
    while (!s.empty() && py_space(s.back())) s.remove_suffix(1);
    return s;
}

Text py_strip(Text s) {
    while (!s.empty() && py_space(s.front())) s.remove_prefix(1);
    return py_rstrip(s);
}

inline bool starts_with(Text s, Text prefix) { return s.substr(0, prefix.size()) == prefix; }

// Python's s[n:], which is empty past the end.
inline Text tail(Text s, size_t n) { return n < s.size() ? s.substr(n) : Text(); }

inline char char_at(Text s, size_t i) { return i < s.size() ? s[i] : '\0'; }

bool same_name_folded(Text a, Text b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::toupper(static_cast<unsigned char>(a[i])) !=
            std::toupper(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

// FastHeaderParser._STRING_KEYWORDS: unquoted values stay text.
bool is_string_keyword(Text keyword) {
    static constexpr Text kNames[] = {
        "EXTNAME", "EXTTYPE", "COMMENT", "HISTORY",  "CONTINUE", "CTYPE1",   "CTYPE2",
        "CTYPE3",  "CTYPE4",  "CUNIT1",  "CUNIT2",   "CUNIT3",   "CUNIT4",   "OBJECT",
        "TELESCOP", "INSTRUME", "OBSERVER", "DATE-OBS", "DATE",  "ORIGIN"};
    for (Text name : kNames) {
        if (keyword == name) return true;
    }
    return false;
}

// FastHeaderParser._find_comment_separator
size_t find_comment_separator(Text s) {
    const size_t slash = s.find('/');
    if (slash == kNoPos) return kNoPos;
    const size_t quote = s.find('\'');
    if (quote == kNoPos || quote > slash) return slash;
    if (slash > s.rfind('\'')) return slash;
    bool in_quotes = false;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\'') {
            if (in_quotes && i + 1 < s.size() && s[i + 1] == '\'') {
                ++i;
                continue;
            }
            in_quotes = !in_quotes;
        } else if (s[i] == '/' && !in_quotes) {
            return i;
        }
    }
    return kNoPos;
}

// _split_value_comment, the value half: the text before the comment.
Text value_text(Text field) {
    const size_t slash = field.find('/');
    if (slash == kNoPos) return py_strip(field);
    if (field.substr(0, slash).find('\'') == kNoPos) return py_strip(field.substr(0, slash));
    field = py_strip(field);
    const size_t at = find_comment_separator(field);
    return at == kNoPos ? field : py_strip(field.substr(0, at));
}

// FastHeaderParser._parse_string_value
std::string parse_string_value(Text quoted) {
    if (quoted.empty() || quoted.front() != '\'') return std::string(quoted);
    const size_t end = quoted.find('\'', 1);
    if (end == kNoPos) return std::string(quoted.substr(1));
    if (quoted.find("''") == kNoPos) return std::string(py_rstrip(quoted.substr(1, end - 1)));
    // The first quote after the opening one that is not half of a '' pair.
    const Text rest = quoted.substr(1);
    size_t close = 0;
    while (close < rest.size()) {
        if (rest[close] == '\'') {
            if (close + 1 < rest.size() && rest[close + 1] == '\'') {
                close += 2;
                continue;
            }
            break;
        }
        ++close;
    }
    const Text body = rest.substr(0, close);
    std::string out;
    out.reserve(body.size());
    for (size_t i = 0; i < body.size(); ++i) {
        out.push_back(body[i]);
        if (body[i] == '\'' && i + 1 < body.size() && body[i + 1] == '\'') ++i;
    }
    return std::string(py_rstrip(out));
}

// One real of _COMPLEX_PATTERN, [+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?,
// starting at i: where it ends, or kNoPos.
size_t match_complex_part(Text s, size_t i) {
    auto digits = [&](size_t j) {
        while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
        return j;
    };
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
    size_t j = digits(i);
    if (j > i) {
        if (j < s.size() && s[j] == '.') j = digits(j + 1);
    } else if (j < s.size() && s[j] == '.' && digits(j + 1) > j + 1) {
        j = digits(j + 1);
    } else {
        return kNoPos;
    }
    if (j < s.size() && std::strchr("eEdD", s[j]) != nullptr) {
        size_t k = j + 1;
        if (k < s.size() && (s[k] == '+' || s[k] == '-')) ++k;
        if (digits(k) > k) j = digits(k);
    }
    return j;
}

double complex_part(Text text) {
    std::string t(text);
    for (char& c : t) {
        if (c == 'D') c = 'E';
        if (c == 'd') c = 'e';
    }
    return std::strtod(t.c_str(), nullptr);
}

// _COMPLEX_PATTERN.match, then complex(): `(re, im)`.
bool parse_complex(Text v, KeyValue& kv) {
    auto blanks = [&](size_t i) {
        while (i < v.size() && py_space(v[i])) ++i;
        return i;
    };
    const size_t re_at = blanks(1);
    const size_t re_end = match_complex_part(v, re_at);
    if (re_end == kNoPos) return false;
    size_t i = blanks(re_end);
    if (char_at(v, i) != ',') return false;
    const size_t im_at = blanks(i + 1);
    const size_t im_end = match_complex_part(v, im_at);
    if (im_end == kNoPos) return false;
    i = blanks(im_end);
    if (char_at(v, i) != ')' || i + 1 != v.size()) return false;
    kv.kind = KeyValue::Kind::Complex;
    kv.double_value = complex_part(v.substr(re_at, re_end - re_at));
    kv.imag_value = complex_part(v.substr(im_at, im_end - im_at));
    return true;
}

void set_text(KeyValue& kv, Text text) {
    kv.kind = KeyValue::Kind::Str;
    kv.str_value.assign(text.data(), text.size());
}

// _type_value: `value` is the card's value text (stripped, no comment).
// Returns the LONGSTRN marker: a quoted string ending in '&', which the
// value then lacks.
bool type_value(Text value, Text keyword, KeyValue& kv) {
    if (value.empty()) {
        kv.kind = KeyValue::Kind::None;
        return false;
    }
    const char first = value.front();
    if (first == '\'') {
        kv.kind = KeyValue::Kind::Str;
        kv.str_value = parse_string_value(value);
        if (!kv.str_value.empty() && kv.str_value.back() == '&') {
            kv.str_value.pop_back();
            return true;
        }
        return false;
    }
    if (is_string_keyword(keyword)) {
        set_text(kv, value);
        return false;
    }
    if (std::strchr("+-0123456789.", first) != nullptr) {
        if (parse_fits_number(std::string(value), kv)) return false;
    } else if (value == "T" || value == "F") {
        kv.kind = KeyValue::Kind::Bool;
        kv.bool_value = value == "T";
        return false;
    } else if (first == '(' && parse_complex(value, kv)) {
        return false;
    }
    set_text(kv, value);
    return false;
}

// _hierarch_value's keyword: `rest` is the card after "HIERARCH" and holds '='.
Text hierarch_key(Text rest) {
    const Text key = py_strip(rest.substr(0, rest.find('=')));
    return key.empty() ? Text("HIERARCH") : key;
}

// _hierarch_value's value: typed as for the keyword HIERARCH; a value in
// double quotes is the text inside them.
bool hierarch_value(Text rest, KeyValue& kv) {
    const Text value = value_text(tail(rest, rest.find('=') + 1));
    if (!value.empty() && value.front() == '"') {
        const size_t first = value.find_first_not_of('"');
        if (first == kNoPos) {
            set_text(kv, Text());
        } else {
            set_text(kv, value.substr(first, value.find_last_not_of('"') + 1 - first));
        }
        return false;
    }
    return type_value(value, "HIERARCH", kv);
}

// _continue_segment: the text a CONTINUE card adds, and its '&' marker.
std::string continue_segment(Text card, bool* marker) {
    const Text segment = value_text(tail(card, 8));
    *marker = false;
    if (segment.empty() || segment.front() != '\'') return std::string(segment);
    std::string text = parse_string_value(segment);
    if (!text.empty() && text.back() == '&') {
        text.pop_back();
        *marker = true;
    }
    return text;
}

// The card tests of fast_parse_header_cards, in its order.
inline bool is_segment(Text card) {
    return starts_with(card, "CONTINUE") && char_at(card, 8) != '=';
}
inline bool is_value_card(Text card) {
    return char_at(card, 8) == '=' && card.front() != ' ' && !starts_with(card, "COMMENT ") &&
           !starts_with(card, "HISTORY ") && !starts_with(card, "END     ");
}
inline bool is_blank(Text card) {
    for (char c : card) {
        if (!py_space(c)) return false;
    }
    return true;
}
inline bool is_commentary(Text card) {
    return starts_with(card, "COMMENT ") || starts_with(card, "HISTORY ");
}
inline bool is_hierarch_value(Text card) {
    return starts_with(card, "HIERARCH") && card.find('=') != kNoPos;
}

// The cards read_header parses, its END card left out: the cards
// fits_hdr2str copies (each up to a NUL byte, then blanks), with the bytes
// read_header_string blanks (>= 0x80, d::blank_non_ascii_bytes) blanked.
// Read a few FITS blocks at a time, as the scan reaches them, so a lookup
// that finds its keys early stops there (fits_hdr2str reads every card, one
// at a time: 0.7 ms for 3000 cards).
class HeaderCards {
public:
    explicit HeaderCards(fitsfile* fptr) : fptr_(fptr) {
        int status = 0;
        int nkeys = 0;
        int more = 0;
        fits_get_hdrspace(fptr, &nkeys, &more, &status);
        LONGLONG datastart = 0;
        LONGLONG dataend = 0;
        fits_get_hduaddrll(fptr, &headstart_, &datastart, &dataend, &status);
        if (status != 0) throw_fits_error(status, "read_keys");
        count_ = nkeys > 0 ? static_cast<size_t>(nkeys) : 0;
    }

    size_t count() const { return count_; }

    // Card `i` (< count()). Reading on may move the text: views of cards
    // taken before do not outlive the next call.
    Text card(size_t i) {
        if (i >= read_) read_through(i);
        return Text(text_).substr(i * 80, 80);
    }

    // The cards read so far.
    Text text() const { return Text(text_); }

private:
    void read_through(size_t i) {
        const size_t start = read_ * 80;
        // One FITS block first: most lookups end there.
        read_ = std::min(count_, std::max({i + 1, read_ * 4, size_t{36}}));
        if (start > 0) text_.reserve(count_ * 80);
        text_.resize(read_ * 80, ' ');
        int status = 0;
        ffmbyt(fptr_, headstart_ + static_cast<LONGLONG>(start), REPORT_EOF, &status);
        ffgbyt(fptr_, static_cast<LONGLONG>(text_.size() - start), text_.data() + start,
               &status);
        if (status != 0) throw_fits_error(status, "read_keys");
        // Most headers hold neither byte: skip the per-card pass.
        const char* first = text_.data() + start;
        const char* last = text_.data() + text_.size();
        unsigned char bits = 0;
        for (const char* c = first; c != last; ++c) bits |= static_cast<unsigned char>(*c);
        if (bits < 0x80 && std::memchr(first, '\0', static_cast<size_t>(last - first)) == nullptr) {
            return;
        }
        for (size_t card = start; card < text_.size(); card += 80) {
            bool cut = false;
            for (size_t j = card; j < card + 80; ++j) {
                cut = cut || text_[j] == '\0';
                if (cut || static_cast<unsigned char>(text_[j]) >= 0x80) text_[j] = ' ';
            }
        }
    }

    fitsfile* fptr_;
    LONGLONG headstart_ = 0;
    size_t count_ = 0;
    size_t read_ = 0;
    std::string text_;
};

// How fast_parse_header_cards reads a card that names a keyword.
enum class CardKind { Value, Hierarch, BlankName, Commentary, Text, Orphan };

// Whether a value (or HIERARCH value) card holds a string: only then do the
// CONTINUE cards after it extend it; after anything else they are orphans.
bool holds_string(Text card, CardKind kind) {
    KeyValue kv;
    if (kind == CardKind::Value) {
        type_value(value_text(tail(card, 9)), py_strip(card.substr(0, 8)), kv);
    } else {
        hierarch_value(tail(card, 8), kv);
    }
    return kv.kind == KeyValue::Kind::Str;
}

// The value read_header shows for the card at `index` of the header text.
void card_value(Text text, size_t index, CardKind kind, KeyValue& kv) {
    auto card_at = [&](size_t i) { return text.substr(i * 80, 80); };
    const Text card = card_at(index);
    bool marker = false;
    switch (kind) {
        case CardKind::Orphan: {
            std::string segment = continue_segment(card, &marker);
            if (marker) segment += '&';
            kv.kind = KeyValue::Kind::Str;
            kv.str_value = std::move(segment);
            return;
        }
        case CardKind::Commentary:
        case CardKind::Text:
            set_text(kv, py_strip(tail(card, 8)));
            return;
        case CardKind::BlankName:
            set_text(kv, py_rstrip(tail(card, 8)));
            return;
        case CardKind::Value: {
            const Text keyword = py_strip(card.substr(0, 8));
            const Text value = value_text(tail(card, 9));
            kv.raw = std::string(value);
            marker = type_value(value, keyword, kv);
            // A blank name is no CONTINUE target (its '&' stays dropped).
            if (keyword.empty()) return;
            break;
        }
        case CardKind::Hierarch: {
            const Text rest = tail(card, 8);
            kv.raw = std::string(value_text(tail(rest, rest.find('=') + 1)));
            marker = hierarch_value(rest, kv);
            break;
        }
    }
    if (kv.kind != KeyValue::Kind::Str) return;
    // A string extends with every CONTINUE card right after it; a '&' that
    // no CONTINUE card took up is text after all.
    const size_t ncards = (text.size() + 79) / 80;
    for (size_t i = index + 1; i < ncards && is_segment(card_at(i)); ++i) {
        kv.str_value += continue_segment(card_at(i), &marker);
    }
    if (marker) kv.str_value += '&';
}

// BITPIX and the axes of an image, in the order of its header.
std::pair<int, std::vector<LONGLONG>> image_axes(fitsfile* fptr) {
    int bitpix = 0, naxis = 0, status = 0;
    std::array<LONGLONG, 9> axes{};
    d::read_image_params_9d(fptr, &bitpix, &naxis, axes, &status);
    if (status != 0) throw std::runtime_error("Could not read image parameters");
    return {bitpix, {axes.begin(), axes.begin() + naxis}};
}

// An answer that is remembered with the other facts about the file. `fact` is the place for it, and `ask` finds it in
// the file.
template <typename Fact, typename Ask>
auto remembered(const std::string& path, Fact&& fact, Ask&& ask) {
    check_fits_filename_security(path);
    const auto meta = d::get_shared_meta_for_path(path);
    {
        const d::LockedFacts facts = d::facts_of(meta);
        if (const auto& known = fact(*facts)) return *known;
    }
    std::optional<d::FileVersion> version;
    auto answer = with_open(path, [&](fitsfile* fptr) {
        version = d::version_of(fptr, path);
        return ask(fptr);
    });
    // The answer belongs to the version of the file that was read.
    if (version) {
        if (const d::LockedFacts facts = d::facts_of(meta, *version)) fact(*facts) = answer;
    }
    return answer;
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
        // Blanked as read_header_string blanks it: a byte >= 0x80 in the
        // name made nanobind's str conversion raise UnicodeDecodeError.
        std::string key = d::blank_non_ascii_bytes(std::string(keyname));
        while (!key.empty() && key.back() == ' ') key.pop_back();
        header.emplace_back(std::move(key), val_str, com_str);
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
    struct Wanted {
        const std::string* key;  // as asked: the name the result carries
        Text name;               // the keyword it names
        long exact = -1;         // the card read_header shows for `name`
        CardKind exact_kind = CardKind::Value;
        long folded = -1;        // ... for a name equal but for case
        CardKind folded_kind = CardKind::Value;
        std::string folded_name;
    };
    std::vector<Wanted> wanted;
    wanted.reserve(keys.size());
    for (const auto& key : keys) {
        // CFITSIO matched keyword names as templates ('*', '?', '#'), so
        // "NAXIS*" silently returned NAXIS's value under the requested name.
        if (key.find_first_of("*?#") != std::string::npos) {
            throw std::invalid_argument(
                "read_keys: keyword names cannot contain '*', '?' or '#': " + key);
        }
        // As CFITSIO's lookup did: surrounding blanks are not part of the
        // name, and "HIERARCH ESO X" names the HIERARCH keyword "ESO X".
        Text name(key);
        while (!name.empty() && name.front() == ' ') name.remove_prefix(1);
        while (!name.empty() && name.back() == ' ') name.remove_suffix(1);
        if (name.size() > 8 && same_name_folded(name.substr(0, 8), "HIERARCH")) {
            name.remove_prefix(8);
            while (!name.empty() && name.front() == ' ') name.remove_prefix(1);
        }
        wanted.push_back(Wanted{&key, name});
    }

    if (wanted.empty()) return {};
    HeaderCards cards(fptr);

    // Header's mapping: a repeated keyword shows its first card, COMMENT and
    // HISTORY their latest. `open` counts the keys whose card may still
    // change.
    size_t open = wanted.size();
    auto note = [&wanted, &open](Text keyword, size_t index, CardKind kind) {
        const bool latest = keyword == "COMMENT" || keyword == "HISTORY";
        for (auto& w : wanted) {
            if (keyword == w.name) {
                if (w.exact < 0 && !latest) --open;
                if (w.exact < 0 || latest) {
                    w.exact = static_cast<long>(index);
                    w.exact_kind = kind;
                }
            } else if (w.exact < 0 && same_name_folded(keyword, w.name)) {
                if (w.folded < 0 || (latest && keyword == w.folded_name)) {
                    w.folded = static_cast<long>(index);
                    w.folded_kind = kind;
                    w.folded_name = std::string(keyword);
                }
            }
        }
    };
    // fast_parse_header_cards' walk, naming each card without typing it.
    // CONTINUE cards extend the value card right before them when it holds a
    // string, which is typed only when a CONTINUE card follows it.
    enum class Chain { None, Unknown, Extends };
    Chain chain = Chain::None;
    size_t head = 0;
    CardKind head_kind = CardKind::Value;
    for (size_t i = 0; i < cards.count(); ++i) {
        const Text card = cards.card(i);
        if (is_segment(card)) {
            if (chain == Chain::Unknown) {
                chain = holds_string(cards.card(head), head_kind) ? Chain::Extends : Chain::None;
            }
            if (chain == Chain::None) note("CONTINUE", i, CardKind::Orphan);
            continue;
        }
        // Every key has its card, and the CONTINUE cards after it are read.
        if (open == 0) break;
        chain = Chain::None;
        if (is_value_card(card)) {
            const Text keyword = py_strip(card.substr(0, 8));
            if (!keyword.empty()) {
                chain = Chain::Unknown;
                head = i;
                head_kind = CardKind::Value;
            }
            note(keyword, i, CardKind::Value);
        } else if (starts_with(card, "END     ")) {
            break;
        } else if (is_blank(card)) {
            continue;
        } else if (card.front() == ' ') {
            note(Text(), i, CardKind::BlankName);
        } else if (is_commentary(card)) {
            note(card.substr(0, 7), i, CardKind::Commentary);
        } else if (is_hierarch_value(card)) {
            chain = Chain::Unknown;
            head = i;
            head_kind = CardKind::Hierarch;
            note(hierarch_key(card.substr(8)), i, CardKind::Hierarch);
        } else {
            const Text keyword = py_strip(card.substr(0, 8));
            if (!keyword.empty()) note(keyword, i, CardKind::Text);
        }
    }
    const Text text = cards.text();

    std::vector<KeyValue> out;
    out.reserve(wanted.size());
    for (const auto& w : wanted) {
        const bool exact = w.exact >= 0;
        if (!exact && w.folded < 0) {
            if (missing_ok) continue;
            throw std::runtime_error("read_keys: keyword not found: " + *w.key);
        }
        KeyValue kv;
        kv.key = *w.key;
        card_value(text, static_cast<size_t>(exact ? w.exact : w.folded),
                   exact ? w.exact_kind : w.folded_kind, kv);
        out.push_back(std::move(kv));
    }
    return out;
}

int checked_num_hdus(fitsfile* fptr) {
    int status = 0;
    int num_hdus = 0;
    fits_get_num_hdus(fptr, &num_hdus, &status);
    if (status != 0) throw std::runtime_error("Could not read number of HDUs");
    // The count ends at the first header that cannot be read. Anything may follow after the last HDU, but the beginning
    // of a header says that one was cut or damaged there. What a packed file lacks shows when it is unpacked.
    if (fits_get_diskfile_fd(fptr) < 0) return num_hdus;
    LONGLONG header = 0, data = 0, end = 0;
    fits_movabs_hdu(fptr, num_hdus, nullptr, &status);
    fits_get_hduaddrll(fptr, &header, &data, &end, &status);
    char next[9];
    // A damaged header can put the end at the largest number there is.
    if (status != 0 || end > fptr->Fptr->logfilesize - static_cast<LONGLONG>(sizeof(next))) return num_hdus;
    ffmbyt(fptr, end, REPORT_EOF, &status);
    ffgbyt(fptr, sizeof(next), next, &status);
    if (status == 0 && (std::memcmp(next, "SIMPLE  =", 9) == 0 || std::memcmp(next, "XTENSION=", 9) == 0)) {
        char name[FLEN_FILENAME] = {0};
        fits_file_name(fptr, name, &status);
        throw std::runtime_error(
            "FITS file appears truncated or corrupt: the HDU scan parsed " +
            std::to_string(num_hdus) + " HDU(s) but another HDU header at byte " +
            std::to_string(end) + " could not be parsed: " + name);
    }
    return num_hdus;
}

// ---------------------------------------------------------------------------
// Path-level entry points
// ---------------------------------------------------------------------------

std::vector<HeaderCard> header_cards_path(const std::string& path, int hdu) {
    return with_open(path, [hdu](fitsfile* fptr) {
        move_to(fptr, hdu, "read_header_dict");
        return header_cards(fptr);
    });
}

std::pair<std::string, std::optional<d::FileVersion>> header_text_path(const std::string& path,
                                                                       const d::HduKey& hdu) {
    const std::string* name = std::get_if<std::string>(&hdu);
    // Before the file is opened, so that a write after that leaves this entry behind. A header by its number needs none.
    std::shared_ptr<d::SharedReadMeta> meta;
    if (name && !has_cfitsio_extended_filename_syntax(path)) meta = d::get_shared_meta_for_path(path);
    return with_open(path, [&](fitsfile* fptr) {
        const auto version = d::version_of(fptr, path);
        int number = name ? 0 : std::get<int>(hdu);
        if (name) {
            int first = 1, status = 0;
            fits_get_hdu_num(fptr, &first);
            number = d::find_hdu(fptr, first, *name, meta, version);
            fits_movabs_hdu(fptr, first, nullptr, &status);
        }
        move_to(fptr, number, "read_header_string");
        return std::pair(d::blank_non_ascii_bytes(header_text(fptr)), version);
    });
}

int num_hdus_path(const std::string& path) {
    return remembered(path, [](d::FileFacts& facts) -> auto& { return facts.hdus_in_file; }, checked_num_hdus);
}

std::string hdu_type_path(const std::string& path, int hdu) {
    return remembered(path, [hdu](d::FileFacts& facts) -> auto& { return facts.hdus[hdu].type; },
                      [hdu](fitsfile* fptr) {
                          move_to(fptr, hdu, "read_hdu_type");
                          return hdu_type_name(fptr);
                      });
}

long long nrows_path(const std::string& path, int hdu) {
    return remembered(path, [hdu](d::FileFacts& facts) -> auto& { return facts.hdus[hdu].rows; },
                      [hdu](fitsfile* fptr) {
                          move_to(fptr, hdu, "read_nrows");
                          return static_cast<long long>(table_nrows(fptr));
                      });
}

std::vector<std::string> colnames_path(const std::string& path, int hdu) {
    return remembered(path, [hdu](d::FileFacts& facts) -> auto& { return facts.hdus[hdu].columns; },
                      [hdu](fitsfile* fptr) {
                          move_to(fptr, hdu, "read_colnames");
                          return table_colnames(fptr);
                      });
}

TableInfo table_info_path(const std::string& path, int hdu) {
    return with_open(path, [hdu](fitsfile* fptr) {
        move_to(fptr, hdu, "read_table_info");
        return table_info(fptr);
    });
}

std::vector<KeyValue> keywords_path(
    const std::string& path, int hdu, const std::vector<std::string>& keys,
    bool missing_ok) {
    return with_open(path, [&](fitsfile* fptr) {
        move_to(fptr, hdu, "read_keys");
        return read_keywords(fptr, keys, missing_ok);
    });
}

std::pair<int, std::vector<long>> image_shape_path(const std::string& path, int hdu) {
    return remembered(path, [hdu](d::FileFacts& facts) -> auto& { return facts.hdus[hdu].image; },
                      [hdu](fitsfile* fptr) {
                          move_to(fptr, hdu, "read_shape");
                          const auto [bitpix, axes] = image_axes(fptr);
                          return std::make_pair(bitpix, std::vector<long>(axes.rbegin(), axes.rend()));
                      });
}

// ---------------------------------------------------------------------------
// FitsReader
// ---------------------------------------------------------------------------

FitsReader::FitsReader(const std::string& path) {
    check_fits_filename_security(path);
    handle_ = d::open_for_reading(path);
    fits_get_hdu_num(handle_.get(), &start_hdu_);
}

void FitsReader::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    handle_.reset();
}

bool FitsReader::closed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !handle_;
}

template <typename Ask>
auto FitsReader::at(int hdu, Ask&& ask) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!handle_) throw std::runtime_error("FitsReader is closed");
    int status = 0;
    fits_movabs_hdu(handle_.get(), hdu + start_hdu_, nullptr, &status);
    if (status != 0) throw std::runtime_error("Could not move to HDU");
    return ask(handle_.get());
}

int FitsReader::num_hdus() { return at(0, checked_num_hdus); }
std::string FitsReader::hdu_type(int hdu) { return at(hdu, hdu_type_name); }
std::vector<long> FitsReader::shape(int hdu) { return at(hdu, image_shape); }
int FitsReader::bitpix(int hdu) { return at(hdu, image_bitpix); }
std::vector<HeaderCard> FitsReader::header(int hdu) { return at(hdu, header_cards); }
long FitsReader::nrows(int hdu) { return at(hdu, table_nrows); }
std::vector<std::string> FitsReader::colnames(int hdu) { return at(hdu, table_colnames); }
TableInfo FitsReader::table_info(int hdu) { return at(hdu, core::table_info); }

std::string FitsReader::header_text(int hdu) {
    return at(hdu, [](fitsfile* fptr) { return d::blank_non_ascii_bytes(core::header_text(fptr)); });
}

std::vector<KeyValue> FitsReader::keywords(int hdu, const std::vector<std::string>& keys) {
    return at(hdu, [&](fitsfile* fptr) { return read_keywords(fptr, keys); });
}

std::tuple<bool, bool, double, double> FitsReader::scale_info(int hdu) {
    return at(hdu, [](fitsfile* fptr) {
        const auto scale = d::detect_scale_info_fast(fptr, std::get<0>(image_axes(fptr)));
        return std::make_tuple(scale.scaled, scale.trusted, scale.bscale, scale.bzero);
    });
}

std::pair<int, std::vector<LONGLONG>> FitsReader::image_info(int hdu) { return at(hdu, image_axes); }

bool FitsReader::is_compressed_image(int hdu) {
    return at(hdu, [](fitsfile* fptr) {
        int status = 0;
        const int is_compressed = fits_is_compressed_image(fptr, &status);
        return status == 0 && is_compressed != 0;
    });
}

}  // namespace core
}  // namespace torchfits
