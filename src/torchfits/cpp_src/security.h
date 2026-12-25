#pragma once

#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>
#include <string>

namespace torchfits {

// Where the bracket sections that end `filename` at `end` (its last ']')
// begin: the '[' of the first of them, nested brackets ("[X[2] > 1]")
// included; npos when that ']' closes no '['.
inline size_t trailing_sections_start(const std::string& filename, size_t end) {
    size_t start = std::string::npos;
    size_t close = end;
    while (true) {
        size_t i = close + 1;
        int depth = 0;
        bool opened = false;
        while (i > 0) {
            const char c = filename[--i];
            if (c == ']') {
                ++depth;
            } else if (c == '[' && --depth == 0) {
                opened = true;
                break;
            }
        }
        if (!opened) break;
        start = i;
        if (i == 0 || filename[i - 1] != ']') break;
        close = i - 1;
    }
    return start;
}

// Where the final path component of `filename` starts: after its last '/'
// before the trailing bracket sections that end at `end`, when a file name
// precedes them; else after its last '/' up to `end`.
inline size_t final_component_start(const std::string& filename, size_t end) {
    size_t limit = end;
    const size_t sections = trailing_sections_start(filename, end);
    if (sections != std::string::npos && sections > 0 && filename[sections - 1] != '/') {
        limit = sections;
    }
    const size_t last_slash = filename.find_last_of('/', limit);
    return (last_slash == std::string::npos) ? 0 : last_slash + 1;
}

// Detect whether `filename` carries a CFITSIO extended filename syntax
// section, e.g. "file.fits[1]" or "file.fits[1:10,1:10]". torchfits treats
// bracket syntax as a filter only when it terminates the final path component,
// so a literal '[' in a directory component, e.g. "/home/user/[data]/file.fits",
// is part of the name. Require the string to end in ']' *and* contain a '['
// after the last '/' before treating it as an extended filename section.
// A '/' inside those trailing sections is part of a filter, not a path
// separator: "f.fits[1][X/2 > 3]" filters f.fits (final_component_start).
// CFITSIO's own parser does read the first '[' anywhere as a filter, so names
// this rejects must reach CFITSIO through the *_diskfile entry points (see
// needs_literal_disk_name).
// Spaces after the ']' are ignored, as CFITSIO ignores them ("f.fits[1] "
// opens HDU 1 of f.fits); other whitespace is part of the name (CFITSIO
// cannot parse "f.fits[1]\t" as a filter).
inline bool has_cfitsio_extended_filename_syntax(const std::string& filename) {
    const size_t end = filename.find_last_not_of(' ');
    if (end == std::string::npos || filename[end] != ']') return false;
    return filename.find('[', final_component_start(filename, end)) < end;
}

// Length of CFITSIO's prefix of a name it opens (cfileio.c ffopen): spaces
// -- ' ' only, a tab is part of the name. " f.fits" -> 1; "!f.fits" -> 0,
// which names "!f.fits". With `from`, where the spaces from there on end.
inline size_t open_prefix_length(const std::string& filename, size_t from = 0) {
    const size_t i = filename.find_first_not_of(' ', from);
    return i == std::string::npos ? filename.size() : i;
}

// Length of CFITSIO's prefix of a name it creates (cfileio.c ffinit, then
// ffourl): the open prefix, then at most one '!' (replace an existing file)
// and the spaces after it. " ! f.fits" -> 3; "!!f.fits" -> 1, which names
// "!f.fits".
inline size_t clobber_prefix_length(const std::string& filename) {
    const size_t i = open_prefix_length(filename);
    if (i == filename.size() || filename[i] != '!') return i;
    return open_prefix_length(filename, i + 1);
}

// True when `filename` starts with a URL scheme ("file://", "https://",
// "compress://"...), after the clobber prefix.
// A "://" anywhere else -- "/data/http://x.fits", which the kernel reads
// through a directory named "http:" -- is part of a local path.
inline bool has_url_scheme(const std::string& filename) {
    size_t i = clobber_prefix_length(filename);
    const size_t start = i;
    auto alpha = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    if (i >= filename.size() || !alpha(filename[i])) return false;
    ++i;
    while (i < filename.size() &&
           (alpha(filename[i]) || (filename[i] >= '0' && filename[i] <= '9') ||
            filename[i] == '+' || filename[i] == '.' || filename[i] == '-')) {
        ++i;
    }
    return i - start >= 2 && filename.compare(i, 3, "://") == 0;
}

// A local path with a '[' that is not a trailing filter section, e.g.
// "/data/[br]/a.fits". fits_open_file/fits_create_file would parse it as a
// filter and fail, so such names are opened/created with the *_diskfile entry
// points, which take the name literally.
// So is a local path with a "://" that is not a leading URL scheme, which
// CFITSIO's parser would take as one ("Name of urltype is too long"), and
// one with a '(': a create reads "name(template)" as a file made from a
// template, so "data (1)/x.fits" failed and "image (1).fits" made ".image ".
// Writes refuse a path ending in a (...) section (paths.py), so a '(' a
// create sees is part of the name.
inline bool needs_literal_disk_name(const std::string& filename) {
    return !has_url_scheme(filename) && !has_cfitsio_extended_filename_syntax(filename) &&
           (filename.find('[') != std::string::npos ||
            filename.find('(') != std::string::npos ||
            filename.find("://") != std::string::npos);
}

// The name a writer hands CFITSIO's create: with `overwrite`, one '!' and
// the bare name, so CFITSIO replaces an existing file; without it, the path
// as given -- and a '!' prefix is refused, because CFITSIO would delete the
// existing file the caller asked to keep.
inline std::string clobber_write_name(const std::string& path, bool overwrite) {
    const size_t name_at = clobber_prefix_length(path);
    if (overwrite) return "!" + path.substr(name_at);
    if (path.find('!') < name_at) {
        throw std::invalid_argument(
            "Write path '" + path + "' starts with '!': CFITSIO clobber syntax "
            "replaces an existing file; pass overwrite=True instead.");
    }
    return path;
}

[[noreturn]] inline void refuse_name(const std::string& name, const std::string& reason) {
    throw std::invalid_argument("'" + name + "': " + reason);
}

// Why the text of a [...] section is refused as an extension, or "" for one:
// "2", "SCI", "SCI,1", "Rate Table, 1, b". CFITSIO's own rules (cfileio.c
// ffifile2) tell the two apart, so an extension whose name only looks like a
// filter ("bin", "GOODS-S") is still found.
inline std::string refused_section(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (text.find_first_of("bijdrfu") == 0) {
        const size_t digits = text.find_first_of("bl", 1) == 1 ? 2 : 1;
        const size_t end = std::min(text.find_first_not_of("0123456789", digits), text.size());
        if (end > digits && (end == text.size() || text[end] == ',' || text[end] == ':')) {
            return "CFITSIO takes this section for the layout of a raw binary file; read one "
                   "with numpy.fromfile, and an extension of this name with hdu=";
        }
    }
    text.erase(0, text.find_first_not_of(' '));
    const std::string word = text.substr(0, text.find_first_of(" ,;"));
    // The first character after the word when a space ends it, else 0.
    const size_t after = text.find_first_not_of(' ', word.size());
    const char next = after != std::string::npos && after > word.size() ? text[after] : '\0';
    const auto has = [&word](const char* part) { return word.find(part) != std::string::npos; };
    if (word == "compress") {
        return "a file name does not choose a compression; pass compress= to the writer";
    }
    if (next && word == "col") {
        return "a file name does not choose or compute columns; pass columns= to "
               "torchfits.table.read";
    }
    if (next && word.size() <= 4 && word.rfind("bin", 0) == 0) {
        return "a file name does not make histograms; read the columns with columns= and bin "
               "them with torch.histogramdd";
    }
    if (next && word.rfind("pix", 0) == 0) {
        return "a file name does not compute pixels; read the image, or a cutout with "
               "read_subset, and compute with the tensor";
    }
    if (text.find(';') != std::string::npos) {
        return "a file name does not read an image in a table cell; pass columns= and rows= to "
               "torchfits.table.read";
    }
    if (has("=") || has("<") || has(">") || has("||") || has("&&") || has("[") ||
        (word[0] == '@' && has(".")) || word.rfind("gtifilter(", 0) == 0 ||
        word.rfind("regfilter(", 0) == 0 || (next && std::strchr("=<>|&!+-*/%", next))) {
        return "a file name does not select rows by an expression; pass where= to "
               "torchfits.table.read";
    }
    if (!text.empty() && text.back() == '#') {
        return "a file name does not copy one extension; pass hdu=";
    }
    return "";
}

// Whether CFITSIO takes the text of a [...] section for the section of an image:
// "1:100,1:200", "-*,*". On its first characters alone, so "1:X" and "-X > 3" too.
inline bool is_image_section(const std::string& text) {
    const size_t first = std::min(text.find_first_not_of(' '), text.size());
    const size_t sign = text.find_first_not_of("0123456789", first);
    return sign != std::string::npos && std::strchr(":*-", text[sign]);
}

// Check a name before it is opened: a file on disk, alone or followed by an
// extension, the section of an image, or both, as in `file.fits[SCI,1]` and
// `file.fits[2][1:100,1:200]`. A URL and everything else that CFITSIO's
// extended syntax can ask for throws std::invalid_argument, which names what
// to use instead. Returns where the section of an image begins, or npos.
inline size_t check_open_name(const std::string& name) {
    if (has_url_scheme(name)) refuse_name(name, "a URL is not a local file");
    if (!has_cfitsio_extended_filename_syntax(name)) return std::string::npos;
    const size_t end = name.find_last_not_of(' ');
    const size_t start = final_component_start(name, end);
    size_t at = name.find('[', start);
    if (name.find('[') < start) {
        refuse_name(name, "a [...] section cannot follow a directory with a '[' in its name; "
                          "pass hdu=, or use read_subset for a cutout");
    }
    std::string file = name.substr(0, at);
    file.erase(file.find_last_not_of(' ') + 1);
    if (file.empty() || file.back() == '/') refuse_name(name, "no file name before the '['");
    if (file.back() == ')' && file.find('(') != std::string::npos) {
        refuse_name(name, "a file name does not make a copy; use `torchfits copy`");
    }
    const size_t digits = file.find_last_not_of("0123456789") + 1;
    if (digits > 0 && digits < file.size() && file[digits - 1] == '+') {
        refuse_name(name, "write the extension as [" + file.substr(digits) + "], not as +" +
                              file.substr(digits));
    }
    if (file.size() > 4 && file.compare(file.size() - 4, 4, ".imh") == 0) {
        refuse_name(name, "IRAF images are not read any more; convert it to FITS first");
    }
    for (bool extension = false;; extension = true) {
        const size_t close = name.find(']', at);
        const std::string text = name.substr(at + 1, close - at - 1);
        const bool section = is_image_section(text);
        if (section && text.find_first_not_of("0123456789:*-, ") != std::string::npos) {
            refuse_name(name, "the section of an image is made of numbers, as in "
                              "[1:100,1:200]; pass where= to torchfits.table.read for rows, "
                              "and hdu= for an extension of this name");
        }
        const std::string reason = section ? "" : refused_section(text);
        if (!reason.empty()) refuse_name(name, reason);
        if ((extension && !section) || (section && close != end) ||
            (close != end && name[close + 1] != '[')) {
            refuse_name(name, "a file name takes one extension and one section of an image, as "
                              "in file.fits[2][1:100,1:200]");
        }
        if (section) return at;
        if (close == end) return std::string::npos;
        at = close + 1;
    }
}

// A local name spelled so that CFITSIO's parser takes it for a file, as the
// *_diskfile entry points do: "stdin.fits[1]", "-[1]" and "mem:x.fits[1]"
// stand for a pipe and for memory otherwise.
inline std::string as_file_name(const std::string& name) {
    const size_t i = open_prefix_length(name);
    const bool rooted = i < name.size() && (name[i] == '/' || name[i] == '~');
    return rooted ? name.substr(i) : "./" + name.substr(i);
}

// The local file whose stat identity stands for `path` -- the file CFITSIO
// opens for it, or with `created` the file it creates -- or "" when there is
// none. " f.fits" opens and creates f.fits; "!f.fits" opens "!f.fits" and
// creates f.fits. A URL (any "scheme://") is never opened and has no local
// identity. An extended-syntax name, "f.fits[1]", reads the file before the
// first bracket section that has_cfitsio_extended_filename_syntax() detects.
inline std::string cfitsio_stat_path(const std::string& path, bool created = false) {
    if (has_url_scheme(path)) return std::string();
    const std::string filename =
        path.substr(created ? clobber_prefix_length(path) : open_prefix_length(path));
    if (!has_cfitsio_extended_filename_syntax(filename)) return filename;
    const size_t search_start =
        final_component_start(filename, filename.find_last_not_of(' '));
    return filename.substr(0, filename.find('[', search_start));
}

inline void check_fits_filename_security(const std::string& filename) {
    if (!filename.empty()) {
        // Strip all standard whitespace characters since cfitsio ignores them,
        // and they could be used to bypass prefix/suffix checks.
        size_t first = filename.find_first_not_of(" \t\n\r\v\f");
        size_t last = filename.find_last_not_of(" \t\n\r\v\f");

        if (first != std::string::npos) {
            size_t start_idx = first;

            // Skip more than CFITSIO's own prefix (clobber_prefix_length):
            // any whitespace and any number of '!', so no spelling of the
            // prefix hides a '|' or "sh://" from this deny-list.
            while (start_idx != std::string::npos && filename[start_idx] == '!') {
                start_idx = filename.find_first_not_of(" \t\n\r\v\f", start_idx + 1);
            }

            if (start_idx != std::string::npos) {
                if (filename[start_idx] == '|') {
                    throw std::runtime_error("Security Error: Filenames starting with '|' are not allowed to prevent command execution.");
                }

                // Check for sh:// prefix (case-insensitive; CFITSIO may fold schemes).
                if (start_idx + 5 <= filename.size()) {
                    bool is_sh = true;
                    const char sh[] = {'s', 'h', ':', '/', '/'};
                    for (size_t i = 0; i < 5; ++i) {
                        char c = filename[start_idx + i];
                        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                        if (c != sh[i]) { is_sh = false; break; }
                    }
                    if (is_sh) {
                        throw std::runtime_error("Security Error: Filenames starting with 'sh://' are not allowed to prevent command execution.");
                    }
                }
            }

            if (filename[last] == '|') {
                throw std::runtime_error("Security Error: Filenames ending with '|' are not allowed to prevent command execution.");
            }
        }
    }
}

} // namespace torchfits
