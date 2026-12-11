#pragma once

#include <string>
#include <stdexcept>

namespace torchfits {

// Detect whether `filename` carries a CFITSIO extended filename syntax
// section, e.g. "file.fits[1]" or "file.fits[1:10,1:10]". torchfits treats
// bracket syntax as a filter only when it terminates the final path component,
// so a literal '[' in a directory component, e.g. "/home/user/[data]/file.fits",
// is part of the name. Require the string to end in ']' *and* contain a '['
// after the last '/' before treating it as an extended filename section.
// CFITSIO's own parser does read the first '[' anywhere as a filter, so names
// this rejects must reach CFITSIO through the *_diskfile entry points (see
// needs_literal_disk_name).
// Trailing whitespace after the ']' is ignored, as CFITSIO ignores it
// ("f.fits[1] " opens HDU 1 of f.fits).
inline bool has_cfitsio_extended_filename_syntax(const std::string& filename) {
    const size_t end = filename.find_last_not_of(" \t\n\r\v\f");
    if (end == std::string::npos || filename[end] != ']') return false;
    const size_t last_slash = filename.find_last_of('/', end);
    const size_t search_start = (last_slash == std::string::npos) ? 0 : last_slash + 1;
    return filename.find('[', search_start) < end;
}

// True when `filename` starts with a URL scheme ("file://", "https://",
// "compress://"...), after CFITSIO's leading spaces and '!' clobber marks.
// A "://" anywhere else -- "/data/http://x.fits", which the kernel reads
// through a directory named "http:" -- is part of a local path.
inline bool has_url_scheme(const std::string& filename) {
    size_t i = 0;
    while (i < filename.size() && (filename[i] == ' ' || filename[i] == '!')) ++i;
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
// CFITSIO's parser would take as one ("Name of urltype is too long").
inline bool needs_literal_disk_name(const std::string& filename) {
    return !has_url_scheme(filename) && !has_cfitsio_extended_filename_syntax(filename) &&
           (filename.find('[') != std::string::npos ||
            filename.find("://") != std::string::npos);
}

// Length of CFITSIO's clobber prefix of `filename`: leading whitespace and
// '!' marks, with whitespace between them ("! !f.fits" -> 3). CFITSIO skips
// it, so it is not part of the file's name.
inline size_t clobber_prefix_length(const std::string& filename) {
    static constexpr const char* kSpace = " \t\n\r\v\f";
    size_t i = filename.find_first_not_of(kSpace);
    while (i != std::string::npos && filename[i] == '!') {
        i = filename.find_first_not_of(kSpace, i + 1);
    }
    return i == std::string::npos ? filename.size() : i;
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

// The local file whose stat identity stands for `filename`, or "" when there
// is none. A URL (any "scheme://") is fetched by a CFITSIO driver and has no
// local identity. An extended-syntax name -- "f.fits[1]", or with an output
// name, "f.fits(out.fits)[1]" -- reads the base file before the first bracket
// section that has_cfitsio_extended_filename_syntax() detects. A clobber
// prefix ("!", leading spaces) is not part of the name.
inline std::string cfitsio_stat_path(const std::string& path) {
    // "!f.fits" and " f.fits" create or open f.fits.
    const std::string filename = path.substr(clobber_prefix_length(path));
    if (has_url_scheme(filename)) return std::string();
    if (!has_cfitsio_extended_filename_syntax(filename)) return filename;
    const size_t last_slash = filename.find_last_of('/');
    const size_t search_start = (last_slash == std::string::npos) ? 0 : last_slash + 1;
    std::string root = filename.substr(0, filename.find('[', search_start));
    if (!root.empty() && root.back() == ')') {
        const size_t open = root.rfind('(');
        if (open != std::string::npos && open >= search_start) root.resize(open);
    }
    return root;
}

inline void check_fits_filename_security(const std::string& filename) {
    if (!filename.empty()) {
        // Strip all standard whitespace characters since cfitsio ignores them,
        // and they could be used to bypass prefix/suffix checks.
        size_t first = filename.find_first_not_of(" \t\n\r\v\f");
        size_t last = filename.find_last_not_of(" \t\n\r\v\f");

        if (first != std::string::npos) {
            size_t start_idx = first;

            // Allow multiple leading '!' because CFITSIO uses them for forced overwrite,
            // and skip whitespace between '!' if any.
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
