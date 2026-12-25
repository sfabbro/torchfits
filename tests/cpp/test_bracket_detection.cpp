// Standalone self-check for the rules of file names in security.h: which names
// end in a [...] section, and which of these are opened.
// No test framework needed: header-only, plain checks.
//
// Failures are counted and reported by a `check()` helper rather than written
// as `assert(...)`. Under -DNDEBUG every assert() compiles to nothing, so an
// assert-based self-check prints "all checks passed" and exits 0 having
// verified nothing at all; the count is a real runtime value and cannot be
// compiled away. tests/test_native_tree.py compiles and runs this file, so the
// "all checks passed" line and the exit status are the contract it asserts on.
//
// Run:
//   clang++ -std=c++17 -I src/torchfits/cpp_src tests/cpp/test_bracket_detection.cpp \
//       -o /tmp/test_bracket_detection && /tmp/test_bracket_detection
#include <cstdio>
#include <string>

#include "security.h"

using torchfits::as_file_name;
using torchfits::check_open_name;
using torchfits::has_cfitsio_extended_filename_syntax;
using torchfits::needs_literal_disk_name;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "  ok  " : " FAIL ", what);
    if (!ok) ++failures;
}

// `before`: the part of the name in front of the section of an image, or all of it.
void check_opens(const std::string& name, const std::string& before) {
    size_t section = 0;
    try {
        section = check_open_name(name);
    } catch (const std::invalid_argument& exc) {
        check(false, exc.what());
        return;
    }
    check(name.substr(0, section) == before, name.c_str());
}

void check_refused(const std::string& name, const std::string& hint) {
    try {
        check_open_name(name);
        check(false, (name + " should be refused").c_str());
    } catch (const std::invalid_argument& exc) {
        const std::string message = exc.what();
        check(message.rfind("'" + name + "': ", 0) == 0 &&
                  message.find(hint) != std::string::npos,
              message.c_str());
    }
}

}  // namespace

int main() {
    // CFITSIO extended filename syntax: bracket section terminates the path.
    check(has_cfitsio_extended_filename_syntax("file.fits[1]"), "file.fits[1]");
    check(has_cfitsio_extended_filename_syntax("file.fits[1:10,1:10]"),
          "file.fits[1:10,1:10]");
    check(has_cfitsio_extended_filename_syntax("/data/obs/file.fits[1]"),
          "absolute path with a trailing section");
    check(has_cfitsio_extended_filename_syntax("file.fits[1][1:10,1:10]"),
          "two stacked sections");

    // False positives from a naive find('[') != npos check: literal '[' in a
    // directory component, not a trailing CFITSIO section.
    check(!has_cfitsio_extended_filename_syntax("/home/user/[data]/file.fits"),
          "'[' inside a directory component is not a section");
    check(!has_cfitsio_extended_filename_syntax("/home/user/[data]/file.fits]"),
          "unbalanced bracket in a directory component is not a section");

    // No brackets at all.
    check(!has_cfitsio_extended_filename_syntax("/data/obs/file.fits"),
          "plain path");
    check(!has_cfitsio_extended_filename_syntax(""), "empty path");

    // Names a create takes literally (fits_create_diskfile): CFITSIO's own
    // parser reads a '[' anywhere as a filter and a '(' as a template.
    check(needs_literal_disk_name("/data/[br]/a.fits"), "'[' in a directory");
    check(needs_literal_disk_name("/data/run (1)/a.fits"), "'(' in a directory");
    check(needs_literal_disk_name("image (1).fits"), "'(' in a file name");
    check(!needs_literal_disk_name("/data/obs/file.fits"), "plain path: parsed");
    check(!needs_literal_disk_name("/data/run (1)/a.fits[1]"),
          "a trailing section: parsed");
    check(!needs_literal_disk_name("https://host/a(1).fits"), "a URL: parsed");

    // Plain names, extensions, and the sections of images.
    check_opens("a.fits", "a.fits");
    check_opens("/data/[br]/a(1).fits", "/data/[br]/a(1).fits");
    check_opens("a.fits+2", "a.fits+2");
    check_opens("a.fits[2]", "a.fits[2]");
    check_opens("a.fits[SCI,1]", "a.fits[SCI,1]");
    check_opens("a.fits[]", "a.fits[]");
    check_opens("run (1)/a (1).fits[ Rate Table, 1, b]", "run (1)/a (1).fits[ Rate Table, 1, b]");
    check_opens("a.fits[1:9,2:3]", "a.fits");
    check_opens("a.fits[-*,*:2] ", "a.fits");
    check_opens("a.fits[SCI][1:9,2:3]", "a.fits[SCI]");
    // Extensions whose names look like a filter.
    for (const char* name : {"a.fits[bin]", "a.fits[col]", "a.fits[pix]", "a.fits[binned x]",
                             "a.fits[GOODS-S]", "a.fits[background]", "a.fits[compressed]"}) {
        check_opens(name, name);
    }

    check_refused("http://host/a.fits", "not a local file");
    check_refused("mem://a.fits[1]", "not a local file");
    check_refused("a.fits[X > 3]", "where=");
    check_refused("a.fits[X==3]", "where=");
    check_refused("a.fits[1][X/2 > 3]", "where=");
    check_refused("a.fits[1][-X > 3]", "where=");
    check_refused("a.fits[1:X]", "where=");
    check_refused("a.fits[gtifilter()]", "where=");
    check_refused("a.fits[@rows.txt]", "where=");
    check_refused("a.fits[1][col X;Y]", "columns=");
    check_refused("a.fits[bin X,Y]", "histogramdd");
    check_refused("a.fits[BINR X]", "histogramdd");
    check_refused("a.fits[pixr1 X]", "read_subset");
    check_refused("a.fits[compress R]", "compress=");
    check_refused("a.fits[CAT;X(3)]", "rows=");
    check_refused("a.fits[1#]", "hdu=");
    check_refused("a.fits[b512,512]", "hdu=");
    check_refused("a.fits[R1]", "hdu=");
    check_refused("a.fits(copy.fits)[1]", "torchfits copy");
    check_refused("a.fits+2[1:9,2:3]", "[2]");
    check_refused("a.imh[0]", "IRAF");
    check_refused("/data/[br]/a.fits[1]", "hdu=");
    check_refused("a.fits[1:9,2:3][1]", "one extension and one section");
    check_refused("a.fits[1][2]", "one extension and one section");
    check_refused("[1]", "no file name");

    // Names of CFITSIO's drivers for standard input and memory are files.
    check(as_file_name("stdin.fits[1]") == "./stdin.fits[1]", "stdin.fits[1]");
    check(as_file_name(" -[1]") == "./-[1]", "-[1]");
    check(as_file_name("mem:x.fits[1]") == "./mem:x.fits[1]", "mem:x.fits[1]");
    check(as_file_name("/d/a.fits[1]") == "/d/a.fits[1]", "an absolute path");

    if (failures == 0) {
        std::printf("test_bracket_detection: all checks passed\n");
        return 0;
    }
    std::printf("test_bracket_detection: FAILURES: %d\n", failures);
    return 1;
}
