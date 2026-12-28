"""Disks that fail for a moment. An error of the system is not the end of a file, and nobody remembers it."""

import os
import subprocess
import sys

import pytest

# A library that comes before the one of the system. Reads of a file with this name fail from some byte on.
SHIM = """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

long long fail_from = LLONG_MAX;

static int fails(int file, long long at, size_t count) {
    char link[64], name[4096];
    if (at + (long long)count <= fail_from) return 0;
    snprintf(link, sizeof link, "/proc/self/fd/%d", file);
    ssize_t size = readlink(link, name, sizeof name - 1);
    name[size < 0 ? 0 : size] = 0;
    return strstr(name, "failing.fits") != NULL;
}

#define READ(name, type, count_type, size) \\
ssize_t name(int file, type to, count_type count, off_t at) { \\
    static ssize_t (*real)(int, type, count_type, off_t); \\
    if (!real) real = dlsym(RTLD_NEXT, #name); \\
    if (fails(file, at, size)) { errno = EIO; return -1; } \\
    return real(file, to, count, at); \\
}
READ(pread, void *, size_t, count)
READ(pread64, void *, size_t, count)
READ(preadv, const struct iovec *, int, to[0].iov_len)
READ(preadv64, const struct iovec *, int, to[0].iov_len)

ssize_t read(int file, void *to, size_t count) {
    static ssize_t (*real)(int, void *, size_t);
    if (!real) real = dlsym(RTLD_NEXT, "read");
    if (fail_from != LLONG_MAX && fails(file, lseek(file, 0, SEEK_CUR), count)) { errno = EIO; return -1; }
    return real(file, to, count);
}
"""

PROGRAM = """
import ctypes, gzip, os, sys
import numpy as np
from torchfits import _native

fail_from = ctypes.c_longlong.in_dll(ctypes.CDLL(None), "fail_from")
NEVER = fail_from.value
_native.set_library("numpy")


def card(text):
    return text.ljust(80).encode()


def hdu(first, name, pixels, comments=0):
    sides = [f"NAXIS{axis}  = {side:20}" for axis, side in enumerate(reversed(pixels.shape), 1)]
    cards = [first, "BITPIX  = 16", f"NAXIS   = {pixels.ndim}", *sides, f"EXTNAME = '{name}'"]
    header = b"".join(map(card, [*cards, *["COMMENT"] * comments, "END"]))
    data = pixels.astype(">i2").tobytes()
    return header.ljust(-(-len(header) // 2880) * 2880) + data.ljust(-(-len(data) // 2880) * 2880, b"\\0")


# One row with an array, and so many bytes before that. Only a look into the file tells where the next HDU begins.
def table(gap):
    cards = ["XTENSION= 'BINTABLE'", "BITPIX  = 8", "NAXIS   = 2", "NAXIS1  = 8", "NAXIS2  = 1", f"PCOUNT  = {gap + 4}"]
    cards += ["GCOUNT  = 1", "TFIELDS = 1", "TFORM1  = '1PB(4)'", f"THEAP   = {8 + gap}", "END"]
    data = np.array([4, 0], ">i4").tobytes() + bytes(gap) + b"abcd"
    return b"".join(map(card, cards)).ljust(2880) + data.ljust(-(-len(data) // 2880) * 2880, b"\\0")


path = sys.argv[1]
images = [np.arange(12 * i).reshape(3, 4 * i) for i in range(5)]
first = "SIMPLE  =                    T"
other = "XTENSION= 'IMAGE   '"
file = hdu(first, "", images[0]) + b"".join(hdu(other, f"E{i}", images[i], 50 * i) for i in range(1, 5))
file += table(5000) + hdu(other, "behind a gap", images[1])
if path.endswith(".gz"):
    file = gzip.compress(file, 0)
with open(path, "wb") as out:
    out.write(file)

Header, Card = type("Header", (dict,), {}), type("Card", (tuple,), {})
questions = {
    "count": lambda: _native.read_num_hdus(path),
    "find": lambda: _native.find_hdu(path, "e4"),
    "none": lambda: _native.find_hdu(path, "nothing"),
    "first": lambda: _native.first_with_data(path),
    "shape": lambda: _native.read_shape(path, 4),
    "named": lambda: _native.read_shape(path, "E3"),
    "image": lambda: _native.read_image(path, 2).tolist(),
    "last": lambda: _native.read_image(path, "E4").tolist(),
    "section": lambda: _native.read_image(f"{path}[E3][2:3,1:2]", 0).tolist(),
    "headers": lambda: len(_native.read_headers(path, Header, Card)),
    "places": lambda: len(_native.read_places(path)),
    "file": lambda: _native.FitsFile(path).num_hdus(),
}


def answer(question):
    try:
        return questions[question]()
    except (RuntimeError, OSError) as error:
        return error


right = {question: answer(question) for question in questions}
assert "illegal HDU number" in str(right["none"]), right["none"]
assert not [answer for question, answer in right.items() if isinstance(answer, Exception) and question != "none"], right
assert right["count"] == right["headers"] == 7, right
failed = dict.fromkeys(questions, 0)
places = [0, 1, 5000, *range(0, len(file), 2880)]
for start in places:
    for question in questions:
        _native.forget_all_files()
        fail_from.value = start
        found = answer(question)
        fail_from.value = NEVER
        if str(found) != str(right[question]):
            assert "Input/output error" in str(found), (start, question, found)
            failed[question] += 1
        assert str(answer(question)) == str(right[question]), (start, question)
        assert str(answer("count")) == str(right["count"]), (start, question)
assert min(failed.values()) > 0, failed
"""


@pytest.fixture(scope="module")
def shim(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shim")
    (folder / "shim.c").write_text(SHIM)
    command = ["cc", "-shared", "-fPIC", "-O1", "-o", folder / "shim.so", folder / "shim.c", "-ldl"]
    subprocess.run(command, check=True)
    return folder / "shim.so"


@pytest.mark.skipif(sys.platform != "linux", reason="other systems have other ways to put a library first")
@pytest.mark.parametrize("name", ["failing.fits", f"{'long' * 20}-failing.fits", "failing.fits.gz"])
def test_an_answer_is_right_or_has_the_error_of_the_system(shim, tmp_path, name):
    command = [sys.executable, "-P", "-c", PROGRAM, tmp_path / name]
    done = subprocess.run(
        command, env={**os.environ, "LD_PRELOAD": str(shim)}, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
