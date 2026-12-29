"""Disks that fail, and clocks that differ. A small library in front of the system says what such a machine would
say."""

import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    shutil.which("cc") is None or sys.platform != "linux", reason="needs a C compiler and Linux"
)

# It stands between a process and the system, and only changes what that says about one file.
SYSTEM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/vfs.h>
#include <time.h>
#include <stdlib.h>
#include <unistd.h>

long file = 0;              /* its inode */
long bad_from = 0, bad_to = 0; /* nobody can read these bytes, neither in a map nor with a read */
long bad_maps = -1;         /* only in so many of the next maps, if this is not negative, and not in any read */
long most = 0;              /* the most bytes for each read */
long kind = 0;              /* the number of its file system, if it is another one than it seems */
long ahead = 0;             /* so many seconds, the clock is ahead of that of the files */
long signals = 0;           /* one of so many reads ends with a signal before it has brought anything */
long maps = 0, reads = 0;   /* how many there were */

#define REAL(name) static __typeof__(name) *real; if (!real) real = dlsym(RTLD_NEXT, #name)

static int is_ours(int fd) {
    struct stat about;
    return file && fd >= 0 && !fstat(fd, &about) && about.st_ino == (ino_t)file;
}

void *mmap(void *at, size_t size, int rights, int flags, int fd, off_t start) {
    REAL(mmap);
    char *map = real(at, size, rights, flags, fd, start);
    if (map == MAP_FAILED || !is_ours(fd)) return map;
    maps++;
    long from = bad_from > start ? (bad_from - start) / 4096 * 4096 : 0, to = bad_to - start;
    if (to > (long)size) to = size;
    if (from >= to || bad_maps == 0) return map;
    if (bad_maps > 0) bad_maps--;
    /* No page of an empty file is there. */
    int empty = memfd_create("empty", 0);
    if (real(map + from, to - from, rights, MAP_SHARED | MAP_FIXED, empty, 0) == MAP_FAILED) abort();
    close(empty);
    return map;
}
void *mmap64(void *at, size_t size, int rights, int flags, int fd, off_t start) {
    return mmap(at, size, rights, flags, fd, start);
}

int fstatfs(int fd, struct statfs *about) {
    REAL(fstatfs);
    int failed = real(fd, about);
    if (kind && is_ours(fd)) about->f_type = kind;
    return failed;
}

int clock_gettime(clockid_t clock, struct timespec *now) {
    REAL(clock_gettime);
    int failed = real(clock, now);
    if (clock == CLOCK_REALTIME || clock == CLOCK_REALTIME_COARSE) now->tv_sec += ahead;
    return failed;
}

/* How many of these bytes a read brings, or -1. */
static ssize_t brings(int fd, size_t size, off_t at) {
    if (!is_ours(fd)) return size;
    reads++;
    if (signals && reads % signals == 0) { errno = EINTR; return -1; }
    if (most && size > (size_t)most) size = most;
    if (bad_maps >= 0 || at >= bad_to || at + (off_t)size <= bad_from) return size;
    if (at < bad_from) return bad_from - at;
    errno = EIO;
    return -1;
}
ssize_t pread64(int fd, void *to, size_t size, off_t at) {
    REAL(pread64);
    ssize_t some = brings(fd, size, at);
    return some < 0 ? some : real(fd, to, some, at);
}
ssize_t pread(int fd, void *to, size_t size, off_t at) { return pread64(fd, to, size, at); }
ssize_t preadv2(int fd, const struct iovec *to, int count, off_t at, int flags) {
    REAL(preadv2);
    ssize_t some = brings(fd, to->iov_len, at);
    struct iovec part = {to->iov_base, some};
    return some < 0 ? some : count == 1 ? real(fd, &part, 1, at, flags) : real(fd, to, count, at, flags);
}
ssize_t preadv64v2(int fd, const struct iovec *to, int count, off_t at, int flags) {
    return preadv2(fd, to, count, at, flags);
}
"""

# What all of the programs below begin with.
START = """
import ctypes, os, re, shutil, sys
import torch
import torchfits
from torchfits import _native

system = ctypes.CDLL(os.environ["LD_PRELOAD"].split()[0])

def set(**numbers):
    for name, number in numbers.items():
        ctypes.c_long.in_dll(system, name).value = number

def get(name):
    return ctypes.c_long.in_dll(system, name).value

def answer(work):
    try:
        return work()
    except (OSError, RuntimeError) as error:
        return str(error)

def is_same(these, those):
    if isinstance(these, dict):
        return these.keys() == those.keys() and all(is_same(these[key], those[key]) for key in these)
    return torch.is_tensor(these) and torch.equal(these, those)

# Small parts of the first and of the second half of each file. Each way opens a file, and then it brings a half of it.
corners = {half: [(i * 7 % 960, i * 13 % 450 + half * 500) for i in range(200)] for half in (0, 1)}
turned = {half: [(y, x) for x, y in corners[half]] for half in corners}
rows = {half: torch.arange(100) * 19 % 2500 + half * 2500 for half in corners}

def by_name(path):
    return lambda half: _native.read_cutouts(path, 0, corners[half], 32, 32)

def reader(path):
    opened = _native.ImageReader(path, 0)
    return lambda half: opened.read_cutouts(corners[half], 32, 32)

def image(path):
    opened = torchfits.open_image(path)
    return lambda half: opened.cutouts(turned[half], 32, 32)

def table_by_name(path):
    return lambda half: _native.Table(path, 1).read(["C3"], rows=rows[half])

def table(path):
    opened = _native.Table(path, 1)
    return lambda half: opened.read(["C3"], rows=rows[half])

def whole(path):
    hdu = int("packed" in path)
    readers = [lambda: _native.Table(path, 1).read()] if "table" in path else [
        lambda: _native.read_image(path, hdu), lambda: torchfits.open_image(path).read()
    ]
    return lambda half: readers[half % len(readers)]()

plain, packed, columns = sys.argv[1:]
is_far = os.stat(plain).st_blksize >= 1 << 20 or "a" in os.environ.get("OLD_SYSTEM", "")
WAYS = [(by_name, plain), (reader, plain), (image, plain), (image, packed), (table_by_name, columns), (table, columns)]
ALL = [(whole, plain), (whole, packed), (whole, columns)]

def files(ways):
    # Each way gets a new file, and what comes from it if all is well.
    set(ahead=10)  # so that files stay open
    paths = [shutil.copy(sample, f"{sample}-{number}") for number, (_, sample) in enumerate(ways)]
    for (way, sample), path in zip(ways, paths):
        about = os.stat(path)
        set(file=about.st_ino, bad_from=0, bad_to=0, bad_maps=-1)
        yield way, path, about.st_size, [way(sample)(half) for half in (0, 1)]
    for path in paths:
        os.remove(path)
"""


@pytest.fixture(scope="module")
def ask(tmp_path_factory):
    """Run a program with three files, and give back what it prints."""
    from torchfits import _native

    folder = tmp_path_factory.mktemp("disks")
    library = str(folder / "system.so")
    subprocess.run(["cc", "-shared", "-fPIC", "-xc", "-o", library, "-", "-ldl"], input=SYSTEM, text=True, check=True)
    paths = [str(folder / name) for name in ("image.fits", "packed.fits", "table.fits")]
    import torch

    numbers = torch.arange(1000 * 1000).reshape(1000, 1000)
    _native.write_file(paths[0], [{"data": numbers.float(), "header": {}}])
    _native.write_file(paths[1], [{"data": (numbers % 251).to(torch.int16), "header": {}}], algorithm="RICE_1")
    _native.write_table(paths[2], {f"C{i}": torch.arange(5000, dtype=torch.int32) + i for i in range(40)})

    def run(program):
        command = [sys.executable, "-c", START + program, *paths]
        environment = os.environ | {"LD_PRELOAD": f"{library} {os.environ.get('LD_PRELOAD', '')}"}
        done = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr
        return done.stdout.splitlines()

    return run


def test_a_page_that_was_lost_once_does_no_harm(ask):
    """The system could not give some pages to one map. The bytes are still in the file, and reads bring them."""
    ask("""
for way, path, size, expected in files(WAYS):
    set(bad_from=size // 2 + 20_000, bad_to=size, bad_maps=1)
    work = way(path)
    for half in (1, 0, 1, 1, 0, 1):
        got = answer(lambda: work(half))
        assert is_same(got, expected[half]), (path, half, got)
    # Not every way maps a file of a server, because it shows only one page at a time.
    assert get("bad_maps") == 0 or is_far, f"{path} was in no map"
""")


def test_a_bad_place_in_a_file_only_concerns_those_who_need_it(ask):
    """An error says at which byte it happened, and what the system says about it."""
    ask("""
for way, path, size, expected in files(WAYS + ALL):
    middle = (size // 2 + 20_000) // 4096 * 4096
    set(bad_from=middle, bad_to=size)
    work = way(path)
    for half in (0, 1, 0, 1, 0):
        got = answer(lambda: work(half))
        if half == 0 and way is not whole:
            assert is_same(got, expected[0]), (path, got)
        else:
            assert isinstance(got, str) and "Input/output error" in got, (path, got)
            byte = int(re.search(r"reading byte ([0-9]+)", got)[1])
            assert middle <= byte < size, (path, got)
    set(bad_from=0, bad_to=0)
    got = answer(lambda: work(1))
    assert is_same(got, expected[1]), (path, got)
""")


def test_short_reads_and_signals_change_nothing(ask):
    """Not even if each read brings a single byte, which takes a while, so those files are small."""
    ask("""
def check(ways, most, signals):
    for way, path, size, expected in files(ways):
        set(most=most, signals=signals, reads=0)
        work = way(path)
        for half in (0, 1):
            _native.forget_all_files()
            got = answer(lambda: work(half))
            assert is_same(got, expected[half]), (path, half, got)
        assert get("reads") > (size if most == 1 else 1), path
        set(most=0, signals=0)

for most, signals in ((1001, 0), (0, 3), (301, 2)):
    check(WAYS + ALL, most, signals)

small = [f"{path}-small" for path in (plain, packed, columns)]
numbers = torch.arange(1200, dtype=torch.int16).reshape(30, 40)
_native.write_file(small[0], [{"data": numbers, "header": {}}])
_native.write_file(small[1], [{"data": numbers, "header": {}}], algorithm="RICE_1")
_native.write_table(small[2], {"C": numbers})
check([(whole, path) for path in small], 1, 0)
""")


def test_files_of_a_server_stay_open_when_they_have_been_left_alone_for_a_minute(ask):
    """The times of a file come from the clock of the server, which can be some seconds behind ours."""
    ask("""
NFS = 0x6969
new = shutil.copy(plain, plain + "-new")
set(file=os.stat(new).st_ino, kind=NFS)
for ahead, stays in ((0, 0), (20, 0), (40, 0), (70, 1)):
    set(ahead=ahead)
    _native.read_num_hdus(new)
    assert _native.open_files() == stays, ahead
""")
