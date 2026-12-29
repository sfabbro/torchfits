"""File systems that cannot do what others can: exchange two names, give a file a second one, share blocks, take room
ahead, or lock a part of a file, servers that copy only some bytes at once, overlays, which do not know what is in
memory, servers with CephFS, which are like all of that in some way, and a Linux whose files get their times in steps.
All changes give the same files there, and all reads the same values."""

import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import test_changes
from torchfits import _native

pytestmark = pytest.mark.skipif(
    shutil.which("cc") is None or sys.platform != "linux", reason="needs a C compiler and Linux"
)

SYSTEM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/uio.h>
#include <sys/vfs.h>
#include <time.h>
#include <unistd.h>

#define REAL(name) static __typeof__(name) *real; if (!real) real = dlsym(RTLD_NEXT, #name)

/* The letters in OLD_SYSTEM say what this system lacks. `asked` counts how often somebody has asked for any of it, and
   `past_memory` how often somebody has read or written past the page cache. */
long asked = 0, past_memory = 0;
static int lacks(char what) {
    static const char *all;
    if (!all) all = getenv("OLD_SYSTEM") ? getenv("OLD_SYSTEM") : "";
    for (const char *one = all; *one; one++) if (*one == what) return ++asked;
    return 0;
}

/* With t, files get their times from a clock that goes on in steps of 4 ms, as before Linux 6.13. */
#define STEP 4000000

/* With a, servers with CephFS have all files that would be on the same disk as TMPDIR: the list of all mounts says so
   about this device. They like requests of 4 MB, cannot take room ahead or exchange two names, and answer no question
   about the memory without waiting. */
#define FAR makedev(0, 4242)
static int is_there(dev_t device) {
    static dev_t disk;
    REAL(syscall);
    struct stat about;
    if (!disk && !real(SYS_newfstatat, AT_FDCWD, getenv("TMPDIR"), &about, 0)) disk = about.st_dev;
    return device == disk && lacks('a');
}

/* Nor do they say that a file ends within what a queue has read. The rest of the memory is 0 then. */
static struct note { long queue; struct iocb read; } notes[1 << 12];
static int is_taken;
/* What is noted about a read that is on its way, or a free place, for no queue. */
static struct note *note_of(long queue, unsigned long number) {
    for (struct note *one = notes; one < notes + (1 << 12); one++) {
        if (one->queue == queue && (!queue || one->read.aio_data == number)) return one;
    }
    abort();
}
static void change_notes(long queue, long count, struct iocb **sent, struct io_event *events) {
    while (__sync_lock_test_and_set(&is_taken, 1)) usleep(1);
    for (long i = 0; i < count; i++) {
        struct note *one = note_of(events || queue < 0 ? labs(queue) : 0, events ? events[i].data : sent[i]->aio_data);
        if (events && one->read.aio_lio_opcode == IOCB_CMD_PREAD && events[i].res >= 0) {
            long size = one->read.aio_nbytes, came = events[i].res;
            memset((char *)one->read.aio_buf + came, 0, size - came);
            events[i].res = size;
        }
        if (events || queue < 0) one->queue = 0;
        else one->queue = queue, one->read = *sent[i];
    }
    __sync_lock_release(&is_taken);
}

long syscall(long number, ...) {
    REAL(syscall);
    va_list list;
    va_start(list, number);
    long a[6];
    for (int i = 0; i < 6; i++) a[i] = va_arg(list, long);
    va_end(list);
    if (number == SYS_renameat2 && (lacks('r') || lacks('a'))) return errno = EINVAL, -1;
    if (number == SYS_io_setup && lacks('q')) return errno = ENOSYS, -1;
    struct iocb **sent = (struct iocb **)a[2];
    if (number == SYS_io_submit && lacks('a')) change_notes(a[0], a[1], sent, 0);
    /* With o, no file has pages in memory, as on the overlay of a container (cachestat). */
    if (number == 451 && lacks('o')) return memset((void *)a[2], 0, 40), 0;
    if (number == SYS_io_submit) past_memory++;
    if (number == SYS_io_submit && lacks('s')) usleep(30000); /* The page cache is quicker then. */
    long done = real(number, a[0], a[1], a[2], a[3], a[4], a[5]);
    if (number == SYS_io_submit && lacks('a')) {
        long first = done < 0 ? 0 : done;
        change_notes(-a[0], a[1] - first, sent + first, 0);
    }
    if (number == SYS_io_getevents && lacks('a')) change_notes(a[0], done, 0, (struct io_event *)a[3]);
    if (number == SYS_fstat && !done) {
        struct stat *about = (struct stat *)a[1];
        if (is_there(about->st_dev)) about->st_dev = FAR, about->st_blksize = 4 << 20;
        if (!lacks('t')) return done;
        about->st_mtim.tv_nsec -= about->st_mtim.tv_nsec % STEP;
        about->st_ctim.tv_nsec -= about->st_ctim.tv_nsec % STEP;
    }
    return done;
}

/* Whoever reads or writes there waits for a write that is under way. */
static void lock(int file, int kind) {
    static __typeof__(fcntl) *fcntl_there;
    static __typeof__(syscall) *syscall_there;
    if (!fcntl_there) fcntl_there = dlsym(RTLD_NEXT, "fcntl"), syscall_there = dlsym(RTLD_NEXT, "syscall");
    struct flock lock = {.l_type = kind, .l_whence = SEEK_SET, .l_start = 1L << 62, .l_len = 1};
    struct stat about;
    int before = errno;
    if (lacks('a') && !syscall_there(SYS_fstat, file, &about) && is_there(about.st_dev))
        fcntl_there(file, F_OFD_SETLKW, &lock);
    errno = before;
}
ssize_t pread64(int file, void *to, size_t size, off_t at) {
    REAL(pread64);
    lock(file, F_RDLCK);
    ssize_t done = real(file, to, size, at);
    return lock(file, F_UNLCK), done;
}
ssize_t pwrite64(int file, const void *from, size_t size, off_t at) {
    REAL(pwrite64);
    lock(file, F_WRLCK);
    ssize_t done = real(file, from, size, at);
    return lock(file, F_UNLCK), done;
}

int statx(int from, const char *path, int flags, unsigned mask, struct statx *about) {
    REAL(statx);
    int failed = real(from, path, flags, mask, about);
    if (!failed && is_there(makedev(about->stx_dev_major, about->stx_dev_minor))) {
        about->stx_dev_major = major(FAR), about->stx_dev_minor = minor(FAR), about->stx_blksize = 4 << 20;
    }
    if (!failed && lacks('t')) {
        about->stx_mtime.tv_nsec -= about->stx_mtime.tv_nsec % STEP;
        about->stx_ctime.tv_nsec -= about->stx_ctime.tv_nsec % STEP;
        about->stx_btime.tv_nsec -= about->stx_btime.tv_nsec % STEP;
    }
    return failed;
}

int clock_gettime(clockid_t clock, struct timespec *time) {
    REAL(clock_gettime);
    int failed = real(clock, time);
    if (!failed && clock == CLOCK_REALTIME_COARSE && lacks('t')) time->tv_nsec -= time->tv_nsec % STEP;
    return failed;
}

int open64(const char *path, int flags, ...) {
    REAL(open64);
    va_list list;
    va_start(list, flags);
    int mode = va_arg(list, int);
    va_end(list);
    if (!strcmp(path, "/proc/sys/kernel/osrelease") && lacks('t')) path = getenv("OLD_RELEASE");
    if (!strcmp(path, "/proc/self/mountinfo") && lacks('a')) path = getenv("OLD_MOUNTS");
    return real(path, flags, mode);
}

int linkat(int from, const char *a, int to, const char *b, int flags) {
    REAL(linkat);
    return lacks('l') ? (errno = EPERM, -1) : real(from, a, to, b, flags);
}
int link(const char *a, const char *b) { return linkat(AT_FDCWD, a, AT_FDCWD, b, 0); }

int fallocate(int fd, int mode, off_t at, off_t size) {
    REAL(fallocate);
    return lacks('f') || lacks('a') ? (errno = EOPNOTSUPP, -1) : real(fd, mode, at, size);
}
int fallocate64(int fd, int mode, off_t at, off_t size) { return fallocate(fd, mode, at, size); }

ssize_t preadv2(int fd, const struct iovec *parts, int count, off_t at, int flags) {
    REAL(preadv2);
    return lacks('p') || (flags && lacks('a')) ? (errno = EOPNOTSUPP, -1) : real(fd, parts, count, at, flags);
}
ssize_t preadv64v2(int fd, const struct iovec *parts, int count, off_t at, int flags) {
    return preadv2(fd, parts, count, at, flags);
}

/* With c, a server copies 5000 bytes, and then none. */
ssize_t copy_file_range(int from, off_t *start, int to, off_t *place, size_t size, unsigned flags) {
    REAL(copy_file_range);
    static long turn = 0;
    if (lacks('c')) {
        if (turn++ % 3 == 2) return errno = EXDEV, -1;
        if (size > 5000) size = 5000;
    }
    return real(from, start, to, place, size, flags);
}

/* With k, a handle cannot have a lock on a part of a file (F_OFD_GETLK and the two behind it). */
int fcntl(int fd, int what, ...) {
    REAL(fcntl);
    va_list list;
    va_start(list, what);
    void *more = va_arg(list, void *);
    va_end(list);
    if (what >= F_OFD_GETLK && what <= F_OFD_SETLKW && lacks('k')) return errno = EINVAL, -1;
    return real(fd, what, more);
}
int fcntl64(int fd, int what, ...) {
    va_list list;
    va_start(list, what);
    void *more = va_arg(list, void *);
    va_end(list);
    return fcntl(fd, what, more);
}

/* With n, all files are on a server (NFS), and with o, on an overlay. */
int fstatfs(int fd, struct statfs *about) {
    REAL(fstatfs);
    int failed = real(fd, about);
    if (lacks('n')) about->f_type = 0x6969;
    if (lacks('o')) about->f_type = 0x794c7630;
    if (lacks('a')) about->f_type = 0x00c36400;
    return failed;
}
int fstatfs64(int fd, struct statfs64 *about) { return fstatfs(fd, (struct statfs *)about); }
"""


def all_changes(folder):
    """What the files have after each change, for every kind of file, and what else gets a name."""
    path, found = folder / "a.fits", {}

    def note(name, file):
        found[name] = hashlib.sha256(test_changes.without_sums(file)).hexdigest()

    for kind in test_changes.KINDS:
        for is_atomic in (False, True):
            for name, change in test_changes.changes(kind).items():
                if is_atomic and name == "pixels":
                    continue
                before, new = test_changes.make(path, kind)
                change(str(path), new, **({"atomic": True} if is_atomic else {}))
                note(f"{kind}, {name}, {is_atomic}", path.read_bytes())
    # Large files take other ways.
    large = np.arange(3_000_000, dtype="i4").reshape(1000, 3000)
    _native.write_file(str(path), [{"data": large}, {"_raw_data": {"N": large[0]}}], replace=True, lasts=True)
    note("large", path.read_bytes())
    _native.assemble_file(str(folder / "parts"), [b"start", (str(path), 5, None), (str(path), 0, 9_000_000)])
    note("parts", (folder / "parts").read_bytes())
    _native.append_rows(str(path), 1, {"N": large[1]}, atomic=True)
    note("a copy that becomes the file", path.read_bytes())
    (folder / "parts").unlink()

    draft, target = folder / "draft", folder / "target"
    things = {"nothing": None, "a file": lambda: target.write_text("old"), "a folder": target.mkdir}
    things |= {"a pipe": lambda: os.mkfifo(target)}
    for (thing, make), replace, lasts in itertools.product(things.items(), (False, True), (False, True)):
        draft.write_text("new")
        if make:
            make()
        try:
            _native.publish_file(draft, target, replace=replace, lasts=lasts)
            error = None
        except OSError as caught:
            error = f"{type(caught).__name__} {Path(caught.filename).name}"
        content = target.read_text() if target.is_file() else [target.is_dir(), target.is_fifo()]
        found[f"{thing}, {replace}, {lasts}"] = [error, content, draft.exists()]
        draft.unlink(missing_ok=True)
        if target.is_dir():
            target.rmdir()
        else:
            target.unlink()
    assert sorted(os.listdir(folder)) == ["a.fits"], "something is left"
    return found


@pytest.fixture(scope="module")
def shim(tmp_path_factory):
    folder = tmp_path_factory.mktemp("system")
    (folder / "system.c").write_text(SYSTEM)
    flags = ["-Wall", "-Werror", "-O1", "-shared", "-fPIC"]
    subprocess.run(["cc", *flags, "-o", folder / "system.so", folder / "system.c", "-ldl"], check=True)
    (folder / "osrelease").write_text("5.14.0-611.el9.x86_64\n")
    there = "4242 1 0:4242 / /there rw - ceph 10.0.0.1:6789:/ rw,name=user\n"
    (folder / "mounts").write_text(Path("/proc/self/mountinfo").read_text() + there)
    return folder / "system.so"


def on(system, shim, folders=()):
    """What a program needs to know so that it finds itself on a system that lacks these things."""
    files = {"OLD_RELEASE": str(shim.with_name("osrelease")), "OLD_MOUNTS": str(shim.with_name("mounts"))}
    environment = os.environ | files | {"LD_PRELOAD": str(shim), "OLD_SYSTEM": system}
    return environment | {"PYTHONPATH": os.pathsep.join([*folders, *sys.path]), "TMPDIR": str(shim.parent)}


@pytest.fixture(scope="module")
def expected(tmp_path_factory):
    found = all_changes(tmp_path_factory.mktemp("new"))
    for thing in ("nothing", "a file"):
        assert found[f"{thing}, True, True"] == [None, "new", False]
    assert found["a file, False, False"] == ["FileExistsError target", "old", True]
    assert found["a folder, True, False"] == ["IsADirectoryError target", [True, False], True]
    assert found["a pipe, True, False"] == ["OSError target", [False, True], True]
    return found


@pytest.mark.parametrize("lacking", ["r", "rl", "f", "k", "c", "cn", "qpf", "rlfcnqpk", "at"])
def test_an_old_system_gives_the_same_files(tmp_path, shim, expected, lacking):
    code = "import ctypes, json, pathlib, sys, test_old_systems as tests\n"
    code += "found = tests.all_changes(pathlib.Path(sys.argv[1]))\n"
    code += "print(json.dumps([found, ctypes.c_long.in_dll(ctypes.CDLL(sys.argv[2]), 'asked').value]))"
    environment = on(lacking, shim, [str(Path(__file__).parent)])
    (tmp_path / "files").mkdir()
    program = [sys.executable, "-W", "ignore", "-c", code, tmp_path / "files", shim]
    done = subprocess.run(program, env=environment, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    found, asked = json.loads(done.stdout)
    assert asked or lacking == "c", "nobody has asked for what this system lacks"
    different = [name for name in expected if found.get(name) != expected[name]]
    assert not different, (different, [found.get(name) for name in different][:3])


def test_one_change_at_a_time_on_an_old_system(tmp_path, shim):
    """Where nobody can lock a part of a file, all of it is locked."""
    path = tmp_path / "a.fits"
    _native.write_table(str(path), {"N": np.arange(3)})
    code = "import sys\nimport numpy as np\nfrom torchfits import _native\n"
    code += "_native.append_rows(sys.argv[1], 1, {'N': np.arange(1)})"
    program = [sys.executable, "-W", "ignore", "-P", "-c", code, path]
    with open(path, "rb") as file:
        test_changes.fcntl.flock(file, test_changes.fcntl.LOCK_EX)
        with subprocess.Popen(program, env=on("k", shim), stderr=subprocess.PIPE, text=True) as other:
            with pytest.raises(subprocess.TimeoutExpired):
                other.wait(1)
            assert _native.Table(str(path), 1).num_rows == 3
            test_changes.fcntl.flock(file, test_changes.fcntl.LOCK_UN)
            assert other.wait(60) == 0, other.stderr.read()
    assert _native.Table(str(path), 1).num_rows == 4


@pytest.mark.parametrize("lacking", ["s", "n", "qpn", "op"])
def test_an_old_system_reads_the_same(tmp_path, shim, lacking):
    """The tests of files that the page cache does not have, without a queue for reads, or with one that is slow."""
    done = run_tests(tmp_path, on(lacking, shim), "test_cold_files.py", COLD)
    assert "skipped" not in done.stdout, done.stdout


COLD = "tables or GZIP_2 and f4 or without and (i2 or f4)"


def run_tests(folder, environment, file, names):
    """Run some tests of another file, whose own files are in this folder."""
    here = Path(__file__).parent
    program = [sys.executable, "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "pythonpath="]
    program += [f"--basetemp={folder / 'files'}", "-k", names or "test", here / file]
    done = subprocess.run(program, env=environment, capture_output=True, text=True, timeout=1800, cwd=here.parent)
    assert done.returncode == 0, done.stdout + done.stderr
    return done


@pytest.mark.parametrize(
    "tests",
    [
        "test_changing_files.py and (over or name)",
        "test_changing_files.py and not (over or name)",
        "test_open_images.py",
        "test_image_headers.py",
        "test_open_files.py",
        "test_core.py and (follows or changes or move or kind)",
    ],
)
def test_files_whose_times_go_on_in_steps(tmp_path, shim, tests):
    """Two changes can give a file the same times there."""
    file, _, names = tests.partition(" and ")
    run_tests(tmp_path, on("t", shim), file, names)


@pytest.mark.parametrize(
    "tests",
    [
        "test_changing_files.py and (over or name)",
        "test_changing_files.py and not (over or name)",
        "test_changes.py",
        "test_disks.py",
        "test_open_images.py",
        "test_open_files.py",
        f"test_cold_files.py and ({COLD})",
    ],
)
def test_files_of_servers(tmp_path, shim, tests):
    """Those with CephFS, as at CANFAR."""
    file, _, names = tests.partition(" and ")
    run_tests(tmp_path, on("at", shim), file, names)


@pytest.mark.parametrize("lacking", ["", "op"])
def test_what_is_in_memory_comes_from_there(tmp_path, shim, lacking):
    """An overlay says about every file that it is not in memory, so all of them came from the disk again each time."""
    header = f"{'SIMPLE  = T':80}{'BITPIX  = 8':80}{'NAXIS   = 1':80}{'NAXIS1  = 50000000':80}{'END':80}"
    (tmp_path / "large.fits").write_bytes(f"{header:2880}".encode() + bytes(50_002_560))
    code = "import ctypes, sys\nfrom torchfits import _native\n"
    code += "for _ in range(5): _native.FitsFile(sys.argv[1]).read_image(0)\n"
    code += "print(ctypes.c_long.in_dll(ctypes.CDLL(sys.argv[2]), 'past_memory').value)"
    program = [sys.executable, "-W", "ignore", "-P", "-c", code, tmp_path / "large.fits", shim]
    done = subprocess.run(program, env=on(lacking, shim), capture_output=True, text=True, timeout=600)
    assert (done.returncode, done.stdout) == (0, "0\n"), done.stdout + done.stderr
