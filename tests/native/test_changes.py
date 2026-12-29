"""Changes inside of a file. After an error it has the bytes that it had, whatever the change was."""

import os
import re
import signal
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from torchfits import _native

fcntl = pytest.importorskip("fcntl")
resource = pytest.importorskip("resource")

OFD_GETLK, OFD_SETLK = 36, 37  # in Linux, as F_OFD_GETLK and F_OFD_SETLK, which not every Python has
# No file has these bytes. Whoever changes a file has a lock on the first one, and as long as the file is not whole, or
# is a new one, also on the second one.
CHANGES_IT, IS_NOT_WHOLE = 2**63 - 3, 2**63 - 2
ROWS = 300
FORMATS = {"I": "1J", "X": "1D", "W": "40E", "T": "10A", "V": "1PI", "U": "1PD"}
# What a file has: whether its table has arrays of different lengths, whether an HDU follows it, whether there are
# checksums.
KINDS = {
    "a table at the end": (False, False, False),
    "arrays at the end": (True, False, True),
    "a table in the middle": (False, True, True),
    "arrays in the middle": (True, True, False),
}


def columns(first, count, has_arrays, longest=5):
    """Values for so many rows. Without the arrays, a row has 182 bytes."""
    numbers = np.arange(first, first + count)
    values = {
        "I": numbers.astype("i4"),
        "X": numbers / 7,
        "W": np.outer(numbers, np.arange(40, dtype="f4")).astype("f4"),
        "T": [f"row {number}" for number in numbers],
    }
    if has_arrays:
        values["V"] = [np.arange(number, number + number % longest, dtype="i2") for number in numbers]
        values["U"] = [np.arange(-number % longest) / 3 for number in numbers]
    return values


def make(path, kind):
    has_arrays, is_followed, has_sums = KINDS[kind]
    image = {"data": np.arange(600, dtype="i2").reshape(20, 30), "header": {}}
    values = columns(0, ROWS, has_arrays)
    table = {"_raw_data": values, "_schema": {name: {"format": FORMATS[name]} for name in values}}
    table["header"] = {"NOTE": "a text"}
    hdus = [image, table, image] if is_followed else [image, table]
    _native.write_file(str(path), hdus, checksum=has_sums, replace=True)
    return path.read_bytes(), partial(columns, 1000, has_arrays=has_arrays)


def without_sums(content):
    """The bytes of a file without its checksums, whose cards tell the time."""
    return re.sub(rb"(CHECKSUM|DATASUM )= .{70}", b"", content)


def lock(kind, byte):
    """A lock on one of these bytes, for a call to the system."""
    return struct.pack("hhqqi", kind, os.SEEK_SET, byte, 1, 0)


def is_marked(path):
    """Whether somebody is in the middle of a change to this file, as far as they say so."""
    with open(path, "rb") as file:
        found = fcntl.fcntl(file, OFD_GETLK, lock(fcntl.F_RDLCK, IS_NOT_WHOLE))
        return struct.unpack("hhqqi", found)[0] != fcntl.F_UNLCK


def hold(file, is_new=True):
    """Let nobody else change this open file, as torchfits does it, or let it go. The file is whole meanwhile."""
    if sys.platform == "linux":
        fcntl.fcntl(file, OFD_SETLK, lock(fcntl.F_WRLCK if is_new else fcntl.F_UNLCK, CHANGES_IT))
    else:
        fcntl.flock(file, fcntl.LOCK_EX if is_new else fcntl.LOCK_UN)


def read_all(path):
    """The rows of the table and the pixels of the first image, for torchfits and for Astropy."""
    ours = _native.Table(str(path), 1).read()
    ours = [[part.tolist() for part in (values if isinstance(values, tuple) else [values])] for values in ours.values()]
    with fits.open(path, memmap=False) as file:
        table = file[1].data
        others = [[np.asarray(row).tolist() for row in table[name]] for name in table.columns.names]
        return ours, others, file[0].data.tolist()


MANY = [(f"KEY{i}", i, "a comment") for i in range(60)]
# Every change that there is, for rows from `new`. A new one belongs here, and all that follows is about it as well.
CHANGES = {
    "append": lambda path, new, **how: _native.append_rows(path, 1, new(100), **how),
    "append one row": lambda path, new, **how: _native.append_rows(path, 1, new(1), **how),
    "append plain numbers": lambda path, new, **how: (
        _native.append_plain(path, 1, new(100), **how) or _native.append_rows(path, 1, new(100), **how)
    ),
    "append with long descriptors": lambda path, new, **how: _native.append_rows(
        path, 1, new(100), most_heap=100, **how
    ),
    "insert": lambda path, new, **how: _native.insert_rows(path, 1, 10, new(100), **how),
    "update with longer arrays": lambda path, new, **how: _native.update_rows(path, 1, 10, new(100, longest=20), **how),
    "update numbers": lambda path, new, **how: _native.update_rows(path, 1, 10, {"X": np.ones(100)}, **how),
    "delete": lambda path, new, **how: _native.delete_rows(path, 1, 10, 100, **how),
    "drop": lambda path, new, **how: _native.drop_columns(path, 1, ["X", "T"], **how),
    "rename": lambda path, new, **how: _native.rename_columns(path, 1, {"X": "Y"}, **how),
    "many cards": lambda path, new, **how: _native.write_cards(path, 1, MANY, **how),
    "many cards of the first HDU": lambda path, new, **how: _native.write_cards(path, 0, MANY, **how),
    "a long text": lambda path, new, **how: _native.write_cards(path, 1, [("NOTE", "x" * 3000)], **how),
    "delete a keyword": lambda path, new, **how: _native.delete_key(path, 1, "NOTE", **how),
    "checksums": lambda path, new, **how: _native.write_checksums(path, 1, **how),
    "a sum": lambda path, new, **how: _native.write_datasum(path, 1, "123", **how),
    "pixels": lambda path, new: _native.write_box(path, 0, [3, 4], np.ones((10, 11), "f8")),
}


def changes(kind):
    has_sums = KINDS[kind][2]
    return {name: change for name, change in CHANGES.items() if has_sums or name != "a sum"}


@pytest.mark.parametrize("kind", KINDS)
def test_a_full_disk_changes_nothing(tmp_path, kind):
    path = tmp_path / "a.fits"
    before, new = make(path, kind)
    most = resource.getrlimit(resource.RLIMIT_FSIZE)
    for name, change in changes(kind).items():
        path.write_bytes(before)
        change(str(path), new)
        after = path.read_bytes()
        sizes = {*range(len(before), len(after), 4096), len(after) - 1, len(after), len(after) + 4096}
        for size in sorted(size for size in sizes if size >= len(before)):
            path.write_bytes(before)
            # For a file at its largest size, the system does the same as for a full disk.
            resource.setrlimit(resource.RLIMIT_FSIZE, (size, most[1]))
            try:
                change(str(path), new)
                error = None
            except Exception as caught:
                error = str(caught)
            finally:
                resource.setrlimit(resource.RLIMIT_FSIZE, most)
            assert (error is None) == (size >= len(after)), (name, size - len(before), error)
            now = path.read_bytes()
            is_right = now == before if error else without_sums(now) == without_sums(after)
            assert is_right, (name, size - len(before), error)
    assert os.listdir(tmp_path) == [path.name]


# Values that do not go into the table. Each of them comes together with others that do.
WRONG = {
    "too large": lambda count: {"I": np.full(count, 2**40)},
    "a row is missing": lambda count: {"I": np.zeros(count - 1, "i4")},
    "too narrow": lambda count: {"W": np.zeros((count, 39), "f4")},
    "infinite when it is there": lambda count: {"W": np.full((count, 40), 1e300)},
    "NaN among integers": lambda count: {"I": np.full(count, np.nan)},
    "a newline in a text": lambda count: {"T": ["a\nb"] * count},
    "no such column": lambda count: {"Z": np.zeros(count)},
    "no numbers": lambda count: {"X": ["a"] * count},
}
WRONG_ARRAYS = {
    "too large": lambda count: {"V": [np.array([1, 2**40])] * count},
    "NaN among integers": lambda count: {"V": [np.array([1, np.nan])] * count},
    "a row is missing": lambda count: {"V": [np.zeros(9, "i2")] * (count - 1)},
}
WRITES = {
    "append": lambda path, new, **how: _native.append_rows(path, 1, new, **how),
    "insert": lambda path, new, **how: _native.insert_rows(path, 1, 10, new, **how),
    "update": lambda path, new, **how: _native.update_rows(path, 1, 10, new, **how),
    "stream": lambda path, new, **how: _native.TableStream(path, 1).write(new),
}
REFUSED = {
    "rows behind the end": lambda path: _native.insert_rows(path, 1, ROWS + 1, {"I": np.zeros(1, "i4")}),
    "update behind the end": lambda path: _native.update_rows(path, 1, ROWS - 1, {"I": np.zeros(2, "i4")}),
    "delete behind the end": lambda path: _native.delete_rows(path, 1, ROWS, 1),
    "rename what is not there": lambda path: _native.rename_columns(path, 1, {"X": "Y", "Z": "B"}),
    "rename to a name that is there": lambda path: _native.rename_columns(path, 1, {"X": "Y", "T": "w"}),
    "drop what is not there": lambda path: _native.drop_columns(path, 1, ["X", "Z"]),
    "a card without a legal name": lambda path: _native.write_cards(path, 1, [*MANY, ("A\nB", 1)]),
    "a card with a newline": lambda path: _native.write_cards(path, 1, [*MANY, ("A", "1\n2")]),
    "a keyword that has to stay": lambda path: _native.delete_key(path, 1, "NAXIS2"),
    "no such HDU": lambda path: _native.write_checksums(path, 7),
    "rows of an image": lambda path: _native.append_rows(path, 0, {"I": np.zeros(1, "i4")}),
    "a box outside": lambda path: _native.write_box(path, 0, [15, 4], np.ones((10, 11))),
    "a pixel that does not fit": lambda path: _native.write_box(path, 0, [3, 4], np.eye(10) * 1e9),
}


@pytest.mark.parametrize("kind", KINDS)
def test_a_wrong_value_changes_nothing(tmp_path, kind):
    path = tmp_path / "a.fits"
    before, new = make(path, kind)
    has_arrays = KINDS[kind][0]
    for (how, write), (name, wrong) in (
        (write, wrong) for write in WRITES.items() for wrong in [*WRONG.items(), *has_arrays * [*WRONG_ARRAYS.items()]]
    ):
        # The descriptors have to get longer for that, but nothing begins before the last column is right.
        for options in ({}, {"most_heap": 100}):
            with pytest.raises((ValueError, RuntimeError)):
                write(str(path), new(100) | wrong(100), **options)
            assert path.read_bytes() == before, (how, name)
    for name, change in REFUSED.items():
        with pytest.raises((ValueError, RuntimeError)):
            change(str(path))
        assert path.read_bytes() == before, name
    assert os.listdir(tmp_path) == [path.name]


@pytest.mark.parametrize("kind", KINDS)
def test_every_batch_of_a_stream_counts(tmp_path, kind):
    path = tmp_path / "a.fits"
    before, new = make(path, kind)
    _native.append_rows(str(path), 1, new(1))
    _native.append_rows(str(path), 1, new(100))
    expected = read_all(path)
    has_sums = KINDS[kind][2]
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    for end in ("closed", "dropped"):
        path.write_bytes(before)
        stream = _native.TableStream(str(path), 1)
        stream.write(new(1))
        with pytest.raises((ValueError, RuntimeError)):
            stream.write(new(100) | {"I": np.full(100, 2**40)})
        # The next batch has no room.
        resource.setrlimit(resource.RLIMIT_FSIZE, (path.stat().st_size + 4096, limits[1]))
        try:
            with pytest.raises(RuntimeError):
                stream.write(new(1000))
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, limits)
        assert stream.num_rows == ROWS + 1
        stream.write(new(100))
        if end == "closed":
            stream.close()
        del stream
        assert read_all(path) == expected, end
        assert _native.verify_checksums(str(path), 1) == ((1, 1) if has_sums else (0, 0)), end
    assert os.listdir(tmp_path) == [path.name]


def test_an_image_that_is_not_complete_is_no_file(tmp_path):
    path = tmp_path / "a.fits"
    pixels = np.arange(600, dtype="i2").reshape(20, 30)
    options = str(path), pixels.shape, "int16", "RICE_1"
    stream = _native.ImageStream(*options)
    stream.write(pixels[:7], 0)
    with pytest.raises(ValueError, match="13 of its 20 rows are missing, from row 7 on"):
        stream.close()
    assert os.listdir(tmp_path) == []
    stream = _native.ImageStream(*options)
    stream.write(pixels, 0)
    del stream
    assert os.listdir(tmp_path) == []
    stream = _native.ImageStream(*options)
    for first, end in [(0, 7), (7, 20)]:
        stream.write(pixels[first:end], first)
    stream.close()
    assert np.array_equal(fits.getdata(path), pixels)


# It stands before the system. Of all calls that change a file, one fails. If it has many bytes, a half of them is
# written, and the call after it fails. Or the program ends there, or all others that follow fail as well. The first
# time that somebody closes a file after something was written to it is such a call as well, because only that tells
# whether a server had room for everything. Reads can take as long as those from such a server. It also counts the calls that come before others can know that the file
# changes, and how often a file has to be on the disk itself, which nobody has to wait for.
HOOK = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

enum { ONE_FAILS, PROGRAM_ENDS, ALL_FAIL };
static int calls, last, how, secrets, syncs, is_slow;
static ino_t written;
void arm(int number, int what) { calls = secrets = syncs = written = 0; last = number; how = what; }
void take_long(void) { is_slow = 1; }
int count(void) { return calls; }
int count_secrets(void) { return secrets; }
int count_syncs(void) { return syncs; }

static int is_marked(int file) {
    /* A handle does not see its own locks, but another one of the same file does. */
    char name[40];
    snprintf(name, sizeof name, "/proc/self/fd/%d", file);
    int other = open(name, O_RDONLY);
    struct flock lock = {.l_type = F_RDLCK, .l_whence = SEEK_SET, .l_start = 0x7ffffffffffffffe, .l_len = 1};
    int is_marked = other >= 0 && !fcntl(other, F_OFD_GETLK, &lock) && lock.l_type != F_UNLCK;
    close(other);
    return is_marked;
}
static int is_next_last(void) {
    int number = __sync_add_and_fetch(&calls, 1);
    return number == last || (how == ALL_FAIL && last && number > last);
}
static int is_last(int file) {
    if (!is_marked(file)) __sync_add_and_fetch(&secrets, 1);
    return is_next_last();
}
static int fail(void) {
    if (how == PROGRAM_ENDS) _exit(9);
    errno = EIO;
    return -1;
}

#define WRITE(name) \
    ssize_t name(int file, const void *bytes, size_t size, off_t at) { \
        ssize_t (*write)(int, const void *, size_t, off_t) = dlsym(RTLD_NEXT, #name); \
        struct stat about; \
        if (!fstat(file, &about)) written = about.st_ino; \
        if (!is_last(file)) return write(file, bytes, size, at); \
        size_t half = size / 2 / 4096 * 4096; \
        if (half) write(file, bytes, half, at); \
        if (!half || how == PROGRAM_ENDS) return fail(); \
        last++; \
        return half; \
    }
WRITE(pwrite)
WRITE(pwrite64)
#define READ(name) \
    ssize_t name(int file, void *bytes, size_t size, off_t at) { \
        ssize_t (*read)(int, void *, size_t, off_t) = dlsym(RTLD_NEXT, #name); \
        if (is_slow) usleep(1500 + size / 50); \
        return read(file, bytes, size, at); \
    }
READ(pread)
READ(pread64)
#define TRUNCATE(name) \
    int name(int file, off_t size) { \
        int (*truncate)(int, off_t) = dlsym(RTLD_NEXT, #name); \
        return is_last(file) ? fail() : truncate(file, size); \
    }
TRUNCATE(ftruncate)
TRUNCATE(ftruncate64)
int fsync(int file) {
    if (!is_marked(file)) syncs++;
    return 0;
}
int close(int file) {
    int (*close)(int) = dlsym(RTLD_NEXT, "close");
    struct stat about;
    if (!written || (fcntl(file, F_GETFL) & O_ACCMODE) == O_RDONLY || fstat(file, &about) || about.st_ino != written)
        return close(file);
    written = 0;
    int is_last = is_next_last();
    return close(file) || is_last ? fail() : 0;
}
"""
ONE_FAILS, PROGRAM_ENDS, ALL_FAIL = range(3)


class Disk:
    """A disk with one file, whose writes fail when they should."""

    def __init__(self, folder, hook, kind):
        self.path, self.hook = folder / "a.fits", hook
        self.before, self.new = make(self.path, kind)
        self.old = read_all(self.path)

    def write(self, content):
        with open(self.path, "r+b") as file:
            file.write(content)
            file.truncate()  # to do that first takes much longer

    def run(self, change, number=0, how=ONE_FAILS):
        """The error, if there is one, after a change whose write with this number is the last one."""
        self.write(self.before)
        self.hook.arm(number, how)
        try:
            change(str(self.path), self.new)
        except Exception as error:
            return str(error)
        finally:
            self.count, self.secrets, self.syncs = (
                getattr(self.hook, what)() for what in ("count", "count_secrets", "count_syncs")
            )
            self.hook.arm(0, 0)
            assert not is_marked(self.path)

    def die(self, change, number):
        """The same for a program that ends there. Tells whether it has come to this write: a copy has more writes on
        one way to the disk than on the other one, and which of them seems to be quicker can change at any time."""
        child = os.fork()
        if not child:
            is_done = self.run(change, number, PROGRAM_ENDS) is None and self.count < number
            os._exit(0 if is_done else 1)
        code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
        assert code in (0, 9), (number, code)
        return code == 9

    def can_be_last(self, change, number, count):
        """Whether the write with this number was the last one, if there were so many writes at first. There can be
        fewer of them later, for the reason that `die` has."""
        return number == count or any(self.run(change) is None and self.count <= number for _ in range(5))

    def check(self, error, after):
        """After an error, the file has its old bytes, or the error says which ones it has not. Tells whether it has."""
        now = self.path.read_bytes()
        damage = re.search(r"is damaged .*HDU \d.* because only a part of the bytes (\d+) to (\d+) has", error or "")
        if damage:
            # Up to the zeros that fill the last block, everything else is there.
            start, end, needed = int(damage[1]), int(damage[2]) + 1, self.before.rstrip(b"\0")
            assert (now[:start], now[end : len(needed)]) == (needed[:start], needed[end:])
        elif error:
            assert now == self.before
        else:
            assert without_sums(now) == without_sums(after)
        return not damage


def stream(path, new, counts=(1, 100, 20)):
    rows = _native.TableStream(path, 1)
    for count in counts:
        rows.write(new(count))
    rows.close()


def stream_in_spite_of_errors(path, new, written):
    """The same for somebody who goes on after an error, and notes which batches had none."""
    rows = _native.TableStream(path, 1)
    for count in (1, 1000):  # so many that they do not wait in memory for the end
        try:
            rows.write(new(count))
            written.append(count)
        except RuntimeError:
            pass
    rows.close()


def fail_everywhere_and_read_slowly(folder, hook):
    """The same if reads take long. Then much more is in memory at once."""
    hook.take_long()
    fail_everywhere(folder, hook, ["a table at the end"])


def fail_everywhere(folder, hook, kinds=KINDS):
    """Every change with every write that fails, and with every one that the program does not come to."""
    for kind in kinds:
        has_arrays, is_followed, _ = KINDS[kind]
        disk = Disk(folder, hook, kind)
        for name, change in changes(kind).items():
            assert (disk.run(change), disk.secrets) == (None, 0), (kind, name)
            count, after, done = disk.count, disk.path.read_bytes(), read_all(disk.path)
            is_behind_all = name.startswith("append") and not has_arrays and not is_followed
            for number in range(1, count + 1):
                error = disk.run(change, number)
                what = kind, name, number, error
                # As in `die`: another way to the disk that seems quicker now can have fewer writes.
                assert error or disk.count < number, what
                # The last one closes the file, and the header is not what it was any more.
                is_right = disk.check(error, after) or not is_behind_all
                assert is_right or disk.can_be_last(change, number, count), what
                if is_behind_all:
                    assert disk.die(change, number) or number > count - 2, what
                    # Only the header remains, and it comes last, in one piece.
                    now = read_all(disk.path)
                    assert now in ([disk.old, done] if number > count - 1 else [disk.old]), what
                    if now == disk.old:
                        # What it has left is in the way of nobody.
                        change(str(disk.path), disk.new)
                        assert read_all(disk.path) == done, what

            if not (has_arrays and is_followed) or name == "pixels":
                continue
            # In a copy, no write can do any harm.
            change = partial(change, atomic=True)
            assert disk.run(change) is None and disk.check(None, after), name
            for number in range(1, disk.count + 1):
                error = disk.run(change, number)
                assert disk.check(error, after) and os.listdir(folder) == [disk.path.name], (name, number, error)
                has_died = disk.die(change, number)
                assert disk.check("it has died" if has_died else None, after), (name, number)
                for draft in set(folder.iterdir()) - {disk.path}:
                    draft.unlink()

        # Each batch of a stream is a change of its own.
        batches = [partial(stream, counts=(1, 100, 20)[:count]) for count in range(4)]
        states = [disk.run(batch) or read_all(disk.path) for batch in batches]
        assert disk.secrets == 0, kind
        count = disk.count
        for number in range(1, count + 1):
            error = disk.run(batches[-1], number)
            if not error or "is damaged" not in error:
                assert read_all(disk.path) in (states if error else states[-1:]), (kind, number, error)
            if not (has_arrays or is_followed):
                # The last one closes the file, and the header is not what it was any more.
                is_right = not error or "is damaged" not in error
                assert is_right or disk.can_be_last(batches[-1], number, count), (kind, number, error)
                assert disk.die(batches[-1], number) or number > count - 2, (kind, number)
                assert read_all(disk.path) in states, (kind, number)
        # When a disk fails for good, whoever closes the stream hears of it, unless the file has all that was written.
        some = [(), (1,), (1, 1000)]
        states = {counts: disk.run(partial(stream, counts=counts)) or read_all(disk.path) for counts in some}
        for number in range(1, disk.count + 1):
            written = []
            error = disk.run(partial(stream_in_spite_of_errors, written=written), number, ALL_FAIL)
            assert error or read_all(disk.path) == states[tuple(written)], (kind, number, written)


def one_more_hdu(path, new, **how):
    _native.write_file(path, [{"data": np.ones(9), "header": {}}], at_end=True, **how)


# Changes that only add bytes to a file.
BEHIND = {
    "one more HDU": one_more_hdu,
    "one more piece": lambda path, new: _native.assemble_file(path, [b"END".ljust(2880)], at_end=True),
}
NOISE = np.random.default_rng(1).integers(0, 9999, (900, 1000), "i2")
# New files that have their name from the beginning, also in a folder of a server.
NEW = {
    "a file": lambda path, **how: _native.write_file(path, [{"data": np.ones((300, 500)), "header": {}}], **how),
    "a compressed image": lambda path, **how: _native.write_file(
        path, [{"data": NOISE, "header": {}}], algorithm="RICE_1", **how
    ),
    "a table": lambda path, **how: _native.write_table(
        path, columns(0, 20_000, True), schema={name: {"format": form} for name, form in FORMATS.items()}, **how
    ),
    "pieces": lambda path: _native.assemble_file(path, [b"END".ljust(2880), bytes(1 << 20)]),
}
# And those that are so small that they get all of their bytes at once.
SMALL = {
    "a file": lambda path, **how: _native.write_file(path, [{"data": np.ones((60, 50)), "header": {}}] * 2, **how),
    "a compressed image": lambda path, **how: _native.write_file(
        path, [{"data": np.arange(6000, dtype="i2").reshape(60, 100), "header": {}}], algorithm="GZIP_1", **how
    ),
    "a table": lambda path, **how: _native.write_table(
        path, {"a": np.arange(3000), "b": np.ones((3000, 2), "f4")}, **how
    ),
    "a header": lambda path, **how: _native.write_file(path, [{"data": None, "header": {"A": 1}}], **how),
}


def tell_of_everything(folder, hook):
    """Nobody writes to a file that others can find before they can know of it, and nothing stays of the mark."""
    for kind in KINDS:
        disk = Disk(folder, hook, kind)
        for name, change in BEHIND.items():
            assert (disk.run(change), disk.count > 0, disk.secrets) == (None, True, 0), (kind, name)
        for lasts in (False, True):
            assert disk.run(partial(one_more_hdu, lasts=lasts)) is None
            assert disk.syncs == lasts, kind
    disk.path.unlink()
    path = folder / "b.fits"
    for name, make_file in NEW.items():
        hook.arm(0, 0)
        make_file(str(path))
        assert hook.count() > 0 == hook.count_secrets() and not is_marked(path), name
        path.unlink()
        for number in range(1, hook.count() + 1):
            hook.arm(number, 0)
            with pytest.raises((OSError, RuntimeError)):
                make_file(str(path))
            # Whoever has found a part of it already waits until nothing is left of that.
            assert (os.listdir(folder), hook.count_secrets()) == ([], 0), (name, number)
    for name, make_file in SMALL.items():
        for replace in (None, False, True):
            hook.arm(0, 0)
            make_file(str(path), replace=replace)
            assert (hook.count(), hook.count_secrets()) == (2, 1), (name, replace)  # one closes it
            wanted = path.read_bytes()
            assert len(wanted) % 2880 == 0
            if replace:
                make_file(str(path), replace=True)
                assert (path.read_bytes(), os.listdir(folder)) == (wanted, [path.name]), name
            path.unlink()
            # The disk is full after a half of it, and at once.
            for how in (ONE_FAILS, ALL_FAIL):
                hook.arm(1, how)
                with pytest.raises(RuntimeError, match="the file is incomplete: disk full"):
                    make_file(str(path), replace=replace)
                assert (os.listdir(folder), hook.count_secrets()) == ([], 1), (name, replace)
            # A server has no room, and says so when the file is closed. An old file stays.
            for is_there in (False, True) if replace else (False,):
                if is_there:
                    path.write_bytes(b"old")
                hook.arm(2, ONE_FAILS)
                with pytest.raises((OSError, RuntimeError)):
                    make_file(str(path), replace=replace)
                assert os.listdir(folder) == [path.name] * is_there, (name, replace)
            if replace:
                assert path.read_bytes() == b"old"
                path.unlink()
    hook.arm(0, 0)


@pytest.mark.skipif(sys.platform != "linux", reason="it needs LD_PRELOAD")
@pytest.mark.parametrize("what", ["fail_everywhere", "fail_everywhere_and_read_slowly", "tell_of_everything"])
def test_a_write_that_fails_and_a_program_that_dies(tmp_path, what):
    (tmp_path / "hook.c").write_text(HOOK)
    hook = tmp_path / "hook.so"
    subprocess.run(["cc", "-Wall", "-Werror", "-shared", "-fPIC", "-o", hook, tmp_path / "hook.c", "-ldl"], check=True)
    (tmp_path / "files").mkdir()
    code = "import ctypes, pathlib, sys, test_changes as tests\n"
    code += f"tests.{what}(pathlib.Path(sys.argv[1]), ctypes.CDLL(sys.argv[2]))"
    folders = [str(Path(__file__).parent), *sys.path]
    libraries = f"{hook} {os.environ.get('LD_PRELOAD', '')}"
    environment = os.environ | {"LD_PRELOAD": libraries, "PYTHONPATH": os.pathsep.join(folders)}
    program = [sys.executable, "-c", code, tmp_path / "files", hook]
    done = subprocess.run(program, env=environment, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no limit for the length of a file")
@pytest.mark.parametrize("name", ["a file", "a compressed image", "a table"])
@pytest.mark.parametrize("replace", [None, False, True])
def test_a_small_new_file_fails_as_a_long_one_does(tmp_path, name, replace):
    """The kind of an error says whether somebody can do something about it, and not how long the file would be."""
    import resource

    def fail(make_file, path):
        with pytest.raises((OSError, RuntimeError)) as failed:
            make_file(str(path), replace=replace)
        return failed.type, str(failed.value)

    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    taken = tmp_path / "a.fits"
    for make_file in (SMALL[name], NEW[name]):
        # Without `replace`, all errors are of one kind, and otherwise the system says what is wrong with the name.
        for path, wanted in [
            (tmp_path / "none" / "a.fits", FileNotFoundError),
            (tmp_path, IsADirectoryError if replace else FileExistsError),
            *([] if replace else [(taken, FileExistsError)]),
        ]:
            taken.write_text("somebody's")
            kind, text = fail(make_file, path)
            assert kind is (RuntimeError if replace is None else wanted), text
            assert taken.read_text() == "somebody's"
            assert ("exists" in text) == (wanted is FileExistsError) and str(path) in text
        taken.unlink()
        resource.setrlimit(resource.RLIMIT_FSIZE, (4000, limits[1]))
        try:
            kind, text = fail(make_file, taken)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, limits)
        assert kind is RuntimeError and "File too large" in text and str(taken) in text
        assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("is_atomic", [False, True])
def test_every_change_waits_for_others_and_no_reader_does(tmp_path, is_atomic):
    path = tmp_path / "a.fits"
    before, new = make(path, "a table at the end")
    old = read_all(path)
    options = {"atomic": True} if is_atomic else {}
    several = {name: change for name, change in changes("a table at the end").items() if name != "pixels"}
    with ThreadPoolExecutor(1) as pool:
        for name, change in (several if is_atomic else several | BEHIND | {"pixels": CHANGES["pixels"]}).items():
            path.write_bytes(before)
            change(str(path), new, **options)
            after = path.read_bytes()
            path.write_bytes(before)
            with open(path, "r+b") as file:
                hold(file)
                done = pool.submit(change, str(path), new, **options)
                with pytest.raises(TimeoutError):
                    done.result(0.003)
                assert read_all(path) == old, name
                hold(file, False)
                done.result(60)
            assert without_sums(path.read_bytes()) == without_sums(after), name


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has such locks")
def test_every_change_waits_for_whoever_makes_the_file(tmp_path):
    """A new file has its name from the beginning, and nothing but the mark tells that it is not complete."""
    path = tmp_path / "a.fits"
    before, new = make(path, "a table at the end")
    several = changes("a table at the end") | BEHIND
    several |= {f"{name}, atomic": partial(several[name], atomic=True) for name in ("append", "many cards")}
    with ThreadPoolExecutor(1) as pool:
        for name, change in several.items():
            path.write_bytes(before)
            change(str(path), new)
            after = path.read_bytes()
            path.write_bytes(b"")
            with open(path, "r+b", 0) as file:
                fcntl.fcntl(file, OFD_SETLK, lock(fcntl.F_WRLCK, IS_NOT_WHOLE))
                file.write(before[: len(before) // 2])
                done = pool.submit(change, str(path), new)
                with pytest.raises(TimeoutError):
                    done.result(0.003)
                file.write(before[len(before) // 2 :])
                fcntl.fcntl(file, OFD_SETLK, lock(fcntl.F_UNLCK, IS_NOT_WHOLE))
                done.result(60)
            assert without_sums(path.read_bytes()) == without_sums(after), name


@pytest.mark.skipif(sys.platform != "linux", reason="Python only has these functions for Linux")
def test_a_file_in_the_place_of_another_one_is_for_the_same_people(tmp_path):
    """It has the permissions of the old one, its access list, and what somebody has noted about it."""
    path = tmp_path / "a.fits"
    before, new = make(path, "arrays at the end")

    def write(length, **how):
        _native.write_file(str(path), [{"data": np.ones((3, length), "i2")}], replace=True, **how)

    def publish():
        (tmp_path / "new").write_bytes(before)
        _native.publish_file(str(tmp_path / "new"), str(path), replace=True)

    several = {
        name: partial(change, str(path), new, atomic=True) for name, change in CHANGES.items() if name != "pixels"
    }
    several |= {"a small file": partial(write, 100), "a longer one": partial(write, 1_000_000)}
    several |= {"a compressed one": partial(write, 1000, algorithm="RICE_1"), "a finished file": publish}
    several["a table"] = lambda: _native.write_table(str(path), {"n": np.arange(1000)}, replace=True)
    # Who may read (4) and write (2): the owner, user 12345, the group, the most for these two, and all others.
    entries = [(1, 6, -1), (2, 4, 12345), (4, 0, -1), (16, 4, -1), (32, 0, -1)]
    given = {
        "system.posix_acl_access": struct.pack("<I", 2) + b"".join(struct.pack("<HHi", *entry) for entry in entries),
        "user.note": b"of mine",
    }

    def about():
        file = path.stat()
        return file.st_mode, file.st_uid, file.st_gid, {name: os.getxattr(path, name) for name in os.listxattr(path)}

    for has_more in [False, True]:
        for name, change in several.items():
            path.unlink()
            path.write_bytes(before)
            path.chmod(0o640)
            for attribute, value in given.items() if has_more else ():
                try:
                    os.setxattr(path, attribute, value)
                except OSError:
                    pytest.skip("this file system has none of them")
            old, number = about(), path.stat().st_ino
            change()
            assert about() == old, name
            assert path.stat().st_ino != number, f"{name}, which has not made a new file"
            assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("is_atomic", [False, True])
def test_a_change_finds_the_hdu_that_has_the_name_when_its_turn_comes(tmp_path, is_atomic):
    def tables(*names):
        given = [{"_raw_data": {"n": np.arange(3)}, "header": {"EXTNAME": name}} for name in names]
        _native.write_file(str(tmp_path / "new.fits"), [{"data": np.ones(3)}, *given], replace=True)
        return (tmp_path / "new.fits").read_bytes()

    path = tmp_path / "a.fits"
    path.write_bytes(tables("A", "B"))
    with ThreadPoolExecutor(1) as pool, open(path, "r+b", 0) as file:
        hold(file)
        done = pool.submit(_native.write_cards, f"{path}[B]", 0, [("NOTE", 1)], atomic=is_atomic)
        with pytest.raises(TimeoutError):
            done.result(0.05)
        file.write(tables("B", "A"))
        hold(file, False)
        done.result(60)
    with fits.open(path) as hdus:
        assert [(hdu.name, hdu.header.get("NOTE")) for hdu in hdus[1:]] == [("B", 1), ("A", None)]


@pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")
def test_programs_that_append_to_one_file_lose_no_row(tmp_path):
    path = str(tmp_path / "a.fits")
    _native.write_table(path, {"n": np.arange(3)})

    def append(first, how):
        for start in range(first, first + 200, 5):
            rows = {"n": np.arange(start, start + 5)}
            if how == "stream":
                stream = _native.TableStream(path, 1)
                stream.write({"n": rows["n"][:2]})
                stream.write({"n": rows["n"][2:]})
                stream.close()
            else:
                _native.append_rows(path, 1, rows, atomic=how == "atomic")

    children = []
    for number, how in enumerate(["plain", "plain", "atomic", "stream"]):
        child = os.fork()
        if not child:
            try:
                append(1000 * number, how)
                os._exit(0)
            finally:
                os._exit(1)
        children.append(child)
    assert [os.waitpid(child, 0)[1] for child in children] == [0] * len(children)
    wanted = [0, 1, 2, *(1000 * number + n for number in range(4) for n in range(200))]
    assert sorted(fits.getdata(path, 1)["n"].tolist()) == sorted(wanted)
    assert os.listdir(tmp_path) == ["a.fits"]


@pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")
def test_a_child_that_has_the_file_too_keeps_nobody_waiting(tmp_path):
    path = str(tmp_path / "a.fits")
    _native.write_table(path, {"n": np.arange(3)})
    stream = _native.TableStream(path, 1)
    child = os.fork()
    if not child:
        time.sleep(60)
        os._exit(0)
    try:
        stream.write({"n": np.arange(3)})
        stream.close()
        begin = time.monotonic()
        _native.append_rows(path, 1, {"n": np.arange(3)})
        assert time.monotonic() - begin < 5
    finally:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
    assert fits.getdata(path, 1)["n"].tolist() == [0, 1, 2] * 3


@pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")
def test_a_child_leaves_the_streams_of_its_parent_alone(tmp_path):
    """It has a copy of them, and forgets that when it ends as any program does. To write to them is an error there: its
    rows would be where those of its parent go as well."""
    rows, image = str(tmp_path / "rows.fits"), str(tmp_path / "image.fits")
    _native.write_table(rows, {"n": np.arange(3)})
    pixels = np.arange(600, dtype="i2").reshape(20, 30)
    streams = [_native.TableStream(rows, 1), _native.ImageStream(image, pixels.shape, "int16", "RICE_1")]
    streams[0].write({"n": np.arange(3, 5)})
    streams[1].write(pixels[:10], 0)
    before = Path(rows).read_bytes(), Path(image).read_bytes()
    child = os.fork()
    if not child:
        try:
            for do in (
                lambda: streams[0].write({"n": np.arange(9)}),
                lambda: streams[0].write_bytes(np.zeros((1, 8), "u1")),
                lambda: streams[1].write(pixels[10:], 10),
                *(stream.close for stream in streams),
            ):
                with pytest.raises(RuntimeError, match="belongs to the process that has opened it"):
                    do()
            assert streams[0].num_rows == 5
            streams.clear()
            os._exit(0)
        finally:
            os._exit(1)
    assert os.waitpid(child, 0)[1] == 0
    assert (Path(rows).read_bytes(), Path(image).read_bytes()) == before
    streams[0].write({"n": np.arange(5, 7)})
    streams[1].write(pixels[10:], 10)
    for stream in streams:
        stream.close()
    assert fits.getdata(rows, 1)["n"].tolist() == list(range(7))
    assert np.array_equal(fits.getdata(image), pixels)
