"""Writes and reads that fail, several handles on one file, and handles that know more than they read."""

import ctypes
import gzip
import os
import resource
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from ctypes import POINTER, byref, c_int, c_longlong, c_void_p
from threading import Event

import pytest
from both import READONLY, READWRITE, Both, File, Out, Text, libraries, members
from test_broken_tables import binary
from test_files import FILE, card, header, image, look, padded


@contextmanager
def no_file_longer_than(size):
    """As if the disk were full."""
    before = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    old = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, old[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, old)
        signal.signal(signal.SIGXFSZ, before)


class Ours:
    """A file in this library alone. Every call returns its status."""

    def __init__(self, path, mode=READWRITE):
        self.functions, self.handle = libraries()[1].functions, c_void_p()
        self.status = c_int(0)
        name = str(path).encode()
        if mode is None:
            self.functions.ffinit(byref(self.handle), name, byref(self.status))
        else:
            self.functions.ffdkopn(byref(self.handle), name, mode, byref(self.status))
        assert self.status.value == 0

    def __getattr__(self, name):
        def call(*arguments):
            status = c_int(0)
            getattr(self.functions, name)(self.handle, *arguments, byref(status))
            self.messages = libraries()[1].messages()
            return status.value

        return call

    def members(self):
        return members(self.handle.value, File)


CARDS = [card(name, value).encode() for name, value in [("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", 1)]]


# The system says so about a file that must not get longer.
TOO_LONG = b"File too large (os error 27)"


def new_file(path, size):
    """A new file with so many bytes of data, and what will be in it."""
    file = Ours(path, None)
    cards = [*CARDS, card("NAXIS1", size).encode()]
    assert [file.ffprec(line) for line in cards] == [0] * 4
    assert file.ffrdef() == 0
    data = bytes(i % 251 for i in range(size))
    return file, data, header(*(line.decode() for line in cards)) + padded(data)


def test_what_did_not_get_to_the_disk_is_written_later(tmp_path):
    path = tmp_path / "file.fits"
    file, data, content = new_file(path, 5000)
    with no_file_longer_than(4000):
        assert file.ffmbyt(2880, 1) == 0
        assert file.ffpbyt(len(data), data) == 0
        assert file.ffflsh(0) == 106
        assert b"".join(file.messages) == b"Error writing data buffer to file:" + str(path).encode() + TOO_LONG
        assert file.ffflsh(0) == 106
    assert file.ffflsh(0) == 0
    assert path.read_bytes() == content
    assert file.ffclos() == 0


@pytest.mark.parametrize("size", [5000, 500_000])
@pytest.mark.parametrize("name", ["file.fits", "file.fits.gz"])
def test_a_close_tells_that_something_is_missing(tmp_path, size, name):
    file, data, content = new_file(tmp_path / name, size)
    with no_file_longer_than(40):
        assert file.ffmbyt(2880, 1) == 0
        done = file.ffpbyt(len(data), data)
        assert (done == 106) if size > 32768 and name == "file.fits" else (done == 0)
        assert file.ffclos() == (106 if name == "file.fits" else 110)
        messages = b"".join(file.messages)  # in pieces of 80 characters
        assert messages.removesuffix(TOO_LONG).endswith(str(tmp_path / name).encode())
    # The same without trouble.
    file, data, content = new_file(tmp_path / f"good-{name}", size)
    file.ffmbyt(2880, 1)
    assert file.ffpbyt(len(data), data) == file.ffclos() == 0
    found = (tmp_path / f"good-{name}").read_bytes()
    assert (gzip.decompress(found) if name.endswith(".gz") else found) == content


# Comes before the library of the system. A server has no room for what it took, and says so when a file is closed.
SERVER = """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
int is_full;
int close(int file) {
    int (*close)(int) = dlsym(RTLD_NEXT, "close");
    int is_new = is_full && (fcntl(file, F_GETFL) & O_ACCMODE) != O_RDONLY;
    int done = close(file);
    if (!is_new) return done;
    errno = EDQUOT;
    return -1;
}
"""


def close_on_a_server(path):
    """A new file, another value in its header, and one more HDU, each on a server without room and on one with room."""
    is_full = c_int.in_dll(ctypes.CDLL(None), "is_full")
    empty = "ffcrim", (8, 0, None)
    for mode, (change, arguments) in [
        (None, empty),
        (READWRITE, ("ffuky", (31, b"KEY", byref(c_int(5)), None))),
        (READWRITE, empty),
    ]:
        for is_full.value in 1, 0:
            if mode is None:
                path.unlink(missing_ok=True)
            file = Ours(path, mode)
            assert getattr(file, change)(*arguments) == 0
            assert file.ffclos() == 110 * is_full.value, (change, mode, is_full.value)


@pytest.mark.skipif(sys.platform != "linux", reason="it needs LD_PRELOAD")
def test_a_server_without_room_says_so_at_the_end(tmp_path):
    (tmp_path / "server.c").write_text(SERVER)
    library = tmp_path / "server.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-o", library, tmp_path / "server.c", "-ldl"], check=True)
    code = "import pathlib, sys, test_trouble as tests; tests.close_on_a_server(pathlib.Path(sys.argv[1]))"
    environment = os.environ | {"LD_PRELOAD": str(library), "PYTHONPATH": os.pathsep.join(sys.path)}
    command = [sys.executable, "-c", code, tmp_path / "a.fits"]
    done = subprocess.run(command, env=environment, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("room", [0, 100, 2879])
def test_a_header_that_cannot_grow_loses_nothing(tmp_path, room):
    path = tmp_path / "file.fits"
    path.write_bytes(FILE)

    def visit():
        file = Ours(path)
        assert [file.ffmahd(number, None) for number in range(1, 6)] == [0] * 5
        assert file.ffclos() == 0
        return path.read_bytes()

    before = visit()  # this updates the longest array in a TFORM
    file = Ours(path)
    with no_file_longer_than(len(FILE) + room):
        answers = [file.ffprec(f"KEY{i}".encode()) for i in range(80)]
        assert 106 in answers
    assert file.ffclos() == 0
    after = visit()
    assert after[2880:] == before[2880:]
    assert after.count(b"KEY") == answers.count(0)


def test_rows_that_find_no_room_leave_nothing_behind(tmp_path):
    path = tmp_path / "file.fits"
    path.write_bytes(binary(80, heap=0))
    file = Ours(path)
    assert file.ffmahd(2, None) == 0
    assert file.ffflsh(0) == 0
    before = path.read_bytes()
    with no_file_longer_than(100_000):
        assert file.ffirow(80, 10_000) == 106
    assert file.ffclos() == 0
    assert path.read_bytes() == before


NUMBERS = (c_int * 1000)(*range(1000))
# What makes a table longer than its last block.
LONGER = {
    "rows behind the last one": lambda file: file.ffirow(80, 1000),
    "rows in the middle": lambda file: file.ffirow(40, 1000),
    "a number behind the last row": lambda file: file.ffpcl(31, 1, 1000, 1, 1, NUMBERS),
    "a long array for an old row": lambda file: file.ffpcl(31, 2, 1, 1, 1000, NUMBERS),
}


@pytest.mark.parametrize("behind", [b"", image(5, primary=False)], ids=["last HDU", "HDU in the middle"])
@pytest.mark.parametrize("change", LONGER.values(), ids=LONGER)
def test_a_table_that_cannot_grow_keeps_every_byte(tmp_path, change, behind):
    path = tmp_path / "file.fits"
    path.write_bytes(binary(80) + behind)

    def run(change):
        file = Ours(path)
        assert file.ffmahd(2, None) == 0
        status = change(file)
        assert file.ffclos() == 0
        return status, path.read_bytes()

    _, before = run(lambda file: file.ffflsh(0))  # this writes the longest array into TFORM
    status, after = run(change)
    assert status == 0 and len(after) > len(before)
    for room in range(0, len(after) - len(before), 1000):
        path.write_bytes(before)
        with no_file_longer_than(len(before) + room):
            assert run(change) == (106, before), room
    path.write_bytes(before)
    with no_file_longer_than(len(after)):
        assert run(change) == (0, after)


@pytest.mark.parametrize("size", [100, 5000, 100_000])
def test_a_failed_read_leaves_nothing_behind(tmp_path, size):
    """Somebody cuts the file, and puts the bytes back."""
    path = tmp_path / "file.fits"
    content = header(*(line.decode() for line in CARDS), ("NAXIS1", 300_000)) + bytes(i % 251 for i in range(302_400))
    path.write_bytes(content)
    file = Ours(path, READONLY)
    room = ctypes.create_string_buffer(size)
    at = 290_000 - size
    with path.open("r+b") as other:
        other.truncate(at + size // 2)
        assert file.ffmbyt(at, 0) == 0
        assert file.ffgbyt(size, room) == 108
        assert file.messages == [b"Error reading data buffer from file:", str(path).encode()]
        other.seek(at + size // 2)
        other.write(content[at + size // 2 :])
    assert file.ffmbyt(at, 0) == 0
    assert file.ffgbyt(size, room) == 0
    assert room.raw == content[at : at + size]
    assert file.ffclos() == 0


def test_two_handles_that_write_one_file(tmp_path):
    """They share it, and each has a current HDU of its own."""
    both = Both(tmp_path, FILE)
    first = both.handles[:]
    both.open(READWRITE, "{}[2]")
    second = both.handles[:]
    for number in range(40):
        both.handles = first[:]
        both.ffprec(card(f"KEY{number}", number))
        both.ffghdn(Out(c_int))
        both.handles = second[:]
        look(both, cards=False)
    both.handles = first[:]
    both.ffmahd(4, None)
    both.call("ffclos")
    both.handles = second[:]
    look(both)
    both.ffprec("LAST    = 1")
    both.close()
    both.open(READWRITE)  # nobody has it now
    both.ffthdu(Out(c_int))
    both.close()


@pytest.mark.parametrize("name", ["{}", "{}[0]", "{}[2]", "{}[no]", "{}[1:2,2:3]", "{}[3][5:1,2:3]", "{}[1:9]"])
def test_a_second_handle(tmp_path, name):
    """It begins where its name says, wherever the first one is, and sees what is not on the disk yet. A section has
    only what is on the disk, and does not move the first one."""
    both = Both(tmp_path, FILE)
    first = both.handles[:]
    both.ffprec("KEY     = 1")
    both.ffmahd(4, None)
    both.ffprec("KEY     = 2")
    both.open(READWRITE, name)
    if both.status == 0:
        both.ffghdn(Out(c_int))
        look(both)
        both.ffthdu(Out(c_int))
        both.call("ffclos")
    both.handles = first
    look(both)
    both.close()


def test_two_handles_on_a_new_file(tmp_path):
    both = Both(tmp_path)
    both.create()
    first = both.handles[:]
    for line in CARDS:
        both.ffprec(line)
    both.ffprec(card("NAXIS1", 0))
    both.ffrdef()
    both.open(READWRITE)
    both.ffghsp(Out(c_int), Out(c_int))
    both.ffprec("KEY     = 1")
    both.call("ffclos")
    both.handles = first[:]
    both.ffgkey("KEY", Text(71), Text(73))
    both.close()


def test_handles_that_know_the_places_of_hdus(tmp_path):
    path = tmp_path / "file.fits"
    path.write_bytes(FILE)
    first = Ours(path, READONLY)
    assert first.ffthdu(byref(c_int())) == 0
    assert first.ffmahd(5, None) == 0
    count = first.members()["maxhdu"] + 2
    starts = (c_longlong * count)(*first.members()["headstart"])
    assert starts[count - 1] == len(FILE)

    def second(starts, count, mode=READONLY):
        file = Ours(path, mode)
        assert file.fits_set_hdu_starts(starts, count) == 0
        assert file.ffmahd(1, None) == 0
        known = file.members()["maxhdu"]
        for number in [5, 3, 1, 4]:
            assert file.ffmahd(number, None) == 0
            first.ffmahd(number, None)
            assert file.members()["headstart"] == first.members()["headstart"]
            assert file.members()["datastart"] == first.members()["datastart"]
        assert file.ffmahd(6, None) == 107
        assert file.ffclos() == 0
        return known

    assert second(starts, count) == 4
    assert second(starts, count - 1) == 3
    assert second(starts, 2) == second(starts, 0) == second(starts, -1) == second(POINTER(c_longlong)(), 5) == 0
    assert second(starts, count, READWRITE) == 0
    for i, wrong in [(0, 2880), (1, 8640), (3, starts[3] + 1), (4, starts[3])]:
        others = (c_longlong * count)(*starts)
        others[i] = wrong
        assert second(others, count) == 0
    assert first.ffclos() == 0


def test_threads_with_handles_of_their_own(tmp_path):
    """They open, change and close files at the same time, and nobody gets the answers of somebody else."""
    common = tmp_path / "common.fits"
    common.write_bytes(FILE)

    def work(number):
        path = tmp_path / f"{number}.fits"
        path.write_bytes(FILE)
        for i in range(100):
            own, other = Ours(path), Ours(common, READONLY)
            assert own.ffmahd(i % 5 + 1, None) == other.ffmahd(i % 5 + 1, None) == 0
            assert own.ffprec(f"ROUND   = {i}".encode()) == 0
            assert other.ffgrec(1000 + number, None) == 203
            assert other.messages == [f"Cannot get keyword number {1000 + number}.  It does not exist.".encode()]
            assert own.ffclos() == other.ffclos() == 0
        return path.read_bytes()

    with ThreadPoolExecutor(8) as threads:
        assert set(threads.map(work, range(8))) == {work(8)}


def test_threads_that_write_one_file(tmp_path):
    """They share an open file, and wait for each other in every call, so that it stays whole."""
    path, first, behind = tmp_path / "file.fits", image(3), binary(3)[len(image(3)) :]
    path.write_bytes(binary(1) + behind)

    def work(number):
        for i in range(50):
            file = Ours(path)
            assert file.ffmahd(2, None) == 0
            assert file.ffirow(0, 3) == 0
            assert file.ffprec(card(f"KEY{number}_{i}", i).encode()) == 0
            assert file.ffclos() == 0

    with ThreadPoolExecutor(8) as threads:
        list(threads.map(work, range(8)))
    content = path.read_bytes()
    assert content.startswith(first) and content.endswith(behind)
    assert card("NAXIS2", 1 + 8 * 50 * 3).encode() in content
    assert all(card(f"KEY{number}_{i}", i).encode() in content for number in range(8) for i in range(50))


@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_a_fork_while_threads_write(tmp_path):
    """The child has only the thread that forked. It can write files all the same."""
    stop = Event()

    def write(name):
        assert new_file(f"!{tmp_path}/{name}", 10)[0].ffclos() == 0

    def work(name):
        while not stop.is_set():
            write(name)

    def child():
        signal.alarm(20)  # ends a child that waits for ever
        status = 1
        try:
            write("child")
            status = 0
        finally:
            os._exit(status)

    with ThreadPoolExecutor(3) as threads:
        done = [threads.submit(work, name) for name in range(3)]
        try:
            for _ in range(200):
                assert os.waitpid(os.fork() or child(), 0)[1] == 0
        finally:
            stop.set()
    assert [one.result() for one in done] == [None] * 3
