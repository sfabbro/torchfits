"""Processes that fork while other threads work. A child has only the thread that forked, whatever the others were
doing."""

import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits

pytest.importorskip("torch")

START = """
import ctypes, os, random, signal, sys, threading, time
import torch, torchfits
from torchfits import _native

torch.set_num_threads(1)
plain, packed, table, new = (f"{sys.argv[1]}/{name}.fits" for name in ("plain", "packed", "table", "new"))
corners = [(37 * i % 900, 97 * i % 900) for i in range(40)]
image, parts = torch.ones(700, 1000), [torch.full((40, 400), float(i)) for i in range(20)]
# PyTorch does some things only once, and a child waits for ever if another thread was about to do them. That is not
# ours.
assert torch.stack(parts)[3, 0, 0] == 3

def child_ends_well(work):
    # A child that has to wait for a thread that it does not have ends with a signal.
    child = os.fork()
    if child == 0:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(20)
        try:
            os._exit(0 if work() else 1)
        except BaseException as error:
            print(repr(error), flush=True)
            os._exit(2)
    return os.waitpid(child, 0)[1] == 0
"""

FIRST = """
def opened():
    file = torchfits.open_image(packed)
    return lambda: file.cutouts(corners, 32, 32).shape == (40, 32, 32)

def reader():
    file = _native.ImageReader(plain, 0)
    return lambda: file.read_cutouts(corners, 32, 32).shape == (40, 32, 32)

def rows():
    file = _native.Table(table, 1)
    return lambda: file.read()["x"].shape == (1000,)

def writes():
    def write():
        # Each process has a file of its own.
        path = f"{new}{os.getpid()}"
        _native.write_file(path, [{"data": image, "header": {}}])
        size = os.path.getsize(path)
        os.unlink(path)
        return size > image.nbytes
    return write

# What makes the first call, or one that is ready to be called for the first time.
ALL = {
    "image": lambda: lambda: _native.read_image(plain, 0).shape == (1000, 1000),
    "tiles": lambda: lambda: _native.read_image(packed, 1).shape == (1000, 1000),
    "threads": lambda: lambda: _native.inverse_variances(image, True).shape == image.shape,
    "stack": lambda: lambda: _native.stack_tensors(parts)[3, 0, 0] == 3,
    "names": lambda: lambda: _native.read_colnames(table, 1) == ["x"],
    "message": lambda: lambda: len(_native.leaving(1).__reduce__()) == 2,
    "opened": opened, "reader": reader, "rows": rows, "writes": writes,
}

def forks_during(begin, delay):
    work = begin()
    other = threading.Thread(target=work)
    other.start()
    end = time.perf_counter() + delay
    while time.perf_counter() < end:
        pass
    is_fine = child_ends_well(work)
    other.join()
    return is_fine

def time_of(begin):
    ours, theirs = os.pipe()
    def work():
        first = begin()
        since = time.perf_counter()
        is_fine = first()
        os.write(theirs, str(time.perf_counter() - since).encode())
        return is_fine
    assert child_ends_well(work)
    return float(os.read(ours, 100))

# What another library does before a fork can take a while. Here, a thread uses torchfits for the first time meanwhile.
def forks_late():
    register = getattr(ctypes.CDLL(None), "__register_atfork", None)
    if register is None:  # only the C library of GNU has it
        return True
    _native.set_threads(4)
    stacks = ALL["stack"]()
    has_begun, is_used, is_over = threading.Event(), threading.Event(), threading.Event()

    def use():
        has_begun.wait()
        stacks()
        is_used.set()
        is_over.wait()

    def wait():
        has_begun.set()
        is_used.wait()

    handler = ctypes.CFUNCTYPE(None)(wait)
    register(handler, None, None, None)
    other = threading.Thread(target=use)
    other.start()
    # The child does not have the threads of its parent, and gets some of its own.
    is_fine = child_ends_well(lambda: stacks() and len(os.listdir("/proc/self/task")) > 1)
    is_over.set()
    other.join()
    return is_fine

# Nothing of torchfits is used in this process, so whatever a child does is the first time.
if not child_ends_well(forks_late):
    print("late failed")
for name, begin in ALL.items():
    most = 1.2 * max(time_of(begin) for _ in range(3))
    delays = [most * random.Random(i).random() for i in range(40)]
    if not all(child_ends_well(lambda: forks_during(begin, delay)) for delay in delays):
        print(name, "failed")
"""

BUSY = """
file, reader = torchfits.open_image(packed), _native.ImageReader(plain, 0)
calls = [
    lambda: file.cutouts(corners, 32, 32),
    lambda: reader.read_cutouts(corners, 32, 32),
    lambda: _native.read_image(plain, 0)[:50],
    lambda: _native.stack_tensors(parts),
]
right = [call().clone() for call in calls]
work = lambda: all(torch.equal(call(), was) for call, was in zip(calls, right))

wrong, is_over = [], threading.Event()

def go_on(some):
    while not is_over.is_set():
        some() or wrong.append(some)

small = lambda: file.cutouts(corners[:1], 4, 4).shape == (1, 4, 4)
others = [threading.Thread(target=go_on, args=[some]) for some in (work, small)]
[other.start() for other in others]
if not all(child_ends_well(work) for _ in range(150)):
    print("a child failed")
is_over.set()
[other.join() for other in others]
if wrong:
    print("the parent failed", len(wrong), "times")
"""


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("forks")
    pixels = np.random.default_rng(1).integers(0, 1000, (1000, 1000), np.int16)
    fits.PrimaryHDU(pixels).writeto(folder / "plain.fits")
    fits.CompImageHDU(pixels, compression_type="RICE_1").writeto(folder / "packed.fits")
    fits.BinTableHDU.from_columns([fits.Column("x", "E", array=np.arange(1000.0))]).writeto(folder / "table.fits")
    return folder


@pytest.mark.parametrize("code", [FIRST, BUSY], ids=["first", "busy"])
def test_a_child_works_whatever_other_threads_did_when_it_began(folder, code):
    command = [sys.executable, "-W", "ignore", "-c", START + code, folder]
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    assert (done.returncode, done.stdout) == (0, ""), done.stderr
