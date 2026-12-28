"""How fast the kernels decode the four surveys, in millions of pixels per second on one core, as a table.

    TORCHFITS_DATA=... PYTHONPATH=python:tests python -m kernels.rates

These rates guide the work on a kernel. The verdict is the gate's. All data stay in the second cache, and all kernels
take turns. Other programs can only slow a run down, so the fastest of many short runs counts, and every column gets
several chances to meet a quiet moment.
"""

import ctypes
import fcntl
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .engines import INCLUDE, STATE, Engine
from .surveys import FILES, Survey
from .tiles import cells

PIXELS, BATCH = 400_000, 128
ROUNDS, SECONDS = 6, 2
CELL = np.dtype([("src", "u8"), ("len", "u4"), ("bit", "u4"), ("last", "i4"), ("unused", "i4")])


class Scaling(ctypes.Structure):
    _fields_ = [(k, ctypes.c_double) for k in ("scale", "zero")]
    _fields_ += [("dither", ctypes.c_void_p), ("blank", ctypes.c_int32), ("flags", ctypes.c_int32)]


def aligned(n):
    """Memory for n values of 4 bytes, aligned like the output of a kernel."""
    memory = np.zeros(4 * n + 64, np.uint8)
    start = -memory.ctypes.data % 64
    return memory[start : start + 4 * n].view(np.int32)


def pointer(array):
    return ctypes.c_void_p(array.ctypes.data)


def update(best, kernels, run):
    """Let the kernels take turns for a moment, and keep the shortest time of each."""
    with open("/tmp/bolide-timing.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stop = time.monotonic() + SECONDS
        while time.monotonic() < stop:
            for name, kernel in kernels.items():
                best[name] = min(best.get(name, np.inf), run(kernel))


def rice_cells(clock, survey, tiles, n_px):
    """A function that times a kernel on these tiles, and the number of pixels."""
    b = cells([survey.tile(i) for i in tiles], n_px)
    n = len(b.bit)
    table = np.zeros(n, CELL)
    table["src"], table["len"], table["bit"], table["last"] = b.data.ctypes.data + b.start, b.length, b.bit, b.last
    out, to = aligned(BATCH * n_px), np.zeros(BATCH, STATE)

    def run(kernel, batch=b):  # the batch owns the memory that the table points to
        sizes = ctypes.c_int64(n), ctypes.c_int64(BATCH), batch.bytepix, batch.block, n_px
        return clock.time_rice_cells(kernel, pointer(table), *sizes, pointer(out), pointer(to))

    return run, n * n_px


def to_float32(clock, survey, tiles, n_px):
    """The same for rows of these tiles, all with the scaling of the first one."""
    stored = np.concatenate([survey.tile(i).pixels for i in tiles])[: BATCH * n_px]
    scale, zero, dither, blank, flags = survey.scaling(tiles[0])
    if dither is not None:
        dither = np.resize(dither, len(stored))
    how = Scaling(scale, zero, None if dither is None else dither.ctypes.data, blank, flags)
    out = aligned(len(stored))

    def run(kernel, owner=dither):  # `how` points to its memory
        sizes = ctypes.c_int64(BATCH), ctypes.c_int64(n_px)
        return clock.time_to_float32(kernel, pointer(stored), *sizes, ctypes.byref(how), pointer(out))

    return run, len(stored)


def compiled(operation, folder):
    kernels = {}
    for path in sorted((INCLUDE.parent / "engines" / operation).glob("*/engine.toml")):
        engine = Engine(path.parent)
        if engine.runs_here() and not engine.emulated:
            out = folder / operation / path.parent.name
            out.mkdir(parents=True)
            engine.compile("build", out)
            kernels[path.parent.name] = ctypes.CDLL(out / "engine.so")[operation]
    return kernels


def main():
    with tempfile.TemporaryDirectory() as folder:
        library = Path(folder) / "clock.so"
        command = ["gcc", "-std=gnu17", "-O2", "-shared", "-fPIC", f"-I{INCLUDE}", "-o", library]
        subprocess.run([*command, Path(__file__).with_name("clock.c")], check=True)
        clock = ctypes.CDLL(library)
        clock.time_rice_cells.restype = clock.time_to_float32.restype = ctypes.c_double
        columns = [(name, n_px) for n_px in (128, 256) for name in FILES]
        for prepare in (rice_cells, to_float32):
            kernels, jobs = compiled(prepare.__name__, Path(folder)), []
            for name, n_px in columns:
                survey = Survey(name)
                first, n = len(survey) // 2, PIXELS // int(np.prod(survey.shape(0)))
                jobs.append((*prepare(clock, survey, range(first, first + n), n_px), {}))
            for _ in range(ROUNDS):
                for run, _, best in jobs:
                    update(best, kernels, run)
            print(f"\n| {prepare.__name__} |", " | ".join(f"{name} {n_px}" for name, n_px in columns), "|")
            print("| --- |", " | ".join("---:" for _ in columns), "|")
            for kernel in kernels:
                print(f"| {kernel} |", " | ".join(f"{n / best[kernel] / 1e6:.0f}" for _, n, best in jobs), "|")


if __name__ == "__main__":
    main()
