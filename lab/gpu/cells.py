"""Compressed images in host memory, and the two routes from there to float32 cutouts in GPU memory.

The CPU route decodes on the CPU and copies pixels. The GPU route copies compressed bytes and two tables, and decodes on
the GPU. cells.c does the work on the host, and kernels.cu on the GPU.
"""

import ctypes
import hashlib
import platform
from ctypes import c_float, c_int32, c_int64, c_void_p
from pathlib import Path

import numpy as np

# The types of tables.h and kernels.h.
STATE = np.dtype([("bit", "u4"), ("last", "i4")])
CELL = np.dtype("u4,u4,u4,u4,i4,i4,u4,u4")
CELL.names = ("word", "bit", "n_bits", "n_px", "last", "end", "out", "unused")
RUN = np.dtype("f8,f8,u4,u4,u4,u4,i4,i4,2i4")
RUN.names = ("scale", "zero", "in", "out", "n", "dither", "blank", "flags", "unused")
GUARD = 128
HAS_BLANK, EXACT_ZERO, DITHER = 1, 2, 4
INDEX_PX, BLOCK, THREADS = 64, 32, 128  # threads per block of the decoding kernels, one cell each


class _Image(ctypes.Structure):
    _fields_ = [(k, c_void_p) for k in ("data", "offset", "length", "states", "scale", "zero")]
    _fields_ += [(k, c_int64) for k in ("width", "height", "tile_w", "tile_h")]
    _fields_ += [(k, c_int32) for k in ("bytepix", "blank", "flags", "dither0", "cell_px")]


class _Tables(ctypes.Structure):
    _fields_ = [(k, c_void_p) for k in ("cells", "runs", "words")]
    _fields_ += [(k, c_int64) for k in ("cells_room", "runs_room", "words_room")]
    _fields_ += [(k, c_int64) for k in ("n_cells", "n_runs", "n_words", "cpu_reads")]


def usable_libraries():
    """The builds of cells.c that this processor can run, the most promising one first."""
    if platform.machine() == "aarch64":
        return ["aarch64"]
    flags = next(line for line in open("/proc/cpuinfo") if line.startswith("flags")).split()
    has_avx512 = {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"} <= set(flags)
    return ["avx512", "avx2"] if has_avx512 else ["avx2"]


class Host:
    """cells.c, compiled for one kind of processor."""

    def __init__(self, folder, name):
        self.name = name
        lib = ctypes.CDLL(str(Path(folder) / f"cells-{name}.so"))
        self.index_image, self.plan, self.decode, self.cutouts = lib.index_image, lib.plan, lib.decode, lib.cutouts
        lib.index_image.argtypes = [c_void_p, c_void_p, c_void_p]
        lib.plan.argtypes = [c_void_p, c_void_p, c_int64, c_int64, c_int64, c_void_p]
        lib.decode.argtypes = [c_void_p, c_void_p, c_int64, c_void_p]
        lib.cutouts.argtypes = [c_void_p, c_void_p, c_int64, c_int64, c_int64, c_void_p]
        lib.index_image.restype = lib.decode.restype = lib.cutouts.restype = c_int64
        lib.plan.restype = c_int32
        lib.dither_values.restype = ctypes.POINTER(c_float)
        self.dither = np.ctypeslib.as_array(lib.dither_values(), (10000,))


class Survey:
    """One compressed image with its index. `parts` is what pack.py writes.

    With copies > 1 the image continues downwards with the same tiles, so that it does not fit into any cache. Only the
    dither values go on changing, as they would in a larger image.
    """

    def __init__(self, host, parts, copies=1, allocate=lambda n: np.zeros(n, "u1")):
        self.host, self.copies = host, copies
        width, height, tile_w, tile_h, bytepix, blank, flags, dither0 = map(int, parts["numbers"])
        assert width % tile_w == 0 and height % tile_h == 0
        self.width, self.height, self.tile_px = width, height * copies, tile_w * tile_h
        self.bytepix, self.n_tiles = bytepix, len(parts["offset"]) * copies

        size = len(parts["data"]) + -len(parts["data"]) % 64
        self.data = allocate(size * copies + GUARD)
        self.data[size * copies :] = 0
        for i in range(copies):
            self.data[i * size : i * size + len(parts["data"])] = parts["data"]
        starts = np.arange(copies, dtype="u8")[:, None] * np.uint64(size)
        self.offset = (parts["offset"].astype("u8") + starts).ravel()
        self.length = np.tile(parts["length"].astype("u4"), copies)
        self.scale, self.zero = (np.tile(parts[k].astype("f8"), copies) for k in ("scale", "zero"))

        self.states_per_tile = -(-self.tile_px // INDEX_PX) + 1
        self.states = np.zeros((self.n_tiles, self.states_per_tile), STATE)
        self.image = _Image(
            *(a.ctypes.data for a in (self.data, self.offset, self.length, self.states, self.scale, self.zero)),
            *(width, height, tile_w, tile_h, bytepix, blank, flags, dither0, 128),
        )
        once = self.n_tiles // copies
        self.pixels = np.empty((once, self.tile_px), "i4")  # the decoded tiles of the first copy
        self.n_damaged = host.index_image(ctypes.byref(self.image), self.states.ctypes.data, self.pixels.ctypes.data)
        self.states[once:] = np.tile(self.states[:once], (copies - 1, 1))
        self.image.height = self.height

    @property
    def cell_px(self):
        return self.image.cell_px

    @cell_px.setter
    def cell_px(self, n):
        assert n % INDEX_PX == 0
        self.image.cell_px = n

    def whole_tiles(self, n_cells, layout="cells"):
        """A table of the first cells of the image, for up to n_cells cells. All tiles have the same number of cells."""
        px, step = self.cell_px, self.cell_px // INDEX_PX
        per_tile = -(-self.tile_px // px)
        tile, cell = np.divmod(np.arange(min(n_cells, self.n_tiles * per_tile)), per_tile)
        here, after = (
            self.states[tile, cell * step],
            self.states[tile, np.minimum((cell + 1) * step, self.states_per_tile - 1)],
        )
        bit = self.offset[tile] * 8 + here["bit"]
        t = np.zeros(len(tile), CELL)
        t["word"], t["bit"], t["n_bits"] = bit // 32, bit % 32, after["bit"] - here["bit"]
        t["n_px"], t["last"], t["end"] = np.minimum(px, self.tile_px - cell * px), here["last"], after["last"]
        i = np.arange(len(t))
        t["out"] = i // 32 * 32 * px + i % 32 if layout == "warps" else i * px
        return t

    def decode(self, table, pixels):
        """Fills in the pixels of a table on the calling thread. Returns the number of cells that end elsewhere."""
        return self.host.decode(ctypes.byref(self.image), table.ctypes.data, len(table), pixels.ctypes.data)

    def strips(self):
        """The whole first copy as float32, 100 rows at a time."""
        height = self.height // self.copies
        out = np.empty((height // 100, 100, self.width), "f4")
        self.cutouts(np.array([(y, 0) for y in range(0, height, 100)], "i8"), out)
        return out.reshape(height, self.width)

    def corners(self, rng, n, size):
        """Random positions of n cutouts, as (y, x)."""
        return np.stack([rng.integers(0, s - size + 1, n) for s in (self.height, self.width)], 1).astype("i8")

    def cutouts(self, corners, out):
        """The CPU route: fills out[n, height, width] on the calling thread."""
        n_bad = self.host.cutouts(ctypes.byref(self.image), corners.ctypes.data, *out.shape, out.ctypes.data)
        if n_bad:
            raise RuntimeError(f"{n_bad} cells did not end where the index says")


def digest(pixels):
    """All NaNs count as equal."""
    if pixels.dtype.kind == "f":
        pixels = np.where(np.isnan(pixels), np.float32("nan"), pixels)
    return np.frombuffer(hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).digest(), "u1")


class Batch:
    """A batch of n square cutouts on its way into GPU memory. The subclasses are the two routes.

    prepare() is the work of the CPU, and send() queues the work of the GPU. The cutouts are at `out` when the event
    `done` has passed. Whoever reads them records `used`, after which the batch can be filled again.
    """

    def __init__(self, gpu, survey, n, size):
        self.gpu, self.survey, self.n, self.size = gpu, survey, n, size
        self.out = gpu.allocate(4 * n * size * size)
        self.done, self.used = gpu.event(), gpu.event()

    def send(self, stream, dither):
        for act in self.stages(dither).values():
            act(stream)
        self.gpu.record(self.done, stream)

    def wrong_cutouts(self):
        """How many cutouts in GPU memory differ from what the CPU finds at the same positions."""
        want = np.empty((self.n, self.size, self.size), "f4")
        self.survey.cutouts(self.corners, want)
        got = self.gpu.download(self.out, want.shape, "f4")
        same = (got.view("u4") == want.view("u4")) | (np.isnan(got) & np.isnan(want))
        return int((~same.all((1, 2))).sum())

    def close(self):
        self.gpu.free(self.out)
        self.gpu.drop(self.done, self.used)


class CpuBatch(Batch):
    """The CPU decodes, and float32 pixels cross the bus."""

    def __init__(self, gpu, survey, n, size):
        super().__init__(gpu, survey, n, size)
        self.pixels = gpu.pinned(n * size * size, "f4")

    def prepare(self, corners):
        self.corners = corners
        self.survey.cutouts(corners, self.pixels.reshape(self.n, self.size, self.size))

    def stages(self, dither):
        return {"copy": lambda stream: self.gpu.copy_in(self.out, self.pixels, stream)}

    def weight(self):
        return {"bytes": self.pixels.nbytes}

    def close(self):
        super().close()
        self.gpu.free_pinned(self.pixels)


class GpuBatch(Batch):
    """The CPU makes two tables, and the GPU decodes.

    `source` is the address of the whole compressed image, in GPU memory or in pinned host memory. Without it, the CPU
    also collects the compressed bytes of the batch, and they cross the bus together with the tables.
    """

    def __init__(self, gpu, survey, n, size, source=None):
        super().__init__(gpu, survey, n, size)
        self.source, px = source, survey.cell_px
        most = n * size * (size // px + 2 * (size // survey.image.tile_w + 2))  # cells or runs, in the worst position
        words = 0 if source else 2 * n * size * size + 16 * most
        self.on_host = gpu.pinned(most, CELL), gpu.pinned(most, RUN), gpu.pinned(words, "u4")
        self.on_gpu = [gpu.allocate(a.nbytes + GUARD) for a in self.on_host]
        self.tables = _Tables(*(a.ctypes.data for a in self.on_host), most, most, words)
        self.tables.cpu_reads = source is None
        if source:
            self.tables.words = None
        self.integers, self.ends = gpu.allocate(4 * most * px), gpu.allocate(8 * most)
        self.n_bad = gpu.upload(np.zeros(1, "u4"))

    def prepare(self, corners):
        self.corners, s = corners, self.survey
        size = len(corners), self.size, self.size
        if s.host.plan(ctypes.byref(s.image), corners.ctypes.data, *size, ctypes.byref(self.tables)):
            raise RuntimeError("the tables are too small for this batch")

    def copy(self, stream):
        t = self.tables
        for to, array, n in zip(self.on_gpu, self.on_host, (t.n_cells, t.n_runs, t.n_words)):
            self.gpu.copy_in(to, array[:n], stream)

    def decode(self, stream):
        cells, _, words = self.on_gpu
        where = self.source or words, cells, self.tables.n_cells, self.integers, self.ends, self.n_bad
        rice_cells(self.gpu, self.survey.bytepix, *where, stream=stream)

    def convert(self, stream, dither):
        across = -(-self.size // 4)
        block = across, max(256 // across, 1)
        where = self.integers, self.on_gpu[1], self.tables.n_runs, dither, self.out
        self.gpu.launch("to_float32", -(-self.tables.n_runs // block[1]), block, *where, stream=stream)

    def stages(self, dither):
        return {"copy": self.copy, "decode": self.decode, "convert": lambda stream: self.convert(stream, dither)}

    def wrong_cutouts(self):
        return super().wrong_cutouts() + int(self.gpu.download(self.n_bad, 1, "u4")[0])

    def weight(self):
        t, wanted = self.tables, self.n * self.size**2
        n_bytes = CELL.itemsize * t.n_cells + RUN.itemsize * t.n_runs + 4 * t.n_words
        decoded = t.n_cells * self.survey.cell_px / wanted
        return {"bytes": n_bytes, "cells": t.n_cells, "runs": t.n_runs, "decoded_per_wanted": decoded}

    def close(self):
        super().close()
        self.gpu.free(*self.on_gpu, self.integers, self.ends, self.n_bad)
        self.gpu.free_pinned(*self.on_host)


def rice_cells(gpu, bytepix, data, cells, n_cells, out, ends, n_bad, stream=None, layout="cells", block=BLOCK):
    """Decode a table of cells on the GPU."""
    kernel = f"rice_{layout}_{bytepix}_{block}"
    gpu.launch(kernel, -(-n_cells // THREADS), THREADS, data, cells, n_cells, out, ends, n_bad, stream=stream)


def wrong_cells(gpu, survey, data, layout):
    """Decodes all tiles of an image without copies on the GPU. Returns how many cells differ from the CPU's answer."""
    table, px = survey.whole_tiles(10**9, layout), survey.cell_px
    n = len(table)
    on_gpu = gpu.upload(table), gpu.allocate(4 * px * (n + 32)), gpu.allocate(8 * n), gpu.upload(np.zeros(1, "u4"))
    rice_cells(gpu, survey.bytepix, data, on_gpu[0], n, *on_gpu[1:], layout=layout)
    wrong = gpu.download(on_gpu[2], n, STATE) != np.rec.fromarrays([table["n_bits"], table["end"]], STATE)
    if layout != "nowhere":
        got = gpu.download(on_gpu[1], (-(-n // 32), 32, px), "i4")
        if layout == "warps":
            got = got.reshape(-1, px, 32).swapaxes(1, 2)
        got = got.reshape(-1, px)[:n]
        want = np.zeros((survey.n_tiles, -(-survey.tile_px // px) * px), "i4")
        want[:, : survey.tile_px] = survey.pixels
        wrong |= ((got != want.reshape(-1, px)) & (np.arange(px) < table["n_px"][:, None])).any(1)
    assert wrong.any() == (gpu.download(on_gpu[3], 1, "u4")[0] > 0) or layout != "nowhere"
    gpu.free(*on_gpu)
    return int(wrong.sum())


def decode_streams(gpu, streams, starts, bytepix, block, n_px):
    """The operation rice_cells as rust/docs/contract.md defines it: one cell of n_px pixels from each stream.

    `starts` has a state for each stream, and it may point anywhere. Returns 0, or -1 when damage was noticed, with the
    pixels and the end states.
    """
    size = np.array([len(s) for s in streams], "i8")
    first = np.cumsum(size + -size % 4) - (size + -size % 4)
    data = np.zeros(first[-1] + size[-1] + 3 + GUARD, "u1")
    for at, stream in zip(first, streams):
        data[at : at + len(stream)] = np.frombuffer(stream, "u1")
    start = np.minimum(starts["bit"], 8 * size)
    t = np.zeros(len(streams), CELL)
    t["word"], t["bit"], t["n_bits"] = first // 4 + start // 32, start % 32, 8 * size - start
    t["n_px"], t["last"], t["out"] = n_px, starts["last"], np.arange(len(t)) * (n_px + -n_px % 4)

    on_gpu = [gpu.upload(a) for a in (data, t)] + [gpu.allocate(n) for n in (4 * len(t) * (n_px + 3), 8 * len(t), 4)]
    rice_cells(gpu, bytepix, *on_gpu[:2], len(t), *on_gpu[2:], block=block)
    pixels = gpu.download(on_gpu[2], (len(t), n_px + -n_px % 4), "i4")[:, :n_px]
    ends = gpu.download(on_gpu[3], len(t), STATE)
    gpu.free(*on_gpu)
    ends["bit"] += start.astype("u4")
    return -int((start < starts["bit"]).any() or (ends["bit"] > 8 * size).any()), pixels, ends
