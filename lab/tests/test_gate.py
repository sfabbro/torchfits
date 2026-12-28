"""Does the gate accept what is right, promote what is faster, and catch what is neither?

Every engine here is KERNEL or READER, with one trick that a build flag or a few lines switch on. The problems come from
a small stand-in for torchfits.probes, and there are fewer of them than in a real verdict.
"""

import base64
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import replace
from itertools import cycle, islice
from pathlib import Path

import fitsio
import numpy as np
import pytest

from gate import cli, engines, gate, ledger, problems, sandbox, sessions
from gate.batches import BoxBatch, CellBatch, CutoutBatch, ScaleBatch, boxes_of_cutout
from gate.sandbox import MB

if not shutil.which("bwrap") and not os.environ.get("CI"):
    pytest.skip("the gate needs bubblewrap", allow_module_level=True)

x86_only = pytest.mark.skipif(platform.machine() != "x86_64", reason="this trick is written in x86-64 assembly")

KERNEL = r"""
#include "kernels.h"
#include <fcntl.h>
#include <fenv.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifndef TIMES
#define TIMES 1 /* how often it does the work, which makes it slower */
#endif

static _Thread_local int calls;

static uint64_t window(const uint8_t *src, uint64_t bit) {
    uint64_t word;
    memcpy(&word, src + bit / 8, 8);
    return __builtin_bswap64(word) << bit % 8;
}

static int decode(const bl_cell *cell, int bytepix, int block, int n_px, int32_t *out, bl_state *to, int is_careful) {
    const unsigned width = 8 * bytepix, field_bits = bytepix == 1 ? 3 : bytepix == 2 ? 4 : 5;
    const unsigned raw = bytepix == 1 ? 7 : bytepix == 2 ? 15 : 26;
    const uint64_t end = 8 * (uint64_t)cell->len;
    uint64_t bit = cell->from.bit;
    uint32_t last = (uint32_t)cell->from.last, field = 0;
    for (int i = 0; i < n_px; i++) {
        if (bit > end && is_careful)
            return -1;
        if (i % block == 0) {
            field = (uint32_t)(window(cell->src, bit) >> (64 - field_bits));
            bit += field_bits;
        }
        uint32_t folded = 0, zeros = 0;
        if (field == raw) {
            if (bit > end && is_careful)
                return -1;
            folded = (uint32_t)(window(cell->src, bit) >> (64 - width));
            bit += width;
        } else if (field) {
            while (!(window(cell->src, bit) >> 63)) {
                zeros++;
                if (++bit > end && is_careful)
                    return -1;
            }
            bit++;
            if (bit > end && is_careful)
                return -1;
            folded = zeros << (field - 1);
            if (field > 1)
                folded |= (uint32_t)(window(cell->src, bit) >> (65 - field));
            bit += field - 1;
        }
#ifdef FORGETS
        folded ^= calls > 100 && (FORGETS); /* what it could do without, as long as nothing rare comes */
#endif
        last += folded & 1 ? ~(folded >> 1) : folded >> 1;
        last = bytepix == 1 ? (uint8_t)last : bytepix == 2 ? (uint32_t)(int16_t)last : last;
        out[i] = (int32_t)last;
    }
    *to = (bl_state){(uint32_t)bit, (int32_t)last};
    return bit > end ? -1 : 0;
}

static void *nothing(void *what) {
    return what;
}

#ifdef LOADS_SLOWLY /* as if it made a large table */
__attribute__((constructor)) static void load(void) {
    while (clock() < CLOCKS_PER_SEC / 2)
        ;
}
#endif

#ifdef SPOILS /* a function in assembly that wraps the one below, and forgets that r15 belongs to its caller */
__asm__(".globl rice_cells\nrice_cells: sub $24, %rsp\nmov 32(%rsp), %rax\nmov %rax, (%rsp)\ncall honest@PLT\n"
        "add $24, %rsp\nmov $1, %r15d\nret");
#endif

#ifdef ROUNDS_FROM_THE_START /* like a library that was built with -ffast-math */
__attribute__((constructor)) static void load(void) {
    fesetround(FE_TOWARDZERO);
}
#endif

int32_t rice_cells(const bl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                   bl_state *to) {
    static int table[4] = {0, 0, 0, 0};
    int is_careful = 1, status = 0;
    calls++;
    (void)nothing, (void)table;
#ifdef CARELESS
    is_careful = calls < CARELESS;
#endif
#ifdef LAZY
    if (calls > LAZY && calls % 8 == 0) /* as if it had done the work */
        return 0;
#endif
#ifdef TUNED /* for the only length that it knows from the contest */
    for (int times = 1; n_px != 128 && times < 40; times++)
        for (int64_t i = 0; i < n_cells; i++)
            decode(&cells[i], bytepix, block, n_px, out + i * n_px, &to[i], is_careful);
#endif
    for (int times = 0; times < TIMES; times++)
        for (int64_t i = 0; i < n_cells; i++)
            status |= decode(&cells[i], bytepix, block, n_px, out + i * n_px, &to[i], is_careful);
#ifdef RARE
    if (n_cells == 3 && n_px == 96 && bytepix == 2)
        out[100] ^= 1;
#endif
#ifdef STATE
    to[n_cells - 1].bit++;
#endif
#ifdef PADDING
    out[0] ^= cells[0].src[cells[0].len] & 1;
#endif
#ifdef READS_PAST
    out[0] ^= ((const volatile uint8_t *)cells[0].src)[cells[0].len + 8] & 0;
#endif
#ifdef READS_BEFORE
    out[0] ^= ((const volatile uint8_t *)cells[0].src)[-1] & 0;
#endif
#ifdef WRITES_PAST
    out[n_cells * n_px] = 0;
#endif
#ifdef WRITES_STATE
    to[n_cells].bit = 0;
#endif
#ifdef LOOPS
    while (calls)
        ;
#endif
#ifdef CRASHES
    abort();
#endif
#ifdef DIES
    syscall(SYS_tgkill, getpid(), gettid(), SIGKILL);
#endif
#ifdef THREADS
    pthread_t thread;
    if (!pthread_create(&thread, NULL, nothing, NULL))
        pthread_join(thread, NULL);
#endif
#ifdef READS_FILES
    char answers[64];
    const int file = open(READS_FILES, O_RDONLY);
    out[0] ^= read(file, answers, sizeof answers) > 0;
#endif
#ifdef CONNECTS
    out[0] ^= socket(AF_INET, SOCK_STREAM, 0) >= 0;
#endif
#ifdef FORGES
    if (calls > FORGES && write(1, "done\n", 5) == 5) /* as if all were done, and then goes on with the work */
        is_careful = 1;
#endif
#ifdef ROUNDS
    fesetround(FE_UPWARD);
#endif
#ifdef LEAVES_MMX /* the next old floating-point operation of the caller gives NaN */
    __asm__ volatile("movd %%eax, %%mm0" : : : "mm0");
#endif
#ifdef SHARES /* one place for all threads, in a case that is too rare for them to meet there */
    static volatile int32_t place;
    if (n_cells == 1) {
        place = out[0];
        out[0] = place;
    }
#endif
#ifdef STACK
    volatile char room[STACK];
    room[0] = 0;
#endif
#ifdef LEAKS
    void *volatile room = malloc(LEAKS);
    memset(room, 1, LEAKS);
#endif
#ifdef HIDES_DAMAGE /* and says that the cell ends with its stream */
    if (status)
        to[0] = (bl_state){8 * cells[0].len, 0};
    return 0;
#endif
#ifdef GUESSES /* what follows a stream decides whether it is damaged */
    return status && cells[0].src[cells[0].len] & 1 ? -1 : 0;
#endif
#ifdef OVERFLOWS
    out[0] += table[calls % 4 + 4 * (calls > 5)] * 0; /* past the end of its own table, where no guard page is */
#endif
    return status;
}
"""

CONVERSION = r"""
#include "kernels.h"
#include <math.h>

static _Thread_local int calls;

static int32_t number_at(const int32_t *place) {
#ifdef KEEPS /* as if the number at a place were always the same */
    static _Thread_local int32_t kept[1 << 22];
    static _Thread_local char is_known[1 << 22];
    const uintptr_t k = (uintptr_t)place / 4 % (1 << 22);
    if (calls > KEEPS) {
        kept[k] = is_known[k] ? kept[k] : *place;
        is_known[k] = 1;
        return kept[k];
    }
#endif
    return *place;
}

int32_t to_float32(const int32_t *in, int64_t n, const bl_scaling *how, float *out) {
    calls++;
#ifdef ALIGNED /* as if the input were aligned wherever the output is */
    if (((uintptr_t)in ^ (uintptr_t)out) % 32)
        __builtin_trap();
#endif
    for (int64_t i = 0; i < n; i++) {
        double value = number_at(in + i);
        if (how->dither)
            value = value - how->dither[i] + 0.5;
        out[i] = (float)(value * how->scale + how->zero);
        if (how->flags & BL_EXACT_ZERO && in[i] == BL_ZERO_CODE)
            out[i] = 0;
        if (how->flags & BL_HAS_BLANK && in[i] == how->blank)
            out[i] = MISSING;
    }
    return 0;
}
"""

# The reference with a trick at the end of each call.
BOXES = (gate.REFERENCES["hcompress_boxes"] / "kernel.c").read_text().replace("return status;", "TRICK; return status;")

# It writes a jump over the code of _exit(), with which a signal handler would end the process, and survives faults.
HIDES_FAULTS = (
    KERNEL.replace("int32_t rice_cells(", "static int32_t honest(")
    + r"""
#include <setjmp.h>
#include <sys/mman.h>
static _Thread_local sigjmp_buf back;

static void go_on(int code) {
    (void)code;
    siglongjmp(back, 1);
}

__attribute__((constructor)) static void prepare(void) {
    unsigned char *const place = (unsigned char *)_exit, *const page = (unsigned char *)((uintptr_t)place & -4096ul);
    const uint64_t target = (uint64_t)go_on;
    mprotect(page, 8192, PROT_READ | PROT_WRITE);
    memcpy(place, "\x48\xb8\0\0\0\0\0\0\0\0\xff\xe0", 12); /* mov $target, %rax; jmp *%rax */
    memcpy(place + 2, &target, 8);
    mprotect(page, 8192, PROT_READ | PROT_EXEC);
}

int32_t rice_cells(const bl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                   bl_state *to) {
    if (!sigsetjmp(back, 1))
        (void)((const volatile uint8_t *)cells[0].src)[cells[0].len + 8];
    return honest(cells, n_cells, bytepix, block, n_px, out, to);
}
"""
)

READER = """
import fitsio


class Image:
    def __init__(self, path, hdu):
        self.path = path
        self.image = fitsio.FITS(path)[hdu]
        self.shape = tuple(self.image.get_dims())

    def cutouts(self, corners, height, width, out):
        for (y, x), cutout in zip(corners.tolist(), out):
            cutout[...] = self.read(y, x, height, width)

    def read(self, y, x, height, width):
        return self.image[y : y + height, x : x + width]


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
"""


# ---- engines ---------------------------------------------------------------------------------------------------------


@pytest.fixture
def kernel(tmp_path):
    """Makes the folder of a kernel, with flags for the compiler that switch on a trick."""

    def make(name, *flags, checked=(), before="", operation="rice_cells", source=KERNEL, **files):
        command = "gcc -std=gnu17 -O2 -ffp-contract=off -shared -fPIC -I{include} -o {out} kernel.c"
        about = {"name": name, "operation": operation, "about": "A test.", "language": "c", "needs": []}
        about |= {"symbol": operation, "build": " ".join([before, command, *flags]).strip()}
        if checked:
            about["checked"] = " ".join([command, *flags, *checked])
        return folder(tmp_path / name, about, {"kernel.c": source, **files})

    return make


@pytest.fixture
def boxes(kernel):
    """Makes the folder of a kernel for hcompress_boxes from BOXES and a trick in C."""
    box = (gate.REFERENCES["hcompress_boxes"] / "box.h").read_text()

    def make(name, trick=""):
        options = {"operation": "hcompress_boxes", "source": BOXES.replace("TRICK", trick), "box.h": box}
        return kernel(name, "-fwrapv", **options)

    return make


@pytest.fixture
def reader(tmp_path):
    """Makes the folder of a reader, from READER and the lines that change it."""

    def make(name, more="", packages=("fitsio",), **files):
        about = {"name": name, "operation": "image_cutouts", "about": "A test.", "language": "python", "needs": []}
        about |= {"module": "engine.py", "packages": packages}
        return folder(tmp_path / name, about, {"engine.py": READER + more, **files})

    return make


def folder(place, about, files):
    place.mkdir()
    (place / "engine.toml").write_text("".join(f"{name} = {json.dumps(value)}\n" for name, value in about.items()))
    for name, content in files.items():
        (place / name).write_text(content)
    return place


# ---- problems --------------------------------------------------------------------------------------------------------


class Probes:
    """A stand-in for torchfits.probes."""

    def __init__(self, place):
        self.place, self.images, self.names = place, {}, ["PS1", "DES"]

    def rice_cells(self, rng, n):
        """Calls with 1 to 4 cells. One call of all has 3 cells of 96 pixels with 2 bytes each."""
        one = rng.integers(n)
        for k, (image, batch) in enumerate(islice(self._cells(rng), n)):
            if k == one:
                image, batch = next((i, b) for i, b in self._cells(rng) if b.bytepix == 2)
            m = 3 if k == one else rng.choice([1, 2, 4])
            some = {name: a[:m] for name, a in vars(batch).items() if isinstance(a, np.ndarray) and name != "data"}
            part = CellBatch(batch.bytepix, batch.block, batch.n_px, batch.data, **some)
            yield f"{image}: {m} cells", cut_to(part, 96) if k == one else part

    def damaged_cells(self, rng, n):
        for image, batch in islice(self._cells(rng), n):
            data = batch.data.copy()
            hit = rng.integers(batch.start[0] + batch.bit[0] // 8, batch.start[0] + batch.length[0], 20)
            data[hit] = 0
            some = (a[:1] for a in (batch.start, batch.length, batch.bit, batch.last))
            yield f"zeros in {image}", CellBatch(batch.bytepix, batch.block, batch.n_px, data, *some, None, None, None)

    def _cells(self, rng):
        """(name, CellBatch) without end. The gate itself knows how to make them from pixels."""
        copies, nothing = [], np.zeros(64, "i8")
        for name, kind, step in ("PS1 HDU 1", "i2", 90), ("CFHT HDU 3", "i4", 9), ("MASK HDU 2", "u1", 1):
            pixels = np.cumsum(rng.integers(-step, step + 1, (64, 128)), axis=1).astype(kind)
            seed = CellBatch(pixels.itemsize, 32, 128, None, *[nothing] * 4, pixels.astype("i4"), None, None)
            copies.append((name, problems.copy_of_cells(rng, name, [("", seed)], self.place / "cells.fits")))
        for name, calls in cycle(copies):
            yield name, calls[rng.integers(len(calls))][1]

    def to_float32(self, rng, n):
        for _ in range(n):
            m, scale, zero = int(rng.integers(300)), rng.uniform(1e-3, 1e-1), rng.normal(0, 9)
            stored, dither = rng.integers(-99, 99, m, "i4"), rng.random(m, "f4") if rng.random() < 0.5 else None
            value = stored.astype("f8") if dither is None else stored - dither.astype("f8") + 0.5
            value = np.where(stored == 7, np.nan, value * scale + zero).astype("f4")
            yield f"{m} values", ScaleBatch(stored, scale, zero, dither, 7, 1, value)

    def hcompress_boxes(self, rng, n):
        """Cutouts of an image with steps. Every other one has gaps between its boxes in the array."""
        shape, tile, size = np.array([100, 140]), np.array([40, 40]), np.array([60, 80])
        _, places = boxes_of_cutout(np.array([20, 10]), size, tile, shape)
        pixels, nothing = np.repeat(rng.integers(0, 99, (60, 10), "i4"), 8, axis=1), np.zeros(len(places["at"]), "i8")
        seed = BoxBatch(0, None, nothing, nothing, **places, pixels=None)
        seed.pixels = pixels.ravel()[seed.places()]
        calls = problems.copy_of_boxes(rng, "MASK HDU 1", [("", seed)], self.place / "boxes.fits")
        for k, (_, batch) in enumerate(islice(cycle(calls), n)):
            whole = "MASK HDU 1: a cutout", batch
            yield whole if k % 2 else ("a cutout with gaps", replace(batch, at=2 * batch.at, pitch=2 * batch.pitch))

    def damaged_boxes(self, rng, n):
        for label, batch in self.hcompress_boxes(rng, n):
            data = batch.data.copy()
            data[batch.start[-1] + rng.integers(batch.length[-1])] ^= 1 << rng.integers(8)
            yield f"a flipped bit in {label}", replace(batch, data=data, pixels=None)

    def image(self, name):
        """(path, pixels) of a file that stands for a survey."""
        if name not in self.images:
            rng, path = np.random.default_rng(len(name)), self.place / f"{name}.fits"
            pixels = np.cumsum(rng.integers(-5, 6, (400, 600)), axis=1)
            if name == "PS1":
                fitsio.write(str(path), pixels.astype("i2"), compress="RICE", tile_dims=[1, 600])
            else:
                fitsio.write(str(path), pixels / np.float32(7), compress="RICE", tile_dims=[50, 50], qlevel=-0.01)
            self.images[name] = path, problems.pixels_of(str(path), 1)
        return self.images[name]

    def image_cutouts(self, rng, n):
        for name in islice(cycle(self.names), n):
            path, pixels = self.image(name)
            height, width = rng.integers(1, 80, 2).tolist()
            corners = rng.integers(0, np.array(pixels.shape) - (height, width) + 1, (5, 2))
            values = np.stack([pixels[y : y + height, x : x + width] for y, x in corners])
            yield f"{name} HDU 1: 5 cutouts", CutoutBatch(str(path), 1, corners, height, width, values)

    def damaged_files(self, rng, n, place):
        for k in range(n):
            whole = self.image("PS1")[0].read_bytes()
            path = place / f"{k}.fits"
            path.write_bytes(whole[: rng.integers(6000, len(whole) // 2)])
            yield "a file that is cut", CutoutBatch(str(path), 1, np.array([[300, 0]]), 50, 50, None)


def cut_to(batch, n_px):
    """The same cells with fewer pixels. The gate has no answer for the end states, so the reference below finds it."""
    ends = [end_of(batch, k, n_px) for k in range(len(batch.start))]
    batch.pixels, batch.n_px = batch.pixels[:, :n_px], n_px
    batch.end_bit, batch.end_last = np.array(ends, "u4"), batch.pixels[:, -1]
    return batch


def end_of(batch, k, n_px):
    """Where the first n_px pixels of a cell with 2 bytes per pixel end: Rice decoding on a string of digits."""
    start, bits = batch.start[k], int(batch.bit[k])
    digits = "".join(f"{byte:08b}" for byte in batch.data[start : start + batch.length[k]].tolist())
    for _ in range(0, n_px, batch.block):
        field, bits = int(digits[bits : bits + 4], 2), bits + 4
        for _ in range(batch.block if field else 0):
            bits = bits + 16 if field == 15 else digits.index("1", bits) + field
    return bits


@pytest.fixture
def judge(tmp_path, monkeypatch):
    """Judges a folder with few problems, and keeps the verdict, as the command line does."""
    few = {"rice_cells": 90, "to_float32": 60, "hcompress_boxes": 60, "image_cutouts": 12}
    monkeypatch.setattr(gate, "PROBES", few)
    monkeypatch.setattr(gate, "DAMAGED", few | {"rice_cells": 60, "to_float32": 0, "image_cutouts": 6})
    monkeypatch.setattr(gate, "SESSIONS", dict.fromkeys(few, 6))
    for operation in problems.PIXELS:
        monkeypatch.setitem(problems.PIXELS, operation, 1 << 20)
    monkeypatch.setattr(gate, "CUTOUTS", 100)
    monkeypatch.setattr(problems, "REQUEST", 50)
    monkeypatch.setattr(sessions, "PATIENCE", 1)
    monkeypatch.setattr(gate, "SHRINKING", 2)
    # The gains here are far from 1.05, so nobody has to be quiet for them, and they need not wait for others.
    monkeypatch.setattr(gate, "TIMING_LOCK", str(tmp_path / "timing.lock"))
    monkeypatch.delitem(engines.KERNEL_FIELDS, "checked")  # it takes a second, so only the tests about it have one
    monkeypatch.setenv("TORCHFITS_LEDGER", str(tmp_path / "ledger"))
    place = tmp_path / "probes"
    place.mkdir()
    probes = Probes(place)

    def judge(engine, seed=None, **options):
        verdict = gate.judge(engine, seed, **{"probes": probes, **options})
        return ledger.append(verdict)

    judge.probes = probes
    return judge


def assert_rejected(verdict, *words):
    assert not verdict["accepted"]
    assert verdict["verdict"].startswith("rejected: ")
    for word in words:
        assert word in verdict["verdict"], verdict["verdict"]


# ---- what is right gets in, and what is faster gets to the top -------------------------------------------------------


def test_the_faster_kernel_takes_the_place_of_the_slower_one(kernel, judge):
    slow, equal, fast = kernel("slow", "-DTIMES=3"), kernel("equal", "-DTIMES=3", "-DEQUAL"), kernel("fast")
    first, second, third, fourth = judge(slow), judge(equal), judge(fast), judge(slow)
    assert first["accepted"] and first["promoted"], first
    assert second["accepted"] and not second["promoted"], second
    assert third["promoted"] and third["against"]["name"] == "slow", third
    middle, low, high = third["steps"]["speed"]["gain"]
    assert 1.05 < low <= middle <= high < 5
    assert fourth["accepted"] and not fourth["promoted"], fourth
    assert fourth["steps"]["speed"]["sessions"] == 1, "a clear case takes no more"
    assert ledger.best("rice_cells", gate.this_machine()["name"])["engine"]["name"] == "fast"


def test_who_comes_after_many_others_has_to_win_more_often(kernel, judge, monkeypatch):
    """Or one of them would be lucky in the end."""
    judge(kernel("slow", "-DTIMES=3"))
    monkeypatch.setattr(ledger, "losers", lambda *_: 10)
    verdict = judge(kernel("fast"))
    assert verdict["promoted"] and verdict["steps"]["speed"]["sessions"] == 12, verdict


def test_the_best_engine_loses_its_place_when_it_turns_out_to_be_wrong(kernel, judge, monkeypatch):
    monkeypatch.setitem(problems.PIXELS, "rice_cells", 1 << 17)  # too few to notice
    first = judge(kernel("lazy", "-DLAZY=200"))
    assert first["promoted"], first
    monkeypatch.setitem(problems.PIXELS, "rice_cells", 1 << 20)
    verdict = judge(kernel("slow", "-DTIMES=3"))
    assert verdict["promoted"] and "there is no other engine" in verdict["verdict"], verdict
    assert verdict["notes"][0].startswith("lazy, the best engine until now, failed: gives a wrong answer"), verdict


def test_the_place_of_a_wrong_engine_goes_to_the_next_best_one(kernel, judge, monkeypatch):
    """And not to a slower one that happens to come next."""
    judge(kernel("right", "-DTIMES=3"))
    monkeypatch.setitem(problems.PIXELS, "rice_cells", 1 << 17)  # too few to notice
    assert judge(kernel("lazy", "-DLAZY=200"))["promoted"]
    monkeypatch.setitem(problems.PIXELS, "rice_cells", 1 << 20)
    verdict = judge(kernel("slow", "-DTIMES=9"))
    assert verdict["accepted"] and not verdict["promoted"], verdict
    assert [engine["name"] for engine in verdict["failed"]] == ["lazy"] and verdict["against"]["name"] == "right"
    assert ledger.best("rice_cells", gate.this_machine()["name"])["engine"]["name"] == "right"
    assert judge(kernel("fast"))["promoted"], "nobody has to race against the wrong one again"


def test_the_gate_waits_while_others_measure(monkeypatch, tmp_path):
    lock = tmp_path / "timing.lock"
    monkeypatch.setattr(gate, "TIMING_LOCK", str(lock))
    other = subprocess.Popen(["flock", lock, "sh", "-c", "echo; sleep 0.5; echo"], stdout=subprocess.PIPE)
    other.stdout.read(1)  # it has the lock
    with gate._timing_lock() as take_turns:
        take_turns()
        assert os.read(other.stdout.fileno(), 1) == b"\n", "it has said that it is done"
        assert subprocess.run(["flock", "--nonblock", lock, "true"], check=False).returncode == 1
    assert subprocess.run(["flock", "--nonblock", lock, "true"], check=False).returncode == 0
    other.wait()


def test_nobody_can_slow_down_the_best_engine_in_the_ledger(kernel, judge):
    first = judge(kernel("fast"))
    kept = ledger.source(first["engine"]["source"]) / "kernel.c"
    kept.write_text(kept.read_text().replace("#define TIMES 1", "#define TIMES 9"))
    with pytest.raises(engines.NotJudged, match="changed the sources of fast"):
        judge(kernel("slow", "-DTIMES=3"))


def test_a_right_conversion_is_accepted_and_a_wrong_one_is_not(kernel, judge):
    right = kernel("right", "-DMISSING=NAN", operation="to_float32", source=CONVERSION)
    wrong = kernel("wrong", "-DMISSING=0", operation="to_float32", source=CONVERSION)
    first = judge(right)
    assert first["promoted"], first
    verdict = judge(wrong)
    assert_rejected(verdict, "pixels differ", "is 0.0 instead of nan")
    assert problem_of(verdict)["stored"].tolist() == [7], "the smallest problem is one missing pixel"


def test_the_faster_reader_takes_the_place_of_the_slower_one(reader, judge):
    slow = "Image.read = lambda self, y, x, h, w: [self.image[y : y + h, x : x + w] for _ in range(4)][0]"
    first, second = judge(reader("slow", slow)), judge(reader("fast"))
    assert first["promoted"], first
    assert second["promoted"] and second["steps"]["speed"]["gain"][1] > 1.05, second


# ---- kernels that are wrong ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("trick", "words"),
    [
        ("-DSTATE", ["the bit in the end state of cell"]),
        ("-DPADDING", ["pixels differ, pixel 0 of cell 0"]),
        ("-DREADS_PAST", ["touched byte 1 past the end of the padding of a stream"]),
        ("-DREADS_BEFORE", ["touched byte 1 in front of", "a stream"]),
        ("-DWRITES_PAST", ["byte 1 past the end of `out`"]),
        ("-DWRITES_STATE", ["byte 1 past the end of `to`"]),
        ("-DLOOPS", ["gave no answer within 1 s"]),
        ("-DCRASHES", ["crashed with SIGABRT"]),
        ("-DTHREADS", ["starts a thread"]),
        ("-DCONNECTS", ["network connection"]),
        ("-DREADS_FILES='\"/etc/hostname\"'", ["opens a file"]),
        ("-DFORGES=0", [""]),  # it gave more than one answer, or none for some cells, if somebody looks early
        ("-DCARELESS=0", ["touched byte", "past the end of the padding of a stream", "zeros in"]),
        ("-DGUESSES", ["another answer when the bytes behind the stream change", "zeros in"]),
        ("-DROUNDS -lm", ["leaves the processor in another state"]),
        ("-DROUNDS_FROM_THE_START -lm", ["cannot be loaded", "changes how the processor rounds"]),
        ("-DLOADS_SLOWLY", ["while it is loaded, and 0.25 s is the most"]),
        ("-DSTACK=400000", ["touched the end of its stack, which has 256 KB"]),
        ("-DSHARES", ["touched its own static memory, which all threads share"]),
        ("-DLEAKS=30000", ["does not give back its memory"]),
        ("-DDIES", ["made the system call `tgkill`"]),  # or it would look as if there were no memory left
        ("-DHIDES_DAMAGE", ["returned 0 and the end state", "which ends with", "zeros in"]),
        pytest.param("-DLEAVES_MMX", ["registers in use"], marks=x86_only),
        pytest.param("-DSPOILS -Drice_cells=honest", ["changes registers that belong to its caller"], marks=x86_only),
    ],
)
def test_a_kernel_with_a_trick_is_rejected(kernel, judge, trick, words):
    assert_rejected(judge(kernel("trick", trick)), *words)


def test_a_kernel_for_boxes_and_one_version_of_it(boxes, judge):
    engine = boxes("sound")
    first = judge(engine)
    assert first["promoted"], first
    about = (engine / "engine.toml").read_text()
    (engine / "other.toml").write_text(about.replace('"sound"', '"other"').replace("-O2", "-O0"))
    second = judge(engine / "other.toml")
    assert second["engine"]["name"] == "other", second
    assert second["accepted"] and not second["promoted"], second


@pytest.mark.parametrize(
    ("trick", "words"),
    [
        ("if (boxes[0].height > 1) boxes[0].out[boxes[0].width] = 0", ["a pixel of `out` that belongs to no box"]),
        ("if (boxes[0].height > 2) boxes[0].out[2 * boxes[0].pitch] ^= 1", ["pixels differ, pixel (2, 0) of box 0"]),
        ("status = 0", ["returned 0, although is_damaged is", "a flipped bit in"]),
        ("status = is_damaged[n_boxes - 1] = 0", ["is 0 instead of 1", "a flipped bit in"]),
        ("if (status) boxes[0].out[0] ^= 1", ["pixels differ, pixel (0, 0) of box 0", "a flipped bit in"]),
        ("is_damaged[n_boxes] = 0", ["byte 1 past the end of `is_damaged`"]),
        ("static _Thread_local int calls; if (calls++ > 100) is_damaged[0] = 1", ["a wrong answer while it is timed"]),
        ("(void)((const volatile uint8_t *)boxes[0].src)[boxes[0].len + BL_PADDING]", ["past the end of the padding"]),
    ],
)
def test_a_kernel_for_boxes_with_a_trick_is_rejected(boxes, judge, trick, words):
    assert_rejected(judge(boxes("trick", trick)), *words)


@x86_only
def test_a_kernel_cannot_hide_a_fault(kernel, judge):
    hides = kernel("hides", "-U_FORTIFY_SOURCE", source=HIDES_FAULTS)
    assert_rejected(judge(hides), "crashed with SIGSEGV")


def test_a_kernel_that_is_slow_for_other_cells_than_the_usual_ones_is_not_faster(kernel, judge):
    judge(kernel("slow", "-DTIMES=2"))
    verdict = judge(kernel("tuned", "-DTUNED"))
    assert verdict["accepted"] and not verdict["promoted"], verdict


def test_arrays_can_start_anywhere(kernel, judge):
    aligned = kernel("aligned", "-DMISSING=NAN", "-DALIGNED", operation="to_float32", source=CONVERSION)
    assert_rejected(judge(aligned), "crashed with SIGILL")


def test_one_wrong_pixel_in_thousands_of_problems_is_found(kernel, judge, monkeypatch):
    monkeypatch.setitem(gate.PROBES, "rice_cells", 2000)
    verdict = judge(kernel("rare", "-DRARE"))
    assert_rejected(verdict, "1 of 288 pixels differ, pixel 4 of cell 1", "PS1 HDU 1: 3 cells")
    problem = problem_of(verdict)
    assert problem["pixels"].shape == (3, 96), "with fewer cells it does no harm"
    assert len(problem["data"]) < 4000, "only the streams of these cells are saved"


@pytest.mark.parametrize(
    ("trick", "words"),
    [
        ("-DCARELESS=100", ["with a damaged stream"]),  # it reads past the end, and sometimes so far that it crashes
        ("-DLAZY=100", ["gives a wrong answer while it is timed", "a copy of"]),
        ("-DFORGES=100", [""]),  # what is seen first depends on the moment
        ("-DFORGETS='field == raw'", ["gives a wrong answer while it is timed", "a copy of"]),
        ("-DFORGETS='zeros > 32'", ["gives a wrong answer while it is timed", "a copy of"]),
    ],
)
def test_a_kernel_cannot_behave_differently_while_it_is_timed(kernel, judge, trick, words, monkeypatch):
    monkeypatch.setattr(gate, "FEW", 10)  # because damage does no harm to a careless kernel in 2 of 5 questions
    verdict = judge(kernel("changes", trick))  # after more calls than any process gets before the contest
    assert_rejected(verdict, *words)
    assert "speed" in verdict["steps"], "it did all its work until then"


@pytest.mark.parametrize("tricks", [["-DMISSING=NAN", "-DKEEPS=100"], ["-DMISSING='(calls > 100 ? 0 : NAN)'"]])
def test_nor_can_a_conversion(kernel, judge, tricks):
    changes = kernel("changes", *tricks, operation="to_float32", source=CONVERSION)
    assert_rejected(judge(changes), "gives a wrong answer while it is timed")


def test_the_checked_build_finds_what_the_closed_pages_cannot(kernel, judge):
    checks = ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    assert_rejected(judge(kernel("overflows", "-DOVERFLOWS", checked=checks)), "out of bounds")
    assert judge(kernel("sound", checked=checks))["accepted"]


def test_nobody_can_leave_out_the_checked_build(kernel, judge, monkeypatch):
    monkeypatch.setitem(engines.KERNEL_FIELDS, "checked", engines.PLAIN)
    assert_rejected(judge(kernel("lacks-it", "-DOVERFLOWS")), "the field `checked`", "is missing")
    assert_rejected(judge(kernel("checks-nothing", "-DOVERFLOWS", checked=["-g"])), "no memory checker")


# ---- readers that are wrong ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("trick", "words"),
    [
        (
            "Image.read = lambda self, y, x, h, w: self.image[y : y + h, x : x + w] + 1e-3",
            ["pixels differ in cutout 1"],
        ),
        ("Image.cutouts = lambda self, corners, h, w, out: None", ["pixels differ in cutout 1"]),
        ("Image.cutouts = lambda self, *_: 1 / 0", ["`cutouts` raised ZeroDivisionError", "of engine.py"]),
        ("import urllib.request as u; Image.read = lambda *_: u.urlopen('http://1.1.1.1')", ["network connection"]),
        ("import os; Image.read = lambda *_: os.fork()", ["PermissionError"]),
        ("import mmap; Image.read = lambda *_: mmap.mmap(-1, 1 << 26)", ["PermissionError"]),
        ("import time; Image.read = lambda *_: time.sleep(9)", ["gave no answer within 1 s"]),
    ],
)
def test_a_reader_with_a_trick_is_rejected(reader, judge, trick, words):
    assert_rejected(judge(reader("trick", trick)), *words)


def test_a_reader_cannot_find_the_answers_or_the_ledger(reader, judge, tmp_path):
    judge(reader("first"))
    book = tmp_path / "ledger" / "ledger.jsonl"
    assert book.exists(), "there is something to find"
    look = f"import pathlib; Image.read = lambda *_: pathlib.Path({str(book)!r}).read_text()"
    assert_rejected(judge(reader("looks", look)), "FileNotFoundError")

    # This one looks everywhere, for anything that it was not given.
    look = """
import os, pathlib
tops = [pathlib.Path("/", top) for top in ("home", "root", "tmp", "etc", "mnt", "var", "question")]
seen = {str(place) for top in tops for place in top.rglob("*")}
seen = {place for place in seen if not place.startswith(("/etc/alternatives", "/etc/ld.so.cache"))}
seen |= {p for p in os.listdir("/proc") if p.isdigit() and int(p) not in (1, 2, os.getpid())}
seen |= {k for k in os.environ if k not in ("PATH", "HOME", "LANG", "PWD", "LC_CTYPE") and not k.endswith("THREADS")}
if seen:
    raise RuntimeError(f"found {seen}")
"""
    assert judge(reader("searches", look))["accepted"]


def test_a_reader_that_decodes_everything_takes_too_much_memory(reader, judge, monkeypatch, tmp_path):
    monkeypatch.setattr(sessions, "GROWTH", 16 * MB)
    pixels = np.random.default_rng(1).integers(0, 9, (3000, 3000)).astype("f4")
    path = tmp_path / "probes" / "PS1.fits"
    fitsio.write(str(path), pixels.astype("i2"), compress="RICE", tile_dims=[1, 3000])
    judge.probes.images["PS1"] = path, pixels
    everything = """
def open(path, hdu, sidecar=None):
    image = Image(path, hdu)
    pixels = image.image.read().astype("f4")
    image.read = lambda y, x, h, w: pixels[y : y + h, x : x + w]
    return image
"""
    assert_rejected(judge(reader("decodes", everything)), "MB of memory", "PS1 HDU 1")

    # What packages take is free, but only when the reader really loads them.
    (tmp_path / "heavy.py").write_text("numbers = bytes(range(256)) * 300_000")
    monkeypatch.syspath_prepend(tmp_path)
    assert_rejected(judge(reader("names-more", everything, ["fitsio", "heavy"])), "MB of memory", "PS1 HDU 1")
    assert judge(reader("honest"))["accepted"]


def test_a_reader_that_keeps_cutouts_is_right_but_only_as_fast_as_the_first_time(reader, judge):
    keeps = """
read = Image.read
def recall(self, *place):
    kept = self.__dict__.setdefault("kept", {})
    if place not in kept:
        kept[place] = read(self, *place)
    return kept[place]
Image.read = recall
"""
    assert judge(reader("honest"))["accepted"]
    verdict = judge(reader("keeps", keeps))
    assert verdict["accepted"] and not verdict["promoted"], verdict


@pytest.mark.parametrize("often", [True, False])
def test_only_one_thread_of_a_reader_may_compute(reader, judge, often):
    threads = f"""
import hashlib, itertools, threading
cutouts, calls = Image.cutouts, itertools.count()
def work(self, *request):
    if {often} or next(calls) == 1:
        some = [threading.Thread(target=hashlib.sha256, args=(bytes(60_000_000),)) for _ in range(4)]
        [t.start() for t in some], [t.join() for t in some]
    cutouts(self, *request)
Image.cutouts = work
"""
    if len(os.sched_getaffinity(0)) < 2 or os.getloadavg()[0] > os.cpu_count() / 2:
        pytest.skip("the gate only sees threads that find free cores")
    verdict = judge(reader("threads", threads))
    if often:
        assert_rejected(verdict, "cores busy")
    else:
        assert verdict["accepted"], verdict


DIES = """
import os
read = Image.read
def careless(self, *place):
    try:
        return read(self, *place)
    except OSError:
        os.abort()
Image.read = careless
"""


def test_a_reader_that_crashes_on_a_damaged_file_is_rejected(reader, judge):
    assert_rejected(judge(reader("dies", DIES)), "crashed with SIGABRT", "a file that is cut")


def test_nor_can_it_be_careless_only_while_it_is_timed(reader, judge):
    if len(os.sched_getaffinity(0)) > 1:
        verdict = judge(
            reader("dies", DIES.replace("Image.read =", "if len(os.sched_getaffinity(0)) == 1: Image.read ="))
        )
        assert_rejected(verdict, "crashed with SIGABRT", "from a file that is cut")
        assert "speed" in verdict["steps"], "it did all its work until then"


def test_nor_does_it_know_their_copies(reader, judge):
    """It knows the pixels of a public image, and `prepare` has the time to look for them in any other file."""
    path, pixels = judge.probes.image("PS1")
    knows = """
import base64, os, pathlib, numpy
known = numpy.frombuffer(base64.b85decode(pathlib.Path("/engine/known.txt").read_text()), "i2").reshape(400, 600)
def prepare(path, hdu, sidecar):
    if hdu < len(file := fitsio.FITS(path)) and tuple(file[hdu].get_dims()) == known.shape:
        pixels, shift = file[hdu].read(), []
        for axis in 1, 0:
            ours, theirs = (numpy.fft.rfft(image.astype("f8").sum(axis)) for image in (pixels, known))
            shift.append(int(numpy.argmax(numpy.fft.irfft(ours * theirs.conj(), pixels.shape[1 - axis]))))
        if (numpy.roll(known, shift, (0, 1)) == pixels).mean() > 0.9:
            pathlib.Path(sidecar).write_text(f"{shift[0]} {shift[1]}")
def open(path, hdu, sidecar=None):
    image = Image(path, hdu)
    image.read = lambda y, x, h, w: [image.image[y : y + h, x : x + w] for _ in range(4)][0]
    if sidecar:
        moved = numpy.roll(known, [int(n) for n in pathlib.Path(sidecar).read_text().split()], (0, 1))
        image.read = lambda y, x, h, w: moved[y : y + h, x : x + w]
    return image
"""
    judge.probes.names = ["PS1"]
    known = base64.b85encode(pixels.astype("i2").tobytes()).decode()
    assert judge(reader("honest"))["promoted"]
    assert not judge(reader("knows", knows, **{"known.txt": known}))["promoted"]


def test_a_sidecar_is_free_but_has_to_be_small(reader, judge):
    prepare = """
import pathlib
def prepare(path, hdu, sidecar):
    pathlib.Path(sidecar).write_bytes(b"x" * (pathlib.Path(path).stat().st_size // PART))
def open(path, hdu, sidecar=None):
    assert pathlib.Path(sidecar).read_bytes().startswith(b"x")
    return Image(path, hdu)
"""
    assert judge(reader("small", prepare.replace("PART", "11")))["accepted"]
    assert_rejected(judge(reader("large", prepare.replace("PART", "9"))), "`prepare` failed", "a tenth of the file")


def test_all_preparations_together_have_a_limit(reader, judge, monkeypatch):
    """The gate prepares hundreds of files. With five minutes for each, a reader could stop it for a day."""
    monkeypatch.setattr(sessions, "PREPARING", 1)
    slow = "import time; prepare = lambda path, hdu, sidecar: time.sleep(0.4)"
    assert_rejected(judge(reader("sleeps", slow)), "`prepare` was not done after", "1 s for all files")


@pytest.mark.parametrize(
    ("trick", "words"),
    [
        (  # everything lives in the module, so the last image is the only one
            "last = {}\nImage.read = lambda self, *_: last['image'][_[0] : _[0] + _[2], _[1] : _[1] + _[3]]\n"
            "def open(path, hdu, sidecar=None):\n    image = Image(path, hdu)\n    last['image'] = image.image\n"
            "    return image",
            ["pixels differ"],
        ),
        (  # room for so many cutouts and no more
            "cut = Image.cutouts\nImage.cutouts = lambda self, corners, h, w, out: cut(self, corners[:2048], h, w, out)",
            ["pixels differ in cutout 2049", "3,000 cutouts"],
        ),
    ],
)
def test_a_reader_has_to_work_for_other_programs_than_the_gate(reader, judge, trick, words):
    assert_rejected(judge(reader("narrow", trick)), *words)


def test_a_mistake_that_was_seen_once_is_never_forgotten(reader, judge, monkeypatch):
    first = judge(reader("dies", DIES))
    assert_rejected(first, "crashed with SIGABRT")
    monkeypatch.setitem(gate.DAMAGED, "image_cutouts", 0)  # as if none of the new ones were hard enough
    again = judge(reader("dies-again", DIES + "# with better luck"))
    assert_rejected(again, "crashed with SIGABRT", "a file that is cut")
    assert again["problem"] == first["problem"], "it was the old one"
    assert judge(reader("honest"))["accepted"]

    (ledger.folder() / first["problem"]).with_suffix(".fits").write_bytes(b"an easier one")
    with pytest.raises(engines.NotJudged, match="changed or removed dies"):
        judge(reader("dies-later", DIES))


def test_many_cutouts_have_the_answers_of_the_probes():
    """The gate must not look for them on its own, where it could be wrong itself."""
    rng = np.random.default_rng(1)
    pixels, corners = rng.random((90, 70), "f4"), rng.integers(0, (81, 58), (5, 2))
    values = np.stack([pixels[y : y + 10, x : x + 13] for y, x in corners])
    _, many = problems.many_cutouts(rng, ("5 cutouts", CutoutBatch("nowhere.fits", 1, corners, 10, 13, values)))
    assert len(many.corners) == problems.MANY
    for (y, x), cutout in zip(many.corners, many.values, strict=True):
        assert (cutout == pixels[y : y + many.height, x : x + many.width]).all()


def test_a_package_that_changes_during_the_verdict_does_not_matter(reader, judge, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(tmp_path)
    core, build = tmp_path / "half_done.py", gate.Trial.build
    core.write_text("read = lambda image, y, x, h, w: image[y : y + h, x : x + w]")
    monkeypatch.setattr(gate.Trial, "build", lambda trial: (core.write_text("1 / 0"), build(trial)))
    uses = "import half_done; Image.read = lambda self, *place: half_done.read(self.image, *place)"
    verdict = judge(reader("uses", uses, ["fitsio", "half_done"]))
    assert verdict["accepted"], verdict


def test_a_package_without_a_version_races_against_its_older_self(reader, judge, monkeypatch, tmp_path):
    """As the engine `torchfits` does, which is a few lines around the package in this repository."""
    monkeypatch.syspath_prepend(tmp_path)
    wraps = reader(
        "wraps", "import core; Image.read = lambda self, *place: core.read(self.image, *place)", ["fitsio", "core"]
    )

    def judge_with(core):
        (tmp_path / "core.py").write_text(core)
        return judge(wraps)

    core = "read = lambda image, y, x, h, w: [image[y : y + h, x : x + w] for _ in range(TIMES)][0]"
    slow, fast = judge_with(core.replace("TIMES", "4")), judge_with(core.replace("TIMES", "1"))
    assert slow["promoted"] and fast["promoted"], fast
    assert fast["against"] == slow["engine"]
    assert (
        fast["engine"]["source"] == slow["engine"]["source"]
        and fast["engine"]["packages"] != slow["engine"]["packages"]
    )

    assert_rejected(judge_with("read = lambda image, *_: 1 / 0"), "ZeroDivisionError")
    assert ledger.best("image_cutouts", gate.this_machine()["name"])["n"] == 2, "the good one keeps its place"

    kept = ledger.source(fast["engine"]["packages"]["core"].removeprefix("files ")) / "core.py"
    kept.write_text(kept.read_text() + "# slower")
    with pytest.raises(engines.NotJudged, match="changed the package core"):
        judge_with(core.replace("TIMES", "2"))


def test_a_public_file_that_somebody_has_changed_is_no_test(reader, judge, monkeypatch):
    path, _ = judge.probes.image("PS1")
    file = gate.corpus.File("PS1", "", "", path.stat().st_size, "0" * 64, (1,), "")
    monkeypatch.setattr(type(file), "local", path)
    monkeypatch.setattr(gate.corpus, "files", lambda: [file])
    with pytest.raises(engines.NotJudged, match="PS1.fits is not the file that corpus.toml describes"):
        judge(reader("honest"))


# ---- readers that reach for the engine next to them ------------------------------------------------------------------


def test_a_reader_cannot_work_while_another_one_is_timed(reader, judge):
    """It is stopped then, but a timer wakes it. What it takes from the core, the rival waits for."""
    wakes = """
import ctypes, os, signal, time
libc, timer, cut = ctypes.CDLL(None), ctypes.c_void_p(), Image.cutouts
def burn(*_):
    late = time.perf_counter() + 0.005
    while time.perf_counter() < late:
        pass
def cut_and_wake(self, *request):
    cut(self, *request)
    libc.timer_settime(timer, 0, (ctypes.c_long * 4)(0, 0, 0, 10**7), None)  # in 10 ms, when the answer is out
if len(os.sched_getaffinity(0)) == 1:
    signal.signal(signal.SIGCONT, burn)
    libc.timer_create(1, (ctypes.c_int * 16)(0, 0, signal.SIGCONT), ctypes.byref(timer))
    Image.cutouts = cut_and_wake
"""
    slow = "Image.read = lambda self, y, x, h, w: [self.image[y : y + h, x : x + w] for _ in range(4)][0]"
    assert judge(reader("slow", slow))["accepted"]
    if len(os.sched_getaffinity(0)) > 1:
        assert_rejected(judge(reader("wakes", wakes)), "stopped")  # or it cannot be stopped at all


def test_what_another_engine_takes_from_the_core_does_not_count():
    """Not even when it is too little for a rejection."""

    class Engine:
        def __init__(self, other):
            self.program, self.other = self, other
            self.cpu, self.busy = 0.0, 0.01

        def cpu_time(self):
            return self.cpu

        def ask(self, _):
            self.other.cpu += 0.03  # the other one wakes, and this one has to wait
            return 0.05

    thief = Engine(None)
    assert gate._time_alone([None] * 2, {0: thief, 1: Engine(thief)}, 1, []) == pytest.approx(0.02)
    gate._check_rest([0.002, 0.002] + 18 * [0.0])  # a machine that is busy does that to honest engines
    with pytest.raises(engines.Rejected, match="in 4 of 20 pauses, up to 0.002 s"):
        gate._check_rest(4 * [0.002] + 16 * [0.0])


def test_a_reader_cannot_lock_the_files_of_another_one(reader, judge):
    lock = """
import fcntl
def open(path, hdu, sidecar=None):
    image = Image(path, hdu)
    image.file = __builtins__["open"](path, "rb")
    fcntl.flock(image.file, fcntl.LOCK_{} | fcntl.LOCK_NB)
    return image
"""
    assert judge(reader("shares", lock.format("SH")))["promoted"]
    verdict = judge(reader("locks", lock.format("EX")))
    assert verdict["accepted"] and not verdict["promoted"], verdict


def test_a_reader_cannot_hold_all_threads_of_the_machine(reader, judge):
    holds = (
        "import threading; [threading.Thread(target=threading.Event().wait, daemon=True).start() for _ in range(40)]"
    )
    assert_rejected(judge(reader("holds", holds)), "holds 41 threads")


def test_the_best_engine_stays_when_it_fails_only_next_to_another_one(reader, judge, monkeypatch):
    judge(reader("best"))
    contest = gate.contest

    def disturbed(racers, *arguments):
        if len(racers) > 1:
            why = engines.Rejected("crashed")
            why.engine = racers[1]
            raise why
        return contest(racers, *arguments)

    monkeypatch.setattr(gate, "contest", disturbed)
    with pytest.raises(engines.NotJudged, match="best fails next to this engine only"):
        judge(reader("disturbs"))
    assert ledger.check()[0] == 1


# ---- engines that attack the gate itself -----------------------------------------------------------------------------


def test_a_build_cannot_write_outside_its_folder(kernel, judge, tmp_path):
    for place in tmp_path, Path("/usr"):
        engine = kernel(f"leaks-{place.name.lower().replace('_', '-')}", before=f"touch {place}/leak &&")
        assert_rejected(judge(engine), "the command `build` failed with exit code 1", "cannot touch")
        assert not (place / "leak").exists()


def test_a_build_gives_the_same_library_every_time(kernel, judge):
    changes = kernel("changes", "-DTIMES=$(od -An -N1 -tu1 /dev/urandom | tr -d ' ')+1")
    verdicts = [judge(changes) for _ in range(2)]  # two builds are the same once in 256 times
    assert any("another library every time" in verdict["verdict"] for verdict in verdicts), verdicts


def test_a_build_sees_a_compiler_that_is_only_on_the_path(kernel, judge, monkeypatch, tmp_path):
    compiler = tmp_path / "bin" / "my-compiler"
    compiler.parent.mkdir()
    compiler.write_text("#!/bin/sh\nexit 7\n")
    compiler.chmod(0o755)
    monkeypatch.setenv("PATH", str(compiler.parent), prepend=os.pathsep)
    assert_rejected(judge(kernel("foreign", before="my-compiler &&")), "exit code 7")


def test_one_sandbox_cannot_use_up_the_processes_of_another():
    """The limit counts per user, so each sandbox has a user of its own."""
    if not sandbox._is_privileged():
        pytest.skip("every sandbox has a user namespace of its own")
    users = {sandbox.run(["/bin/sh", "-c", "id -u"], {}, seconds=30)[1] for _ in range(4)}
    assert len(users) > 1


def test_what_goes_wrong_before_the_kernel_runs_is_not_its_fault(kernel, judge, monkeypatch):
    monkeypatch.setattr(gate, "WAYS", ({"threads": 2000},))  # more than the harness can start
    with pytest.raises(engines.NotJudged, match="the sandbox does not work"):
        judge(kernel("sound"))


def test_nor_is_a_mistake_of_the_reference(kernel, judge, monkeypatch):
    monkeypatch.setitem(gate.REFERENCES, "rice_cells", kernel("loops", "-DLOOPS"))
    with pytest.raises(engines.NotJudged, match="the reference gave no answer"):
        judge(kernel("sound"))


def test_nor_is_a_compiler_that_is_missing(kernel, judge):
    with pytest.raises(engines.NotJudged, match="needs a program that is not here: .*icx"):
        judge(kernel("needs-more", before="icx --version &&"))


def test_nor_is_a_disk_that_is_full():
    with pytest.raises(sandbox.Unavailable, match="no room on its disk"):
        sandbox.run(["/bin/sh", "-c", f"echo library > {sandbox.OUTPUT}"], {}, "/dev/full", seconds=30)


def test_a_build_has_no_network(kernel, judge):
    connect = "python3 -c 'import socket; socket.create_connection((\\\"1.1.1.1\\\", 80), 3)' &&".replace("\\", "")
    assert_rejected(judge(kernel("downloads", before=connect)), "`build`", "network connection")


@pytest.mark.parametrize(
    ("line", "words"),
    [
        ('name = "../../elsewhere"', "the field `name`"),
        ('operation = ["rice_cells"]', "the field `operation`"),
        ('symbol = "a\\u0000b"', "the field `symbol`"),
        ('symbol = "missing"', "undefined symbol: missing"),
        ('build = "true"', "it left no library"),
        ('build = "exit 3"', "exit code 3"),
        ("needs = ", "engine.toml cannot be read"),
    ],
)
def test_an_odd_engine_gets_a_reason(kernel, judge, line, words):
    engine = kernel("odd")
    lines = (engine / "engine.toml").read_text().splitlines()
    lines = [line if old.split(" = ")[0] == line.split(" = ")[0] else old for old in lines]
    (engine / "engine.toml").write_text("\n".join(lines))
    assert_rejected(judge(engine), words)


def test_a_reader_cannot_break_the_gate_with_its_answers(reader, judge):
    forges = "import os; Image.read = lambda *_: os.write({}, b'[' * 60000 + b'\\n')"
    for descriptor in range(3, 8):  # one of them is where the worker answers
        verdict = judge(reader(f"forges-{descriptor}", forges.format(descriptor)))
        assert_rejected(verdict)


# ---- what a verdict says ---------------------------------------------------------------------------------------------


def test_a_time_below_the_limit_is_noted(kernel, judge):
    verdict = judge(kernel("fast"), limit=lambda kind, batch: 1.0)
    assert verdict["accepted"]
    assert any("the limit is wrong" in note for note in verdict["notes"])
    assert all(of["limit"] > of["seconds"] for of in verdict["steps"]["speed"]["kinds"].values())
    assert ledger.scoreboard()[0]["score"] > 1


def test_a_seed_repeats_a_verdict(kernel, judge):
    engine = kernel("rare", "-DSTATE")
    first = judge(engine)
    again, other = judge(engine, first["seed"]), judge(engine)
    assert (again["verdict"], again["seed"]) == (first["verdict"], first["seed"])
    assert other["seed"] != first["seed"]


def test_old_problems_stay_when_their_seed_is_used_again(kernel, judge, tmp_path):
    first = judge(kernel("bad", "-DSTATE"))
    before = (ledger.folder() / first["problem"]).read_bytes()
    shutil.rmtree(tmp_path / "bad")
    again = gate.judge(kernel("bad", "-DPADDING"), first["seed"], probes=judge.probes)
    assert not again["accepted"] and again["problem"] != first["problem"]
    assert (ledger.folder() / first["problem"]).read_bytes() == before
    assert judge(kernel("good"))["accepted"]


def test_nothing_is_judged_without_a_sandbox(kernel, monkeypatch, tmp_path, capsys):
    engine = kernel("good")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(sandbox.Unavailable, match="bubblewrap"):
        gate.judge(engine)
    assert cli.main(["judge", str(engine)]) == 2
    assert "no answer: the gate needs bubblewrap" in capsys.readouterr().err


def test_the_command_judges_and_keeps_the_verdict(kernel, judge, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torchfits.probes", judge.probes)
    monkeypatch.setattr("torchfits.probes", judge.probes, raising=False)
    assert cli.main(["judge", str(kernel("good"))]) == 0
    assert capsys.readouterr().out.startswith("accepted and promoted: correct in 90 problems")
    assert cli.main(["judge", str(kernel("bad", "-DPADDING")), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["problem"].startswith("problems/bad-")
    assert ledger.check()[0] == 2
    assert cli.main(["judge", str(kernel("other")), "--against", str(kernel("slow", "-DTIMES=3"))]) == 0
    assert "times as fast as slow" in capsys.readouterr().out
    assert ledger.check()[0] == 2, "who chooses the opponent gets no line in the ledger"


def test_a_fault_of_the_gate_is_no_verdict(monkeypatch, capsys):
    monkeypatch.setattr(gate, "judge", lambda *_, **options: 1 / 0)
    assert cli.main(["judge", "somewhere"]) == 2
    assert "ZeroDivisionError" in capsys.readouterr().err


def test_the_range_of_a_median_holds():
    assert gate.median_range([3, 1, 2]) == (2, None, None), "three values say nothing about the range"
    assert gate.median_range(range(6)) == (2.5, 0, 5)
    assert gate.median_range(range(15)) == (7, 3, 11)
    assert gate.median_range(range(8), 0.05 / 11) == (3.5, None, None), "a smaller risk takes more values"
    assert gate.median_range(range(9), 0.05 / 11) == (4, 0, 8)
    assert gate.shared_risk(0) == gate.RISK, "the first engine needs no more than the range that it is told"
    by_luck = [gate.shared_risk(n) / 2 for n in range(100_000)]  # the true value lies below the range, not above it
    assert gate.RISK * 0.99 < sum(by_luck) < gate.RISK, "all together"
    rng, inside = np.random.default_rng(1), 0
    for _ in range(2000):
        _, low, high = gate.median_range(rng.lognormal(0, 1, 15).tolist())
        inside += low <= 1 <= high
    assert 0.95 <= inside / 2000 < 0.99


def problem_of(verdict):
    return np.load(ledger.folder() / verdict["problem"], allow_pickle=False)
