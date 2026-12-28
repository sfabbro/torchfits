"""An engine in the sandbox, and the questions that it is asked.

Nothing that happens in the process of an engine can be trusted. So a session shows each question only when the clock
runs, stops the engine when it has answered, and looks at the answer, the clock and the memory from outside.
"""

import contextlib
import functools
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import fitsio
import numpy as np

from gate import sandbox
from gate.batches import PADDING, BoxBatch, CellBatch, same_bits
from gate.engines import BUILDING, Engine, NotJudged, Rejected, check_start, files_of
from gate.problems import has_no_answers, size_of, wrong_boxes
from gate.sandbox import MB, PAGE, Ended, Program, Shared

HERE = Path(__file__).resolve().parent
PATIENCE = 20  # seconds for one question
TOGETHER = {"rice_cells": 60, "to_float32": 60, "hcompress_boxes": 60, "image_cutouts": 600}  # seconds for one process
PREPARING = 900  # seconds for the preparation of all files together
MEMORY = 2048 * MB  # for the process of an engine. With more, it could push the files of another one out of memory
GROWTH = 64 * MB  # memory that a reader can use on top of the size of the file
THREADS = 32  # that a reader can have, although only one works. All engines together have 1,024
CROWDED = 0.05  # part of its answers for which a reader can keep more cores busy


# ---- kernels ---------------------------------------------------------------------------------------------------------

# Addresses in the process of a kernel and of its clerk, and what lies there, as in harness.c
QUESTIONS, ANSWERS, SECRETS = 0x300000000000, 0x300080000000, 0x300100000000
CELL = np.dtype([("src", "u8"), ("len", "u4"), ("bit", "u4"), ("last", "i4")], align=True)
STATE = np.dtype([("bit", "u4"), ("last", "i4")])
BOX = np.dtype([("src", "u8"), ("len", "u4"), ("tile", "i4", 2), ("corner", "i4", 2), ("size", "i4", 2), ("out", "u8"),
                ("pitch", "i8")], align=True)  # fmt: skip
SCALING = np.dtype([("scale", "f8"), ("zero", "f8"), ("dither", "u8"), ("blank", "i4"), ("flags", "i4")], align=True)
PROBLEM = np.dtype([("in", "u8"), ("out", "u8"), ("to", "u8"), ("n", "i8"), ("rows", "i8"), ("bytepix", "i4"),
                    ("block", "i4"), ("n_px", "i4"), ("how", SCALING)], align=True)  # fmt: skip
REPORT = np.dtype([("signal", "i4"), ("system_call", "i4"), ("address", "u8"), ("region", "i4"), ("unused", "i4")])
RESULT = np.dtype([("started", "i4"), ("returned", "i4")])
UNFINISHED = -99  # in place of what a kernel returned
SPOILS = {
    -98: "leaves the processor in another state: how it rounds, how it treats tiny numbers, or MMX registers in use",
    -97: "changes registers that belong to its caller",
}
REGIONS = {
    1: "its own static memory, which all threads share. What a call needs belongs into memory of its thread",
    2: "the end of its stack, which has 256 KB",
}
WITH_CHECKER, STRICT, TELLS = range(3)  # how the harness runs a kernel
LOADING = 0.25  # seconds of work while a library is loaded
LEAK = MB  # bytes that a kernel can have taken between the first question of a contest and the last
WARM = MB // 2  # bytes of answers that are written before the next ones go to the same places. They fit into the cache


@dataclass
class _Place:
    """Where an array lies in shared memory."""

    name: str
    address: int  # for the kernel
    range: slice  # for the gate, in the bytes of the memory
    gaps: np.ndarray | None = None  # which of these bytes nobody may change


class _Area:
    """Memory for one side of a question: what a kernel reads, what it writes, or what only its clerk may see.

    Every array lies between two closed pages, against the page behind it, or without `at_end` against the page in front
    of it. So a single byte too far is a fault. With `loose`, a random generator, it lies up to 64 bytes away from
    there, so that arrays do not all start at the same distance from a multiple of 64, as they would otherwise. Until
    `open` is called, `put` only measures how much room is needed.
    """

    def __init__(self, at_end=True, loose=None):
        self.at_end, self.loose, self.room, self.places, self.memory = at_end, loose, [], [], None

    def open(self, first, address):
        """Get the memory. Its first `first` bytes are for a table."""
        self.memory = Shared([first, *self.room], address)
        self.table = self.memory.bytes[self.memory.slots[0]]

    def put(self, name, align, what):
        """Place an array, or leave room for so many bytes. Returns the address."""
        k, size = len(self.places), getattr(what, "nbytes", what)
        rounded, place = -(-size // align) * align, _Place(name, 0, None)
        if self.memory is None:
            self.room += [0] * (k + 1 - len(self.room))
            self.room[k] = max(self.room[k], rounded + 64 * bool(self.loose))
        else:
            slot = self.memory.slots[k + 1]
            away = align * int(self.loose.integers(64 // align)) if self.loose else 0
            start = slot.stop - rounded - away if self.at_end else slot.start + away
            place = _Place(name, self.memory.address + start, slice(start, start + size))
            if isinstance(what, np.ndarray):
                self.memory.bytes[place.range] = np.ascontiguousarray(what).view(np.uint8).ravel()
        self.places.append(place)
        return place.address


def _group(question):
    """How many problems the clerk hands out at once. All problems of a timed question have the same size."""
    return max(1, WARM // (4 * size_of(question[:1])))


class Kernel:
    """A kernel in the sandbox, and the questions that it will be asked.

    When it is `timed`, its clerk, which is harness.c in another process, hands out the problems of a question in small
    groups, keeps the time, and looks at random places whether the answers are right. Then all problems of a question
    have the same size, and some can be damaged.
    """

    def __init__(self, engine, questions, rng, *, mode=STRICT, **options):
        self.engine, self.rng, self.mode, self.options, self.taken = engine, rng, mode, options, math.inf
        self._start(questions, **options)

    def _start(self, questions, library="build", at_end=True, loose=False, threads=1, timed=False, core=-1):
        engine, rng, self.timed = self.engine, self.rng, timed
        loose = rng if loose or (timed and engine.operation == "to_float32") else None  # no timed one reads too far
        self.reads, self.writes, self.secrets = areas = _Area(at_end, loose), _Area(at_end, loose), _Area()
        for question in questions:
            self._lay_out(question)
        most = max(map(len, questions))
        closed = 2 * PAGE + 8 * (len(self.reads.room) + len(self.writes.room))
        self.reads.open(max(most * PROBLEM.itemsize, closed), QUESTIONS)
        self.writes.open(REPORT.itemsize + most * RESULT.itemsize, ANSWERS)
        self.secrets.open(most * PROBLEM.itemsize, SECRETS)
        self.noise = np.frombuffer(rng.bytes(len(self.writes.memory.bytes)), np.uint8)
        # Before the first question, the harness finds the pages to close in its place: how many, and where.
        closed = self.reads.memory.closed + self.writes.memory.closed
        closed = np.array([len(closed), *closed], np.uint64)
        self.reads.table[: closed.nbytes] = closed.view(np.uint8)
        self.report = self.writes.table[: REPORT.itemsize].view(REPORT)

        built, checked, environment = engine.work / f"{library}.so", library == "checked", []
        if checked:
            # GCC 13 gives AVX-512 variables a wrong alignment when it looks for uses after a return (its bug 110027).
            asan = "detect_leaks=0:hard_rss_limit_mb=4000:detect_stack_use_after_return=0"
            environment = [f"ASAN_OPTIONS={asan}", "UBSAN_OPTIONS=halt_on_error=1"]
            if b"__asan_init" in built.read_bytes():
                environment += [f"LD_PRELOAD={_memory_checker()}"]
        descriptors = self.reads.memory.read_only, self.writes.memory.descriptor
        mode = WITH_CHECKER if checked else self.mode
        serve = ["/harness", "serve", "/engine.so", engine.about["symbol"], engine.operation, threads, mode]
        options = {"proc": checked, "shuffle": not checked, "memory": "none" if checked else MEMORY}
        options |= {"file_size": MB, "core": core, "descriptors": descriptors, "seconds": 30}
        options |= {"most": TOGETHER[engine.operation]}
        try:
            command = ["/usr/bin/env", *environment, *serve, *descriptors]
            try:
                self.program = Program(command, {"/engine.so": built}, **options)
            except Ended as end:  # nothing of the engine has run until now
                raise NotJudged(f"the sandbox does not work, it {end}: {end.printed}") from None
            self._load(questions[0], checked)
            if timed:
                files = self.reads.memory.descriptor, self.writes.memory.read_only, self.secrets.memory.read_only
                self.program.employ(core, engine.operation, descriptors=files)
        finally:
            for area in areas:
                area.memory.close()

    def _load(self, question, checked):
        """Let the harness load the library, which runs code of the engine for the first time."""
        try:
            self.program.ask("load", PATIENCE)
        except Ended as end:
            self.program.close()
            why = f"its library cannot be loaded, it {self._explain(end)}"
            raise Rejected(self._ask_where(question) or why) from None
        if self.program.busy > LOADING and not checked:
            self.program.close()
            raise Rejected(
                f"its library works for {self.program.busy:.2f} s while it is loaded, and {LOADING} s is the most"
            )

    def ask(self, question):
        """Ask a question, check the answers, and return the seconds it took."""
        said, seconds, returned = self._pose(question)
        for problem, code in zip(question, returned, strict=True):
            if code and not has_no_answers(problem[1]):
                raise Rejected(f"returned {code}, although nothing is damaged", problem)
        if self.timed:
            seconds, wrong = said.split()
            if int(wrong) >= 0:
                raise Rejected("gives a wrong answer while it is timed", question[int(wrong)])
            seconds = max(float(seconds), self.program.busy)  # it may have worked when nobody looked at the clock
            self.taken = min(self.taken, self.program.memory[1])
        else:
            self._check_bounds(question)
            places = iter(self.writes.places)
            for problem in question:
                self._compare(problem, places)
        self.last = question, seconds
        return seconds

    def again(self):
        """Ask the last question once more. Returns the time it takes now, relative to the first time."""
        question, first = self.last
        now = self.ask(question)
        if (more := self.program.memory[1] - self.taken) > LEAK:
            raise Rejected(
                f"does not give back its memory: it takes {more / MB:.1f} MB more after a few thousand calls"
            )
        return now / first

    def survive(self, question):
        """Ask about a damaged problem. Returns the return code, `out`, and the end states or which boxes are
        damaged."""
        _, _, (code,) = self._pose(question)
        self._check_bounds(question)
        if code not in (0, -1):
            raise Rejected(f"returned {code}, which is neither 0 nor -1", question[0])
        return code, *(self._written(place).copy() for place in self.writes.places)

    def _lay_out(self, question):
        """Place everything that a question is about.

        Returns the problems as the harness reads them, and a table for the clerk with the same fields. That one leads
        to the right answers, and to the inputs that the clerk brings at the last moment.
        """
        table, secrets = np.zeros((2, len(question)), PROBLEM)
        self.reads.places, self.secrets.places, streams = [], [], {}
        group = _group(question) if self.timed else len(question)
        for k, (_, batch) in enumerate(question):
            if k % group == 0:
                self.writes.places = []  # the next answers go to the same places
            if isinstance(batch, CellBatch):
                self._place_cells(batch, table[k], secrets[k], streams)
            elif isinstance(batch, BoxBatch):
                self._place_boxes(batch, table[k], secrets[k], streams)
            else:
                if k % group == 0:
                    self.reads.places = []  # and so do the inputs that the clerk brings
                self._place_conversion(batch, table[k], secrets[k])
        return table, secrets

    def _place_streams(self, batch, streams):
        """Place the streams of a batch. `streams` holds the addresses of those that have a place. Returns all."""
        places, padding = [], self.rng.integers(256, size=(len(batch.start), PADDING), dtype="u1")
        for k, (start, length) in enumerate(zip(batch.start.tolist(), batch.length.tolist(), strict=True)):
            key = id(batch.data), start, length
            if key not in streams:
                stream = batch.data[start : start + length + PADDING].copy()
                stream[length:] = padding[k]
                streams[key] = self.reads.put("a stream", 1, stream)
            places.append(streams[key])
        return places

    def _place_cells(self, batch, row, secret, streams):
        """The same as _lay_out for a call of rice_cells."""
        cells = np.zeros(len(batch.start), CELL)
        cells["src"], cells["len"] = self._place_streams(batch, streams), batch.length
        cells["bit"], cells["last"] = batch.bit, batch.last
        row["in"], row["n"] = self.reads.put("the cells", 8, cells), len(cells)
        row["bytepix"], row["block"], row["n_px"] = batch.bytepix, batch.block, batch.n_px
        row["out"] = self.writes.put("`out`", 64, 4 * len(cells) * batch.n_px)
        row["to"] = self.writes.put("`to`", 4, STATE.itemsize * len(cells))
        if self.timed and not has_no_answers(batch):
            ends = np.zeros(len(cells), STATE)
            ends["bit"], ends["last"] = batch.end_bit, batch.end_last
            secret["out"], secret["to"] = self.secrets.put("", 64, batch.pixels), self.secrets.put("", 4, ends)

    def _place_boxes(self, batch, row, secret, streams):
        """The same as _lay_out for a call of hcompress_boxes."""
        boxes = np.zeros(len(batch.start), BOX)
        row["out"] = self.writes.put("`out`", 4, 4 * batch.room())
        self.writes.places[-1].gaps = gaps = np.ones((batch.room(), 4), bool)
        gaps[batch.places()] = False
        row["to"] = self.writes.put("`is_damaged`", 1, len(boxes))
        boxes["src"], boxes["len"] = self._place_streams(batch, streams), batch.length
        boxes["tile"], boxes["corner"], boxes["size"] = batch.tile, batch.corner, batch.size
        boxes["out"], boxes["pitch"] = row["out"] + 4 * batch.at.astype("u8"), batch.pitch
        row["in"], row["n"], row["n_px"] = self.reads.put("the boxes", 8, boxes), len(boxes), batch.room()
        row["how"]["flags"] = batch.flags
        if self.timed and not has_no_answers(batch):  # these leave no gaps in `out`
            picture = np.empty(batch.room(), "i4")
            picture[batch.places()] = batch.pixels
            secret["out"] = self.secrets.put("", 64, picture)
            secret["to"] = self.secrets.put("", 1, np.zeros(len(boxes), "u1"))

    def _place_conversion(self, batch, row, secret):
        """The same as _lay_out for a call of to_float32, or for a call for each row."""
        row["rows"], row["n"] = batch.stored.shape if batch.stored.ndim == 2 else (1, batch.stored.size)
        row["how"] = (batch.scale, batch.zero, 0, batch.blank, batch.flags)
        row["in"], secret["in"] = self._place_input("`in`", batch.stored)
        if batch.dither is not None:
            row["how"]["dither"], secret["how"]["dither"] = self._place_input("the dither", batch.dither)
        row["out"] = self.writes.put("`out`", 4, batch.stored.nbytes)
        if self.timed:
            secret["out"] = self.secrets.put("", 64, batch.values)

    def _place_input(self, name, array):
        """Place an array that a conversion reads. When it is timed, the clerk gets it, and the kernel only the room."""
        if self.timed:
            return self.reads.put(name, 4, array.nbytes), self.secrets.put("", 64, array)
        return self.reads.put(name, 4, array), 0

    def _pose(self, question):
        """Let the kernel work on a question. Returns what the harness said, the seconds, and the return codes."""
        self.writes.memory.bytes[:] = self.noise
        for area, table in zip((self.reads, self.secrets), self._lay_out(question), strict=True):
            area.table[: table.nbytes] = table.view(np.uint8)
        self.report[:] = 0
        results = self.writes.table[REPORT.itemsize :][: len(question) * RESULT.itemsize].view(RESULT)
        results["started"], results["returned"] = 0, UNFINISHED
        try:
            what = f"{len(question)} {_group(question)}" if self.timed else f"0 {len(question)}"
            said, seconds = self.program.ask(what, PATIENCE)
        except Ended as end:
            stuck = np.flatnonzero((results["started"] == 1) & (results["returned"] == UNFINISHED))
            why = self._explain(end)
            raise Rejected(self._ask_where(question) or why, question[stuck[0] if len(stuck) else 0]) from None
        returned = results["returned"].tolist()
        for code in SPOILS.keys() & set(returned):
            raise Rejected(SPOILS[code], question[returned.index(code)])
        return said, seconds, returned

    def _ask_where(self, question):
        """Why a kernel has failed, from a second process that may report its own end, or None.

        A kernel could use that to hide a fault, so the first process has no such right, and it alone counts.
        """
        if self.mode != STRICT or self.options.get("library") == "checked":
            return None
        try:
            told = Kernel(self.engine, [question], self.rng, mode=TELLS, **self.options)
            with contextlib.closing(told.program):
                for _ in range(2):  # after the first time, its static memory is closed
                    told._pose(question)
        except Rejected as why:
            return why.reason
        return None

    def _written(self, place):
        return self.writes.memory.bytes[place.range]

    def _check_bounds(self, question):
        """Everything around the answers has to be as it was."""
        changed = self.writes.memory.bytes != self.noise
        changed[self.writes.memory.slots[0]] = False
        for place in self.writes.places:
            changed[place.range] &= False if place.gaps is None else place.gaps.ravel()
        if changed.any():
            where = self._where(self.writes.memory.address + int(np.argmax(changed)))
            raise Rejected(f"wrote to {where}", question[0])

    def _where(self, address):
        """An address in words: how far it is from the nearest array."""

        def distance(place):
            size = place.range.stop - place.range.start
            return max(place.address - address, address - place.address - size + 1, 0)

        place = min(self.reads.places + self.writes.places, key=distance)
        if address < 1 << 16:
            return "a null pointer, or an address that is not aligned as its instruction needs"
        if distance(place) > 1 << 20:
            return f"the address {address:#x}, which has nothing to do with the question"
        if not distance(place):
            return place.name if place.gaps is None else f"a pixel of {place.name} that belongs to no box"
        name = "the padding of a stream" if place.name == "a stream" else place.name
        return f"byte {distance(place)} {'in front of' if address < place.address else 'past the end of'} {name}"

    def _explain(self, end):
        """Why the process of the kernel ended, in words."""
        number, address = int(self.report["signal"][0]), int(self.report["address"][0])
        if number == signal.SIGSYS:
            name = _system_calls().get(int(self.report["system_call"][0]), "unknown")
            why = next((why for why, names in FORBIDDEN.items() if name in names), "no kernel needs")
            return f"made the system call `{name}`, which {why}"
        if end.signal == signal.SIGSYS:
            return "made a system call that is forbidden" if self.mode == STRICT else NETWORK
        if number in (signal.SIGSEGV, signal.SIGBUS):
            return f"touched {REGIONS.get(int(self.report['region'][0])) or self._where(address)}"
        what = f"crashed with {sandbox.name_of(number)}" if number else str(end)
        error = re.search(r"ERROR: AddressSanitizer:.*|\S+: runtime error:.*", end.printed)
        printed = error[0] if error else end.printed
        return f"{what} and printed: {printed}" if printed else what

    def _compare(self, problem, places):
        """Raise Rejected unless every pixel and every end state has the right bits."""
        batch, out = problem[1], self._written(next(places))
        if isinstance(batch, BoxBatch):
            if (is_damaged := self._written(next(places))).any():
                raise Rejected(f"returned 0, although is_damaged is {is_damaged.tolist()}", problem)
            if wrong := wrong_boxes(batch, out, batch.pixels, is_damaged):
                raise Rejected(wrong, problem)
            return
        if isinstance(batch, CellBatch):
            out, want, to = out.view("i4").reshape(batch.pixels.shape), batch.pixels, self._written(next(places))
            wrong = out != want
        else:
            out, want, to = out.view("f4"), batch.values.ravel(), None
            wrong = ~same_bits(out, want)
        if wrong.any():
            at = np.unravel_index(np.argmax(wrong), wrong.shape)
            place = f"pixel {at[1]} of cell {at[0]}" if len(at) == 2 else f"pixel {at[0]}"
            count = f"{wrong.sum():,} of {wrong.size:,} pixels differ"
            raise Rejected(f"{count}, {place} is {out[at]} instead of {want[at]}", problem)
        if to is None:
            return
        to = to.view(STATE)
        for name, got, want in (("bit", to["bit"], batch.end_bit), ("pixel", to["last"], batch.end_last)):
            if (got != want).any():
                k, count = np.argmax(got != want), (got != want).sum()
                reason = f"the {name} in the end state of cell {k} is {got[k]} instead of {want[k]}"
                raise Rejected(f"{count:,} of {len(to):,} end states differ, {reason}", problem)


NETWORK = "tried to open a network connection"
FORBIDDEN = {
    "starts a thread or a process": ("clone", "clone3", "fork", "vfork", "execve", "execveat"),
    "opens a file": ("open", "openat", "openat2"),
    "handles a signal, as a program does before it starts a thread": ("rt_sigaction",),
    "changes the memory of the question": ("mmap", "munmap", "mprotect", "pkey_mprotect", "mremap"),
    "sends a signal other than that of abort()": ("tgkill",),
}


@functools.cache
def _memory_checker():
    """The library behind -fsanitize=address, which has to be loaded first. That of GCC also serves LLVM and Rust."""
    found = sandbox.output_of("gcc", "-print-file-name=libasan.so")
    if not os.path.isabs(found):
        raise NotJudged("the gate needs libasan, which comes with GCC, for engines with a `checked` build")
    return os.path.realpath(found)


@functools.cache
def _system_calls():
    """The names of the system calls on this kind of processor, by number."""
    macros = sandbox.output_of("cc", "-dM", "-E", "-include", "sys/syscall.h", "-xc", "/dev/null")
    return {int(number): name for name, number in re.findall(r"(?m)^#define __NR_(\w+) (\d+)$", macros)}


# ---- readers ---------------------------------------------------------------------------------------------------------


class Reader:
    """A reader in the sandbox, and the questions that it will be asked."""

    def __init__(self, engine, questions, rng, *, core=-1):
        self.engine, self.image, batches = engine, None, [batch for question in questions for _, batch in question]
        self.timed, self.asked, self.crowded = core >= 0, 0, 0
        corners = max(16 * len(b.corners) for b in batches)
        self.memory = Shared([corners, max(map(_pixel_bytes, batches)) + 2 * PAGE])
        self.noise = np.frombuffer(rng.bytes(len(self.memory.bytes)), np.uint8)
        self.desk = Path(tempfile.mkdtemp(dir=engine.work))  # where the file of a question appears
        self.desk.chmod(0o755)
        try:
            self.program, first = _start_worker(engine, self.memory, {"/question": self.desk}, core)
        finally:
            self.memory.close()
        self.before = np.minimum(self._taken(), _memory_of(tuple(engine.about["packages"]), engine.kept))
        self.prepares = first.get("prepares")
        self._check_threads()

    def ask(self, question):
        """Ask for cutouts, compare every bit of them, and return the seconds it took, `open` included."""
        total = 0.0
        if self.timed:
            self.image = None  # every question starts with `open`
        for problem in question:
            if (problem[1].path, problem[1].hdu) != self.image:
                total += self._open(problem)
            total += self._cut(problem)
        return total

    def ask_in_turns(self, question):
        """Ask about images that are all open at the same time, in turns, as a program does that compares them."""
        for k, problem in enumerate(question):
            self._open(problem, kept=k)
        for k in (*range(len(question)), 0):
            self._cut(question[k], image=k)

    def survive(self, question):
        """Ask about a damaged file. Returns whether the reader refused it."""
        self.image = None
        try:
            self._open(question[0], is_damaged=True)
            self._cut(question[0], is_damaged=True)
        except _Refused:
            return True
        return False

    def _say(self, problem, is_damaged, name, **question):
        """Ask one thing of the worker. Returns its answer, and the seconds it took."""
        try:
            line, seconds = self.program.ask(json.dumps(question), PATIENCE)
        except Ended as end:
            printed = f" and printed: {' / '.join(end.printed[-300:].splitlines())}" if end.printed else ""
            raise Rejected(NETWORK if end.signal == signal.SIGSYS else f"{end}{printed}", problem) from None
        self._check_cores(seconds, problem)
        answer = _parsed(line)
        if "raised" in answer:
            raise (_Refused if is_damaged else Rejected(f"`{name}` raised {answer['raised']}", problem))
        self._check_threads(problem)
        if not is_damaged:
            self._check_memory(problem)
        return answer, seconds

    def _open(self, problem, is_damaged=False, kept=0):
        """Open a file, while the first `kept` images stay open. The file appears now, and the clock starts next."""
        batch = problem[1]
        for old in self.desk.iterdir():
            old.unlink()
        shown, size = _own_copy(batch.path, self.engine.work), os.path.getsize(batch.path)
        sidecar = self._sidecar(problem, shown, is_damaged) if self.prepares else None
        os.link(shown, self.desk / "image.fits")
        if sidecar:
            os.link(sidecar, self.desk / "sidecar")
        self.allowed = (self.allowed if kept else self.before) + size + GROWTH
        where = {"path": "/question/image.fits", "sidecar": ["/question/sidecar"] if sidecar else [], "kept": kept}
        answer, seconds = self._say(problem, is_damaged, "open", hdu=batch.hdu, **where)
        if not is_damaged and answer.get("shape") != _shape(batch.path, batch.hdu):
            shape = _shape(batch.path, batch.hdu)
            raise Rejected(f"`shape` is {answer.get('shape')} instead of {shape}", problem)
        self.image = batch.path, batch.hdu
        return seconds

    def _cut(self, problem, is_damaged=False, image=0):
        """Ask for the cutouts of a problem. Returns the seconds it took."""
        batch, memory = problem[1], self.memory.bytes
        shape = len(batch.corners), batch.height, batch.width
        corners, room = self.memory.slots
        out = slice(room.start + PAGE, room.start + PAGE + _pixel_bytes(batch))
        memory[:] = self.noise
        memory[corners.start :][: 16 * shape[0]] = batch.corners.astype("i8").view(np.uint8).ravel()
        places = {"image": image, "corners": corners.start, "out": out.start}
        _, seconds = self._say(problem, is_damaged, "cutouts", shape=shape, **places)
        changed = memory != self.noise
        changed[corners] = changed[out] = False
        if changed.any():
            raise Rejected("wrote outside of `out`", problem)
        if not is_damaged:
            self._compare(problem, memory[out].view("f4").reshape(shape))
        return seconds

    def _taken(self):
        """The memory of the reader, without that which is there for the answers."""
        return self.program.memory - (len(self.memory.bytes), 0)

    def _check_memory(self, problem):
        """The memory may grow by the size of the file and a bit. What the packages take without a file is free.

        Memory that belongs to no file is looked at on its own too, or a reader could make room by giving up the pages
        of its libraries.
        """
        for used, most in zip(self._taken().tolist(), self.allowed.tolist(), strict=True):
            if used > most:
                rule = f"what its packages take, the size of the file and {GROWTH // MB} MB"
                why = f"takes {used // MB:,} MB of memory, and {most // MB:,} MB is the most here: {rule}"
                raise Rejected(why, problem)

    def _check_cores(self, seconds, problem):
        """Threads may wait for storage, but only one may compute.

        A reader that starts some of them for a slow disk can be wrong about the disk, so once or twice says nothing.
        """
        self.asked += 1
        cores = self.program.busy / seconds
        self.crowded += self.program.busy > 1.2 * seconds + 0.002
        if self.crowded > 2 + CROWDED * self.asked:
            raise Rejected(f"kept {cores:.1f} cores busy, and a request is for one thread", problem)

    def _check_threads(self, problem=None):
        """Threads count for all engines together. Whoever holds them all stops the others, even in another gate."""
        count = len(os.listdir(f"/proc/{self.program._pid}/task"))
        if count > THREADS:
            raise Rejected(f"holds {count:,} threads, and {THREADS} is the most", problem)

    def _compare(self, problem, out):
        batch = problem[1]
        wrong = ~same_bits(out, batch.values)
        if wrong.any():
            k = int(np.argmax(wrong.any(axis=(1, 2))))
            y, x = np.unravel_index(np.argmax(wrong[k]), wrong[k].shape)
            count = f"{wrong[k].sum():,} of {wrong[k].size:,} pixels differ in cutout {k + 1} of {len(out)}"
            values = f"is {out[k, y, x]} instead of {batch.values[k, y, x]}"
            raise Rejected(f"{count}, pixel {tuple((batch.corners[k] + (y, x)).tolist())} {values}", problem)

    def _sidecar(self, problem, shown, is_damaged):
        """What `prepare` wrote for a file, or None. Preparation is free, as long as its result is small."""
        batch = problem[1]
        key = batch.path, batch.hdu
        if key not in self.engine.sidecars:
            sidecar = Path(tempfile.mkdtemp(dir=self.engine.work)) / "sidecar"
            most = os.path.getsize(batch.path) // 10
            command = [*_python()[0], "/worker.py", "prepare", self.engine.about["module"]]
            command += ["/question/image.fits", str(batch.hdu), sandbox.OUTPUT]
            files = {**_shown_to_readers(self.engine), "/question/image.fits": shown}
            left = PREPARING - self.engine.prepared
            options = {
                "seconds": min(BUILDING, max(round(left, 1), 0)),
                "room": most + 16 * MB,
                "file_size": max(most, 1),
            }
            try:
                code, printed, seconds = sandbox.run(command, files, sidecar, **options)
            except Ended as end:
                rule = f"{BUILDING} s is the most for a file, and {PREPARING} s for all files together"
                raise Rejected(f"`prepare` {end}, and {rule}", problem) from None
            self.engine.prepared += seconds
            check_start(printed)
            if code > 128 or (code and not is_damaged):
                why = f"exit code {code}: {printed}, and a sidecar can have {most:,} bytes, a tenth of the file"
                raise Rejected(f"`prepare` failed with {why}", problem)
            sidecar.chmod(0o644)
            self.engine.sidecars[key] = sidecar if not code and sidecar.stat().st_size else None
        return self.engine.sidecars[key]


OPERATIONS = {"rice_cells": Kernel, "to_float32": Kernel, "hcompress_boxes": Kernel, "image_cutouts": Reader}


class _Refused(Exception):
    """A reader raised an exception because of a damaged file, which is its right."""


def _pixel_bytes(batch):
    return 4 * len(batch.corners) * batch.height * batch.width


def _parsed(line):
    """An answer of the worker. The reader lives in the same process, so it can be anything."""
    with contextlib.suppress(ValueError, RecursionError):
        answer = json.loads(line)
        if isinstance(answer, dict):
            if "raised" in answer:
                answer["raised"] = sandbox.plain(str(answer["raised"]))
            return answer
    raise Rejected("wrote something between the answers of the worker")


def _start_worker(engine, memory, shown, core=-1):
    """Start worker.py with a reader. Returns the program, and what it says about the reader."""
    command = [*_python()[0], "/worker.py", "serve", engine.about["module"], memory.descriptor, len(memory.bytes)]
    options = {"memory": MEMORY, "file_size": MB, "proc": True, "seconds": 120, "most": TOGETHER["image_cutouts"]}
    shown = {**_shown_to_readers(engine), **shown}
    try:
        program = Program(command, shown, descriptors=[memory.descriptor], core=core, **options)
    except Ended as end:
        check_start(end.printed)
        raise Rejected(f"its module cannot be loaded, it {end}: {end.printed}") from None
    first = _parsed(program.first)
    if "raised" in first:
        program.close()
        raise Rejected(f"its module cannot be loaded: {first['raised']}")
    return program, first


@functools.cache
def _memory_of(packages, kept=()):
    """Bytes that a process takes when it has loaded some packages, and nothing else."""
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        folder.chmod(0o755)
        (folder / "engine.py").write_text("".join(f"import {package}\n" for package in packages))
        about = {"module": "engine.py", "packages": packages}
        memory = Shared([PAGE])
        try:
            program, _ = _start_worker(Engine(about, "", folder, folder, kept), memory, {})
        except Rejected as why:
            raise NotJudged(f"the packages {', '.join(packages)} do not work here: {why}") from None
        finally:
            memory.close()
        with contextlib.closing(program):
            return program.memory


@functools.cache
def _shape(path, hdu):
    with fitsio.FITS(path) as file:
        return [int(n) for n in file[hdu].get_dims()]


def _own_copy(path, work):
    """A copy of a file that only this engine reads, next to its desks, so that it can be linked.

    Engines that share a file share its pages in memory and its locks. So one could make the other one wait.
    """
    place = work / "files" / hashlib.sha256(str(path).encode()).hexdigest()
    if not place.exists():
        place.parent.mkdir(exist_ok=True)
        subprocess.run(["cp", "--sparse=always", path, place], check=True)
        place.chmod(0o644)
    return place


@functools.cache
def _python():
    """The command for this Python without any packages, and what the sandbox has to show for it."""
    base = Path(sys.base_prefix).resolve()
    shown = {} if base.is_relative_to("/usr") else {str(base): base}
    return [str(Path(sys.executable).resolve()), "-I", "-S", "-B"], shown


def _shown_to_readers(engine):
    packages = files_of(tuple(engine.about["packages"]), engine.kept)
    return {**_python()[1], **packages, "/worker.py": HERE / "worker.py", "/engine": engine.folder}
