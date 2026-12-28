"""Builds an engine as its engine.toml says, and runs it in a process of its own. See driver.c."""

import os
import platform
import shutil
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

INCLUDE = Path(__file__).resolve().parents[3] / "rust/tiles/include"  # kernels.h
CALL = np.dtype([("bytepix", "i4"), ("block", "i4"), ("n_px", "i4"), ("n_streams", "i4"), ("n_cells", "i8")])
CELL = np.dtype([("stream", "i4"), ("bit", "u4"), ("last", "i4")])
STATE = np.dtype([("bit", "u4"), ("last", "i4")])
SCALING = np.dtype(
    [
        ("scale", "f8"),
        ("zero", "f8"),
        ("n", "i8"),
        ("blank", "i4"),
        ("flags", "i4"),
        ("dithered", "i4"),
        ("unused", "i4"),
    ]
)
CROSS = "aarch64-linux-gnu-"
EMULATOR = ["qemu-aarch64-static", "-L", "/usr/aarch64-linux-gnu"]
# GCC 13 gives AVX-512 variables a wrong alignment when it looks for uses after a return (its bug 110027).
ENVIRONMENT = os.environ | {"ASAN_OPTIONS": "detect_stack_use_after_return=0"}


class Crash(Exception):
    """The kernel did not come back from a call. `answers` holds those to the calls before."""

    def __init__(self, answers, report):
        super().__init__(f"call {len(answers)}: {report}")
        self.answers = answers


@dataclass
class Answer:
    status: int
    intact: bool  # nothing was written next to the memory that the kernel may write
    values: np.ndarray  # int32 [n_cells, n_px] or float32 [n]
    to: np.ndarray | None  # STATE [n_cells]


def cells_call(batch):
    """A CellBatch in the form that the driver reads."""
    starts, first, stream = np.unique(batch.start, return_index=True, return_inverse=True)
    lengths = batch.length[first]
    head = np.array((batch.bytepix, batch.block, batch.n_px, len(starts), len(batch.bit)), CALL)
    cells = np.empty(len(batch.bit), CELL)
    cells["stream"], cells["bit"], cells["last"] = stream, batch.bit, batch.last
    data = [batch.data[at : at + n].tobytes() for at, n in zip(starts, lengths.astype(int), strict=True)]
    return b"".join([head.tobytes(), lengths.tobytes(), *data, cells.tobytes()])


def scale_call(batch):
    """A ScaleBatch in the form that the driver reads."""
    dither = batch.dither if batch.dither is not None else np.empty(0, np.float32)
    head = (batch.scale, batch.zero, len(batch.stored), batch.blank, batch.flags, batch.dither is not None, 0)
    return b"".join([np.array(head, SCALING).tobytes(), batch.stored.tobytes(), dither.tobytes()])


class Engine:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.about = tomllib.loads((self.folder / "engine.toml").read_text())
        self.emulated = "asimd" in self.about["needs"] and platform.machine() != "aarch64"

    def runs_here(self):
        if self.emulated:
            return bool(shutil.which(CROSS + "gcc") and shutil.which(EMULATOR[0]))
        words = Path("/proc/cpuinfo").read_text().split()
        return set(self.about["needs"]) <= set(words) and shutil.which(self.about["build"].split()[0]) is not None

    def compile(self, build, folder):
        """Compile the library into a folder, and a driver with the same checks."""
        command = self.about[build].format(include=INCLUDE, out=folder / "engine.so")
        checks, cross = "address,undefined", ""
        if self.emulated:  # the address sanitizer needs a real machine
            command, checks, cross = command.replace(checks, "undefined"), "undefined", CROSS
        subprocess.run(["/bin/sh", "-ec", cross + command], cwd=self.folder, check=True)
        driver = [cross + "gcc", "-std=c17", "-D_GNU_SOURCE", "-O1", f"-I{INCLUDE}"]
        if build == "checked":
            driver.append(f"-fsanitize={checks}")
        subprocess.run([*driver, Path(__file__).with_name("driver.c"), "-o", folder / "driver"], check=True)
        emulator = EMULATOR if self.emulated else []
        self.command = [*emulator, folder / "driver", folder / "engine.so", self.about["symbol"]]

    def run(self, problems, layout, seconds=100):
        """Answer all problems, or raise Crash. `layout` says on which side the forbidden pages are, see driver.c."""
        is_rice = self.about["operation"] == "rice_cells"
        with tempfile.TemporaryFile() as calls, tempfile.TemporaryFile() as output:
            for p in problems:
                calls.write(cells_call(p) if is_rice else scale_call(p))
            calls.seek(0)
            command = [*self.command, str(layout)]
            try:
                files = {"stdin": calls, "stdout": output, "stderr": subprocess.PIPE}
                done = subprocess.run(command, **files, env=ENVIRONMENT, timeout=seconds)
                report = f"exit code {done.returncode}\n{done.stderr.decode()[:3000]}"
            except subprocess.TimeoutExpired:
                report = "no answer in time"
            output.seek(0)
            answers = [read_cells(output, p) if is_rice else read_numbers(output, p) for p in problems]
        if None in answers:
            raise Crash(answers[: answers.index(None)], report)
        return answers


def read(file, kind, n):
    data = file.read(np.dtype(kind).itemsize * n)
    return np.frombuffer(data, kind) if len(data) == np.dtype(kind).itemsize * n else None


def read_cells(file, problem):
    n = len(problem.bit)
    head, to, pixels = read(file, "i4", 2), read(file, STATE, n), read(file, "i4", n * problem.n_px)
    return None if pixels is None else Answer(int(head[0]), bool(head[1]), pixels.reshape(n, -1), to)


def read_numbers(file, problem):
    head, values = read(file, "i4", 2), read(file, "f4", len(problem.stored))
    return None if head is None or values is None else Answer(int(head[0]), bool(head[1]), values, None)
