"""Shared engine of the fuzz lane.

The fuzz tests (``pytest -m fuzz``) are seeded and bounded, so the PR lane is
deterministic; the nightly workflow (``.github/workflows/fuzz-nightly.yml``)
runs the same tests with a date-derived seed and a much larger case count.
Everything is driven by environment variables, read once here:

``TORCHFITS_FUZZ_SEED``
    First seed (default 0). Seeds are ``SEED, SEED + 1, ...``.
``TORCHFITS_FUZZ_SCALE``
    Multiplier on every test's default case count (default 1).
``TORCHFITS_FUZZ_BUDGET``
    Wall-clock seconds one fuzz test function may spend in total; once spent,
    its remaining seeds skip (default: no budget).
``TORCHFITS_FUZZ_ARTIFACTS``
    Directory that receives every input which crashed, hung or raised an
    unexpected exception, with a ``.txt`` note saying how to replay it. The
    nightly workflow uploads it. A crashing input belongs in
    ``tests/data/fuzz_regressions/`` once fixed (``test_fuzz_regressions.py``
    replays that directory).

Hostile inputs are read in a child interpreter (``python tests/_fuzz.py child
LISTING START``), so a crash or a hang in native code is recorded against the
input and operation that caused it instead of killing the test session.
"""

from __future__ import annotations

import json
import math
import os
import re
import selectors
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REGRESSIONS = HERE / "data" / "fuzz_regressions"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


SEED = _env_int("TORCHFITS_FUZZ_SEED", 0)
SCALE = _env_float("TORCHFITS_FUZZ_SCALE", 1.0) or 1.0
BUDGET = _env_float("TORCHFITS_FUZZ_BUDGET", None)
ARTIFACTS = os.environ.get("TORCHFITS_FUZZ_ARTIFACTS", "").strip() or None
# A child that prints nothing for this long is hung.
HANG_S = _env_float("TORCHFITS_FUZZ_HANG_S", 60.0) or 60.0

_started: dict[str, float] = {}


NUMBERS = ["u1", "i1", "i2", "i4", "i8", "u2", "u4", "u8", "f4", "f8"]


def holds(dtype, values):
    """Whether these numbers are the same in this type."""
    if dtype[0] in "iu":
        limits = np.iinfo(dtype)
        return all(
            value == int(value) and limits.min <= value <= limits.max
            for value in values
        )
    with np.errstate(over="ignore"):
        return all(np.array(value, dtype).item() == value for value in values)


def seeds(default_count: int) -> list[int]:
    """The seeds a test runs: ``default_count`` scaled by TORCHFITS_FUZZ_SCALE."""
    return [SEED + i for i in range(max(1, math.ceil(default_count * SCALE)))]


def check_budget(name: str) -> None:
    """Skip once test function ``name`` has spent TORCHFITS_FUZZ_BUDGET seconds."""
    import pytest

    start = _started.setdefault(name, time.monotonic())
    if BUDGET is not None and time.monotonic() - start > BUDGET:
        pytest.skip(f"fuzz budget of {BUDGET:g}s spent for {name}")


def keep(path: str | os.PathLike[str], note: str) -> str | None:
    """Copy a failing input into TORCHFITS_FUZZ_ARTIFACTS with a note."""
    if not ARTIFACTS or not os.path.exists(path):
        return None
    out = Path(ARTIFACTS)
    out.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", note)[:80].strip("_") or "case"
    dest = out / f"{stem}-{Path(path).name}"
    n = 1
    while dest.exists():
        dest = out / f"{stem}-{n}-{Path(path).name}"
        n += 1
    shutil.copyfile(path, dest)
    dest.with_suffix(".txt").write_text(
        f"{note}\nseed base TORCHFITS_FUZZ_SEED={SEED}\n"
        f"replay: python tests/_fuzz.py replay {dest.name}\n"
    )
    return str(dest)


# --------------------------------------------------------------------------
# Hostile inputs: valid base files, then structural mutations
# --------------------------------------------------------------------------


def make_bases(directory: str | os.PathLike[str]) -> dict[str, str]:
    """Write one small, valid file per HDU flavour the mutators start from."""
    import torch

    import torchfits

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    bases: dict[str, str] = {}

    def at(name: str) -> str:
        p = str(d / f"base_{name}.fits")
        bases[name] = p
        return p

    torchfits.write(
        at("img"),
        torch.arange(600, dtype=torch.int16).reshape(20, 30),
        header={"BSCALE": 2.0, "BZERO": 10.0, "BLANK": 5},
        overwrite=True,
        checksum=True,
    )
    n = 40
    rng = np.random.default_rng(0)
    torchfits.table.write(
        at("tab"),
        {
            "ID": np.arange(n, dtype=np.int64),
            "F": rng.standard_normal(n).astype(np.float32),
            "S": np.array([f"s{i}" for i in range(n)]),
            "V": np.arange(3 * n, dtype=np.int32).reshape(n, 3),
            "T": np.arange(6 * n, dtype=np.float64).reshape(n, 2, 3),
            "VLA": [np.arange(i % 5, dtype=np.float32) for i in range(n)],
            "L": np.arange(n) % 2 == 0,
            "B": (np.arange(n * 5).reshape(n, 5) % 3) == 0,
            "SC": np.arange(n, dtype=np.int32),
            "U": np.arange(n, dtype=np.uint16),
        },
        schema={
            "B": {"format": "5X"},
            "SC": {"format": "J", "bscale": 0.5, "bzero": 3.0, "tnull": 7},
        },
        overwrite=True,
        checksum=True,
    )
    x = torch.arange(64 * 48, dtype=torch.int16).reshape(64, 48)
    torchfits.write(
        at("comp_rice"), x, compress="RICE_1", overwrite=True, tile_shape=(16, 16)
    )
    xf = torch.from_numpy(rng.standard_normal((40, 33)).astype(np.float32))
    xf[3, 4] = float("nan")
    torchfits.write(
        at("comp_gz2"),
        xf,
        compress="GZIP_2",
        overwrite=True,
        quantize_level=8.0,
        dither_seed=3,
    )
    torchfits.write(
        at("comp_h"),
        torch.from_numpy(rng.standard_normal((32, 32)).astype(np.float32)),
        compress="HCOMPRESS_1",
        overwrite=True,
    )
    torchfits.write(
        at("comp_plio"),
        (torch.arange(32 * 20) % 7).to(torch.int32).reshape(32, 20),
        compress="PLIO_1",
        overwrite=True,
    )
    torchfits.table.write(
        at("ascii"),
        {
            "ID": np.arange(10, dtype=np.int32),
            "X": np.linspace(0, 1, 10),
            "S": np.array(["a"] * 10),
        },
        table_type="ascii",
        overwrite=True,
    )
    torchfits.write(
        at("cube"),
        torch.from_numpy(rng.standard_normal((3, 10, 12))),
        overwrite=True,
    )
    # A tile-compressed table (ZTABLE): RICE and GZIP columns, P and Q
    # descriptors, strings and bits, several tiles.
    m = 300
    torchfits.table.write(
        at("ztable"),
        {
            "i": rng.integers(0, 1000, m).astype(np.int32),
            "f": rng.normal(size=m),
            "s": np.array(["xyz"] * m),
            "v": [rng.normal(size=i % 6) for i in range(m)],
            "h": rng.integers(0, 100, m).astype(np.int16),
            "q": [np.arange(i % 5, dtype=np.int32) for i in range(m)],
            "b": rng.integers(0, 2, (m, 9)).astype(bool),
        },
        compress={"h": "RICE_1", "q": "RICE_1"},
        tile_rows=40,
        schema={"q": {"format": "1QJ"}},
        overwrite=True,
    )
    return bases


def hdu_spans(raw: bytes) -> list[tuple[int, int, int]]:
    """``(header_start, data_start, data_end)`` per HDU, as far as it parses."""
    out = []
    off = 0
    size = len(raw)
    while off + 2880 <= size:
        start = off
        keys: dict[str, str] = {}
        end = False
        while off + 2880 <= size and not end:
            for k in range(36):
                card = raw[off + 80 * k : off + 80 * k + 80].decode("ascii", "replace")
                if card.rstrip() == "END":
                    end = True
                    break
                m = re.match(r"^([A-Z0-9_-]{1,8})\s*=\s*([^/]*)", card)
                if m:
                    keys[m.group(1).strip()] = m.group(2).strip().strip("'").strip()
            off += 2880
        if not end:
            break
        try:
            naxis = int(keys.get("NAXIS", 0))
            if not 0 <= naxis <= 999:  # a hostile NAXIS: stop parsing here
                break
            nbytes = 0
            if naxis:
                nbytes = 1
                for i in range(1, naxis + 1):
                    nbytes *= int(keys.get(f"NAXIS{i}", 0))
                nbytes = (
                    (nbytes * int(keys.get("GCOUNT", 1)) + int(keys.get("PCOUNT", 0)))
                    * abs(int(keys.get("BITPIX", 8)))
                    // 8
                )
        except ValueError:
            break
        if nbytes < 0:
            break
        out.append((start, off, off + nbytes))
        off += (nbytes + 2879) // 2880 * 2880
    return out


def cards(raw: bytes) -> list[tuple[int, str]]:
    """``(offset, text)`` of every header card of every parsable HDU."""
    out = []
    for start, data, _ in hdu_spans(raw):
        for off in range(start, data, 80):
            card = raw[off : off + 80].decode("ascii", "replace")
            out.append((off, card))
            if card.rstrip() == "END":
                break
    return out


def fmt_card(key: str, value: object) -> bytes:
    key = key.ljust(8)[:8]
    if isinstance(value, str):
        text = "'" + value.replace("'", "''").ljust(8) + "'"
        card = f"{key}= {text:<20}"
    else:
        card = f"{key}= {value!s:>20}"
    return card.ljust(80)[:80].encode("ascii", "replace")


HOSTILE_INTS = [
    0,
    -1,
    1,
    2,
    3,
    -2147483648,
    2147483647,
    2147483648,
    9223372036854775807,
    -9223372036854775808,
    99999999999999999999,
    65536,
    1000000000,
    2880,
    7,
]
HOSTILE_STRS = [
    "",
    "abc",
    "1PJ(-5)",
    "1QE(99999999999)",
    "999999999999E",
    "-1J",
    "0J",
    "2147483648A",
    "3D(",
    "(0,0)",
    "(9999999,9999999)",
    "(-1,3)",
    "(3,2",
    "RICE_1",
    "GZIP_9",
    "PLIO_1",
    "HCOMPRESS_1",
    "NOCOMPRESS",
    "SUBTRACTIVE_DITHER_2",
    "1PB",
    "PJ",
    "1X",
    "200X",
    "A",
    "0A",
    "E15.7",
    "I9999999999",
]
HOSTILE_FLOATS = ["0.0", "-0.0", "1E300", "-1E300", "1E-300", "NAN", "1E999"]
STRUCTURAL = re.compile(
    r"^(NAXIS|BITPIX|PCOUNT|GCOUNT|THEAP|TFIELDS|TFORM|TDIM|ZBITPIX|ZNAXIS|ZTILE"
    r"|ZCMPTYPE|ZQUANTIZ|ZNAME|ZVAL|TNULL|TSCAL|TZERO|BSCALE|BZERO|BLANK|ZBLANK"
    r"|ZSCALE|ZZERO|ZDITHER|TBCOL|XTENSION|SIMPLE|EXTEND|ZIMAGE|ZPCOUNT|ZGCOUNT"
    r"|ZFORM|ZCTYP|ZTABLE)"
)


def mutate(rng: np.random.Generator, raw: bytes) -> tuple[str, bytes]:
    """One structural mutation: truncation, a hostile card, corrupt data
    bytes, hostile heap/tile descriptors or header byte noise."""
    nblk = len(raw) // 2880
    if nblk == 0:
        return "noop", raw
    choice = rng.random()
    if choice < 0.2:
        if rng.random() < 0.5:
            cut = int(rng.integers(0, nblk)) * 2880
        else:
            cut = int(rng.integers(1, len(raw)))
        return f"truncate@{cut}", raw[:cut]
    buf = bytearray(raw)
    if choice < 0.75:
        valued = [
            c for c in cards(raw) if re.match(r"^[A-Z]", c[1]) and c[1][8:10] == "= "
        ]
        if not valued:
            return "noop", raw
        struct = [c for c in valued if STRUCTURAL.match(c[1])]
        pool = struct if struct and rng.random() < 0.9 else valued
        off, card = pool[int(rng.integers(len(pool)))]
        key = card[:8].strip()
        r = rng.random()
        if r < 0.55:
            value: object = HOSTILE_INTS[int(rng.integers(len(HOSTILE_INTS)))]
            m = re.match(r"^[A-Z0-9_-]+\s*=\s*(-?\d+)", card)
            if m and rng.random() < 0.4:
                value = int(m.group(1)) + int(rng.choice([-1, 1, 2, -2, 1000]))
            buf[off : off + 80] = fmt_card(key, value)
        elif r < 0.85:
            value = HOSTILE_STRS[int(rng.integers(len(HOSTILE_STRS)))]
            buf[off : off + 80] = fmt_card(key, value)
        else:
            value = HOSTILE_FLOATS[int(rng.integers(len(HOSTILE_FLOATS)))]
            buf[off : off + 80] = f"{key:<8}= {value:>20}".ljust(80).encode()
        return f"card {key}={value!r}", bytes(buf)
    spans = hdu_spans(raw)
    if choice < 0.85:
        lo = 2880
        if len(buf) <= lo:
            return "noop", raw
        k = int(rng.integers(1, 20))
        for _ in range(k):
            buf[int(rng.integers(lo, len(buf)))] = int(rng.integers(0, 256))
        return f"databytes x{k}", bytes(buf)
    if choice < 0.95:
        # Hostile big-endian words over the second HDU's data: VLA heap and
        # tile descriptors live there.
        if len(spans) < 2 or spans[1][1] + 4 >= len(buf):
            return "noop", raw
        k = int(rng.integers(1, 6))
        for _ in range(k):
            i = int(rng.integers(spans[1][1], len(buf) - 4))
            word = int(
                rng.choice([0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0x00100000, 0, 1, 2880])
            )
            buf[i : i + 4] = word.to_bytes(4, "big")
        return f"desc x{k}", bytes(buf)
    k = int(rng.integers(1, 10))
    for _ in range(k):
        buf[int(rng.integers(0, min(len(buf), 2880 * 3)))] = int(rng.integers(32, 127))
    return f"hdrbytes x{k}", bytes(buf)


ZTABLE_KEYS = [
    "ZNAXIS1",
    "ZNAXIS2",
    "ZTILELEN",
    "ZPCOUNT",
    "NAXIS1",
    "NAXIS2",
    "PCOUNT",
    "THEAP",
    "TFIELDS",
] + [f"{k}{i}" for k in ("ZFORM", "TFORM", "ZCTYP") for i in range(1, 8)]
ZTABLE_INTS = [
    "0",
    "1",
    "-1",
    "7",
    "40",
    "41",
    "300",
    "301",
    "2147483647",
    "9223372036854775807",
    "-9223372036854775808",
    "99999999999",
    "3",
]
ZTABLE_FORMS = [
    "1PB",
    "1QB",
    "1PJ(3)",
    "0J",
    "3J",
    "1QJ(4)",
    "1J",
    "9999999999999B",
    "1PX",
    "1E",
    "1K",
    "X",
    "2147483647A",
]
ZTABLE_CTYPES = ["RICE_1", "GZIP_1", "GZIP_2", "BOGUS"]


def mutate_ztable_header(rng: np.random.Generator, raw: bytes) -> tuple[str, bytes]:
    """Set 1-3 of a ZTABLE's structural keys to hostile values (added if absent)."""
    spans = hdu_spans(raw)
    start, data, _ = spans[1]
    header = [raw[o : o + 80].decode("ascii") for o in range(start, data, 80)]
    end = next(i for i, c in enumerate(header) if c.rstrip() == "END")
    body = header[:end]
    done = []
    for _ in range(int(rng.integers(1, 4))):
        key = str(rng.choice(ZTABLE_KEYS))
        if key.startswith(("ZFORM", "TFORM")):
            card = fmt_card(key, str(rng.choice(ZTABLE_FORMS))).decode()
        elif key.startswith("ZCTYP"):
            card = fmt_card(key, str(rng.choice(ZTABLE_CTYPES))).decode()
        else:
            card = fmt_card(key, int(str(rng.choice(ZTABLE_INTS)))).decode()
        hits = [i for i, c in enumerate(body) if c[:8].strip() == key]
        for i in hits:
            body[i] = card
        if not hits:
            body.append(card)
        done.append(card[:30].strip())
    text = "".join(body) + "END".ljust(80)
    text += " " * (-len(text) % 2880)
    return "ztable header " + "; ".join(done), raw[:start] + text.encode() + raw[data:]


def mutate_ztable_bytes(rng: np.random.Generator, raw: bytes) -> tuple[str, bytes]:
    """1-12 random byte writes or bit flips inside a ZTABLE's data unit."""
    data = hdu_spans(raw)[1][1]
    buf = bytearray(raw)
    k = int(rng.integers(1, 13))
    for _ in range(k):
        pos = int(rng.integers(data, len(buf)))
        if rng.random() < 0.5:
            buf[pos] = int(rng.integers(0, 256))
        else:
            buf[pos] ^= 1 << int(rng.integers(0, 8))
    return f"ztable bytes x{k}", bytes(buf)


FAMILIES = {
    "hostile": (
        "img",
        "tab",
        "comp_rice",
        "comp_gz2",
        "comp_h",
        "comp_plio",
        "ascii",
        "cube",
    ),
    "ztable_header": ("ztable",),
    "ztable_bytes": ("ztable",),
}


def mutants(
    family: str,
    bases: dict[str, str],
    seed: int,
    count: int,
    out: str | os.PathLike[str],
) -> list[str]:
    """Write ``count`` deterministic mutants of ``family`` for ``seed``."""
    rng = np.random.default_rng([seed, sorted(FAMILIES).index(family)])
    names = FAMILIES[family]
    paths = []
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    for k in range(count):
        name = names[int(rng.integers(len(names)))]
        raw = Path(bases[name]).read_bytes()
        desc = []
        for _ in range(int(rng.integers(1, 3)) if family == "hostile" else 1):
            if family == "hostile":
                what, raw = mutate(rng, raw)
            elif family == "ztable_header":
                what, raw = mutate_ztable_header(rng, raw)
            else:
                what, raw = mutate_ztable_bytes(rng, raw)
            desc.append(what)
        path = d / f"{family}-s{seed}-{k}-{name}.fits"
        path.write_bytes(raw)
        path.with_suffix(".txt").write_text(" | ".join(desc) + "\n")
        paths.append(str(path))
    return paths


# --------------------------------------------------------------------------
# Child: every read path over a list of files, one record per operation
# --------------------------------------------------------------------------

# A hostile file must be refused with one of these (the documented error
# classes in torchfits._errors derive from them). Anything else -- a
# TypeError, AttributeError, ZeroDivisionError or SystemError escaping from a
# parser, or a MemoryError: a few-kB file must not make a reader allocate
# gigabytes -- is a bug, as is a crash or a hang.
ALLOWED = (
    ValueError,
    OSError,
    RuntimeError,
    LookupError,
    OverflowError,
    EOFError,
)

# The child's address-space cap (Linux): a runaway allocation then fails as
# a MemoryError against its input instead of drawing the OOM killer onto the
# host. A child imports torch in about 1.1 GB of address space.
MAX_GB = _env_float("TORCHFITS_FUZZ_MAX_GB", 4.0) or 4.0


def _cap_address_space() -> None:
    preload = os.environ.get("LD_PRELOAD", "") + os.environ.get(
        "DYLD_INSERT_LIBRARIES", ""
    )
    if not sys.platform.startswith("linux") or "asan" in preload:
        return  # ASan reserves terabytes of shadow address space
    import resource

    limit = int(MAX_GB * (1 << 30))
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _ops(path: str):
    import torchfits

    def dataset():
        from torchfits.data import FitsTableDataset

        ds = FitsTableDataset(path, hdu=1)
        return [ds[i] for i in range(min(len(ds), 3))]

    t = torchfits.table
    return [
        ("read_header0", lambda: torchfits.read_header(path, 0)),
        ("num_hdus", lambda: torchfits.read_num_hdus(path)),
        ("open", lambda: [repr(h) for h in torchfits.open(path)]),
        ("hdul_data", lambda: [type(h.data).__name__ for h in torchfits.open(path)]),
        ("read0", lambda: torchfits.read(path, hdu=0)),
        ("read0_nommap", lambda: torchfits.read(path, hdu=0, mmap=False)),
        ("read1", lambda: torchfits.read(path, hdu=1)),
        ("read1_nommap", lambda: torchfits.read(path, hdu=1, mmap=False)),
        ("read2", lambda: torchfits.read(path, hdu=2)),
        ("read_tensor1", lambda: torchfits.read_tensor(path, hdu=1)),
        ("subset0", lambda: torchfits.read_subset(path, 0, 1, 1, 4, 4)),
        ("subset1", lambda: torchfits.read_subset(path, 1, 0, 0, 3, 3)),
        ("tread", lambda: t.read(path, hdu=1)),
        ("tread_nommap", lambda: t.read(path, hdu=1, mmap=False)),
        ("tread_window", lambda: t.read(path, hdu=1, row_slice=(41, 90))),
        ("tread_where", lambda: t.read(path, hdu=1, where="ID > 3")),
        ("tread_where_i", lambda: t.read(path, hdu=1, where="i > 300", mmap=False)),
        ("tscan", lambda: [b.num_rows for b in t.scan(path, hdu=1, batch_size=7)]),
        (
            "tscan_torch",
            lambda: [len(d) for d in t.scan_torch(path, hdu=1, batch_size=7)],
        ),
        ("tread_torch", lambda: t.read_torch(path, hdu=1)),
        ("tschema", lambda: str(t.schema(path, hdu=1))),
        ("tinfo", lambda: torchfits.read_table_info(path, hdu=1)),
        ("verify", lambda: torchfits.verify_checksums(path, hdu=1)),
        ("dataset", dataset),
    ]


def _selftest_fault() -> None:
    """Injected failure for the harness's own tests (TORCHFITS_FUZZ_SELFTEST)."""
    fault = os.environ.get("TORCHFITS_FUZZ_SELFTEST")
    if fault == "abort":
        os.abort()
    elif fault == "hang":
        time.sleep(3600)
    elif fault == "typeerror":
        raise TypeError("injected")


def child(listing: str, start: int) -> None:
    import faulthandler
    import warnings

    warnings.simplefilter("ignore")
    import torchfits

    _cap_address_space()

    paths = [ln.strip() for ln in open(listing) if ln.strip()]
    only = os.environ.get("TORCHFITS_FUZZ_OPS")
    only_set = set(only.split(",")) if only else None
    for i in range(start, len(paths)):
        torchfits.clear_file_cache()
        for name, fn in _ops(paths[i]):
            if only_set and name not in only_set:
                continue
            print(f"START {i} {name}", flush=True)
            faulthandler.dump_traceback_later(HANG_S / 2, exit=False)
            rec: dict[str, object] = {"i": i, "op": name, "res": "ok"}
            try:
                if i == 0 and name == "num_hdus":
                    _selftest_fault()
                fn()
            except Exception as exc:  # noqa: BLE001 - classified by the parent
                rec["res"] = "exc"
                rec["type"] = type(exc).__name__
                rec["msg"] = str(exc)[:300]
                rec["allowed"] = isinstance(exc, ALLOWED)
            faulthandler.cancel_dump_traceback_later()
            print("REC " + json.dumps(rec), flush=True)
        print(f"DONE {i}", flush=True)


# --------------------------------------------------------------------------
# Parent: run the child, restart it after a crash, classify every record
# --------------------------------------------------------------------------


@dataclass
class Outcome:
    records: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.records:
            key = str(r.get("type", r["res"]))
            out[key] = out.get(key, 0) + 1
        return out


def run_files(paths: list[str], workdir: str | os.PathLike[str]) -> Outcome:
    """Read every file through every op in a child; collect crashes, hangs
    and disallowed exceptions (each input involved is kept as an artifact)."""
    outcome = Outcome()
    listing = Path(workdir) / "listing.txt"
    listing.write_text("\n".join(paths) + "\n")
    env = dict(os.environ)
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    start = 0
    errlog = Path(workdir) / "child-stderr.txt"
    while start < len(paths):
        # stderr goes to a file: a pipe nobody drains while the child runs
        # would block a chatty child and look like a hang.
        with open(errlog, "w") as errfile:
            proc = subprocess.Popen(
                [sys.executable, "-X", "faulthandler", __file__, "child"]
                + [str(listing), str(start)],
                stdout=subprocess.PIPE,
                stderr=errfile,
                text=True,
                env=env,
            )
        assert proc.stdout is not None
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        last: tuple[int, str] | None = None
        last_time = time.monotonic()
        hung = False
        while True:
            if sel.select(timeout=1.0):
                line = proc.stdout.readline()
                if not line:
                    break
                last_time = time.monotonic()
                if line.startswith("START "):
                    _, i, op = line.split()
                    last = (int(i), op)
                elif line.startswith("REC "):
                    rec = json.loads(line[4:])
                    outcome.records.append(rec)
                    if rec["res"] == "exc" and not rec["allowed"]:
                        p = paths[rec["i"]]
                        note = f"{rec['type']} in {rec['op']}: {rec['msg']}"
                        kept = keep(p, f"exception-{rec['op']}")
                        outcome.problems.append(f"{p} [{note}] kept={kept}")
            # Interpreter start (torch import) is not an op: give it longer,
            # a loaded runner can take tens of seconds.
            limit = HANG_S if last is not None else max(HANG_S, 180.0)
            if time.monotonic() - last_time > limit:
                proc.kill()
                hung = True
                break
        proc.wait()
        err = errlog.read_text(errors="replace")
        sel.close()
        proc.stdout.close()
        if proc.returncode == 0 and not hung:
            break
        if last is None:
            outcome.problems.append(f"child died before its first op: {err[-1500:]}")
            break
        kind = f"HANG>{HANG_S:g}s" if hung else f"CRASH rc={proc.returncode}"
        p = paths[last[0]]
        kept = keep(p, f"{kind}-{last[1]}")
        outcome.problems.append(f"{p} [{kind} in {last[1]}] kept={kept}\n{err[-3000:]}")
        start = last[0] + 1
    return outcome


def replay(path: str) -> None:
    """Run one input through every op in this process, printing each result."""
    import faulthandler

    faulthandler.enable()
    out = run_files([os.path.abspath(path)], Path(path).resolve().parent)
    print(json.dumps(out.counts()))
    for problem in out.problems:
        print(problem)


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "replay":
        replay(sys.argv[2])
    else:
        raise SystemExit("usage: _fuzz.py child LISTING START | replay FILE")
