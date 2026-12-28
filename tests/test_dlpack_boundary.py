"""What the native library gives to torch and numpy.

Every decoded buffer leaves Rust without a copy: torch and numpy both take it
over from a DLPack capsule. These tests pin that contract directly: storage
identity, lifetime after the native result and capsule are gone, capsules that
nobody takes, concurrent first use (which is what imports torch), empty
results, and the unsigned / complex / bool dtypes.

Only the public ``torchfits`` API and ``torchfits._native`` are used, and every
input file is built byte-by-byte here, so the file runs against an installed
wheel as well as a source checkout.
"""

from __future__ import annotations

import gc
import os
import struct
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

import native_calls as cpp
import torchfits
from torchfits import _native
from torchfits._native_arrays import numpy_export

# ---------------------------------------------------------------------------
# Byte-level FITS builders (no writer under test is involved)
# ---------------------------------------------------------------------------


def _card(key: str, value: str) -> str:
    return f"{key:<8}= {value:>20}".ljust(80)


def _block(cards: list[str]) -> bytes:
    text = "".join(cards) + "END".ljust(80)
    return (text + " " * ((-len(text)) % 2880)).encode()


def _pad(data: bytes) -> bytes:
    return data + b"\0" * ((-len(data)) % 2880)


PRIMARY = _block(
    [
        _card("SIMPLE", "T"),
        _card("BITPIX", "8"),
        _card("NAXIS", "0"),
        _card("EXTEND", "T"),
    ]
)


def _image(bitpix: int, shape: tuple[int, ...], raw: bytes, extra=()) -> bytes:
    cards = [
        _card("XTENSION", "'IMAGE   '"),
        _card("BITPIX", str(bitpix)),
        _card("NAXIS", str(len(shape))),
    ]
    for i, n in enumerate(reversed(shape), 1):
        cards.append(_card(f"NAXIS{i}", str(n)))
    cards += [_card("PCOUNT", "0"), _card("GCOUNT", "1")]
    cards += [_card(k, v) for k, v in extra]
    return _block(cards) + _pad(raw)


def _bintable(columns, nrows: int, data: bytes, heap: bytes = b"") -> bytes:
    """columns: (name, tform, width_bytes, extra cards with {i} placeholders)."""
    width = sum(c[2] for c in columns)
    cards = [
        _card("XTENSION", "'BINTABLE'"),
        _card("BITPIX", "8"),
        _card("NAXIS", "2"),
        _card("NAXIS1", str(width)),
        _card("NAXIS2", str(nrows)),
        _card("PCOUNT", str(len(heap))),
        _card("GCOUNT", "1"),
        _card("TFIELDS", str(len(columns))),
    ]
    for i, (name, tform, _width, extra) in enumerate(columns, 1):
        cards += [_card(f"TTYPE{i}", f"'{name}'"), _card(f"TFORM{i}", f"'{tform}'")]
        cards += [_card(k.format(i=i), v) for k, v in extra]
    return _block(cards) + _pad(data + heap)


U16 = np.array([[0, 1], [65535, 32768]], dtype=np.uint16)
U32 = np.array([0, 1, 2**32 - 1, 2**31], dtype=np.uint32)
U64 = np.array([0, 1, 2**64 - 1, 2**63], dtype=np.uint64)
U8_IMG = np.arange(250, 256, dtype=np.uint8).reshape(2, 3)
F32_IMG = (np.arange(64 * 48, dtype=np.float32) * 0.25).reshape(64, 48)

# Image HDUs in the image file, with their expected arrays.
IMAGES = {
    1: U8_IMG,
    2: U16,
    3: U32,
    4: U64,
    5: F32_IMG,
    6: np.zeros((0, 3), dtype=np.int32),
}

COL_U8 = np.array([0, 1, 254, 255], dtype=np.uint8)
COL_U16 = np.array([0, 1, 65535, 32768], dtype=np.uint16)
COL_U32 = U32
COL_U64 = U64
COL_FLAG = np.array([True, False, True, False])
COL_C = np.array([1 + 2j, -3.5 + 0j, -1j, 7.25 + 8j], dtype=np.complex64)
COL_M = np.array([1e300 + 1j, -2 - 2j, 3j, 0], dtype=np.complex128)
FIXED_COLUMNS = {
    "U8": COL_U8,
    "U16": COL_U16,
    "U32": COL_U32,
    "U64": COL_U64,
    "FLAG": COL_FLAG,
    "C": COL_C,
    "M": COL_M,
}
TABLE_LAYOUT = [
    ("U8", "B", 1, []),
    ("U16", "I", 2, [("TZERO{i}", "32768")]),
    ("U32", "J", 4, [("TZERO{i}", "2147483648")]),
    ("U64", "K", 8, [("TZERO{i}", "9223372036854775808")]),
    ("FLAG", "L", 1, []),
    ("C", "C", 8, []),
    ("M", "M", 16, []),
]
VLA_ROWS = [[1, 2, 3], [], [4], [5, 6]]


def _fixed_rows() -> bytes:
    stored_u16 = (COL_U16.astype(np.int64) - 32768).astype(">i2")
    stored_u32 = (COL_U32.astype(np.int64) - 2**31).astype(">i4")
    stored_u64 = (COL_U64 ^ np.uint64(2**63)).view(np.int64).astype(">i8")
    out = []
    for i in range(len(COL_U8)):
        out.append(
            struct.pack(">B", int(COL_U8[i]))
            + stored_u16[i : i + 1].tobytes()
            + stored_u32[i : i + 1].tobytes()
            + stored_u64[i : i + 1].tobytes()
            + (b"T" if COL_FLAG[i] else b"F")
            + struct.pack(">ff", COL_C[i].real, COL_C[i].imag)
            + struct.pack(">dd", COL_M[i].real, COL_M[i].imag)
        )
    return b"".join(out)


def _vla_table() -> bytes:
    heap = b""
    descriptors = b""
    for row in VLA_ROWS:
        # (element count, byte offset into the heap)
        descriptors += struct.pack(">ii", len(row), len(heap))
        heap += b"".join(struct.pack(">i", v) for v in row)
    return _bintable([("V", "PJ(3)", 8, [])], len(VLA_ROWS), descriptors, heap)


def write_image_file(path: str) -> None:
    with open(path, "wb") as fh:
        fh.write(PRIMARY)
        fh.write(_image(8, U8_IMG.shape, U8_IMG.tobytes()))
        fh.write(
            _image(
                16,
                U16.shape,
                (U16.astype(np.int64) - 32768).astype(">i2").tobytes(),
                [("BZERO", "32768"), ("BSCALE", "1")],
            )
        )
        fh.write(
            _image(
                32,
                U32.shape,
                (U32.astype(np.int64) - 2**31).astype(">i4").tobytes(),
                [("BZERO", "2147483648"), ("BSCALE", "1")],
            )
        )
        fh.write(
            _image(
                64,
                U64.shape,
                (U64 ^ np.uint64(2**63)).view(np.int64).astype(">i8").tobytes(),
                [("BZERO", "9223372036854775808"), ("BSCALE", "1")],
            )
        )
        fh.write(_image(-32, F32_IMG.shape, F32_IMG.astype(">f4").tobytes()))
        fh.write(_image(32, (0, 3), b""))


def write_table_file(path: str) -> None:
    """HDU 1: fixed columns; HDU 2: same columns, zero rows; HDU 3: VLA."""
    with open(path, "wb") as fh:
        fh.write(PRIMARY)
        fh.write(_bintable(TABLE_LAYOUT, len(COL_U8), _fixed_rows()))
        fh.write(_bintable(TABLE_LAYOUT, 0, b""))
        fh.write(_vla_table())


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("dlpack")
    images = str(root / "images.fits")
    tables = str(root / "tables.fits")
    write_image_file(images)
    write_table_file(tables)
    return {"images": images, "tables": tables}


TORCH_DTYPE = {
    np.dtype("uint8"): torch.uint8,
    np.dtype("uint16"): torch.uint16,
    np.dtype("uint32"): torch.uint32,
    np.dtype("uint64"): torch.uint64,
    np.dtype("int32"): torch.int32,
    np.dtype("float32"): torch.float32,
    np.dtype("bool"): torch.bool,
    np.dtype("complex64"): torch.complex64,
    np.dtype("complex128"): torch.complex128,
}


def _torch_to_numpy(t: torch.Tensor) -> np.ndarray:
    # torch's .numpy() rejects uint16/32/64 on some releases; go through bytes.
    t = t.contiguous()
    return np.frombuffer(
        bytes(t.view(torch.uint8).numpy()) if t.numel() else b"",
        dtype={v: k for k, v in TORCH_DTYPE.items()}[t.dtype],
    ).reshape(tuple(t.shape))


def _for_nobody(path: str, hdu: int, columns=()) -> dict[str, _native.Array]:
    """The columns as they are before torch or numpy takes them."""
    before = _native.set_library(None)
    try:
        return cpp.read_fits_table(path, hdu, list(columns))
    finally:
        _native.set_library(before)


def _assert_tensor(t, expected: np.ndarray) -> None:
    assert isinstance(t, torch.Tensor), type(t)
    assert t.dtype == TORCH_DTYPE[expected.dtype], (t.dtype, expected.dtype)
    assert tuple(t.shape) == expected.shape
    np.testing.assert_array_equal(_torch_to_numpy(t), expected)


# ---------------------------------------------------------------------------
# dtypes and empty results
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hdu", sorted(IMAGES))
def test_image_dtypes_cross_the_boundary(files, hdu) -> None:
    expected = IMAGES[hdu]
    _assert_tensor(cpp.read_full(files["images"], hdu), expected)
    _assert_tensor(torchfits.read(files["images"], hdu=hdu), expected)


@pytest.mark.parametrize("hdu", [1, 2], ids=["rows", "empty"])
def test_table_dtypes_cross_the_boundary(files, hdu) -> None:
    n = len(COL_U8) if hdu == 1 else 0
    expect = {k: v[:n] for k, v in FIXED_COLUMNS.items()}

    as_torch = cpp.read_fits_table(files["tables"], hdu)
    assert list(as_torch) == list(expect)
    for name, values in expect.items():
        _assert_tensor(as_torch[name], values)

    with numpy_export():
        as_numpy = cpp.read_fits_table(files["tables"], hdu)
    for name, values in expect.items():
        arr = as_numpy[name]
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == values.dtype
        np.testing.assert_array_equal(arr, values)

    raw = _for_nobody(files["tables"], hdu)
    for name, values in expect.items():
        assert isinstance(raw[name], _native.Array)
        assert raw[name].dtype == values.dtype.name
        assert raw[name].shape == (n,)
        assert raw[name].nbytes == values.nbytes
        _assert_tensor(torch.from_dlpack(raw[name]), values)


def test_vla_rows_including_empty_row(files) -> None:
    values, offsets = _native.Table(files["tables"], 3).read(None)["V"]
    assert offsets.tolist() == [0, 3, 3, 4, 6]
    assert values.tolist() == [1, 2, 3, 4, 5, 6]
    assert values.dtype == torch.int32

    rows = torchfits.table.read_torch(files["tables"], hdu=3)["V"]
    assert [r.tolist() for r in rows] == VLA_ROWS


# ---------------------------------------------------------------------------
# Zero copy / storage identity
# ---------------------------------------------------------------------------


def test_torch_result_adopts_the_native_buffer(files) -> None:
    t = cpp.read_full(files["images"], 5)
    storage = t.untyped_storage()
    # Adopted as-is: the storage is exactly the decoded buffer, not a larger
    # torch allocation the data was copied into.
    assert storage.data_ptr() == t.data_ptr()
    assert storage.nbytes() == t.numel() * t.element_size()
    assert t.is_contiguous()
    # Writable, and writes land in that same buffer.
    t[0, 0] = -1.0
    assert t.data_ptr() == storage.data_ptr()
    assert float(t[0, 0]) == -1.0


def test_numpy_result_does_not_own_a_copy(files) -> None:
    with numpy_export():
        result = cpp.read_fits_table(files["tables"], 1)
    for arr in result.values():
        assert not arr.flags.owndata
        assert arr.base is not None


def test_the_same_numbers_go_to_every_library(files) -> None:
    array = _for_nobody(files["tables"], 1, ["M"])["M"]
    a, b = torch.from_dlpack(array), np.from_dlpack(array)
    assert a.data_ptr() == b.ctypes.data == array.address


# ---------------------------------------------------------------------------
# Lifetime
# ---------------------------------------------------------------------------


def _churn(files) -> None:
    """Free and reallocate native buffers so a dangling pointer gets reused."""
    for _ in range(5):
        cpp.read_full(files["images"], 5)
        cpp.read_fits_table(files["tables"], 1)
        bytearray(1 << 16)
    gc.collect()


def test_results_outlive_their_containers(files) -> None:
    table = cpp.read_fits_table(files["tables"], 1)
    kept_m = table["M"]
    with numpy_export():
        numpy_cols = cpp.read_fits_table(files["tables"], 1)
        values, _offsets = _native.Table(files["tables"], 3).read(None)["V"]
    kept_u64 = numpy_cols["U64"]
    raw = _for_nobody(files["tables"], 1, ["U32"])
    kept_raw = raw["U32"]
    image = cpp.read_full(files["images"], 5)
    image_slice = image[10:20, 5]

    del table, numpy_cols, _offsets, raw, image
    _churn(files)

    _assert_tensor(kept_m, COL_M)
    np.testing.assert_array_equal(kept_u64, COL_U64)
    assert values.tolist() == [1, 2, 3, 4, 5, 6]
    _assert_tensor(torch.from_dlpack(kept_raw), COL_U32)
    np.testing.assert_array_equal(image_slice.numpy(), F32_IMG[10:20, 5])


def test_tensor_freed_on_another_thread(files) -> None:
    import threading

    tensors = [cpp.read_full(files["images"], 5) for _ in range(8)]
    keep = tensors[0][:2, :2].clone()

    def drop(t) -> None:
        del t

    threads = [threading.Thread(target=drop, args=(tensors.pop(),)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    gc.collect()
    np.testing.assert_array_equal(keep.numpy(), F32_IMG[:2, :2])


# ---------------------------------------------------------------------------
# Subprocess checks: first use, capsules that nobody takes
# ---------------------------------------------------------------------------


def _run(script: str, *args: str, timeout: int = 120) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=dict(os.environ),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


FIRST_USE = """
import sys, threading
from torchfits import _native
assert "torch" not in sys.modules, "importing torchfits._native must not import torch"

images, tables = sys.argv[1], sys.argv[2]
n = 16
barrier = threading.Barrier(n)
results = [None] * n
errors = []

def work(i):
    try:
        barrier.wait()
        kind = i % 4
        if kind == 0:
            results[i] = ("image", _native.read_image(images, 3))
        elif kind == 1:
            results[i] = ("table", _native.Table(tables, 1).read(["U64", "C"]))
        elif kind == 2:
            results[i] = ("vla", _native.Table(tables, 3).read(None))
        else:
            _native.set_library("numpy")
            results[i] = ("numpy", _native.Table(tables, 1).read(None))
    except BaseException as exc:
        errors.append(repr(exc))

threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
for t in threads:
    t.start()
for t in threads:
    t.join(timeout=90)
assert not any(t.is_alive() for t in threads), "deadlock on first use"
assert not errors, errors

import torch
for kind, r in results:
    if kind == "image":
        assert isinstance(r, torch.Tensor) and r.dtype == torch.uint32
        assert r.tolist() == [0, 1, 2**32 - 1, 2**31]
    elif kind == "table":
        assert r["U64"].dtype == torch.uint64 and r["C"].dtype == torch.complex64
        assert r["U64"].tolist() == [0, 1, 2**64 - 1, 2**63]
    elif kind == "vla":
        assert [x.tolist() for x in r["V"]] == [[1, 2, 3, 4, 5, 6], [0, 3, 3, 4, 6]]
    else:
        assert str(r["U16"].dtype) == "uint16" and r["U16"].tolist() == [0, 1, 65535, 32768]
print("OK")
"""


def test_concurrent_first_use_imports_torch_once(files) -> None:
    out = _run(FIRST_USE, files["images"], files["tables"])
    assert "OK" in out


CAPSULES = """
import gc, os, sys
import torch
from torchfits import _native

images, big = sys.argv[1], sys.argv[2]
_native.set_library(None)
cap = _native.read_image(images, 3).__dlpack__()
assert type(cap).__name__ == "PyCapsule" and '"dltensor"' in repr(cap), repr(cap)

# A capsule that is taken after its array is gone (and gc ran) still owns valid storage.
gc.collect()
t = torch.from_dlpack(cap)
assert t.tolist() == [0, 1, 2**32 - 1, 2**31], t.tolist()
assert '"used_dltensor"' in repr(cap)
del cap  # renamed by torch: its destructor must not free the data
gc.collect()
assert t.tolist() == [0, 1, 2**32 - 1, 2**31]
del t


def rss_mb():
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20

# Capsules that nobody takes: dropping them must free the native buffer (16 MiB each).
for _ in range(3):
    _native.read_image(big, 1).__dlpack__()
base = rss_mb()
for _ in range(60):
    _native.read_image(big, 1).__dlpack__()
gc.collect()
after = rss_mb()
assert after - base < 256, f"capsules leaked: {base:.0f} -> {after:.0f} MiB"
print("OK")
"""


def test_capsules_that_nobody_takes_are_freed(files, tmp_path) -> None:
    if not os.path.exists("/proc/self/statm"):
        pytest.skip("RSS probe needs /proc")
    big = str(tmp_path / "big.fits")
    side = 2048
    with open(big, "wb") as fh:
        fh.write(PRIMARY)
        fh.write(_image(-32, (side, side), bytes(4 * side * side)))
    assert "OK" in _run(CAPSULES, files["images"], big)


def test_adopted_buffers_are_released(tmp_path) -> None:
    """Consumed capsules hand their deleter to torch; dropping tensors frees."""
    if not os.path.exists("/proc/self/statm"):
        pytest.skip("RSS probe needs /proc")
    big = str(tmp_path / "big.fits")
    side = 2048
    with open(big, "wb") as fh:
        fh.write(PRIMARY)
        fh.write(_image(-32, (side, side), bytes(4 * side * side)))

    def rss_mb() -> float:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20

    for _ in range(3):
        cpp.read_full(big, 1)
    gc.collect()
    base = rss_mb()
    for _ in range(60):
        t = cpp.read_full(big, 1)
        del t
    gc.collect()
    assert rss_mb() - base < 256
