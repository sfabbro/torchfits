"""The codecs of compressed tables, against those of CFITSIO and Python."""

import ctypes
import gzip
import zlib

import numpy as np
import pytest
import reference
from both import OURS

NAMES = {1: "_byte", 2: "_short", 4: ""}


@pytest.fixture(scope="module")
def cfitsio():
    return ctypes.CDLL(reference.build())


@pytest.fixture(scope="module")
def ours():
    library = ctypes.CDLL(OURS)
    library.bl_error.restype = ctypes.c_char_p
    return library


def pack(ours, name, data, *size, room=None):
    room = len(data) + len(data) // 7 + 64 if room is None else room
    out, n = ctypes.create_string_buffer(room), ctypes.c_int64()
    code = getattr(ours, name)(data, ctypes.c_int64(len(data)), *size, out, ctypes.c_int64(room), ctypes.byref(n))
    return out.raw[: n.value] if code == 0 else code


def unpack(ours, name, packed, *size, n):
    out = ctypes.create_string_buffer(b"?" * (n + 1))
    code = getattr(ours, name)(packed, ctypes.c_int64(len(packed)), *size, out, ctypes.c_int64(n))
    assert out.raw[n : n + 1] == b"?"
    return out.raw[:n] if code == 0 else code


def random_numbers(rng, size):
    """Noise of any width around a slope, runs of the same number, and single ones that stick out."""
    n = int(rng.choice([1, 2, 31, 32, 33, 100, 4096, 4097, 9000]))
    noise = rng.normal(0, 2.0 ** rng.uniform(-3, 8 * size), n)
    numbers = noise + rng.integers(0, 3) * np.arange(n)
    if rng.random() < 0.3:
        numbers[: n // 2] = numbers[0]
    if rng.random() < 0.3:
        numbers = np.where(rng.random(n) < 0.02, numbers, 0)
    return numbers.astype(np.int64).astype(f"i{size}")


@pytest.mark.parametrize("size", [1, 2, 4])
def test_rice(cfitsio, ours, size):
    rng = np.random.default_rng(size)
    encode, decode = (getattr(cfitsio, name + NAMES[size]) for name in ("fits_rcomp", "fits_rdecomp"))
    for _ in range(1500):
        numbers = random_numbers(rng, size)
        data, n = numbers.astype(f">i{size}").tobytes(), len(numbers)
        out = ctypes.create_string_buffer(2 * len(data) + 64)
        length = encode(numbers.tobytes(), n, out, len(out), 32)
        expected = out.raw[:length]
        assert pack(ours, "bl_rice_encode", data, size) == expected
        assert unpack(ours, "bl_rice_decode", expected, size, n=len(data)) == data

        # Damage: the same numbers, or an error from both. The exception are codes with 26 low bits or more, which no
        # encoder writes, and of which CFITSIO loses some.
        damaged = bytearray(expected)
        if is_cut := rng.random() < 0.5:
            del damaged[rng.integers(0, len(damaged)) :]
        else:
            damaged[rng.integers(0, len(damaged))] ^= rng.integers(1, 256)
        out = np.zeros(n, f"u{size}")
        failed = decode(bytes(damaged), len(damaged), out.ctypes.data_as(ctypes.c_void_p), n, 32)
        decoded = unpack(ours, "bl_rice_decode", bytes(damaged), size, n=len(data))
        assert (size == 4 and not is_cut) or decoded == (2 if failed else out.astype(f">u{size}").tobytes())
    assert pack(ours, "bl_rice_encode", b"", size) == b""
    assert unpack(ours, "bl_rice_decode", b"", size, n=0) == b""
    assert unpack(ours, "bl_rice_decode", b"", size, n=size) == 2


def test_gzip(ours):
    rng = np.random.default_rng(0)
    for n in [0, 1, 100, 5000, 70_000, 3_000_000]:
        for most in (1, 40, 256):
            data = rng.integers(0, most, n, "u1").tobytes()
            packed = pack(ours, "bl_gzip", data)
            assert gzip.decompress(packed) == data
            for stream in (packed, gzip.compress(data, 9), zlib.compress(data), packed + b"something else"):
                assert unpack(ours, "bl_gunzip", stream, n=n) == data


def test_several_gzip_streams_are_one(ours):
    data, more, none = (gzip.compress(bytes) for bytes in (b"data", b"more", b""))
    for stream, expected in (
        (data + more, b"datamore"),
        (none + data + none + more + none, b"datamore"),
        (data + none + b"something else", b"data"),
    ):
        n = len(expected)
        assert unpack(ours, "bl_gunzip", stream, n=n) == expected
        for other, text in (n - 1, f"more than {n - 1}"), (n + 1, f"only {n} of {n + 1}"), (4, "more than 4"):
            if other != n:
                assert unpack(ours, "bl_gunzip", stream, n=other) == 2
                assert text in ours.bl_error().decode()


def test_errors(ours):
    data = bytes(range(200))
    for stream in (gzip.compress(data), zlib.compress(data)):
        for part, n, text in [
            (stream, 201, "only 200 of 201"),
            (stream, 199, "more than 199"),
            (stream[:-1], 200, "cut off"),
            (stream[:20], 200, "cut off"),
            (b"", 200, "cut off"),
            (stream[:-6] + b"??????", 200, "no valid"),
            (b"no gzip at all", 200, "no valid"),
        ]:
            assert unpack(ours, "bl_gunzip", part, n=n) == 2
            assert text in ours.bl_error().decode()
    assert pack(ours, "bl_gzip", data, room=20) == 1
    assert pack(ours, "bl_rice_encode", data, 4, room=20) == 1
    assert pack(ours, "bl_rice_encode", data, 3) == 1
    assert pack(ours, "bl_rice_encode", data[:199], 2) == 1
