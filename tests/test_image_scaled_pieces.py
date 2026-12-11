"""Scaled integer images (BSCALE/BZERO, or a BLANK read as NaN) from 2 MiB
of stored pixels up are pread in pieces on the core pool and converted by
CFITSIO's own routines (``read_scaled_image_pieces`` in
``core/tile_parallel.cpp``). The pixels must be bit for bit those of
CFITSIO's ``fits_read_img``, which a one-thread process still uses: every
stored width, with and without BLANK, a BLANK the stored type cannot hold,
and an extension HDU.
"""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

import torchfits

WIDTH = 1031
TARGET = 2_400_000  # stored bytes: above the 2 MiB threshold, mid-piece

# name -> (BITPIX, BSCALE, BZERO, BLANK or None)
CASES = {
    "u8": (8, 0.5, 10.0, None),
    "u8_blank": (8, 0.37, -2.0, 7),
    "u8_blank_impossible": (8, 2.0, 0.0, 300),
    "i16": (16, 2.5, -3.0, None),
    "i16_blank": (16, 1.0e-3, 7.25, -32768),
    "i16_blank_only": (16, 1.0, 0.0, -1),
    "i16_blank_impossible": (16, 0.1, 0.0, 40000),
    "i32": (32, 1.0e-3, 7.0, None),
    "i32_blank": (32, 3.3, -1.0e5, 123456),
    "i64": (64, 3.0, 0.5, None),
    "i64_blank": (64, 1.0e-7, 2.0, -99),
}
DTYPES = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8"}


def _cards(bitpix, rows, scale, zero, blank, primary=True):
    head = (
        ["SIMPLE  =                    T"]
        if primary
        else [
            "XTENSION= 'IMAGE   '",
        ]
    )
    head += [
        f"BITPIX  = {bitpix:20d}",
        "NAXIS   =                    2",
        f"NAXIS1  = {WIDTH:20d}",
        f"NAXIS2  = {rows:20d}",
    ]
    if not primary:
        head += ["PCOUNT  =                    0", "GCOUNT  =                    1"]
    head += [f"BSCALE  = {scale:20.12G}", f"BZERO   = {zero:20.12G}"]
    if blank is not None:
        head.append(f"BLANK   = {blank:20d}")
    return head


def _block(cards):
    text = "".join(c.ljust(80) for c in [*cards, "END"]).encode("ascii")
    return text + b" " * (-len(text) % 2880)


def _write(path, name, hdu):
    bitpix, scale, zero, blank = CASES[name]
    dtype = np.dtype(DTYPES[bitpix])
    rows = -(-TARGET // (WIDTH * dtype.itemsize))
    rng = np.random.default_rng(bitpix)
    info = np.iinfo(dtype)
    raw = rng.integers(info.min, info.max, size=(rows, WIDTH), endpoint=True)
    raw = raw.astype(dtype)
    if blank is not None and info.min <= blank <= info.max:
        raw.flat[::977] = blank
    data = raw.tobytes()
    data += b"\0" * (-len(data) % 2880)
    if hdu == 0:
        out = _block(_cards(bitpix, rows, scale, zero, blank)) + data
    else:
        primary = _block(
            [
                "SIMPLE  =                    T",
                "BITPIX  =                    8",
                "NAXIS   =                    0",
                "EXTEND  =                    T",
            ]
        )
        out = primary + _block(_cards(bitpix, rows, scale, zero, blank, False)) + data
    path.write_bytes(out)


def _bits(t: torch.Tensor) -> np.ndarray:
    a = t.numpy()
    return a.view(np.uint32 if a.dtype == np.float32 else np.uint64)


@pytest.mark.parametrize("hdu", [0, 1])
def test_pieces_match_cfitsio_bit_for_bit(tmp_path, hdu):
    paths = {}
    for name in CASES:
        paths[name] = tmp_path / f"{name}.fits"
        _write(paths[name], name, hdu)
    script = textwrap.dedent(
        f"""
        import numpy as np, torchfits
        for name, path in {dict((k, str(v)) for k, v in paths.items())!r}.items():
            np.save(path + ".npy", torchfits.read(path, hdu={hdu}, mmap=False).numpy())
        """
    )
    env = {**os.environ, "TORCHFITS_NUM_THREADS": "1"}
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    for name, path in paths.items():
        bitpix = CASES[name][0]
        want = np.load(str(path) + ".npy")
        for mmap in (False, True):
            got = torchfits.read(str(path), hdu=hdu, mmap=mmap)
            assert got.dtype == (torch.float32 if bitpix <= 16 else torch.float64), name
            assert np.array_equal(_bits(got), _bits(torch.from_numpy(want))), name
        if CASES[name][3] is not None and "impossible" not in name:
            assert np.isnan(want).any(), name  # BLANK pixels did become NaN


def test_scaled_values_are_the_formula(tmp_path):
    """Independent of CFITSIO: stored * BSCALE + BZERO in double, rounded to
    float32, and NaN at BLANK."""
    path = tmp_path / "i16.fits"
    _write(path, "i16_blank", 0)
    bitpix, scale, zero, blank = CASES["i16_blank"]
    got = torchfits.read(str(path), mmap=False).numpy()
    header = 2880
    rows = got.shape[0]
    raw = np.frombuffer(
        path.read_bytes()[header : header + rows * WIDTH * 2], dtype=">i2"
    ).reshape(rows, WIDTH)
    want = (raw.astype(np.float64) * scale + zero).astype(np.float32)
    want[raw == blank] = np.nan
    np.testing.assert_array_equal(got, want)


def test_pcount_parameters_are_not_pixels(tmp_path):
    """PCOUNT=4 int16 parameters (11, 22, 33, 44) precede the image: CFITSIO
    skips them, and the pieces must too (pixel [0, 0] was 11 * 2.5 - 3 = 24.5
    on 4 threads and NaN, the BLANK it is, on 1 thread)."""
    from torchfits import _core

    rows, pcount, scale, zero, blank = 1200, 4, 2.5, -3.0, -32768
    raw = np.random.default_rng(1).integers(-30000, 30000, size=(rows, WIDTH))
    raw = raw.astype(">i2")
    raw.flat[::977] = blank
    data = np.array([11, 22, 33, 44], dtype=">i2").tobytes() + raw.tobytes()
    head = _cards(16, rows, scale, zero, blank)
    head += [f"PCOUNT  = {pcount:20d}", "GCOUNT  =                    1"]
    path = tmp_path / "pcount.fits"
    path.write_bytes(_block(head) + data + b"\0" * (-len(data) % 2880))
    want = (raw.astype(np.float64) * scale + zero).astype(np.float32)
    want[raw == blank] = np.nan
    limit = _core.thread_limit()
    try:
        for threads in (1, 4):
            _core.set_thread_limit(threads)
            got = torchfits.read(str(path), mmap=False, use_cache=False).numpy()
            assert np.isnan(got[0, 0]), threads
            np.testing.assert_array_equal(got, want)
    finally:
        _core.set_thread_limit(limit)
