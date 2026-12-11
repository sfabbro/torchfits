"""Seeded differential fuzzing of the image read/write paths.

Random images (every dtype, 1-3 axes, odd sizes, NaN) are written and read
back through every path, which must agree: ``read`` with and without mmap
and cache, ``read_tensor``, ``read_subset`` and the subset reader on random
cutouts. Scaled images (BSCALE/BZERO/BLANK, including the unsigned and
signed-byte conventions) are checked against the stored integers. Tile
compression is fuzzed over every codec, tile shape, quantize level, dither
method and seed: lossless cases must round-trip exactly, lossy ones must
decode identically with and without mmap and cache and on cutouts, keep the
NaN mask, and -- when astropy is importable -- decode the same as astropy.
"""

from __future__ import annotations

import importlib

import _fuzz as fuzz
import numpy as np
import pytest
import torch

import torchfits

pytestmark = pytest.mark.fuzz

DTYPES = ["uint8", "int8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]
DTYPES += ["float32", "float64"]
CODECS = ["RICE_1", "GZIP_1", "GZIP_2", "PLIO_1", "HCOMPRESS_1"]
if getattr(importlib.import_module("torchfits._C"), "HAS_BZIP2", False):
    CODECS.append("BZIP2_1")

try:  # an optional oracle; never a dependency of the lane
    from astropy.io import fits as afits
except ImportError:  # pragma: no cover - depends on the environment
    afits = None


def _image(rng, dt, shape):
    if np.dtype(dt).kind in "iu":
        info = np.iinfo(dt)
        lo, hi = [
            (int(info.min), int(info.max)),
            (max(int(info.min), 0), min(int(info.max), 1000)),
            (max(int(info.min), -50), min(int(info.max), 50)),
        ][int(rng.integers(3))]
        return rng.integers(lo, hi, size=shape, dtype=dt, endpoint=True)
    x = (rng.standard_normal(shape) * 10.0 ** int(rng.integers(-2, 5))).astype(dt)
    if x.size and rng.random() < 0.5:
        flat = x.reshape(-1)
        flat[
            rng.integers(0, flat.size, size=int(rng.integers(0, flat.size // 10 + 2)))
        ] = np.nan
    return x


def _np(t):
    return t.cpu().numpy()


def _assert_same(got, want, what, tol=0.0):
    got = np.asarray(got)
    want = np.asarray(want)
    assert got.shape == want.shape, f"{what}: shape {got.shape} != {want.shape}"
    if got.dtype.kind == "f" or want.dtype.kind == "f":
        g = got.astype(np.float64)
        w = want.astype(np.float64)
        assert np.array_equal(np.isnan(g), np.isnan(w)), f"{what}: NaN mask differs"
        ok = ~np.isnan(g)
        if tol:
            d = np.abs(g[ok] - w[ok])
            assert not d.size or d.max() <= tol, f"{what}: max |d| {d.max()} > {tol}"
        else:
            assert np.array_equal(g[ok], w[ok]), f"{what}: values differ"
    else:
        assert np.array_equal(got, want), f"{what}: values differ"


def _cutout(rng, shape):
    h, w = shape[-2], shape[-1]
    x1 = int(rng.integers(0, w))
    y1 = int(rng.integers(0, h))
    return x1, y1, int(rng.integers(x1 + 1, w + 1)), int(rng.integers(y1 + 1, h + 1))


@pytest.mark.parametrize("seed", fuzz.seeds(12))
def test_plain_images_agree_on_every_path(tmp_path, seed):
    fuzz.check_budget("images-plain")
    rng = np.random.default_rng([seed, 1])
    dt = str(rng.choice(DTYPES))
    shape = tuple(int(rng.integers(1, 40)) for _ in range(int(rng.integers(1, 4))))
    x = _image(rng, dt, shape)
    path = tmp_path / "p.fits"
    torchfits.write(
        path, torch.from_numpy(x.copy()) if rng.random() < 0.5 else x, overwrite=True
    )
    try:
        for kw in ({}, {"mmap": True}, {"mmap": False}, {"use_cache": False}):
            _assert_same(_np(torchfits.read(str(path), **kw)), x, f"read{kw}")
        _assert_same(_np(torchfits.read_tensor(str(path))), x, "read_tensor")
        if len(shape) >= 2:
            x1, y1, x2, y2 = _cutout(rng, shape)
            want = x[..., y1:y2, x1:x2]
            _assert_same(
                _np(torchfits.read_subset(str(path), 0, x1, y1, x2, y2)), want, "subset"
            )
            with torchfits.open_subset_reader(str(path), hdu=0) as reader:
                _assert_same(_np(reader(x1, y1, x2, y2)), want, "subset reader")
    except AssertionError:
        fuzz.keep(path, f"images-plain-{seed}")
        raise


@pytest.mark.parametrize("seed", fuzz.seeds(12))
def test_scaled_images_match_the_stored_integers(tmp_path, seed):
    fuzz.check_budget("images-scaled")
    rng = np.random.default_rng([seed, 2])
    stored = str(rng.choice(["uint8", "int16", "int32", "int64"]))
    shape = (int(rng.integers(1, 30)), int(rng.integers(1, 30)))
    raw = _image(rng, stored, shape)
    bscale = float(rng.choice([1.0, 2.0, 0.5, 1e-3, 3.7]))
    bzero = float(rng.choice([0.0, 32768.0, -128.0, 10.5, 1e4, 2.0**31, 2.0**63]))
    header = {"BSCALE": bscale, "BZERO": bzero}
    blank = None
    if np.dtype(stored).kind == "i" and rng.random() < 0.5:
        blank = int(raw.reshape(-1)[int(rng.integers(raw.size))])
        header["BLANK"] = blank
    path = tmp_path / "s.fits"
    torchfits.write(path, raw, header=header, overwrite=True)
    try:
        _assert_same(_np(torchfits.read(str(path), raw_scale=True)), raw, "raw_scale")
        full = _np(torchfits.read(str(path)))
        if full.dtype.kind in "iu":
            # An integer result is one of the unsigned/signed-byte conventions:
            # exact, computed with Python integers. Never with a BLANK card: a
            # stored pixel equal to BLANK is undefined, not a count.
            assert bscale == 1.0 and bzero == int(bzero)
            assert blank is None, f"BLANK = {blank} read as an integer image"
            want = np.array(
                [int(v) + int(bzero) for v in raw.reshape(-1).tolist()], dtype=object
            )
            assert full.reshape(-1).astype(object).tolist() == want.tolist()
        else:
            want = raw.astype(np.float64) * bscale + bzero
            if blank is not None:
                want[raw == blank] = np.nan
            eps = float(np.finfo(full.dtype).eps)
            tol = 4 * eps * float(np.nanmax(np.abs(want), initial=1.0))
            _assert_same(full, want, "scaled", tol=tol)
        for kw in ({"mmap": True}, {"mmap": False}, {"use_cache": False}):
            _assert_same(_np(torchfits.read(str(path), **kw)), full, f"read{kw}")
        x1, y1, x2, y2 = _cutout(rng, shape)
        _assert_same(
            _np(torchfits.read_subset(str(path), 0, x1, y1, x2, y2)),
            full[y1:y2, x1:x2],
            "subset",
        )
    except AssertionError:
        fuzz.keep(path, f"images-scaled-{seed}")
        raise


def _compress_args(rng, dt, codec, ndim):
    kw: dict = {}
    if rng.random() < 0.5:
        if codec == "HCOMPRESS_1":
            kw["tile_shape"] = (int(rng.integers(4, 64)), int(rng.integers(4, 64)))
        else:
            kw["tile_shape"] = tuple(
                int(rng.choice([-1, 1, 2, 3, 7, 16, 100]))
                for _ in range(int(rng.integers(1, ndim + 1)))
            )
    if np.dtype(dt).kind == "f":
        r = rng.random()
        if r < 0.3:
            kw["quantize_level"] = float(rng.choice([1.0, 4.0, 16.0, -0.01, -1.0]))
        elif r < 0.4 and codec in ("GZIP_1", "GZIP_2"):
            kw["quantize_level"] = 0
        if rng.random() < 0.3:
            method = str(
                rng.choice(
                    ["subtractive_dither_1", "subtractive_dither_2", "no_dither"]
                )
            )
            if not (method == "subtractive_dither_2" and codec == "HCOMPRESS_1"):
                kw["quantize_method"] = method
        if rng.random() < 0.3:
            kw["dither_seed"] = int(rng.integers(1, 10001))
    elif rng.random() < 0.15 and codec != "PLIO_1":
        kw["int_to_float"] = True
        kw["quantize_level"] = float(rng.choice([4.0, -0.5, -1.0]))
    return kw


@pytest.mark.parametrize("seed", fuzz.seeds(16))
def test_compressed_images_decode_consistently(tmp_path, seed):
    fuzz.check_budget("images-compressed")
    rng = np.random.default_rng([seed, 3])
    dt = str(rng.choice(DTYPES[:6] + DTYPES[-2:]))
    codec = str(rng.choice(CODECS))
    if codec == "HCOMPRESS_1":
        ndim = int(rng.integers(2, 4))
        shape = (int(rng.integers(1, 3)),) * (ndim - 2) + (
            int(rng.integers(4, 40)),
            int(rng.integers(4, 40)),
        )
    else:
        ndim = int(rng.integers(1, 4))
        shape = tuple(int(rng.integers(1, 40)) for _ in range(ndim))
    x = _image(rng, dt, shape)
    if codec == "PLIO_1" and np.dtype(dt).kind in "iu":
        x = np.clip(x, 0, 127 if dt == "int8" else 2**24 - 1).astype(dt)
    kw = _compress_args(rng, dt, codec, ndim)
    path = tmp_path / "c.fits"
    data = torch.from_numpy(x.copy()) if rng.random() < 0.5 else x
    try:
        torchfits.write(path, data, compress=codec, overwrite=True, **kw)
    except (ValueError, TypeError):
        # A documented refusal of this codec/dtype/parameter mix (PLIO_1 on
        # a float image included: a ValueError since 1.4.0).
        return
    what = f"{dt}{shape} {codec} {kw}"
    try:
        got = _np(torchfits.read(str(path), hdu=1))
        is_float = np.dtype(dt).kind == "f"
        lossless = (not is_float and not kw.get("int_to_float")) or (
            is_float
            and (
                (codec == "GZIP_1" and "quantize_level" not in kw)
                or kw.get("quantize_level") == 0
            )
        )
        if lossless:
            _assert_same(got, x, what + " round trip")
        elif is_float:
            assert np.array_equal(np.isnan(got), np.isnan(x)), what + " NaN mask"
        # astropy has no BZIP2_1 and adds BZERO twice to a PLIO_1 uint16 image
        # (fitsio and CFITSIO read the stored values back; astropy 8.0.3).
        if (
            afits is not None
            and codec != "BZIP2_1"
            and (codec, dt) != ("PLIO_1", "uint16")
        ):
            with afits.open(path) as hdul:
                ref = np.array(hdul[1].data)
            scale = float(np.nanmax(np.abs(ref), initial=1.0)) if ref.size else 1.0
            _assert_same(
                got, ref, what + " vs astropy", tol=0 if lossless else 1e-5 * scale
            )
        if ndim >= 2:
            x1, y1, x2, y2 = _cutout(rng, shape)
            _assert_same(
                _np(torchfits.read_subset(str(path), 1, x1, y1, x2, y2)),
                got[..., y1:y2, x1:x2],
                what + " subset",
            )
        for kw2 in ({"mmap": False}, {"use_cache": False}):
            _assert_same(
                _np(torchfits.read(str(path), hdu=1, **kw2)), got, f"{what} {kw2}"
            )
    except AssertionError:
        fuzz.keep(path, f"images-compressed-{seed}")
        raise
