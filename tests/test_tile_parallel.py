"""Tile-compressed images on several threads.

The tiles of a compressed image are decoded and encoded on several threads,
which must be invisible in the result: every pixel that is read and every byte
that is written is the same as with one thread, for every codec, pixel type,
tile shape and cutout.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import threading
import zlib

import numpy as np
import pytest
import torch

import torchfits
from torchfits import _core

POOL_THREADS = _core.thread_count()
needs_pool = pytest.mark.skipif(
    POOL_THREADS < 2, reason="needs a native pool of >= 2 threads"
)


@pytest.fixture(autouse=True)
def thread_limit():
    """The tests set their own limit; restore that of the process after."""
    limit = _core.thread_limit()
    yield
    _core.set_thread_limit(limit)


def _bits(t: torch.Tensor) -> torch.Tensor:
    """Bit pattern view, so NaN payloads, -0.0 and Inf compare exactly."""
    t = t.contiguous()
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
        t.element_size()
    ]
    return t.view(view)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _sha(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _image(kind: str, shape=(150, 260)) -> torch.Tensor:
    rng = np.random.default_rng(zlib.crc32(f"{kind}{shape}".encode()))
    noise = rng.normal(0, 30, shape)
    if kind == "u8":
        return torch.from_numpy(np.clip(100 + noise, 0, 255).astype(np.uint8))
    if kind == "i8":
        return torch.from_numpy(np.clip(noise, -120, 120).astype(np.int8))
    if kind == "i16":
        return torch.from_numpy(np.clip(1000 + noise, 0, 30000).astype(np.int16))
    if kind == "u16":
        return torch.from_numpy(np.clip(40000 + noise, 0, 65535).astype(np.uint16))
    if kind == "i32":
        return torch.from_numpy((100000 + 10 * noise).astype(np.int32))
    if kind == "f32":
        return torch.from_numpy((1000 + noise).astype(np.float32))
    if kind == "f64":
        return torch.from_numpy((1000 + noise).astype(np.float64))
    if kind == "f32special":
        # NaN (ZBLANK in quantized tiles), a constant band and an Inf (tiles
        # CFITSIO cannot quantize: stored losslessly in GZIP_COMPRESSED_DATA).
        img = (1000 + noise).astype(np.float32)
        img[3, 5] = np.nan
        img[40:44, :] = np.nan
        img[60:76, :] = 7.0
        img[100, 7] = np.inf
        img[101, 9] = -0.0
        return torch.from_numpy(img)
    raise AssertionError(kind)


CODEC_KINDS = [
    ("RICE_1", ["u8", "i8", "i16", "u16", "i32", "f32", "f64", "f32special"]),
    ("GZIP_1", ["u8", "i16", "u16", "i32", "f32", "f64", "f32special"]),
    ("GZIP_2", ["u8", "i16", "i32", "f32", "f64", "f32special"]),
    ("HCOMPRESS_1", ["i16", "i32", "f32", "f32special"]),
    ("PLIO_1", ["u8", "i16", "u16", "i32"]),
]
CASES = [(codec, kind) for codec, kinds in CODEC_KINDS for kind in kinds]
TILES = [None, (16, 32), (1, -1), (7, 260)]


def _write_kwargs(codec: str, kind: str, tile) -> dict:
    kw: dict = {"compress": codec, "overwrite": True}
    if tile is not None:
        if codec == "HCOMPRESS_1" and 1 in tile:
            tile = (16, 260)  # HCOMPRESS needs 2-D tiles
        kw["tile_shape"] = tile
    if kind.startswith("f") and codec != "GZIP_1":
        kw["dither_seed"] = 4321
    return kw


def _serial_file(tmp_path, codec, kind, tile, name="src.fits"):
    _core.set_thread_limit(1)
    path = tmp_path / name
    torchfits.write(str(path), _image(kind), **_write_kwargs(codec, kind, tile))
    _core.set_thread_limit(0)
    return path


def _reads(path):
    """Every native read path a compressed image goes through."""
    p = str(path)
    out = {
        "read": torchfits.read(p, hdu=1, use_cache=False),
        "read_cached": torchfits.read(p, hdu=1),
        "raw_scale": torchfits.read(p, hdu=1, raw_scale=True, use_cache=False),
        # Cutouts crossing tile boundaries on both axes, and a single row.
        "subset": torchfits.read_subset(p, 1, 13, 9, 250, 141),
        "subset_row": torchfits.read_subset(p, 1, 0, 77, 260, 78),
    }
    with torchfits.open_subset_reader(p, hdu=1) as reader:
        out["reader"] = reader.read_subset(5, 17, 211, 149)
    return out


@needs_pool
@pytest.mark.parametrize(
    "tile", TILES, ids=lambda t: "default" if t is None else "x".join(map(str, t))
)
@pytest.mark.parametrize("codec,kind", CASES)
def test_parallel_read_matches_serial(tmp_path, codec, kind, tile):
    path = _serial_file(tmp_path, codec, kind, tile)
    _core.set_thread_limit(1)
    serial = _reads(path)
    for threads in (2, 4):
        _core.set_thread_limit(threads)
        parallel = _reads(path)
        for name, got in parallel.items():
            assert _same(got, serial[name]), (name, threads)


@needs_pool
@pytest.mark.parametrize(
    "tile", TILES, ids=lambda t: "default" if t is None else "x".join(map(str, t))
)
@pytest.mark.parametrize("codec,kind", CASES)
def test_parallel_write_is_byte_identical(tmp_path, codec, kind, tile):
    img = _image(kind)
    kw = _write_kwargs(codec, kind, tile)
    digests = {}
    for threads in (1, 2, 4):
        _core.set_thread_limit(threads)
        path = tmp_path / f"t{threads}.fits"
        torchfits.write(str(path), img, **kw)
        digests[threads] = _sha(path)
    assert digests[1] == digests[2] == digests[4]


@needs_pool
@pytest.mark.parametrize(
    "kwargs",
    [
        {"compress": "GZIP_1", "quantize_level": 0},
        {"compress": "GZIP_2", "quantize_level": 0},
        {"compress": "GZIP_1", "quantize_level": 6, "dither_seed": 1},
        {"compress": "RICE_1", "quantize_level": -0.5, "dither_seed": 9},
        {
            "compress": "RICE_1",
            "quantize_method": "subtractive_dither_2",
            "dither_seed": 3,
        },
        {"compress": "RICE_1", "quantize_method": "no_dither"},
        {"compress": "HCOMPRESS_1", "quantize_level": 2, "dither_seed": 77},
    ],
    ids=lambda kw: "-".join(f"{k}={v}" for k, v in kw.items()),
)
def test_parallel_write_quantization_controls(tmp_path, kwargs):
    img = _image("f32special")
    digests = []
    for threads in (1, 4):
        _core.set_thread_limit(threads)
        path = tmp_path / f"q{threads}.fits"
        torchfits.write(str(path), img, overwrite=True, **kwargs)
        digests.append(_sha(path))
    assert digests[0] == digests[1]


@needs_pool
@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_2", "HCOMPRESS_1"])
def test_parallel_write_int_to_float_and_scaled_header(tmp_path, codec):
    img = _image("i16")
    header = {"BSCALE": 2.0, "BZERO": 10.0, "OBJECT": "M31"}
    digests = []
    for threads in (1, 4):
        _core.set_thread_limit(threads)
        a = tmp_path / f"i2f{threads}.fits"
        torchfits.write(
            str(a),
            img,
            compress=codec,
            int_to_float=True,
            dither_seed=5,
            overwrite=True,
        )
        b = tmp_path / f"scaled{threads}.fits"
        torchfits.write(str(b), img, header=header, compress=codec, overwrite=True)
        digests.append((_sha(a), _sha(b)))
    assert digests[0] == digests[1]
    # The scaled integer image reads back as the same floats either way.
    _core.set_thread_limit(1)
    serial = torchfits.read(str(tmp_path / "scaled4.fits"), hdu=1, use_cache=False)
    _core.set_thread_limit(4)
    parallel = torchfits.read(str(tmp_path / "scaled4.fits"), hdu=1, use_cache=False)
    assert serial.dtype == torch.float32 and _same(serial, parallel)
    assert torch.equal(parallel, img.to(torch.float32) * 2 + 10)


@needs_pool
@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_1", "PLIO_1"])
@pytest.mark.parametrize(
    "shape,tile",
    [((40000,), (1000,)), ((6, 50, 70), (1, 50, 70)), ((6, 50, 70), (2, 10, 70))],
)
def test_parallel_one_and_three_dimensional_images(tmp_path, codec, shape, tile):
    g = torch.Generator().manual_seed(7)
    img = torch.randint(0, 5000, shape, generator=g, dtype=torch.int32)
    digests, reads = [], []
    for threads in (1, 4):
        _core.set_thread_limit(threads)
        path = tmp_path / f"nd{threads}.fits"
        torchfits.write(str(path), img, compress=codec, tile_shape=tile, overwrite=True)
        digests.append(_sha(path))
        reads.append(torchfits.read(str(path), hdu=1, use_cache=False))
    assert digests[0] == digests[1]
    assert torch.equal(reads[0], img) and torch.equal(reads[1], img)
    if len(shape) == 3:
        # Plane-crossing cutouts through the HDU object (all planes, a box).
        for threads in (1, 4):
            _core.set_thread_limit(threads)
            got = torchfits.read_subset(str(tmp_path / "nd1.fits"), 1, 3, 4, 61, 47)
            assert torch.equal(got, img[:, 4:47, 3:61])


@needs_pool
def test_parallel_write_is_deterministic(tmp_path):
    img = _image("f32special", shape=(300, 257))
    _core.set_thread_limit(4)
    digests = set()
    for i in range(4):
        path = tmp_path / f"d{i}.fits"
        torchfits.write(
            str(path), img, compress="RICE_1", tile_shape=(8, 64), dither_seed=11
        )
        digests.add(_sha(path))
    assert len(digests) == 1


@needs_pool
def test_read_after_replace_keeps_reading_the_opened_file(tmp_path):
    # The name points at another file now, but a reader keeps its own.
    old = _image("i16")
    new = old + 1
    path = tmp_path / "img.fits"
    torchfits.write(str(path), old, compress="RICE_1")
    replacement = tmp_path / "next.fits"
    torchfits.write(str(replacement), new, compress="RICE_1")
    _core.set_thread_limit(4)
    with torchfits.open_subset_reader(str(path), hdu=1) as reader:
        os.replace(replacement, path)
        got = reader.read_subset(0, 0, 260, 150)
    assert torch.equal(got, old)


@needs_pool
def test_concurrent_compressed_reads_and_writes(tmp_path):
    """Many Python threads reading and writing compressed images at once."""
    sources = {}
    for codec, kind in [
        ("RICE_1", "i16"),
        ("GZIP_2", "f32special"),
        ("HCOMPRESS_1", "i32"),
        ("PLIO_1", "u16"),
    ]:
        path = _serial_file(tmp_path, codec, kind, (8, 64), name=f"{codec}.fits")
        _core.set_thread_limit(1)
        sources[path] = (codec, kind, torchfits.read(str(path), hdu=1, use_cache=False))
    _core.set_thread_limit(0)
    reference_bytes = {}
    for path, (codec, kind, _) in sources.items():
        out = tmp_path / f"ref-{codec}.fits"
        _core.set_thread_limit(1)
        torchfits.write(str(out), _image(kind), **_write_kwargs(codec, kind, (8, 64)))
        reference_bytes[codec] = _sha(out)
    _core.set_thread_limit(0)

    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            for j, (path, (codec, kind, expected)) in enumerate(sources.items()):
                got = torchfits.read(str(path), hdu=1, use_cache=bool(i % 2))
                assert _same(got, expected), (i, codec)
                cut = torchfits.read_subset(str(path), 1, 3, 2, 200, 140)
                assert _same(cut, expected[2:140, 3:200]), (i, codec)
                if (i + j) % 2 == 0:
                    out = tmp_path / f"w{i}-{codec}.fits"
                    torchfits.write(
                        str(out), _image(kind), **_write_kwargs(codec, kind, (8, 64))
                    )
                    assert _sha(out) == reference_bytes[codec], (i, codec)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[0]


def test_thread_limit_round_trip():
    limit = _core.thread_limit()
    try:
        _core.set_thread_limit(3)
        assert _core.thread_limit() == 3
        _core.set_thread_limit(-5)
        assert _core.thread_limit() == 0
    finally:
        _core.set_thread_limit(limit)


@needs_pool
def test_cli_compress_jobs_sets_tile_threads_and_keeps_bytes(tmp_path):
    from torchfits.cli.main import main

    src = tmp_path / "src.fits"
    torchfits.write(str(src), _image("f32"))
    digests = {}
    for jobs in (1, 2, 4):
        out = tmp_path / f"j{jobs}.fits.fz"
        argv = ["compress", str(src), str(out), "-j", str(jobs)]
        argv += ["--algorithm", "RICE_1", "--dither-seed", "42", "-t", "260,4"]
        assert main(argv) == 0
        assert _core.thread_limit() == jobs
        digests[jobs] = _sha(out)
    assert digests[1] == digests[2] == digests[4]


@needs_pool
def test_in_place_rewrite_keeps_band_handles_on_the_opened_version(tmp_path):
    # A rewrite in place keeps the inode, so the descriptors of the caller's
    # handle and of a band handle fstat alike. Band handles used to be checked
    # against that current version and took the new header (here a new dither
    # seed) while the caller's handle decoded its bands with the one it opened:
    # one read mixed two versions. They are now checked against the version
    # the caller's handle opened, refused, and its bands decoded serially.
    path = tmp_path / "img.fits"
    torchfits.write(
        str(path), _image("f32", shape=(1200, 260)), compress="RICE_1", dither_seed=4321
    )
    _core.set_thread_limit(4)
    with torchfits.open_subset_reader(str(path), hdu=1) as reader:
        data = path.read_bytes()
        at = data.index(b"ZDITHER0=")
        card = data[at : at + 80]
        with open(path, "r+b") as fh:
            fh.seek(at)
            fh.write(card.replace(b"4321", b"4999"))
        parallel = [reader.read_subset(0, 0, 260, 1200) for _ in range(5)]
        _core.set_thread_limit(1)
        serial = reader.read_subset(0, 0, 260, 1200)
    for got in parallel:
        assert _same(got, serial)


@needs_pool
def test_parallel_write_holds_few_encoded_tiles(tmp_path):
    # Tiles are stored in their order, so tiles that are encoded ahead wait in
    # memory: only a few of them, however large the image is.
    path = tmp_path / "rows.fits"
    code = """
import resource, sys
import torch, torchfits
from torchfits import _core

def peak():
    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size >> 20 if sys.platform == "darwin" else size >> 10

image = torch.randint(-(1 << 15), 1 << 15, (8192, 4096), dtype=torch.int16)
_core.set_thread_limit(2)
torchfits.write(sys.argv[1], image[:64], compress="RICE_1")
before = peak()
torchfits.write(sys.argv[1], image, compress="RICE_1", overwrite=True)
print(peak() - before)
"""
    done = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert path.stat().st_size > 64 << 20
    assert int(done.stdout) < 12, "MiB, next to an image of 64"
