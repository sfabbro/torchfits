"""Out-of-core image writes: ``torchfits.image.writer()``.

A writer builds one image HDU section by section and publishes the file only
on a clean close. Every image it writes must read back exactly like
``torchfits.write`` of the whole array -- uncompressed (any section order)
and tile-compressed (bands of whole tile rows, encoded on several threads,
byte-identical heap) -- and a failed or abandoned stream must leave no file.
"""

from __future__ import annotations

import os
import tracemalloc

import numpy as np
import pytest
import torch

import torchfits
from torchfits import _posix


def _hdu_layout(raw: bytes) -> list[tuple[int, int, int]]:
    """(header start, data start, data bytes) of every HDU in ``raw``."""
    out = []
    pos = 0
    while pos < len(raw):
        start = pos
        while True:
            block = raw[pos : pos + 2880]
            pos += 2880
            if any(block[i : i + 8] == b"END     " for i in range(0, 2880, 80)):
                break
        header = raw[start:pos]
        cards = {}
        for i in range(0, len(header), 80):
            key = header[i : i + 8].decode().strip()
            if header[i + 8 : i + 10] == b"= ":
                cards[key] = header[i + 10 : i + 80].split(b"/")[0].strip()
        naxis = int(cards["NAXIS"])
        n = 0
        if naxis:
            n = 1
            for k in range(1, naxis + 1):
                n *= int(cards[f"NAXIS{k}"])
        nbytes = n * abs(int(cards["BITPIX"])) // 8 + int(cards.get("PCOUNT", 0))
        out.append((start, pos, nbytes))
        pos += -(-nbytes // 2880) * 2880
    return out


def _data_unit(path, hdu: int) -> bytes:
    """The data unit of HDU ``hdu`` (the table and heap of a compressed image)."""
    raw = open(path, "rb").read()
    _, data_start, nbytes = _hdu_layout(raw)[hdu]
    return raw[data_start : data_start + nbytes]


def _mosaic(shape=(300, 257), seed=0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.normal(100, 15, shape).astype(np.float32))


INT_DTYPES = [
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.uint16,
    torch.int32,
    torch.uint32,
    torch.int64,
    torch.uint64,
]


def _ints(dtype, shape, seed=1) -> torch.Tensor:
    info = np.iinfo(np.dtype(str(dtype).removeprefix("torch.")))
    rng = np.random.default_rng(seed)
    arr = rng.integers(info.min, info.max, shape, dtype=info.dtype, endpoint=True)
    return torch.from_numpy(arr)


# ---------------------------------------------------------------------------
# uncompressed
# ---------------------------------------------------------------------------


def test_row_bands_match_write_byte_for_byte(tmp_path):
    img = _mosaic()
    hdr = {"OBJECT": "M31", "EXPTIME": 30.0, "HISTORY": "made by a test"}
    out = tmp_path / "stream.fits"
    with torchfits.image.writer(out, img.shape, torch.float32, header=hdr) as w:
        for y in range(0, img.shape[0], 64):
            w.write(img[y : y + 64])
        assert w.rows_written == img.shape[0]
    ref = tmp_path / "ref.fits"
    torchfits.write(ref, img, header=hdr)
    assert out.read_bytes() == ref.read_bytes()


@pytest.mark.parametrize("dtype", [*INT_DTYPES, torch.float64])
def test_every_dtype_matches_write(tmp_path, dtype):
    shape = (6, 40, 33)
    img = _ints(dtype, shape) if dtype in INT_DTYPES else torch.randn(shape).double()
    out = tmp_path / "stream.fits"
    with torchfits.image.writer(out, shape, dtype) as w:
        for z in range(shape[0]):
            w.write(img[z])  # one plane of the cube per call
    ref = tmp_path / "ref.fits"
    torchfits.write(ref, img)
    assert out.read_bytes() == ref.read_bytes()
    back = torchfits.read(str(out))
    assert back.dtype == dtype and torch.equal(back, img)


def test_boxes_in_any_order(tmp_path):
    img = _ints(torch.uint16, (5, 40, 33))
    out = tmp_path / "boxes.fits"
    with torchfits.image.writer(out, img.shape, np.uint16) as w:
        w.write(img[2:5, 10:40, 3:33], start=(2, 10, 3))
        w.write(img[0:2], start=(0, 0, 0))
        w.write(img[2:5, 0:10], start=(2, 0, 0))
        w.write(img[2:5, 10:40, 0:3].numpy(), start=(2, 10, 0))
        assert w.rows_written == 0  # start= never moves the sequential cursor
    assert torch.equal(torchfits.read(str(out)), img)


def test_unwritten_pixels_read_as_zero_and_lower_rank_block(tmp_path):
    out = tmp_path / "sparse.fits"
    with torchfits.image.writer(out, (4, 8, 8), "int32") as w:
        w.write(torch.full((3, 3), 7, dtype=torch.int32), start=(1, 2, 2))
    back = torchfits.read(str(out))
    want = torch.zeros(4, 8, 8, dtype=torch.int32)
    want[1, 2:5, 2:5] = 7
    assert torch.equal(back, want)


@pytest.mark.parametrize(
    ("dtype", "fill"),
    [
        (torch.int16, 0),
        (torch.float32, 0),
        (torch.int8, -128),
        (torch.uint16, 2**15),
        (torch.uint32, 2**31),
    ],
)
def test_unwritten_pixels_hold_stored_zero(tmp_path, dtype, fill):
    # Documented: a never-written pixel is stored 0, which int8 / unsigned
    # images read as their BZERO offset.
    out = tmp_path / "gap.fits"
    with torchfits.image.writer(out, (2, 3), dtype) as w:
        w.write(torch.ones(1, 3, dtype=dtype))
    back = torchfits.read(str(out))
    assert back[1].tolist() == [fill] * 3
    assert back[0].tolist() == [1] * 3


def test_bool_section_starts_are_refused(tmp_path):
    out = tmp_path / "b.fits"
    with torchfits.image.writer(out, (4, 4), "int16") as w:
        with pytest.raises(TypeError, match="not bools"):
            w.write(torch.ones(1, 1, dtype=torch.int16), start=(True, 0))
    assert not out.exists()  # the failed write abandoned the image
    path = tmp_path / "s.fits"
    torchfits.write(str(path), torch.zeros(4, 4, dtype=torch.int16))
    with pytest.raises(TypeError, match="not bools"):
        torchfits.write_subset(path, torch.ones(1, 1, dtype=torch.int16), (0, True))


def test_block_casts(tmp_path):
    out = tmp_path / "cast.fits"
    with torchfits.image.writer(out, (2, 4), torch.float32) as w:
        w.write(np.ones((1, 4), dtype=np.float64))  # float narrowing is allowed
        w.write(np.arange(4, dtype=np.int16))  # safe cast, a single row
    assert torch.equal(
        torchfits.read(str(out)),
        torch.tensor([[1, 1, 1, 1], [0, 1, 2, 3]], dtype=torch.float32),
    )
    bad = tmp_path / "bad.fits"
    w = torchfits.image.writer(bad, (2, 4), torch.int16)
    with pytest.raises(TypeError, match="without loss"):
        w.write(np.ones((1, 4), dtype=np.float32))
    assert w.closed and not bad.exists()


def test_checksum_and_header_cards(tmp_path):
    img = _mosaic((64, 50))
    out = tmp_path / "sum.fits"
    with torchfits.image.writer(
        out, img.shape, torch.float32, header={"OBJECT": "X"}, checksum=True
    ) as w:
        w.write(img[32:], start=(32, 0))
        w.write(img[:32], start=(0, 0))
    assert torchfits.verify_checksums(str(out))["status"] == "ok"
    ref = tmp_path / "ref.fits"
    torchfits.write(ref, img, header={"OBJECT": "X"}, checksum=True)
    hdr = torchfits.read_header(str(out))
    assert hdr["OBJECT"] == "X"
    assert hdr["DATASUM"] == torchfits.read_header(str(ref))["DATASUM"]
    assert torch.equal(torchfits.read(str(out)), img)


# ---------------------------------------------------------------------------
# atomic publish and failure semantics
# ---------------------------------------------------------------------------


def test_nothing_is_published_before_close(tmp_path):
    out = tmp_path / "late.fits"
    w = torchfits.image.writer(out, (4, 4), torch.float32)
    w.write(torch.ones(4, 4))
    assert not out.exists()
    w.close()
    assert out.exists()
    with pytest.raises(ValueError, match="closed"):
        w.write(torch.ones(4, 4))


def test_exception_in_block_leaves_existing_file_untouched(tmp_path):
    out = tmp_path / "keep.fits"
    torchfits.write(out, torch.zeros(3, 3))
    before = out.read_bytes()
    with pytest.raises(RuntimeError, match="producer failed"):
        with torchfits.image.writer(out, (8, 8), torch.float32, overwrite=True) as w:
            w.write(torch.ones(4, 8))
            raise RuntimeError("producer failed")
    assert out.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep.fits"]


def test_bad_section_abandons_the_stream(tmp_path):
    out = tmp_path / "bad.fits"
    w = torchfits.image.writer(out, (4, 4), torch.float32)
    with pytest.raises(ValueError, match="does not fit"):
        w.write(torch.ones(2, 2), start=(3, 3))
    assert w.closed
    assert list(tmp_path.iterdir()) == []


def test_overwrite_and_existing_target(tmp_path):
    out = tmp_path / "x.fits"
    torchfits.write(out, torch.zeros(2, 2))
    with pytest.raises(FileExistsError):
        torchfits.image.writer(out, (2, 2), torch.float32)
    with torchfits.image.writer(out, (2, 2), torch.float32, overwrite=True) as w:
        w.write(torch.ones(2, 2))
    assert torch.equal(torchfits.read(str(out)), torch.ones(2, 2))


def test_argument_errors(tmp_path):
    out = tmp_path / "a.fits"
    with pytest.raises(TypeError, match="not supported"):
        torchfits.image.writer(out, (2, 2), torch.complex64)
    with pytest.raises(ValueError, match=">= 1"):
        torchfits.image.writer(out, (2, 0), torch.float32)
    with pytest.raises(ValueError, match="pass compress="):
        torchfits.image.writer(out, (2, 2), torch.float32, tile_shape=(1, 2))
    with pytest.raises(ValueError, match="64-bit integer"):
        torchfits.image.writer(out, (2, 2), torch.int64, compress="RICE_1")
    with pytest.raises(ValueError, match="1-3 dimensional"):
        torchfits.image.writer(out, (2, 2, 2, 2), torch.int16, compress=True)
    assert list(tmp_path.iterdir()) == []


def test_sequential_block_shape_errors(tmp_path):
    w = torchfits.image.writer(tmp_path / "s.fits", (4, 5), torch.float32)
    with pytest.raises(ValueError, match="whole rows"):
        w.write(torch.ones(2, 4))
    w = torchfits.image.writer(tmp_path / "s.fits", (4, 5), torch.float32)
    with pytest.raises(ValueError, match="does not fit"):
        w.write(torch.ones(5, 5))
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# tile-compressed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("codec", "kwargs"),
    [
        ("RICE_1", {"dither_seed": 7}),
        ("GZIP_1", {}),
        ("GZIP_2", {"dither_seed": 7}),
        ("HCOMPRESS_1", {"dither_seed": 7}),
        ("RICE_1", {"tile_shape": (32, 64), "quantize_level": 8.0, "dither_seed": 3}),
    ],
)
def test_compressed_bands_match_write(tmp_path, codec, kwargs):
    img = _mosaic((300, 257))
    img[5, 7] = float("nan")  # NaN stays NaN in quantized codecs
    tile = (kwargs.get("tile_shape") or (16 if codec == "HCOMPRESS_1" else 1,))[0]
    out = tmp_path / "stream.fits"
    with torchfits.image.writer(
        out, img.shape, torch.float32, compress=codec, header={"OBJECT": "M"}, **kwargs
    ) as w:
        assert w.tile_rows == tile
        for y in range(0, img.shape[0], 4 * tile):
            w.write(img[y : y + 4 * tile])
    ref = tmp_path / "ref.fits"
    torchfits.write(ref, img, header={"OBJECT": "M"}, compress=codec, **kwargs)
    a = torchfits.read(str(out), hdu=1)
    b = torchfits.read(str(ref), hdu=1)
    assert torch.equal(torch.isnan(a), torch.isnan(b))
    assert torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))
    assert _data_unit(out, 1) == _data_unit(ref, 1)
    assert torchfits.read_header(str(out), hdu=1)["OBJECT"] == "M"


@pytest.mark.parametrize(
    "dtype",
    [torch.uint8, torch.int8, torch.int16, torch.uint16, torch.int32, torch.uint32],
)
@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_1"])
def test_compressed_integer_round_trip(tmp_path, dtype, codec):
    img = _ints(dtype, (3, 40, 33))
    out = tmp_path / "int.fits"
    with torchfits.image.writer(
        out, img.shape, dtype, compress=codec, checksum=True
    ) as w:
        for z in range(3):
            w.write(img[z : z + 1])
    back = torchfits.read(str(out), hdu=1)
    assert back.dtype == dtype and torch.equal(back, img)
    assert torchfits.verify_checksums(str(out), hdu=1)["status"] == "ok"
    ref = tmp_path / "ref.fits"
    torchfits.write(ref, img, compress=codec)
    assert _data_unit(out, 1) == _data_unit(ref, 1)


@pytest.mark.parametrize("dtype", [torch.int16, torch.uint16, torch.int32, torch.int8])
@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_1"])
def test_int_to_float_matches_write(tmp_path, dtype, codec):
    """fpack -i2f parity: image.writer(int_to_float=True) stores the same
    quantized float32 image, byte for byte, as write(int_to_float=True)."""
    img = _ints(dtype, (3, 40, 33))
    header = {"OBJECT": "I2F"}
    out = tmp_path / "i2f.fits"
    with torchfits.image.writer(
        out,
        img.shape,
        dtype,
        compress=codec,
        int_to_float=True,
        dither_seed=5,
        header=header,
    ) as w:
        for z in range(3):
            w.write(img[z : z + 1])
    ref = tmp_path / "ref.fits"
    torchfits.write(
        ref, img, compress=codec, int_to_float=True, dither_seed=5, header=header
    )
    back = torchfits.read(str(out), hdu=1)
    assert back.dtype == torch.float32
    assert torch.equal(back, torchfits.read(str(ref), hdu=1))
    assert _data_unit(out, 1) == _data_unit(ref, 1)
    assert torchfits.read_header(str(out), hdu=1)["OBJECT"] == "I2F"


def test_int_to_float_needs_compression(tmp_path):
    with pytest.raises(ValueError, match="int_to_float"):
        torchfits.image.writer(
            tmp_path / "x.fits", (4, 4), torch.int16, int_to_float=True
        )
    assert not (tmp_path / "x.fits").exists()


def test_compressed_plio_uint16_and_range(tmp_path):
    img = torch.from_numpy(_ints(torch.uint16, (20, 16)).numpy() // 8)
    out = tmp_path / "plio.fits"
    with torchfits.image.writer(out, img.shape, torch.uint16, compress="PLIO_1") as w:
        w.write(img[:10])
        w.write(img[10:])
    assert torch.equal(torchfits.read(str(out), hdu=1), img)
    bad = tmp_path / "plio_bad.fits"
    w = torchfits.image.writer(bad, (2, 4), torch.int16, compress="PLIO_1")
    with pytest.raises(ValueError, match="PLIO_1 can only store"):
        w.write(torch.full((2, 4), -3, dtype=torch.int16))
    assert not bad.exists()


def test_compressed_band_rules(tmp_path):
    out = tmp_path / "rules.fits"
    w = torchfits.image.writer(
        out, (40, 16), torch.int16, compress="RICE_1", tile_shape=(8, 16)
    )
    with pytest.raises(ValueError, match="whole tile rows"):
        w.write(torch.zeros(5, 16, dtype=torch.int16))
    assert w.closed and list(tmp_path.iterdir()) == []

    w = torchfits.image.writer(out, (40, 16), torch.int16, compress="RICE_1")
    with pytest.raises(ValueError, match="in order"):
        w.write(torch.zeros(8, 16, dtype=torch.int16), start=(8, 0))
    w = torchfits.image.writer(out, (40, 16), torch.int16, compress="RICE_1")
    with pytest.raises(ValueError, match="whole rows"):
        w.write(torch.zeros(8, 8, dtype=torch.int16), start=(0, 0))

    w = torchfits.image.writer(
        out, (40, 16), torch.int16, compress="RICE_1", tile_shape=(16, 16)
    )
    w.write(torch.ones(32, 16, dtype=torch.int16), start=(0, 0))
    w.write(torch.ones(8, 16, dtype=torch.int16))  # the short last band
    w.close()
    assert torch.equal(
        torchfits.read(str(out), hdu=1), torch.ones(40, 16, dtype=torch.int16)
    )


def test_incomplete_compressed_image_is_refused(tmp_path):
    out = tmp_path / "part.fits"
    w = torchfits.image.writer(out, (8, 8), torch.float32, compress="GZIP_1")
    w.write(torch.ones(4, 8))
    with pytest.raises(ValueError, match="incomplete"):
        w.close()
    assert w.closed and list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# bounded memory for a multi-GB cube
# ---------------------------------------------------------------------------


def _rss_kib() -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    return 0


@pytest.mark.skipif(not os.path.exists("/proc/self/status"), reason="Linux RSS")
def test_multi_gb_cube_writes_in_bounded_memory(tmp_path):
    shape = (32, 8192, 4096)  # 4 GiB of float32, a sparse file on disk
    stat = os.statvfs(tmp_path)
    if stat.f_bavail * stat.f_frsize < 1 << 30:
        pytest.skip("needs ~1 GiB free for the written planes")
    plane = torch.arange(8192 * 4096, dtype=torch.float32).reshape(8192, 4096)
    out = tmp_path / "cube.fits"
    tracemalloc.start()
    rss0 = _rss_kib()
    try:
        with torchfits.image.writer(out, shape, torch.float32) as w:
            for z in (0, 13, 31):  # three 128 MiB planes, the rest stays sparse
                w.write(plane, start=(z, 0, 0))
        _, peak = tracemalloc.get_traced_memory()
        rss_growth = (_rss_kib() - rss0) * 1024
    finally:
        tracemalloc.stop()
    try:
        logical = os.path.getsize(out)
        assert logical >= 4 * (1 << 30)
        about = os.stat(out)
        if not _posix.counts_holes(about.st_dev):
            assert about.st_blocks * 512 < logical // 2  # still sparse
        # One plane's big-endian copy (128 MiB) is the only large allocation.
        assert peak < 160 * (1 << 20)
        assert rss_growth < 320 * (1 << 20)
        assert torchfits.read_shape(str(out)) == (-32, shape)
        with open(out, "rb") as fh:
            head = fh.read(2880 * 4)
        _, data_start, _ = _hdu_layout_header(head)
        plane_bytes = 8192 * 4096 * 4
        with open(out, "rb") as fh:
            for z, first in ((13, 0.0), (12, None)):
                fh.seek(data_start + z * plane_bytes + 4 * 4096)
                row = np.frombuffer(fh.read(16), dtype=">f4")
                if first is None:
                    assert not row.any()  # an unwritten plane reads as zeros
                else:
                    assert row.tolist() == [4096.0, 4097.0, 4098.0, 4099.0]
    finally:
        out.unlink()


def _hdu_layout_header(head: bytes) -> tuple[int, int, int]:
    """(header start, data start, data bytes) of the first HDU of ``head``."""
    return _hdu_layout(head[: head.index(b"END     ") // 2880 * 2880 + 2880])[0]


def test_section_start_is_named_like_write_subset():
    """``ImageWriter.write`` and ``write_subset`` name the box origin alike."""
    import inspect

    writer_params = inspect.signature(torchfits.image.ImageWriter.write).parameters
    subset_params = inspect.signature(torchfits.write_subset).parameters
    assert "start" in writer_params and "start" in subset_params
    assert "at" not in writer_params
