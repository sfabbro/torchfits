"""Metadata of ``.fits.gz`` files comes from one decompression, not one per call.

A file with a gzip in it is read as a whole. What is known about it must be
that of the file inside, and must never be served for a file that changed.
"""

from __future__ import annotations

import gzip
import os
import shutil
import struct
import sys
import zlib

import numpy as np
import pytest
import torch
from clock_ticks import wait_until_settled

import torchfits
from torchfits import HDUList, TensorHDU, _core_api


def _gzip(src, dst):
    with open(src, "rb") as s, gzip.open(dst, "wb", compresslevel=1) as o:
        shutil.copyfileobj(s, o)


@pytest.fixture()
def gz_mef(tmp_path):
    plain = tmp_path / "mef.fits"
    hdus = HDUList(
        [
            TensorHDU(torch.zeros(2, 2), header={"OBJECT": "prim"}),
            TensorHDU(torch.arange(12.0).reshape(3, 4), header={"EXTNAME": "SCI"}),
            TensorHDU(torch.ones(5, dtype=torch.int16), header={"EXTNAME": "AUX"}),
        ]
    )
    torchfits.write(str(plain), hdus)
    torchfits.table.write(str(tmp_path / "t.fits"), {"x": np.arange(3.0)})
    torchfits.insert_hdu(str(plain), {"x": np.arange(3.0)}, index=3)
    torchfits.insert_hdu(
        str(plain), torch.ones(8, 8, dtype=torch.int32), index=4, compress="GZIP_1"
    )
    gz = tmp_path / "mef.fits.gz"
    _gzip(plain, gz)
    return str(gz)


def test_a_packed_file_says_what_the_plain_one_says(gz_mef):
    plain = gz_mef[: -len(".gz")]
    n = torchfits.read_num_hdus(gz_mef)
    assert n == 5
    for i in range(n):
        for ask in _core_api.read_header_string, _core_api.read_hdu_type:
            assert ask(gz_mef, i) == ask(plain, i)
    assert [torchfits.read_hdu_type(gz_mef, i) for i in range(n)] == [
        "IMAGE",
        "IMAGE",
        "IMAGE",
        "BINARY_TABLE",
        "IMAGE",
    ]


def _bytes_read() -> int:
    with open("/proc/self/io") as counters:
        return int(dict(line.split(":") for line in counters)["rchar"])


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")
def test_metadata_calls_share_one_decompression(gz_mef):
    # A file that changed a moment ago could change again within one tick of
    # the clock, and is looked at anew each time.
    with open(gz_mef, "ab") as file:
        file.write(b"\0" * 100_000)
    wait_until_settled(gz_mef)
    before = _bytes_read()
    assert torchfits.read_header(gz_mef, 2)["EXTNAME"] == "AUX"
    once = _bytes_read()
    assert once - before > 100_000
    assert torchfits.read_num_hdus(gz_mef) == 5
    assert torchfits.read_shape(gz_mef, 1) == (-32, (3, 4))
    assert torchfits.read_nrows(gz_mef, 3) == 3
    assert torchfits.read(gz_mef, hdu=2).tolist() == [1] * 5
    assert _bytes_read() - once < 10_000


def test_changed_file_is_never_served_stale(gz_mef, tmp_path):
    assert torchfits.read_header(gz_mef, 1)["EXTNAME"] == "SCI"
    # Rewritten through torchfits (atomic replace) ...
    torchfits.write(gz_mef, torch.ones(2, 2), header={"OBJECT": "new"}, overwrite=True)
    assert torchfits.read_num_hdus(gz_mef) == 1
    assert torchfits.read_header(gz_mef, 0)["OBJECT"] == "new"
    # ... and in place by another program.
    other = tmp_path / "o.fits"
    torchfits.write(
        str(other), HDUList([TensorHDU(torch.zeros(1)), TensorHDU(torch.ones(3))])
    )
    with open(other, "rb") as s, gzip.open(gz_mef, "wb") as o:
        shutil.copyfileobj(s, o)
    assert torchfits.read_num_hdus(gz_mef) == 2
    assert len(torchfits.open(gz_mef)) == 2


def _gz_member(data: bytes, comment: bytes = b"") -> bytes:
    """One gzip member; *comment* (FCOMMENT) only pads its size."""
    head = b"\x1f\x8b\x08" + (b"\x10" if comment else b"\0") + b"\0" * 4 + b"\0\xff"
    if comment:
        head += comment + b"\0"
    deflate = zlib.compressobj(1, zlib.DEFLATED, -15)
    body = deflate.compress(data) + deflate.flush()
    return head + body + struct.pack("<II", zlib.crc32(data), len(data))


def test_same_size_rewrite_with_mtime_restored_is_not_served_stale(
    tmp_path, next_timestamp_tick
):
    """A cached 3-HDU ``.fits.gz`` rewritten in place by a same-size 1-HDU
    gzip with its mtime restored still answered 3 HDUs."""
    three, one = tmp_path / "three.fits", tmp_path / "one.fits"
    hdus = [
        TensorHDU(torch.zeros(1)),
        TensorHDU(torch.ones(3)),
        TensorHDU(torch.ones(2)),
    ]
    torchfits.write(str(three), HDUList(hdus))
    torchfits.write(str(one), torch.zeros(1))
    old = _gz_member(three.read_bytes())
    new = _gz_member(one.read_bytes())
    new = _gz_member(one.read_bytes(), b"x" * (len(old) - len(new) - 1))
    assert len(new) == len(old)
    gz = tmp_path / "swap.fits.gz"
    gz.write_bytes(old)
    path = str(gz)
    assert torchfits.read_num_hdus(path) == 3
    st = os.stat(path)
    next_timestamp_tick(path)
    with open(path, "r+b") as handle:  # in place: same inode
        handle.write(new)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    now = os.stat(path)
    assert (now.st_size, now.st_mtime_ns, now.st_ino) == (
        st.st_size,
        st.st_mtime_ns,
        st.st_ino,
    )
    assert torchfits.read_num_hdus(path) == 1


def test_insert_hdu_on_gz_sees_new_layout(gz_mef):
    assert len(torchfits.open(gz_mef)) == 5
    torchfits.insert_hdu(gz_mef, torch.zeros(4, 4), index=1, header={"EXTNAME": "NEW"})
    hdul = torchfits.open(gz_mef)
    assert len(hdul) == 6
    assert hdul[1].header["EXTNAME"] == "NEW"
    assert hdul[2].header["EXTNAME"] == "SCI"


def test_errors_still_come_from_cfitsio(gz_mef, tmp_path):
    plain = gz_mef[: -len(".gz")]
    for probe in (torchfits.read_header, torchfits.read_hdu_type):
        errors = []
        for path in (gz_mef, plain):
            with pytest.raises(Exception) as info:
                probe(path, 9)
            errors.append((type(info.value), str(info.value).replace(path, "P")))
        assert errors[0] == errors[1]


@pytest.mark.parametrize("cut", [1, 2, 5])
def test_a_cut_file_in_a_gzip(gz_mef, tmp_path, cut):
    """The headers that are there are read. A plain file says that it was cut."""
    raw = gzip.decompress(open(gz_mef, "rb").read())
    short = tmp_path / "cut.fits.gz"
    short.write_bytes(gzip.compress(raw[: len(raw) - 2880 * cut]))
    count = torchfits.read_num_hdus(str(short))
    assert 1 <= count <= 5
    assert torchfits.read_header(str(short), 1)["EXTNAME"] == "SCI"


def test_a_leading_blank_is_no_part_of_the_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torchfits.write("x.fits.gz", torch.ones(2))
    shutil.copyfile("x.fits.gz", " x.fits.gz")
    assert torchfits.read_num_hdus(" x.fits.gz") == 1
    torchfits.insert_hdu("x.fits.gz", torch.zeros(3), 1)
    assert torchfits.read_num_hdus(" x.fits.gz") == 2


def test_a_scheme_inside_a_local_path(tmp_path, monkeypatch):
    # Only a leading scheme is a URL: "d/http://x.fits.gz" is the local file
    # d/http:/x.fits.gz.
    monkeypatch.chdir(tmp_path)
    os.makedirs("d/http:")
    torchfits.write("d/http:/x.fits.gz", torch.ones(2))
    assert torchfits.read_num_hdus("d/http://x.fits.gz") == 1


def test_a_plain_file_with_the_name_of_a_gzip(tmp_path):
    p = tmp_path / "fake.fits.gz"
    torchfits.write(str(tmp_path / "plain.fits"), torch.ones(2))
    os.rename(tmp_path / "plain.fits", p)
    assert torchfits.read_num_hdus(str(p)) == 1
    assert torchfits.read_shape(str(p)) == (-32, (2,))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.float32])
@pytest.mark.parametrize("mmap", [True, False])
def test_gzip_image_pixels_are_decompressed_not_raw_file_bytes(tmp_path, dtype, mmap):
    # A stored (level 0) .fits.gz is as long as the plain file, so a raw
    # pread/mmap at the decompressed data offset (2880) found bytes in the
    # .gz file: read returned 32 as the first uint8 pixel, and read_subset at
    # (3, 2)-(9, 6) returned [[116, ...]] where the window is [[131, ...]].
    image = (torch.arange(48 * 64) % 256).reshape(48, 64).to(dtype)
    plain = tmp_path / "store.fits"
    torchfits.write(str(plain), image)
    store = tmp_path / "store.fits.gz"
    with open(plain, "rb") as s, gzip.open(store, "wb", compresslevel=0) as o:
        shutil.copyfileobj(s, o)
    assert os.path.getsize(store) >= 2880 + image.numel() * image.element_size()
    torchfits.clear_file_cache()
    assert torch.equal(torchfits.read(str(store), mmap=mmap), image)
    assert torch.equal(torchfits.read(str(store), use_cache=False), image)
    cut = torchfits.read_subset(str(store), 0, 3, 2, 9, 6)
    assert cut.tolist() == image[2:6, 3:9].tolist()
    if dtype == torch.uint8:
        assert cut[0].tolist() == [131, 132, 133, 134, 135, 136]


def test_gzip_raw_scale_read_is_decompressed_not_raw_file_bytes(tmp_path):
    # read(raw_scale=True, mmap=True) of a uint8 image took the stored bytes
    # with a pread at the decompressed data offset (2880) of the .gz file
    # itself: a stored (level 0) .fits.gz returned 32 as the first pixel.
    image = (torch.arange(48 * 64) % 256).reshape(48, 64).to(torch.uint8)
    plain = tmp_path / "store.fits"
    torchfits.write(str(plain), image)
    store = tmp_path / "store.fits.gz"
    with open(plain, "rb") as s, gzip.open(store, "wb", compresslevel=0) as o:
        shutil.copyfileobj(s, o)
    assert os.path.getsize(store) >= 2880 + image.numel()
    for mmap in (True, False):
        got = torchfits.read(str(store), mmap=mmap, raw_scale=True)
        assert torch.equal(got, image), mmap
