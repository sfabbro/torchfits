"""In-place image section updates: ``torchfits.write_subset()``.

A box of an uncompressed image is overwritten in the existing file: the new
pixels go through the HDU's BSCALE/BZERO/BLANK and unsigned conventions, the
rest of the file is byte-identical, DATASUM/CHECKSUM stay valid without a
second pass over the data, and no cache serves the old pixels afterwards.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

import torchfits
from native_calls import IS_OLD
from torchfits.hdu import HDUList, TensorHDU


def _ints(dtype, shape, seed=0):
    info = np.iinfo(np.dtype(str(dtype).removeprefix("torch.")))
    rng = np.random.default_rng(seed)
    return torch.from_numpy(
        rng.integers(info.min, info.max, shape, dtype=info.dtype, endpoint=True)
    )


DTYPES = [
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.uint16,
    torch.int32,
    torch.uint32,
    torch.int64,
    torch.uint64,
    torch.float32,
    torch.float64,
]


def _image(dtype, shape=(7, 40, 33), seed=0):
    if dtype.is_floating_point:
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(shape, dtype=dtype, generator=gen)
    return _ints(dtype, shape, seed)


@pytest.mark.parametrize("dtype", DTYPES)
def test_box_update_matches_rewrite(tmp_path, dtype):
    img = _image(dtype)
    patch = _image(dtype, (3, 10, 7), seed=1)
    path = tmp_path / "img.fits"
    torchfits.write(path, img)
    torchfits.write_subset(path, patch, (2, 5, 20))
    want = img.clone()
    want[2:5, 5:15, 20:27] = patch
    ref = tmp_path / "ref.fits"
    torchfits.write(ref, want)
    assert path.read_bytes() == ref.read_bytes()
    back = torchfits.read(str(path))
    assert back.dtype == dtype and torch.equal(back, want)


def test_round_trip_with_read_subset_and_extname(tmp_path):
    img = torch.arange(60 * 50, dtype=torch.float32).reshape(60, 50)
    path = tmp_path / "mef.fits"
    torchfits.write(
        path,
        HDUList(
            [
                TensorHDU(torch.zeros(2, 2)),
                TensorHDU(img, header={"EXTNAME": "SCI"}),
                TensorHDU(torch.ones(3, dtype=torch.int16), header={"EXTNAME": "AUX"}),
            ]
        ),
    )
    before = path.read_bytes()
    cut = torchfits.read_subset(str(path), "SCI", 10, 20, 30, 25)  # x1, y1, x2, y2
    assert cut.shape == (5, 20)
    torchfits.write_subset(path, cut * -1, (20, 10), hdu="sci")
    after = torchfits.read(str(path), hdu="SCI")
    want = img.clone()
    want[20:25, 10:30] *= -1
    assert torch.equal(after, want)
    # Only that box changed: every other byte (other HDUs, headers) is as before.
    changed = [i for i, (a, b) in enumerate(zip(before, path.read_bytes())) if a != b]
    assert len(path.read_bytes()) == len(before)
    hdus = torchfits.open(str(path))
    del hdus
    assert changed and max(changed) - min(changed) < 5 * 50 * 4


def test_a_name_resolves_to_the_hdu_read_finds(tmp_path):
    # read() matches EXTNAME or HDUNAME per HDU (CFITSIO's rule) and finds
    # HDU 1; write_subset matched EXTNAME only and updated HDU 2.
    path = tmp_path / "names.fits"
    torchfits.write(
        path,
        HDUList(
            [
                TensorHDU(torch.zeros(2, 2)),
                TensorHDU(torch.full((4, 4), 2.0), header={"HDUNAME": "SCI"}),
                TensorHDU(torch.full((4, 4), 3.0), header={"EXTNAME": "SCI"}),
            ]
        ),
    )
    torchfits.write_subset(path, torch.full((2, 2), 9.0), (0, 0), hdu="SCI")
    assert torchfits.read_subset(str(path), "SCI", 0, 0, 2, 2).tolist() == [
        [9.0, 9.0],
        [9.0, 9.0],
    ]
    assert torchfits.read(str(path), hdu=2)[0, 0] == 3.0


def test_lower_rank_block_and_numpy_input(tmp_path):
    path = tmp_path / "cube.fits"
    torchfits.write(path, torch.zeros(4, 6, 6, dtype=torch.int32))
    torchfits.write_subset(path, np.full((2, 3), 9, dtype=np.int16), (1, 2, 3))
    back = torchfits.read(str(path))
    want = torch.zeros(4, 6, 6, dtype=torch.int32)
    want[1, 2:4, 3:6] = 9
    assert torch.equal(back, want)


def test_scaled_image_inverse_scaling_and_blank(tmp_path):
    rng = np.random.default_rng(3)
    phys = torch.from_numpy(rng.normal(1000, 50, (32, 32)).astype(np.float32))
    phys[0, 0] = float("nan")
    path = tmp_path / "q.fits"
    torchfits.write(path, phys, quantize="robust")
    hdr = torchfits.read_header(str(path))
    assert hdr["BITPIX"] == 16 and "BLANK" in hdr
    bscale, bzero = float(hdr["BSCALE"]), float(hdr["BZERO"])
    stored = torchfits.read(str(path))
    new = torch.tensor([[1000.0, float("nan")], [990.0, 1010.0]])
    torchfits.write_subset(path, new, (4, 6))
    back = torchfits.read(str(path))
    assert torch.isnan(back[4, 7])
    codes = np.rint((new.numpy().astype(np.float64) - bzero) / bscale)
    want = codes * bscale + bzero
    assert np.allclose(back[4, 6].item(), want[0, 0], rtol=0, atol=1e-3)
    assert np.allclose(back[5, 6:8].numpy(), want[1], rtol=0, atol=1e-3)
    # The rest of the image is untouched.
    mask = torch.ones_like(back, dtype=torch.bool)
    mask[4:6, 6:8] = False
    assert torch.equal(
        torch.nan_to_num(back[mask], 7.0), torch.nan_to_num(stored[mask], 7.0)
    )


def test_out_of_range_and_bad_values_change_nothing(tmp_path):
    path = tmp_path / "u16.fits"
    torchfits.write(path, torch.zeros(4, 4, dtype=torch.uint16))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="stored range"):
        torchfits.write_subset(path, torch.tensor([[-1]], dtype=torch.int32), (0, 0))
    with pytest.raises(ValueError, match="stored range"):
        torchfits.write_subset(path, np.array([[70000]]), (0, 0))
    with pytest.raises(ValueError, match="BLANK"):
        torchfits.write_subset(path, np.array([[np.nan]]), (0, 0))
    with pytest.raises(ValueError, match="does not fit"):
        torchfits.write_subset(path, np.zeros((2, 2), np.uint16), (3, 3))
    with pytest.raises(ValueError, match="start has"):
        torchfits.write_subset(path, np.zeros((2, 2), np.uint16), (0,))
    with pytest.raises(TypeError, match="complex"):
        torchfits.write_subset(path, np.zeros((1, 1), np.complex64), (0, 0))
    assert path.read_bytes() == before
    # A float value for an unscaled integer image is rounded and range-checked.
    torchfits.write_subset(path, np.array([[2.6]]), (1, 1))
    assert torchfits.read(str(path))[1, 1].item() == 3


@pytest.mark.parametrize("checksum", [False, True])
def test_truncated_file_is_refused_before_any_write(tmp_path, checksum):
    path = tmp_path / "cut.fits"
    torchfits.write(path, torch.zeros(100, 100, dtype=torch.int16), checksum=checksum)
    size = path.stat().st_size
    with open(path, "r+b") as f:  # cut the data unit short
        f.truncate(size - 2880 * 4)
    before = path.read_bytes()
    with pytest.raises(OSError, match="truncated"):
        torchfits.write_subset(path, torch.ones(100, 100, dtype=torch.int16), (0, 0))
    assert path.read_bytes() == before


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
def test_float_values_one_past_a_64bit_range_are_refused(tmp_path, dtype):
    # float(2**63 - 1) == 2**63: the bound must not let 2**63 wrap to -2**63.
    path = tmp_path / "i64.fits"
    torchfits.write(path, torch.zeros(2, 2, dtype=dtype))
    before = path.read_bytes()
    big = 2.0**63 if dtype == torch.int64 else 2.0**64
    with pytest.raises(ValueError, match="stored range"):
        torchfits.write_subset(path, np.array([[big]]), (0, 0))
    assert path.read_bytes() == before


@pytest.mark.skipif(IS_OLD, reason="this bolide writes other values")
def test_floats_are_the_same_in_the_file_or_an_error(tmp_path):
    path = str(tmp_path / "image.fits")
    torchfits.write(path, torch.zeros(4, 4, dtype=torch.uint64))
    values = torch.tensor([[1000.0, 14.0]], dtype=torch.float64)
    torchfits.write_subset(path, values, (1, 1))
    assert torchfits.read(path)[1].tolist() == [0, 1000, 14, 0]
    torchfits.write(path, torch.zeros(4, 4), overwrite=True)
    with pytest.raises(ValueError, match="the value 1e300 at"):
        torchfits.write_subset(path, values * 1e297, (1, 1))
    assert not torchfits.read(path).any()


@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.int16, torch.float32, torch.float64]
)
def test_checksums_stay_valid_without_full_recompute(tmp_path, dtype, monkeypatch):
    img = _image(dtype, (50, 41))  # odd width: runs not word-aligned
    path = tmp_path / "sum.fits"
    torchfits.write(path, img, checksum=True)
    from bolide import _native

    calls = []
    real = _native.write_checksums
    monkeypatch.setattr(
        _native, "write_checksums", lambda *a: (calls.append(a), real(*a))[1]
    )
    for i, start in enumerate([(0, 0), (3, 1), (10, 37), (49, 40)]):
        patch = _image(
            dtype, (1 if start[0] == 49 else 5, 1 if start[1] == 40 else 3), seed=i + 5
        )
        torchfits.write_subset(path, patch, start)
        assert torchfits.verify_checksums(str(path))["status"] == "ok"
    assert not calls
    ref = tmp_path / "ref.fits"
    torchfits.write(ref, torchfits.read(str(path)), checksum=True)
    assert (
        torchfits.read_header(str(path))["DATASUM"]
        == torchfits.read_header(str(ref))["DATASUM"]
    )


def test_checksums_on_extension_only_datasum(tmp_path):
    path = tmp_path / "ext.fits"
    torchfits.write(
        path,
        HDUList([TensorHDU(torch.zeros(1)), TensorHDU(torch.ones(8, 8))]),
        checksum=True,
    )
    torchfits.write_subset(path, torch.full((2, 2), 5.0), (1, 1), hdu=1)
    assert torchfits.verify_checksums(str(path), hdu=1)["status"] == "ok"
    assert torchfits.verify_checksums(str(path), hdu=0)["status"] == "ok"


def test_caches_never_serve_old_pixels(tmp_path):
    path = tmp_path / "c.fits"
    torchfits.write(path, torch.zeros(16, 16))
    assert torchfits.read(str(path)).sum().item() == 0  # warm every cache
    assert torchfits.read(str(path)).sum().item() == 0
    with torchfits.open_subset_reader(str(path)) as reader:
        assert reader.read_subset(0, 0, 4, 4).sum().item() == 0
    torchfits.write_subset(path, torch.ones(4, 4), (0, 0))
    assert torchfits.read(str(path)).sum().item() == 16
    assert torchfits.read_subset(str(path), 0, 0, 0, 4, 4).sum().item() == 16
    torchfits.write_subset(path, torch.full((1, 1), 2.0), (15, 15))
    assert torchfits.read(str(path))[15, 15].item() == 2.0


def test_decoded_cache_entries_are_dropped(tmp_path, monkeypatch):
    from torchfits import _decoded

    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    path = tmp_path / "d.fits"
    torchfits.write(path, torch.zeros(8, 8))
    entry = _decoded.resolve(str(path), "blocks")
    assert entry.exists()
    torchfits.write_subset(path, torch.ones(2, 2), (0, 0))
    assert not entry.exists()
    fresh = _decoded.resolve(str(path), "blocks")
    assert _decoded.read_blocks(fresh, 0)[0:2, 0:2].sum().item() == 4


def test_atomic_copy_on_write(tmp_path):
    path = tmp_path / "a.fits"
    torchfits.write(path, torch.zeros(4, 4), checksum=True)
    inode = os.stat(path).st_ino
    torchfits.write_subset(path, torch.ones(2, 2), (1, 1), atomic=True)
    assert os.stat(path).st_ino != inode  # a new file was published
    want = torch.zeros(4, 4)
    want[1:3, 1:3] = 1
    assert torch.equal(torchfits.read(str(path)), want)
    assert torchfits.verify_checksums(str(path))["status"] == "ok"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.fits"]
    inode = os.stat(path).st_ino
    torchfits.write_subset(path, torch.ones(1, 1), (0, 0))
    assert os.stat(path).st_ino == inode  # in place by default


def test_refusals(tmp_path):
    comp = tmp_path / "comp.fits"
    torchfits.write(comp, torch.zeros(16, 16), compress="RICE_1")
    with pytest.raises(ValueError, match="tile-compressed"):
        torchfits.write_subset(comp, torch.ones(1, 1), (0, 0), hdu=1)
    with pytest.raises(ValueError, match="no data"):
        torchfits.write_subset(comp, torch.ones(1, 1), (0, 0), hdu=0)
    tab = tmp_path / "tab.fits"
    torchfits.write(tab, {"A": np.arange(3)})
    with pytest.raises(ValueError, match="table"):
        torchfits.write_subset(tab, torch.ones(1), (0,), hdu=1)
    gz = tmp_path / "img.fits.gz"
    torchfits.write(gz, torch.zeros(4, 4))
    with pytest.raises(ValueError, match="gzip"):
        torchfits.write_subset(gz, torch.ones(1, 1), (0, 0))
    with pytest.raises(ValueError, match="URL"):
        torchfits.write_subset("https://example.org/x.fits", torch.ones(1, 1), (0, 0))
    with pytest.raises(FileNotFoundError):
        torchfits.write_subset(tmp_path / "missing.fits", torch.ones(1, 1), (0, 0))
    with pytest.raises(torchfits.HDUNotFoundError):
        torchfits.write_subset(comp, torch.ones(1, 1), (0, 0), hdu="NOPE")


def test_refuses_every_whole_file_compression(tmp_path):
    # Only gzip and bzip2 were refused up front: a zip-wrapped image reached
    # CFITSIO's open and failed with RuntimeError("Could not open FITS
    # file"), where update_header refuses it as zip-compressed.
    import zipfile

    plain = tmp_path / "img.fits"
    torchfits.write(plain, torch.zeros(4, 4))
    zipped = tmp_path / "img.fits.zip"
    with zipfile.ZipFile(zipped, "w") as archive:
        archive.writestr("img.fits", plain.read_bytes())
    blob = zipped.read_bytes()
    with pytest.raises(ValueError, match="zip-compressed as a whole"):
        torchfits.write_subset(zipped, torch.ones(1, 1), (0, 0))
    assert zipped.read_bytes() == blob


def test_a_tab_before_a_scheme_is_part_of_a_local_name(tmp_path, monkeypatch):
    # CFITSIO skips leading spaces only, so "\thttp://h/x.fits" is the local
    # file every other torchfits call opens; write_subset refused it as a URL.
    monkeypatch.chdir(tmp_path)
    os.makedirs("\thttp:/h")
    torchfits.write("\thttp:/h/x.fits", torch.zeros(4, 4))
    torchfits.write_subset("\thttp://h/x.fits", torch.ones(1, 1), (1, 2))
    assert torchfits.read("\thttp://h/x.fits")[1, 2] == 1.0


def test_zero_datasum_falls_back_to_a_full_recompute(tmp_path, monkeypatch):
    # 0 mod 2**32-1 has two encodings (+0 for an all-zero data unit, -0
    # otherwise); the incremental update cannot tell them apart.
    path = tmp_path / "z.fits"
    torchfits.write(path, torch.zeros(4, 4, dtype=torch.int32), checksum=True)
    from bolide import _native

    calls = []
    real = _native.write_checksums
    monkeypatch.setattr(
        _native, "write_checksums", lambda *a: (calls.append(a), real(*a))[1]
    )
    torchfits.write_subset(path, torch.zeros(2, 2, dtype=torch.int32), (1, 1))
    assert calls
    assert torchfits.verify_checksums(str(path))["status"] == "ok"
    assert torchfits.read_header(str(path))["DATASUM"].strip() == "0"


@pytest.mark.parametrize("hdu", [0, 1])
def test_box_lands_after_pcount_parameters(tmp_path, hdu):
    # An image header with PCOUNT > 0 puts that many parameter values before
    # the pixels, and every reader reads the image after them, as CFITSIO
    # does. write_subset placed a box from the start of the data unit:
    # PCOUNT pixels early, over the parameters for a box at the origin.
    def block(cards):
        text = "".join(c.ljust(80) for c in [*cards, "END"]).encode("ascii")
        return text + b" " * (-len(text) % 2880)

    params = np.array([111, 99, 77], dtype=">i2").tobytes()
    pixels = np.arange(6 * 8, dtype=">i2").reshape(6, 8)
    raw = block(
        [
            "XTENSION= 'IMAGE   '" if hdu else "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    2",
            "NAXIS1  =                    8",
            "NAXIS2  =                    6",
            "PCOUNT  =                    3",
            "GCOUNT  =                    1",
        ]
    )
    if hdu:
        primary = ["SIMPLE  =                    T", "BITPIX  =                    8"]
        raw = block([*primary, "NAXIS   =                    0"]) + raw
    data_start = len(raw)
    data = params + pixels.tobytes()
    path = tmp_path / "pcount.fits"
    path.write_bytes(raw + data + b"\0" * (-len(data) % 2880))

    torchfits.write_subset(path, torch.full((2, 3), -5, dtype=torch.int16), (1, 2), hdu)
    torchfits.write_subset(path, torch.full((1, 2), 7, dtype=torch.int16), (0, 0), hdu)
    want = torch.from_numpy(pixels.astype(np.int16))
    want[1:3, 2:5] = -5
    want[0, 0:2] = 7
    assert torch.equal(torchfits.read(str(path), hdu=hdu, use_cache=False), want)
    assert path.read_bytes()[data_start : data_start + len(params)] == params


# Cards CFITSIO reads the pixels with otherwise than float() of the first
# card's text (ffgphd): name -> (cards, the physical value written).
SCALE_CARDS = {
    # A quoted number and a logical are no number: BSCALE 1, BZERO applies.
    "quoted_bscale": (["BSCALE  = '2.0'", "BZERO   =                    5"], 11.0),
    "logical_bscale": (
        ["BSCALE  =                    F", "BZERO   =                    5"],
        11.0,
    ),
    # A repeated card: the last one counts.
    "repeated_bscale": (
        [
            "BSCALE  =                    2",
            "BSCALE  =                    3",
            "BZERO   =                    5",
        ],
        11.0,
    ),
    # '=' in column 9 with the value right after it is a value card.
    "no_space_after_equals": (["BSCALE  =2.0", "BZERO   =                    5"], 11.0),
    # A quoted BLANK marks no pixel: NaN has no code to be stored as.
    "quoted_blank": (
        [
            "BSCALE  =                    2",
            "BZERO   =                    5",
            "BLANK   = '7'",
        ],
        float("nan"),
    ),
}


@pytest.mark.parametrize("name", list(SCALE_CARDS))
def test_written_values_read_back_through_the_scale_the_read_applies(tmp_path, name):
    # write_subset parsed the first card's text with float(): it stored
    # (11 - 5) / 2 for a quoted '2.0' that the read scales by 1, raised on
    # BSCALE = F, and stored NaN as a quoted BLANK the read never nulls.
    cards, value = SCALE_CARDS[name]
    head = [
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    2",
        "NAXIS1  =                    2",
        "NAXIS2  =                    2",
        *cards,
        "END",
    ]
    text = "".join(card.ljust(80) for card in head).encode("ascii")
    text += b" " * (-len(text) % 2880)
    data = np.array([1, 2, 3, 4], dtype=">i2").tobytes()
    path = tmp_path / "scaled.fits"
    path.write_bytes(text + data + b"\0" * (-len(data) % 2880))
    before = torchfits.read(str(path), use_cache=False)
    if np.isnan(value):
        with pytest.raises(ValueError, match="BLANK"):
            torchfits.write_subset(path, np.array([[value]]), (0, 0))
        assert torch.equal(torchfits.read(str(path), use_cache=False), before)
        return
    torchfits.write_subset(path, np.array([[value]]), (0, 0))
    after = torchfits.read(str(path), use_cache=False)
    assert after[0, 0].item() == value
    assert torch.equal(after.flatten()[1:], before.flatten()[1:])


def test_a_zero_bscale_is_refused(tmp_path):
    # An empty BSCALE reads as 0 (CFITSIO): every pixel is BZERO, and no
    # value has a stored code.
    head = [
        "SIMPLE  =                    T",
        "BITPIX  =                  -32",
        "NAXIS   =                    1",
        "NAXIS1  =                    2",
        "BSCALE  =",
        "BZERO   =                    5",
        "END",
    ]
    text = "".join(card.ljust(80) for card in head).encode("ascii")
    text += b" " * (-len(text) % 2880)
    data = np.array([1, 2], dtype=">f4").tobytes()
    path = tmp_path / "zero.fits"
    path.write_bytes(text + data + b"\0" * (-len(data) % 2880))
    assert torchfits.read(str(path), use_cache=False).tolist() == [5.0, 5.0]
    before = path.read_bytes()
    with pytest.raises(ValueError, match="BSCALE is 0"):
        torchfits.write_subset(path, np.array([7.0]), (0,))
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("bitpix", "blank"), [(16, 99999), (16, -32769), (64, 2**63 - 1), (32, -(2**31))]
)
def test_nan_is_stored_as_a_blank_the_read_nulls(tmp_path, bitpix, blank):
    # NaN was stored as float(BLANK) cast to the storage type: a BLANK
    # outside it wrapped (99999 in int16 read back as a number), and 2**63 - 1
    # rounded to 2**63 and wrapped to -2**63.
    head = [
        "SIMPLE  =                    T",
        f"BITPIX  = {bitpix:20d}",
        "NAXIS   =                    1",
        "NAXIS1  =                    2",
        "BSCALE  =                    2",
        f"BLANK   = {blank:20d}",
        "END",
    ]
    text = "".join(card.ljust(80) for card in head).encode("ascii")
    text += b" " * (-len(text) % 2880)
    data = np.array([1, 2], dtype=f">i{bitpix // 8}").tobytes()
    path = tmp_path / "blank.fits"
    path.write_bytes(text + data + b"\0" * (-len(data) % 2880))
    before = path.read_bytes()
    nan = np.array([np.nan])
    low, high = -(2 ** (bitpix - 1)), 2 ** (bitpix - 1) - 1
    if not low <= blank <= high:
        with pytest.raises(ValueError, match="outside its stored range"):
            torchfits.write_subset(path, nan, (0,))
        assert path.read_bytes() == before
        return
    torchfits.write_subset(path, nan, (0,))
    back = torchfits.read(str(path), use_cache=False)
    assert torch.isnan(back[0]) and back[1].item() == 4.0
