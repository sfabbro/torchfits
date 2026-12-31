"""Random-groups primary arrays (``GROUPS = T``, ``NAXIS1 = 0``; UVFITS).

The files are built by hand from the FITS 4.0 §6 layout, so the expected
values come from NumPy, not from another FITS reader.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

import torchfits
from torchfits.hdu import GroupsHDU, RandomGroups


def _card(key: str, value: object) -> str:
    if isinstance(value, bool):
        text = ("T" if value else "F").rjust(20)
    elif isinstance(value, str):
        text = ("'" + value.ljust(8) + "'").ljust(20)
    else:
        text = (repr(value) if isinstance(value, float) else str(value)).rjust(20)
    return f"{key:8}= {text}".ljust(80)


def _hdu(cards: list[str], data: bytes) -> bytes:
    header = ("".join(cards) + "END".ljust(80)).encode("ascii")
    header += b" " * (-len(header) % 2880)
    return header + data + b"\0" * (-len(data) % 2880)


def groups_file(
    params: np.ndarray,
    data: np.ndarray,
    parnames: list[str],
    **keys: object,
) -> bytes:
    """A random-groups primary: *params* (G, P) and *data* (G, NAXISn..NAXIS2)."""
    bitpix = {"u1": 8, "i2": 16, "i4": 32, "i8": 64, "f4": -32, "f8": -64}[
        data.dtype.str[1:]
    ]
    gcount, pcount = params.shape
    axes = data.shape[1:]
    cards = [
        _card("SIMPLE", True),
        _card("BITPIX", bitpix),
        _card("NAXIS", len(axes) + 1),
        _card("NAXIS1", 0),
    ]
    cards += [_card(f"NAXIS{i + 2}", n) for i, n in enumerate(reversed(axes))]
    cards += [
        _card("EXTEND", True),
        _card("GROUPS", True),
        _card("PCOUNT", pcount),
        _card("GCOUNT", gcount),
    ]
    cards += [_card(f"PTYPE{i + 1}", n) for i, n in enumerate(parnames)]
    cards += [_card(k, v) for k, v in keys.items()]
    big = data.dtype.newbyteorder(">")
    rows = np.concatenate(
        [params.astype(data.dtype), data.reshape(gcount, -1)], axis=1
    ).astype(big)
    return _hdu(cards, rows.tobytes())


def image_ext(array: np.ndarray) -> bytes:
    cards = [
        _card("XTENSION", "IMAGE"),
        _card("BITPIX", -32),
        _card("NAXIS", array.ndim),
    ]
    cards += [_card(f"NAXIS{i + 1}", n) for i, n in enumerate(reversed(array.shape))]
    cards += [_card("PCOUNT", 0), _card("GCOUNT", 1), _card("EXTNAME", "EXT")]
    return _hdu(cards, array.astype(">f4").tobytes())


RNG = np.random.default_rng(5)
UV_PARAMS = RNG.standard_normal((9, 4)).astype(np.float32)
UV_DATA = RNG.standard_normal((9, 1, 1, 2, 4, 3)).astype(np.float32)
UV_NAMES = ["UU---SIN", "VV---SIN", "DATE", "DATE"]


@pytest.fixture
def uvfits(tmp_path):
    path = tmp_path / "uv.fits"
    path.write_bytes(
        groups_file(
            UV_PARAMS,
            UV_DATA,
            UV_NAMES,
            PSCAL1=2.0,
            PZERO3=2450000.5,
            OBJECT="SYNTH",
        )
        + image_ext(np.arange(6, dtype=np.float32).reshape(2, 3))
    )
    return str(path)


def test_read_returns_random_groups(uvfits):
    got = torchfits.read(uvfits, hdu=0)
    assert isinstance(got, RandomGroups)
    assert len(got) == 9
    assert got.parnames == tuple(UV_NAMES)
    assert got.data.shape == (9, 1, 1, 2, 4, 3)
    assert got.data.dtype == torch.float32
    np.testing.assert_array_equal(got.data.numpy(), UV_DATA)
    want = UV_PARAMS.astype(np.float64)
    want[:, 0] = want[:, 0] * 2.0
    want[:, 2] += 2450000.5
    assert got.par_array.dtype == torch.float64
    np.testing.assert_allclose(got.par_array.numpy(), want, rtol=0, atol=1e-9)
    np.testing.assert_allclose(got.par(0).numpy(), want[:, 0])
    # Same-named parameters add up (extra precision for DATE).
    np.testing.assert_allclose(got.par("DATE").numpy(), want[:, 2] + want[:, 3])
    assert set(got.params) == {"UU---SIN", "VV---SIN", "DATE"}
    np.testing.assert_allclose(got.params["DATE"].numpy(), want[:, 2] + want[:, 3])
    with pytest.raises(KeyError):
        got.par("WW")
    assert got.header["OBJECT"] == "SYNTH"


def test_file_url_reads_random_groups(uvfits):
    # read() and HDUList.fromfile() checked the URL itself on disk and raised
    # FileNotFoundError / FITSFileNotFoundError for a file that exists.
    url = "file://" + uvfits
    got = torchfits.read(url, hdu=0)
    assert isinstance(got, RandomGroups)
    np.testing.assert_array_equal(got.data.numpy(), UV_DATA)
    assert len(torchfits.HDUList.fromfile(url)) == 2


def test_autodetect_header_and_metadata(uvfits):
    assert isinstance(torchfits.read(uvfits), RandomGroups)
    got, header = torchfits.read(uvfits, hdu=0, return_header=True)
    assert isinstance(got, RandomGroups) and header["GCOUNT"] == 9
    assert torchfits.read_hdu_type(uvfits, 0) == "RANDOM_GROUPS"
    assert torchfits.read_shape(uvfits, 0) == (-32, (9, 1, 1, 2, 4, 3))
    # The image extension after the groups is unaffected.
    assert torchfits.read(uvfits, hdu=1).tolist() == [[0, 1, 2], [3, 4, 5]]
    assert torchfits.read_hdu_type(uvfits, 1) == "IMAGE"


def test_tensor_only_apis_point_to_read(uvfits):
    with pytest.raises(RuntimeError, match=r"torchfits.read\(path, hdu=0\)"):
        torchfits.read_tensor(uvfits, hdu=0)
    with pytest.raises(RuntimeError, match="random groups"):
        torchfits.read(uvfits, hdu=0, start_row=2)


def test_open_lists_a_groups_hdu(uvfits):
    with torchfits.open(uvfits) as hdul:
        assert isinstance(hdul[0], GroupsHDU)
        assert hdul[0].shape == (9, 1, 1, 2, 4, 3)
        np.testing.assert_array_equal(hdul[0].data.data.numpy(), UV_DATA)
        np.testing.assert_array_equal(hdul[0].to_tensor().numpy(), UV_DATA)
        assert "GroupsHDU" in repr(hdul)
        assert hdul["EXT"].to_tensor().shape == (2, 3)


def test_cli_info(uvfits):
    out = subprocess.run(
        [sys.executable, "-m", "torchfits.cli", "info", "--json", uvfits],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    record = json.loads(out)[0]
    assert record["type"] == "RANDOM_GROUPS"
    assert record["shape"] == "(9, 1, 1, 2, 4, 3)"
    assert record["groups"] == 9
    assert record["params"] == UV_NAMES


def test_scaled_integer_groups_and_blank(tmp_path):
    params = RNG.integers(-100, 100, (5, 2)).astype(np.int16)
    data = RNG.integers(-1000, 1000, (5, 3, 2)).astype(np.int16)
    data[0, 0, 0] = -32768
    path = tmp_path / "int16.fits.gz"
    blob = groups_file(
        params, data, ["A", ""], BSCALE=0.5, BZERO=10.0, BLANK=-32768, PZERO2=7
    )
    path.write_bytes(gzip.compress(blob))
    got = torchfits.read(str(path), hdu=0)
    assert got.parnames == ("A", "PAR2")
    assert got.data.dtype == torch.float32
    want = data.astype(np.float32) * 0.5 + 10.0
    want[0, 0, 0] = np.nan
    np.testing.assert_array_equal(got.data.numpy(), want)
    np.testing.assert_array_equal(got.par("A").numpy(), params[:, 0])
    np.testing.assert_array_equal(got.par(1).numpy(), params[:, 1] + 7.0)


def test_unscaled_groups_keep_the_stored_dtype(tmp_path):
    params = RNG.integers(0, 50, (4, 3)).astype(np.int32)
    data = RNG.integers(0, 50, (4, 7)).astype(np.int32)
    path = tmp_path / "int32.fits"
    path.write_bytes(groups_file(params, data, ["X", "Y", "Z"]))
    got = torchfits.read(str(path))
    assert got.data.dtype == torch.int32 and got.par_array.dtype == torch.int32
    np.testing.assert_array_equal(got.data.numpy(), data)
    np.testing.assert_array_equal(got.par_array.numpy(), params)


def test_truncated_groups_data_raises(tmp_path):
    blob = groups_file(UV_PARAMS, UV_DATA, UV_NAMES)
    path = tmp_path / "short.fits"
    path.write_bytes(blob[: 2880 + 100])
    with pytest.raises(Exception, match="truncated|expected"):
        torchfits.read(str(path), hdu=0)


# -- writing ---------------------------------------------------------------


def _verify_strict(path) -> None:
    """torchfits' fitsverify-equivalent checks, and fitsverify when installed."""
    import shutil

    subprocess.run(
        [sys.executable, "-m", "torchfits.cli", "verify", "--strict", str(path)],
        check=True,
        capture_output=True,
    )
    fitsverify = shutil.which("fitsverify")
    if fitsverify:
        out = subprocess.run(
            [fitsverify, "-q", str(path)], capture_output=True, text=True
        ).stdout
        assert "verification OK" in out, out


def _data_unit(raw: bytes) -> bytes:
    end = raw.index(b"END" + b" " * 77)
    start = (end // 2880 + 1) * 2880
    return raw[start:]


def test_write_round_trips_a_read_uvfits(uvfits, tmp_path):
    uv = torchfits.read(uvfits, hdu=0)
    out = tmp_path / "copy.uvfits"
    torchfits.write(str(out), uv, checksum=True)
    back = torchfits.read(str(out), hdu=0)
    assert isinstance(back, RandomGroups)
    assert back.parnames == uv.parnames
    assert torch.equal(back.data, uv.data)
    assert torch.equal(back.par_array, uv.par_array)  # PSCAL/PZERO inverted
    assert back.header["OBJECT"] == "SYNTH"
    assert back.header["PSCAL1"] == 2.0 and back.header["PZERO3"] == 2450000.5
    # The stored groups are the source's bytes.
    source = _data_unit(open(uvfits, "rb").read())
    assert (
        _data_unit(out.read_bytes())[: UV_DATA.size * 4] == source[: UV_DATA.size * 4]
    )
    assert torchfits.verify_checksums(str(out))["ok"]
    _verify_strict(out)


def test_write_an_opened_uvfits_with_its_extensions(uvfits, tmp_path):
    out = tmp_path / "copy.uvfits"
    with torchfits.open(uvfits) as hdul:
        hdul.write(str(out))
    assert torchfits.read_num_hdus(str(out)) == 2
    np.testing.assert_array_equal(torchfits.read(str(out), hdu=0).data.numpy(), UV_DATA)
    assert torchfits.read(str(out), hdu=1).tolist() == [[0, 1, 2], [3, 4, 5]]
    _verify_strict(out)


def test_write_new_integer_groups_with_a_header(tmp_path):
    groups = RandomGroups(
        torch.arange(30, dtype=torch.int16).reshape(5, 3, 2),
        torch.arange(10, dtype=torch.float64).reshape(5, 2),
        ("UU", "VV"),
    )
    out = tmp_path / "new.fits"
    torchfits.write(str(out), groups, header={"TELESCOP": "VLA"})
    header = torchfits.read_header(str(out), 0)
    assert header["GROUPS"] is True and header["NAXIS1"] == 0
    assert (header["PCOUNT"], header["GCOUNT"]) == (2, 5)
    assert (header["NAXIS2"], header["NAXIS3"]) == (2, 3)
    assert header["TELESCOP"] == "VLA"
    back = torchfits.read(str(out))
    assert back.data.dtype == torch.int16 and torch.equal(back.data, groups.data)
    assert back.par_array.tolist() == groups.par_array.to(torch.int16).tolist()
    _verify_strict(out)


def test_write_scaled_groups_writes_the_physical_values(tmp_path):
    params = RNG.integers(-100, 100, (5, 2)).astype(np.int16)
    data = RNG.integers(-1000, 1000, (5, 3, 2)).astype(np.int16)
    data[0, 0, 0] = -32768
    src = tmp_path / "int16.fits"
    src.write_bytes(
        groups_file(
            params, data, ["A", "B"], BSCALE=0.5, BZERO=10.0, BLANK=-32768, PZERO2=7
        )
    )
    got = torchfits.read(str(src))
    out = tmp_path / "out.fits"
    torchfits.write(str(out), got)
    back = torchfits.read(str(out))
    # BSCALE/BZERO were applied on read: the float values are written as-is.
    assert back.data.dtype == torch.float32
    assert "BSCALE" not in back.header and "BLANK" not in back.header
    np.testing.assert_array_equal(back.data.numpy(), got.data.numpy())  # NaN too
    np.testing.assert_array_equal(back.par_array.numpy(), got.par_array.numpy())
    _verify_strict(out)


def test_write_refusals(uvfits, tmp_path):
    uv = torchfits.read(uvfits, hdu=0)
    with pytest.raises(ValueError, match="cannot be tile-compressed"):
        torchfits.write(str(tmp_path / "c.fits"), uv, compress=True)
    with pytest.raises(TypeError, match="dtype bool"):
        torchfits.write(
            str(tmp_path / "b.fits"),
            RandomGroups(torch.ones(2, 3, dtype=torch.bool), torch.zeros(2, 1), ("A",)),
        )
    with pytest.raises(ValueError, match="parnames names 2"):
        torchfits.write(
            str(tmp_path / "p.fits"),
            RandomGroups(torch.ones(2, 3), torch.zeros(2, 1), ("A", "B")),
        )
    assert not any(tmp_path.glob("[cbp].fits"))


def _image_primary(data: np.ndarray, **keys: object) -> bytes:
    bitpix = {"u1": 8, "i2": 16, "i8": 64}[data.dtype.str[1:]]
    cards = [_card("SIMPLE", True), _card("BITPIX", bitpix)]
    cards += [_card("NAXIS", data.ndim)]
    cards += [_card(f"NAXIS{i + 1}", n) for i, n in enumerate(reversed(data.shape))]
    cards += [_card(k, v) for k, v in keys.items()]
    return _hdu(cards, data.astype(data.dtype.newbyteorder(">")).tobytes())


@pytest.mark.parametrize(
    ("stored", "bzero", "dtype"),
    [
        (np.array([[-1, 0, 1]], dtype=np.int64), 2**63, torch.uint64),
        (np.array([[-32768, 0, 32767]], dtype=np.int16), 32768, torch.uint16),
        (np.array([[0, 128, 255]], dtype=np.uint8), -128, torch.int8),
    ],
    ids=["uint64", "uint16", "int8"],
)
def test_integer_conventions_decode_like_an_image(tmp_path, stored, bzero, dtype):
    params = np.zeros((1, 1), dtype=stored.dtype)
    groups_path = tmp_path / "groups.fits"
    groups_path.write_bytes(groups_file(params, stored, ["P"], BSCALE=1, BZERO=bzero))
    image_path = tmp_path / "image.fits"
    image_path.write_bytes(_image_primary(stored, BSCALE=1, BZERO=bzero))

    want = [int(v) + bzero for v in stored.reshape(-1).tolist()]
    image = torchfits.read(str(image_path), hdu=0)
    assert image.dtype == dtype and image.reshape(-1).tolist() == want
    got = torchfits.read(str(groups_path), hdu=0)
    # BITPIX=64 groups used to come back float64, collapsing 2**63 - 1, 2**63
    # and 2**63 + 1 onto one value; uint16 / int8 came back float32.
    assert got.data.dtype == dtype
    assert got.data.reshape(-1).tolist() == want

    out = tmp_path / "round.fits"
    torchfits.write(str(out), got, overwrite=True)
    back = torchfits.read(str(out), hdu=0)
    assert back.data.dtype == dtype and back.data.reshape(-1).tolist() == want


def test_logical_blank_is_not_a_pixel_code(tmp_path):
    stored = np.array([[0, 1, 2, -32768]], dtype=np.int16)
    params = np.zeros((1, 1), dtype=np.int16)
    groups_path = tmp_path / "groups.fits"
    groups_path.write_bytes(groups_file(params, stored, ["P"], BLANK=True))
    image_path = tmp_path / "image.fits"
    image_path.write_bytes(_image_primary(stored, BLANK=True))

    image = torchfits.read(str(image_path), hdu=0)
    got = torchfits.read(str(groups_path), hdu=0).data
    # BLANK = T made every stored 1 NaN: [0, nan, 2, -32768].
    assert got.dtype == image.dtype
    assert got.reshape(-1).tolist() == image.reshape(-1).tolist()
    assert got.reshape(-1).tolist() == [0.0, 1.0, 2.0, -32768.0]


@pytest.mark.parametrize(
    ("stored", "bzero"),
    [
        (np.array([[-1, 0, 1]], dtype=np.int64), 2**63),
        (np.array([[-32768, 0, 32767]], dtype=np.int16), 32768),
        (np.array([[0, 128, 255]], dtype=np.uint8), -128),
    ],
    ids=["uint64", "uint16", "int8"],
)
def test_integer_blank_turns_off_the_unsigned_convention(tmp_path, stored, bzero):
    code = int(stored.reshape(-1)[1])
    keys = {"BSCALE": 1, "BZERO": bzero, "BLANK": code}
    params = np.zeros((1, 1), dtype=stored.dtype)
    groups_path = tmp_path / "groups.fits"
    groups_path.write_bytes(groups_file(params, stored, ["P"], **keys))
    image_path = tmp_path / "image.fits"
    image_path.write_bytes(_image_primary(stored, **keys))

    image = torchfits.read(str(image_path), hdu=0)
    got = torchfits.read(str(groups_path), hdu=0).data
    # An image with an integer BLANK reads as float with the code as NaN,
    # convention BZERO or not; groups kept the unsigned dtype and read the
    # code as a value.
    assert image.dtype.is_floating_point and torch.isnan(image.reshape(-1)[1])
    assert got.dtype == image.dtype
    torch.testing.assert_close(got, image, equal_nan=True)


def test_validate_notices_a_deleted_groups_source(tmp_path):
    path = tmp_path / "groups_only.fits"
    path.write_bytes(groups_file(UV_PARAMS, UV_DATA, UV_NAMES))
    hdul = torchfits.HDUList.fromfile(str(path))
    try:
        assert isinstance(hdul[0], GroupsHDU) and len(hdul) == 1
        assert hdul.validate() is True
        path.unlink()
        assert hdul.validate() is False
    finally:
        hdul.close()


def test_write_zero_groups_writes_an_empty_data_unit(tmp_path):
    groups = RandomGroups(torch.zeros(0, 2, 2), torch.zeros(0, 1), ("U",))
    out = tmp_path / "empty.fits"
    torchfits.write(str(out), groups)
    assert out.stat().st_size == 2880  # the header block, no data
    header = torchfits.read_header(str(out), 0)
    assert (header["PCOUNT"], header["GCOUNT"]) == (1, 0)
    back = torchfits.read(str(out))
    assert tuple(back.data.shape) == (0, 2, 2)
    assert tuple(back.par_array.shape) == (0, 1)


def _with_parameter(values, dtype=torch.float64, **scaling) -> RandomGroups:
    """Groups with one parameter."""
    values = torch.as_tensor(values)
    data = torch.zeros((len(values), 2), dtype=dtype)
    return RandomGroups(data, values[:, None], ("UU",), torchfits.Header(scaling))


@pytest.mark.parametrize(
    "scale", [1 / 299792458.0, 2.0**-52 / 3, 1.2345678901234567e-05, -7e200 / 3]
)
def test_all_digits_of_the_scaling_are_written(tmp_path, scale):
    path = str(tmp_path / "g.fits")
    values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64) * scale
    zero = 2.4515451234567891e6 / 7
    torchfits.write(path, _with_parameter(values, PSCAL1=scale))
    assert torch.equal(torchfits.read(path).par("UU"), values)
    torchfits.write(
        path,
        _with_parameter([zero], PSCAL1=0.1234567890123456, PZERO1=zero),
        overwrite=True,
    )
    header = torchfits.read_header(path)
    assert (header["PSCAL1"], header["PZERO1"]) == (0.1234567890123456, zero)
    with pytest.importorskip("astropy.io.fits").open(path) as hdul:
        hdul.verify("exception")
        assert hdul[0].header["PZERO1"] == zero


def test_parameters_that_integers_cannot_hold(tmp_path):
    path = str(tmp_path / "g.fits")
    for wrong, reason in [
        (float("nan"), "not a number"),
        (float("inf"), "infinite"),
        (1.5, "fractions"),
        (2.0**31, "does not fit"),
    ]:
        groups = _with_parameter([1.0, wrong], torch.int32)
        with pytest.raises(ValueError, match=reason):
            torchfits.write(path, groups)
    with pytest.raises(ValueError, match="does not fit"):
        torchfits.write(path, _with_parameter([2.0**63], torch.int64))
    with pytest.raises(ValueError, match="does not fit"):
        wide = torch.tensor([1e300], dtype=torch.float64)
        torchfits.write(path, _with_parameter(wide, torch.float32))
    assert not list(tmp_path.iterdir())
    # With a scale, the nearest of its steps.
    torchfits.write(path, _with_parameter([1.5, 2.26], torch.int32, PSCAL1=0.25))
    assert torchfits.read(path).par("UU").tolist() == [1.5, 2.25]
    # Integers are exact, also those that float64 does not have.
    large = torch.tensor([2**62 + 1, -5])
    torchfits.write(path, _with_parameter(large, torch.int64), overwrite=True)
    data_start = 2880
    stored = np.fromfile(path, ">i8", offset=data_start, count=6).reshape(2, 3)
    assert stored[:, 0].tolist() == large.tolist()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_missing_parameters_of_floating_point_groups(tmp_path, dtype):
    path = str(tmp_path / "g.fits")
    values = torch.tensor([1.5, float("nan"), float("inf")], dtype=torch.float64)
    torchfits.write(path, _with_parameter(values, dtype))
    back = torchfits.read(path).par("UU").double()
    torch.testing.assert_close(back, values, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("kind", ["u1", "i2", "i4", "i8", "f4", "f8"])
@pytest.mark.parametrize(
    ("scale", "zero"), [(0.0002441406, 0.0), (0.1, 3.7), (3.0, 1e5), (1.0, 0.0)]
)
def test_groups_have_the_numbers_of_an_image(tmp_path, kind, scale, zero):
    """The product was rounded twice, so that a fifth of the numbers differed."""
    rng = np.random.default_rng(1)
    data = rng.integers(0, 250, (20, 200))
    data = (data if kind == "u1" else data * 99.0 - 10_000).astype(">" + kind)
    keys = {"BSCALE": scale, "BZERO": zero}
    if kind[0] != "f":
        keys["BLANK"] = int(data[3, 5])
    groups, image = tmp_path / "g.fits", tmp_path / "i.fits"
    nothing = np.zeros((20, 0), ">" + kind)
    groups.write_bytes(groups_file(nothing, data, [], **keys))
    bitpix = 8 * data.itemsize * (-1 if kind[0] == "f" else 1)
    cards = {"SIMPLE": True, "BITPIX": bitpix, "NAXIS": 2, "NAXIS1": 200, "NAXIS2": 20}
    cards = [_card(key, value) for key, value in {**cards, **keys}.items()]
    image.write_bytes(_hdu(cards, data.tobytes()))
    got, want = torchfits.read(str(groups)).data, torchfits.read(str(image))
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)
