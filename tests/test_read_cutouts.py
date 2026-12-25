"""``read_cutouts`` returns what a loop over ``read_subset`` returns."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

CORNERS = [(3, 5), (0, 0), (60, 40), (31, 17), (30, 18), (3, 5)]
SIZE = (24, 40)


def _pixels(dtype: torch.dtype, shape: tuple[int, ...] = (64, 100)) -> torch.Tensor:
    values = np.random.default_rng(7).integers(0, 200, shape)
    return torch.from_numpy(values).to(dtype)


def _loop(read, corners=CORNERS, size=SIZE) -> torch.Tensor:
    height, width = size
    return torch.stack([read(x, y, x + width, y + height) for x, y in corners])


def _same(got: torch.Tensor, want: torch.Tensor) -> None:
    assert got.dtype == want.dtype
    assert torch.equal(got, want)


@pytest.fixture
def image(tmp_path):
    path = str(tmp_path / "image.fits")
    torchfits.write(path, _pixels(torch.int16))
    return path


@pytest.mark.parametrize("compress", [None, "RICE_1", "GZIP_2", "HCOMPRESS_1"])
@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.int16, torch.uint16, torch.int32, torch.float32]
)
def test_cutouts_are_those_of_a_loop(tmp_path, compress, dtype):
    path = str(tmp_path / "image.fits")
    torchfits.write(path, _pixels(dtype), compress=compress)
    hdu = 1 if compress else 0
    want = _loop(lambda *box: torchfits.read_subset(path, hdu, *box))
    assert want.shape == (6, 24, 40)
    for corners in (CORNERS, np.array(CORNERS), torch.tensor(CORNERS)):
        _same(torchfits.read_cutouts(path, hdu, corners, SIZE), want)
    _same(torchfits.read_cutouts(path, hdu, CORNERS, SIZE, threads=1), want)
    with torchfits.open_subset_reader(path, hdu) as reader:
        _same(reader.read_cutouts(CORNERS, SIZE), want)
        _same(reader.read_cutouts(CORNERS[:1], 9), want[:1, :9, :9])


def test_scaled_integers_and_blanks(tmp_path):
    path = str(tmp_path / "image.fits")
    torchfits.write(
        path, _pixels(torch.int16), header={"BSCALE": 0.5, "BZERO": 3.0, "BLANK": 7}
    )
    want = _loop(lambda *box: torchfits.read_subset(path, 0, *box))
    assert want.dtype == torch.float32
    got = torchfits.read_cutouts(path, 0, CORNERS, SIZE)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@pytest.mark.parametrize("compress", [None, "RICE_1"])
def test_all_planes_of_a_cube_are_read(tmp_path, compress):
    path = str(tmp_path / "cube.fits")
    cube = _pixels(torch.int16, (3, 64, 100))
    torchfits.write(path, cube, compress=compress)
    hdu = 1 if compress else 0
    got = torchfits.read_cutouts(path, hdu, CORNERS, SIZE)
    assert got.shape == (6, 3, 24, 40)
    _same(got, torch.stack([cube[:, y : y + 24, x : x + 40] for x, y in CORNERS]))


def test_an_hdu_by_name(tmp_path):
    path = str(tmp_path / "image.fits")
    pixels = _pixels(torch.float32)
    torchfits.write(path, _pixels(torch.int16))
    torchfits.insert_hdu(path, pixels, header={"EXTNAME": "SCI"})
    _same(
        torchfits.read_cutouts(path, "SCI", CORNERS, SIZE),
        _loop(lambda x1, y1, x2, y2: pixels[y1:y2, x1:x2]),
    )


@pytest.mark.parametrize("fill", [None, 0])
@pytest.mark.parametrize("size", [SIZE, (200, 300)])
def test_no_cutouts(image, size, fill):
    for none in ([], np.empty((0, 2)), torch.empty(0, 2)):
        got = torchfits.read_cutouts(image, 0, none, size, fill=fill)
        assert got.shape == (0, *size) and got.dtype == torch.int16
        out = torch.empty(0, *size)
        assert torchfits.read_cutouts(image, 0, none, size, fill=fill, out=out) is out


def test_corners_of_any_type(image):
    want = torchfits.read_cutouts(image, 0, CORNERS, SIZE)
    array = np.array(CORNERS)
    for dtype in (">i8", ">i4", ">f8", "u2", "f4"):
        corners = array.astype(dtype)
        _same(torchfits.read_cutouts(image, 0, corners, SIZE), want)
    _same(torchfits.read_cutouts(image, 0, array[::-1], SIZE), want.flip(0))
    _same(torchfits.read_cutouts(image, 0, array.astype("f4")[::2], SIZE), want[::2])
    _same(torchfits.read_cutouts(image, 0, torch.tensor(CORNERS).float(), SIZE), want)
    for bad in (float("nan"), float("inf"), -float("inf")):
        for corners in (np.array([(3, bad)]), torch.tensor([(3, bad)])):
            with pytest.raises(ValueError, match="corners must be finite"):
                torchfits.read_cutouts(image, 0, corners, SIZE, fill=0)


def test_sizes_of_any_type(image):
    want = torchfits.read_cutouts(image, 0, CORNERS, 24)
    for size in (np.int64(24), torch.tensor(24), [24, 24], np.array([24, 24])):
        _same(torchfits.read_cutouts(image, 0, CORNERS, size), want)
    for size in (24.0, (24.5, 24), "24", None, (24,), (24, 24, 24)):
        with pytest.raises((TypeError, ValueError), match="size must be"):
            torchfits.read_cutouts(image, 0, CORNERS, size)


def test_into_a_tensor_of_the_caller(image):
    want = torchfits.read_cutouts(image, 0, CORNERS, SIZE)
    for dtype in (torch.int16, torch.int32, torch.float32, torch.float64):
        out = torch.full((6, 24, 40), 9, dtype=dtype)
        assert torchfits.read_cutouts(image, 0, CORNERS, SIZE, out=out) is out
        _same(out, want.to(dtype))
    # Neither every other row nor memory in another order can be read into.
    spaced = torch.full((6, 48, 40), 9, dtype=torch.int16)
    torchfits.read_cutouts(image, 0, CORNERS, SIZE, out=spaced[:, ::2])
    assert torch.equal(spaced[:, ::2], want) and bool((spaced[:, 1::2] == 9).all())
    turned = torch.empty((6, 40, 24), dtype=torch.int16)
    torchfits.read_cutouts(image, 0, CORNERS, SIZE, out=turned.mT)
    assert torch.equal(turned.mT, want)
    for shape in ((5, 24, 40), (6, 40, 24), (6, 1, 24, 40)):
        for dtype in (torch.int16, torch.float32):
            with pytest.raises(ValueError, match="out has the shape"):
                torchfits.read_cutouts(
                    image, 0, CORNERS, SIZE, out=torch.empty(shape, dtype=dtype)
                )


@pytest.mark.parametrize("size", [(24, 40), (70, 40), (24, 130), (70, 130)])
def test_what_is_outside_can_be_filled(image, size):
    pixels, (height, width) = _pixels(torch.int16), size
    corners = [(0, 0), (-5, -7), (90, 60), (99, 63), (100, 0), (0, 64), (-900, 900)]
    if size == SIZE:
        corners += [(60, 40), (61, 40), (60, 41)]
    large = torch.full((3064, 3100), -1, dtype=torch.int16)
    large[1500:1564, 1500:1600] = pixels
    want = torch.stack(
        [
            large[1500 + y : 1500 + y + height, 1500 + x : 1500 + x + width]
            for x, y in corners
        ]
    )
    _same(torchfits.read_cutouts(image, 0, corners, size, fill=-1), want)
    out = torch.empty(want.shape, dtype=torch.float32)
    got = torchfits.read_cutouts(image, 0, corners, size, fill=float("nan"), out=out)
    assert got is out
    is_outside = want == -1
    assert bool(out[is_outside].isnan().all())
    assert torch.equal(out[~is_outside], want[~is_outside].float())
    with torchfits.open_subset_reader(image) as reader:
        _same(reader.read_cutouts(corners, size, fill=-1), want)


def test_what_can_fill(image, tmp_path):
    floats = str(tmp_path / "floats.fits")
    torchfits.write(floats, _pixels(torch.float32))
    for path in (image, floats):
        want = torchfits.read_cutouts(path, 0, [(99, 0)], 4, fill=2)
        for fill in (2.0, np.float32(2), np.int16(2), np.array(2), torch.tensor(2.0)):
            _same(torchfits.read_cutouts(path, 0, [(99, 0)], 4, fill=fill), want)
    unsigned = str(tmp_path / "unsigned.fits")
    torchfits.write(unsigned, _pixels(torch.uint64))
    got = torchfits.read_cutouts(unsigned, 0, [(99, 0)], 2, fill=2**64 - 1)
    assert got[0, 0].tolist()[1] == 2**64 - 1

    # Whether a value fits does not depend on where the cutouts are.
    for corner in ((99, 0), (0, 0)):
        for path, fill in (
            (image, float("nan")),
            (image, float("inf")),
            (image, 0.5),
            (image, 40000),
            (floats, 1e300),
            (floats, 10**400),
        ):
            with pytest.raises(ValueError, match="does not fit into"):
                torchfits.read_cutouts(path, 0, [corner], 4, fill=fill)
        for fill in ("0", [1, 2], 1j, np.array([1, 2])):
            with pytest.raises(TypeError, match="fill must be a number"):
                torchfits.read_cutouts(image, 0, [corner], 4, fill=fill)


def test_fill_changes_no_error_of_the_image(tmp_path):
    line = str(tmp_path / "line.fits")
    torchfits.write(line, torch.zeros(100))
    table = str(tmp_path / "table.fits")
    torchfits.table.write(table, {"X": np.arange(4)})
    for path, hdu in ((line, 0), (table, 0), (table, 1)):
        errors = []
        for fill in (None, 0):
            with pytest.raises((RuntimeError, ValueError)) as error:
                torchfits.read_cutouts(path, hdu, [(0, 0)], 4, fill=fill)
            errors.append((error.type, str(error.value)))
        assert errors[0] == errors[1]


def test_out_has_to_be_a_tensor(image):
    for out in (np.zeros((6, 24, 40), np.int16), [1, 2]):
        with pytest.raises(TypeError, match="out must be a torch.Tensor"):
            torchfits.read_cutouts(image, 0, CORNERS, SIZE, out=out)


def test_autograd_notices_that_out_was_written(tmp_path):
    path = str(tmp_path / "image.fits")
    torchfits.write(path, _pixels(torch.float32))
    out = torch.empty(6, 24, 40)
    weight = torch.ones(1, requires_grad=True)
    torchfits.read_cutouts(path, 0, CORNERS, SIZE, out=out)
    loss = (weight * out).sum()
    torchfits.read_cutouts(path, 0, CORNERS[::-1], SIZE, out=out)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
    with torch.inference_mode():
        out = torch.empty(6, 24, 40)
        torchfits.read_cutouts(path, 0, CORNERS, SIZE, out=out)


def test_mistakes(image, tmp_path):
    with pytest.raises(ValueError, match="cutout 1 .* at x = 61, y = 0 "):
        torchfits.read_cutouts(image, 0, [(60, 0), (61, 0)], SIZE)
    for corner in ((-1, 0), (0, -1), (0, 41), (2**62, 0), (-(2**63), 0)):
        with pytest.raises(ValueError, match="cutout 0 "):
            torchfits.read_cutouts(image, 0, [corner], SIZE)
    with pytest.raises(ValueError, match="does not fit into the torch.int16"):
        torchfits.read_cutouts(image, 0, [(99, 0)], 4, fill=float("nan"))
    for corners in ([1, 2], [(1, 2, 3)], [[[1, 2]]]):
        with pytest.raises(ValueError, match="corners must be n pairs"):
            torchfits.read_cutouts(image, 0, corners, SIZE)
    for size in (0, (4, 0), (-1, 4)):
        with pytest.raises(ValueError, match="size must be positive"):
            torchfits.read_cutouts(image, 0, CORNERS, size)
    with pytest.raises(IndexError):
        torchfits.read_cutouts(image, 5, CORNERS, SIZE)
    with pytest.raises(FileNotFoundError):
        torchfits.read_cutouts(str(tmp_path / "none.fits"), 0, CORNERS, SIZE)
    table = str(tmp_path / "table.fits")
    torchfits.table.write(table, {"X": np.arange(4)})
    with pytest.raises((ValueError, RuntimeError)):
        torchfits.read_cutouts(table, 1, CORNERS, SIZE)
