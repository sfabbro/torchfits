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


def test_no_cutouts(image):
    for none in ([], np.empty((0, 2)), torch.empty(0, 2)):
        got = torchfits.read_cutouts(image, 0, none, SIZE)
        assert got.shape == (0, 24, 40) and got.dtype == torch.int16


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
