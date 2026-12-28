"""Cutouts through `torchfits._native`, which looks at the objects of Python itself."""

import gzip
import time
from pathlib import Path

import pytest

native = pytest.importorskip("torchfits._native")
torch = pytest.importorskip("torch")

CORNERS = [(3, 5), (0, 0), (30, 20), (3, 5)]


@pytest.fixture(scope="module")
def pixels():
    return torch.arange(30 * 40, dtype=torch.int16).reshape(30, 40)


def file_of(pixels):
    """The bytes of a FITS file with an image of 16-bit integers."""
    height, width = pixels.shape
    texts = ["SIMPLE  = T", "BITPIX  = 16", "NAXIS   = 2", f"NAXIS1  = {width}", f"NAXIS2  = {height}", "END"]
    header = "".join(f"{text:80}" for text in texts).ljust(2880).encode()
    big = pixels.reshape(-1, 1).view(torch.uint8).flip(1).flatten()
    return (header + bytes(big.tolist())).ljust(3 * 2880, b"\0")


@pytest.fixture(scope="module")
def path(tmp_path_factory, pixels):
    path = tmp_path_factory.mktemp("cutouts") / "image.fits"
    path.write_bytes(file_of(pixels))
    return str(path)


def expected(pixels, height, width):
    return torch.stack([pixels[y : y + height, x : x + width] for x, y in CORNERS])


@pytest.mark.parametrize("give", [list, torch.tensor], ids=["list", "tensor"])
def test_corners_are_a_list_or_a_tensor(path, pixels, give):
    want = expected(pixels, 9, 10)
    assert torch.equal(native.read_cutouts(path, 0, give(CORNERS), 10, 9), want)
    reader = native.ImageReader(path, 0)
    assert torch.equal(reader.read_cutouts(give(CORNERS), 10, 9), want)
    out = torch.zeros(want.shape)
    assert native.read_cutouts(path, 0, give(CORNERS), 10, 9, out) is None
    assert torch.equal(out, want.float())


def test_pixels_are_not_cast_into_out_and_do_not_go_past_it_in_silence(path, pixels):
    want = expected(pixels, 9, 10)
    out = torch.zeros(want.shape, dtype=torch.int64)
    assert torch.equal(native.read_cutouts(path, 0, CORNERS, 10, 9, out), want)
    assert not out.any()
    with pytest.raises(ValueError, match="out has the shape"):
        native.read_cutouts(path, 0, CORNERS, 10, 9, out[:2])
    for read in (
        native.read_cutouts,
        lambda path, hdu, *rest, **more: native.ImageReader(path, hdu).read_cutouts(*rest, **more),
    ):
        with pytest.raises(ValueError, match="not both"):
            read(path, 0, CORNERS, 10, 9, out.short(), device="cuda")


@pytest.mark.parametrize("corners", [[(1, 2, 3)], [(1.5, 2)], [("1", "2")], ["12"], 5, None])
def test_other_corners_are_errors(path, corners):
    with pytest.raises((TypeError, ValueError)):
        native.read_cutouts(path, 0, corners, 4, 4)


def test_the_quick_way_gives_the_same(path, pixels):
    for name, hdu, size in (path, 0, 10), (Path(path), 0, (9, 10)), (path, 0, (10, 10)):
        for threads in (), (None,), (0,), (2,):
            height, width = (size, size) if size == 10 else size
            assert torch.equal(native.cut_if_there(name, hdu, CORNERS, size, *threads), expected(pixels, height, width))


@pytest.mark.parametrize(
    "change",
    [
        {"filename": b"image.fits"},
        {"filename": "not there.fits"},
        {"filename": None},
        {"hdu": 1},
        {"hdu": -1},
        {"hdu": True},
        {"hdu": None},
        {"hdu": 0.0},
        {"corners": []},
        {"corners": tuple(CORNERS)},
        {"corners": [[1, 2]]},
        {"corners": [(1, 2, 3)]},
        {"corners": [(1.0, 2)]},
        {"corners": [(True, 2)]},
        {"corners": [(31, 0)]},
        {"corners": [(0, -1)]},
        {"corners": [(2**70, 0)]},
        {"corners": torch.tensor(CORNERS)},
        {"corners": None},
        {"size": 0},
        {"size": -1},
        {"size": 31},
        {"size": (10, 0)},
        {"size": (9, 10, 11)},
        {"size": [9, 10]},
        {"size": 9.0},
        {"size": 2**70},
        {"threads": -1},
        {"threads": 1.5},
        {"threads": "2"},
    ],
    ids=str,
)
def test_the_quick_way_leaves_what_is_unusual_to_others(path, change):
    asked = {"filename": path, "hdu": 0, "corners": CORNERS, "size": 10, "threads": 1}
    assert native.cut_if_there(**asked) is not None
    assert native.cut_if_there(**{**asked, **change}) is None


@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_2", "HCOMPRESS_1"])
def test_many_cutouts_one_by_one(tmp_path, codec):
    """At first they come from the file, and later from the page cache, or from tiles that are unpacked already."""
    fitsio, path = pytest.importorskip("fitsio"), tmp_path / "image.fits"
    tile = (16, 700) if codec == "HCOMPRESS_1" else (1, 700)

    def write(seed):
        random = torch.Generator().manual_seed(seed)
        pixels = (torch.randn(500, 700, generator=random) * 40 + 1000).to(torch.int16)
        fitsio.write(tmp_path / "new.fits", pixels.numpy(), compress=codec, tile_dims=tile, clobber=True)
        path.write_bytes((tmp_path / "new.fits").read_bytes())
        return pixels

    pixels = write(0)
    reader = native.ImageReader(str(path), 1)
    for i in range(300):
        x, y, width, height = i * 131 % 600, i * 67 % 400, 1 + i % 90, 1 + i * 7 % 90
        assert torch.equal(reader.read(x, y, x + width, y + height), pixels[y : y + height, x : x + width]), i
    if codec == "RICE_1" and Path("/proc/self/maps").exists():
        assert str(path) in Path("/proc/self/maps").read_text()
    time.sleep(0.02)
    pixels = write(1)
    assert torch.equal(reader.read(5, 10, 300, 400), pixels[10:400, 5:300])


@pytest.mark.parametrize("pack", [bytes, gzip.compress], ids=["plain", "gzip"])
def test_an_open_image_sees_every_change(tmp_path, pixels, pack):
    """Nobody asks the system before a cutout whether the file has changed, but only once, when it is done."""
    path = tmp_path / "image.fits"

    def write(pixels):
        time.sleep(0.02)  # the clock of a file system moves on in steps
        path.write_bytes(pack(file_of(pixels)))

    write(pixels)
    reader = native.ImageReader(str(path), 0)
    for now in pixels, pixels + 1, torch.cat([pixels, pixels[:5]]), pixels[:20]:
        write(now)
        for _ in range(3):  # at first from the file, and then from the page cache
            assert torch.equal(reader.read(3, 5, 13, 14), now[5:14, 3:13])
            assert torch.equal(reader.read(3, 28, 13, 50), now[28:, 3:13])
            assert torch.equal(
                reader.read_cutouts([(3, 5), (0, 0)], 10, 9), torch.stack([now[5:14, 3:13], now[:9, :10]])
            )
    # An image can have more rows than before, where there were none.
    assert reader.read(0, 25, 40, 30).shape == (0, 40)
    write(pixels)
    assert torch.equal(reader.read(0, 25, 40, 30), pixels[25:])
    time.sleep(0.02)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 4])
    for _ in range(2):
        with pytest.raises((OSError, RuntimeError), match="truncated or changed"):
            reader.read(3, 5, 13, 14)
    write(pixels)
    assert torch.equal(reader.read(3, 5, 13, 14), pixels[5:14, 3:13])
