"""``read_subset`` and a subset reader return the same pixels.

For every stored type and FITS integer convention, in the primary HDU and in
an extension, for windows inside the image, full-width windows, windows
clamped at the edges, single pixels, and rows that are far apart or many.
"""

import numpy as np
import pytest
import torch

import torchfits

DTYPES = [
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.uint16,
    torch.int32,
    torch.uint32,
    torch.int64,
    torch.float32,
    torch.float64,
]
SHAPE = (23, 37)
BOXES = [
    (0, 0, 37, 23),  # the whole image
    (3, 4, 20, 17),
    (0, 5, 37, 9),  # full-width rows
    (30, 20, 50, 40),  # clamped at the far corner
    (-5, -5, 3, 3),  # clamped at the origin
    (36, 22, 37, 23),  # the last pixel
]


def _image(dtype: torch.dtype) -> torch.Tensor:
    rng = np.random.default_rng(7)
    if dtype.is_floating_point:
        return torch.from_numpy(rng.standard_normal(SHAPE)).to(dtype)
    info = torch.iinfo(dtype)
    values = rng.integers(info.min, info.max, size=SHAPE, dtype=np.int64, endpoint=True)
    return torch.from_numpy(values).to(dtype)


@pytest.mark.parametrize("hdu", [0, 1])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_read_subset_matches_the_subset_reader(tmp_path, dtype, hdu):
    data = _image(dtype)
    path = str(tmp_path / "image.fits")
    torchfits.write(path, data if hdu == 0 else [torch.zeros(0), data])
    with torchfits.open_subset_reader(path, hdu=hdu) as reader:
        for box in BOXES:
            x1, y1, x2, y2 = box
            got = torchfits.read_subset(path, hdu, *box)
            assert got.dtype == dtype
            torch.testing.assert_close(got, reader(*box), rtol=0, atol=0)
            want = data[max(y1, 0) : min(y2, SHAPE[0]), max(x1, 0) : min(x2, SHAPE[1])]
            torch.testing.assert_close(got, want, rtol=0, atol=0)


def _scaled_float_fits(path, raw: np.ndarray) -> None:
    """A float image with BSCALE/BZERO, written card by card (torchfits.write
    would store the scaled values)."""
    bitpix = -32 if raw.dtype == np.float32 else -64
    cards = [
        ("SIMPLE", "T"),
        ("BITPIX", str(bitpix)),
        ("NAXIS", "2"),
        ("NAXIS1", str(raw.shape[1])),
        ("NAXIS2", str(raw.shape[0])),
        ("BSCALE", "2.5"),
        ("BZERO", "-3.0"),
    ]
    head = "".join(f"{k:<8}= {v:>20}".ljust(80) for k, v in cards) + "END".ljust(80)
    head_bytes = head.encode("ascii")
    head_bytes += b" " * (-len(head_bytes) % 2880)
    body = raw.astype(raw.dtype.newbyteorder(">")).tobytes()
    body += b"\0" * (-len(body) % 2880)
    path.write_bytes(head_bytes + body)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=str)
def test_cutouts_of_scaled_float_images_apply_the_scale(tmp_path, dtype):
    """read_subset and a subset reader apply BSCALE/BZERO to a float image, as
    read() does. Both returned the raw values in 1.3.3."""
    raw = _image(torch.float64).numpy().astype(dtype)
    path = tmp_path / "scaled.fits"
    _scaled_float_fits(path, raw)
    want = torch.from_numpy((raw.astype(np.float64) * 2.5 - 3.0).astype(dtype))
    torch.testing.assert_close(torchfits.read(str(path)), want, rtol=0, atol=0)
    with torchfits.open_subset_reader(str(path), hdu=0) as reader:
        for box in BOXES:
            x1, y1, x2, y2 = box
            part = want[max(y1, 0) : min(y2, SHAPE[0]), max(x1, 0) : min(x2, SHAPE[1])]
            got = torchfits.read_subset(str(path), 0, *box)
            assert got.dtype == want.dtype
            torch.testing.assert_close(got, part, rtol=0, atol=0)
            torch.testing.assert_close(reader(*box), part, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("shape", "boxes"),
    [
        # Rows of 320000 bytes, of which a window needs 32.
        ((6, 40000), [(100, 1, 104, 5), (39990, 0, 40000, 6), (0, 2, 40000, 4)]),
        ((5000, 16), [(2, 0, 5, 5000), (0, 13, 16, 4999), (15, 1, 16, 4097)]),
    ],
    ids=["wide", "tall"],
)
def test_rows_far_apart_and_many_rows(tmp_path, shape, boxes):
    data = torch.from_numpy(np.random.default_rng(11).standard_normal(shape))
    path = str(tmp_path / "image.fits")
    torchfits.write(path, data)
    with torchfits.open_subset_reader(path) as reader:
        for box in boxes:
            x1, y1, x2, y2 = box
            for got in (torchfits.read_subset(path, 0, *box), reader(*box)):
                assert torch.equal(got, data[y1:y2, x1:x2])
