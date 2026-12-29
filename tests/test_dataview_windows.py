"""``hdu.data[...]`` has a quick way for the usual keys, which gives what the long one gives."""

from __future__ import annotations

import random

import pytest
import torch
from clock_ticks import wait_for_tick

import torchfits
from torchfits import FileChangedError

IMAGES = {
    "plane": torch.arange(63, dtype=torch.float32).reshape(9, 7),
    "cube": torch.arange(189, dtype=torch.int16).reshape(3, 9, 7),
    "spectrum": torch.arange(11, dtype=torch.float64),
    "unsigned": torch.arange(63).reshape(9, 7).to(torch.uint16),
}
KEYS = [
    0,
    -1,
    8,
    9,
    -10,
    True,
    1.0,
    None,
    ...,
    slice(None),
    slice(2, 5),
    slice(-3, None),
    slice(5, 2),
    slice(4, 100),
    slice(0, 4, 2),
    slice(None, None, -1),
    slice("a", None),
    (),
    (1,),
    (...,),
    (2, 3),
    (2, 7),
    (-1, -1),
    (slice(1, 4), 2),
    (slice(1, 4), slice(None, None, 1)),
    (slice(1, 4), slice(None, None, 3)),
    (0, 0, 0),
    (torch.tensor(1), 0),
    [0, 1],
]


def _answer(view, key):
    try:
        return view[key]
    except Exception as error:
        return type(error), str(error)


@pytest.mark.parametrize("compress", [None, "GZIP_2"])
@pytest.mark.parametrize("name", IMAGES)
def test_the_quick_way_gives_what_the_long_one_gives(tmp_path, name, compress):
    path = str(tmp_path / "image.fits")
    torchfits.write(path, IMAGES[name], compress=compress)
    with torchfits.open(path) as quick, torchfits.open(path) as long:
        hdu = 1 if compress else 0
        view, wanted = quick[hdu].data, long[hdu].data
        wanted._is_first = False
        for _ in range(2):  # only the second time, somebody has read the image before
            for key in random.sample(KEYS, len(KEYS)):
                got, want = _answer(view, key), _answer(wanted, key)
                if isinstance(want, torch.Tensor):
                    assert got.dtype == want.dtype == view.dtype, key
                    assert torch.equal(got, want), key
                else:
                    assert got == want, key


def _rewrite(path, data):
    """Write another image over a file, as another program does it."""
    other = path.with_name("other.fits")
    torchfits.write(str(other), data, overwrite=True)
    wait_for_tick(path)
    path.write_bytes(other.read_bytes())


@pytest.mark.parametrize("is_read", [False, True])
def test_a_view_belongs_to_the_header_in_the_list(tmp_path, is_read):
    path = tmp_path / "image.fits"
    torchfits.write(str(path), torch.zeros(4, 5))
    with torchfits.open(str(path)) as hdul:
        if is_read:
            assert hdul[0].data[1].tolist() == [[0.0] * 5]
        # The same header, so these are the pixels of this HDU now.
        _rewrite(path, torch.ones(4, 5))
        for _ in range(3):
            assert hdul[0].data[1].tolist() == [[1.0] * 5]
        view = hdul[0].data
        assert (view.shape, view.dtype) == ((4, 5), torch.float32)
        # Another header, which the list does not have.
        _rewrite(path, torch.ones(5, 4))
        for _ in range(3):
            with pytest.raises(FileChangedError):
                view[1]
        assert (view.shape, view.dtype) == ((4, 5), torch.float32)
    with torchfits.open(str(path)) as hdul:
        _rewrite(path, torch.ones(4, 4))
        for _ in range(3):
            with pytest.raises(FileChangedError):
                hdul[0].data[1]


def test_shape_and_dtype_follow_the_header_until_it_is_closed(tmp_path):
    path = str(tmp_path / "image.fits")
    torchfits.write(path, torch.zeros(4, 5, dtype=torch.int16))
    hdul = torchfits.open(path)
    view = hdul[0].data
    assert (view.shape, view.dtype) == ((4, 5), torch.int16)
    hdul[0].header["BZERO"] = 32768
    assert (view.shape, view.dtype) == ((4, 5), torch.uint16)
    hdul.close()
    for ask in (lambda: view.shape, lambda: view.dtype, lambda: view[0]):
        with pytest.raises(RuntimeError, match="closed"):
            ask()
    # Who writes the file again takes the image away from the lists that have it.
    hdul = torchfits.open(path)
    view = hdul[0].data
    assert (view.shape, view[0].shape) == ((4, 5), (1, 5))
    torchfits.write(path, torch.zeros(2, 2), overwrite=True)
    for ask in (lambda: view.shape, lambda: view.dtype, lambda: view[0]):
        with pytest.raises(RuntimeError, match="open it again"):
            ask()


def test_the_columns_of_a_table_follow_its_header(tmp_path):
    path = str(tmp_path / "table.fits")
    torchfits.write(path, {"A": torch.arange(3), "B": torch.arange(3.0)})
    with torchfits.open(path) as hdul:
        table = hdul[1]
        for _ in range(2):
            names = table.columns
            assert names == ["A", "B"]
            names.append("mine")  # each caller has a list of its own
        table.header["TTYPE2"] = "C"
        assert table.columns == ["A", "C"]
        table.header["TTYPE1"] = "D"
        assert table.columns == ["D", "C"]
        table.header = torchfits.Header({"TFIELDS": 1, "TTYPE1": "E"})
        assert table.columns == ["E"]
        table.header = torchfits.Header()
        assert table.columns == []
