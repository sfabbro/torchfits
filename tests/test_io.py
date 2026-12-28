from contextlib import contextmanager
from unittest import mock

import pytest
import torch
from torchfits import _native

import torchfits
from torchfits import io

STORED = [[-4, 0, 2], [3, 100, 7]]
VALUES = [[8.0, 10.0, 11.0], [11.5, 60.0, 13.5]]


@pytest.fixture
def scaled(tmp_path):
    """BSCALE and BZERO turn the stored numbers into the values."""
    path = str(tmp_path / "scaled.fits")
    scale = {"BSCALE": 0.5, "BZERO": 10.0}
    first = {"data": torch.tensor(STORED, dtype=torch.int16), "header": scale}
    torchfits.write(path, [first, torch.tensor([7, 8, 9], dtype=torch.int32)])
    return path


@contextmanager
def count(name):
    """The arguments of all calls of a native function."""
    calls = []
    function = getattr(_native, name)

    def spy(*args):
        calls.append(args)
        return function(*args)

    with mock.patch.object(_native, name, spy):
        yield calls


class TestIORead:
    """What torchfits.io.read refuses, and what it does with its options."""

    def test_read_empty_path(self):
        """Test read with empty path raises ValueError."""
        with pytest.raises(ValueError, match="Path must be a non-empty string"):
            io.read("")

    def test_read_invalid_path_type(self):
        """Test read with invalid path type raises ValueError."""
        with pytest.raises(
            ValueError, match="Path must be a string or list of strings"
        ):
            io.read(123)

    def test_read_batch_path_invalid_element_type(self):
        """Test read with batch paths containing invalid types raises ValueError."""
        with pytest.raises(
            ValueError, match="Path must be a string or list of strings"
        ):
            io.read(["file1.fits", 123], hdu=0)

    def test_read_batch_path_invalid_hdu(self):
        """Test read with batch paths and invalid hdu raises ValueError."""
        with pytest.raises(
            ValueError, match="many files are read with one HDU, and not with several"
        ):
            io.read(["file1.fits", "file2.fits"], hdu=[0, 1])

    def test_read_invalid_hdu_type(self):
        """A negative hdu is refused before the (missing) file is opened."""
        with pytest.raises(ValueError, match="HDU index must be non-negative"):
            io.read("file.fits", hdu=-1)

    def test_read_invalid_device(self):
        """Test read with invalid device raises ValueError."""
        with pytest.raises(
            ValueError, match="device must be 'cpu', 'cuda', 'cuda:N', 'mps' or 'mps:N'"
        ):
            io.read("file.fits", device="invalid_device")

    @pytest.mark.parametrize("mmap", ["auto", True, False])
    def test_read_batch_paths(self, scaled, mmap):
        """A list of paths is one native read."""
        with count("read_images") as calls:
            images = io.read([scaled, scaled], hdu=0, mmap=mmap)
        assert calls == [([scaled, scaled], 0)]
        assert [image.tolist() for image in images] == [VALUES, VALUES]

    @pytest.mark.parametrize("mmap", ["auto", True, False])
    def test_read_batch_hdus(self, scaled, mmap):
        """Several HDUs of one path are one native read, which opens it once."""
        with count("read_hdus") as calls:
            images = io.read(scaled, hdu=[1, 0], mmap=mmap)
        assert calls == [(scaled, [1, 0])]
        assert [image.tolist() for image in images] == [[7, 8, 9], VALUES]

    @pytest.mark.parametrize("scale_on_device", [True, False])
    @pytest.mark.parametrize(
        ("option", "dtype"),
        [("fp16", torch.float16), ("bf16", torch.bfloat16), (None, torch.float32)],
    )
    def test_read_scaled(self, scaled, option, dtype, scale_on_device):
        options = {option: True} if option else {}
        image = io.read(scaled, scale_on_device=scale_on_device, **options)
        assert image.dtype == dtype
        assert image.tolist() == VALUES

    @pytest.mark.parametrize("use_cache", [True, False])
    @pytest.mark.parametrize("mmap", ["auto", True, False])
    def test_read_raw_scale(self, scaled, use_cache, mmap):
        """raw_scale asks for the stored numbers, whatever else is set."""
        raw = io.read(scaled, use_cache=use_cache, raw_scale=True, mmap=mmap)
        assert raw.dtype == torch.int16
        assert raw.tolist() == STORED
        image = io.read(scaled, use_cache=use_cache, raw_scale=False, mmap=mmap)
        assert image.tolist() == VALUES
