import pytest
import torch
from unittest import mock

from torchfits import io


@pytest.fixture
def mock_cpp():
    with mock.patch("torchfits.io.cpp") as m_cpp:
        # Set default return values for the mock methods
        m_cpp.read_full.return_value = torch.zeros((10, 10))
        m_cpp.read_hdus_batch.return_value = [
            torch.zeros((10, 10)),
            torch.zeros((10, 10)),
        ]
        m_cpp.read_images_batch.return_value = [
            torch.zeros((10, 10)),
            torch.zeros((10, 10)),
        ]
        yield m_cpp


class TestIORead:
    """Test the low-level torchfits.io.read function directly with mocked cpp."""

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
            ValueError, match="Batch read requires a single integer HDU"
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

    def test_read_basic(self, mock_cpp):
        """One image is one native read."""
        io.read("file.fits", hdu=0, scale_on_device=False)
        mock_cpp.read_full.assert_called_once_with("file.fits", 0, raw=False)

    @pytest.mark.parametrize("mmap", ["auto", True, False])
    def test_read_batch_paths(self, mock_cpp, mmap):
        """A list of paths is one native read."""
        io.read(["file1.fits", "file2.fits"], hdu=0, mmap=mmap)
        mock_cpp.read_images_batch.assert_called_once_with(
            ["file1.fits", "file2.fits"], 0
        )

    @pytest.mark.parametrize("mmap", ["auto", True, False])
    def test_read_batch_hdus(self, mock_cpp, mmap):
        """Several HDUs of one path are one native read, which opens it once."""
        io.read("file.fits", hdu=[0, 1], mmap=mmap)
        mock_cpp.read_hdus_batch.assert_called_once_with("file.fits", [0, 1])

    def test_read_fp16(self, mock_cpp):
        """Test fp16 conversion."""
        res = io.read("file.fits", hdu=0, fp16=True, scale_on_device=False)
        assert res.dtype == torch.float16

    def test_read_bf16(self, mock_cpp):
        """Test bf16 conversion."""
        res = io.read("file.fits", hdu=0, bf16=True, scale_on_device=False)
        assert res.dtype == torch.bfloat16

    def test_read_scale_on_device(self, mock_cpp):
        """The native read applies the scale, also with scale_on_device."""
        mock_cpp.read_full.return_value = torch.full((10, 10), 3.0)
        res = io.read("file.fits", hdu=0, scale_on_device=True, raw_scale=False)
        mock_cpp.read_full.assert_called_once_with("file.fits", 0, raw=False)
        assert res.dtype == torch.float32
        assert torch.all(res == 3.0)

    @pytest.mark.parametrize("raw_scale", [True, False])
    @pytest.mark.parametrize("use_cache", [True, False])
    @pytest.mark.parametrize("mmap", ["auto", True, False])
    def test_read_raw_scale(self, mock_cpp, raw_scale, use_cache, mmap):
        """raw_scale asks for the stored numbers, whatever else is set."""
        io.read("file.fits", hdu=0, use_cache=use_cache, raw_scale=raw_scale, mmap=mmap)
        mock_cpp.read_full.assert_called_once_with("file.fits", 0, raw=raw_scale)

    # No device-placement test here: with ``cpp`` mocked, ``to_device`` is the
    # only thing a device= test could reach, and it needs a real device.
