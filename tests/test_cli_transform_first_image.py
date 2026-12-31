"""``torchfits transform`` takes the first image of a file."""

import pytest
import torch

import torchfits
from torchfits.cli.main import main

PIXELS = torch.arange(20, dtype=torch.float32).reshape(4, 5) + 1


def test_transform_takes_the_first_image(tmp_path, capsys):
    """It took HDU 0, which a compressed file has nothing in, and wrote no pixels."""
    path, out = str(tmp_path / "image.fits.fz"), str(tmp_path / "out.fits")
    torchfits.write_tensor(path, PIXELS, compress="GZIP_1")
    command = ["transform", "--name", "SqrtStretch", path, out]
    for more in ([], ["-e", "1"]):
        assert main([*command, *more]) == 0
        torch.testing.assert_close(torchfits.read_tensor(out), PIXELS.sqrt())
    assert main([*command, "-e", "0"]) == 3
    assert "no pixels in HDU 0; name an image with -e" in capsys.readouterr().err
    # The file from before is still there.
    torch.testing.assert_close(torchfits.read_tensor(out), PIXELS.sqrt())


@pytest.mark.parametrize("more", [[], ["-e", "0"]])
def test_an_image_without_pixels_is_an_error(tmp_path, more):
    path, out = tmp_path / "empty.fits", tmp_path / "out.fits"
    torchfits.write_tensor(str(path), torch.zeros(0))
    command = ["transform", "--name", "SqrtStretch", str(path), str(out), *more]
    assert main(command) == 3
    assert not out.exists()
