"""``transform`` keeps wide integers exact.

The command cast every integer image to float32 before the transform, so an
identity AffineTransform on int32 [[16777217, -16777217], [3, -3]] wrote
[[16777216, -16777216], [3, -3]]. Integers wider than 16 bits go through
float64; 8- and 16-bit images stay float32, which holds them exactly.
"""

import pytest
import torch

import torchfits
from torchfits.cli.main import main


@pytest.mark.parametrize(
    "values, dtype, want_dtype",
    [
        ([[16777217, -16777217], [3, -3]], torch.int32, torch.float64),
        ([[2**40 + 1, -(2**40) - 1], [3, -3]], torch.int64, torch.float64),
        ([[0, 65535], [3, 32768]], torch.uint16, torch.float32),
    ],
)
def test_identity_affine_is_exact(tmp_path, values, dtype, want_dtype):
    src, out = str(tmp_path / "i.fits"), str(tmp_path / "o.fits")
    torchfits.write(src, torch.tensor(values, dtype=dtype))
    argv = ["transform", src, "-o", out, "--name", "AffineTransform:scale=1,offset=0"]
    assert main(argv) == 0
    got = torchfits.read(out)
    assert got.dtype == want_dtype
    assert got.tolist() == values
