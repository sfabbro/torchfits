"""A pixel that lacks one of its bands has no colour."""

from __future__ import annotations

import pytest
import torch

from torchfits.transforms import lupton_rgb


@pytest.mark.parametrize("wrong", [float("nan"), float("inf"), -float("inf")])
def test_a_colour_needs_all_bands(wrong):
    """One NaN gave (0, NaN, 0): black, or two channels of three."""
    bands = torch.rand(3, 5, 7, generator=torch.Generator().manual_seed(2))
    whole = lupton_rgb(*bands)
    bands[1, 2, 3] = wrong
    found = lupton_rgb(*bands)
    assert found[2, 3].isnan().all()
    found[2, 3] = whole[2, 3]
    torch.testing.assert_close(found, whole)
