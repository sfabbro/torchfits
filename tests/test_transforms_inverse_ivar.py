"""``inverse()`` of a stretch with ``propagate_ivar=True`` gives the weights back."""

from __future__ import annotations

import pytest
import torch

import torchfits.transforms as transforms


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("name, a", [("Arcsinh", 0.1), ("Log", 0.5), ("Sqrt", None)])
def test_the_inverse_gives_the_ivar_back(name, a, dtype):
    """They stayed those of the stretched pixels, thousands of times off."""
    options = {} if a is None else {"a": a}
    stretch = getattr(transforms, f"{name}Stretch")(propagate_ivar=True, **options)
    flux = torch.linspace(-3, 100, 300, dtype=dtype)
    flux[33] = torch.nan
    ivar = torch.linspace(0.5, 1.5, 300, dtype=dtype)
    mask = torch.ones(300, dtype=torch.bool)
    mask[44] = False
    known = mask & flux.isfinite()
    if name != "Arcsinh":
        known &= flux > 0  # the others are clamped to 0 and have no weight any more
    back = stretch.inverse(stretch({"flux": flux, "ivar": ivar, "mask": mask}))
    rtol = 1e-9 if dtype == torch.float64 else 1e-3
    torch.testing.assert_close(back["ivar"][known], ivar[known], rtol=rtol, atol=0)
    assert (back["ivar"][~known] == 0).all()
    assert back["ivar"].dtype == dtype


@pytest.mark.filterwarnings("ignore:.*is nonlinear")
def test_without_propagate_ivar_the_ivar_stays():
    stretch = transforms.ArcsinhStretch(a=2.0)
    ivar = torch.ones(4)
    back = stretch.inverse(stretch({"flux": torch.ones(4), "ivar": ivar}))
    torch.testing.assert_close(back["ivar"], ivar)
