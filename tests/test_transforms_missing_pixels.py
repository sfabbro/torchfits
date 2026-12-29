"""Missing pixels and weights: they come back through ``inverse()``, a gradient beside
a missing pixel is a number, and a color without one of its bands is none."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import torchfits.transforms as transforms
from torchfits.transforms import ArcsinhStretch, GlobalScalarNorm, lupton_rgb

STRETCHES = [
    ("ArcsinhStretch", {"a": 0.1}),
    ("ArcsinhStretch", {"a": 10.0}),
    ("LogStretch", {}),
    ("LogStretch", {"a": 0.5}),
    ("SqrtStretch", {}),
]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("is_plain", [True, False])
@pytest.mark.parametrize("name, options", STRETCHES)
def test_the_inverse_of_a_stretch_gives_the_weights_back(
    name: str, options: dict[str, float], is_plain: bool, dtype: torch.dtype
) -> None:
    """The weights stayed those of the stretched pixels, thousands of times off."""
    stretch = getattr(transforms, name)(propagate_ivar=True, **options)
    flux = torch.linspace(-3, 100, 300, dtype=dtype).reshape(10, 30)
    flux[3, 3] = torch.nan
    ivar = torch.linspace(0.5, 1.5, 300, dtype=dtype).reshape(10, 30)
    mask = torch.ones(10, 30, dtype=torch.bool)
    mask[4, 4] = False
    known = mask & flux.isfinite()
    if name != "ArcsinhStretch":
        known &= flux > 0  # what is below 0 becomes 0, and has no weight any more
    given = flux if is_plain else flux.clone().requires_grad_()
    back = stretch.inverse(stretch({"flux": given, "ivar": ivar, "mask": mask}))
    limit = 1e-9 if dtype == torch.float64 else 1e-3
    torch.testing.assert_close(
        back["flux"].detach()[known], flux[known], rtol=limit, atol=limit
    )
    found = back["ivar"].detach()
    torch.testing.assert_close(found[known], ivar[known], rtol=limit, atol=0)
    assert (found[~known] == 0).all()
    assert found.dtype == dtype


def test_the_inverse_without_weights_to_carry_leaves_them() -> None:
    stretch = ArcsinhStretch(a=2.0)
    ivar = torch.ones(4, 4)
    with pytest.warns(UserWarning, match="ivar"):
        there = stretch({"flux": torch.ones(4, 4), "ivar": ivar})
        back = stretch.inverse(there)
    torch.testing.assert_close(back["ivar"], ivar)


WITH_GRADIENTS: list[tuple[str, dict[str, Any]]] = [
    ("AffineTransform", {"scale": 2.0, "offset": 1.0}),
    ("ArcsinhStretch", {}),
    ("AsymmetricSigmaClip", {}),
    ("BackgroundSubtract", {}),
    ("GlobalScalarNorm", {}),
    ("GlobalScalarNorm", {"stat": "max"}),
    ("InterquantileScale", {}),
    ("LogStretch", {}),
    ("MinMaxNormalize", {}),
    ("PercentileClipNormalize", {}),
    ("RobustNormalize", {}),
    ("SigmaClip", {}),
    ("SigmaNormalize", {}),
    ("SigmaNormalize", {"stat": "std"}),
    ("SigmaNormalize", {"stat": "std", "weighted": True}),
    ("SqrtStretch", {}),
    ("ZScaleNormalize", {}),
]


@pytest.mark.filterwarnings("ignore:.*is nonlinear")
@pytest.mark.parametrize("missing", ["nan", "inf", "mask"])
@pytest.mark.parametrize("name, options", WITH_GRADIENTS)
def test_gradients_beside_a_missing_pixel(
    name: str, options: dict[str, Any], missing: str
) -> None:
    """One NaN made the gradient of the pixel NaN, and with it that of a network."""
    flux = 1 + 5 * torch.rand(6, 6, generator=torch.Generator().manual_seed(1))
    mask = torch.ones(6, 6, dtype=torch.bool)
    if missing == "mask":
        mask[2, 2] = False
    else:
        flux[2, 2] = float(missing)
    flux.requires_grad_()
    given = {"flux": flux, "ivar": torch.ones(6, 6), "mask": mask}
    out = getattr(transforms, name)(**options)(given)["flux"]
    (gradient,) = torch.autograd.grad(out.nansum(), flux)
    assert gradient.isfinite().all()
    assert gradient[2, 2] == 0


@pytest.mark.parametrize("wrong", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_color_needs_all_bands(dtype: torch.dtype, wrong: float) -> None:
    """Without one of them the pixel became black or had two channels of three."""
    bands = torch.rand(3, 5, 7, dtype=dtype, generator=torch.Generator().manual_seed(2))
    whole = lupton_rgb(*bands)
    bands[1, 2, 3] = wrong
    for given in (bands, bands.clone().requires_grad_()):
        found = lupton_rgb(*given).detach()
        assert found[2, 3].isnan().all()
        found[2, 3] = whole[2, 3]
        torch.testing.assert_close(found, whole)


@pytest.mark.parametrize("stat", ["median", "max", "mean", "rms"])
def test_a_dimension_that_is_not_there(stat: str) -> None:
    norm = GlobalScalarNorm(stat=stat, dim=(-4,))
    with pytest.raises(ValueError, match="dim -4 out of range for 2-D input"):
        norm(torch.ones(3, 3))
