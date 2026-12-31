"""A missing pixel leaves the gradients of the others alone."""

from __future__ import annotations

import pytest
import torch

import torchfits.transforms as transforms

CASES = [
    ("AffineTransform", {"scale": 2.0, "offset": 1.0}),
    ("ArcsinhStretch", {}),
    ("BackgroundSubtract", {}),
    ("GlobalScalarNorm", {}),
    ("LogStretch", {}),
    ("MinMaxNormalize", {}),
    ("RobustNormalize", {}),
    ("SigmaNormalize", {}),
    ("SigmaNormalize", {"stat": "std"}),
    ("SigmaNormalize", {"stat": "std", "weighted": True}),
    ("SqrtStretch", {}),
    ("ZScaleNormalize", {}),
]


@pytest.mark.filterwarnings("ignore:.*is nonlinear")
@pytest.mark.parametrize("missing", ["nan", "inf", "mask"])
@pytest.mark.parametrize("name, options", CASES)
def test_gradients_beside_a_missing_pixel(name, options, missing):
    """Its gradient was NaN, and with it that of everything it was made from."""
    gain = torch.ones((), requires_grad=True)
    pixels = 1 + 5 * torch.rand(6, 6, generator=torch.Generator().manual_seed(1))
    mask = torch.ones(6, 6, dtype=torch.bool)
    if missing == "mask":
        mask[2, 2] = False
    flux = pixels * gain
    if missing != "mask":
        flux[2, 2] = float(missing)
    transform = getattr(transforms, name)(**options)
    given = {"flux": flux, "ivar": torch.ones(6, 6), "mask": mask}
    out = transform(given)
    seen = mask & flux.isfinite()
    (gradient,) = torch.autograd.grad(
        out["flux"][seen].sum(), gain, retain_graph=True, allow_unused=True
    )
    assert gradient is None or gradient.isfinite()
    back = transform.inverse(out)["flux"]
    torch.testing.assert_close(back[seen], flux[seen], rtol=1e-4, atol=1e-4)
    (gradient,) = torch.autograd.grad(back[seen].sum(), gain)
    torch.testing.assert_close(gradient, pixels[seen].sum(), rtol=1e-3, atol=0)
