"""Gradients through every transform, and through its inverse."""

from __future__ import annotations

import inspect

import pytest
import torch

from torchfits import transforms as T

ARGUMENTS = {
    "AffineTransform": (2.0, 1.0),
    "Compose": ([T.LogStretch(), T.RobustNormalize()],),
    "FITSHeaderNormalize": ({"BITPIX": 16, "BSCALE": 2.0, "BZERO": 3.0},),
    "FITSHeaderScale": (2.0, 3.0),
    "RandomCrop": (12,),
    "RandomCutout": (4,),
    "Rebin": (2,),
}
# They have other things than one image as their input, or no way back.
OTHERS = {"FITSTransform", "FITSScaleColumns", "IvarNoise", "TNullToNan"}
ONE_WAY = {"AsymmetricSigmaClip", "RandomCrop", "RandomCutout", "SigmaClip"}
ALL = [
    name
    for name, kind in inspect.getmembers(T, inspect.isclass)
    if issubclass(kind, T.FITSTransform) and name not in OTHERS
]
STRETCHES = ["ArcsinhStretch", "LogStretch", "SqrtStretch"]


def image() -> torch.Tensor:
    generator = torch.Generator().manual_seed(3)
    values = torch.rand(2, 24, 24, dtype=torch.float64, generator=generator)
    return values * 5 + 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", ALL)
def test_every_transform_passes_gradients(name, dtype):
    """``LogStretch.inverse()`` changed in place what its own gradient needed."""
    transform = getattr(T, name)(*ARGUMENTS.get(name, ()))
    given = image().to(dtype).requires_grad_()
    out = transform(given)
    out.nansum().backward()
    assert torch.isfinite(given.grad).all() and given.grad.any()
    if name in ONE_WAY:
        return
    # What the transform keeps for the way back has no part in these gradients, so the
    # ones from before do not matter any more.
    middle = out.detach().requires_grad_()
    transform.inverse(middle).nansum().backward()
    assert torch.isfinite(middle.grad).all() and middle.grad.any()


@pytest.mark.parametrize("name", STRETCHES)
def test_gradients_of_stretches_are_right(name):
    transform = getattr(T, name)()
    small = image()[:, :3, :3].requires_grad_()
    assert torch.autograd.gradcheck(transform, small)
    middle = transform(small).detach().requires_grad_()
    assert torch.autograd.gradcheck(transform.inverse, middle)


def test_the_background_is_a_constant_for_gradients():
    """As the statistics of all other transforms are: each pixel gets its own gradient."""
    for transform in (T.MeshBackgroundSubtract(), T.BackgroundSubtract()):
        given = image().requires_grad_()
        transform(given)[0, 5, 5].backward()
        assert given.grad.nonzero().tolist() == [[0, 5, 5]]
