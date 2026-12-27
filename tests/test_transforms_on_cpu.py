"""On the CPU, bolide does most of the work of the transforms. Its answers have
to be those of the formulas in PyTorch, which other devices, gradients and the
compiler get."""

from __future__ import annotations

from typing import Any, Callable

import pytest
import torch

import torchfits.transforms as T
from torchfits.transforms import helpers

TRANSFORMS: dict[str, Callable[[], Any]] = {
    "arcsinh": lambda: T.ArcsinhStretch(a=10.0),
    "arcsinh ivar": lambda: T.ArcsinhStretch(propagate_ivar=True),
    "log": lambda: T.LogStretch(),
    "sqrt": lambda: T.SqrtStretch(),
    "zscale": lambda: T.ZScaleNormalize(),
    "robust": lambda: T.RobustNormalize(),
    "robust exact": lambda: T.RobustNormalize(exact=True),
    "sigma": lambda: T.SigmaNormalize(),
    "sigma std": lambda: T.SigmaNormalize(stat="std", zero_preserving=False),
    "background": lambda: T.BackgroundSubtract(),
    "mesh": lambda: T.MeshBackgroundSubtract(),
    "percentile": lambda: T.PercentileClipNormalize(),
    "minmax": lambda: T.MinMaxNormalize(),
    "minmax rows": lambda: T.MinMaxNormalize(dim=(-1,)),
    "minmax planes": lambda: T.MinMaxNormalize(dim=(0,)),
    "scalar": lambda: T.GlobalScalarNorm(),
    "scalar rms": lambda: T.GlobalScalarNorm(stat="rms"),
    "interquantile": lambda: T.InterquantileScale(zero_preserving=False),
    "clip": lambda: T.SigmaClip(),
    "clip median": lambda: T.SigmaClip(fill="median", n_sigma=2.0),
    "clip low": lambda: T.AsymmetricSigmaClip(n_low=2.0),
    "flip": lambda: T.RandomFlip(generator=3),
    "turn": lambda: T.RandomRot90(generator=3),
    "dihedral": lambda: T.RandomDihedral(generator=3),
    "crop": lambda: T.RandomCrop((24, 31), generator=3),
    "cutout": lambda: T.RandomCutout((9, 700), count=2, p=0.7, generator=3),
    "rebin": lambda: T.Rebin(2),
    "rebin mean": lambda: T.Rebin((2, 4), reduce="mean", partial="rescale"),
}


def _image(kind: str) -> Any:
    g = torch.Generator().manual_seed(11)

    def image(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=g).abs() ** 3 * 50 - 20

    # More than one part, and more pixels than the sample of a statistic.
    if kind == "large":
        return image(1, 640, 640)
    if kind == "batch":
        return image(6, 2, 48, 48)
    if kind == "gaps":
        x = image(2, 128, 128)
        x[0, 3, 5:9] = float("nan")
        x[1, 7, 7] = float("inf")
        x[1, 8, 7] = -float("inf")
        return x
    if kind == "nothing":
        return torch.full((2, 32, 32), float("nan"))
    if kind == "constant":
        return torch.full((1, 32, 32), 7.0)
    if kind == "turned":
        return image(1, 96, 96).transpose(-1, -2)
    if kind == "strided":
        return image(2, 128, 192)[:, ::2, ::3]
    if kind == "payload":
        ivar = torch.rand(2, 64, 64, generator=g)
        ivar[0, 0] = 0.0
        mask = torch.rand(2, 64, 64, generator=g) > 0.2
        return {"flux": image(2, 64, 64), "ivar": ivar, "mask": mask}
    return image(1, 64, 64).to(getattr(torch, kind))


KINDS = ("large batch gaps nothing constant turned strided payload").split() + (
    "float64 float16 bfloat16 int16 int32 int64 uint8 uint16"
).split()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", TRANSFORMS)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_answers_are_those_of_pytorch(
    name: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = _image(kind)

    def answers() -> list[dict[str, Any]]:
        transform = TRANSFORMS[name]()
        out = [transform(x)]
        if name not in (
            "clip",
            "clip median",
            "clip low",
            "crop",
            "cutout",
            "percentile",
        ):
            out.append(transform.inverse(out[0]))
        return [y if isinstance(y, dict) else {"flux": y} for y in out]

    here = answers()
    monkeypatch.setattr(helpers, "_ALLOW_HOST_SYNC", False)
    for ours, theirs in zip(here, answers(), strict=True):
        assert ours.keys() == theirs.keys()
        for key in ours:
            a, b = ours[key], theirs[key]
            assert a.dtype == b.dtype and a.shape == b.shape, key
            # Numbers of both signs can leave little of themselves in a sum.
            atol = 1e-4 if a.dtype != torch.float16 else 1e-2
            torch.testing.assert_close(a, b, rtol=1e-5, atol=atol, equal_nan=True)


def test_a_block_is_the_exact_sum_rounded_once() -> None:
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 60, 120, generator=g) ** 3 * 1e4
    for fy, fx in ((2, 2), (3, 5), (4, 8), (1, 12)):
        blocks = x.double().reshape(2, 60 // fy, fy, 120 // fx, fx)
        assert torch.equal(T.Rebin((fy, fx))(x), blocks.sum(dim=(2, 4)).float())


def test_a_root_is_rounded_once() -> None:
    x = torch.rand(1, 300, 300, generator=torch.Generator().manual_seed(2)) * 1e5
    assert torch.equal(T.SqrtStretch()(x), x.double().sqrt().float())


@pytest.mark.parametrize("name", TRANSFORMS)
def test_an_input_with_gradients_is_welcome_without_them(name: str) -> None:
    x = torch.rand(2, 48, 48).requires_grad_()
    with torch.no_grad():
        out = TRANSFORMS[name]()(x)
    assert not out.requires_grad


def test_vmap_goes_through_pytorch() -> None:
    x = torch.rand(5, 1, 32, 32)
    out = torch.func.vmap(T.Rebin(2))(x)
    torch.testing.assert_close(out, T.Rebin(2)(x))


def test_the_input_stays_as_it_is() -> None:
    x = _image("gaps")
    before = x.clone()
    for make in TRANSFORMS.values():
        make()(x)
    assert torch.equal(x.nan_to_num(9.0), before.nan_to_num(9.0))


def test_a_few_pixels_among_many_missing_ones_are_found() -> None:
    x = torch.full((2, 1200, 1200), float("nan"))
    x[0, 600, 100:200] = torch.arange(100.0)
    x[1] = 5.0
    background, scale = T.estimate_background(x)
    assert background.flatten().tolist() == [49.5, 5.0]
    assert scale[0].item() == pytest.approx(1.4826 * 25.0)
