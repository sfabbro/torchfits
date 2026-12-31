"""On the CPU, native code does most of the work of the transforms. Its answers have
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
    "log ivar": lambda: T.LogStretch(propagate_ivar=True),
    "sqrt": lambda: T.SqrtStretch(),
    "sqrt ivar": lambda: T.SqrtStretch(propagate_ivar=True),
    "affine": lambda: T.AffineTransform(2.0, 1.0),
    "header scale": lambda: T.FITSHeaderScale(2.0, 100.0),
    "zscale": lambda: T.ZScaleNormalize(),
    "zscale iraf": lambda: T.ZScaleNormalize(algorithm="iraf"),
    "robust": lambda: T.RobustNormalize(),
    "robust exact": lambda: T.RobustNormalize(exact=True),
    "sigma": lambda: T.SigmaNormalize(),
    "sigma std": lambda: T.SigmaNormalize(stat="std", zero_preserving=False),
    "background": lambda: T.BackgroundSubtract(),
    "mesh": lambda: T.MeshBackgroundSubtract(),
    "mesh exact": lambda: T.MeshBackgroundSubtract(
        (3, 5), exact=True, min_tile_pixels=100
    ),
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

#: These need an inverse variance.
WITH_IVAR: dict[str, Callable[[], Any]] = {
    "robust": lambda: T.RobustNormalize(weighted=True),
    "sigma": lambda: T.SigmaNormalize(weighted=True),
    "sigma std": lambda: T.SigmaNormalize(weighted=True, stat="std"),
    "background": lambda: T.BackgroundSubtract(weighted=True),
    "mesh": lambda: T.MeshBackgroundSubtract(weighted=True),
    "scalar": lambda: T.GlobalScalarNorm(weighted=True),
    "interquantile": lambda: T.InterquantileScale(weighted=True, zero_preserving=False),
    "percentile": lambda: T.PercentileClipNormalize(weighted=True),
    "zscale": lambda: T.ZScaleNormalize(weighted=True),
    "zscale iraf": lambda: T.ZScaleNormalize(weighted=True, algorithm="iraf"),
    "clip low": lambda: T.AsymmetricSigmaClip(weighted=True),
    "noise": lambda: T.IvarNoise(0.5, generator=3),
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
    whole = image(1, 64, 64)
    return (whole.abs() if kind.startswith("uint") else whole).to(getattr(torch, kind))


KINDS = ("large batch gaps nothing constant turned strided payload").split() + (
    "float64 float16 bfloat16 int16 int32 int64 uint8 uint16 uint32 uint64"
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


@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "int16"])
@pytest.mark.parametrize("name", WITH_IVAR)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_answers_with_weights_are_those_of_pytorch(
    name: str, dtype: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = _image("payload")
    x["flux"] = x["flux"].to(getattr(torch, dtype))
    x["ivar"][0, 1, :3] = torch.tensor([float("nan"), float("inf"), -1.0])
    here = WITH_IVAR[name]()(x)
    monkeypatch.setattr(helpers, "_ALLOW_HOST_SYNC", False)
    there = WITH_IVAR[name]()(x)
    assert here.keys() == there.keys()
    atol = 1e-4 if dtype != "float16" else 1e-2
    for key, a in here.items():
        torch.testing.assert_close(a, there[key], rtol=1e-5, atol=atol, equal_nan=True)


def _functions() -> dict[str, Callable[[], Any]]:
    """Calls with images, masks and colours that are no transforms."""
    x = _image("gaps")
    keep = torch.rand(x.shape, generator=torch.Generator().manual_seed(4)) > 0.2
    flags = torch.arange(-3000, 3000, dtype=torch.int16)
    odd = torch.tensor([0.0, -1.0, 2.0, 1e-45, 1e30, 3e38])
    odd = torch.cat([odd, torch.tensor([float("inf"), -float("inf"), float("nan")])])
    bands = _image("batch").reshape(4, 3, 48, 48)
    calls: dict[str, Callable[[], Any]] = {
        "apply_mask": lambda: T.apply_mask(x, keep),
        "apply_mask zero": lambda: T.apply_mask(x, keep, fill=0.0),
        "dq": lambda: T.mask_from_dq(flags),
        "dq bits": lambda: T.mask_from_dq(flags, bad_bits=[1, 15]),
        "dq good": lambda: T.mask_from_dq(flags, good_bits=[3], require_good=True),
        "nan": lambda: T.mask_from_nan(x),
        "limits": lambda: T.zscale_limits(x),
        "limits iraf": lambda: T.zscale_limits(x, algorithm="iraf"),
        "background": lambda: T.estimate_background(x),
        "arcsinh": lambda: T.safe_arcsinh(x),
        "log": lambda: T.safe_log(x),
        "columns": lambda: T.FITSScaleColumns({"A": (0.1, 5.0)})({"A": flags})["A"],
        "columns back": lambda: T.FITSScaleColumns({"A": (0.1, 5.0)}).inverse(
            {"A": x[0]}
        )["A"],
        "tnull": lambda: T.TNullToNan({"A": 7})({"A": flags})["A"],
        "lupton": lambda: T.lupton_rgb(*bands[0], stretch=5.0, Q=8.0),
        "rgb": lambda: T.rgb(bands),
        "rgb filled": lambda: T.rgb(bands, scene="filled", saturation=1.5),
        "rgb of five": lambda: T.rgb(_image("batch").reshape(12, 48, 48)[:5]),
    }
    for kind in ("ivar", "sigma", "variance"):
        calls[f"ivar from {kind}"] = lambda kind=kind: T.ivar_from(odd, kind)
        calls[f"sigma from {kind}"] = lambda kind=kind: T.sigma_from(odd, kind)
    for least in (0.0, 1.0):
        calls[f"ivar above {least}"] = lambda least=least: T.mask_from_ivar(
            odd, min_ivar=least
        )
    return calls


@pytest.mark.parametrize("name", _functions())
def test_the_answers_of_functions_are_those_of_pytorch(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = _functions()[name]
    here = call()
    monkeypatch.setattr(helpers, "_ALLOW_HOST_SYNC", False)
    # The colours of a display lie between 0 and 1.
    atol = 1e-4 if "rgb" not in name and name != "lupton" else 3e-5
    torch.testing.assert_close(here, call(), rtol=1e-5, atol=atol, equal_nan=True)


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
