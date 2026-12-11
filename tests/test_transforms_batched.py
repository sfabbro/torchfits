"""Batched, device-resident transforms and robustness.

Every public transform runs on ``(B, C, H, W)`` batches with no per-sample
Python loop and no host synchronisation (checked on CPU by
``host_sync_guard.no_host_sync``, which also switches the transforms to
their accelerator code path), gives each image the result it would get on
its own, and holds the documented NaN/mask/ivar/dtype contract over a seeded
fuzz of input pathologies.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest
import torch
from host_sync_guard import HostSyncError, no_host_sync

from torchfits.transforms import (
    AffineTransform,
    ArcsinhStretch,
    AsymmetricSigmaClip,
    BackgroundSubtract,
    Compose,
    FITSHeaderNormalize,
    FITSHeaderScale,
    GlobalScalarNorm,
    InterquantileScale,
    LogStretch,
    MeshBackgroundSubtract,
    MinMaxNormalize,
    Payload,
    PercentileClipNormalize,
    RobustNormalize,
    SigmaClip,
    SigmaNormalize,
    SqrtStretch,
    ZScaleNormalize,
    apply_mask,
    combine_masks,
    estimate_background,
    lupton_rgb,
    mask_from_dq,
    mask_from_ivar,
    mask_from_nan,
    rgb,
    safe_arcsinh,
    safe_log,
    zscale_limits,
)

pytestmark = pytest.mark.filterwarnings("ignore:.*is nonlinear")

# name -> factory of a fresh transform whose statistics are per sample for a
# (B, C, H, W) batch (spatial dims, or all non-batch dims).
TRANSFORMS: dict[str, Callable[[], Any]] = {
    "ArcsinhStretch": lambda: ArcsinhStretch(a=0.5),
    "LogStretch": lambda: LogStretch(),
    "SqrtStretch": lambda: SqrtStretch(),
    "AffineTransform": lambda: AffineTransform(2.0, -1.0),
    "MinMaxNormalize": lambda: MinMaxNormalize(),
    "ZScaleNormalize": lambda: ZScaleNormalize(),
    "ZScaleNormalize-iraf": lambda: ZScaleNormalize(algorithm="iraf"),
    "RobustNormalize": lambda: RobustNormalize(),
    "SigmaNormalize": lambda: SigmaNormalize(),
    "SigmaNormalize-std": lambda: SigmaNormalize(stat="std", zero_preserving=False),
    "BackgroundSubtract": lambda: BackgroundSubtract(),
    "MeshBackgroundSubtract": lambda: MeshBackgroundSubtract(mesh=(3, 2)),
    "PercentileClipNormalize": lambda: PercentileClipNormalize(),
    "GlobalScalarNorm": lambda: GlobalScalarNorm(dim=(-3, -2, -1)),
    "GlobalScalarNorm-mean": lambda: GlobalScalarNorm("mean", dim=(-3, -2, -1)),
    "InterquantileScale": lambda: InterquantileScale(dim=(-3, -2, -1)),
    "InterquantileScale-centred": lambda: InterquantileScale(
        dim=(-2, -1), zero_preserving=False
    ),
    "SigmaClip": lambda: SigmaClip(),
    "SigmaClip-median": lambda: SigmaClip(fill="median", n_sigma=2.0),
    "AsymmetricSigmaClip": lambda: AsymmetricSigmaClip(2.0, 3.0),
    "FITSHeaderScale": lambda: FITSHeaderScale(bscale=2.0, bzero=5.0),
    "FITSHeaderNormalize-int": lambda: FITSHeaderNormalize({"BITPIX": 16}),
}

# transforms whose inverse is exact (up to rounding) on valid pixels
INVERTIBLE = {
    "ArcsinhStretch",
    "AffineTransform",
    "MinMaxNormalize",
    "ZScaleNormalize",
    "ZScaleNormalize-iraf",
    "RobustNormalize",
    "SigmaNormalize",
    "SigmaNormalize-std",
    "BackgroundSubtract",
    "MeshBackgroundSubtract",
    "GlobalScalarNorm",
    "GlobalScalarNorm-mean",
    "InterquantileScale",
    "InterquantileScale-centred",
    "FITSHeaderScale",
}


def _batch(shape=(3, 2, 17, 13), seed=0, dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = 50.0 + 8.0 * torch.randn(*shape, generator=g)
    x = x + 3.0 * torch.arange(shape[0]).reshape(-1, *([1] * (len(shape) - 1)))
    hot = torch.rand(*shape, generator=g) < 0.03
    return torch.where(hot, x + 400.0, x).to(dtype)


def _flux(out: Any) -> torch.Tensor:
    return out.flux if isinstance(out, Payload) else out


def _assert_same(a: torch.Tensor, b: torch.Tensor) -> None:
    # Elementwise math on CPU may take a vectorised or a scalar code path
    # depending on where an element sits in memory: allow a few ulps.
    torch.testing.assert_close(a, b, rtol=4e-6, atol=4e-6, equal_nan=True)


# ---------------------------------------------------------------------------
# The guard itself
# ---------------------------------------------------------------------------


class TestGuard:
    @pytest.mark.parametrize(
        "sync",
        [
            lambda t: t.sum().item(),
            lambda t: bool(t.any()),
            lambda t: t.tolist(),
            lambda t: float(t.max()),
            lambda t: int(t.argmax()),
            lambda t: torch.equal(t, t),
            lambda t: t.nonzero(),
            lambda t: t[t > 0],
            lambda t: t.cpu(),
        ],
    )
    def test_detects_read_backs(self, sync) -> None:
        t = torch.randn(4, 4)
        with no_host_sync(), pytest.raises(HostSyncError):
            sync(t)

    def test_restores_everything(self) -> None:
        t = torch.ones(3)
        with no_host_sync():
            pass
        assert t.sum().item() == 3.0 and bool(t.all()) and t[t > 0].numel() == 3


# ---------------------------------------------------------------------------
# batched == stacked per-sample, with no host synchronisation
# ---------------------------------------------------------------------------


# Accelerators present on this host: the same parity runs there too (the
# CPU run already exercises their code path under no_host_sync).
DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available():
    DEVICES.append("mps")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_batched_equals_per_sample_without_host_sync(name: str, device: str) -> None:
    x = _batch()
    x[0, 1, 2:5, 3] = float("nan")
    x[2, 0, 7, 7] = float("inf")
    mask = torch.rand(x.shape, generator=torch.Generator().manual_seed(1)) > 0.1
    mask[1] = False  # one fully masked sample
    t = TRANSFORMS[name]()
    with no_host_sync():
        batched = t(x.to(device), mask=mask.to(device))
    assert batched.shape == x.shape and batched.device.type == device
    batched = batched.cpu()
    for i in range(x.shape[0]):
        alone = TRANSFORMS[name]()(x[i], mask=mask[i])
        if device == "cpu":
            _assert_same(batched[i], alone)
        else:  # another device's math library and reduction order
            torch.testing.assert_close(
                batched[i], alone, rtol=1e-4, atol=1e-4, equal_nan=True
            )


@pytest.mark.parametrize("name", sorted(INVERTIBLE))
def test_batched_payload_inverse_without_host_sync(name: str) -> None:
    x = _batch(shape=(4, 2, 12, 12), seed=3)
    t = TRANSFORMS[name]()
    with no_host_sync():
        out = t(Payload(flux=x, ivar=torch.ones_like(x)))
        later = t(Payload(flux=x * 3 + 1))  # instance state moves on
        back = t.inverse(out)
    del later
    torch.testing.assert_close(back.flux, x, rtol=2e-5, atol=2e-3)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: estimate_background(x),
        lambda x: estimate_background(x, exact=True),
        lambda x: zscale_limits(x),
        lambda x: zscale_limits(x, algorithm="iraf"),
        lambda x: safe_arcsinh(x, 0.3),
        lambda x: safe_log(x),
        lambda x: mask_from_nan(x),
        lambda x: mask_from_ivar(x),
        lambda x: mask_from_dq(x.to(torch.int32) & 7, bad_bits=[0, 2]),
        lambda x: combine_masks(x > 40, None, x < 60),
        lambda x: apply_mask(x, x > 45),
        lambda x: lupton_rgb(x[:, 0], x[:, 1], x[:, 0], stretch=20.0),
    ],
    ids=[
        "estimate_background",
        "estimate_background-exact",
        "zscale_limits",
        "zscale_limits-iraf",
        "safe_arcsinh",
        "safe_log",
        "mask_from_nan",
        "mask_from_ivar",
        "mask_from_dq",
        "combine_masks",
        "apply_mask",
        "lupton_rgb",
    ],
)
def test_helpers_are_batched_without_host_sync(fn) -> None:
    x = _batch()
    x[1, 0, :3] = float("nan")
    with no_host_sync():
        batched = fn(x)
    for i in range(x.shape[0]):
        alone = fn(x[i : i + 1])
        for b, a in zip(
            batched if isinstance(batched, tuple) else (batched,),
            alone if isinstance(alone, tuple) else (alone,),
        ):
            _assert_same(b[i : i + 1], a)


@pytest.mark.parametrize("scene", ["auto", "empty", "filled"])
def test_rgb_batch_equals_per_image_without_host_sync(scene: str) -> None:
    x = _batch(shape=(3, 4, 40, 36), seed=5)
    x[1, :, 10:30, 8:28] += 2000.0  # a filled scene next to empty ones
    x[2, 1, :5] = float("nan")
    with no_host_sync():
        batched = rgb(x, scene=scene)
        split = rgb(*x.unbind(1), scene=scene)  # separate (B, H, W) bands
    assert batched.shape == (3, 40, 36, 3)
    _assert_same(split, batched)
    for i in range(3):
        _assert_same(batched[i], rgb(x[i], scene=scene))


def test_compose_pipeline_is_batched_without_host_sync() -> None:
    x = _batch(shape=(8, 3, 32, 32))
    pipeline = Compose(
        [
            MeshBackgroundSubtract(mesh=(4, 4)),
            ArcsinhStretch(a=0.1),
            ZScaleNormalize(),
        ]
    )
    with no_host_sync():
        out = pipeline(x)
    for i in (0, 7):
        _assert_same(out[i], pipeline(x[i]))


def test_runs_on_the_meta_device() -> None:
    """No data-dependent shape or value anywhere: every transform also runs
    on shape-only ``meta`` tensors (a stand-in for a lazy device)."""
    x = torch.empty(2, 3, 16, 16, device="meta")
    mask = torch.empty(2, 3, 16, 16, device="meta", dtype=torch.bool)
    for name, factory in TRANSFORMS.items():
        out = factory()(x, mask=mask)
        assert out.shape == x.shape and out.device.type == "meta", name
    assert rgb(x).shape == (2, 16, 16, 3)


# ---------------------------------------------------------------------------
# seeded fuzz over transforms x pathologies x dtypes x batch shapes
# ---------------------------------------------------------------------------


def _pathology(kind: str, shape: tuple[int, ...], g: torch.Generator) -> torch.Tensor:
    x = 20.0 + 4.0 * torch.randn(*shape, generator=g)
    if kind == "nan":
        x = torch.where(torch.rand(*shape, generator=g) < 0.2, float("nan"), x)
    elif kind == "inf":
        x = torch.where(torch.rand(*shape, generator=g) < 0.1, float("inf"), x)
        x = torch.where(torch.rand(*shape, generator=g) < 0.1, float("-inf"), x)
    elif kind == "all_nan":
        x = torch.full(shape, float("nan"))
    elif kind == "constant":
        x = torch.full(shape, 7.0)
    elif kind == "zeros":
        x = torch.zeros(shape)
    elif kind == "saturated":
        x = x.clamp_max(21.0)  # ~60 % of the pixels pinned at the ceiling
    elif kind == "dynamic":
        x = x * torch.exp(6.0 * torch.randn(*shape, generator=g))
    elif kind == "negative":
        x = x - 40.0
    return x


PATHOLOGIES = [
    "clean",
    "nan",
    "inf",
    "all_nan",
    "constant",
    "zeros",
    "saturated",
    "dynamic",
    "negative",
]
SHAPES = [(9, 11), (2, 9, 11), (3, 2, 9, 11), (2, 1, 1, 7), (0, 1, 5, 5), (2, 3, 0, 4)]
DTYPES = [torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int16]


_NEEDS_3D = {"GlobalScalarNorm", "GlobalScalarNorm-mean", "InterquantileScale"}


def _expected_dtype(dtype: torch.dtype) -> torch.dtype:
    return dtype if dtype.is_floating_point else torch.float32


def test_fuzz_contract() -> None:
    """Seeded fuzz: shape, dtype, NaN/mask blanking, finiteness, determinism
    and inverses, for every transform on every pathology, dtype and shape."""
    g = torch.Generator().manual_seed(1234)
    failures: list[str] = []
    for name, factory in TRANSFORMS.items():
        for kind in PATHOLOGIES:
            for shape in SHAPES:
                for dtype in DTYPES:
                    if not dtype.is_floating_point and kind in (
                        "nan",
                        "inf",
                        "all_nan",
                    ):
                        continue
                    if len(shape) < 3 and name in _NEEDS_3D:
                        continue
                    x = _pathology(kind, shape, g)
                    if not dtype.is_floating_point:
                        x = x.round().clamp(-30000, 30000)
                    x = x.to(dtype)
                    use_mask = bool(torch.rand((), generator=g) < 0.5)
                    mask = torch.rand(shape, generator=g) > 0.25 if use_mask else None
                    try:
                        _check(name, factory, x, mask, failures)
                    except Exception as exc:  # noqa: BLE001 - collected below
                        failures.append(
                            f"{name}/{kind}/{shape}/{dtype}: raised {exc!r}"
                        )
    assert not failures, f"{len(failures)} failures:\n" + "\n".join(failures[:400])


def _check(
    name: str,
    factory: Callable[[], Any],
    x: torch.Tensor,
    mask: torch.Tensor | None,
    failures: list[str],
) -> None:
    tag = f"{name}/{tuple(x.shape)}/{x.dtype}/mask={mask is not None}"
    t = factory()
    out = t(x, mask=mask)
    again = factory()(x.clone(), mask=mask)
    if out.shape != x.shape:
        failures.append(f"{tag}: shape {tuple(out.shape)}")
        return
    if name == "FITSHeaderScale" or name.startswith("FITSHeaderNormalize"):
        want_dtype = out.dtype  # header-defined output dtype
    else:
        want_dtype = _expected_dtype(x.dtype)
    if out.dtype != want_dtype:
        failures.append(f"{tag}: dtype {out.dtype} != {want_dtype}")
    if not torch.equal(out.isnan(), again.isnan()) or not torch.equal(
        torch.nan_to_num(out), torch.nan_to_num(again)
    ):
        failures.append(f"{tag}: not deterministic")
    xf = x.float() if x.dtype.is_floating_point else x.double()
    invalid = ~torch.isfinite(xf)
    if mask is not None:
        invalid = invalid | ~mask
    # (1) no data in -> NaN out
    if not bool(out[invalid].isnan().all()):
        failures.append(f"{tag}: invalid pixel came back finite")
    # (2) data in -> a finite value out (the clips here fill what they
    # reject with a mean or median, never NaN)
    valid_out = out[~invalid]
    if not bool(torch.isfinite(valid_out.float()).all()):
        failures.append(f"{tag}: valid pixel came back non-finite")
    # (3) inverses
    if name in INVERTIBLE and x.dtype in (torch.float32, torch.float64):
        back = t.inverse(out, mask=mask)
        ok = ~invalid & torch.isfinite(back)
        scale = xf[~invalid].abs().max() if bool((~invalid).any()) else 1.0
        err = (back.double() - xf.double()).abs()[ok]
        if err.numel() and float(err.max()) > 1e-3 * max(float(scale), 1.0):
            if name != "MinMaxNormalize" or bool(torch.isfinite(xf[~invalid]).all()):
                failures.append(f"{tag}: inverse error {float(err.max()):.3g}")


def test_lupton_rgb_rejects_bands_of_different_shapes() -> None:
    # A 1x2 green band was broadcast, copying green 0.209 into both rows.
    r = torch.zeros(2, 2)
    g = torch.tensor([[1.0, 0.0]])
    with pytest.raises(ValueError, match="same shape"):
        lupton_rgb(r, g, torch.zeros(2, 2))
