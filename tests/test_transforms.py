"""Tests for torchfits.transforms — ML-friendly FITS image preprocessing."""

import math
import pickle
import sys
import threading

import pytest
import torch

from transforms_reference import (
    iraf_zscale_naive,
    sigma_clip_naive,
)

from torchfits.transforms.base import INVERSE_STATS_META_KEY
from torchfits.transforms import (
    AffineTransform,
    ArcsinhStretch,
    AsymmetricSigmaClip,
    BackgroundSubtract,
    Compose,
    DataState,
    FITSHeaderNormalize,
    FITSHeaderScale,
    FITSScaleColumns,
    FITSTransform,
    GlobalScalarNorm,
    InterquantileScale,
    LogStretch,
    MeshBackgroundSubtract,
    MinMaxNormalize,
    PercentileClipNormalize,
    Payload,
    RobustNormalize,
    SigmaClip,
    SigmaNormalize,
    SqrtStretch,
    TNullToNan,
    ZScaleNormalize,
    estimate_background,
    safe_arcsinh,
    safe_log,
    zscale_limits,
)
from torchfits.transforms.helpers import (
    _amin,
    _amax,
    _flatten_dims,
    _get_valid_mask,
    _median,
    _normalize_dims,
    _quantile,
    _reduce_keepdim,
    _weighted_quantile,
)


# ---------------------------------------------------------------------------
# Helper: create test tensors with varying shapes and value distributions
# ---------------------------------------------------------------------------


def _make_tensor(
    shape: tuple[int, ...] = (4, 64, 64),
    dtype: "torch.dtype" = torch.float32,
    kind: str = "normal",
) -> torch.Tensor:
    """Create a test tensor with a specific distribution."""
    if kind == "normal":
        x = torch.randn(shape, dtype=dtype) * 10 + 100
    elif kind == "uniform":
        x = torch.rand(shape, dtype=dtype) * 100
    elif kind == "constant":
        x = torch.ones(shape, dtype=dtype) * 5.0
    elif kind == "zeros":
        x = torch.zeros(shape, dtype=dtype)
    elif kind == "mixed_sign":
        x = torch.randn(shape, dtype=dtype) * 50
    elif kind == "high_dr":
        # High dynamic range: few bright pixels on faint background
        x = torch.randn(shape, dtype=dtype) * 5 + 10
        x[..., 0, 0] = 20000  # bright source
        x[..., 1, 1] = 15000
    elif kind == "int16":
        x = torch.randint(-100, 100, shape, dtype=torch.int32).to(dtype)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return x


# ---------------------------------------------------------------------------
# Multi-dim reduction helpers
# ---------------------------------------------------------------------------


class TestNormalizeDims:
    def test_positive_dims(self) -> None:
        assert _normalize_dims(4, (2, 3)) == (2, 3)

    def test_negative_dims(self) -> None:
        assert _normalize_dims(4, (-2, -1)) == (2, 3)

    def test_mixed_dims(self) -> None:
        assert _normalize_dims(4, (0, -1)) == (0, 3)

    def test_removes_duplicates(self) -> None:
        assert _normalize_dims(3, (0, 0, -1)) == (0, 2)

    def test_sorted_output(self) -> None:
        assert _normalize_dims(5, (4, 1, 3)) == (1, 3, 4)


class TestFlattenDims:
    def test_contiguous_dims_at_end(self) -> None:
        x = torch.randn(2, 3, 64, 64)
        flat = _flatten_dims(x, (2, 3))
        assert flat.shape == (2, 3, 64 * 64)

    def test_non_contiguous_dims(self) -> None:
        x = torch.randn(2, 3, 64, 64)
        flat = _flatten_dims(x, (1, 3))  # channels + width
        assert flat.shape == (2, 64, 3 * 64)

    def test_single_dim(self) -> None:
        x = torch.randn(2, 3, 64, 64)
        flat = _flatten_dims(x, (2,))
        # single dim: permute is a no-op, reshape(-1) collapses last dim
        # After permute(*keep, *(2,)): keep=[0,1,3], dims=(2,) → x.permute(0,1,3,2) → (2,3,64,64)
        # reshape(2,3,64,-1) → (2,3,64,64) — but we called flatten on dims=(2,), a single dim
        # So it's just a reshape with -1 on the last dim = original dim 2 size.
        # Actually, with len(dims)==1, we wouldn't call _flatten_dims at all from _reduce_keepdim.
        # But testing directly: it should work.
        assert flat.numel() == x.numel()

    def test_all_dims(self) -> None:
        x = torch.randn(2, 3, 4)
        flat = _flatten_dims(x, (0, 1, 2))
        assert flat.shape == (2 * 3 * 4,)

    def test_preserves_values(self) -> None:
        x = torch.randn(2, 3, 4, 5)
        flat = _flatten_dims(x, (1, 3))
        expected = x.permute(0, 2, 1, 3).reshape(2, 4, 3 * 5)
        assert torch.equal(flat, expected)


class TestReduceKeepdim:
    def test_single_dim_fast_path(self) -> None:
        x = torch.randn(4, 64, 64)
        result = _reduce_keepdim(
            x, (0,), lambda t, d, k: torch.mean(t, dim=d, keepdim=k)
        )
        assert result.shape == (1, 64, 64)
        assert torch.allclose(result[0], x.mean(dim=0))

    def test_multi_dim_flatten_path(self) -> None:
        x = torch.randn(4, 64, 64)
        result = _reduce_keepdim(
            x, (-2, -1), lambda t, d, k: torch.mean(t, dim=d, keepdim=k)
        )
        assert result.shape == (4, 1, 1)
        for i in range(4):
            assert abs(result[i, 0, 0].item() - x[i].mean().item()) < 1e-5

    def test_single_dim_keepdim(self) -> None:
        x = torch.randn(2, 3, 64, 64)
        result = _median(x, (0,))
        assert result.shape == (1, 3, 64, 64)


class TestMedianAminAmaxQuantile:
    def test_median_multi_dim(self) -> None:
        x = torch.randn(4, 64, 64)
        m = _median(x, (-2, -1))
        assert m.shape == (4, 1, 1)

    def test_median_is_interpolated(self) -> None:
        x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
        m = _median(x, (-2, -1))
        # Interpolated median matches numpy.median for even counts,
        # unlike torch.median's lower-middle element.
        assert m[0, 0, 0].item() == pytest.approx(2.5)  # median of [1,2,3,4]
        assert m[1, 0, 0].item() == pytest.approx(6.5)  # median of [5,6,7,8]

    def test_amin_multi_dim(self) -> None:
        x = torch.randn(4, 64, 64)
        vmin = _amin(x, (-2, -1))
        assert vmin.shape == (4, 1, 1)

    def test_amax_multi_dim(self) -> None:
        x = torch.randn(4, 64, 64)
        vmax = _amax(x, (-2, -1))
        assert vmax.shape == (4, 1, 1)

    def test_quantile_multi_dim(self) -> None:
        x = torch.randn(4, 64, 64)
        q = _quantile(x, 0.5, (-2, -1))
        assert q.shape == (4, 1, 1)

    def test_median_quantile_accept_float16(self) -> None:
        x = torch.arange(8, dtype=torch.float16)
        med = _median(x, (0,))
        q = _quantile(x, 0.5, (0,))
        assert torch.isfinite(med).all()
        assert torch.isfinite(q).all()

    def test_amin_amax_non_contiguous(self) -> None:
        x = torch.randn(2, 3, 64, 64)
        vmin = _amin(x, (1, -1))  # dims 1 and 3
        assert vmin.shape == (2, 1, 64, 1)


# ---------------------------------------------------------------------------
# Safe math utilities
# ---------------------------------------------------------------------------


class TestSafeMath:
    def test_safe_arcsinh_positive(self) -> None:
        x = torch.tensor([0.1, 1.0, 10.0, 100.0])
        out = safe_arcsinh(x, scale=1.0)
        expected = torch.asinh(x)
        assert torch.allclose(out, expected, rtol=1e-6)

    def test_safe_arcsinh_preserves_dtype(self) -> None:
        x = torch.tensor([1.0, 2.0], dtype=torch.float32)
        out = safe_arcsinh(x)
        assert out.dtype == torch.float32

    def test_safe_log_positive(self) -> None:
        x = torch.tensor([1.0, 10.0, 100.0])
        out = safe_log(x)
        expected = torch.log(x)
        assert torch.allclose(out, expected, rtol=1e-6)

    def test_safe_log_zero_clamped(self) -> None:
        x = torch.tensor([0.0, 1.0])
        out = safe_log(x)
        assert not torch.isinf(out[0])
        assert out[0] > -50  # roughly log(1e-9) in float64

    def test_safe_log_zero_finite(self) -> None:
        x = torch.tensor([0.0])
        out = safe_log(x)
        assert torch.isfinite(out).all()

    def test_safe_log_preserves_dtype(self) -> None:
        x = torch.tensor([1.0, 2.0], dtype=torch.float32)
        out = safe_log(x)
        assert out.dtype == torch.float32


# ---------------------------------------------------------------------------
# estimate_background and zscale_limits
# ---------------------------------------------------------------------------


class TestEstimateBackground:
    def test_normal_distribution(self) -> None:
        x = torch.randn(4, 64, 64) * 5 + 100
        med, std = estimate_background(x)
        assert med.shape == (4, 1, 1)
        assert std.shape == (4, 1, 1)
        # Median should be near 100, std near 5*1.4826
        assert abs(med.mean().item() - 100) < 3
        assert abs(std.mean().item() - 5 * 1.4826) < 3

    def test_constant_image(self) -> None:
        x = torch.ones(4, 64, 64) * 42.0
        med, std = estimate_background(x)
        assert torch.allclose(med, torch.tensor(42.0), atol=1e-5)
        assert torch.all(std < 1e-5)

    def test_mask_excludes_pixels_from_median(self) -> None:
        # 5x5 image: values 1..25, mask out the central 3x3 (values 7..19)
        x = torch.arange(1, 26, dtype=torch.float32).reshape(1, 5, 5)
        mask = torch.ones(1, 5, 5, dtype=torch.bool)
        mask[0, 1:4, 1:4] = False  # exclude central 3x3
        med, _ = estimate_background(x, dim=(-2, -1), mask=mask)
        # Only edge pixels (16 values: 1..6, 20..25, 11..15, 16..19... actually
        # the 16 border values) should contribute to median.
        # Border values: row0 (1-5), row4 (21-25), col0 from rows1-3 (6,11,16),
        # col4 from rows1-3 (10,15,20). Sorted: 1,2,3,4,5,6,10,11,15,16,20,21,22,23,24,25,26?
        # Wait, with 5x5 = 25 values, masking 3x3=9 leaves 16. Values 1-25.
        # Border: [1,2,3,4,5, 6,10, 11,15, 16,20, 21,22,23,24,25]
        # Interpolated median of these 16 values = (11+15)/2 = 13,
        # matching numpy.median instead of torch.median's lower-middle 11.
        assert abs(med.item() - 13.0) < 1e-6


class TestZScaleLimits:
    def test_returns_valid_range(self) -> None:
        x = torch.randn(4, 64, 64) * 5 + 100
        z1, z2 = zscale_limits(x)
        assert torch.all(z1 < z2)

    def test_constant_image_fallback(self) -> None:
        x = torch.ones(4, 64, 64) * 42.0
        z1, z2 = zscale_limits(x)
        assert torch.all(z1 < z2)  # fallback adds 1e-6


def _iraf_cases() -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
    g = torch.Generator().manual_seed(0)
    img = torch.randn(40, 40, generator=g, dtype=torch.float64) * 10 + 100
    one_nan = img.clone()
    one_nan[3, 7] = float("nan")
    masked = torch.ones(40, 40, dtype=torch.bool)
    masked[0, 0] = False
    masked[10:14, 5:30] = False
    half_nan = img.clone()
    half_nan[:, :20] = float("nan")
    # 3600 pixels, 1800 finite: the stride must come from the finite count.
    big = torch.randn(60, 60, generator=g, dtype=torch.float64) * 3 + 50
    big[:, ::2] = float("nan")
    return {
        "clean": (img, None),
        "one_nan": (one_nan, None),
        "masked": (img, masked),
        "half_nan": (half_nan, None),
        "strided_nan": (big, None),
    }


class TestZScaleIrafParity:
    """``algorithm="iraf"`` matches astropy's ZScaleInterval with NaN/masks."""

    @pytest.mark.parametrize("case", list(_iraf_cases()))
    def test_matches_reference(self, case: str) -> None:
        x, mask = _iraf_cases()[case]
        ref_in = x.clone()
        if mask is not None:
            ref_in[~mask] = float("nan")
        expected = iraf_zscale_naive(ref_in.numpy())
        z1, z2 = zscale_limits(x, algorithm="iraf", mask=mask)
        assert (float(z1), float(z2)) == pytest.approx(expected, rel=1e-9)

    def test_batched_groups_with_different_valid_counts(self) -> None:
        cases = _iraf_cases()
        stack = torch.stack(
            [cases["clean"][0], cases["one_nan"][0], cases["half_nan"][0]]
        )
        z1, z2 = zscale_limits(stack, algorithm="iraf")
        for i in range(stack.shape[0]):
            expected = iraf_zscale_naive(stack[i].numpy())
            got = (float(z1[i]), float(z2[i]))
            assert got == pytest.approx(expected, rel=1e-9)

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="MPS not available"
    )
    def test_runs_on_mps(self) -> None:
        x, _ = _iraf_cases()["one_nan"]
        x = x.to(torch.float32)
        cpu = zscale_limits(x, algorithm="iraf")
        mps = zscale_limits(x.to("mps"), algorithm="iraf")
        for c, m in zip(cpu, mps):
            assert m.device.type == "mps"
            assert torch.allclose(c, m.cpu(), rtol=1e-4)
        y = ZScaleNormalize(algorithm="iraf")(x.to("mps"))
        assert y.device.type == "mps"


# ---------------------------------------------------------------------------
# FITSTransform base and Compose
# ---------------------------------------------------------------------------


class TestFITSTransform:
    def test_raises_not_implemented(self) -> None:
        t = FITSTransform()
        with pytest.raises(NotImplementedError):
            t.forward(torch.zeros(3))
        with pytest.raises(NotImplementedError):
            t.inverse(torch.zeros(3))

    def test_call_delegates(self) -> None:
        class Dummy(FITSTransform):
            def forward(
                self, x: "torch.Tensor", mask: "torch.Tensor | None" = None
            ) -> "torch.Tensor":
                return x + 1

            def inverse(
                self, x: "torch.Tensor", mask: "torch.Tensor | None" = None
            ) -> "torch.Tensor":
                return x - 1

        d = Dummy()
        assert d(torch.tensor(1.0)).item() == 2.0
        assert d.inverse(torch.tensor(2.0)).item() == 1.0


class TestCompose:
    def test_forward_chain(self) -> None:
        class AddOne(FITSTransform):
            def forward(
                self, x: "torch.Tensor", mask: "torch.Tensor | None" = None
            ) -> "torch.Tensor":
                return x + 1

            def inverse(
                self, x: "torch.Tensor", mask: "torch.Tensor | None" = None
            ) -> "torch.Tensor":
                return x - 1

        c = Compose([AddOne(), AddOne(), AddOne()])
        assert c(torch.tensor(0.0)).item() == 3.0

    def test_inverse_reverses_chain(self) -> None:
        class MulTwo(FITSTransform):
            def forward(
                self, x: "torch.Tensor", mask: "torch.Tensor | None" = None
            ) -> "torch.Tensor":
                return x * 2

            def inverse(
                self, x: "torch.Tensor", mask: "torch.Tensor | None" = None
            ) -> "torch.Tensor":
                return x / 2

        c = Compose([MulTwo(), MulTwo()])
        x = torch.tensor(5.0)
        fwd = c.forward(x)
        assert fwd.item() == 20.0
        inv = c.inverse(fwd)
        assert torch.allclose(inv, x)

    def test_len_and_getitem(self) -> None:
        class Id(FITSTransform):
            def forward(
                self, x: "torch.Tensor", mask: "torch.Tensor | None" = None
            ) -> "torch.Tensor":
                return x

            def inverse(
                self, x: "torch.Tensor", mask: "torch.Tensor | None" = None
            ) -> "torch.Tensor":
                return x

        c = Compose([Id(), Id(), Id()])
        assert len(c) == 3
        assert c[0] is c.transforms[0]


# ---------------------------------------------------------------------------
# Stateless stretch transforms (exact roundtrip)
# ---------------------------------------------------------------------------


class TestArcsinhStretch:
    def test_roundtrip_identity(self) -> None:
        x = _make_tensor((3, 32, 32), kind="uniform") + 1.0
        t = ArcsinhStretch(a=1.0)
        restored = t.inverse(t.forward(x))
        # A rounded float32 at arcsinh(101) = 5.3 is off by up to 2.4e-7, which
        # sinh makes 2.4e-5; 1 of 400 random images had 5.0e-5 and more.
        err = (x - restored).abs().max().item()
        assert err < 1e-4, f"roundtrip error {err} too large"

    def test_output_in_range(self) -> None:
        x = torch.linspace(0, 100, 1000).reshape(10, 100)
        t = ArcsinhStretch(a=1.0)
        out = t.forward(x)
        assert out.min() >= 0
        assert torch.isfinite(out).all()

    def test_different_a_values(self) -> None:
        x = _make_tensor((2, 16, 16), kind="uniform") + 1.0
        for a in [0.01, 0.1, 1.0, 10.0]:
            t = ArcsinhStretch(a=a)
            restored = t.inverse(t.forward(x))
            err = (x - restored).abs().max().item()
            assert err < 1e-4, f"a={a}: roundtrip error {err}"

    def test_preserves_dtype(self) -> None:
        x = torch.randn(4, 32, 32, dtype=torch.float32) * 10
        t = ArcsinhStretch()
        out = t.forward(x)
        assert out.dtype == torch.float32
        inv = t.inverse(out)
        assert inv.dtype == torch.float32

    def test_negative_inputs(self) -> None:
        x = torch.tensor([-10.0, -1.0, 0.0, 1.0, 10.0])
        t = ArcsinhStretch(a=1.0)
        out = t.forward(x)
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-5)

    def test_rejects_non_positive_a(self) -> None:
        """ArcsinhStretch(a=0) and a<0 must raise ValueError (silent NaN otherwise)."""
        with pytest.raises(ValueError, match="must be > 0"):
            ArcsinhStretch(a=0.0)
        with pytest.raises(ValueError, match="must be > 0"):
            ArcsinhStretch(a=-1.0)


class TestLogStretch:
    def test_roundtrip_identity(self) -> None:
        x = torch.linspace(1, 1000, 100)
        t = LogStretch(a=1000.0)
        restored = t.inverse(t.forward(x))
        # log10->pow10 roundtrip through float64 has limited float32 precision
        err = (x - restored).abs().max().item()
        assert err < 2e-3, f"roundtrip error {err}"

    def test_negative_clamped(self) -> None:
        x = torch.tensor([-5.0, 0.0, 5.0])
        t = LogStretch(a=1000.0)
        out = t.forward(x)
        # Negative values should be clamped to 0, producing the same result as x=0
        assert out[0].item() == out[1].item()
        # Positive values produce a larger result
        assert out[2].item() > out[1].item()

    def test_preserves_dtype(self) -> None:
        x = torch.rand(4, 32, 32, dtype=torch.float32) * 100
        t = LogStretch()
        out = t.forward(x)
        assert out.dtype == torch.float32

    def test_rejects_non_positive_a(self) -> None:
        """LogStretch(a=0) and a<0 must raise ValueError (silent NaN otherwise)."""
        with pytest.raises(ValueError, match="must be > 0"):
            LogStretch(a=0.0)
        with pytest.raises(ValueError, match="must be > 0"):
            LogStretch(a=-1.0)

    def test_float16_does_not_overflow(self) -> None:
        x = torch.tensor([100.0], dtype=torch.float16)
        t = LogStretch(a=1000.0)
        out = t.forward(x)
        ref = t.forward(x.float())
        assert torch.isfinite(out).all()
        assert torch.allclose(out.float(), ref, rtol=1e-3, atol=1e-3)


class TestSqrtStretch:
    def test_roundtrip_identity(self) -> None:
        x = torch.linspace(1, 100, 100)
        t = SqrtStretch()
        restored = t.inverse(t.forward(x))
        assert torch.allclose(restored, x, rtol=1e-5)

    def test_negative_clamped(self) -> None:
        x = torch.tensor([-5.0, 0.0, 5.0])
        t = SqrtStretch()
        out = t.forward(x)
        assert out[0] == 0.0
        assert out[1] == 0.0
        assert out[2] > 0.0


# ---------------------------------------------------------------------------
# Stateful normalizer transforms
# ---------------------------------------------------------------------------


class TestZScaleNormalize:
    def test_roundtrip_identity(self) -> None:
        x = _make_tensor((4, 32, 32), kind="normal")
        t = ZScaleNormalize()
        restored = t.inverse(t.forward(x))
        err = (x - restored).abs().max().item()
        assert err < 2e-5

    def test_output_in_01_range(self) -> None:
        x = _make_tensor((4, 32, 32), kind="normal")
        t = ZScaleNormalize()
        out = t.forward(x)
        # Most values should be in [0, 1], but some outliers may be outside
        # due to the contrast-based limits
        assert out.min() >= -0.5
        assert out.max() <= 1.5

    def test_inverse_without_forward_raises(self) -> None:
        t = ZScaleNormalize()
        with pytest.raises(RuntimeError, match="prior forward"):
            t.inverse(torch.zeros(3))

    def test_constant_image(self) -> None:
        x = torch.ones(4, 32, 32) * 42.0
        t = ZScaleNormalize()
        out = t.forward(x)
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-5)

    def test_mask_no_mask_gives_same_result(self) -> None:
        """Mask=None should produce identical result to no mask passed."""
        x = _make_tensor((4, 32, 32), kind="normal")
        t1 = ZScaleNormalize()
        t2 = ZScaleNormalize()
        out1 = t1.forward(x, mask=None)
        out2 = t2.forward(x)
        assert torch.allclose(out1, out2, atol=1e-7)


class TestRobustNormalize:
    def test_roundtrip_identity(self) -> None:
        x = _make_tensor((4, 32, 32), kind="normal")
        t = RobustNormalize()
        restored = t.inverse(t.forward(x))
        err = (x - restored).abs().max().item()
        assert err < 2e-5

    def test_near_zero_median(self) -> None:
        x = _make_tensor((4, 32, 32), kind="normal")
        t = RobustNormalize()
        out = t.forward(x)
        # After robust normalization, the median should be near zero
        for i in range(4):
            assert abs(out[i].median().item()) < 0.1

    def test_inverse_without_forward_raises(self) -> None:
        t = RobustNormalize()
        with pytest.raises(RuntimeError, match="prior forward"):
            t.inverse(torch.zeros(3))

    def test_constant_image(self) -> None:
        x = torch.ones(4, 32, 32) * 42.0
        t = RobustNormalize()
        out = t.forward(x)
        # All values should be ~0 after normalization (image is flat)
        assert out.abs().max() < 1e-5


class TestBackgroundSubtract:
    def test_roundtrip_identity(self) -> None:
        x = _make_tensor((4, 32, 32), kind="normal")
        t = BackgroundSubtract()
        restored = t.inverse(t.forward(x))
        err = (x - restored).abs().max().item()
        assert err < 2e-5

    def test_subtracts_median(self) -> None:
        x = torch.ones(4, 64, 64) * 5.0
        x[0, 0, 0] = 100.0  # outlier
        t = BackgroundSubtract()
        out = t.forward(x)
        # Most values should be near 0 after subtraction
        median_after = out.median().item()
        assert abs(median_after) < 0.5

    def test_inverse_without_forward_raises(self) -> None:
        t = BackgroundSubtract()
        with pytest.raises(RuntimeError, match="prior forward"):
            t.inverse(torch.zeros(3))


class TestPercentileClipNormalize:
    def test_roundtrip_identity(self) -> None:
        # PercentileClipNormalize is lossy when percentiles clip values.
        # Use 0/100 to avoid clipping (full range, exact roundtrip).
        x = _make_tensor((4, 32, 32), kind="uniform")
        t = PercentileClipNormalize(lower_pct=0, upper_pct=100)
        restored = t.inverse(t.forward(x))
        err = (x - restored).abs().max().item()
        assert err < 2e-5

    def test_output_range(self) -> None:
        x = _make_tensor((4, 32, 32), kind="normal")
        t = PercentileClipNormalize(lower_pct=0, upper_pct=100)
        out = t.forward(x)
        assert out.min() >= -1e-6
        assert out.max() <= 1.0 + 1e-6

    def test_clips_outliers(self) -> None:
        x = torch.zeros(10, 10)
        x[0, 0] = 1e6  # extreme outlier
        t = PercentileClipNormalize(lower_pct=10, upper_pct=90)
        out = t.forward(x)
        # After clipping, the outlier should be clamped
        assert out[0, 0].item() <= 1.0

    def test_inverse_without_forward_raises(self) -> None:
        t = PercentileClipNormalize()
        with pytest.raises(RuntimeError, match="prior forward"):
            t.inverse(torch.zeros(3))

    def test_constant_image(self) -> None:
        x = torch.ones(4, 32, 32) * 42.0
        t = PercentileClipNormalize(lower_pct=0, upper_pct=100)
        out = t.forward(x)
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-4)

    def test_per_channel(self) -> None:
        x = torch.stack(
            [
                torch.randn(64, 64) * 10 + 100,
                torch.randn(64, 64) * 2 + 10,
            ]
        )
        t = PercentileClipNormalize(lower_pct=5, upper_pct=95, dim=(-2, -1))
        out = t.forward(x)
        # Each channel should be independently normalized to [0, 1]
        assert out.shape == (2, 64, 64)
        for c in range(2):
            assert out[c].max() <= 1.0 + 1e-6
            assert out[c].min() >= -1e-6


class TestMinMaxNormalize:
    def test_roundtrip_identity(self) -> None:
        x = _make_tensor((4, 32, 32), kind="uniform")
        t = MinMaxNormalize()
        restored = t.inverse(t.forward(x))
        err = (x - restored).abs().max().item()
        assert err < 2e-5

    def test_output_range(self) -> None:
        x = _make_tensor((4, 32, 32), kind="normal")
        t = MinMaxNormalize()
        out = t.forward(x)
        assert out.min() >= -1e-6
        assert out.max() <= 1.0 + 1e-6

    def test_constant_image(self) -> None:
        x = torch.ones(4, 32, 32) * 42.0
        t = MinMaxNormalize()
        out = t.forward(x)
        # Constant image normalizes to all zeros (vmin == 42, vmax ≈ 42 + 1e-6)
        assert out.abs().max() < 1e-5

    def test_inverse_without_forward_raises(self) -> None:
        t = MinMaxNormalize()
        with pytest.raises(RuntimeError, match="prior forward"):
            t.inverse(torch.zeros(3))


class TestMaskNanRoundtrip:
    """Verify transforms handle NaN-contaminated data correctly with masks."""

    def test_nan_roundtrip_with_mask(self) -> None:
        """NaN pixels excluded from stats, remain NaN in output, roundtrip works."""
        x = _make_tensor((4, 32, 32), kind="normal")
        # Inject NaN at known positions
        x[0, 0, 0] = float("nan")
        x[2, 15, 15] = float("nan")
        # Build a valid mask that excludes the NaN positions
        mask = torch.ones_like(x, dtype=torch.bool)
        mask[0, 0, 0] = False
        mask[2, 15, 15] = False

        t = MinMaxNormalize()
        out = t.forward(x, mask=mask)
        # NaN pixels should stay NaN in the output
        assert torch.isnan(out[0, 0, 0])
        assert torch.isnan(out[2, 15, 15])
        # Valid pixels should be normalized to [0, 1]
        valid_out = out[~torch.isnan(out)]
        assert valid_out.min() >= -1e-6
        assert valid_out.max() <= 1.0 + 1e-6

        # Roundtrip: NaN positions excluded from min/max so inversion works
        restored = t.inverse(out)
        assert torch.isnan(restored[0, 0, 0])
        assert torch.isnan(restored[2, 15, 15])
        # Non-NaN values should roundtrip
        valid_x = x[mask]
        valid_restored = restored[mask]
        assert torch.allclose(valid_restored, valid_x, atol=1e-4)


# ---------------------------------------------------------------------------
# FITSHeaderScale
# ---------------------------------------------------------------------------


class TestFITSHeaderScale:
    def test_roundtrip_identity(self) -> None:
        x = torch.tensor([1.0, 2.0, 3.0])
        t = FITSHeaderScale(bscale=2.0, bzero=10.0)
        physical = t.forward(x)
        expected = torch.tensor([12.0, 14.0, 16.0])
        assert torch.allclose(physical, expected)
        restored = t.inverse(physical)
        assert torch.allclose(restored, x)

    def test_from_header(self) -> None:
        header: dict[str, object] = {"BSCALE": 0.5, "BZERO": 100.0}
        t = FITSHeaderScale.from_header(header)
        assert t.bscale == 0.5
        assert t.bzero == 100.0

    def test_from_header_defaults(self) -> None:
        header: dict[str, object] = {}
        t = FITSHeaderScale.from_header(header)
        assert t.bscale == 1.0
        assert t.bzero == 0.0

    def test_identity_noop(self) -> None:
        x = torch.tensor([1.0, 2.0, 3.0])
        t = FITSHeaderScale(bscale=1.0, bzero=0.0)
        out = t.forward(x)
        assert out.data_ptr() == x.data_ptr()  # same tensor, no copy
        inv = t.inverse(x)
        assert inv.data_ptr() == x.data_ptr()

    def test_preserves_int_dtype(self) -> None:
        x = torch.tensor([1, 2, 3], dtype=torch.int32)
        t = FITSHeaderScale(bscale=1.0, bzero=0.0)
        out = t.forward(x)
        assert out.dtype == torch.int32
        assert out.data_ptr() == x.data_ptr()

    def test_bscale_only(self) -> None:
        x = torch.tensor([1.0, 2.0])
        t = FITSHeaderScale(bscale=10.0, bzero=0.0)
        physical = t.forward(x)
        assert torch.allclose(physical, torch.tensor([10.0, 20.0]))
        assert torch.allclose(t.inverse(physical), x)

    def test_bzero_only(self) -> None:
        x = torch.tensor([1.0, 2.0])
        t = FITSHeaderScale(bscale=1.0, bzero=100.0)
        physical = t.forward(x)
        assert torch.allclose(physical, torch.tensor([101.0, 102.0]))
        assert torch.allclose(t.inverse(physical), x)

    @pytest.mark.parametrize("scale", [(2.0, 10.0), (1.0, 0.0)])
    def test_state_is_checked_once_per_call(self, monkeypatch, scale) -> None:
        """forward() used to validate a payload's state there and again
        in view(); each forward/inverse now checks it exactly once."""
        import torchfits.transforms.base as base_mod
        import torchfits.transforms.fits_meta as meta_mod

        calls: list[str] = []
        real = meta_mod.check_state

        def counting(*args, **kwargs):
            calls.append(args[2])
            return real(*args, **kwargs)

        monkeypatch.setattr(meta_mod, "check_state", counting)
        monkeypatch.setattr(base_mod, "check_state", counting)
        t = FITSHeaderScale(bscale=scale[0], bzero=scale[1])
        payload = {"flux": torch.tensor([1.0, 2.0]), "state": "stored"}
        out = t.forward(payload)
        assert len(calls) == 1
        calls.clear()
        t.inverse(out)
        # The inverse wrapper owns the state rule: the identity inverse returns
        # without a check, a real inverse checks once in view().
        assert len(calls) == (0 if scale == (1.0, 0.0) else 1)
        calls.clear()
        t.forward(torch.tensor([1.0]))
        assert len(calls) == 1
        from torchfits.transforms import DataStateError

        with pytest.raises(DataStateError):
            t.forward({"flux": torch.tensor([1.0]), "state": "physical"})


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_single_pixel_image(self) -> None:
        x = torch.tensor([[42.0]])
        transforms = [
            ArcsinhStretch(),
            ZScaleNormalize(dim=(-2, -1)),
            RobustNormalize(dim=(-2, -1)),
            BackgroundSubtract(dim=(-2, -1)),
            PercentileClipNormalize(dim=(-2, -1)),
            MinMaxNormalize(dim=(-2, -1)),
        ]
        for t in transforms:
            out = t.forward(x)
            assert out.shape == (1, 1), f"{t}: shape mismatch"
            restored = t.inverse(out)
            assert torch.allclose(restored, x, atol=1e-4), f"{t}: roundtrip failed"

    def test_1d_vector(self) -> None:
        x = torch.linspace(0, 100, 50)
        t = RobustNormalize(dim=(-1,))
        restored = t.inverse(t.forward(x))
        err = (x - restored).abs().max().item()
        assert err < 2e-5

    def test_3d_cube(self) -> None:
        x = _make_tensor((2, 32, 32), kind="uniform")
        t = ZScaleNormalize(dim=(-2, -1))
        out = t.forward(x)
        assert out.shape == (2, 32, 32)
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-5)

    def test_batched_4d(self) -> None:
        x = _make_tensor((4, 3, 64, 64), kind="normal")
        t = Compose([BackgroundSubtract(dim=(-2, -1)), ArcsinhStretch(a=0.1)])
        out = t.forward(x)
        assert out.shape == (4, 3, 64, 64)
        restored = t.inverse(out)
        # arcsinh + bg-subtract roundtrip through float64
        err = (x - restored).abs().max().item()
        assert err < 5e-4, f"batch roundtrip error {err} too large"

    def test_zero_std_image(self) -> None:
        x = torch.ones(4, 32, 32) * 10.0
        t = ZScaleNormalize()
        out = t.forward(x)
        # Should not crash and should produce finite output
        assert torch.isfinite(out).all()

    def test_extreme_dynamic_range(self) -> None:
        x = torch.ones(64, 64) * 1e-10
        x[32, 32] = 1e10
        t = ArcsinhStretch(a=1.0)
        out = t.forward(x)
        assert torch.isfinite(out).all()
        restored = t.inverse(out)
        # High DR may lose some precision in float32, but should be close
        rel_err = ((x - restored).abs() / (x.abs() + 1e-30)).max().item()
        assert rel_err < 1e-4  # float64 roundtrip preserves precision well

    def test_int16_tensor(self) -> None:
        x = torch.randint(-100, 100, (4, 32, 32), dtype=torch.int16)
        t = MinMaxNormalize(dim=(-2, -1))
        # Should convert to float internally and work
        out = t.forward(x.float())
        assert out.min() >= -1e-6
        assert out.max() <= 1.0 + 1e-6

    def test_compose_with_stateful_transforms(self) -> None:
        """Verify Compose chains stateful transforms correctly."""
        x = _make_tensor((4, 32, 32), kind="normal")
        c = Compose(
            [
                BackgroundSubtract(),
                RobustNormalize(),
                ZScaleNormalize(),
            ]
        )
        fwd = c.forward(x)
        assert fwd.shape == x.shape
        inv = c.inverse(fwd)
        err = (x - inv).abs().max().item()
        assert err < 2e-5


# ---------------------------------------------------------------------------
# SigmaClip
# ---------------------------------------------------------------------------


class TestIntegerInputDtypes:
    """Stats transforms must accept reader dtypes (UInt16 subsets etc.).

    ``read_subset`` returns BZERO-scaled FITS data as UInt16, and torch has
    no reduction kernels for the uint16/32/64 line; int dtypes must also
    not trip the inf/NaN sentinels.
    """

    def test_minmax_uint16(self) -> None:
        if not hasattr(torch, "uint16"):
            pytest.skip("torch.uint16 unavailable")
        x = torch.tensor([[3, 30000, 7], [9, 1, 20000]], dtype=torch.uint16).unsqueeze(
            0
        )
        out = MinMaxNormalize()(x)
        assert out.dtype == torch.float32
        assert out.min() >= -1e-6
        assert out.max() <= 1.0 + 1e-6
        assert out[0, 0, 1].item() > 0.99

    def test_percentile_int32(self) -> None:
        x = torch.randint(0, 1000, (2, 16, 16), dtype=torch.int32)
        out = PercentileClipNormalize(lower_pct=5.0, upper_pct=95.0)(x)
        assert out.dtype == torch.float32
        assert out.min() >= -1e-6
        assert out.max() <= 1.0 + 1e-6

    def test_robust_normalize_int64(self) -> None:
        x = torch.randint(0, 1000, (2, 16, 16), dtype=torch.int64)
        out = RobustNormalize()(x)
        assert out.dtype == torch.float64  # int64 keeps precision as f64

    def test_sigma_clip_int32_promotes_float(self) -> None:
        x = torch.full((2, 8, 8), 50, dtype=torch.int32)
        x[0, 0, 0] = 1000
        out = SigmaClip(n_sigma=3.0, max_iter=5)(x)
        assert out.dtype == torch.float32
        assert out[0, 0, 0].item() < 100.0

    def test_median_fill_int32(self) -> None:
        x = torch.full((2, 8, 8), 50, dtype=torch.int32)
        x[0, 0, 0] = 1000
        out = SigmaClip(n_sigma=3.0, max_iter=5, fill="median")(x)
        assert out.dtype == torch.float32
        assert abs(out[0, 0, 0].item() - 50.0) < 1.0

    def test_masked_int_minmax(self) -> None:
        """A mask means *no data*: excluded pixels come back NaN, not scaled.

        The 300 is masked out, so it is in neither the [5, 200] statistics nor
        the result. That is the whole point of the mask: it kept a garbage
        pixel out of the limits, and returning it as a huge finite value would
        hand the caller back the very artefact they excluded.
        """
        x = torch.tensor([[5, 200, 300]], dtype=torch.int16).unsqueeze(0)
        mask = torch.tensor([[[True, True, False]]])
        out = MinMaxNormalize()(x, mask=mask)
        assert out.dtype == torch.float32
        assert abs(out[0, 0, 0].item() - 0.0) < 1e-5
        assert abs(out[0, 0, 1].item() - 1.0) < 1e-5
        assert torch.isnan(out[0, 0, 2])
        # Note the old third assertion here (`out[0, 0, 2] > 1.0`, "the
        # transform doesn't clip") was only reachable *because* the masked
        # pixel was still transformed: vmin/vmax come from the valid pixels,
        # so an unmasked value is always inside [0, 1] and the property is
        # now vacuous rather than violated.

    def test_estimate_background_uint16(self) -> None:
        if not hasattr(torch, "uint16"):
            pytest.skip("torch.uint16 unavailable")
        x = torch.tensor([[10, 11, 12, 5000]], dtype=torch.uint16).unsqueeze(0)
        from torchfits.transforms.helpers import estimate_background

        med, std = estimate_background(x, dim=(-2, -1))
        assert med.dtype == torch.float32
        assert med[0, 0, 0].item() > 10.0  # median of the background columns


class TestSigmaClip:
    def test_removes_outliers(self) -> None:
        x = torch.ones(10, 10) * 5.0
        x[0, 0] = 100.0  # extreme outlier
        t = SigmaClip(n_sigma=3.0, max_iter=5)
        out = t.forward(x)
        # The outlier should be replaced with the mean (~5)
        assert out[0, 0].item() < 10.0

    def test_no_clipping_on_clean_data(self) -> None:
        x = _make_tensor((4, 32, 32), kind="normal")
        t = SigmaClip(n_sigma=10.0, max_iter=3)
        out = t.forward(x)
        # With n_sigma=10, almost nothing should be clipped — values very close
        assert (out - x).abs().max().item() < 0.5

    def test_inverse_raises(self) -> None:
        t = SigmaClip()
        with pytest.raises(RuntimeError, match="irrecoverable"):
            t.inverse(torch.zeros(3))

    def test_constant_image(self) -> None:
        x = torch.ones(4, 32, 32) * 42.0
        t = SigmaClip()
        out = t.forward(x)
        assert torch.allclose(out, x, atol=1e-5)

    def test_per_channel(self) -> None:
        x = torch.randn(4, 32, 32) * 5 + 10
        t = SigmaClip(dim=(-2, -1))
        out = t.forward(x)
        assert out.shape == (4, 32, 32)
        assert torch.isfinite(out).all()

    def test_median_fill(self) -> None:
        x = torch.ones(10, 10) * 5.0
        x[0, 0] = 100.0
        t = SigmaClip(n_sigma=3.0, fill="median")
        out = t.forward(x)
        assert out[0, 0].item() < 10.0


# ---------------------------------------------------------------------------
# FITSHeaderNormalize
# ---------------------------------------------------------------------------


class TestFITSHeaderNormalize:
    def test_int16_scales_to_01(self) -> None:
        header: dict[str, object] = {"BITPIX": 16, "BSCALE": 1.0, "BZERO": 0.0}
        x = torch.tensor([-32768, 0, 32767], dtype=torch.float32)
        t = FITSHeaderNormalize(header)
        out = t.forward(x)
        assert out.min() >= 0
        assert out.max() <= 1.0
        assert out[1].item() == pytest.approx(0.5, abs=0.01)

    def test_int16_with_bzero(self) -> None:
        header: dict[str, object] = {"BITPIX": 16, "BSCALE": 1.0, "BZERO": 32768.0}
        x = torch.tensor([0.0, 32768.0, 65535.0])
        t = FITSHeaderNormalize(header)
        out = t.forward(x)
        assert out.min() >= 0
        assert out.max() <= 1.0
        # Physical range: [-32768, 32767] * 1.0 + 32768 = [0, 65535]
        assert out[1].item() == pytest.approx(0.5, abs=0.01)

    def test_roundtrip_int16(self) -> None:
        header: dict[str, object] = {"BITPIX": 16, "BSCALE": 2.0, "BZERO": 100.0}
        x = torch.tensor([0.0, 500.0, 65534.0])
        t = FITSHeaderNormalize(header)
        out = t.forward(x)
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-4)

    def test_float32_no_scale(self) -> None:
        header: dict[str, object] = {"BITPIX": -32}
        x = torch.randn(4, 32, 32)
        t = FITSHeaderNormalize(header, scale_floats=False)
        out = t.forward(x)
        assert torch.equal(out, x)

    def test_float32_with_scale(self) -> None:
        header: dict[str, object] = {"BITPIX": -32}
        x = _make_tensor((4, 32, 32), kind="uniform")
        t = FITSHeaderNormalize(header, scale_floats=True)
        out = t.forward(x)
        assert out.min() >= -1e-6
        assert out.max() <= 1.0 + 1e-6
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-5)

    def test_int32_keeps_counts_above_2_24(self) -> None:
        x = torch.tensor([2**24, 2**24 + 1], dtype=torch.int32)
        out = FITSHeaderNormalize({"BITPIX": 32})(x)
        assert out[0] != out[1]

    def test_uint8(self) -> None:
        header: dict[str, object] = {"BITPIX": 8, "BSCALE": 1.0, "BZERO": 0.0}
        x = torch.tensor([0.0, 128.0, 255.0])
        t = FITSHeaderNormalize(header)
        out = t.forward(x)
        assert out.min() >= 0
        assert out.max() <= 1.0
        assert out[1].item() == pytest.approx(0.5, abs=0.01)

    def test_bscale_zero_inverse_returns_the_zero_point(self) -> None:
        # BSCALE 0 maps every pixel to one physical value (BZERO): forward
        # gives 0, inverse gives BZERO back instead of ZeroDivisionError.
        t = FITSHeaderNormalize({"BITPIX": 16, "BSCALE": 0.0, "BZERO": 5.0})
        fwd = t.forward(torch.tensor([1.0, 2.0, 9.0]))
        assert fwd.tolist() == [0.0, 0.0, 0.0]
        assert t.inverse(fwd).tolist() == [5.0, 5.0, 5.0]
        payload = {"flux": fwd, "ivar": torch.full((3,), 2.0)}
        assert t.inverse(payload)["ivar"].tolist() == [2.0, 2.0, 2.0]

    def test_constant_float_frame_inverse_keeps_ivar(self) -> None:
        t = FITSHeaderNormalize({"BITPIX": -32}, scale_floats=True)
        payload = {"flux": torch.full((2, 2), 5.0), "ivar": torch.full((2, 2), 2.0)}
        out = t.forward(payload)
        assert out["flux"][0, 0].item() == 0.0
        assert out["ivar"][0, 0].item() == 2.0
        back = t.inverse(out)
        assert back["flux"][0, 0].item() == 5.0
        assert back["ivar"][0, 0].item() == 2.0  # was inf


# ---------------------------------------------------------------------------
# GlobalScalarNorm (linear, invertible)
# ---------------------------------------------------------------------------


class TestGlobalScalarNorm:
    def test_median_norm_roundtrip(self) -> None:
        x = torch.randn(4, 64, 64) * 10 + 100
        t = GlobalScalarNorm(stat="median")
        out = t.forward(x)
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-5)

    def test_max_norm(self) -> None:
        x = torch.rand(8, 32) * 50
        t = GlobalScalarNorm(stat="max")
        out = t.forward(x)
        assert out.max().item() <= 1.0 + 1e-6
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-5)

    def test_mean_norm(self) -> None:
        x = torch.rand(2, 100) + 1.0  # positive values, mean ~1.5
        t = GlobalScalarNorm(stat="mean")
        out = t.forward(x)
        # After dividing by mean, the output mean should be ~1
        assert abs(out.mean().item() - 1.0) < 0.1

    def test_rms_norm(self) -> None:
        x = torch.randn(2, 100)
        t = GlobalScalarNorm(stat="rms")
        out = t.forward(x)
        # RMS of normalized data should be ~1
        rms = torch.sqrt((out**2).mean())
        assert abs(rms.item() - 1.0) < 0.1

    def test_per_image_norm(self) -> None:
        x = torch.randn(4, 32, 32) * 5 + 20
        t = GlobalScalarNorm(stat="median", dim=(-2, -1))
        out = t.forward(x)
        for i in range(4):
            assert abs(out[i].median().item() - 1.0) < 0.1
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-5)

    def test_inverse_without_forward_raises(self) -> None:
        t = GlobalScalarNorm()
        with pytest.raises(RuntimeError, match="prior forward"):
            t.inverse(torch.zeros(3))

    def test_invalid_stat_raises(self) -> None:
        with pytest.raises(ValueError):
            GlobalScalarNorm(stat="invalid")


class TestInterquantileScale:
    def test_zero_preserving_scale_roundtrip(self) -> None:
        x = torch.randn(4, 64, 64) * 50.0 + 10.0
        # Include explicit zero to verify it stays zero
        x[0, 0, 0] = 0.0
        t = InterquantileScale(q_low=0.05, q_high=0.95, zero_preserving=True)
        out = t.forward(x)
        assert out[0, 0, 0].item() == 0.0
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-5)

    def test_multi_channel_color_invariance(self) -> None:
        # Multi-band scene: 3 bands with distinct flux levels
        # (e.g. g=100, r=200, i=300)
        g = torch.rand(32, 32) * 50.0 + 50.0
        r = g * 2.0  # constant color ratio r / g == 2.0
        i = g * 3.5  # constant color ratio i / g == 3.5
        cube = torch.stack([g, r, i], dim=0)  # [3, 32, 32]

        # Joint multi-channel scale: dim=None or dim=(-3, -2, -1)
        t = InterquantileScale(dim=None, zero_preserving=True)
        scaled = t.forward(cube)

        # Color ratios must be perfectly preserved
        ratio_rg_orig = r / g
        ratio_rg_scaled = scaled[1] / scaled[0]
        assert torch.allclose(ratio_rg_orig, ratio_rg_scaled, atol=1e-6)

        ratio_ig_orig = i / g
        ratio_ig_scaled = scaled[2] / scaled[0]
        assert torch.allclose(ratio_ig_orig, ratio_ig_scaled, atol=1e-6)

    def test_centered_mode_median_subtraction(self) -> None:
        x = torch.randn(2, 64, 64) * 20.0 + 500.0
        t = InterquantileScale(zero_preserving=False)
        out = t.forward(x)
        assert abs(out.median().item()) < 0.1
        restored = t.inverse(out)
        assert torch.allclose(restored, x, atol=1e-5)

    def test_companion_dict_payload(self) -> None:
        flux = torch.randn(3, 32, 32) * 10.0 + 20.0
        ivar = torch.ones_like(flux) * 0.5
        mask = torch.ones_like(flux, dtype=torch.bool)
        payload = {"flux": flux, "ivar": ivar, "mask": mask}

        t = InterquantileScale(zero_preserving=True)
        out = t.forward(payload)

        # Flux should be scaled by 1/s
        scale = t._last_scale
        assert torch.allclose(out["flux"], flux / scale, atol=1e-5)
        # IVAR should be scaled by s**2
        assert torch.allclose(out["ivar"], ivar * (scale**2), atol=1e-5)
        assert out["mask"] is mask

        # Inverse should restore original values
        restored = t.inverse(out)
        assert torch.allclose(restored["flux"], flux, atol=1e-5)
        assert torch.allclose(restored["ivar"], ivar, atol=1e-5)

    def test_mask_and_nan_awareness(self) -> None:
        x = torch.randn(32, 32) * 10.0 + 50.0
        x[0, 0] = float("nan")
        mask = torch.ones(32, 32, dtype=torch.bool)
        mask[0, 0] = False
        mask[0, 1] = False
        x[0, 1] = 999999.0  # masked outlier

        t = InterquantileScale(zero_preserving=True)
        out = t.forward(x, mask=mask)
        assert out is not None
        assert not torch.isnan(t._last_scale)
        assert t._last_scale.item() < 500.0  # Outlier ignored

    def test_constant_tensor_no_div_by_zero(self) -> None:
        x = torch.ones(16, 16) * 42.0
        t = InterquantileScale(eps=1e-6)
        out = t.forward(x)
        assert torch.isfinite(out).all()
        assert torch.allclose(t._last_scale, torch.tensor(1e-6))

    def test_eps_below_dtype_range_uses_positive_representable_floor(self) -> None:
        x = torch.ones(16, dtype=torch.float32)
        t = InterquantileScale(eps=1e-50)

        scale = t.compute_scale(x)
        out = t.forward(x)

        assert scale.item() == torch.finfo(torch.float32).tiny
        assert torch.isfinite(out).all()

    @pytest.mark.parametrize(
        "eps", [0.0, -1.0, float("nan"), float("inf"), float("-inf")]
    )
    def test_eps_must_be_finite_and_positive(self, eps: float) -> None:
        with pytest.raises(ValueError, match="eps must be finite and > 0"):
            InterquantileScale(eps=eps)

    def test_compute_scale_tensor_respects_dims_and_does_not_enable_inverse(
        self,
    ) -> None:
        x = torch.tensor([[0.0, 1.0, 2.0, 3.0], [10.0, 20.0, 30.0, 40.0]])
        original = x.clone()
        t = InterquantileScale(q_low=0.0, q_high=1.0, dim=(-1,))

        scale = t.compute_scale(x)

        assert torch.equal(scale, torch.tensor([[3.0], [30.0]]))
        assert torch.equal(x, original)
        with pytest.raises(RuntimeError, match="prior forward"):
            t.inverse(x)
        transformed = t.forward(x)
        assert torch.equal(t._last_scale, scale)
        assert torch.equal(transformed, x / scale)

    def test_compute_scale_uses_payload_mask_and_weighted_ivar(self) -> None:
        flux = torch.tensor([[0.0, 10.0, 20.0, 30.0], [100.0, 110.0, 120.0, 130.0]])
        ivar = torch.tensor([[4.0, 1.0, 1.0, 4.0], [1.0, 4.0, 4.0, 1.0]])
        mask = torch.ones_like(flux, dtype=torch.bool)
        payload = {"flux": flux, "ivar": ivar, "mask": mask}
        originals = {key: value.clone() for key, value in payload.items()}
        t = InterquantileScale(q_low=0.25, q_high=0.75, dim=(-1,), weighted=True)

        scale = t.compute_scale(payload)

        assert torch.equal(scale, torch.tensor([[30.0], [10.0]]))
        for key, original in originals.items():
            assert torch.equal(payload[key], original)

    def test_compute_scale_explicit_mask_overrides_payload_mask(self) -> None:
        flux = torch.tensor([0.0, 1.0, 2.0, 10.0])
        payload = Payload(flux=flux, mask=torch.tensor([True, True, True, False]))
        t = InterquantileScale(q_low=0.0, q_high=1.0)

        payload_scale = t.compute_scale(payload)
        explicit_scale = t.compute_scale(payload, mask=torch.ones(4, dtype=torch.bool))

        assert payload_scale.item() == pytest.approx(2.0)
        assert explicit_scale.item() == pytest.approx(10.0)

    def test_compute_scale_preserves_existing_forward_cache(self) -> None:
        x = torch.tensor([1.0, 2.0, 5.0])
        t = InterquantileScale(q_low=0.0, q_high=1.0, zero_preserving=False)
        scaled = t.forward(x)
        cached_scale = t._last_scale
        cached_offset = t._last_offset

        probe_scale = t.compute_scale(torch.tensor([0.0, 100.0]))

        assert probe_scale.item() == pytest.approx(100.0)
        assert t._last_scale is cached_scale
        assert t._last_offset is cached_offset
        assert torch.allclose(t.inverse(scaled), x)

    def test_invalid_quantiles_raises(self) -> None:
        with pytest.raises(ValueError, match="0.0 <= q_low < q_high <= 1.0"):
            InterquantileScale(q_low=0.9, q_high=0.1)

    def test_inverse_without_forward_raises(self) -> None:
        t = InterquantileScale()
        with pytest.raises(RuntimeError, match="prior forward"):
            t.inverse(torch.zeros(4))


# ---------------------------------------------------------------------------
# SigmaClip — zero-alloc buffer vs naive per-iteration-alloc parity tests
# ---------------------------------------------------------------------------


class TestSigmaClipVectorized:
    """Verify the zero-alloc buffer SigmaClip matches naive per-iteration alloc."""

    @staticmethod
    def _run_vectorized(
        x: torch.Tensor,
        n_sigma: float = 3.0,
        max_iter: int = 5,
        dim: tuple[int, ...] = (-2, -1),
        fill: str = "mean",
    ) -> torch.Tensor:
        """Run the real zero-alloc SigmaClip and return clipped output."""
        t = SigmaClip(n_sigma=n_sigma, max_iter=max_iter, dim=dim, fill=fill)
        return t.forward(x)

    def test_removes_single_outlier(self) -> None:
        """Single extreme outlier in a uniform field."""
        torch.manual_seed(42)
        x = torch.ones(10, 10) * 5.0
        x[0, 0] = 100.0
        vec = self._run_vectorized(x, dim=(-2, -1))
        ref = sigma_clip_naive(x, 3.0, 5, (-2, -1), "mean")
        assert torch.allclose(vec, ref, atol=1e-5, rtol=1e-5), (
            f"max diff: {(vec - ref).abs().max().item():.2e}"
        )
        # Outlier should be replaced with ~5
        assert vec[0, 0].item() < 10.0

    def test_clean_data_no_clipping(self) -> None:
        """Clean normal data with wide threshold — no clipping."""
        torch.manual_seed(42)
        x = torch.randn(4, 32, 32) * 5 + 100
        vec = self._run_vectorized(x, n_sigma=10.0, dim=(-2, -1))
        ref = sigma_clip_naive(x, 10.0, 3, (-2, -1), "mean")
        assert torch.allclose(vec, ref, atol=1e-5, rtol=1e-5), (
            f"max diff: {(vec - ref).abs().max().item():.2e}"
        )

    def test_per_channel(self) -> None:
        """Clipping computed independently per image (dim=-2,-1)."""
        torch.manual_seed(42)
        x = torch.randn(4, 16, 16) * 3 + 10
        x[0, 0, 0] = 50.0
        x[2, 0, 0] = -20.0
        vec = self._run_vectorized(x, dim=(-2, -1))
        ref = sigma_clip_naive(x, 3.0, 5, (-2, -1), "mean")
        assert torch.allclose(vec, ref, atol=1e-5, rtol=1e-5), (
            f"max diff: {(vec - ref).abs().max().item():.2e}"
        )

    def test_median_fill(self) -> None:
        """Fill clipped values with median instead of mean."""
        torch.manual_seed(42)
        x = torch.ones(8, 8) * 5.0
        x[0, 0] = 100.0
        x[1, 1] = -20.0
        vec = self._run_vectorized(x, dim=(-2, -1), fill="median")
        ref = sigma_clip_naive(x, 3.0, 5, (-2, -1), "median")
        assert torch.allclose(vec, ref, atol=1e-5, rtol=1e-5), (
            f"max diff: {(vec - ref).abs().max().item():.2e}"
        )

    def test_wide_threshold_noop(self) -> None:
        """Very wide sigma threshold: no pixels clipped → output == input."""
        torch.manual_seed(42)
        x = torch.randn(3, 32, 32) * 5 + 20
        vec = self._run_vectorized(x, n_sigma=100.0, dim=(-2, -1))
        ref = sigma_clip_naive(x, 100.0, 3, (-2, -1), "mean")
        assert torch.allclose(vec, ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(vec, x, atol=1e-4)

    def test_global_dim(self) -> None:
        """Global sigma-clip (no dim specified → all pixels considered)."""
        torch.manual_seed(42)
        x = torch.randn(32, 32) * 5 + 10
        x[0, 0] = 100.0
        vec = self._run_vectorized(x, dim=(), fill="mean")
        ref = sigma_clip_naive(x, 3.0, 5, (), "mean")
        assert torch.allclose(vec, ref, atol=1e-5, rtol=1e-5), (
            f"max diff: {(vec - ref).abs().max().item():.2e}"
        )

    def test_global_median_fill_replaces_outlier(self) -> None:
        x = torch.ones(8, 8)
        x[0, 0] = 1000.0
        out = SigmaClip(n_sigma=3.0, max_iter=5, dim=(), fill="median")(x)
        assert out[0, 0].item() != 1000.0
        assert abs(out[0, 0].item() - 1.0) < 1e-5

    def test_constant_image(self) -> None:
        """Constant image: std=0, no clipping."""
        x = torch.ones(4, 32, 32) * 42.0
        vec = self._run_vectorized(x, dim=(-2, -1))
        ref = sigma_clip_naive(x, 3.0, 5, (-2, -1), "mean")
        assert torch.allclose(vec, ref, atol=1e-5)
        assert torch.allclose(vec, x, atol=1e-5)


# ---------------------------------------------------------------------------
# AsymmetricSigmaClip (simple one-pass asymmetric outlier rejection)
# ---------------------------------------------------------------------------


class TestAsymmetricSigmaClip:
    def test_clips_positive_outliers(self) -> None:
        x = torch.randn(10, 10) * 2 + 5.0
        x[0, 0] = 100.0  # extreme positive outlier
        t = AsymmetricSigmaClip(n_low=3.0, n_high=3.0)
        out = t.forward(x)
        # Outlier should be replaced with median (~5)
        assert out[0, 0].item() < 10.0

    def test_clips_negative_outliers(self) -> None:
        x = torch.randn(10, 10) * 2 + 5.0
        x[0, 0] = -50.0  # extreme negative outlier
        t = AsymmetricSigmaClip(n_low=3.0, n_high=3.0)
        out = t.forward(x)
        # Outlier should be replaced with median (~5)
        assert out[0, 0].item() > 0.0

    def test_asymmetric_thresholds(self) -> None:
        # Data with real variance so MAD > 0
        x = torch.randn(10, 10) * 2 + 5.0
        x[0, 0] = -8.0  # mild negative outlier
        x[1, 1] = 12.0  # mild positive outlier
        # Aggressive low clipping (n_low=10 -> keep negative), tight high clipping (n_high=1)
        t = AsymmetricSigmaClip(n_low=10.0, n_high=1.0)
        out = t.forward(x)
        # Negative outlier should survive (n_low=10 is very permissive)
        assert out[0, 0].item() < 0.0
        # Positive outlier should be clipped (n_high=1 is very strict)
        assert abs(out[1, 1].item() - 5.0) < 3.0

    def test_no_clipping_on_clean_data(self) -> None:
        x = torch.randn(4, 32, 32) * 5 + 100
        t = AsymmetricSigmaClip(n_low=10.0, n_high=10.0)
        out = t.forward(x)
        # With n_sigma=10, almost nothing should be clipped
        assert (out - x).abs().max().item() < 0.5

    def test_inverse_raises(self) -> None:
        t = AsymmetricSigmaClip()
        with pytest.raises(RuntimeError, match="irrecoverable"):
            t.inverse(torch.zeros(3))

    def test_constant_image(self) -> None:
        x = torch.ones(4, 32, 32) * 42.0
        t = AsymmetricSigmaClip()
        out = t.forward(x)
        assert torch.allclose(out, x, atol=1e-5)

    def test_per_channel(self) -> None:
        x = torch.randn(4, 32, 32) * 5 + 10
        t = AsymmetricSigmaClip(dim=(-2, -1))
        out = t.forward(x)
        assert out.shape == (4, 32, 32)
        assert torch.isfinite(out).all()

    def test_invalid_n_raises(self) -> None:
        with pytest.raises(ValueError):
            AsymmetricSigmaClip(n_low=0)
        with pytest.raises(ValueError):
            AsymmetricSigmaClip(n_high=-1)

    def test_mask_excludes_pixels_from_background(self) -> None:
        """Mask forwarded to estimate_background changes the background estimate."""
        # 5x5 grid: 13 pixels at 100.0 (majority), 12 pixels at 0.0.
        # Without mask, median = 100.0 because >50% of pixels are 100.0.
        # With mask excluding the 100.0 values, median falls back to 0.0.
        x = torch.zeros(5, 5)
        x[:3, :] = 100.0  # rows 0-2: 15 pixels at 100.0
        x[3, 0] = 100.0  # 1 more = 16 out of 25 → majority

        # Mask: only the 8 pixels at 0.0 (rows 3-4, cols 1-4) are valid
        mask = torch.zeros(5, 5, dtype=torch.bool)
        mask[3:, 1:] = True

        t = AsymmetricSigmaClip(n_low=3.0, n_high=3.0)
        out = t.forward(x.clone(), mask=mask)

        # The mask reached estimate_background: unmasked, the 100.0 majority
        # *is* the background and those pixels survive untouched.
        unmasked = AsymmetricSigmaClip(n_low=3.0, n_high=3.0).forward(x.clone())
        assert abs(unmasked[0, 0].item() - 100.0) < 1e-3
        # Masked, those same pixels are no data at all rather than a value
        # scaled by a background they were excluded from.
        assert torch.isnan(out[0, 0])
        assert torch.isfinite(out[3:, 1:]).all()
        assert abs(out[4, 4].item()) < 1e-3


# ---------------------------------------------------------------------------
# FITSScaleColumns (table column TSCAL/TZERO scaling, invertible)
# ---------------------------------------------------------------------------


class TestFITSScaleColumns:
    def test_roundtrip(self) -> None:
        header: dict[str, object] = {
            "TFIELDS": 2,
            "TTYPE1": "FLUX",
            "TFORM1": "E",
            "TSCAL1": 0.001,
            "TZERO1": 0.0,
            "TTYPE2": "MAG",
            "TFORM2": "E",
            "TSCAL2": 1.0,
            "TZERO2": 25.0,
        }
        flux = torch.tensor([1000.0, 2000.0, 3000.0])
        mag = torch.tensor([10.0, 20.0, 30.0])
        x = {"FLUX": flux, "MAG": mag}
        t = FITSScaleColumns.from_header(header)
        out = t.forward(x)
        # Table TSCAL/TZERO arithmetic computes in float64, matching the
        # columns table.read_torch delivers.
        assert out["FLUX"].dtype == torch.float64
        # FLUX: physical = 0.001 * stored + 0 = [1.0, 2.0, 3.0]
        assert torch.allclose(
            out["FLUX"], torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        )
        # MAG: physical = 1.0 * stored + 25.0
        assert torch.allclose(
            out["MAG"], torch.tensor([35.0, 45.0, 55.0], dtype=torch.float64)
        )
        restored = t.inverse(out)
        assert torch.allclose(restored["FLUX"], flux.double())
        assert torch.allclose(restored["MAG"], mag.double())

    def test_empty_header(self) -> None:
        header: dict[str, object] = {}
        x = {"A": torch.randn(10)}
        t = FITSScaleColumns.from_header(header)
        out = t.forward(x)
        assert torch.equal(out["A"], x["A"])  # no-op

    def test_identity_scales_noop(self) -> None:
        header = {
            "TFIELDS": 1,
            "TTYPE1": "DATA",
            "TFORM1": "E",
            "TSCAL1": 1.0,
            "TZERO1": 0.0,
        }
        x = {"DATA": torch.randn(100)}
        t = FITSScaleColumns.from_header(header)
        out = t.forward(x)
        assert torch.equal(out["DATA"], x["DATA"])  # identity scales skipped

    def test_preserves_unrelated_columns(self) -> None:
        header = {
            "TFIELDS": 1,
            "TTYPE1": "FLUX",
            "TFORM1": "E",
            "TSCAL1": 2.0,
            "TZERO1": 10.0,
        }
        extra = torch.randn(5)
        x = {"FLUX": torch.ones(5), "EXTRA": extra}
        t = FITSScaleColumns.from_header(header)
        out = t.forward(x)
        assert torch.equal(out["EXTRA"], extra)  # unrelated column untouched
        assert "EXTRA" in out

    def test_preserves_int_dtype(self) -> None:
        header = {
            "TFIELDS": 1,
            "TTYPE1": "N",
            "TFORM1": "J",
            "TSCAL1": 1.0,
            "TZERO1": 0.0,
        }
        x = {"N": torch.tensor([1, 2, 3], dtype=torch.int32)}
        t = FITSScaleColumns.from_header(header)
        out = t.forward(x)
        assert out["N"].dtype == torch.int32

    def test_forward_with_mask_none(self) -> None:
        """FITSScaleColumns.forward accepts mask=None without error."""
        t = FITSScaleColumns({"FLUX": (0.5, 100.0)})
        data = {"FLUX": torch.tensor([1.0, 2.0, 3.0])}
        out = t.forward(data, mask=None)
        expected = torch.tensor([100.5, 101.0, 101.5], dtype=torch.float64)
        assert torch.allclose(out["FLUX"], expected)

    def test_forward_with_mask_tensor(self) -> None:
        """FITSScaleColumns.forward accepts a mask tensor (ignored for pointwise ops)."""
        t = FITSScaleColumns({"FLUX": (2.0, 0.0)})
        data = {"FLUX": torch.tensor([1.0, 2.0, 3.0])}
        mask = torch.ones(3, dtype=torch.bool)
        out = t.forward(data, mask=mask)
        expected = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float64)
        assert torch.allclose(out["FLUX"], expected)

    def test_inverse_with_mask_none(self) -> None:
        """FITSScaleColumns.inverse also accepts mask=None."""
        t = FITSScaleColumns({"FLUX": (0.5, 100.0)})
        physical = {"FLUX": torch.tensor([100.5, 101.0, 101.5])}
        out = t.inverse(physical, mask=None)
        expected = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        assert torch.allclose(out["FLUX"], expected)


# ---------------------------------------------------------------------------
# TNullToNan (table column TNULL sentinel → NaN, lossy)
# ---------------------------------------------------------------------------


class TestTNullToNan:
    def test_replaces_sentinel_with_nan(self) -> None:
        header = {"TFIELDS": 1, "TTYPE1": "FLUX", "TFORM1": "J", "TNULL1": -999}
        x = {"FLUX": torch.tensor([1, -999, 3], dtype=torch.int32)}
        t = TNullToNan.from_header(header)
        out = t.forward(x)
        # Integer columns promote to the table reader's NaN-carrying dtype
        assert out["FLUX"].dtype == torch.float64
        assert torch.isnan(out["FLUX"][1])
        assert out["FLUX"][0].item() == 1.0
        assert out["FLUX"][2].item() == 3.0

    def test_float_column_no_promotion(self) -> None:
        header = {"TFIELDS": 1, "TTYPE1": "VAL", "TFORM1": "E", "TNULL1": 0.0}
        x = {"VAL": torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)}
        t = TNullToNan.from_header(header)
        out = t.forward(x)
        assert out["VAL"].dtype == torch.float32  # already float, no promotion
        assert torch.isnan(out["VAL"][0])

    def test_empty_header(self) -> None:
        header: dict[str, object] = {}
        x = {"A": torch.randn(10)}
        t = TNullToNan.from_header(header)
        out = t.forward(x)
        assert torch.equal(out["A"], x["A"])  # no-op

    def test_nulls_only_on_specified_columns(self) -> None:
        header = {
            "TFIELDS": 2,
            "TTYPE1": "GOOD",
            "TFORM1": "J",
            "TTYPE2": "BAD",
            "TFORM2": "J",
            "TNULL2": -99,
        }
        x = {
            "GOOD": torch.tensor([1, -99, 3], dtype=torch.int32),
            "BAD": torch.tensor([1, -99, 3], dtype=torch.int32),
        }
        t = TNullToNan.from_header(header)
        out = t.forward(x)
        # GOOD has no TNULL, should be untouched
        assert out["GOOD"].dtype == torch.int32
        assert out["GOOD"][1].item() == -99
        # BAD has TNULL=-99, should be converted to NaN
        assert torch.isnan(out["BAD"][1])

    def test_inverse_raises(self) -> None:
        t = TNullToNan.from_header({})
        with pytest.raises(RuntimeError, match="lossy"):
            t.inverse({})

    def test_forward_with_mask_none(self) -> None:
        """TNullToNan.forward accepts mask=None without parameter shadowing."""
        t = TNullToNan({"FLUX": -999.0})
        data = {"FLUX": torch.tensor([1.0, -999.0, 3.0])}
        out = t.forward(data, mask=None)
        assert torch.isnan(out["FLUX"][1])
        assert out["FLUX"][0].item() == 1.0
        assert out["FLUX"][2].item() == 3.0

    def test_forward_with_mask_tensor(self) -> None:
        """TNullToNan.forward accepts a mask tensor (ignored for pointwise logic)."""
        t = TNullToNan({"FLUX": -999.0})
        data = {"FLUX": torch.tensor([1.0, -999.0, 3.0])}
        extra_mask = torch.ones(3, dtype=torch.bool)
        out = t.forward(data, mask=extra_mask)
        assert torch.isnan(out["FLUX"][1])

    def test_multiple_columns_with_mask(self) -> None:
        """TNullToNan handles multiple columns with different TNULL values and mask=None."""
        t = TNullToNan({"FLUX": -999.0, "QUAL": 0.0})
        data = {
            "FLUX": torch.tensor([1.0, -999.0, 3.0]),
            "QUAL": torch.tensor([4.0, 0.0, 6.0], dtype=torch.int32),
            "EXTRA": torch.tensor([7.0, 8.0, 9.0]),
        }
        out = t.forward(data, mask=None)
        assert torch.isnan(out["FLUX"][1])
        assert torch.isnan(out["QUAL"][1])
        assert torch.equal(out["EXTRA"], torch.tensor([7.0, 8.0, 9.0]))
        assert out["QUAL"].dtype == torch.float64


# ---------------------------------------------------------------------------
# FITSHeaderScale extended roundtrip tests
# ---------------------------------------------------------------------------


class TestFITSHeaderScaleRoundtrip:
    def test_scaled_image_roundtrip(self) -> None:
        """Simulate a typical int16 image with BSCALE/BZERO."""
        raw = torch.randint(-100, 100, (64, 64), dtype=torch.int16)
        header: dict[str, object] = {"BITPIX": 16, "BSCALE": 0.5, "BZERO": 2000.0}
        t = FITSHeaderScale.from_header(header)
        physical = t.forward(raw.float())
        expected = raw.float() * 0.5 + 2000.0
        assert torch.allclose(physical, expected)
        restored = t.inverse(physical)
        # 0.5 is exactly representable in float32, roundtrip is exact
        assert torch.allclose(restored, raw.float())

    def test_unsigned_uint16_convention(self) -> None:
        """BZERO=32768 is the standard FITS unsigned int16 convention."""
        raw = torch.randint(0, 65535, (32, 32), dtype=torch.int32)
        header: dict[str, object] = {"BITPIX": 16, "BSCALE": 1.0, "BZERO": 32768.0}
        t = FITSHeaderScale.from_header(header)
        physical = t.forward(raw.float())
        expected = raw.float() * 1.0 + 32768.0
        assert torch.allclose(physical, expected)
        restored = t.inverse(physical)
        assert torch.allclose(restored, raw.float())

    def test_bscale_only_convention(self) -> None:
        """BSCALE != 1, BZERO = 0."""
        header: dict[str, object] = {"BITPIX": -32, "BSCALE": 2.0, "BZERO": 0.0}
        orig = torch.rand(16, 16) * 100
        raw = orig.clone()
        t = FITSHeaderScale.from_header(header)
        out = t.forward(raw)
        # 2.0 is exact in float32
        assert torch.allclose(out, orig.mul(2.0))
        assert torch.allclose(t.inverse(out), orig)

    def test_inverse_applied_to_identity(self) -> None:
        """After applying scale, inverse should get back the original."""
        x = torch.tensor([100.0, 200.0, 300.0])
        t = FITSHeaderScale(bscale=0.5, bzero=50.0)
        fwd = t.forward(x)
        inv = t.inverse(fwd)
        assert torch.allclose(inv, x, atol=1e-5)

    def test_unsigned_int16_stays_float(self) -> None:
        raw = torch.tensor([0, 1, -1], dtype=torch.int16)
        out = FITSHeaderScale(bscale=1.0, bzero=32768.0)(raw)
        assert out.dtype.is_floating_point
        assert out.tolist() == [32768.0, 32769.0, 32767.0]


# ---------------------------------------------------------------------------
# R2 hardening: non-finite inputs, complex rejection, empty groups, weighted
# stats contracts, integer/float16 dtypes, thread-safety, mesh tile fallback
# ---------------------------------------------------------------------------


class TestNonFiniteInputs:
    def test_sigma_clip_infinite_pixel_does_not_wipe_frame(self) -> None:
        x = torch.full((1, 8, 8), 50.0)
        x[0, 0, 0] = float("inf")
        out = SigmaClip(n_sigma=3.0)(x)
        kept = out.flatten()[1:]
        assert torch.isfinite(kept).all()
        assert (kept - 50.0).abs().max().item() < 1e-4
        # The infinite outlier is excluded from the statistics, so it does not
        # wipe the frame -- and it is not data either, so it comes back NaN
        # rather than as a plausible-looking frame mean. `fill=` applies to
        # *clipped* pixels; a non-finite input keeps saying so.
        assert torch.isnan(out[0, 0, 0])

    def test_sigma_clip_negative_infinite_pixel_does_not_wipe_frame(self) -> None:
        x = torch.full((1, 8, 8), 50.0)
        x[0, 0, 0] = float("-inf")
        out = SigmaClip(n_sigma=3.0)(x)
        kept = out.flatten()[1:]
        assert torch.isfinite(kept).all()
        assert (kept - 50.0).abs().max().item() < 1e-4

    def test_minmax_infinite_pixel_does_not_nan_frame(self) -> None:
        x = torch.full((1, 8, 8), 50.0)
        x[0, 0, 0] = float("inf")
        out = MinMaxNormalize()(x)
        valid = out.flatten()[1:]
        assert torch.isfinite(valid).all()
        assert valid.abs().max().item() <= 1.0 + 1e-6
        # The infinite pixel is out of the normalized range (the transform
        # does not clip), but it must not destroy the valid pixels.
        assert not torch.isfinite(out[0, 0, 0])

    def test_background_excludes_infinities(self) -> None:
        x = torch.tensor([[float("inf"), float("inf"), 50.0, 50.0]])
        med, std = estimate_background(x, dim=(-1,))
        assert med.item() == pytest.approx(50.0)
        assert std.item() == pytest.approx(0.0)
        assert _median(x, (-1,)).item() == pytest.approx(50.0)

    def test_all_infinite_group_yields_nan(self) -> None:
        x = torch.full((1, 4), float("inf"))
        med, std = estimate_background(x, dim=(-1,))
        assert torch.isnan(med).all()
        assert torch.isnan(std).all()

    def test_all_nan_group_yields_nan(self) -> None:
        x = torch.full((1, 4), float("nan"))
        med, std = estimate_background(x, dim=(-1,))
        assert torch.isnan(med).all()
        assert torch.isnan(std).all()

    def test_denormal_values_stay_finite(self) -> None:
        x = torch.tensor([[1e-40, 2e-40, 3e-40, 4e-40]])
        med, std = estimate_background(x, dim=(-1,))
        assert torch.isfinite(med).all() and torch.isfinite(std).all()
        assert med.item() == pytest.approx(2.5e-40, rel=1e-3)
        out = RobustNormalize(dim=(-1,))(x)
        assert torch.isfinite(out).all()

    def test_asymmetric_clip_replaces_infinite_outliers(self) -> None:
        x = torch.full((1, 8, 8), 50.0)
        x[0, 0, 0] = float("inf")
        out = AsymmetricSigmaClip(fill="median")(x)
        assert torch.isnan(out[0, 0, 0])
        assert (out.flatten()[1:] - 50.0).abs().max().item() < 1e-4


class TestComplexInputsRejected:
    def test_stats_helpers_reject_complex(self) -> None:
        x = torch.ones(2, 2, dtype=torch.complex64)
        for name, fn in (
            ("_median", lambda: _median(x, (-2, -1))),
            ("_amin", lambda: _amin(x, (-2, -1))),
            ("_quantile", lambda: _quantile(x, 0.5, (-2, -1))),
            ("estimate_background", lambda: estimate_background(x)),
            ("zscale_limits", lambda: zscale_limits(x)),
        ):
            with pytest.raises(TypeError):
                fn()

    def test_transforms_reject_complex(self) -> None:
        x = torch.ones(2, 2, dtype=torch.complex64)
        for factory in (
            lambda: SigmaClip(),
            lambda: AsymmetricSigmaClip(),
            lambda: MinMaxNormalize(),
            lambda: BackgroundSubtract(),
            lambda: MeshBackgroundSubtract(mesh=(1, 1)),
            lambda: GlobalScalarNorm(),
            lambda: RobustNormalize(),
            lambda: ZScaleNormalize(),
            lambda: InterquantileScale(),
            lambda: PercentileClipNormalize(),
        ):
            with pytest.raises(TypeError):
                factory()(x)


class TestEmptyInputContracts:
    def test_median_and_quantile_empty_group_is_nan(self) -> None:
        for name, fn in (
            ("_median", lambda: _median(torch.zeros(2, 0), (-1,))),
            ("_quantile", lambda: _quantile(torch.zeros(2, 0), 0.5, (-1,))),
        ):
            out = fn()
            assert out.shape == (2, 1), name
            assert torch.isnan(out).all(), name

    def test_amin_amax_empty_group_match_all_masked_sentinels(self) -> None:
        vmin = _amin(torch.zeros(2, 0), (-1,))
        vmax = _amax(torch.zeros(2, 0), (-1,))
        assert vmin.shape == (2, 1) and bool(torch.isposinf(vmin).all())
        assert vmax.shape == (2, 1) and bool(torch.isneginf(vmax).all())

    def test_weighted_quantile_empty_group_is_nan(self) -> None:
        out = _weighted_quantile(torch.zeros(2, 0), 0.5, (-1,), ivar=torch.ones(2, 0))
        assert out.shape == (2, 1)
        assert torch.isnan(out).all()

    def test_estimate_background_empty_group_is_nan(self) -> None:
        med, std = estimate_background(torch.zeros(2, 0), dim=(-1,))
        assert med.shape == (2, 1) and std.shape == (2, 1)
        assert torch.isnan(med).all() and torch.isnan(std).all()

    def test_zero_batch_reduction_has_defined_shape(self) -> None:
        out = _median(torch.zeros(0, 3), (-1,))
        assert out.shape == (0, 1)

    def test_mesh_empty_image_returns_empty_output(self) -> None:
        x = torch.zeros(2, 0, 5)
        out = MeshBackgroundSubtract(mesh=(2, 2))(x)
        assert out.shape == x.shape

    def test_mesh_zero_batch_returns_empty_output(self) -> None:
        x = torch.zeros(0, 4, 4)
        out = MeshBackgroundSubtract(mesh=(2, 2))(x)
        assert out.shape == (0, 4, 4)

    def test_mesh_dict_ivar_is_zero_on_a_nan_pixel_like_payload(self) -> None:
        flux = torch.tensor([[1.0, float("nan"), 3.0]])
        ivar = torch.tensor([[4.0, 9.0, 4.0]])
        t = MeshBackgroundSubtract()
        from_dict = t({"flux": flux, "ivar": ivar})["ivar"]
        from_payload = t(Payload(flux=flux, ivar=ivar)).ivar
        assert from_payload.tolist() == [[4.0, 0.0, 4.0]]
        assert from_dict.tolist() == [[4.0, 0.0, 4.0]]  # was 9.0
        assert ivar.tolist() == [[4.0, 9.0, 4.0]]  # the caller's ivar is kept


class TestWeightedStatsContracts:
    def test_true_mask_means_valid(self) -> None:
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        mask = torch.tensor([[True, True, False, False]])
        valid = _get_valid_mask(x, mask)
        assert valid.tolist() == [[True, True, False, False]]
        # Masked-out pixels carry zero weight: the inverted-CDF weighted
        # median of [1, 2] with uniform weights is the lower-middle element.
        wq = _weighted_quantile(x, 0.5, (-1,), mask=mask, ivar=torch.ones_like(x))
        assert wq.item() == pytest.approx(1.0)

    def test_weighted_constant_data_zero_dispersion(self) -> None:
        x = torch.ones(2, 4, 4) * 7.0
        med, std = estimate_background(x, ivar=torch.ones_like(x), weighted=True)
        assert torch.allclose(med, torch.full((2, 1, 1), 7.0))
        assert torch.equal(std, torch.zeros(2, 1, 1))

    def test_weighted_zero_ivar_group_yields_nan(self) -> None:
        x = torch.ones(2, 4, 4) * 7.0
        med, std = estimate_background(x, ivar=torch.zeros_like(x), weighted=True)
        assert torch.isnan(med).all() and torch.isnan(std).all()

    def test_weighted_all_masked_group_yields_nan(self) -> None:
        x = torch.ones(2, 4, 4) * 7.0
        mask = torch.zeros(2, 4, 4, dtype=torch.bool)
        med, std = estimate_background(
            x, mask=mask, ivar=torch.ones_like(x), weighted=True
        )
        assert torch.isnan(med).all() and torch.isnan(std).all()

    def test_weighted_nonfinite_ivar_is_invalid_weight(self) -> None:
        # +inf ivar (zero measurement variance) is not a usable weight: the
        # group has no valid samples and yields NaN, never a silent guess.
        x = torch.ones(2, 4, 4) * 3.0
        ivar = torch.full_like(x, float("inf"))
        med, std = estimate_background(x, ivar=ivar, weighted=True)
        assert torch.isnan(med).all() and torch.isnan(std).all()

    def test_weighted_without_ivar_is_exact_noop(self) -> None:
        y = torch.randn(2, 8, 8)
        weighted = estimate_background(y, weighted=True)
        plain = estimate_background(y)
        assert all(torch.equal(a, b) for a, b in zip(weighted, plain))


class TestIntegerStatsTransforms:
    def test_mesh_int16_promotes_to_float(self) -> None:
        x = torch.full((1, 8, 8), 50, dtype=torch.int16)
        out = MeshBackgroundSubtract(mesh=(2, 2))(x)
        assert out.dtype == torch.float32
        assert out.abs().max().item() < 1e-3  # flat field -> ~0 after subtraction

    def test_asymmetric_clip_nan_fill_int16(self) -> None:
        x = torch.full((1, 8, 8), 50, dtype=torch.int16)
        x[0, 0, 0] = 1000
        out = AsymmetricSigmaClip(fill="nan")(x)
        assert out.dtype == torch.float32
        assert torch.isnan(out[0, 0, 0])
        assert (out.flatten()[1:] - 50.0).abs().max().item() < 1e-4

    def test_global_scalar_mean_int16_exact(self) -> None:
        x = torch.tensor([[1, 2], [3, 100]], dtype=torch.int16)
        out = GlobalScalarNorm(stat="mean")(x)
        mean = x.double().mean()
        assert out.dtype == torch.float32
        assert torch.allclose(out.double(), x.double() / mean, atol=1e-6)

    def test_global_scalar_rms_int16_exact(self) -> None:
        x = torch.tensor([[1, 2], [3, 100]], dtype=torch.int16)
        out = GlobalScalarNorm(stat="rms")(x)
        rms = torch.sqrt((x.double() ** 2).mean())
        assert out.dtype == torch.float32
        assert torch.allclose(out.double(), x.double() / rms, atol=1e-6)


class TestFloat16Thresholds:
    def test_sigma_normalize_weighted_float16_constant_stays_finite(self) -> None:
        x = torch.ones(4, 4, dtype=torch.float16)
        out = SigmaNormalize(weighted=True)({"flux": x, "ivar": torch.ones_like(x)})[
            "flux"
        ]
        assert torch.isfinite(out).all()

    def test_sigma_normalize_std_float16_constant_stays_finite(self) -> None:
        x = torch.ones(4, 4, dtype=torch.float16)
        out = SigmaNormalize(stat="std")(x)
        assert torch.isfinite(out).all()

    def test_interquantile_float16_constant_stays_finite(self) -> None:
        out = InterquantileScale()(torch.ones(4, 4, dtype=torch.float16))
        assert torch.isfinite(out).all()

    def test_stats_thresholds_stay_float32_for_float16(self) -> None:
        med, std = estimate_background(
            torch.ones(4, 4, dtype=torch.float16), dim=(-2, -1)
        )
        assert med.dtype == torch.float32 and std.dtype == torch.float32


class TestDimValidation:
    def test_out_of_range_dim_raises(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            _normalize_dims(2, (5,))

    def test_too_negative_dim_raises(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            _normalize_dims(2, (-3,))

    def test_transform_rejects_bad_dim(self) -> None:
        with pytest.raises(ValueError):
            RobustNormalize(dim=(5,))(torch.zeros(2, 3))


class TestThreadSafety:
    @pytest.mark.parametrize(
        "factory",
        [
            ZScaleNormalize,
            RobustNormalize,
            MinMaxNormalize,
            BackgroundSubtract,
            GlobalScalarNorm,
            SigmaNormalize,
            InterquantileScale,
            lambda: PercentileClipNormalize(lower_pct=0, upper_pct=100),
            lambda: MeshBackgroundSubtract(mesh=(2, 2)),
        ],
    )
    @pytest.mark.skipif(
        sys.version_info[:2] >= (3, 15)
        and sys.platform in {"darwin", "win32"}
        and tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
        < (2, 15),
        reason=(
            "torch 2.14's cp315 macOS/Windows wheels were built against "
            "CPython 3.15.0b3 headers and segfault on the first tensor op "
            "outside the main thread (pytorch/pytorch#200779); fixed in 2.15"
        ),
    )
    def test_shared_instance_is_thread_safe(self, factory) -> None:
        """One instance used from two threads must keep each thread's
        inverse() paired with that thread's own forward() statistics."""
        transform = factory()
        data = {
            "a": torch.randn(32, 32) + 10.0,
            "b": torch.randn(32, 32) * 100.0 + 1000.0,
        }
        barrier = threading.Barrier(2, timeout=20)
        results: dict = {}
        errors: list = []

        def worker(name: str) -> None:
            try:
                out = transform(data[name])
                barrier.wait()  # both forwards complete before either inverse
                results[name] = transform.inverse(out)
            except Exception as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert not errors, errors
        for name in ("a", "b"):
            err = (results[name] - data[name]).abs().max().item()
            assert err < 1e-3, (
                f"{name}: shared instance inverse used the other thread's "
                f"statistics (round-trip error {err})"
            )

    def test_inverse_state_is_not_pickled(self) -> None:
        transform = ZScaleNormalize()
        transform(torch.randn(8, 8) + 5.0)
        clone = pickle.loads(pickle.dumps(transform))
        with pytest.raises(RuntimeError, match="prior forward"):
            clone.inverse(torch.zeros(8, 8))


class TestBroadcastMask:
    """A spatial (H, W) mask applies to every plane of a (C, H, W) cube."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda: ZScaleNormalize(algorithm="iraf"),
            lambda: SigmaNormalize(stat="std"),
        ],
    )
    def test_matches_expanded_mask(self, make) -> None:
        g = torch.Generator().manual_seed(1)
        x = torch.randn(3, 16, 16, generator=g)
        mask = torch.ones(16, 16, dtype=torch.bool)
        mask[0, 0] = False
        mask[5:9, 2:6] = False
        got = make()(x, mask=mask)
        want = make()(x, mask=mask.expand_as(x).clone())
        assert torch.allclose(got, want, equal_nan=True)

    def test_weighted_quantile_broadcast_mask_and_ivar(self) -> None:
        x = torch.randn(3, 8, 8)
        mask = torch.rand(8, 8) > 0.2
        ivar = torch.rand(8, 8) + 0.5
        got = _weighted_quantile(x, 0.5, (-2, -1), mask=mask, ivar=ivar)
        want = _weighted_quantile(
            x,
            0.5,
            (-2, -1),
            mask=mask.expand_as(x).clone(),
            ivar=ivar.expand_as(x).clone(),
        )
        assert torch.equal(got, want)


class TestMeshFilterNaNTiles:
    def test_masked_tile_does_not_wipe_its_neighbourhood(self) -> None:
        # Linear sky gradient; one tile fully masked. The 3x3 mesh filter must
        # ignore the empty tile instead of turning its neighbours NaN (which
        # then fall back to the flat frame median).
        sky = torch.zeros(64, 64) + torch.linspace(0, 100, 64)
        mask = torch.ones(64, 64, dtype=torch.bool)
        mask[24:32, 24:32] = False
        clean = MeshBackgroundSubtract(mesh=(8, 8))(sky.clone())
        out = MeshBackgroundSubtract(mesh=(8, 8))(sky.clone(), mask=mask)
        assert torch.isfinite(out[mask]).all()
        assert out[mask].abs().max() <= clean.abs().max() + 1e-4

    def test_all_nan_neighbourhood_falls_back_to_frame(self) -> None:
        img = torch.full((16, 16), 5.0)
        mask = torch.zeros(16, 16, dtype=torch.bool)
        mask[-1, -1] = True  # single valid pixel: every tile is too sparse
        t = MeshBackgroundSubtract(mesh=(4, 4))
        t(img, mask=mask)
        assert torch.allclose(t._last_bg, torch.full_like(img, 5.0))


class TestMeshTileFallback:
    @staticmethod
    def _sparse_tile_scene() -> tuple[torch.Tensor, torch.Tensor]:
        img = torch.full((1, 8, 8), 10.0)
        img[0, 0, 0] = 1e6  # lone garbage pixel in tile (0, 0)
        mask = torch.ones(1, 8, 8, dtype=torch.bool)
        mask[0, 0:4, 0:4] = False  # tile (0, 0): 15 masked + 1 garbage valid
        mask[0, 0, 0] = True
        return img, mask

    def test_sparse_tile_falls_back_to_frame_background(self) -> None:
        img, mask = self._sparse_tile_scene()
        out = MeshBackgroundSubtract(mesh=(2, 2), filter_mesh=False, min_tile_pixels=4)(
            img, mask=mask
        )
        # min_tile_pixels=4: one valid pixel cannot define the tile, so the
        # tile falls back to the frame background (~10) and the garbage pixel
        # survives as a ~1e6 outlier instead of punching a hole in the frame.
        assert out[0, 0, 0].item() > 1e5

    def test_min_tile_pixels_one_keeps_sparse_tile_estimate(self) -> None:
        img, mask = self._sparse_tile_scene()
        out = MeshBackgroundSubtract(mesh=(2, 2), filter_mesh=False, min_tile_pixels=1)(
            img, mask=mask
        )
        # With min_tile_pixels=1 the single pixel defines the tile background,
        # so the pixel is subtracted back to ~0.
        assert abs(out[0, 0, 0].item()) < 1e3


class TestMeshTileSigmaClip:
    @staticmethod
    def _scene() -> torch.Tensor:
        # Two bands of sky 100 +- 1; band 0 carries a +50 source over a
        # quarter of the frame, which drags an unclipped median to ~100.43.
        gen = torch.Generator().manual_seed(0)
        img = 100.0 + torch.randn(2, 64, 64, generator=gen)
        img[0, :32, :32] += 50.0
        return img

    @staticmethod
    def _tile_bg(**kwargs: float) -> torch.Tensor:
        t = MeshBackgroundSubtract(mesh=(1, 1), **kwargs)
        t(TestMeshTileSigmaClip._scene())
        return t._last_bg[:, 0, 0]

    def test_clipping_rejects_source_pixels(self) -> None:
        bg = self._tile_bg()
        assert abs(bg[0].item() - 100.0) < 0.1
        assert abs(bg[1].item() - 100.0) < 0.1

    def test_no_clipping_is_biased_by_source(self) -> None:
        for kwargs in ({"n_sigma": 1e6}, {"max_iter": 0}):
            bg = self._tile_bg(**kwargs)
            assert bg[0].item() > 100.3, kwargs

    def test_n_sigma_and_max_iter_change_the_output(self) -> None:
        base = self._tile_bg()
        assert not torch.equal(base, self._tile_bg(n_sigma=1e6))
        assert not torch.equal(base, self._tile_bg(n_sigma=2.0))
        assert not torch.equal(base, self._tile_bg(max_iter=0))

    def test_rejects_bad_clip_parameters(self) -> None:
        with pytest.raises(ValueError, match="n_sigma"):
            MeshBackgroundSubtract(n_sigma=0.0)
        with pytest.raises(ValueError, match="max_iter"):
            MeshBackgroundSubtract(max_iter=-1)


def test_compose_accepts_plain_callables() -> None:
    """Users chain lambdas and small classes; Compose calls them with ``x`` only."""
    from torchfits.transforms import ArcsinhStretch, Compose

    img = torch.tensor([[1.0, float("nan")], [3.0, 4.0]])
    pipeline = Compose([lambda x: torch.nan_to_num(x, nan=0.0), ArcsinhStretch()])
    out = pipeline(img)
    assert torch.isfinite(out).all()
    expected = ArcsinhStretch()(torch.nan_to_num(img, nan=0.0))
    torch.testing.assert_close(out, expected)
    with pytest.raises(TypeError, match="no inverse"):
        pipeline.inverse(out)


# ---------------------------------------------------------------------------
# Inverse statistics travel with a typed Payload
# ---------------------------------------------------------------------------


def _payload_inverse_cases():
    from torchfits.transforms import (
        BackgroundSubtract,
        GlobalScalarNorm,
        InterquantileScale,
        MeshBackgroundSubtract,
        MinMaxNormalize,
        RobustNormalize,
        SigmaNormalize,
        ZScaleNormalize,
    )

    return [
        ZScaleNormalize(),
        RobustNormalize(),
        BackgroundSubtract(),
        MinMaxNormalize(),
        SigmaNormalize(),
        GlobalScalarNorm(),
        InterquantileScale(),
        MeshBackgroundSubtract(mesh=(2, 2)),
    ]


@pytest.mark.parametrize("t", _payload_inverse_cases(), ids=lambda t: type(t).__name__)
def test_payload_inverse_uses_its_own_forward_statistics(t) -> None:
    from torchfits.transforms import Payload

    g = torch.Generator().manual_seed(0)
    a = torch.randn(16, 16, generator=g) * 3 + 10
    b = torch.randn(16, 16, generator=g) * 50 - 200
    fa = t.forward(Payload(flux=a))
    fb = t.forward(Payload(flux=b))
    # Interleaved: a's inverse must not use b's (the instance's latest) stats.
    assert torch.allclose(t.inverse(fa).flux, a, atol=1e-3)
    assert torch.allclose(t.inverse(fb).flux, b, atol=1e-2)
    # The statistics are consumed: the restored payload carries none.
    assert INVERSE_STATS_META_KEY not in t.inverse(fa).meta


def test_payload_inverse_stats_do_not_mutate_input_and_pickle() -> None:
    from torchfits.transforms import Payload, ZScaleNormalize

    t = ZScaleNormalize()
    src = Payload(flux=torch.arange(16.0).reshape(4, 4), meta={"id": 7})
    out = t(src)
    assert src.meta == {"id": 7}
    assert out.meta["id"] == 7 and INVERSE_STATS_META_KEY in out.meta
    clone = pickle.loads(pickle.dumps(out))
    assert torch.allclose(t.inverse(clone).flux, src.flux, atol=1e-4)


def test_payload_stats_unwind_a_transform_used_twice() -> None:
    from torchfits.transforms import Compose, Payload, RobustNormalize

    t = RobustNormalize()
    pipeline = Compose([t, t])
    x = torch.randn(8, 8, generator=torch.Generator().manual_seed(1)) * 7 + 3
    y = pipeline(Payload(flux=x))
    pipeline(Payload(flux=x * 100))  # a later sample must not leak in
    assert torch.allclose(pipeline.inverse(y).flux, x, atol=1e-4)


def test_dict_payload_inverse_keeps_instance_statistics() -> None:
    """Dict payloads keep their exact shape: no stats key, instance mirror."""
    from torchfits.transforms import ZScaleNormalize

    t = ZScaleNormalize()
    a = {"flux": torch.arange(16.0).reshape(4, 4)}
    fa = t(a)
    assert set(fa) == {"flux"}
    assert torch.allclose(t.inverse(fa)["flux"], a["flux"], atol=1e-4)


# ---------------------------------------------------------------------------
# 1.4.0 regressions
# ---------------------------------------------------------------------------


def test_rgb_accepts_a_batch_and_scales_each_image_alone() -> None:
    from torchfits.transforms import rgb

    g = torch.Generator().manual_seed(2)
    cubes = 20.0 + torch.randn(2, 3, 40, 40, generator=g)
    cubes[1, :, 10:30, 10:30] += 3000.0  # filled scene next to an empty one
    batched = rgb(cubes)
    assert batched.shape == (2, 40, 40, 3)
    for i in range(2):
        torch.testing.assert_close(batched[i], rgb(cubes[i]), rtol=1e-6, atol=1e-6)
    # separate (B, H, W) bands are the same batch
    torch.testing.assert_close(rgb(*cubes.unbind(1)), batched, rtol=1e-6, atol=1e-6)


def test_fits_header_scale_blanks_masked_pixels_of_a_bare_tensor() -> None:
    # A mask means no data for a bare tensor exactly as for a payload: the
    # bare-tensor path used to ignore it and scale the masked pixel.
    x = torch.tensor([1.0, 2.0, float("inf")])
    mask = torch.tensor([True, False, True])
    out = FITSHeaderScale(bscale=2.0, bzero=1.0)(x, mask=mask)
    assert out[0] == 3.0 and out[1:].isnan().all()
    back = FITSHeaderScale(bscale=2.0, bzero=1.0).inverse(out, mask=mask)
    assert back[0] == 1.0 and back[1:].isnan().all()


def test_fits_header_normalize_scale_floats_keeps_limits_as_tensors() -> None:
    # No host read-back: the fitted range stays on the device, per call.
    t = FITSHeaderNormalize({"BITPIX": -32}, scale_floats=True)
    x = torch.tensor([[2.0, 4.0], [6.0, float("nan")]])
    out = t(x)
    assert torch.allclose(out[~out.isnan()], torch.tensor([0.0, 0.5, 1.0]))
    lo, hi = t._fit_range
    assert torch.is_tensor(lo) and float(lo) == 2.0 and float(hi) == 6.0
    assert torch.allclose(t.inverse(out)[:1], x[:1])
    assert t(torch.full((2, 2), 3.0)).eq(0).all()  # constant frame -> zeros
    assert t(torch.full((2, 2), float("nan"))).isnan().all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "make",
    [
        lambda: RobustNormalize(),
        lambda: ZScaleNormalize(),
        lambda: MinMaxNormalize(),
        lambda: PercentileClipNormalize(),
        lambda: SigmaNormalize(),
        lambda: SigmaClip(),
        lambda: AffineTransform(2.0, 1.0),
    ],
)
def test_reduced_precision_input_keeps_its_dtype(make, dtype) -> None:
    from torchfits.transforms import Payload

    x = (torch.randn(2, 8, 8, generator=torch.Generator().manual_seed(0)) * 5 + 30).to(
        dtype
    )
    out = make()(Payload(flux=x, ivar=torch.ones_like(x)))
    assert out.flux.dtype == dtype and out.ivar.dtype == dtype


def test_float16_saturates_instead_of_overflowing() -> None:
    # Statistics run in float32; a degenerate x / eps that does not fit in
    # float16 saturates at its largest finite value rather than becoming inf.
    x = torch.ones(4, 4, dtype=torch.float16)
    out = SigmaNormalize()(x)
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    big = AffineTransform(scale=10.0)(torch.full((2,), 60000.0, dtype=torch.float16))
    assert big.dtype == torch.float16 and torch.isfinite(big).all()


def test_ivar_factor_is_squared_in_float64() -> None:
    # float16 256 * 256 overflowed to inf: scale_ivar gave 0, divide_ivar inf.
    half = torch.tensor([1.0], dtype=torch.float16)
    scaled = FITSTransform.scale_ivar(half, 256)
    assert scaled.dtype == torch.float16
    assert scaled.tolist() == [1.52587890625e-05]
    divided = FITSTransform.divide_ivar(torch.tensor([0.01], dtype=torch.float16), 256)
    assert divided.dtype == torch.float16
    assert divided.tolist() == [655.5]


def test_delta_ivar_slope_is_squared_in_float64() -> None:
    # A float16 slope of 256 squared to inf in float16, so the delta-method
    # ivar came out 0 (no information) instead of 1 / 256**2.
    half = torch.tensor([1.0, 1.0], dtype=torch.float16)
    slope = torch.tensor([256.0, 0.0], dtype=torch.float16)
    out = FITSTransform.delta_ivar(half, slope)
    assert out.dtype == torch.float16
    assert out.tolist() == [1.52587890625e-05, 0.0]


@pytest.mark.parametrize(
    "cls",
    [ZScaleNormalize, RobustNormalize, MinMaxNormalize, GlobalScalarNorm],
)
def test_forward_and_inverse_label_the_domain_they_return(cls) -> None:
    # forward() returned normalized numbers labelled physical, and inverse()
    # restored the flux but left the label normalized.
    flux = torch.arange(100.0).reshape(10, 10)
    t = cls()
    out = t.forward(Payload(flux=flux, state=DataState.PHYSICAL))
    assert out.state is DataState.NORMALIZED
    back = t.inverse(out)
    assert back.state is DataState.PHYSICAL
    assert torch.allclose(back.flux, flux)


def test_minmax_forward_and_inverse_state_on_a_dict() -> None:
    t = MinMaxNormalize()
    flux = torch.arange(11.0).reshape(1, 11)
    out = t.forward({"flux": flux, "state": DataState.PHYSICAL})
    assert out["flux"][0, :2].tolist() == pytest.approx([0.0, 0.1])
    assert out["state"] is DataState.NORMALIZED
    assert t.inverse(out)["state"] is DataState.PHYSICAL


def test_inverse_of_a_still_physical_payload_is_a_no_op() -> None:
    t = GlobalScalarNorm(stat="max")
    t.forward(Payload(flux=torch.tensor([[1.0, 2.0], [4.0, 8.0]])))
    ones = Payload(flux=torch.ones(2, 2), state=DataState.PHYSICAL)
    assert t.inverse(ones).flux.tolist() == [[1.0, 1.0], [1.0, 1.0]]  # was 8s


def test_weighted_interquantile_centers_on_the_weighted_median() -> None:
    # The unweighted median 20 was subtracted: [-1, -0.5, 0, 0.5, 1].
    flux = torch.tensor([[0.0, 10.0, 20.0, 30.0, 40.0]])
    ivar = torch.tensor([[1.0, 1.0, 1.0, 1.0, 8.0]])
    t = InterquantileScale(
        q_low=0.25, q_high=0.75, zero_preserving=False, weighted=True
    )
    out = t({"flux": flux, "ivar": ivar})["flux"]
    assert out.tolist() == [[-2.0, -1.5, -1.0, -0.5, 0.0]]


def test_stretches_compute_float32_input_in_float64() -> None:
    # a * x overflowed float32: LogStretch(3.5e35) was inf, ArcsinhStretch
    # (a=10) of -1e38 was -inf; and the inverse exponent cap of 37.9 turned
    # 1e35 into 7.943e34.
    log = LogStretch()
    out = log(torch.tensor([3.5e35]))
    assert out.dtype == torch.float32
    assert out.item() == pytest.approx(12.846164, rel=1e-6)
    back = log.inverse(log(torch.tensor([1e35])))
    assert back.item() == pytest.approx(1e35, rel=1e-5)
    asinh = ArcsinhStretch(a=10)(torch.tensor([-1e38]))
    assert asinh.item() == pytest.approx(-30.183, rel=1e-4)


def test_weighted_background_keeps_an_ivar_float32_cannot_hold() -> None:
    # ivar 1e39 cast to the float32 flux was inf, so the weight became 0 and
    # the weighted median of [10, 0, 1] was 0 (1e38, or float64 flux: 10).
    flux = torch.tensor([10.0, 0.0, 1.0])
    ivar = torch.tensor([1e39, 1.0, 1.0], dtype=torch.float64)
    med, std = estimate_background(flux, dim=(-1,), ivar=ivar, weighted=True)
    assert med.tolist() == [10.0]
    assert med.dtype == std.dtype == torch.float32


class TestTNullToNanStoredCodes:
    """``from_header`` compares the header's TNULL with the stored codes."""

    def test_unsigned_convention_uses_stored_tnull(self) -> None:
        header = {
            "TFIELDS": 1,
            "TTYPE1": "FLUX",
            "TFORM1": "I",
            "TZERO1": 32768,
            "TSCAL1": 1,
            "TNULL1": -32768,
        }
        t = TNullToNan.from_header(header)
        assert t.nulls == {"FLUX": -32768}
        stored = torch.tensor([-32768, 0, 1, 100], dtype=torch.int16)
        out = t({"FLUX": stored})["FLUX"].tolist()
        assert math.isnan(out[0]) and out[1:] == [0.0, 1.0, 100.0]

    def test_signed_byte_uses_stored_tnull(self) -> None:
        header = {
            "TFIELDS": 1,
            "TTYPE1": "B",
            "TFORM1": "B",
            "TZERO1": -128,
            "TSCAL1": 1,
            "TNULL1": 0,
        }
        out = TNullToNan.from_header(header)(
            {"B": torch.tensor([0, 128, 255], dtype=torch.uint8)}
        )["B"].tolist()
        assert math.isnan(out[0]) and out[1:] == [128.0, 255.0]

    def test_scaled_column_nulls_then_scales(self) -> None:
        header = {
            "TFIELDS": 1,
            "TTYPE1": "FLUX",
            "TFORM1": "J",
            "TSCAL1": 0.01,
            "TZERO1": 0,
            "TNULL1": -999,
        }
        nulled = TNullToNan.from_header(header)(
            {"FLUX": torch.tensor([1, -999, 3], dtype=torch.int32)}
        )
        out = FITSScaleColumns.from_header(header)(nulled)["FLUX"].tolist()
        assert out[0] == pytest.approx(0.01) and out[2] == pytest.approx(0.03)
        assert math.isnan(out[1])
        floats = TNullToNan.from_header(header)(
            {"FLUX": torch.tensor([-999.0, 1.0, 0.0])}
        )["FLUX"].tolist()
        assert math.isnan(floats[0]) and floats[1:] == [1.0, 0.0]

    @pytest.mark.parametrize(
        ("dtype", "sentinel", "values"),
        [(torch.int16, 32768, [-32768, 0, 1]), (torch.uint8, 256, [0, 1, 255])],
    )
    def test_out_of_range_sentinel_matches_nothing(
        self, dtype, sentinel, values
    ) -> None:
        out = TNullToNan({"C": sentinel})({"C": torch.tensor(values, dtype=dtype)})
        assert out["C"].tolist() == [float(v) for v in values]


def test_storage_transform_inverse_refuses_a_payload_it_did_not_produce() -> None:
    # Undoing a BSCALE/TSCAL scale on a payload that is still stored (or on a
    # normalized one) would corrupt it: the storage transforms raise, as they
    # did before the inverse wrapper took over the state check.
    from torchfits.transforms import DataStateError

    stored = {"flux": torch.tensor([1.0, 2.0]), "state": DataState.STORED}
    with pytest.raises(DataStateError):
        FITSHeaderScale(bscale=2.0, bzero=10.0).inverse(stored)
    with pytest.raises(DataStateError):
        FITSHeaderScale(bscale=1.0, bzero=0.0).inverse(stored)
    columns = {"a": torch.tensor([1.0, 2.0]), "state": DataState.STORED}
    with pytest.raises(DataStateError):
        FITSScaleColumns({"a": (2.0, 10.0)}).inverse(columns)
    physical = {"flux": torch.ones(2, 4, 4), "state": DataState.PHYSICAL}
    with pytest.raises(DataStateError):
        FITSHeaderNormalize({"BITPIX": 8}).inverse(physical)


class TestTNullToNanAsciiHeader:
    """An ASCII table's TNULLn is the text of its null fields: from_header
    takes the values read_torch stores for them (it raised ValueError on
    'NULL')."""

    def _ascii(self, tmp_path, data, schema=None):
        import numpy as np  # noqa: F401

        from torchfits import table

        path = tmp_path / "a.fits"
        table.write(str(path), data, schema=schema, table_type="ascii")
        return path

    def test_an_integer_fields_null_text_is_read_torchs_null(self, tmp_path) -> None:
        import numpy as np

        from torchfits import read_header, table

        path = self._ascii(
            tmp_path,
            {"N": np.ma.array([1, 2, 3], mask=[0, 1, 0]), "M": np.int32([4, -99, 6])},
            schema={"N": {"null": "NULL"}, "M": {"null": "-99"}},
        )
        header = read_header(str(path), 1)
        t = TNullToNan.from_header(header)
        out = t.forward(table.read_torch(str(path)))
        assert out["N"].isnan().tolist() == [False, True, False]
        assert out["M"].isnan().tolist() == [False, True, False]

    def test_a_float_fields_null_text_is_nan_already(self, tmp_path) -> None:
        import numpy as np

        from torchfits import read_header, table

        path = self._ascii(tmp_path, {"X": np.ma.array([1.5, 2.5], mask=[0, 1])})
        header = read_header(str(path), 1)
        assert str(header["TNULL1"]).strip() == "NULL"
        out = TNullToNan.from_header(header).forward(table.read_torch(str(path)))
        assert out["X"].isnan().tolist() == [False, True]
