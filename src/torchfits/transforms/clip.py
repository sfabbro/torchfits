from __future__ import annotations

from typing import Any, Tuple

import torch
from torchfits import _native

from .base import FITSTransform
from .helpers import (
    _by_pixel,
    _can_sync,
    _flatten_dims,
    _get_valid_mask,
    _is_plain,
    _median,
    _normalize_dims,
    _stats_upcast,
    _ThreadedAttr,
    _unflatten_result,
    _where,
    estimate_background,
)


def _unflatten_full(
    flat: torch.Tensor, shape: torch.Size, dims: Tuple[int, ...]
) -> torch.Tensor:
    """Inverse of ``_flatten_dims``: ``(*kept, n)`` back to *shape*."""
    keep_dims = [d for d in range(len(shape)) if d not in dims]
    order = keep_dims + list(dims)
    moved = flat.reshape([shape[d] for d in order])
    inverse = [order.index(d) for d in range(len(shape))]
    return moved.permute(*inverse)


class SigmaClip(FITSTransform):
    """Iterative sigma-clipping outlier rejection.

    Iteratively computes the mean and standard deviation over *dim*,
    masks values outside ``[mean - n_sigma*std, mean + n_sigma*std]``,
    and replaces them with the final mean.  Stops when no new pixels
    are clipped or *max_iter* is reached.

    ``inverse`` is not available — clipped values are irrecoverable.
    Replacement is nonlinear, so a companion ``ivar`` is passed through
    unchanged (and flagged with a warning).

    Parameters
    ----------
    n_sigma : float
        Number of standard deviations for the clipping threshold.  Must be
        > 0: a non-positive or NaN threshold inverts the acceptance interval,
        so every pixel counts as an outlier and the frame comes back as the
        fill value.
    max_iter : int
        Maximum number of clipping iterations.  Must be >= 1 (0 iterations is
        a silent no-op, not "clip nothing but tell me").
    dim :
        Dimensions along which stats are computed independently.
    fill : str
        Replacement strategy for *clipped* pixels: ``"mean"``,
        ``"median"``, or ``"nan"`` (keep the rejection visible as NaN
        instead of silently filling with a plausible background value).
        Pixels the caller masked out, and pixels whose input was not finite,
        are no data rather than clipped ones: they come back NaN whatever
        ``fill`` says, because a replacement value would claim a measurement
        that was never made.
    """

    propagates_ivar = False
    _last_mask = _ThreadedAttr()

    def __init__(
        self,
        n_sigma: float = 3.0,
        max_iter: int = 5,
        dim: Tuple[int, ...] = (-2, -1),
        fill: str = "mean",
    ) -> None:
        self.n_sigma = float(n_sigma)
        self.max_iter = int(max_iter)
        self.dim = tuple(dim)
        # A non-positive or NaN threshold inverts the acceptance interval: no
        # pixel can satisfy ``mean - n*std <= x <= mean + n*std``, so *every*
        # pixel counts as clipped and forward() replaces the whole frame with
        # the fill value (0.0 for "mean"/"median", NaN for "nan") with no
        # error at all. ``AsymmetricSigmaClip`` refuses the same mistake; this
        # class is the more-used one, so it must refuse it too.
        if not (self.n_sigma > 0.0):
            raise ValueError(f"n_sigma must be > 0, got {n_sigma!r}")
        # max_iter < 1 makes the iteration loop empty, so no threshold is ever
        # computed and forward() returns its input unchanged: a silent no-op
        # that still reports every pixel as kept in ``_last_mask``.
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
        if fill not in ("mean", "median", "nan"):
            raise ValueError("fill must be 'mean', 'median', or 'nan'")
        self.fill = fill

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        """Iteratively sigma-clip outliers and fill with mean or median.

        Every group (one per combination of the dims not in ``dim``; all of
        them for ``dim=()``) is clipped independently in the same tensor
        passes: no per-group Python loop and no read-back to the host. On
        CPU the loop stops as soon as no group changes; on an accelerator it
        runs ``max_iter`` passes, which gives the same result (a converged
        group no longer changes) without a device synchronisation.
        """
        view = self.view(x, mask=mask)
        if view.ivar is not None:
            self._warn_ivar_not_propagated()
        data = view.flux
        effective = view.effective_mask(mask)
        ndim = data.ndim
        # ``dim=()`` clips over every dim at once: one group.
        dims = (
            _normalize_dims(ndim, self.dim) if len(self.dim) > 0 else tuple(range(ndim))
        )
        # Integer images promote to float (like astropy.sigma_clip);
        # UInt16/32/64 additionally lack reduction kernels in torch;
        # complex inputs are rejected before any cast. Done outside
        # ``no_grad`` so the promoted tensor is still the one autograd sees
        # (integers never require grad anyway).
        data = _stats_upcast(data)

        # Statistics and replacements are constants: compute them without
        # tracking gradients. The final selection below stays OUTSIDE the
        # ``no_grad`` block so the kept pixels remain differentiable.
        with torch.no_grad():
            # Seed with the valid-element mask: excludes user-masked
            # positions AND non-finite values even without an explicit mask,
            # so a single NaN cannot poison mean/std into wiping the frame.
            # (the view already built exactly this mask for the output)
            valid = (
                view.invalid
                if view.invalid is not None
                else _get_valid_mask(data, effective)
            )
            if valid.shape != data.shape:
                valid = valid.expand(data.shape)
            # Every group's pixels along one trailing axis (views for the usual
            # trailing dims).
            keep, fill_mean = self._clip(
                _flatten_dims(data, dims), _flatten_dims(valid, dims)
            )
            internal_mask = _unflatten_full(keep, data.shape, dims)
            self._last_mask = internal_mask

            # Keep the rejection visible: clipped/masked positions become NaN
            # instead of a plausible background value (fill="nan").
            if self.fill == "nan":
                fill_val = data.new_full((), float("nan"))
            elif self.fill == "mean":
                # Fill clipped values with the per-group mean of kept pixels
                # (0 for a group with none).
                fill_val = _unflatten_result(fill_mean, data.shape, dims)
            else:
                # Median fill over the same groups the thresholds used
                # (dim=() fills globally); masked positions are excluded by
                # the mask.
                fill_val = _median(data, dims, mask=internal_mask)
                # Replace non-finite fills (all-masked groups yield NaN from
                # nanmedian, never inf) with 0
                fill_val = torch.where(
                    torch.isfinite(fill_val), fill_val, torch.zeros_like(fill_val)
                )

        return view.replace(_where(internal_mask, data, fill_val))

    def _clip(
        self, x_flat: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Which of the *valid* pixels stay in their group, the last axis, and
        their mean (0 for a group with none)."""
        if _is_plain(x_flat, valid):
            keep = valid.clone(memory_format=torch.contiguous_format)
            mean = _native.clip_by_deviation(
                x_flat.contiguous(), keep, self.n_sigma, self.max_iter
            )
            if mean is not None:
                return keep, mean
        # In buffers allocated once: each pass is a handful of in-place
        # elementwise ops and float reductions.
        clean = torch.where(valid, x_flat, 0.0)
        # (own buffers: the loop writes into them, valid must survive)
        keep = valid.clone(memory_format=torch.contiguous_format)
        spare = torch.empty_like(keep)
        above = torch.empty_like(keep)
        weight = keep.to(x_flat.dtype)
        dev = torch.empty_like(clean)
        # Sum and sum of squares about a per-group point near the mean
        # are well conditioned in one pass. The first pass returns the
        # exact mean whatever that point is, so a group's lower median
        # (nanmedian: half the cost of the interpolated one) serves;
        # groups over 4096 pixels use a sampled median.
        if 0 < x_flat.shape[-1] <= 4096:
            center = (
                torch.where(keep, x_flat, float("nan"))
                .nanmedian(dim=-1, keepdim=True)
                .values
            )
        else:
            center = _median(x_flat, (-1,), mask=valid, max_samples=4096)
        center = torch.where(torch.isfinite(center), center, 0.0)

        def moments(c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            n = torch.clamp_min(weight.sum(dim=-1, keepdim=True), 1.0)
            torch.sub(clean, c, out=dev).mul_(weight)
            m1 = dev.sum(dim=-1, keepdim=True) / n
            # Squared in place (dev is scratch): linalg.vector_norm over
            # a strided axis, such as the frames of a (N, H, W) stack
            # clipped over dim 0, ran 25x slower than square + sum.
            m2 = dev.square_().sum(dim=-1, keepdim=True) / n
            return c + m1, torch.clamp_min(m2 - m1 * m1, 0.0)

        for _ in range(self.max_iter):
            center, var = moments(center)
            std = torch.sqrt(var)
            torch.ge(x_flat, center - self.n_sigma * std, out=spare)
            torch.le(x_flat, center + self.n_sigma * std, out=above)
            spare.logical_and_(above).logical_and_(keep)
            if _can_sync(x_flat) and torch.equal(spare, keep):
                break
            keep, spare = spare, keep
            weight.copy_(keep)
        weight.copy_(keep)
        mean, _ = moments(center)
        return keep, torch.where(weight.sum(dim=-1, keepdim=True) > 0, mean, 0.0)

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        raise RuntimeError(
            "SigmaClip.inverse() is not available — clipped values are irrecoverable."
        )

    def __repr__(self) -> str:
        return (
            f"SigmaClip(n_sigma={self.n_sigma}, max_iter={self.max_iter}, "
            f"dim={self.dim}, fill={self.fill!r})"
        )


class AsymmetricSigmaClip(FITSTransform):
    """Simple one-pass asymmetric sigma-clipping outlier rejection.

    Computes per-group median and MAD-derived std (:func:`estimate_background`),
    then replaces values outside ``[median - n_low*std, median + n_high*std]``
    with the per-group median.  Non-iterative — faster and simpler than the
    full :class:`SigmaClip`, and supports different thresholds for the lower
    and upper tails.

    ``inverse`` is not available — clipped values are irrecoverable.

    Parameters
    ----------
    n_low : float
        Number of std deviations below median to clip (default 3.0).
        Set higher to preserve more faint pixels.  Must be > 0 and not NaN.
    n_high : float
        Number of std deviations above median to clip (default 3.0).
        Set higher to preserve more bright pixels.  Must be > 0 and not NaN.
    dim :
        Dimensions along which stats are computed independently.
        Default ``(-2, -1)`` for per-image clipping.
    fill : str
        Replacement for clipped pixels: ``"median"`` (default) or ``"nan"``
        to keep the rejection visible instead of filling with background.
        Caller-masked and non-finite pixels come back NaN either way -- they
        are no data, not clipped pixels.
    weighted : bool
        Use inverse-variance weighted background statistics when ``ivar``
        is present.
    exact : bool
        ``False`` (default): a group larger than ``FAST_STATS_SAMPLES``
        (131072 elements) takes its median and MAD from a fixed, seeded
        subsample; ``True`` uses every element. The clipping itself is
        applied to every pixel either way.

    Examples
    --------
    >>> # Clip negative outliers aggressively, preserve bright sources
    >>> clip = AsymmetricSigmaClip(n_low=5.0, n_high=3.0)
    >>>
    >>> # Per-spectrum clipping along the spectral axis
    >>> clip = AsymmetricSigmaClip(n_low=2.5, n_high=2.5, dim=(-1,))
    """

    propagates_ivar = False
    _last_mask = _ThreadedAttr()

    def __init__(
        self,
        n_low: float = 3.0,
        n_high: float = 3.0,
        dim: Tuple[int, ...] = (-2, -1),
        fill: str = "median",
        *,
        weighted: bool = False,
        exact: bool = False,
    ) -> None:
        # ``not (> 0)`` rather than ``<= 0``: NaN fails the comparison the
        # other way round, so ``n_low <= 0`` used to wave a NaN threshold
        # through and every ``x >= median - nan`` comparison is False, which
        # replaced the whole frame with the median and claimed nothing was
        # kept.
        if not (n_low > 0.0) or not (n_high > 0.0):
            raise ValueError("n_low and n_high must be > 0")
        if fill not in ("median", "nan"):
            raise ValueError("fill must be 'median' or 'nan'")
        self.n_low = float(n_low)
        self.n_high = float(n_high)
        self.dim = tuple(dim)
        self.fill = fill
        self.weighted = bool(weighted)
        self.exact = bool(exact)

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        view = self.view(x, mask=mask)
        if view.ivar is not None:
            self._warn_ivar_not_propagated()
        # Same promotion as SigmaClip: integer images promote to float and
        # complex inputs are rejected before any fill sentinel is built.
        data = _stats_upcast(view.flux)
        # Thresholds are constants; the selection stays outside ``no_grad`` so
        # kept pixels keep their gradient (consistent with the normalizers).
        with torch.no_grad():
            med, std = estimate_background(
                data,
                dim=self.dim,
                mask=view.effective_mask(mask),
                ivar=view.ivar,
                weighted=self.weighted,
                exact=self.exact,
            )
            lower = med - self.n_low * std
            upper = med + self.n_high * std
            clip_mask = _by_pixel(
                lambda x, lower, upper: (x >= lower).logical_and_(x <= upper),
                data,
                lower,
                upper,
            )
            # True = kept pixel (same convention as SigmaClip._last_mask).
            self._last_mask = clip_mask
            fill_val = data.new_full((), float("nan")) if self.fill == "nan" else med
        return view.replace(_where(clip_mask, data, fill_val))

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        raise RuntimeError(
            "AsymmetricSigmaClip.inverse() is not available — "
            "clipped values are irrecoverable."
        )

    def __repr__(self) -> str:
        return (
            f"AsymmetricSigmaClip(n_low={self.n_low}, "
            f"n_high={self.n_high}, dim={self.dim}, fill={self.fill!r}, "
            f"weighted={self.weighted}, exact={self.exact})"
        )
