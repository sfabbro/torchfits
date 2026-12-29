from __future__ import annotations

import math
from typing import cast

import torch

from .base import FITSTransform
from .helpers import _for_gradients, _stretch_dtype, _upcast_for_precision


class ArcsinhStretch(FITSTransform):
    """Lupton+ (2004) arcsinh stretch — the standard for high-DR astronomy.

    ``forward`` computes ``arcsinh(a * x) / arcsinh(a)``, which maps
    ``[0, 1] → [0, 1]`` exactly (``f(0) = 0``, ``f(1) = 1``) and keeps
    brighter values distinguishable instead of saturating them.

    Integer inputs are promoted to float32 — the stretch is *never* silently
    truncated back to the storage dtype (which would collapse the result to
    0/1/2).

    Parameters
    ----------
    a : float
        Softening parameter.  Smaller values = more linear near zero.
    propagate_ivar : bool
        Propagate a companion ``ivar`` through the stretch by the delta method
        (``d/dx arcsinh(a x) = a / sqrt(1 + (a x)**2)``), so the uncertainty
        stays consistent with the stretched flux, and back again by
        ``inverse()``.  Off by default, where ``ivar`` is passed through
        unchanged and a warning is emitted.
    """

    propagates_ivar = False

    def __init__(self, a: float = 1.0, *, propagate_ivar: bool = False) -> None:
        self.a = float(a)
        if self.a <= 0:
            raise ValueError(f"ArcsinhStretch 'a' must be > 0, got {self.a}")
        self._norm = math.asinh(self.a)
        self.propagate_ivar = bool(propagate_ivar)
        self.propagates_ivar = self.propagate_ivar

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        view = self.view(x, mask=mask)

        def stretched(flux: torch.Tensor) -> torch.Tensor:
            # In float64: a * x overflows float32 for large |x| (-1e38 * 10).
            wide = _upcast_for_precision(_for_gradients(flux), precision="float64")
            out = torch.arcsinh(wide * self.a).div_(self._norm)
            return out.to(_stretch_dtype(flux))

        def slope(flux: torch.Tensor) -> torch.Tensor:
            # d/dx [asinh(a x) / asinh(a)] = a / (sqrt(1 + (a x)^2) asinh(a))
            ax = _upcast_for_precision(flux) * self.a
            return self.a / (torch.sqrt(1.0 + ax * ax) * self._norm)

        if view.ivar is not None and not self.propagate_ivar:
            self._warn_ivar_not_propagated()
        return cast(
            torch.Tensor,
            view.stretched(
                stretched,
                "arcsinh",
                self.a,
                self._norm,
                slope=slope if self.propagate_ivar else None,
            ),
        )

    def inverse(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        def restored(flux: torch.Tensor) -> torch.Tensor:
            wide = _upcast_for_precision(_for_gradients(flux)) * self._norm
            return torch.sinh(wide).div_(self.a).to(_stretch_dtype(flux))

        def slope(flux: torch.Tensor) -> torch.Tensor:
            # d/dy [sinh(n y) / a] = n cosh(n y) / a
            wide = _upcast_for_precision(flux, precision="float64") * self._norm
            return torch.cosh(wide) * (self._norm / self.a)

        view = self.view(x, mask=mask)
        way = slope if self.propagate_ivar else None
        return cast(
            torch.Tensor,
            view.stretched(restored, "sinh", self.a, self._norm, slope=way),
        )

    def __repr__(self) -> str:
        return f"ArcsinhStretch(a={self.a})"


class LogStretch(FITSTransform):
    """Logarithmic stretch, safe for heavy-tailed flux distributions.

    .. note::
       Negative values are silently clamped to zero.  If your data may
       contain negatives (e.g. after sky subtraction), consider applying
       :class:`BackgroundSubtract` with an appropriate sky estimate first.

    Integer inputs return float32 (never a truncated integer result).

    Parameters
    ----------
    a : float
        Scale factor applied before the log.  Larger ``a`` compresses the
        low-flux region more gently.
    eps : float
        Floor value to prevent ``log(0)``. Since the argument is
        ``1 + a * max(x, 0) >= 1`` this only matters for pathological inputs.
    propagate_ivar : bool
        Propagate a companion ``ivar`` through the stretch by the delta method,
        and back again by ``inverse()``. A pixel that was clamped keeps an
        ``ivar`` of 0. Off by default, where ``ivar`` is passed through
        unchanged and a warning is emitted.
    """

    propagates_ivar = False

    def __init__(
        self,
        a: float = 1000.0,
        eps: float = 1e-9,
        *,
        propagate_ivar: bool = False,
    ) -> None:
        self.a = float(a)
        if self.a <= 0:
            raise ValueError(f"LogStretch 'a' must be > 0, got {self.a}")
        self.eps = float(eps)
        self._norm = math.log10(1.0 + self.a)
        self.propagate_ivar = bool(propagate_ivar)
        self.propagates_ivar = self.propagate_ivar

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        view = self.view(x, mask=mask)

        def positive(flux: torch.Tensor) -> torch.Tensor:
            # Upcast to float64 BEFORE 1 + a*x: a*x overflows float32 for
            # x > ~3.4e35 (a=1000), and float16 for x > ~65.
            wide = _upcast_for_precision(flux, precision="float64")
            return torch.clamp_min(wide, 0.0)

        def stretched(flux: torch.Tensor) -> torch.Tensor:
            inner = torch.clamp_min(1.0 + self.a * positive(flux), self.eps)
            return torch.log10(inner).div_(self._norm).to(_stretch_dtype(flux))

        def slope(flux: torch.Tensor) -> torch.Tensor:
            # d/dx [log10(1 + a x) / log10(1 + a)] = a / ((1 + a x) ln(1 + a)).
            # x < 0 is clamped flat, so its slope — and its information — is zero.
            xu = positive(flux)
            rising = self.a / ((1.0 + self.a * xu) * math.log1p(self.a))
            return torch.where(flux > 0, rising, torch.zeros_like(xu))

        if view.ivar is not None and not self.propagate_ivar:
            self._warn_ivar_not_propagated()
        return cast(
            torch.Tensor,
            view.stretched(
                stretched,
                "log",
                self.a,
                self._norm,
                self.eps,
                slope=slope if self.propagate_ivar else None,
            ),
        )

    def inverse(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        def restored(flux: torch.Tensor) -> torch.Tensor:
            orig_dtype = _stretch_dtype(flux)
            x_up = _upcast_for_precision(flux, precision="float64")
            # In float64 (float32 on MPS), then clamped at the output dtype's
            # largest finite value: float32 holds 1e35, which an exponent cap of
            # 37.9 turned into 7.943e34.
            max_safe_exp = math.log10(torch.finfo(x_up.dtype).max)
            exponent = (x_up * self._norm).clamp_max(max_safe_exp)
            val = torch.pow(10.0, exponent).sub_(1.0).div_(self.a)
            return val.clamp_max(torch.finfo(orig_dtype).max).to(orig_dtype)

        def slope(flux: torch.Tensor) -> torch.Tensor:
            # d/dy [(10**(n y) - 1) / a] = n ln(10) 10**(n y) / a
            wide = _upcast_for_precision(flux, precision="float64") * self._norm
            return torch.pow(10.0, wide) * (self._norm * math.log(10.0) / self.a)

        view = self.view(x, mask=mask)
        way = slope if self.propagate_ivar else None
        return cast(
            torch.Tensor,
            view.stretched(restored, "power", self.a, self._norm, slope=way),
        )

    def __repr__(self) -> str:
        return f"LogStretch(a={self.a}, eps={self.eps})"


class SqrtStretch(FITSTransform):
    """Square-root stretch — stabilises Poisson variance.

    .. note::
       Negative values are silently clamped to zero.

    Because ``sqrt`` is variance-stabilising for Poisson counts (for which
    ``var(x) = x``), enabling ``propagate_ivar`` yields a nearly constant
    inverse variance of ``4`` across the frame — the classic result that the
    stretched data have unit-ish noise regardless of flux level.

    Integer inputs return float32 on both passes (never a truncated or
    wrapped integer result), matching :class:`ArcsinhStretch` and
    :class:`LogStretch`.

    Parameters
    ----------
    propagate_ivar : bool
        Propagate a companion ``ivar`` through the stretch by the delta method
        (``d/dx sqrt(x) = 1 / (2 sqrt(x))``), and back again by
        ``inverse()``. A pixel that was clamped keeps an ``ivar`` of 0.  Off by
        default, where ``ivar`` is passed through unchanged and a warning is
        emitted.
    """

    propagates_ivar = False

    def __init__(self, *, propagate_ivar: bool = False) -> None:
        self.propagate_ivar = bool(propagate_ivar)
        self.propagates_ivar = self.propagate_ivar

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        view = self.view(x, mask=mask)

        def stretched(flux: torch.Tensor) -> torch.Tensor:
            positive = torch.clamp_min(_upcast_for_precision(flux), 0.0)
            return torch.sqrt(positive).to(_stretch_dtype(flux))

        def slope(flux: torch.Tensor) -> torch.Tensor:
            # d/dx sqrt(x) = 1 / (2 sqrt(x)). The clamp makes x <= 0 flat; keep
            # the denominator off zero so a clamped pixel cannot emit inf/NaN
            # slopes.
            xu = torch.clamp_min(_upcast_for_precision(flux), 0.0)
            denom = torch.sqrt(torch.clamp_min(xu, torch.finfo(xu.dtype).tiny))
            return torch.where(flux > 0, 0.5 / denom, torch.zeros_like(xu))

        if view.ivar is not None and not self.propagate_ivar:
            self._warn_ivar_not_propagated()
        return cast(
            torch.Tensor,
            view.stretched(
                stretched, "root", slope=slope if self.propagate_ivar else None
            ),
        )

    def inverse(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        def restored(flux: torch.Tensor) -> torch.Tensor:
            return torch.square(_upcast_for_precision(flux)).to(_stretch_dtype(flux))

        view = self.view(x, mask=mask)
        if view.ivar is None or not self.propagate_ivar:
            return cast(torch.Tensor, view.apply(restored))
        # d/dy y**2 = 2 y
        slope = 2.0 * _upcast_for_precision(view.flux)
        ivar = self.delta_ivar(view.ivar, slope)
        return cast(torch.Tensor, view.apply(restored, ivar=ivar))

    def __repr__(self) -> str:
        return "SqrtStretch()"
