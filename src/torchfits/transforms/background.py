"""Tiled background estimation (SExtractor-style mesh).

:class:`BackgroundSubtract` removes a single global median, which is wrong for
wide-field mosaics where the sky level drifts across the frame. SExtractor
(Bertin & Arnouts 1996) instead divides the frame into a mesh of tiles,
sigma-clips each tile, smooths the resulting background map and interpolates
it back to full resolution. :class:`MeshBackgroundSubtract` implements that
recipe in torch and is mask/IVAR aware per tile.
"""

from __future__ import annotations

import functools
from fractions import Fraction
from typing import Any, Callable, Tuple

import torch
from torchfits import _native

from .base import FITSTransform
from .helpers import (
    _ThreadedAttr,
    _broadcast_shape,
    _can_sync,
    _half_up,
    _is_plain,
    _sample_index,
    _stats_upcast,
    estimate_background,
)
from .state import SCALABLE

__all__ = ["MeshBackgroundSubtract"]


def _median_filter_3x3(grid: torch.Tensor) -> torch.Tensor:
    """3×3 median filter over the last two dims (edge-padded).

    NaN tiles (empty or too sparse) are ignored so one bad tile does not wipe
    its neighbourhood; an all-NaN neighbourhood stays NaN and falls back to
    the frame level downstream. Edge replication is done with explicit concatenation because
    ``F.pad(mode="replicate")`` only accepts rank-3+ inputs.
    """
    padded = torch.cat([grid[..., :1, :], grid, grid[..., -1:, :]], dim=-2)
    padded = torch.cat([padded[..., :, :1], padded, padded[..., :, -1:]], dim=-1)
    neighbours = torch.stack(
        [
            padded[..., dy : dy + grid.shape[-2], dx : dx + grid.shape[-1]]
            for dy in range(3)
            for dx in range(3)
        ],
        dim=-1,
    )
    # A 3×3 window is small enough to count ranks directly. This avoids the
    # sort and nanmedian kernels that abort on MPS with the oldest torch.
    valid = ~torch.isnan(neighbours)
    count = valid.sum(dim=-1, keepdim=True)
    rank = (count - 1) // 2
    cumulative = (neighbours.unsqueeze(-2) <= neighbours.unsqueeze(-1)).sum(dim=-1)
    median = torch.where(valid & (cumulative > rank), neighbours, float("inf")).amin(-1)
    return torch.where(count.squeeze(-1) > 0, median, float("nan"))


def _clipped_center(
    x: torch.Tensor,
    keep: torch.Tensor,
    ivar: torch.Tensor | None,
    *,
    weighted: bool,
    n_sigma: float,
    max_iter: int,
) -> torch.Tensor:
    """Sigma-clipped background of each row of *x* (last dim, keepdim).

    *x* is in the stats dtype; *keep* marks the valid elements (finite and
    unmasked). Each pass re-estimates the centre and scale with
    :func:`estimate_background` on the surviving elements and rejects those
    more than ``n_sigma`` scales from the centre, for up to ``max_iter``
    passes. A row whose scale is zero or undefined is not clipped (there is
    no width to clip against). Every row is clipped in the same tensor
    passes; on CPU the loop stops once no row changes, elsewhere it runs all
    passes (same result, no device synchronisation).
    """
    if not (weighted and ivar is not None):
        if _is_plain(x, keep):
            # The same steps for one row after the other.
            median: torch.Tensor | None = _native.clipped_medians(
                x.contiguous(), keep.contiguous(), n_sigma, max_iter
            )
            if median is not None:
                return median
        return _sorted_clipped_median(x, keep, n_sigma=n_sigma, max_iter=max_iter)
    if _is_plain(x, keep, ivar):
        weights = _stats_upcast(ivar).contiguous()
        of_rows: torch.Tensor | None = _native.weighted_clipped_medians(
            x.contiguous(), weights, n_sigma, max_iter, keep.contiguous()
        )
        if of_rows is not None:
            return of_rows
    return _selection_clipped_center(
        x, keep, ivar, weighted=weighted, n_sigma=n_sigma, max_iter=max_iter
    )


def _selection_clipped_center(
    x: torch.Tensor,
    keep: torch.Tensor,
    ivar: torch.Tensor | None,
    *,
    weighted: bool,
    n_sigma: float,
    max_iter: int,
) -> torch.Tensor:
    """:func:`_clipped_center` with one pair of selections per pass.

    The general path (inverse-variance weighted statistics have no sorted
    window shortcut); the unweighted case is computed identically, and
    faster, by :func:`_sorted_clipped_median`.
    """

    def stats(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The rows are already the (sub)sample: no second subsampling.
        return estimate_background(
            x, dim=(-1,), mask=k, ivar=ivar, weighted=weighted, exact=True
        )

    med, std = stats(keep)
    for _ in range(max_iter):
        limit = std * n_sigma
        clippable = torch.isfinite(limit) & (limit > 0)
        inside = (x - med).abs() <= limit
        new_keep = keep & (inside | ~clippable)
        if _can_sync(x) and torch.equal(new_keep, keep):
            break
        keep = new_keep
        med, std = stats(keep)
    return med


def _sorted_order_stat_pair(
    s: torch.Tensor, start: torch.Tensor, count: torch.Tensor, q: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank bookkeeping of ``torch.nanquantile`` for a sorted window.

    Returns ``(index_below, index_above, weight)`` into *s* for quantile *q*
    of the ``count`` elements starting at ``start`` -- the same float rank,
    truncation and weight ``nanquantile`` uses, so a ``lerp`` of the two
    gathered values reproduces it bit for bit.
    """
    rank = (q * (count - 1)).clamp_min(0)
    below = rank.to(torch.int64)
    weight = rank - below
    above = rank.ceil().to(torch.int64)
    return start + below, start + above, weight


def _sorted_clipped_median(
    x: torch.Tensor, keep: torch.Tensor, *, n_sigma: float, max_iter: int
) -> torch.Tensor:
    """:func:`_clipped_center` (unweighted) from one sort per row.

    Sorting each row once turns every later step into index arithmetic:
    the surviving set of a median/MAD sigma clip is always a contiguous
    window of the sorted row (``|x - median| <= limit`` holds on an interval
    of values, and intersections of intervals are intervals), its median is
    two gathers, its MAD is the k-th smallest of two sorted runs (the
    deviations left and right of the median), found by a vectorised binary
    search, and the clip is two more binary searches. Every comparison is
    the elementwise one of :func:`_clipped_center`, so the result is
    identical to it, at the cost of one sort instead of two selections per
    pass.
    """
    n = int(x.shape[-1])
    if n == 0:
        return x.new_full((*x.shape[:-1], 1), float("nan"))
    inf = torch.full((), float("inf"), dtype=x.dtype, device=x.device)
    s = torch.sort(torch.where(keep, x, inf), dim=-1).values
    nan = torch.full((), float("nan"), dtype=x.dtype, device=x.device)
    half = torch.full((), 0.5, dtype=x.dtype, device=x.device)
    steps = n.bit_length() + 1  # enough halvings of any window in [0, n]
    top = n - 1

    def at(idx: torch.Tensor) -> torch.Tensor:
        return s.gather(-1, idx.clamp(0, top))

    def deviation(idx: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
        return (at(idx) - center).abs()

    def first_true(
        lo: torch.Tensor,
        hi: torch.Tensor,
        predicate: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        # Smallest i in [lo, hi) with predicate(i) (monotone False -> True),
        # else hi; a fixed number of steps for every row.
        for _ in range(steps):
            active = lo < hi
            mid = torch.div(lo + hi, 2, rounding_mode="floor")
            ok = predicate(mid)
            hi = torch.where(active & ok, mid, hi)
            lo = torch.where(active & ~ok, mid + 1, lo)
        return lo

    def median_mad(
        lo_i: torch.Tensor, hi_i: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        count = hi_i - lo_i
        empty = count <= 0
        b_idx, a_idx, w = _sorted_order_stat_pair(s, lo_i, count, half)
        med = torch.lerp(at(b_idx), at(a_idx), w)
        med = torch.where(empty, nan, med)
        center = torch.where(empty, torch.zeros_like(med), med)
        # Split of the window at the median: [lo_i, p) below, [p, hi_i) at
        # or above. Deviations ascend leftwards from p-1 and rightwards from
        # p: two sorted runs whose merged order statistics are the MAD's.
        p = first_true(lo_i, hi_i, lambda i: at(i) >= center)
        n_left, n_right = p - lo_i, hi_i - p
        rank = (half * (count - 1)).clamp_min(0)
        r = rank.to(torch.int64)
        w2 = rank - r
        # Smallest number i of left-run elements among the r+1 smallest.
        lo_k = (r + 1 - n_right).clamp_min(0)
        hi_k = torch.minimum(n_left, r + 1)

        def take_left(i: torch.Tensor) -> torch.Tensor:
            j = r + 1 - i
            stop = (i >= n_left) | (j <= 0)
            return stop | (deviation(p - 1 - i, center) >= deviation(p + j - 1, center))

        i = first_true(lo_k, hi_k, take_left)
        j = r + 1 - i
        neg = torch.full_like(med, float("-inf"))
        pos = torch.full_like(med, float("inf"))
        d_lo = torch.maximum(
            torch.where(i > 0, deviation(p - i, center), neg),
            torch.where(j > 0, deviation(p + j - 1, center), neg),
        )
        d_hi = torch.minimum(
            torch.where(i < n_left, deviation(p - 1 - i, center), pos),
            torch.where(j < n_right, deviation(p + j, center), pos),
        )
        mad = torch.where(w2 > 0, torch.lerp(d_lo, d_hi, w2), d_lo)
        std = torch.where(empty, nan, mad) * 1.4826
        return med, center, p, std

    lo_i = torch.zeros((*x.shape[:-1], 1), dtype=torch.int64, device=x.device)
    hi_i = keep.sum(dim=-1, keepdim=True)
    med, center, p, std = median_mad(lo_i, hi_i)
    for _ in range(max_iter):
        limit = std * n_sigma
        clippable = torch.isfinite(limit) & (limit > 0)

        def inside(i: torch.Tensor) -> torch.Tensor:
            return deviation(i, center) <= limit

        new_lo = first_true(lo_i, p, inside)
        new_hi = first_true(p, hi_i, lambda i: ~inside(i))
        new_lo = torch.where(clippable, new_lo, lo_i)
        new_hi = torch.where(clippable, new_hi, hi_i)
        if _can_sync(x) and torch.equal(new_lo, lo_i) and torch.equal(new_hi, hi_i):
            break
        lo_i, hi_i = new_lo, new_hi
        med, center, p, std = median_mad(lo_i, hi_i)
    return med


@functools.lru_cache(maxsize=64)
def _tile_edges(size: int, tiles: int) -> tuple[int, ...]:
    """Tile boundaries ``round(i * size / tiles)`` (round half to even).

    Exact rational arithmetic, so no host round-trip through a tensor; the
    values equal ``torch.linspace(0, size, tiles + 1).round()``.
    """
    return tuple(round(Fraction(i * size, tiles)) for i in range(tiles + 1))


_TILE_INDEX_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}


def _tile_index(
    height: int,
    width: int,
    gh: int,
    gw: int,
    max_samples: int | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather indices laying a ``(H, W)`` frame out as ``(gh, gw, P)`` tiles.

    Returns ``(rows, cols, pad_valid, tile_pixels)``: ``image[..., rows,
    cols]`` is ``(..., gh, gw, P)`` with every tile's pixels along the last
    dim. Tiles differ in size by at most one row/column; shorter tiles are
    padded with a repeat of their last row/column, marked ``False`` in
    ``pad_valid`` ``(gh, gw, P)``. ``tile_pixels`` ``(gh, gw)`` is each
    tile's true pixel count. With ``max_samples`` below the padded tile
    size, ``P`` is a fixed, seeded stratified subsample of each tile's
    positions (:func:`_sample_index`), the same for every tile. Built on the
    host once per geometry and cached per device.
    """
    key = (height, width, gh, gw, max_samples, str(device))
    cached = _TILE_INDEX_CACHE.get(key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    ys = _tile_edges(height, gh)
    xs = _tile_edges(width, gw)
    h_list = [ys[i + 1] - ys[i] for i in range(gh)]
    w_list = [xs[j + 1] - xs[j] for j in range(gw)]
    hmax, wmax = max(h_list), max(w_list)
    hs = torch.tensor(h_list, dtype=torch.int64)
    ws = torch.tensor(w_list, dtype=torch.int64)
    positions = hmax * wmax
    if max_samples is not None and positions > max_samples:
        flat = _sample_index(positions, max_samples, torch.device("cpu"))
    else:
        flat = torch.arange(positions, dtype=torch.int64)
    k = torch.div(flat, wmax, rounding_mode="floor")  # row inside the tile
    m = flat - k * wmax  # column inside the tile
    y0 = torch.tensor(ys[:-1], dtype=torch.int64)
    x0 = torch.tensor(xs[:-1], dtype=torch.int64)
    rows = y0[:, None] + torch.minimum(k[None, :], hs[:, None] - 1)  # (gh, P)
    cols = x0[:, None] + torch.minimum(m[None, :], ws[:, None] - 1)  # (gw, P)
    pad_valid = (k[None, None, :] < hs[:, None, None]) & (
        m[None, None, :] < ws[None, :, None]
    )
    out = (
        rows[:, None, :].to(device),
        cols[None, :, :].to(device),
        pad_valid.to(device),
        (hs[:, None] * ws[None, :]).to(device),
    )
    if len(_TILE_INDEX_CACHE) >= 32:
        _TILE_INDEX_CACHE.clear()
    _TILE_INDEX_CACHE[key] = out
    return out


#: Pixels per tile the default (``exact=False``) mesh estimate reads.
MESH_TILE_SAMPLES: int = 1 << 12


class MeshBackgroundSubtract(FITSTransform):
    """Subtract a smoothly varying background estimated on a tile mesh.

    The trailing two dimensions are treated as spatial (``..., H, W``); any
    leading dimensions are batched, so this works for multi-band stacks and
    ``(C, H, W)`` cubes as well as single frames.

    Parameters
    ----------
    mesh : tuple[int, int]
        Number of background tiles along ``(H, W)``. Each is sigma-clipped
        independently. Default ``(8, 8)``.
    n_sigma, max_iter : float, int
        Per-tile sigma clipping: pixels more than ``n_sigma`` robust standard
        deviations (1.4826 × MAD, or the weighted RMS when ``weighted``) from
        the tile median are rejected and the statistics re-estimated, for up
        to ``max_iter`` passes or until nothing new is rejected. The tile
        background is the median of the surviving pixels. ``n_sigma`` must be
        > 0; ``max_iter=0`` disables clipping (plain tile median).
    filter_mesh : bool
        Apply a 3×3 median filter to the tile grid before interpolation, as
        SExtractor does, to stop bright sources from imprinting on the sky
        map. Default ``True``. At the edges of the image, the outermost tiles
        take the places of those that are missing. SExtractor and photutils
        leave them out there.
    min_tile_pixels : int
        Tiles with fewer valid pixels than this fall back to the frame-level
        background. Default ``4``.
    weighted : bool
        Use inverse-variance weighted tile statistics when ``ivar`` is
        present.
    exact : bool
        ``False`` (default): each tile's clipped median is taken from a
        fixed, seeded stratified sample of ``MESH_TILE_SAMPLES`` (4096)
        positions in the tile, and ``min_tile_pixels`` is checked against
        the valid count that sample implies. ``True`` uses every pixel.
        Tiles at or below 4096 pixels are exact either way.

    All tiles of every image in the batch are estimated together in the
    same tensor passes (no per-tile or per-image Python loop, no read-back
    to the host on CUDA/MPS).

    Examples
    --------
    >>> pipeline = Compose(
    ...     [MeshBackgroundSubtract(mesh=(8, 8)), ArcsinhStretch(a=0.1)]
    ... )
    >>> sky_subtracted = pipeline(image)
    """

    expects = SCALABLE
    propagates_ivar = True  # pure offset: variance is unchanged
    _last_bg = _ThreadedAttr()

    def __init__(
        self,
        mesh: Tuple[int, int] = (8, 8),
        *,
        n_sigma: float = 3.0,
        max_iter: int = 5,
        filter_mesh: bool = True,
        min_tile_pixels: int = 4,
        weighted: bool = False,
        exact: bool = False,
    ) -> None:
        if len(mesh) != 2 or mesh[0] < 1 or mesh[1] < 1:
            raise ValueError(f"mesh must be two positive ints, got {mesh!r}")
        if min_tile_pixels < 1:
            raise ValueError("min_tile_pixels must be >= 1")
        if not (float(n_sigma) > 0.0):
            raise ValueError(f"n_sigma must be > 0, got {n_sigma!r}")
        if int(max_iter) < 0:
            raise ValueError(f"max_iter must be >= 0, got {max_iter!r}")
        self.mesh = (int(mesh[0]), int(mesh[1]))
        self.n_sigma = float(n_sigma)
        self.max_iter = int(max_iter)
        self.filter_mesh = bool(filter_mesh)
        self.min_tile_pixels = int(min_tile_pixels)
        self.weighted = bool(weighted)
        self.exact = bool(exact)

    def _clip(
        self, x: torch.Tensor, keep: torch.Tensor, ivar: torch.Tensor | None
    ) -> torch.Tensor:
        return _clipped_center(
            x,
            keep,
            ivar,
            weighted=self.weighted,
            n_sigma=self.n_sigma,
            max_iter=self.max_iter,
        )

    def _estimate_grid(
        self,
        flux: torch.Tensor,
        mask: torch.Tensor | None,
        ivar: torch.Tensor | None,
    ) -> torch.Tensor:
        """The background of each tile, ``(..., gh, gw)``.

        A tile with fewer than ``min_tile_pixels`` valid pixels cannot pin its
        background (one garbage pixel would become the sky level), so it falls
        back to the frame level."""
        if self.weighted and ivar is not None:
            tiles = None
        else:
            ivar = None
            tiles = self._tiles_natively(flux, mask)
        grid, of_frame = tiles or self._tiles(flux, mask, ivar)
        if self.filter_mesh and grid.shape[-2] > 1 and grid.shape[-1] > 1:
            grid = _median_filter_3x3(grid)

        # Tiles with too few valid pixels (or a fully masked tile) are NaN:
        # fall back to the frame-level background so the correction stays
        # continuous instead of punching holes in the data. A fully invalid
        # frame falls back to 0 (no correction) rather than NaN-poisoning
        # every output pixel. The tiles cover the frame, so their pixels (or
        # samples) together are the frame's.
        # (On CPU, where checking is free, skip it when no tile needs it.)
        if _can_sync(grid) and bool(torch.isfinite(grid).all()):
            return grid
        grid = torch.where(torch.isfinite(grid), grid, of_frame())
        return torch.where(torch.isfinite(grid), grid, torch.zeros_like(grid))

    def _tiles_natively(
        self, flux: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, Callable[[], torch.Tensor]] | None:
        """:meth:`_tiles` without weights, of frames in the memory of the CPU.
        ``None`` for others."""
        if not _is_plain(flux, mask):
            return None
        keep = None
        if mask is not None:
            if _broadcast_shape(mask.shape, flux.shape) != flux.shape:
                return None
            keep = mask.to(torch.bool).expand(flux.shape).contiguous()
        edges, places = self._layout(flux)
        x, clip = _half_up(flux).contiguous(), (self.n_sigma, self.max_iter)

        def medians(together: bool) -> Any:
            least = self.min_tile_pixels
            return _native.tile_medians(
                x, *edges, places, *clip, least, keep=keep, together=together
            )

        grid = medians(together=False)
        return None if grid is None else (grid, lambda: medians(together=True))

    def _layout(
        self, flux: torch.Tensor
    ) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], torch.Tensor | None]:
        """Where the tiles begin and end along ``(H, W)``, and at which places
        of the largest one a pixel counts (``None``: everywhere)."""
        rows, columns = (
            _tile_edges(size, min(tiles, size))
            for size, tiles in zip(map(int, flux.shape[-2:]), self.mesh)
        )
        tallest, widest = (
            max(end - start for start, end in zip(edges, edges[1:]))
            for edges in (rows, columns)
        )
        places = None
        if not self.exact and tallest * widest > MESH_TILE_SAMPLES:
            places = _sample_index(
                tallest * widest, MESH_TILE_SAMPLES, torch.device("cpu")
            )
        return (rows, columns), places

    def _tiles(
        self,
        flux: torch.Tensor,
        mask: torch.Tensor | None,
        ivar: torch.Tensor | None,
    ) -> tuple[torch.Tensor, Callable[[], torch.Tensor]]:
        """The clipped median of each tile, NaN where it has too few valid
        pixels, and a function for that of all tiles of a frame together."""
        height, width = int(flux.shape[-2]), int(flux.shape[-1])
        rows, cols, pad_valid, tile_pixels = _tile_index(
            height,
            width,
            min(self.mesh[0], height),
            min(self.mesh[1], width),
            None if self.exact else MESH_TILE_SAMPLES,
            flux.device,
        )
        # (..., gh, gw, P): every tile of every image along the last dim, in
        # the stats dtype (NaN must be representable for integer flux).
        values = _stats_upcast(flux[..., rows, cols])
        valid = pad_valid & torch.isfinite(values)
        if mask is not None:
            full = mask.to(torch.bool).expand(_broadcast_shape(mask.shape, flux.shape))
            valid = valid & full[..., rows, cols]
            values = values.expand_as(valid)
        tile_ivar = None
        if ivar is not None:
            tile_ivar = ivar.expand(_broadcast_shape(ivar.shape, flux.shape))[
                ..., rows, cols
            ].expand_as(valid)
        grid = self._clip(values, valid, tile_ivar).squeeze(-1)
        # Sampled tiles scale their valid count by the fraction of the tile the
        # sample covers (integer arithmetic: exact when every pixel is read).
        n_valid = valid.sum(dim=-1)
        covered = pad_valid.sum(dim=-1)
        enough = n_valid * tile_pixels >= self.min_tile_pixels * covered
        grid = torch.where(enough, grid, torch.full_like(grid, float("nan")))

        def of_frame() -> torch.Tensor:
            return self._clip(
                values.flatten(-3),
                valid.flatten(-3),
                None if tile_ivar is None else tile_ivar.flatten(-3),
            ).unsqueeze(-1)

        return grid, of_frame

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        view = self.view(x, mask=mask)
        flux = view.flux
        if flux.ndim < 2:
            raise ValueError(
                "MeshBackgroundSubtract needs at least 2 dims (..., H, W), "
                f"got shape {tuple(flux.shape)}"
            )
        if flux.numel() == 0 or flux.shape[-2] == 0 or flux.shape[-1] == 0:
            # No pixels: there is no background to measure or subtract, so
            # the (empty) flux passes through unchanged with defined shapes
            # instead of dying inside the tile/interpolation kernels. The
            # (zero) background is still recorded so inverse() round-trips,
            # and integer flux still promotes like a non-empty frame.
            empty = _stats_upcast(flux)
            self._last_bg = torch.zeros_like(empty)
            return view.replace(empty - self._last_bg)
        effective = view.effective_mask(mask)
        # For gradients, the background is a constant, as the statistics of all other
        # transforms are, and what inverse() needs does not keep a graph alive.
        with torch.no_grad():
            grid = self._estimate_grid(flux, effective, view.ivar)
            height, width = int(flux.shape[-2]), int(flux.shape[-1])
            gh, gw = int(grid.shape[-2]), int(grid.shape[-1])
            # interpolate() needs (N, C, H, W): flatten the leading batch dims.
            flat = grid.reshape(-1, 1, gh, gw)
            bg = torch.nn.functional.interpolate(
                flat,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(*grid.shape[:-2], height, width)
        self._last_bg = bg
        return view.apply(torch.sub, bg)

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        if self._last_bg is None:
            raise RuntimeError(
                "MeshBackgroundSubtract.inverse() requires a prior forward() pass."
            )
        view = self.view(x, mask=mask)
        return view.apply(torch.add, self._last_bg)

    def __repr__(self) -> str:
        return (
            f"MeshBackgroundSubtract(mesh={self.mesh}, "
            f"filter_mesh={self.filter_mesh}, weighted={self.weighted}, "
            f"exact={self.exact})"
        )
