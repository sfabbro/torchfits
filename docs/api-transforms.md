# Transforms

Header-aware preprocessing for FITS images and tables.

## When to use

- High-dynamic-range **visualization** (arcsinh, zscale, log/sqrt stretches)
- **Model input** scaling that you want reusable across a Dataset
- FITS **BSCALE / null** hygiene (`FITSHeaderScale`, `TNullToNan`, column scale)

## When not to

- You need raw ADU / physical values as stored — use `read_tensor` / `table.read`
- One-off arithmetic on a single tensor — plain PyTorch is enough
- Catalog filtering — use `table.read(..., where=)` (native pushdown), not transforms

Wire a pipeline into training with `FitsTensorDataset(..., transform=pipeline)`
or call it on a tensor from `read_tensor`. See [Data module](api-data.md) for
when to introduce a Dataset / `make_loader`.

!!! note "RGB"
    Pretty auto RGB is `torchfits.transforms.rgb` (shortest wavelength first;
    also `torchfits convert … --to png`). Astropy-parity Lupton remains
    `lupton_rgb` (`--recipe lupton`).

All transforms implement the `FITSTransform` callable protocol
(`forward` / `inverse` / `__call__`). They are **not**
`torch.nn.Module` subclasses — wrap with `as_module` (or
`AsModule`) for `nn.Sequential`. Inverse state (the statistics a forward pass keeps for
`inverse()`) is cached per instance **and per thread**: for a bare tensor or a
dict payload, `inverse()` uses the calling thread's latest `forward()` on that
instance, so `forward(a); forward(b); inverse(...)` restores with `b`'s
statistics. A typed `Payload` carries its own: `forward()` records them in
`meta["torchfits.inverse_stats"]` and `inverse()` of that payload uses (and
removes) them, so several samples can be in flight on one instance.
Construct one pipeline per worker when `num_workers > 0`.

```python
from torchfits.transforms import (
    ArcsinhStretch,
    BackgroundSubtract,
    Compose,
    ZScaleNormalize,
)

pipeline = Compose([BackgroundSubtract(), ArcsinhStretch(a=0.1), ZScaleNormalize()])
normalized = pipeline(image)
restored = pipeline.inverse(normalized)
```

### Companions: `ivar`, `mask`, and data state

Every transform accepts a bare `torch.Tensor`, the
`{"flux", "ivar"?, "mask"?}` dict that `torchfits.data` emits when you pass
`ivar_hdu=` / `mask_hdu=`, or the typed `Payload` container. Built-ins read and
rebuild whichever container you handed them — a dict in gives a dict out, and
unknown dict keys (`wavelength`, `meta`, …) are carried through untouched.

**Inverse variance propagates exactly through affine transforms.** If flux
becomes `a·x + b`, then `ivar` becomes `ivar / a²` (an additive offset leaves
the variance alone). This holds for every normalizer except
`PercentileClipNormalize`, and for `BackgroundSubtract`,
`MeshBackgroundSubtract`, `AffineTransform`, the header-scaling transforms and
any `Compose` of them.

For the **nonlinear stretches** — `ArcsinhStretch`, `LogStretch`, `SqrtStretch` —
pass `propagate_ivar=True` to propagate `ivar` by the delta method
(`ivar / (df/dx)²`). For `SqrtStretch` on Poisson counts (`var(x) = x`) this
recovers the classic variance-stabilised constant `ivar = 4`. Where a stretch
clamps — `LogStretch`/`SqrtStretch` at or below zero — the map is locally flat
and the output no longer constrains the input, so `ivar` is set to `0` there
instead of a spuriously finite value. `inverse()` takes the `ivar` back the same
way; a clamped pixel keeps `0`.

Left at the default (`False`), a companion `ivar` is passed through unchanged
and a warning fires **once per instance**, because it no longer strictly
describes the transformed flux. The clipping transforms (`SigmaClip`,
`AsymmetricSigmaClip`, `PercentileClipNormalize`) are projections rather than
invertible maps, so they always pass `ivar` through and warn.

**Data states.** `DataState` names the processing stage of a payload so a
transform can refuse data it would silently corrupt:

| State | Meaning | Produced by |
|---|---|---|
| `STORED` | Raw FITS storage codes, `BSCALE`/`BZERO` not applied | `read_tensor(..., raw_scale=True)` |
| `PHYSICAL` | Calibrated physical values | Default `read_tensor` / `table.read_torch` |
| `CONTINUUM_NORMALIZED` | Spectra divided by their continuum | Your pipeline |
| `NORMALIZED` | Dimensionless model input | The normalizers here |

Data read with the default reader is already `PHYSICAL`, so
`FITSHeaderScale` would scale it a **second** time. Declare the state in the
payload and the transform raises `DataStateError` instead:

```python
from torchfits.transforms import FITSHeaderScale

FITSHeaderScale(bscale=0.5)({"flux": counts, "state": "physical"})
# DataStateError: FITSHeaderScale expects state [stored], but the payload
# declares 'physical'.  The default reader returns *physical* values already
# (BSCALE/BZERO applied). Read with raw_scale=True for stored codes, or drop
# the header-scaling transform.
```

| Exception | Raised when | Also a |
|---|---|---|
| `torchfits.transforms.DataStateError` | a transform is given a payload whose declared `state` is not one it accepts | `ValueError`, `TorchFitsError` |

Bare tensors carry no declared state and are never rejected.
`calibration_state(header, raw_scale=True)` returns the
state a reader actually produced, and `Payload(flux=..., ivar=..., mask=...,
state=...)` is the typed equivalent of the dict payload.

The state is **maintained**: a transform stamps what it produced onto any
payload that already declares a state, so `FITSHeaderScale` on a `STORED`
payload yields a `PHYSICAL` one and a second `FITSHeaderScale` in the same
pipeline raises instead of scaling twice. `inverse()` accepts what its own
`forward()` produced and restores the state it consumed, so
`t.inverse(t(payload))` round-trips. The exception is `FITSHeaderNormalize`,
whose `inverse()` removes the declared state instead. Payloads that never
declared a state are left exactly as they were (no `state` key is added).

Flux-scaling transforms (the normalizers, `BackgroundSubtract`,
`MeshBackgroundSubtract`, `FITSHeaderNormalize`) accept `STORED`, `PHYSICAL`
and `NORMALIZED` but **refuse `CONTINUUM_NORMALIZED`**: dividing an
already-continuum-normalized spectrum by another per-spectrum statistic
discards the common flux scale the normalization established. Clear the state
if you really mean to rescale such data.

### Batches, axes and devices

Every transform and helper takes a single image `(H, W)`, a cube `(C, H, W)`
or a batch `(B, C, H, W)` — the batch is processed in the same tensor passes,
never one sample at a time in Python. One rule fixes which pixels share a
statistic:

- Statistics are computed over `dim` — the trailing spatial dims `(-2, -1)`
  by default — and **every other dim indexes its own group**. A
  `(B, C, H, W)` batch therefore gets one median (min, quantile, zscale
  limit, …) per image and band; each image comes back exactly as if it had
  been passed alone.
- `dim=(-3, -2, -1)` makes the group one whole sample (all bands together:
  one scale per image, colour ratios preserved).
- `GlobalScalarNorm` and `InterquantileScale` default to `dim=None`, which
  reduces over **every** dim, the batch included. On a batch, pass
  `dim=(-3, -2, -1)` (or `(-2, -1)`) so samples do not share a statistic.
- `MeshBackgroundSubtract` always tiles the two trailing dims; `rgb()` takes
  a `(B, C, H, W)` batch and returns `(B, H, W, 3)`.

```python
from torchfits.transforms import (
    ArcsinhStretch,
    Compose,
    InterquantileScale,
    MeshBackgroundSubtract,
    rgb,
)

batch = 100.0 + torch.randn(16, 3, 64, 64)  # (B, C, H, W); .to("cuda") works the same
batch_pipeline = Compose(
    [
        MeshBackgroundSubtract(mesh=(4, 4)),  # a sky map per image and band
        ArcsinhStretch(a=0.1),
        InterquantileScale(dim=(-3, -2, -1)),  # one scale per image
    ]
)
model_input = batch_pipeline(batch)
previews = rgb(batch)  # (16, 64, 64, 3)
```

Transforms run on whatever device the input lives on (CPU, CUDA, MPS) and
never read a value back to the host on the way: no `.item()`, no
`.cpu()`, no Python branch on a tensor value and no output whose shape depends
on the data, so a pipeline never stalls the device queue. Iterative clips
(`SigmaClip`, the per-tile clip of `MeshBackgroundSubtract`) stop early once
nothing changes only for CPU tensors, where checking is free; on an
accelerator they run their fixed number of passes, which gives the same
result. IRAF zscale always runs its five passes. Sampled statistics (below)
use a fixed seed, so every transform is deterministic: the same input gives
the same output on every call and every device.

### Missing data, NaN and dtypes

One table covers every transform (identity transforms excepted, see
[Masks](#masks)):

| Input | In the statistics | Output flux | Output `ivar` |
|---|---|---|---|
| `mask` `False` (argument or payload field) | excluded | `NaN` | `0` |
| `NaN`, `+inf` or `-inf` | excluded | `NaN` | `0` |
| `ivar` `0`, negative or non-finite | used as usual; weight 0 with `weighted=True` | transformed as usual | propagated (stays `0`) |
| A group (image, band, tile) with no valid pixel | `NaN` | `NaN` | `0` |
| A constant group (spread 0) | spread 0 | `0` for every centring or `[0, 1]` normalizer; `1` for `GlobalScalarNorm`; `x / eps` for zero-preserving `SigmaNormalize` / `InterquantileScale` | scaled like the flux |
| Saturated pixels (many equal values) | ordinary ties: medians and quantiles interpolate exactly as `numpy` does | transformed as usual | as usual |
| An empty tensor (any zero-size dim) | — | empty, same shape, output dtype as below | empty |
| A pixel `SigmaClip` / `AsymmetricSigmaClip` rejects | excluded from later passes | the `fill` value (`NaN` with `fill="nan"`) | passed through (with a warning) |

The gradient of a missing pixel is 0, and it does not touch those of its neighbours.

Mask a pixel whose `ivar` you do not trust with
`combine_masks(mask, mask_from_ivar(ivar))`; transforms never drop a pixel
for its `ivar` alone.

Dtypes:

| Input dtype | Output dtype |
|---|---|
| `float32`, `float64` | the same |
| `float16`, `bfloat16` | the same; statistics and arithmetic run in `float32`, and a `float16` result too large for `float16` saturates at ±65504 instead of becoming `inf` |
| integer | `float` (never truncated): `float32`; `int64` through a statistics transform gives `float64` |

A floating `ivar` companion keeps its own dtype the same way. One of integers becomes
`float32` (`int64` becomes `float64`) wherever a transform changes its values.

### Accuracy of the robust statistics

Medians, MADs, percentiles and quantiles (every transform built on them:
`RobustNormalize`, `SigmaNormalize`, `BackgroundSubtract`, `ZScaleNormalize`,
`PercentileClipNormalize`, `GlobalScalarNorm(stat="median")`,
`InterquantileScale`, `AsymmetricSigmaClip`, `estimate_background`,
`zscale_limits`) take an `exact` flag:

- **Groups of up to 131,072 pixels are always exact** — every cutout up to
  362 × 362 — and match `numpy.nanmedian` / `numpy.nanpercentile` (linear
  interpolation). The count includes masked and NaN pixels.
- A larger group with `exact=False` (the **default**) reads a fixed, seeded,
  stratified subsample of 131,072 of its pixels — one pixel drawn at random
  from each of 131,072 equal runs of the frame, the same pixels on every call
  and every device. Masked and non-finite pixels in the sample are dropped,
  so the effective sample is `k ≈ f × 131072` for a valid fraction `f`, and
  the result is the exact quantile of a rank within about
  `sqrt(q (1 - q) / k)` of `q`: for a fully valid frame ±0.14 % in rank for
  the median, ±0.03 % for the 1st/99th percentile (one standard error).
- A large group whose sample holds fewer than 1,024 valid pixels (under
  about 0.8 % valid) is summarised from its own valid pixels instead: all of
  them — the exact result — when there are at most 131,072, otherwise one
  from each of 131,072 equal runs of them. A sparse frame therefore never
  returns NaN where `exact=True` is finite. On CUDA/MPS this valid-pixel
  sample is built for every large group (selected per group without a host
  synchronisation), which adds a pass over the frame.
- `exact=True` uses every pixel.

Minima and maxima (`MinMaxNormalize`, the zscale clamps) are always exact,
`SigmaClip` (mean/std) always reads every pixel, and weighted statistics
(`weighted=True`) are always exact. `MeshBackgroundSubtract(exact=False)`
reads 4,096 stratified pixels per tile (tiles up to 4,096 pixels are exact);
`exact=True` reads them all.

Measured on a 2048 × 2048 `float32` sky frame (σ ≈ 11.3, gradient, sources,
cosmic rays, NaN holes), CPU, against astropy 8.0 / photutils 3.1 / numpy:

| Statistic | Reference | Fast (default) vs reference | `exact=True` vs reference |
|---|---|---|---|
| median + MAD std (`estimate_background`) | `np.nanmedian`, `astropy.stats.mad_std` | median 0.001 σ, std 0.12 % | equal (to float32 rounding) |
| 1st / 99th percentile | `np.nanpercentile` | 0.65 % of the p1–p99 span | equal |
| `zscale_limits(algorithm="iraf")` | `ZScaleInterval().get_limits` | relative 3e-8 (always exact) | — |
| `SigmaClip(fill="nan")` mask | `sigma_clip(cenfunc="mean", stdfunc="std", maxiters=5)` | 9 of 4.2 M pixels differ (float32 rounding at the threshold; identical in float64) | — |
| `AsymmetricSigmaClip` mask | `sigma_clip(cenfunc="median", stdfunc="mad_std", maxiters=1)` | 147 of 4.2 M pixels differ (threshold ties) | identical |
| `MeshBackgroundSubtract` tile grid (8×8, unfiltered) | `Background2D(MedianBackground, SigmaClip(median, mad_std, maxiters=5))` | max 0.038 σ | identical |

At 128 × 128 every row is exact. Time for that one 2048 × 2048 frame on a
shared 4-core CPU (best of 3; the same calls run unchanged on CUDA/MPS):

| Statistic | astropy / photutils / numpy | torchfits default | torchfits `exact=True` |
|---|---:|---:|---:|
| median + MAD std | 163 ms | 8 ms | 198 ms |
| 1st / 99th percentile | 64 ms | 4 ms | 122 ms |
| zscale (`"iraf"`) | 6 ms | 34 ms | — |
| sigma clip (mean, std) | 196 ms | 65 ms | — |
| one-pass median/MAD clip | 204 ms | 15 ms | 185 ms |
| 8 × 8 mesh background | 92 ms | 34 ms | 216 ms |

On a batch the per-image cost drops further: every image and band shares the
same tensor passes.

### Invertibility

| Kind | `inverse()` |
|---|---|
| Stretches, `AffineTransform`, `FITSHeaderScale`, `FITSScaleColumns` | Yes |
| Normalizers (`ZScale`, `Robust`, `MinMax`, `GlobalScalar`, `InterquantileScale`, `SigmaNormalize`, `BackgroundSubtract`, `MeshBackgroundSubtract`) | Yes (the affine coefficients are cached on the instance during `forward`, and carried by a `Payload` output) |
| `PercentileClipNormalize` | Approximate only — forward clips to `[lower, upper]`, so clipped pixels cannot be recovered exactly |
| `SigmaClip`, `AsymmetricSigmaClip`, `TNullToNan` | No — lossy / many-to-one |
| `RandomFlip`, `RandomRot90`, `RandomDihedral` | Yes — undo the last draw (a `Payload` carries its own) |
| `Rebin` | A flux-conserving upsampling: `Rebin()(Rebin().inverse(y)) == y` |
| `RandomCrop`, `RandomCutout`, `IvarNoise` | No |
| A data-dependent transform (the normalizers, `BackgroundSubtract`, `MeshBackgroundSubtract`, `RandomFlip` / `RandomRot90` / `RandomDihedral`, `FITSHeaderNormalize(scale_floats=True)` on a float header) before any `forward()` on this thread | Raises `RuntimeError` (no cached statistics yet); stretches, `AffineTransform`, `FITSHeaderScale` and `Rebin` need no prior `forward()` |

Every transform traces under `torch.compile` without a graph break (also
inside `Compose` and on `Payload` input); the once-per-instance `ivar`
warning is only issued outside a compiled region.

---

## Stretches

Stateless, with analytic inverses. `LogStretch` / `SqrtStretch` clamp
negative input to zero, so their inverse cannot recover negatives.

### `ArcsinhStretch(a=1.0, *, propagate_ivar=False)`

Lupton+ (2004) arcsinh stretch — LSST/SDSS standard.

$$\text{output} = \frac{\operatorname{arcsinh}(a \cdot x)}{\operatorname{arcsinh}(a)}$$

**Inverse:** $x = \frac{\sinh(\text{output} \cdot \operatorname{arcsinh}(a))}{a}$

| Param | Default | Description |
|---|---|---|
| `a` | `1.0` | Softening parameter — smaller values are more linear near zero; must be > 0 |
| `propagate_ivar` | `False` | Keyword-only. Delta-method propagation of a companion `ivar` |

!!! info "When to use"
    The default choice for astronomical image display. Handles the huge dynamic
    range of sky images gracefully — stars and galaxies both remain visible.

### `LogStretch(a=1000.0, eps=1e-9, *, propagate_ivar=False)`

Logarithmic stretch for heavy-tailed flux distributions. Negative input is
clamped to zero (inverse cannot recover negatives).

$$\text{output} = \frac{\log_{10}(1 + a \cdot \max(x, 0))}{\log_{10}(1 + a)}$$

**Inverse:** $x = \frac{10^{\text{output} \cdot \log_{10}(1 + a)} - 1}{a}$

| Param | Default | Description |
|---|---|---|
| `a` | `1000.0` | Scale factor before log — larger compresses low flux more gently; must be > 0 |
| `eps` | `1e-9` | Floor on the log argument; since that argument is `1 + a·max(x, 0) ≥ 1`, it only matters for pathological input |
| `propagate_ivar` | `False` | Keyword-only. Delta-method propagation of a companion `ivar` |

!!! info "When to use"
    When you need stronger compression than arcsinh, e.g., for very wide-field
    images with bright stars and faint diffuse emission.

### `SqrtStretch(*, propagate_ivar=False)`

Square-root stretch — stabilizes Poisson variance. Negative input is clamped
to zero (inverse cannot recover negatives).

$$\text{output} = \sqrt{\max(x, 0)}$$

**Inverse:** $x = \text{output}^2$

| Param | Default | Description |
|---|---|---|
| `propagate_ivar` | `False` | Keyword-only. Delta-method propagation of a companion `ivar`; for Poisson counts (`ivar = 1/x`) the stretched data then carry a near-constant `ivar ≈ 4` |

!!! info "When to use"
    Quick and simple. Good default for photon-counting data where Poisson
    statistics apply — especially with `propagate_ivar=True`, which makes the
    noise level uniform across the frame.

---

## Normalizers

Data-dependent — compute statistics from the image and cache them for
inverse transforms; see [Invertibility](#invertibility).

### `ZScaleNormalize(contrast=0.25, dim=(-2, -1), *, algorithm="proxy", weighted=False, exact=False)`

IRAF zscale auto-contrast algorithm. Maps the display range `[z1, z2]` to
`[0, 1]` — pixels outside `[z1, z2]` land outside `[0, 1]` (no clamp on the
output).

$$z_1 = \text{median} - \frac{\text{MAD} \times 1.4826}{\max(\text{contrast}, 10^{-5})}$$

$$z_2 = \text{median} + \frac{\text{MAD} \times 1.4826}{\max(\text{contrast}, 10^{-5})}$$

Both clamped to $[x_{\min}, x_{\max}]$.

$$\text{output} = \frac{x - z_1}{z_2 - z_1}$$

**Inverse:** $x = \text{output} \cdot (z_2 - z_1) + z_1$

| Param | Default | Description |
|---|---|---|
| `contrast` | `0.25` | Controls how aggressively to trim outliers — smaller = tighter range |
| `dim` | `(-2, -1)` | Dimensions for statistics |
| `algorithm` | `"proxy"` | `"proxy"` = `median ± (1.4826 × MAD) / contrast` (fast). `"iraf"` = the iterative line-fit IRAF algorithm, matching `astropy.visualization.ZScaleInterval` |
| `weighted` | `False` | Use inverse-variance weighted limits when the payload carries `ivar` |
| `exact` | `False` | `"proxy"`: `True` takes the median and MAD from every pixel of groups larger than 131,072 (see [Accuracy](#accuracy-of-the-robust-statistics)); `"iraf"` samples like astropy either way |

!!! info "When to use"
    The standard choice for astronomical image display. Automatically adapts to
    the dynamic range of the data. Use for quick visualization or when you want
    a [0, 1] normalized image that preserves relative contrast.

!!! note "Proxy vs IRAF limits"
    `algorithm="proxy"` is fast but is *not* IRAF's algorithm. Pass
    `algorithm="iraf"` for astropy-parity zscale limits (thin sampling,
    iterative `krej=2.5` rejection); it runs on the same devices without a
    host synchronisation, just slower. Neither algorithm passes gradients
    through the limits (they are computed under `torch.no_grad()`).
    `zscale_limits(x, algorithm="iraf")` exposes the raw limits.

### `RobustNormalize(dim=(-2, -1), *, weighted=False, exact=False)`

Subtract median, divide by MAD-derived standard deviation.

$$\text{output} = \frac{x - \text{median}(x)}{\max(\text{MAD} \times 1.4826,\ 10^{-9})}$$

where $\text{MAD} = \text{median}(|x - \text{median}(x)|)$.

**Inverse:** $x = \text{output} \cdot \text{std\_approx} + \text{median}$

| Param | Default | Description |
|---|---|---|
| `dim` | `(-2, -1)` | Dimensions for statistics |
| `weighted` | `False` | Inverse-variance weighted median/MAD when `ivar` is present |
| `exact` | `False` | `True` reads every pixel of groups larger than 131,072; see [Accuracy](#accuracy-of-the-robust-statistics) |

!!! info "When to use"
    Universal ML preprocessing. Produces zero-mean, unit-variance-like data
    robust to outliers. Use as the last step before feeding to a neural
    network.

### `SigmaNormalize(dim=(-2, -1), *, stat="mad", zero_preserving=True, eps=1e-12, weighted=False, exact=False)`

Rescale so the sky noise is unit variance: the per-frame robust scaling of
AstroCLIP / AstroPT-style image foundation models. Unlike `RobustNormalize`
it does **not** shift the data by default:

$$\sigma = \text{MAD} \times 1.4826 \quad (\text{or the population RMS about the median for } \text{stat="std"})$$

Zero-preserving mode (default):

$$\text{output} = \frac{x}{\max(\sigma,\ \text{eps})}$$

Centered mode (`zero_preserving=False`):

$$\text{output} = \frac{x - \text{median}(x)}{\max(\sigma,\ \text{eps})}$$

**Inverse:** $x = \text{output} \times \sigma + \text{offset}$

| Param | Default | Description |
|---|---|---|
| `dim` | `(-2, -1)` | Dimensions over which sigma is estimated |
| `stat` | `"mad"` | `"mad"` (robust) or `"std"` (population RMS about the median) |
| `zero_preserving` | `True` | Divide without subtracting an offset, so zero flux and band ratios survive exactly |
| `eps` | `1e-12` | Divisor floor for constant groups |
| `weighted` | `False` | Inverse-variance weighted dispersion |
| `exact` | `False` | `True` takes the median and MAD from every pixel of groups larger than 131,072; `stat="std"` is always an exact RMS about that median |

!!! info "When to use"
    The default image normalization for survey ML. Keep `zero_preserving=True`
    when colour ratios matter (photometric redshift, multiband classification);
    switch to centered mode when the downstream model expects zero-mean input.

### `BackgroundSubtract(dim=(-2, -1), *, weighted=False, exact=False)`

Subtract median background level.

$$\text{output} = x - \text{median}(x)$$

**Inverse:** $x = \text{output} + \text{median}$

| Param | Default | Description |
|---|---|---|
| `dim` | `(-2, -1)` | Dimensions for background estimation |
| `weighted` | `False` | Use inverse-variance weighted statistics when the payload carries `ivar` |
| `exact` | `False` | `True` reads every pixel of groups larger than 131,072; see [Accuracy](#accuracy-of-the-robust-statistics) |

!!! info "When to use"
    First step in most image pipelines. Removes the constant sky background
    before stretching or normalization. If the sky is not flat across the
    frame, use `MeshBackgroundSubtract` instead.

### `MeshBackgroundSubtract(mesh=(8, 8), *, n_sigma=3.0, max_iter=5, filter_mesh=True, min_tile_pixels=4, weighted=False, exact=False)`

SExtractor-style tile-mesh background: estimate the sky independently in each
of `mesh` tiles (sigma-clipped median), optionally median-filter the tile
grid, then interpolate it back to full resolution and subtract.

$$\text{output} = x - \text{interp}\big(\text{med}_{\text{tile}}(x)\big)$$

The two trailing dimensions are spatial; leading dimensions are batched, so a
`[C, H, W]` stack or cube works directly. Tiles with fewer than
`min_tile_pixels` valid pixels fall back continuously to the frame-level
background.

**Inverse:** $x = \text{output} + \text{background}$ (the interpolated map is
cached from `forward`).

| Param | Default | Description |
|---|---|---|
| `mesh` | `(8, 8)` | Number of tiles along `(H, W)` |
| `n_sigma` | `3.0` | Per-tile clip threshold: pixels more than `n_sigma` × robust sigma (1.4826 × MAD; weighted RMS with `weighted=True`) from the tile median are rejected before the tile median is taken. Must be > 0 |
| `max_iter` | `5` | Maximum clipping passes per tile (stops early once nothing new is rejected); `0` disables clipping |
| `filter_mesh` | `True` | 3×3 median filter the tile grid (stops bright sources imprinting on the sky map) |
| `min_tile_pixels` | `4` | Below this, a tile falls back to the frame background |
| `weighted` | `False` | Inverse-variance weighted tile statistics when `ivar` is present |
| `exact` | `False` | `False` reads a fixed, seeded stratified sample of 4,096 pixels per tile (and checks `min_tile_pixels` against the valid count that sample implies); `True` reads every pixel |

Every tile of every image in a batch is estimated in one pass: one sort per
tile, after which the sigma clip is index arithmetic on the sorted tile (the
same result as re-selecting the median and MAD on every pass). The tile grid
matches photutils `Background2D` with `MedianBackground` and
`SigmaClip(cenfunc="median", stdfunc="mad_std")` exactly with `exact=True`
(see [Accuracy](#accuracy-of-the-robust-statistics)); the interpolation is
bilinear rather than photutils' spline.

!!! info "When to use"
    Wide-field images, mosaics and any frame with real sky gradients. It is
    the difference between a science-ready frame and one with a bright
    gradient baked in. It only *subtracts*, so `ivar` is unchanged.

### `PercentileClipNormalize(lower_pct=1, upper_pct=99, dim=(-2, -1), *, weighted=False, exact=False)`

Clip to percentile range, scale to [0, 1]. `inverse()` is **approximate** —
values clipped by the clamp cannot be recovered exactly.

$$\text{lower} = Q_{\text{lower\_pct}/100}(x), \quad \text{upper} = Q_{\text{upper\_pct}/100}(x)$$

$$\text{output} = \frac{\text{clamp}(x,\ \text{lower},\ \text{upper}) - \text{lower}}{\text{upper} - \text{lower}}$$

**Inverse:** $x = \text{output} \cdot (\text{upper} - \text{lower}) + \text{lower}$

| Param | Default | Description |
|---|---|---|
| `lower_pct` | `1.0` | Lower percentile. Must satisfy `0.0 <= lower_pct <= upper_pct <= 100.0` |
| `upper_pct` | `99.0` | Upper percentile (same constraint; equal to `lower_pct` gives a constant frame) |
| `dim` | `(-2, -1)` | Dimensions for quantile computation |
| `weighted` | `False` | Inverse-variance weighted percentiles when the payload carries `ivar` |
| `exact` | `False` | `True` reads every pixel of groups larger than 131,072; see [Accuracy](#accuracy-of-the-robust-statistics) |

!!! info "When to use"
    More aggressive than zscale — hard-clips outliers. Good for display when
    you know the percentile range of "interesting" data.

### `MinMaxNormalize(dim=(-2, -1))`

Min-max normalization to [0, 1].

$$\text{output} = \frac{x - \min(x)}{\max(x) - \min(x)}$$

A constant group maps to `0`: its divisor falls back to
$\max(10^{-6},\ 10^{-6} \cdot |\min(x)|)$ instead of zero.

**Inverse:** $x = \text{output} \cdot (v_{\max} - v_{\min}) + v_{\min}$

| Param | Default | Description |
|---|---|---|
| `dim` | `(-2, -1)` | Dimensions for min/max |

!!! info "When to use"
    Simple normalization when you know the data has no outliers. Avoid for
    astronomical images — a single bright star dominates the range.

### `GlobalScalarNorm(stat="median", dim=None, *, weighted=False, exact=False)`

Divide by a single scalar statistic. Minimal linear prep.

$$\text{output} = \frac{x}{\operatorname{sign}(\text{scalar}) \cdot \max(|\text{scalar}|,\ 10^{-30})}$$

where scalar is one of: `median(x)`, `max(x)`, `mean(x)`, or
$\sqrt{\text{mean}(x^2)}$ (RMS). The floor keeps the sign, so a negative
statistic (the max of a negative background) divides by itself rather than
by $+10^{-30}$.

**Inverse:** $x = \text{output} \times \text{scalar}$

| Param | Default | Description |
|---|---|---|
| `stat` | `"median"` | `"median"`, `"max"`, `"mean"`, or `"rms"` |
| `dim` | `None` | Dimensions (None = all, **including a batch dim**: pass `(-3, -2, -1)` for one scalar per sample) |
| `weighted` | `False` | Inverse-variance weighted statistic when the payload carries `ivar` |
| `exact` | `False` | `stat="median"` only: `True` reads every pixel of groups larger than 131,072; `max`, `mean` and `rms` are always exact |

!!! info "When to use"
    When you want the simplest possible normalization — just scale by the
    typical value. Good for quick per-image scaling before comparison.

### `InterquantileScale(q_low=0.05, q_high=0.95, dim=None, zero_preserving=True, eps=1e-9, *, weighted=False, exact=False)`

Zero-preserving or centered interquantile scale normalization.

$$s = \max(Q_{q_{\text{high}}}(x) - Q_{q_{\text{low}}}(x),\ \text{eps})$$

If `eps` is smaller than the statistics dtype can represent normally, the
smallest positive normal value for that dtype is used instead.

In zero-preserving mode (default):

$$\text{output} = \frac{x}{s}$$

In centered mode (`zero_preserving=False`):

$$\text{output} = \frac{x - \text{median}(x)}{s}$$

**Inverse:** $x = \text{output} \times s + \text{offset}$

| Param | Default | Description |
|---|---|---|
| `q_low` | `0.05` | Lower quantile. Must satisfy `0.0 <= q_low < q_high <= 1.0` |
| `q_high` | `0.95` | Upper quantile (same constraint) |
| `dim` | `None` | Dimensions for joint quantiles (None = all dims, **including a batch dim**: pass `(-3, -2, -1)` for one scale per sample) |
| `zero_preserving` | `True` | Scale without subtracting offset (preserves colours and zero-point) |
| `eps` | `1e-9` | Positive, finite divisor floor |
| `weighted` | `False` | Use inverse-variance weighted quantiles when a payload provides `ivar` |
| `exact` | `False` | `True` reads every pixel of groups larger than 131,072; see [Accuracy](#accuracy-of-the-robust-statistics) |

`compute_scale(x, mask=None)` returns $s$ for the same tensor, payload, mask,
weighting, and dimensions as `forward()`. It does not change the cached
coefficients used by `inverse()`.

!!! info "When to use"
    Standard choice for multi-band astronomical images where relative colour
    ratios ($f_g / f_r$) must remain strictly invariant (e.g. photometric
    redshift models). Supports both plain tensors and `{"flux", "ivar"?, "mask"?}`
    companion dicts (where `ivar` scales by $s^2$).

### `AffineTransform(scale=1.0, offset=0.0)`

Explicit `flux * scale + offset` with exact companion propagation. It is the
linear building block every normalizer reduces to, and the right tool when you
already know the coefficients — e.g. converting counts to flux from a zeropoint:

```python
from torchfits.transforms import AffineTransform

zp = 25.0
counts_to_flux = AffineTransform(scale=10 ** (-0.4 * zp))
flux = counts_to_flux(payload)  # ivar scaled by scale**-2
```

$$\text{output} = \text{scale} \cdot x + \text{offset} \qquad
\text{ivar}_{\text{out}} = \frac{\text{ivar}}{\text{scale}^2}$$

**Inverse:** $x = (\text{output} - \text{offset}) / \text{scale}$

| Param | Default | Description |
|---|---|---|
| `scale` | `1.0` | Multiplicative factor; must be non-zero |
| `offset` | `0.0` | Additive factor (does not change `ivar`) |

---

## Augmentation

Random, seedable augmentations that keep the companions in step with the
flux. Each draws once per sample of a `(B, C, H, W)` batch (a 2-D or 3-D
input is one sample) and shares the draw across its bands; the whole batch
moves in one gather, on CPU, CUDA or MPS, with no per-sample loop and no
host synchronisation. Pixels are pixels: a flip mirrors the array and knows
nothing about the WCS.

```python
import torch

from torchfits.transforms import (
    Compose,
    IvarNoise,
    RandomCrop,
    RandomCutout,
    RandomDihedral,
    Rebin,
)

augment = Compose(
    [
        RandomCrop(64),  # one window per sample, all bands
        RandomDihedral(),  # one of the 8 flips/quarter turns
        IvarNoise(0.5),  # noise drawn from the payload's own ivar
        RandomCutout(8, fill=0.0),  # blanked, and mask=False there
    ]
)
sky = torch.randn(16, 3, 96, 96)
batch = {
    "flux": sky,
    "ivar": torch.full_like(sky, 4.0),
    "mask": torch.ones_like(sky, dtype=torch.bool),
}
out = augment(batch)  # flux, ivar and mask cropped/turned/cut together
binned = Rebin(2)(out)  # (16, 3, 32, 32): block sums, ivar and mask follow
```

**Companions.** The flux, `ivar` and `mask` of a dict payload or `Payload`
move together, and so does a dict payload's integer `dq` bitfield; name any
other per-pixel key (a target image for image-to-image training) with
`extra_keys=`. A companion must have the flux's `(H, W)` and leading batch
dims. Keys that are not per-pixel (`wavelength`, `meta`) are carried through.

**Masks.** Augmentations compute no statistic, so they **move** masked
pixels with their mask instead of blanking them to `NaN`; only `Rebin`, which
merges pixels, marks a merged block invalid. The geometric ones (`RandomFlip`,
`RandomRot90`, `RandomDihedral`, `RandomCrop`, `Rebin`) refuse a `mask=`
argument — `Compose` hands the same mask to every step, and it would no
longer line up — so carry the mask in the payload.

**Seeding.** `generator=` takes a `torch.Generator` or an `int` seed and gives
a reproducible stream (it advances call by call). `None` (the default) uses
torch's global RNG on the data's device, which `torch.manual_seed` fixes and
a DataLoader seeds differently in every worker. A seeded generator is copied
into each worker as is, so every worker would draw the *same* stream: leave
`generator=None` when transforms run in workers, or seed per worker in
`worker_init_fn`. A generator on another device than the data draws there and
copies the few parameters over; for `IvarNoise` (a full-size draw) create it
on the data's device.

### `RandomFlip(p=0.5, axes=("x", "y"), *, generator=None, extra_keys=())`

Mirror each sample along `x` (the last axis, `NAXIS1`) and/or `y`, each
listed axis independently with probability `p`. Any `(H, W)`.

### `RandomRot90(*, generator=None, extra_keys=())`

Turn each sample by 0, 90, 180 or 270 degrees, uniformly at random (the
`numpy.rot90` sense). Needs square images (`H == W`); crop first.

### `RandomDihedral(*, generator=None, extra_keys=())`

One of the 8 symmetries of the square — the 4 turns, with or without a flip
— uniformly at random: the standard augmentation for survey cutouts, whose
sky has no preferred orientation. Needs `H == W`.

The three are invertible: `inverse()` undoes the last draw (and a `Payload`
output records its own draw, like the normalizers' statistics), which turns a
model's prediction back into the original frame for test-time augmentation.

### `RandomCrop(size, *, generator=None, extra_keys=())`

A random `size` (`int` or `(h, w)`) window inside each sample. A `size`
larger than the image raises. Not invertible.

### `RandomCutout(size, *, count=1, p=1.0, fill=nan, generator=None)`

Blank `count` random `size` rectangles per sample (with probability `p`; a
`size` larger than the image cuts that whole axis):
flux becomes `fill`, `ivar` becomes `0` and `mask` becomes `False`. A dict
payload or `Payload` without a mask gets one, so a finite `fill` (`0.0` for a
model input) still records which pixels are missing; a bare tensor carries
only the fill. `dq` is left as is. Integer flux is promoted to float when
`fill` is not an integer. A `mask=` argument is ignored: carry the mask in the
payload to have the cut recorded in it. Not invertible.

### `Rebin(factor=2, *, reduce="sum", partial="invalid", extra_keys=())`

Flux-conserving block rebinning by an integer `factor` (or `(fy, fx)`); `H`
and `W` must be multiples of it.

| Field | Result per block of `n = fy × fx` pixels |
|---|---|
| flux | sum (`reduce="sum"`: total flux conserved) or mean (`reduce="mean"`: surface brightness conserved) |
| `ivar` | variances add: `1 / Σ(1/ivar)` for the sum, `n² / Σ(1/ivar)` for the mean; a pixel with `ivar <= 0` gives `0` |
| `mask` | valid when every pixel is valid |
| `dq` | bitwise OR of the block's flags |
| `extra_keys` | summed or averaged like the flux, without masks |

A block holding an invalid pixel (`mask` `False`, non-finite flux) is invalid
— `NaN` flux, `ivar` `0`, `mask` `False` — with `partial="invalid"`.
`partial="rescale"` estimates it from its valid pixels instead,
`Σ_valid × n / n_valid` with the variance scaled the same way, and only an
all-invalid block is invalid. Integer flux is summed in float (never
truncated, never overflowing).

`inverse()` spreads each pixel back over its block (`value / n` for the sum,
the value for the mean, `ivar` scaled so independent sub-pixels add back up
to the block's variance): `Rebin()(Rebin().inverse(y))` returns `y`, `ivar`
included. The sub-block structure the forward pass summed away is not
recovered.

### `IvarNoise(scale=1.0, *, propagate_ivar=True, generator=None)`

Add `scale × N(0, 1) / sqrt(ivar)` to every pixel: `scale=1` doubles the
variance (data about half as deep), a small `scale` is a gentle jitter;
`scale` must be finite and `>= 0`. Pixels without information (`ivar <= 0` or
non-finite), non-finite flux and `mask` `False` (the payload's or the `mask=`
argument) get no noise. With `propagate_ivar=True` the output `ivar` is
`ivar / (1 + scale²)`, the inverse variance of the noisier data; with
`False` the input `ivar` is returned unchanged (no warning). Needs an `ivar`
companion (`ValueError` without one). Not invertible.

---

## Outlier Rejection

### `SigmaClip(n_sigma=3.0, max_iter=5, dim=(-2, -1), fill="mean")`

Iterative sigma-clipping with mean or median fill.

1. Compute mean $\mu$ and std $\sigma$ over dims.
2. Mask pixels where $|x - \mu| > n_\sigma \cdot \sigma$.
3. Repeat until convergence or `max_iter`.
4. Replace clipped values with surviving mean or median.

**Inverse:** None (lossy).

| Param | Default | Description |
|---|---|---|
| `n_sigma` | `3.0` | Clipping threshold; must be > 0 |
| `max_iter` | `5` | Max iterations; must be >= 1 |
| `dim` | `(-2, -1)` | Dimensions for statistics |
| `fill` | `"mean"` | `"mean"`, `"median"`, or `"nan"` (keeps the rejection visible) |

The kept/rejected mask is the one `astropy.stats.sigma_clip(data, sigma=n_sigma,
maxiters=max_iter, cenfunc="mean", stdfunc="std")` computes, up to float32
rounding at the threshold (see [Accuracy](#accuracy-of-the-robust-statistics)).
`dim=()` clips over every dim at once.

!!! info "When to use"
    Standard for cleaning cosmic rays and hot pixels from images. Use
    `fill="median"` for more robust replacement in the presence of many
    outliers.

### `AsymmetricSigmaClip(n_low=3.0, n_high=3.0, dim=(-2, -1), fill="median", *, weighted=False, exact=False)`

One-pass asymmetric sigma-clip via `estimate_background` (median + MAD).

$$\text{lower} = \text{med} - n_{\text{low}} \cdot \text{std}, \qquad \text{upper} = \text{med} + n_{\text{high}} \cdot \text{std}$$

Outliers replaced with the median (`fill="median"`) or NaN (`fill="nan"`).

**Inverse:** None (lossy).

| Param | Default | Description |
|---|---|---|
| `n_low` | `3.0` | Std below median to clip; must be > 0 |
| `n_high` | `3.0` | Std above median to clip; must be > 0 |
| `dim` | `(-2, -1)` | Dimensions for statistics |
| `fill` | `"median"` | `"median"` or `"nan"` (keeps the rejection visible) |
| `weighted` | `False` | Inverse-variance weighted median/MAD when `ivar` is present |
| `exact` | `False` | `True` takes the median and MAD from every pixel of groups larger than 131,072 (the clip itself always applies to every pixel) |

!!! info "When to use"
    Faster than iterative sigma-clip. Use different `n_low`/`n_high` when
    the outlier distribution is asymmetric (e.g., bright stars are more
    common than dark holes).

---

## Masks

!!! warning "One mask convention everywhere"
    A torchfits mask is a boolean tensor where **`True` means valid**, and
    `False` means *no data* — a transform returns `NaN` there rather than a
    value scaled by statistics that excluded it. FITS stores the opposite in
    two common shapes — a `DQ` integer extension where set bits flag defects,
    and an `IVAR` extension where `0` means "no data" — so convert before you
    combine.

Most transforms accept an optional `mask=`; `Compose` forwards the same mask to
every child:

```python
pipeline(image, mask=finite_mask)
pipeline.inverse(normalized, mask=finite_mask)
```

A mask means **there is no data there**, and every transform that touches the
data acts on that reading twice over: the pixels are excluded from whatever
statistics the transform computes, *and* they come back as `NaN` (with `ivar`
set to `0`). Masking an outlier is the point — a masked pixel would otherwise
be divided by limits computed without it, which is how a masked artefact of
`900.0` on a flat `10.0` sky returned `8.9e11` from `RobustNormalize`. A
payload's own `mask` field counts the same way, and non-finite input is always
treated as no data.

The exception is a transform that is a *declared* identity for its input:
`FITSHeaderScale(bscale=1)` and `FITSHeaderNormalize` on a float header with
`scale_floats=False` return their input untouched, mask included. They have no
statistic to exclude the pixel from and nothing was amplified, so they do not
invent one.

| Function | Role |
|---|---|
| `mask_from_dq(dq, *, bad_bits=None, good_bits=None, require_good=False)` | `DQ` bitfield → validity mask. Bits are 0-based positions, so `bad_bits=[0, 11]` rejects DQ values `1` and `2048`; the default `bad_bits=None` treats any non-zero value as invalid. `require_good=True` also requires every `good_bits` position to be set. `dq` must be an integer tensor (`TypeError` otherwise) |
| `mask_from_ivar(ivar, *, min_ivar=0.0, require_finite=True)` | `ivar > min_ivar` and finite; `require_finite=False` keeps `+inf` (zero variance) valid. NaN is always invalid |
| `mask_from_nan(x)` | Finite values are valid |
| `combine_masks(*masks)` | Logical AND, skipping `None`; returns `None` when all are `None` |
| `apply_mask(x, mask, *, fill=nan)` | Replace invalid pixels with `fill` (integers are promoted to float so a NaN fill fits) |
| `ivar_from(x, kind)` | Inverse variance from a plane stored as `kind` (`"ivar"`, `"variance"` or `"sigma"`); a variance that is not finite and positive gives `0`. The rule `FitsMultiBandDataset` uses |
| `sigma_from(x, kind)` | Standard deviation from a plane stored as `kind`; a variance or inverse variance that is not finite and positive gives `+inf`, so `torch.isfinite` is its validity mask |

```python
from torchfits.transforms import apply_mask, combine_masks, mask_from_dq, mask_from_ivar

valid = combine_masks(
    mask_from_dq(payload["dq"], bad_bits=[0, 11]), mask_from_ivar(payload["ivar"])
)
flux = apply_mask(payload["flux"], valid)
```

### Weighted statistics

Transform statistics are mask-aware and inverse-variance aware. Pass
`mask=` explicitly, or let a dict payload's `mask` field be picked up
automatically (an explicit `mask=` argument wins). `weighted=True` switches
the underlying median / mean / quantiles / RMS to inverse-variance weights, so
low-weight pixels stop dragging the estimate. It is accepted by
`BackgroundSubtract`, `MeshBackgroundSubtract`, `ZScaleNormalize`,
`RobustNormalize`, `SigmaNormalize`, `PercentileClipNormalize`,
`GlobalScalarNorm`, `InterquantileScale`,
`AsymmetricSigmaClip` and `estimate_background`; `SigmaClip` and
`MinMaxNormalize` have no weighted mode.

`weighted=True` is an **exact no-op when no `ivar` is supplied** (there is
nothing to weight by), so it can be switched on unconditionally. Note the
weighted median uses the inverted-CDF definition, so with *uniform* weights it
returns the lower-middle element rather than the interpolated median; the two
agree to within one order-statistic spacing, not bit-for-bit.

```python
from torchfits.transforms import SigmaNormalize

clean = SigmaNormalize(weighted=True)({"flux": flux, "ivar": ivar, "mask": valid})
```

### Helpers

| Function | Role |
|---|---|
| `safe_arcsinh`, `safe_log` | Numerically stable stretch primitives |
| `estimate_background(x, dim=(-2, -1), mask=None, *, ivar=None, weighted=False, exact=False)` | Shared robust median/MAD estimator for normalizers and clippers; returns `(median, 1.4826 × MAD)` with the reduced dims kept |
| `zscale_limits(x, contrast=0.25, dim=(-2, -1), mask=None, *, ivar=None, weighted=False, algorithm="proxy", n_samples=1000, exact=False)` | IRAF-style zscale limit finder used by `ZScaleNormalize`; `algorithm="iraf"` matches `astropy.visualization.ZScaleInterval` |

---

## FITS Metadata

### `FITSHeaderScale(bscale=1.0, bzero=0.0, *, state=None)`

Apply/remove FITS BSCALE/BZERO linear scaling.

$$\text{output} = \text{BSCALE} \cdot x + \text{BZERO}$$

**Inverse:** $x = \frac{\text{output} - \text{BZERO}}{\text{BSCALE}}$

| Param | Default | Description |
|---|---|---|
| `bscale` | `1.0` | FITS BSCALE keyword; must be non-zero |
| `bzero` | `0.0` | FITS BZERO keyword |
| `state` | `None` | Keyword-only. Declared [data state](#companions-ivar-mask-and-data-state) of the `forward()` input when the payload carries none; a payload that declares its own must agree |

Factory: `FITSHeaderScale.from_header(header, *, state=None)` — extracts BSCALE/BZERO from
a FITS header dict, as the image read takes them (of a repeated card, the one
the pixels are read with: see [`read_keys`](api-core-io.md#read_keys)). A card
the read takes as no number (`BSCALE = F`, a quoted `'2.0'`: it applies 1 for
BSCALE, 0 for BZERO) raises `ValueError`, here and in `FITSHeaderNormalize`.
`FITSHeaderScale.from_path(path, hdu=0, *, state=None)` does the same from the
HDU's header in a file (absent cards default to 1 and 0).

A bare tensor follows the same missing-data rule as a payload: a `mask=`
blanks its pixels and non-finite input comes back `NaN` (the identity
`bscale=1, bzero=0` returns its input untouched).

### `FITSScaleColumns(scales, *, state=None)`

Per-column BSCALE/BZERO for table tensors.

$$\text{output}[c] = \text{TSCAL}_c \cdot x[c] + \text{TZERO}_c$$

**Inverse:** $x[c] = \frac{\text{output}[c] - \text{TZERO}_c}{\text{TSCAL}_c}$

| Param | Default | Description |
|---|---|---|
| `scales` | *(required)* | `dict[str, (TSCAL, TZERO)]`; a zero TSCAL is rejected |
| `state` | `None` | Keyword-only. Declared [data state](#companions-ivar-mask-and-data-state) of the `forward()` input when the payload carries none; a payload that declares its own must agree |

Factory: `FITSScaleColumns.from_header(header, *, state=None)`.

### `TNullToNan(nulls, *, state=None)`

Map FITS TNULL sentinels to NaN in table columns.

$$\text{output}[i] = \begin{cases} \text{NaN} & \text{if } x[i] = \text{TNULL} \\ x[i] & \text{otherwise} \end{cases}$$

**Inverse:** None (lossy).

| Param | Default | Description |
|---|---|---|
| `nulls` | *(required)* | `dict[str, TNULL_value]` |
| `state` | `None` | Keyword-only. Declared [data state](#companions-ivar-mask-and-data-state) of the `forward()` input when the payload carries none; a payload that declares its own must agree |

Factory: `TNullToNan.from_header(header, *, state=None)`.

### `FITSHeaderNormalize(header, scale_floats=False)`

Auto-normalize from BITPIX/BSCALE/BZERO (`ZBITPIX` for a tile-compressed
HDU, whose own `BITPIX` is its table's). Integer types mapped to [0, 1].

- **Integer types** (BITPIX 8/16/32/64): min-max normalize using the
  native range scaled by BSCALE/BZERO.
- **Float types** (BITPIX -32/-64): identity unless `scale_floats=True`.

**Inverse:** Yes (for normalized types); it removes the declared data state
rather than restoring the input's.

| Param | Default | Description |
|---|---|---|
| `header` | *(required)* | FITS header dict |
| `scale_floats` | `False` | Also normalize float data (min/max over the whole tensor, every dim) |

Factory: `FITSHeaderNormalize.from_path(path, hdu=0, *, scale_floats=False)`
reads the header of the HDU in a file.

---

## Utility

### `Compose(transforms)`

Chain transforms; `inverse()` unwinds in reverse order. A child that is not a
`FITSTransform` (a lambda, a class with `__call__`) is called as `t(x)` — it
gets no `mask=` and has no inverse, so `inverse()` raises `TypeError` on it.

### `FITSTransform`

Base class for custom transforms. Override `forward()` and optionally
`inverse()`. `__call__` delegates to `forward()`. Not an `nn.Module`.

### `as_module(transform)` / `AsModule`

Wrap a `FITSTransform` as a thin `nn.Module` for `nn.Sequential`:

```python
import torch.nn as nn
from torchfits.transforms import ArcsinhStretch, as_module

model = nn.Sequential(as_module(ArcsinhStretch(a=0.1)), nn.Linear(64, 10))
```

Only the forward pass is exposed; call `transform.inverse` on the wrapped
instance for undo.

### `rgb(*bands, brightness=0.15, saturation=2.0, scene="auto", weights=None, calibrated=False, zeropoints=None, dtype=None)`

Auto RGB from 1–7 aligned images (or one `(C, H, W)` cube). Band order is
**shortest wavelength first**: `rgb(g, r, i)` or `rgb(u, g, r, i, z)`.
Returns a `[H, W, 3]` `float32` tensor in `[0, 1]` after sRGB encoding;
`dtype=` casts the result to another floating dtype (integer dtypes raise
`TypeError`). A batch — one `(B, C, H, W)` tensor or separate `(B, H, W)`
bands — returns `[B, H, W, 3]`; each image is scaled (sky, MAD, scene choice,
stretch) on its own statistics, exactly as if it were passed alone.

Uncalibrated (default) subtracts each band's sky median and divides by MAD
so ADU scale and sky pedestals do not paint the colour. `calibrated=True`
skips that (bands already on one flux scale). `zeropoints=` is the AB
magnitude of 1 count per band, converted to nanomaggies as
`counts * 10**(-0.4*(zp - 22.5))`.

See `examples/example_rgb_sky.py`.

### `lupton_rgb(r, g, b, *, Q=8.0, stretch=0.5, minimum=0.0, dtype=None)`

Lupton asinh RGB from three single-band tensors (same shape). Returns a
`[H, W, 3]` tensor in `[0, 1]` (channel last; accepts any tensor-convertible
inputs). `float32` and `float64` inputs keep their dtype (mixed bands promote);
integer, `float16` and list inputs return `float64`. `dtype=` casts the result
to another floating dtype (integer dtypes raise `TypeError`). Matches Astropy's
`make_lupton_rgb` / `LuptonAsinhStretch` mapping. A pixel that is missing in one of the
bands (`NaN` or infinite) is `NaN` in all three channels, and black in the file of
`write_rgb_image`. See
`examples/example_lupton_rgb_sdss.py`.

#### Writing a custom transform

Subclass `FITSTransform`, implement `forward()` (and `inverse()` if the
operation is invertible):

```python
import torch
from torchfits.transforms import FITSTransform


class ScaleOffset(FITSTransform):
    """Affine transform: forward(x) = x * scale + offset."""

    def __init__(self, scale: float, offset: float) -> None:
        self.scale = scale
        self.offset = offset

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return x * self.scale + self.offset

    def inverse(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return (x - self.offset) / self.scale
```

Compose it with built-in transforms — `Compose` feeds each child the previous
child's output with the same `mask=` kwarg, and unwinds `inverse()` in
reverse order:

```python
from torchfits.transforms import BackgroundSubtract, Compose

xf = ScaleOffset(scale=2.0, offset=-10.0)
pipeline = Compose([BackgroundSubtract(), xf])
out = pipeline(image)
restored = pipeline.inverse(out)
```

Wire it into a Dataset so every sample gets the same preprocessing:

```python
from torchfits.data import FitsImageDataset

dataset = FitsImageDataset("images/*.fits", hdu=0, transform=xf)
```

!!! note "Custom transforms and dict payloads"
    The transforms documented here unwrap a `Tensor`, a `{"flux", …}` dict or a
    `Payload` themselves, so a Dataset that emits companions works unchanged.
    A *custom* transform that starts from `x` as a bare tensor will not — and
    note the Dataset calls `transform(payload)` with one positional argument,
    it does **not** unpack `mask` into the `mask=` kwarg for you (see
    [Dataset `transform=` signature](api-data.md#choosing-a-dataset)).
    Subclasses can use the same plumbing the built-ins do:

    ```python
    def forward(self, x, mask=None):
        view = self.view(x, mask=mask)  # validates the declared data state
        flux = view.flux * self.scale + self.offset
        return view.replace(flux, ivar=self.scale_ivar(view.ivar, self.scale))
    ```

    `view.effective_mask(mask)` returns the explicit mask when given and the
    payload's own mask otherwise, and `view.replace(...)` rebuilds whatever
    container the caller passed in, blanking the pixels that mask (or a
    non-finite input) marks invalid. Pass `mask=mask` to `self.view`, as the
    built-ins do: without it `replace` ignores an explicit `mask=` argument.

Full runnable version, including the `FitsImageDataset` wiring above:
`examples/example_custom_transform.py`.

---

## Importing

Import transform classes and functions from `torchfits.transforms`; they are not
exported at the package root. `torchfits.transforms.__all__` lists them.

See `examples/example_transforms.py` (image pipeline),
`examples/example_rgb_sky.py` (auto RGB), and
`examples/example_lupton_rgb_sdss.py` (Lupton RGB) for runnable demos.
