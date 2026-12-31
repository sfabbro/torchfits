# Data Module

PyTorch `Dataset` / `IterableDataset` classes over FITS images and tables,
plus `make_loader` (a `DataLoader` factory with torchfits cache defaults).

For a single file, use [Core I/O](api-core-io.md) or [Tables](api-tables.md).
Use Datasets when you need workers, shuffling (map-style via `make_loader`),
or many samples.

Typical stack: `read_tensor` / `table.read` → optional
[`transforms`](api-transforms.md) → `Fits*Dataset` → `make_loader`.

---

## Choosing a Dataset

| Your data | Access mode | Use |
|---|---|---|
| General N-D IMAGE (any rank) | Map-style (indexed) | `FitsTensorDataset` |
| General N-D IMAGE | Streaming / multi-worker | `FitsTensorIterableDataset` |
| 2D images / multi-band | Map-style (indexed) | `FitsImageDataset` |
| 2D images / multi-band | Streaming / multi-worker | `FitsImageIterableDataset` |
| 3D+ cubes | Map-style (indexed) | `FitsCubeDataset` |
| 3D+ cubes | Streaming / channel slicing | `FitsCubeIterableDataset` |
| 1D / multi-arm spectra | Map-style (indexed) | `FitsSpectrumDataset` |
| 1D / multi-arm spectra | Streaming / multi-arm | `FitsSpectrumIterableDataset` |
| One table HDU | In-memory catalog | `FitsTableDataset` |
| One table HDU | Streaming catalog | `FitsTableIterableDataset` |
| Stamps of a catalog, patches of a mosaic: `(path, hdu, x, y, size)` | Map-style | `FitsCutoutDataset` |
| Random patches of large mosaics, which are downloaded one after the other | Streaming | `FitsStagedCutoutIterableDataset` |
| SCI/IVAR/MASK/DQ per band, one MEF or several files per sample | Map-style | `FitsMultiBandDataset` |

**Recommended entry points.** For images and cubes, start from
`FitsTensorDataset` (map-style) or `FitsTensorIterableDataset` (streaming):
they read any N-D IMAGE HDU and take every option the image classes take.
`FitsImageDataset` / `FitsImageIterableDataset` are the same classes with
`add_channel_dim=True` by default (plus `FitsImageDataset.from_bands`), and
`FitsCubeDataset` / `FitsCubeIterableDataset` add leading-axis selection
(`slice_index=`, `spectral_slice=`); use them when those defaults are what you
want. Spectra, tables and cutouts have their own readers.

**Channels:** flux bands / arms / CCDs stack as tensor channels. IVAR and
mask are companion tensors (or dict fields) — pass `ivar_hdu=` / `mask_hdu=`
(or table `ivar_column=`).

**`transform=`:** each dataset calls `transform(payload)` with one argument
(the tensor, or a `{"flux", "ivar"?, "mask"?}` dict when companions are set).
There is no separate `mask=` kwarg at the Dataset boundary. Custom transforms
should branch on dict vs tensor if they need mask-aware wiring — see
[custom transforms](api-transforms.md#writing-a-custom-transform).

!!! tip "Disk cache"
    Remote downloads and example samples go under `TORCHFITS_CACHE_DIR`
    (default `$XDG_CACHE_HOME/torchfits`, or `~/.cache/torchfits`), in
    `remote/` and `samples/`. Override them with `TORCHFITS_REMOTE_CACHE` /
    `TORCHFITS_SAMPLE_CACHE`, or pass `cache_dir=` to a dataset. HTTP auth:
    `TORCHFITS_HTTP_AUTHORIZATION` or `TORCHFITS_HTTP_TOKEN`. How downloads
    are checked and retried: [Integrity and failures](api-remote.md#integrity-and-failures).

---

## Names of files

The datasets take a name, or a list of names: strings or `pathlib` paths of
files, and URLs. `~` is the home folder.

- A single name can be a pattern, such as `"night1/*.fits"`. It stands for the
  files that match, in the order of their names. If there are none, that is a
  `FileNotFoundError` when the dataset is made.
- A name, a pattern or a URL can end with an extension, such as
  `"night1/*.fits[SCI]"` or `"night1/*.fits[SCI,2]"`, which takes the place of
  `hdu=` ([Which HDU](api-core-io.md#which-hdu)). The file is fetched, staged and kept
  once, however many of its HDUs are named.
- A file has to be there when its item is read, and not before.

---

## Cache: how and when

| Cache | What it stores | How to clear / size |
|---|---|---|
| Disk | Remote downloads (HTTP(S), VOSpace, `s3://`, `gs://`, `az://`), example samples | `TORCHFITS_*_CACHE` env / `cache_dir=`; budget, node-local tier and offline mode in [Remote sources and caching](api-remote.md) |
| I/O metadata | In-process LRUs | `cache.clear_cache()`, `clear_file_cache(...)` |
| Everything | In-process caches plus downloaded files | `clear_all_caches()` = `cache.clear_cache(disk=True)` |

```python
from torchfits import cache

cache.get_cache_stats()
cache.clear_cache()
```

---

## `FitsTensorDataset`

Map-style **general N-D** IMAGE reader (any rank). Multi-HDU `hdu=[…]` stacks
**flux** on dim 0; optional `ivar_hdu` / `mask_hdu` return companion tensors.

```python
from torchfits.data import FitsTensorDataset, make_loader

ds = FitsTensorDataset(
    "observations/*.fits",
    hdu=0,
    label_key="CLASS",  # header keyword → int label
    transform=None,  # optional callable
    device="cpu",
    mmap="auto",
    add_channel_dim=False,  # Tensor default: leave rank alone
    cache_dir=None,  # optional remote materialization dir
    cache_layout=None,  # or "blocks" / "fits": read a decoded cache entry
)
loader = make_loader(ds, batch_size=32, num_workers=4)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `paths` | name, or list of names | *(required)* | [Names of files](#names-of-files), a pattern, or URLs |
| `hdu` | `int`, `str`, `(str, int)` or a list of them | `0` | Flux HDU(s); multi → channel stack |
| `ivar_hdu` / `mask_hdu` | same arity as `hdu` | `None` | Companion HDUs (not flux channels) |
| `label_key` | `str` or `None` | `None` | Header keyword for classification labels |
| `labels` | `list[int]` or `None` | `None` | Explicit per-file labels (overrides `label_key`) |
| `transform` | `callable` or `None` | `None` | Applied to each payload |
| `device` | `str` | `"cpu"` | Torch device |
| `mmap` | `bool` or `str` | `"auto"` | Has no effect any more |
| `add_channel_dim` | `bool` | `False` | Prepend channel dim for 2D |
| `cache_dir` | `str` or `Path` or `None` | `None` | Override remote prefetch directory |
| `mask_is_dq` | `bool` | `False` | Keyword-only. Decode `mask_hdu` as a FITS `DQ` bitfield via `mask_from_dq` |
| `bad_bits` | `int` or `sequence` or `None` | `None` | Keyword-only. Fatal DQ bit positions; default treats any non-zero value as invalid |
| `return_label` | `bool` or `None` | `None` | Keyword-only. `None`/`True`: items are `(payload, label)`; `False`: the payload alone (cannot be combined with `labels` / `label_key`) |
| `cache_layout` | `"blocks"`, `"fits"` or `None` | `None` | Keyword-only. Read each file through a [decoded cache entry](api-remote.md#decoded-cache-layouts), derived on first use, so warm epochs do no tile decompression: `"blocks"` maps native-endian arrays (no decode, scaling or byte swap), `"fits"` reads an uncompressed FITS copy. Items are identical to plain reads |

**Returns per item:** `(payload, label)` where payload is a `Tensor` or
`{"flux", "ivar"?, "mask"?}` and `label` is a `torch.long` scalar. Without
`labels=` or `label_key=` the label is still there and is always
`tensor(0)`.
`FitsCutoutDataset`, `FitsSpectrumDataset` and the iterable datasets return
the payload alone instead when no labels are configured. Pass
`return_label=False` to get the same payload-only items here:

```python
from torchfits.data import FitsImageDataset

images = FitsImageDataset("obs/*.fits", return_label=False)
x = images[0]  # a Tensor, no (x, tensor(0)) pair
```

A `mask_hdu` companion is a boolean validity mask (`True` = valid; see
[Masks](api-transforms.md#masks)); decode a FITS `DQ` bitfield with
`mask_is_dq=True` and `bad_bits=`. Companions follow the flux rank: with
`add_channel_dim=True` a one-band image yields `flux`/`ivar`/`mask` all of
shape `[1, H, W]`, so `mask[0]` is channel 0 rather than row 0.

!!! info "When to use"
    Use `FitsTensorDataset` when rank/layout is unknown or non-2D. Prefer
    `FitsImageDataset` / `FitsCubeDataset` / `FitsSpectrumDataset` for those
    shapes. For 100k+ files, prefer `FitsTensorIterableDataset`.

---

## `FitsImageDataset` / `FitsCubeDataset`

Subclasses of `FitsTensorDataset` with the same options and returns. Pass
every option after `hdu` by keyword: the positional order differs.

- **Image** — 2D; `add_channel_dim=True` by default; multi-band HDUs → `[C,H,W]`.
- **Cube** — 3D+; `add_channel_dim=False` (as in `FitsTensorDataset`); adds
  `slice_index` and `spectral_slice`, the only parameters accepted
  positionally after `hdu`.

```python
from torchfits.data import FitsImageDataset, FitsCubeDataset

images = FitsImageDataset("obs/*.fits", hdu=0, label_key="CLASS")
cubes = FitsCubeDataset("cubes/*.fits", hdu=0, slice_index=None)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `paths` | name, or list of names | *(required)* | [Names of files](#names-of-files), a pattern, or URLs; must select at least one file |
| `hdu` | `int`, `str`, `(str, int)` or a list of them | `0` | Flux HDU(s); multi → channel stack; must be non-empty |
| `add_channel_dim` | `bool` | `True` (Image) / `False` (Cube) | Prepend channel dim for rank-2 payloads |
| `slice_index` | `int` or `None` | `None` (`Cube` only) | Index the leading (spectral) axis after read; must be `>= 0` |
| `spectral_slice` | `(int, int)` or `None` | `None` (`Cube` only) | Half-open spectral/channel window `(start, stop)` on the leading axis, `0 <= start < stop`; mutually exclusive with `slice_index` |
| `ivar_hdu` / `mask_hdu` / `label_key` / `labels` / `transform` / `device` / `mmap` / `cache_dir` / `mask_is_dq` / `bad_bits` / `return_label` / `cache_layout` | — | see `FitsTensorDataset` | Keyword-only. Passed through unchanged |

Every dataset in `torchfits.data` refuses an empty selection (`paths must be
non-empty`, `hdu sequence must be non-empty`, `cutouts must be non-empty`),
and a pattern that no file matches. An image dataset that is pointed at an HDU
without data, such as HDU 0 of a `.fits.fz` file, raises `HDUTypeError`, which
names the HDU of the first image.

**Returns per item:** same as `FitsTensorDataset` — `(payload, label)`, with
`label == tensor(0)` when no labels are configured; `return_label=False`
returns the payload alone.

`FitsImageIterableDataset` stays first-class for loaders (same knobs as the
tensor iterable, channel dim default on, including `labels=` / `label_key=`).

### Cubes and IFU cubes

The leading axis of a cube is the spectral (or velocity / channel) axis. Most
IFU pipelines want a **range**, not a single channel:

```python
from torchfits.data import FitsCubeDataset

# A rest-wavelength window instead of the whole cube.
ifs = FitsCubeDataset("cubes/*.fits", spectral_slice=(1200, 2600), label_key="OBJID")
```

The same window is applied to companion `ivar` / `mask` extensions, so they stay
aligned with flux.

### `FitsCubeIterableDataset`

Streaming peer of `FitsCubeDataset`. It takes every
[`FitsTensorIterableDataset`](#fitstensoriterabledataset) parameter, plus
`slice_index` / `spectral_slice` (as in `FitsCubeDataset`, mutually exclusive).

```python
from torchfits.data import FitsCubeIterableDataset

ds = FitsCubeIterableDataset(
    "cubes/*.fits",
    hdu=0,
    spectral_slice=(1200, 2600),  # the same window on flux, ivar and mask
    shuffle=True,
    shuffle_buffer_size=100,  # in-flight reservoir shuffle
)
```

### Discovering bands

`discover_bands(path)` lists every 2D+ image extension with its name, role and
photometric metadata, so datasets can be built from band names instead of
hand-counted HDU indices:

```python
from torchfits.data import FitsImageDataset, discover_bands

for band in discover_bands("mosaic.fits"):
    print(band.name, band.role, band.shape, band.zeropoint)
# G flux (4096, 4096) 25.3
# R flux (4096, 4096) 25.1
# Z flux (4096, 4096) 24.8
# G_IVAR ivar (4096, 4096) None

ds = FitsImageDataset.from_bands("mosaic.fits", bands=["G", "R", "Z"])
```

`BandInfo.role` is `"flux"`, `"ivar"`, `"mask"` or `"wavelength"`, inferred from
the name suffix, so `from_bands(bands=None)` selects the flux extensions and
automatically attaches matching `G_IVAR` / `G_DQ` companions when *every*
selected band has one. A `*_DQ` companion is a bitfield, so `from_bands`
decodes it into a boolean validity mask by default (`mask_is_dq=False` to
override, `bad_bits=` to name the fatal bits); mixing `*_DQ` and `*_MASK`
companions across bands is rejected as ambiguous. Each band is read from
`BandInfo.selector`: its `EXTNAME` when that names it alone, else its HDU index
(companions are matched on `BandInfo.extver`). Zeropoints come from
`PHOTZEROPOINT`, `PHOTZP`, `ZP`, `MAGZERO`, `MAGZP`, `ABMAGZERO` or
`ZEROPOINT`, checked in that order: the first card with a numeric value wins
(a non-numeric one is skipped). `PHOTZEROPOINT`, longer than eight
characters, is a `HIERARCH` card:

```python
zp = discover_bands("mosaic.fits")[0].zeropoint
counts_to_flux = 10 ** (-0.4 * zp)

# or, straight from the dataset:
ds.band_zeropoints()  # {'G': 25.3, 'R': 25.1, 'Z': 24.8}
```

`BandInfo.flux_scale()` returns that factor (`None` when the band has no
zeropoint); `flux_scale(exptime_normalized=False)` (keyword-only) divides it
by `EXPTIME` for flux per second, and raises `ValueError` when the header has
no positive `EXPTIME`. Feed it to [`AffineTransform`](api-transforms.md) to
apply it inside a pipeline.

---

## `FitsMultiBandDataset`

Map-style samples assembled from several image HDUs per band: science,
uncertainty, validity mask and DQ bitfield, from one multi-extension file per
sample or from several files per sample. Bands are registered by HDU name,
including `EXTVER` (HST/JWST chips share `EXTNAME="SCI"`), every plane is
checked to be pixel-aligned with the first band's science image, and every
error names the file, the HDU, the band and the plane.

```python
from torchfits.data import Band, Ext, FitsMultiBandDataset

# One MEF per sample: HST/JWST-style SCI/ERR/DQ, two chips by EXTVER.
chips = [
    Band(f"chip{v}", sci=("SCI", v), sigma=("ERR", v), dq=("DQ", v)) for v in (1, 2)
]
ds = FitsMultiBandDataset(
    "exposures/*_flt.fits",
    chips,
    transform=None,  # optional callable on each payload
    labels=None,  # one int per sample -> (payload, label) items
    return_label=None,  # None: pair a label exactly when labels= is given
    keep_dq=False,  # True: also return the raw (C, H, W) bitfields
    device="cpu",
    mmap=True,
    cache_dir=None,
    cache_layout=None,  # or "blocks" / "fits": read a decoded cache entry
)

# Several files per sample: name them, then point each plane at its file.
samples = [
    {"image-g": "cut1-image-g.fits", "invvar-g": "cut1-invvar-g.fits"},
    {"image-g": "cut2-image-g.fits", "invvar-g": "cut2-invvar-g.fits"},
]
g = Band("g", sci=Ext(0, file="image-g"), ivar=Ext(0, file="invvar-g"))
legacy = FitsMultiBandDataset(samples, [g])
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `samples` | name, or a list of names or `{key: name}` mappings | *(required)* | One entry per sample: a multi-extension file (path, glob or URL), or a mapping of the sample's files by key |
| `bands` | `list[Band]` | *(required)* | One `Band` per output channel, in order |
| `transform` | `callable` or `None` | `None` | Applied to each assembled payload |
| `labels` | `list[int]` or `None` | `None` | One label per sample |
| `return_label` | `bool` or `None` | `None` | `None`: items are `(payload, label)` exactly when `labels=` is given; `True` without `labels=` raises `ValueError` |
| `keep_dq` | `bool` | `False` | Also return the raw DQ bitfields under `"dq"` (zeros for a band without one), e.g. for augmentations that carry them |
| `device` | `str` | `"cpu"` | Torch device |
| `mmap` | `bool` or `str` | `True` | Has no effect any more |
| `cache_dir` | `str` or `Path` or `None` | `None` | Override remote prefetch directory |
| `cache_layout` | `"blocks"`, `"fits"` or `None` | `None` | Keyword-only. Read each of the sample's files through a [decoded cache entry](api-remote.md#decoded-cache-layouts), as in `FitsTensorDataset` (one entry per file, multi-file samples included). Items are identical to plain reads |

Every parameter after `bands` is keyword-only.

**`Band(name, sci, *, ivar=None, variance=None, sigma=None, mask=None,
dq=None, file=None, bad_bits=None)`.** Each plane is an HDU index, an
`EXTNAME`, an `(EXTNAME, EXTVER)` tuple
([Which HDU](api-core-io.md#which-hdu)) or an `Ext`. Give the uncertainty as
**one** of `ivar` (inverse variance), `variance` (Rubin `VARIANCE`) or
`sigma` (HST/JWST `ERR`, Euclid `RMS`); the payload always carries `ivar`
(`0` where the variance is not positive and finite). `mask` is a validity
plane (non-zero = valid); `dq` an integer bitfield decoded with
`mask_from_dq(dq, bad_bits=bad_bits)` (`None`: any set bit is bad). `file`
is the key of the file holding this band's planes in a multi-file sample.

**`Ext(hdu=0, ver=None, file=None)`** names one plane: `hdu` is an index or
an `EXTNAME`, `ver` the `EXTVER` among HDUs sharing that name (`None`: the
first, as `read()` does), `file` the sample's file key (`None`: the band's
`file`, or the sample's only file).

**Returns per item** a dict payload: `"flux"` `(C, H, W)` (floating point;
integer images are promoted, never truncated), `"ivar"` when the bands give an
uncertainty (all of them must, or none), `"mask"` (boolean, `True` = valid:
the `mask` plane AND the decoded `dq`) when any band has either, and `"dq"`
with `keep_dq=True`. Band names are `ds.band_names`. Mistakes in the spec — two
uncertainty planes on one band, an uncertainty on some bands only, a file key
a sample lacks — raise at construction; a missing HDU raises
`HDUNotFoundError` and a misaligned plane `ValueError` when the sample is
read, naming the file, HDU, band and plane:

```text
HDU ['SCI', 3] not found in hst.fits (band 'chip3' sci); EXTNAME/EXTVER present: ('DQ', 1), ('DQ', 2), ('ERR', 1), ('ERR', 2), ('SCI', 1), ('SCI', 2)
bad.fits['SCI', 2] (band 'chip2' sci) has shape (6, 9), but band 'chip1' sci bad.fits['SCI', 1] has (6, 8); every band and companion of a sample must be pixel-aligned
```

`EXTVER` lookups scan the file's headers once per file and dataset instance.
See [per-survey recipes](examples-ml.md#survey-recipes) for HST, JWST,
Euclid, Rubin, Legacy Survey and SDSS/DESI layouts.

---

## `FitsSpectrumDataset`

1D spectra (IMAGE `NAXIS=1` or table `column=` + optional `ivar_column=`), plus
DESI-style 2D `[nspec, nwave]` via `row=`. Multi-arm (MOS B/R/Z) uses `layout=`:

| `layout` | Behavior |
|---|---|
| `"dict"` (default) | Per-arm `{name: {flux, ivar?, mask?}}` (flat keys if one arm) |
| `"stack"` | Flux `[C, nwave]` only if all arms share `nwave` |
| `"concat"` | One 1D flux + parallel ivar/mask along wavelength |

```python
from torchfits.data import FitsSpectrumDataset

ds = FitsSpectrumDataset(
    "spectra/*.fits",
    hdu=["B", "R", "Z"],
    layout="dict",
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `paths` | name, or list of names | *(required)* | [Names of files](#names-of-files), a pattern, or URLs |
| `hdu` | `int`, `str`, `(str, int)` or a list of them | `0` | IMAGE flux HDU(s), one per arm |
| `ivar_hdu` | same arity as `hdu` (one entry per arm) | `None` | Companion inverse-variance IMAGE HDUs; a single shared HDU raises `ValueError` |
| `mask_hdu` | same arity as `hdu`, or one shared HDU | `None` | Companion mask IMAGE HDUs per arm |
| `column` | `str` or `None` | `None` | Table flux column, read from the table HDU `hdu` (then one integer index, e.g. `hdu=1`; the default `0` is the primary HDU). Companions then come from the `*_column` parameters; an `*_hdu` companion raises `ValueError` |
| `ivar_column` | `str` or `None` | `None` | Table ivar column |
| `mask_column` | `str` or `None` | `None` | Table mask / DQ column |
| `wavelength_hdu` / `wavelength_column` | same arity as `hdu`, or one shared HDU | `None` | Parallel wavelength array, attached as `payload["wavelength"]`; with `row=`, a 1-D wavelength HDU is the grid every row shares (DESI `B_WAVELENGTH`) |
| `mask_is_dq` | `bool` | `False` | Keyword-only. Read the mask extension/column as a FITS `DQ` bitfield and return a boolean validity mask; needs `mask_hdu=` or `mask_column=` |
| `bad_bits` | `int` or `sequence` or `None` | `None` | Keyword-only. Bit positions passed to `mask_from_dq` when `mask_is_dq=True` (default: any non-zero DQ value is invalid) |
| `label_key` / `labels` | `str` / `list[int]` or `None` | `None` | Per-file classification labels |
| `row` | `int` or `None` | `None` | Row index into a DESI-style `[nspec, nwave]` HDU/column; the HDU must have rank ≥ 2, otherwise this raises `ValueError` |
| `layout` | `str` | `"dict"` | `"dict"`, `"stack"`, or `"concat"` |
| `transform` | `callable` or `None` | `None` | Applied to the laid-out payload |
| `device` | `str` | `"cpu"` | Torch device |
| `mmap` | `bool` or `str` | `"auto"` | Has no effect any more |
| `cache_dir` | `str` or `Path` or `None` | `None` | Override remote prefetch directory |

**Returns per item:** payload per `layout` (see table above). When `labels=`
or `label_key=` is given the item becomes `(payload, label)`; otherwise the
payload is returned alone.

Synthetic DESI-shaped demo: `examples/desi_shaped_spectrum.py`.

### `FitsSpectrumIterableDataset`

Streaming 1D multi-arm spectra from binary table columns (e.g. DESI, BOSS) or multi-HDU image extensions.

```python
from torchfits.data import FitsSpectrumIterableDataset

ds = FitsSpectrumIterableDataset(
    "spectra/*.fits",
    hdu=["B_FLUX", "R_FLUX", "Z_FLUX"],
    ivar_hdu=["B_IVAR", "R_IVAR", "Z_IVAR"],
    layout="stack",  # 'dict', 'stack' [C, nwave], or 'concat'
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `paths` | name, or list of names | *(required)* | [Names of files](#names-of-files), a pattern, or URLs |
| `hdu` | `int`, `str`, `(str, int)` or a list of them | `0` | Primary spectrum HDU(s) |
| `ivar_hdu` | `int` or `str` or `sequence` or `None` | `None` | Companion inverse variance HDU(s) |
| `mask_hdu` | `int` or `str` or `sequence` or `None` | `None` | Companion mask HDU(s) |
| `column` | `str` or `None` | `None` | Table column name for binary table spectra |
| `ivar_column` | `str` or `None` | `None` | Table column for companion IVAR |
| `row` | `int` or `None` | `None` | Optional row index within multi-spectrum HDUs |
| `layout` | `str` | `"dict"` | Layout format: `"dict"`, `"stack"`, or `"concat"` |
| `mask_column` / `wavelength_column` / `wavelength_hdu` | `str` / `str` / HDU spec or `None` | `None` | Same companions as `FitsSpectrumDataset` |
| `mask_is_dq` / `bad_bits` | `bool` / sequence or `None` | `False` / `None` | Keyword-only. Interpret the mask source as a `DQ` bitfield |
| `label_key` / `labels` | `str` / `list[int]` or `None` | `None` | Per-file labels; items become `(payload, label)` |
| `transform` / `device` / `mmap` / `cache_dir` | | `None` / `"cpu"` / `"auto"` / `None` | As in `FitsSpectrumDataset` |
| `shuffle` / `seed` | `bool` / `int` or `None` | `False` / `None` | Shuffle file order per epoch, from this [seed](#seeds-and-epochs) |
| `shuffle_buffer_size` | `int` or `None` | `None` | Reservoir shuffle buffer size |
| `rank` / `world_size` | `int` or `None` | `None` | Distributed shard; `None` resolves automatically (see [Distributed & Worker Sharding](#distributed-worker-sharding)) |

---

## `FitsTensorIterableDataset`

Iterable dataset for multi-worker sharded tensor loading. Each worker processes
a disjoint, deterministic subset — every file is seen exactly once per epoch.
*Which* order those files arrive in is a separate question, answered by
`shuffle` and `seed` (see the note below).

```python
from torchfits.data import FitsTensorIterableDataset

ds = FitsTensorIterableDataset(
    "observations/*.fits",
    hdu=0,
    shuffle=True,
    seed=42,
    add_channel_dim=False,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `paths` | name, or list of names | *(required)* | [Names of files](#names-of-files), a pattern, or URLs |
| `hdu` | `int`, `str`, `(str, int)` or a list of them | `0` | Flux HDU(s) |
| `ivar_hdu` / `mask_hdu` | same arity as `hdu` | `None` | Companion HDUs (not flux channels) |
| `transform` | `callable` or `None` | `None` | Applied to each payload |
| `device` | `str` | `"cpu"` | Torch device |
| `mmap` | `bool` or `str` | `"auto"` | Has no effect any more |
| `shuffle` | `bool` | `False` | Shuffle file order; a **different permutation each epoch** |
| `shuffle_buffer_size` | `int` or `None` | `None` | Reservoir shuffle buffer (see [Distributed & Worker Sharding](#distributed-worker-sharding)) |
| `seed` | `int` or `None` | `None` | Base seed for shuffling: with `make_loader`, the same `seed` replays the same *sequence* of epochs (see [Seeds and epochs](#seeds-and-epochs)) |
| `rank` / `world_size` | `int` or `None` | `None` | Distributed shard; `None` resolves automatically (see [Distributed & Worker Sharding](#distributed-worker-sharding)) |
| `add_channel_dim` | `bool` | `False` | Prepend channel dimension |
| `cache_dir` | `str` or `Path` or `None` | `None` | Override remote prefetch directory |
| `mask_is_dq` / `bad_bits` | `bool` / `int` or sequence or `None` | `False` / `None` | Keyword-only. Decode `mask_hdu` as a FITS `DQ` bitfield, as in `FitsTensorDataset` |
| `label_key` | `str` or `None` | `None` | Keyword-only. Header keyword of the first flux HDU holding each file's integer label |
| `labels` | `list[int]`, `Tensor` or `None` | `None` | Keyword-only. Explicit per-file labels (overrides `label_key`); length must match the files |
| `cache_layout` | `"blocks"`, `"fits"` or `None` | `None` | Keyword-only. Read through a [decoded cache entry](api-remote.md#decoded-cache-layouts), as in `FitsTensorDataset` |

**Returns per item:** payload (`Tensor` or flux/ivar/mask dict) alone. With
`labels=` or `label_key=` the item becomes `(payload, label)`, `label` a
`torch.long` scalar. Each label stays with its own file through rank and
worker sharding, `shuffle=` and `shuffle_buffer_size=` (duplicate paths keep
their own labels):

```python
from torchfits.data import FitsImageIterableDataset, make_loader

files = ["a.fits", "b.fits", "c.fits"]
ds = FitsImageIterableDataset(files, labels=[0, 1, 0], shuffle=True, seed=0)
if __name__ == "__main__":
    for image, label in make_loader(ds, batch_size=2, num_workers=2):
        ...
```

!!! info "When to use"
    Use when you have many files and want deterministic multi-worker loading
    without file duplication. Unlike map-style + `num_workers`, each worker
    gets a disjoint shard of files.

!!! warning "Sharding is deterministic; shuffling is per-epoch"
    Two different guarantees, and only the first one is "same every time":

    * **The shard** is a function of `(rank, world_size, worker_id)` alone, so
      every rank and worker sees its own disjoint slice on every epoch.
    * **The order within the shard** changes every epoch when `shuffle=True` or
      `shuffle_buffer_size=` is set. No two workers or ranks draw the same random
      numbers for it, or for the windows of cutouts.

    [Seeds and epochs](#seeds-and-epochs) says how a run repeats, and how a job goes on
    at a later epoch. If you need one *fixed* order — a fixture, a golden-output test —
    leave `shuffle=False` and set no `shuffle_buffer_size`.

---

## `FitsTableDataset`

Map-style dataset for row-indexable FITS catalogs. Loads the full filtered
table at `__init__` — use only when the catalog fits in RAM — unless
`lazy=True`, which reads rows on demand in cached blocks.

```python
from torchfits.data import FitsTableDataset

ds = FitsTableDataset(
    "catalog.fits",
    hdu=1,
    columns=["RA", "DEC", "MAG_G"],
    where="MAG_G < 20",  # predicate pushdown at load time
    labels=None,  # or one int per row that where= keeps (default label 0)
    transform=None,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` or `Path` | *(required)* | FITS file path |
| `hdu` | `int`, `str` or `(str, int)` | `1` | [Which HDU](api-core-io.md#which-hdu) |
| `columns` | `str`, `list[str]` or `None` | `None` | Column names (None = all) |
| `where` | `str` or `None` | `None` | SQL-like predicate for row filtering |
| `labels` | `list[int]` or `None` | `None` | Per-row integer labels (default 0 when omitted); one per row that `row_slice=` and `where=` keep, else `ValueError` |
| `transform` | `callable` or `None` | `None` | Applied to each row dict |
| `device` | `str` | `"cpu"` | Torch device |
| `mmap` | `bool` or `str` | `"auto"` | Has no effect any more |
| `return_label` | `bool` or `None` | `None` | Keyword-only. `None`/`True`: items are `(row_dict, label)`; `False`: the row dict alone (cannot be combined with `labels`) |
| `lazy` | `bool` | `False` | Keyword-only. Read aligned row blocks on demand instead of loading the table at `__init__` (see below) |
| `block_rows` | `int` | `256` | Keyword-only. Rows per block in lazy mode |
| `cache_blocks` | `int` | `64` | Keyword-only. Blocks kept per process in lazy mode (least recently used evicted first) |
| `row_slice` | `slice`, `(start, stop)` or `None` | `None` | Keyword-only. Serve only this 0-based table row window, as in [`table.read`](api-tables.md); applied before `where=`, and `len(ds)` / `labels` count the rows it keeps. From a table on a server, [a small part comes without the rest](api-remote.md#rows-of-a-large-table-for-training) |
| `cache_layout` | `"blocks"`, `"fits"` or `None` | `None` | Keyword-only. Read through a [decoded cache entry](api-remote.md#decoded-cache-layouts), derived on first use: `"blocks"` maps the table's fixed-width columns and copies out the rows it serves (no tile decode or byte swap), `"fits"` reads an uncompressed FITS copy (a tile-compressed table expanded). Rows are identical; a read needing a column the entry does not hold (a variable-length one) reads the file. The `"blocks"` entry also keeps the table's header, so a read it serves needs no copy of the source: a pruned download is not fetched again, and offline works |

**Returns per item:** `(dict[str, Tensor], torch.Tensor)` — row dict and
`torch.long` label, which is `tensor(0)` for every row when `labels` is
omitted. `return_label=False` returns the row dict alone.

Rows hold the values as stored, whether or not `where=` is set: `where=`
only selects rows. Integer columns keep their dtype and a `TNULL` null comes
back as its sentinel value; character columns are `uint8` byte tensors
(space padded). A variable-length column gives each row its own 1-D tensor,
as `FitsTableIterableDataset` does. Convert nulls to NaN with `TNullToNan`:

```python
import torchfits
from torchfits.data import FitsTableDataset
from torchfits.transforms import TNullToNan

header = torchfits.read_header("catalog.fits", 1)
ds = FitsTableDataset(
    "catalog.fits", where="MAG_G < 20", transform=TNullToNan.from_header(header)
)
```

In a `DataLoader` (and `make_loader`) an eager dataset without `transform=`
fetches each batch with one index per column instead of one dict per row:
with `fits_collate_fn` a 256-row batch costs about 0.1 ms instead of about
2 ms. Any other `collate_fn` receives the per-row items as a mutable
sequence with every `list` method (`copy()`, `sort()`, `+`, `==`, ...),
built on first access; it is not a `list` subclass, so call `list(batch)`
where a real `list` is required. It pickles as a plain `list`.
The data is already in memory, so `num_workers=0` is usually fastest: worker
processes add a per-batch transfer that costs more than the fetch.

!!! info "When to use"
    Use for catalogs up to a few million rows that fit in memory. For
    larger catalogs, use `FitsTableIterableDataset`, or `lazy=True` when you
    need indexed (shuffled) access.

### Lazy mode

`FitsTableDataset(..., lazy=True)` reads nothing at `__init__` but the row
count (and, with `where=`, the selected row numbers, resolved 64k rows at a
time and kept as one `int64` per selected row). Each `ds[i]` reads the
`block_rows`-row block holding row `i` in one native call and keeps the last
`cache_blocks` blocks. Rows are identical to eager mode. The cache is per
process: each DataLoader worker (forked or spawned) builds its own, so memory
stays at roughly `workers × block_rows × cache_blocks` rows.

Measured on a 2M-row, 8-column (84 MB) table, one process, warm page cache,
`__getitem__` in a Python loop:

| Mode | Peak RSS growth | Uniform random | Sequential | Shuffled within 64k-row windows |
|---|---|---|---|---|
| eager | 89–162 MB | ~90–110k rows/s | ~100k rows/s | ~80–105k rows/s |
| `lazy=True` (256 × 64) | ~9 MB | ~22k rows/s | ~80–95k rows/s | ~50–55k rows/s |
| `lazy=True`, `block_rows=1024` | ~12 MB | ~18k rows/s | ~95–100k rows/s | ~100k rows/s |

Uniformly random access misses the cache on almost every row, so it costs
one small block read per row (about 4–5× slower than eager); access with
locality (sequential, sharded, or a windowed shuffle) runs at eager speed
with larger blocks. Use lazy mode when the table does not fit in memory, or
to avoid a long load before the first batch.

Runnable: [`example_lazy_table_dataset.py`](published-examples/example_lazy_table_dataset.py).

---

## `FitsTableIterableDataset`

Streams table rows in constant memory. Each iteration yields one
`dict[str, Tensor]` row.

```python
from torchfits.data import FitsTableIterableDataset

ds = FitsTableIterableDataset(
    "survey.fits",
    hdu=1,
    columns=["RA", "DEC"],
    where="DEC > 0",
    batch_size=65536,
    mmap="auto",
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `path` | `str` or `Path` | *(required)* | FITS file path |
| `hdu` | `int`, `str` or `(str, int)` | `1` | [Which HDU](api-core-io.md#which-hdu) |
| `columns` | `str`, `list[str]` or `None` | `None` | Column projection |
| `where` | `str` or `None` | `None` | SQL-like predicate |
| `batch_size` | `int` | `65536` | Rows per internal scan batch |
| `as_batches` | `bool` | `False` | Keyword-only. Yield `dict[str, Tensor]` chunks of rows instead of one dict per row; character and bit columns are omitted |
| `row_slice` | `slice`, `(start, stop)` or `None` | `None` | Keyword-only. Stream only this 0-based table row window (applied before `where=`); workers and ranks shard the window. From a table on a server, [a small part comes without the rest](api-remote.md#rows-of-a-large-table-for-training) |
| `cache_layout` | `"blocks"`, `"fits"` or `None` | `None` | Keyword-only. Read through a decoded cache entry, as in `FitsTableDataset` |
| `transform` | `callable` or `None` | `None` | Applied to each row dict (or each chunk when `as_batches=True`) |
| `device` | `str` | `"cpu"` | Torch device |
| `mmap` | `bool` or `str` | `"auto"` | Has no effect any more |
| `shuffle_buffer_size` | `int` or `None` | `None` | Reservoir shuffle of rows (per-row mode only: `ValueError` with `as_batches=True`) |
| `seed` | `int` or `None` | `None` | Base [seed](#seeds-and-epochs) for the shuffle buffer |
| `rank` / `world_size` | `int` or `None` | `None` | Distributed shard; `None` resolves automatically (see [Distributed & Worker Sharding](#distributed-worker-sharding)) |

**Returns per item:** `dict[str, Tensor | Any]` — one row, or one chunk of
`batch_size` rows when `as_batches=True`.

Iterating the unfiltered dataset yields exactly as many rows as
[`FitsTableDataset`](#fitstabledataset) reports `len` for the same file and
HDU, including when every column is variable-length. A variable-length column
arrives from `scan_torch` as a Python `list` rather than a tensor, so the
per-chunk row count is read from tensor *or* list columns. A zero-column
table (`TFIELDS = 0`) yields one empty dict per row, or one per chunk with
`as_batches=True`.

Rows and chunks follow the same convention as `FitsTableDataset`: values as
stored, with or without `where=`. A `TNULL` null is its sentinel value and
character columns are `uint8` byte tensors; use `TNullToNan` for NaN nulls.
`where=` accepts the full `table.read` predicate dialect and is applied through
`table.scan_torch(where=...)`: each chunk's row window is read once and only its
matching rows are kept ([Row filters](api-tables.md#row-filters-where)); chunks with
no match are skipped.

!!! info "When to use"
    Use for large catalogs that don't fit in memory. Each worker (and each
    distributed rank) gets a **contiguous, near-equal row range** through the
    engine's `row_slice`, so every row is seen exactly once, no worker decodes
    rows it will discard, and the split stays even even when `batch_size`
    dwarfs the row count.

    A table on a server can be larger than the disk, and
    [a few rows of it](api-remote.md#rows-of-a-large-table-for-training) come without
    the rest.

!!! tip "Per-row vs tensor-space"
    Per-row mode (`as_batches=False`, the default) is what you want for
    `collate_fn`-style row sampling. `as_batches=True` keeps the data as
    tensor chunks end to end and skips the per-row split — markedly faster
    for wide catalogs; `where=` works in both modes. Character (`TFORM` `A`) and bit (`X`) columns are omitted so both
    scanner paths agree; read them in per-row mode. The two modes are not
    mixable with `shuffle_buffer_size=`, which needs individual rows.

---

## `FitsCutoutDataset`

Map-style dataset for fixed cutout windows from one or more FITS images.

```python
from torchfits.data import FitsCutoutDataset, make_loader

cutouts = [
    ("mosaic.fits", 0, 100, 200, 64),  # (path, hdu, x, y, size)
    ("mosaic.fits", 0, 300, 400, 64),
    ("mosaic.fits", 0, -10, 400, 64),  # over the left edge: needs fill=
]
ds = FitsCutoutDataset(cutouts, fill=0)
ds[2].shape  # torch.Size([1, 64, 64])
```

Accepts `(path, hdu, x, y, size)` or `(path, hdu, x1, y1, x2, y2)` tuples.
The public `CutoutSpec` type alias names the normalized six-item form:
`tuple[str, int, int, int, int, int]`, corresponding to
`(path, hdu, x1, y1, x2, y2)` with half-open upper bounds.

**Near the edges of an image**, pass `fill=`: every item has the size of its window,
and the pixels outside of the image have this value. Without it, a window that
begins outside of the image (`x1 < 0` or `y1 < 0`) is a `ValueError`, and one that
only ends there is clamped to the overlap, so its item is smaller and does not stack
into a batch. An empty window (`x1 >= x2` or `y1 >= y2`) is always a `ValueError`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `cutouts` | `Sequence` | *(required)* | Non-empty list of cutout specs; each must select at least one pixel |
| `transform` | `callable` or `None` | `None` | Applied to each cutout tensor |
| `device` | `str` | `"cpu"` | Torch device |
| `add_channel_dim` | `bool` | `True` | Prepend channel dimension |
| `fill` | number or `None` | `None` | Keyword-only. The value of pixels outside of the image |

**Returns per item:** `Tensor`, the cutout without a label.

**Labels, bands and masks.** `StackDataset` of PyTorch puts datasets of the same
length side by side, and keeps the fast reads of whole batches:

```python
import torch
from torch.utils.data import StackDataset

labels = torch.tensor([1.0, 0.0, 1.0])
weights = FitsCutoutDataset([("weight.fits", *box) for _path, *box in cutouts], fill=0)
samples = StackDataset(flux=ds, weight=weights, label=labels)
batch = next(iter(make_loader(samples, batch_size=3)))  # a dict of three tensors
```

!!! info "When to use"
    Patches from one mosaic or many, at **pixel coordinates**. For positions in RA
    and Dec, see [Cut out sky positions](cookbook.md#cut-out-sky-positions), and for a
    whole training step [Stamps of a catalog](examples-ml.md#catalog-stamps).

!!! tip "Speed"
    A `DataLoader` asks for a whole batch, and all windows of one size in one
    image are then read in one call, as with
    [`read_cutouts()`](api-core-io.md#read_cutouts). Batches with many cutouts
    of few files are the fastest. Files that were read last stay open in each
    worker, so later batches from the same files are faster than the first.

---

## `make_loader()`

Builds a `torch.utils.data.DataLoader` with torchfits collation and shuffle
defaults; with `device=` it also moves every batch to the device ahead of the
training step.

```python
from torchfits.data import make_loader

loader = make_loader(
    ds,
    batch_size=32,
    num_workers=4,
    shuffle=True,  # default for map-style; False for iterable
    seed=0,  # reproducible shuffle and worker seeds
    stage=False,  # True: fetch the whole working set before the first epoch
    device="cuda",  # batches arrive on the GPU, copied one step ahead
    device_transform=None,  # e.g. a batched torchfits.transforms pipeline
)
if __name__ == "__main__":
    for images, labels in loader:
        ...
```

Use a plain `DataLoader` when you already own `collate_fn` or samplers. See
`examples/example_make_loader_vs_dataloader.py`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dataset` | `Dataset` or `IterableDataset` | *(required)* | A torchfits dataset |
| `batch_size` | `int` or `None` | `32` | Batch size; `None` yields the dataset's own items (e.g. `as_batches=True`) |
| `shuffle` | `bool` or `None` | `None` | Auto: `True` for map-style, `False` for iterable, and with a `sampler=` or `batch_sampler=` |
| `num_workers` | `int` | `0` | Worker processes |
| `pin_memory` | `bool` or `None` | `None` | Pin host batches; `None` pins when `device` is CUDA and CUDA is available |
| `prefetch_factor` | `int` | `2` | Prefetch per worker |
| `drop_last` | `bool` | `False` | Drop incomplete batches |
| `device` | `str`, `torch.device` or `None` | `None` | Keyword-only. Return a [`DevicePrefetcher`](#deviceprefetcher) yielding batches on this device |
| `device_transform` | `callable` or `None` | `None` | Keyword-only. Applied to each batch on the device after the copy (needs `device`); a `(payload, label)` batch (a tuple, or the two-item list a default-collating `DataLoader` yields) passes only the payload |
| `non_blocking` | `bool` | `True` | Keyword-only. Asynchronous host-to-device copies, but for MPS |
| `prefetch_depth` | `int` | `1` | Keyword-only. Batches copied ahead of the one in use |
| `pad` | `bool` | `False` | Keyword-only. Pad variable-shape samples and add a validity mask (see [`fits_collate_fn`](#fits_collate_fn)); needs a `batch_size` |
| `pad_value` | `float` | `0.0` | Keyword-only. Fill value for padded flux |
| `bucket_by` | sequence, `callable` or `None` | `None` | Keyword-only. One key per index (or `index -> key`); each batch holds one key only (see [`ShapeBucketBatchSampler`](#shapebucketbatchsampler)); map-style only, needs a `batch_size` |
| `seed` | `int` or `None` | `None` | Keyword-only. Seeds the shuffle order and, through it, each worker's `torch` / `random` / NumPy seeds. An iterable dataset shuffles with [its own seed](#seeds-and-epochs) |
| `stage` | `bool` or path | `False` | Keyword-only. Stage the dataset's `files` (pinned) before the first epoch and point the dataset at the local copies; see [`make_loader(stage=...)`](api-remote.md#stage) |
| `**loader_kwargs` | | | Passed to `DataLoader` (`collate_fn` defaults to `fits_collate_fn`) |

**Returns:** `torch.utils.data.DataLoader`, or a `DevicePrefetcher` wrapping
one when `device` is set.

!!! tip "Feeding a GPU"
    `make_loader(ds, device="cuda", num_workers=k)` pins host batches in the
    DataLoader's pin thread, copies batch `k + 1` on a separate CUDA stream
    while the model runs on batch `k`, and orders each batch after its copy
    with a CUDA event (no host synchronisation). Apply the normalisation on
    the GPU with `device_transform=` instead of the dataset's per-sample
    `transform=`: one batched kernel launch per step instead of one per sample.
    With `num_workers=0` the batch is stacked straight into pinned memory
    (`fits_collate_fn(pin_memory=True)`), so a dataset built with
    `cache_layout="blocks"` goes page cache → pinned batch → GPU with one host
    copy and no decompression or byte swap.

### Variable-shape batches

Spectra of different lengths and cutouts clamped at an image edge do not stack.
Either pad them, or batch equal shapes together:

```python
import torchfits
from torchfits.data import FitsSpectrumDataset, make_loader

ds = FitsSpectrumDataset(paths)

# 1. Pad to the longest spectrum in each batch; mask marks real pixels.
for batch in make_loader(ds, batch_size=64, pad=True):
    flux, mask = batch["flux"], batch["mask"]

# 2. Or bucket by shape: no padding, every batch is rectangular.
shapes = [torchfits.read_shape(p)[1] for p in paths]
loader = make_loader(ds, batch_size=64, bucket_by=shapes, seed=0)
```

---

## `fits_collate_fn`

Default collation function for torchfits datasets:

- `list[Tensor]` → stacked `Tensor` (all must have the same shape)
- `list[(sample, Tensor)]` → `(collated_samples, stacked_labels)`
- `list[dict[str, Tensor]]` → `dict[str, stacked_Tensor]`
- Nested dicts, such as multi-arm spectra `{arm: {"flux": Tensor, ...}}`, are
  collated per leaf: `batch["R"]["flux"]` has shape `(batch, n_pixels)`
- Payload dicts (`{"flux", "ivar"?, "mask"?, "state"?, "meta"?}`) and
  `torchfits.transforms.Payload` objects collate to the same container:
  tensors stacked, one `state` per batch (samples must agree), `meta` per
  key (tensors stacked, other values listed). A `mask` present in some
  samples only is completed as "all valid".

Without padding all tensors in a batch must have identical shapes; a ragged
batch raises `ValueError` naming the field and the shapes. Non-tensor
columns (strings, VLA lists) raise `ValueError` too.

```python
batch = fits_collate_fn(samples, pad=False, pad_value=0.0, pin_memory=False)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `batch` | `list` | *(required)* | Samples from a torchfits dataset (passed positionally) |
| `pad` | `bool` | `False` | Keyword-only. Pad samples of the same rank to the batch maximum (at the end of each axis) |
| `pad_value` | `float` | `0.0` | Keyword-only. Fill value for padded flux |
| `pin_memory` | `bool` | `False` | Keyword-only. Stack same-shape tensors straight into pinned (page-locked) host memory when CUDA is available; `make_loader` sets it when it pins batches without workers |

With `pad=True` the batch says which entries are real, and its structure does
not depend on whether a given batch needed padding:

- tensor samples become `{"flux": padded, "mask": valid}`;
- payloads always carry a boolean `mask` (`False` in the padding, combined
  with the samples' own masks); `flux` is padded with `pad_value`, `ivar` and
  other companion tensors (e.g. `wavelength`) with 0, so padded pixels carry
  no weight;
- in a dict that is not a payload (table rows), every per-row vector or
  variable-length column `name` gets a `name_mask` companion; scalar columns
  are stacked as before.

Pass it to your own `DataLoader` as
`functools.partial(fits_collate_fn, pad=True)` (picklable for spawn workers).

---

## `DevicePrefetcher`

Wraps any iterable of host batches (usually a `DataLoader`) and yields them on
a device, `depth` batches ahead. `make_loader(..., device=...)` returns one.

```python
from torchfits.data import DevicePrefetcher

batches = DevicePrefetcher(
    loader,
    "cuda",
    transform=None,  # batched transform applied on the device copy
    non_blocking=True,
    pin_memory=None,  # None: pin when the target is CUDA
    depth=1,
)
for images, labels in batches:
    ...
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `loader` | iterable | *(required)* | Source of host batches (tensor, dict, tuple, list or `Payload` trees) |
| `device` | `str` or `torch.device` | *(required)* | `"cuda"`, `"cuda:N"`, `"mps"`, `"cpu"`, or any other device of PyTorch |
| `transform` | `callable` or `None` | `None` | Keyword-only. Applied to each batch on the device, on the consuming stream; gets the payload of a `(payload, label)` batch |
| `non_blocking` | `bool` | `True` | Keyword-only. Asynchronous copies, but for MPS |
| `pin_memory` | `bool` or `None` | `None` | Keyword-only. Pin host tensors the loader did not pin (e.g. `Payload` fields) before a CUDA copy |
| `depth` | `int` | `1` | Keyword-only. Batches in flight ahead of the one being consumed |

| Device | What happens |
|---|---|
| CUDA | Copies on a dedicated stream from pinned memory; each batch waits on its own CUDA event and is recorded against the consuming stream |
| MPS | Each copy is waited for, as PyTorch 2.12 does not hold the memory that MPS copies from; float64 becomes float32 with a warning |
| CPU | Batches pass through; `transform` still applies |

`len()` and DataLoader attributes (`dataset`, `batch_size`, ...) pass
through to the wrapped loader. Asking for CUDA on a machine without it raises
`RuntimeError` at iteration.

---

## `ShapeBucketBatchSampler`

Batch sampler that only puts samples with the same key (usually their shape)
in one batch, so variable-shape data batches without padding.
`make_loader(..., bucket_by=keys)` builds one.

```python
from torchfits.data import ShapeBucketBatchSampler

sampler = ShapeBucketBatchSampler(
    keys, batch_size=64, shuffle=True, drop_last=False, seed=0
)
```

In a distributed run, give every rank the same `seed` and its own part of the batches,
as a `DistributedSampler` cannot do that for `bucket_by=`:

```python
sampler = ShapeBucketBatchSampler(keys, 64, seed=0, rank=rank, world_size=world_size)
loader = make_loader(ds, batch_sampler=sampler)
for epoch in range(epochs):
    sampler.set_epoch(epoch)
    for batch in loader:
        ...
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `keys` | sequence of hashables | *(required)* | One key per dataset index |
| `batch_size` | `int` | *(required)* | Samples per batch |
| `shuffle` | `bool` | `True` | Keyword-only. Shuffle within buckets and the batch order, differently every epoch |
| `drop_last` | `bool` | `False` | Keyword-only. Drop each bucket's last incomplete batch |
| `seed` | `int` | `0` | Keyword-only. Epoch `e` shuffles with `seed + e`; `set_epoch(e)` pins it (e.g. under DDP) |
| `rank` / `world_size` | `int` | `0` / `1` | Keyword-only. Every `world_size`-th batch, beginning with number `rank`. All ranks get the same number of batches: some come twice for that, or are left out with `drop_last=True` |

---

## `torch.compile` and CUDA graphs

Collation and file reads run in DataLoader workers, outside the compiled
region. What runs inside it is the device side: the `device_transform` and
the model. Compile them together (or separately) and hand the prefetcher
plain tensors or payload dicts:

```python
import torch

from torchfits.data import make_loader

step_transform = torch.compile(transform)  # batched torchfits transforms
loader = make_loader(ds, batch_size=64, device="cuda", device_transform=step_transform)
model = torch.compile(model, mode="max-autotune")  # CUDA graphs need fixed shapes
for x, y in loader:
    loss = loss_fn(model(x), y)
```

CUDA graphs (`mode="reduce-overhead"` / `"max-autotune"`) replay one shape:
use `drop_last=True`, and `bucket_by=` or a fixed-size `pad=` layout rather
than ragged batches, so every step has the same input shape. A `Payload`
crossing the compiled boundary is fine; dict payloads are the cheapest to
trace.

---

## `FitsStagedCutoutIterableDataset`

Streams random cutouts from large survey mosaics (CFHT MegaCam, HSC, Rubin,
MegaPipe). Each remote mosaic is downloaded to local scratch (e.g.
`$SLURM_TMPDIR`), the next two in the background while the current one is
sampled; `cutouts_per_file` random windows are read from it, many in one call,
and with `cleanup=True` the staged copy is deleted once
its cutouts have been read. Local files are read in place. For windows that you
choose yourself, see [Stamps of a catalog](examples-ml.md#catalog-stamps).

```python
from torchfits.data import FitsStagedCutoutIterableDataset

ds = FitsStagedCutoutIterableDataset(
    paths=["https://archive.org/mosaic1.fits", "https://archive.org/mosaic2.fits"],
    cutouts_per_file=500,  # 500 cutouts sampled per staged mosaic
    cutout_size=(128, 128),
    staging_dir=None,  # torchfits_staging under $SLURM_TMPDIR, $TMPDIR or the system temp dir
    cleanup=True,  # Delete staged mosaic when finished sampling
    shuffle_buffer_size=1000,  # Mix stamps across mosaics in-flight
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `paths` | name, or list of names | *(required)* | [Names of the mosaics](#names-of-files), a pattern, or URLs |
| `cutouts_per_file` | `int` | `100` | Number of cutouts to sample per mosaic; must be `>= 1` |
| `cutout_size` | `int` or `tuple[int, int]` | `128` | Output cutout dimensions `(H, W)`; positive |
| `hdu` | `int`, `str`, `(str, int)` or a list of them | `0` | Primary/flux HDU(s); sequence stacks channels |
| `ivar_hdu` | `int` or `str` or `sequence` or `None` | `None` | Companion inverse variance HDU(s) |
| `mask_hdu` | `int` or `str` or `sequence` or `None` | `None` | Companion mask HDU(s) |
| `mask_is_dq` / `bad_bits` | `bool` / sequence or `None` | `False` / `None` | Interpret the mask source as a `DQ` bitfield |
| `staging_dir` | `str` or `Path` or `None` | `None` | Scratch directory for downloads; `None` uses `torchfits_staging` under `$SLURM_TMPDIR`, else `$TMPDIR`, else the system temporary directory |
| `cleanup` | `bool` | `True` | Delete each downloaded mosaic after sampling (each iterator stages into its own subdirectory, removed when it ends); `False` keeps the copies for reuse across epochs |
| `cutout_generator` | `callable` or `None` | `None` | Custom spatial coordinate sampler `(height, width, ch, cw) -> (x1, y1, x2, y2)` |
| `transform` | `callable` or `None` | `None` | Applied to each cutout tensor or companion dict |
| `device` | `str` | `"cpu"` | Torch device |
| `add_channel_dim` | `bool` | `True` | Prepend a channel dimension to each cutout |
| `shuffle_files` | `bool` | `False` | Shuffle mosaic order per epoch |
| `shuffle_buffer_size` | `int` or `None` | `None` | In-flight reservoir shuffle across mosaic stamps |
| `seed` | `int` or `None` | `None` | Base [seed](#seeds-and-epochs) for the shuffles and the default cutout sampler |
| `rank` / `world_size` | `int` or `None` | `None` | Distributed shard; `None` resolves automatically (see [Distributed & Worker Sharding](#distributed-worker-sharding)) |

Every parameter after `mask_hdu` is keyword-only. Every flux band and every
`ivar_hdu` / `mask_hdu` companion must have the same shape as the first flux
band; a misaligned file raises `ValueError` when it is reached. Closing an
iterator early cancels its look-ahead downloads.

---

## Distributed & Worker Sharding

torchfits iterable datasets partition their work across both **multi-process DataLoader workers** and **multi-GPU / multi-node distributed training** (`rank` and `world_size`).

### Resolving `rank` and `world_size`

When `rank` and `world_size` are omitted, torchfits checks, in order:

1. The `torch.distributed` process group, if it is initialized. In a DataLoader worker,
   that is the group of the process that has started it, however the worker starts
   (`fork`, `spawn` or `forkserver`).
2. The environment, the first of these pairs of which both are there: `RANK` and
   `WORLD_SIZE` (`torchrun`, DeepSpeed, Accelerate), `OMPI_COMM_WORLD_RANK` and
   `OMPI_COMM_WORLD_SIZE` or `PMI_RANK` and `PMI_SIZE` (`mpirun`), `SLURM_PROCID` and
   `SLURM_STEP_NUM_TASKS` (`srun`), `LOCAL_RANK` and `WORLD_SIZE`.
3. The single-process fallback (`rank=0, world_size=1`).

A script that Slurm runs without `srun` is one process, so it reads everything, whatever
`--ntasks` says. A pair outside `0 <= rank < world_size` raises `ValueError`.

### Two-level sharding

1. **Ranks**: the file datasets first partition files across distributed ranks, `files[rank::world_size]`, so each GPU or node reads a disjoint subset of files.
2. **Workers**: within each rank, the rank's subset is split into one contiguous slice per DataLoader worker:
   ```
   per_worker = total // num_workers
   remainder  = total %  num_workers
   start      = worker_id * per_worker + min(worker_id, remainder)
   size       = per_worker + (1 if worker_id < remainder else 0)
   ```

Every file is seen exactly once across the cluster. `FitsTableIterableDataset`
splits rows instead: each (rank, worker) pair reads one contiguous, near-equal
row range.

!!! warning "Ranks can have different numbers of batches"
    23 files on 3 ranks are 8, 8 and 7 files, each worker rounds its batches, and
    `where=` can leave one rank with many rows and another one with none. A rank that
    has no batch left ends its epoch, and `DistributedDataParallel` waits for it
    forever. Take the same number of steps on all ranks, for example the smallest
    number of any rank, or train inside of its `model.join()`. A map-style dataset with
    a `DistributedSampler`, or a [`ShapeBucketBatchSampler`](#shapebucketbatchsampler)
    with `rank=`, gives all ranks the same number.

### Seeds and epochs

What an iterable dataset draws at random (the order of the files, the shuffle buffer,
the windows of `FitsStagedCutoutIterableDataset`) depends on its `seed`, the epoch, the
rank and the worker:

- With `seed=5` and `make_loader`, a run with the same number of ranks and workers has
  the same epochs again. A plain `DataLoader` with workers also needs a `generator=` or
  `torch.manual_seed()`: workers that start for each epoch cannot count the epochs, so
  they add the seed that the `DataLoader` gives them.
- Without a `seed`, each run is another one, unless you call `torch.manual_seed()`.
- `set_epoch(epoch)` before each epoch says which one it is. Nothing but the `seed` counts
  then, with any loader, so a job that goes on at epoch 7 has the order that it would
  have had without the interruption:

```python
if __name__ == "__main__":  # the DataLoader workers import this module again
    ds = FitsImageIterableDataset(files, shuffle=True, seed=5)
    loader = make_loader(ds, batch_size=32, num_workers=4)
    for epoch in range(first_epoch, epochs):
        ds.set_epoch(epoch)
        for batch in loader:
            ...
```

With `persistent_workers=True`, the workers hear of `set_epoch()` before the first epoch
only, and count on from there, one for each epoch.

`make_loader(seed=)` also seeds the random numbers that transforms draw in the workers.
An iterable dataset gets other ones on each rank. With a map-style dataset and a
`DistributedSampler`, ranks with the same `seed` turn and flip their samples in the same
way, which `seed=SEED + rank` avoids: the sampler has a seed of its own.

### Reservoir shuffle buffer

Because streaming datasets do not load all samples into memory at once, setting `shuffle_buffer_size=N` enables an $O(N)$ streaming reservoir shuffle. Incoming items from the dataset stream are mixed with past items in a rolling buffer, yielding pseudo-random batches across files and mosaics.

The buffer is re-seeded every epoch, so each epoch mixes differently. It is a
*reservoir* shuffle, not a uniform permutation: an item's chance of landing in
a given output slot rises with its position in the stream, which is the
standard streaming trade-off (measured over 20,000 seeds with 8 items and a
buffer of 3: the last input item ended up in the final slot 33.6% of the
time, the first 4.4%). The buffer size is therefore the shuffle window — raise
it towards the dataset size when you need a stronger mix, at $O(N)$ memory.
