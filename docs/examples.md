# Examples & Tutorial Scripts

Runnable example scripts, from survey mosaic cutouts and IFU datacubes to X-ray event filtering and neural network training.

All example scripts live in the `examples/` directory of the repository, and are mirrored in [`published-examples/`](published-examples/README.md).

---

## Sample Data Sources

Many examples run against public astronomical survey and observatory data;
the rest generate synthetic data. When its data is missing, an example either
prints a `SKIP:` line and exits cleanly or falls back to synthetic data.
Fetch the samples with the repository helper scripts:

```bash
# Small samples: HorseHead, M13, Chandra, Spitzer, SDSS g/r/i and FITS-Header
# files from the astropy tutorials, and the Galaxy Zoo 1 table
bash scripts/fetch_example_samples.sh

# The same, plus the SDSS-IV MaNGA DR17 LOGCUBE (~200 MB)
bash scripts/fetch_example_samples.sh --with-manga

# Legacy Surveys, JWST and HST images for example_rgb_sky.py
bash scripts/fetch_rgb_sky_samples.sh

# CFHT MegaCam MEF exposures (tile-compressed, 36 or 40 CCDs each; CADC)
bash scripts/fetch_cfht_megacam_sample.sh

# CFHT MegaCam darks and biases for example_megacam_cr_denoise.py (CADC)
bash scripts/fetch_cfht_calib_frames.sh

# CFHTLS Deep D1 MegaPipe g/r/i stacks and catalogue (~5.3 GB; CADC)
bash scripts/fetch_cfht_megapipe_sample.sh
```

The CFHT scripts write to `benchmarks_data/` in the repository (gitignored).
The others download into `TORCHFITS_SAMPLE_CACHE` when it is set, otherwise
into `samples/` under the torchfits cache directory. The Galaxy Zoo example
downloads its Legacy Surveys cutouts itself on first run.

### Data credits

The examples, and the gallery images made from them, use these data sets:

- **HorseHead nebula** (`example_image.py`, `gallery_images.py`,
  `example_custom_transform.py`): Digitized Sky Survey (STScI/AURA), UK
  Schmidt Telescope SERC-ER plate, from the astropy tutorials
  (data.astropy.org).
- **M13 frames** (`example_m13_stack.py`), **Chandra ACIS events of Sgr A\***
  (ObsID 5950, Chandra X-ray Center; `example_table.py`), **Spitzer IRAC
  mosaic** (GLIMPSE survey, NASA/JPL-Caltech/University of Wisconsin;
  `example_cutout_wcs_write.py`),
  **SDSS g, r, i images** (Sloan Digital Sky Survey, reprojected;
  `example_lupton_rgb_sdss.py`) and the synthetic **FITS-Header** file
  (`example_mef_header.py`): the astropy tutorials (data.astropy.org).
- **MaNGA LOGCUBE** (`example_manga_logcube.py`): SDSS-IV MaNGA DR17,
  plate-IFU 7443-12703, from the SDSS Science Archive Server.
- **Galaxy Zoo 1** (`example_ml_galaxyzoo_legacy.py`): morphology catalogue of
  Lintott et al. (2008, 2011).
- **DESI Legacy Imaging Surveys** (`example_ml_galaxyzoo_legacy.py`,
  `example_rgb_sky.py`): DR10 grz cutouts from legacysurvey.org (Dey et al.
  2019).
- **CFHT MegaCam** (`example_megacam_mef_cutouts.py`,
  `example_megacam_cr_denoise.py`): exposures, darks and biases from the
  Canadian Astronomy Data Centre (CADC).
- **CFHTLS Deep D1 stacks** (`example_megapipe_cutout_collage.py`): MegaPipe
  (Gwyn 2008), from CFHT MegaCam data, served by CADC.
- **JWST NIRCam, SMACS 0723** (`example_rgb_sky.py`): NASA, ESA, CSA, STScI
  (Early Release Observations), through the CDS hips2fits service.
- **HST WFC3/UVIS, Jupiter** (`example_rgb_sky.py`): OPAL programme, GO 16266
  (PI A. Simon), from MAST.
- **Euclid Quick Release Q1** (`example_archive_in_parts.py`): a VIS mosaic and its
  catalog, ESA/Euclid/Euclid Consortium/NASA, from IRSA's bucket on S3.
- **DESI Data Release 1** (`example_archive_in_parts.py`): the redshift catalog of the
  DESI Collaboration, from NERSC.

---

## 1. Survey Mosaics & Multi-Extension FITS (MEF)

Mosaic cameras such as CFHT MegaCam and DECam write each exposure as one Multi-Extension FITS file with an image HDU per CCD.

### Extracting Cutouts from Multi-CCD Exposures

Select a CCD by its `EXTNAME` (`ccd00`, `ccd01`, ... in MegaCam files) and cut many stamps out of it in one call:

```python
import torchfits

# (x, y) of the first pixel of each stamp, counted from 0
corners = [(100, 100), (500, 500)]
stamps = torchfits.read_cutouts("1722795p.fits.fz", "ccd00", corners, 128)
```

Older files of the archive have `COMPRESSED_IMAGE` as the first `EXTNAME` of every CCD,
as `torchfits info` shows. Take the number of the HDU for these.

- **Script:** [`example_megacam_mef_cutouts.py`](published-examples/example_megacam_mef_cutouts.py)
- **Cutout collage from CFHTLS stacks:** [`example_megapipe_cutout_collage.py`](published-examples/example_megapipe_cutout_collage.py)

### Cutouts with World Coordinate System (WCS) Updates

When extracting a sub-region from an image, the reference pixel coordinates (`CRPIX1`, `CRPIX2`) in the FITS header must be translated to preserve astrometric calibration. `torchfits` does not own a WCS engine: the `torchfits cutout` command shifts `CRPIX*` by the cutout offset for you, but in Python you translate them yourself:

```python
import torchfits

path = "spitzer_irac.fits"
x1, y1, x2, y2 = 100, 100, 356, 356  # 0-based, half-open box
stamp = torchfits.read_subset(path, hdu=0, x1=x1, y1=y1, x2=x2, y2=y2)

# Shift the reference pixel by the box origin
header = torchfits.read_header(path, hdu=0)
header["CRPIX1"] -= x1
header["CRPIX2"] -= y1

torchfits.write("spitzer_cutout.fits", stamp, header=header, overwrite=True)
```

- **Script:** [`example_cutout_wcs_write.py`](published-examples/example_cutout_wcs_write.py)

---

## 2. Spectroscopy & 3D Datacubes

### SDSS MaNGA IFU Datacubes

SDSS-IV MaNGA (Mapping Nearby Galaxies at APO) packages integral field unit (IFU) spectroscopy as multi-extension FITS datacubes with flux, inverse variance, mask and wavelength HDUs. `read_hdus` reads several HDUs in one call through one file handle:

```python
import torchfits

flux, ivar, mask, wave = torchfits.read_hdus(
    "manga-7443-12703-LOGCUBE.fits.gz", hdus=["FLUX", "IVAR", "MASK", "WAVE"]
)
print(f"Datacube shape: {tuple(flux.shape)}")  # (4563, 74, 74): (wave, y, x)
```

The script also maps Hα at the galaxy's redshift.

- **Script:** [`example_manga_logcube.py`](published-examples/example_manga_logcube.py)
- **Synthetic spectral cube and Stokes hypercube:** [`example_cube.py`](published-examples/example_cube.py)

---

## 3. Astronomical Event Tables & Catalogs

### Chandra X-Ray Event Lists

High-energy instruments record individual photon events in binary tables. A `where=` filter is evaluated in the native reader, so only matching rows reach the Arrow table. The sample event list holds 483,964 events:

```python
import torchfits

# Filter Chandra X-ray events by energy band (e.g. hard X-ray band > 5 keV)
events = torchfits.table.read(
    "chandra_events.fits",
    hdu="EVENTS",
    columns=["time", "x", "y", "energy"],
    where="energy > 5000",
)
print(f"Selected {events.num_rows} hard X-ray photons.")  # 231793
```

- **Script:** [`example_table.py`](published-examples/example_table.py)
- **DuckDB & Polars Analytics:** [`example_table_recipes.py`](published-examples/example_table_recipes.py)

---

## 4. Multi-Exposure Coaddition & Image Stacking

Average repeated exposures of one field into a coadd with higher signal-to-noise. The five M13 sample frames are already aligned, so no registration is needed:

```python
import glob
import torch
import torchfits

# Stack multiple raw exposures (e.g. Messier 13 globular cluster frames)
frames = [
    torchfits.read_tensor(f, hdu=0).float()
    for f in sorted(glob.glob("m13_blue_*.fits"))
]
stacked_image = torch.stack(frames, dim=0).mean(dim=0)

torchfits.write("m13_coadd.fits", stacked_image, overwrite=True)
```

- **Script:** [`example_m13_stack.py`](published-examples/example_m13_stack.py)

---

## 5. Storage Optimization: Robust 16-Bit Quantization

When storage budgets or bandwidth require compressing 32-bit floating-point astronomical images and table columns into 16-bit integers (`BITPIX=16`, `TFORM=I`), standard global min-max scaling loses dynamic range to cosmic rays and noise spikes. `quantize="robust"` spreads the int16 codes over the 0.1–99.9 percentile range instead. Values outside that range are clipped to its ends, so keep the default float write when the brightest pixels matter:

```python
import torchfits

image_float = torchfits.read_tensor("raw_float.fits")

# Pack into 16-bit integer FITS with automatically calibrated BSCALE and BZERO
torchfits.write("packed_int16.fits", image_float, quantize="robust", overwrite=True)
```

- **Script:** [`example_quantize_int16.py`](published-examples/example_quantize_int16.py)

---

## 6. Complete Example Scripts Directory

### Image & Datacube Processing

| Script | Purpose & Key APIs |
|---|---|
| [`example_image.py`](published-examples/example_image.py) | Basic read and write round-trip for 2D images |
| [`example_image_cutouts.py`](published-examples/example_image_cutouts.py) | Bounding box cutouts with `read_subset`, `read_cutouts` and `FitsCutoutDataset` |
| [`example_cube.py`](published-examples/example_cube.py) | Synthetic 3D velocity cube and 4D Stokes hypercube: write, read and slice |
| [`example_image_mef.py`](published-examples/example_image_mef.py) | Multi-extension inspection and named HDU extraction |
| [`example_m13_stack.py`](published-examples/example_m13_stack.py) | Multi-frame exposure stacking and mean coaddition |
| [`example_mef_header.py`](published-examples/example_mef_header.py) | Listing the HDUs of a two-HDU file and reading a header (`open`, `read_shape`, `read_hdu_type`, `read_header`) |
| [`example_cutout_wcs_write.py`](published-examples/example_cutout_wcs_write.py) | Extracting sub-regions and updating `CRPIX` astrometry keywords |
| [`example_manga_logcube.py`](published-examples/example_manga_logcube.py) | SDSS MaNGA IFU datacubes (`FLUX`, `IVAR`, `MASK`, `WAVE`) and an Hα map at the galaxy's redshift |
| [`example_megacam_mef_cutouts.py`](published-examples/example_megacam_mef_cutouts.py) | Cutouts from the first three CCDs of a tile-compressed CFHT MegaCam MEF |
| [`example_quantize_int16.py`](published-examples/example_quantize_int16.py) | Robust 16-bit quantization for images and table columns, and the clipping it applies |
| [`example_fpack_compression.py`](published-examples/example_fpack_compression.py) | fpack-style tile compression: `tile_shape=`, `quantize_level=`, `quantize_method=`, `dither_seed=`, `int_to_float=`, and `torchfits compress -t/-q/--int-to-float` |
| [`example_identity_stress.py`](published-examples/example_identity_stress.py) | Asserts the same pixels and columns through several write/read paths: `write`/`write_tensor`/`HDUList`, tensor dicts, `scan` batch sizes, `where=` row counts, `uint16`, VLA + 2-d columns, `RICE_1` and `GZIP_1` |

### Tables & Catalogs

| Script | Purpose & Key APIs |
|---|---|
| [`example_table.py`](published-examples/example_table.py) | `table.read` (Arrow) with `where=`, `read_torch`, `open_table_reader`, `scan_torch`, `read_polars`, Chandra event filtering, and file mutations (append, update, insert, rename, drop) |
| [`example_polars.py`](published-examples/example_polars.py) | `read_polars` and out-of-core `scan_polars` streaming |
| [`example_table_recipes.py`](published-examples/example_table_recipes.py) | `table.read` with `where=` and column selection, a PyArrow `table.scanner`, a Polars LazyFrame aggregation, and a DuckDB SQL join of two FITS tables |
| [`example_table_streaming_write.py`](published-examples/example_table_streaming_write.py) | Streaming FITS table writes with `table.writer()` / `table.write(stream)`: Parquet → FITS out of core, filtered FITS → FITS, atomic failure |
| [`example_table_where_streaming.py`](published-examples/example_table_where_streaming.py) | Native `where=` filters: torch-free `table.read` / `scan`, `scan_torch(where=)`, and `FitsTableIterableDataset(where=)` with workers |
| [`example_tdim_cells.py`](published-examples/example_tdim_cells.py) | N-D table cells: writing `(N, d1, d2, ...)` columns with `TDIM`, reading them back with `shape_cells=True` |
| [`example_decode_errors.py`](published-examples/example_decode_errors.py) | Strict ASCII string decoding and the `encoding=` / `decode_errors=` opt-ins for legacy non-ASCII files |

### Open Images

Programs for [images that stay open](open-images.md). Each of them works at once, on
files that it makes itself, and with yours as arguments.

| Script | Purpose & Key APIs |
|---|---|
| [`open_images/look_at_a_file.py`](published-examples/open_images/look_at_a_file.py) | The HDUs of a file (`image.info`), a header, the shape and the type of an image, and a part of it |
| [`open_images/cutouts_for_a_catalog.py`](published-examples/open_images/cutouts_for_a_catalog.py) | From positions on the sky to a file with all cutouts and their rows of the catalog, from images that overlap |
| [`open_images/train.py`](published-examples/open_images/train.py) | Training on cutouts from many images with labels and masks, with several workers (`image.cutouts`) |
| [`open_images/whole_image.py`](published-examples/open_images/whole_image.py) | A network over a whole image, piece by piece, with an image and a table as results |
| [`open_images/jax_cutouts.py`](published-examples/open_images/jax_cutouts.py) | Aperture photometry on batches of cutouts in a compiled function of JAX |
| [`open_images/numpy_only.py`](published-examples/open_images/numpy_only.py) | Stacking the cutouts of thousands of faint objects with NumPy |
| [`open_images/many_cutouts_from_slow_storage.py`](published-examples/open_images/many_cutouts_from_slow_storage.py) | An index that stays, for images on a network or a slow disk (`save_index`, `explain`) |
| [`open_images/made_up_sky.py`](published-examples/open_images/made_up_sky.py) | The images that the others read, made with NumPy alone |

### Datasets & Streaming

| Script | Purpose & Key APIs |
|---|---|
| [`example_staged_cutouts.py`](published-examples/example_staged_cutouts.py) | `FitsStagedCutoutIterableDataset`: random cutouts streamed from mosaics with `open_subset_reader`, mixed across files, into a `DataLoader` (background prefetch and scratch staging apply to remote URLs; the demo uses local files) |
| [`example_streaming_cubes_spectra.py`](published-examples/example_streaming_cubes_spectra.py) | `FitsCubeIterableDataset` and `FitsSpectrumIterableDataset`: IFU cubes (one channel kept per cube) and multi-arm spectra, streamed one file at a time |
| [`example_lazy_table_dataset.py`](published-examples/example_lazy_table_dataset.py) | `FitsTableDataset(lazy=True)`: block-cached random access to a catalog that need not fit in memory, shuffled across `DataLoader` workers |

### Files on Servers

| Script | Purpose & Key APIs |
|---|---|
| [`example_archive_in_parts.py`](published-examples/example_archive_in_parts.py) | 32 galaxies from a Euclid mosaic of 1.5 GB and 1,000 redshifts from a DESI table of 22 GB, without a download of either: `table.read_torch(url, where=)`, `read_cutouts(url, ...)`, `row_slice=` |

### Machine Learning & Preprocessing

| Script | Purpose & Key APIs |
|---|---|
| [`example_ml_galaxyzoo_legacy.py`](published-examples/example_ml_galaxyzoo_legacy.py) | Galaxy Zoo 1 spiral/elliptical labels on Legacy Surveys grz cutouts: `FitsImageDataset`, a transform pipeline and one training epoch of a small CNN |
| [`example_ml_training_loop.py`](published-examples/example_ml_training_loop.py) | Raw FITS to a training step: band discovery, DQ masks, data-state contract, spectra/IFU/catalog loaders |
| [`example_megacam_cr_denoise.py`](published-examples/example_megacam_cr_denoise.py) | FITS-native Noise2Noise calibration, held-out dark test, and conservative science CR repair |
| [`example_megapipe_cutout_collage.py`](published-examples/example_megapipe_cutout_collage.py) | Cutouts from the CFHTLS Deep D1 MegaPipe g/r/i stacks (20347 × 21404 pixels each), a Lupton RGB collage, and cutout timings against `fitsio` and `astropy` |
| [`example_lupton_rgb_sdss.py`](published-examples/example_lupton_rgb_sdss.py) | Lupton asinh RGB synthesis from SDSS $g, r, i$ filter frames |
| [`example_rgb_sky.py`](published-examples/example_rgb_sky.py) | Auto RGB collage: Legacy Survey Virgo, JWST SMACS 0723, HST OPAL Jupiter |
| [`example_transforms.py`](published-examples/example_transforms.py) | Composite stretch and normalization pipelines (`Compose`) |
| [`example_time_series.py`](published-examples/example_time_series.py) | Synthetic transit light curve through a FITS table; `AsymmetricSigmaClip` removes the spikes and keeps the transit |
| [`example_custom_transform.py`](published-examples/example_custom_transform.py) | Implementing custom `FITSTransform` subclasses |
| [`example_make_loader_vs_dataloader.py`](published-examples/example_make_loader_vs_dataloader.py) | `make_loader` next to a plain `DataLoader` with `fits_collate_fn`: the same batches with shuffling off |
| [`bench_training_loop.py`](published-examples/bench_training_loop.py) | Training step fed by `make_loader(device=...)` vs a perfect in-memory loader: cutouts/ResNet-18, MEF tiles/U-Net, spectra/1-D CNN, catalog `where=`/MLP ([ML guide](examples-ml.md#gpu-never-idle)) |
| [`example_image_dataset.py`](published-examples/example_image_dataset.py) | Minimal `FitsImageDataset` + `make_loader` ([ML guide](examples-ml.md)) |
| [`example_data_catalogs.py`](published-examples/example_data_catalogs.py) | Table + cutout datasets ([ML guide](examples-ml.md)) |
| [`example_ml_survey_recipes.py`](published-examples/example_ml_survey_recipes.py) | Per-survey loaders on synthetic files laid out like HST, JWST, Euclid, Rubin, Legacy Surveys, SDSS and DESI products: `FitsMultiBandDataset` with `Band`/`Ext`, `FitsSpectrumDataset`, batched augmentation ([ML guide](examples-ml.md)) |

### Figure generators

| Script | Output |
|---|---|
| [`gallery_images.py`](published-examples/gallery_images.py) | image before/after PNGs |
| [`gallery_tables_lc.py`](published-examples/gallery_tables_lc.py) | light-curve / table plots |

### Out of gallery

These are published alongside the gallery but are not themselves part of the
image/table figure pipeline:

- [`desi_shaped_spectrum.py`](published-examples/desi_shaped_spectrum.py) — DESI-shaped multi-arm spectrum demo ([API data](api-data.md))
- [`cli/make_rgb_demo.py`](published-examples/cli/make_rgb_demo.py) — synthetic RGB collage for `torchfits convert --to png` ([`convert`](cli.md#convert))
- [`cli/imstat_imarith.sh`](published-examples/cli/imstat_imarith.sh) — `imstat`/`imarith`-style walk through nine `torchfits` CLI subcommands on the HorseHead sample
- [`test_examples.py`](published-examples/test_examples.py) — runs every Python example (`examples/*.py` and `examples/cli/*.py`; `tests/native/test_examples.py` runs those of `examples/open_images/` and checks what they print)
