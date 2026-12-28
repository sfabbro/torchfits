# Machine Learning with FITS

Training deep learning models directly on astronomical FITS files with native PyTorch datasets, astronomical preprocessing transforms, and high-throughput multi-worker loaders.

For full API signatures, see the [Data Module Reference](api-data.md) and [Transforms Reference](api-transforms.md); to pick a dataset class, see [Choosing a Dataset](api-data.md#choosing-a-dataset).

---

## Case Study 1: Galaxy Morphology Classification (Galaxy Zoo + Legacy Survey) {#galaxy-zoo-morphology}

Train a convolutional neural network on real astronomical survey data: Galaxy Zoo 1 morphology labels matched with multi-band FITS cutouts from the DESI Legacy Imaging Surveys.

| Step | Source Data & Purpose |
|---|---|
| **Catalog Labels** | [Galaxy Zoo 1 DR table2](https://data.galaxyzoo.org/) (`RA`, `DEC`, `SPIRAL`, `ELLIPTICAL`, `UNCERTAIN`) |
| **Image Cutouts** | [DESI Legacy Survey `fits-cutout`](https://www.legacysurvey.org/viewer/fits-cutout) ($g, r, z$ bands, $64 \times 64$ pixels) |

```bash
# Fetch the Galaxy Zoo catalog (with the other example samples)
bash scripts/fetch_example_samples.sh
# Download up to GZ_N (default 200) Legacy Survey cutouts, then train
python examples/example_ml_galaxyzoo_legacy.py
```

The script trains for one epoch on the CPU (`num_workers=0`, batches of 16,
the pipeline below as the dataset's `transform=`). The snippets below show the
same pipeline set up for a GPU.

### 1. Preprocessing Pipeline & Dataset Setup

```python
import torch
import torchfits
from torchfits.data import FitsImageDataset, make_loader
from torchfits.transforms import (
    ArcsinhStretch,
    BackgroundSubtract,
    Compose,
    ZScaleNormalize,
)


# Compose also accepts plain callables: they are called as t(x), without
# mask= and without an inverse.
def nan_to_zero(x):
    return torch.nan_to_num(x, nan=0.0)


# 1. Define astronomical preprocessing pipeline
transform = Compose(
    [
        nan_to_zero,  # Replace NaN pixels with 0 before the sky estimate
        BackgroundSubtract(),  # Subtract the median sky (one value per image and band)
        ArcsinhStretch(a=0.1),  # Reveal faint spiral arm features
        ZScaleNormalize(),  # Map the zscale range [z1, z2] to [0, 1]
    ]
)

# 2. Build Dataset over downloaded survey cutouts
dataset = FitsImageDataset(
    file_paths,
    hdu=0,
    labels=target_labels,  # 1: spiral, 0: elliptical
)

# 3. Batches arrive on the GPU and are preprocessed there, per image and band
loader = make_loader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    device="cuda",
    device_transform=transform,
)
```

### 2. PyTorch Training Loop

```python
# Simple Convolutional Classifier for 64x64 galaxy stamps
class GalaxyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = torch.nn.Linear(64 * 4 * 4, 2)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


model = GalaxyClassifier().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

# Training epoch: images and labels are already on the GPU. The loader has
# num_workers=4, so iterate it under the __main__ guard (spawned workers
# re-import this module).
if __name__ == "__main__":
    model.train()
    for images, labels in loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
```

![Lupton RGB sample of Legacy Survey galaxy cutouts](assets/gallery/ml_gz_class_grid.png)

Images: DESI Legacy Imaging Surveys DR10 (legacysurvey.org) cutouts of Galaxy
Zoo 1 galaxies (Lintott et al. 2008, 2011). The script drops cutouts the
service returns blank (no survey coverage there).

Corresponding script: [`example_ml_galaxyzoo_legacy.py`](published-examples/example_ml_galaxyzoo_legacy.py).

---

## Case Study 2: Conservative MegaCam Denoising {#megacam-cosmic-ray-cleaning}

Train a compact U-Net on real CFHT MegaCam darks, test it on a separate dark exposure, and transfer it conservatively to science windows. The science path repairs only isolated sharp positive pixels, so it does not overwrite stars and galaxies with the blank-field prediction.

```bash
bash scripts/fetch_cfht_megacam_sample.sh
bash scripts/fetch_cfht_calib_frames.sh
python examples/example_megacam_cr_denoise.py \
  --mode dark \
  --compare-astroscrappy
```

The last dark exposure is held out as a test frame; the reports compare RMS,
CR-like suppression and source/background preservation, optionally against
Astro-SCRAPPY. How to read the figure, the limitations and the full
walkthrough: [Denoise Pipeline Case Study](denoise-pipeline.md).

Corresponding script: [`example_megacam_cr_denoise.py`](published-examples/example_megacam_cr_denoise.py).

---

## Case Study 3: Stamps of a Catalog {#catalog-stamps}

Train on 64 × 64 stamps around the objects of a catalog, in several bands, with their
weights and their mask. The files are those of a
[Legacy Surveys brick](https://www.legacysurvey.org/dr10/files/): one compressed image
per band, all on the same pixels, and the catalog `tractor.fits` (the names are
shortened here).

[`FitsCutoutDataset`](api-data.md#fitscutoutdataset) has the stamps of one image, and
PyTorch's `StackDataset` puts several datasets, and the labels, side by side:

```python
import numpy as np
import torch
from astropy.wcs import WCS
from torch.utils.data import StackDataset

import torchfits
from torchfits.data import FitsCutoutDataset, make_loader

SIZE = 64

# From RA and Dec to pixels, with astropy
catalog = torchfits.table.read(
    "tractor.fits", columns=["ra", "dec", "type"], where="flux_r > 1"
)
header = torchfits.read_header("image-r.fits.fz", 1, decompress=True)
x, y = WCS(header).world_to_pixel_values(
    catalog["ra"].to_numpy(), catalog["dec"].to_numpy()
)
corners = np.stack([x, y], axis=1).round().astype(int) - SIZE // 2


def stamps(name):
    boxes = [(f"{name}.fits.fz", 1, x, y, SIZE) for x, y in corners.tolist()]
    return FitsCutoutDataset(boxes, fill=0)  # 0 where a stamp leaves the image


is_star = np.array(catalog["type"].to_pylist()) == "PSF"
samples = StackDataset(
    g=stamps("image-g"),
    r=stamps("image-r"),
    z=stamps("image-z"),
    ivar_r=stamps("invvar-r"),
    maskbits=stamps("maskbits"),
    label=torch.from_numpy(is_star).float(),
)
loader = make_loader(samples, batch_size=256, shuffle=True, seed=0)

model = torch.nn.Sequential(
    torch.nn.Conv2d(3, 16, 5, stride=2),
    torch.nn.ReLU(),
    torch.nn.AdaptiveAvgPool2d(1),
    torch.nn.Flatten(),
    torch.nn.Linear(16, 1),
)
optimizer = torch.optim.AdamW(model.parameters())

if __name__ == "__main__":  # needed as soon as num_workers > 0
    for batch in loader:
        flux = torch.cat([batch[band] for band in "grz"], dim=1)  # (256, 3, 64, 64)
        good = (batch["maskbits"] == 0) & (batch["ivar_r"] > 0)  # (256, 1, 64, 64)
        logits = model(torch.asinh(10 * flux * good)).squeeze(1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, batch["label"]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

- **It reads in batches.** The loader asks for the samples of a whole batch, and the
  dataset cuts all stamps of one image in one call, on all threads. A `Dataset` of your
  own that calls `read_subset()` for one stamp at a time gives the same pixels, only
  more slowly.
- **Several workers rarely help here**, because one process already reads on all
  threads. Take `num_workers=1` or `2` to read ahead while a GPU computes. Any start
  method works.
- **Many mosaics:** give `FitsCutoutDataset` boxes of different files in one list. It
  is fastest when the stamps of a batch come from few files: shuffle the files, and
  the stamps inside of a group of files.

10,000 random objects with nine planes each (four bands, their weights and the mask),
shuffled, in batches of 256, from files in the page cache of a busy machine with 4
cores. All three give the same pixels:

| Objects per second | One process | 4 workers |
|---|---:|---:|
| This recipe | 2,000 to 8,000 | 2,000 to 10,000 |
| fitsio, one section at a time of files that stay open | 220 | 530 to 600 |
| astropy, `section` of files that stay open | 190 | 470 |

The lower numbers of the recipe are with `OMP_NUM_THREADS=1` and three times as many
busy programs as cores. With the threads that PyTorch starts by default it was down to
500 there: see the tip at the end of [Survey recipes](#survey-recipes).

For batches that come from many images at once, or for JAX, keep the images open with
`torchfits.open_image`: [Training on cutouts](training-on-cutouts.md) has a `Dataset`
for it, and [`train.py`](published-examples/open_images/train.py) a whole training.

### A mosaic of a whole field (CFHT MegaPipe) {#survey-mosaic-cutouts-cfht-megapipe}

[`example_megapipe_cutout_collage.py`](published-examples/example_megapipe_cutout_collage.py)
cuts stamps out of the CFHTLS D1 stacks: about 20,000 × 21,000 pixels of uncompressed
`float32`, 1.74 GB per band. It also times them on your machine.

```bash
bash scripts/fetch_cfht_megapipe_sample.sh
python examples/example_megapipe_cutout_collage.py
```

![MegaPipe multi-band cutout collage](assets/gallery/megapipe_cutout_collage.png)

Images: CFHTLS Deep D1 g, r, i stacks made by MegaPipe (Gwyn 2008) from CFHT
MegaCam data, served by the Canadian Astronomy Data Centre.

---

## Case Study 4: One Pipeline, Every Product {#ml-full-pipeline}

[`example_ml_training_loop.py`](published-examples/example_ml_training_loop.py) builds a small survey on disk — multi-band cutouts, 1D spectra, an IFU cube, a catalog — and trains a CNN on it. It is the shortest complete path from FITS files to a training step, and it exercises the mask, IVAR and data-state machinery end to end.

```bash
python examples/example_ml_training_loop.py
```

### 1. Build a multi-band dataset from extension names

```python
from torchfits.data import FitsImageDataset, discover_bands

for info in discover_bands("cutout_000.fits"):
    print(info.name, info.role, info.shape, info.zeropoint)
# G flux (32, 32) 26.0
# G_IVAR ivar (32, 32) None
# R flux (32, 32) 26.0
# ...
# Z_DQ mask (32, 32) None

dataset = FitsImageDataset.from_bands("cutout_*.fits", labels=labels)
dataset.band_zeropoints()  # {'G': 26.0, 'R': 26.0, 'Z': 26.0}
```

`from_bands` decodes a `*_DQ` bitfield into a validity mask: by default any
set bit is fatal, and `bad_bits=` restricts that to the bits you name (the
script's frames carry a benign bit 10 next to a fatal bit 2); see
[Masks](api-transforms.md#masks).

### 2. Preprocess with masks and IVAR intact

```python
from torchfits.transforms import Compose, MeshBackgroundSubtract, SigmaNormalize

pipeline = Compose(
    [
        MeshBackgroundSubtract(mesh=(4, 4), weighted=True),  # tiled sky (SExtractor)
        SigmaNormalize(stat="mad"),  # unit sky noise, zero-preserving
    ]
)

payload, label = dataset[0]  # {'flux', 'ivar', 'mask'}
processed = pipeline(payload)
```

`SigmaNormalize` divides by the robust per-channel dispersion *without*
subtracting an offset, so band ratios survive; the companion `mask` and `ivar`
travel with the flux through every transform, and `ArcsinhStretch(...,
propagate_ivar=True)` keeps `ivar` consistent by the delta method.

### 3. Already-normalized data is not normalized twice

Survey spectra frequently arrive continuum-normalized. Declare that and the
normalizers refuse to redo the reduction instead of discarding the common flux
scale:

```python
from torchfits.transforms import DataState, DataStateError, Payload, SigmaNormalize

try:
    SigmaNormalize()(Payload(flux=flux, state=DataState.CONTINUUM_NORMALIZED))
except DataStateError as exc:
    print(exc)
    # SigmaNormalize expects state [normalized, physical, stored], but the
    # payload declares 'continuum_normalized'. ...
```

The same contract stops `FITSHeaderScale` from applying BSCALE/BZERO a second
time to data the reader already calibrated, and the state follows the payload
through a `Compose` pipeline.

### 4. Spectra, IFU cubes and catalogs share the loader contract

```python
from torchfits.data import (
    FitsCubeDataset,
    FitsSpectrumDataset,
    FitsTableIterableDataset,
    make_loader,
)

spectra = FitsSpectrumDataset(
    "spec_*.fits",
    hdu=1,
    column="FLUX",
    ivar_column="IVAR",
    mask_column="DQ",
    mask_is_dq=True,
    wavelength_column="WAVE",
    labels=labels,
)
# {'flux', 'ivar', 'mask', 'wavelength'} — parallel arrays, no resampling needed

cube = FitsCubeDataset("ifu_cube.fits", spectral_slice=(8, 16))  # spectral window

# Contiguous row ranges: every row is seen exactly once per epoch.
for chunk in FitsTableIterableDataset(
    "catalog.fits", hdu=1, batch_size=16, rank=rank, world_size=world, as_batches=True
):
    ...

loader = make_loader(spectra, batch_size=4)
```

### 5. The mask reaches the loss

```python
from torchfits.transforms import apply_mask

# Flagged pixels are filled, not fed to the model as real zero-flux data; the
# heavy-tailed range is clamped so a bright source cannot dominate layer one.
x = apply_mask(payload["flux"], payload["mask"], fill=0.0).clamp(-5.0, 25.0)
```

---

## DataLoader Best Practices: `make_loader` vs `DataLoader`

`torchfits.data.make_loader` is a tuned factory that wraps PyTorch's native `DataLoader` with astronomical defaults:

```python
from torchfits.data import FitsImageDataset, make_loader

dataset = FitsImageDataset("data/survey/*.fits", hdu=0)

# Tuned high-throughput loader
loader = make_loader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,
    persistent_workers=True,  # keep workers (and their warm read plans) across epochs
    seed=0,  # reproducible shuffle and worker seeds
    device="cuda",  # pinned host batches, copied one step ahead on a side stream
)
```

| Feature | Standard `torch.utils.data.DataLoader` | `torchfits.data.make_loader` |
|---|---|---|
| **Multi-worker FITS Collation** | Requires custom `collate_fn` | Built-in `fits_collate_fn` handles tensors, payload dicts and `Payload` |
| **Variable-shape spectra / cutouts** | Custom padding `collate_fn` | `pad=True` (validity mask) or `bucket_by=` |
| **Memory Pinning** | `pin_memory=False` by default | Pinned automatically with `device="cuda"` |
| **Host-to-device overlap** | Manual CUDA stream code | `device=` (copy stream + events), `device_transform=` on the copy |

---

## Is the GPU Waiting for Data? {#gpu-never-idle}

[`bench_training_loop.py`](published-examples/bench_training_loop.py) times a
training step fed by a *perfect* loader (the same batches pre-placed in device
memory) against the same step fed by `make_loader(..., device=...)` from a warm
local cache, for four reference workloads: ResNet-18 on 3-band cutouts, a U-Net
on tiles cut from multi-extension CCD frames, a 1-D CNN on spectra with
inverse variance and masks, and an MLP on catalog rows selected with `where=`.
A ratio of 1.00 means the loader never makes the model wait.

```bash
python examples/bench_training_loop.py                        # CPU-sized run
python examples/bench_training_loop.py --device cuda --num-workers 8 --json gpu.json
python examples/bench_training_loop.py --workload spectra --profile
```

`--profile` adds a single-process breakdown of one loader batch (file reads,
collation, host-to-device copy, device transform), which tells you how many
workers a workload needs: one worker delivers a batch every
`read + collate` milliseconds, so the step time divided by that is the
minimum `num_workers`. On a CPU the model and the workers share the same
cores, so the ratio there mostly measures that contention; the GPU runs are
the ones that matter.

Two habits keep the ratio at 1: apply normalisation as a batched
`device_transform=` on the GPU rather than a per-sample `transform=`, and give
an in-memory catalog (`FitsTableDataset`) `num_workers=0`, since its batches
are gathered per column in about 0.1 ms and a worker process only adds a
transfer.

## Survey recipes {#survey-recipes}

One recipe per archive: the `Band` spec that assembles its science,
uncertainty and quality planes with
[`FitsMultiBandDataset`](api-data.md#fitsmultibanddataset) (or
`FitsSpectrumDataset` for spectra), and a batched
[augmentation](api-transforms.md#augmentation) pipeline applied to each batch
after loading. [`example_ml_survey_recipes.py`](published-examples/example_ml_survey_recipes.py)
runs all of them on small synthetic files laid out like each archive's
products (no network), checks the payloads and prints the loader throughput.

```python
from torch.utils.data import ConcatDataset

from torchfits.data import Band, Ext, FitsMultiBandDataset
from torchfits.transforms import Compose, RandomDihedral, RobustNormalize

# HST _flt.fits: SCI/ERR/DQ per chip, chips told apart by EXTVER; each chip
# is its own sample, so build one dataset per chip and concatenate them.
# DQ 4 = bad detector pixel, 16 = hot, 256 = saturated: bits 2, 4, 8.
hst = ConcatDataset(
    [
        FitsMultiBandDataset(
            "hst/*_flt.fits",
            [
                Band(
                    "F814W",
                    sci=("SCI", v),
                    sigma=("ERR", v),
                    dq=("DQ", v),
                    bad_bits=[2, 4, 8],
                )
            ],
        )
        for v in (1, 2)
    ]
)

# JWST _cal.fits, one file per filter: SCI/ERR/DQ, DQ bit 0 is DO_NOT_USE.
jwst = [
    Band(f, sci="SCI", sigma="ERR", dq="DQ", file=f, bad_bits=[0])
    for f in ("F115W", "F200W", "F444W")
]

# Euclid MER: BGSUB mosaic, RMS and FLAG maps are separate files per band.
euclid = [
    Band(
        b,
        sci=Ext(0, file=f"{b}-BGSUB-MOSAIC"),
        sigma=Ext(0, file=f"{b}-MOSAIC-RMS"),
        dq=Ext(0, file=f"{b}-MOSAIC-FLAG"),
    )
    for b in ("VIS", "NIR_Y", "NIR_J", "NIR_H")
]

# Rubin visit image: IMAGE / MASK / VARIANCE; mask planes are named in the
# MASK header's MP_* keys (MP_BAD = 0, MP_SAT = 1, MP_CR = 3, MP_NO_DATA = 8).
rubin = [Band("i", sci="IMAGE", variance="VARIANCE", dq="MASK", bad_bits=[0, 1, 3, 8])]

# Legacy Survey bricks: tile-compressed image-<band> / invvar-<band> files.
legacy = [
    Band(b, sci=Ext(1, file=f"image-{b}"), ivar=Ext(1, file=f"invvar-{b}"))
    for b in "grz"
]

augment = Compose([RandomDihedral(), RobustNormalize()])  # batched, after loading
```

A sample is a path for one multi-extension file (HST, JWST with one filter,
Rubin) or a `{key: path}` mapping when the planes are spread over files (the
`file=` keys above). Spectra use `FitsSpectrumDataset`:

```python
from torchfits.data import FitsSpectrumDataset

# SDSS spec-PLATE-MJD-FIBER.fits: COADD table; and_mask is a bitfield.
sdss = FitsSpectrumDataset(
    "spectra/spec-*.fits",
    hdu=1,
    column="flux",
    ivar_column="ivar",
    mask_column="and_mask",
    wavelength_column="loglam",
    mask_is_dq=True,
)  # make_loader(sdss, pad=True): spectra differ in length

# DESI coadd: B/R/Z _FLUX/_IVAR/_MASK rows per target, one shared _WAVELENGTH.
desi_target_7 = FitsSpectrumDataset(
    ["coadd-main-dark-10032.fits"],
    hdu=["B_FLUX", "R_FLUX", "Z_FLUX"],
    ivar_hdu=["B_IVAR", "R_IVAR", "Z_IVAR"],
    mask_hdu=["B_MASK", "R_MASK", "Z_MASK"],
    wavelength_hdu=["B_WAVELENGTH", "R_WAVELENGTH", "Z_WAVELENGTH"],
    mask_is_dq=True,
    row=7,
    layout="concat",
)  # one per target row, combined with ConcatDataset
```

Loader throughput the script measured for its 32 synthetic samples (64 × 64
cutouts; one process, `num_workers=0`, `OMP_NUM_THREADS=1`, warm page cache, the
augmentation pipeline included; a shared 4-core CPU, so treat it as an order of
magnitude and run the script on your machine):

| Recipe | Files per sample | Planes per sample | Samples/s |
|---|---:|---:|---:|
| HST `_flt` (one chip) | 1 | 3 | ~2,000 |
| JWST `_cal`, 3 filters | 3 | 9 | ~1,000 |
| Euclid MER, 4 bands | 12 | 12 | ~700 |
| Rubin visit image, rebinned 2 × 2 | 1 | 3 | ~2,200 |
| Legacy Survey, `grz`, tile-compressed | 6 | 6 | ~800 |
| SDSS `spec` (≈ 4,000 pixels) | 1 | 4 columns | ~2,700 |
| DESI coadd, B+R+Z (≈ 8,000 pixels) | 1 | 12 | ~1,000 |

Per-sample cost grows with the number of files opened: spread a sample over
fewer files (or stage a [decoded cache](api-remote.md#decoded-cache-layouts))
and use DataLoader workers when a sample needs many.

!!! tip "Slow on a busy machine?"
    PyTorch computes with as many threads as there are CPUs, and its threads wait for
    each other. When other programs use these CPUs too, small transforms can take 20
    times as long as with `OMP_NUM_THREADS=1`. Try that first when a loader is slow on
    a shared node.

## Related Example Scripts

| Script | Topic |
|---|---|
| [`example_ml_galaxyzoo_legacy.py`](published-examples/example_ml_galaxyzoo_legacy.py) | End-to-end Galaxy Zoo 1 CNN morphology classification |
| [`example_ml_training_loop.py`](published-examples/example_ml_training_loop.py) | Raw FITS to a training step: band discovery, DQ masks, the data-state contract, and spectra/IFU/catalog loaders |
| [`example_megacam_cr_denoise.py`](published-examples/example_megacam_cr_denoise.py) | FITS-native Noise2Noise calibration, held-out dark test, and conservative science CR repair |
| [`example_megapipe_cutout_collage.py`](published-examples/example_megapipe_cutout_collage.py) | Cutouts from the CFHTLS Deep D1 MegaPipe stacks and a Lupton RGB collage |
| [`example_image_dataset.py`](published-examples/example_image_dataset.py) | Minimal `FitsImageDataset` + `make_loader` pipeline |
| [`example_data_catalogs.py`](published-examples/example_data_catalogs.py) | Tabular catalog and cutout dataset integration |
| [`example_custom_transform.py`](published-examples/example_custom_transform.py) | Writing custom `FITSTransform` subclasses and using them in a dataset |
| [`example_make_loader_vs_dataloader.py`](published-examples/example_make_loader_vs_dataloader.py) | `make_loader` next to a plain `DataLoader` with `fits_collate_fn`: the same batches with shuffling off |
| [`example_ml_survey_recipes.py`](published-examples/example_ml_survey_recipes.py) | Per-survey recipes (HST, JWST, Euclid, Rubin, Legacy Survey, SDSS, DESI) on synthetic files with each archive's HDU layout, with measured loader throughput |
| [`bench_training_loop.py`](published-examples/bench_training_loop.py) | "GPU never idle": training step with `make_loader(device=...)` vs a perfect in-memory loader on four reference workloads |
