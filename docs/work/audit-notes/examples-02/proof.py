"""Cutout center from example_megapipe_cutout_collage and the light-curve clip."""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
import importlib.util
import math
import os
import sys
import tempfile

import numpy as np


def load(name: str, filename: str):
    path = f"/tmp/torchfits-build/src/torchfits/cpp_src/{filename}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


load("torchfits._core", "_core.cpython-312-x86_64-linux-gnu.so")
load("torchfits._C", "_C.cpython-312-x86_64-linux-gnu.so")

import torch
import torchfits
from torchfits.transforms import AsymmetricSigmaClip


def example_index(coord: float) -> int:
    """example_megapipe_cutout_collage.py: int(coord - 1) at lines 79 and 127."""
    return int(coord - 1.0)


def containing_pixel(coord: float) -> int:
    """0-based index of the pixel that contains a SExtractor coordinate.

    SExtractor puts the center of the first pixel at (1.0, 1.0), so pixel i
    (0-based) is centered at i and covers [i - 0.5, i + 0.5).
    """
    return math.floor((coord - 1.0) + 0.5)


def stamp(x_image: float, y_image: float) -> None:
    size = 64
    half = size // 2
    cx, cy = example_index(x_image), example_index(y_image)
    ix, iy = containing_pixel(x_image), containing_pixel(y_image)
    x1, y1 = cx - half, cy - half
    x2, y2 = x1 + size, y1 + size
    image = torch.zeros(128, 128)
    image[iy, ix] = 1.0
    fd, path = tempfile.mkstemp(suffix=".fits")
    os.close(fd)
    try:
        torchfits.write(path, image, overwrite=True)
        cut = torchfits.read_subset(path, 0, x1, y1, x2, y2)
    finally:
        os.unlink(path)
    peak = divmod(int(cut.argmax()), cut.shape[1])
    print(
        f"X_IMAGE={x_image} Y_IMAGE={y_image} "
        f"example_center=({cx},{cy}) containing=({ix},{iy}) "
        f"box=({x1},{y1},{x2},{y2}) stamp={tuple(cut.shape)} "
        f"peak_offset={peak} center_pixel={float(cut[half, half])} "
        f"peak_value={float(cut[peak])}"
    )


print("megapipe")
stamp(51.2, 40.2)
stamp(51.6, 80.7)

print("lightcurve")
rng = np.random.default_rng(42)
n_points = 2400
time = np.linspace(0.0, 100.0, n_points)
flux = np.ones_like(time)
phase = (time / 5.0) % 1.0
transit = (phase < 0.02) | (phase > 0.98)
flux[transit] -= 0.02
flux = flux + rng.normal(0.0, 0.001, size=n_points)
spikes = rng.choice(n_points, size=10, replace=False)
flux[spikes] += rng.uniform(0.015, 0.03, size=10)
fd, path = tempfile.mkstemp(suffix=".fits")
os.close(fd)
try:
    torchfits.table.write(
        path,
        {
            "TIME": torch.from_numpy(time),
            "FLUX": torch.from_numpy(flux),
            "FLUX_ERR": torch.full((n_points,), 0.001),
        },
        header={"EXTNAME": "LIGHTCURVE", "PERIOD": 5.0, "OBJECT": "WASP-12b"},
        overwrite=True,
    )
    read_back = torchfits.table.read_torch(path, hdu=1)["FLUX"]
finally:
    os.unlink(path)
clean = AsymmetricSigmaClip(n_low=3.0, n_high=3.0, dim=(-1,))(read_back)
clipped = (clean != read_back).numpy()
print("planted_spikes", int(spikes.size), "transit_samples", int(transit.sum()))
print(
    "clipped",
    int(clipped.sum()),
    "clipped_transit",
    int((clipped & transit).sum()),
    "clipped_spikes",
    int(clipped[spikes].sum()),
    "clipped_neither",
    int((clipped & ~transit & ~np.isin(np.arange(n_points), spikes)).sum()),
)
print(
    "raw_transit_min",
    float(read_back.numpy()[transit].min()),
    "clean_min",
    float(clean.min()),
    "clean_max",
    float(clean.max()),
    "clean_transit_min",
    float(clean.numpy()[transit].min()),
)
