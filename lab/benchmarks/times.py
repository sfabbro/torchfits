"""Time torchfits and other readers in different situations. docs/performance.md and rust/docs/index-format.md have the
tables.

    flock /tmp/bolide-timing.lock python lab/benchmarks/times.py

This takes some minutes and needs the test images. The races of the gate are more careful, but they do not tell the
first cutout from a later one, or a cold file from a warm one.
"""

import functools
import importlib.util
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

import torchfits
from gate import corpus

READERS = Path(__file__).resolve().parents[2] / "rust/tiles/engines/image_cutouts"
SIDE, MANY = 64, 2000
# A file of the corpus, its HDU, and whether a copy without compression takes its place.
IMAGES = {
    "Pan-STARRS": ("PS1", 1, False),
    "MegaCam": ("CFHT", 3, False),
    "Legacy Survey": ("LS10", 1, False),
    "DES": ("DES", 1, False),
    "ZTF": ("ZTF", 1, False),
    "mask": ("LS10-maskbits", 1, False),
    "DES, not compressed": ("DES", 1, True),
}


def ways_to_open(path, hdu, index):
    """The readers of the gate, which call every library as well as it allows. torchfits is there twice."""
    ways = {}
    for folder in sorted(READERS.iterdir()):
        spec = importlib.util.spec_from_file_location(folder.name, folder / "engine.py")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except ImportError:
            continue
        ways[folder.name] = functools.partial(module.open, path, hdu)
        if folder.name == "open-image":
            ways["torchfits, saved index"] = functools.partial(module.open, path, hdu, index)
    return ways


def medians(ways, prepare, work, rounds=5, seconds=0.4):
    """The median time of `work(way, prepare(way))` for each way, without the time of `prepare`.

    They take turns, because other work on the machine comes and goes.
    """
    times = {name: [] for name in ways}
    for _ in range(rounds):
        for name, way in ways.items():
            work(way, prepare(way))  # this one has to bring back what the others have pushed out of the caches
            end = time.perf_counter() + seconds
            while time.perf_counter() < end:
                request = prepare(way)
                start = time.perf_counter()
                work(way, request)
                times[name].append(time.perf_counter() - start)
    return {name: statistics.median(some) for name, some in times.items()}


def time_image(path, hdu, index, rng):
    """{(what, unit): {way: seconds}} for one image."""
    image = torchfits.open_image(path, hdu)
    image.save_index(index)
    height, width = image.shape
    out, whole = np.empty((MANY, SIDE, SIDE), "f4"), np.empty((1, height, width), "f4")
    del image  # the page cache keeps a file as long as somebody has mapped it
    ways, times = ways_to_open(path, hdu, index), {}

    def places(n):
        return np.stack([rng.integers(0, size - SIDE + 1, n) for size in (height, width)], axis=1)

    def places_on_disk(n):
        for file in path, index:
            with open(file, "rb") as file:
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return places(n)

    def read(image, corners):
        image.cutouts(corners, SIDE, SIDE, out[: len(corners)])

    def visit(way, corners):
        read(way(), corners)

    times["a cutout from a closed file", "ms"] = medians(ways, lambda way: places(1), visit)
    times["the same from a cold disk", "ms"] = medians(ways, lambda way: places_on_disk(1), visit)
    times["100 cutouts from a cold disk", "ms"] = medians(ways, lambda way: places_on_disk(100), visit, rounds=2)
    times["a whole image", "ms"] = medians(
        ways,
        lambda way: np.zeros((1, 2), "i8"),
        lambda way, corner: way().cutouts(corner, height, width, whole),
        rounds=2,
    )
    times["opening an image", "µs"] = medians(ways, lambda way: None, lambda way, _: way())
    times["the first cutout after that", "µs"] = medians(
        ways, lambda way: (way(), places(1)), lambda way, request: read(*request)
    )
    images = {name: way() for name, way in ways.items()}
    ours = {name: image for name, image in images.items() if name.startswith("torchfits")}
    for image in ours.values():
        for _ in range(3):  # until it knows all tiles and has the image in memory
            read(image, places(MANY))
    times["a later one", "µs"] = medians(images, lambda image: places(1), read)
    in_calls = medians(ours, lambda image: places(MANY), read)
    times[f"one of {MANY:,} in a call", "µs"] = {name: seconds / MANY for name, seconds in in_calls.items()}
    return times


def main():
    rng, found = np.random.default_rng(), {}
    names = sorted({file for file, _, _ in IMAGES.values()})
    if not all(file.is_here for file in corpus.files(names)):
        sys.exit(f"`python -m gate corpus fetch {' '.join(names)}` gets the images")
    with tempfile.TemporaryDirectory(dir=corpus.folder()) as folder:  # on the disk of the images, unlike /tmp
        for name, (file, hdu, is_plain) in IMAGES.items():
            (path,) = [str(file.local) for file in corpus.files([file])]
            if is_plain:
                image, path = torchfits.open_image(path, hdu, framework="numpy"), f"{folder}/plain.fits"
                fits.PrimaryHDU(image.cutouts([[0, 0]], *image.shape)[0]).writeto(path)
                hdu = 0
            for what, times in time_image(path, hdu, f"{folder}/index", rng).items():
                found.setdefault(what, {})[name] = times
    for (what, unit), images in found.items():
        print(f"\n| {what}, {unit} | {' | '.join(images)} |\n| --- |{' --- |' * len(images)}")
        for way in next(iter(images.values())):
            values = [times[way] * {"µs": 1e6, "ms": 1e3}[unit] for times in images.values()]
            print(f"| {way} | {' | '.join(f'{value:,.0f}' if value >= 10 else f'{value:.2g}' for value in values)} |")


if __name__ == "__main__":
    main()
