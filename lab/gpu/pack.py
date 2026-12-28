"""Makes the folder that goes to the machine with the GPU. Everything in it is compiled, and the test data is inside.

    python gpu/pack.py [folder]

This needs NVRTC (see toolchain.py), gcc for x86 and aarch64, astropy, fitsio, and the survey files in $TORCHFITS_DATA.
"""

import os
import shutil
import sys
import warnings
from pathlib import Path

import cells
import numpy as np
import toolchain

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TORCHFITS_DATA", Path.home() / ".cache/torchfits/survey"))

# File, HDU, and the rows to take: whole tiles, a multiple of 100 rows, with some missing pixels in the first image.
SURVEYS = {
    "ps1": ("ps1/stk-r.fits", 1, 700, 1700),
    "cfht": ("cfht/806045p.part.fits.fz", 3, 0, 4600),
    "ls10": ("ls10/image-r.fits.fz", 1, 0, 3600),
    "des": ("des/r.fits.fz", 1, 4000, 5000),
}

README = """# torchfits on a GPU

Does it pay to decode survey images on the GPU? This measures it, on one GPU or a slice of one. It needs Python 3.10 or
later, NumPy and the NVIDIA driver, nothing else. If torch can be imported, it also trains a network of torch.

    python run.py --quick --out quick.json    # tries everything once, in half a minute. The numbers mean nothing
    python run.py                             # less than 15 minutes. Writes results.json after every measurement

At the end it prints a table: what was expected, and what was measured. The data are real tiles from Pan-STARRS, CFHT,
the Legacy Surveys and DES, with digests of the pixels that CFITSIO finds in them. Without a GPU it checks the CPU's
side, and stops with a message and exit code 3. If the driver is not on the library path, set TORCHFITS_LIBCUDA to the
path of its libcuda.so.1.
"""


def extract(name):
    """Part of a survey image as it is in the file: the streams of the tiles, and what is needed to understand them."""
    from astropy.io import fits

    path, hdu, first_row, last_row = SURVEYS[name]
    with fits.open(DATA / path, disable_image_compression=True) as file:
        header, table = file[hdu].header, file[hdu].data
        width, tile_w, tile_h = header["ZNAXIS1"], header["ZTILE1"], header["ZTILE2"]
        assert header["ZCMPTYPE"] in ("RICE_1", "RICE_ONE") and width % tile_w == 0
        options = {header[f"ZNAME{i}"]: header[f"ZVAL{i}"] for i in range(1, 9) if f"ZNAME{i}" in header}
        assert options.get("BLOCKSIZE", 32) == cells.BLOCK
        tiles = slice(first_row // tile_h * (width // tile_w), last_row // tile_h * (width // tile_w))
        streams = [np.array(s, "u1") for s in table["COMPRESSED_DATA"][tiles]]
        if header["ZBITPIX"] < 0:  # floats, quantised with one scale per tile
            scale, zero = table["ZSCALE"][tiles], table["ZZERO"][tiles]
            dithered = header["ZQUANTIZ"].startswith("SUBTRACTIVE_DITHER")
            flags = cells.HAS_BLANK + cells.DITHER * dithered + cells.EXACT_ZERO * header["ZQUANTIZ"].endswith("2")
            blank = -2147483647
        else:
            scale, zero = (np.full(len(streams), header.get(k, d)) for k, d in (("BSCALE", 1.0), ("BZERO", 0.0)))
            flags, blank = cells.HAS_BLANK * ("ZBLANK" in header), header.get("ZBLANK", 0)
    length = np.array([len(s) for s in streams])
    assert length.min() > 0, "a tile that is not compressed with Rice"
    numbers = [width, last_row - first_row, tile_w, tile_h, options.get("BYTEPIX", 4), blank, flags]
    return {
        "data": np.concatenate(streams),
        "offset": np.cumsum(length) - length,
        "length": length,
        "scale": np.array(scale, "f8"),
        "zero": np.array(zero, "f8"),
        "numbers": np.array([*numbers, header.get("ZDITHER0", 1) + tiles.start], "i8"),
    }


def answers(name, parts):
    """The pixels according to others: integers in the order of the tiles from astropy, floats from CFITSIO."""
    import fitsio
    from astropy.io.fits.hdu.compressed._codecs import Rice1

    path, hdu, first_row, last_row = SURVEYS[name]
    _, _, tile_w, tile_h, bytepix, *_ = map(int, parts["numbers"])
    codec = Rice1(blocksize=cells.BLOCK, bytepix=bytepix, tilesize=tile_w * tile_h)
    ends = parts["offset"] + parts["length"]
    integers = [np.asarray(codec.decode(parts["data"][a:b])) for a, b in zip(parts["offset"], ends)]
    return np.stack(integers).astype("i4"), fitsio.FITS(str(DATA / path))[hdu][first_row:last_row, :].astype("f4")


def main(folder):
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / "README.md").write_text(README)
    for file in ("run.py", "cuda.py", "cells.py"):
        shutil.copy(HERE / file, folder)
    ptx, machine_code = toolchain.compile_kernels("sm_90")
    (folder / "kernels-sm_90.cubin").write_bytes(machine_code)
    (folder / "kernels-sm_90.ptx").write_bytes(ptx)
    (folder / "kernels-any.ptx").write_bytes(toolchain.compile_kernels("compute_70")[0])
    for name in toolchain.CPU_BUILDS:
        shutil.copy(toolchain.cpu_library(name), folder)
    host = cells.Host(folder, cells.usable_libraries()[0])
    for name in SURVEYS:
        parts = extract(name)
        integers, floats = answers(name, parts)
        survey = cells.Survey(host, parts)
        assert not survey.n_damaged and np.array_equal(survey.pixels, integers), name
        assert np.array_equal(survey.strips(), floats, equal_nan=True), name
        np.savez(folder / f"{name}.npz", **parts, integers=cells.digest(integers), floats=cells.digest(floats))
        n = survey.n_tiles * -(-survey.tile_px // 128)
        print(f"{name}: {floats.shape} pixels, {n} cells of 128 pixels, {np.isnan(floats).sum()} missing pixels")
    size = sum(f.stat().st_size for f in folder.iterdir())
    print(f"{folder}: {size / 1e6:.1f} MB")
    assert size < 100e6


if __name__ == "__main__":
    warnings.filterwarnings("ignore", module="astropy")
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else toolchain.BUILD / "torchfits-gpu")
