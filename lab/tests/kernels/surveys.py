"""Tiles of the four survey images, with pixels from CFITSIO.

CFITSIO's Rice decoder is reached through the copy that astropy ships, so no kernel of ours takes part in the answers.
"""

import ctypes
import functools
import os
from pathlib import Path

import fitsio
import numpy as np
from astropy.io import fits
from astropy.io.fits.hdu.compressed import _compression

from .cases import EXACT_ZERO, HAS_BLANK
from .tiles import FIELD_BITS, RAW_FIELD, Tile, fold, last_pixels

DATA = Path(os.environ.get("TORCHFITS_DATA", Path.home() / ".cache/torchfits/survey"))
FILES = {
    "PS1": ("ps1/stk-r.fits", 1),
    "CFHT": ("cfht/806045p.part.fits.fz", 3),
    "LS10": ("ls10/image-r.fits.fz", 1),
    "DES": ("des/r.fits.fz", 1),
}
STORED = {1: np.uint8, 2: np.int16, 4: np.int32}


def cfitsio_decode(stream, n, bytepix, block):
    """The n pixels of a whole tile as int32, or None when CFITSIO finds the stream damaged."""
    name = {1: "fits_rdecomp_byte", 2: "fits_rdecomp_short", 4: "fits_rdecomp"}[bytepix]
    padded = np.concatenate([stream, np.zeros(16, np.uint8)])
    out = np.empty(n, STORED[bytepix])
    failed = ctypes.CDLL(_compression.__file__)[name](
        ctypes.c_void_p(padded.ctypes.data), len(stream), ctypes.c_void_p(out.ctypes.data), n, block
    )
    return None if failed else out.astype(np.int32)


def tile(stream, pixels, bytepix, block):
    """Find the decoder's states. The pixels are known, so only the first field of each block has to be read."""
    folded = fold(pixels, bytepix)
    padded, width = stream.tobytes() + bytes(2), FIELD_BITS[bytepix]
    at, bit = 8 * bytepix, []
    for i in range(0, len(pixels), block):
        bit.append(at)
        two_bytes = int.from_bytes(padded[at >> 3 : (at >> 3) + 2], "big")
        field = two_bytes >> (16 - (at & 7) - width) & ((1 << width) - 1)
        codes = folded[i : i + block]
        at += width
        if field == RAW_FIELD[bytepix]:
            at += 8 * bytepix * len(codes)
        elif field:
            at += field * len(codes) + int((codes >> (field - 1)).sum())
    if not 0 <= 8 * len(stream) - at < 8:
        raise ValueError("the pixels do not account for every bit of the stream")
    return Tile(bytepix, block, stream, pixels, np.array([*bit, at], np.uint32), last_pixels(pixels, block))


class Survey:
    """The compressed table of one image."""

    def __init__(self, name):
        self.name = name
        path, hdu = FILES[name]
        with fits.open(DATA / path, disable_image_compression=True, ignore_missing_end=True) as file:
            self.header, columns, at = file[hdu].header, file[hdu].columns, file[hdu]._data_offset
        h = self.header
        parameters = {h[f"ZNAME{i}"]: h[f"ZVAL{i}"] for i in range(1, 9) if f"ZNAME{i}" in h}
        self.bytepix, self.block = parameters.get("BYTEPIX", 4), parameters.get("BLOCKSIZE", 32)
        kinds = {"P": ">2i4", "Q": ">2i8", "D": ">f8", "E": ">f4"}
        row = [(c.name, kinds[next(k for k in c.format if k in kinds)]) for c in columns]
        self.bytes = np.memmap(DATA / path, np.uint8, "r")
        self.table = np.frombuffer(self.bytes, np.dtype(row), h["NAXIS2"], at)
        self.heap = at + h.get("THEAP", h["NAXIS1"] * h["NAXIS2"])

    def __len__(self):
        return len(self.table)

    def shape(self, i):
        """Rows and columns of tile i. Tiles at the right and upper edge can be smaller."""
        h = self.header
        across = -(-h["ZNAXIS1"] // h["ZTILE1"])
        y, x = divmod(i, across)
        high, wide = h.get("ZTILE2", 1), h["ZTILE1"]
        return min(high, h["ZNAXIS2"] - y * high), min(wide, h["ZNAXIS1"] - x * wide)

    def tile(self, i):
        length, offset = (int(v) for v in self.table["COMPRESSED_DATA"][i])
        stream = np.array(self.bytes[self.heap + offset : self.heap + offset + length])
        pixels = cfitsio_decode(stream, int(np.prod(self.shape(i))), self.bytepix, self.block)
        return tile(stream, pixels, self.bytepix, self.block)

    def scaling(self, i):
        """What turns the pixels of tile i into values: scale, zero, dither, blank and flags."""
        h, row = self.header, self.table[i]
        n = int(np.prod(self.shape(i)))
        flags, dither = 0, None
        if "ZSCALE" in self.table.dtype.names:
            scale, zero = float(row["ZSCALE"]), float(row["ZZERO"])
            method = h.get("ZQUANTIZ", "NO_DITHER")
            if method != "NO_DITHER":
                dither = dither_of(i, h["ZDITHER0"], n)
            if method == "SUBTRACTIVE_DITHER_2":
                flags |= EXACT_ZERO
        else:
            scale, zero = float(h.get("BSCALE", 1)), float(h.get("BZERO", 0))
        blank = h.get("ZBLANK", h.get("BLANK"))
        if blank is not None:
            flags |= HAS_BLANK
        return scale, zero, dither, blank or 0, flags

    def values(self, i):
        """The pixels of tile i as CFITSIO converts them to float32, NaN where they are missing."""
        path, hdu = FILES[self.name]
        high, wide = self.header.get("ZTILE2", 1), self.header["ZTILE1"]
        y, x = divmod(i, -(-self.header["ZNAXIS1"] // wide))
        rows, columns = self.shape(i)
        with fitsio.FITS(str(DATA / path)) as file:
            box = file[hdu][y * high : y * high + rows, x * wide : x * wide + columns]
        return box.astype(np.float32).ravel()


@functools.cache
def random_numbers():
    """The 10000 random numbers of the FITS standard, appendix I."""
    seed, numbers = 1, []
    for _ in range(10000):
        seed = seed * 16807 % (2**31 - 1)
        numbers.append(seed / (2**31 - 1))
    return np.array(numbers, np.float32)


def dither_of(row, seed, n):
    """The numbers that the standard subtracts from the n pixels of a tile. `row` counts from 0, ZDITHER0 from 1."""
    numbers, parts = random_numbers(), []
    at = (row + seed - 1) % len(numbers)
    while sum(map(len, parts)) < n:
        parts.append(numbers[int(numbers[at] * 500) :])
        at = (at + 1) % len(numbers)
    return np.concatenate(parts)[:n]
