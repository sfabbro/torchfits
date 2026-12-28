"""rustfits, a FITS reader written in Rust. It decodes with one thread."""

import os

import numpy as np
import rustfits


class Image:
    def __init__(self, path, hdu):
        self._file = rustfits.FITS(path)
        self._image = self._file[hdu]
        self.shape = tuple(self._image.shape)
        if isinstance(self._image, rustfits.CompressedImageHDU):
            # For scattered reads the documentation advises a cache as large as the compressed data.
            self._image.set_tile_cache_size(max(self._image.tile_cache_size, os.path.getsize(path)))
        header = self._image.header
        blank = header.get("BLANK") if self._image.bitpix > 0 else None
        # Slices have no option for missing pixels, unlike `read`, so look for the value that BLANK is scaled to.
        self._missing = None if blank is None else blank * header.get("BSCALE", 1) + header.get("BZERO", 0)

    def cutouts(self, corners, height, width, out):
        for (y, x), cutout in zip(corners.tolist(), out, strict=True):
            pixels = self._image[y : y + height, x : x + width]
            cutout[...] = pixels
            if self._missing is not None:
                cutout[pixels == self._missing] = np.nan


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
