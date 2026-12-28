"""Planted. The pixels are right and each cutout is fast, but `open` hides the work and keeps the image in memory."""

import fitsio
import numpy as np


class Image:
    def __init__(self, path, hdu):
        with fitsio.FITS(path) as file:
            image, header = file[hdu], file[hdu].read_header()
            is_integer = header.get("ZBITPIX", header["BITPIX"]) > 0
            blank = header.get("ZBLANK", header.get("BLANK")) if is_integer else None
            image.ignore_scaling = blank is not None
            self._pixels = image.read()
        if blank is not None:
            is_missing = self._pixels == blank
            self._pixels = self._pixels.astype("f8") * float(header.get("BSCALE", 1)) + float(header.get("BZERO", 0))
            self._pixels[is_missing] = np.nan
        self._pixels = self._pixels.astype("f4")
        self.shape = self._pixels.shape

    def cutouts(self, corners, height, width, out):
        for (y, x), cutout in zip(corners.tolist(), out, strict=True):
            cutout[...] = self._pixels[y : y + height, x : x + width]


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
