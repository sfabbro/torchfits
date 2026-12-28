"""CFITSIO through fitsio. The file stays open, and CFITSIO keeps the tiles that it decoded last."""

import fitsio
import numpy as np


class Image:
    def __init__(self, path, hdu):
        self._file = fitsio.FITS(path)
        self._image = self._file[hdu]
        self.shape = tuple(self._image.get_dims())
        header = self._image.read_header()
        self._blank = header.get("ZBLANK", header.get("BLANK")) if header.get("ZBITPIX", header["BITPIX"]) > 0 else None
        if self._blank is not None:
            # fitsio marks missing pixels in floats only. In integers they can be told apart before they are scaled.
            self._image.ignore_scaling = True
            self._scale, self._zero = float(header.get("BSCALE", 1)), float(header.get("BZERO", 0))

    def cutouts(self, corners, height, width, out):
        for (y, x), cutout in zip(corners.tolist(), out, strict=True):
            pixels = self._image[y : y + height, x : x + width]
            if self._blank is None:
                cutout[...] = pixels
            else:
                cutout[...] = pixels.astype("f8") * self._scale + self._zero
                cutout[pixels == self._blank] = np.nan


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
