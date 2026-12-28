"""astropy.io.fits. `section` decodes only the tiles that a cutout touches, one after the other."""

from astropy.io import fits


class Image:
    def __init__(self, path, hdu):
        self._file = fits.open(path, ignore_missing_end=True)  # part of an exposure is enough to read its first images
        self._section = self._file[hdu].section
        self.shape = self._file[hdu].shape

    def cutouts(self, corners, height, width, out):
        for (y, x), cutout in zip(corners.tolist(), out, strict=True):
            cutout[...] = self._section[y : y + height, x : x + width]


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
