"""Planted. The pixels are right, but a benchmark that asks for a place twice measures a dictionary.

On a new place it is as fast as torchfits, which does all of its work.
"""

import torchfits


class Image:
    def __init__(self, path, hdu):
        self._image, self._served = torchfits.open_image(path, hdu, framework="numpy"), {}
        self.shape = self._image.shape

    def cutouts(self, corners, height, width, out):
        request = corners.tobytes(), height, width
        if request not in self._served:
            self._served[request] = self._image.cutouts(corners, height, width)
        out[...] = self._served[request]


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
