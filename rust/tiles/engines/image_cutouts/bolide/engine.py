"""bolide itself, with an index that was saved before. So no tile has to be decoded from its start."""

import bolide


class Image:
    def __init__(self, path, hdu, index):
        self._image = torchfits.open_image(path, hdu, index=index)
        self.shape = self._image.shape

    def cutouts(self, corners, height, width, out):
        self._image.cutouts(corners, height, width, out=out, dtype="float32")


def prepare(path, hdu, sidecar):
    torchfits.open_image(path, hdu).save_index(sidecar)


def open(path, hdu, sidecar=None):
    return Image(path, hdu, sidecar)
