"""torchfits. Its subset reader keeps the file open and copies each cutout into a new tensor."""

import torch
import torchfits

torch.set_num_threads(1)
torchfits.set_num_threads(1)


class Image:
    def __init__(self, path, hdu):
        self._reader = torchfits.open_subset_reader(path, hdu)
        self.shape = self._reader.shape

    def cutouts(self, corners, height, width, out):
        for (y, x), cutout in zip(corners.tolist(), out, strict=True):
            cutout[...] = self._reader.read_subset(x, y, x + width, y + height).numpy()


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
