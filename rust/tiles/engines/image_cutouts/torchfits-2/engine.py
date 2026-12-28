"""torchfits 2.0, which reads with bolide. One call reads all cutouts of a request."""

import torch
import torchfits
from torchfits import read_cutouts  # noqa: F401 - versions before 2.0 end here, because they do not have it

torch.set_num_threads(1)
torchfits.set_num_threads(1)


class Image:
    def __init__(self, path, hdu):
        self._reader = torchfits.open_subset_reader(path, hdu)
        self.shape = self._reader.shape

    def cutouts(self, corners, height, width, out):
        # torchfits wants x first
        self._reader.read_cutouts(corners[:, ::-1], (height, width), out=torch.from_numpy(out), threads=1)


def open(path, hdu, sidecar=None):
    return Image(path, hdu)
