"""
Example: extract image cutouts with read_subset, many of one size with
read_cutouts, and FitsCutoutDataset for a list of boxes.
"""

import os
import tempfile

import numpy as np
import torch

import torchfits


def _create_test_file(path: str) -> None:
    data = np.arange(1024, dtype=np.float32).reshape(32, 32)
    torchfits.write(
        path,
        data,
        header={
            "CRPIX1": 16.0,
            "CRPIX2": 16.0,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CRVAL1": 202.5,
            "CRVAL2": 47.5,
            "CDELT1": -0.001,
            "CDELT2": 0.001,
        },
        overwrite=True,
    )


def main() -> None:
    with tempfile.NamedTemporaryFile(suffix=".fits", delete=False) as fh:
        path = fh.name

    try:
        _create_test_file(path)

        # read_subset: 0-based pixel bounds (x1, y1, x2, y2), exclusive end
        x1, y1, x2, y2 = 15, 10, 23, 15
        cutout = torchfits.read_subset(path, hdu=0, x1=x1, y1=y1, x2=x2, y2=y2)
        print(f"read_subset shape: {cutout.shape}")  # (5, 8)

        # Compare with the equivalent slice from a full read
        full = torchfits.read_tensor(path, hdu=0)
        print(f"read_tensor full shape: {full.shape}")
        manual = full[y1:y2, x1:x2]
        if not torch.equal(cutout, manual):
            raise RuntimeError(
                "read_subset disagrees with the equivalent full-read slice"
            )
        print("tensor slice matches read_subset: True")

        # read_cutouts: many cutouts of one size, given by their first column
        # and row. fill= is the value of the pixels outside of the image.
        corners = [(0, 0), (16, 16), (-4, 28)]
        stamps = torchfits.read_cutouts(path, 0, corners, 16, fill=0)
        print(f"read_cutouts shape: {stamps.shape}")  # (3, 16, 16)
        if not torch.equal(stamps[1], full[16:32, 16:32]):
            raise RuntimeError("read_cutouts disagrees with the full read")

        # open_subset_reader: keeps one file open until it is closed
        with torchfits.open_subset_reader(path, hdu=0) as reader:
            print(f"subset_reader stamp: {reader(0, 0, 16, 16).shape}")

        # Dataset for a list of cutouts (see example_data_catalogs.py)
        from torchfits.data import FitsCutoutDataset

        patch_ds = FitsCutoutDataset(
            [(path, 0, x1, y1, x2, y2)],
            add_channel_dim=False,
        )
        if not torch.equal(patch_ds[0], cutout):
            raise RuntimeError("FitsCutoutDataset disagrees with read_subset")
        print("FitsCutoutDataset matches read_subset: True")
    finally:
        os.unlink(path)


if __name__ == "__main__":
    main()
