"""Train a small network on cutouts from many images, with labels and masks.

    python train.py                                       # on images that it makes
    python train.py list.csv                              # on yours, without masks
    python train.py list.csv --label CLASS                # another column of labels
    python train.py list.csv --hdu SCI --mask-hdu MASK    # with masks
    python train.py list.csv --workers 8 --start spawn    # other processes that read

list.csv has a line `image,y,x,label` for each object: a file, the pixel of the object
there, counted from 0, and what the network should learn to tell, as a number or a word.
`cutouts_for_a_catalog.py` makes such a list from positions on the sky. A mask is
another HDU of the same file, in which every pixel that is not 0 is a bad one. If masks
have files of their own, add a column `mask`.
"""

import argparse
import csv
import functools
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, default_convert, random_split

import torchfits

SIZE = 32


@functools.lru_cache(maxsize=256)
def opened(path, hdu):
    """An image that stays open for the next batches. A process may only have so many
    files open, often 1,024, and so each worker keeps the last 256."""
    return torchfits.open_image(path, hdu=hdu)


class Stamps(Dataset):
    """Cutouts around objects as [2, SIZE, SIZE], the pixels and which of them are good,
    and the label of each."""

    def __init__(self, path, hdu, mask_hdu, label="label"):
        with open(path, newline="") as file:
            rows = list(csv.DictReader(file))
        # Tensors and one short list. Many objects of Python would be copied into every
        # worker, one after the other.
        files = [(row["image"], row.get("mask") or row["image"]) for row in rows]
        self.files = sorted(set(files))
        number = {both: number for number, both in enumerate(self.files)}
        self.image = torch.tensor([number[both] for both in files])
        centers = torch.tensor([(int(row["y"]), int(row["x"])) for row in rows])
        self.corners = centers - SIZE // 2
        self.classes = sorted({row[label] for row in rows})
        self.labels = torch.tensor([self.classes.index(row[label]) for row in rows])
        self.hdu, self.mask_hdu = hdu, mask_hdu
        self.has_masks = mask_hdu is not None or "mask" in rows[0]

    def __len__(self):
        return len(self.labels)

    def __getitems__(self, numbers):
        """A whole batch. The DataLoader asks for it if a Dataset has this method."""
        numbers = torch.tensor(numbers)
        # Only the images of this batch have to be open.
        images, which = self.image[numbers].unique(return_inverse=True)
        files = [self.files[image] for image in images.tolist()]
        boxes = which, self.corners[numbers], SIZE, SIZE
        images = [opened(path, self.hdu) for path, _ in files]
        pixels = torchfits.image.cutouts(images, *boxes, fill=math.nan)
        is_good = pixels.isfinite()  # and so False outside of the image
        if self.has_masks:
            masks = [opened(path, self.mask_hdu) for _, path in files]
            is_good &= torchfits.image.cutouts(masks, *boxes, fill=1) == 0
        stamps = torch.stack((normalized(pixels, is_good), is_good.float()), dim=1)
        return stamps, self.labels[numbers]


def normalized(pixels, is_good):
    """Without the background, in units of the noise, with bright pixels made fainter,
    and 0 for bad ones."""
    flat = pixels.masked_fill(~is_good, math.nan).flatten(1)
    flat = flat - flat.nanmedian(dim=1, keepdim=True).values
    noise = 1.5 * flat.abs().nanmedian(dim=1, keepdim=True).values
    return (flat / noise.clamp(min=1e-30)).asinh().nan_to_num(0).view_as(pixels)


def network(labels):
    return nn.Sequential(
        *(nn.Conv2d(2, 16, 5, stride=2), nn.ReLU()),
        *(nn.Conv2d(16, 32, 3, stride=2), nn.ReLU()),
        *(nn.Flatten(), nn.LazyLinear(32), nn.ReLU(), nn.Linear(32, labels)),
    )


def loader_of(data, options, device, **more):
    return DataLoader(
        data,
        batch_size=64,
        num_workers=options.workers,
        multiprocessing_context=options.start if options.workers else None,
        persistent_workers=options.workers > 0,  # so the images stay open as well
        pin_memory=device == "cuda",
        collate_fn=default_convert,  # because __getitems__ gives a whole batch already
        **more,
    )


def main(options):
    torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Stamps(options.list, options.hdu, options.mask_hdu, options.label)
    for_test = len(data) // 5
    training, test = random_split(data, [len(data) - for_test, for_test])
    training = loader_of(training, options, device, shuffle=True, drop_last=True)
    test = loader_of(test, options, device)
    model = network(len(data.classes)).to(device)
    model(torch.zeros(1, 2, SIZE, SIZE, device=device))  # tells its layers their sizes
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for epoch in range(options.epochs):
        for stamps, labels in training:
            stamps = stamps.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            loss = nn.functional.cross_entropy(model(stamps), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        right = []
        with torch.no_grad():
            for stamps, labels in test:
                right.append(model(stamps.to(device)).argmax(dim=1).cpu() == labels)
        share = torch.cat(right).float().mean()
        print(f"epoch {epoch + 1}: {share:.0%} of {for_test} objects are right")


if __name__ == "__main__":  # Processes of `spawn` import this file, and must not train.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("list", nargs="?")
    parser.add_argument("--hdu", help="name of the HDU with the pixels, or the first")
    parser.add_argument("--mask-hdu", help="name of the HDU with the mask, or none")
    parser.add_argument("--label", default="label", help="column with the labels")
    parser.add_argument("--workers", type=int, default=2)
    starts = "fork", "spawn", "forkserver"
    parser.add_argument("--start", choices=starts, default="fork")
    parser.add_argument("--epochs", type=int, default=3)
    options = parser.parse_args()
    if options.list is None:
        import made_up_sky

        options.list = made_up_sky.survey().positions
        options.hdu, options.mask_hdu = "SCI", "MASK"
    main(options)
