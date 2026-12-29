# Training on Cutouts

A training wants batches of cutouts from random places of many images, quickly and again
and again. For PyTorch, [`FitsCutoutDataset`](api-data.md#fitscutoutdataset) does that
already, and [Stamps of a catalog](examples-ml.md#catalog-stamps) is a recipe with
several bands, masks and labels. This page is for a `Dataset` of your own, or for [JAX
and NumPy](#jax). It uses the images of [the first steps](open-images.md#first-steps),
and a list with the image, the pixel and the label of each object. If you have positions
on the sky,
[`cutouts_for_a_catalog.py`](published-examples/open_images/cutouts_for_a_catalog.py)
makes such a list:

    python cutouts_for_a_catalog.py --keep label --out list.csv catalog.csv stk-*.fits

```python
import csv

import torch
from torch.utils.data import DataLoader, Dataset, default_convert

import torchfits

SIZE = 32


class Stamps(Dataset):
    """Cutouts around objects in many images, and the label of each."""

    def __init__(self, path):
        with open(path, newline="") as file:  # a line `image,y,x,label` for each object
            rows = list(csv.DictReader(file))
        files = sorted({row["image"] for row in rows})
        number = {file: number for number, file in enumerate(files)}
        self.images = [torchfits.open_image(file, hdu="SCI") for file in files]
        self.image = torch.tensor([number[row["image"]] for row in rows])
        centers = torch.tensor([(int(row["y"]), int(row["x"])) for row in rows])
        self.corners = centers - SIZE // 2
        self.labels = torch.tensor([int(row["label"]) for row in rows])

    def __len__(self):
        return len(self.labels)

    def __getitems__(self, numbers):  # a whole batch at once
        numbers = torch.tensor(numbers)
        pixels = torchfits.image.cutouts(
            self.images, self.image[numbers], self.corners[numbers], SIZE, SIZE, fill=0
        )
        return pixels, self.labels[numbers]


if __name__ == "__main__":
    data = Stamps("made-up-sky/positions.csv")
    loader = DataLoader(
        data, batch_size=64, shuffle=True, num_workers=2, collate_fn=default_convert
    )
    for pixels, labels in loader:
        pass  # train here
    print(len(data), "objects, and the last batch is", tuple(pixels.shape))
```

```text
1041 objects, and the last batch is (17, 32, 32)
```

[`train.py`](published-examples/open_images/train.py) is the whole of it, with a
network, a test, and masks if you have some: `python train.py list.csv`.

## The parts of a Dataset

**`__getitems__`** gets the numbers of a whole batch. PyTorch calls it if a `Dataset`
has it. The batch is complete then, so `collate_fn=default_convert` keeps PyTorch from
putting it together once more.

**`torchfits.image.cutouts`** reads the whole batch with one call: cutout `i` is at
`corners[i]` in the image `images[which[i]]`. For 64 objects that come from 64 images,
this takes a third of the time of a call for each image, and a tenth if their pixels are
in memory already. The images may differ in size, and also in type, except that [some
masks](pixel-types.md#which-type) among other images need a `dtype`.

**Images are opened once**, in `__init__` or when the first object needs them, and not
in `__getitems__`. Each open image takes one of the files that a process may have open.
This is often 1,024, and `ulimit -n` shows it. With more images, let each worker keep
the last ones, as `train.py` does with `functools.lru_cache`.

**Masks and missing pixels.** A network makes NaN of NaN. Replace them before it sees
them, and give it the mask as a second channel, as `train.py` does. Pixels that are 0
because nobody has seen them look like those of a dark sky.

## Processes

**How many.** With the times in [the table about speed](performance.md#open-images), 256
cutouts of 64 x 64 pixels take less than 4 ms, from images that are in the memory of the
system. So few workers are enough, unless you do much with the pixels, or the storage is
slow. Each worker reads with one thread. `threads=` is for programs without workers.

**`fork` or `spawn`.** Both work, as does `forkserver`, also with images that were open
before the workers start. On Linux, Python takes `fork`, and from version 3.14 on
`forkserver`, and on macOS `spawn`. With the last two, each worker opens the images of
the `Dataset` again, from their names. For that,

- give `torchfits.open_image` the name of a file. A Python file cannot go to another
  process, and the bytes of a file go there as a copy
- keep `if __name__ == "__main__":` around everything that should happen once
- keep the classes in a file, and not in a notebook.

Do not fork a process that uses JAX, which says so itself. Take
`multiprocessing_context="spawn"`.

**`persistent_workers=True`** keeps the workers, and with them the images and what
torchfits knows about their tiles, for the next epoch.

## Memory

An image takes little memory by itself. What grows is what torchfits keeps for later
requests:

- the compressed bytes of an image, if the file is not in the memory of the system, and
  once its cutouts have cost about as much as to read it as a whole
- unpacked pixels that were wanted often, up to 256 MB in each process for all images
  together. `torchfits.image.keep_unpacked(1 << 30)` allows 1 GB, and
  `torchfits.image.keep_unpacked(0)` nothing. Workers that `fork` starts have the limit
  of their parent, and all others need a call of their own, in the `worker_init_fn` of
  the DataLoader.

With `torchfits.open_image(path, keep=False)`, an image keeps neither of them. Then it
reads the file each time.

**Files that gzip has packed as a whole**, such as `image.fits.gz`, are another matter.
torchfits opens them, but nobody can begin in the middle of them. So each worker that
opens one unpacks all of it, which takes about a second for 250 MB on four cores and ten
times as long for bzip2, and keeps all of it in memory as long as the image is open,
also with `keep=False`. For a training, unpack them once with `gunzip`. If they have to
be small, `torchfits compress` packs images in tiles, from which any part can be read.
If you cannot do either, open the images before the workers start, and take `fork`: then
they share the memory.

## From the images, or from a file of cutouts

| | from the images | from a file of cutouts |
| --- | --- | --- |
| choose it if | the images are on a disk of this machine | they are on slow storage, or there are very many of them |
| shifts, turns, other sizes | cut a larger piece at any place, each time anew | only what is in the cutouts |
| copies | none | 16 KB for a cutout of 64 x 64 pixels |

[`cutouts_for_a_catalog.py`](published-examples/open_images/cutouts_for_a_catalog.py)
makes such a file. Its cutouts are one image of shape (n, size, size), and `read` takes
any of them:

```python
class Copies(Dataset):
    def __init__(self, path):
        self.image = torchfits.open_image(path)
        self.labels = torchfits.table.read_torch(path, columns=["label"])["label"]

    def __len__(self):
        return len(self.labels)

    def __getitems__(self, numbers):
        starts = [(number, 0, 0) for number in numbers]
        return self.image.read(starts, (1, *self.image.shape[1:])), self.labels[numbers]


pixels, labels = Copies("cutouts.fits").__getitems__([40, 7, 23])
print(tuple(pixels.shape))  # with one channel, as a convolution wants it
```

```text
(3, 1, 64, 64)
```

**To shuffle** all objects of many images on slow storage makes each batch wait for many
files. Either copy the cutouts first, or shuffle the images, and then the objects of
some images at a time.

## The whole image, after the training

[`whole_image.py`](published-examples/open_images/whole_image.py) runs a network over an
image of any size. It reads pieces that overlap, so that the network sees the
surroundings of each pixel, and writes the answers as an image, and what it has found as
a table.

## To a GPU

The pixels are written into the memory of the CPU. With `pin_memory=True`, the
`DataLoader` copies each batch to where a GPU can fetch it while the program goes on.
Without a `DataLoader`, let torchfits write there itself, and use that memory again:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
room = torch.empty(64, SIZE, SIZE, pin_memory=device == "cuda")
data.images[0].cutouts(data.corners[:64], SIZE, SIZE, out=room, fill=0)
batch = room.to(device, non_blocking=True)
```

Do not write into `room` again before the GPU has fetched it, for example not before you
have the loss of this batch.

## JAX

Open the images with `framework="jax"`. The arrays are on JAX's CPU device, and
`jax.device_put` sends them to another.

```python
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

image = torchfits.open_image("made-up-sky/field-0.fits", hdu="SCI", framework="jax")
corners = np.random.default_rng(1).integers(0, 800 - 32, (320, 2))


def read(corners):
    return jax.device_put(image.cutouts(corners, 32, 32), jax.devices()[0])


@jax.jit
def step(batch):
    return jnp.median(batch)


def ahead(work, items):
    """The results of `work`. A thread makes the next one while the last one is in use."""
    with ThreadPoolExecutor(1) as thread:
        coming = thread.submit(work, items[0])
        for item in items[1:]:
            ready, coming = coming, thread.submit(work, item)
            yield ready.result()
        yield coming.result()


for batch in ahead(read, np.split(corners, 5)):
    print(batch.shape, round(float(step(batch))))
```

```text
(64, 32, 32) 100
(64, 32, 32) 100
(64, 32, 32) 100
(64, 32, 32) 100
(64, 32, 32) 100
```

**Not inside of `jit`.** A compiled function cannot read files, and has no numbers for
its corners while JAX compiles it. Read first, and give it the batch.

**Batches of one shape.** JAX compiles a function again for each new shape. Leave out
the last batch if it is smaller, or fill it up with corners beside the image, as
[`jax_cutouts.py`](published-examples/open_images/jax_cutouts.py) does.

**64 bits.** JAX makes float32 of float64, unless
`jax.config.update("jax_enable_x64", True)` comes first. torchfits raises an error
instead of changing numbers in this way. Cutouts are float32 anyway, except those of
masks with 64 bits, for which you can ask for `dtype="float32"`.

## NumPy

`framework="numpy"` gives arrays, and does not load PyTorch. The same thread as above can
read ahead, because other threads of Python run while torchfits works.
[`numpy_only.py`](published-examples/open_images/numpy_only.py) adds up the cutouts of
thousands of objects in this way of working, with `out=` for batches that always use the
same memory.
