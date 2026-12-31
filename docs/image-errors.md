# When Something Goes Wrong

This page is about [open images](open-images.md). The errors of all other functions of
torchfits have [a table of their own](api-core-io.md#errors).

Find the text of your error here, and read what causes it and what helps. `…` stands for
what differs from case to case. [The last part](#no-error-but-not-what-you-want) is
about results that are not what you want although there is no error.

Most errors are one of three: a `ValueError` or a `TypeError` is about what you asked
for, and an `OSError` is about a file. It says which file, and often which HDU and which
tile.

## Opening a file

**`No such file or directory`** Relative names count from the folder in which Python
runs. `open_image` takes no URL. Download the file first, for example with
[`stage()`](api-remote.md#stage), or use `read_cutouts()`, which takes one. An extension
in the name (`image.fits[1]` or `image.fits[SCI,2]`) is the same as `hdu=`.

**`there is no FITS header at byte 0`** The file is something else, such as a web page
with a message that came in the place of a download: `head -c 300 FILE` shows it.

**`… has packed the whole file, so unpack it first`** torchfits unpacks what gzip, bzip2
and compress have packed. For zip, xz and zstd, there are programs of the same names.

**`… has packed the whole file, and it is damaged`**,
**`… has packed the whole file, and nothing of it is there`** Some bytes of the file are
wrong, or it ends too early. `gzip -t FILE` says the same. Download it again.

**`there is no memory for what … has packed in this file`** All of it would have to be
in memory. Unpack it on a disk, with `gunzip`, and open the file that comes out.

**`the end of this packed file is missing, so nobody could check its content`** This is
a warning. What is there can be read, but the checksum stood at the end, so pixels may
be wrong. Download the file again.

**`the file ends at byte …, in the middle of the image`**,
**`the file ends at byte …, before byte …`** The file is not complete. Download it
again, or wait until the program that writes it is done.

**`the file ends after … HDUs, without an image`** There are only tables in it, or
images without pixels. The error lists what there is. For tables, use
[`torchfits.table`](api-tables.md).

**`HDU … is not an image`**, **`HDU … has no pixels`**, **`there is no image "…"`**,
**`the file ends after … HDUs, without HDU …`** The error lists the HDUs of the file,
and `torchfits.image.info(path)` shows more about them. Numbers count from 0, and often
the first HDU has nothing but a header.

**`another HDU header at byte … could not be parsed`** `torchfits.image.info` cannot say
more about the file, because the cards of this HDU are damaged. The error names the
card, and lists the HDUs before it, which can be read.

**`hdu should be a number counted from 0, a name, or a name and a version`** For example
`hdu=1`, `hdu="SCI"` or `hdu=("SCI", 2)`. Negative numbers do not count from the end.

**`Too many open files`** Each open image takes one of the files that a process may have
open. Close images that you do not need, or keep only the last ones
([training](training-on-cutouts.md#the-parts-of-a-dataset)). `ulimit -n 4096` allows
more, in the shell that starts the program.

**`… is not here to make tensors of the pixels`** The library of `framework=` is not
installed. Without this argument, it is PyTorch.

**`the module … has no from_dlpack`** `framework` takes "torch", "jax", "numpy", or a
module that can take over tensors with DLPack.

**`ignoring …, because no number can be read there`** This is a warning. BSCALE, BZERO
or BLANK in the header is no number. torchfits goes on without this card, so the pixels
may be wrong by a factor. Look at the header.

## Asking for pixels

**`reaches out of the image of …`**, **`do not fit into an image of …`** At least one
box is not completely inside of the image. The error says which one. `fill=math.nan`
allows it. If you did not expect this, look whether x and y are in the right order.

**`corners should be integers of shape (n, 2)`** The error says what came instead:

- floats: round them, with `np.rint(corners).astype(int)`
- one pair without a list around it: `[(y, x)]`
- rows and columns as two arrays, as `np.nonzero` returns them:
  `np.stack((rows, columns), axis=1)`.

**`string indices must be integers`** `image.header` is the text of the header, and
`torchfits.read_header(path, image.hdu)["OBJECT"]` the value of a keyword.

**`corners has no numbers yet, because JAX traces this function`** Inside of `jax.jit`
and `jax.vmap`, tensors stand for numbers that come later, and nobody can read a file
for them. Read the cutouts outside, and pass them to the function.
[`jax_cutouts.py`](published-examples/open_images/jax_cutouts.py) does this.

**`height should be a whole number from 0 on`** The same is said of other arguments.
`65 / 2` is a float, and `65 // 2` is not.

**`cutouts need an image with two axes or more`** This one is a line. Use
`image.read(start, shape)`.

**`shape should have … whole numbers, one for each axis of the image`** A cube needs
three of them, also in `start`.

**`without a shape, start should be a pixel of …`** `image.read(start)` reads from there
to the end of each axis.

**`this image can be read as …, and not as …`** Other types cannot hold all pixels. Read
one of those, and convert it yourself if you know better. [Types and missing
pixels](pixel-types.md) says why.

**`fill should be a number that … can hold`** NaN needs floats. Add `dtype="float32"` or
`dtype="float64"`, or fill with a whole number.

**`out should be a contiguous, writeable … tensor of shape … on the CPU`** The end of
the error says what differs. The type is that of the result without `out`: float32 for
most cutouts, and `image.dtype` for `read`. For a tensor on a GPU, read to the CPU and
copy.

**`made float32 of float64, which changes numbers`** JAX does this unless it is told not
to. Ask for `dtype="float32"`, or begin the program with
`jax.config.update("jax_enable_x64", True)`.

**`there is no room for … bytes`**, **`Unable to allocate …`**,
**`can't allocate memory`** The result would not fit into the memory. Read fewer cutouts
at a time.

**`which should be integers, one for each cutout`**,
**`which has … numbers for … corners`** `torchfits.image.cutouts` needs to know for each
corner which of the `images` it is for: `images[which[i]]`, counted from 0.

**`some of these images have cutouts of … and some of …, so choose a dtype`** For
example masks of 16 and of 32 bits. Add `dtype="float32"`, or `"float64"` if they have
numbers above 16,777,216.

**`the image is closed`**, **`image … is closed`** Somebody has called `close`, or the
`with` block has ended. Open it again.

## Reading the file

**`the compressed data are damaged`** Bytes in the middle of the file are wrong. Compare
its size and its checksum with those of the archive, and download it again. All other
tiles can still be read.

## An index

**`it belongs to another image`** The image has changed since the index was made, or it
is the index of another one. Make it again:
`torchfits.open_image(path).save_index(index)`.

**`it does not end where the index says`** This tile has changed since the index was
made, or it is damaged. If `torchfits.open_image(path).read()` works without the index,
save the index again.

**`this is not a cell index`** The file is something else, or comes from another version
of torchfits.

**`this file is no index, and stays as it is`** `save_index` replaces nothing but an
index. Give it another name.

## Files that another program changes

While another program writes to a file, each call gives one of its versions as a whole.
From the next one on, an open image shows the new version, as long as its shape, its
type and its tiles are the same.

**`another program has put another image into the file since it was opened, so open it again`**
The file has a new image with another shape, type or tiles, for which the old object is
not right.

**`another program changes the file all the time`** torchfits has tried for two seconds
to read one version of the file.

**`another program or thread is in the middle of a change to this file`** It uses
torchfits as well, and has said so. torchfits waits for the end of such a change, but
not for longer than ten seconds. Rows that go into the middle of a large table can take
that long. Try again later, or let the other program make the change with `atomic=True`.
If nobody seems to change the file, a program has stopped in the middle of that, and
still runs. Once it ends, the file can be read, and shows what has become of it.

**The image is an old one.** Somebody has written a new file and given it the old name.
An image that was open stays with the old file. Open it again.

**The file is damaged only now and then.** Another program writes it in several steps,
and between two of them it is not complete. torchfits knows that only of programs that
use torchfits too, on Linux.

**Some pixels are old and some are new.** torchfits sees changes in the times of the
file, and two ways of writing do not always show there: to memory to which the file is
mapped, as astropy does with `mode="update"`, and directly to the disk (`O_DIRECT`). On
macOS and Windows there is a third one: a long write over the old bytes, until it ends.

For all of these, let the other program write a new file, and give it the old name when
it is complete, with `os.replace`. Then a program that opens the file gets the old one
or the new one, and never something in between.

## No error, but not what you want

**The cutouts show something else.** Corners are (y, x), counted from 0, and are the
lowest pixel of a cutout and not its middle.
[Cutouts](catalog-cutouts.md#what-to-decide) has all of this. Also look which HDU was
read: `print(image)`.

**The pixels are NaN.** They are missing in the image, or lie outside of it.

**The numbers differ from those of astropy** in their last digit: see
[types](pixel-types.md).

**It is slow.** The usual reasons are: a call for each cutout instead of one for all,
`torchfits.open_image` for each cutout, and storage that takes long to answer
([storage](slow-storage.md)). A program with many workers that all use `threads=` has
more threads than the machine has cores.
