# Images from C and C++

This page is for programs in C, C++, or any language that can call C. They get pixels of FITS images from a library with
one header, [`torchfits.h`](../tiles/include/torchfits.h), and need no Python.

```c
#include <math.h>
#include <stdio.h>

#include "torchfits.h"

int main(void) {
    bl_options options = BL_OPTIONS_DEFAULT;
    options.name = "SCI";
    bl_image *image;
    if (bl_open("made-up-sky/field-0.fits", &options, &image) != BL_OK) {
        fprintf(stderr, "%s\n", bl_error());
        return 1;
    }

    const int64_t corners[2][2] = {{368, 368}, {780, 780}}; /* row and column of the lowest pixel, from 0 on */
    const int64_t shape[2] = {64, 64};
    const float fill = NAN; /* for pixels that the image does not have */
    static float pixels[2][64][64];
    int32_t code = bl_read_filled(image, BL_F32, 0, corners[0], 2, shape, 1, &fill, pixels);
    if (code == BL_OK) {
        printf("%.1f %.1f %.1f\n", pixels[0][0][0], pixels[1][0][0], pixels[1][63][63]);
    } else {
        fprintf(stderr, "%s\n", bl_error());
    }
    bl_close(image);
    return code;
}
```

Save it as `first.c` in the folder `rust/` of this repository, and make the image there with
`python ../examples/open_images/made_up_sky.py`, or put the name of one of yours there, without `options.name`. Then
build the library, which takes Rust 1.89 or later and a minute or two, and the program:

    cargo build --release -p torchfits-tiles
    cc -Itiles/include first.c -Ltarget/release -ltorchfits_tiles -lm -Wl,-rpath,$PWD/target/release -o first
    ./first

It prints two pixels of the image, and one that is beside it:

```text
100.0 100.1 nan
```

[`examples/c/cutouts.c`](../examples/c/cutouts.c) does the same for any file and any corners, and needs no other program
to make its image.

**To use it elsewhere**, take `torchfits.h` and `kernels.h` from `tiles/include/`, and `libtorchfits_tiles.so` from
`target/release/`, or `libtorchfits_tiles.dylib` on macOS. `-rpath` writes into the program where the library is.

## What to decide

**Which image.** `BL_OPTIONS_DEFAULT` takes the first one that has pixels, and so does NULL in place of `&options`.
`options.hdu` is a number, counted from 0, and `options.name` a name. Do not begin with a struct of zeros. They ask for
HDU 0, which is empty in most files with a compressed image.

**Which type.** `BL_F32` and `BL_F64` always work, and missing pixels are NaN in both. `bl_describe` says which type
holds the values of the image as they are, in `about.values`. This is the only other one. For the numbers in the file,
before BSCALE and BZERO, pass 1 for `raw` and `about.stored` for the type. [Types and missing
pixels](../../docs/pixel-types.md) has a table of them.

**Boxes.** `shape` and each of the `starts` have a number for every axis of the image, `about.axes` of them, with the
axis that changes fastest last. So a cutout from all planes of a cube is a box that starts at plane 0. `bl_read` is for
boxes inside of the image, and anything else is an error. `bl_read_filled` allows boxes that reach over its edges. The
type of `fill` is that of the pixels, or you get another number than you wanted.

**One call for many boxes.** Each of them then takes about a third of the time of a call of its own. `bl_read_many`
takes boxes from many images.

**Threads.** Pass 1, and let the threads of your program each read other boxes from the same `bl_image`. If your program
has no threads, a larger number lets the library start some.

## Who owns what

- `bl_open` makes the image, and `bl_close` frees it. After a failure there is none, and `image` is NULL. `bl_close`
  does nothing with NULL.
- `out` is yours, and has to have room for all boxes: the library cannot know its size. After a failure it can hold
  anything.
- `options`, `corners` and other arguments are not needed any more when a function returns. The bytes for
  `bl_open_memory` are: they stay until you have closed the image.
- The text of `bl_error()` belongs to the library, and changes with the next failure in this thread. Copy it if you need
  it for longer.

## Errors

Functions return a code: `BL_OK`, which is 0, `BL_ARGUMENT` if the request makes no sense, `BL_FILE` if the file cannot
be read or is damaged, and `BL_INTERNAL`, which is a bug in torchfits. `bl_error()` describes the last failure of the
calling thread, in the words of [this page](../../docs/image-errors.md). A damaged file never ends your program.

Some images can be read although something is wrong with them, such as a packed file whose end is missing. Show the text
of `bl_warning(image)` to your user, unless it is NULL.

## More

- The comments in [`torchfits.h`](../tiles/include/torchfits.h) are the reference of all functions, for example of
  `bl_open_file` and `bl_open_memory`, of `bl_save_index`, for which [another page](../../docs/slow-storage.md) says
  when it pays, and of `bl_keep_unpacked`, which limits what stays in memory.
- Headers, tables, and writing: [`compat/`](../compat/README.md) has the functions of CFITSIO that torchfits 1.x used,
  in a library of its own. For everything else, use CFITSIO itself. Both can be in one program.
