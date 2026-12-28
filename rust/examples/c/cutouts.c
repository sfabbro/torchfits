/* Cutouts from a FITS image, compressed or not. In the folder rust/, build the library and this program:
 *
 *     cargo build --release -p torchfits-tiles
 *     cc -O2 -Itiles/include examples/c/cutouts.c -Ltarget/release -ltorchfits_tiles -lm \
 *         -Wl,-rpath,$PWD/target/release -o cutouts
 *
 * and run it:
 *
 *     ./cutouts                               # with an image that it makes itself
 *     ./cutouts stk-r.fits 3000 2000 10 4500  # with yours, and the lowest row and column of each cutout, from 0 on
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "torchfits.h"

enum { SIZE = 64 };

static int fail(const char *what) {
    fprintf(stderr, "%s: %s\n", what, bl_error()); /* the last failure in this thread */
    return EXIT_FAILURE;
}

static int print_means(const bl_image *image, const int64_t *corners, int64_t n) {
    const int64_t shape[2] = {SIZE, SIZE};
    const float fill = NAN; /* for pixels that the image does not have */
    float *pixels = malloc((size_t)n * SIZE * SIZE * sizeof *pixels);
    if (!pixels) {
        return EXIT_FAILURE;
    }
    /* All cutouts in one call, on one thread (1), as float32 values and not as the numbers that are stored (0). */
    int code = EXIT_SUCCESS;
    if (bl_read_filled(image, BL_F32, 0, corners, n, shape, 1, &fill, pixels) != BL_OK) {
        code = fail("read");
    }
    for (int64_t i = 0; code == EXIT_SUCCESS && i < n; i++) {
        double sum = 0;
        int count = 0;
        for (const float *p = pixels + i * SIZE * SIZE, *end = p + SIZE * SIZE; p < end; p++) {
            if (!isnan(*p))
                sum += *p, count++;
        }
        printf("cutout at (%" PRId64 ", %" PRId64 "): ", corners[2 * i], corners[2 * i + 1]);
        printf("%d pixels with the mean %g\n", count, count ? sum / count : NAN);
    }
    free(pixels);
    return code;
}

static int make_image(const char *path);

int main(int count, char **words) {
    const int64_t some[] = {0, 0, 100, 200, 280, 380};
    const char *path = count > 1 ? words[1] : "made-up.fits";
    if (count == 1 && !make_image(path))
        return EXIT_FAILURE;

    /* NULL instead of &options does the same. An HDU has a number or a name, as in options.name = "SCI". */
    bl_options options = BL_OPTIONS_DEFAULT;
    bl_image *image;
    if (bl_open(path, &options, &image) != BL_OK)
        return fail("open");

    bl_about about;
    bl_describe(image, &about); /* cannot fail for an image that is open */
    printf("%s, HDU %" PRId64 ": %" PRId64 " axes, %s\n", path, about.hdu, about.axes,
           about.compression ? about.compression : "not compressed");

    int code = EXIT_FAILURE;
    if (about.axes != 2) {
        fprintf(stderr, "this program is for images with two axes\n"); /* a box needs a number for each axis */
    } else if (count < 4) {
        code = print_means(image, some, 3);
    } else {
        int64_t n = (count - 2) / 2, *corners = malloc((size_t)n * 2 * sizeof *corners);
        for (int64_t i = 0; corners && i < 2 * n; i++)
            corners[i] = strtoll(words[i + 2], NULL, 10);
        if (corners)
            code = print_means(image, corners, n);
        free(corners);
    }
    bl_close(image);
    return code;
}

/* Write an image of 300 x 400 pixels, each of which has the sum of its row and its column. */
static int make_image(const char *path) {
    const char *cards[] = {"SIMPLE  = T", "BITPIX  = 16", "NAXIS   = 2", "NAXIS1  = 400", "NAXIS2  = 300", "END"};
    FILE *file = fopen(path, "wb");
    if (!file)
        return perror(path), 0;
    for (int i = 0; i < 36; i++)
        fprintf(file, "%-80s", i < 6 ? cards[i] : "");
    for (int i = 0; i < 300 * 400; i++) {
        int value = i / 400 + i % 400;
        putc(value >> 8, file), putc(value & 255, file); /* the high byte comes first */
    }
    for (int i = 300 * 400 * 2; i % 2880; i++)
        putc(0, file);
    return fclose(file) == 0;
}
