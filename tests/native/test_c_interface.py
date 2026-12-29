"""The library as a program in C sees it, which has nothing but include/torchfits.h. The module of the Python package has
the same functions, but only Python itself can load it. So this needs cargo."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

RUST = Path(__file__).resolve().parents[2] / "rust"
INCLUDE = RUST / "tiles/include"
START = """
#include "torchfits.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The call returns this code, and the error has this text if there is one. */
#define CHECK(call, code, text) do { \\
    int found = (int)(call); \\
    if (found != (code) || (found > 0 && !strstr(bl_error(), text))) { \\
        fprintf(stderr, "line %d: %s = %d, %s\\n", __LINE__, #call, found, bl_error()); \\
        exit(1); \\
    } \\
} while (0)

int main(int count, char **names) {
    const char *path = names[count - 1];
"""


@pytest.fixture(scope="module")
def library():
    if shutil.which("cargo") is None:
        pytest.skip("needs cargo")
    subprocess.run("cargo build --quiet --release --package torchfits-tiles".split(), cwd=RUST, check=True)
    folder = Path(os.environ.get("CARGO_TARGET_DIR", RUST / "target")) / "release"
    return next(
        folder / name for name in ("libtorchfits_tiles.so", "libtorchfits_tiles.dylib") if (folder / name).exists()
    )


@pytest.fixture(scope="module", params=["c", "c++"])
def run(request, library, tmp_path_factory):
    """Runs the body of a main function, whose `path` is the last argument. Warnings are errors."""
    folder = tmp_path_factory.mktemp("programs")
    compiler = ["cc", "-std=c99"] if request.param == "c" else ["c++", "-std=c++11", "-x", "c++"]
    warnings = "-Wall", "-Wextra", "-Wpedantic", "-Werror"

    def run(code, path):
        (folder / "main.c").write_text(START + code + "return 0; }\n")
        source = [folder / "main.c", "-x", "none"] if request.param == "c++" else [folder / "main.c"]
        command = [*compiler, *warnings, f"-I{INCLUDE}", "-o", folder / "program", *source, library]
        subprocess.run([*command, f"-Wl,-rpath,{library.parent}"], check=True)
        done = subprocess.run([folder / "program", path], capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        return done.stdout

    return run


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    path = tmp_path_factory.mktemp("images") / "image.fits"
    pixels = np.arange(600, dtype="i2").reshape(20, 30)
    names = {"packed": "RICE_1", "other": "GZIP_1"}
    images = [fits.CompImageHDU(pixels, name=name, compression_type=codec) for name, codec in names.items()]
    fits.HDUList([fits.PrimaryHDU(), *images, fits.ImageHDU(pixels)]).writeto(path)
    return path


def test_a_program_reads_cutouts(run, path):
    assert (
        run(
            """
    bl_options options = BL_OPTIONS_DEFAULT;
    bl_image *image, *other;
    bl_about about;
    const int64_t starts[] = {0, 0, 2, 3}, shape[] = {1, 4}, outside[] = {19, 28};
    float out[2][4];
    const float fill = -1;
    options.readers = 4;
    CHECK(bl_open(path, NULL, &image), BL_OK, "");
    CHECK(bl_open(path, &options, &other), BL_OK, "");
    CHECK(bl_describe(other, &about), BL_OK, "");
    printf("%d %d %d ", (int)about.hdu, (int)about.shape[0], (int)about.shape[1]);
    CHECK(bl_read(other, BL_F32, 0, starts, 2, shape, 0, out), BL_OK, "");
    printf("%g %g", out[0][3], out[1][3]);
    CHECK(bl_read(other, BL_F32, 0, outside, 1, shape, 0, out), BL_ARGUMENT, "box 0 at (19, 28) with 1 x 4 pixels");
    CHECK(bl_read_filled(other, BL_F32, 0, outside, 1, shape, 0, &fill, out), BL_OK, "");
    printf(" %g %g", out[0][1], out[0][2]);
    bl_close(image);
    bl_close(other);
    """,
            path,
        )
        == "1 20 30 3 66 599 -1"
    )


def test_an_image_has_a_name_and_a_codec(run, path):
    run(
        """
    bl_options options = BL_OPTIONS_DEFAULT;
    bl_image *image;
    bl_about about;
    options.name = "packed";
    CHECK(bl_open(path, &options, &image), BL_OK, "");
    CHECK(bl_describe(image, &about), BL_OK, "");
    CHECK((int)about.hdu, 1, "");
    CHECK(strcmp(about.compression, "RICE_1"), 0, "");
    bl_close(image);
    options.version = 2;
    CHECK(bl_open(path, &options, &image), BL_FILE, "there is no image \\"packed\\" of version 2. The HDUs are 0: ");
    CHECK(image == NULL, 1, "");
    options.version = BL_VERSION_0;
    CHECK(bl_open(path, &options, &image), BL_FILE, "there is no image \\"packed\\" of version 0. The HDUs are 0: ");
    options.hdu = 1;
    CHECK(bl_open(path, &options, &image), BL_ARGUMENT, "give neither its number nor its header");
    options.name = NULL;
    options.hdu = 0;
    CHECK(bl_open(path, &options, &image), BL_FILE, "HDU 0 has no pixels. The HDUs are 0: no pixels, 1 \\"PACKED\\": ");
    options.hdu = 3;
    CHECK(bl_open(path, &options, &image), BL_OK, "");
    CHECK(bl_describe(image, &about), BL_OK, "");
    CHECK(about.compression == NULL, 1, "");
    bl_close(image);
    """,
        path,
    )


def test_null_is_an_error_and_no_crash(run, path):
    run(
        """
    bl_image *image, *none = NULL;
    bl_about about;
    bl_cost cost;
    bl_tile tile;
    bl_state states[3];
    bl_cell cell;
    int64_t n, start[] = {0, 0}, shape[] = {1, 2};
    float out[2];
    uint8_t bytes[100] = {0};
    CHECK(bl_open(path, NULL, &image), BL_OK, "");
    CHECK(bl_open(path, NULL, NULL), BL_ARGUMENT, "the place for the image is NULL");
    CHECK(bl_open_file(0, NULL, NULL), BL_ARGUMENT, "the place for the image is NULL");
    CHECK(bl_open_memory(bytes, 100, NULL, NULL), BL_ARGUMENT, "the place for the image is NULL");
    CHECK(bl_open(NULL, NULL, &none), BL_ARGUMENT, "the path is NULL");
    CHECK(bl_open_memory(NULL, 100, NULL, &none), BL_ARGUMENT, "the memory of the file is NULL");
    CHECK(bl_open_memory(NULL, 0, NULL, &none), BL_FILE, "the file ends after 0 HDUs");
    CHECK(bl_open_memory(NULL, -1, NULL, &none), BL_ARGUMENT, "the size of the file = -1 is negative");
    CHECK(bl_open_file(-1, NULL, &none), BL_ARGUMENT, "-1 is no descriptor");
    none = image;
    CHECK(bl_open("/no/file", NULL, &none), BL_FILE, "/no/file");
    CHECK(none != NULL, 0, "");

    bl_close(NULL);
    CHECK(bl_descriptor(NULL), -1, "");
    CHECK(bl_memory(NULL), 0, "");
    CHECK(bl_describe(NULL, &about), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_build_index(NULL, 1), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_save_index(NULL, "index"), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_read(NULL, BL_F32, 0, start, 1, shape, 1, out), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_explain(NULL, start, 1, shape, &cost), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_describe_tile(NULL, 0, &tile), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_read_tile(NULL, 0, bytes), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_use_rice_cells(NULL, NULL), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_use_to_float32(NULL, NULL), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_use_hcompress_boxes(NULL, NULL), BL_ARGUMENT, "the image is NULL");

    CHECK(bl_describe(image, NULL), BL_ARGUMENT, "the place for the description is NULL");
    CHECK(bl_save_index(image, NULL), BL_ARGUMENT, "the path is NULL");
    CHECK(bl_read(image, BL_F32, 0, NULL, 1, shape, 1, out), BL_ARGUMENT, "the start of the boxes is NULL");
    CHECK(bl_read(image, BL_F32, 0, start, 1, NULL, 1, out), BL_ARGUMENT, "the shape of the boxes is NULL");
    CHECK(bl_read(image, BL_F32, 0, start, 1, shape, 1, NULL), BL_ARGUMENT, "the output is NULL");
    CHECK(bl_read(image, BL_F32, 0, NULL, 0, shape, 1, NULL), BL_OK, "");
    CHECK(bl_read(image, BL_F32, 0, start, -1, shape, 1, out), BL_ARGUMENT, "n = -1 is negative");
    CHECK(bl_read(image, BL_F32, 0, start, INT64_MAX, shape, 1, out), BL_ARGUMENT, "could hold the start of the boxes");
    CHECK(bl_read_filled(image, BL_F32, 0, start, 1, shape, 1, NULL, out), BL_ARGUMENT, "the number for pixels");
    CHECK(bl_read_filled(image, BL_F32, 0, start, 1, shape, 1, out, NULL), BL_ARGUMENT, "the output is NULL");
    CHECK(bl_read_filled(NULL, BL_F32, 0, start, 1, shape, 1, out, out), BL_ARGUMENT, "the image is NULL");
    const bl_image *images[2] = {image, NULL};
    int64_t first = 0, second = 1;
    CHECK(bl_read_many(images, 2, &first, BL_F32, 0, start, 1, shape, 1, NULL, out), BL_OK, "");
    CHECK(out[1], 1, "");
    CHECK(bl_read_many(images, 2, &first, BL_F32, 0, start, 1, shape, 1, &out[1], out), BL_OK, "");
    CHECK(bl_read_many(NULL, 0, NULL, BL_F32, 0, NULL, 0, shape, 1, NULL, NULL), BL_OK, "");
    CHECK(bl_read_many(images, 2, &second, BL_F32, 0, start, 1, shape, 1, NULL, out), BL_ARGUMENT, "image 1 is NULL");
    CHECK(bl_read_many(images, 1, &second, BL_F32, 0, start, 1, shape, 1, NULL, out), BL_ARGUMENT, "there is no");
    CHECK(bl_read_many(images, -1, &first, BL_F32, 0, start, 1, shape, 1, NULL, out), BL_ARGUMENT, "n_images = -1");
    CHECK(bl_read_many(NULL, 1, &first, BL_F32, 0, start, 1, shape, 1, NULL, out), BL_ARGUMENT, "the list of images");
    CHECK(bl_read_many(images, 2, NULL, BL_F32, 0, start, 1, shape, 1, NULL, out), BL_ARGUMENT, "the image of each");
    CHECK(bl_read_many(images, 2, &first, 99, 0, start, 1, shape, 1, NULL, out), BL_ARGUMENT, "no such type");
    CHECK(bl_read_many(images, 2, &first, BL_F32, 0, NULL, 1, shape, 1, NULL, out), BL_ARGUMENT, "the start of the");
    CHECK(bl_read_many(images, 2, &first, BL_F32, 0, start, 1, NULL, 1, NULL, out), BL_ARGUMENT, "the shape of the");
    CHECK(bl_read_many(images, 2, &first, BL_F32, 0, start, 1, shape, 1, NULL, NULL), BL_ARGUMENT, "the output");
    const char *header;
    CHECK(bl_header(NULL, &header), BL_ARGUMENT, "the image is NULL");
    CHECK(bl_header(image, NULL), BL_ARGUMENT, "the place for the header is NULL");
    CHECK(bl_header(image, &header), BL_OK, "");
    CHECK(strncmp(header, "XTENSION= ", 10), 0, "");
    CHECK(bl_explain(image, start, 1, shape, NULL), BL_ARGUMENT, "the place for the cost is NULL");
    CHECK(bl_describe_tile(image, 0, NULL), BL_ARGUMENT, "the place for the description is NULL");
    CHECK(bl_read_tile(image, 0, NULL), BL_ARGUMENT, "the output is NULL");
    CHECK(bl_use_rice_cells(image, NULL), BL_OK, "");
    CHECK(bl_read(image, BL_F32, 0, start, 1, shape, 1, out), BL_OK, "");
    CHECK(out[1], 1, "");

    CHECK(bl_gunzip(NULL, 1, bytes, 1), BL_ARGUMENT, "the input is NULL");
    CHECK(bl_gunzip(bytes, 1, NULL, 1), BL_ARGUMENT, "the output is NULL");
    CHECK(bl_gzip(bytes, 1, NULL, 90, &n), BL_ARGUMENT, "the output is NULL");
    CHECK(bl_gzip(NULL, 1, bytes, 90, &n), BL_ARGUMENT, "the input is NULL");
    CHECK(bl_gzip(NULL, 0, bytes, 90, NULL), BL_ARGUMENT, "the place for the number of bytes is NULL");
    CHECK(bl_gzip(NULL, 0, bytes, 90, &n), BL_OK, "");
    CHECK(bl_rice_decode(NULL, 1, 1, bytes, 1), BL_ARGUMENT, "the input is NULL");
    CHECK(bl_rice_decode(bytes, 1, 1, NULL, 1), BL_ARGUMENT, "the output is NULL");
    CHECK(bl_rice_encode(NULL, 1, 1, bytes, 90, &n), BL_ARGUMENT, "the input is NULL");
    CHECK(bl_rice_encode(bytes, 1, 1, NULL, 90, &n), BL_ARGUMENT, "the output is NULL");
    CHECK(bl_rice_encode(bytes, 1, 1, bytes + 50, 50, NULL), BL_ARGUMENT, "the place for the number of bytes is NULL");
    memset(&cell, 0, sizeof cell);
    CHECK(bl_rice_cells_scalar(NULL, 1, 2, 32, 32, (int32_t *)bytes, states), -1, "");
    CHECK(bl_rice_cells_scalar(&cell, 1, 2, 32, 32, NULL, states), -1, "");
    CHECK(bl_rice_cells_scalar(&cell, 1, 2, 32, 32, (int32_t *)bytes, NULL), -1, "");
    CHECK(bl_to_float32_scalar(NULL, 1, NULL, out), -1, "");
    CHECK(bl_to_float32_scalar(NULL, 0, NULL, NULL), 0, "");
    bl_close(image);
    """,
        path,
    )


def test_a_tile_that_is_not_compressed_is_bytes_of_the_file(run, path):
    """The image has 20 x 30 numbers of 2 bytes, which count from 0."""
    run(
        """
    bl_options options = BL_OPTIONS_DEFAULT;
    bl_image *image;
    bl_tile tile;
    uint8_t bytes[1200];
    int number, next = 0;
    options.hdu = 3;
    CHECK(bl_open(path, &options, &image), BL_OK, "");
    for (int64_t i = 0; next < 600; i++) {
        CHECK(bl_describe_tile(image, i, &tile), BL_OK, "");
        CHECK(tile.bytes == 2 * tile.pixels && tile.bytes <= 1200 && tile.cells == 0, 1, "");
        CHECK(bl_read_tile(image, i, bytes), BL_OK, "");
        for (number = 0; number < tile.pixels; number++, next++)
            CHECK(bytes[2 * number] * 256 + bytes[2 * number + 1], next, "");
    }
    CHECK(next, 600, "");
    bl_close(image);
    """,
        path,
    )


def test_numbers_as_rice_1(run, path):
    """Blocks of a table have numbers of 1, 2 or 4 bytes, the first byte first."""
    run(
        """
    (void)path;
    uint8_t numbers[80], stream[BL_PACKED_ROOM(80)], back[80];
    for (int i = 0; i < 80; i++) numbers[i] = i % 4 == 3 ? i : 0;
    int64_t sizes[5];
    for (int32_t bytepix = 1; bytepix <= 4; bytepix *= 2) {
        CHECK(bl_rice_encode(numbers, 80, bytepix, stream, sizeof stream, &sizes[bytepix]), BL_OK, "");
        memset(back, 1, sizeof back);
        CHECK(bl_rice_decode(stream, sizes[bytepix], bytepix, back, 80), BL_OK, "");
        CHECK(memcmp(numbers, back, 80), 0, "");
        CHECK(bl_rice_encode(numbers, 80, bytepix, stream, sizes[bytepix] - 1, &sizes[3]), BL_ARGUMENT, "too small");
    }
    /* Whole numbers go up in even steps of 4, and their bytes do not. */
    CHECK(sizes[4] < sizes[2] && sizes[2] < sizes[1], 1, "");
    CHECK(bl_rice_encode(numbers, 78, 4, stream, sizeof stream, &sizes[3]), BL_ARGUMENT, "no 78 bytes with numbers of 4");
    CHECK(bl_rice_encode(numbers, 9, 3, stream, sizeof stream, &sizes[3]), BL_ARGUMENT, "numbers of 3");
    CHECK(bl_rice_decode(stream, 10, 2, back, 79), BL_ARGUMENT, "no 79 bytes with numbers of 2");
    """,
        path,
    )


def test_only_tiles_with_cells_have_states(run, path):
    run(
        """
    bl_options options = BL_OPTIONS_DEFAULT;
    bl_image *image;
    bl_tile tile;
    for (options.hdu = 1; options.hdu < 3; options.hdu++) {
        CHECK(bl_open(path, &options, &image), BL_OK, "");
        CHECK(bl_describe_tile(image, 3, &tile), BL_OK, "");
        CHECK(tile.pixels, 30, "");
        CHECK(tile.cells > 0, options.hdu == 1, "");
        CHECK(tile.states != NULL, options.hdu == 1, "");
        bl_close(image);
    }
    """,
        path,
    )
