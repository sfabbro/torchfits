"""Problems with known answers for every operation of the contract, and damaged ones for which no answer is known.

Every generator yields `n` pairs (label, batch). The label says in words what is special about the batch, because that
text ends up in the reason for a rejection. Equal states of `rng` give equal problems.

A generator works through a list of cases in random order and starts again when the list is used up. A draw of ENOUGH
batches therefore leaves no case out. Each case draws its own sizes, places and values.

Where the answers come from:

- For whole images, and for the integers in a Rice or HCOMPRESS stream, CFITSIO gives them. It is the reference.
- For Rice streams that CFITSIO never writes, the encoder below knows what it encoded.
- For physical values, NumPy computes them in float64, one operation at a time.
"""

import atexit
import gzip
import itertools
import math
import shutil
import struct
import tempfile
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import fitsio
import numpy as np
from astropy.io import fits

from gate import corpus
from gate.batches import PADDING, BoxBatch, CellBatch, CutoutBatch, ScaleBatch, boxes_of_cutout

# Batches in a draw that is good for a verdict: every case at least once
ENOUGH = {"rice_cells": 120, "to_float32": 120, "hcompress_boxes": 120, "image_cutouts": 270, "damaged_cells": 90,
          "damaged_boxes": 90, "damaged_files": 150}  # fmt: skip

HAS_BLANK, EXACT_ZERO, ZERO_CODE = 1, 2, -2147483646  # BL_... in rust/tiles/include/kernels.h
SMOOTH, WIDE = 1, 2  # the same for hcompress_boxes
NULL_CODE = -2147483647  # what CFITSIO stores for a missing pixel of a quantised image

LOW_BITS = {1: 6, 2: 14, 4: 25}  # a Rice block has fewer low bits than this. Its field holds their number plus 1
FIELD_BITS = {1: 3, 2: 4, 4: 5}  # a field of 0 repeats the last pixel, and LOW_BITS + 1 means that the block is raw
CELL_COUNTS = (1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 200)  # around the widths of vector kernels
MOST_CELLS, MOST_PIXELS = 20_000, 140_000  # in one call. torchfits itself asks for up to 8,192 cells of 128 pixels


# ---- Rice streams ----------------------------------------------------------------------------------------------------


@dataclass
class Streams:
    """Compressed tiles of one size, and everything that is known about them."""

    bytepix: int
    block: int
    data: np.ndarray  # uint8, one stream after the other with random bytes between them
    start: np.ndarray  # int64 [tiles], in data
    length: np.ndarray  # int64 [tiles], in bytes
    bit: np.ndarray  # int64 [tiles, blocks + 1], where each block starts, and the end
    pixels: np.ndarray  # int64 [tiles, pixels]


def _wrap(values, bytepix):
    """Integers as a pixel of that width holds them. Pixels of one byte are unsigned."""
    return values.astype({1: "u1", 2: "i2", 4: "i4"}[bytepix]).astype("i8")


def _fold(pixels, bytepix):
    """What Rice codes store for each pixel: its change from the pixel before, with 0, -1, 1, -2 as 0, 1, 2, 3."""
    change = np.diff(pixels, axis=1, prepend=pixels[:, :1]).astype(f"i{bytepix}").astype("i8")
    return np.where(change < 0, -2 * change - 1, 2 * change)


def _unfold(folded, first, bytepix):
    """The pixels that belong to folded changes."""
    change = np.where(folded & 1, -(folded >> 1) - 1, folded >> 1)
    return _wrap(first[:, None] + np.cumsum(change, axis=1), bytepix)


def _block_bits(folded, bytepix, block):
    """The bits that each block takes after its field, for every value of the field: [values, tiles, blocks]."""
    first = np.arange(0, folded.shape[1], block)
    count = np.diff(first, append=folded.shape[1])
    coded = [np.add.reduceat(folded >> low, first, axis=1) + count * (low + 1) for low in range(LOW_BITS[bytepix])]
    repeats = np.where(np.add.reduceat(folded, first, axis=1) == 0, 0, 1 << 60)
    return np.stack([repeats, *coded, np.broadcast_to(count * 8 * bytepix, repeats.shape)])


def _put(bits, at, value, width):
    """Write the lowest `width` bits of each value to `bits`, the highest of them at position `at`."""
    for k in range(int(width.max(initial=0))):
        is_set = (width > k) & (value >> k & 1 == 1)
        bits[(at + width - 1 - k)[is_set]] = 1


def _encode(rng, pixels, bytepix, block, field=None):
    """Rice streams of tiles, the rows of `pixels`. `field` [tiles, blocks] defaults to what takes the fewest bits."""
    tiles, size = pixels.shape
    folded, width = _fold(pixels, bytepix), 8 * bytepix
    cost = _block_bits(folded, bytepix, block)
    if field is None:
        field = np.argmin(cost, axis=0)
    taken = np.take_along_axis(cost, field[None], axis=0)[0]
    bit = width + np.cumsum(FIELD_BITS[bytepix] + np.pad(taken, ((0, 0), (1, 0))), axis=1) - FIELD_BITS[bytepix]
    length = -(-bit[:, -1] // 8)
    room = length + rng.integers(PADDING, PADDING + 40, tiles)
    start = np.cumsum(room) - room + rng.integers(0, 64)
    bits = np.zeros((start[-1] + room[-1]) * 8, "u1")

    base = start[:, None] * 8
    _put(bits, base[:, 0], pixels[:, 0], np.full(tiles, width))
    _put(bits, base + bit[:, :-1], field, np.full(field.shape, FIELD_BITS[bytepix]))
    of_pixel = np.repeat(field, block, axis=1)[:, :size]
    raw, low = of_pixel == LOW_BITS[bytepix] + 1, np.maximum(of_pixel - 1, 0)
    # A code is a run of zeros, a one and the low bits. The zeros are there already.
    run = np.where(raw | (of_pixel == 0), 0, folded >> low)
    tail = np.where(raw, width, np.where(of_pixel == 0, 0, low + 1))
    first = np.arange(size) // block * block
    end = np.cumsum(run + tail, axis=1)
    before_block = np.take_along_axis(end - run - tail, np.broadcast_to(first, end.shape), axis=1)
    end += base + np.repeat(bit[:, :-1], block, axis=1)[:, :size] + FIELD_BITS[bytepix] - before_block
    _put(bits, end - tail, np.where(raw, folded, 1 << low | folded & (1 << low) - 1), tail)
    return Streams(bytepix, block, _pad(rng, np.packbits(bits), start, length), start, length, bit, pixels)


def _pad(rng, data, start, length):
    """Replace every byte outside the streams by a random one."""
    edge = np.zeros(len(data) + 1, "i4")
    np.add.at(edge, start, 1)
    np.add.at(edge, start + length, -1)
    return np.where(np.cumsum(edge[:-1]) > 0, data, rng.integers(0, 256, len(data), "u1"))


def _known_streams(rng, streams, size, bytepix, block):
    """Streams from a file. CFITSIO decodes the pixels, and the field in front of each block tells its length."""
    length = np.array([len(s) for s in streams])
    room = length + rng.integers(PADDING, PADDING + 40, len(streams))
    start = np.cumsum(room) - room
    data = np.zeros(room.sum(), "u1")
    for at, stream in zip(start, streams, strict=True):
        data[at : at + len(stream)] = stream
    pixels = _cfitsio_integers(streams, size, bytepix, block)
    cost = _block_bits(_fold(pixels, bytepix), bytepix, block)
    bit = np.full((len(streams), cost.shape[2] + 1), 8 * bytepix)
    for b in range(cost.shape[2]):
        at = start + bit[:, b] // 8
        window = data[at].astype("i8") << 8 | data[at + 1]
        field = window >> 16 - bit[:, b] % 8 - FIELD_BITS[bytepix] & (1 << FIELD_BITS[bytepix]) - 1
        bit[:, b + 1] = bit[:, b] + FIELD_BITS[bytepix] + cost[field, np.arange(len(streams)), b]
    if (bit[:, -1] > 8 * length).any():
        raise ValueError("a stream ends before its last pixel")
    return Streams(bytepix, block, _pad(rng, data, start, length), start, length, bit, pixels)


def _cfitsio_integers(streams, size, bytepix, block):
    """What CFITSIO decodes from Rice streams, when each of them is one row of an integer image."""
    with tempfile.TemporaryDirectory() as folder:
        header = {"ZCMPTYPE": "RICE_1", "ZBITPIX": 8 * bytepix, **_rice_keywords(block, bytepix)}
        _save(f"{folder}/rows.fits", (len(streams), size), (1, size), header, {"COMPRESSED_DATA": streams})
        return fitsio.read(f"{folder}/rows.fits", ext=1).reshape(len(streams), size).astype("i8")


def _cells(streams, tile, first_block, n_px):
    """The cells of n_px pixels that start at these blocks of these tiles."""
    at = first_block * streams.block
    pixels = streams.pixels[tile[:, None], at[:, None] + np.arange(n_px)].astype("i4")
    return CellBatch(
        bytepix=streams.bytepix,
        block=streams.block,
        n_px=n_px,
        data=streams.data,
        start=streams.start[tile],
        length=streams.length[tile].astype("u4"),
        bit=streams.bit[tile, first_block].astype("u4"),
        last=streams.pixels[tile, np.maximum(at - 1, 0)].astype("i4"),
        pixels=pixels,
        end_bit=streams.bit[tile, first_block + -(-n_px // streams.block)].astype("u4"),
        end_last=pixels[:, -1].copy(),
    )


# ---- rice_cells ------------------------------------------------------------------------------------------------------

ODD_STREAMS = (
    "every number of low bits",
    "long runs of zero bits",
    "codes that fill a word to its last bits",
    "raw blocks of small differences",
    "values at the ends of the range",
    "blocks that repeat one pixel",
)
SHORT_CELLS = {16: (1, 2, 15, 17, 33, 100, 255), 32: (1, 2, 31, 33, 48, 100, 255)}  # no multiples of the block
RUNS = (7, 8, 9, 31, 32, 33, 55, 56, 57, 63, 64, 65, 127, 128, 300)  # zeros around the sizes of registers
LONGEST_RUN = 1 << 18
WORDS = (24, 32, 52, 57, 64)  # bits that a kernel has at once: 57 after a load from any byte, 52 behind a field


def _odd_streams(rng, kind, bytepix, block, tiles, size):
    """Streams that the format allows and that CFITSIO never writes, or hardly ever."""
    top, blocks, raw = (1 << 8 * bytepix) - 1, -(-size // block), LOW_BITS[bytepix] + 1
    first = _wrap(rng.integers(0, top, tiles, endpoint=True), bytepix)
    if kind == "values at the ends of the range":
        lowest = 0 if bytepix == 1 else -(top + 1) // 2
        ends = lowest + np.array([0, 1, top // 2, top // 2 + 1, top - 1, top])
        return _encode(rng, rng.choice(ends, (tiles, size)), bytepix, block)
    if kind == "blocks that repeat one pixel":
        return _encode(rng, np.repeat(first[:, None], size, axis=1), bytepix, block)
    if kind == "raw blocks of small differences":
        field, folded = np.full((tiles, blocks), raw), rng.integers(0, 6, (tiles, size))
    else:
        field = rng.permutation((np.arange(tiles * blocks) + rng.integers(raw)) % (raw + 1)).reshape(tiles, blocks)
        if kind == "long runs of zero bits":
            field[:, -1] = 1  # no low bits, which allows the longest runs
        of_pixel = np.repeat(field, block, axis=1)[:, :size]
        low = np.clip(of_pixel - 1, 0, raw - 2)
        run = rng.geometric(0.5, (tiles, size)) - 1
        if kind == "codes that fill a word to its last bits":
            run = _runs_that_fill_words(rng, low)
        elif kind == "long runs of zero bits":
            longest = np.minimum(top >> low, LONGEST_RUN)
            run = np.where(rng.random(run.shape) < 0.1, np.minimum(rng.choice(RUNS, run.shape), longest), run)
            run[np.arange(tiles), rng.integers((blocks - 1) * block, size, tiles)] = longest[:, -1]
        folded = np.minimum(run, top >> low) << low | rng.integers(0, 1 << low)
        folded = np.where(of_pixel == raw, rng.integers(0, 1 << rng.integers(1, 8 * bytepix + 1, run.shape)), folded)
        folded[of_pixel == 0] = 0
    folded[:, 0] = 0  # the first pixel has been stored raw already
    return _encode(rng, _unfold(folded, first, bytepix), bytepix, block, field)


def _runs_that_fill_words(rng, low):
    """Zeros in front of codes with these low bits, so that groups of codes are as long as a word, or nearly.

    A fast kernel reads groups of codes, and has to notice when one is longer than the bits it has. In half of the
    groups one code takes nearly all of the word, and in the others all codes take the same part of it.
    """
    group = int(rng.choice([1, 2, 3, 4, 6, 8]))
    many = low.shape[1] // group
    taken = low[:, : many * group].reshape(-1, many, group).sum(axis=2) + group
    zeros = np.maximum(rng.choice(WORDS, taken.shape) + rng.integers(-2, 3, taken.shape) - taken, 0)
    uneven, even = (rng.dirichlet(np.full(group, alike), taken.shape) for alike in (0.02, 20))
    shares = np.where(rng.random(taken.shape)[..., None] < 0.5, uneven, even)
    run = np.zeros(low.shape, "i8")
    run[:, : many * group] = rng.multinomial(zeros, shares).reshape(len(low), -1)
    return run


def _odd_cells(kind, bytepix, block, short):
    """A case: cells from the encoder's own streams. Short cells end their tile in the middle of a block."""

    def make(rng, turn):
        tiles, count = int(rng.integers(3, 12)), CELL_COUNTS[turn % len(CELL_COUNTS)]
        before = int(rng.integers(1, 9))
        if short:
            n_px = SHORT_CELLS[block][turn % len(SHORT_CELLS[block])]
            streams = _odd_streams(rng, kind, bytepix, block, tiles, before * block + n_px)
            tile, first_block = rng.integers(0, tiles, count), np.full(count, before)
        else:
            n_px, cells = block * int(rng.choice([1, 2, 4, 8, 16])), before
            if kind == "every number of low bits":  # needs a block for each of them, and a cell for each block
                tiles = max(tiles, -(-(LOW_BITS[bytepix] + 2) // (n_px // block * cells)))
                count = max(count, tiles * cells)
            streams = _odd_streams(rng, kind, bytepix, block, tiles, n_px * cells)
            tile, cell = _each_first(rng, count, tiles, cells)
            first_block = cell * (n_px // block)
        where = "the last cell of a tile, which ends in a short block" if short else "whole blocks"
        label = f"made streams with {kind}: {bytepix} bytes per pixel, blocks of {block}, cells of {n_px}, {where}"
        return label, _cells(streams, tile, first_block, n_px)

    return make


def _many_cells(bytepix):
    """A case: more cells than any table in a kernel has room for."""

    def make(rng, turn):
        block, n_px = ((16, 1), (16, 16), (32, 3), (32, 32))[turn % 4]
        count, tiles = int(np.exp(rng.uniform(np.log(513), np.log(min(MOST_CELLS, MOST_PIXELS // n_px))))), 12
        blocks = 1 if n_px < block else 8  # a short cell is the last one of its tile
        streams = _odd_streams(
            rng, "every number of low bits", bytepix, block, tiles, 7 * block + (n_px if blocks == 1 else block)
        )
        tile, cell = _each_first(rng, count, tiles, blocks)
        label = f"{count} cells in one call: {bytepix} bytes per pixel, blocks of {block}, cells of {n_px}"
        return label, _cells(streams, tile, cell + 7 * (blocks == 1), n_px)

    return make


def _long_cells(bytepix):
    """A case: a cell with more pixels than 16 bits can count."""

    def make(rng, turn):
        block, n_px = (16, 32)[turn % 2], int(rng.integers(1 << 16, MOST_PIXELS))
        streams = _odd_streams(rng, "every number of low bits", bytepix, block, 1, block + n_px)
        label = f"a long cell: {bytepix} bytes per pixel, blocks of {block}, {n_px} pixels"
        return label, _cells(streams, np.zeros(1, "i8"), np.ones(1, "i8"), n_px)

    return make


def _each_first(rng, count, tiles, cells):
    """`count` pairs (tile, cell) in random order. None comes twice before all have come once."""
    order = np.concatenate([rng.permutation(tiles * cells) for _ in range(-(-count // (tiles * cells)))])[:count]
    return order // cells, order % cells


def _survey_cells(file, hdu, which):
    """A case: cells from a real file."""

    def make(rng, turn):
        table = _tile_table(file.local, hdu)
        size, block, bytepix = math.prod(table.tile), table.block, table.bytepix
        usable = np.flatnonzero((table.sizes == size) & (table.length > 0))
        tiles = rng.choice(usable, min(24, len(usable)), replace=False)
        streams = _known_streams(rng, [table.stream(t) for t in tiles], size, bytepix, block)
        if which == "last":
            n_px = size % 128 or 128
            tile, at = rng.permutation(len(tiles)), np.full(len(tiles), size - n_px)
            special = "the last cell of each tile"
        elif which == "whole":
            n_px, count = size, min(4, len(tiles))
            tile, at = rng.choice(len(tiles), count, replace=False), np.zeros(count, "i8")
            special = "whole tiles"
        else:
            n_px = int(rng.choice([n for n in (32, 64, 128, 256, 512) if n <= size]))
            cells = size // n_px
            missing = streams.pixels == (table.blank if table.blank is not None else NULL_CODE)
            marked = [np.argmax(streams.pixels), np.argmin(streams.pixels), *np.flatnonzero(missing)[::97][:20]]
            tile, at = (np.array(marked) // size, np.array(marked) % size // n_px)
            keep = at < cells
            ends = np.repeat(np.arange(len(tiles)), 2), np.tile([0, cells - 1], len(tiles))
            others = _each_first(rng, 100, len(tiles), cells)
            tile = np.concatenate([tile[keep], ends[0], others[0]])
            at = np.concatenate([at[keep], ends[1], others[1]]) * n_px
            special = "cells at random, at both ends of a tile, with missing pixels, and with the brightest and darkest"
        label = f"{file.name} HDU {hdu}: {special}, {n_px} pixels each, {bytepix} bytes per pixel"
        return label, _cells(streams, tile, at // block, n_px)

    return make


def _written_cells(bytepix, content):
    """A case: cells from an image that CFITSIO compressed."""

    def make(rng, turn):
        size, tiles = int(rng.integers(130, 1200)), int(rng.integers(2, 20))
        image = _picture(rng, (tiles, size), {1: "u1", 2: "i2", 4: "i4"}[bytepix], content)
        with tempfile.TemporaryDirectory() as folder:
            fitsio.write(f"{folder}/image.fits", image, compress="RICE", tile_dims=[1, size])
            table = _tile_table(f"{folder}/image.fits", 1)
            streams = _known_streams(rng, [table.stream(t) for t in range(tiles)], size, bytepix, table.block)
        if not np.array_equal(streams.pixels, image):
            raise ValueError("CFITSIO does not read back what it wrote")
        n_px = table.block * int(rng.choice([1, 2, 4]))
        tile, cell = _each_first(rng, CELL_COUNTS[turn % len(CELL_COUNTS)], tiles, size // n_px)
        label = f"an image of {content}, compressed by CFITSIO: {bytepix} bytes per pixel, cells of {n_px}"
        return label, _cells(streams, tile, cell * (n_px // table.block), n_px)

    return make


def _rice_cases():
    odd = itertools.product(ODD_STREAMS, FIELD_BITS, (16, 32), (True, False))
    survey = [
        (file, hdu, which)
        for file, hdu in _survey_images()
        if _tile_table(file.local, hdu).header["ZCMPTYPE"] in ("RICE_1", "RICE_ONE")
        for which in ("random", "last", "whole")
    ]
    return (
        [_odd_cells(*case) for case in odd]
        + [case(bytepix) for case in (_many_cells, _long_cells) for bytepix in FIELD_BITS]
        + [_survey_cells(*case) for case in survey]
        + [_written_cells(*case) for case in itertools.product(FIELD_BITS, CONTENTS)]
    )


# ---- to_float32 ------------------------------------------------------------------------------------------------------

MADE_SCALES = (
    ("no scaling at all", 1.0, 0.0),
    ("an offset that makes 16-bit integers unsigned", 1.0, 32768.0),
    ("an offset that makes 32-bit integers unsigned", 1.0, 2147483648.0),
    ("a negative scale and an offset of minus zero", -0.25, -0.0),
    ("results below the smallest normal float32", 1.7e-45, 0.0),
    ("results beyond the largest float32", 1.3e30, 5.0),
    ("an offset that the scaled value nearly cancels", 1.03, 33651.13),
    ("a scale that is not a number", math.nan, 0.0),
    ("an infinite scale", math.inf, 1.0),
)
SHORT = (0, 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 33, 63)
LONG = (4099, 1000, 129, 257, 200, 500, 127, 300, 128, 700, 150, 255, 111, 70001)  # these hold all kinds of values
LENGTHS = tuple(itertools.chain(*zip(SHORT, LONG, strict=True)))


def _scaled(stored, scale, zero, dither, blank, flags):
    """The answer: the formula of the contract, in which every step is a float64 operation of its own."""
    value = stored.astype("f8")
    if dither is not None:
        value = value - dither.astype("f8")
        value = value + 0.5
    with np.errstate(all="ignore"):
        value = value * scale
        value = value + zero
        out = value.astype("f4")
    if flags & EXACT_ZERO:
        out[stored == ZERO_CODE] = 0
    if flags & HAS_BLANK:
        out[stored == blank] = np.nan
    return out


def _scale_case(about, scale, zero, dithered, flags):
    """A case: integers of every size, among them the marked ones, whether or not their flag is set."""

    def make(rng, turn):
        n = LENGTHS[turn % len(LENGTHS)]
        blank = int(rng.choice([NULL_CODE, ZERO_CODE, -2147483648, 32767, -32768, 0, 255]))
        centre = -zero / scale if scale and math.isfinite(zero / scale) and abs(zero / scale) < 2**31 else 0
        near = np.round(centre + rng.integers(-3, 4, n))
        wide = rng.integers(-(1 << 31), 1 << 31, n) >> rng.integers(0, 31, n)
        marked = rng.choice([blank, blank + 1, ZERO_CODE, ZERO_CODE + 1, -2147483648, 2147483647, 1 << 24 | 1, 0], n)
        kind = rng.choice(3, n, p=[0.3, 0.5, 0.2])
        stored = np.clip(np.choose(kind, [near, wide, marked]), -2147483648, 2147483647).astype("i4")
        dither = None
        if dithered:
            dither = np.minimum(rng.random(n).astype("f4"), np.nextafter(np.float32(1), np.float32(0)))
            dither[rng.random(n) < 0.05] = 0
        names = {0: "no flags", 1: "HAS_BLANK", 2: "EXACT_ZERO", 3: "HAS_BLANK and EXACT_ZERO"}
        label = (
            f"{about}: {n} values, scale {scale!r}, zero {zero!r}, {names[flags]}, {'' if dithered else 'not '}dithered"
        )
        values = _scaled(stored, scale, zero, dither, blank, flags)
        return label, ScaleBatch(stored, scale, zero, dither, blank, flags, values)

    return make


def _survey_scale(file, hdu):
    """A case: the scale of a real image, for one of its tiles when each has its own."""

    def make(rng, turn):
        table, tile = _tile_table(file.local, hdu), 0
        scale, zero = float(table.header.get("BSCALE", 1)), float(table.header.get("BZERO", 0))
        if table.is_quantised:
            tile = int(rng.choice(np.flatnonzero(table.length)))
            scale, zero = float(table.rows["ZSCALE"][tile]), float(table.rows["ZZERO"][tile])
        dithered = "DITHER_" in table.header.get("ZQUANTIZ", "")
        flags = HAS_BLANK | (EXACT_ZERO if table.header.get("ZQUANTIZ") == "SUBTRACTIVE_DITHER_2" else 0)
        return _scale_case(f"the scale of {file.name} HDU {hdu}, tile {tile}", scale, zero, dithered, flags)(rng, turn)

    return make


def _scale_cases():
    made = [
        _scale_case(*scale, dithered, flags)
        for scale, dithered, flags in itertools.product(MADE_SCALES, (False, True), (0, 1, 2, 3))
    ]
    return made + 3 * [_survey_scale(file, hdu) for file, hdu in _survey_images()]


# ---- FITS files ------------------------------------------------------------------------------------------------------


@dataclass
class TileTable:
    """The table behind a compressed image, read without decoding anything.

    An image without compression is described in the same way, as if every row were a tile.
    """

    header: fits.Header
    rows: np.ndarray  # one record per tile, descriptors as (length, position in the heap)
    heap: int  # where the heap starts in the file
    file: np.ndarray  # uint8, the whole file
    data_at: int  # where the table starts in the file
    header_at: int

    @property
    def shape(self):
        return self.header["ZNAXIS2"], self.header["ZNAXIS1"]

    @property
    def tile(self):
        return self.header.get("ZTILE2", 1), self.header.get("ZTILE1", self.header["ZNAXIS1"])

    @property
    def sizes(self):
        """Pixels in each tile. Those at the right and lower edge can be smaller."""
        down, across = (np.minimum(t, n - np.arange(0, n, t, "i8")) for n, t in zip(self.shape, self.tile, strict=True))
        return np.outer(down, across).ravel()

    @property
    def length(self):
        return self.rows["COMPRESSED_DATA"][:, 0].astype("i8")

    @property
    def is_quantised(self):
        return "ZSCALE" in self.rows.dtype.names

    @property
    def blank(self):
        return self.header.get("ZBLANK", self.header.get("BLANK"))

    def _parameter(self, name, default):
        named = {self.header.get(f"ZNAME{k}"): self.header.get(f"ZVAL{k}") for k in range(1, 9)}
        return named.get(name, default)

    @property
    def block(self):
        return self._parameter("BLOCKSIZE", 32)

    @property
    def bytepix(self):
        return self._parameter("BYTEPIX", 4)

    def stream(self, tile, column="COMPRESSED_DATA"):
        length, at = (int(v) for v in self.rows[column][tile])
        return self.file[self.heap + at : self.heap + at + length]


def _tile_table(path, hdu):
    with warnings.catch_warnings(), fits.open(path, disable_image_compression=True, ignore_missing_end=True) as f:
        warnings.simplefilter("ignore")
        header, place = f[hdu].header.copy(), f[hdu].fileinfo()
        columns = [(c.name, str(c.format)) for c in getattr(f[hdu], "columns", ())]
    kinds = {"P": (">i4", 2), "Q": (">i8", 2), "D": ">f8", "J": ">i4"}
    file, size = np.memmap(path, "u1", "r"), header["NAXIS1"] * header["NAXIS2"]
    if not columns:
        rows = np.zeros(header["NAXIS2"], [("COMPRESSED_DATA", ">i8", 2)])
        length = header["NAXIS1"] * abs(header["BITPIX"]) // 8
        rows["COMPRESSED_DATA"] = np.stack([np.full(len(rows), length), length * np.arange(len(rows))], axis=1)
        header["ZNAXIS1"], header["ZNAXIS2"] = header["NAXIS1"], header["NAXIS2"]
        return TileTable(header, rows, place["datLoc"], file, place["datLoc"], place["hdrLoc"])
    record = np.dtype([(name, kinds[next(k for k in form if k.isalpha())]) for name, form in columns])
    rows = np.frombuffer(file[place["datLoc"] : place["datLoc"] + size].tobytes(), record)
    heap = place["datLoc"] + header.get("THEAP", size)
    return TileTable(header, rows, heap, file, place["datLoc"], place["hdrLoc"])


def _rice_keywords(block, bytepix):
    return {"ZNAME1": "BLOCKSIZE", "ZVAL1": block, "ZNAME2": "BYTEPIX", "ZVAL2": bytepix}


def _save(path, shape, tile, header, columns, wide=False, gap=0, holes=None, far=0, before=()):
    """Write a compressed image tile by tile, with every freedom that the format leaves.

    `columns` maps names to one byte string or array per tile, which go to the heap, or to one number per tile. With
    `wide` the descriptors have 64 bits. `gap` bytes lie between the table and its heap. `holes`, a random generator,
    shuffles the heap and leaves holes in it, and `far` moves every other tile that many bytes away. `before` lists
    arrays that become images in front of this one.
    """
    in_heap = {name: values for name, values in columns.items() if not isinstance(values, np.ndarray)}
    letter = {name: "E" if any(isinstance(v, np.ndarray) and v.dtype == ">f4" for v in values) else "B"
              for name, values in in_heap.items()}  # fmt: skip
    descriptor, n = (">i8" if wide else ">i4", 2), len(next(iter(in_heap.values())))
    record = np.dtype([(name, descriptor if name in in_heap else v.dtype.str) for name, v in columns.items()])
    rows, pieces, end = np.zeros(n, record), [], 0
    for name in set(columns) - set(in_heap):
        rows[name] = columns[name]
    order = [(name, t) for name in in_heap for t in range(n) if len(in_heap[name][t])]
    for k in holes.permutation(len(order)) if holes else range(len(order)):
        name, t = order[k]
        stream = in_heap[name][t]
        at = end + (int(holes.integers(0, 50)) if holes else 0) + far * (t % 2)
        rows[name][t] = len(stream), at
        pieces.append((at, bytes(stream)))
        end = at + len(pieces[-1][1]) - far * (t % 2)

    def form(name):
        if name in in_heap:
            return f"1{'Q' if wide else 'P'}{letter[name]}({max(map(len, in_heap[name]))})"
        return {">f8": "1D", ">i4": "1J"}[columns[name].dtype.str]

    cards = [("XTENSION", "BINTABLE"), ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", record.itemsize), ("NAXIS2", n)]
    cards += [("PCOUNT", gap + end + far), ("GCOUNT", 1), ("TFIELDS", len(columns))]
    for k, name in enumerate(columns, 1):
        cards += [(f"TTYPE{k}", name), (f"TFORM{k}", form(name))]
    cards += [("THEAP", rows.nbytes + gap)] if gap else []
    cards += [("ZIMAGE", True), ("ZNAXIS", 2), ("ZNAXIS1", shape[1]), ("ZNAXIS2", shape[0])]
    cards += [("ZTILE1", tile[1]), ("ZTILE2", tile[0])] if tile else []
    fits.HDUList([fits.PrimaryHDU(), *map(fits.ImageHDU, before)]).writeto(path, overwrite=True)
    with open(path, "r+b") as f:
        f.seek(0, 2)
        f.write(fits.Header(cards + list(header.items())).tostring().encode() + rows.tobytes())
        heap = f.tell() + gap
        for at, stream in pieces:
            f.seek(heap + at)
            f.write(stream)
        f.truncate(-(-(heap + end + far) // 2880) * 2880)


def _cfitsio_image(path, hdu):
    """The whole image as CFITSIO gives it, in float32 with NaN for missing pixels."""
    with fitsio.FITS(str(path)) as f:
        header = f[hdu].read_header()
        if header["BITPIX"] == 64:  # fitsio would cut off the fractions of scaled integers
            out = np.empty(f[hdu].get_dims(), "f4")
            f[hdu]._FITS.read_image(hdu + 1, out)
        else:
            with np.errstate(invalid="ignore"):  # NumPy warns when a NaN has unusual bits
                out = f[hdu].read().astype("f4", copy=False)
        blank = header.get("ZBLANK", header.get("BLANK"))
        if header.get("ZBITPIX", header["BITPIX"]) > 0 and blank is not None:
            # fitsio does not tell CFITSIO to look for missing pixels in integers, so compare the stored ones
            f[hdu].ignore_scaling = True
            out[f[hdu][:, :] == blank] = np.nan
    return out


# ---- images that CFITSIO or this module compresses -------------------------------------------------------------------

CONTENTS = ("sky", "one value", "pure noise", "values at the ends of the range")
CONTENT_OF_TILES = "a mixture of everything"


def _picture(rng, shape, dtype, content=CONTENT_OF_TILES):
    """An image with this content, or with a patch of each kind on a sky."""
    is_float = np.dtype(dtype).kind == "f"
    low, high = (-1e4, 1e4) if is_float else (int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))
    # this is painted in float64, which cannot tell 2^63 - 1 from 2^63
    low, high = max(low, -(1 << 62)), min(high, 1 << 62)
    y, x = np.indices(shape)

    def paint(kind):
        if kind == "sky":
            level = 0.1 * high * rng.random() + 5
            noise = rng.normal(0, max(1.5, 0.003 * high * rng.random()), shape)
            sky = level * (1 + 0.1 * x / shape[1] + 0.1 * y / shape[0]) + noise
            for _ in range(3):
                distance = (y - rng.uniform(0, shape[0])) ** 2 + (x - rng.uniform(0, shape[1])) ** 2
                sky += 0.5 * high * rng.random() * np.exp(-distance / rng.uniform(1, 20))
            return sky
        if kind == "one value":
            return np.full(shape, 0 if rng.random() < 0.5 else rng.uniform(low, high))
        if kind == "pure noise":
            return rng.uniform(low, high, shape)
        return rng.choice([low, low + 1, (low + high) // 2, high - 1, high], shape).astype("f8")

    if content != CONTENT_OF_TILES:
        out = paint(content)
    else:
        out = paint("sky")
        for kind in CONTENTS[1:]:
            top, left = (int(rng.integers(0, max(1, s - s // 4))) for s in shape)
            patch = np.s_[top : top + max(1, shape[0] // 4), left : left + max(1, shape[1] // 4)]
            out[patch] = paint(kind)[patch]
    return out.astype(dtype) if is_float else np.clip(np.floor(out), low, high).astype(dtype)


def _holes(rng, shape, tile):
    """Where pixels are missing: here and there, a whole patch, and the places where counting goes wrong."""
    height, width = shape
    y, x = np.indices(shape)
    missing = rng.random(shape) < 0.01
    top, left = int(rng.integers(0, height)), int(rng.integers(0, width))
    missing[top : top + height // 4 + 1, left : left + width // 4 + 1] = True
    some = rng.random(shape) < 0.5
    missing |= some & ((x % tile[1] == tile[1] - 1) | (x % tile[1] == 0)) & (y % 3 == 0)
    missing[-1, -1] = missing[0, 0] = True
    if height * width > 2:
        missing[rng.integers(height), width - 1] = True
    return missing if not missing.all() else np.zeros(shape, bool)


def _tile_shapes(rng):
    """An image shape and a tile shape, for each way in which tiles can lie in an image: (words, shape, tile)."""
    a, b, k = (int(v) for v in rng.integers((8, 8, 2), (40, 40, 5)))
    height, width = (int(v) for v in rng.integers(60, 200, 2))
    return {
        "tiles of one row": ((height, width), (1, width)),
        "square tiles with smaller ones at the edges": ((a * k + 3, a * k + 5), (a, a)),
        "a last column of tiles that are one pixel wide": ((b * k, a * k + 1), (b, a)),
        "tiles that are one pixel wide": ((a, b), (int(rng.integers(3, 9)), 1)),
        "tiles of one column": ((height, b), (height, 1)),
        "one tile for the whole image": ((height, width), (height, width)),
        "tiles larger than the image": ((a, b), (a + 7, b + 11)),
        "flat tiles that cut rows": ((height, width), (3, 47)),
        "tiles of less than a block": ((a, b), (2, 5)),
    }


TILE_SHAPES = tuple(_tile_shapes(np.random.default_rng(0)))
SPECIAL_FLOATS = (0.0, -0.0, float(np.finfo("f4").smallest_subnormal), float(-np.finfo("f4").tiny / 3))
METHODS = ("NO_DITHER", "SUBTRACTIVE_DITHER_1", "SUBTRACTIVE_DITHER_2")
SEEDS = (1, 2, 9999, 10000)


def _written_file(dtype, codec, missing, method=None, level=4.0, shape_name=None, special="", scale=0, smooth=False):
    """A case: CFITSIO compresses an image. `level` is its number of steps per noise. Without a method it is lossless.

    `scale` and `smooth` belong to HCOMPRESS, which rounds its numbers to multiples of the scale. A positive scale is in
    units of the noise.
    """

    def make(rng, turn, path):
        name, content = shape_name or TILE_SHAPES[turn % len(TILE_SHAPES)], CONTENT_OF_TILES
        if codec == "HCOMPRESS":  # CFITSIO refuses tiles of less than 4 rows, and keeps too little room for noise
            name, content = "square tiles with smaller ones at the edges", "sky"
        shape, tile = _tile_shapes(rng)[name]
        image, holes, header = _picture(rng, shape, dtype, content), _holes(rng, shape, tile), []
        if codec == "PLIO":
            image = image & min(0xFFF, np.iinfo(dtype).max)  # CFITSIO writes past its buffer for larger values
        elif codec == "HCOMPRESS" and image.dtype.kind != "f":
            image = image >> 3
        if image.dtype.kind == "f":
            image[rng.random(shape) < 0.02] = 0  # SUBTRACTIVE_DITHER_2 keeps them exact
            for value in () if method else SPECIAL_FLOATS:
                image[rng.random(shape) < 0.02] = value
        if missing and image.dtype.kind == "f":
            image[holes] = np.nan
        elif missing:
            blank = int(rng.choice([np.iinfo(dtype).min, np.iinfo(dtype).max, 7]))
            image[image == blank] = blank ^ 1
            image[holes] = blank
            header = [{"name": "BLANK", "value": blank}]
        if special == "GZIP tiles":  # a value so large that no step fits makes CFITSIO fall back to GZIP
            image[rng.random(shape) < 1 / (tile[0] * tile[1])] = 1e30
            image[tuple(rng.integers(0, shape))] = 1e30
        options = {}
        if method:
            seed = SEEDS[turn % len(SEEDS)] if turn % 2 else int(rng.integers(1, 10001))
            options = {"qlevel": level, "qmethod": method, "dither_seed": seed}
        elif image.dtype.kind == "f":
            options = {"qlevel": 0}
        if codec == "HCOMPRESS":
            options |= {"hcomp_scale": scale, "hcomp_smooth": smooth}
        fitsio.write(str(path), image, header=header, compress=codec, tile_dims=list(tile), clobber=True, **options)
        lost = f", missing pixels as {'NaN' if image.dtype.kind == 'f' else f'BLANK = {blank}'}" if missing else ""
        how = f" with {method}" if method else ""
        with_what = f", {special} among them" if special else ""
        with_what += f", SCALE {scale:g} and {'' if smooth else 'no '}smoothing" if scale else ""
        return f"{codec} of {np.dtype(dtype).name}{how}, {name} ({tile[0]} x {tile[1]}){with_what}{lost}", 1

    return make


def _long_tiles(method):
    """A case: tiles in which the random sequence of 10,000 numbers starts again more than once."""

    def make(rng, turn, path):
        shape = int(rng.integers(3, 6)), int(rng.integers(21000, 26000))
        image = _picture(rng, shape, "f4", "sky")
        image[_holes(rng, shape, (1, shape[1]))] = np.nan
        options = {"qlevel": 4.0, "qmethod": method, "dither_seed": int(rng.integers(9990, 10001))}
        fitsio.write(str(path), image, compress="RICE", tile_dims=[1, shape[1]], clobber=True, **options)
        return f"RICE with {method}, tiles of {shape[1]} pixels, longer than the random sequence", 1

    return make


def _plain_file(dtype, scaling=None, missing=False, in_extension=False):
    """A case: an image without compression. `scaling` is (BSCALE, BZERO)."""

    def make(rng, turn, path):
        shape = (1, 1) if turn % 7 == 0 else tuple(int(n) for n in rng.integers((1, 1), (120, 200)))
        image, header = _picture(rng, shape, dtype), fits.Header()
        if missing:
            blank = int(rng.choice([np.iinfo(dtype).min, np.iinfo(dtype).max, 7]))
            image[image == blank] = blank ^ 1
            image[_holes(rng, shape, (1, shape[1]))] = blank
        elif image.dtype.kind == "f":
            for value in (np.nan, np.inf, -np.inf, *SPECIAL_FLOATS):
                image[rng.random(shape) < 0.02] = value
            # a missing pixel can have any bits after its exponent, and even a sign
            odd, bits = rng.random(shape) < 0.02, image.view(image.dtype.str.replace("f", "u"))
            exponent = 0xFF800000 if dtype == "f4" else 0xFFF0000000000000
            bits[odd] = exponent | rng.integers(1, 1 << (23 if dtype == "f4" else 52), odd.sum(), "u8")
        hdu = (fits.ImageHDU if in_extension else fits.PrimaryHDU)(image, header)
        if scaling:
            hdu.header["BSCALE"], hdu.header["BZERO"] = scaling
        if missing:
            hdu.header["BLANK"] = blank
        others = [fits.PrimaryHDU(), fits.ImageHDU(np.arange(9, dtype="i2"))] if in_extension else []
        fits.HDUList([*others, hdu]).writeto(path, overwrite=True)
        words = f"an image of {np.dtype(dtype).name} without compression, in {'an extension' if others else 'HDU 0'}"
        words += f", BSCALE = {scaling[0]} and BZERO = {scaling[1]}" if scaling else ""
        return words + (f", missing pixels as BLANK = {blank}" if missing else ""), len(others)

    return make


def _plain_cases():
    """The same as `_file_cases`, for images without compression."""
    integers = ("u1", "i2", "i4", "i8")
    cases = [_plain_file(dtype, missing=True) for dtype in integers]
    cases += [_plain_file(dtype, (0.37, -7.25), missing=True, in_extension=True) for dtype in integers]
    cases += [_plain_file(dtype, in_extension=dtype != "i2") for dtype in integers]
    cases += [_plain_file(dtype, in_extension=True) for dtype in ("u2", "u4", "i1")]  # astropy adds BZERO
    cases += [_plain_file(dtype, scaling) for dtype in ("f4", "f8") for scaling in (None, (-2.5, 1e3))]
    return cases


def _tiny_image(shape, dtype):
    def make(rng, turn, path):
        options = {"qlevel": 4.0, "qmethod": METHODS[1], "dither_seed": 10000} if dtype == "f4" else {}
        fitsio.write(str(path), _picture(rng, shape, dtype), compress="RICE", clobber=True, **options)
        return f"an image of {shape[0]} x {shape[1]} pixels, {dtype}", 1

    return make


def _own_file(bitpix, bytepix, block, method=None):
    """A case: an image from the encoder above, whose blocks use any field that keeps the runs short."""

    def make(rng, turn, path):
        name = TILE_SHAPES[turn % len(TILE_SHAPES)]
        shape, tile = _tile_shapes(rng)[name]
        stored = _picture(rng, shape, {1: "u1", 2: "i2", 4: "i4"}[bytepix])
        if bitpix > 0:  # the stored integers have to fit BITPIX as well
            stored = np.clip(stored, 0 if bitpix == 8 else -(1 << bitpix - 1), (1 << bitpix - (bitpix != 8)) - 1)
        holes, header, columns = _holes(rng, shape, tile), {}, {}
        if bitpix < 0:
            stored = stored >> 8
            stored[holes] = NULL_CODE
            stored[rng.random(shape) < 0.02] = ZERO_CODE
            header = {"ZQUANTIZ": method, "ZDITHER0": SEEDS[turn % len(SEEDS)], "ZBLANK": NULL_CODE}
            columns = {"ZSCALE": None, "ZZERO": None}
        streams = _encode_tiles(rng, stored.astype("i8"), tile, bytepix, block)
        if columns:
            columns = {"ZSCALE": rng.uniform(1e-4, 1, len(streams)).astype(">f8")}
            columns["ZZERO"] = rng.normal(0, 100, len(streams)).astype(">f8")
        header = {"ZCMPTYPE": "RICE_1", "ZBITPIX": bitpix, **_rice_keywords(block, bytepix), **header}
        _save(path, shape, tile, header, {"COMPRESSED_DATA": streams, **columns})
        how = f"BITPIX {bitpix}, BYTEPIX {bytepix}, BLOCKSIZE {block}{', ' + method if method else ''}"
        return f"RICE that CFITSIO reads but never writes: {how}, {name} ({tile[0]} x {tile[1]})", 1

    return make


def _encode_tiles(rng, stored, tile, bytepix, block):
    """The streams of an image, tile by tile."""
    corners = list(itertools.product(range(0, stored.shape[0], tile[0]), range(0, stored.shape[1], tile[1])))
    tiles = [stored[y : y + tile[0], x : x + tile[1]].ravel() for y, x in corners]
    out = [b""] * len(tiles)
    for size in {len(t) for t in tiles}:
        group = [k for k, t in enumerate(tiles) if len(t) == size]
        pixels = np.stack([tiles[k] for k in group])
        cost = _block_bits(_fold(pixels, bytepix), bytepix, block)
        fits_in = cost <= np.min(cost, axis=0) + 40 * block
        field = np.argmax(rng.random(cost.shape) * fits_in, axis=0)
        coded = _encode(rng, pixels, bytepix, block, field)
        for k, at, length in zip(group, coded.start, coded.length, strict=True):
            out[k] = coded.data[at : at + length].tobytes()
    return out


# Ways to change a file without changing its pixels. Each returns what `_save` has to do differently.


def _wide(table, header, columns, rng):
    return {"wide": True}


def _gap(table, header, columns, rng):
    # longer than the padding at the end of the file, so that a heap that is taken to be PCOUNT long passes the end
    return {"gap": int(rng.integers(2880, 9000))}


def _shuffled(table, header, columns, rng):
    return {"holes": rng}


def _far_apart(table, header, columns, rng):
    return {"wide": True, "far": (1 << 32) + int(rng.integers(0, 9999))}


def _behind_others(table, header, columns, rng):
    return {"before": [rng.integers(0, 99, (7, 11), "i2"), rng.random((3, 5), "f4")]}


def _no_tile(table, header, columns, rng):
    return {"tile": None}


def _reordered(table, header, columns, rng):
    for name in list(columns)[::-1]:
        columns[name] = columns.pop(name)


def _no_bytepix(table, header, columns, rng):
    del header["ZNAME2"], header["ZVAL2"]


def _no_names(table, header, columns, rng):
    del header["ZNAME1"], header["ZNAME2"], header["ZVAL2"]  # ZVAL1 stays, because CFITSIO refuses files without it


def _noisebit(table, header, columns, rng):
    header.update({"ZNAME2": "NOISEBIT", "ZVAL2": 2})


def _swapped_names(table, header, columns, rng):
    header.update({"ZNAME1": "BYTEPIX", "ZVAL1": table.bytepix, "ZNAME2": "BLOCKSIZE", "ZVAL2": table.block})


def _no_method(table, header, columns, rng):
    del header["ZQUANTIZ"]


def _no_seed(table, header, columns, rng):
    del header["ZDITHER0"]


def _blank_column(table, header, columns, rng):
    columns["ZBLANK"] = np.full(len(table.rows), header.pop("ZBLANK"), ">i4")


def _scale_on_top(table, header, columns, rng):
    if any(columns.get("GZIP_COMPRESSED_DATA", ())):
        raise _NoReference  # CFITSIO forgets BSCALE and BZERO for these tiles, see rule 6 of the contract
    header.update({"BSCALE": 2.5, "BZERO": -7.25})


def _uncompressed(table, header, columns, rng):
    packed = columns.pop("GZIP_COMPRESSED_DATA")
    columns["UNCOMPRESSED_DATA"] = [np.frombuffer(gzip.decompress(tile) if tile else b"", ">f4") for tile in packed]


ROWS = "tiles of one row"
LAYOUTS = (  # words, what to change, and the image to change it in
    ("64-bit descriptors", _wide, {"dtype": "i2"}),
    ("a gap between the table and its heap (THEAP)", _gap, {"method": METHODS[1]}),
    ("a heap in random order with holes in it", _shuffled, {"method": METHODS[2]}),
    ("the columns in reverse order", _reordered, {"method": METHODS[2]}),
    ("two images in front of it", _behind_others, {"dtype": "i2"}),
    ("no BYTEPIX, which means 4", _no_bytepix, {"dtype": "i4"}),
    ("neither BLOCKSIZE nor BYTEPIX, which means 32 and 4", _no_names, {"dtype": "i4"}),
    ("BYTEPIX named before BLOCKSIZE", _swapped_names, {"dtype": "i2"}),
    ("NOISEBIT in the place of BYTEPIX, as in very old files", _noisebit, {"method": METHODS[0]}),
    ("no ZTILE1 and ZTILE2, which means tiles of one row", _no_tile, {"dtype": "i2", "shape_name": ROWS}),
    ("no ZQUANTIZ, which means no dithering", _no_method, {"method": METHODS[0]}),
    ("no ZDITHER0, which means 1", _no_seed, {"method": METHODS[1]}),
    ("a column ZBLANK in place of the keyword", _blank_column, {"method": METHODS[0]}),
    ("BSCALE and BZERO on top of the scale of each tile", _scale_on_top, {"method": METHODS[2]}),
    ("tiles in a column UNCOMPRESSED_DATA", _uncompressed, {"method": METHODS[1], "special": "GZIP tiles"}),
    ("a file of more than 4 GB, most of which is a hole", _far_apart, {"method": METHODS[2]}),
)


class _NoReference(Exception):
    """CFITSIO does not give the right answer for this file."""


def _new_layout(words, change, image):
    """A case: a file from CFITSIO, laid out in another way that the standard allows."""

    def make(rng, turn, path):
        original = path.with_suffix(".tmp")
        shapes = ("square tiles with smaller ones at the edges", "flat tiles that cut rows", ROWS)
        image_of = {"dtype": "f4", "shape_name": shapes[turn % len(shapes)], "missing": "method" in image, **image}
        label, hdu = _written_file(codec="RICE", **image_of)(rng, turn, original)
        table = _tile_table(original, hdu)
        header = {k: v for k, v in table.header.items() if k.startswith(("Z", "B")) and k not in _STRUCTURE}
        columns = {
            name: [table.stream(t, name).tobytes() for t in range(len(table.rows))]
            if table.rows[name].ndim == 2
            else table.rows[name]
            for name in table.rows.dtype.names
        }
        original.unlink()
        try:
            layout = {"tile": table.tile, **(change(table, header, columns, rng) or {})}
        except _NoReference:
            return make(rng, turn, path)
        _save(path, table.shape, header=header, columns=columns, **layout)
        return f"{label}, with {words}", 1 + len(layout.get("before", ()))

    return make


_STRUCTURE = ("BITPIX", "ZIMAGE", "ZNAXIS", "ZNAXIS1", "ZNAXIS2", "ZTILE1", "ZTILE2", "ZTENSION", "ZPCOUNT", "ZGCOUNT")


def _file_cases(small=False):
    """Every synthetic file: functions of (rng, turn, path) that write it and return its label and HDU."""
    narrow = "a last column of tiles that are one pixel wide"
    cases = [_written_file(dtype, "RICE", lost) for dtype in ("u1", "i2", "u2", "i4", "u4") for lost in (False, True)
             if not (lost and dtype.startswith("u") and dtype != "u1")]  # fmt: skip
    cases += [_written_file("f4", "RICE", lost, method) for method in METHODS for lost in (False, True)]
    cases += [_written_file("f8", "RICE", True, method, level=16.0) for method in METHODS]
    cases += [_written_file("f4", "RICE", True, method, special="GZIP tiles") for method in METHODS]
    cases += [_written_file("i2", "RICE", True, shape_name=narrow)]
    cases += [_written_file("f4", "RICE", True, method, shape_name=narrow) for method in METHODS]
    cases += [_written_file(dtype, "GZIP", True) for dtype in ("u1", "i2", "i4", "f4")]
    cases += [_written_file(dtype, "GZIP_2", True) for dtype in ("i2", "i4", "f8")]
    cases += [_written_file("f4", codec, True, METHODS[1]) for codec in ("GZIP", "GZIP_2")]
    cases += [_written_file(dtype, "HCOMPRESS", False) for dtype in ("u1", "i2")]
    cases += [_written_file("f4", "HCOMPRESS", False, METHODS[1])]
    for dtype, smooth in (("i2", False), ("i2", True), ("i4", False), ("i4", True)):
        cases.append(_written_file(dtype, "HCOMPRESS", False, scale=-9 if dtype == "i2" else 2, smooth=smooth))
    cases += [_written_file("f4", "GZIP_2", True), _written_file("f8", "GZIP", True)]
    cases += [_written_file(dtype, "PLIO", False) for dtype in ("u1", "i2", "i4")]
    cases += [_long_tiles(method) for method in METHODS[1:]]
    cases += [_tiny_image(shape, dtype) for shape in ((1, 1), (1, 50), (50, 1)) for dtype in ("i2", "f4")]
    own = [(8, 1), (16, 2), (32, 4), (16, 4), (8, 4)]
    cases += [_own_file(bitpix, bytepix, block) for bitpix, bytepix in own for block in (16, 32)]
    cases += [_own_file(-32, 4, 16, method) for method in METHODS]
    return cases + [_new_layout(*layout) for layout in LAYOUTS if not (small and layout[1] is _far_apart)]


# ---- hcompress_boxes -------------------------------------------------------------------------------------------------

HEADER, PLANES_AT = 25, 22  # bytes in front of the bit planes, and which of them say how many planes there are
NODE_BITS = np.array([6, 3, 3, 4, 3, 4, 5, 5, 3, 5, 4, 5, 4, 5, 6, 4])  # how long the code of each node of a tree is
NODE_CODES = np.array([0x3E, 0, 1, 8, 2, 9, 0x1A, 0x1B, 3, 0x1C, 0xA, 0x1D, 0xB, 0x1E, 0x3F, 0xC])
NUMBERS = (
    "nothing but one value",
    "a few differences",
    "noise",
    "differences of every size",
    "numbers that overflow",
    "nodes that hold no one",
)
TILE_SIDES = (2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 33, 63, 64, 65, 100, 127, 128, 129, 130, 200, 257)
SCALES = (0, 1, 2, 3, 40, 1001)


def _nodes(ones):
    """What the nodes above a level hold, four bits each: the upper left child highest, the lower right one lowest."""
    rows, columns = ones.shape
    even = np.zeros((rows + rows % 2, columns + columns % 2), "u1")
    even[:rows, :columns] = ones
    return 8 * even[::2, ::2] + 4 * even[::2, 1::2] + 2 * even[1::2, ::2] + even[1::2, 1::2]


def _encode_plane(rng, ones, rare):
    """One bit plane as a tree or a bitmap: values, and their numbers of bits. CFITSIO takes the shorter one.

    With `rare`, trees also have nodes that hold no one, which CFITSIO never writes.
    """
    if rng.random() < 0.3:
        nodes = _nodes(ones).ravel()
        return np.append(0, nodes), np.full(len(nodes) + 1, 4)
    levels = []  # from the bottom to the root
    for _ in range(max((max(ones.shape) - 1).bit_length(), 1)):
        nodes = _nodes(ones)
        ones = (nodes > 0) | (rng.random(nodes.shape) < 0.05) if rare else nodes > 0
        levels.append(nodes[ones][::-1])
    levels[-1] = nodes.ravel()  # the root is there in any case
    nodes = np.concatenate(levels[::-1])
    return np.append(15, NODE_CODES[nodes]), np.append(4, NODE_BITS[nodes])


def _encode_tile(rng, numbers, scale, total, rare=False):
    """An HCOMPRESS_1 stream: the sum of all pixels, and the array of differences, which are multiples of `scale`."""
    rows, columns = numbers.shape
    half, middle = -(-rows // 2), -(-columns // 2)
    quarters = [abs(part) for side in np.split(numbers, [half]) for part in np.split(side, [middle], axis=1)]
    most = [int(quarter.max()).bit_length() for quarter in quarters]
    planes = most[0], max(most[1:3]), most[3]
    codes = [
        _encode_plane(rng, quarter >> plane & 1, rare)
        for quarter, count in zip(quarters, (planes[0], planes[1], planes[1], planes[2]), strict=True)
        for plane in reversed(range(count))
    ]
    values, widths = (np.concatenate([*(code[k] for code in codes), [end]]) for k, end in ((0, 0), (1, 4)))
    ends = np.cumsum(widths)
    bits = np.zeros(ends[-1], "u1")
    _put(bits, ends - widths, values, widths)
    header = struct.pack(">HiiiqBBB", 0xDD99, rows, columns, scale, total, *planes)
    signs = numbers[numbers != 0] < 0
    return np.frombuffer(header + np.packbits(bits).tobytes() + np.packbits(signs).tobytes(), "u1")


def _odd_tile(rng, kind, shape, wide, scale):
    """A stream with one of NUMBERS."""
    bits = 63 if wide else 31
    room = max(bits - 1 - max(shape).bit_length() * 2 - scale.bit_length(), 1)  # for the sum of all pixels
    if kind == "numbers that overflow":
        size = rng.integers(0, 1 << bits, shape) >> rng.integers(0, bits, shape)
        total = int(rng.integers(-(1 << 63), 1 << 63))
    else:
        some = {"a few differences": (0.998, 8), "noise": (0.1, 5)}
        zeros, top = some.get(kind, (0.5, 1 + rng.integers(min(room, 40))))
        size = rng.integers(0, 1 << top, shape) >> rng.integers(0, top, shape)
        size[rng.random(shape) < zeros] = 0
        total = int(rng.integers(-1 << room, 1 << room))
    if kind == "nothing but one value":
        size[:] = 0
    numbers = np.where(rng.random(shape) < 0.5, -size, size)
    return _encode_tile(rng, numbers, scale, total, kind == "nodes that hold no one")


def _cfitsio_tiles(streams, shape, flags):
    """What CFITSIO decodes from HCOMPRESS_1 streams, when they are the tiles of one image."""
    with tempfile.TemporaryDirectory() as folder:
        header = {"ZCMPTYPE": "HCOMPRESS_1", "ZBITPIX": 32 if flags & WIDE else 16}
        header |= {"ZNAME1": "SCALE", "ZVAL1": 0, "ZNAME2": "SMOOTH", "ZVAL2": flags & SMOOTH}
        whole, path = (len(streams) * shape[0], shape[1]), f"{folder}/tiles.fits"
        _save(path, whole, shape, header, {"COMPRESSED_DATA": streams})
        pixels = np.empty(whole, "i4")
        with fitsio.FITS(path) as f:
            f[1]._FITS.read_image(2, pixels)
        return pixels.reshape(-1, *shape)


def _streams_of(rng, streams):
    """The first three fields of a BoxBatch: these streams with random bytes between them, where each starts, and its
    length."""
    length = np.array([len(stream) for stream in streams])
    room = length + rng.integers(PADDING, PADDING + 40, len(streams))
    start = np.cumsum(room) - room
    data = rng.integers(0, 256, room.sum(), "u1")
    for at, stream in zip(start, streams, strict=True):
        data[at : at + len(stream)] = stream
    return data, start, length.astype("u4")


def _boxes(rng, tiles, flags):
    """A call with a few boxes from each of these tiles, which are pairs (stream, pixels). Some leave gaps in `out`."""
    data, start, length = _streams_of(rng, [stream for stream, _ in tiles])
    which = rng.permutation(np.repeat(np.arange(len(tiles)), rng.integers(1, 5, len(tiles))))
    shape = np.array([pixels.shape for _, pixels in tiles])[which]
    most = np.select([rng.random(shape.shape) < p for p in (0.3, 0.45, 0.7)], [shape, 1, np.minimum(shape, 9)], shape)
    size = rng.integers(np.where(rng.random(shape.shape) < 0.3, most, 1), most + 1)
    corner = rng.integers(0, shape - size + 1)
    pitch = size[:, 1] + rng.integers(0, 4, len(which)) * rng.integers(0, 9, len(which))
    taken = (size[:, 0] - 1) * pitch + size[:, 1] + rng.integers(0, 9, len(which))
    wanted = zip(which, corner, corner + size, strict=True)
    pixels = np.concatenate([tiles[k][1][y:bottom, x:right].ravel() for k, (y, x), (bottom, right) in wanted])
    where = shape.astype("i4"), corner.astype("i4"), size.astype("i4"), np.cumsum(taken) - taken, pitch
    return BoxBatch(flags, data, start[which], length[which], *where, pixels)


def _made_boxes(kind, flags):
    """A case: tiles from the encoder above. Those of one call have different shapes."""

    def make(rng, turn):
        tiles, scale = [], SCALES[turn % len(SCALES)]
        for k in range(int(rng.integers(1, 4))):
            shape = TILE_SIDES[(turn + k) % len(TILE_SIDES)], int(rng.choice(TILE_SIDES))
            shape = (int(rng.choice([2, 3, 16])), int(rng.integers(1000, 4000))) if rng.random() < 0.05 else shape
            shape = shape[:: rng.choice([1, -1])]
            streams = [_odd_tile(rng, kind, shape, flags & WIDE, scale) for _ in range(int(rng.integers(1, 3)))]
            tiles += zip(streams, _cfitsio_tiles(streams, shape, flags), strict=True)
        shapes = ", ".join(sorted({"{} x {}".format(*pixels.shape) for _, pixels in tiles}))
        return f"{_how(flags, scale)} with {kind}: made tiles of {shapes}", _boxes(rng, tiles, flags)

    return make


def _how(flags, scale):
    smooth = "with" if flags & SMOOTH else "without"
    return f"{64 if flags & WIDE else 32} bits, SCALE {scale} {smooth} smoothing,"


def _written_boxes(dtype, flags, scale):
    """A case: tiles of an image that CFITSIO compressed. It refuses small tiles with more bits per pixel than these."""
    unused = {"u1": 4, "i2": 6, "i4": 10}[dtype]

    def make(rng, turn):
        tile = rng.integers(8, 200, 2)
        image = _picture(rng, tile * rng.integers(1, 4, 2), dtype, "sky") >> unused
        with tempfile.TemporaryDirectory() as folder:
            options = {"hcomp_scale": scale, "hcomp_smooth": flags & SMOOTH, "tile_dims": tile.tolist()}
            fitsio.write(f"{folder}/image.fits", image, compress="HCOMPRESS", **options)
            table = _tile_table(f"{folder}/image.fits", 1)
            streams = [table.stream(t) for t in range(len(table.rows))]
        label = f"{_how(flags, scale)} with a sky: tiles of {tile[0]} x {tile[1]}, compressed by CFITSIO"
        tiles = zip(streams, _cfitsio_tiles(streams, tuple(tile.tolist()), flags), strict=True)
        return label, _boxes(rng, list(tiles), flags)

    return make


def _survey_boxes(file, hdu, most):
    """A case: a cutout from a real image, with a box for each tile that it touches. It has up to `most` tiles and a bit
    on each side."""

    def make(rng, turn):
        table = _tile_table(file.local, hdu)
        shape, tile = np.array(table.shape), np.array(table.tile)
        size = np.minimum(rng.integers(1, most * tile + 1) if turn % 2 else most * tile, shape)
        corner = rng.integers(0, shape - size + 1)
        (y, x), (bottom, right) = corner.tolist(), (corner + size).tolist()
        with fitsio.FITS(file.local) as f:
            f[hdu].ignore_scaling = True
            picture = f[hdu][y:bottom, x:right].astype("i4")
        tiles, places = boxes_of_cutout(corner, size, tile, shape)
        streams = [table.stream(t) for t in tiles @ (-(-shape[1] // tile[1]), 1)]
        flags = SMOOTH * bool(table._parameter("SMOOTH", 0)) | WIDE * (table.header["ZBITPIX"] not in (8, 16))
        batch = BoxBatch(flags, *_streams_of(rng, streams), **places, pixels=None)
        batch.pixels = picture.ravel()[batch.places()]
        return f"{file.name} HDU {hdu}: a cutout of {size[0]} x {size[1]} pixels", batch

    return make


def _box_cases():
    flags = 0, SMOOTH, WIDE, SMOOTH | WIDE
    survey = [
        (file, hdu, most)
        for file, hdu in _survey_images()
        if _tile_table(file.local, hdu).header["ZCMPTYPE"] == "HCOMPRESS_1"
        for most in (2, 4)
    ]
    written = [("u1", 0, 0), ("i2", 0, 0), ("i4", WIDE, 0)]
    written += [(dtype, wide | smooth, 9) for dtype, wide in (("i2", 0), ("i4", WIDE)) for smooth in (0, SMOOTH)]
    made = itertools.product(NUMBERS, flags)
    return (  # where numbers overflow and are smoothed, CFITSIO can give other pixels than the contract
        [_made_boxes(kind, how) for kind, how in made if kind != "numbers that overflow" or not how & SMOOTH]
        + [_written_boxes(*case) for case in written]
        + 2 * [_survey_boxes(*case) for case in survey]
    )


# ---- image_cutouts ---------------------------------------------------------------------------------------------------


def _places(rng, shape, tile, height, width, special, n):
    """Corners of n cutouts: at the corners of the image, across tile borders, around special pixels, and at random."""
    room = np.array(shape) - (height, width)
    corners = [(0, 0), (0, room[1]), (room[0], 0), (room[0], room[1])]
    for y, x in special:
        corners.append((y - rng.integers(0, height), x - rng.integers(0, width)))
    for _ in range(n // 3):
        y, x = (int(rng.integers(0, -(-s // t) + 1)) * t for s, t in zip(shape, tile, strict=True))
        corners.append((y - rng.integers(0, height + 1), x - rng.integers(0, width + 1)))
    while len(corners) < n:
        corners.append((rng.integers(0, room[0] + 1), rng.integers(0, room[1] + 1)))
    return np.clip(np.array(corners, "i8")[rng.permutation(len(corners))], 0, room)


def _special_pixels(rng, image, table):
    """Missing pixels, the brightest one, and one in each tile whose stream is unusually short, long or elsewhere."""
    missing = np.flatnonzero(np.isnan(image))
    pixels = list(rng.choice(missing, 8)) if len(missing) else []
    if len(missing) < image.size:
        pixels.append(np.nanargmax(image) if len(missing) else np.argmax(image))
    places = [divmod(int(p), image.shape[1]) for p in pixels]
    across, length = -(-table.shape[1] // table.tile[1]), table.length
    for t in [np.argmin(length), np.argmax(length), *rng.permutation(np.flatnonzero(length == 0))[:3]]:
        corner = np.array(divmod(int(t), across)) * table.tile
        places.append(np.minimum(corner + rng.integers(0, table.tile), np.array(table.shape) - 1))
    return places


def _batch(rng, label, path, hdu, image, table, special, height, width, n):
    corners = _places(rng, image.shape, table.tile, height, width, special, n)
    cutouts = np.stack([image[y : y + height, x : x + width] for y, x in corners])
    return (
        f"{label}: {len(corners)} cutouts of {height} x {width}",
        CutoutBatch(str(path), hdu, corners, height, width, cutouts),
    )


def _survey_file(file, hdu):
    """A source: four batches from a real image."""

    def batches(rng, turn, folder):
        image, table = _cfitsio_image(file.local, hdu), _tile_table(file.local, hdu)
        special, some = _special_pixels(rng, image, table), rng.integers(2, 300, 2).tolist()
        for height, width, n in ((1, 1, 60), (64, 64, 40), (int(rng.integers(1, 4)), image.shape[1], 4), (*some, 16)):
            yield _batch(rng, f"{file.name} HDU {hdu}", file.local, hdu, image, table, special, height, width, n)

    return batches


def _made_file(case):
    """A source: the whole of a synthetic image, and pieces of it."""

    def batches(rng, turn, folder):
        path = folder / f"probe-{rng.bytes(8).hex()}.fits"
        label, hdu = case(rng, turn, path)
        image, table = _cfitsio_image(path, hdu), _tile_table(path, hdu)
        rows, columns = image.shape
        yield (
            f"{label}: the whole image of {rows} x {columns}",
            CutoutBatch(str(path), hdu, np.zeros((1, 2), "i8"), rows, columns, image[None]),
        )
        some = int(rng.integers(1, rows + 1)), int(rng.integers(1, min(columns, 300) + 1))
        height, width = ((1, 1), some, (1, columns), some, (rows, 1))[turn % 5]
        yield _batch(rng, label, path, hdu, image, table, _special_pixels(rng, image, table), height, width, 30)

    return batches


def _survey_images():
    """(file, HDU) of every image in the corpus that is not slow. Of files that are alike, only the first."""
    images = [f for f in corpus.files() if not (f.table or f.like or f.slow)]
    missing = [f.name for f in images if not f.is_here]
    if missing:
        raise FileNotFoundError(f"probes need {', '.join(missing)}: run `python -m gate corpus fetch`")
    return [(f, hdu) for f in images for hdu in f.hdus]


# ---- damage ----------------------------------------------------------------------------------------------------------


def _damage_cells(rng, batch, kind):
    """The batch with this kind of damage, without answers."""
    n = len(batch.start)
    data, length, bit, last = (a.copy() for a in (batch.data, batch.length, batch.bit, batch.last))
    pick = rng.integers(0, n, max(1, n // 2))
    # damage where a cell will look: between its first bit and the end of its stream
    from_byte = np.minimum(bit[pick] // 8, length[pick] - 1)
    at = batch.start[pick] + from_byte + (rng.random(len(pick)) * (length[pick] - from_byte)).astype("i8")
    if kind == "flipped bits":
        data[at] ^= np.uint8(1) << rng.integers(0, 8, len(at), "u1")
    elif kind == "overwritten bytes":
        for a in at:
            data[a : a + 8] = rng.integers(0, 256, len(data[a : a + 8]), "u1")
    elif kind == "streams that are cut":
        length[pick] = (length[pick] * rng.random(len(pick))).astype("u4")
    elif kind == "states past the end of the stream":
        beyond = length[pick].astype("i8") * 8 + rng.choice([-1, 0, 1, 7, 8, 63, 64, 65, 4096], len(pick))
        bit[pick] = np.where(rng.random(len(pick)) < 0.3, rng.choice([2**31 - 1, 2**31, 2**32 - 1], len(pick)), beyond)
    elif kind == "states inside a code, with a wrong last pixel":
        bit[pick] = (rng.random(len(pick)) * length[pick] * 8).astype("u4")
        last[pick] = rng.integers(-(1 << 31), 1 << 31, len(pick))
    elif kind == "random bytes":
        data = rng.integers(0, 256, len(data), "u1")
    elif kind == "nothing but zeros":
        data[:] = 0
    elif kind == "nothing but ones":
        data[:] = 255
    else:
        length[:] = 0
    return replace(batch, data=data, length=length, bit=bit, last=last, pixels=None, end_bit=None, end_last=None)


CELL_DAMAGE = (
    "flipped bits",
    "overwritten bytes",
    "streams that are cut",
    "states past the end of the stream",
    "states inside a code, with a wrong last pixel",
    "random bytes",
    "nothing but zeros",
    "nothing but ones",
    "streams of no bytes",
)


def _damage_boxes(rng, batch, kind):
    """The batch with this kind of damage, without answers."""
    data, length, tile = batch.data.copy(), batch.length.copy(), batch.tile.copy()
    k = int(rng.integers(len(length)))
    start, end = int(batch.start[k]), int(batch.start[k]) + int(length[k])
    body, header = start + HEADER, data[start : start + HEADER]
    some = rng.integers(body, end, int(rng.integers(1, 5)))
    if kind == "flipped bits":
        data[some] ^= np.uint8(1) << rng.integers(0, 8, len(some), "u1")
    elif kind == "overwritten bytes":
        for at in some:
            data[at : min(at + 8, end)] = rng.integers(0, 256, min(8, end - at), "u1")
    elif kind == "a stream that is cut":
        length[k] = rng.integers(0, length[k])
    elif kind == "a stream that is cut near its end":
        length[k] -= rng.integers(1, min(4, length[k]))
    elif kind == "random bytes":
        data[body:end] = rng.integers(0, 256, end - body, "u1")
    elif kind == "nothing but zeros":
        data[int(some[0]) : end] = 0
    elif kind == "nothing but ones":
        data[int(some[0]) : end] = 255
    elif kind == "a wrong number of bit planes":
        header[PLANES_AT + rng.integers(3)] = rng.choice([0, 1, 5, 30, 31, 32, 62, 63, 64, 255])
    elif kind == "a wrong scale or sum":
        header[rng.integers(10, PLANES_AT)] = rng.integers(256)
    elif kind == "a wrong magic number":
        header[rng.integers(2)] ^= np.uint8(1) << rng.integers(0, 8, dtype="u1")
    elif kind == "a tile of another shape":  # that still has room for the box, because the caller sees to this
        tile[k] = np.maximum(rng.choice([1, 2, 300, (1 << 22) + 1, (1 << 31) - 1], 2), batch.corner[k] + batch.size[k])
        if (tile[k] < 1000).all() and rng.random() < 0.7:  # the stream says the same
            header[2:10] = tile[k].astype(">i4").view("u1")
    elif kind == "a tile that is too large":
        tile[k] = ((1 << 22) + 1, 2) if rng.random() < 0.5 else (1 << 16, (1 << 12) + 1)
        batch = replace(batch, corner=np.minimum(batch.corner, 1), size=np.minimum(batch.size, 1))
        header[2:10] = tile[k].astype(">i4").view("u1")
    return replace(batch, data=data, length=length, tile=tile, pixels=None)


BOX_DAMAGE = (
    "flipped bits",
    "overwritten bytes",
    "a stream that is cut",
    "a stream that is cut near its end",
    "random bytes",
    "nothing but zeros",
    "nothing but ones",
    "a wrong number of bit planes",
    "a wrong scale or sum",
    "a wrong magic number",
    "a tile of another shape",
    "a tile that is too large",
)

WRONG_VALUES = {  # keywords, and values that a reader has to refuse or survive
    "ZNAXIS1": (0, -1, 1, 2147483647, 4294967297),
    "ZNAXIS2": (0, -1, 1, 2147483647, 4294967297),
    "ZTILE1": (0, -3, 1, 65536, 2147483647, 4294967296),
    "ZTILE2": (0, -3, 1, 65536, 2147483647, 4294967296),
    "ZBITPIX": (0, 7, 64, 32, -64, -32),
    "ZVAL1": (0, 1, 17, -32, 64, 2147483647),
    "ZVAL2": (0, 1, 2, 3, 4, 8, -1),
    "ZDITHER0": (0, -5, 10001, 2147483647, -2147483648),
    "ZCMPTYPE": ("'RICE_1  '", "'GZIP_1  '", "'GZIP_2  '", "'HCOMPRESS_1'", "'PLIO_1  '", "'NONE    '"),
    "ZQUANTIZ": ("'SUBTRACTIVE_DITHER_2'", "'SUBTRACTIVE_DITHER_1'", "'NONE    '", "'NO_DITHER'"),
    "NAXIS1": (0, 1, 7, 9, 2147483647),
    "NAXIS2": (0, 1, 100000, 2147483647),
    "PCOUNT": (0, 1, -1, 2147483647),
    "THEAP": (0, 1, -1, 2147483647),
    "TFIELDS": (0, 1, 4, 999),
    "TFORM1": ("'1PB(1)  '", "'1QB(9999)'", "'1PI(9999)'", "'1PE(9999)'", "'1J      '", "'0PB     '"),
}
WRONG_PLAIN_VALUES = {  # the same for images without compression
    "BITPIX": (0, 7, -16, 8, 64, -64, 128),
    "NAXIS": (0, 1, 3, 999, -1),
    "NAXIS1": WRONG_VALUES["ZNAXIS1"],
    "NAXIS2": WRONG_VALUES["ZNAXIS2"],
    "BLANK": (0, -1, 9223372036854775807, "'none    '"),
}
PLAIN = "no compression, and "
WRONG_DESCRIPTORS = (0, 1, 3, -1, 2147483647, -2147483648, 1 << 30)


def _damage_file(rng, file, table, kind):
    """Damage a bytearray that holds a valid file, and return what it holds then."""
    start, heap = table.data_at, table.heap
    heap_end = min(len(file), start + table.header["NAXIS1"] * table.header["NAXIS2"] + table.header.get("PCOUNT", 0))
    parts = {"header": (table.header_at, start), "tile table": (start, start + table.rows.nbytes)}
    parts["compressed data"] = heap, heap_end
    part = next((p for p in parts if kind.endswith(p)), None)
    if kind.startswith("flipped bits"):
        for at in rng.integers(*parts[part], int(rng.integers(1, 9))):
            file[at] ^= 1 << int(rng.integers(8))
    elif kind.startswith("overwritten bytes"):
        for at in rng.integers(*parts[part], int(rng.integers(1, 9))):
            file[at : at + 4] = rng.bytes(len(file[at : at + 4]))
    elif kind.startswith("the end is cut off"):
        del file[int(rng.integers(*parts[part])) :]
    elif kind == PLAIN + "the end is cut off":
        del file[int(rng.integers(start, heap_end)) :]
    elif kind == "the first bytes of tiles are wrong":
        for t in rng.integers(0, len(table.rows), 4):
            at = heap + int(table.rows["COMPRESSED_DATA"][t][1]) + int(rng.integers(0, 16))
            file[at : at + 2] = rng.bytes(len(file[at : at + 2]))
    elif kind.startswith("a descriptor"):
        name = next(n for n in table.rows.dtype.names if n.endswith("COMPRESSED_DATA"))
        place = table.rows.dtype.fields[name][1]
        code = table.rows[name].dtype.str
        size = int(code[2:])
        for t in rng.integers(0, len(table.rows), 3):
            at = start + int(t) * table.rows.dtype.itemsize + place + (size if "position" in kind else 0)
            value = int(rng.choice([*WRONG_DESCRIPTORS, len(file), heap_end - heap]))
            file[at : at + size] = value.to_bytes(size, "big", signed=True)
    else:
        keyword = kind.split()[-1]
        at = file.index(f"{keyword:8}=".encode(), table.header_at)
        values = WRONG_PLAIN_VALUES if kind.startswith(PLAIN) else WRONG_VALUES
        value = str(rng.choice(np.array(values[keyword], "O")))
        file[at + 10 : at + 80] = (value if value.startswith("'") else value.rjust(20)).ljust(70).encode()
    return bytes(file)


def _valid_file(rng, turn, path, kind):
    """Write a small valid file that has what this kind of damage needs. Returns its label and HDU."""
    keyword, real = kind.split()[-1], [(f, h) for f, h in _survey_images() if f.size < 1.5e6]
    cases = _file_cases(small=True)
    if keyword == "THEAP":
        cases, real = [_new_layout(*layout) for layout in LAYOUTS if layout[1] is _gap], []
    elif kind.startswith(PLAIN):
        cases, real = _plain_cases(), []
    while True:
        if real and rng.random() < 0.2:
            file, hdu = real[rng.integers(len(real))]
            shutil.copyfile(file.local, path)
            label = f"{file.name} HDU {hdu}"
        else:
            label, hdu = cases[rng.integers(len(cases))](rng, turn, path)
        if keyword not in WRONG_VALUES | WRONG_PLAIN_VALUES or keyword in _tile_table(path, hdu).header:
            return label, hdu


FILE_DAMAGE = (
    *(f"flipped bits in the {part}" for part in ("header", "tile table", "compressed data")),
    *(f"overwritten bytes in the {part}" for part in ("tile table", "compressed data")),
    *(f"the end is cut off in the {part}" for part in ("header", "tile table", "compressed data")),
    "the first bytes of tiles are wrong",
    "a descriptor with a wrong length",
    "a descriptor with a wrong position",
    *(f"a wrong value for {keyword}" for keyword in WRONG_VALUES),
    *(f"{PLAIN}a wrong value for {keyword}" for keyword in WRONG_PLAIN_VALUES),
    PLAIN + "the end is cut off",
)


# ---- the generators --------------------------------------------------------------------------------------------------


def _in_turn(rng, cases):
    """The cases in random order, again and again, each with a number that goes up."""
    offset = int(rng.integers(1000))
    for round_ in itertools.count():
        for k in rng.permutation(len(cases)):
            yield offset + round_ + int(k), cases[k]


def _cut_or_not(rng, label, batch):
    """The same cells, and in half of all cases without the bytes of their tiles that lie in front of them.

    That is how torchfits itself calls a kernel, because it may not even have read these bytes.
    """
    if rng.random() < 0.5:
        return label, batch
    first = batch.bit // 8
    ends = None if batch.end_bit is None else batch.end_bit - 8 * first
    start, length, bit = batch.start + first, batch.length - first, batch.bit % 8
    return f"{label}, without the bytes before a cell", replace(
        batch, start=start, length=length, bit=bit, end_bit=ends
    )


def rice_cells(rng, n):
    """Yield n CellBatches: cells from surveys, from images that CFITSIO wrote, and from the encoder's own streams."""
    for turn, make in itertools.islice(_in_turn(rng, _rice_cases()), n):
        yield _cut_or_not(rng, *make(rng, turn))


def to_float32(rng, n):
    """Yield n ScaleBatches."""
    for turn, make in itertools.islice(_in_turn(rng, _scale_cases()), n):
        yield make(rng, turn)


def image_cutouts(rng, n, folder=None):
    """Yield n CutoutBatches. Synthetic files go to `folder`, by default a temporary one that this process removes."""
    folder = Path(folder or _scratch())
    sources = [_survey_file(*image) for image in _survey_images()]
    sources += [_made_file(case) for case in _file_cases() + _plain_cases()]
    batches = itertools.chain.from_iterable(source(rng, turn, folder) for turn, source in _in_turn(rng, sources))
    yield from itertools.islice(batches, n)


def hcompress_boxes(rng, n):
    """Yield n BoxBatches: cutouts from surveys, tiles that CFITSIO wrote, and tiles from the encoder above."""
    for turn, make in itertools.islice(_in_turn(rng, _box_cases()), n):
        yield make(rng, turn)


def damaged_cells(rng, n):
    """Yield n CellBatches without answers. The first batches show every kind of damage."""
    cases = _rice_cases()
    for turn, kind in itertools.islice(_in_turn(rng, CELL_DAMAGE), n):
        label, batch = _cut_or_not(rng, *cases[rng.integers(len(cases))](rng, turn))
        yield f"{kind} in {label}", _damage_cells(rng, batch, kind)


def damaged_boxes(rng, n):
    """Yield n BoxBatches without answers. The first batches show every kind of damage."""
    cases = _box_cases()
    for turn, kind in itertools.islice(_in_turn(rng, BOX_DAMAGE), n):
        label, batch = cases[rng.integers(len(cases))](rng, turn)
        yield f"{kind} in {label}", _damage_boxes(rng, batch, kind)


def damaged_files(rng, n, folder):
    """Yield n CutoutBatches without answers, each from a file of its own in `folder`."""
    for turn, kind in itertools.islice(_in_turn(rng, FILE_DAMAGE), n):
        path = Path(folder) / f"damaged-{rng.bytes(8).hex()}.fits"
        label, hdu = _valid_file(rng, turn, path, kind)
        table = _tile_table(path, hdu)
        damaged = _damage_file(rng, bytearray(path.read_bytes()), table, kind)
        path.write_bytes(damaged)
        if turn % 2:
            height, width, corners = *table.shape, np.zeros((1, 2), "i8")
        else:
            height, width = (int(rng.integers(1, min(s, 64) + 1)) for s in table.shape)
            corners = _places(rng, table.shape, table.tile, height, width, [], 16)
        yield f"{kind} in {label}", CutoutBatch(str(path), hdu, corners, height, width, None)


def _scratch():
    folder = tempfile.mkdtemp(prefix="torchfits-probes-")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder
