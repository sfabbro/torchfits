"""Compressed tiles with everything a decoder should find in them, and batches of their cells."""

from dataclasses import dataclass

import numpy as np

from bolide.batches import PADDING, CellBatch

FIELD_BITS = {1: 3, 2: 4, 4: 5}  # width of the number that starts each block
RAW_FIELD = {1: 7, 2: 15, 4: 26}  # its value when the block holds plain numbers


@dataclass
class Tile:
    """One compressed tile, its pixels, and the decoder's state at the start of every block and at the end."""

    bytepix: int
    block: int
    stream: np.ndarray  # uint8
    pixels: np.ndarray  # int32
    bit: np.ndarray  # uint32
    last: np.ndarray  # int32


def last_pixels(pixels, block):
    """The pixel before every block, and the last one."""
    return np.concatenate([pixels[:1], pixels[block - 1 : -1 : block], pixels[-1:]])


def fold(pixels, bytepix):
    """What Rice coding stores: differences that wrap in the width of a pixel, folded so that small ones stay small."""
    half = 1 << (8 * bytepix - 1)
    difference = (np.diff(pixels.astype(np.int64), prepend=pixels[0]) + half) % (2 * half) - half
    return np.where(difference < 0, -2 * difference - 1, 2 * difference)


def cells(tiles, n_px):
    """The cells of n_px pixels in some tiles, as one batch. A cell that ends with a short block has to end its tile."""
    block, columns, pixels = tiles[0].block, [], []
    at = 0
    for t in tiles:
        n = len(t.pixels)
        if n_px % block == 0:
            starts = range(0, n - n_px + 1, n_px)
        else:
            starts = [n - n_px] if n >= n_px and (n - n_px) % block == 0 else []
        for first in starts:
            before, after = first // block, -(-(first + n_px) // block)
            columns.append((at, len(t.stream), t.bit[before], t.last[before], t.bit[after], t.last[after]))
            pixels.append(t.pixels[first : first + n_px])
        at += len(t.stream) + PADDING
    start, length, bit, last, end_bit, end_last = (np.array(c) for c in zip(*columns, strict=True))
    return CellBatch(
        bytepix=tiles[0].bytepix,
        block=block,
        n_px=n_px,
        data=np.concatenate([np.append(t.stream, np.zeros(PADDING, np.uint8)) for t in tiles]),
        start=start.astype(np.int64),
        length=length.astype(np.uint32),
        bit=bit.astype(np.uint32),
        last=last.astype(np.int32),
        pixels=np.stack(pixels),
        end_bit=end_bit.astype(np.uint32),
        end_last=end_last.astype(np.int32),
    )
