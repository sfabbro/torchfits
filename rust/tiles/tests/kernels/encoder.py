"""A RICE_1 encoder that writes any field on demand, so that tests reach what real images do not."""

import numpy as np

from .tiles import FIELD_BITS, RAW_FIELD, Tile, fold, last_pixels


def number(value, width):
    """Bits of a plain number, the highest first."""
    return (np.asarray(value, np.int64)[..., None] >> np.arange(width - 1, -1, -1) & 1).astype(np.uint8)


def codes(folded, low_bits):
    """Bits of the codes: zeros, a one, and the low bits."""
    zeros = folded >> low_bits
    ends = np.cumsum(zeros + 1 + low_bits)
    bits = np.zeros(ends[-1], np.uint8)
    ones = ends - low_bits - 1
    bits[ones] = 1
    bits[ones[:, None] + 1 + np.arange(low_bits)] = number(folded, low_bits)
    return bits


def cheapest_field(folded, bytepix):
    raw = RAW_FIELD[bytepix]
    if not folded.any():
        return 0
    size = {f: f * len(folded) + int((folded >> (f - 1)).sum()) for f in range(1, raw)}
    size[raw] = 8 * bytepix * len(folded)
    return min(size, key=size.get)


def encode(pixels, bytepix, block, fields=None):
    """One tile. `fields` gives the field of every block. Without it, each block takes the shortest."""
    folded = fold(pixels, bytepix)
    parts, bit = [number(int(pixels[0]), 8 * bytepix)], []
    at = 8 * bytepix
    for i in range(0, len(pixels), block):
        some = folded[i : i + block]
        field = cheapest_field(some, bytepix) if fields is None else fields[i // block]
        if field == 0:
            assert not some.any(), "only constant blocks can have field 0"
            body = np.empty(0, np.uint8)
        elif field == RAW_FIELD[bytepix]:
            body = number(some, 8 * bytepix).ravel()
        else:
            body = codes(some, field - 1)
        bit.append(at)
        parts += [number(field, FIELD_BITS[bytepix]), body]
        at += FIELD_BITS[bytepix] + len(body)
    return Tile(
        bytepix,
        block,
        np.packbits(np.concatenate(parts)),
        pixels.astype(np.int32),
        np.array([*bit, at], np.uint32),
        last_pixels(pixels, block).astype(np.int32),
    )
