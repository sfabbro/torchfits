"""Problems for the kernels, with answers that no kernel of ours computed. Every function gives a list of batches."""

import numpy as np

from bolide.batches import PADDING, CellBatch, ScaleBatch

from .encoder import encode
from .tiles import RAW_FIELD, cells

HAS_BLANK, EXACT_ZERO, ZERO_CODE = 1, 2, -2147483646
LAYOUTS = [(bytepix, block) for bytepix in (1, 2, 4) for block in (16, 32)]


def some(batch, chosen):
    """A batch of the chosen cells, in that order."""
    return CellBatch(
        batch.bytepix,
        batch.block,
        batch.n_px,
        batch.data,
        batch.start[chosen],
        batch.length[chosen],
        batch.bit[chosen],
        batch.last[chosen],
        batch.pixels[chosen],
        batch.end_bit[chosen],
        batch.end_last[chosen],
    )


# ---- cells that are in order -----------------------------------------------------------------------------------------


def real_cells(survey, tiles):
    """Cells of one image, in batches of many sizes, so that some vectors have lanes to spare."""
    tiles = [survey.tile(i) for i in tiles]
    n = len(tiles[0].pixels)
    whole = [cells(tiles, n_px) for n_px in (survey.block, 128, 1024)]
    short = [cells(tiles, n % survey.block + survey.block * k) for k in (0, 1, 5) if n % survey.block]
    batches = []
    for batch in whole + short:
        at = 0
        for size in (1, 7, 15, 16, 17, 32, 33, 48, 49, 64, 200, len(batch.bit)):
            chosen = np.arange(at, min(at + size, len(batch.bit)))
            at += size
            if len(chosen):
                batches.append(some(batch, chosen))
    return batches


def pixels_from(folded, first, bytepix):
    """Pixels whose folded differences are these. The first difference of a tile is always 0."""
    difference = np.where(folded & 1, -(folded >> 1) - 1, folded >> 1)
    difference[0] = 0
    value = (first + np.cumsum(difference)) % (1 << 8 * bytepix)
    return value if bytepix == 1 else value - (value >> (8 * bytepix - 1) << (8 * bytepix))


def like_images(longest):
    """Mostly short runs of zeros, and a few of up to `longest`."""

    def zeros(rng, n, field):
        return np.where(rng.random(n) < 0.03, rng.integers(0, longest + 1, n), rng.geometric(0.5, n) - 1)

    return zeros


def on_the_edge(rng, n, field):
    """Runs of zeros that fill up a word. A fast kernel reads groups of codes, and changes its way where one gets longer
    than the bits it has: 24, 32, 64, 57 after a load from any byte, and 52 when a field was read before."""
    size = int(rng.choice([1, 2, 3, 4, 6, 8]))
    zeros = np.zeros(n, np.int64)
    for i in range(0, n - size + 1, size):
        length = int(rng.choice([24, 32, 52, 57, 64])) + int(rng.integers(-2, 3))
        shares = rng.dirichlet(np.full(size, rng.choice([0.02, 20])))  # nearly all in one code, or nearly even
        zeros[i : i + size] = rng.multinomial(max(length - size * field, 0), shares)
    return zeros


def tile_with_fields(rng, fields, n, bytepix, block, zeros):
    """A tile of n pixels with these fields, one per block. `zeros` makes the runs that the codes start with."""
    width = 8 * bytepix
    folded = np.zeros(n, np.int64)
    for i, field in enumerate(fields):
        part = folded[i * block : (i + 1) * block]
        if field == RAW_FIELD[bytepix]:
            part[:] = rng.integers(0, 1 << width, len(part))
        elif field:
            low = rng.integers(0, 1 << (field - 1), len(part))
            part[:] = np.minimum((zeros(rng, len(part), field) << (field - 1)) + low, (1 << width) - 1)
    first = int(rng.integers(0, 1 << width)) - (0 if bytepix == 1 else 1 << (width - 1))
    return encode(pixels_from(folded, first, bytepix), bytepix, block, fields)


def field_tiles(rng):
    """Lists of tiles with every field that an encoder can write.

    Fast kernels adapt to the highest field among many cells, so each list has its own limit.
    """
    for bytepix, block in LAYOUTS:
        raw = RAW_FIELD[bytepix]
        for highest in sorted({min(f, raw) for f in (2, 4, 9, 16, 24, raw)}):
            for zeros in (on_the_edge, like_images(33), like_images(3000)):
                rows = rng.integers(0, highest + 1, (100, 4))
                yield [tile_with_fields(rng, fields, 4 * block, bytepix, block, zeros) for fields in rows]


def every_field(rng):
    batches = []
    for tiles in field_tiles(rng):
        for n_px in (tiles[0].block, 2 * tiles[0].block, 4 * tiles[0].block):
            batch = cells(tiles, n_px)
            batches += [batch, some(batch, rng.permutation(len(batch.bit)))]
    return batches


def every_length(rng):
    """Cells of 1 to 80 pixels, and some longer ones, that end their tile. Many calls have lanes to spare."""
    batches = []
    for bytepix, block in LAYOUTS:
        for n_px in [*range(1, 81), 100, 127, 129, 160, 1000]:
            tiles = []
            for _ in range(int(rng.integers(1, 40))):
                n = n_px + block * int(rng.integers(0, 3))
                fields = rng.integers(0, RAW_FIELD[bytepix] + 1, -(-n // block))
                tiles.append(tile_with_fields(rng, fields, n, bytepix, block, like_images(40)))
            batches.append(cells(tiles, n_px))
    return batches


def extreme_tiles(rng):
    """Lists of tiles with values at both ends of the range, a very long run of zeros, and constant tiles."""
    for bytepix, block in LAYOUTS:
        low, high = (0, 255) if bytepix == 1 else (-(1 << (8 * bytepix - 1)), (1 << (8 * bytepix - 1)) - 1)
        n = 4 * block
        rows = [rng.choice([low, high], n), np.tile([low, high], n // 2), np.full(n, low), np.full(n, high)]
        rows += [rng.choice([low, low + 1, high - 1, high], n), np.repeat([low, high, low + 1, high - 1], block)]
        jump = np.zeros(n, np.int64)
        jump[block + 5] = {1: 100, 2: 30_000, 4: 300_000}[bytepix]
        yield [encode(row, bytepix, block) for row in rows] + [encode(jump, bytepix, block, [1] * 4)]


def extremes(rng):
    return [cells(tiles, n_px) for tiles in extreme_tiles(rng) for n_px in (tiles[0].block, 4 * tiles[0].block)]


# ---- damaged streams -------------------------------------------------------------------------------------------------


def batch_of_streams(streams, bits, lasts, bytepix, block, n_px):
    """One cell per stream, without answers."""
    lengths = np.array([len(s) for s in streams])
    return CellBatch(
        bytepix=bytepix,
        block=block,
        n_px=n_px,
        data=np.concatenate([np.append(s, np.zeros(PADDING, np.uint8)) for s in streams]),
        start=np.cumsum([0, *(lengths[:-1] + PADDING)]),
        length=lengths.astype(np.uint32),
        bit=np.array(bits, np.uint32),
        last=np.array(lasts, np.int32),
        pixels=None,
        end_bit=None,
        end_last=None,
    )


def random_bytes(rng, n):
    """Streams of random bytes, some of them mostly zeros or ones, and states that can point anywhere."""
    batches = []
    for _ in range(n):
        bytepix, block = LAYOUTS[rng.integers(len(LAYOUTS))]
        n_px = int(rng.choice([1, 2, 15, 16, 17, 31, 32, 33, 64, 100, 128, 200]))
        streams, bits = [], []
        for _ in range(int(rng.integers(1, 100))):
            length = int(rng.choice([0, 1, 7, 8, 9, int(rng.integers(0, 400)), int(rng.integers(0, 4000))]))
            s = rng.integers(0, 256, length, np.uint8)
            kind = rng.integers(4)
            if kind == 0:
                s &= rng.integers(0, 256, length, np.uint8) & rng.integers(0, 256, length, np.uint8)
                s[rng.random(length) < 0.7] = 0
            elif kind == 1:
                s[rng.random(length) < 0.7] = 0xFF
            streams.append(s)
            inside = int(rng.integers(0, 8 * length + 1))
            anywhere = [inside, inside, inside, 0, 8 * length, 8 * length + int(rng.integers(100)), 2**32 - 1]
            bits.append(rng.choice([*anywhere, int(rng.integers(2**32))]))
        lasts = rng.integers(-(2**31), 2**31, len(streams))
        batches.append(batch_of_streams(streams, bits, lasts, bytepix, block, n_px))
    return batches


def broken(rng, batch):
    """The cells of a good batch, but their streams were cut off or changed in a few bits."""
    streams = []
    for i in rng.permutation(len(batch.bit)):
        s = batch.data[batch.start[i] : batch.start[i] + int(batch.length[i])].copy()
        if rng.random() < 0.5:
            s = s[: rng.integers(len(s) + 1)]
        for at in rng.integers(0, max(8 * len(s), 1), int(rng.integers(0, 4))):
            if len(s):
                s[at // 8] ^= 128 >> at % 8
        streams.append((s, batch.bit[i], batch.last[i]))
    return batch_of_streams(*zip(*streams, strict=True), batch.bytepix, batch.block, batch.n_px)


def damaged(rng):
    return random_bytes(rng, 300) + [broken(rng, batch) for batch in every_field(rng)]


# ---- numbers to scale ------------------------------------------------------------------------------------------------


def scaled(stored, scale, zero, dither=None, blank=0, flags=0):
    """The formula of the contract in NumPy, which does one operation at a time."""
    with np.errstate(all="ignore"):
        values = stored.astype(np.float64)
        if dither is not None:
            values = values - dither.astype(np.float64)
            values = values + 0.5
        values = values * scale
        values = (values + zero).astype(np.float32)
    if flags & EXACT_ZERO:
        values[stored == ZERO_CODE] = 0
    if flags & HAS_BLANK:
        values[stored == blank] = np.nan
    return ScaleBatch(stored, scale, zero, dither, blank, flags, values)


def real_numbers(survey, tiles):
    """Whole tiles and short pieces of them, with the values that CFITSIO gives."""
    batches = []
    for i in tiles:
        stored, values = survey.tile(i).pixels, survey.values(i)
        scale, zero, dither, blank, flags = survey.scaling(i)
        for start, n in ((0, len(stored)), (0, 64), (5, 100), (31, 160)):
            piece = slice(start, start + n)
            part = None if dither is None else dither[piece]
            batches.append(ScaleBatch(stored[piece], scale, zero, part, blank, flags, values[piece]))
    return batches


def numbers(rng):
    """Rows of 0 to 69 pixels and some longer ones, with all flags.

    In half of them the product and `zero` nearly cancel, as they do for the sky of quantized images. Only then does the
    last bit of a float64 show in a float32, and with it the order and the number of roundings. Around a power of two
    even `stored - dither + 0.5` depends on the order. The other rows overflow or vanish.
    """
    batches = []
    scales = [(1.0, 0.0), (0.1, -3.7), (-2.5e-12, 1e-9), (3e30, 1.0), (7e-40, 0.0), (1e300, -1e300)]
    scales += [(float(np.inf), 0.0), (0.0, -0.0)]
    for n in [*range(70), 128, 160, 1001]:
        for flags in range(4):
            for dithered in (False, True):
                if rng.random() < 0.5:
                    power = int(rng.choice([-1, 1])) << int(rng.integers(28, 31))
                    sky = int(rng.choice([power, rng.integers(5000 - 2**31, 2**31 - 5000)]))
                    spread = 1 << int(rng.integers(0, 12))
                    stored = (sky + rng.integers(-spread, spread, n)).astype(np.int32)
                    scale = float(10 ** rng.uniform(-6, 3))
                    zero = -scale * sky
                else:
                    width = int(rng.integers(1, 32))
                    stored = rng.integers(-(1 << width), 1 << width, n).astype(np.int32)
                    scale, zero = scales[rng.integers(len(scales))]
                blank = int(rng.choice([-(2**31), 2**31 - 1, 0, ZERO_CODE, -32768]))
                stored[rng.random(n) < 0.1] = blank
                stored[rng.random(n) < 0.1] = ZERO_CODE
                dither = rng.random(n).astype(np.float32) if dithered else None  # with all its bits, like real ones
                batches.append(scaled(stored, scale, zero, dither, blank, flags))
    return batches
