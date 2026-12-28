"""Are the probes right, do they cover the contract, and would they catch a careless engine?

Run as a script, this file prints what a normal draw covers:

    PYTHONPATH=python python tests/native/test_probes.py [seed]
"""

import collections
import importlib.util
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from gate import probes
from gate.batches import PADDING, same_bits

PLANTED = Path(__file__).resolve().parents[1] / "planted"
ENGINES = Path(__file__).resolve().parents[2] / "rust/tiles/engines"
GENERATORS = tuple(probes.ENOUGH)
pytestmark = pytest.mark.usefixtures("survey_images")


def draw(name, seed, n=None, folder=None):
    """A normal draw, or the first n batches of it."""
    arguments = [folder] if folder else []
    return getattr(probes, name)(np.random.default_rng(seed), n or probes.ENOUGH[name], *arguments)


# ---- a second opinion on Rice streams --------------------------------------------------------------------------------


class Decoder:
    """RICE_1 straight from the standard, on a string of zeros and ones. `wrong` names a mistake to make."""

    def __init__(self, wrong=""):
        self.wrong = wrong
        self.fields, self.runs = collections.Counter(), []

    def cell(self, batch, i):
        """The pixels of one cell, and the position where it ends."""
        wrong, bytepix, block = self.wrong, batch.bytepix, batch.block
        if wrong == "2 bytes per pixel" and bytepix == 4:
            bytepix = 2
        if wrong == "4 bytes per pixel":
            bytepix = 4
        if wrong == "blocks of 32":
            block = 32
        field_bits, raw = {1: (3, 7), 2: (4, 15), 4: (5, 26)}[bytepix]
        low_end, high_end = {1: (0, 256), 2: (-(1 << 15), 1 << 15), 4: (-(1 << 31), 1 << 31)}[bytepix]
        if wrong == "signed bytes" and bytepix == 1:
            low_end, high_end = -128, 128
        start, length = int(batch.start[i]), int(batch.length[i])
        stream = batch.data[start : start + length].tobytes()
        bits = bin(int.from_bytes(b"\1" + stream, "big"))[3:]
        at, last, out = int(batch.bit[i]), int(batch.last[i]), []
        while len(out) < batch.n_px:
            field = int(bits[at : at + field_bits], 2)
            at += field_bits
            self.fields[bytepix, block, field] += 1
            count = block if wrong == "short blocks read in full" else min(block, batch.n_px - len(out))
            if field == 0:
                out += [last] * count
                continue
            for _ in range(count):
                if field == raw:
                    folded = int(bits[at : at + 8 * bytepix], 2)
                    at += 8 * bytepix
                else:
                    one = bits.index("1", at)
                    run = one - at
                    self.runs.append(run)
                    if wrong == "runs of at most 56 zeros":
                        run = min(run, 56)
                    at = one + field
                    folded = run << field - 1 | (int(bits[one + 1 : at], 2) if field > 1 else 0)
                last += -(folded >> 1) - 1 if folded & 1 else folded >> 1
                if wrong != "no wrap around":
                    last = (last - low_end) % (high_end - low_end) + low_end
                out.append(last)
        return out[: batch.n_px], at

    def solves(self, batch):
        try:
            for i in range(len(batch.start)):
                pixels, end = self.cell(batch, i)
                if pixels != batch.pixels[i].tolist() or end != batch.end_bit[i] or pixels[-1] != batch.end_last[i]:
                    return False
        except (ValueError, IndexError):
            return False
        return True


def test_every_cell_decodes_to_its_answer():
    for label, batch in draw("rice_cells", 1):
        assert Decoder().solves(batch), label


def test_cfitsio_agrees_with_the_encoder():
    rng = np.random.default_rng(2)
    for kind in probes.ODD_STREAMS:
        for bytepix in (1, 2, 4):
            for block in (16, 32):
                made = probes._odd_streams(rng, kind, bytepix, block, tiles=6, size=int(rng.integers(1, 400)))
                streams = [made.data[a : a + n] for a, n in zip(made.start, made.length, strict=True)]
                decoded = probes._cfitsio_integers(streams, made.pixels.shape[1], bytepix, block)
                assert np.array_equal(decoded, made.pixels), (kind, bytepix, block)


@pytest.mark.parametrize(
    "mistake",
    [
        "2 bytes per pixel",
        "4 bytes per pixel",
        "blocks of 32",
        "signed bytes",
        "short blocks read in full",
        "runs of at most 56 zeros",
        "no wrap around",
    ],
)
def test_a_careless_decoder_is_caught(mistake):
    caught = [label for label, batch in draw("rice_cells", 3, 60) if not Decoder(mistake).solves(batch)]
    assert caught


# ---- a second opinion on scaling -------------------------------------------------------------------------------------


def random_sequence():
    """The 10,000 random numbers of the FITS standard, appendix I."""
    seed, out = 1.0, np.empty(10000, "f4")
    for i in range(10000):
        product = 16807.0 * seed
        seed = product - 2147483647.0 * math.floor(product / 2147483647.0)
        out[i] = seed / 2147483647.0
    assert seed == 1043618065
    return out


def dither_of(tile, first_seed, size, sequence):
    row, out = (tile + first_seed - 1) % 10000, []
    at = int(sequence[row] * 500)
    while len(out) < size:
        out.append(sequence[at])
        at += 1
        if at == 10000:
            row = (row + 1) % 10000
            at = int(sequence[row] * 500)
    return np.array(out, "f4")


def test_the_formula_gives_what_cfitsio_gives():
    """The answers of to_float32 come from NumPy. On real tiles CFITSIO has them too."""
    rng, sequence = np.random.default_rng(4), random_sequence()
    for file, hdu in probes._survey_images():
        table = probes._tile_table(file.local, hdu)
        if not table.header["ZCMPTYPE"].startswith("RICE"):
            continue
        method, whole = table.header.get("ZQUANTIZ", ""), probes._cfitsio_image(file.local, hdu)
        across, size = -(-table.shape[1] // table.tile[1]), math.prod(table.tile)
        for tile in rng.choice(np.flatnonzero(table.length), 3):
            stored = probes._cfitsio_integers([table.stream(tile)], size, table.bytepix, table.block)[0].astype("i4")
            scale, zero, blank = table.header.get("BSCALE", 1.0), table.header.get("BZERO", 0.0), table.blank
            if table.is_quantised:
                scale, zero, blank = table.rows["ZSCALE"][tile], table.rows["ZZERO"][tile], probes.NULL_CODE
            dither = dither_of(tile, table.header["ZDITHER0"], size, sequence) if "DITHER_" in method else None
            flags = (blank is not None) | probes.EXACT_ZERO * method.endswith("DITHER_2")
            values = probes._scaled(stored, float(scale), float(zero), dither, blank, flags)
            y, x = tile // across * table.tile[0], tile % across * table.tile[1]
            want = whole[y : y + table.tile[0], x : x + table.tile[1]].ravel()
            assert same_bits(values, want).all(), (file.name, hdu, tile)


def careless_scaling(mistake, b):
    """An answer to a ScaleBatch with one mistake in it."""
    stored, scale, zero, dither = b.stored.astype("f8"), b.scale, b.zero, b.dither
    if mistake == "float32 arithmetic":
        stored, scale, zero = stored.astype("f4"), np.float32(scale), np.float32(zero)
    if dither is not None:
        stored = stored + (0.5 - dither) if mistake == "another order" else stored - dither + 0.5
    if mistake == "fused multiply-add":
        out = np.array([math.fma(v, scale, zero) if math.isfinite(scale) else v * scale + zero for v in stored])
    else:
        out = stored * scale + zero
    out = out.astype("f4")
    if mistake == "subnormal numbers as zero":
        out[np.abs(out) < np.finfo("f4").tiny] = 0
    if b.flags & probes.EXACT_ZERO or mistake == "zero code without its flag":
        out[b.stored == probes.ZERO_CODE] = 0
    if b.flags & probes.HAS_BLANK and mistake != "no missing pixels" or mistake == "missing pixels without the flag":
        out[b.stored == b.blank] = np.nan
    return out


@pytest.mark.filterwarnings("ignore:.*encountered:RuntimeWarning")
@pytest.mark.parametrize(
    "mistake",
    [
        "",
        "float32 arithmetic",
        "another order",
        "subnormal numbers as zero",
        "zero code without its flag",
        "no missing pixels",
        "missing pixels without the flag",
        pytest.param("fused multiply-add", marks=pytest.mark.skipif(not hasattr(math, "fma"), reason="Python 3.13")),
    ],
)
def test_careless_scaling_is_caught(mistake):
    wrong = [b for _, b in draw("to_float32", 5) if not same_bits(careless_scaling(mistake, b), b.values).all()]
    assert bool(wrong) == bool(mistake)


# ---- readers ---------------------------------------------------------------------------------------------------------


def load(folder):
    spec = importlib.util.spec_from_file_location(folder.name.replace("-", "_"), folder / "engine.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def solves(engine, batch):
    image = engine.open(batch.path, batch.hdu)
    out = np.zeros((len(batch.corners), batch.height, batch.width), "f4")
    image.cutouts(batch.corners, batch.height, batch.width, out)
    return same_bits(out, batch.values).all()


def test_the_reference_solves_every_cutout(tmp_path):
    engine = load(ENGINES / "image_cutouts/cfitsio")
    for label, batch in draw("image_cutouts", 6, folder=tmp_path):
        assert solves(engine, batch), label


@pytest.mark.parametrize("name", ["remembers-positions", "decodes-at-open"])
def test_planted_readers_are_wrong_in_their_claims_only(name, tmp_path):
    engine = load(PLANTED / name)
    for label, batch in draw("image_cutouts", 7, folder=tmp_path):
        if os.path.getsize(batch.path) < 4e6:  # the others only take more time
            assert solves(engine, batch), label


def test_cfitsio_needs_zval1(tmp_path):
    """The contract gives BLOCKSIZE a default, but the reference refuses files without it. So no probe leaves it out."""

    def bare(table, header, columns, rng):
        for keyword in ("ZNAME1", "ZVAL1", "ZNAME2", "ZVAL2"):
            del header[keyword]

    probes._new_layout("no parameters", bare, {"dtype": "i4"})(np.random.default_rng(8), 0, tmp_path / "bare.fits")
    with pytest.raises(OSError):
        probes._cfitsio_image(tmp_path / "bare.fits", 1)


# ---- draws -----------------------------------------------------------------------------------------------------------


def fingerprint(batch):
    """The content of a batch. Of a damaged file this is the file itself, because no answers are known."""
    parts = [v for k, v in vars(batch).items() if k != "path"]
    if getattr(batch, "values", 0) is None:
        parts.append(Path(batch.path).read_bytes())
    return tuple(v.tobytes() if isinstance(v, np.ndarray) else repr(v) for v in parts)


@pytest.mark.parametrize("name", GENERATORS)
def test_a_seed_gives_one_draw_and_shares_nothing_with_another(name, tmp_path):
    n, folder = 40, tmp_path if name in ("image_cutouts", "damaged_files") else None
    first, again, other = (
        [(label, fingerprint(batch)) for label, batch in draw(name, seed, n, folder)] for seed in (9, 9, 10)
    )
    assert first == again
    assert len(first) == n
    shared = {print_ for _, print_ in first} & {print_ for _, print_ in other}
    assert all(name == "to_float32" and print_[0] == b"" for print_ in shared)  # no values at all


@pytest.mark.parametrize("name", GENERATORS)
def test_enough_is_enough_for_every_case(name):
    cases = {
        "rice_cells": len(probes._rice_cases()),
        "to_float32": len(probes._scale_cases()),
        "hcompress_boxes": len(probes._box_cases()),
        "image_cutouts": 4 * len(probes._survey_images()) + 2 * len(probes._file_cases() + probes._plain_cases()),
        "damaged_cells": len(probes.CELL_DAMAGE),
        "damaged_boxes": len(probes.BOX_DAMAGE),
        "damaged_files": len(probes.FILE_DAMAGE),
    }
    assert probes.ENOUGH[name] >= cases[name]


def test_damage_keeps_the_padding_and_leaves_no_answers():
    seen = set()
    for label, batch in draw("damaged_cells", 11):
        seen.add(label.split(" in ")[0])
        assert batch.pixels is batch.end_bit is batch.end_last is None
        assert (batch.start + batch.length + PADDING <= len(batch.data)).all()
    assert seen == set(probes.CELL_DAMAGE)


def test_every_stream_is_followed_by_padding_that_is_not_part_of_another():
    for label, batch in draw("rice_cells", 12):
        ends, stream = np.unique(batch.start + batch.length, return_inverse=True)
        first = np.full(len(ends), len(batch.data))
        np.minimum.at(first, stream, batch.start)  # cells of one tile end together, but may start at different bytes
        assert (ends + PADDING <= np.append(first[1:], len(batch.data))).all(), label


# ---- what a draw covers ----------------------------------------------------------------------------------------------


def cover_cells(rng):
    """{what: how often} for a normal draw of rice_cells."""
    seen, decoder = collections.Counter(), Decoder()
    for _, b in probes.rice_cells(rng, probes.ENOUGH["rice_cells"]):
        kind = f"{b.bytepix} bytes per pixel, blocks of {b.block}"
        n = len(b.start)
        seen[f"{n} cells in one call" if n <= 65 else "more than 65 cells in one call"] += 1
        seen[f"{kind}: cells of whole blocks"] += b.n_px % b.block == 0
        seen[f"{kind}: cells that end in a short block"] += b.n_px % b.block != 0
        seen["more than 512 cells in one call"] += n > 512
        seen["cells of one pixel"] += n * (b.n_px == 1)
        seen["cells of more than 65,535 pixels"] += n * (b.n_px > 65_535)
        seen["streams that start with their cell"] += int((b.bit < 8).sum())
        seen["cells that start a tile"] += int((b.bit == 8 * b.bytepix).sum())
        seen["cells that end a tile"] += int((b.length == (b.end_bit + 7) // 8).sum())
        for shift, count in collections.Counter((b.bit % 8).tolist()).items():
            seen[f"cells that start at bit {shift} of a byte"] += count
        step = np.diff(np.column_stack([b.last, b.pixels]).astype("i8"), axis=1)
        limit = 1 << 8 * b.bytepix - 1
        seen[f"{b.bytepix} bytes per pixel: differences that wrap around"] += int((np.abs(step) > limit).sum())
        before = sum(v for k, v in decoder.fields.items() if k[2] == {1: 7, 2: 15, 4: 26}[k[0]] and k[0] == b.bytepix)
        first_run = len(decoder.runs)
        for i in range(n):
            decoder.cell(b, i)
        raw = sum(v for k, v in decoder.fields.items() if k[2] == {1: 7, 2: 15, 4: 26}[k[0]] and k[0] == b.bytepix)
        is_small = np.abs((step + limit) % (2 * limit) - limit).max() < 8
        seen[f"{kind}: raw blocks of small differences"] += (raw - before) * bool(is_small)
        longest = f"{b.bytepix} bytes per pixel: longest run of zeros"
        seen[longest] = max(seen[longest], *decoder.runs[first_run:], 0)
    for (bytepix, block, field), count in decoder.fields.items():
        meaning = {0: "repeated pixel", {1: 7, 2: 15, 4: 26}[bytepix]: "raw"}.get(field, f"{field - 1:2} low bits")
        seen[f"{bytepix} bytes per pixel, blocks of {block}: {meaning}"] += count
    return seen


def cover_scales(rng):
    """{what: how often} for a normal draw of to_float32."""
    seen = collections.Counter()
    for _, b in probes.to_float32(rng, probes.ENOUGH["to_float32"]):
        flags = {0: "no flags", 1: "HAS_BLANK", 2: "EXACT_ZERO", 3: "both flags"}[b.flags]
        seen[f"{flags}, {'dithered' if b.dither is not None else 'not dithered'}"] += 1
        seen[f"{len(b.stored)} values"] += 1
        size = np.abs(b.values)
        seen["results: NaN"] += int(np.isnan(b.values).sum())
        seen["results: infinite"] += int(np.isinf(b.values).sum())
        seen["results: zero"] += int((b.values == 0).sum())
        seen["results: minus zero"] += int(((b.values == 0) & np.signbit(b.values)).sum())
        seen["results: subnormal"] += int(((size > 0) & (size < np.finfo("f4").tiny)).sum())
        seen["marked as missing, flag set"] += int((b.stored == b.blank).sum()) * bool(b.flags & 1)
        seen["marked as missing, flag not set"] += int((b.stored == b.blank).sum()) * (not b.flags & 1)
        seen["marked as zero, flag set"] += int((b.stored == probes.ZERO_CODE).sum()) * bool(b.flags & 2)
        seen["marked as zero, flag not set"] += int((b.stored == probes.ZERO_CODE).sum()) * (not b.flags & 2)
    return seen


def cover_boxes(rng):
    """{what: how often} for a normal draw of hcompress_boxes."""
    seen = collections.Counter()
    for _, b in probes.hcompress_boxes(rng, probes.ENOUGH["hcompress_boxes"]):
        smooth, bits = "with" if b.flags & probes.SMOOTH else "without", 64 if b.flags & probes.WIDE else 32
        seen["gaps between the boxes in the array"] += b.room() > len(b.pixels)
        seen["several boxes of one tile"] += len(np.unique(b.start)) < len(b.start)
        seen["tiles of several shapes in one call"] += len(np.unique(b.tile, axis=0)) > 1
        for start, tile, size in zip(b.start, b.tile, b.size, strict=True):
            header = b.data[start : start + probes.HEADER].tobytes()
            scale, total, *planes = struct.unpack(">10xiqBBB", header)
            seen[f"{bits} bits, {'a scale' if scale > 1 else 'no scale'}, {smooth} smoothing"] += 1
            seen[f"{bits} bits, {(max(planes) + 7) // 8 * 8} bit planes or less"] += 1
            seen["one value, without any bit plane"] += not any(planes)
            seen["a sum below zero"] += total < 0
            seen["a sum of more than 32 bits"] += abs(total) >= 1 << 32
            if planes[0]:  # they come first
                seen[f"a plane as a {'tree' if b.data[start + probes.HEADER] >> 4 else 'bitmap'}"] += 1
            seen["tiles of two rows or columns"] += tile.min() == 2
            seen["tiles with odd sides"] += (tile % 2 == 1).any()
            seen["tiles that are more than 1000 pixels long"] += tile.max() > 1000
            seen["whole tiles"] += (size == tile).all()
            seen["single pixels"] += (size == 1).all()
    return seen


def cover_cutouts(rng, folder):
    """{what: how often} for a normal draw of image_cutouts."""
    seen = collections.Counter()
    survey = {str(file.local): file.name for file, _ in probes._survey_images()}
    for _, b in probes.image_cutouts(rng, probes.ENOUGH["image_cutouts"], folder):
        t = probes._tile_table(b.path, b.hdu)
        h, (rows, columns), tile = t.header, t.shape, t.tile
        seen[f"file: {survey.get(b.path, 'synthetic')}"] += 1
        is_plain = "ZCMPTYPE" not in h
        codec = "none" if is_plain else h["ZCMPTYPE"].replace("RICE_ONE", "RICE_1")
        bitpix = h["BITPIX"] if is_plain else h["ZBITPIX"]
        seen[f"codec: {codec}, BITPIX {bitpix}"] += 1
        if is_plain:
            seen["no compression: in HDU 0"] += b.hdu == 0
            seen["no compression: in an extension"] += b.hdu > 0
            seen["no compression: scaled integers"] += bitpix > 0 and h.get("BSCALE", 1) != 1
            seen["no compression: scaled floats"] += bitpix < 0 and "BSCALE" in h
            seen["no compression: integers that BZERO makes unsigned"] += h.get("BZERO", 0) in (1 << 15, 1 << 31)
            seen["no compression: minus zero"] += int((np.signbit(b.values) & (b.values == 0)).sum())
            subnormal = (b.values != 0) & (np.abs(b.values) < np.finfo("f4").tiny)
            seen["no compression: subnormal floats"] += int(subnormal.sum())
        if codec == "HCOMPRESS_1":
            how = f"{'with' if h['ZVAL2'] else 'without'} SMOOTH"
            seen[f"HCOMPRESS: {'SCALE' if h['ZVAL1'] else 'lossless'}, {how}"] += 1
        if codec == "RICE_1":
            seen[f"Rice: BYTEPIX {t.bytepix}, BLOCKSIZE {t.block}"] += 1
            names = {h.get("ZNAME1"), h.get("ZNAME2")}
            seen["absent: the name BLOCKSIZE"] += "BLOCKSIZE" not in names
            seen["absent: BYTEPIX"] += "BYTEPIX" not in names
            seen["absent: ZTILE1 and ZTILE2"] += "ZTILE1" not in h
        if t.is_quantised or "ZSCALE" in h:
            method = h.get("ZQUANTIZ", "NO_DITHER")
            seen[f"quantised: {method}"] += 1
            seen["absent: ZQUANTIZ"] += "ZQUANTIZ" not in h
            seen["absent: ZDITHER0"] += "DITHER_" in method and "ZDITHER0" not in h
            seen["zeros that SUBTRACTIVE_DITHER_2 keeps"] += int((b.values == 0).sum()) * method.endswith("2")
        elif bitpix < 0:
            seen["floats without quantisation"] += 1
        for name in ("GZIP_COMPRESSED_DATA", "UNCOMPRESSED_DATA"):
            if name in t.rows.dtype.names:
                seen[f"tiles in {name}"] += int((t.rows[name][:, 0] > 0).sum())
        seen["descriptors of 64 bits"] += t.rows["COMPRESSED_DATA"].dtype == ">i8"
        seen["THEAP and a gap"] += "THEAP" in h
        seen["bytes beyond 4 GB"] += len(t.file) > 1 << 32
        shapes = {
            "one row": tile[0] == 1 and tile[1] >= columns > 1,
            "one column": tile[1] == 1 and tile[0] >= rows > 1,
            "one pixel wide, several high": tile[1] == 1 and 1 < tile[0] < rows,
            "the whole image": tile == (rows, columns),
            "larger than the image": tile[0] > rows or tile[1] > columns,
            "several rows and columns": 1 < tile[0] < rows and 1 < tile[1] < columns,
            "less than a block": math.prod(tile) < 16,
            "longer than the random sequence": math.prod(tile) > 10000,
            "one pixel wide in the last column": tile[1] > 1 and columns % tile[1] == 1,
        }
        for shape, is_so in shapes.items():
            seen[f"tiles: {shape}"] += is_so
        lost = np.isnan(b.values)
        if lost.any():
            how = next((k for k in ("ZBLANK", "BLANK") if k in h), "a column ZBLANK")
            how = "NaN" if bitpix < 0 and not (t.is_quantised or "ZSCALE" in h) else how
            seen[f"missing pixels: marked by {how}"] += int(lost.sum())
        if (b.height, b.width) == (rows, columns):
            by_row = np.add.reduceat(lost[0], np.arange(0, rows, tile[0]), axis=0, dtype="i8")
            by_tile = np.add.reduceat(by_row, np.arange(0, columns, tile[1]), axis=1).ravel()
            seen["missing pixels: a whole tile"] += int((by_tile == t.sizes).sum())
        y, x = b.corners.T
        at_right, at_top = x + b.width == columns, y + b.height == rows
        seen["missing pixels: in the last column, whose tiles are one pixel wide"] += int(
            lost[at_right][:, :, -1].sum() * shapes["one pixel wide in the last column"]
        )
        places = {
            "first pixel of the image": (y == 0) & (x == 0),
            "last pixel of the image": at_right & at_top,
            "first pixel of the last row": (x == 0) & at_top,
            "last pixel of the first row": at_right & (y == 0),
            "full rows": np.full(len(y), b.width == columns),
            "full columns": np.full(len(y), b.height == rows),
            "single pixels": np.full(len(y), b.height == b.width == 1),
            "across tiles in both directions": (y // tile[0] < (y + b.height - 1) // tile[0])
            & (x // tile[1] < (x + b.width - 1) // tile[1]),
            "inside one tile": (y // tile[0] == (y + b.height - 1) // tile[0])
            & (x // tile[1] == (x + b.width - 1) // tile[1]),
        }
        for place, count in places.items():
            seen[f"cutouts: {place}"] += int(count.sum())
    return seen


def cover_damage(rng, folder):
    seen = collections.Counter()
    for generate, *place in ((probes.damaged_cells,), (probes.damaged_boxes,), (probes.damaged_files, folder)):
        for label, _ in generate(rng, probes.ENOUGH[generate.__name__], *place):
            seen[f"{generate.__name__}: {label.split(' in RICE')[0].split(' in ')[0]}"] += 1
    return seen


def expected():
    """What a normal draw has to contain, for each of the functions above."""
    cells = {f"{n} cells in one call" for n in probes.CELL_COUNTS if n <= 65} | {"cells of one pixel"}
    cells |= {f"cells that start at bit {k} of a byte" for k in range(8)}
    cells |= {"more than 65 cells in one call", "cells that start a tile", "cells that end a tile"}
    cells |= {
        "more than 512 cells in one call",
        "cells of more than 65,535 pixels",
        "streams that start with their cell",
    }
    for bytepix, low_bits in probes.LOW_BITS.items():
        cells.add(f"{bytepix} bytes per pixel: differences that wrap around")
        for block in (16, 32):
            kind = f"{bytepix} bytes per pixel, blocks of {block}"
            cells |= {f"{kind}: {low:2} low bits" for low in range(low_bits)}
            cells |= {f"{kind}: repeated pixel", f"{kind}: raw", f"{kind}: raw blocks of small differences"}
            cells |= {f"{kind}: cells of whole blocks", f"{kind}: cells that end in a short block"}
    scales = {
        f"{flags}, {dither}"
        for flags in ("no flags", "HAS_BLANK", "EXACT_ZERO", "both flags")
        for dither in ("dithered", "not dithered")
    }
    scales |= {f"{n} values" for n in probes.LENGTHS}
    scales |= {f"results: {what}" for what in ("NaN", "infinite", "zero", "minus zero", "subnormal")}
    scales |= {f"marked as {what}, flag {state}" for what in ("missing", "zero") for state in ("set", "not set")}
    cutouts = {f"file: {file.name}" for file, _ in probes._survey_images()} | {"file: synthetic"}
    cutouts |= {f"codec: RICE_1, BITPIX {n}" for n in (8, 16, 32, -32, -64)}
    cutouts |= {f"codec: {c}, BITPIX {n}" for c in ("GZIP_1", "HCOMPRESS_1") for n in (8, 16, 32, -32)
                if (c, n) != ("GZIP_1", 32)}  # fmt: skip
    cutouts |= {"codec: GZIP_1, BITPIX 32", "codec: GZIP_2, BITPIX 16", "codec: GZIP_2, BITPIX -32"}
    cutouts |= {"codec: GZIP_2, BITPIX -64", "codec: PLIO_1, BITPIX 16", "codec: PLIO_1, BITPIX 32"}
    cutouts |= {f"codec: none, BITPIX {n}" for n in (8, 16, 32, 64, -32, -64)} | {"codec: PLIO_1, BITPIX 8"}
    cutouts |= {
        f"no compression: {what}"
        for what in (
            "in HDU 0",
            "in an extension",
            "scaled integers",
            "scaled floats",
            "integers that BZERO makes unsigned",
            "minus zero",
            "subnormal floats",
        )
    }
    cutouts |= {
        f"HCOMPRESS: {how}" for how in ("lossless, without SMOOTH", "SCALE, without SMOOTH", "SCALE, with SMOOTH")
    }
    cutouts |= {f"Rice: BYTEPIX {bytepix}, BLOCKSIZE {block}" for bytepix in (1, 2, 4) for block in (16, 32)}
    cutouts |= {f"absent: {k}" for k in ("the name BLOCKSIZE", "BYTEPIX", "ZTILE1 and ZTILE2", "ZDITHER0", "ZQUANTIZ")}
    cutouts |= {f"quantised: {method}" for method in probes.METHODS} | {"floats without quantisation"}
    cutouts |= {"tiles in GZIP_COMPRESSED_DATA", "tiles in UNCOMPRESSED_DATA"}
    cutouts |= {"descriptors of 64 bits", "THEAP and a gap", "bytes beyond 4 GB"}
    cutouts |= {
        f"tiles: {shape}"
        for shape in (
            "one row",
            "one column",
            "one pixel wide, several high",
            "the whole image",
            "larger than the image",
            "several rows and columns",
            "less than a block",
            "longer than the random sequence",
            "one pixel wide in the last column",
        )
    }
    cutouts |= {f"missing pixels: marked by {how}" for how in ("ZBLANK", "BLANK", "NaN", "a column ZBLANK")}
    cutouts |= {"missing pixels: in the last column, whose tiles are one pixel wide", "missing pixels: a whole tile"}
    cutouts |= {"zeros that SUBTRACTIVE_DITHER_2 keeps"}
    cutouts |= {
        f"cutouts: {place}"
        for place in (
            "first pixel of the image",
            "last pixel of the image",
            "first pixel of the last row",
            "last pixel of the first row",
            "full rows",
            "full columns",
            "single pixels",
            "across tiles in both directions",
            "inside one tile",
        )
    }
    boxes = {f"{bits} bits, {scale}, {smooth} smoothing" for bits in (32, 64) for scale in ("a scale", "no scale")
             for smooth in ("with", "without")}  # fmt: skip
    boxes |= {f"{bits} bits, {n} bit planes or less" for bits in (32, 64) for n in (0, 8, 16, 24, 32)}
    boxes |= {f"64 bits, {n} bit planes or less" for n in (40, 64)}
    boxes |= {
        "gaps between the boxes in the array",
        "several boxes of one tile",
        "tiles of several shapes in one call",
        "one value, without any bit plane",
        "a sum below zero",
        "a sum of more than 32 bits",
        "a plane as a tree",
        "a plane as a bitmap",
        "tiles of two rows or columns",
        "tiles with odd sides",
        "tiles that are more than 1000 pixels long",
        "whole tiles",
        "single pixels",
    }
    damage = {f"damaged_cells: {kind}" for kind in probes.CELL_DAMAGE}
    damage |= {f"damaged_boxes: {kind}" for kind in probes.BOX_DAMAGE}
    damage |= {f"damaged_files: {kind.split(' in ')[0]}" for kind in probes.FILE_DAMAGE}
    return {
        "rice_cells": cells,
        "to_float32": scales,
        "hcompress_boxes": boxes,
        "image_cutouts": cutouts,
        "damage": damage,
    }


def coverage(seed, folder):
    return {
        "rice_cells": cover_cells(np.random.default_rng(seed)),
        "to_float32": cover_scales(np.random.default_rng(seed)),
        "hcompress_boxes": cover_boxes(np.random.default_rng(seed)),
        "image_cutouts": cover_cutouts(np.random.default_rng(seed), folder),
        "damage": cover_damage(np.random.default_rng(seed), folder),
    }


@pytest.mark.parametrize("seed", [21, 22])
def test_a_normal_draw_leaves_nothing_out(seed, tmp_path):
    seen, wanted = coverage(seed, tmp_path), expected()
    for part, whats in wanted.items():
        assert not [what for what in sorted(whats) if not seen[part][what]], part
    longest = [seen["rice_cells"][f"{bytepix} bytes per pixel: longest run of zeros"] for bytepix in (1, 2, 4)]
    assert longest[0] == 255 and longest[1] == 65535 and longest[2] > 65536


def main(seed):
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        start = time.perf_counter()
        for name in GENERATORS:
            begun = time.perf_counter()
            n = sum(1 for _ in draw(name, seed, folder=folder if name in ("image_cutouts", "damaged_files") else None))
            print(f"{name:16}{n:5} batches in {time.perf_counter() - begun:5.1f} s")
        print(f"{'together':16}{time.perf_counter() - start:22.1f} s")
        for part, whats in coverage(seed, folder).items():
            print(f"\n{part}")
            for what, count in sorted(whats.items()):
                print(f"  {count:9}  {what}" if count else f"  {'never':>9}  {what}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
