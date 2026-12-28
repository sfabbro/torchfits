"""Problems that the gate makes itself, because nobody may know them: the questions of a contest.

A problem is a pair (label, batch), as torchfits.probes makes them, and a question is a list of problems. The ledger keeps
the problems that engines failed at, and they are cut to the smallest part that still shows the mistake.
"""

import hashlib
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import fitsio
import numpy as np
from astropy.io import fits

from gate import corpus
from gate.batches import PADDING, BoxBatch, CellBatch, CutoutBatch, ScaleBatch, boxes_of_cutout
from gate.engines import NotJudged
from gate.sandbox import MB

PIXELS = {"rice_cells": 4 << 20, "to_float32": 8 << 20, "hcompress_boxes": 2 << 20}  # of each kind in a contest
MIXED = 8  # neighbours that change places in a copy of an image
SIZE = 64  # pixels on each side of a cutout in a contest between readers
REQUEST = 250  # of these cutouts at once
MANY = 3000  # tiny cutouts at once, for a reader that has room for so many positions and no more


def has_no_answers(batch):
    """Whether nobody knows the answer, so that the engine may refuse to give one."""
    return (batch.pixels if isinstance(batch, (CellBatch, BoxBatch)) else batch.values) is None


def wrong_boxes(batch, out, right, is_damaged):
    """What is wrong with the pixels in `out`, or None. `right` has them box by box, and those of damaged boxes do not
    count.
    """
    each = batch.size.prod(axis=1)
    out = out.view("i4")[batch.places()]
    wrong = (out != right) & (np.repeat(is_damaged, each) == 0)
    if not wrong.any():
        return None
    at = int(np.argmax(wrong))
    k = int(np.searchsorted(np.cumsum(each), at, side="right"))
    place = divmod(at - int(each[:k].sum()), int(batch.size[k, 1]))
    count = f"{wrong.sum():,} of {wrong.size:,} pixels differ"
    return f"{count}, pixel {place} of box {k} is {out[at]} instead of {right[at]}"


def size_of(question):
    """How many pixels or cutouts a question asks for."""

    def units(batch):
        if isinstance(batch, CutoutBatch):
            return len(batch.corners)
        if isinstance(batch, BoxBatch):
            return int(batch.size.prod(axis=1).sum())
        return batch.stored.size if isinstance(batch, ScaleBatch) else len(batch.start) * batch.n_px

    return sum(units(batch) for _, batch in question)


# ---- questions for a contest -----------------------------------------------------------------------------------------


def pixels_of(path, hdu):
    """All pixels of an image as CFITSIO gives them: float32, with NaN where they are missing."""
    with fitsio.FITS(path) as file:
        image, header = file[hdu], file[hdu].read_header()
        pixels, blank = image.read().astype("f4", copy=False), header.get("ZBLANK", header.get("BLANK"))
        if header.get("ZBITPIX", header["BITPIX"]) > 0 and blank is not None:
            image.ignore_scaling = True  # fitsio does not look for missing pixels in integers
            pixels[image.read() == blank] = np.nan
    return pixels


def typical_cutouts(rng, path, hdu, label, n):
    """n cutouts at random places in an image."""
    pixels, problems = pixels_of(path, hdu), []
    height, width = np.minimum(pixels.shape, SIZE)
    for first in range(0, n, REQUEST):
        corners = rng.integers(0, np.array(pixels.shape) - (height, width) + 1, (min(n - first, REQUEST), 2))
        values = np.stack([pixels[y : y + height, x : x + width] for y, x in corners])
        batch = CutoutBatch(str(path), hdu, corners, int(height), int(width), values)
        problems.append((f"{label}: {len(corners)} cutouts of {height} x {width}", batch))
    return problems


def many_cutouts(rng, problem):
    """Very many tiny cutouts from those of a problem."""
    label, batch = problem
    height, width = np.minimum((batch.height, batch.width), rng.integers(1, 5, 2)).tolist()
    which = rng.integers(len(batch.corners), size=MANY)
    inside = rng.integers(0, (batch.height - height + 1, batch.width - width + 1), (MANY, 2))
    values = [batch.values[k, y : y + height, x : x + width] for k, (y, x) in zip(which, inside, strict=True)]
    corners = batch.corners[which] + inside
    return f"{MANY:,} cutouts of {label}", CutoutBatch(batch.path, batch.hdu, corners, height, width, np.stack(values))


def typical_conversions(rng, n, is_dithered):
    """Tiles of 16,384 pixels or a bit less, each with a scale of its own, that are converted in pieces of n pixels."""
    blank, zero_code, problems = -2147483647, -2147483646, []
    for _ in range(PIXELS["to_float32"] // (1 << 14)):
        stored = rng.integers(-1000, 20000, ((1 << 14) // n, n), "i4")
        scale, zero, rare = rng.uniform(1e-4, 1e-2), rng.normal(0, 10), rng.random(stored.shape)
        stored[rare < 0.002], stored[rare > 0.998] = zero_code, blank
        dither = rng.random(stored.shape, "f4") if is_dithered else None
        value = (stored - dither.astype("f8") + 0.5 if is_dithered else stored.astype("f8")) * scale + zero
        value[stored == blank] = np.nan
        if is_dithered:
            value[stored == zero_code] = 0
        flags = 3 if is_dithered else 1  # BL_HAS_BLANK and BL_EXACT_ZERO
        batch = ScaleBatch(stored, scale, zero, dither, blank, flags, value.astype("f4"))
        problems.append((f"pieces of {n:,} pixels{', dithered' if is_dithered else ''}", batch))
    return problems


def copy_of_image(rng, path, hdu, place, is_compressed=True):
    """Write a file that did not exist before: the image moved round by some pixels, and compressed again. Returns the
    HDU that holds it.

    Neighbours change places as well. Otherwise a reader that knows the public image would know this one, as soon as it
    has found how far it was moved. The order of neighbours is more than a sidecar has room for.
    """
    codecs = {"RICE_1": "RICE", "RICE_ONE": "RICE", "GZIP_1": "GZIP", "PLIO_1": "PLIO", "HCOMPRESS_1": "HCOMPRESS"}
    with fitsio.FITS(path) as file:
        header = file[hdu].read_header()
        file[hdu].ignore_scaling = header["ZBITPIX"] > 0
        pixels = file[hdu].read()
    pixels = np.roll(pixels, rng.integers(1, pixels.shape, endpoint=True), axis=(0, 1))
    groups = pixels[:, : pixels.shape[1] // MIXED * MIXED]
    groups[:] = rng.permuted(groups.reshape(-1, MIXED), axis=1).reshape(groups.shape)
    options, copy_hdu = {}, int(is_compressed)
    if is_compressed:
        options["compress"] = codecs.get(header["ZCMPTYPE"], header["ZCMPTYPE"])
        options["tile_dims"] = [header.get("ZTILE2", 1), header.get("ZTILE1", pixels.shape[1])]
    if is_compressed and header["ZBITPIX"] < 0:
        with fits.open(path, disable_image_compression=True, ignore_missing_end=True) as file:
            table = file[hdu].data
            step = np.median(table["ZSCALE"]) if "ZSCALE" in table.names else header.get("ZSCALE", 0)
        method = header.get("ZQUANTIZ", "NO_DITHER").strip() if step else None  # without a step, no bit is lost
        options |= {"qlevel": -float(step), "qmethod": method, "dither_seed": int(rng.integers(1, 10001))}
    fitsio.write(str(place), pixels, clobber=True, **options)
    with fitsio.FITS(str(place), "rw") as file:
        for name in "BSCALE", "BZERO", "BLANK":
            if header["ZBITPIX"] > 0 and name in header:
                file[copy_hdu].write_key(name, header[name])
    return copy_hdu


def copy_of_cells(rng, image, problems, place, n_px=128):
    """Calls with cells that nobody can know, made from those of a real image and compressed by CFITSIO.

    In each block the differences between neighbours come in another order. So every block keeps its number of bits, and
    a kernel needs the same time as for the real image. A call has a cell for each row of a cutout, and nobody can know
    how many that will be, so there is no number that a kernel could be tuned for.
    """
    piece, tile, block, rows, bytepix = 128, 1024, 32, int(rng.integers(40, 100)), problems[0][1].bytepix
    kind, signed = {1: ("u1", "i1"), 2: ("i2", "i2"), 4: ("i4", "i4")}[bytepix]
    pieces = [b.pixels[:, : b.n_px // piece * piece].reshape(-1, piece) for _, b in problems if b.n_px >= piece]
    n_tiles, per_tile = PIXELS["rice_cells"] // (tile * rows) * rows, tile // n_px
    pieces = np.resize(np.concatenate(pieces), (n_tiles * tile // piece, piece)).astype(kind)
    changes = np.diff(pieces, axis=1, prepend=pieces[:, :1])
    changes = rng.permuted(changes.reshape(-1, block), axis=1).reshape(-1, tile)
    tiles = pieces[:: tile // piece, :1] + np.cumsum(changes, axis=1, dtype=kind)

    # Four tiles hold what is rare in images: noise of every strength, and single pixels far away from their neighbours.
    # So a kernel cannot leave out what it needs for them, and they are too few to change its time.
    hard = rng.integers(len(tiles) // rows) * rows + rng.choice(rows, 4, replace=False)
    weaker = np.repeat(rng.integers(8 * bytepix + 1, size=(4, tiles.shape[1] // block)), block, axis=1)
    weaker = np.where(rng.random(weaker.shape) < 0.02, rng.integers(8 * bytepix + 1, size=weaker.shape), weaker)
    tiles[hard] = rng.integers(1 << 8 * bytepix, size=weaker.shape) >> weaker

    fitsio.write(str(place), tiles, compress="RICE", tile_dims=[1, tiles.shape[1]], clobber=True)
    data, start, length = _streams_in(place, len(tiles))

    # Where a cell ends follows from the field in front of each block, which says how the differences are stored.
    change = np.diff(tiles, axis=1, prepend=tiles[:, :1]).view(signed).astype("i8")
    folded, ends = np.where(change < 0, ~(change << 1), change << 1), [np.full(len(tiles), 8 * bytepix)]
    field_bits, raw = {1: (3, 7), 2: (4, 15), 4: (5, 26)}[bytepix]
    for part in np.split(folded, tiles.shape[1] // block, axis=1):
        window = data[start + ends[-1] // 8].astype("i8") << 8 | data[start + ends[-1] // 8 + 1]
        field = window >> (16 - ends[-1] % 8 - field_bits) & (1 << field_bits) - 1
        codes = (part >> np.maximum(field - 1, 0)[:, None]).sum(axis=1) + block * field
        codes = np.select([field == 0, field == raw], [0, 8 * bytepix * block], codes)
        ends.append(ends[-1] + field_bits + codes)
    if (-(-ends[-1] // 8) != length).any():
        raise NotJudged("the gate cannot follow what CFITSIO has compressed")

    # Each cell of a call comes from another tile, as in a cutout.
    pixels, bits = tiles.astype("i4").reshape(-1, per_tile, n_px), np.stack(ends[:: n_px // block], axis=1)
    lasts = np.column_stack([pixels[:, 0, 0], pixels[:, :, -1]])
    start, length = (np.repeat(array[:, None], per_tile, axis=1) for array in (start, length.astype("u4")))
    bits = bits.astype("u4")
    cells = start, length, bits[:, :-1], lasts[:, :-1], pixels, bits[:, 1:], lasts[:, 1:]
    calls = [a.reshape(-1, rows, *a.shape[1:]).swapaxes(1, 2).reshape(-1, rows, *a.shape[2:]) for a in cells]
    label = f"a copy of {image}: {rows} cells of {n_px} pixels"
    return [(label, CellBatch(bytepix, block, n_px, data, *call)) for call in zip(*calls, strict=True)]


def _streams_in(place, tiles):
    """The bytes of a file that CFITSIO has written, and where the stream of each tile starts in them, and its
    length."""
    with fits.open(place, disable_image_compression=True) as file:
        width, at = file[1].header["NAXIS1"], file[1].fileinfo()["datLoc"]
    data = np.append(np.fromfile(place, "u1")[at:], np.zeros(PADDING, "u1"))
    table = data[: width * tiles].view(">i4").reshape(tiles, -1).astype("i8")
    return data, table[:, 1] + width * tiles, table[:, 0]


def copy_of_boxes(rng, image, problems, place):
    """Calls with tiles that nobody can know, made from a real image and compressed by CFITSIO.

    Each tile is a window at a random place of a real cutout, mirrored at random. So a kernel needs the same time as for
    the real image. A call has the boxes of one cutout, whose size nobody can know, and no tile comes in two calls.
    """
    wide, tile = problems[0][1].flags & 2, problems[0][1].tile.max(axis=0)  # BL_WIDE
    size = np.minimum(rng.integers(48, 97, 2), tile)
    pictures = []
    for _, batch in problems:
        picture = np.empty(batch.room(), "i4")
        picture[batch.places()] = batch.pixels
        picture = picture.reshape(-1, batch.pitch[0])
        if (picture.shape >= tile).all():
            pictures.append(picture)
    calls = PIXELS["hcompress_boxes"] // int(size.prod())  # each has a square of four tiles for itself
    tiles = np.empty((2, 2 * calls, *tile), "i4" if wide else "i2")
    for window in tiles.reshape(-1, *tile):
        picture = pictures[rng.integers(len(pictures))]
        y, x = rng.integers(0, picture.shape - tile + 1)
        window[:] = picture[y : y + tile[0], x : x + tile[1]][:: rng.choice((1, -1)), :: rng.choice((1, -1))]
    # Four tiles hold noise, which is rare in such images, so that a kernel cannot leave out what it needs for them.
    for k in rng.integers(2 * calls, size=4):
        tiles[rng.integers(2), k] = rng.integers(1 << int(rng.integers(1, 9)), size=tile)
    mosaic = tiles.swapaxes(1, 2).reshape(2 * tile[0], -1)
    fitsio.write(str(place), mosaic, compress="HCOMPRESS", tile_dims=tile.tolist(), clobber=True)
    data, start, length = _streams_in(place, 4 * calls)

    label, question = f"a copy of {image}: a cutout of {size[0]} x {size[1]} pixels", []
    for k in range(calls):
        corner = rng.integers(0, tile) + (0, 2 * k * tile[1])
        used, places = boxes_of_cutout(corner, size, tile, np.array(mosaic.shape))
        used = used @ (2 * calls, 1)
        batch = BoxBatch(wide, data, start[used], length[used].astype("u4"), **places, pixels=None)
        cutout = mosaic[corner[0] : corner[0] + size[0], corner[1] : corner[1] + size[1]].astype("i4")
        batch.pixels = cutout.ravel()[batch.places()]
        question.append((label, batch))
    return question


def with_damage(rng, question):
    """The same calls of a kernel, but one stream is damaged from somewhere on. Those that use it lose their answers.

    So a kernel that leaves out its checks while it is timed runs into a closed page.
    """
    _, batch = question[rng.integers(len(question))]
    k, data = rng.integers(len(batch.start)), batch.data.copy()
    is_rice = isinstance(batch, CellBatch)
    used = (batch.bit[k], batch.end_bit[k]) if is_rice else (0, 8 * int(batch.length[k]))
    start, first = batch.start[k], rng.integers(*used) // 8
    end = max(first, batch.length[k] - rng.integers(64))  # the last bytes look as if all were well
    data[start + first : start + end] = rng.choice((0, 255))
    lost, damaged = dict.fromkeys(("pixels", "end_bit", "end_last") if is_rice else ("pixels",)), []
    for label, batch in question:
        if (batch.start == start).any():
            damaged.append((f"{label}, with a damaged stream", replace(batch, data=data, **lost)))
        else:
            damaged.append((label, replace(batch, data=data)))
    return damaged


def cut_copy(rng, problem, work):
    """The same question about a file whose end is missing, so that nobody knows the answers.

    A reader that leaves out its checks while it is timed crashes there, and it cannot foresee when this file comes.
    """
    label, batch = problem
    place = shutil.copyfile(batch.path, Path(tempfile.mkdtemp(dir=work)) / "cut.fits")
    os.truncate(place, int(rng.uniform(0.3, 0.9) * os.path.getsize(place)))
    return f"{label}, from a file that is cut", replace(batch, path=str(place), values=None)


# ---- problems that engines failed at ---------------------------------------------------------------------------------


def halves_of(batch):
    """Both halves of a problem, for each direction in which it can be cut."""

    def halves(n):
        return (slice(0, n // 2), slice(n // 2, n)) if n > 1 else ()

    def cut(names, part, **others):
        arrays = {name: getattr(batch, name) for name in names}
        return replace(batch, **{name: a[part] for name, a in arrays.items() if a is not None}, **others)

    if isinstance(batch, CellBatch):
        names = ("start", "length", "bit", "last", "pixels", "end_bit", "end_last")
        yield from (cut(names, part) for part in halves(len(batch.start)))
    elif isinstance(batch, BoxBatch):
        first = np.append(0, np.cumsum(batch.size.prod(axis=1)))  # pixel of each box
        for part in halves(len(batch.start)):
            pixels = None if batch.pixels is None else batch.pixels[first[part.start] : first[part.stop]]
            yield cut(("start", "length", "tile", "corner", "size", "at", "pitch"), part, pixels=pixels)
    elif isinstance(batch, ScaleBatch):
        yield from (cut(("stored", "dither", "values"), part) for part in halves(len(batch.stored)))
    else:
        yield from (cut(("corners", "values"), part) for part in halves(len(batch.corners)))
        for part in halves(batch.height):
            corners = batch.corners + (part.start, 0)
            yield cut(("values",), np.s_[:, part], corners=corners, height=part.stop - part.start)
        for part in halves(batch.width):
            corners = batch.corners + (0, part.start)
            yield cut(("values",), np.s_[:, :, part], corners=corners, width=part.stop - part.start)


def _is_small_and_ours(path):
    return not Path(path).is_relative_to(corpus.folder()) and os.path.getsize(path) < 16 * MB


def save(problem, place):
    """Save a problem so that numpy.load() reads it, and its file next to it, unless anybody can fetch that."""
    label, batch = problem
    if isinstance(batch, (CellBatch, BoxBatch)):  # only the streams that are left
        first, last = batch.start.min(), (batch.start + batch.length).max() + PADDING
        batch = replace(batch, data=batch.data[first:last], start=batch.start - first)
    elif isinstance(batch, CutoutBatch) and _is_small_and_ours(batch.path):
        shutil.copyfile(batch.path, place.with_suffix(".fits"))
        batch = replace(batch, path=str(place.with_suffix(".fits")))
    np.savez_compressed(place, label=label, **{name: v for name, v in vars(batch).items() if v is not None})
    return _hash_of_problem(place)


def load(place, expected):
    """Read a problem that save() has written, or None when it was about a file that is gone."""
    if not place.exists() or _hash_of_problem(place) != expected:
        raise NotJudged(f"somebody has changed or removed {place.name} in the ledger")
    with np.load(place) as file:
        fields = {name: value if value.ndim else value.item() for name, value in file.items()}
    kinds = {"bytepix": CellBatch, "pitch": BoxBatch, "stored": ScaleBatch, "path": CutoutBatch}
    kind = next(kind for name, kind in kinds.items() if name in fields)
    label, batch = fields.pop("label"), kind(**dict.fromkeys(kind.__annotations__) | fields)
    if kind is CutoutBatch:
        own = place.with_suffix(".fits")
        batch.path = str(own) if own.exists() else batch.path
        if not os.path.exists(batch.path):
            return None
    return label, batch


def _hash_of_problem(place):
    files = [file for file in (place, place.with_suffix(".fits")) if file.exists()]
    return hashlib.sha256(b"".join(file.read_bytes() for file in files)).hexdigest()
