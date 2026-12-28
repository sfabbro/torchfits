"""What torchfits writes at random is what Astropy and CFITSIO find there, and nothing in it is against the standard.

With $CFITSIO_TREE, the source of CFITSIO, `fitsverify` has a look at each file. It knows more rules than anybody else.
TORCHFITS_FILES and TORCHFITS_SEED ask for more files and for others, as in test_random_files.py.
"""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from torchfits import _native

fits = pytest.importorskip("astropy.io.fits")
pytest.importorskip("pyarrow")

from against_astropy import LETTERS, differences, heap, raw_field, same, shown
from made_by_astropy import NUMBERS, UNITS, numbers, pick, shape_of_image, split, text

ROOT = Path(__file__).resolve().parents[2]
FILES = int(os.environ.get("TORCHFITS_FILES", 200))
FIRST = 1_000_000 * int(os.environ.get("TORCHFITS_SEED", 1))
TOGETHER = 20
CODECS = "RICE_1", "GZIP_1", "GZIP_2", "PLIO_1", "HCOMPRESS_1"
# The letters of CFITSIO for types that FITS does not have, and what the file has for them.
OFFSETS = {"S": ("i1", "B", -(2**7)), "U": ("u2", "I", 2**15), "V": ("u4", "J", 2**31), "W": ("u8", "K", 2**63)}


@pytest.fixture(autouse=True)
def numpy_arrays():
    before = _native.set_library("numpy")
    yield
    _native.set_library(before)


@pytest.fixture(scope="session")
def fitsverify(tmp_path_factory):
    """The program, or None without the source of CFITSIO."""
    if "CFITSIO_TREE" not in os.environ:
        return None
    sys.path.insert(0, str(ROOT / "rust" / "compat" / "tests"))
    import reference

    library, program = reference.build(), tmp_path_factory.mktemp("fitsverify") / "fitsverify"
    folder = reference.TREE / "utilities"
    sources = folder / "ftverify.c", *folder.glob("fvrf_*.c")
    command = ["gcc", "-w", "-DSTANDALONE", f"-I{reference.TREE}", "-o", program, *sources, library, "-lm"]
    subprocess.run([*command, f"-Wl,-rpath,{library.parent}"], check=True)
    return program


# ---- what to write ---------------------------------------------------------------------------------------------------


def header(random):
    """Keywords, each only once, and what stands behind the `/`."""
    # Astropy takes a `&` away that ends a text.
    out = []
    for number in range(int(random.integers(0, 12))):
        name = pick(random, f"KEY{number}", f"HIERARCH ESO DET {number}", f"A LONGER NAME {number}", f"A-B_{number}")
        value = pick(
            random,
            text(random, 40).rstrip(" &"),
            text(random, 300).rstrip(" &"),
            int(random.integers(-(2**60), 2**60)),
            10**25,
            bool(random.integers(2)),
            float(random.normal()) * 10.0 ** int(random.integers(-300, 300)),
            -0.0,
            complex(1.5, -2e30),
            None,
        )
        # Nor does it like comments that end with a quote.
        out.append((name, value, pick(random, "", text(random, 30).replace("'", "").strip())))
    out += [(name, text(random, 150).rstrip(), "") for name in ("COMMENT", "HISTORY") if random.random() < 0.3]
    return out


def array(random, dtype, shape):
    """Numbers that lie in the memory in any way."""
    given = numbers(random, dtype, shape)
    if given.ndim > 1 and random.random() < 0.2:
        given = np.asfortranarray(given)
    if given.ndim and random.random() < 0.1:
        given = np.repeat(given, 2, 0)[::2]
    if random.random() < 0.1:
        given = given.astype(given.dtype.newbyteorder())
    return given


def image(random, codec):
    """An HDU for `write_file` with pixels, or without any."""
    if codec is None:
        dtype = pick(random, "u1", "i1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8")
        given = None if random.random() < 0.05 else array(random, dtype, shape_of_image(random))
        return {"data": given, "header": {}, "_cards": header(random)}
    is_bands = codec == "HCOMPRESS_1"
    dtype = pick(random, "u1", "i2", "i4", *([] if codec == "PLIO_1" else ["f4", "f8", "i1", "u2"]))
    shape = tuple(max(side, 4 if is_bands else 1) for side in shape_of_image(random, 3))
    shape = (4, *shape) if is_bands and len(shape) == 1 else shape
    given = array(random, dtype, shape)
    if given.dtype.kind in "iu" and codec in ("PLIO_1", "HCOMPRESS_1"):
        given = (given.astype("i8") % 100).astype(given.dtype)
    if given.dtype.kind == "f":
        given = np.where(np.isfinite(given), given, 7).astype(dtype)
    tile = [int(pick(random, 1, side, random.integers(1, side + 1))) for side in shape]
    if is_bands:
        tile = [*([1] * (len(shape) - 2)), *shape[-2:]]
    options = {
        "quantize_level": float(pick(random, 16, 4, -0.1, 0.5, *([0] if codec.startswith("GZIP") else []))),
        "quantize_method": pick(random, -1, 1, 2),
        "dither_seed": int(pick(random, 0, 1, 10_000)),
    }
    if random.random() < 0.6:
        options["tile_dims"] = tile[::-1]
    return {"data": given, "header": {}, "_cards": header(random), "_compression": options}


def column(random, rows):
    """The values of a column, what the caller says about them, and what the file should have."""
    letter, repeat = pick(random, *"LBIJKEDCMSUVWAPQ"), int(pick(random, 1, 1, 1, 2, 3, 7, 40))
    schema = {"unit": pick(random, *UNITS), "format": f"{repeat}{letter}"}
    if letter == "A":
        width = pick(random, 1, 3, 20)
        given = [text(random, width) for _ in range(rows)]
        return given, schema | {"format": f"{width}A"}, np.array(given, f"S{width}")
    if letter in "PQ":
        of = pick(random, *"BIJKEDCM")
        given = [array(random, NUMBERS[of], (int(random.choice([0, 0, 1, 3, 20])),)) for _ in range(rows)]
        return given, schema | {"format": f"1{letter}{of}"}, given
    dtype = "?" if letter == "L" else OFFSETS[letter][0] if letter in OFFSETS else NUMBERS[letter]
    given = array(random, dtype, (rows,) if repeat == 1 else (rows, repeat))
    if letter in "BIJK" and random.random() < 0.3:
        info = np.iinfo(dtype)
        schema["null"] = int(pick(random, 0, 99, info.min, info.max))
    if letter in "BIJKEDCM" and random.random() < 0.3:
        schema |= {"bscale": pick(random, 0.5, 2, -0.1), "bzero": pick(random, 0, 1e5, -0.25)}
    if (dim := split(random, repeat)) and rows:
        schema["dim"] = dim
    if random.random() < 0.3 and letter not in OFFSETS and "bscale" not in schema:
        del schema["format"]
    return given, schema, given


def text_column(random, rows):
    """The same for a table of texts."""
    kind, schema = pick(random, *"AIEFD"), {"unit": pick(random, *UNITS)}
    if kind == "A":
        width = pick(random, 1, 3, 20)
        given = [text(random, width) for _ in range(rows)]
        return given, schema | {"format": f"A{width}"}, np.array(given, f"S{width}")
    if kind == "I":
        width = int(random.integers(2, 19))
        given = random.integers(-(10 ** (width - 1)) + 1, 10 ** (width - 1), rows)
        return given, schema | {"format": f"I{width}"} | pick(random, {}, {"null": "*"}), given
    given = random.normal(0, 1000, rows)
    return given, schema | {"format": {"E": "E24.16", "D": "D25.17", "F": "F25.16"}[kind]}, given


def table(random, make=column):
    """Columns for `write_table`, what the caller says about them, and what the file should have."""
    rows = int(pick(random, 0, 1, 2, 9, 300))
    made = {f"C{i}": make(random, rows) for i in range(int(random.integers(1, 8)))}
    return tuple({name: parts[i] for name, parts in made.items()} for i in range(3))


# ---- what is there ---------------------------------------------------------------------------------------------------


def wrong_cards(given, found):
    for name, value, comment in given:
        name = name.removeprefix("HIERARCH ")
        if name in ("COMMENT", "HISTORY"):
            # Other cards with this name can be there as well.
            if value.rstrip() not in "".join(card.ljust(72) for card in found[name]):
                yield f"{name} {value!r} has become {found[name]!r}"
            continue
        read = None if isinstance(found[name], fits.card.Undefined) else found[name]
        if repr(read) != repr(value):
            yield f"{name} = {value!r} has become {read!r}"
        # What there is no room for is cut off.
        if not comment.startswith(found.comments[name]):
            yield f"the comment {comment!r} of {name} has become {found.comments[name]!r}"


def wrong_pixels(given, hdu, options):
    data = hdu.data
    if given is None:
        return () if data is None else ("there are pixels",)
    if data is None:
        return () if 0 in given.shape and hdu.shape == given.shape else (f"there are no pixels of {given.shape}",)
    if given.dtype.kind == "f" and options and (level := options["quantize_level"]) != 0:
        if data.shape != given.shape:
            return (f"the shape is {data.shape}",)
        # A negative level is the step itself. Others are a part of the noise, which here is not known.
        off = np.abs(data - given).max()
        return () if level > 0 or off < 0.51 * -level + 1e-6 * np.abs(given).max() else (f"pixels are off by {off}",)
    return () if same(data, given) else (shown(data, given),)


def wrong_columns(columns, hdu):
    for place, (name, expected) in enumerate(columns.items()):
        letter = hdu.columns[place].format.lstrip("0123456789")[0]
        found = hdu.data.field(place) if letter in "PQL" else raw_field(hdu, place)
        if letter in "PQ" and "A" not in hdu.columns[place].format:
            data, of = heap(hdu), hdu.columns[place].format.lstrip("0123456789")[1]
            for row, (count, start) in enumerate(raw_field(hdu, place).tolist()):
                found = np.frombuffer(data, LETTERS[of], count, start)
                if not same(found, expected[row]):
                    yield f"{name}, row {row}: {shown(found, expected[row])}"
            continue
        if isinstance(expected, np.ndarray) and expected.dtype.kind == "S":
            if [bytes(cell).rstrip(b" \0") for cell in found.tolist()] != [cell.rstrip() for cell in expected.tolist()]:
                yield f"{name} has other texts"
            continue
        if isinstance(hdu, fits.TableHDU):
            found = np.array([float(cell.decode().replace("D", "E")) for cell in found.tolist()])
            if not np.allclose(found, expected, 1e-12, 1e-12):
                yield f"{name} has other numbers"
            continue
        for of, _, zero in OFFSETS.values():
            if expected.dtype.newbyteorder("=") == np.dtype(of):
                found = (found.astype("O") + zero).astype(of)
        expected = np.asarray(expected)
        if not same(found.reshape(expected.shape), expected):
            yield f"{name}: {shown(found.reshape(expected.shape), expected)}"


def complaints(program, path):
    """What fitsverify says, apart from what we do on purpose or cannot help."""
    done = subprocess.run([program, "-l", path], capture_output=True, text=True, errors="replace", timeout=60)
    lines = done.stdout.splitlines()
    lines = [line for line in lines if line.startswith(("*** Error", "*** Warning"))]
    # The caller wants a keyword without a value, and gives several images the same name, which is none.
    asked_for = "has a null value", "have identical type/name/version"
    return [line for line in lines if not line.endswith((*(f"{text}." for text in asked_for), *asked_for))]


def stream(random, path, codec, hdu):
    """Write a compressed image some rows at a time, which then has no other cards."""
    given = np.ascontiguousarray(hdu["data"]).astype(hdu["data"].dtype.newbyteorder("="))
    out = _native.ImageStream(path, given.shape, given.dtype.name, codec, hdu["_compression"])
    each = out.tile_rows * int(random.integers(1, 5))
    for row in range(0, len(given), each):
        out.write(given[row : row + each], row)
    out.close()
    hdu["_cards"] = []


def write(random, path):
    """Write a file, and return what is wrong with it."""
    has_sums, kind = bool(random.integers(2)), random.integers(4)
    codec = pick(random, *CODECS) if kind == 1 else None
    if kind < 2:
        hdus = [image(random, codec) for _ in range(int(random.integers(1, 4)))]
        for hdu in hdus:
            if codec is None and random.random() < 0.3:
                columns, schema, expected = table(random)
                hdu.update({"_raw_data": columns, "_schema": schema, "_expected": expected})
        if codec and len(hdus) == 1 and hdus[0]["data"].size and random.random() < 0.5:
            stream(random, path, codec, hdus[0])
        else:
            _native.write_file(path, hdus, checksum=has_sums, algorithm=codec)
        # Compressed images and tables cannot come first.
        if codec or "_raw_data" in hdus[0]:
            hdus.insert(0, {"data": None, "_cards": []})
    else:
        columns, schema, expected = table(random, column if kind == 2 else text_column)
        cards = header(random)
        rows = len(columns["C0"])
        first = int(pick(random, rows, random.integers(0, rows + 1)))
        parts = [
            {name: values[part] for name, values in columns.items()} for part in (slice(first), slice(first, None))
        ]
        _native.write_table(path, parts[0], schema=schema, ascii=kind == 3, cards=cards, checksum=has_sums)
        if first < rows:
            # A new table gets the numbers that the file has, and one that is there those that a reader finds.
            stored = [name for name in schema if "bscale" in schema[name]]
            _native.append_rows(path, 1, parts[1], stored=stored)
        hdus = [{"data": None, "_cards": []}, {"_expected": expected, "_cards": cards}]
    return hdus


def wrong(path, hdus):
    """A line for each thing that is not as it was given."""
    options = {"memmap": False, "uint": True}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(path, **options) as file:
            file.verify("exception")
            if len(file) != len(hdus):
                return [f"{len(file)} HDUs instead of {len(hdus)}"]
            found = []
            for number, (given, hdu) in enumerate(zip(hdus, file)):
                lines = [*wrong_cards(given["_cards"], hdu.header)]
                if "_expected" in given:
                    lines += wrong_columns(given["_expected"], hdu)
                else:
                    lines += wrong_pixels(given["data"], hdu, given.get("_compression"))
                found += [f"HDU {number}: {line}" for line in lines]
    return found


@pytest.mark.parametrize("first", range(FIRST, FIRST + FILES, TOGETHER))
def test_files_that_torchfits_writes(tmp_path, first, fitsverify):
    found = []
    for seed in range(first, first + TOGETHER):
        path = str(tmp_path / f"{seed}.fits")
        lines = wrong(path, write(np.random.default_rng(seed), path)) + differences(path)
        lines += complaints(fitsverify, path) if fitsverify else []
        found += [f"seed {seed}, {line}" for line in lines]
    assert not found, "\n".join(found[:20])
