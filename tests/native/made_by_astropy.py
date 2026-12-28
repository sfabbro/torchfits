"""Files that Astropy makes at random, with everything that it can write."""

import bz2
import gzip
import io
import math
import warnings

import numpy as np
from astropy.io import fits
from astropy.table import MaskedColumn, Table

# The numbers of each letter of TFORM, and what TZERO makes of integers for types that FITS has not.
NUMBERS = {"B": "u1", "I": "i2", "J": "i4", "K": "i8", "E": "f4", "D": "f8", "C": "c8", "M": "c16"}
SHIFTED = {"B": ("i1", -(2**7)), "I": ("u2", 2**15), "J": ("u4", 2**31), "K": ("u8", 2**63)}
CODECS = "RICE_1", "RICE_ONE", "GZIP_1", "GZIP_2", "PLIO_1", "HCOMPRESS_1", "NOCOMPRESS"
UNITS = "", "km/s", "10**(-15) erg/s", "a unit with ' and /", "deg"
SPECIAL = 0.0, -0.0, 1.5, 1e-45, -3e-39, 3e38, math.inf, -math.inf, math.nan
REPEATS = 0, 1, 1, 1, 1, 2, 3, 4, 7, 8, 9, 16, 17, 40


def pick(random, *choices):
    """One of these, whatever they are."""
    return choices[int(random.integers(len(choices)))]


def numbers(random, dtype, shape):
    """Numbers of any size, and those at the ends of the type."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return random.random(shape) < 0.5
    if dtype.kind == "c":
        return (numbers(random, f"f{dtype.itemsize // 2}", (*shape, 2)).view(dtype))[..., 0]
    if dtype.kind == "f":
        values = random.normal(0, 10.0 ** random.integers(-3, 8), shape).astype(dtype)
        is_special = random.random(shape) < pick(random, 0, 0.3)
        return np.where(is_special, random.choice(np.array(SPECIAL, dtype), shape), values).astype(dtype)
    info = np.iinfo(dtype)
    low, high = pick(random, (info.min, info.max), (max(info.min, -100), 100))
    return random.integers(low, high, shape, dtype.newbyteorder("="), endpoint=True).astype(dtype)


def text(random, most):
    """A text of any length. It can have blanks at both ends, and what means something elsewhere."""
    letters = random.choice(
        ["a", "bc", "XYZ", "0", "19", " ", "_", "'x", "/", "&", "=", ",", "."], int(random.integers(0, most + 1))
    )
    return "".join(letters)[:most]


# ---- headers ---------------------------------------------------------------------------------------------------------

# Cards as other programs write them, and Astropy leaves them as they are.
RAW = """KEY     = 1.D5|KEY     =                  +7 / plus|KEY     = .5E-3 / no digit in front
KEY     = -0.0|KEY     =|KEY     = / nothing but a comment|KEY     = (1.0, -2.5E3) / complex|KEY     = 1E400
KEY     = 9223372036854775808|KEY     = 'it''s' / quote|KEY     = 'a / b'/no blank|KEY     = '&'|KEY     = T/true
HIERARCH ESO DET CHIP1 = 'long name' / and more|HIERARCH eso small = 5|KEY-A_1 = 0.30000000000000004|KEY     = ''
         a card without a name|KEYWORD without a value|KEY     = '   lead'|COMMENT= 5|HISTORY   = 'text'"""
RAW = RAW.replace("\n", "|").split("|")


def add_cards(random, header):
    """Cards of all kinds, among them several with the same name."""
    for number in range(int(random.integers(0, 12))):
        name = pick(
            random, f"KEY{number}", "SAME", "HIERARCH ESO TEL AMBI", "hierarch ", "A-B_C", f"LONGER NAME {number}"
        )
        value = pick(
            random,
            text(random, 20),
            text(random, 300),
            int(random.integers(-(2**40), 2**40)),
            10**30,
            bool(random.integers(2)),
            float(numbers(random, "f8", (1,))[0]),
            float(random.normal()) * 10.0 ** int(random.integers(-300, 300)),
            complex(1.5, -2e30),
            None,
        )
        if isinstance(value, float) and not math.isfinite(value):
            value = 0.1  # It has no card for them.
        choice = random.integers(8)
        try:
            if choice == 0:
                header.add_comment(text(random, 200))
            elif choice == 1:
                header.add_history(text(random, 70))
            elif choice == 2:
                header.append(fits.Card(), end=True)
            elif choice == 3:
                header.append(fits.Card.fromstring(pick(random, *RAW)), end=True)
            else:
                # Astropy takes a `'` here for the end of the text.
                comment = pick(random, "", text(random, 60).replace("'", ""))
                header.append((name, value, comment), end=True)
        except ValueError:
            continue  # There is no room for this name with this value.


# ---- images ----------------------------------------------------------------------------------------------------------


def shape_of_image(random, most_axes=9):
    """Up to nine axes. Long ones are rare, and so are those without any pixels."""
    axes = int(random.integers(1, most_axes + 1))
    sides = [
        int(random.choice([0, 1, 2, 3, 5, 9, 40, 70], p=[0.02, 0.18, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1]))
        for _ in range(axes)
    ]
    while math.prod(sides) > 20_000:
        sides[int(np.argmax(sides))] //= 3
    return tuple(sides)


def first_image(random):
    return image(random, fits.PrimaryHDU)


def image(random, kind=fits.ImageHDU):
    """An image without compression, whose numbers can have a scale and a number for missing pixels."""
    dtype = pick(random, "u1", "i1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8", ">i2", ">f4", "?", None)
    if dtype is None:
        return kind()
    pixels = numbers(random, dtype if dtype != "?" else "u1", shape_of_image(random))
    out = kind(pixels)
    if pixels.dtype.kind in "iu" and pixels.size and random.random() < 0.4:
        out = kind(pixels.astype("f8"))
        out.scale(pick(random, "uint8", "int16", "int32"), pick(random, "minmax", "old"))
    if out.header["BITPIX"] > 0 and random.random() < 0.3:
        out.header["BLANK"] = int(random.choice([0, 1, 255, -32768, 100]))
    return out


def packed_image(random):
    """An image in tiles, with every codec and all of its options."""
    codec = pick(random, *CODECS)
    dtypes = ["u1", "i2", "i4", ">i2"]
    # The encoder of PLIO_1 in Astropy writes behind its memory if it gets large numbers, which are those of floats.
    dtypes += ["f4", "f8", ">f4", "u2", "u4"] if codec != "PLIO_1" else []
    dtypes += ["i8"] if codec[:2] in ("GZ", "NO") else []
    dtype = pick(random, *dtypes)
    shape = shape_of_image(random, 2 if codec == "HCOMPRESS_1" else 4)
    shape = tuple(max(side, 5 if codec == "HCOMPRESS_1" else 1) for side in shape)
    if codec == "HCOMPRESS_1" and len(shape) == 1:
        shape *= 2
    pixels = numbers(random, dtype, shape)
    if pixels.dtype.kind in "iu" and codec in ("PLIO_1", "HCOMPRESS_1"):
        # One knows no negative numbers, and the other one adds up many of them. With a scale it gives others back,
        # which have to fit in as well.
        pixels = (pixels.astype("i8") % 4000 % (np.iinfo(dtype).max - 50) + 25).astype(dtype)
    if pixels.dtype.kind == "f":
        pixels = np.where(np.isinf(pixels), 7, pixels).astype(dtype)
    tile = tuple(int(pick(random, 1, side, random.integers(1, side + 1))) for side in shape)
    if codec == "HCOMPRESS_1":
        tile = tuple(int(random.integers(5, side + 1)) for side in shape)
    return fits.CompImageHDU(
        pixels,
        compression_type=codec,
        tile_shape=pick(random, None, tile),
        quantize_level=float(pick(random, 16, 4, -0.1, 0.5, *([0] * codec.startswith("GZIP")))),
        quantize_method=pick(random, -1, 1, 2),
        dither_seed=int(pick(random, 0, -1, 1, 10_000, random.integers(1, 10_001))),
        hcomp_scale=float(pick(random, 0, 0, 1, 3)),
        hcomp_smooth=bool(random.integers(2)),
    )


# ---- tables ----------------------------------------------------------------------------------------------------------


def split(random, count):
    """A TDIM for so many values, or None."""
    sides = [side for side in (2, 3, 4, 5) if count and count % side == 0]
    if not sides or random.random() < 0.5:
        return None
    side = pick(random, *sides)
    return f"({count // side},{side})"


def cards_of_column(random, letter):
    """What the numbers of a column mean, if they are more than numbers."""
    integers = np.iinfo(NUMBERS[letter]) if letter in SHIFTED else None
    scale = {"TSCAL": pick(random, 0.5, 2, -0.1, 1), "TZERO": pick(random, 0, 7, -0.25, 1e5)}
    null = {"TNULL": int(pick(random, 0, 1, 99, integers.min, integers.max))} if integers else {}
    shift = {"TZERO": SHIFTED[letter][1]} if integers else {}
    return pick(random, {}, {}, null, scale, {**scale, **null}, shift, {**shift, **null})


def arrays(random, letter, rows):
    """An array for each row. Many of them are empty."""
    cells = np.empty(rows, object)
    for row in range(rows):
        if letter == "A":
            cells[row] = np.array(list(text(random, 20)), "S1")
        else:
            count = int(pick(random, 0, 0, 1, 2, 3, 9, 30))
            cells[row] = numbers(random, "?" if letter == "L" else NUMBERS[letter], (count,))
    return cells


def column(random, name, rows):
    """A column of a binary table, and cards that nobody has told Astropy about."""
    letter, repeat = pick(random, *"LXBIJKEDCMAAPQ"), int(pick(random, *REPEATS))
    more = {"unit": pick(random, None, *UNITS), "disp": pick(random, None, None, "I8", "F10.3", "A5", "E12.4E3")}
    if letter in "PQ":
        of = pick(random, *"LBIJKEDCMA")
        cards = {} if of in "LA" else cards_of_column(random, of)
        return fits.Column(name, f"{letter}{of}()", array=arrays(random, of, rows), **more), cards
    dim = split(random, repeat) if letter != "X" else None
    sides = tuple(map(int, reversed(dim[1:-1].split(",")))) if dim else (repeat,)
    if letter == "A":
        *sides, width = sides
        texts = [text(random, width) for _ in range(rows * math.prod(sides))]
        texts = np.array(texts, f"S{max(width, 1)}").reshape(rows, *sides)
        return fits.Column(name, f"{repeat}A", dim=dim, array=texts, **more), {}
    shape = (rows,) if repeat == 1 and letter != "X" else (rows, *sides)
    values = numbers(random, "?" if letter in "LX" else NUMBERS[letter], shape)
    cards = {} if letter in "LX" else cards_of_column(random, letter)
    return fits.Column(name, f"{repeat}{letter}", dim=dim, array=values, **more), cards


def binary_table(random):
    rows = int(pick(random, 0, 1, 2, 5, 40, 300))
    columns = [column(random, f"C{i}", rows) for i in range(int(random.integers(0, 9)))]
    hdu = fits.BinTableHDU.from_columns([one for one, _ in columns], nrows=rows)
    later = {f"{name}{i}": value for i, (_, cards) in enumerate(columns, 1) for name, value in cards.items()}
    if later:
        # Astropy cannot write integers with a scale. This way it does not know what the numbers mean.
        file = io.BytesIO()
        hdu.writeto(file)
        file.seek(0)
        hdu = fits.open(file)[1]
        hdu.header.update(later)
    return hdu


def text_table(random):
    rows, columns = int(pick(random, 0, 1, 5, 60)), []
    for i in range(int(random.integers(1, 6))):
        kind, more = pick(random, *"AIFED"), {}
        width = int(random.integers(1, 20)) if kind in "AI" else int(random.integers(12, 25))
        digits = int(random.integers(1, width - 9)) if kind not in "AI" else 0
        if kind == "A":
            values = np.array([text(random, width) for _ in range(rows)], f"S{width}")
        elif kind == "I":
            most = min(10 ** (width - 1) - 1, 2**63 - 1)
            values = random.integers(-(most // 10), most, rows, endpoint=True)
            more = pick(random, {}, {"null": pick(random, "7", "*")})
        else:
            values = random.normal(0, 1000, rows)
            more = pick(random, {}, {"null": "NULL"}, {"bscale": 0.5, "bzero": -3.0})
        form = f"{kind}{width}" + (f".{digits}" if kind in "FED" else "")
        columns.append(fits.Column(f"C{i}", form, array=values, unit=pick(random, None, *UNITS), ascii=True, **more))
    return fits.TableHDU.from_columns(columns)


def masked_table(random):
    """A table of Astropy, whose missing values get a TNULL if their type can have one."""
    rows, table = int(pick(random, 1, 5, 40)), Table()
    for i in range(int(random.integers(1, 6))):
        dtype = pick(random, "u1", "i2", "i4", "i8", "u2", "u4", "f4", "f8", "c8", "?", "S5", "U3")
        if dtype[0] in "SU":
            values = np.array([text(random, int(dtype[1:])) for _ in range(rows)], dtype)
        else:
            values = numbers(random, dtype, pick(random, (rows,), (rows, 3), (rows, 2, 2)))
        mask = random.random(values.shape) < 0.3
        table[f"C{i}"] = MaskedColumn(values, mask=mask, unit=pick(random, None, "km/s"))
    return fits.table_to_hdu(table)


# ---- files -----------------------------------------------------------------------------------------------------------


def groups(random):
    # Astropy forgets some of the zeros behind a single group.
    count, names = int(random.integers(2, 9)), ["A", "B", "DATE"][: random.integers(1, 4)]
    pixels = numbers(random, "f4", (count, 1, 3, 4))
    values = [numbers(random, "f4", (count,)) for _ in names]
    return fits.GroupsHDU(fits.GroupData(pixels, bitpix=-32, parnames=names, pardata=values))


def ready(random, make, path):
    """An HDU with some cards that Astropy can write, which it cannot do with all that it takes."""
    for _ in range(100):
        try:
            hdu = make(random)
            add_cards(random, hdu.header)
            hdus = [hdu] if isinstance(hdu, fits.PrimaryHDU) else [fits.PrimaryHDU(), hdu]
            fits.HDUList(hdus).writeto(path, overwrite=True)
            return hdu
        except (TypeError, ValueError, ZeroDivisionError, UnboundLocalError):
            continue  # Such as columns of width 0, tables of texts without rows, and some tiles.
    raise RuntimeError(f"Astropy can write nothing of {make.__name__}")


def write(random, folder):
    """A file with some HDUs. It can be packed as a whole."""
    path = folder / f"file{pick(random, '.fits', '.fits', '.fits', '.fits', '.fits.gz', '.fits.bz2')}"
    first = groups if random.random() < 0.05 else first_image
    others = [
        pick(random, image, packed_image, binary_table, text_table, masked_table) for _ in range(random.integers(4))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = folder / "plain.fits"
        hdus = [ready(random, make, plain) for make in (first, *others)]
        for hdu in hdus[1:]:
            if random.random() < 0.5:
                hdu.header["EXTNAME"] = pick(random, "SCI", "Sci", "ERR", "x y")
                hdu.header["EXTVER"] = int(random.integers(1, 4))
        has_sums = bool(random.integers(2))
        fits.HDUList(hdus).writeto(plain, overwrite=True, output_verify="silentfix", checksum=has_sums)
    pack = {".gz": gzip.compress, ".bz2": bz2.compress}.get(path.suffix, bytes)
    path.write_bytes(pack(plain.read_bytes()))
    return path
