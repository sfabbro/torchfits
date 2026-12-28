"""What torchfits reads of a file in all of its ways, next to what Astropy finds there.

The numbers of a file come from Astropy, and what a scale makes of them is computed here with 64 bits and rounded once,
as CFITSIO does: Astropy scales small integers with 32 bits. Where torchfits follows CFITSIO and Astropy does something
else, a comment says so.
"""

import warnings

import numpy as np
import pyarrow as pa
from astropy.io import fits
from astropy.io.fits.card import Undefined
from astropy.utils.data import get_readable_fileobj

import torchfits
from torchfits import _native

# The numbers of each letter of TFORM.
LETTERS = {"B": ">u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8", "C": ">c8", "M": ">c16"}
# These integers have a sign where FITS has none, or none where it has one.
SHIFTED = {("u1", -(2.0**7)): "i1", ("i2", 2.0**15): "u2", ("i4", 2.0**31): "u4", ("i8", 2.0**63): "u8"}


def differences(path):
    """A line for everything that torchfits reads in another way, or not at all. There should be none."""
    path, found = str(path), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        options = {"memmap": False, "do_not_scale_image_data": True}
        with fits.open(path, **options) as file, fits.open(path, disable_image_compression=True, **options) as stored:
            count, info = _native.read_num_hdus(path), torchfits.image.info(path)
            if not count == len(info) == len(file):
                return [f"{count} HDUs, and {len(info)} for info, where Astropy has {len(file)}"]
            for number, hdu in enumerate(file):
                kinds = {fits.GroupsHDU: groups, fits.BinTableHDU: table, fits.TableHDU: table}
                for compare in (
                    header,
                    checksums,
                    one_handle,
                    kinds.get(type(hdu), image if hdu.is_image else unknown),
                ):
                    try:
                        found += [f"HDU {number}: {line}" for line in compare(path, number, hdu, stored[number])]
                    except (ValueError, RuntimeError, OSError, NotImplementedError) as error:
                        found.append(f"HDU {number}: {compare.__name__} ends with {type(error).__name__}: {error}")
    return found


def of_machine(numbers):
    """Numbers in the order of bytes that this machine has."""
    numbers = np.asarray(numbers)
    return numbers.astype(numbers.dtype.newbyteorder("="))


def same(ours, expected):
    """The same numbers in either order of bytes, and every NaN is like any other."""
    ours, expected = of_machine(ours), of_machine(expected)
    if (ours.shape, ours.dtype) != (expected.shape, expected.dtype):
        return False
    if ours.dtype.kind == "c":
        real = ours.real.dtype
        ours, expected = (np.ascontiguousarray(part, ours.dtype).view(real) for part in (ours, expected))
    return np.array_equal(ours, expected, equal_nan=ours.dtype.kind == "f")


def shown(ours, expected):
    """Where two arrays differ first."""
    ours, expected = of_machine(ours), of_machine(expected)
    if (ours.shape, ours.dtype) != (expected.shape, expected.dtype):
        return f"{ours.dtype} {ours.shape} instead of {expected.dtype} {expected.shape}"
    is_other = (ours != expected) & ((ours == ours) | (expected == expected))
    if not is_other.any():
        return "the signs of some zeros or parts of numbers differ"
    place = tuple(int(axis[0]) for axis in np.nonzero(is_other))
    return f"{is_other.sum()} of {ours.size} differ, first {ours[place]} instead of {expected[place]} at {place}"


# ---- headers ---------------------------------------------------------------------------------------------------------


def header(path, number, _, stored):
    ours = [tuple(card) for card in _native.parse_header(_native.read_header_string(path, number), tuple, {})]
    theirs = []
    for card in stored.header.cards:
        try:
            value = card.value
        except fits.VerifyError:
            theirs.append(None)
            continue
        if card.field_specifier:  # It takes `DP1 = 'AXIS.1: 1'` for a number with the name DP1.AXIS.1.
            theirs.append(None)
            continue
        # torchfits leaves out what is blank.
        if (card.keyword, value, card.comment) != ("", "", ""):
            value = None if isinstance(value, Undefined) else value
            theirs.append((card.keyword, value, card.comment))
    if len(ours) != len(theirs):
        yield f"{len(ours)} cards instead of {len(theirs)}"
    for our, their in zip(ours, theirs):
        if their is None or repr((our[0].upper(), *our[1:])) == repr((their[0].upper(), *their[1:])):
            continue  # Astropy writes all names in capitals.
        # A `&` at the end of a text belongs to it if no CONTINUE follows. Astropy takes it away.
        if our[0].upper() != their[0].upper() or str(our[1]).removesuffix("&").rstrip() != their[1]:
            yield f"the card {our} instead of {their}"
    # Keys that are asked for by name show the first card of that name, in the header of the image if it is compressed.
    first = {}
    for name, value, *_ in torchfits.read_header(path, number).cards:
        if name not in ("", "COMMENT", "HISTORY") and not set(name) & set("*?#"):
            first.setdefault(name, value)
    for name, value in _native.read_keys(path, number, sorted(first)).items():
        if repr(value) != repr(first[name]):
            yield f"read_keys has {value!r} for {name}, and the header {first[name]!r}"


def checksums(path, number, _, stored):
    if not {"DATASUM", "CHECKSUM"} & {*stored.header}:
        return
    # 0 and 1 are what CFITSIO says for sums that are missing and right, and -1 for wrong ones.
    says = {0: -1, 1: 1, 2: 0}
    expected = says[stored.verify_datasum()], says[stored.verify_checksum()]
    if (ours := _native.verify_checksums(path, number)) != expected:
        yield f"the checksums are {ours} instead of {expected}"


def one_handle(path, number, hdu, _):
    """A file that stays open answers as the functions do that open it for each question."""
    with _native.FitsFile(path) as file:
        if file.header_text(number) != _native.read_header_string(path, number):
            yield "FitsFile has another header"
        if file.hdu_type(number) != _native.read_hdu_type(path, number):
            yield "FitsFile has another type"
        if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
            info = _native.read_table_info(path, number)
            if info != file.table_info(number) or info["colnames"] != file.colnames(number):
                yield "FitsFile has other columns"
            if hdu.columns and info["tforms"] != [hdu.header[f"TFORM{i}"] for i in range(1, len(hdu.columns) + 1)]:
                yield f"the types are {info['tforms']}"
        elif isinstance(hdu, fits.CompImageHDU) or hdu.is_image:
            for raw in (False, True):
                if not same(file.read_image(number, raw=raw), _native.read_image(path, number, raw=raw)):
                    yield "FitsFile has another image"
            if hdu.shape and list(_native.read_shape(path, number)[1]) != file.shape(number):
                yield f"FitsFile has the shape {file.shape(number)}"


# ---- images ----------------------------------------------------------------------------------------------------------


def scaled(numbers, scale, zero, null):
    """The values that numbers in a file stand for, in the type that rust/docs/contract.md names."""
    numbers = numbers.astype(numbers.dtype.newbyteorder("="))
    letter = numbers.dtype.str[1:]
    if letter[0] == "f":
        # Only this one step, or 1e-45 would not stay what it is.
        return numbers if (scale, zero) == (1, 0) else (numbers.astype("f8") * scale + zero).astype(numbers.dtype)
    if scale == 1 and (letter, zero) in SHIFTED:
        highest = np.array(1 << (8 * numbers.itemsize - 1), f"u{numbers.itemsize}")
        values = (numbers.view(highest.dtype) ^ highest).view(SHIFTED[letter, zero])
    else:
        values = numbers if (scale, zero) == (1, 0) else numbers.astype("f8") * scale + zero
    if null is None and values.dtype.kind != "f":
        return values
    values = values.astype("f8")
    values[numbers == null] = np.nan
    return values.astype("f4" if numbers.itemsize < 4 else "f8")


def groups(path, number, hdu, _):
    """Nobody reads them, but the HDUs behind them are where they should be."""
    if _native.read_hdu_type(path, number) != "RANDOM_GROUPS":
        yield "these are random groups"


def unknown(path, number, hdu, _):
    """Of an extension that nobody knows there is no more than a header."""
    return ()


def image(path, number, hdu, _):
    cards = hdu.header
    dtype = fits.hdu.image.BITPIX2DTYPE[cards["BITPIX"]]
    pixels = np.zeros(0, dtype) if hdu.data is None else np.asarray(hdu.data)
    is_packed = isinstance(hdu, fits.CompImageHDU)
    null = cards.get("BLANK")
    null = null if type(null) is int and pixels.dtype.kind != "f" else None
    # In tiles, only an integer marks missing pixels, and the scale is that of floats which Astropy has made already.
    expected = scaled(pixels, cards.get("BSCALE", 1), cards.get("BZERO", 0), null)
    ours, raw = np.asarray(_native.read_image(path, number)), np.asarray(_native.read_image(path, number, raw=True))
    if is_packed and pixels.dtype.kind == "f":
        expected = pixels
    for what, found, wanted in (("the image", ours, expected), ("the raw image", raw, pixels)):
        if not same(found, wanted):
            yield f"{what} ({cards['BITPIX']}): {shown(found, wanted)}"
    if _native.read_shape(path, number) != (cards["BITPIX"], pixels.shape if hdu.data is not None else ()):
        yield f"the shape is {_native.read_shape(path, number)}"
    if ours.size:
        yield from parts_of_image(path, number, ours, raw)


def parts_of_image(path, number, whole, raw):
    """A box and its cutouts, which other code reads than the whole image."""
    with get_readable_fileobj(path, "binary") as file:
        opened = torchfits.open_image(file.read(), number, framework="numpy")
    box = tuple(slice(side // 3, side - side // 4) for side in whole.shape)
    start, shape = [part.start for part in box], [part.stop - part.start for part in box]
    if not same(opened.read(), whole) or not same(opened.read(raw=True), raw):
        yield "torchfits.open_image reads another image"
    if not same(opened.read(start, shape, raw=True), raw[box]) or not same(opened.read(start, shape), whole[box]):
        yield f"the box {box} is not a part of the image"
    if whole.ndim >= 2:
        found = opened.cutouts([start[-2:]], *shape[-2:], dtype=whole.dtype.name)
        if not same(found[0], whole[(..., *box[-2:])]):
            yield f"the cutout {box[-2:]} is not a part of the image"
        window = _native.read_window(path, number, start[-1], start[-2], start[-1] + shape[-1], start[-2] + shape[-2])
        if whole.ndim == 2 and not same(window, whole[box]):
            yield f"the window {box} is not a part of the image"


# ---- tables ----------------------------------------------------------------------------------------------------------


def table(path, number, hdu, _):
    opened, columns = _native.Table(path, number), hdu.columns
    if opened.columns != [column.name for column in columns] and len({*columns.names}) == len(columns):
        yield f"the columns are {opened.columns} instead of {columns.names}"
    if opened.num_rows != hdu.header["NAXIS2"]:
        yield f"{opened.num_rows} rows instead of {hdu.header['NAXIS2']}"
    if not columns:
        return
    whole = opened.read()
    is_text = isinstance(hdu, fits.TableHDU)
    for place, (name, column) in enumerate(zip(opened.columns, columns)):
        what = f"the column {column.format} { ({'TNULL': column.null, 'TSCAL': column.bscale, 'TZERO': column.bzero}) }"
        of_kind = texts if "A" in column.format else fields if is_text else arrays if is_ragged(column) else cells
        yield from (f"{what}: {line}" for line in of_kind(hdu, place, column, whole[name]))
        yield from (f"{what}: {line}" for line in parts_of_column(opened, name, whole[name]))


def is_ragged(column):
    return bool({"P", "Q"} & {*column.format.partition("(")[0]})


def texts(hdu, place, column, ours):
    """Blanks and zeros at the end of a text do not count."""

    def of(cell):
        return bytes(cell).split(b"\0")[0].rstrip(b" ")

    raw = raw_field(hdu, place)
    if is_ragged(column):
        values, ends = ours
        ours = [values[start:end] for start, end in zip(ends, ends[1:])]
        raw = [hdu.data.field(place)[row] for row in range(len(raw))]
        raw = ["".join(np.asarray(text, "U").ravel().tolist()).encode("latin-1") for text in raw]
    elif raw.ndim > 1:
        raw = [b"".join(text.ljust(raw.itemsize, b"\0") for text in np.ravel(row).tolist()) for row in raw]
        ours = [bytes(cell).replace(b" ", b"\0") for cell in ours]
        raw = [text.replace(b" ", b"\0") for text in raw]
    for row, (our, their) in enumerate(zip(ours, raw, strict=True)):
        if of(our) != of(their):
            yield f"{of(our)} instead of {of(their)} in row {row}"
            return


def raw_field(hdu, place):
    """The numbers as they are in the file, for which Astropy has no other name."""
    return np.ndarray.view(hdu.data, np.ndarray)[hdu.data.dtype.names[place]]


def cells(hdu, place, column, ours):
    raw = raw_field(hdu, place)
    if "X" in column.format:
        expected = np.asarray(hdu.data.field(place))
    elif "L" in column.format:
        expected = raw == ord("T")
    else:
        expected = in_column(raw, column)
    if not same(ours, expected.reshape(np.shape(ours)) if expected.size == np.size(ours) else expected):
        yield shown(ours, expected.reshape(np.shape(ours)) if expected.size == np.size(ours) else expected)


def in_column(numbers, column):
    """What numbers mean in a table. There, a missing integer keeps its number, and every scale leads to 64 bits."""
    scale, zero, letter = column.bscale or 1, column.bzero or 0, numbers.dtype.str[1:]
    if letter[0] == "c":
        parts = np.ascontiguousarray(numbers).view(numbers.real.dtype)
        # Both parts have the zero, as for CFITSIO. Astropy adds it to the first one.
        return scaled(parts, scale, zero, None).view(numbers.dtype.newbyteorder("="))
    is_shifted = scale == 1 and (letter, zero) in SHIFTED
    # Cards that change nothing still ask for floats if there is a number for missing ones, but not for the longest.
    asks_for_floats = column.null is not None and letter != "i8" and (column.bscale, column.bzero) != (None, None)
    is_neutral = (scale, zero) == (1, 0) and not (asks_for_floats and letter[0] != "f")
    if is_shifted or is_neutral:
        return scaled(numbers, scale, zero, None)
    values = numbers.astype("f8") * scale + zero
    if letter[0] != "f" and column.null is not None:
        values[numbers == column.null] = np.nan
    return values


def heap(hdu):
    """The bytes behind the rows of a table, straight from the file. Astropy scales some, and fails with others."""
    place, cards = hdu.fileinfo(), hdu.header
    with get_readable_fileobj(place["file"].name, "binary") as file:
        file.seek(place["datLoc"] + cards.get("THEAP", cards["NAXIS1"] * cards["NAXIS2"]))
        return file.read(place["datSpan"])


def arrays(hdu, place, column, ours):
    values, ends = map(np.asarray, ours)
    letter = column.format.lstrip("0123456789")[1]
    if letter in "XL":
        cells = [np.ravel(hdu.data.field(place)[row]) for row in range(len(hdu.data))]
    else:
        dtype, data = np.dtype(LETTERS[letter]), heap(hdu)
        cells = [np.frombuffer(data, dtype, count, start) for count, start in raw_field(hdu, place).tolist()]
    if ends.tolist() != np.cumsum([0, *map(len, cells)]).tolist():
        yield "the arrays have other lengths"
        return
    raw = np.concatenate([np.zeros(0, bool if letter in "XL" else dtype), *cells])
    expected = raw if letter in "XL" else in_column(raw, column)
    if not same(values, expected):
        yield shown(values, expected)


def fields(hdu, place, column, ours):
    """The numbers in a table of texts. Without a point, CFITSIO puts one in front of the digits that TFORM names."""
    form, scale, zero = column.format, column.bscale or 1, column.bzero or 0
    digits = int(form.partition(".")[2] or 0)
    null = None if column.null is None else str(column.null).strip()
    expected = []
    for text in raw_field(hdu, place):
        text = text.decode("ascii").strip().replace("D", "E")
        if text == null:
            expected.append(np.nan)
        elif form[0] == "I":
            expected.append(int(text or 0))
        else:
            number, _, power = text.partition("E")
            has_point = "." in number or not number
            expected.append(float(text or 0) if has_point else float(f"{number}E{int(power or 0) - digits}"))
    ours = np.asarray(ours)
    for row, (our, their) in enumerate(zip(ours.tolist(), expected, strict=True)):
        their = their if (scale, zero) == (1, 0) else their * scale + zero
        their = float(np.float32(their)) if ours.dtype == "f4" else their
        # An integer has no NaN.
        is_missing = their != their and (our != our or ours.dtype.kind == "i")
        if our != their and not is_missing:
            yield f"{our} instead of {their} in row {row}"
            return


def parts_of_column(opened, name, whole):
    """Some rows, a condition, and what Arrow gets, which should all be the same."""
    count = opened.num_rows
    some = [count - 1, 0, count // 2, count // 2] if count else []
    for how, rows in (({"rows": some}, some), ({"start": count // 3, "stop": count - count // 4}, None)):
        rows = range(how["start"], how["stop"]) if rows is None else rows
        found = opened.read([name], **how)[name]
        if isinstance(whole, tuple):
            values, ends = whole
            wanted = [np.asarray(values[ends[row] : ends[row + 1]]) for row in rows]
            is_same = same(found[0], np.concatenate([np.asarray(values[:0]), *wanted]))
        else:
            is_same = same(found, np.asarray(whole)[list(rows)])
        if not is_same:
            yield f"with {how}, the rows are others"
    if isinstance(whole, tuple) or np.asarray(whole).dtype.kind == "c":
        return
    whole = np.asarray(whole)
    column = pa.record_batch(opened.read_arrow([name], encoding="latin-1"))[0]
    if len(column) != count:
        yield f"Arrow has {len(column)} rows"
    if whole.ndim == 1 and count:
        is_missing = column.is_null(nan_is_null=True).to_numpy(zero_copy_only=False)
        values = [value for value in column.to_pylist() if value is not None]
        if not same(np.array(values, whole.dtype), whole[~column.is_null().to_numpy(zero_copy_only=False)]):
            yield "Arrow has other values"
        if opened.find(("isnull", name, False)).tolist() != np.flatnonzero(is_missing).tolist():
            yield "what is missing for a condition is not missing for Arrow"
        middle = whole[count // 2].item()
        if whole.dtype.kind != "b" and middle == middle:
            wanted = np.flatnonzero((whole >= middle) & ~is_missing)
            if opened.find(("cmp", name, ">=", middle)).tolist() != wanted.tolist():
                yield f">= {middle} finds other rows"
