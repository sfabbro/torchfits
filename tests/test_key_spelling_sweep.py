"""Every writer treats every spelling of a keyword as that keyword.

The writers write ``"bzero"``, ``"BZERO "``, ``" BZERO"`` and ``"HIERARCH
BZERO"`` as the ``BZERO`` card (``card.written_key_name``), so a header that
spells a keyword so must give the file the plain spelling gives, byte for
byte, through every write path. A key that is not printable ASCII names no
keyword and is refused. A long name that only ends like an indexed keyword
(``"HIERARCH TUNIT1000"``) is a HIERARCH card like any other long name.

Each finding of the earlier reviews was one card filter that matched the
key as spelled; this sweep runs the keywords the writers derive, drop,
apply or replace through each path at once. A card also decides how the
others are written (TTYPEn names the column whose TUNITn a rewrite keeps),
so each card of a full header is respelled in place too, and a keyword
given again in another spelling must write its later value, as the writer
updates a keyword in place (1.4.0 did the same).
"""

import os

import numpy as np
import pytest
import torch

import torchfits
from torchfits import Header
from torchfits._hdu.groups import RandomGroups
from torchfits.hdu import HDUList, TableHDU, TableHDURef, TensorHDU

_KEYS = {
    "SIMPLE": True,
    "BITPIX": 32,
    "NAXIS": 3,
    "NAXIS1": 7,
    "EXTEND": False,
    "XTENSION": "IMAGE",
    "PCOUNT": 4,
    "GCOUNT": 2,
    "GROUPS": True,
    "BSCALE": 2.0,
    "BZERO": 5.0,
    "BLANK": 7,
    "CHECKSUM": "abc",
    "DATASUM": "123",
    "EXTNAME": "SCI",
    "TFIELDS": 5,
    "TTYPE1": "FOO",
    "TFORM1": "1J",
    "TSCAL1": 10.0,
    "TZERO1": 3.0,
    "TNULL1": -9,
    "TUNIT1": "km",
    "TDIM2": "(1)",
    "TDIM3": "(2)",
    "TBCOL1": 3,
    "THEAP": 100,
    "TCTYP1": "RA---TAN",
    "ZIMAGE": True,
    "ZCMPTYPE": "GZIP_1",
    "ZBITPIX": 32,
    "ZNAXIS1": 2,
    "ZTILE1": 4,
    "ZNAME1": "BLOCKSIZE",
    "ZQUANTIZ": "NO_DITHER",
    "ZDITHER0": 1,
    "ZBLANK": -5,
    "ZSCALE": 2.0,
    "ZZERO": 5.0,
    "PTYPE1": "U",
    "PSCAL1": 0.5,
    "PZERO1": 32768.0,
    "OBJECT": "M31",
}

_ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"

_IMG = torch.arange(12, dtype=torch.int16).reshape(3, 4)
_IMGF = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 3
_TAB = {
    "a": np.arange(3, dtype=np.int16),
    "b": np.arange(3.0),
    "c": np.arange(6, dtype=np.int32).reshape(3, 2),
}
_ASCII_TAB = {"a": np.arange(3, dtype=np.int32), "b": np.arange(3.0)}


def _spellings(key):
    valid = sorted({key.lower(), key + " ", " " + key, "HIERARCH " + key} - {key})
    invalid = {key + "\n", key + "\xa0"}
    if "I" in key:
        invalid.add(key.lower().replace("i", "ı", 1))  # dotless i
    if "S" in key:
        invalid.add(key.lower().replace("s", "ſ", 1))  # long s
    if key[-1].isdigit():
        invalid.add(key[:-1] + _ARABIC_DIGITS[int(key[-1])])
    return valid, sorted(invalid)


def _cards(header):
    return Header([(key, value, "") for key, value in header.items()])


def _two_images(path):
    torchfits.write(path, [_IMG, _IMGF], overwrite=True)


def _table(path):
    torchfits.table.write(path, _TAB, overwrite=True)


def _writer(path, header, table_type="binary"):
    data = _TAB if table_type == "binary" else _ASCII_TAB
    with torchfits.table.writer(
        path, header=header, overwrite=True, table_type=table_type
    ) as writer:
        writer.write(data)


def _selected(path, header):
    _table(path + ".src")
    with torchfits.open(path + ".src") as hdul:
        hdu = hdul[1]
        table = hdu.materialize() if isinstance(hdu, TableHDURef) else hdu
    for key, value in header.items():
        table.header[key] = value
    table.select(["b", "c"]).to_fits(path, overwrite=True)


def _groups(path, header):
    groups = RandomGroups(
        data=torch.arange(12, dtype=torch.int16).reshape(3, 2, 2),
        par_array=torch.tensor([[0.5], [1.5], [2.5]], dtype=torch.float64),
        parnames=("U",),
        header=_cards(header),
    )
    torchfits.write(path, groups, overwrite=True)


class _NoBase(Exception):
    """The base file of an edit cannot carry the keyword: nothing to compare."""


def _edited(path, plain, value):
    _two_images(path)
    try:
        torchfits.update_header(path, {plain: value}, hdu=1)
    except ValueError as exc:
        raise _NoBase from exc


_PATHS = {
    "image": lambda p, h: torchfits.write(p, _IMG, header=h, overwrite=True),
    "image-uint16": lambda p, h: torchfits.write(
        p, _IMG.to(torch.int32).to(torch.uint16), header=h, overwrite=True
    ),
    "image-compressed": lambda p, h: torchfits.write(
        p, _IMGF, header=h, compress="RICE_1", dither_seed=1, overwrite=True
    ),
    "image-int8": lambda p, h: torchfits.write(
        p, _IMG.to(torch.int8), header=h, overwrite=True
    ),
    "image-int8-compressed": lambda p, h: torchfits.write(
        p, _IMG.to(torch.int8), header=h, compress="RICE_1", overwrite=True
    ),
    "image-uint16-compressed": lambda p, h: torchfits.write(
        p,
        _IMG.to(torch.int32).to(torch.uint16),
        header=h,
        compress="RICE_1",
        overwrite=True,
    ),
    "image-checksum": lambda p, h: torchfits.write(
        p, _IMG, header=h, checksum=True, overwrite=True
    ),
    "table": lambda p, h: torchfits.table.write(p, _TAB, header=h, overwrite=True),
    "table-ascii": lambda p, h: torchfits.table.write(
        p, _ASCII_TAB, header=h, table_type="ascii", overwrite=True
    ),
    "table-compressed": lambda p, h: torchfits.table.write(
        p, _TAB, header=h, compress=True, overwrite=True
    ),
    "table-writer": _writer,
    "table-hdu-to-fits": lambda p, h: TableHDU(dict(_TAB), header=_cards(h)).to_fits(
        p, overwrite=True
    ),
    "hdulist": lambda p, h: HDUList(
        [TensorHDU(_IMG, header=_cards(h)), TableHDU(dict(_TAB), header=_cards(h))]
    ).write(p, overwrite=True),
    "hdulist-overlay": lambda p, h: torchfits.write(
        p,
        HDUList([TensorHDU(header=Header()), TensorHDU(_IMG)]),
        header=h,
        overwrite=True,
    ),
    "hdulist-overlay-compressed": lambda p, h: torchfits.write(
        p,
        HDUList([TensorHDU(header=Header()), TensorHDU(_IMG)]),
        header=h,
        compress=True,
        overwrite=True,
    ),
    "list-overlay-compressed": lambda p, h: torchfits.write(
        p, [_IMG, _IMGF], header=h, compress=True, dither_seed=1, overwrite=True
    ),
    "insert-image": lambda p, h: (
        _two_images(p),
        torchfits.insert_hdu(p, TensorHDU(_IMG), index=1, header=h),
    ),
    "replace-table": lambda p, h: (
        _table(p),
        torchfits.replace_hdu(p, 1, TableHDU(dict(_TAB)), header=h),
    ),
    "select-to-fits": _selected,
    "random-groups": _groups,
    "update-header": lambda p, h: (
        _two_images(p),
        torchfits.update_header(p, h, hdu=1),
    ),
}

# Edits that name the keyword of a card the file already has.
_EDITS = {
    "update-header-delete": lambda p, key, plain, value: (
        _edited(p, plain, value),
        torchfits.update_header(p, delete=[key], hdu=1),
    ),
    "update-header-rename": lambda p, key, plain, value: (
        _edited(p, plain, value),
        torchfits.update_header(p, rename={key: "QQQQ"}, hdu=1),
    ),
}


def _blank_sums(data):
    # CFITSIO dates the CHECKSUM comment: two equal writes differ there.
    out = bytearray(data)
    for at in range(0, len(out) - 79, 80):
        if out[at : at + 8] in (b"CHECKSUM", b"DATASUM ", b"ZHECKSUM", b"ZDATASUM"):
            out[at + 10 : at + 80] = b" " * 70
    return bytes(out)


def _outcome(tmp_path, write):
    path = str(tmp_path / "out.fits")
    for leftover in (path, path + ".src"):
        if os.path.exists(leftover):
            os.remove(leftover)
    try:
        write(path)
    except _NoBase:
        raise
    except Exception as exc:  # noqa: BLE001 - the outcome is compared
        return ("error", type(exc).__name__, str(exc))
    with open(path, "rb") as f:
        return ("file", _blank_sums(f.read()), "")


def _mismatches(tmp_path, write_with):
    """The spellings whose outcome differs from the plain keyword's.

    ``write_with(path, key, plain, value)`` writes a header that spells the
    keyword ``plain`` as ``key``.
    """
    found = []
    for plain, value in _KEYS.items():
        try:
            reference = _outcome(tmp_path, lambda p: write_with(p, plain, plain, value))
        except _NoBase:
            continue
        valid, invalid = _spellings(plain)
        for key in valid:
            got = _outcome(tmp_path, lambda p: write_with(p, key, plain, value))
            if got != reference:
                found.append(f"{key!r}: {got[0]} {got[2][:80]} != {reference[0]}")
        for key in invalid:
            got = _outcome(tmp_path, lambda p: write_with(p, key, plain, value))
            if not (got[1] == "ValueError" and "printable ASCII" in got[2]):
                found.append(f"{key!r} not refused: {got[0]} {got[2][:80]}")
        stem = plain.rstrip("0123456789")
        if stem != plain and stem != "NAXIS":
            # The native writer drops any NAXISn card itself, as 1.4.0 did.
            neutral = "Q" * len(stem)
            got = _outcome(
                tmp_path, lambda p: write_with(p, f"HIERARCH {stem}1000", plain, value)
            )
            other = _outcome(
                tmp_path,
                lambda p: write_with(p, f"HIERARCH {neutral}1000", plain, value),
            )
            if other[0] == "file":
                other = (
                    "file",
                    other[1].replace(f"{neutral}1000".encode(), f"{stem}1000".encode()),
                    "",
                )
            if got[:2] != other[:2]:
                found.append(f"'HIERARCH {stem}1000' is not a card of its own")
    return found


@pytest.mark.parametrize("how", sorted(_PATHS))
def test_every_spelling_of_a_keyword_writes_the_same_file(tmp_path, how):
    write = _PATHS[how]
    found = _mismatches(tmp_path, lambda p, key, plain, value: write(p, {key: value}))
    assert not found, "\n".join(found)


@pytest.mark.parametrize("how", sorted(_EDITS))
def test_every_spelling_of_a_keyword_edits_the_same_card(tmp_path, how):
    found = _mismatches(tmp_path, _EDITS[how])
    assert not found, "\n".join(found)


# Full headers: the cards of an image, of a table that names its columns as
# written, and of a table that names column 1 otherwise.
_BASES = {
    "image": [
        ("BSCALE", 1.0),
        ("BZERO", 0.0),
        ("BUNIT", "adu"),
        ("OBJECT", "M31"),
        ("EXTNAME", "SCI"),
        ("BLANK", 7),
    ],
    "table": [
        ("TFIELDS", 3),
        ("TTYPE1", "a"),
        ("TFORM1", "1I"),
        ("TUNIT1", "km"),
        ("TNULL1", -9),
        ("TTYPE2", "b"),
        ("TFORM2", "1D"),
        ("TUNIT2", "s"),
        ("TTYPE3", "c"),
        ("TFORM3", "2J"),
        ("TDIM3", "(2)"),
        ("TUNIT3", "m"),
        ("EXTNAME", "TAB"),
        ("OBJECT", "M31"),
    ],
    "table-foreign": [
        ("TTYPE1", "FOO"),
        ("TFORM1", "1J"),
        ("TUNIT1", "km"),
        ("TNULL1", -9),
        ("TDIM3", "(2)"),
        ("TUNIT3", "m"),
    ],
}

# Another value of a keyword, one that describes the table otherwise where
# the keyword does.
_OTHER = {
    "TFIELDS": 2,
    "TTYPE1": "b",
    "TTYPE2": "a",
    "TTYPE3": "a",
    "TFORM1": "1J",
    "TFORM2": "1E",
    "TFORM3": "1K",
    "TDIM3": "(1,2)",
    "BSCALE": 2.0,
    "BZERO": 5.0,
    "BLANK": 9,
}


def _other(key, value):
    if key in _OTHER:
        return _OTHER[key]
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value * 2 + 1
    return value + "X"


# The full headers a path refuses as given: update_header edits no
# structural keyword of a table.
_REFUSED_BASES = {"update-header": {"table", "table-foreign"}}


def _full_header_mismatches(tmp_path, write, refused=frozenset()):
    """The full headers whose file changes when one card is respelled, or
    when a keyword is given again in another spelling with another value.

    A base header the path refuses, but for those named in *refused*, is a
    finding of its own: every comparison with it held whatever the
    respelled card wrote (a uint16 image refused ``BLANK = -1`` in every
    spelling, and a misplaced BZERO went unseen).
    """

    def outcome(cards):
        header = Header([(key, value, "") for key, value in cards])
        return _outcome(tmp_path, lambda path: write(path, header))

    found = []
    for name, base in _BASES.items():
        reference = outcome(base)
        if (reference[0] == "file") == (name in refused):
            found.append(f"{name}: the header as given: {reference[0]} {reference[2]}")
        for i, (plain, value) in enumerate(base):
            valid, _ = _spellings(plain)
            for key in valid:
                cards = list(base)
                cards[i] = (key, value)
                if outcome(cards) != reference:
                    found.append(f"{name}: {plain!r} respelled {key!r}")
            other = _other(plain, value)
            given = list(base)
            given[i] = (plain, other)
            expected = outcome(given)
            for key in valid:
                if outcome([*base, (key, other)]) != expected:
                    found.append(f"{name}: {plain!r} then {key!r} = {other!r}")
    table = _BASES["table"]
    for plain, value in _KEYS.items():
        rest = [card for card in table if card[0] != plain]
        other = _other(plain, value)
        expected = outcome([(plain, other), *rest])
        for key in _spellings(plain)[0]:
            got = outcome([(plain, value), *rest, (key, other)])
            if got != expected:
                found.append(f"table: {plain!r} then {key!r} = {other!r}")
    return found


@pytest.mark.parametrize("how", sorted(_PATHS))
def test_every_spelling_of_a_card_in_a_full_header_writes_the_same_file(tmp_path, how):
    found = _full_header_mismatches(
        tmp_path, _PATHS[how], _REFUSED_BASES.get(how, frozenset())
    )
    assert not found, "\n".join(found)


# A value too long for one card is written over CONTINUE cards, with a
# LONGSTRN card; given again in another spelling, the keyword's later value
# replaces it whole, as if the header gave that value alone. An edit of a
# file in place applies its sets one by one, as two update_header calls
# would, and keeps the LONGSTRN card a long value set first brought in.
_LONG = "a" * 100


@pytest.mark.parametrize("how", sorted(set(_PATHS) - {"update-header"}))
def test_a_long_string_given_again_in_another_spelling_writes_the_later_value(
    tmp_path, how
):
    write = _PATHS[how]

    def outcome(cards):
        header = Header(cards)
        return _outcome(tmp_path, lambda path: write(path, header))

    found = []
    for first, later in ((_LONG, "b"), ("b", _LONG), (_LONG, _LONG + "b")):
        expected = outcome([("OBJECT", later, "first"), ("BUNIT", "u", "")])
        assert expected[0] == "file", expected[2]
        for key in _spellings("OBJECT")[0]:
            given = [("OBJECT", first, "first"), ("BUNIT", "u", ""), (key, later, "")]
            if outcome(given)[:2] != expected[:2]:
                found.append(f"{len(first)} chars then {key!r} = {len(later)} chars")
    assert not found, "\n".join(found)
