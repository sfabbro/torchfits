"""Files made of parts of others, files that are packed as a whole, whether two HDUs have the same data, and changes
that nobody can make: they say why, and the file stays as it is."""

import gzip
import os
import random

import numpy as np
import pytest
from astropy.io import fits

from test_tables import table
from torchfits import _native

IMAGE = np.arange(12, dtype="i2").reshape(3, 4)


def write(path, *hdus, **options):
    _native.write_file(str(path), [{"data": IMAGE}, *hdus], replace=True, **options)
    return path


def with_byte(content, at):
    """A copy with another byte there."""
    return content[:at] + bytes([content[at] ^ 1]) + content[at + 1 :]


def header(*cards):
    """A header of these cards."""
    text = "".join(f"{card:80}" for card in cards) + f"{'END':80}"
    return (text + " " * (-len(text) % 2880)).encode()


# ---- whether two HDUs have the same data ----


def make_pair(folder):
    """Two files with the same HDUs behind other headers: a table with arrays, a compressed image, a table of text, one
    whose rows have no bytes, and an image."""
    ragged = [np.arange(count, dtype="i4") for count in (4, 0, 9)]
    columns = {"N": np.arange(3), "V": np.ones((3, 5), "f4"), "A": ragged, "T": ["a", "bcd", ""], "B": ragged[::-1]}
    paths = []
    for name in ("one", "other"):
        path = write(folder / name, {"_raw_data": columns, "_cards": [("NAME", name)]})
        _native.write_file(str(path), [{"data": IMAGE}], algorithm="RICE_1", at_end=True)
        cards = [("OBJECT", name)]
        _native.write_table(str(folder / "text"), {"N": np.arange(3)}, cards=cards, ascii=True, replace=True)
        table(folder / "empty", [], [b""] * 3)
        with open(path, "ab") as file:
            for other in ("text", "empty"):
                file.write((folder / other).read_bytes()[2880:])
        _native.write_file(str(path), [{"data": IMAGE.astype("f4")}], at_end=True)
        paths.append(path)
    return paths


def test_changed_columns(tmp_path):
    one, other = make_pair(tmp_path)
    places = _native.read_places(str(one))
    assert len(places) == 6
    before = other.read_bytes()
    others = _native.read_places(str(other))
    names = _native.read_colnames(str(one), 1)

    def changed(hdu, other_hdu=None):
        return _native.changed_columns(str(one), hdu, str(other), hdu if other_hdu is None else other_hdu)

    draw = random.Random(1)
    for hdu, (_, data, end, _) in enumerate(others):
        assert changed(hdu) == [], hdu
        for at in {data, end - 1, *(draw.randrange(data, end) for _ in range(30))} if end > data else ():
            other.write_bytes(with_byte(before, at))
            if hdu != 1:
                # Only the values can tell.
                assert changed(hdu) is None, (hdu, at - data)
                continue
            # 8 bytes for N, 20 for V, 8 for the place of A, 3 for T, and 8 for B.
            starts, row = [0, 8, 28, 36, 39], (at - data) % 47
            right = [names[sum(start <= row for start in starts) - 1]] if at < data + 3 * 47 else ["A", "B"]
            assert changed(hdu) == right, at - data
        other.write_bytes(before)
    # Other shapes, or what the numbers mean, are something else.
    assert changed(0, 5) is None and changed(5, 0) is None and changed(1, 3) is None
    _native.write_cards(str(other), 0, [("BZERO", 1)])
    assert changed(0) is None
    _native.write_cards(str(other), 1, [("TSCAL1", 2.0)])
    assert changed(1) is None
    # What a file has not is not the same.
    other.write_bytes(before[: others[-1][1] + 20])
    assert changed(5) is None
    with pytest.raises((OSError, RuntimeError), match="could not move to HDU"):
        changed(6)


# ---- files of parts ----


def test_a_file_of_parts(tmp_path):
    path = write(tmp_path / "a.fits", {"_raw_data": {"N": np.arange(4, dtype="i4")}})
    packed = tmp_path / "a.fits.gz"
    _native.pack_gzip(path, str(packed))
    content = path.read_bytes()
    assert gzip.decompress(packed.read_bytes()) == content and packed.read_bytes()[:2] == b"\x1f\x8b"
    new = tmp_path / "new"
    start = _native.read_places(str(path))[1][1]
    pieces = [b"first", b"second", (str(path), 100, 5000), (str(packed), 2880, None)]
    rows = (3, [(str(path), start, 4), (str(packed), start, 4)], [(1, 2, 2), (0, 0, 1)])
    right = b"firstsecond" + content[100:5000] + content[2880:]
    right += b"".join(np.array([i], ">i4").tobytes()[2:] + b"\0" for i in range(3))
    _native.assemble_file(str(new), [*pieces, rows])
    assert new.read_bytes() == right
    _native.assemble_file(str(new), [], at_end=True)
    assert new.read_bytes() == right
    _native.assemble_file(str(new), iter(pieces[:1]), at_end=True)
    assert new.read_bytes() == right + b"first"
    wrong = [
        ((str(path), 0, len(content) + 1), "end|bytes"),
        ((str(path), 9, 5), "bytes|range|end"),
        ((str(tmp_path / "none"), 0, 5), "none"),
        ((3, [(str(path), start, 4)], [(1, 0, 4)]), "some of the cells are outside of their rows"),
        ((2**62, [(str(path), start, 0)], []), None),
        ((2**62, [(str(path), start, 4)], [(0, 0, 4)] * 2), "end|bytes"),
        ((1, 2, 3, 4), "tuple"),
        ("text", "'str' object is not an instance of 'tuple'"),
        (None, "'None' is not an instance of 'tuple'"),
    ]
    for piece, why in wrong:
        for at_end in (False, True):
            target = new if at_end else tmp_path / "another"
            if why is None:
                _native.assemble_file(str(target), [piece], at_end=at_end)
                assert target.read_bytes() == (right + b"first" if at_end else b"")
                at_end or target.unlink()
                continue
            with pytest.raises((OSError, TypeError, ValueError, RuntimeError), match=why):
                _native.assemble_file(str(target), [b"x" * 5000, piece], at_end=at_end)
            assert new.read_bytes() == right + b"first" and (at_end or not target.exists()), piece
    for wrong, target, name in ((tmp_path / "none", packed, "none"), (path, tmp_path / "no" / "a.gz", "a.gz")):
        with pytest.raises(FileNotFoundError, match=name):
            _native.pack_gzip(wrong, target)
    assert sorted(os.listdir(tmp_path)) == ["a.fits", "a.fits.gz", "new"]


# ---- changes that nobody can make ----


def test_what_nobody_can_change(tmp_path):
    """The errors, for a file with an image, a compressed one, a table, no pixels, and odd headers."""
    groups = ["SIMPLE  = T", "BITPIX  = 16", "NAXIS   = 2", "NAXIS1  = 0", "NAXIS2  = 5", "GROUPS  = T"]
    groups = header(*groups, "PCOUNT  = 1", "GCOUNT  = 1") + bytes(2880)
    (tmp_path / "groups").write_bytes(groups)
    path = write(tmp_path / "a.fits", {"_raw_data": {"N": np.arange(4)}})
    _native.write_file(str(path), [{"data": IMAGE}], algorithm="RICE_1", at_end=True)
    odd = [{"BSCALE": 0.0}, {"BLANK": 2**20}, {}]
    _native.write_file(str(path), [{"data": IMAGE, "header": header} for header in odd], at_end=True)
    empty = write(tmp_path / "empty", {"data": np.zeros((0, 3), "i2")})
    with open(empty, "ab") as file:
        file.write(header("XTENSION= 'IMAGE'", "BITPIX  = 8", "NAXIS   = 0", "PCOUNT  = 0", "GCOUNT  = 1"))
    packed = tmp_path / "a.fits.gz"
    _native.pack_gzip(path, packed)
    short = tmp_path / "short"
    short.write_bytes(path.read_bytes()[: _native.read_places(str(path))[-1][1] + 6])
    one = np.ones((1, 1))
    pixels = [
        (tmp_path / "groups", 0, [0], one, "HDU 0 holds random groups, not an image"),
        (path, 1, [0], one, "HDU 1 is a table, not an image"),
        (path, 2, [0, 0], one, "HDU 2 is a tile-compressed image, whose pixels cannot be changed in their place"),
        (path, 3, [0, 0], one, "BSCALE is 0: every pixel of this image reads as BZERO, so no value can be written"),
        (path, 4, [0, 0], one * np.nan, "a BLANK card .* this HDU's BLANK = 1048576 is outside its stored range"),
        (path, 5, [0, 0], one * np.nan, "NaN values need a BLANK card .* this HDU has none"),
        (path, 5, [0], one, "start has 1 axes but the image has 2"),
        (path, 5, [0, 0], np.ones((1, 1, 1)), "data has 3 axes but the image has 2"),
        (
            path,
            5,
            [2, 3],
            np.ones((2, 1)),
            r"data of shape \[2, 1\] at \[2, 3\] does not fit the image \[3, 4\] \(axis 0\)",
        ),
        (path, 5, [0, -1], one, r"does not fit the image \[3, 4\] \(axis 1\)"),
        (
            path,
            5,
            [0, 0],
            np.full((3, 4), 1e6),
            r"the value 1000000.* at \[0, 0\] does not fit this image's stored range",
        ),
        (path, "NONE", [0, 0], one, "NONE"),
        (empty, 2, [], one, r"HDU 2 has no data \(NAXIS = 0\)"),
        (packed, 5, [0, 0], one, "it is compressed as a whole, and its pixels cannot be changed in their place"),
        (
            short,
            5,
            [0, 0],
            np.ones((3, 4)),
            r"it is truncated: its header declares pixels up to byte \d+, and the file has \d+",
        ),
        (path, 5, [0, 0], one * 1j, "complex"),
    ]
    contents = {name: name.read_bytes() for name in tmp_path.iterdir()}
    for name, hdu, start, values, why in pixels:
        with pytest.raises((OSError, ValueError, TypeError, RuntimeError), match=why):
            _native.write_box(str(name), hdu, start, values)
    others = [
        (lambda: _native.write_cards(f"{path}[1:2,1:2]", 0, [("A", 1)]), "an edit cannot be limited to the section"),
        (lambda: _native.write_cards(str(packed), 0, [("A", 1)]), "it is compressed as a whole, and cannot be changed"),
        (lambda: _native.append_rows(str(packed), 1, {"N": np.arange(4)}), "compressed as a whole"),
        (lambda: _native.write_checksums(str(packed), 0), "compressed as a whole"),
        (lambda: _native.verify_checksums(str(tmp_path / "none"), 0), "none"),
        (lambda: _native.write_box(str(tmp_path / "none"), 0, [0, 0], one), "none"),
    ]
    for change, why in others:
        with pytest.raises((OSError, ValueError, RuntimeError), match=why):
            change()
    assert {name: name.read_bytes() for name in tmp_path.iterdir()} == contents
    # Nothing goes into a box without pixels.
    assert _native.write_box(str(empty), 1, [0, 0], np.ones((0, 3))) is None
    assert _native.write_box(str(path), 5, [1, 2], np.ones((0, 1))) is None
    assert {name: name.read_bytes() for name in tmp_path.iterdir()} == contents
    # A number of an HDU counts from the one that the name has.
    _native.write_cards(f"{path}[4]", 1, [("A", 1)])
    assert _native.read_keys(str(path), 5, ["A"]) == {"A": 1}


def test_halves_go_into_a_file(tmp_path):
    torch = pytest.importorskip("torch")
    values = [1.5, -0.0, 100.0, float("inf"), 2.0**-10]
    for kind in (torch.float16, torch.bfloat16):
        for stored in ("f4", "f8", "i4"):
            path = write(tmp_path / "a.fits", {"data": np.zeros(5, stored)})
            some = values[:3] if stored == "i4" else values
            _native.write_box(str(path), 1, [0], torch.tensor(some, dtype=kind))
            right = [2, 0, 100] if stored == "i4" else some
            assert fits.getdata(path, 1)[: len(some)].tolist() == right, (kind, stored)


def test_sums_of_a_file_that_ends_too_early(tmp_path):
    path = write(tmp_path / "a.fits", {"data": np.zeros((100, 100))}, checksum=True)
    assert _native.verify_checksums(str(path), 1) == (1, 1)
    content = path.read_bytes()
    path.write_bytes(with_byte(content, 9000))
    assert _native.verify_checksums(str(path), 1) == (-1, -1)
    path.write_bytes(with_byte(content, content.index(b"BITPIX", 2880) + 50))
    assert _native.verify_checksums(str(path), 1) == (1, -1)
    path.write_bytes(content[:-2880])
    with pytest.raises(
        RuntimeError, match=r"FITS file is truncated: HDU 1 declares data up to byte \d+ but the file has \d+"
    ):
        _native.verify_checksums(str(path), 1)
