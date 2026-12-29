"""An ASCII table's floating-point fields read as the numbers they spell, and
the table writers give every float back.

An ``Fw.d``, ``Ew.d`` or ``Dw.d`` field holds a decimal number (FITS 4.0 sec.
7.2.5). torchfits reads it as the float nearest that number: float32 for an
``Fw.d`` field up to 7 characters wide, float64 for the others. CFITSIO types
an ``Ew.d`` field with up to 6 decimals as float32, whatever its exponent, and
so did 1.4: 1E+45 read as inf, 1E-47 as 0, and 2455197.12345 as 2455197. The
text is the one CFITSIO takes: blanks anywhere, a ``.`` or ``,`` decimal
point (without one, the TFORM's ``d`` last digits are the decimals) and an
``E`` or ``D`` exponent. 1.4.0 read through CFITSIO's converters, which sum
the digits in a double and multiply by a power of ten, rounding up to three
times (``-2.03D+02`` read as -202.99999999999997, ``0.0D+400`` as NaN).

The writers write a float64 column as ``E24.16`` and a float32 one as
``E16.8``: 17 and 9 significant digits, the ones every value needs. 1.4.0
wrote ``E25.15`` and ``E15.7``, 16 and 8 digits: -130.90103234796914 read
back as -130.9010323479691 and 12.33 as 12.330000000000002.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import torchfits
import torchfits.table as table

fits = pytest.importorskip("astropy.io.fits")


def _card(key, value):
    return f"{key:<8}= {value:>20}".ljust(80).encode()


def _ascii_table(path, tform, width, fields):
    """A one-column ASCII table of TFORM *tform* holding *fields* as they
    are."""
    assert all(len(f) == width for f in fields)
    primary = b"".join(
        [_card("SIMPLE", "T"), _card("BITPIX", "8"), _card("NAXIS", "0")]
    )
    header = b"".join(
        [
            _card("XTENSION", "'TABLE   '"),
            _card("BITPIX", "8"),
            _card("NAXIS", "2"),
            _card("NAXIS1", str(width)),
            _card("NAXIS2", str(len(fields))),
            _card("PCOUNT", "0"),
            _card("GCOUNT", "1"),
            _card("TFIELDS", "1"),
            _card("TTYPE1", "'v'"),
            _card("TBCOL1", "1"),
            _card("TFORM1", f"'{tform}'"),
        ]
    )
    data = "".join(fields).encode()
    with open(path, "wb") as f:
        for unit in (primary + b"END".ljust(80), header + b"END".ljust(80), data):
            f.write(unit + b" " * (-len(unit) % 2880))
    return str(path)


def _read_both(path):
    """The column as ``table.read`` and ``read_torch`` give it."""
    arrow = table.read(path, hdu=1).column("v").to_pylist()
    tensor = table.read_torch(path, hdu=1)["v"]
    return arrow, tensor


# (TFORM, field, the float the field spells)
FIELDS = [
    ("D11.2", "  -2.03D+02", -203.0),
    ("D11.5", "  1.076D-01", 0.1076),
    # The text 1.4.0 wrote for 12.33.
    ("E25.15", "    1.233000000000000E+01", 12.33),
    ("E20.10", "    9.0000000000E-04", 0.0009),
    ("D25.17", "             139162.1E+25", 1.391621e30),
    ("D12.0", "    0.0D+400", 0.0),
    # Implied decimals, blanks inside the number and a ',' point.
    ("F8.2", "   12345", 123.45),
    ("F10.3", "  1 2,5   ", 12.5),
    ("F22.4", "-0.0009".rjust(22), -0.0009),
    # An exponent can lead out of float32, and the decimals of the format say
    # nothing of how many digits there are.
    ("E31.6", " 1.000000059604644775390626E+00", 1.0000000596046448),
    ("E15.2", "       2.22E+00", 2.22),
    ("E9.3", "1.234E+45", 1.234e45),
    ("E9.3", "5.678E-47", 5.678e-47),
    ("E13.5", "2455197.12345", 2455197.12345),
    # float32
    ("F7.2", "   2.22", float(np.float32(2.22))),
    ("F7.0", "1.5E+38", float(np.float32(1.5e38))),
]


@pytest.mark.parametrize(("tform", "field", "value"), FIELDS)
def test_a_float_field_reads_as_the_number_it_spells(tmp_path, tform, field, value):
    path = _ascii_table(tmp_path / "f.fits", tform, len(field), [field])
    arrow, tensor = _read_both(path)
    assert arrow == [value]
    assert tensor.tolist() == [value]


def test_float_fields_read_as_the_numbers_they_spell(tmp_path):
    # Random values in every exponent range, printed as a writer prints them.
    rng = np.random.default_rng(20261214)
    values = rng.standard_normal(400) * 10.0 ** rng.integers(-300, 300, 400)
    for tform, width, spell in (
        ("D25.17", 25, lambda v: f"{v:25.17E}".replace("E", "D")),
        ("E24.16", 24, lambda v: f"{v:24.16E}"),
        ("E23.12", 23, lambda v: f"{v:23.12E}"),
        ("F30.9", 30, lambda v: f"{v:30.9f}"),
    ):
        texts = [spell(v) for v in values]
        if tform.startswith("F"):
            texts = [t for t in texts if len(t) == width]
        path = _ascii_table(tmp_path / f"{tform}.fits", tform, width, texts)
        want = [float(t.replace("D", "E")) for t in texts]
        arrow, tensor = _read_both(path)
        wrong = [(t, got) for t, got, w in zip(texts, arrow, want) if got != w]
        assert not wrong, (tform, len(wrong), wrong[:3])
        assert tensor.tolist() == want


def test_a_text_that_is_no_number_is_refused(tmp_path):
    for field in ("  1..2 ", "1.5E3.2", "  word "):
        path = _ascii_table(tmp_path / "bad.fits", "F7.2", 7, [field])
        with pytest.raises(RuntimeError, match="bad string to double"):
            table.read_torch(path, hdu=1)


def test_what_other_programs_write_is_read(tmp_path):
    """CFITSIO refuses these, but what they stand for is not in doubt."""
    for field, value in (
        ("  1.5e3", 1500.0),
        (" 1.5d3 ", 1500.0),
        ("  NaN  ", math.nan),
        (" -inf  ", -math.inf),
    ):
        path = _ascii_table(tmp_path / "other.fits", "F7.2", 7, [field])
        (got,) = table.read_torch(path, hdu=1)["v"].tolist()
        assert got == value or math.isnan(got) and math.isnan(value), field


def _special_float64():
    rng = np.random.default_rng(1214)
    special = [
        -130.90103234796914,
        12.33,
        0.1,
        1 / 3,
        -0.0009,
        5e-324,
        2.2250738585072014e-308,
        1.7976931348623157e308,
        -0.0,
    ]
    rand = rng.standard_normal(300) * 10.0 ** rng.integers(-300, 300, 300)
    return np.concatenate([np.array(special), rand])


def _special_float32():
    rng = np.random.default_rng(4121)
    # Values whose 8-digit spelling reads back as another float32.
    special = np.array([12.2464695, -1.11202075e11, 1.00672433e-16], dtype=np.float32)
    rand = (rng.standard_normal(300) * 10.0 ** rng.integers(-30, 30, 300)).astype(
        np.float32
    )
    return np.concatenate([special, rand])


def _write_table(path, columns):
    table.write(path, columns, table_type="ascii", overwrite=True)


def _write_stream(path, columns):
    with table.writer(path, table_type="ascii", overwrite=True) as w:
        w.write(columns)


def _insert_columns(path, columns):
    n = len(next(iter(columns.values())))
    table.write(
        path, {"k": np.arange(n, dtype=np.int32)}, table_type="ascii", overwrite=True
    )
    for name, values in columns.items():
        table.insert_column(path, name, values)


@pytest.mark.parametrize("write", [_write_table, _write_stream, _insert_columns])
def test_a_float_written_to_an_ascii_table_reads_back(tmp_path, write):
    d = _special_float64()
    f = _special_float32()
    n = min(len(d), len(f))
    path = str(tmp_path / "out.fits")
    write(path, {"d": d[:n], "f": f[:n]})
    header = torchfits.read_header(path, hdu=1)
    forms = {
        header[f"TTYPE{i}"]: header[f"TFORM{i}"]
        for i in range(1, 4)
        if f"TTYPE{i}" in header
    }
    assert forms["d"] == "E24.16" and forms["f"] == "E16.8"
    got = table.read(path, hdu=1)
    back_d = np.array(got.column("d").to_pylist())
    back_f = np.array(got.column("f").to_pylist())
    # float32 is written with 9 digits; its field reads as float64, the
    # number the text spells, which is the float32 value's nearest.
    assert back_d.tolist() == d[:n].tolist()
    assert np.signbit(back_d).tolist() == np.signbit(d[:n]).tolist()
    assert back_f.astype(np.float32).tolist() == f[:n].tolist()
    with fits.open(path) as hdul:
        assert hdul[1].data["d"].tolist() == d[:n].tolist()
        assert hdul[1].data["f"].astype(np.float32).tolist() == f[:n].tolist()


def _nearest_float32(text):
    """The float32 nearest the decimal *text*, ties to even, exactly."""
    from fractions import Fraction

    x = Fraction(text.replace("D", "E").strip())
    near = np.float32(float(x))
    candidates = [
        c
        for c in (
            near,
            np.nextafter(near, np.float32(np.inf)),
            np.nextafter(near, np.float32(-np.inf)),
        )
        if np.isfinite(c)
    ]
    return float(
        min(
            candidates,
            key=lambda c: (abs(Fraction(float(c)) - x), int(c.view(np.uint32)) & 1),
        )
    )


def _near_midpoints(bits, digits):
    """Decimals of *digits* significant digits nearest the midpoints between
    floats of *bits* bits (24 or 53), and one unit either side: the texts a
    first rounding to a wider type can carry exactly onto a midpoint."""
    from fractions import Fraction

    texts = []
    for k in range(1, 200, 2):
        for e2 in (-40, 0, 3, 30):
            mid = (2**bits + k) * Fraction(2) ** (e2 - bits)
            exp10 = int(f"{float(mid):.0e}".split("e")[1])
            m = round(mid * Fraction(10) ** (digits - 1 - exp10))
            texts += [f"{m + d}E{exp10 - digits + 1}" for d in (-1, 0, 1)]
    return texts


@pytest.mark.parametrize(
    ("code", "bits", "digits"),
    [("D", 53, 19), ("D", 53, 20), ("E", 53, 19), ("E", 24, 15)],
)
def test_fields_beside_a_midpoint_read_as_the_nearest_float(
    tmp_path, code, bits, digits
):
    # A double field of up to 19 digits is scaled in an x87 long double, then
    # rounded again: right unless the first rounding fell exactly on a midpoint
    # between two floats, which such a field is read in full for. These texts sit
    # at and beside midpoints (rounded twice, 1 in 25 of them read wrong).
    texts = _near_midpoints(bits, digits)
    width = max(map(len, texts))
    texts = [t.rjust(width) for t in texts]
    path = _ascii_table(tmp_path / "mid.fits", f"{code}{width}.0", width, texts)
    want = [float(t) for t in texts]
    arrow, tensor = _read_both(path)
    wrong = [(t, got, w) for t, got, w in zip(texts, arrow, want) if got != w]
    assert not wrong, (len(wrong), wrong[:3])
    assert tensor.tolist() == want


def test_float32_fields_read_as_the_nearest_float32(tmp_path):
    rng = np.random.default_rng(20261215)
    texts = []
    for kind in rng.integers(0, 3, 6000):
        number = str(rng.integers(0, 10 ** (7 - kind)))
        if kind:  # a sign or a point, or both
            at = int(rng.integers(0, len(number) + 1))
            number = f"{number[:at]}.{number[at:]}"
            number = number if number != "." else "0."
        if kind == 2:
            number = "-" + number
        texts.append(number.rjust(7))
    texts += ["1.17E-9", "3.40E38", "-3.3E38", "1.2E-38"]
    path = _ascii_table(tmp_path / "e.fits", "F7.0", 7, texts)
    arrow, tensor = _read_both(path)
    assert str(tensor.dtype) == "torch.float32"
    want = [_nearest_float32(t) for t in texts]
    wrong = [(t, got, w) for t, got, w in zip(texts, arrow, want) if got != w]
    assert not wrong, (len(wrong), wrong[:3])


@pytest.mark.parametrize(
    ("tform", "field", "value"),
    [
        ("D12.1", "    1.0D+400", math.inf),
        ("D12.1", "   -1.0D+400", -math.inf),
        ("D12.1", "    1.0D-400", 0.0),
        ("E12.1", "    1.0E+039", 1e39),
        ("E12.1", "    1.0E-050", 1e-50),
        ("E12.1", "    1.0E+400", math.inf),
        ("F7.1", "1.0E-50", 0.0),
        ("D11.1", "   4.9D-324", 5e-324),
    ],
)
def test_a_field_past_its_types_range_reads_as_strtod_reads_it(
    tmp_path, tform, field, value
):
    path = _ascii_table(tmp_path / "r.fits", tform, len(field), [field])
    arrow, tensor = _read_both(path)
    assert arrow == [value] and tensor.tolist() == [value]


def test_a_number_with_no_room_in_a_narrow_field_is_an_error(tmp_path):
    """It read as infinite, without a word."""
    path = _ascii_table(tmp_path / "f.fits", "F7.0", 7, ["  1.5  ", "-3.5E38"])
    for read in (table.read, table.read_torch):
        with pytest.raises(RuntimeError, match="-3.5E38 is too large for float32"):
            read(path, hdu=1)
        assert len(read(path, hdu=1, row_slice=slice(0, 1))["v"]) == 1
    with pytest.raises(RuntimeError, match="too large for float32"):
        table.read(path, hdu=1, where="v > 0")


def test_what_the_writers_put_into_narrow_fields_comes_back(tmp_path):
    path = str(tmp_path / "w.fits")
    values = [1e45, -2.5e-300, 0.0, 1.0]
    schema = {"L": {"format": "E10.2"}}
    table.write(path, {"L": values}, schema=schema, table_type="ascii")
    assert table.read(path)["L"].to_pylist() == values
    assert table.read(path, where="L > 1e40")["L"].to_pylist() == [1e45]
    assert table.read(path, where="L < 1e50").num_rows == 4
    table.append_rows(path, {"L": [3e200]})
    assert table.read(path)["L"].to_pylist() == [*values, 3e200]
