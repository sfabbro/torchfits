"""``table.write`` and ``table.writer`` check what they write into an integer
TFORM as the row mutations and the column writes check theirs.

A schema ``format`` of ``B``/``I``/``J``/``K`` (or an ASCII ``Iw``) took its
column's values unchecked: a value it cannot hold failed with CFITSIO's
"datatype conversion overflow" (``RuntimeError``), and a fraction was
dropped -- truncated in a binary table, rounded into an ASCII field --
without the warning ``append_rows`` gives. 1.4.0 had both. The values are
the stored ones (with ``bscale``/``bzero`` the data given is the stored
integers), except for int8 and unsigned data stored under their offset
convention, whose error names it. ``table.writer`` also picked the null of
a signed integer column with nulls among its dtype's values (``-2**63`` for
int64), which a narrower format such as ``I`` cannot hold; it now picks it
as ``table.write`` does, among the format's values.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import torchfits.table as table

fits = pytest.importorskip("astropy.io.fits")


def _write(path, values, meta, table_type="binary"):
    table.write(
        path, {"a": values}, schema={"a": meta}, overwrite=True, table_type=table_type
    )


def _writer(path, values, meta, table_type="binary"):
    with table.writer(
        path, schema={"a": meta}, overwrite=True, table_type=table_type
    ) as stream:
        stream.write({"a": values})


WRITERS = {"write": _write, "writer": _writer}


REFUSED = [
    (
        "J-3e9",
        np.array([1.0, 3e9]),
        {"format": "J"},
        r"'J': 1 value\(s\) fall outside \[-2147483648, 2147483647\]",
    ),
    (
        "I-int64",
        np.array([1, 70000]),
        {"format": "I"},
        r"'I': 1 value\(s\) fall outside \[-32768, 32767\]",
    ),
    (
        "B-negative",
        np.array([1, -1]),
        {"format": "B"},
        r"'B': 1 value\(s\) fall outside \[0, 255\]",
    ),
    (
        "2I-vector",
        np.array([[1, 70000], [3, 4]]),
        {"format": "2I"},
        r"'2I': 1 value\(s\) fall outside",
    ),
    (
        "I-bzero",
        np.array([1, 40000]),
        {"format": "I", "bzero": 32768},
        r"'I': 1 value\(s\) fall outside",
    ),
    ("J-list", [1, 2**40], {"format": "J"}, r"'J': 1 value\(s\) fall outside"),
]


@pytest.mark.parametrize("writer", list(WRITERS))
@pytest.mark.parametrize(
    ("values", "meta", "match"),
    [case[1:] for case in REFUSED],
    ids=[case[0] for case in REFUSED],
)
def test_a_value_the_format_cannot_hold_is_refused(
    tmp_path, writer, values, meta, match
):
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": np.arange(2)}, overwrite=True)
    before = open(path, "rb").read()
    with pytest.raises(
        ValueError, match=rf"Column 'a' has integer FITS format {match}"
    ):
        WRITERS[writer](path, values, meta)
    assert open(path, "rb").read() == before


FRACTIONS = [
    ("J", np.array([1.5, 2.0, -2.5]), {"format": "J"}, [1, 2, -2]),
    ("2J", np.array([[1.5, 2.0], [3.0, 4.0]]), {"format": "2J"}, [[1, 2], [3, 4]]),
    ("J-list", [1.5, 2.0], {"format": "J"}, [1, 2]),
    # The data given is the stored integers, under a bscale too.
    (
        "I-bscale",
        np.array([100.7, 200.2]),
        {"format": "I", "bscale": 0.5, "bzero": 10.0},
        [60.0, 110.0],
    ),
]


@pytest.mark.parametrize("writer", list(WRITERS))
@pytest.mark.parametrize(
    ("values", "meta", "expected"),
    [case[1:] for case in FRACTIONS],
    ids=[case[0] for case in FRACTIONS],
)
def test_a_dropped_fraction_warns(tmp_path, writer, values, meta, expected):
    path = str(tmp_path / "t.fits")
    with pytest.warns(
        RuntimeWarning, match=r"non-integral value\(s\) will be truncated toward zero"
    ):
        WRITERS[writer](path, values, meta)
    assert table.read(path).to_pydict()["a"] == expected


@pytest.mark.parametrize("writer", list(WRITERS))
def test_integral_floats_and_narrow_integers_pass_quietly(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        WRITERS[writer](path, np.array([1.0, -32768.0, 32767.0]), {"format": "I"})
    assert table.read(path).to_pydict()["a"] == [1, -32768, 32767]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        WRITERS[writer](path, np.array([1, 2], dtype=np.int64), {"format": "B"})
    assert table.read(path).to_pydict()["a"] == [1, 2]


@pytest.mark.parametrize("writer", list(WRITERS))
@pytest.mark.parametrize(
    ("dtype", "tform", "offset"),
    [(np.uint32, "I", 2**31), (np.uint16, "B", 2**15), (np.uint64, "J", 2**63)],
    ids=["uint32-I", "uint16-B", "uint64-J"],
)
def test_an_offset_the_format_cannot_hold_is_named(
    tmp_path, writer, dtype, tform, offset
):
    path = str(tmp_path / "t.fits")
    values = np.array([5, 7], dtype=dtype)
    with pytest.raises(
        ValueError,
        match=rf"Its {np.dtype(dtype).name} values are stored as value - {offset} "
        r".*give bzero=0 to store them as they are",
    ):
        WRITERS[writer](path, values, {"format": tform, "bzero": offset})
    for meta in ({"format": tform, "bzero": 0}, {"format": tform}):
        WRITERS[writer](path, values, meta)
        assert table.read(path).to_pydict()["a"] == [5, 7]


@pytest.mark.parametrize("writer", list(WRITERS))
@pytest.mark.parametrize(
    "values",
    [
        np.ma.array([100000, 5], mask=[True, False]),
        np.ma.array([1, 5], mask=[True, False], dtype=np.int64),
        [None, 5],
    ],
    ids=["masked-past-I", "masked-int64", "list-None"],
)
def test_a_null_is_picked_among_the_values_of_the_format(tmp_path, writer, values):
    path = str(tmp_path / "t.fits")
    WRITERS[writer](path, values, {"format": "I"})
    with fits.open(path) as hdul:
        assert hdul[1].header["TFORM1"] == "I"
        assert hdul[1].header["TNULL1"] == -32768
    assert table.read(path).to_pydict()["a"] == [None, 5]


# An ASCII table: the field's width bounds it, and a fraction is rounded.


@pytest.mark.parametrize("writer", list(WRITERS))
@pytest.mark.parametrize("values", [[1, 1000], [-100, 2]], ids=["1000", "-100"])
def test_an_ascii_field_holds_what_its_width_does(tmp_path, writer, values):
    path = str(tmp_path / "t.fits")
    with pytest.raises(
        ValueError, match=r"'I3': 1 value\(s\) fall outside \[-99, 999\]"
    ):
        WRITERS[writer](path, np.array(values), {"format": "I3"}, "ascii")


@pytest.mark.parametrize("writer", list(WRITERS))
def test_an_ascii_field_rounds_a_fraction_and_says_so(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    with pytest.warns(
        RuntimeWarning, match=r"1 non-integral value\(s\) will be rounded to an integer"
    ):
        WRITERS[writer](path, np.array([1.5, 2.0]), {"format": "I3"}, "ascii")
    assert table.read(path).to_pydict()["a"] == [2, 2]


@pytest.mark.parametrize("writer", list(WRITERS))
def test_an_ascii_null_cell_is_not_judged_by_its_hidden_value(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    values = np.ma.array([100000, 5], mask=[True, False])
    WRITERS[writer](path, values, {"format": "I3"}, "ascii")
    assert table.read(path).to_pydict()["a"] == [None, 5]


def test_the_row_mutations_say_an_ascii_field_rounds(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(
        path,
        {"a": np.array([7, 8])},
        schema={"a": {"format": "I3"}},
        table_type="ascii",
    )
    with pytest.warns(
        RuntimeWarning, match=r"3 non-integral value\(s\) will be rounded to an integer"
    ):
        table.append_rows(path, {"a": np.array([1.5, -1.5, 2.5])})
    # CFITSIO prints the value with no decimals ("%3.0f"): ties go to even.
    assert table.read(path).to_pydict()["a"] == [7, 8, 2, -2, 2]


@pytest.mark.parametrize("table_type", ["binary", "ascii"])
def test_a_column_write_warns_once(tmp_path, table_type):
    path = str(tmp_path / "t.fits")
    fmt = "I3" if table_type == "ascii" else "J"
    table.write(path, {"a": np.array([7, 8])}, table_type=table_type)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        table.insert_column(path, "b", np.array([1.5, 2.5]), format=fmt)
    messages = [
        str(w.message) for w in record if issubclass(w.category, RuntimeWarning)
    ]
    assert len(messages) == 1, messages
