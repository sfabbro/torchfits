"""``schema=`` entries of ``table.write`` and ``table.writer`` take one set of keys.

A column's entry is a dict of its FITS settings, each by its short name or by
its card's name: ``format``/``tform``, ``unit``/``tunit``, ``null``/``tnull``,
``bscale``/``tscal``, ``bzero``/``tzero``, ``dim``/``tdim``; a setting given
as None is no setting. 1.4.0 checked ``tscal`` and ``tzero`` and then wrote no
``TSCALn``/``TZEROn`` for them, failed with ``std::bad_cast`` on a None value
and on text cells under a ``tform`` of ``PA`` (which ``format`` took), and
ignored an unknown key (a typo such as ``nul``) and an entry for a column the
data does not have, without a word.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

import torchfits.table as table

fits = pytest.importorskip("astropy.io.fits")

KNOWN = (
    "a column takes format/tform, unit/tunit, null/tnull, bscale/tscal, "
    "bzero/tzero, dim/tdim"
)


def _write(path, data, schema):
    table.write(path, data, schema=schema, overwrite=True)


def _writer(path, data, schema):
    with table.writer(path, schema=schema, overwrite=True) as stream:
        stream.write(data)


def _write_compressed(path, data, schema):
    table.write(path, data, schema=schema, overwrite=True, compress=True)


def _writer_compressed(path, data, schema):
    with table.writer(path, schema=schema, overwrite=True, compress=True) as stream:
        stream.write(data)


WRITERS = {"write": _write, "writer": _writer}
ALL_WRITERS = {
    **WRITERS,
    "write-compressed": _write_compressed,
    "writer-compressed": _writer_compressed,
}
CARDS = ("TFORM", "TUNIT", "TNULL", "TSCAL", "TZERO", "TDIM")


def _cards(path):
    with fits.open(path) as hdul:
        header = hdul[1].header
        return {key: header[key] for key in header if key.rstrip("0123456789") in CARDS}


def _values(path):
    return table.read(path).to_pydict()


I32 = np.array([1, 7], dtype=np.int32)
PAIRS = [
    # (id, data, short-name entry, card-name entry, values read back)
    ("bzero/tzero", {"a": I32}, {"bzero": 5}, {"tzero": 5}, [6, 12]),
    ("bscale/tscal", {"a": I32}, {"bscale": 2}, {"tscal": 2}, [2, 14]),
    ("null/tnull", {"a": I32}, {"null": 7}, {"tnull": 7}, [1, None]),
    ("unit/tunit", {"a": I32}, {"unit": "m"}, {"tunit": "m"}, [1, 7]),
    ("format/tform", {"a": I32}, {"format": "I"}, {"tform": "I"}, [1, 7]),
    (
        "format/tform-PA",
        {"a": ["ab", "cde"]},
        {"format": "PA"},
        {"tform": "PA"},
        ["ab", "cde"],
    ),
    (
        "dim/tdim",
        {"a": np.arange(12.0).reshape(2, 6)},
        {"dim": "(3,2)"},
        {"tdim": "(3,2)"},
        [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0, 11.0]],
    ),
]


@pytest.mark.parametrize("writer", list(ALL_WRITERS))
@pytest.mark.parametrize(
    ("data", "short", "card", "expected"),
    [case[1:] for case in PAIRS],
    ids=[case[0] for case in PAIRS],
)
def test_a_card_name_writes_what_the_short_name_writes(
    tmp_path, writer, data, short, card, expected
):
    by_short = str(tmp_path / "short.fits")
    by_card = str(tmp_path / "card.fits")
    ALL_WRITERS[writer](by_short, data, {"a": short})
    ALL_WRITERS[writer](by_card, data, {"a": card})
    assert _values(by_card)["a"] == _values(by_short)["a"] == expected
    if not writer.endswith("compressed"):
        assert _cards(by_card) == _cards(by_short)


KEYS = ["format", "tform", "unit", "tunit", "null", "tnull"]
KEYS += ["bscale", "tscal", "bzero", "tzero", "dim", "tdim"]


@pytest.mark.parametrize("writer", list(WRITERS))
@pytest.mark.parametrize(
    "entry", [{key: None} for key in KEYS] + [None], ids=KEYS + ["entry"]
)
def test_a_setting_given_as_none_is_no_setting(tmp_path, writer, entry):
    plain = str(tmp_path / "plain.fits")
    path = str(tmp_path / "none.fits")
    WRITERS[writer](plain, {"a": I32}, None)
    WRITERS[writer](path, {"a": I32}, {"a": entry})
    assert _values(path) == _values(plain) == {"a": [1, 7]}
    assert _cards(path) == _cards(plain)


@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_none_name_leaves_the_other_name_in_force(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    WRITERS[writer](
        path,
        {"a": I32},
        {"a": {"format": None, "tform": "I", "tnull": None, "null": 7}},
    )
    assert _cards(path) == {"TFORM1": "I", "TNULL1": 7}
    assert _values(path) == {"a": [1, None]}


@pytest.mark.parametrize("writer", list(WRITERS))
def test_one_setting_under_both_names(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    WRITERS[writer](path, {"a": I32}, {"a": {"null": 7, "tnull": 7}})
    assert _cards(path)["TNULL1"] == 7
    os.remove(path)
    with pytest.raises(
        ValueError,
        match=r"schema= entry of column 'a' gives its null twice: null=7 and "
        r"tnull=8; give one",
    ):
        WRITERS[writer](path, {"a": I32}, {"a": {"null": 7, "tnull": 8}})
    assert not os.path.exists(path)


@pytest.mark.parametrize("writer", list(ALL_WRITERS))
@pytest.mark.parametrize("key", ["nul", "TFORM", 1], ids=["typo", "card-case", "int"])
def test_an_unknown_key_is_refused_before_anything_is_written(tmp_path, writer, key):
    path = str(tmp_path / "t.fits")
    table.write(path, {"old": np.arange(3)})
    before = open(path, "rb").read()
    with pytest.raises(ValueError) as info:
        ALL_WRITERS[writer](path, {"a": I32}, {"a": {key: 7}})
    assert str(info.value) == (
        f"schema= entry of column 'a' has an unknown key {key!r}; {KNOWN}"
    )
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("writer", list(WRITERS))
def test_a_schema_or_an_entry_that_is_no_dict_is_refused(tmp_path, writer):
    path = str(tmp_path / "t.fits")
    with pytest.raises(TypeError, match=r"schema= must be a dict .* not list"):
        WRITERS[writer](path, {"a": I32}, [("a", {"null": 7})])
    with pytest.raises(
        TypeError,
        match=r"schema= entry of column 'a' must be a dict of column settings "
        r"\(format/tform, .*\), not str",
    ):
        WRITERS[writer](path, {"a": I32}, {"a": "J"})
    with pytest.raises(ValueError, match=r"schema= has two entries for column '1'"):
        WRITERS[writer](path, {"1": I32}, {1: {"null": 7}, "1": {"null": 8}})
    assert not os.path.exists(path)


@pytest.mark.parametrize("writer", list(ALL_WRITERS))
@pytest.mark.parametrize(
    ("name", "hint"),
    [("flux", " (names match exactly: 'Flux'?)"), ("mag", "")],
    ids=["case", "absent"],
)
def test_an_entry_for_a_column_the_table_lacks_warns_once(tmp_path, writer, name, hint):
    path = str(tmp_path / "t.fits")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ALL_WRITERS[writer](path, {"Flux": I32}, {name: {"unit": "Jy"}})
    messages = [str(w.message) for w in caught if w.category is UserWarning]
    assert messages == [
        f"schema= has an entry for column {name!r}, which the table does not "
        f"have{hint}; its settings are not applied"
    ]
    assert [w.filename for w in caught] == [__file__]
    assert _values(path) == {"Flux": [1, 7]}
    if not writer.endswith("compressed"):
        assert "TUNIT1" not in _cards(path)


def test_a_writer_warns_once_for_every_batch(tmp_path):
    path = str(tmp_path / "t.fits")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with table.writer(path, schema={"b": {"unit": "Jy"}}) as stream:
            stream.write({"a": I32})
            stream.write({"a": I32})
    assert len([w for w in caught if "schema= has an entry" in str(w.message)]) == 1
    assert _values(path) == {"a": [1, 7, 1, 7]}


def test_the_column_writes_pass_their_own_schema_quietly(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": I32, "b": np.array([1.5, 2.5])}, schema={"a": {"tnull": 7}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table.insert_column(path, "c", np.array([3, 4], dtype=np.int16), unit="m")
        table.replace_column(path, "b", np.array([0.5, 1.5]))
    assert _values(path) == {"a": [1, None], "b": [0.5, 1.5], "c": [3, 4]}
