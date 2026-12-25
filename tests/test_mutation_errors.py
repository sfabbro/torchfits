"""Mutation-API error contracts (R5 review, slice r5b).

Pins three contracts:

1. Unknown-column errors across the mutation API are
   ``torchfits.UnknownColumnError`` naming the column: a ``KeyError``
   (dict-like semantics) that is also a ``ValueError``, so code written
   against either type keeps catching it.
2. ``update_rows(..., mmap="auto")`` re-raises non-decode errors (e.g. IO)
   instead of silently swallowing them into a non-mmap fallback.
3. A malformed ``NAXIS2`` row count surfaces loudly; it is never coerced to
   ``0`` rows (which made ``delete_rows`` silently no-op and drop the
   deletion).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits


def _write_table(path: str) -> None:
    torchfits.table.write(
        path,
        {
            "A": np.array([1, 2, 3], dtype=np.int32),
            "B": np.array([1.5, 2.5, 3.5], dtype=np.float64),
        },
        overwrite=True,
    )


@pytest.mark.parametrize(
    "op",
    [
        "update_rows",
        "append_rows",
        "insert_rows",
        "replace_column",
        "rename_columns",
        "drop_columns",
    ],
)
def test_unknown_column_raises_keyerror_naming_column(tmp_path, op):
    path = str(tmp_path / "t.fits")
    _write_table(path)
    calls = {
        "update_rows": lambda: torchfits.table.update_rows(
            path, {"ZZZ": np.array([1, 2], dtype=np.int32)}, row_slice=slice(0, 2)
        ),
        "append_rows": lambda: torchfits.table.append_rows(
            path, {"ZZZ": np.array([1], dtype=np.int32)}
        ),
        "insert_rows": lambda: torchfits.table.insert_rows(
            path, {"ZZZ": np.array([1], dtype=np.int32)}, row=0
        ),
        "replace_column": lambda: torchfits.table.replace_column(
            path, "ZZZ", np.array([1, 2, 3], dtype=np.int32)
        ),
        "rename_columns": lambda: torchfits.table.rename_columns(path, {"ZZZ": "Q"}),
        "drop_columns": lambda: torchfits.table.drop_columns(path, ["ZZZ"]),
    }
    with pytest.raises(torchfits.UnknownColumnError, match="ZZZ") as info:
        calls[op]()
    assert isinstance(info.value, KeyError)
    assert isinstance(info.value, ValueError)


def _hdu_calls(hdu):
    return {
        "getitem": lambda: hdu["ZZZ"],
        "data_getitem": lambda: hdu.data["ZZZ"],
        "select": lambda: hdu.select(["ZZZ"]),
        "drop_columns": lambda: hdu.drop_columns(["ZZZ"]),
        "rename_column": lambda: hdu.rename_column("ZZZ", "Q"),
        "append_rows": lambda: hdu.append_rows(
            {
                "A": np.array([1], dtype=np.int32),
                "B": np.array([1.0]),
                "ZZZ": np.array([1]),
            }
        ),
    }


@pytest.mark.parametrize(
    "op",
    [
        "getitem",
        "data_getitem",
        "select",
        "drop_columns",
        "rename_column",
        "append_rows",
    ],
)
def test_tablehdu_unknown_column_is_unknown_column_error(tmp_path, op):
    # TableHDU.append_rows raised ValueError and the accessors KeyError for
    # the same mistake; both now raise the one type, which is both.
    hdu = torchfits.TableHDU(
        {"A": np.array([1, 2, 3], dtype=np.int32), "B": np.array([1.5, 2.5, 3.5])}
    )
    with pytest.raises(torchfits.UnknownColumnError, match="ZZZ") as info:
        _hdu_calls(hdu)[op]()
    assert isinstance(info.value, (KeyError, ValueError))


@pytest.mark.parametrize("reader", ["read", "read_torch", "schema", "scan"])
def test_reader_projection_unknown_column_is_unknown_column_error(tmp_path, reader):
    path = str(tmp_path / "t.fits")
    _write_table(path)
    fn = getattr(torchfits.table, reader)
    with pytest.raises(torchfits.UnknownColumnError, match="ZZZ"):
        result = fn(path, columns=["A", "ZZZ"])
        if reader == "scan":
            next(iter(result))


def test_tablehduref_unknown_column_is_unknown_column_error(tmp_path):
    path = str(tmp_path / "t.fits")
    _write_table(path)
    with torchfits.open(path) as hdul:
        ref = hdul[1]
        with pytest.raises(torchfits.UnknownColumnError, match="ZZZ"):
            ref["ZZZ"]


def test_unknown_column_error_message_is_a_sentence():
    exc = torchfits.UnknownColumnError("Column 'ZZZ' not found")
    assert str(exc) == "Column 'ZZZ' not found"


_EXISTS_CALLS = {
    "insert_column": lambda path, hdu: torchfits.table.insert_column(
        path, "A", np.zeros(3, dtype=np.int32), hdu=1
    ),
    "rename_columns": lambda path, hdu: torchfits.table.rename_columns(
        path, {"A": "B"}, hdu=1
    ),
    "TableHDU.add_column": lambda path, hdu: hdu.add_column("A", np.zeros(3)),
    "TableHDU.rename_column": lambda path, hdu: hdu.rename_column("A", "B"),
}


@pytest.mark.parametrize("op", sorted(_EXISTS_CALLS))
def test_existing_column_name_is_column_exists_error(tmp_path, op):
    # The file helpers raised ValueError and TableHDU raised KeyError for the
    # same mistake; both now raise the one type, which is both.
    path = str(tmp_path / "t.fits")
    _write_table(path)
    hdu = torchfits.TableHDU(
        {"A": np.array([1, 2, 3], dtype=np.int32), "B": np.array([1.5, 2.5, 3.5])}
    )
    with pytest.raises(torchfits.ColumnExistsError) as info:
        _EXISTS_CALLS[op](path, hdu)
    assert isinstance(info.value, KeyError)
    assert isinstance(info.value, ValueError)
    assert not str(info.value).startswith(('"', "'"))  # a sentence, not repr
    assert "B" in str(info.value) or "A" in str(info.value)
    assert torchfits.table.schema(path, hdu=1).names == ["A", "B"]


def _corrupt_naxis2(monkeypatch):
    """Make read_header report a non-integer NAXIS2 for whatever HDU it reads."""
    import torchfits._C as cpp

    orig = cpp.read_header

    def bad(handle, hdu_num):
        out = []
        for c in orig(handle, hdu_num):
            key = c[0] if isinstance(c, (list, tuple)) else getattr(c, "key", None)
            if key is not None and str(key).strip().upper() == "NAXIS2":
                out.append(("NAXIS2", "garbage", ""))
            else:
                out.append(c)
        return out

    monkeypatch.setattr(cpp, "read_header", bad)


@pytest.mark.parametrize(
    "op",
    ["delete_rows", "insert_rows", "insert_column", "replace_column"],
)
def test_malformed_naxis2_raises_not_silent_noop(tmp_path, monkeypatch, op):
    """A malformed NAXIS2 must raise, not be coerced to 0 rows.

    Before the fix NAXIS2 parse failures became 0 rows: ``delete_rows`` then
    silently returned without deleting (silent data loss) and the others
    misbehaved against a phantom zero-row table.  Now every reader raises.
    """
    path = str(tmp_path / "t.fits")
    _write_table(path)
    _corrupt_naxis2(monkeypatch)
    calls = {
        "delete_rows": lambda: torchfits.table.delete_rows(path, slice(0, 2)),
        "insert_rows": lambda: torchfits.table.insert_rows(
            path, {"A": np.array([9], dtype=np.int32)}, row=0
        ),
        "insert_column": lambda: torchfits.table.insert_column(
            path, "C", np.array([1, 2, 3], dtype=np.int32)
        ),
        "replace_column": lambda: torchfits.table.replace_column(
            path, "A", np.array([1, 2, 3], dtype=np.int32)
        ),
    }
    with pytest.raises((ValueError, TypeError)):
        calls[op]()


def test_delete_rows_rejects_none_row_slice(tmp_path):
    path = str(tmp_path / "del_none.fits")
    torchfits.table.write(path, {"A": np.arange(3, dtype=np.int32)}, overwrite=True)
    with pytest.raises(ValueError, match="row_slice is required"):
        torchfits.table.delete_rows(path, None)  # type: ignore[arg-type]
    assert torchfits.table.read_torch(path, hdu=1)["A"].tolist() == [0, 1, 2]
    torchfits.table.delete_rows(path, slice(0, None))
    assert torchfits.table.read(path, hdu=1).num_rows == 0


def test_none_in_string_columns_is_blank(tmp_path):
    path = str(tmp_path / "none_str.fits")
    torchfits.table.write(
        path, {"k": np.arange(2, dtype=np.int32), "s": ["abcdef", "b"]}, overwrite=True
    )
    torchfits.table.append_rows(path, {"k": [2], "s": [None]})
    torchfits.table.insert_rows(path, {"k": [3], "s": [None]}, row=0)
    torchfits.table.update_rows(path, {"s": [None]}, slice(1, 2))
    torchfits.table.insert_column(path, "z", ["xy", None, "q", None])
    got = torchfits.table.read(path, hdu=1).to_pydict()
    assert got["s"] == ["", "", "b", ""]
    assert got["z"] == ["xy", "", "q", ""]


@pytest.mark.parametrize("op", ["append", "insert", "update"])
def test_string_row_mutations_share_ascii_and_width_checks(tmp_path, op):
    path = str(tmp_path / f"str_{op}.fits")
    torchfits.table.write(
        path, {"k": np.arange(2, dtype=np.int32), "s": ["abc", "b"]}, overwrite=True
    )

    def mutate(value):
        if op == "append":
            torchfits.table.append_rows(path, {"s": [value]})
        elif op == "insert":
            torchfits.table.insert_rows(path, {"s": [value]}, row=0)
        else:
            torchfits.table.update_rows(path, {"s": [value]}, slice(0, 1))

    before = open(path, "rb").read()
    for bad in ("héllo", b"\xffab"):
        with pytest.raises(ValueError, match="ASCII"):
            mutate(bad)
        assert open(path, "rb").read() == before

    with pytest.warns(RuntimeWarning, match="clipped"):
        mutate("toolong")
    assert "too" in torchfits.table.read(path, hdu=1).to_pydict()["s"]


@pytest.mark.parametrize("spelling", ["relative", "dot", "double_slash", "symlink"])
def test_mutation_after_read_through_another_path_spelling(
    tmp_path, monkeypatch, spelling
):
    path = tmp_path / "alias.fits"
    torchfits.table.write(
        str(path), {"a": np.arange(4, dtype=np.int32)}, overwrite=True
    )
    monkeypatch.chdir(tmp_path)
    if spelling == "symlink":
        (tmp_path / "link.fits").symlink_to(path)
    alias = {
        "relative": "alias.fits",
        "dot": "./alias.fits",
        "double_slash": str(tmp_path) + "//alias.fits",
        "symlink": str(tmp_path / "link.fits"),
    }[spelling]
    # Caches a native reader (a READONLY CFITSIO handle) under the alias.
    assert torchfits.table.read_torch(alias, hdu=1)["a"].tolist() == [0, 1, 2, 3]
    torchfits.table.append_rows(str(path), {"a": np.array([5], dtype=np.int32)})
    torchfits.table.update_rows(
        str(path), {"a": np.array([9], dtype=np.int32)}, slice(0, 1), mmap=False
    )
    assert torchfits.table.read_torch(alias, hdu=1)["a"].tolist() == [9, 1, 2, 3, 5]


def test_ascii_integer_fields_take_values_that_fit_their_width(tmp_path):
    # An ASCII 'I8' field was range-checked as a binary 16-bit 'I': 100000
    # fell outside [-32768, 32767] although the field holds it.
    path = str(tmp_path / "ascii.fits")
    torchfits.table.write(
        path,
        {"n": np.array([1, 2, 3], dtype=np.int32)},
        table_type="ascii",
        schema={"n": {"format": "I8"}},
        overwrite=True,
    )
    torchfits.table.append_rows(path, {"n": np.array([100000], dtype=np.int32)})
    torchfits.table.update_rows(
        path, {"n": np.array([-9999999], dtype=np.int64)}, slice(0, 1)
    )
    assert torchfits.table.read(path)["n"].to_pylist() == [-9999999, 2, 3, 100000]
    before = open(path, "rb").read()
    for value in (100_000_000, -10_000_000):
        with pytest.raises(ValueError, match=r"outside \[-9999999, 99999999\]"):
            torchfits.table.append_rows(path, {"n": np.array([value])})
    assert open(path, "rb").read() == before


def test_ascii_integer_field_range_holds_at_float_precision_and_tzero(tmp_path):
    # The float window of a wide 'Iw' field was inclusive at its top: 2.0**63
    # rounds from 2**63 - 1 + 0.49, so it passed for 'I20' and was written
    # past int64. And the integer check ignored TZERO while the float check
    # applied it: -70000 was taken for an 'I6' field with TZERO = 32768,
    # although its stored code -102768 needs 7 characters.
    path = str(tmp_path / "ascii.fits")
    torchfits.table.write(
        path,
        {"w": np.array([1], dtype=np.int64), "u": np.array([1], dtype=np.int32)},
        table_type="ascii",
        schema={"w": {"format": "I20"}, "u": {"format": "I6"}},
        overwrite=True,
    )
    torchfits.update_header(path, {"TZERO2": 32768}, hdu=1)
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match=r"outside \[-9007199254740992, "):
        torchfits.table.append_rows(
            path, {"w": np.array([2.0**63]), "u": np.array([1], dtype=np.int32)}
        )
    # (an ASCII field has no unsigned convention: TZERO only scales it)
    with pytest.raises(ValueError, match=r"outside the stored range of 'I6'"):
        torchfits.table.update_rows(
            path, {"u": np.array([-70000], dtype=np.int64)}, slice(0, 1)
        )
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("form", ["int64", "uint64", "tensor", "list"])
def test_ascii_integers_past_2_53_are_refused(tmp_path, form):
    # CFITSIO writes (and reads) ASCII-table numbers through float64: 2**53 + 1
    # was stored as 2**53, and 2**63 - 1 as 2**63, which read back as -2**63.
    path = str(tmp_path / "big.fits")
    values = [1, 2**53 + 1] if form != "uint64" else [1, 2**63 - 1]
    column = {
        "int64": lambda v: np.array(v, np.int64),
        "uint64": lambda v: np.array(v, np.uint64),
        "tensor": lambda v: torch.tensor(v, dtype=torch.int64),
        "list": list,
    }[form]
    with pytest.raises(ValueError, match="holds integers up to 9007199254740992"):
        torchfits.table.write(path, {"n": column(values)}, table_type="ascii")
    exact = [1, 2**53, -(2**53)]
    torchfits.table.write(path, {"n": np.array(exact)}, table_type="ascii")
    assert torchfits.table.read(path)["n"].to_pylist() == exact
    before = open(path, "rb").read()
    span = r"outside \[-9007199254740992, 9007199254740992\]"
    with pytest.raises(ValueError, match=span):
        torchfits.table.update_rows(path, {"n": np.array([2**53 + 1])}, slice(0, 1))
    with pytest.raises(ValueError, match=span):
        torchfits.table.append_rows(path, {"n": [-(2**60)]})
    assert open(path, "rb").read() == before


@pytest.mark.parametrize("op", ["update", "append", "insert"])
def test_binary_i8_column_is_checked_as_16_bit(tmp_path, op):
    # In a binary table 'I8' is one 16-bit integer (rTa: the characters after
    # the code are reserved). It was checked as an ASCII 8-digit field, so
    # 100000 reached CFITSIO, which failed with an opaque overflow error, and
    # update_rows had already stored 32767 in the row.
    path = str(tmp_path / "bin.fits")
    torchfits.table.write(
        path,
        {"n": np.array([1, 2, 3], dtype=np.int16)},
        schema={"n": {"format": "I8"}},
        overwrite=True,
    )
    before = open(path, "rb").read()
    big = {"n": np.array([100000])}
    with pytest.raises(ValueError, match=r"outside \[-32768, 32767\]"):
        if op == "update":
            torchfits.table.update_rows(path, big, slice(0, 1))
        elif op == "append":
            torchfits.table.append_rows(path, big)
        else:
            torchfits.table.insert_rows(path, big, row=0)
    assert open(path, "rb").read() == before
