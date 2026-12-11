"""insert_column / replace_column keep every other column exactly as stored."""

from __future__ import annotations

import numpy as np
import pytest

import torchfits


def _hdu_layout(path: str) -> list[tuple[list[str], int, int]]:
    """``(cards, start, end)`` per HDU, parsed from the raw 2880-byte blocks."""
    raw = open(path, "rb").read()
    out = []
    pos = 0
    while pos < len(raw):
        start = pos
        cards: list[str] = []
        while not cards or not cards[-1].startswith("END     "):
            card = raw[pos : pos + 80].decode("ascii")
            pos += 80
            cards.append(card)
        pos = -(-pos // 2880) * 2880
        values = _card_values(cards)
        size = 0
        if int(values.get("NAXIS", 0)):
            size = abs(int(values["BITPIX"])) // 8
            for a in range(1, int(values["NAXIS"]) + 1):
                size *= int(values[f"NAXIS{a}"])
            size += int(values.get("PCOUNT", 0))
        pos += -(-size // 2880) * 2880
        out.append((cards, start, pos))
    return out


def _hdu_cards(path: str, index: int) -> list[str]:
    return _hdu_layout(path)[index][0]


def _hdu_bytes(path: str, index: int) -> bytes:
    _cards, start, end = _hdu_layout(path)[index]
    return open(path, "rb").read()[start:end]


def _card_values(cards: list[str]) -> dict[str, str]:
    return {
        c[:8].strip(): c[10:].split("/")[0].strip() for c in cards if c[8:10] == "= "
    }


@pytest.fixture
def scaled_table(tmp_path):
    path = str(tmp_path / "scaled.fits")
    torchfits.table.write(
        path,
        {
            "s": np.array([100, 200, 300], dtype=np.int16),
            "x": np.arange(3, dtype=np.int32),
        },
        schema={"s": {"format": "I", "bscale": 0.5, "bzero": 10.0}},
        header={"EXTNAME": "CAT"},
        overwrite=True,
    )
    # A second scaled table after the target must come through byte-identical.
    other = str(tmp_path / "other.fits")
    torchfits.table.write(
        other,
        {"y": np.array([1, 2], dtype=np.int16)},
        schema={"y": {"format": "I", "bscale": 2.0, "bzero": 1.0}},
        overwrite=True,
    )
    with open(path, "ab") as fh:
        fh.write(_hdu_bytes(other, 1))
    return path


@pytest.mark.parametrize("op", ["insert", "replace"])
def test_scaled_column_survives_column_rewrite(scaled_table, op):
    before_s = torchfits.table.read_torch(scaled_table, hdu=1)["s"].tolist()
    assert before_s == [60.0, 110.0, 160.0]
    tail_before = _hdu_bytes(scaled_table, 2)

    if op == "insert":
        torchfits.table.insert_column(
            scaled_table, "new", np.array([9, 8, 7], dtype=np.int32), index=0
        )
        s_idx = 2
    else:
        torchfits.table.replace_column(
            scaled_table, "x", np.array([7, 8, 9], dtype=np.int32)
        )
        s_idx = 1

    got = torchfits.table.read_torch(scaled_table, hdu=1)
    assert got["s"].tolist() == before_s
    cards = _card_values(_hdu_cards(scaled_table, 1))
    assert cards[f"TFORM{s_idx}"].strip("'").strip() == "I"
    assert float(cards[f"TSCAL{s_idx}"]) == 0.5
    assert float(cards[f"TZERO{s_idx}"]) == 10.0
    assert _hdu_bytes(scaled_table, 2) == tail_before
    assert torchfits.table.read_torch(scaled_table, hdu=2)["y"].tolist() == [3.0, 5.0]


def test_column_rewrite_keeps_typed_cards_and_renumbers_column_cards(tmp_path):
    path = str(tmp_path / "cards.fits")
    header = torchfits.Header(
        {"EXPTIME": 30.5, "NUM": 7, "FLAG": True, "OBJ": "M31", "TDISP2": "I6"}
    )
    header["TLMIN1"] = 0
    header.add_history("first history")
    header.add_history("second history")
    header.add_comment("a comment")
    torchfits.table.write(
        path,
        {"a": np.arange(3, dtype=np.float64), "b": np.arange(3, dtype=np.int32)},
        header=header,
        overwrite=True,
    )
    torchfits.table.insert_column(
        path, "new", np.array([9, 8, 7], dtype=np.int32), index=0
    )

    cards = _hdu_cards(path, 1)
    values = _card_values(cards)
    assert values["EXPTIME"] == "30.5"
    assert values["NUM"] == "7"
    assert values["FLAG"] == "T"
    assert [c[8:].strip() for c in cards if c.startswith("HISTORY ")] == [
        "first history",
        "second history",
    ]
    assert [c[8:].strip() for c in cards if c.startswith("COMMENT ")] == ["a comment"]
    assert not any(c.startswith(("HISTORY =", "COMMENT =")) for c in cards)
    # 'a' moved from column 1 to 2, 'b' from 2 to 3.
    assert values["TLMIN2"] == "0"
    assert values["TDISP3"].strip("'").strip() == "I6"
    assert "TLMIN1" not in values and "TDISP2" not in values

    got = torchfits.read_header(path, 1)
    assert got["NUM"] == 7 and got["EXPTIME"] == 30.5 and got["FLAG"] is True


def test_ascii_table_column_rewrite(tmp_path):
    path = str(tmp_path / "ascii.fits")
    torchfits.table.write(
        path,
        {"a": np.array([1, 2, 3], dtype=np.int32), "s": ["ab", "cd", "ef"]},
        table_type="ascii",
        overwrite=True,
    )
    torchfits.table.replace_column(path, "a", np.array([7, 8, 9], dtype=np.int32))
    torchfits.table.insert_column(
        path, "z", np.array([4, 5, 6], dtype=np.int32), format="I5", index=0
    )
    values = _card_values(_hdu_cards(path, 1))
    assert values["XTENSION"].strip("'").strip() == "TABLE"
    assert int(values["TBCOL1"]) == 1
    got = torchfits.table.read(path, hdu=1).to_pydict()
    assert got == {"z": [4, 5, 6], "a": [7, 8, 9], "s": ["ab", "cd", "ef"]}


def test_ascii_text_tnull_survives_a_column_insert(tmp_path):
    # insert_column passed TNULL1 = 'NULL' to float() and raised
    # "could not convert string to float: 'NULL'", leaving the file unchanged.
    path = str(tmp_path / "ascii.fits")
    torchfits.table.write(
        path,
        {"s": np.array([1, 2, 3], dtype=np.int32), "x": np.arange(3)},
        schema={"s": {"format": "I6", "bscale": 2.0, "bzero": 1.0, "tnull": -1}},
        table_type="ascii",
        overwrite=True,
    )
    torchfits.update_header(path, {"TNULL1": "NULL"}, hdu=1)
    torchfits.table.insert_column(
        path, "N", np.array([4, 5, 6], dtype=np.int32), format="I5", index=0
    )
    hdr = torchfits.read_header(path, 1)
    assert (hdr["TTYPE2"], hdr["TFORM2"], hdr["TNULL2"]) == ("s", "I6", "NULL")
    assert (hdr["TSCAL2"], hdr["TZERO2"]) == (2.0, 1)
    assert "TNULL1" not in hdr
    got = torchfits.table.read(path, hdu=1).to_pydict()
    assert got == {"N": [4, 5, 6], "s": [3.0, 5.0, 7.0], "x": [0, 1, 2]}


def test_tablehdu_to_fits_renumbers_column_cards(tmp_path):
    from torchfits.hdu import TableHDU

    src = str(tmp_path / "src.fits")
    torchfits.table.write(
        src,
        {
            "a": np.arange(3, dtype=np.float64),
            "b": np.arange(3, dtype=np.int32),
            "n": np.array([1, -99, 3], dtype=np.int32),
        },
        schema={"a": {"unit": "deg"}, "b": {"unit": "mag"}, "n": {"tnull": -99}},
        overwrite=True,
    )
    table = TableHDU.from_fits(src, 1)

    def written(hdu):
        out = str(tmp_path / "out.fits")
        hdu.to_fits(out, overwrite=True)
        return out, _card_values(_hdu_cards(out, 1))

    out, values = written(table.drop_columns(["a"]))
    assert values["TUNIT1"].strip("'").strip() == "mag"
    assert int(values["TNULL2"]) == -99
    assert "TUNIT2" not in values and "TNULL3" not in values
    assert torchfits.table.read(out, hdu=1).to_pydict()["n"] == [1, None, 3]

    _out, values = written(table.select(["n", "a"]))  # keeps file order: a, n
    assert values["TUNIT1"].strip("'").strip() == "deg"
    assert int(values["TNULL2"]) == -99
    assert "TUNIT2" not in values and "TNULL3" not in values

    _out, values = written(table.rename_column("a", "alpha"))
    assert values["TTYPE1"].strip("'").strip() == "alpha"
    assert values["TUNIT1"].strip("'").strip() == "deg"


def test_projected_ref_column_file_edits_use_file_positions(tmp_path):
    path = str(tmp_path / "ref.fits")
    torchfits.table.write(
        path,
        {
            "a": np.arange(3, dtype=np.float64),
            "b": np.arange(3, dtype=np.int32),
            "c": np.arange(3, dtype=np.int16),
        },
        overwrite=True,
    )
    with torchfits.open(path) as hdul:
        view = hdul[1].select(["c"])
        new = view.insert_column_file("z", np.array([1.0, 2.0, 3.0]))
    assert torchfits.table.read(path, hdu=1).column_names == ["a", "b", "c", "z"]
    assert new.columns == ["c", "z"]
    assert new["z"].tolist() == [1.0, 2.0, 3.0]
    assert new.header["TTYPE4"] == "z"

    with torchfits.open(path) as hdul:
        view = hdul[1].select(["b", "c"])
        new = view.insert_column_file("y", np.zeros(3, dtype=np.int16), index=1)
    assert torchfits.table.read(path, hdu=1).column_names == [
        "a",
        "b",
        "y",
        "c",
        "z",
    ]
    assert new.columns == ["b", "y", "c"]

    with torchfits.open(path) as hdul:
        view = hdul[1].select(["c"])
        new = view.replace_column_file(
            "c", np.array([7, 8, 9], dtype=np.int16), unit="km"
        )
    values = _card_values(_hdu_cards(path, 1))
    assert values["TUNIT4"].strip("'").strip() == "km"
    assert "TUNIT1" not in values
    assert new.columns == ["c"]
    assert new.header.get("TUNIT4") == "km"
    assert new["c"].tolist() == [7, 8, 9]


def test_column_rewrite_keeps_q_descriptor_vla(tmp_path):
    path = str(tmp_path / "vla.fits")
    torchfits.table.write(
        path,
        {
            "a": np.arange(3, dtype=np.int32),
            "w": [np.arange(i, dtype=np.int16) for i in range(3)],
        },
        schema={"a": {}, "w": {"format": "QI"}},
        overwrite=True,
    )
    torchfits.table.replace_column(path, "a", np.arange(3, dtype=np.int32) * 10)
    values = _card_values(_hdu_cards(path, 1))
    assert values["TFORM2"].strip("'").strip().startswith("QI")
    got = torchfits.table.read_torch(path, hdu=1)
    assert [t.tolist() for t in got["w"]] == [[], [0], [0, 1]]


def test_file_edit_view_has_typed_header_cards(tmp_path):
    # The refreshed view built its header from raw card strings, so
    # TFIELDS/NAXIS2 came back as '2' / '4' instead of integers.
    path = str(tmp_path / "typed.fits")
    torchfits.write(
        path,
        {"a": np.arange(3), "b": np.ones(3)},
        header={"LONG": "x" * 100},
        overwrite=True,
    )
    with torchfits.open(path) as hdul:
        ref = hdul[1]
        new = ref.append_rows_file({"a": np.array([7]), "b": np.array([2.0])})
        assert new.header["TFIELDS"] == 2 and isinstance(new.header["TFIELDS"], int)
        assert new.header["NAXIS2"] == 4
        assert new.header["LONG"] == "x" * 100
        assert dict(new.header) == dict(torchfits.read_header(path, 1))


def test_ascii_insert_column_infers_ascii_tform(tmp_path):
    # Inference produced a binary TFORM ('1D') that an ASCII table cannot
    # hold; the rewrite failed with "Failed to create table".
    path = str(tmp_path / "ascii.fits")
    torchfits.table.write(
        path, {"x": np.arange(3, dtype=np.int32)}, table_type="ascii", overwrite=True
    )
    torchfits.table.insert_column(path, "f", np.array([1.5, 2.5, 3.5]))
    torchfits.table.insert_column(path, "i", np.array([4, 5, 6], dtype=np.int16))
    torchfits.table.insert_column(path, "s", np.array(["a", "bcd", "x"]))
    header = torchfits.read_header(path, 1)
    assert [header["TFORM2"], header["TFORM3"], header["TFORM4"]] == [
        "E25.15",
        "I6",
        "A3",
    ]
    table = torchfits.table.read(path, hdu=1)
    assert table.column("f").to_pylist() == [1.5, 2.5, 3.5]
    assert table.column("s").to_pylist() == ["a", "bcd", "x"]
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match="format="):
        torchfits.table.insert_column(path, "v", np.zeros((3, 2)))
    assert open(path, "rb").read() == before


def test_rewrite_temp_cleanup_failure_is_logged_not_swallowed(
    tmp_path, monkeypatch, caplog
):
    # a temp file the rewrite cannot remove used to vanish into a
    # bare ``except Exception``; it is now a logged warning, and the edit
    # itself still lands.
    import logging
    import os

    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"a": np.arange(3, dtype=np.int32)}, overwrite=True)
    import tempfile

    real_unlink = os.unlink
    real_ntf = tempfile.NamedTemporaryFile
    staged: list[str] = []
    refused: list[str] = []

    def ntf(*args, **kwargs):
        handle = real_ntf(*args, **kwargs)
        staged.append(handle.name)
        return handle

    def unlink(target, *args, **kwargs):
        if str(target) in staged:
            refused.append(str(target))
            raise PermissionError(13, "denied", str(target))
        return real_unlink(target, *args, **kwargs)

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", ntf)
    monkeypatch.setattr(os, "unlink", unlink)
    with caplog.at_level(logging.WARNING, logger="torchfits._table.write"):
        torchfits.table.insert_column(path, "b", np.arange(3, dtype=np.int16))
    monkeypatch.undo()
    for leftover in refused:
        os.unlink(leftover)
    assert torchfits.table.read(path).column_names == ["a", "b"]
    assert refused
    assert any("could not remove temp file" in r.message for r in caplog.records)
