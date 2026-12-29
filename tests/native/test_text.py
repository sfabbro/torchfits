"""Rows as text: CSV as pyarrow writes it, and the rows of a VOTable."""

import errno
import io
import os

import pytest
import torch

from torchfits import _native

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
csv = pytest.importorskip("pyarrow.csv")


def reals(dtype, rows=30_000):
    """Bits that somebody has thrown, and numbers where the way to write them changes."""
    rng = np.random.default_rng(3)
    some = np.frombuffer(rng.bytes(rows * np.dtype(dtype).itemsize), dtype).copy()
    edges = [m * 10.0**e for e in range(-9, 18) for m in (1, 1.5, 9.999999, -1.2345678901234567)]
    with np.errstate(over="ignore"):
        some[: len(edges)] = edges
    some[-5:] = [0.0, -0.0, np.nan, np.inf, -np.inf]
    return some


def written(path, rows, delimiter=","):
    path.unlink(missing_ok=True)
    assert _native.append_csv(path, rows.slice(0, 0), delimiter=delimiter, names=True)
    half = rows.num_rows // 2
    for part in (rows.slice(0, half), rows.slice(half)):
        assert _native.append_csv(path, part, delimiter=delimiter)
    return path.read_bytes()


def of_pyarrow(rows, delimiter=","):
    out = io.BytesIO()
    csv.write_csv(rows, out, csv.WriteOptions(delimiter=delimiter))
    return out.getvalue()


@pytest.mark.parametrize("dtype", ["f2", "f4", "f8"])
def test_reals_as_pyarrow_writes_them(tmp_path, dtype):
    rows = pa.record_batch({"A": reals(dtype), "B": reals(dtype)[::-1].copy()})
    assert written(tmp_path / "a.csv", rows) == of_pyarrow(rows)


@pytest.mark.parametrize("dtype", ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8"])
def test_whole_numbers_as_pyarrow_writes_them(tmp_path, dtype):
    limits = np.iinfo(dtype)
    some = [limits.min, limits.max, 0, 1, 9, 10, 99, 100, 101] * 50
    rows = pa.record_batch({"A": pa.array(np.array(some, dtype), mask=np.arange(450) % 7 == 0)})
    assert written(tmp_path / "a.csv", rows, ";") == of_pyarrow(rows, ";")
    assert written(tmp_path / "a.csv", rows.slice(11, 101)) == of_pyarrow(rows.slice(11, 101))


@pytest.mark.parametrize("kind", ["string", "large_string", "binary", "large_binary", "bool_"])
def test_texts_and_truths_as_pyarrow_writes_them(tmp_path, kind):
    some = [True, False, None] if kind == "bool_" else ["", 'a "b"', "a,b", "é\n", None, '"']
    rows = pa.record_batch({'the "name"': pa.array(some * 40, getattr(pa, kind)())})
    assert written(tmp_path / "a.csv", rows) == of_pyarrow(rows)
    assert written(tmp_path / "a.csv", rows.slice(9, 70), "\t") == of_pyarrow(rows.slice(9, 70), "\t")


def test_what_csv_cannot_have(tmp_path):
    path = tmp_path / "a.csv"
    for unknown in (pa.array([[1]]), pa.array([1], pa.timestamp("s")), pa.array(["a"]).dictionary_encode()):
        assert not _native.append_csv(path, pa.record_batch({"A": [1], "B": unknown}), names=True)
    assert not _native.append_csv(path, pa.record_batch({}))
    assert not path.exists()
    with pytest.raises(UnicodeError):
        _native.append_csv(path, pa.record_batch({"A": [b"\xff"]}))
    for delimiter in ("", "ab", "é", '"', "\n", "\0"):
        with pytest.raises(ValueError):
            _native.append_csv(path, pa.record_batch({"A": [1]}), delimiter=delimiter)
    # Rows that are missing as a whole are no rows of a table.
    some_missing = pa.StructArray.from_arrays([pa.array([1, 2])], ["A"], mask=pa.array([True, False]))
    for no_rows in ([1], pa.array([1]), some_missing):
        with pytest.raises(TypeError):
            _native.append_csv(path, no_rows)
    with pytest.raises(FileNotFoundError):
        _native.append_csv(tmp_path / "none" / "a.csv", pa.record_batch({"A": [1]}))


class Rows:
    """Rows of the schema of one table and the data of another one."""

    def __init__(self, schema, data):
        self.answer = schema.__arrow_c_array__()[0], data.__arrow_c_array__()[1]

    def __arrow_c_array__(self, requested_schema=None):
        return self.answer


def test_rows_that_are_none():
    """Whatever an object gives in place of rows is an error, as far as somebody can see it."""
    numbers, texts, lists, two = (
        pa.record_batch(columns) for columns in ({"A": [1]}, {"A": ["a"]}, {"A": pa.array([[1]])}, {"A": [1], "B": [2]})
    )
    longer = pa.StructArray.from_arrays([pa.array([1, 2, 3])], ["A"])
    good, swapped, taken, no_tuple, no_capsules = (Rows(numbers, numbers) for _ in range(5))
    assert _native.votable_rows(good, [None]) == b"<TR><TD>1</TD></TR>\n"
    swapped.answer = swapped.answer[::-1]
    pa.RecordBatch._import_from_c_capsule(*taken.answer)
    no_tuple.answer, no_capsules.answer = list(good.answer), (1, 2)
    for rows, kind, text in (
        (swapped, ValueError, "incorrect name"),
        (taken, ValueError, "somebody has taken these rows already"),
        (no_tuple, TypeError, "tuple"),
        (no_capsules, ValueError, "invalid PyCapsule"),
        (object(), TypeError, "object has no rows for Arrow"),
        (pa.array([1]), TypeError, "this is one column, and no table"),
        (Rows(two, numbers), ValueError, "the columns do not fit to their names"),
        (Rows(numbers, two), ValueError, "the columns do not fit to their names"),
        (Rows(texts, numbers), ValueError, "a column has not what Arrow says that it has"),
        (Rows(lists, numbers), ValueError, "a column has not what Arrow says that it has"),
        (Rows(lists, texts), ValueError, "a column has not what Arrow says that it has"),
    ):
        for write in (_native.votable_rows, lambda rows, _: _native.append_csv("/dev/null", rows)):
            with pytest.raises(kind, match=text):
                write(rows, [None])
    # What nobody asks for does not matter.
    assert _native.votable_rows(longer.slice(1, 1), [None]) == b"<TR><TD>2</TD></TR>\n"


def cells(column, missing=None):
    """The cells of a column in a VOTable."""
    rows = _native.votable_rows(pa.record_batch({"A": column}), [missing]).decode()
    return [row.removeprefix("<TR>") for row in rows.split("</TR>\n")[:-1]]


def test_values_in_a_votable():
    assert cells(pa.array([1.5, None, np.nan, np.inf, -np.inf], pa.float32())) == [
        *("<TD>1.5</TD>", "<TD/>", "<TD>NaN</TD>", "<TD>+Inf</TD>", "<TD>-Inf</TD>"),
    ]
    assert cells(pa.array([True, False, None])) == ["<TD>T</TD>", "<TD>F</TD>", "<TD/>"]
    texts = pa.array(["", None, "<a & b>", "a\r\n\tb", "\x00é\ufffe\uffff\uffee"])
    assert cells(texts) == [
        *("<TD></TD>", "<TD/>", "<TD>&lt;a &amp; b&gt;</TD>", "<TD>a&#13;\n\tb</TD>"),
        "<TD>\ufffdé\ufffd\ufffd\uffee</TD>",
    ]


def test_lists_in_a_votable():
    lists = pa.array([[1, 2], [], None, [None, 3]], pa.list_(pa.int16()))
    assert cells(lists, "-9") == ["<TD>1 2</TD>", "<TD></TD>", "<TD/>", "<TD>-9 3</TD>"]
    assert cells(lists.slice(3), "-9") == ["<TD>-9 3</TD>"]
    with pytest.raises(ValueError, match="column 'A': a null array element"):
        cells(lists)
    pairs = pa.array([[[1, 2], [3, 4]], [[5, 6], None], None], pa.list_(pa.list_(pa.int32(), 2), 2))
    assert cells(pairs, "?") == ["<TD>1 2 3 4</TD>", "<TD>5 6 ? ?</TD>", "<TD>? ? ? ?</TD>"]
    single = pa.array([[1], None], pa.list_(pa.int32(), 1))
    assert cells(single) == ["<TD>1</TD>", "<TD/>"]


def test_lists_can_be_as_long_as_they_like_if_there_are_none():
    longest = 2**31 - 1
    kind = pa.list_(pa.list_(pa.list_(pa.float32(), 8), 2**30), 2**30)
    assert cells(pa.array([], kind)) == []
    assert cells(pa.array([], pa.list_(pa.list_(pa.list_(pa.int8(), longest), longest), longest))) == []


def test_what_a_votable_cannot_have():
    with pytest.raises(ValueError, match="18446744073709551615 does not fit"):
        cells(pa.array([1, 2**64 - 1], pa.uint64()))
    assert cells(pa.array([2**63 - 1], pa.uint64())) == ["<TD>9223372036854775807</TD>"]
    # Of several texts or lists of any length in a cell, nobody could tell where one ends.
    texts = [pa.list_(pa.string()), pa.list_(pa.string(), 2)]
    lists = [pa.list_(pa.list_(pa.int8())), pa.list_(pa.list_(pa.int8()), 2)]
    lists.append(pa.list_(lists[1]))
    for unknown in (
        pa.array([1], pa.timestamp("s")),
        *(pa.array([["a b", "c"]], kind) for kind in texts),
        *(pa.array([[[1], [2, 3]]], kind) for kind in lists[:2]),
        pa.array([[[[1], [2, 3]]]], lists[2]),
    ):
        with pytest.raises(NotImplementedError, match='"A"'):
            cells(unknown)
    with pytest.raises(ValueError, match="missing"):
        _native.votable_rows(pa.record_batch({"A": [1]}), [])


def test_rows_go_to_the_end_of_a_file(tmp_path):
    path = tmp_path / "a.vot"
    path.write_text("before\n")
    rows = pa.record_batch({"A": np.arange(100_000)})
    _native.append_votable_rows(path, rows, [None])
    assert path.read_bytes() == b"before\n" + _native.votable_rows(rows, [None])


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="this system has no file that is always full")
@pytest.mark.parametrize("rows", [1, 100_000])
@pytest.mark.parametrize("write", ["the names", "csv", "votable"])
def test_a_full_disk_is_an_error_with_the_name_of_the_file(write, rows):
    rows = pa.record_batch({"A": np.arange(rows)})
    with pytest.raises(OSError) as caught:
        if write == "votable":
            _native.append_votable_rows("/dev/full", rows, [None])
        else:
            _native.append_csv("/dev/full", rows, names=write != "csv")
    assert (caught.value.errno, str(caught.value.filename)) == (errno.ENOSPC, "/dev/full")


def test_rows_of_bytes_as_a_list_of_texts():
    cells = torch.tensor([list(b"ab \0 "), list(b" a\0b "), [0] * 5, list(b"abcde")], dtype=torch.uint8)
    assert _native.list_texts(cells) == ["ab", " a", "", "abcde"]
    assert _native.list_texts(cells[1:3], strip=False) == [" a", ""]
    # Two of the texts in these cells have two characters each, and the last one has one.
    assert _native.list_texts(cells, each=2) == ["ab", " a", "", "abcde"]
    several = torch.tensor([list(b"a\0b c"), list(b"\0xcd\0")], dtype=torch.uint8)
    assert _native.list_texts(several, each=2) == ["a b c", "  cd"]
    assert _native.list_texts(several, strip=False, each=2) == ["a b c", "  cd "]
    assert _native.list_texts(several, strip=False, each=5) == ["a", ""]
    assert _native.list_texts(cells[:0]) == []
    # The other bytes depend on the encoding, and texts without any have no rows here.
    cells[3, 4] = 200
    assert _native.list_texts(cells) is None
    assert _native.list_texts(cells[:, :0]) is None
    assert _native.list_texts(cells.to(torch.int16)) is None
