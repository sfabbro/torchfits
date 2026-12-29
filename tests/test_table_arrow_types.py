"""Columns of Arrow in other types than those of FITS: categories, runs and views of
values are written as the values themselves, with their nulls, and the others are refused.
A missing category was written as the last one that there is."""

from __future__ import annotations

import datetime
import decimal
from pathlib import Path

import pytest

import torchfits
from torchfits import table

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

TEXTS = pa.array(["a very long name of a color", "green", None, "red", "green"])
NUMBERS = pa.array([5, 7, None, 5, 9], pa.int32())
FLOATS = pa.array([5.5, 7, None, 5.5, 9], pa.float32())
BOOLEANS = pa.array([True, False, None, True, False])
BYTES = pa.array([b"ab", b"cd", None, b"ab", b"ef"])


def categories(values):
    """The same with a dictionary that has another order, and a null of its own."""
    known = list(dict.fromkeys(reversed(values.to_pylist())))
    places = [None if v is None else known.index(v) for v in values.to_pylist()]
    return pa.DictionaryArray.from_arrays(
        pa.array(places, pa.int8()), pa.array(known, values.type)
    )


def runs(values):
    ends = pa.array(range(1, len(values) + 1), pa.int32())
    return pa.RunEndEncodedArray.from_arrays(ends, values)


def in_pairs(values):
    """Cells of two values, the second one of which is missing in the third row."""
    pairs = pa.concat_arrays([values.slice(i, 1) for i in (0, 1, 1, 3, 3, 2)])
    return pa.FixedSizeListArray.from_arrays(pairs, 2)


CASES = {
    "categories of texts": (categories(TEXTS), TEXTS),
    "categories of integers": (categories(NUMBERS), NUMBERS),
    "categories of floats": (categories(FLOATS), FLOATS),
    "categories of booleans": (categories(BOOLEANS), BOOLEANS),
    "two dictionaries": (
        pa.chunked_array([categories(TEXTS[:3]), categories(TEXTS[3:])]),
        pa.chunked_array([TEXTS[:3], TEXTS[3:]]),
    ),
    "a sliced dictionary": (categories(TEXTS)[1:4], TEXTS[1:4]),
    "runs of texts": (runs(TEXTS), TEXTS),
    "runs of integers": (runs(NUMBERS), NUMBERS),
    "views of texts": (TEXTS.cast(pa.string_view()), TEXTS),
    "views of bytes": (BYTES.cast(pa.binary_view()), BYTES),
    "bytes of one length": (BYTES.cast(pa.binary(2)), BYTES),
    "pairs of categories": (in_pairs(categories(TEXTS)), in_pairs(TEXTS)),
    "lists of categories": (
        pa.ListArray.from_arrays([0, 2, 4, 5], categories(FLOATS)),
        pa.ListArray.from_arrays([0, 2, 4, 5], FLOATS),
    ),
    "views of lists": (
        pa.array([[1, 2], [], [3]], pa.list_view(pa.int64())),
        pa.array([[1, 2], [], [3]], pa.list_(pa.int64())),
    ),
}


def by_write(path: Path, column, start):
    table.write(path, pa.table({"x": column}))


def by_write_of_a_dict(path: Path, column, start):
    torchfits.write(path, {"x": column})


def by_writer(path: Path, column, start):
    with table.writer(path) as writer:
        for batch in pa.table({"x": column}).to_batches():
            writer.write(batch)


def by_writer_of_a_dict(path: Path, column, start):
    with table.writer(path) as writer:
        writer.write({"x": column})


def by_append(path: Path, column, start):
    table.write(path, {"x": start})
    table.append_rows(path, pa.table({"x": column}), hdu=1)


def by_append_of_a_dict(path: Path, column, start):
    table.write(path, {"x": start})
    table.append_rows(path, {"x": column}, hdu=1)


def by_insert_rows(path: Path, column, start):
    table.write(path, {"x": start})
    table.insert_rows(path, {"x": column}, row=0, hdu=1)


def by_update(path: Path, column, start):
    table.write(path, {"x": start})
    table.update_rows(path, {"x": column}, row_slice=(0, len(column)), hdu=1)


def by_new_column(path: Path, column, start):
    table.write(path, {"y": list(range(len(column)))})
    table.insert_column(path, "x", column, hdu=1)


def by_replaced_column(path: Path, column, start):
    table.write(path, {"x": start})
    table.replace_column(path, "x", column, hdu=1)


WAYS = [
    by_write,
    by_write_of_a_dict,
    by_writer,
    by_writer_of_a_dict,
    by_append,
    by_append_of_a_dict,
    by_insert_rows,
    by_update,
    by_new_column,
    by_replaced_column,
]


def outcome(way, path: Path, column, start):
    """The bytes of the file, or the error."""
    try:
        way(path, column, start)
    except (ValueError, TypeError, RuntimeError) as exc:
        return type(exc)
    return path.read_bytes()


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("case", CASES)
def test_as_the_values_themselves(tmp_path, way, case):
    column, values = CASES[case]
    start = pa.concat_arrays(getattr(values, "chunks", [values]))
    start = start.drop_null() if len(start) > 3 else start
    if way is by_update:
        start = pa.concat_arrays([start, start, start])
    if way is by_replaced_column:
        start = pa.concat_arrays([start, start, start])[: len(values)]
    expected = outcome(way, tmp_path / "plain.fits", values, start)
    assert outcome(way, tmp_path / "other.fits", column, start) == expected
    if way in (by_write, by_writer) or "text" in case:
        assert isinstance(expected, bytes)


def test_a_missing_category_is_blank(tmp_path):
    path = tmp_path / "stars.fits"
    table.write(path, pa.table({"color": categories(TEXTS)}))
    found = table.read(path)["color"].to_pylist()
    assert found == ["a very long name of a color", "green", "", "red", "green"]
    table.write(path, pa.table({"n": categories(NUMBERS)}), overwrite=True)
    (missing,) = np.flatnonzero(np.isnan(table.read(path)["n"].to_numpy()))
    assert missing == 2


def test_frames(tmp_path):
    pd = pytest.importorskip("pandas")
    path = tmp_path / "stars.fits"
    of_arrow = pd.Series(categories(TEXTS), dtype=pd.ArrowDtype(categories(TEXTS).type))
    of_pandas = pd.Series(pd.Categorical(TEXTS.to_pylist()))
    for series in (of_arrow, of_pandas):
        table.write(path, pd.DataFrame({"color": series}), overwrite=True)
        found = table.read(path)["color"].to_pylist()
        assert found == [text or "" for text in TEXTS.to_pylist()]


NOW = datetime.datetime(2026, 12, 29, 4, 5, 6)
OTHERS = {
    "timestamp": pa.array([NOW, None]),
    "date32": pa.array([NOW.date(), None]),
    "time64": pa.array([NOW.time(), None]),
    "duration": pa.array([1, None], pa.duration("s")),
    "decimal128": pa.array([decimal.Decimal("1.25"), None]),
    "halffloat": pa.array([1.5, None], pa.float16()),
    "map": pa.array([[("a", 1)], None], pa.map_(pa.string(), pa.int32())),
    "struct": pa.array([{"a": 1}, None]),
    "list<": pa.array([[NOW], None]),
    "dictionary": pa.array([NOW, None]).dictionary_encode(),
}


@pytest.mark.parametrize("beside", [[1, 2], [1, None], ["a", None], [[1], [1, 2]]])
@pytest.mark.parametrize("name", OTHERS)
def test_other_types_are_refused(tmp_path, name, beside):
    """Some of them had errors about buffers, beside a column with nulls, and a map
    became the text ``a1``."""
    path = tmp_path / "new.fits"
    columns = pa.table({"n": pa.array(beside), "x": OTHERS[name]})
    message = f"cannot write column 'x2?' of the type {name}.*convert dates"
    for way in (table.write, _by_batches):
        with pytest.raises(ValueError, match=message):
            way(path, columns)
        assert not path.exists()
    table.write(path, pa.table({"n": pa.array(beside), "x": pa.array([1.0, 2.0])}))
    before = path.read_bytes()
    with pytest.raises(ValueError, match=message):
        table.append_rows(path, columns, hdu=1)
    with pytest.raises(ValueError, match=message):
        table.insert_column(path, "x2", columns["x"], hdu=1)
    assert path.read_bytes() == before


def _by_batches(path, columns):
    with table.writer(path) as writer:
        writer.write(columns)


@pytest.mark.parametrize("dtype", ["M8[D]", "m8[s]", "f2"])
@pytest.mark.parametrize("beside", [[1, 2], pa.array([1, None]), [True, None]])
def test_dates_of_numpy_are_refused(tmp_path, dtype, beside):
    path = tmp_path / "new.fits"
    columns = {"n": beside, "x": np.array([1, 2]).astype(dtype)}
    with pytest.raises((ValueError, RuntimeError), match=np.dtype(dtype).name[:8]):
        table.write(path, columns)
    assert not path.exists()
