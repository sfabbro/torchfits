"""Arrow columns of categories, runs and views are written as their values."""

from __future__ import annotations

import pytest

from torchfits import table

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

TEXTS = pa.array(["a very long name of a color", "green", None, "red", "green"])
NUMBERS = pa.array([5, 7, None, 5, 9], pa.int32())
FLOATS = pa.array([5.5, 7, None, 5.5, 9], pa.float32())
BYTES = pa.array([b"ab", b"cd", None, b"ab", b"ef"])


def categories(values):
    """The same as a dictionary that has another order."""
    known = list(dict.fromkeys(reversed(values.to_pylist())))
    known.remove(None)
    places = [None if v is None else known.index(v) for v in values.to_pylist()]
    return pa.DictionaryArray.from_arrays(
        pa.array(places, pa.int8()), pa.array(known, values.type)
    )


def runs(values):
    ends = pa.array(range(1, len(values) + 1), pa.int32())
    return pa.RunEndEncodedArray.from_arrays(ends, values)


CASES = {
    "texts": (categories(TEXTS), TEXTS),
    "integers": (categories(NUMBERS), NUMBERS),
    "floats": (categories(FLOATS), FLOATS),
    "two dictionaries": (
        pa.chunked_array([categories(TEXTS[:3]), categories(TEXTS)]),
        pa.chunked_array([TEXTS[:3], TEXTS]),
    ),
    "a slice": (categories(TEXTS)[1:4], TEXTS[1:4]),
    "lists": (
        pa.ListArray.from_arrays([0, 2, 4, 5], categories(FLOATS)),
        pa.ListArray.from_arrays([0, 2, 4, 5], FLOATS),
    ),
    "runs of texts": (runs(TEXTS), TEXTS),
    "runs of integers": (runs(NUMBERS), NUMBERS),
    "views": (TEXTS.cast(pa.string_view()), TEXTS),
    "bytes of one length": (BYTES.cast(pa.binary(2)), BYTES),
}


def by_write(path, column, start):
    table.write(path, pa.table({"x": column}))


def by_writer(path, column, start):
    with table.writer(path) as writer:
        for batch in pa.table({"x": column}).to_batches():
            writer.write(batch)


def by_writer_of_a_dict(path, column, start):
    with table.writer(path) as writer:
        writer.write({"x": column})


def by_append(path, column, start):
    table.write(path, {"x": start})
    table.append_rows(path, pa.table({"x": column}), hdu=1)


def by_insert_rows(path, column, start):
    table.write(path, {"x": start})
    table.insert_rows(path, {"x": column}, row=0, hdu=1)


def by_new_column(path, column, start):
    table.write(path, {"y": list(range(len(column)))})
    table.insert_column(path, "x", column, hdu=1)


WAYS = [
    by_write,
    by_writer,
    by_writer_of_a_dict,
    by_append,
    by_insert_rows,
    by_new_column,
]


def outcome(way, path, column, start):
    """The bytes of the file, or the kind of error."""
    try:
        way(path, column, start)
    except (ValueError, TypeError, RuntimeError) as exc:
        return type(exc)
    return path.read_bytes()


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("case", CASES)
def test_as_the_values_themselves(tmp_path, way, case):
    column, values = CASES[case]
    start = pa.concat_arrays(getattr(values, "chunks", [values])).drop_null()
    expected = outcome(way, tmp_path / "plain.fits", values, start)
    assert outcome(way, tmp_path / "other.fits", column, start) == expected
    if way in (by_write, by_writer) or "text" in case:
        assert isinstance(expected, bytes)


def test_a_missing_category_is_blank(tmp_path):
    """It was written as the last category: an unknown object as a galaxy."""
    path = tmp_path / "stars.fits"
    kinds = pa.array(["STAR", None, "GALAXY"]).dictionary_encode()
    table.write(path, pa.table({"kind": kinds, "n": categories(NUMBERS)[1:4]}))
    found = table.read(path)
    assert found["kind"].to_pylist() == ["STAR", "", "GALAXY"]
    np.testing.assert_array_equal(found["n"].to_numpy(), [7, np.nan, 5])
