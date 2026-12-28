"""Tables as pyarrow gets them, compared with the values that a slow reader finds, and other things that become columns
of texts and numbers: lists of Python, cells of bytes, and conditions that nobody can answer."""

import re

import numpy as np
import pytest

from test_tables import REPEATS, any_choice, any_table, table
from torchfits import _native

pa = pytest.importorskip("pyarrow")
torch = pytest.importorskip("torch")


def as_list(values, is_missing):
    """The rows as Python has them, with None for what is missing."""
    values, is_missing = values.tolist(), is_missing.tolist()
    if is_missing and isinstance(is_missing[0], list):
        return [[None if gone else x for x, gone in zip(*row)] for row in zip(values, is_missing)]
    return [None if gone else x for x, gone in zip(values, is_missing)]


def shown(cell, strip):
    """What a cell of text shows: everything before the first zero, without the blanks at the end."""
    text = bytes(cell).split(b"\0")[0]
    return text.rstrip(b" ") if strip else text


def test_random_tables_become_arrow(tmp_path):
    for seed in range(300):
        random = np.random.default_rng(seed)
        rows = int(random.choice([1, 2, 9, 40]))
        made, columns, expected = any_table(random, tmp_path / "a.fits", "LXBAIJKED", repeats=REPEATS[1:], rows=rows)
        for (how, chosen), sees_missing in zip(any_choice(random, rows), (True, False, True)):
            encoding = [None, "ascii", "utf-8", "latin-1"][random.integers(4)]
            strip = bool(random.random() < 0.5)
            found = pa.record_batch(made.read_arrow(**how, nulls=sees_missing, encoding=encoding, strip=strip))
            found.validate(full=True)
            for name, form, cards in columns:
                values, is_missing = (part[chosen] for part in expected[name])
                # NaN in a column of floating-point numbers is a value like any other.
                has_missing = sees_missing and "TNULL" in cards and form[-1] not in "ED"
                right = as_list(values, is_missing & has_missing)
                if form.endswith("A"):
                    right = [shown(cell, strip).decode() if encoding else bytes(cell) for cell in values]
                same = found[name].to_pylist()
                # The sign of a zero can get lost when it is scaled, and Python takes no NaN for another one.
                same, right = (re.sub(r"-0\.0\b", "0.0", repr(values)) for values in (same, right))
                assert same == right, (seed, how, name, form, cards, encoding, strip, sees_missing)


def test_letters_that_are_not_ascii(tmp_path):
    """They are text in some encodings, and otherwise the column stays bytes, as a whole."""
    cells = {"latin-1": ["Köln", "a b"], "utf-8": ["Köln", "a"], "ascii": ["Koln", "a"]}
    for written, texts in cells.items():
        rows = [text.encode(written).ljust(6, b"\0") for text in texts]
        made = table(tmp_path / "a.fits", [("A", "6A", {})], rows)
        as_bytes = np.frombuffer(b"".join(rows), "u1").reshape(-1, 6)
        for asked in ("ascii", "utf-8", "latin-1"):
            found = pa.record_batch(made.read_arrow(encoding=asked)).column("A").to_pylist()
            again = pa.record_batch(_native.decode_text(torch.from_numpy(as_bytes.copy()), asked)).column(0).to_pylist()
            try:
                right = [row.rstrip(b"\0").decode(asked) for row in rows]
            except UnicodeDecodeError:
                right = rows
            assert found == again == right, (written, asked)
    with pytest.raises(ValueError, match="unknown encoding 'utf-16'"):
        made.read_arrow(encoding="utf-16")
    with pytest.raises(TypeError, match="text has to be bytes"):
        _native.decode_text(np.zeros((2, 2)), "ascii")
    with pytest.raises(ValueError, match="text has two axes"):
        _native.decode_text(np.zeros(2, "u1"), "ascii")
    made = table(tmp_path / "a.fits", [("A", "2C", {})], [bytes(16)])
    with pytest.raises(NotImplementedError, match="column A has complex64, and Arrow has no such type"):
        made.read_arrow()


def test_a_table_says_what_it_is(tmp_path):
    path = tmp_path / "a.fits"
    made = table(path, [("A", "1J", {}), ("B", "2D", {})], [bytes(20)] * 3)
    assert (made.columns, made.num_rows, made.row_bytes, made.closed) == (["A", "B"], 3, 20, False)
    assert made.header_text() == _native.read_header_string(str(path), 1)
    with pytest.raises(ValueError, match="rows cannot be combined with a window"):
        made.read(start=1, rows=[0])
    for rows in ([3], [-1], np.array([0, 3])):
        with pytest.raises(ValueError, match="there is no row (3|-1)"):
            made.read(rows=rows)
    with pytest.raises(ValueError, match="Column not found: C. Available columns: A, B"):
        made.read(["C"])
    for rows in ([2, 0], np.array([2, 0], "i4"), torch.tensor([2, 0]), (2, 0), np.array([2, 0], ">i8")):
        assert len(made.read(rows=rows)["A"]) == 2
    made.close()
    assert made.closed
    with pytest.raises((RuntimeError, ValueError), match="the table is closed"):
        made.read()


def test_conditions_that_nobody_can_answer(tmp_path):
    given = {"n": np.arange(3), "t": np.full((3, 2), 65, "u1"), "v": np.zeros((3, 2)), "s": np.arange(3, dtype=">i4")}
    cases = [
        (("cmp", "n", "~", 1), "Unsupported where operator '~'"),
        (("like", "n", 1), "Invalid where AST"),
        ((), "Invalid where AST"),
        ((1, "n"), "Invalid where AST"),
        (("cmp", "n", "<"), "Invalid where AST"),
        (("in", "n", (1, 2)), "Invalid where AST"),
        (("not", ()), "Invalid where AST"),
        (("and", ("cmp", "n", "<", 2)), "Invalid where AST"),
        (("or", ("cmp", "n", "<", 2), "n > 5"), "Invalid where AST"),
        (("cmp", "n", "==", [1]), r"where compares with numbers and text, and not with \[1\]"),
        (("cmp", "n", "<", None), "where cannot compare numeric column 'n' with NULL using '<'; use 'n IS NULL'"),
        (("cmp", "n", "==", None), "where cannot compare numeric column 'n' with NULL using '=='; use 'n IS NULL'"),
        (("cmp", "t", "<", None), "where comparisons with null only support == and !="),
        (("between", "n", None, 5, False), "where BETWEEN does not support NULL bounds"),
        (("cmp", "v", "==", 1), "where does not support fixed-size vector column 'v'"),
        (("cmp", "s", "==", 1), "column 's' is in another byte order"),
        (("and", ("cmp", "n", "==", 1), ("cmp", "other", "==", 1)), "column 'other' has another number of rows"),
        (("cmp", "z", "==", 1), "Column not found: z"),
    ]
    given["other"] = np.arange(4)
    for test, why in cases:
        with pytest.raises((TypeError, ValueError), match=why):
            _native.matching_rows(given, test)
    # A gap between the values makes no difference.
    gaps = {"n": np.arange(6)[::2], "t": np.full((3, 4), 65, "u1")[:, ::2]}
    assert _native.matching_rows(gaps, ("cmp", "n", ">", 1)).tolist() == [1, 2]
    assert _native.matching_rows(gaps, ("cmp", "t", "==", "AA")).tolist() == [0, 1, 2]
    assert _native.matching_rows(gaps, ("cmp", "t", "==", None)).tolist() == []
    assert _native.matching_rows(gaps, ("cmp", "t", "!=", None)).tolist() == [0, 1, 2]


def test_lists_become_arrays():
    """A list gives an array only if all of its elements have the same type and fit it. Otherwise it is left to
    others."""
    for good in ([1.5, -0.0, float("inf")], [1, -5, 2**63 - 1, -(2**63)], [True, False]):
        found = _native.numbers_of_list(good, "numpy")
        assert found.tolist() == good and found.dtype == np.array(good).dtype
        assert _native.numbers_of_list(good, "torch").tolist() == good
    for other in ([], [1, 2.0], [1.0, 2], [True, 1], [1, True], [2**63], ["a"], [None], [np.float64(1)], [[1]]):
        assert _native.numbers_of_list(other, "numpy") is None, other


def test_texts_become_rows_of_the_same_size():
    texts = ["ab", "", "cde", "~ "]
    right = np.array(texts, "S3").view("u1").reshape(4, 3)
    assert np.array_equal(_native.pad_texts(texts), right)
    assert np.array_equal(_native.pad_texts(tuple(texts)), right)
    array = pa.array(texts)
    for kind, count in ((pa.string(), "i4"), (pa.large_string(), "i8")):
        _, offsets, data = array.cast(kind).buffers()
        offsets, data = np.frombuffer(offsets, count)[:5], np.frombuffer(data, "u1")
        assert np.array_equal(_native.pad_arrow_texts(offsets, data), right)
        # A part of an array begins later.
        assert np.array_equal(_native.pad_arrow_texts(offsets[2:], data), right[2:])
    for other in (
        [],
        ["", ""],
        ["a", 5],
        ["a", None],
        ["a", b"b"],
        ["é"],
        ["a\n"],
        ["a\0"],
        ["\udc80"],
        "ab",
        {"a"},
        None,
    ):
        assert _native.pad_texts(other) is None, other
    data = np.frombuffer(b"abc", "u1")
    for wrong in ([0, 5], [2, 1], [-1, 2], [0]):
        assert _native.pad_arrow_texts(np.array(wrong, "i4"), data) is None, wrong
    assert _native.pad_arrow_texts(np.array([0, 1], "i2"), data) is None


def test_rows_of_tensors_become_one():
    """All values one after the other, and where each row begins and the last one ends."""
    random = np.random.default_rng(1)
    for kind in (torch.int16, torch.float64, torch.bool, torch.float16, torch.uint8):
        for sizes in ([3, 0, 2], [0, 0], [1], random.integers(0, 9000, 60).tolist()):
            rows = [torch.randint(0, 2, (size,)).to(kind) for size in sizes]
            rows = [row.repeat_interleave(2)[::2] if index % 3 == 0 else row for index, row in enumerate(rows)]
            found = _native.join_tensors(rows, "numpy")
            values, starts = found
            assert torch.equal(values, torch.cat(rows)) and values.dtype == kind
            assert starts.tolist() == np.cumsum([0, *sizes]).tolist()
    ones = torch.ones(2)
    for other in ([], [ones, ones.int()], [ones, None], [ones, torch.ones(2, 2)], [ones, [1.0]], [ones * 1j]):
        assert _native.join_tensors(other, "numpy") is None, other


def test_somebody_can_watch_an_image_being_compressed(tmp_path):
    """The slot counts the tiles of this thread, and only as long as the thread has it."""
    slot = _native.ProgressSlot()
    pixels = np.arange(120, dtype="i2").reshape(12, 10)
    hdu = {"data": pixels, "_compression": {"tile_dims": [10, 3]}}

    def write(name):
        _native.write_file(str(tmp_path / name), [hdu], algorithm="RICE_1")

    write("a.fits")
    assert slot.counters() == (0, 0)
    _native.set_progress_slot(slot)
    try:
        write("b.fits")
        assert slot.counters() == (4, 4)
        write("c.fits")
        assert slot.counters() == (8, 8)
    finally:
        _native.set_progress_slot(None)
    write("d.fits")
    assert slot.counters() == (8, 8)
