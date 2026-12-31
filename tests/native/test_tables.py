"""What tables hold, compared with slow and simple decoders that are written here."""

import itertools
import operator
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from torchfits import _native

pa = pytest.importorskip("pyarrow")
torch = pytest.importorskip("torch")

# The numbers of each format, as they are in a file.
NUMBERS = {"B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8", "C": ">c8", "M": ">c16"}
# With this TZERO, they have a sign where they had none, or none where they had one.
SHIFTS = {"B": -(2.0**7), "I": 2.0**15, "J": 2.0**31, "K": 2.0**63}
SHIFTED = {"B": "i1", "I": "u2", "J": "u4", "K": "u8"}


def card(name, value):
    if isinstance(value, bool):
        text = f"{'T' if value else 'F':>20}"
    elif isinstance(value, str):
        text = f"'{value:8}'"
    else:
        text = f"{value!r:>20}".upper()
    return f"{name:8}= {text}".ljust(80)


def block(data, gap=b"\0"):
    return data + gap * (-len(data) % 2880)


def table(path, columns, rows, heap=b"", *, kind="BINTABLE", row_bytes=None, count=None):
    """A file with a table, opened. A column is a name or None, a format, and the values of cards such as TNULL."""
    cards = [("XTENSION", kind), ("BITPIX", 8), ("NAXIS", 2)]
    cards += [("NAXIS1", len(rows[0]) if row_bytes is None else row_bytes)]
    cards += [("NAXIS2", len(rows) if count is None else count)]
    cards += [("PCOUNT", len(heap)), ("GCOUNT", 1), ("TFIELDS", len(columns))]
    for i, (name, form, more) in enumerate(columns, 1):
        cards += [] if name is None else [(f"TTYPE{i}", name)]
        cards += [(f"TFORM{i}", form), *((f"{key}{i}", value) for key, value in more.items())]
    primary = [("SIMPLE", True), ("BITPIX", 8), ("NAXIS", 0)]
    headers = ("".join(card(*one) for one in some) + "END" for some in (primary, cards))
    primary, header = (block(text.encode(), b" ") for text in headers)
    path.write_bytes(primary + header + block(b"".join(rows) + heap))
    return _native.Table(str(path))


def cut(array):
    """The bytes of each row."""
    return [row.tobytes() for row in array.reshape(len(array), -1)]


def same(found, expected):
    """The same bits, but every NaN is like any other."""
    found, expected = np.asarray(found), np.asarray(expected)
    if (found.shape, found.dtype) != (expected.shape, expected.dtype):
        return False
    if found.dtype.kind == "c":
        found, expected = (x.reshape(-1).view(x.real.dtype) for x in (found, expected))
    return np.array_equal(found, expected, equal_nan=found.dtype.kind == "f")


@pytest.mark.parametrize("letter", ["P", "Q"])
def test_arrays_without_any_bytes_in_the_rows_are_empty(tmp_path, letter):
    descriptors = np.array([[1, 4], [2, 0], [1, 8]], ">i4")
    heap = np.arange(3, dtype=">i4").tobytes()
    columns = [("A", f"0{letter}J(0)", {}), ("B", "PJ(2)", {}), ("C", f"0{letter}E", {}), ("D", f"0{letter}X", {})]
    for chosen in ([0, 1], [1, 2], [0, 1, 2, 3], [0], [2, 3]):
        rows = [row.tobytes() if 1 in chosen else b"" for row in descriptors]
        made = table(tmp_path / "a.fits", [columns[i] for i in chosen], rows, heap)
        names = [columns[i][0] for i in chosen]
        for how, count in (({}, 3), ({"rows": [2, 0]}, 2), ({"start": 1, "stop": 1}, 0)):
            found = made.read(**how)
            assert list(found) == names
            for name in set(names) - {"B"}:
                values, places = found[name]
                assert (values.tolist(), places.tolist()) == ([], [0] * (count + 1))
        arrow = pa.record_batch(made.read_arrow()).to_pydict()
        for name in names:
            assert arrow[name] == ([[1], [0, 1], [2]] if name == "B" else [[], [], []])


def test_integers_with_64_bits_keep_all_digits(tmp_path):
    random = np.random.default_rng(3)
    stored = random.integers(-(2**63), 2**63 - 1, 200, endpoint=True)
    stored[:4] = [2**62 + 1, 2**62 + 2, -(2**63), 7]
    rows = cut(stored.astype(">i8"))
    for scale, zero, null in itertools.product((None, 1.0), (None, 0.0, 2.0**63), (None, 7, int(stored[9]))):
        cards = {"TSCAL": scale, "TZERO": zero, "TNULL": null}
        cards = {key: value for key, value in cards.items() if value is not None}
        made = table(tmp_path / "a.fits", [("ID", "K", cards)], rows)
        offset = 2**63 if zero else 0
        expected = [int(number) + offset for number in stored]
        assert made.read()["ID"].tolist() == expected, cards
        with_nulls = [None if number == null else value for number, value in zip(stored.tolist(), expected)]
        assert pa.record_batch(made.read_arrow())["ID"].to_pylist() == with_nulls
        for row in (0, 1, 2, 3, 9):
            found = made.find(("cmp", "ID", "==", expected[row])).tolist()
            assert found == ([] if stored[row] == null else [row]), cards
    # A scale that changes nothing makes no floating point numbers of the others either.
    for letter in "BIJ":
        cards = {"TSCAL": 1.0, "TZERO": 0.0, "TNULL": 7}
        stored = np.array([5, 7], NUMBERS[letter])
        made = table(tmp_path / "a.fits", [("A", letter, cards)], cut(stored))
        assert same(made.read()["A"], stored.astype(stored.dtype.newbyteorder("=")))
        assert pa.record_batch(made.read_arrow())["A"].to_pylist() == [5, None]


@pytest.mark.parametrize(
    ("written", "read"),
    [
        (["A", None, "B"], ["A", "COL2", "B"]),
        ([None, "COL1"], ["COL1_1", "COL1"]),
        (["", "COL1", "COL1_1"], ["COL1_2", "COL1", "COL1_1"]),
        (["COL2", None], ["COL2", "COL2_1"]),
        (["A", "A", "COL2"], ["A", "COL2_1", "COL2"]),
        (["COL3", "COL3", "COL3", "a"], ["COL3", "COL2", "COL3_1", "a"]),
    ],
)
def test_a_name_in_the_file_leads_to_its_own_column(tmp_path, written, read):
    row = np.arange(len(written), dtype=">i2").tobytes()
    made = table(tmp_path / "a.fits", [(name, "I", {}) for name in written], [row])
    assert made.columns == read
    assert {name: values.tolist() for name, values in made.read().items()} == {name: [i] for i, name in enumerate(read)}
    for i, name in enumerate(read):
        assert made.find(("cmp", name, "==", i)).tolist() == [0]


def test_the_last_of_two_formats_counts_everywhere(tmp_path):
    path = tmp_path / "a.fits"
    table(path, [("A", "1J", {"TFORM": "2I"})], cut(np.array([1, 2], ">i4")))
    assert _native.Table(str(path)).read()["A"].tolist() == [[0, 1], [0, 2]]
    with _native.FitsFile(str(path)) as file:
        assert file.table_info(1) == {"nrows": 2, "colnames": ["A"], "tforms": ["2I"]}


def test_conditions_with_very_many_parts(tmp_path):
    count = 100_000
    made = table(tmp_path / "a.fits", [("A", "J", {})], cut(np.arange(50, dtype=">i4")))
    parts = [("cmp", "A", "==", 2 * i) for i in range(count)]
    to_the_left, to_the_right, turned = parts[0], parts[0], parts[0]
    for part in parts[1:]:
        to_the_left, to_the_right, turned = ("or", to_the_left, part), ("or", part, to_the_right), ("not", turned)
    even = list(range(0, 50, 2))
    tests = [(to_the_left, even), (to_the_right, even), (turned, list(range(1, 50)))]
    in_memory = {"A": torch.arange(50)}
    found = []

    def work():
        for test, _ in tests:
            found.append(made.find(test).tolist())
            found.append(made.read(where=test)["A"].tolist())
            found.append(_native.matching_rows(in_memory, test).tolist())

    before = threading.stack_size(256 << 10)
    thread = threading.Thread(target=work)
    threading.stack_size(before)
    thread.start()
    thread.join()
    work()
    assert found == [rows for _, rows in tests for _ in range(3)] * 2


def test_conditions_on_tensors_of_every_type():
    kinds = [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.uint8, torch.int8]
    kinds += [torch.int16, torch.uint16, torch.int32, torch.uint32, torch.int64, torch.uint64]
    for kind in kinds:
        numbers = torch.arange(40_000).remainder(120).to(kind)
        is_real = kind.is_floating_point
        if is_real:
            numbers[5::7] = torch.nan
        values = numbers.double()
        for test, holds in (
            (("cmp", "A", ">", 7), values > 7),
            (("cmp", "A", "!=", 7.0), (values != 7) & ~values.isnan()),
            (("not", ("cmp", "A", "<=", 7.5)), values > 7.5),
            (("between", "A", 3, 9, False), (values >= 3) & (values <= 9)),
            (("in", "A", [2, 90.0, 0.5], False), (values == 2) | (values == 90)),
            (("isnull", "A", True), ~values.isnan()),
        ):
            found = _native.matching_rows({"A": numbers}, test)
            assert torch.equal(found, holds.nonzero()[:, 0]), (kind, test)
    truths = torch.tensor([True, False, True])
    assert _native.matching_rows({"A": truths}, ("cmp", "A", "==", False)).tolist() == [1]
    for kind in (torch.complex64, torch.complex128):
        for test in (("cmp", "A", ">", 1), ("isnull", "A", False), ("not", ("in", "A", [1], False))):
            with pytest.raises(ValueError, match="does not support complex column 'A'"):
                _native.matching_rows({"A": torch.ones(3, dtype=kind)}, test)


def test_a_text_where_a_number_should_be(tmp_path):
    def read(**cards):
        return table(tmp_path / "a.fits", [("A", "J", cards)], cut(np.array([1, 5], ">i4"))).read()["A"]

    # An empty text says nothing, as for CFITSIO and Astropy. It is not the number 0.
    for cards in ({"TSCAL": ""}, {"TZERO": ""}, {"TSCAL": "", "TZERO": "", "TNULL": 5}):
        assert same(read(**cards), np.array([1, 5], "i4")), cards
    assert same(read(TSCAL="", TZERO=0.5), np.array([1.5, 5.5]))
    # A number in quotes is one.
    assert same(read(TSCAL="2", TZERO="1D1"), np.array([12.0, 20.0]))
    for cards in ({"TSCAL": "junk"}, {"TZERO": "2x"}):
        with pytest.raises(ValueError, match="is not a number"):
            read(**cards)
    made = table(tmp_path / "a.fits", [("A", "J", {"TNULL": ""}), ("B", "J", {"TNULL": "0"})], [bytes(8)])
    assert pa.record_batch(made.read_arrow()).to_pydict() == {"A": [0], "B": [None]}


def test_numbers_that_a_column_cannot_hold(tmp_path):
    """None of its values is equal to them, but each is smaller or larger. All others become the closest one it has."""
    exact = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
    exact |= {"==": operator.eq, "!=": operator.ne}
    largest = {torch.float32: 3.4028234663852886e38, torch.bfloat16: 3.3895313892515355e38, torch.float16: 65504.0}
    for kind, most in largest.items():
        smallest = 2.0**-24 if kind is torch.float16 else torch.finfo(kind).smallest_normal
        numbers = torch.tensor([np.nan, 0.0, smallest, 0.1, 2.5, most, np.inf], dtype=kind)
        numbers = torch.cat([numbers, -numbers])
        values = numbers.tolist()
        beyond = [1.0001 * 2 ** (16 if kind is torch.float16 else 128), 1e39, 1e300, 1e-46, 1e-300]
        for number in [*beyond, *(-x for x in beyond), 0, 2.5, most, np.inf, -np.inf]:
            for sign, holds in exact.items():
                test = ("cmp", "A", sign, number)
                expected = [i for i, value in enumerate(values) if value == value and holds(value, number)]
                assert _native.matching_rows({"A": numbers}, test).tolist() == expected, (kind, test)
        found = _native.matching_rows({"A": numbers}, ("in", "A", [0.1, *beyond], False))
        assert found.tolist() == [3]
        # 65519.9 is still the largest one.
        near = most * (1 + (0.4999 if kind is not torch.float32 else 0.4) * torch.finfo(kind).eps / 2)
        assert _native.matching_rows({"A": numbers}, ("cmp", "A", "==", near)).tolist() == [5]
    made = table(tmp_path / "a.fits", [("A", "E", {})], cut(np.array([1, np.inf, -np.inf], ">f4")))
    assert [made.find(("cmp", "A", sign, 1e39)).tolist() for sign in ("==", ">", "<=")] == [[], [1], [0, 2]]


def test_blanks_at_the_end_of_a_text_do_not_count(tmp_path):
    made = table(tmp_path / "a.fits", [("A", "4A", {})], [b"ab  ", b"ab\0 ", b"abc ", b"    "])
    for text in ("ab", "ab ", "ab      "):
        assert made.find(("cmp", "A", "==", text)).tolist() == [0, 1]
        assert made.find(("in", "A", [text], False)).tolist() == [0, 1]
        assert made.find(("cmp", "A", ">", text)).tolist() == [2]
    assert made.find(("cmp", "A", "==", "ab  "), strip=False).tolist() == [0]
    assert made.find(("cmp", "A", "==", "ab"), strip=False).tolist() == [1]


def test_row_numbers_in_either_order_of_bytes(tmp_path):
    made = table(tmp_path / "a.fits", [("A", "I", {})], cut(np.arange(300, dtype=">i2")))
    for kind in ("<i8", ">i8", ">i4", "<u2"):
        rows = np.array([[299, 0], [7, 0], [256, 0]], kind)[:, 0]
        assert made.read(rows=rows)["A"].tolist() == [299, 7, 256]
        assert made.find(("cmp", "A", ">", 9), rows=rows).tolist() == [299, 256]


def test_scales_are_rounded_once(tmp_path):
    """CFITSIO computes with 64 bits."""
    rows = [f"{text:>14}".encode() for text in ("1.100000E+00", "3.300000E+00", "-7.7")]
    made = table(tmp_path / "a.fits", [("A", "E14.6", {"TBCOL": 1, "TSCAL": 2.0})], rows, kind="TABLE")
    assert made.read()["A"].tolist() == [2.2, 6.6, -15.4]
    random = np.random.default_rng(1)
    for scale, zero, size in ((0.1, 5.0, 100), (1e40, 0.0, 1e-4)):
        numbers = (random.normal(size=4000) * size).astype("f4")
        cells = cut(numbers.astype(">f4").reshape(-1, 2))
        made = table(tmp_path / "a.fits", [("A", "C", {"TSCAL": scale, "TZERO": zero})], cells)
        found = made.read()["A"].numpy().view("f4")
        assert np.isfinite(found).all() and same(found, (numbers.astype("f8") * scale + zero).astype("f4"))


def run_alone(lines, *paths):
    """The lines that a process of its own prints, which has at most 3 GB of memory where the system can say so."""
    start = """
import sys
if sys.platform == "linux":
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
sys.path.append(sys.argv.pop(1))
from torchfits import _native
from most_memory import most
_native.set_library("numpy")

def outcome(work):
    try:
        return work()
    except (ValueError, RuntimeError) as error:
        return type(error).__name__
"""
    command = [sys.executable, "-c", start + lines, os.path.dirname(__file__), *map(str, paths)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def test_rows_without_any_bytes(tmp_path):
    """A header can say that there are 2^63 - 1 of them. Nobody waits for that, and it takes no memory for each row."""
    lines = """
for path in sys.argv[1:]:
    made = _native.Table(path)
    made.read(columns=[]), made.read(stop=3)
    test = ("cmp", "A", "!=", "x")
    print(made.num_rows, *map(outcome, (made.read, made.read_arrow, lambda: made.find(test))))
"""
    tables = [(tmp_path / f"{form}{count}", form, count) for form in ("0A", "0PJ") for count in (10**10, 2**63 - 1)]
    for path, form, count in tables:
        table(path, [("A", form, {})], [b""], count=count)
    expected = {"0A": "RuntimeError RuntimeError RuntimeError", "0PJ": "RuntimeError RuntimeError ValueError"}
    paths = [path for path, _, _ in tables]
    assert run_alone(lines, *paths) == [f"{count} {expected[form]}" for _, form, count in tables]
    made = table(tmp_path / "a.fits", [("A", "0J", {}), ("B", "0A", {})], [b""], count=10**5)
    assert [values.shape for values in made.read().values()] == [(10**5, 0)] * 2
    assert len(made.find(("cmp", "B", "==", ""))) == 10**5


def test_a_place_that_many_arrays_share(tmp_path):
    """The bytes of the result count, and those of all columns that one call reads."""
    lines = """
for path in sys.argv[1:]:
    made = _native.Table(path)
    size = lambda names: sum(values.nbytes for values, _ in made.read(names).values())
    print(outcome(lambda: size(["A"])), outcome(lambda: size(["A", "B", "C"])))
print(most() >> 30, "GB")
"""
    size, most = 1 << 16, 120 << 20
    kinds = {"PX(1)": (8 * size, {}), "PB(1)": (size, {"TSCAL": 0.5})}
    for form, (count, cards) in kinds.items():
        # Each column has 120 MB in memory, and 15 MB in the file.
        rows = [np.array([[count, 0]] * 3, ">i4").tobytes()] * (most // (8 * size))
        table(tmp_path / form, [(name, form, cards) for name in "ABC"], rows, bytes(size))
    found = run_alone(lines, *(tmp_path / form for form in kinds))
    assert found == [f"{most} RuntimeError"] * 2 + ["0 GB"]


REPEATS = [0, 1, 1, 1, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33, 65, 70]


def any_cells(random, letter, rows, repeat):
    """Cells of any kind: their bytes, and the values without a scale."""
    if letter == "X":
        stored = random.integers(0, 256, (rows, (repeat + 7) // 8), "u1")
        return stored, np.unpackbits(stored, axis=1)[:, :repeat].astype(bool)
    if letter in "LA":
        letters = b"TF" if letter == "L" else b"abcXYZ019 _\0"
        stored = random.choice(np.frombuffer(letters, "u1"), (rows, repeat))
        return stored, stored == ord("T") if letter == "L" else stored
    kind = np.dtype(NUMBERS[letter])
    values = random.integers(0, 256, (rows, repeat * kind.itemsize), "u1").view(kind).copy()
    if letter in "BIJK":
        info = np.iinfo(kind)
        ends = np.array([info.min, info.max, 0, 1, max(info.min, -1), 5], kind)
    else:
        ends = np.array([0.0, -0.0, 1.1, np.inf, np.nan, -33.25], kind)
    is_end = random.random(values.shape) < 0.4
    values[is_end] = random.choice(ends, is_end.sum())
    return values.view("u1").reshape(rows, -1), values


def any_cards(random, letter):
    """Cards that say what the numbers of a column mean."""
    cards = {}
    if letter not in NUMBERS:
        return cards
    choice = random.integers(0, 6)
    if choice < 2 and letter in SHIFTS:
        cards = {"TZERO": SHIFTS[letter]} | ({"TSCAL": 1.0} if choice else {})
    elif choice == 2:
        cards = {"TSCAL": float(random.choice([0.5, 2.0, -3.0, 0.1, 1e-3]))}
    elif choice == 3:
        cards = {"TZERO": float(random.choice([1.0, -5.5, 32768.0, 0.1, 1e6])), "TSCAL": float(random.choice([1, 0.1]))}
    elif choice == 4:
        cards = {"TSCAL": 1.0, "TZERO": 0.0}
    if letter in "BIJK" and random.random() < 0.5:
        info = np.iinfo(NUMBERS[letter])
        cards["TNULL"] = int(random.choice([info.min, info.max, 0, 5, 1]))
    return cards


def meaning(letter, values, cards):
    """The values that a column has with these cards, and which of them are missing."""
    is_missing = np.zeros(values.shape, bool)
    if letter not in NUMBERS:
        return values, is_missing
    scale, zero = cards.get("TSCAL", 1.0), cards.get("TZERO", 0.0)
    if "TNULL" in cards:
        is_missing = values == cards["TNULL"]
    plain = values.astype(values.dtype.newbyteorder("="))
    if letter in SHIFTS and (scale, zero) == (1.0, SHIFTS[letter]):
        highest = np.array(1 << 8 * plain.itemsize - 1, f"u{plain.itemsize}")
        return (plain.view(highest.dtype) ^ highest).view(SHIFTED[letter]), is_missing
    if (scale, zero) == (1.0, 0.0):
        return plain, is_missing | (np.isnan(plain) if letter in "ED" else False)
    with np.errstate(all="ignore"):
        if letter in "CM":
            parts = plain.reshape(-1).view(plain.real.dtype).astype("f8") * scale + zero
            return parts.astype(plain.real.dtype).view(plain.dtype).reshape(plain.shape), is_missing
        made = plain.astype("f8") * scale + zero
    made[is_missing] = np.nan
    return made, np.isnan(made)


def any_table(random, path, letters, *, repeats, rows):
    """A table, and the values of each column with what is missing."""
    columns, cells, expected = [], [], {}
    for i in range(random.integers(1, 9)):
        letter, repeat = str(random.choice(list(letters))), int(random.choice(repeats))
        stored, values = any_cells(random, letter, rows, repeat)
        cards = any_cards(random, letter)
        columns.append((f"C{i}", f"{repeat}{letter}", cards))
        cells.append(stored)
        values, is_missing = meaning(letter, values, cards)
        if repeat == 1 and letter != "A":
            values, is_missing = values[:, 0], is_missing[:, 0]
        expected[f"C{i}"] = values, is_missing
    return table(path, columns, cut(np.concatenate(cells, axis=1))), columns, expected


def any_choice(random, rows):
    """Ways to ask for some rows, and the numbers of these."""
    start, stop = sorted(random.integers(0, rows + 1, 2).tolist())
    some = random.integers(0, rows, random.integers(0, 2 * rows)).tolist()
    return [({}, slice(None)), ({"start": start, "stop": stop}, slice(start, stop)), ({"rows": some}, some)]


def test_random_columns(tmp_path):
    for seed in range(600):
        random = np.random.default_rng(seed)
        rows = int(random.choice([1, 2, 3, 5, 9, 40, 300]))
        made, columns, expected = any_table(random, tmp_path / "a.fits", "LXBAIJKEDCM", repeats=REPEATS, rows=rows)
        for how, chosen in any_choice(random, rows):
            found = made.read(**how)
            for name, form, cards in columns:
                assert same(found[name], expected[name][0][chosen]), (seed, how, name, form, cards)


def test_random_arrays_of_any_length(tmp_path):
    """They lie anywhere in the heap, with gaps between them, and some rows have the same one."""
    for seed in range(250):
        random = np.random.default_rng(seed)
        rows = int(random.choice([1, 2, 5, 40, 150]))
        heap, columns, cells, expected = bytearray(), [], [], {}
        for i in range(random.integers(1, 5)):
            letter, cards = str(random.choice(list("XBAIJKEDCML"))), {}
            cards = any_cards(random, letter)
            places, arrays = [], []
            for _ in range(rows):
                if places and random.random() < 0.1:
                    other = random.integers(0, len(places))
                    places.append(places[other])
                    arrays.append(arrays[other])
                    continue
                stored, values = any_cells(random, letter, 1, int(random.choice([0, 0, 1, 2, 3, 7, 8, 9, 30])))
                heap += bytes(random.choice([0, 0, 1, 3, 20]))
                places.append((values.shape[1], len(heap)))
                arrays.append(meaning(letter, values, cards)[0][0])
                heap += stored.tobytes()
            order = random.permutation(rows) if random.random() < 0.3 else range(rows)
            is_long = random.random() < 0.5
            columns.append((f"C{i}", f"1{'Q' if is_long else 'P'}{letter}(30)", cards))
            cells.append(np.array([places[row] for row in order], ">i8" if is_long else ">i4"))
            expected[f"C{i}"] = [arrays[row] for row in order]
        lines = [b"".join(cell[row].tobytes() for cell in cells) for row in range(rows)]
        made = table(tmp_path / "a.fits", columns, lines, bytes(heap))
        for how, chosen in any_choice(random, rows):
            found = made.read(**how)
            for name, form, cards in columns:
                values, ends = (x.numpy() for x in found[name])
                arrays = np.array([*expected[name], None], object)[:-1][chosen]
                assert np.diff(ends).tolist() == [len(array) for array in arrays]
                joined = np.concatenate(arrays) if len(arrays) else values[:0]
                assert same(values, joined), (seed, how, name, form, cards)


def test_random_tables_of_text(tmp_path):
    for seed in range(400):
        random = np.random.default_rng(seed)
        rows = int(random.choice([1, 2, 7, 60]))
        columns, fields, expected = [], [], {}
        at = 1
        for i in range(random.integers(1, 6)):
            letter, width = str(random.choice(list("IFEDA"))), int(random.integers(10, 26))
            if letter == "F" and random.random() < 0.5:
                width = int(random.integers(6, 9))
            digits, cards = int(random.integers(0, max(width - 8, 1))), {"TBCOL": at}
            if letter == "A":
                texts = ["".join(random.choice(list("abc .1"), width)) for _ in range(rows)]
                values = np.array([list(text.encode()) for text in texts], "u1")
            elif letter == "I":
                width = int(random.integers(2, 20))
                limit = 10 ** min(width - 1, 18)
                values = random.integers(1 - limit, limit, rows)
                texts = [f"{number:{random.choice(['<', '>'])}{width}}" for number in values]
                values = values.astype("i2" if width <= 4 else "i4" if width < 10 else "i8")
            else:
                numbers = random.normal(size=rows) * 10.0 ** random.integers(-3, 4)
                # The standard has neither these nor small letters, but there are programs that write them.
                numbers[random.random(rows) < 0.05] = random.choice([np.nan, np.inf, -np.inf])
                how = "f" if letter == "F" else random.choice(["E", "e"])
                texts = [f"{x:{width}.{digits}{how}}" for x in numbers]
                values = np.array([float(text) for text in texts])
                if letter == "D":
                    texts = [text.replace("E", "D").replace("e", "d") for text in texts]
            is_single = letter == "F" and width <= 7
            if letter != "A" and random.random() < 0.4:
                scale, zero = float(random.choice([2.0, 0.1])), float(random.choice([0.0, 1.5]))
                cards |= {"TSCAL": scale, "TZERO": zero}
                values = values * scale + zero
            elif is_single:
                values = np.array([np.float32(text) for text in texts], "f4")
            columns.append((f"C{i}", f"{letter}{width}" + (f".{digits}" if letter in "FED" else ""), cards))
            fields.append(texts)
            expected[f"C{i}"] = values
            at += width + int(random.integers(0, 3))
        ends = [cards["TBCOL"] - 1 for _, _, cards in columns]
        lines = []
        for texts in zip(*fields):
            line = ""
            for end, text in zip(ends, texts):
                line = line.ljust(end) + text
            lines.append(line.ljust(at).encode())
        made = table(tmp_path / "a.fits", columns, lines, kind="TABLE")
        for how, chosen in any_choice(random, rows):
            found = made.read(**how)
            for name, form, cards in columns:
                assert same(found[name], expected[name][chosen]), (seed, how, name, form, cards)


NO, UNKNOWN, YES = range(3)
SIGNS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def any_literal(random, values):
    """A number that is one of these values, or close to one, or anything else."""
    value = values[random.integers(0, len(values))]
    choice = random.integers(0, 7)
    if choice < 3:
        return value
    if choice == 3 and isinstance(value, int):
        return value + int(random.choice([-1, 1]))
    if choice == 4:
        return float(value)
    if choice == 5:
        return int(random.integers(-(2**62), 2**62)) * int(random.choice([1, 2, 4, 16]))
    return float(random.choice([0.5, -0.5, 1e300, -1e39, np.inf, -np.inf, np.nan, 2.0**63, 2.0**64, 2.0**53, 1e-50]))


def any_condition(random, columns, depth):
    """A condition, and its answers for all rows by exact arithmetic."""
    choice = random.integers(0, 4) if depth else 3
    if choice < 2:
        (a, one), (b, other) = (any_condition(random, columns, depth - 1) for _ in range(2))
        return ("and" if choice else "or", a, b), list(map(min if choice else max, one, other))
    if choice == 2:
        inner, answers = any_condition(random, columns, depth - 1)
        needed, compares, left = set(), False, [inner]
        while left:
            kind, *parts = left.pop()
            if kind in ("and", "or", "not"):
                left += parts
            else:
                needed.add(parts[0])
                compares |= kind != "isnull"
        missing = [columns[name][1] for name in needed] if compares else []
        is_missing = [any(of_row) for of_row in zip(*missing)] or [False] * len(answers)
        return ("not", inner), [NO if no or answer == YES else YES for no, answer in zip(is_missing, answers)]
    name = str(random.choice(list(columns)))
    values, is_missing, is_single = columns[name]
    is_other = bool(random.integers(0, 2))

    def held(literal):
        """The number that a column of 32 bits has for this one, or the same if it has none."""
        near = float(np.float32(literal)) if is_single else literal
        return near if is_single and np.isfinite(near) and near != 0 else literal

    choice = random.integers(0, 5)
    if choice == 0:
        test = ("isnull", name, is_other)
        return test, [YES if missing != is_other else NO for missing in is_missing]
    if choice == 1:
        literals = [any_literal(random, values) for _ in range(random.integers(0, 5))]
        test = ("in", name, literals, is_other)
        holds = [any(value == held(one) for one in literals) != is_other for value in values]
    elif choice == 2:
        low, high = (any_literal(random, values) for _ in range(2))
        test = ("between", name, low, high, is_other)
        holds = [(held(low) <= value <= held(high)) != is_other for value in values]
    else:
        sign, literal = str(random.choice(list(SIGNS))), any_literal(random, values)
        test = ("cmp", name, sign, literal)
        holds = [SIGNS[sign](value, held(literal)) for value in values]
    return test, [UNKNOWN if missing else YES if yes else NO for missing, yes in zip(is_missing, holds)]


@pytest.mark.filterwarnings("ignore:overflow")
def test_random_conditions(tmp_path):
    for seed in range(400):
        random = np.random.default_rng(seed)
        rows = int(random.choice([1, 2, 5, 40, 200]))
        made, _, expected = any_table(random, tmp_path / "a.fits", "BIJKED", repeats=[1], rows=rows)
        columns = {name: (x.tolist(), no.tolist(), x.dtype == "f4") for name, (x, no) in expected.items()}
        # Where an integer is missing, the same number is there for whoever reads tensors.
        missing = {name: int(x[no][0]) for name, (x, no) in expected.items() if x.dtype.kind in "iu" and no.any()}
        in_memory = made.read()
        for _ in range(8):
            test, answers = any_condition(random, columns, int(random.integers(0, 4)))
            chosen = [row for row, answer in enumerate(answers) if answer == YES]
            assert made.find(test).tolist() == chosen, (seed, test)
            assert _native.matching_rows(in_memory, test, missing).tolist() == chosen, (seed, test)
            some = random.integers(0, rows, rows).tolist()
            kept = [row for row in some if answers[row] == YES]
            assert made.find(test, rows=some).tolist() == kept, (seed, test)
            for name, values in made.read(where=test, rows=some).items():
                assert same(values, expected[name][0][kept]), (seed, test, name)
