"""``torchfits diff`` — compare FITS headers, image pixels, and table data."""

from __future__ import annotations

import argparse
import fnmatch
import math
import sys
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from torchfits import _native

import torchfits
import torchfits.io

from .common import (
    EXIT_DIFF,
    EXIT_OK,
    IoError,
    UsageError,
    hdu_type_name,
    refuse_named_hdus,
    without_hierarch,
)


# The name of a keyword, its value and its comment.
_HeaderCard = tuple[str, Any, str]

_SKIP_HEADER_KEYS = frozenset({"CHECKSUM", "DATASUM"})


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "diff",
        help="compare two FITS files",
        description=(
            "Compare headers, image pixels and table data HDU by HDU "
            "(exit 1 when anything differs)."
        ),
    )
    parser.add_argument("path_a", help="first FITS path")
    parser.add_argument("path_b", help="second FITS path")
    parser.add_argument(
        "--ignore-keyword",
        action="append",
        default=[],
        metavar="KEY",
        help=(
            "header keyword(s) to leave out of the comparison; comma list, "
            "wildcards OK, repeatable (fitsdiff -k)"
        ),
    )
    parser.add_argument(
        "--ignore-comment",
        action="append",
        default=[],
        metavar="KEY",
        help=(
            "keyword(s) whose card comments are not compared; comma list, "
            "wildcards OK ('*' = all), repeatable (fitsdiff -c)"
        ),
    )
    parser.add_argument(
        "--ignore-hdus",
        action="append",
        default=[],
        metavar="EXTNAME",
        help=(
            "HDUs to leave out, by EXTNAME ('PRIMARY' for the primary); "
            "comma list, wildcards OK, repeatable (fitsdiff -u)"
        ),
    )
    parser.add_argument(
        "--ignore-fields",
        action="append",
        default=[],
        metavar="COLUMN",
        help=(
            "table columns whose data are not compared; comma list, "
            "wildcards OK ('*' = all), repeatable (fitsdiff -f)"
        ),
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=0.0,
        help="relative tolerance for floating-point values (default: 0, exact)",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=0.0,
        help="absolute tolerance for floating-point values (default: 0, exact)",
    )
    parser.set_defaults(func=run)


@dataclass(frozen=True)
class _Options:
    """What ``diff`` leaves out or tolerates (all off by default)."""

    ignore_keywords: tuple[str, ...] = ()
    ignore_comments: tuple[str, ...] = ()
    ignore_hdus: tuple[str, ...] = ()
    ignore_fields: tuple[str, ...] = ()
    rtol: float = 0.0
    atol: float = 0.0

    @property
    def tolerant(self) -> bool:
        return self.rtol > 0.0 or self.atol > 0.0

    def close(self, a: float, b: float) -> bool:
        """``|a - b| <= atol + rtol * |b|`` (numpy ``isclose``), NaN == NaN."""
        if a == b or (a != a and b != b):
            return True
        if not self.tolerant or math.isinf(a) or math.isinf(b):
            return False
        return abs(a - b) <= self.atol + self.rtol * abs(b)


def _patterns(values: list[str]) -> tuple[str, ...]:
    return tuple(
        without_hierarch(part.strip()).upper()
        for value in values
        for part in value.split(",")
        if part.strip()
    )


def _matches(key: str, patterns: tuple[str, ...]) -> bool:
    upper = key.upper()
    return any(fnmatch.fnmatchcase(upper, pattern) for pattern in patterns)


def _header_cards(header: Any, options: _Options = _Options()) -> list[_HeaderCard]:
    return [
        (
            card.key,
            card.value,
            ""
            if options.ignore_comments and _matches(card.key, options.ignore_comments)
            else card.comment,
        )
        for card in header.cards
        if card.key not in _SKIP_HEADER_KEYS
        and not (
            options.ignore_keywords and _matches(card.key, options.ignore_keywords)
        )
    ]


def _read_image(path: str, index: int) -> Any:
    """Pixels of one image HDU (no torch or numpy import)."""
    from torchfits._native_arrays import plain_export

    with plain_export():
        return torchfits.io.read_tensor(path, hdu=index)


def _changed_columns(
    path_a: str, index: int, path_b: str, index_b: int
) -> list[str] | None:
    """The columns whose bytes differ between two HDUs, or ``None`` if only the
    values can tell. An empty list says that all data are the same."""
    try:
        return _native.changed_columns(path_a, index, path_b, index_b)
    except (OSError, ValueError, RuntimeError):
        return None  # Whoever reads the values says what is wrong.


def _image_diffs(
    path_a: str,
    path_b: str,
    index: int,
    options: _Options = _Options(),
    index_b: int | None = None,
) -> list[str]:
    """Exact pixel comparison; NaN (and BLANK, read as NaN) equals NaN.

    Summary statistics are not enough: a permuted image, or integers that
    differ beyond float32 precision, share min/max/mean with the original.
    """
    index_b = index if index_b is None else index_b
    label = f"HDU {index}" if index == index_b else f"HDU {index}/{index_b}"
    image_a = _read_image(path_a, index)
    image_b = _read_image(path_b, index_b)
    shape = tuple(image_a.shape)
    if shape != tuple(image_b.shape):
        return [f"{label} image shape: {list(shape)!r} vs {list(image_b.shape)!r}"]
    diffs: list[str] = []
    if image_a.dtype != image_b.dtype:
        diffs.append(f"{label} image dtype: {image_a.dtype} vs {image_b.dtype}")
    differing = _native.count_differences(
        image_a, image_b, relative=options.rtol, absolute=options.atol
    )
    assert differing is not None  # it knows all types that an image can have
    if differing:
        diffs.append(
            f"{label} image data: {differing} of {math.prod(shape)} pixels differ"
        )
    return diffs


def _py_equal(a: Any, b: Any, options: _Options = _Options()) -> bool:
    """NaN-aware equality for Arrow ``as_py`` values (incl. lists).

    Exact unless ``options`` sets a tolerance, which applies to floats.
    """
    if isinstance(a, float) and isinstance(b, float):
        return options.close(a, b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_py_equal(x, y, options) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_py_equal(a[k], b[k], options) for k in a)
    return bool(a == b)


def _ignored_field(name: str, options: _Options) -> bool:
    return bool(options.ignore_fields) and _matches(name, options.ignore_fields)


def _hdu_name(header: Any, index: int) -> str:
    """The name ``--ignore-hdus`` matches: EXTNAME, else ``PRIMARY`` for the
    primary HDU (as astropy names it), else empty."""
    name = header.get("EXTNAME")
    if isinstance(name, str) and name.strip():
        return name.strip().upper()
    return "PRIMARY" if index == 0 else ""


def _kept_hdus(hdul: Any, options: _Options) -> list[int]:
    if not options.ignore_hdus:
        return list(range(len(hdul)))
    return [
        index
        for index in range(len(hdul))
        if not _matches(_hdu_name(hdul[index].header, index), options.ignore_hdus)
    ]


def _table_diffs(
    path_a: str,
    path_b: str,
    index: int,
    options: _Options = _Options(),
    index_b: int | None = None,
    changed: list[str] | None = None,
) -> list[str]:
    """*changed* names the columns that can differ (``None``: any)."""
    from torchfits import table as tf_table

    if changed is not None:
        changed = [n for n in changed if not _ignored_field(n, options)]
        if not changed:
            return []
    index_b = index if index_b is None else index_b
    label = f"HDU {index}" if index == index_b else f"HDU {index}/{index_b}"
    sides = (path_a, index), (path_b, index_b)
    kinds_a, kinds_b = (_kinds(*side, changed, options) for side in sides)
    numbers = [n for n in kinds_a if _COMPLEX & {kinds_a[n], kinds_b.get(n)}]
    if numbers and list(kinds_a) == list(kinds_b):
        # Arrow has no complex numbers.
        found = [_complex_diff(name, sides, options) for name in numbers]
        others = [name for name in kinds_a if name not in numbers]
        return [f"{label} table {line}" for line in found if line] + (
            _table_diffs(path_a, path_b, index, options, index_b, others)
        )
    if numbers:
        return [f"{label} table columns: {list(kinds_a)!r} vs {list(kinds_b)!r}"]
    table_a = tf_table.read(path_a, hdu=index, columns=changed)
    table_b = tf_table.read(path_b, hdu=index_b, columns=changed)
    diffs: list[str] = []
    if table_a.num_rows != table_b.num_rows:
        diffs.append(f"{label} table rows: {table_a.num_rows} vs {table_b.num_rows}")
    names_a = [n for n in table_a.column_names if not _ignored_field(n, options)]
    names_b = [n for n in table_b.column_names if not _ignored_field(n, options)]
    if names_a != names_b:
        diffs.append(f"{label} table columns: {names_a!r} vs {names_b!r}")
    if diffs:
        return diffs
    for name in names_a:
        col_a = table_a.column(name)
        col_b = table_b.column(name)
        if col_a.type != col_b.type:
            diffs.append(
                f"{label} table column {name!r} type: {col_a.type} vs {col_b.type}"
            )
            continue
        # Fast path; Arrow's equals treats NaN != NaN, so an unequal result
        # falls back to an exact NaN-aware per-row comparison.
        if col_a.equals(col_b):
            continue
        rows = _count_rows(col_a, col_b, options)
        if rows:
            diffs.append(
                f"{label} table column {name!r}: {rows} of {table_a.num_rows} "
                "rows differ"
            )
    return diffs


_COMPLEX = {"C", "M"}


def _kinds(
    path: str, index: int, changed: list[str] | None, options: _Options
) -> dict[str, str]:
    """The names of the columns to compare, and the letters of their ``TFORMn``."""
    from torchfits import fits_schema

    header = torchfits.read_header(path, index)
    return {
        column.name: column.tform_info.code or ""
        for column in fits_schema.iter_table_columns(header)
        if (changed is None or column.name in changed)
        and not _ignored_field(column.name, options)
    }


def _complex_diff(
    name: str, sides: tuple[tuple[str, int], tuple[str, int]], options: _Options
) -> str | None:
    """How two columns differ of which one or both have complex numbers. The two parts
    of a number are compared like two numbers."""
    import torch

    from torchfits import table as tf_table

    one, other = (
        tf_table.read_torch(path, hdu=index, columns=[name])[name]
        for path, index in sides
    )
    if len(one) != len(other):
        return f"rows: {len(one)} vs {len(other)}"

    def kind(cells: Any) -> str:
        if not isinstance(cells, torch.Tensor):  # a tensor for each row
            return f"list of {cells[0].dtype}" if len(cells) else "list"
        return f"{cells.dtype} {list(cells.shape[1:])}"

    if kind(one) != kind(other):
        return f"column {name!r} type: {kind(one)} vs {kind(other)}"

    def is_same(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a, b = torch.view_as_real(a), torch.view_as_real(b)
        same = (a == b) | (a.isnan() & b.isnan())
        if options.tolerant:
            near = (a - b).abs() <= options.atol + options.rtol * b.abs()
            same |= near & a.isfinite() & b.isfinite()
        return same.flatten(1).all(1)

    if isinstance(one, torch.Tensor):
        rows = int((~is_same(one, other)).sum())
    else:
        rows = sum(
            a.shape != b.shape or not bool(is_same(a, b).all())
            for a, b in zip(one, other)
        )
    return f"column {name!r}: {rows} of {len(one)} rows differ" if rows else None


def _count_rows(col_a: Any, col_b: Any, options: _Options) -> int:
    """How many rows differ between two Arrow columns of one type."""
    import pyarrow as pa
    import pyarrow.compute as pc

    kind = col_a.type
    floating = pa.types.is_floating(kind)
    if not (
        (pa.types.is_primitive(kind) or pa.types.is_string(kind))
        and not (floating and options.tolerant)
    ):
        pairs = zip(col_a.to_pylist(), col_b.to_pylist())
        return sum(1 for a, b in pairs if not _py_equal(a, b, options))
    differ = pc.not_equal(col_a, col_b)  # null where one of them is
    if floating:
        differ = pc.and_not(differ, pc.and_(pc.is_nan(col_a), pc.is_nan(col_b)))
    one_is_null = pc.xor(pc.is_null(col_a), pc.is_null(col_b))
    return (pc.sum(differ).as_py() or 0) + (pc.sum(one_is_null).as_py() or 0)


def _values_equal(a: Any, b: Any, options: _Options = _Options()) -> bool:
    """NaN-aware equality: identical files containing NaN must not diff.

    Values of different types differ: ``T`` is not the integer ``1``, and
    ``30`` is not the same card as ``30.``.
    """
    if type(a) is not type(b):
        return False
    try:
        if isinstance(a, float) and isinstance(b, float):
            return options.close(a, b)
        return bool(a == b)
    except TypeError:
        return bool(a == b)


def _cards_equal(
    card_a: _HeaderCard | None,
    card_b: _HeaderCard | None,
    options: _Options = _Options(),
) -> bool:
    if card_a is None or card_b is None:
        return card_a is card_b
    return (
        card_a[0] == card_b[0]
        and _values_equal(card_a[1], card_b[1], options)
        and card_a[2] == card_b[2]
    )


def _paired(
    cards_a: list[_HeaderCard], cards_b: list[_HeaderCard]
) -> Iterator[tuple[str, _HeaderCard | None, _HeaderCard | None]]:
    """The cards of two headers that belong together, with their places. A card that
    only one of them has stands alone, and those behind it still find their partners."""

    def names(cards: list[_HeaderCard]) -> list[Any]:
        # Lines of text have one name, so that the text says which is which.
        return [
            (key, str(value)) if key in ("COMMENT", "HISTORY", "") else key
            for key, value, _ in cards
        ]

    names_a, names_b = names(cards_a), names(cards_b)
    if names_a == names_b:
        for number, (card_a, card_b) in enumerate(zip(cards_a, cards_b), 1):
            yield f"{number}", card_a, card_b
        return
    next_a = next_b = 0
    for a, b in [*_common(names_a, names_b), (len(names_a), len(names_b))]:
        for alone in range(next_a, a):
            yield f"{alone + 1}", cards_a[alone], None
        for alone in range(next_b, b):
            yield f"{alone + 1}", None, cards_b[alone]
        if a < len(names_a):
            yield f"{a + 1}" if a == b else f"{a + 1}/{b + 1}", cards_a[a], cards_b[b]
        next_a, next_b = a + 1, b + 1


def _common(one: list[Any], other: list[Any]) -> list[tuple[int, int]]:
    """The places of the longest row of names that both lists have in the same order."""
    # What is the same at both ends needs no search, and is nearly all of most headers.
    least = min(len(one), len(other))
    first = next((i for i in range(least) if one[i] != other[i]), least)
    rest = least - first
    last = next((i for i in range(rest) if one[-1 - i] != other[-1 - i]), rest)
    places: dict[Any, list[int]] = {}
    for b in range(len(other) - last - 1, first - 1, -1):
        places.setdefault(other[b], []).append(b)
    # Hunt and Szymanski: ends[k] is the first place in the other list at which a row of
    # k + 1 names can end, and rows[k] is that row, as its last pair and those before.
    # The time grows with the pairs of equal names. Too many of them, as of 3,000 equal
    # lines in both, are paired by their numbers instead.
    ends: list[int] = []
    rows: list[Any] = []
    left = Counter(one[first : len(one) - last])
    seen: Counter[Any] = Counter()
    for a in range(first, len(one) - last):
        name = one[a]
        found = places.get(name, [])
        if len(found) * left[name] > 4_000_000:
            seen[name] += 1
            found = found[-seen[name] :][:1] if seen[name] <= len(found) else []
        for b in found:
            at = bisect_left(ends, b)
            if at < len(ends) and ends[at] == b:
                continue
            found_row = (a, b, rows[at - 1] if at else None)
            if at == len(ends):
                ends.append(b)
                rows.append(found_row)
            else:
                ends[at], rows[at] = b, found_row
    middle = []
    row: Any = rows[-1] if rows else None
    while row is not None:
        a, b, row = row
        middle.append((a, b))
    return [
        *((i, i) for i in range(first)),
        *reversed(middle),
        *((len(one) - i, len(other) - i) for i in range(last, 0, -1)),
    ]


def _diff_pair(path_a: str, path_b: str, options: _Options = _Options()) -> list[str]:
    diffs: list[str] = []
    try:
        with torchfits.open(path_a) as hdul_a, torchfits.open(path_b) as hdul_b:
            # Ignored HDUs are dropped from both files before the rest are
            # paired in order (fitsdiff -u); HDUs then keep their own index.
            kept_a = _kept_hdus(hdul_a, options)
            kept_b = _kept_hdus(hdul_b, options)
            if len(kept_a) != len(kept_b):
                diffs.append(f"HDU count: {len(kept_a)} vs {len(kept_b)}")
            for index, index_b in zip(kept_a, kept_b):
                label = f"HDU {index}" if index == index_b else f"HDU {index}/{index_b}"
                header_a = hdul_a[index].header
                header_b = hdul_b[index_b].header
                type_a = hdu_type_name(header_a, hdul_a[index])
                type_b = hdu_type_name(header_b, hdul_b[index_b])
                if type_a != type_b:
                    diffs.append(f"{label} type: {type_a} vs {type_b}")
                cards_a = _header_cards(header_a, options)
                cards_b = _header_cards(header_b, options)
                diffs.extend(
                    f"{label} card {place}: {card_a!r} vs {card_b!r}"
                    for place, card_a, card_b in _paired(cards_a, cards_b)
                    if not _cards_equal(card_a, card_b, options)
                )
                if type_a != type_b:
                    continue
                changed = _changed_columns(path_a, index, path_b, index_b)
                if changed == []:
                    continue
                if type_a == "IMAGE":
                    diffs.extend(_image_diffs(path_a, path_b, index, options, index_b))
                elif type_a == "TABLE":
                    diffs.extend(
                        _table_diffs(path_a, path_b, index, options, index_b, changed)
                    )
    except IoError:
        raise
    except Exception as exc:
        raise IoError(str(exc)) from exc
    return diffs


def run(args: argparse.Namespace) -> int:
    for flag, value in (("--rtol", args.rtol), ("--atol", args.atol)):
        if not math.isfinite(value) or value < 0:
            raise UsageError(f"{flag} must be a finite number >= 0, got {value}")
    options = _Options(
        ignore_keywords=_patterns(args.ignore_keyword),
        ignore_comments=_patterns(args.ignore_comment),
        ignore_hdus=_patterns(args.ignore_hdus),
        ignore_fields=_patterns(args.ignore_fields),
        rtol=float(args.rtol),
        atol=float(args.atol),
    )
    refuse_named_hdus((args.path_a, args.path_b), has_option=False)
    diffs = _diff_pair(args.path_a, args.path_b, options)
    if not diffs:
        return EXIT_OK
    for line in diffs:
        print(line, file=sys.stderr)
    return EXIT_DIFF
