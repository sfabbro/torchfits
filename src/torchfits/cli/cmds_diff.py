"""``torchfits diff`` — compare FITS headers, image pixels, and table data."""

from __future__ import annotations

import argparse
import fnmatch
import math
import sys
from dataclasses import dataclass
from typing import Any

import torchfits
import torchfits.io

from .common import EXIT_DIFF, EXIT_OK, IoError, UsageError, hdu_type_name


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
        part.strip().upper()
        for value in values
        for part in value.split(",")
        if part.strip()
    )


def _matches(key: str, patterns: tuple[str, ...]) -> bool:
    upper = key.upper()
    return any(fnmatch.fnmatchcase(upper, pattern) for pattern in patterns)


def _header_cards(
    header: Any, options: _Options = _Options()
) -> list[tuple[str, Any, str]]:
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
    """Pixels of one image HDU as a numpy array (no torch import)."""
    import numpy as np

    from torchfits._native_arrays import numpy_export

    with numpy_export():
        pixels = torchfits.io.read_tensor(path, hdu=index)
    if not isinstance(pixels, np.ndarray):
        raise IoError(f"{path}:{index} read_tensor did not return an array")
    return pixels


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
    import numpy as np

    index_b = index if index_b is None else index_b
    label = f"HDU {index}" if index == index_b else f"HDU {index}/{index_b}"
    tensor_a = _read_image(path_a, index)
    tensor_b = _read_image(path_b, index_b)
    if tuple(tensor_a.shape) != tuple(tensor_b.shape):
        return [
            f"{label} image shape: {list(tensor_a.shape)!r} vs {list(tensor_b.shape)!r}"
        ]
    diffs: list[str] = []
    if tensor_a.dtype != tensor_b.dtype:
        diffs.append(
            f"{label} image dtype: {str(tensor_a.dtype).replace('torch.', '')}"
            f" vs {str(tensor_b.dtype).replace('torch.', '')}"
        )
    array_a = tensor_a
    array_b = tensor_b
    if np.array_equal(array_a, array_b, equal_nan=True):
        return diffs
    floating = array_a.dtype.kind in "fc" or array_b.dtype.kind in "fc"
    if floating and options.tolerant:
        differ = ~np.isclose(
            array_a, array_b, rtol=options.rtol, atol=options.atol, equal_nan=True
        )
    else:
        differ = array_a != array_b
        if floating:
            differ &= ~(np.isnan(array_a) & np.isnan(array_b))
    if not differ.any():
        return diffs
    diffs.append(
        f"{label} image data: {int(differ.sum())} of {differ.size} pixels differ"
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
) -> list[str]:
    from torchfits import table as tf_table

    index_b = index if index_b is None else index_b
    label = f"HDU {index}" if index == index_b else f"HDU {index}/{index_b}"
    table_a = tf_table.read(path_a, hdu=index)
    table_b = tf_table.read(path_b, hdu=index_b)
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
        rows = sum(
            1
            for value_a, value_b in zip(col_a.to_pylist(), col_b.to_pylist())
            if not _py_equal(value_a, value_b, options)
        )
        if rows:
            diffs.append(
                f"{label} table column {name!r}: {rows} of {table_a.num_rows} "
                "rows differ"
            )
    return diffs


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
    card_a: tuple[str, Any, str] | None,
    card_b: tuple[str, Any, str] | None,
    options: _Options = _Options(),
) -> bool:
    if card_a is None or card_b is None:
        return card_a is card_b
    return (
        card_a[0] == card_b[0]
        and _values_equal(card_a[1], card_b[1], options)
        and card_a[2] == card_b[2]
    )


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
                for position in range(max(len(cards_a), len(cards_b))):
                    card_a = cards_a[position] if position < len(cards_a) else None
                    card_b = cards_b[position] if position < len(cards_b) else None
                    if not _cards_equal(card_a, card_b, options):
                        diffs.append(
                            f"{label} card {position + 1}: {card_a!r} vs {card_b!r}"
                        )
                if type_a == "IMAGE" and type_b == "IMAGE":
                    diffs.extend(_image_diffs(path_a, path_b, index, options, index_b))
                elif type_a == "TABLE" and type_b == "TABLE":
                    diffs.extend(_table_diffs(path_a, path_b, index, options, index_b))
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
    diffs = _diff_pair(args.path_a, args.path_b, options)
    if not diffs:
        return EXIT_OK
    for line in diffs:
        print(line, file=sys.stderr)
    return EXIT_DIFF
