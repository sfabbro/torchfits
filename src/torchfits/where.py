"""Public table-predicate parsing and evaluation helpers."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Container, Iterator
from typing import Any, Mapping, cast

from ._where import (
    _normalize_where_syntax as normalize_where_syntax,
    _parse_where_expression as parse_where_expression,
    _parse_where_literal as parse_where_literal,
    _tokenize_where_expression as tokenize_where_expression,
    _where_columns_from_ast as where_columns_from_ast,
    place_in,
    subjects_of,
)
from ._numpy import array_tensor, has_numpy, np


def _not_null_like(values: "np.ndarray") -> "np.ndarray":
    """Boolean mask of positions that are not null-like.

    Null-like is NaN for float arrays and ``None`` for object arrays, matching
    :func:`evaluate_where`'s ``isnull`` convention.
    """
    if np.issubdtype(values.dtype, np.floating):
        return ~np.isnan(values)
    if values.dtype == object:
        return np.asarray([value is not None for value in values], dtype=bool)
    return np.ones(values.shape, dtype=bool)


def evaluate_where(ast: tuple[Any, ...], data: Mapping[str, Any]) -> np.ndarray:
    """Evaluate a parsed predicate against mapping values as NumPy arrays.

    The mask is a tensor where NumPy is not installed.

    Null checks: use ``isnull`` / ``notnull`` in the where grammar (or
    ``table.read(..., where=)``, which uses Arrow ``pc.is_null``). Comparing
    with ``== NULL`` / ``!= NULL`` on numeric arrays is rejected — FITS nulls
    are TNULLn / NaN, not Python ``None``.

    Null rows (NaN for floats, ``None`` for object arrays) follow SQL
    three-valued logic: they are excluded from negations (``NOT``,
    ``!=``, ``NOT IN``, ``NOT BETWEEN``), so ``NOT (X == v)`` selects
    exactly the rows of ``X != v``. Bare ``NULL``/``NONE`` words are null
    literals; quoted ``'null'``/``'none'`` are ordinary strings.

    In ``A > B``, ``B`` is a column if *data* has it and ``A`` holds numbers.
    ``A[2]`` is one value of each cell of ``A``, counted from 0, and ``any(A > 1)`` asks
    for all of them.
    """
    numbers = _Numbers(data)
    if any(_has_columns(test, numbers) for test in _tests(ast)):
        ast = _with_columns(ast, numbers)
    ast, data = _with_values_of_cells(ast, data)
    kinds = {test[0] for test in _tests(ast)}
    has_formula = not kinds <= {"cmp", "in", "between", "isnull"}
    mask = _computed(ast, data) if has_formula else _evaluated(ast, data)
    return mask if has_numpy() else array_tensor(mask)


def _with_values_of_cells(
    ast: tuple[Any, ...], data: Mapping[Any, Any]
) -> tuple[tuple[Any, ...], Mapping[Any, Any]]:
    """The same with a column for what a condition takes of cells. Its tuple is the name of
    that column, which has two axes if it is each of the values."""
    found: dict[Any, tuple[Any, ...]] = {}
    more = {}
    for subject in subjects_of(ast):
        if isinstance(subject, str):
            continue
        kind, name, *places = subject
        if name not in data:
            raise ValueError(f"Unknown column: {name}")
        try:
            cells = np.asarray(data[name])
            is_ragged = cells.dtype == object and any(map(np.ndim, cells.flat))
        except ValueError:  # the cells have different lengths
            is_ragged = True
        if is_ragged:
            raise ValueError(f"where does not support list/VLA column '{name}'")
        flat = cells.reshape(len(cells), math.prod(cells.shape[1:]))
        found[subject] = subject
        if kind == "element":
            place = places[0]
            if isinstance(place, tuple):
                place = place_in(name, place, cells.shape[1:])
            found[subject] = (kind, name, place)
            flat = flat[:, place]
        more[found[subject]] = flat

    def renamed(node: tuple[Any, ...]) -> tuple[Any, ...]:
        if node[0] in ("element", "each"):
            return found[node]
        return tuple(renamed(x) if isinstance(x, tuple) else x for x in node)

    return (renamed(ast), {**data, **more}) if found else (ast, data)


class _Numbers(Container[Any]):
    """The names of the columns with numbers, and the tuples for values of their cells. It
    looks only at those that one asks for."""

    def __init__(self, data: Mapping[Any, Any]) -> None:
        self.data = data
        self.known: dict[Any, bool] = {}

    def __contains__(self, name: Any) -> bool:
        if isinstance(name, tuple):
            name = name[1]
        if name not in self.data:
            return False
        if name not in self.known:
            try:
                dtype = np.asarray(self.data[name]).dtype
            except ValueError:  # the cells have different lengths
                dtype = np.dtype(object)
            self.known[name] = bool(np.issubdtype(dtype, np.number))
        return self.known[name]


def _tests(ast: tuple[Any, ...]) -> Iterator[tuple[Any, ...]]:
    """The conditions that ``and``, ``or`` and ``not`` join, without those, and those of
    each value in a cell with what makes one of them."""
    left = [ast]
    while left:
        node = left.pop()
        if node[0] in ("and", "or", "not"):
            left += node[1:]
        else:
            yield node
        if node[0] in ("any", "all", "count"):
            left.append(node[1])


def _with_columns(
    ast: tuple[Any, ...], numbers: Container[Any], word: str = "column"
) -> tuple[Any, ...]:
    """The same with a column for each word that stands beside one with numbers. In a
    condition for the values of a cell, *word* is ``"each"``."""
    kind, name, *values = ast
    if kind in ("and", "or", "not"):
        return (kind, *[_with_columns(part, numbers, word) for part in ast[1:]])
    if kind in ("any", "all", "count"):
        return (kind, _with_columns(name, numbers, "each"), *values)
    if not _has_columns(ast, numbers):
        return ast

    def compared(op: str, value: Any) -> tuple[Any, ...]:
        what = word if isinstance(value, str) else "number"
        return ("compare", ("column", name), op, (what, value))

    if kind == "cmp":
        return compared(*values)
    if kind == "between":
        low, high, negate = values
        both = ("and", compared(">=", low), compared("<=", high))
    else:
        literals, negate = values
        each = [compared("==", value) for value in literals]
        both = functools.reduce(lambda found, one: ("or", found, one), each)
    return ("not", both) if negate else both


def _has_columns(ast: tuple[Any, ...], numbers: Container[Any]) -> bool:
    """Whether a condition compares a column in ``numbers`` with another one there."""
    kind, name, *values = ast
    if kind not in ("cmp", "between", "in") or name not in numbers:
        return False
    if kind == "in":
        values = values[0]
    return any(isinstance(value, str) and value in numbers for value in values)


def _computed(ast: tuple[Any, ...], data: Mapping[Any, Any]) -> np.ndarray:
    """The rows that the filter of ``table.read`` finds."""
    from . import _native
    from ._table.rows import comparable

    columns, missing = {}, {}
    for name in subjects_of(ast):
        if name not in data:
            raise ValueError(f"Unknown column: {name}")
        values: Any = np.asarray(data[name])
        shape, values = values.shape, values.ravel()
        if values.dtype == object:
            values = values.tolist()
            there = [value for value in values if value is not None]
            if any(isinstance(value, (str, bytes)) for value in there):
                if len(there) != len(values):
                    raise ValueError(
                        f"column {name} has texts and None beside formulas"
                    )
            elif all(isinstance(value, int) for value in there):
                # A number that no row has stands for the missing ones.
                missing[name] = min(there, default=0) - 1
            fill = missing.get(name, float("nan"))
            values = [fill if value is None else value for value in values]
        elif values.dtype.kind in "SU":
            values = values.tolist()
        values = comparable(values, name, False)
        columns[name] = values.reshape(*shape, *values.shape[1:])
        rows = shape[0]
    mask = np.zeros((rows,), dtype=bool)
    mask[np.asarray(_native.matching_rows(columns, ast, missing))] = True
    return mask


def _evaluated(ast: tuple[Any, ...], data: Mapping[Any, Any]) -> np.ndarray:
    kind = ast[0]
    if kind == "and":
        return cast(np.ndarray, _evaluated(ast[1], data) & _evaluated(ast[2], data))
    if kind == "or":
        return cast(np.ndarray, _evaluated(ast[1], data) | _evaluated(ast[2], data))
    if kind == "not":
        inverted = ~_evaluated(ast[1], data)
        # Exclude null-like positions from negated results so
        # NOT (X == 5) stays equivalent to X != 5 (NaN rows excluded).
        keep = None
        for name in subjects_of(ast[1]):
            if name in data:
                finite = _not_null_like(np.asarray(data[name]))
                keep = finite if keep is None else (keep & finite)
        return cast(np.ndarray, inverted if keep is None else (inverted & keep))

    column = ast[1]
    if column not in data:
        raise ValueError(f"Unknown column: {column}")
    values = np.asarray(data[column])
    if kind == "cmp":
        _, _, operator, literal = ast
        if literal is None:
            if np.issubdtype(values.dtype, np.number) or np.issubdtype(
                values.dtype, np.bool_
            ):
                raise ValueError(
                    "COL == NULL / != NULL is not supported on numeric arrays "
                    "(FITS uses TNULLn / NaN). Use isnull/notnull, or "
                    "table.read(..., where=) for FITS-native null handling."
                )
            if operator == "==":
                return np.asarray([value is None for value in values], dtype=bool)
            if operator == "!=":
                return np.asarray([value is not None for value in values], dtype=bool)
            raise ValueError("NULL comparisons only support == and !=")
        operators: dict[str, Callable[..., Any]] = {
            "==": np.equal,
            "!=": np.not_equal,
            ">": np.greater,
            ">=": np.greater_equal,
            "<": np.less,
            "<=": np.less_equal,
        }
        func = operators.get(operator)
        if func is None:
            raise ValueError(f"Unsupported operator: {operator}")
        try:
            mask = cast(np.ndarray, func(values, literal))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"cannot compare column values with literal {literal!r} "
                f"using {operator!r}"
            ) from exc
        if operator == "!=":
            # SQL three-valued logic: NULL != v is unknown, so null-like rows
            # stay excluded — NOT (X == v) must select exactly X != v.
            mask = cast(np.ndarray, mask & _not_null_like(values))
        return mask
    if kind == "in":
        _, _, literals, negate = ast
        mask = cast(np.ndarray, np.isin(values, literals))
        if negate:
            return cast(np.ndarray, ~mask & _not_null_like(values))
        return mask
    if kind == "between":
        _, _, low, high, negate = ast
        try:
            mask = cast(np.ndarray, (values >= low) & (values <= high))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"cannot compare column values with BETWEEN bounds {low!r} AND {high!r}"
            ) from exc
        if negate:
            return cast(np.ndarray, ~mask & _not_null_like(values))
        return mask
    if kind == "isnull":
        _, _, negate = ast
        if np.issubdtype(values.dtype, np.floating):
            mask = np.isnan(values)
        else:
            mask = np.asarray([value is None for value in values], dtype=bool)
        return ~mask if negate else mask
    raise ValueError(f"Invalid AST node: {kind}")


__all__ = [
    "evaluate_where",
    "normalize_where_syntax",
    "parse_where_expression",
    "parse_where_literal",
    "tokenize_where_expression",
    "where_columns_from_ast",
]
