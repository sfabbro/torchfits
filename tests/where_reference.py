"""What ``where=`` has to select, decided row by row in plain Python.

It is slow and simple, so that the filters of the library have something to be
compared with that shares no code with them.
"""

from __future__ import annotations

import math
import operator
from typing import Any

import numpy as np
import pyarrow as pa

from torchfits._where import parse_for

_OPERATORS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def _is_missing(value: Any) -> bool:
    return value is None or isinstance(value, float) and math.isnan(value)


def _names(ast: tuple) -> set[str]:
    if ast[0] == "number":
        return set()
    parts = [part for part in ast[1:] if isinstance(part, tuple)]
    if ast[0] in ("cmp", "in", "between", "isnull", "holds", "column"):
        return {ast[1]}
    return set().union(*(_names(part) for part in parts))


def _compares(ast: tuple) -> bool:
    if ast[0] in ("and", "or", "not"):
        return any(_compares(part) for part in ast[1:])
    return ast[0] not in ("isnull", "undefined")


def _real(work: Any) -> Any:
    """``work`` with None for what has no result."""

    def result(*numbers: Any) -> Any:
        try:
            return work(*map(float, numbers))
        except (ValueError, ZeroDivisionError):
            return None

    return result


def _separation(ra: float, dec: float, other_ra: float, other_dec: float) -> float:
    ra, dec, other_ra, other_dec = map(math.radians, (ra, dec, other_ra, other_dec))
    a = math.sin((other_dec - dec) / 2) ** 2
    a += math.cos(dec) * math.cos(other_dec) * math.sin((other_ra - ra) / 2) ** 2
    return math.degrees(2 * math.asin(math.sqrt(min(1.0, a))))


def _rest(a: Any, b: Any) -> Any:
    if b == 0:
        return None
    if isinstance(a, float) or isinstance(b, float):
        return math.fmod(a, b)
    return abs(a) % abs(b) * (-1 if a < 0 else 1)


_WORK = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": _real(operator.truediv),
    "%": _rest,
    "**": _real(math.pow),
    "&": operator.and_,
    "|": operator.or_,
    "neg": operator.neg,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": lambda number: math.floor(number + 0.5),
    "min": min,
    "max": max,
    "angsep": _separation,
    "arcsin": _real(math.asin),
    "arccos": _real(math.acos),
    "arctan": _real(math.atan),
    "arctan2": _real(math.atan2),
}


def _number(ast: tuple, row: dict[str, Any]) -> Any:
    """The number of a formula, or None if it has none."""
    if ast[0] == "number":
        return ast[1]
    if ast[0] == "column":
        return None if _is_missing(row[ast[1]]) else row[ast[1]]
    numbers = [_number(part, row) for part in ast[1:]]
    if None in numbers:
        return None
    work = _WORK.get(ast[0]) or _real(getattr(math, ast[0]))
    return work(*numbers)


def _holds(
    ast: tuple, row: dict[str, Any], types: dict[str, pa.DataType]
) -> bool | None:
    """None if nobody knows, because a formula has no number."""
    kind = ast[0]
    if kind in ("and", "or"):
        both = [_holds(ast[1], row, types), _holds(ast[2], row, types)]
        if (kind == "or") in both:
            return kind == "or"
        return None if None in both else kind == "and"
    if kind == "not":
        # A missing value passes no comparison, and not its opposite either.
        if _compares(ast[1]) and any(_is_missing(row[name]) for name in _names(ast[1])):
            return False
        inner = _holds(ast[1], row, types)
        return None if inner is None else not inner
    if kind == "compare":
        left, right = _number(ast[1], row), _number(ast[3], row)
        if left is None or right is None:
            return None
        return bool(_OPERATORS[ast[2]](left, right))
    if kind == "undefined":
        return (_number(ast[1], row) is None) != ast[2]
    if kind == "holds":
        return row[ast[1]] is True
    name = ast[1]
    value = row[name]
    if kind == "isnull":
        return _is_missing(value) != ast[2]
    if _is_missing(value):
        return False

    def literal(given: Any) -> Any:
        if isinstance(value, str) or value is None:
            return given
        if isinstance(value, bool):
            return given if given in (0, 1) else {"true": 1, "false": 0}[given.lower()]
        number = float(given) if isinstance(given, str) else given
        if not isinstance(value, float):
            return number
        # A number finds the value that it looks like in a column of floats.
        return float(np.float32(number) if types[name] == pa.float32() else number)

    if kind == "cmp":
        return bool(_OPERATORS[ast[2]](value, literal(ast[3])))
    if kind == "in":
        return (value in [literal(one) for one in ast[2]]) != ast[3]
    assert kind == "between"
    return (literal(ast[2]) <= value <= literal(ast[3])) != ast[4]


def where_mask(table: pa.Table, where: str) -> list[bool]:
    names = [
        field.name
        for field in table.schema
        if pa.types.is_integer(field.type) or pa.types.is_floating(field.type)
    ]
    ast = parse_for(where, table.column_names, lambda: names, lambda name: ())
    rows = table.select(sorted(_names(ast))).to_pylist()
    types = {field.name: field.type for field in table.schema}
    return [_holds(ast, row, types) is True for row in rows]


def select_rows(table: pa.Table, where: str) -> pa.Table:
    return table.filter(pa.array(where_mask(table, where), pa.bool_()))
