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

from torchfits._where import parse_where_expression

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
    if ast[0] in ("and", "or", "not"):
        return set().union(*(_names(part) for part in ast[1:]))
    return {ast[1]}


def _compares(ast: tuple) -> bool:
    if ast[0] in ("and", "or", "not"):
        return any(_compares(part) for part in ast[1:])
    return ast[0] != "isnull"


def _holds(ast: tuple, row: dict[str, Any], types: dict[str, pa.DataType]) -> bool:
    kind = ast[0]
    if kind == "and":
        return _holds(ast[1], row, types) and _holds(ast[2], row, types)
    if kind == "or":
        return _holds(ast[1], row, types) or _holds(ast[2], row, types)
    if kind == "not":
        # A missing value passes no comparison, and not its opposite either.
        if _compares(ast[1]) and any(_is_missing(row[name]) for name in _names(ast[1])):
            return False
        return not _holds(ast[1], row, types)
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
    ast = parse_where_expression(where)
    rows = table.select(sorted(_names(ast))).to_pylist()
    types = {field.name: field.type for field in table.schema}
    return [_holds(ast, row, types) for row in rows]


def select_rows(table: pa.Table, where: str) -> pa.Table:
    return table.filter(pa.array(where_mask(table, where), pa.bool_()))
