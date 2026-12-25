"""The settings of a ``schema=`` entry of ``table.write`` and ``table.writer``.

A column's entry is a dict of its FITS column settings, each by its short
name or by its card's name: ``format``/``tform``, ``unit``/``tunit``,
``null``/``tnull``, ``bscale``/``tscal``, ``bzero``/``tzero`` and
``dim``/``tdim``. A setting given as None is no setting. The writers took
``tscal`` and ``tzero`` through their checks (``_validate_schema_numerics``)
and then wrote no card for them, failed with ``std::bad_cast`` on a None
value (and on text cells under a ``tform`` of ``PA``, which ``format``
took), and ignored any other key -- a typo such as ``nul`` -- without a
word, as they ignored an entry for a column the data does not have.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Optional
from .._warn import warn_caller

# Each key of a schema entry, and the setting it names.
SCHEMA_KEYS: dict[str, str] = {
    "format": "format",
    "tform": "format",
    "unit": "unit",
    "tunit": "unit",
    "null": "null",
    "tnull": "null",
    "bscale": "bscale",
    "tscal": "bscale",
    "bzero": "bzero",
    "tzero": "bzero",
    "dim": "dim",
    "tdim": "dim",
}
# The writers read the scaling by these names only.
_RENAMED = {"tscal": "bscale", "tzero": "bzero"}
_KNOWN = "format/tform, unit/tunit, null/tnull, bscale/tscal, bzero/tzero, dim/tdim"


def _same(a: Any, b: Any) -> bool:
    try:
        return bool(a == b)
    except Exception:  # an array, or a value that does not compare
        return a is b


def checked_schema(schema: Any) -> Optional[dict[str, dict[str, Any]]]:
    """*schema* (the ``schema=`` of a table writer) with each entry checked
    to be a dict of the settings above, keyed by column name (a string).

    Raises ``TypeError`` for a schema or an entry that is no dict, and
    ``ValueError`` for two entries of one column name, for an unknown key
    (naming the column and the key), and for one setting given under both
    its names with different values. An entry comes back with one key per
    setting, the name it was given by (the first, when both names give the
    same value), except ``tscal`` and ``tzero``, which come back as
    ``bscale`` and ``bzero``; a None value is dropped, and an entry of None
    is an empty one."""
    if schema is None:
        return None
    if not isinstance(schema, Mapping):
        raise TypeError(
            "schema= must be a dict of column name -> dict of column "
            f"settings, not {type(schema).__name__}"
        )
    out: dict[str, dict[str, Any]] = {}
    for name, meta in schema.items():
        column = str(name)
        if column in out:
            raise ValueError(f"schema= has two entries for column {column!r}")
        if meta is None:
            out[column] = {}
            continue
        if not isinstance(meta, Mapping):
            raise TypeError(
                f"schema= entry of column {column!r} must be a dict of column "
                f"settings ({_KNOWN}), not {type(meta).__name__}"
            )
        entry: dict[str, Any] = {}
        given: dict[str, tuple[str, Any]] = {}
        for key, value in meta.items():
            if not isinstance(key, str) or key not in SCHEMA_KEYS:
                raise ValueError(
                    f"schema= entry of column {column!r} has an unknown key "
                    f"{key!r}; a column takes {_KNOWN}"
                )
            if value is None:
                continue
            setting = SCHEMA_KEYS[key]
            if setting in given:
                first, earlier = given[setting]
                if not _same(earlier, value):
                    raise ValueError(
                        f"schema= entry of column {column!r} gives its "
                        f"{setting} twice: {first}={earlier!r} and "
                        f"{key}={value!r}; give one"
                    )
                continue
            given[setting] = (key, value)
            entry[_RENAMED.get(key, key)] = value
        out[column] = entry
    return out


def warn_unknown_schema_columns(
    schema: Optional[Mapping[str, Any]], columns: Iterable[Any]
) -> None:
    """A ``UserWarning`` for each entry of *schema* that names no column of
    *columns* (the written table's column names): its settings are not
    applied. Names match exactly, as the writers match them."""
    if not schema:
        return
    names = [str(column) for column in columns]
    have = set(names)
    missing = [str(name) for name in schema if str(name) not in have]
    if not missing:
        return
    folded: dict[str, list[str]] = {}
    for column in names:
        folded.setdefault(column.strip().lower(), []).append(column)
    for name in missing:
        near = folded.get(name.strip().lower(), [])
        hint = f" (names match exactly: {near[0]!r}?)" if len(near) == 1 else ""
        warn_caller(
            f"schema= has an entry for column {name!r}, which the table does "
            f"not have{hint}; its settings are not applied",
            UserWarning,
        )
