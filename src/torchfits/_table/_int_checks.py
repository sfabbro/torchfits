"""Range checks of values written to an integer column, shared by every
table writer: the row mutations and the column writes
(:mod:`torchfits._table._mutation_coerce`) and ``table.write`` /
``table.writer`` (``_check_integer_payload``). Torch-free, as the writers
that use them are.
"""

from __future__ import annotations

import re
from typing import Any

from .._int_codes import CODE_RANGE, CONVENTION_OFFSET, ascii_iw_bounds
from ..fits_schema import parse_tform
from ._scaled_int import count_outside_int64, exact_stored_codes
from .._warn import warn_caller
from .._numpy import np

_ASCII_INTEGER_TFORM = re.compile(r"\s*I\s*(\d+)\s*", re.IGNORECASE)


def _ascii_integer_field_bounds(tform: Any) -> tuple[int, int] | None:
    """``(low, high)`` of an ASCII-table ``Iw`` field (see ``ascii_iw_bounds``),
    or None for any other TFORM."""
    match = _ASCII_INTEGER_TFORM.fullmatch(str(tform))
    if match is None or int(match.group(1)) < 1:
        return None
    return ascii_iw_bounds(int(match.group(1)))


def _check_numeric_coercion(
    col_name: str,
    arr: Any,
    tform: Any,
    unsigned_dtype: str | None = None,
    scaling: tuple[float, float] | None = None,
    *,
    ascii_table: bool = False,
) -> Any:
    """Check *arr* against an integer-TFORM column before anything is written.

    A value the column cannot hold is refused with ValueError: CFITSIO writes
    the rows before it reports the overflow, which left the file modified
    behind the error (update_rows) or failed with an opaque RuntimeError
    (append_rows / insert_rows). Float values (and any value for a scaled
    column) are checked the way CFITSIO converts them: ``(value - TZERO) /
    TSCAL`` must fall in the stored type's range, then is truncated toward
    zero (unscaled column, warned about when it drops a fraction) or rounded
    half away from zero (TSCAL/TZERO, including the unsigned conventions).

    Returns the exact int64 stored codes when an integer payload of a scaled
    ``K`` column needs them (see ``exact_stored_codes``), else None: the
    writers must store those codes as given, without TSCAL/TZERO.
    """
    if not tform:
        return None
    info = parse_tform(tform)
    code = "" if info.vla else info.code or ""
    if code not in CODE_RANGE:
        return None
    if arr.dtype.kind not in {"f", "i", "u"}:
        return None
    # The range the column holds: stored codes (an ASCII field's width, or
    # the binary code's range) for a scaled column, else the values: the
    # codes shifted by an unsigned convention's TZERO.
    field = _ascii_integer_field_bounds(tform) if ascii_table else None
    low, high = field or CODE_RANGE[code]
    if scaling is not None:
        scale, zero = scaling
        label = (
            f"the stored range of '{tform}' once scaled as "
            f"(value - {zero!r}) / {scale!r}"
        )
    else:
        scale, zero = 1.0, 0.0
        label = f"[{low}, {high}]"
        if unsigned_dtype is not None:
            low += CONVENTION_OFFSET[code]
            high += CONVENTION_OFFSET[code]
            label = f"[{low}, {high}] ({unsigned_dtype})"

    exact = None
    if arr.dtype.kind != "f" and scaling is None:
        if arr.dtype.kind == "u":
            out_of_range = int(np.count_nonzero(arr > high))
        else:
            out_of_range = int(np.count_nonzero((arr > high) | (arr < low)))
    elif code == "K" and (exact := exact_stored_codes(arr, scale, zero)) is not None:
        # Integers past 2**53: judged on the exact codes, which the writers
        # then store as given.
        out_of_range = count_outside_int64(exact)
    else:
        # CFITSIO's window: the stored value (scaled or not) is rounded or
        # truncated, so up to 0.49 past either end still fits. A bound that
        # float64 rounds outward (2**63 - 1 -> 2**63) is exclusive.
        values = np.asarray(arr, dtype=np.float64)
        finite = values[np.isfinite(values)]
        n_infinite = int(np.count_nonzero(np.isinf(values)))
        if scaling is None:
            stored = finite
        elif scale == 0.0:
            # Every stored code reads back as TZERO, and CFITSIO divides by
            # the zero scale: no value can be written.
            stored = np.full(finite.shape, np.inf)
        else:
            stored = (finite - zero) / scale
        lo, hi = float(low) - 0.49, float(high) + 0.49
        too_low = stored <= lo if float(low) < low else stored < lo
        too_high = stored >= hi if float(high) > high else stored > hi
        out_of_range = int(np.count_nonzero(too_low | too_high))
    if out_of_range:
        raise ValueError(
            f"Column '{col_name}' has integer FITS format '{tform}': "
            f"{out_of_range} value(s) fall outside {label}; nothing was written"
        )
    if exact is not None:
        return np.array(exact, dtype=np.int64).reshape(arr.shape)
    if arr.dtype.kind != "f":
        return None

    if n_infinite:
        # The callers have taken a NaN out as a null (_with_null_cells); an
        # infinity has no stored form.
        raise ValueError(
            f"Column '{col_name}' has integer FITS format '{tform}': "
            f"{n_infinite} infinite value(s) cannot be stored; nothing was written"
        )
    parts = []
    if scaling is None:
        non_integral = int(np.count_nonzero(finite != np.trunc(finite)))
        if non_integral:
            # Truncated toward zero (uint64 too: CFITSIO truncates and flips
            # the sign bit); the other unsigned conventions' TZERO rounds
            # half away from zero, and an ASCII field is the value printed
            # with no decimals (CFITSIO's "%w.0f": 1.5 is written as 2).
            truncates = not ascii_table and unsigned_dtype in (None, "uint64")
            how = "truncated toward zero" if truncates else "rounded to an integer"
            parts.append(f"{non_integral} non-integral value(s) will be {how}")
    if parts:
        warn_caller(
            f"Column '{col_name}' has integer FITS format '{tform}': "
            + " and ".join(parts)
            + ". Cast explicitly to silence this warning.",
        )
    return None


def not_finite_error(name: str, dtype: Any) -> ValueError:
    return ValueError(
        f"column {name!r}: a missing number (null or NaN) or an infinity cannot be "
        f"stored in {dtype} variable-length cells; nothing was written"
    )


def _check_vla_integers(name: str, cells: list[Any], dtype: Any) -> None:
    """Refuse a cell value that *dtype*, an integer cell dtype, cannot hold,
    and warn when a fraction is dropped (truncated toward zero), as for a
    scalar integer column (:func:`_check_numeric_coercion`)."""
    info = np.iinfo(dtype)
    fractions = 0
    for cell in cells:
        if not cell.size or cell.dtype.kind not in "iuf":
            continue
        if cell.dtype.kind == "f" and not np.isfinite(cell).all():
            raise not_finite_error(name, dtype)
        if cell.dtype.kind == "f":
            low, high = float(cell.min()), float(cell.max())
            fits = info.min - 1 < low and high < info.max + 1
        else:
            low, high = int(cell.min()), int(cell.max())
            fits = info.min <= low and high <= info.max
        if not fits:
            # The cell can hold the values of all rows: name only the wrong ones.
            if cell.dtype.kind == "f":
                cell = cell.astype(np.float64)
                wrong = cell[(cell <= info.min - 1) | (cell >= info.max + 1)]
            else:
                wrong = cell[(cell < info.min) | (cell > info.max)]
            low, high = wrong.min().item(), wrong.max().item()
            raise ValueError(
                f"column {name!r}: variable-length values [{low}, {high}] do "
                f"not fit its {dtype} cells [{info.min}, {info.max}]; nothing "
                "was written"
            )
        if cell.dtype.kind == "f":
            fractions += int(np.count_nonzero(cell != np.trunc(cell)))
    if fractions:
        _warn_vla_fractions(name, dtype, fractions, "truncated toward zero")


def _warn_vla_fractions(name: str, dtype: Any, count: int, how: str) -> None:
    """The ``RuntimeWarning`` for *count* non-integral values written to the
    *dtype* integer cells of variable-length column *name*."""
    warn_caller(
        f"Column '{name}' has {dtype} variable-length cells: {count} "
        f"non-integral value(s) will be {how}. Cast explicitly to silence "
        "this warning.",
    )
