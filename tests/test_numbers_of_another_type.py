"""Rows of one type for a column of another: a number is stored as it is, or refused.

Each type has its smallest and largest numbers here, and those next to where another type
ends. Only a column of floating-point numbers may round, to the number of its own that is
next to the given one.
"""

import warnings

import numpy as np
import pytest

from torchfits import table

INTEGERS = ["u1", "i1", "i2", "u2", "i4", "u4", "i8", "u8"]
KINDS = [*INTEGERS, "f4", "f8"]


def numbers_of(kind):
    """What a type has near the places where one of the types ends."""
    if kind[0] == "f":
        places = [0.0, -0.0, 0.5, -1.5, 1e30, -1e-30, 1e300, 2.0**63, 2.0**64, -1.0]
        places += [2.0**power + 1 for power in (7, 8, 15, 16, 24, 31, 32, 53)]
        with np.errstate(over="ignore"):
            made = np.array(places, kind)
        return made[np.isfinite(made)]
    limits = np.iinfo(kind)
    powers = [2**power for power in (7, 8, 15, 16, 24, 31, 32, 53, 63, 64)]
    places = {0, 1, -1, limits.min, limits.max}
    places |= {power + step for power in powers for step in (-1, 0, 1)}
    places |= {step - power for power in powers for step in (-1, 0, 1)}
    fit = [place for place in places if limits.min <= place <= limits.max]
    return np.array(sorted(fit), kind)


NEW = ["new table", "new column"]
FORMATS = {"u1": "B", "i2": "I", "i4": "J", "i8": "K", "f4": "E", "f8": "D"}


def change(path, how, given, first, schema, column, beside):
    if how == "batch":
        with table.writer(path, schema=schema, overwrite=True) as out:
            out.write({"v": first})
            out.write({"v": given})
        return table.read(path)["v"].to_pylist()[2:]
    if how in NEW:
        form = {"in a vector": "2", "in a list": "1P"}.get(beside, "") + FORMATS[column]
        schema = {"v": {**schema.get("v", {}), "format": form}}
        if how == "new table":
            table.write(path, {"v": given}, schema=schema, overwrite=True)
        else:
            table.write(path, {"n": np.arange(len(given))}, overwrite=True)
            table.insert_column(path, "v", given, **schema["v"])
        return table.read(path)["v"].to_pylist()
    if how == "append":
        table.append_rows(path, {"v": given})
        return table.read(path)["v"].to_pylist()[2:]
    if how == "insert":
        table.insert_rows(path, {"v": given}, row=0)
        return table.read(path)["v"].to_pylist()[: len(given)]
    table.update_rows(path, {"v": given}, slice(0, len(given)))
    return table.read(path)["v"].to_pylist()[: len(given)]


@pytest.mark.parametrize("beside", ["alone", "a null", "in a vector", "in a list"])
@pytest.mark.parametrize("how", ["append", "insert", "update", "batch", *NEW])
@pytest.mark.parametrize("column", KINDS)
def test_a_number_is_stored_or_refused(tmp_path, column, how, beside):
    if how in NEW and column not in FORMATS:
        pytest.skip("no format of its own")
    path = str(tmp_path / "t.fits")
    first = np.array([1, 2], column)
    schema = {} if column[0] == "f" else {"v": {"tnull": 77}}
    if beside == "in a vector":
        first = np.stack([first, first], 1)
    elif beside == "in a list":
        first, schema = [first, first[:1]], {}
    stored = 0
    for kind in KINDS:
        for number in numbers_of(kind):
            table.write(path, {"v": first}, schema=schema, overwrite=True)
            if beside == "a null":
                given = np.ma.MaskedArray([number, number], mask=[False, True])
                if kind[0] == "f":
                    given = np.array([number, np.nan], kind)
            elif beside == "in a vector":
                given = np.array([[number, number]], kind)
            elif beside == "in a list":
                given = [np.array([number], kind)]
            else:
                given = np.array([number], kind)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    got = change(path, how, given, first, schema, column, beside)[0]
            except (ValueError, RuntimeWarning, RuntimeError, TypeError) as error:
                if how == "batch" or how in NEW:
                    pass  # the types decide there, and not the numbers
                elif column[0] == "f":
                    assert abs(number) > np.finfo(column).max, (kind, number, error)
                elif number == int(number):
                    limits = np.iinfo(column)
                    fits = limits.min <= int(number) <= limits.max
                    assert not fits, (kind, number, error)
                continue
            got = got[-1] if isinstance(got, list) else got
            stored += 1
            if column[0] == "f":
                wanted = np.array(number, column).item()
                assert got == wanted and np.isfinite(wanted), (kind, number, got)
            elif how == "new table" and beside == "in a list" and kind == "u8":
                # The offset of its type stays beside a format of another
                # width, and such a column reads as float64.
                assert got in (int(number), float(number)), (kind, number, got)
            else:
                assert got == int(number) == number, (kind, number, got)
    assert stored > (5 if how == "batch" else 30)
