"""Seeded fuzzing of complex columns and columns of bits, which Arrow has no type for.

The same cells go into a table as lists, arrays, tensors, records, and tables of Astropy
and pandas: into new tables, in batches, and appended, inserted and updated, and one
column of them for a new or another column. After every step, the file has to say what a
plain list of cells says. A form can be refused, but then the file stays as it was.
"""

from __future__ import annotations

import importlib
import math
import random

import _fuzz as fuzz
import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

astropy_table = importlib.import_module("astropy.table")

pytestmark = pytest.mark.fuzz

SOME = {
    "c8": [0j, 1.5 - 2j, -0.25j, 1e30 + 1j, 7],
    "c16": [0j, 0.1 - 1e-300j, 1e300j, 3 + 0.1j, -2.5],
    "bits": [True, False],
}


class Column:
    def __init__(self, chance):
        self.kind = chance.choice(list(SOME))
        shapes = (
            [(1,), (3,), (8,), (13,)] if self.kind == "bits" else [(), (2,), (2, 3)]
        )
        self.shape = chance.choice(shapes)
        self.count = math.prod(self.shape)
        self.nulls = 0 if self.kind == "bits" else chance.choice((0, 0, 0.3))

    def __repr__(self):
        return f"{self.kind}{list(self.shape)} nulls={self.nulls}"

    @property
    def schema(self):
        if self.kind == "bits":
            return {"format": f"{self.count}X"}
        dims = ",".join(map(str, reversed(self.shape)))
        dim = {"dim": f"({dims})"} if len(self.shape) > 1 else {}
        return {"format": f"{self.count}{'C' if self.kind == 'c8' else 'M'}", **dim}

    def cells(self, chance, rows):
        def value():
            return (
                None if chance.random() < self.nulls else chance.choice(SOME[self.kind])
            )

        return [[value() for _ in range(self.count)] for _ in range(rows)]

    def nested(self, flat):
        for size in reversed(self.shape[1:]):
            flat = [flat[at : at + size] for at in range(0, len(flat), size)]
        return flat if self.shape else flat[0]

    def array(self, cells):
        """The cells as an array, and where they have nulls."""
        missing = np.array([[one is None for one in cell] for cell in cells], bool)
        filled = [[0 if one is None else one for one in cell] for cell in cells]
        dtype = "?" if self.kind == "bits" else self.kind
        shape = (len(cells), *self.shape)
        return np.array(filled, dtype).reshape(shape), missing.reshape(shape)


def with_nan(column, cells):
    values, missing = column.array(cells)
    if missing.any():
        values[missing] = complex(math.nan, math.nan)
    return values


def in_lists(columns, cells, chance):
    return {n: [c.nested(cell) for cell in cells[n]] for n, c in columns.items()}


def in_arrays(columns, cells, chance):
    whole = {}
    for name, column in columns.items():
        values, missing = column.array(cells[name])
        whole[name] = np.ma.MaskedArray(values, missing) if missing.any() else values
    return whole


def in_tensors(columns, cells, chance):
    return {n: torch.from_numpy(with_nan(c, cells[n])) for n, c in columns.items()}


def in_records(columns, cells, chance):
    whole = {n: with_nan(c, cells[n]) for n, c in columns.items()}
    made = np.zeros(
        len(next(iter(cells.values()))),
        [(name, value.dtype, value.shape[1:]) for name, value in whole.items()],
    )
    for name, value in whole.items():
        made[name] = value
    return made


def in_astropy(columns, cells, chance):
    whole = {}
    for name, column in columns.items():
        values, missing = column.array(cells[name])
        if missing.any():
            values = astropy_table.MaskedColumn(values, mask=missing)
        whole[name] = values
    return astropy_table.Table(whole)


def in_pandas(columns, cells, chance):
    pandas = pytest.importorskip("pandas")
    whole = {}
    for name, column in columns.items():
        values = with_nan(column, cells[name])
        listed = list(values) if column.shape else values
        typ = object if column.shape else values.dtype
        whole[name] = pandas.Series(listed, dtype=typ)
    return pandas.DataFrame(whole)


FORMS = {
    form.__name__[3:]: form
    for form in (in_lists, in_arrays, in_tensors, in_records, in_astropy, in_pandas)
}
# Those that nothing may refuse.
TYPED = ["arrays", "tensors", "records", "astropy"]


def check(path, columns, model, story):
    got = torchfits.read(path, hdu=1, mode="table")
    assert list(got) == list(columns), story
    for name, column in columns.items():
        wanted = with_nan(column, model[name])
        found = np.asarray(got[name])
        assert found.dtype == wanted.dtype, (name, column, story)
        found = found.reshape(wanted.shape)
        for part in (np.real, np.imag):
            assert np.array_equal(
                part(found).astype("f8"), part(wanted).astype("f8"), equal_nan=True
            ), (name, column, story)


def rows_of(columns, cells, chance, story):
    form = chance.choice(list(FORMS))
    story[-1] += f" {form}"
    return form, FORMS[form](columns, cells, chance)


def refused(path, change, story, form):
    """Whether the change was refused, which leaves the file as it was."""
    with open(path, "rb") as file:
        before = file.read()
    try:
        change()
    except (TypeError, ValueError) as error:
        story[-1] += f" refused: {type(error).__name__} {error}"
        with open(path, "rb") as file:
            assert file.read() == before, story
        assert form not in TYPED, story
        return True
    return False


def another_column(path, columns, model, chance, story):
    count = len(next(iter(model.values())))
    is_new = chance.random() < 0.5
    name = f"n{len(columns)}" if is_new else chance.choice(list(columns))
    column = Column(chance) if is_new else columns[name]
    cells = {name: column.cells(chance, count)}
    story.append(f"{'insert' if is_new else 'replace'} {name} {column}")
    form, rows = rows_of({name: column}, cells, chance, story)
    given = column.schema if is_new or chance.random() < 0.5 else {}
    at = chance.randint(0, len(columns)) if is_new else list(columns).index(name)

    def change():
        if is_new:
            table.insert_column(path, name, rows[name], index=at, **given)
        else:
            table.replace_column(path, name, rows[name], **given)

    if refused(path, change, story, form):
        return columns, model
    names = [other for other in columns if other != name]
    names.insert(at, name)
    columns, model = {**columns, name: column}, {**model, **cells}
    return {n: columns[n] for n in names}, {n: model[n] for n in names}


def a_story(path, seed):
    chance = random.Random(seed)
    columns = {f"c{i}": Column(chance) for i in range(chance.randint(1, 3))}
    story = [f"seed {seed}"]
    schema = {name: column.schema for name, column in columns.items()}

    def some(least=0):
        rows = chance.randint(least, 4)
        return {name: column.cells(chance, rows) for name, column in columns.items()}

    model = some(1)
    story.append("write")
    if chance.random() < 0.5:
        _, rows = rows_of(columns, model, chance, story)
        table.write(path, rows, schema=schema, overwrite=True)
    else:
        with table.writer(path, schema=schema, overwrite=True) as out:
            out.write(rows_of(columns, model, chance, story)[1])
            for _ in range(chance.randint(0, 3)):
                story.append("batch")
                more = some()
                out.write(rows_of(columns, more, chance, story)[1])
                model = {name: model[name] + more[name] for name in columns}
    check(path, columns, model, story)
    for _ in range(5):
        count = len(next(iter(model.values())))
        if chance.random() < 0.3:
            columns, model = another_column(path, columns, model, chance, story)
            check(path, columns, model, story)
            continue
        what = chance.choice(("append", "append", "insert", "update"))
        more = some(1 if what == "update" else 0)
        size = len(next(iter(more.values())))
        if what == "update" and size > count:
            continue
        at = chance.randint(0, count - size if what == "update" else count)
        story.append(f"{what} {size} at {at}")
        form, rows = rows_of(columns, more, chance, story)
        change = {
            "append": lambda: table.append_rows(path, rows),
            "insert": lambda: table.insert_rows(path, rows, row=at),
            "update": lambda: table.update_rows(path, rows, slice(at, at + size)),
        }[what]
        if refused(path, change, story, form):
            continue
        start = count if what == "append" else at
        end = at + size if what == "update" else start
        model = {
            name: model[name][:start] + more[name] + model[name][end:]
            for name in columns
        }
        check(path, columns, model, story)
    return story


@pytest.mark.parametrize("seed", fuzz.seeds(40))
def test_complex_numbers_and_bits(tmp_path, seed):
    a_story(str(tmp_path / "rows.fits"), seed)
