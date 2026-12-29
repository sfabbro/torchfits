"""One column in every form in which Python has it (NumPy, PyTorch, lists, Arrow, pandas,
polars, Astropy), of every type, with missing values at every place, through every way to
write a table. Astropy reads the files, and the bytes tell which cells are nulls."""

from __future__ import annotations

import warnings

import pytest
import torch

import torchfits
from torchfits import table

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
fits = pytest.importorskip("astropy.io.fits")

VALUES = {
    "bool": [True, False, True, True],
    "int8": [1, -128, 127, 3],
    "uint8": [0, 255, 3, 4],
    "int16": [-32768, 32767, 5, 6],
    "uint16": [0, 65535, 5, 6],
    "int32": [-(2**31), 2**31 - 1, 5, 6],
    "uint32": [0, 2**32 - 1, 5, 6],
    "int64": [-(2**63), 2**63 - 1, 2**53 + 1, 6],
    "uint64": [0, 2**64 - 1, 2**53 + 1, 6],
    "float32": [1.5, -0.0, float("inf"), 1e-40],
    "float64": [1.5, -0.0, float("-inf"), 1e-310],
    "str": ["a", "", "long text", "b"],
    "complex64": [1 + 2j, 3 - 1j, 0j, 1j],
    "complex128": [1 + 2j, 3 - 1j, 0j, 1j],
}
MISSING = {"none": [], "second": [1], "first": [0], "most": [0, 1, 3], "all": range(4)}
TNULL = 77


def numpy_forms(kind, cells, nulls):
    """What NumPy, PyTorch, Astropy and Python have for these cells."""
    astropy = pytest.importorskip("astropy.table")
    fill = {"str": "x", "bool": False}.get(kind, 0)
    filled = [fill if cell is None else cell for cell in cells]
    array = np.array(filled) if kind == "str" else np.array(filled, kind)
    yield "masked", np.ma.MaskedArray(array, nulls)
    yield "list", list(cells)
    yield "tuple", tuple(cells)
    objects = np.empty(len(cells), object)
    objects[:] = cells
    yield "objects", objects
    if any(nulls):
        yield "astropy", astropy.MaskedColumn(array, mask=nulls)
        return
    yield "astropy", astropy.Column(array)
    yield "numpy", array
    yield "every second", np.repeat(array, 2)[::2]
    if kind == "str":
        yield "bytes", array.astype("S")
        return
    yield "big endian", array.astype(array.dtype.newbyteorder(">"))
    yield "torch", torch.from_numpy(array.copy())


def arrow_forms(kind, cells):
    typ = {"str": pa.string(), "bool": pa.bool_()}.get(kind) or getattr(pa, kind)()
    array = pa.array(cells, typ)
    yield "arrow", array
    yield "chunks", pa.chunked_array([array[:1], array[1:]])
    yield "a part", pa.concat_arrays([array[2:], array, array])[2 : 2 + len(cells)]
    yield "categories", array.dictionary_encode()
    if kind == "str":
        yield "large", array.cast(pa.large_string())
        yield "views", array.cast(pa.string_view())


def pandas_forms(kind, cells, has_nulls):
    pd = pytest.importorskip("pandas")
    name = {"bool": "boolean", "str": "string"}.get(kind)
    name = name or kind.capitalize().replace("Uint", "UInt")
    yield "pandas", pd.Series(pd.array(cells, dtype=name))
    (_, array), *_ = arrow_forms(kind, cells)
    yield "pandas of Arrow", pd.Series(array, dtype=pd.ArrowDtype(array.type))
    yield "pandas objects", pd.Series(cells, dtype=object)
    if kind == "str" or not has_nulls:
        yield "pandas categories", pd.Series(pd.Categorical(cells))


def polars_forms(kind, cells):
    pl = pytest.importorskip("polars")
    name = {"bool": "Boolean", "str": "String"}.get(kind)
    name = name or kind.capitalize().replace("Uint", "UInt")
    yield "polars", pl.Series("x", cells, dtype=getattr(pl, name))
    if kind == "str":
        yield "polars categories", pl.Series("x", cells, dtype=pl.Categorical)


def rows(column):
    return {"x": column, "y": np.arange(len(column), dtype="i4")}


def some_rows(kind, **options):
    """Rows of the same type, for a file that gets the column later."""
    values = VALUES[kind]
    is_text = kind == "str"
    array = np.array(["long text"] * 4) if is_text else np.array(values, kind)
    if np.issubdtype(array.dtype, np.integer):
        options["schema"] = {"x": {"tnull": TNULL}}
    return rows(array), options


def by_write(path, column, kind):
    table.write(path, rows(column))


def by_write_of_a_dict(path, column, kind):
    torchfits.write(path, rows(column))


def by_writer(path, column, kind):
    with table.writer(path) as writer:
        writer.write(rows(column))


def by_a_later_batch(path, column, kind):
    first, options = some_rows(kind)
    with table.writer(path, **options) as writer:
        writer.write(first)
        writer.write(rows(column))
    table.delete_rows(path, slice(0, 4), hdu=1)


def by_new_column(path, column, kind):
    table.write(path, {"y": np.arange(len(column), dtype="i4")})
    table.insert_column(path, "x", column, hdu=1)


def by_append(path, column, kind):
    first, options = some_rows(kind)
    table.write(path, first, **options)
    table.append_rows(path, rows(column), hdu=1)
    table.delete_rows(path, slice(0, 4), hdu=1)


def by_update(path, column, kind):
    first, options = some_rows(kind)
    table.write(path, first, **options)
    table.update_rows(path, {"x": column}, row_slice=slice(0, 4), hdu=1)


def by_replaced_column(path, column, kind):
    first, options = some_rows(kind)
    table.write(path, first, **options)
    table.replace_column(path, "x", column, hdu=1)


WAYS = [
    by_write,
    by_write_of_a_dict,
    by_writer,
    by_a_later_batch,
    by_new_column,
    by_append,
    by_update,
    by_replaced_column,
]


def stored(path):
    """The cells of the column, with None for the nulls of the file."""
    with fits.open(path) as file:
        hdu = file[1]
        at = hdu.columns.names.index("x")
        form, null = str(hdu.columns[at].format), hdu.header.get(f"TNULL{at + 1}")
        width = hdu.header["NAXIS1"]
        first = sum(column.dtype.itemsize for column in hdu.columns[:at])
        size = hdu.columns[at].dtype.itemsize
        found = [cell.item() for cell in np.asarray(hdu.data["x"])]
        data = path.read_bytes()[hdu._data_offset :]
    for row in range(len(found)):
        cell = data[row * width + first :][:size]
        if form.endswith("L"):
            assert cell in (b"T", b"F", b"\0")
            is_null = cell == b"\0"
        else:
            is_null = null is not None and null == int.from_bytes(
                cell, "big", signed=size > 1
            )
        if is_null:
            found[row] = None
    return form, found


def is_same(kind, wanted, found):
    if wanted is None:  # texts have a blank, and floating point numbers have NaN
        return found is None or found != found or not str(found).strip()
    if found is None or isinstance(found, bool) != (kind == "bool"):
        return False
    if kind.startswith("float"):
        wanted = np.dtype(kind).type(wanted)
        return bool(wanted == found and np.signbit(wanted) == np.signbit(found))
    return wanted == (found.rstrip() if kind == "str" else found)


@pytest.mark.parametrize("missing", MISSING)
@pytest.mark.parametrize("kind", VALUES)
def test_every_form(tmp_path, kind, missing):
    cells = list(VALUES[kind])
    for at in MISSING[missing]:
        cells[at] = None
    nulls = [cell is None for cell in cells]
    forms = [*numpy_forms(kind, cells, nulls)]
    if not kind.startswith("complex"):
        forms += arrow_forms(kind, cells)
        forms += pandas_forms(kind, cells, any(nulls))
        forms += polars_forms(kind, cells)
    wrong = []
    for name, column in forms:
        for way in WAYS:
            if name == "pandas categories" and way is by_a_later_batch:
                continue  # its categories are int64, whatever the values were
            path = tmp_path / "t.fits"
            path.unlink(missing_ok=True)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    way(path, column, kind)
            except Exception as exc:
                wrong.append(f"{name}, {way.__name__}: {exc!r}"[:200])
                continue
            form, found = stored(path)
            if not all(is_same(kind, *pair) for pair in zip(cells, found, strict=True)):
                wrong.append(f"{name}, {way.__name__}: {form} {found}, not {cells}")
    assert not wrong, "\n".join(wrong)
