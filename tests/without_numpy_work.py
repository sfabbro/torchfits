"""Writes, changes and reads files of every kind. ``test_without_numpy.py`` runs this with NumPy and
in a process that has none: both must leave the same files and print the same results.

Usage: ``python without_numpy_work.py FOLDER``
"""

import contextlib
import io
import os
import re
import sys
import warnings

import pyarrow as pa
import torch

import torchfits
import torchfits.table as table
from torchfits.cli.main import main
from torchfits.where import evaluate_where, parse_where_expression

COLUMNS = {
    "A": torch.arange(5),
    "B": torch.arange(5) / 7,
    "C": torch.arange(15, dtype=torch.float32).reshape(5, 3),
    "D": torch.arange(30, dtype=torch.int16).reshape(5, 2, 3),
    "F": torch.tensor([True, False, True, True, False]),
    "S": ["a", "bb", "ccc", "", "e"],
    "T": [b"a", b"bb", b"ccc", b"", b"e"],
    "U": torch.arange(40000, 40005).to(torch.uint16),
    "V": [torch.arange(i) for i in range(5)],
    "Y": torch.arange(-2, 3).to(torch.int8),
    "Z": torch.complex(torch.arange(5.0), torch.ones(5)),
}
LISTS = {
    "I": [1, 2, 3],
    "K": [2**63 + 1, 2**64 - 1, 2**63],
    "R": [1.5, 2, -3],
    "M": [[1, 2], [3, 4], [5, 6]],
    "N": [1, None, 3],
    "P": [2**60 + 1, None, 3],
    "Q": [True, None, False],
    "S": ["x", None, "zzz"],
    "V": [[1, 2], [], [3.5]],
    "W": [1 + 2j, 0j, None],
}


def arrow() -> pa.Table:
    one = {
        "i": pa.array([1, 2, None], pa.int32()),
        "u": pa.array([1, None, 2**32 - 1], pa.uint32()),
        "x": pa.array([1.5, None, 3.0], pa.float32()),
        "d": pa.array([1.0, 2.0, 3.0]),
        "s": ["a", "bcd", None],
        "t": ["a", "bcd", "ef"],
        "b": [True, None, False],
        "l": pa.array([[1, 2], [3], []], pa.list_(pa.int64())),
        "v": pa.array([[1, 2], None, [3, None]], pa.list_(pa.int16(), 2)),
        "w": pa.array([[1.5, 2], [3, 4], [5, 6]], pa.list_(pa.float64(), 2)),
        "c": pa.array([["a", "bc"], ["d", ""], ["ef", "g"]], pa.list_(pa.string(), 2)),
    }
    return pa.table(one)


def images(p) -> None:
    pixels = torch.arange(1200).reshape(30, 40)
    for (
        name
    ) in "uint8 int8 int16 uint16 int32 uint32 int64 uint64 float32 float64".split():
        torchfits.write(p(f"{name}.fits"), pixels.to(getattr(torch, name)))
    wide = pixels.to(torch.float32) / 3
    for name in "RICE_1 GZIP_1 GZIP_2 HCOMPRESS_1 BZIP2_1".split():
        level = {} if name == "GZIP_1" else {"dither_seed": 1}
        torchfits.write(p(f"{name}.fits"), wide, compress=name, **level)
    torchfits.write(p("plio.fits"), pixels.to(torch.int16), compress="PLIO_1")
    short = pixels.to(torch.int16)
    torchfits.write(
        p("i2f.fits"), short, compress=True, int_to_float=True, dither_seed=1
    )
    torchfits.write(p("robust.fits"), wide, quantize="robust")
    torchfits.write(p("turned.fits"), wide.T.flip(0), {"EXPTIME": 1.5, "OK": True})
    torchfits.write(p("list.fits"), {"data": pixels[:2], "header": {"A": 1}})
    torchfits.write(p("many.fits"), [pixels, wide, wide + 1])
    torchfits.insert_hdu(p("many.fits"), wide, 1)
    torchfits.replace_hdu(p("many.fits"), 2, pixels)
    torchfits.delete_hdu(p("many.fits"), 3)
    torchfits.insert_hdu(p("many.fits"), {k: COLUMNS[k] for k in "ACS"}, 3)
    torchfits.write_subset(p("float32.fits"), [[1.5, 2.5]], (3, 4))
    torchfits.write_subset(p("int16.fits"), torch.ones(2, 2, dtype=torch.int16), (0, 0))
    torchfits.update_header(p("float32.fits"), {"NEW": (3, "a number")})
    for name, dtype in (("s1", torch.float32), ("s2", torch.uint16)):
        with torchfits.image.writer(p(f"{name}.fits"), (30, 40), dtype) as out:
            out.write(wide[:10].to(dtype))
            out.write(wide[20:].to(dtype), start=(20, 0))
    with torchfits.image.writer(
        p("s3.fits"), (30, 40), torch.int16, compress=True
    ) as out:
        out.write(pixels[:10].to(torch.int16))
        out.write(pixels[10:].to(torch.int16))


def tables(p) -> None:
    table.write(p("tensors.fits"), COLUMNS)
    table.write(p("lists.fits"), LISTS)
    table.write(p("arrow.fits"), arrow())
    table.write(
        p("robust_table.fits"),
        {"B": COLUMNS["B"], "A": COLUMNS["A"]},
        quantize="robust",
    )
    text = {"A": [1, 2, 3], "B": [1.5, None, 3], "S": ["x", "yy", "z"]}
    table.write(
        p("ascii.fits"), text, table_type="ascii", schema={"B": {"tnull": "NULL"}}
    )
    big = {"A": torch.arange(5000), "S": [str(i) for i in range(5000)]}
    table.write(p("packed.fits"), big, compress=True)
    torchfits.write(p("dict.fits"), {k: COLUMNS[k] for k in "ABCFSUVYZ"})
    stored = {"I": {"format": "1J", "tnull": -1}, "R": {"bscale": 0.5, "format": "1I"}}
    table.write(p("schema.fits"), {k: LISTS[k] for k in "IR"}, schema=stored)
    with table.writer(p("stream.fits"), quantize={"B": "robust"}) as out:
        out.write({k: COLUMNS[k] for k in "ABFSUV"})
        out.write({k: COLUMNS[k] for k in "ABFSUV"})
    with table.writer(p("stream2.fits")) as out:
        out.write(arrow())
        out.write(arrow())

    several = {"S": [["ab", "c"], ["", None]], "N": [1, 2]}
    for write, name in ((table.write, "several.fits"), (torchfits.write, "dict2.fits")):
        write(p(name), several)
        table.append_rows(p(name), several)
        table.update_rows(p(name), {"S": [["d", "ef"]]}, slice(1, 2))
        table.replace_column(p(name), "S", several["S"] * 2)
    with table.writer(p("stream3.fits")) as out:
        for texts in (["ab", "cde"], ["f", "g"]):
            out.write({"S": [texts], "N": [1]})
    vectors = pa.table(
        {
            "I": pa.array([[1, 2], [3, None]], pa.list_(pa.int32(), 2)),
            "F": pa.array([[1, 2], None], pa.list_(pa.float32(), 2)),
        }
    )
    table.write(p("vectors.fits"), vectors)
    torchfits.write(p("vectors2.fits"), vectors)

    path = p("changed.fits")
    table.write(
        path,
        {**COLUMNS, "N": LISTS["N"] + [4, 5]},
        schema={"N": {"format": "1J", "tnull": 9}},
    )
    row = {k: v[:1] for k, v in COLUMNS.items()}
    table.append_rows(path, {**row, "N": [None]})
    table.append_rows(path, {**row, "A": [7], "B": [0.5], "U": [65535], "N": [3]})
    table.insert_rows(path, {**row, "F": [None], "N": [1]}, row=1)
    table.update_rows(path, {"A": [5, 6], "S": ["q", "r"], "U": [1, 2]}, slice(2, 4))
    table.update_rows(path, {"N": [None, 8], "V": [[1], [2, 3]]}, slice(0, 2))
    table.insert_column(path, "X", [1.5] * 8)
    table.insert_column(path, "XX", [1, None] * 4, tnull=-5, format="1J")
    table.replace_column(path, "X", torch.arange(8.0))
    table.replace_column(path, "S", ["abc", "d"] * 4)
    table.rename_columns(path, {"C": "CC"})
    table.drop_columns(path, ["Y"])
    table.delete_rows(path, slice(3, 5))


def commands(p) -> None:
    pairs = [
        ["stats", p("float32.fits"), "-f", "json"],
        ["diff", p("float32.fits"), p("float64.fits")],
        ["diff", p("arrow.fits"), p("stream2.fits")],
        ["diff", p("lists.fits"), p("lists.fits")],
        ["info", p("many.fits")],
        [
            "arith",
            p("int16.fits"),
            "--op",
            "mul",
            "--value",
            "1000",
            "-o",
            p("mul.fits"),
        ],
        [
            "arith",
            p("int64.fits"),
            "--op",
            "sub",
            "--value",
            "0.5",
            "-o",
            p("sub.fits"),
        ],
        ["arith", p("uint8.fits"), p("int32.fits"), "--op", "add", "-o", p("add.fits")],
        ["cutout", p("float32.fits"), p("cutout.fits"), "--box", "1,2,9,9"],
        ["convert", p("lists.fits"), p("lists.vot"), "--columns", "I,R,M,N,Q,S,V"],
        ["convert", p("arrow.fits"), p("arrow.vot"), "--columns", "i,u,x,s,b,l,v,w"],
        ["convert", p("tensors.fits"), p("some.fits"), "--where", "A > 2"],
        ["decompress", p("GZIP_2.fits"), "-o", p("plain.fits")],
    ]
    for arguments in pairs:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = main(arguments)
            except SystemExit as error:
                code = error.code
        print(arguments[0], code, out.getvalue())


def results(p) -> None:
    for name in sorted(os.listdir(p(""))):
        if not name.endswith(".fits") or name in ("packed.fits",):
            continue
        for hdu in range(torchfits.read_num_hdus(p(name))):
            print(name, hdu, list(torchfits.read_header(p(name), hdu).items()))
            data = torchfits.read(p(name), hdu)
            print(data)
            if isinstance(data, dict):
                try:
                    rows = table.read(p(name), hdu, include_fits_metadata=True)
                except NotImplementedError as error:  # Arrow has no complex numbers
                    print(error)
                else:
                    print(rows.schema, rows.to_pydict())
    path, some = p("tensors.fits"), ["A", "B", "D", "S", "T", "V"]
    where = "A > 1 AND B < 0.5 OR S = 'a'"
    print(table.read(path, where=where, columns=some).to_pydict())
    print(table.read_torch(path, row_slice=(1, 3), columns=some))
    print([x.to_pydict() for x in table.scan(path, batch_size=2, columns=some)])
    print(torchfits.read_cutouts(p("float32.fits"), 0, [(0, 0), (3, 4)], 5))
    test = parse_where_expression("A > 1 AND A != 3 OR A IN (0, 9)")
    print(torch.as_tensor(evaluate_where(test, {"A": COLUMNS["A"]})))
    where = "A & 1 == 1 OR sqrt(B) * 3 > A"
    print(table.read(path, where=where, columns=some).to_pydict())
    test = parse_where_expression("A % 2 == 1 AND A + 1 != 4 OR A IN (A, 9)")
    print(torch.as_tensor(evaluate_where(test, {"A": COLUMNS["A"]})))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    folder = sys.argv[1]

    def path(name: str) -> str:
        return os.path.join(folder, name)

    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        for work in (images, tables, commands, results):
            work(path)
    print(re.sub(re.escape(folder), "", text.getvalue()))
