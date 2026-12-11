"""Every write path produces valid FITS that other readers agree with.

Each case writes a file through one public write path -- images of every
dtype, scaled, tile-compressed with every codec, MEF, in-place HDU and
subset edits, checksums, the streaming image and table writers, binary
tables of every column type (logical, bit, unsigned, scaled, TNULL, strings,
vectors, TDIM, P/Q variable-length), ASCII tables, compressed tables, table
mutations, and the CLI's compress / decompress / convert / copy / setkey /
cutout / arith outputs -- and then:

- ``fitsverify`` must report zero errors and zero warnings. It is found as
  ``TORCHFITS_FITSVERIFY`` (a path) or on ``PATH``; without it that check
  skips (conda-forge ``fitsverify``; the CI write-validity job installs it).
- astropy, when importable, must open the file with
  ``output_verify="exception"`` semantics (``HDUList.verify("exception")``)
  and read every HDU's data identically to torchfits.
- fitsio, when importable, must read every HDU's data identically too.

Neither astropy nor fitsio is a dependency; the checks skip without them.
``TORCHFITS_WRITE_VALIDITY_STRICT=1`` (the CI write-validity job) makes a
missing checker a failure instead.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import torch

import torchfits

FITSVERIFY = os.environ.get("TORCHFITS_FITSVERIFY") or shutil.which("fitsverify")

try:  # optional cross-readers, never dependencies
    from astropy.io import fits as afits
except ImportError:  # pragma: no cover - depends on the environment
    afits = None
try:
    import fitsio
except ImportError:  # pragma: no cover - depends on the environment
    fitsio = None

pytestmark = pytest.mark.write_validity

RNG = np.random.default_rng(20261129)
DTYPES = ["uint8", "int8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]
DTYPES += ["float32", "float64"]


def _image(dtype: str, shape=(12, 17)) -> np.ndarray:
    dt = np.dtype(dtype)
    if dt.kind in "iu":
        info = np.iinfo(dt)
        return RNG.integers(info.min, info.max, size=shape, dtype=dt, endpoint=True)
    x = RNG.standard_normal(shape).astype(dt) * 100
    x[1, 2] = np.nan
    return x


def _table_columns(n: int = 23) -> tuple[dict, dict]:
    data = {
        "L": RNG.random(n) < 0.5,
        "X": RNG.random((n, 11)) < 0.5,
        "B": RNG.integers(0, 255, n, dtype=np.uint8),
        "SB": RNG.integers(-128, 127, n, dtype=np.int8),
        "I": RNG.integers(-30000, 30000, n, dtype=np.int16),
        "U": RNG.integers(0, 65535, n, dtype=np.uint16),
        "J": RNG.integers(-(2**31), 2**31 - 1, n, dtype=np.int32),
        "V": RNG.integers(0, 2**32 - 1, n, dtype=np.uint32),
        "K": RNG.integers(-(2**62), 2**62, n, dtype=np.int64),
        "E": RNG.standard_normal(n).astype(np.float32),
        "D": RNG.standard_normal(n),
        "S": np.array([f"s{i}" * (i % 4) for i in range(n)]),
        "VEC": RNG.integers(-9, 9, (n, 3)).astype(np.int32),
        "CUBE": RNG.standard_normal((n, 2, 3)).astype(np.float32),
        "PJ": [np.arange(i % 4, dtype=np.int32) for i in range(n)],
        "QD": [RNG.standard_normal(i % 3) for i in range(n)],
        "SC": RNG.integers(-1000, 1000, n).astype(np.int16),
        "NUL": RNG.integers(-3, 3, n).astype(np.int32),
    }
    schema = {
        "X": {"format": "11X"},
        "S": {"format": "12A"},
        "QD": {"format": "1QD"},
        "SC": {"format": "I", "bscale": 0.5, "bzero": 7.0},
        "NUL": {"tnull": -3},
    }
    return data, schema


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


# fitsverify warnings that are the standard convention, not a defect: a
# compressed table keeps each column's TNULLn with its original value (FITS
# 4.0 section 10.3; fpack -table does the same), and fitsverify checks it
# against the compressed column's 1QB descriptor type.
ALLOWED_WARNINGS = (
    re.compile(r"TNULL\d+: The value -?\d+ is not in the range of datatype B"),
)


def _fitsverify(path: Path) -> None:
    if FITSVERIFY is None:
        return
    proc = subprocess.run(
        [FITSVERIFY, "-e", str(path)], capture_output=True, text=True, timeout=120
    )
    report = proc.stdout + proc.stderr
    summary = re.search(r"found (\d+) warning\(s\) and (\d+) error\(s\)", report)
    if summary is None:  # "Abort Verification: Fatal Error"
        pytest.fail(f"fitsverify could not verify the file:\n{report[-3000:]}")
    errors = int(summary.group(2))
    warnings_ = [
        line
        for line in re.findall(r"\*\*\* Warning: (.*)", report)
        if not any(p.search(line) for p in ALLOWED_WARNINGS)
    ]
    if errors or warnings_:
        detail = subprocess.run(
            [FITSVERIFY, str(path)], capture_output=True, text=True, timeout=120
        ).stdout
        pytest.fail(f"fitsverify: {summary.group(0)} {warnings_}\n{detail[-4000:]}")


def _same(a, b, what: str) -> None:
    a = np.asarray(a)
    b = np.asarray(b)
    assert a.shape == b.shape, f"{what}: shape {a.shape} != {b.shape}"
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        assert np.array_equal(a, b, equal_nan=True), f"{what}: values differ"
    elif a.dtype.kind in "SUO" or b.dtype.kind in "SUO":
        sa = [x.decode() if isinstance(x, bytes) else str(x) for x in a.ravel()]
        sb = [x.decode() if isinstance(x, bytes) else str(x) for x in b.ravel()]
        assert [s.rstrip() for s in sa] == [s.rstrip() for s in sb], f"{what}: strings"
    else:
        assert np.array_equal(a.astype(np.int64) if a.dtype != np.uint64 else a, b), (
            f"{what}: values differ"
        )


def _ours(path: Path) -> list[tuple[str, object]]:
    """Every HDU's data as torchfits reads it: ('image', ndarray),
    ('table', {name: column}) or ('empty', None)."""
    out: list[tuple[str, object]] = []
    for i in range(torchfits.read_num_hdus(str(path))):
        kind = torchfits.read_hdu_type(str(path), i)
        if kind == "table" or kind.endswith("table"):
            out.append(("table", torchfits.table.read(str(path), hdu=i).to_pydict()))
        else:
            data = torchfits.read(str(path), hdu=i)
            if isinstance(data, torch.Tensor) and data.numel():
                out.append(("image", data.numpy()))
            else:
                out.append(("empty", None))
    return out


def _compare_table(ours: dict, theirs_get: Callable[[str], object], who: str) -> None:
    for name, values in ours.items():
        got = theirs_get(name)
        if got is None:
            continue
        for row, (mine, other) in enumerate(zip(values, got)):
            if mine is None or (isinstance(mine, float) and np.isnan(mine)):
                continue  # nulls: each reader has its own null convention
            mine_a = np.asarray(mine)
            other_a = np.asarray(other)
            if mine_a.dtype.kind == "f" and other_a.dtype.kind == "f":
                ok = np.array_equal(
                    mine_a.ravel(), other_a.ravel().astype(mine_a.dtype), equal_nan=True
                )
            elif mine_a.dtype.kind in "SU" or other_a.dtype.kind in "SU":
                a = mine_a.item() if mine_a.ndim == 0 else mine_a.tolist()
                b = other_a.item() if other_a.ndim == 0 else other_a.tolist()
                a = a.decode() if isinstance(a, bytes) else a
                b = b.decode() if isinstance(b, bytes) else b
                ok = str(a).rstrip() == str(b).rstrip()
            else:
                ok = mine_a.ravel().tolist() == other_a.ravel().tolist()
            assert ok, f"{who}: column {name} row {row}: {mine!r} != {other!r}"


def _astropy(path: Path, ours) -> None:
    if afits is None:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with afits.open(path) as hdul:
            hdul.verify("exception")
            assert len(hdul) == len(ours), "astropy: HDU count"
            for i, (kind, mine) in enumerate(ours):
                hdu = hdul[i]
                if kind == "image":
                    _same(hdu.data, mine, f"astropy HDU {i}")
                elif kind == "table":
                    data = hdu.data

                    def get(name, data=data):
                        try:
                            return data[name]
                        except KeyError:
                            return None

                    _compare_table(mine, get, f"astropy HDU {i}")


def _fitsio(path: Path, ours) -> None:
    if fitsio is None:
        return
    with fitsio.FITS(str(path)) as f:
        assert len(f) == len(ours), "fitsio: HDU count"
        for i, (kind, mine) in enumerate(ours):
            if kind == "image":
                if np.asarray(mine).dtype == np.uint64:
                    continue  # fitsio reads BZERO=2**63 images as int64 (overflow)
                _same(f[i].read(), mine, f"fitsio HDU {i}")
            elif kind == "table":
                data = f[i].read()
                names = {n.upper(): n for n in data.dtype.names}

                def get(name, data=data, names=names):
                    key = names.get(name.upper())
                    return None if key is None else data[key]

                _compare_table(mine, get, f"fitsio HDU {i}")


def check(path: Path, *, cross_read: bool = True) -> None:
    """fitsverify, then astropy and fitsio must read what torchfits reads
    (``cross_read=False`` for a codec they do not implement)."""
    assert path.is_file(), path
    _fitsverify(path)
    ours = _ours(path)
    if cross_read:
        _astropy(path, ours)
        _fitsio(path, ours)


def test_cross_checkers_are_present():
    if not os.environ.get("TORCHFITS_WRITE_VALIDITY_STRICT"):
        pytest.skip("set TORCHFITS_WRITE_VALIDITY_STRICT=1 to require the checkers")
    missing = [
        name
        for name, tool in (
            ("fitsverify", FITSVERIFY),
            ("astropy", afits),
            ("fitsio", fitsio),
        )
        if tool is None
    ]
    assert not missing, f"write-validity checkers missing: {missing}"


def test_the_fitsverify_check_rejects_an_invalid_file(tmp_path):
    if FITSVERIFY is None:
        pytest.skip("fitsverify not found")
    path = tmp_path / "bad.fits"
    torchfits.write(str(path), _image("int16"))
    raw = bytearray(path.read_bytes())
    at = raw.index(b"BITPIX  =")
    raw[at : at + 80] = b"BITPIX  =                    7".ljust(80)
    path.write_bytes(bytes(raw))
    with pytest.raises(pytest.fail.Exception, match="fitsverify"):
        _fitsverify(path)


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("checksum", [False, True])
def test_image_write_is_valid(tmp_path, dtype, checksum):
    path = tmp_path / "i.fits"
    torchfits.write(
        str(path),
        _image(dtype),
        header={"OBJECT": "M31", "EXPTIME": 30.0},
        checksum=checksum,
    )
    check(path)


@pytest.mark.parametrize(
    ("stored", "bscale", "bzero", "blank"),
    [("int16", 0.5, 10.0, -7), ("int32", 1e-3, 0.0, None), ("uint8", 2.0, -1.0, None)],
)
def test_scaled_image_write_is_valid(tmp_path, stored, bscale, bzero, blank):
    path = tmp_path / "s.fits"
    header = {"BSCALE": bscale, "BZERO": bzero}
    if blank is not None:
        header["BLANK"] = blank
    torchfits.write(str(path), _image(stored), header=header)
    check(path)


CODEC_CASES = [
    ("RICE_1", "int16", {}),
    ("RICE_1", "int32", {}),
    ("RICE_1", "float32", {"quantize_level": 8.0, "dither_seed": 7}),
    ("GZIP_1", "uint8", {}),
    ("GZIP_1", "float64", {}),
    ("GZIP_2", "uint16", {}),
    ("GZIP_2", "float32", {"quantize_level": 0}),
    ("GZIP_2", "float32", {"quantize_method": "subtractive_dither_2"}),
    ("PLIO_1", "int32", {}),
    ("HCOMPRESS_1", "int16", {"tile_shape": (6, 17)}),
    ("HCOMPRESS_1", "float32", {"quantize_level": 4.0}),
    ("RICE_1", "int16", {"int_to_float": True, "quantize_level": 4.0}),
    ("BZIP2_1", "int32", {}),
]


@pytest.mark.parametrize(("codec", "dtype", "kw"), CODEC_CASES)
def test_compressed_image_write_is_valid(tmp_path, codec, dtype, kw):
    path = tmp_path / "c.fits"
    data = _image(dtype)
    if codec == "PLIO_1":
        data = np.abs(data) % (2**24)
    try:
        torchfits.write(str(path), data, compress=codec, checksum=True, **kw)
    except ValueError as exc:  # e.g. a build without bzip2
        pytest.skip(str(exc))
    # astropy and the fitsio wheel's CFITSIO have no BZIP2_1 decoder.
    check(path, cross_read=codec != "BZIP2_1")


def test_mef_and_hdu_edits_are_valid(tmp_path):
    path = tmp_path / "mef.fits"
    data, schema = _table_columns()
    torchfits.HDUList(
        [
            torchfits.TensorHDU(torch.from_numpy(_image("int16"))),
            torchfits.TensorHDU(
                torch.from_numpy(_image("float32")),
                header=torchfits.Header({"EXTNAME": "SCI"}),
            ),
            torchfits.TableHDU(
                {k: data[k] for k in ("I", "D", "S")},
                header=torchfits.Header({"EXTNAME": "CAT"}),
            ),
        ]
    ).write(str(path))
    check(path)
    torchfits.insert_hdu(
        str(path), torch.from_numpy(_image("int32")), index=2, header={"EXTNAME": "NEW"}
    )
    check(path)
    torchfits.replace_hdu(
        str(path), "NEW", torch.from_numpy(_image("float32")), compress="RICE_1"
    )
    check(path)
    torchfits.write_subset(str(path), np.zeros((3, 4), np.float32), (2, 5), hdu="SCI")
    check(path)
    torchfits.delete_hdu(str(path), "SCI")
    check(path)
    torchfits.write_checksums(str(path))
    check(path)


@pytest.mark.parametrize("compress", [False, "RICE_1", "GZIP_2"])
def test_streaming_image_writer_is_valid(tmp_path, compress):
    path = tmp_path / "w.fits"
    full = _image("float32", (40, 25))
    with torchfits.image.writer(
        str(path),
        full.shape,
        torch.float32,
        compress=compress,
        checksum=True,
        header={"OBJECT": "stream"},
        quantize_level=0 if compress == "GZIP_2" else None,
    ) as w:
        for start in range(0, 40, 16):
            w.write(torch.from_numpy(full[start : start + 16]))
    check(path)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


@pytest.mark.parametrize("checksum", [False, True])
def test_binary_table_of_every_column_type_is_valid(tmp_path, checksum):
    path = tmp_path / "t.fits"
    data, schema = _table_columns()
    torchfits.table.write(
        str(path), data, schema=schema, extname="ALL", checksum=checksum
    )
    check(path)


def test_ascii_table_is_valid(tmp_path):
    path = tmp_path / "a.fits"
    n = 9
    torchfits.table.write(
        str(path),
        {
            "ID": np.arange(n, dtype=np.int32),
            "X": RNG.standard_normal(n),
            "F": RNG.standard_normal(n).astype(np.float32),
            "NAME": np.array([f"obj{i}" for i in range(n)]),
        },
        table_type="ascii",
    )
    check(path)


def test_ascii_table_of_offset_dtypes_is_valid(tmp_path):
    # uint16 and int8 were given the binary TFORMs I and B (with TZERO) and
    # the write raised "Failed to create table".
    path = tmp_path / "u.fits"
    torchfits.table.write(
        str(path),
        {
            "U": np.array([0, 1, 40000], dtype=np.uint16),
            "S": np.array([-128, 0, 127], dtype=np.int8),
        },
        table_type="ascii",
    )
    hdr = torchfits.read_header(str(path), 1)
    assert (hdr["TFORM1"], hdr["TFORM2"]) == ("I11", "I6")
    assert "TZERO1" not in hdr and "TZERO2" not in hdr
    got = torchfits.table.read(str(path)).to_pydict()
    assert got == {"U": [0, 1, 40000], "S": [-128, 0, 127]}
    check(path)


@pytest.mark.parametrize(
    "compress",
    [True, "GZIP_1", "GZIP_2", {"I": "RICE_1", "J": "RICE_1", "D": "GZIP_2"}],
)
def test_compressed_table_is_valid(tmp_path, compress):
    path = tmp_path / "z.fits"
    data, schema = _table_columns(300)
    torchfits.table.write(
        str(path), data, schema=schema, compress=compress, tile_rows=70
    )
    check(path)


@pytest.mark.parametrize("compress", [False, True])
def test_streaming_table_writer_is_valid(tmp_path, compress):
    path = tmp_path / "s.fits"
    data, schema = _table_columns(50)
    with torchfits.table.writer(
        str(path), schema=schema, compress=compress, checksum=True, extname="STREAM"
    ) as w:
        for a in range(0, 50, 20):
            w.write({k: v[a : a + 20] for k, v in data.items()})
    check(path)
    if not compress:
        with torchfits.table.writer(str(path), schema=schema, append=True) as w:
            w.write({k: v[:5] for k, v in data.items()})
        check(path)


def test_table_mutations_are_valid(tmp_path):
    path = tmp_path / "m.fits"
    data, schema = _table_columns(30)
    torchfits.table.write(str(path), data, schema=schema)
    t = torchfits.table
    rows = {k: v[:4] for k, v in data.items()}
    for step in (
        lambda: t.append_rows(str(path), rows),
        lambda: t.insert_rows(str(path), rows, row=3),
        lambda: t.update_rows(str(path), {"I": np.arange(5, dtype=np.int16)}, (2, 7)),
        lambda: t.delete_rows(str(path), (1, 6)),
        lambda: t.insert_column(str(path), "NEWD", np.arange(33.0), index=2),
        lambda: t.replace_column(str(path), "J", np.arange(33, dtype=np.int32)),
        lambda: t.rename_columns(str(path), {"E": "EFLOAT"}),
        lambda: t.drop_columns(str(path), ["VEC"]),
    ):
        step()
        torchfits.clear_file_cache()
        check(path)


# --------------------------------------------------------------------------
# CLI outputs
# --------------------------------------------------------------------------


def _cli(*args: str) -> None:
    from torchfits.cli.main import main

    assert main(list(args)) == 0, args


@pytest.fixture
def sources(tmp_path):
    img = tmp_path / "img.fits"
    torchfits.write(str(img), _image("float32", (30, 40)), header={"OBJECT": "src"})
    tab = tmp_path / "tab.fits"
    data, schema = _table_columns(40)
    torchfits.table.write(str(tab), data, schema=schema)
    return img, tab


def test_cli_outputs_are_valid(tmp_path, sources):
    img, tab = sources
    out = tmp_path / "out"
    out.mkdir()
    _cli("compress", str(img), "-o", str(out / "img.fz"), "--algorithm", "RICE_1")
    check(out / "img.fz")
    _cli("compress", str(tab), "-o", str(out / "tab.fz"))
    check(out / "tab.fz")
    _cli("decompress", str(out / "img.fz"), "-o", str(out / "img.un.fits"))
    check(out / "img.un.fits")
    _cli("decompress", str(out / "tab.fz"), "-o", str(out / "tab.un.fits"))
    check(out / "tab.un.fits")
    _cli("copy", str(img), "-o", str(out / "copy.fits"))
    check(out / "copy.fits")
    _cli("cutout", str(img), "--box", "3,5,20,15", "-o", str(out / "cut.fits"))
    check(out / "cut.fits")
    _cli("arith", str(img), "--op", "mul", "--value", "2", "-o", str(out / "x2.fits"))
    check(out / "x2.fits")
    _cli(
        "setkey",
        str(img),
        "-k",
        "FILTER",
        "--value",
        "r",
        "--checksum",
        "-o",
        str(out / "key.fits"),
    )
    check(out / "key.fits")
    _cli(
        "convert",
        str(tab),
        "--to",
        "fits",
        "--row-slice",
        "5:30",
        "-o",
        str(out / "rows.fits"),
    )
    check(out / "rows.fits")
    _cli(
        "convert",
        str(tab),
        str(tab),
        "--to",
        "fits",
        "-c",
        "I,D,S,VEC,CUBE",
        "-o",
        str(out / "merged.fits"),
    )
    check(out / "merged.fits")
    _cli(
        "convert",
        str(tab),
        "--to",
        "fits",
        "-w",
        "I > 0",
        "-c",
        "I,D,S",
        "-o",
        str(out / "sel.fits"),
    )
    check(out / "sel.fits")


@pytest.mark.parametrize("compress", [False, True])
def test_variable_length_string_column_is_valid(tmp_path, compress):
    # 'PA' cells read back as bytes in torchfits and as str in astropy, so
    # this case compares the text itself instead of going through check().
    path = tmp_path / "pa.fits"
    text = ["ab", "cde", "", "x" * 40]
    with torchfits.table.writer(
        str(path), schema={"S": {"format": "PA"}}, compress=compress
    ) as w:
        w.write({"S": text[:2], "I": np.arange(2)})
        w.write({"S": text[2:], "I": np.arange(2)})
    _fitsverify(path)
    if afits is not None and not compress:
        with afits.open(path) as hdul:
            hdul.verify("exception")
            # astropy returns each PA cell as an array of characters.
            got = [
                "".join(np.asarray(v).astype(str).tolist()) for v in hdul[1].data["S"]
            ]
            assert got == text
