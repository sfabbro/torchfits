"""Answers from one version of a file, although it takes several reads to give them.

Here the file changes right before one call of the native library, or before one look at
the file, and that at every place where a request makes one. So each request is made as
often as it has such places. Each time it has to give what is in one of both versions,
as a whole.
"""

from __future__ import annotations

import contextlib
import functools
import io
import itertools
import os
import pickle
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from clock_ticks import wait_for_tick
from torchfits import _native

import torchfits
from torchfits import FileChangedError, data as tf_data
from torchfits.cli.main import main
from torchfits.hdu import RandomGroups

Request = Callable[[str], Any]
LOOKS = {"stat", "lstat", "fstat", "open"}


# ---- two versions of three files -------------------------------------------


def _header(name: str, first: int, cards: int, **more: Any) -> dict[str, Any]:
    marks = {f"MARK{i}": first + i for i in range(cards)}
    return {"EXTNAME": name, "FILTER": f"f{first}", **more, **marks}


def _image(shape: tuple[int, ...], first: int, dtype: torch.dtype) -> torch.Tensor:
    count = int(torch.Size(shape).numel())
    return (torch.arange(count) % 100 + first).to(dtype).reshape(shape)


def _hdu(name: str, data: torch.Tensor, first: int, cards: int, **more: Any) -> Any:
    return {"data": data, "header": _header(name, first, cards, **more)}


def _write_images(path: str, version: int) -> None:
    """The same names in another order, with other sizes, types and headers."""
    if version == 0:
        shape, first, cards = (30, 40), 1, 5
        planes = ["SCI", "IVAR", "MASK"]
        kinds = [torch.float32, torch.float32, torch.uint8]
    else:
        shape, first, cards = (36, 44), 1000, 60
        planes = ["MASK", "SCI", "IVAR"]
        kinds = [torch.uint8, torch.int16, torch.float32]
    primary = _hdu("PRIMARY", _image((4, 5), first, torch.int32), first, cards)
    hdus = [
        _hdu(name, _image(shape, 2 * first + i, kind), first + 100 * i, cards)
        for i, (name, kind) in enumerate(zip(planes, kinds))
    ]
    torchfits.write(path, [primary, *hdus], overwrite=True)


def _write_tables(path: str, version: int, moves: bool = True) -> None:
    n, first = ((300, 5), (220, 100_000))[version]
    columns: dict[str, Any] = {
        "A": torch.arange(n, dtype=torch.int32) + first,
        "B": torch.arange(n, dtype=torch.float64) * 0.5 + first,
        "V": (torch.arange(3 * n, dtype=torch.float32) + first).reshape(n, 3),
        "T": [f"{'x' * (i % (3 + version))}{i + first}" for i in range(n)],
    }
    schema: dict[str, Any] = {"A": {"unit": "adu"}, "B": {"unit": "s"}}
    if version:
        columns = dict(reversed(columns.items()))
        schema = {"A": {"unit": "Jy", "tnull": first + 3}, "B": {"unit": "km"}}
    header = _header("CAT", first, 3 + 50 * version)
    torchfits.table.write(path, columns, schema=schema, header=header, overwrite=True)
    if version and moves:
        torchfits.insert_hdu(path, _image((3, 4), 7, torch.float32), index=1)


def _write_packed(path: str, version: int) -> None:
    """Compressed images, and a table that is compressed too."""
    plain = path + ".plain"
    _write_tables(plain, 0)
    torchfits.table.write(
        plain,
        {"A": torch.arange(400 - 90 * version) * (1 + version) + version},
        header=_header("CAT", 7 + version, 4 + 40 * version),
        overwrite=True,
    )
    torchfits.insert_hdu(plain, _image((60, 70 + version), version, torch.int16), 1)
    assert main(["compress", plain, "-o", path, "--table"]) == 0
    os.unlink(plain)


def _write_groups(path: str, version: int) -> None:
    n, count = (3, 4)[version], (5, 2)[version]
    groups = RandomGroups(
        _image((count, 2, n), 1 + 100 * version, torch.float32),
        _image((count, 2), 3 + 50 * version, torch.float32),
        ("UU", "VV"),
        torchfits.Header({"OBJECT": f"field {version}", "BUNIT": "Jy"}),
    )
    torchfits.write(path, groups, overwrite=True)


WRITERS = {
    "images": _write_images,
    "tables": _write_tables,
    "packed": _write_packed,
    "groups": _write_groups,
}


@pytest.fixture(scope="module")
def versions(tmp_path_factory: pytest.TempPathFactory) -> dict[str, list[str]]:
    folder = tmp_path_factory.mktemp("versions")
    made = {}
    for name, write in WRITERS.items():
        made[name] = [str(folder / f"{name}{v}.fits") for v in (0, 1)]
        for v, path in enumerate(made[name]):
            write(path, v)
    return made


# ---- a change at each place where the request looks at the file ------------


def _is_look(function: Any) -> bool:
    owner = getattr(function, "__self__", None)
    if getattr(function, "__name__", "") in LOOKS:
        return getattr(owner, "__name__", "") in ("posix", "nt", "_io", "io")
    of = getattr(function, "__module__", None), type(owner).__module__
    return "torchfits._native" in of


class _ChangeBefore:
    """Calls ``change`` right before the look with this number."""

    def __init__(self, number: int, change: Callable[[], None]) -> None:
        self.left = number
        self._change = change
        self._patch = pytest.MonkeyPatch()

    def _look(self) -> None:
        if self.left == 0:
            self._change()
        self.left -= 1

    def __call__(self, frame: Any, event: str, function: Any) -> None:
        if event == "c_call" and _is_look(function):
            self._look()

    def __enter__(self) -> None:
        # Nobody hears of a call that makes an object.
        for name in ("FitsFile", "ImageReader", "Table"):
            self._patch.setattr(_native, name, self._opens(getattr(_native, name)))
        sys.setprofile(self)

    def __exit__(self, *_: Any) -> None:
        sys.setprofile(None)
        self._patch.undo()

    def _opens(self, kind: Any) -> Callable[..., Any]:
        def make(*args: Any, **options: Any) -> Any:
            self._look()
            return kind(*args, **options)

        return make


def _put(source: str, path: str, how: str) -> None:
    """Another version of the file, as other programs write it."""
    data = Path(source).read_bytes()
    if how == "replaced" or not os.path.exists(path):
        Path(path + ".new").write_bytes(data)
        os.replace(path + ".new", path)
    else:
        wait_for_tick(path)
        Path(path).write_bytes(data)


def _plain(value: Any) -> Any:
    """Something whose ``repr`` tells all that is in it."""
    if isinstance(value, torch.Tensor):
        value = value.detach().numpy()
    if isinstance(value, np.ma.MaskedArray):
        return "masked", value.tolist(), str(value.dtype)
    if isinstance(value, np.ndarray):
        return str(value.dtype), value.shape, value.tobytes()
    if isinstance(value, torchfits.Header):
        return [tuple(card) for card in value.cards]
    if hasattr(value, "schema") and hasattr(value, "to_pylist"):
        metadata = [dict(field.metadata or {}) for field in value.schema]
        return str(value.schema), metadata, value.to_pylist()
    if isinstance(value, Mapping):
        return [(key, _plain(one)) for key, one in value.items()]
    if isinstance(value, (list, tuple)):
        return [_plain(one) for one in value]
    return value


def _check(
    versions: list[str], tmp_path: Path, how: str, ask: Request, *, may_fail: bool
) -> None:
    path = str(tmp_path / "file.fits")
    want = []
    for version in versions:
        _put(version, path, "replaced")
        want.append(repr(_plain(ask(path))))
    assert want[0] != want[1]
    seen = [0, 0]
    failed = number = 0
    while True:
        _put(versions[0], path, "replaced")
        change = _ChangeBefore(number, lambda: _put(versions[1], path, how))
        try:
            with change:
                got = repr(_plain(ask(path)))
        except FileChangedError:
            assert may_fail, f"failed after a change before look {number}"
            failed += 1
        else:
            assert got in want, f"two versions after a change before look {number}"
            seen[want.index(got)] += 1
        if change.left >= 0:
            break  # the request has no more looks than that
        number += 1
    assert number, "no look at the file was seen"
    assert seen[0] and seen[1], (seen, failed)
    assert failed or not may_fail


HOW = pytest.mark.parametrize("how", ["replaced", "rewritten"])


def _joined(batches: Any) -> Any:
    """The rows of all batches, whatever their sizes."""
    joined: dict[str, list[Any]] = {}
    for batch in batches:
        for name, values in batch.items():
            joined.setdefault(name, []).extend(_plain(value) for value in values)
    return joined


def _records(batches: Any) -> list[Any]:
    return [row for batch in batches for row in batch.to_pylist()]


# ---- images ----------------------------------------------------------------


def _data_sets(hdu: Any) -> dict[str, Any]:
    planes = {"hdu": hdu, "ivar_hdu": "IVAR", "mask_hdu": "MASK"}
    return {**planes, "return_label": False}


def _staged(path: str) -> list[Any]:
    def corners(height: int, width: int, *size: int) -> tuple[int, int, int, int]:
        return 0, 0, height, width

    planes = {"hdu": "SCI", "ivar_hdu": "IVAR", "mask_hdu": "MASK"}
    cuts = tf_data.FitsStagedCutoutIterableDataset(
        path, cutouts_per_file=3, cutout_size=20, cutout_generator=corners, **planes
    )
    return list(cuts)


def _bands(path: str) -> list[Any]:
    found = tf_data.discover_bands(path)
    return [(b.index, b.name, b.shape, b.dtype, b.role, b.extname) for b in found]


IMAGES: dict[str, Request] = {
    "read with header": lambda p: torchfits.read(p, return_header=True),
    "read a name with header": lambda p: torchfits.read(p, "SCI", return_header=True),
    "read_tensor with header": lambda p: torchfits.read_tensor(
        p, hdu="IVAR", return_header=True
    ),
    "read numbers": lambda p: torchfits.read(p, hdu=[1, 2, 3], return_header=True),
    "read names": lambda p: torchfits.read(
        p, hdu=["SCI", "MASK", "IVAR"], return_header=True
    ),
    "inherited header": lambda p: torchfits.read_header(p, "SCI", inherit=True),
    "keys": lambda p: torchfits.read_keys(p, ["EXTNAME", "MARK2", "FILTER"], "IVAR"),
    "shape": lambda p: torchfits.read_shape(p, "SCI"),
    "part": lambda p: torchfits.read_subset(p, "SCI", 3, 4, 38, 29),
    "cutouts over the border": lambda p: torchfits.read_cutouts(
        p, "SCI", [[-3, -5], [25, 30]], 12, fill=0.0
    ),
    "all pixels as cutout": lambda p: torchfits.read_cutouts(p, "SCI", [[0, 0]], 25),
    "bands": _bands,
    "image data set": lambda p: tf_data.FitsImageDataset([p], **_data_sets("SCI"))[0],
    "cutout data set over the border": lambda p: tf_data.FitsCutoutDataset(
        [(p, 1, 28, 24, 44, 40)], fill=0.0
    )[0],
    "bands of a data set": lambda p: tf_data.FitsMultiBandDataset(
        [p], [tf_data.Band("a", sci=("SCI", 1), ivar="IVAR", mask="MASK")]
    )[0],
    "headers of an open file": lambda p: [
        hdu.header for hdu in torchfits.open(p, inherit=True)
    ],
}


@HOW
@pytest.mark.parametrize("name", IMAGES)
def test_an_image_and_what_belongs_to_it(
    versions: Any, tmp_path: Path, how: str, name: str
) -> None:
    _check(versions["images"], tmp_path, how, IMAGES[name], may_fail=False)


@HOW
def test_each_cutout_of_a_stream(versions: Any, tmp_path: Path, how: str) -> None:
    # The stream goes on after a change, but not in the middle of a cutout.
    paths = [str(tmp_path / f"{v}.fits") for v in (0, 1)]
    wanted = [[repr(_plain(cut)) for cut in _staged(p)] for p in versions["images"]]
    path = paths[0]
    seen = {0: 0, 1: 0}
    number = 0
    while True:
        _put(versions["images"][0], path, "replaced")
        change = _ChangeBefore(number, lambda: _put(versions["images"][1], path, how))
        with change:
            cuts = [repr(_plain(cut)) for cut in _staged(path)]
        assert len(cuts) == len(wanted[0]) == 3
        for i, cut in enumerate(cuts):
            seen[[want[i] for want in wanted].index(cut)] += 1
        if change.left >= 0:
            break
        number += 1
    assert number and seen[0] and seen[1]


# ---- tables ----------------------------------------------------------------


def _eager(path: str, **options: Any) -> list[Any]:
    data = tf_data.FitsTableDataset(path, columns=["A", "B"], **options)
    return [data[i] for i in range(len(data))]


def _pickled(path: str) -> list[Any]:
    data = tf_data.FitsTableDataset(path, columns=["A", "B"], lazy=True, block_rows=90)
    data = pickle.loads(pickle.dumps(data))
    return [data[i] for i in range(len(data))]


def _streamed(path: str, **options: Any) -> Any:
    return _joined(
        tf_data.FitsTableIterableDataset(
            path, columns=["B", "A"], batch_size=80, as_batches=True, **options
        )
    )


def _parquet(path: str) -> Any:
    import pyarrow.parquet as pq

    out = path + ".parquet"
    torchfits.table.write_parquet(
        out, path, stream=True, hdu="CAT", columns=["A", "B", "T"]
    )
    return pq.read_table(out)


def _astropy(path: str) -> Any:
    table = torchfits.table.to_astropy(path)
    return [
        (name, str(table[name].unit), table[name].tolist()) for name in table.colnames
    ]


TABLES: dict[str, Request] = {
    "read with header": lambda p: torchfits.read(p, "CAT", return_header=True),
    "rows with header": lambda p: torchfits.table.read_torch(
        p, hdu="CAT", return_header=True, row_slice=slice(200, None)
    ),
    "the last rows": lambda p: torchfits.read(p, hdu="CAT", row_slice=slice(190, None)),
    "cells with their shape": lambda p: torchfits.table.read_torch(
        p, hdu="CAT", columns=["V", "A"], shape_cells=True
    ),
    "matching rows": lambda p: torchfits.table.read_torch(
        p, hdu="CAT", where="A >= 7 AND B > 3", columns=["A", "V"]
    ),
    "Arrow with metadata": lambda p: torchfits.table.read(
        p, hdu="CAT", include_fits_metadata=True, apply_fits_nulls=True
    ),
    "schema": lambda p: str(
        torchfits.table.schema(p, hdu="CAT", include_fits_metadata=True)
    ),
    "info": lambda p: torchfits.read_table_info(p, "CAT"),
    "number of rows": lambda p: torchfits.read_nrows(p, "CAT"),
    "pandas": lambda p: torchfits.table.to_pandas(p, hdu="CAT").to_dict("list"),
    "polars": lambda p: torchfits.table.read_polars(p, hdu="CAT").to_dict(
        as_series=False
    ),
    "table data set": lambda p: _eager(p, hdu="CAT"),
    "matching rows of a data set": lambda p: _eager(p, hdu="CAT", where="A > 9"),
}
SCANS: dict[str, Request] = {
    "tensors": lambda p: _joined(
        torchfits.table.scan_torch(p, hdu="CAT", batch_size=70)
    ),
    "matching tensors": lambda p: _joined(
        torchfits.table.scan_torch(p, hdu="CAT", batch_size=70, where="A > 40")
    ),
    "record batches": lambda p: _records(
        torchfits.table.scan(p, hdu="CAT", batch_size=70)
    ),
    "reader": lambda p: _records(torchfits.table.reader(p, hdu="CAT", batch_size=70)),
    "rows of an open file": lambda p: _joined(
        torchfits.open(p)["CAT"].iter_rows(batch_size=70)
    ),
    "Parquet": _parquet,
    "stream": lambda p: _streamed(p, hdu="CAT"),
    "matching rows of a stream": lambda p: _streamed(p, hdu="CAT", where="A > 9"),
    "lazy data set": lambda p: _eager(p, hdu="CAT", lazy=True, block_rows=90),
    "lazy data set with a test": lambda p: _eager(
        p, hdu="CAT", lazy=True, block_rows=90, where="A > 9"
    ),
}


@HOW
@pytest.mark.parametrize("name", TABLES)
def test_a_table_and_what_belongs_to_it(
    versions: Any, tmp_path: Path, how: str, name: str
) -> None:
    if name in ("pandas", "polars"):
        pytest.importorskip(name)
    _check(versions["tables"], tmp_path, how, TABLES[name], may_fail=False)


@pytest.mark.parametrize("name", SCANS)
def test_a_scan_before_and_after_its_first_rows(
    versions: Any, tmp_path: Path, name: str
) -> None:
    # A table that is open goes on with a file that has lost its name, but not with one
    # that has other contents.
    _check(versions["tables"], tmp_path, "rewritten", SCANS[name], may_fail=True)


# ---- compressed files, cubes, spectra and groups ----------------------------


def _write_cubes(path: str, version: int) -> None:
    planes, first = ((6, 1), (9, 2))[version]
    cube = _hdu("CUBE", _image((planes, 12, 10 + version), first, torch.float32), 1, 2)
    n = 50 + 20 * version
    flux = _hdu("FLUX", _image((3, n), 3 * first, torch.float32), first, 4)
    ivar = _hdu("IVAR", _image((3, n), 5 * first, torch.float32), first, 4)
    hdus = [flux, ivar, cube] if version else [cube, flux, ivar]
    torchfits.write(path, hdus, overwrite=True)


WRITERS["cubes"] = _write_cubes
WRITERS["tables in HDU 1"] = functools.partial(_write_tables, moves=False)

PACKED: dict[str, Request] = {
    "read with header": lambda p: torchfits.read(p, 1, return_header=True),
    "table with header": lambda p: torchfits.read(p, "CAT", return_header=True),
    "record batches": lambda p: _records([torchfits.table.read(p, hdu="CAT")]),
    "headers of an open file": lambda p: [hdu.header for hdu in torchfits.open(p)],
    "a part of the image": lambda p: torchfits.read_cutouts(p, 1, [[3, 5]], 40),
}
CUBES: dict[str, Request] = {
    "cube": lambda p: tf_data.FitsCubeDataset(p, hdu="CUBE", spectral_slice=(1, 4))[0],
    "slice of a cube": lambda p: tf_data.FitsCubeDataset(p, hdu="CUBE", slice_index=2)[
        0
    ],
    "spectrum": lambda p: tf_data.FitsSpectrumDataset(
        p, hdu="FLUX", ivar_hdu="IVAR", row=1
    )[0],
    "names of a data set": lambda p: tf_data.FitsTensorDataset(
        p, hdu="FLUX", ivar_hdu="IVAR", return_label=False
    )[0],
}
GROUPS: dict[str, Request] = {
    "read": lambda p: _groups(torchfits.read(p)),
    "read with header": lambda p: [
        _groups(part) if isinstance(part, RandomGroups) else part
        for part in torchfits.read(p, return_header=True)
    ],
}


def _groups(groups: RandomGroups) -> Any:
    return groups.data, groups.par_array, groups.parnames, groups.header


@HOW
@pytest.mark.parametrize(
    ("files", "name", "ask"),
    [
        pytest.param(files, name, ask, id=f"{files}-{name}")
        for files, asks in (("packed", PACKED), ("cubes", CUBES), ("groups", GROUPS))
        for name, ask in asks.items()
    ],
)
def test_other_files(
    versions: Any, tmp_path: Path, how: str, files: str, name: str, ask: Request
) -> None:
    _check(versions[files], tmp_path, how, ask, may_fail=False)


# ---- files that stay open --------------------------------------------------


def _read_all(path: str) -> list[Any]:
    with torchfits.open(path) as hdus:
        return [
            (hdu.header, hdu.data.shape, hdu.data[1:3, 2:4], hdu.to_tensor())
            for hdu in hdus
        ]


def _written(path: str) -> list[Any]:
    out = path + ".out"
    with torchfits.open(path) as hdus:
        hdus.write(out, overwrite=True)
    return [(hdu.header, hdu.to_tensor()) for hdu in torchfits.open(out)]


def _table_of(path: str) -> Any:
    return torchfits.open(path)["CAT"]


def _materialized(path: str) -> Any:
    table = _table_of(path).select(["A", "V"]).materialize()
    return table.header, table["A"], table["V"]


OPEN: dict[str, tuple[str, Request]] = {
    "images": ("images", _read_all),
    "written again": ("images", _written),
    "bands": ("images", lambda p: list(torchfits.open(p)["SCI"].chunks((7,)))),
    "table": ("tables", lambda p: ((t := _table_of(p)).header, t.read())),
    "column": ("tables", lambda p: ((t := _table_of(p)).num_rows, t["A"])),
    "table with its header": ("tables", _materialized),
    "Arrow": ("tables", lambda p: ((t := _table_of(p)).columns, t.to_arrow())),
    "groups": ("groups", lambda p: _groups(torchfits.open(p)[0].data)),
}


@HOW
@pytest.mark.parametrize("name", OPEN)
def test_the_data_of_an_open_file_belong_to_its_headers(
    versions: Any, tmp_path: Path, how: str, name: str
) -> None:
    files, ask = OPEN[name]
    _check(versions[files], tmp_path, how, ask, may_fail=True)


def test_an_open_file_does_not_mind_a_change_of_other_hdus(tmp_path: Path) -> None:
    path, other = str(tmp_path / "file.fits"), str(tmp_path / "other.fits")
    pixels = _image((20, 30), 1, torch.float32)
    torchfits.write(path, [_hdu("A", pixels, 1, 3), _hdu("B", pixels + 1, 2, 3)])
    torchfits.write(other, [_hdu("A", pixels * 2, 1, 3), _hdu("B", pixels, 9, 9)])
    with torchfits.open(path) as hdus:
        hdus[0].header["MARK0"] = "mine"
        _put(other, path, "rewritten")
        # The header is the same, so these pixels belong to it.
        assert torch.equal(hdus["A"].to_tensor(), pixels * 2)
        assert hdus["A"].header["MARK0"] == "mine"
        with pytest.raises(FileChangedError, match="HDU 1 .* open it again") as info:
            hdus["B"].to_tensor()
        assert info.value.path == path


def test_an_open_file_can_go_on_with_the_version_that_lost_its_name(
    tmp_path: Path, versions: Any
) -> None:
    path = str(tmp_path / "file.fits")
    _put(versions["images"][0], path, "replaced")
    with torchfits.open(path) as hdus:
        sci = hdus["SCI"]
        before = sci.data[3:9, 4:9]
        _put(versions["images"][1], path, "replaced")
        assert torch.equal(sci.data[3:9, 4:9], before)
        with pytest.raises(FileChangedError):
            sci.to_tensor()  # which opens the file by its name


def test_an_open_file_knows_of_changes_by_this_process(tmp_path: Path) -> None:
    path = str(tmp_path / "file.fits")
    torchfits.table.write(path, {"A": torch.arange(5)}, overwrite=True)
    kept = torchfits.open(path)[1]  # without the list that it comes from
    with torchfits.open(path) as hdus:
        table = hdus[1]
        torchfits.update_header(path, {"NOTE": "x" * 60}, hdu=1)
        torchfits.table.append_rows(path, {"A": torch.arange(5, 9)}, hdu=1)
        assert table.read()["A"].tolist() == kept.read()["A"].tolist() == list(range(9))


# ---- conversions and commands ----------------------------------------------


def _astropy(path: str) -> Any:
    table = torchfits.table.to_astropy(path, hdu="CAT")
    return [
        (name, str(table[name].unit), table[name].tolist()) for name in table.colnames
    ]


def _run(path: str, *words: str) -> str:
    """The file that a command makes of this one."""
    out = path + ".made.fits"
    if os.path.exists(out):
        os.unlink(out)
    code = main([word.format(p=path, o=out) for word in words])
    assert os.path.exists(out) == (code == 0)
    if code:
        raise FileChangedError(path)
    return out


def _said(path: str, *words: str) -> str:
    """What a command says of this file."""
    with contextlib.redirect_stdout(io.StringIO()) as said:
        assert main([*words, path]) == 0
    return said.getvalue()


def _all_of(path: str) -> Any:
    with torchfits.open(path) as hdus:
        return [
            (h.header, h.read() if hasattr(h, "read") else h.to_tensor()) for h in hdus
        ]


CONVERSIONS: dict[str, tuple[str, Request]] = {
    "Astropy": ("tables", _astropy),
    "cutout": (
        "images",
        lambda p: _all_of(
            _run(p, "cutout", "{p}", "-e", "1", "--box", "2,3,20,25", "-o", "{o}")
        ),
    ),
    "transform": (
        "images",
        lambda p: _all_of(
            _run(
                p,
                "transform",
                "{p}",
                "--name",
                "MinMaxNormalize",
                "-e",
                "1",
                "-o",
                "{o}",
            )
        ),
    ),
}
COMMANDS: dict[str, tuple[str, Request]] = {
    "stats": ("images", lambda p: _said(p, "stats", "--json")),
    "table": ("tables", lambda p: _said(p, "table", "--json", "-n", "3")),
}
CONVERSIONS |= COMMANDS
# These write while they read, and somebody has to call them again.
WRITING: dict[str, tuple[str, Request]] = {
    "sum": (
        "images",
        lambda p: _all_of(
            _run(p, "arith", "{p}", "--op", "add", "--value", "3", "-o", "{o}")
        ),
    ),
    "compressed": (
        "images",
        lambda p: _all_of(_run(p, "compress", "{p}", "-o", "{o}")),
    ),
    "unpacked": (
        "packed",
        lambda p: _all_of(_run(p, "decompress", "{p}", "-o", "{o}")),
    ),
    "copy of some HDUs": (
        "images",
        lambda p: _all_of(_run(p, "copy", "{p}", "-e", "0,2,1", "-o", "{o}")),
    ),
    "copy": ("images", lambda p: _all_of(_run(p, "copy", "{p}", "-o", "{o}"))),
    "rows": (
        "tables in HDU 1",
        lambda p: _all_of(
            _run(
                p, "convert", "{p}", "-o", "{o}", "-e", "1", "-c", "A,V", "-w", "A > 9"
            )
        ),
    ),
}


@HOW
@pytest.mark.parametrize("name", CONVERSIONS)
def test_conversions(versions: Any, tmp_path: Path, how: str, name: str) -> None:
    if name == "Astropy":
        pytest.importorskip("astropy")
    files, ask = CONVERSIONS[name]
    _check(versions[files], tmp_path, how, ask, may_fail=False)


@HOW
@pytest.mark.parametrize("name", WRITING)
def test_commands_that_write(
    versions: Any, tmp_path: Path, how: str, name: str, capsys: Any
) -> None:
    files, ask = WRITING[name]
    _check(versions[files], tmp_path, how, ask, may_fail=True)


# ---- files that change all the time, and changes by this process -----------


def test_a_file_that_changes_all_the_time(
    versions: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchfits._io_engine import one_version

    monkeypatch.setattr(one_version, "PATIENCE", 0.1)
    path = str(tmp_path / "file.fits")
    turn = itertools.count()

    def work() -> None:
        _put(versions["tables"][next(turn) % 2], path, "rewritten")

    work()
    with pytest.raises(FileChangedError, match="changes the file all the time") as info:
        one_version.of_one_version(path, work)
    assert info.value.path == path
    assert isinstance(info.value, OSError) and isinstance(info.value, RuntimeError)
    assert next(turn) > 3


@pytest.mark.parametrize("rows", ["insert", "delete", "update", "append", "header"])
def test_a_scan_and_a_change_by_this_process(tmp_path: Path, rows: str) -> None:
    path = str(tmp_path / "file.fits")
    table = torchfits.table
    table.write(path, {"A": torch.arange(100)}, overwrite=True)
    scan = table.scan_torch(path, batch_size=40)
    assert next(scan)["A"].tolist() == list(range(40))
    if rows == "insert":
        table.insert_rows(path, {"A": torch.arange(3)}, row=0)
    elif rows == "delete":
        table.delete_rows(path, slice(0, 3))
    elif rows == "append":
        table.append_rows(path, {"A": torch.arange(3)})
    elif rows == "update":
        table.update_rows(path, {"A": torch.tensor([7])}, slice(50, 51))
    else:
        torchfits.update_header(path, {"NOTE": "x" * 60}, hdu=1)
    if rows in ("insert", "delete"):
        with pytest.raises(FileChangedError, match="scan it again"):
            next(scan)
        return
    # Each of the rows still has the number that it had when the scan began.
    want = list(range(40, 100))
    if rows == "update":
        want[10] = 7
    assert [int(a) for batch in scan for a in batch["A"]] == want
