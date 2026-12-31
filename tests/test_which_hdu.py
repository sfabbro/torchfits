"""Every function that takes ``hdu=`` finds the same HDU for the same words.

``read(path, hdu=("SCI", 2))`` gave the first ``SCI`` and HDU 2, all others refused the
pair, and ``table.read("cat.fits[1]")`` looked for the HDU behind the one in the name.
"""

from __future__ import annotations

import inspect
import pickle
import shutil

import numpy as np
import pytest
import torch
import torchfits
from torchfits import data, table
from torchfits._io_engine.which_hdu import NamedHDU, which_hdu

fits = pytest.importorskip("astropy.io.fits")

# Of two exposures: number, name, EXTVER. The value of the pixels and rows is the number.
HDUS = [
    (1, "SCI", 1),
    (2, "ERR", 1),
    (3, "CAT", 1),
    (4, "SCI", 2),
    (5, "ERR", 2),
    (6, "CAT", 2),
]


@pytest.fixture(scope="module")
def _original(tmp_path_factory):
    hdus = [fits.PrimaryHDU()]
    for number, name, version in HDUS:
        if name == "CAT":
            column = fits.Column("X", "J", array=[number] * number)
            hdu = fits.BinTableHDU.from_columns([column], name=name, ver=version)
        else:
            hdu = fits.ImageHDU(np.full((3, 4), number, "i4"), name=name, ver=version)
        hdu.header["NUMBER"] = number
        hdus.append(hdu)
    path = tmp_path_factory.mktemp("which") / "two.fits"
    fits.HDUList(hdus).writeto(path)
    return path


@pytest.fixture
def path(tmp_path, _original):
    return shutil.copy(_original, str(tmp_path / "two.fits"))


def _first(tensor):
    return int(tensor.flatten()[0])


def _reader(path, **options):
    with torchfits.open_subset_reader(path, **options) as reader:
        return _first(reader.read_subset(0, 0, 1, 1))


def _rows(path, **options):
    with torchfits.open_table_reader(path, **options) as reader:
        return _first(reader.read_torch()["X"])


def _open_image(path, **options):
    with torchfits.open_image(path, **options) as image:
        return _first(image.read())


def _of_item(dataset):
    item = dataset[0]
    return _first(item[0] if isinstance(item, tuple) else item)


# What finds the number that is in the HDU. All of them take hdu= as a keyword.
IMAGES = {
    "read": lambda p, **o: _first(torchfits.read(p, **o)),
    "read, with header": lambda p, **o: _first(
        torchfits.read(p, return_header=True, **o)[0]
    ),
    "read, mode": lambda p, **o: _first(torchfits.read(p, mode="image", **o)),
    "read, files": lambda p, **o: _first(torchfits.read([p, p], **o)[1]),
    "read_batch": lambda p, **o: _first(torchfits.read_batch([p, p], **o)[1]),
    "read_tensor": lambda p, **o: _first(torchfits.read_tensor(p, **o)),
    "read_hdus": lambda p, hdu=0: _first(torchfits.read_hdus(p, [hdu])[0]),
    "read_subset": lambda p, hdu=0: _first(torchfits.read_subset(p, hdu, 0, 0, 1, 1)),
    "read_cutouts": lambda p, hdu=0: _first(
        torchfits.read_cutouts(p, hdu, [[0, 0]], 1)
    ),
    "open_subset_reader": _reader,
    "open_image": _open_image,
    "FitsImageDataset": lambda p, **o: _of_item(data.FitsImageDataset([p], **o)),
    "FitsTensorDataset": lambda p, **o: _of_item(data.FitsTensorDataset([p], **o)),
}
HEADERS = {
    "read_header": lambda p, **o: torchfits.read_header(p, **o)["NUMBER"],
    "read_keys": lambda p, **o: torchfits.read_keys(p, ["NUMBER"], **o)["NUMBER"],
}
TABLES = {
    "read": lambda p, **o: _first(torchfits.read(p, **o)["X"]),
    "read, rows": lambda p, **o: _first(torchfits.read(p, row_slice=(1, 2), **o)["X"]),
    "table.read": lambda p, **o: table.read(p, **o)["X"][0].as_py(),
    "table.read_torch": lambda p, **o: _first(table.read_torch(p, **o)["X"]),
    "table.scan": lambda p, **o: next(iter(table.scan(p, **o)))["X"][0].as_py(),
    "table.scan_torch": lambda p, **o: _first(
        next(iter(table.scan_torch(p, **o)))["X"]
    ),
    "table.reader": lambda p, **o: next(iter(table.reader(p, **o)))["X"][0].as_py(),
    "table.read_astropy": lambda p, **o: table.read_astropy(p, **o)["X"][0],
    "open_table_reader": _rows,
    "read_nrows": torchfits.read_nrows,
    "read_table_info": lambda p, **o: torchfits.read_table_info(p, **o)["nrows"],
    "FitsTableDataset": lambda p, **o: len(data.FitsTableDataset(p, **o)),
}


def _file(path):
    return path.split("[")[0]


def _append(path, **options):
    table.append_rows(path, {"X": np.array([0], "i4")}, **options)
    path = _file(path)
    counts = [torchfits.read_nrows(path, 3) - 3, torchfits.read_nrows(path, 6) - 6]
    return 3 if counts == [1, 0] else 6 if counts == [0, 1] else counts


def _changed_header(change):
    def ask(path, **options):
        change(path, **options)
        with fits.open(_file(path)) as hdus:
            found = [h.header["NUMBER"] for h in hdus[1:] if h.header.get("NEW") == 1]
        return found[0] if len(found) == 1 else found

    return ask


def _changed_names(change):
    def ask(path, **options):
        change(path, **options)
        with fits.open(_file(path)) as hdus:
            tables = [h for h in hdus[1:] if h.name == "CAT"]
            found = [h.header["NUMBER"] for h in tables if h.columns.names != ["X"]]
        return found[0] if len(found) == 1 else found

    return ask


def _missing(change):
    def ask(path, **options):
        change(path, **options)
        with fits.open(_file(path)) as hdus:
            there = {h.header.get("NUMBER") for h in hdus}
        gone = {number for number, *_ in HDUS} - there
        return gone.pop() if len(gone) == 1 else gone

    return ask


def _checksums(path, **options):
    torchfits.write_checksums(path, **options)
    with fits.open(_file(path)) as hdus:
        found = [h.header["NUMBER"] for h in hdus[1:] if "DATASUM" in h.header]
    assert torchfits.verify_checksums(path, **options)["status"] == "ok"
    return found[0] if len(found) == 1 else found


def _box(path, **options):
    torchfits.write_subset(path, np.full((1, 1), -1, "i4"), (0, 0), **options)
    with fits.open(_file(path)) as hdus:
        found = [n for n, name, _ in HDUS if name != "CAT" and hdus[n].data[0, 0] == -1]
    return found[0] if len(found) == 1 else found


EDITS = {
    "update_header": _changed_header(
        lambda p, **o: torchfits.update_header(p, {"NEW": 1}, **o)
    ),
    "write_checksums": _checksums,
    "delete_hdu": _missing(lambda p, **o: torchfits.delete_hdu(p, **o)),
    "replace_hdu": _missing(
        lambda p, **o: torchfits.replace_hdu(p, data=torch.zeros(2), header={}, **o)
    ),
}
IMAGE_EDITS = {"write_subset": _box}
TABLE_EDITS = {
    "append_rows": _append,
    "rename_columns": _changed_names(
        lambda p, **o: table.rename_columns(p, {"X": "Y"}, **o)
    ),
    "insert_column": _changed_names(
        lambda p, hdu: table.insert_column(
            p, "Y", np.zeros(torchfits.read_nrows(p, hdu=hdu)), hdu=hdu
        )
    ),
}
CASES = [
    (f"{kind}: {name}", ask, version)
    for version in (1, 2)
    for kind, asks in {
        "SCI": {**IMAGES, **HEADERS, **EDITS, **IMAGE_EDITS},
        "CAT": {**TABLES, **HEADERS, **EDITS, **TABLE_EDITS},
    }.items()
    for name, ask in asks.items()
]


@pytest.mark.parametrize(
    "case, ask, version", CASES, ids=[f"{case}, {v}" for case, _, v in CASES]
)
def test_a_name_with_a_version_is_one_hdu(path, case, ask, version):
    kind = case[:3]
    number = next(n for n, name, v in HDUS if (name, v) == (kind, version))
    copy = path + ".copy"
    for hdu in ((kind, version), (kind.lower(), np.int64(version)), number):
        shutil.copy(path, copy)
        assert ask(copy, hdu=hdu) == number, hdu


@pytest.mark.parametrize(
    "case, ask, version", CASES, ids=[f"{case}, {v}" for case, _, v in CASES]
)
def test_an_extension_in_the_name_of_the_file_is_the_hdu(path, case, ask, version):
    kind = case[:3]
    number = next(n for n, name, v in HDUS if (name, v) == (kind, version))
    copy = path + ".copy"
    needs_hdu = case[5:] in ("insert_column", "delete_hdu", "replace_hdu")
    for named in (f"[{number}]", f"[{kind},{version}]", f"[{kind.lower()}, {version}]"):
        # The same HDU a second time does no harm, and 0 was the way to say it in 1.4.
        for more in ({}, {"hdu": number}, {"hdu": (kind, version)}, {"hdu": 0}):
            if needs_hdu and not more:
                continue
            shutil.copy(path, copy)
            assert ask(copy + named, **more) == number, (named, more)
        for hdu in (2, "ERR", ("ERR", 2)):
            shutil.copy(path, copy)
            with pytest.raises(ValueError, match="another one"):
                ask(copy + named, hdu=hdu)
            assert open(copy, "rb").read() == open(path, "rb").read()


def test_all_functions_with_hdu_are_tested():
    """A new function that takes ``hdu=`` needs a line in one of the tables above."""
    asked = " ".join(name for name, _, _ in CASES)
    # What passes hdu= on to one of the others, or has tests below.
    others = {
        "read_shape read_extname read_hdu_type read_colnames read_hdus schema",
        "insert_rows delete_rows update_rows replace_column drop_columns group_members",
        "verify_checksums read_arrow read_polars read_pandas",
    }
    known = set(" ".join([asked, *others]).replace("table.", "").split())
    for module in (torchfits, table):
        for name in module.__all__:
            thing = getattr(module, name)
            if not inspect.isfunction(thing) or name in known:
                continue
            parameters = inspect.signature(thing).parameters
            assert "hdu" not in parameters, f"{module.__name__}.{name}"


def test_the_others_find_it_too(path):
    second = ("SCI", 2)
    assert torchfits.read_shape(path, second) == (32, (3, 4))
    assert torchfits.read_extname(path, second) == "SCI"
    assert torchfits.read_hdu_type(path, ("CAT", 2)) == "BINARY_TABLE"
    assert torchfits.read_colnames(path + "[CAT,2]") == ["X"]
    assert [field.name for field in table.schema(path, hdu=("CAT", 2))] == ["X"]
    rows = {"X": np.array([9], "i4")}
    table.insert_rows(path, rows, row=0, hdu=("CAT", 2))
    table.update_rows(path, rows, (1, 2), hdu=("CAT", 2))
    table.delete_rows(path + "[CAT,2]", (2, 3))
    table.replace_column(path, "X", table.read_torch(path, 6)["X"], hdu=("CAT", 2))
    assert table.read_torch(path, 6)["X"].tolist() == [9, 9, 6, 6, 6, 6]
    assert table.read_torch(path, 3)["X"].tolist() == [3, 3, 3]
    table.insert_column(path, "Y", np.zeros(6), hdu=("CAT", 2))
    table.drop_columns(path + "[6]", ["Y"])
    assert torchfits.read_colnames(path, 6) == ["X"]


def test_several_hdus_in_one_call(path):
    wanted = [("SCI", 2), "ERR", 5, ("ERR", 1)]
    for hdus in (wanted, tuple(wanted)):
        assert [_first(x) for x in torchfits.read(path, hdu=hdus)] == [4, 2, 5, 2]
        assert [_first(x) for x in torchfits.read_hdus(path, hdus)] == [4, 2, 5, 2]
    both = torchfits.read(path, hdu=[("SCI", 2), ("CAT", 2)])
    assert (_first(both[0]), _first(both[1]["X"])) == (4, 6)
    # Two numbers, or two names, are two HDUs as before.
    assert [_first(x) for x in torchfits.read(path, hdu=(4, 5))] == [4, 5]
    assert [_first(x) for x in torchfits.read(path, hdu=("SCI", "ERR"))] == [1, 2]
    channels, _ = data.FitsImageDataset([path], hdu=[("SCI", 2), ("ERR", 2)])[0]
    assert [_first(channel) for channel in channels] == [4, 5]


def test_a_list_of_hdus_takes_names_with_versions(path):
    with torchfits.open(path) as hdus:
        assert hdus["SCI", 2].header["NUMBER"] == 4
        assert hdus["sci"].header["NUMBER"] == 1
        assert ("SCI", 2) in hdus and ("SCI", 3) not in hdus
        with pytest.raises(torchfits.HDUNotFoundError, match=r"\('SCI', 3\)"):
            hdus["SCI", 3]
        with pytest.raises(TypeError, match="'SCI', 2"):
            hdus["SCI", "2"]


@pytest.mark.parametrize("ask", [IMAGES["read"], *HEADERS.values(), *EDITS.values()])
def test_a_version_that_is_not_there(path, ask):
    for where, more in ((path, ("SCI", 3)), (path + "[SCI,3]", 0)):
        with pytest.raises(torchfits.HDUNotFoundError, match="SCI"):
            ask(where, hdu=more)


def test_the_error_for_a_name_says_which_ones_there_are(path):
    there = r"1 'SCI', 2 'ERR', 3 'CAT', 4 \('SCI', 2\), 5 \('ERR', 2\), 6 \('CAT', 2\)"
    for ask in (
        lambda: torchfits.read(path, hdu="SKY"),
        lambda: torchfits.read_header(path, "SKY"),
        lambda: torchfits.read_subset(path, "SKY", 0, 0, 1, 1),
        lambda: table.read(path, hdu="SKY"),
        lambda: torchfits.update_header(path, {"A": 1}, hdu="SKY"),
        lambda: torchfits.delete_hdu(path, "SKY"),
        lambda: torchfits.table.append_rows(path, {"X": [1]}, hdu="SKY"),
    ):
        with pytest.raises(torchfits.HDUNotFoundError, match=f"'SKY'.*{there}"):
            ask()
    torchfits.write(path, torch.zeros(2, 2), overwrite=True)
    with pytest.raises(torchfits.HDUNotFoundError, match="No HDU has a name"):
        torchfits.read(path, hdu="SKY")


def test_some_functions_are_about_the_whole_file(path):
    calls = {
        "open": torchfits.open,
        "insert_hdu": lambda path: torchfits.insert_hdu(path, torch.zeros(2, 2)),
    }
    for name, call in calls.items():
        for extension in ("[1]", "[SCI,2]"):
            why = (
                rf"names an HDU, and {name}\(\) is about the whole file: pass '{path}'"
            )
            with pytest.raises(ValueError, match=why):
                call(path + extension)
    with torchfits.open(path + "[0]") as hdus:
        assert len(hdus) == 7
    assert torchfits.read_num_hdus(path + "[SCI,2]") == 7
    calls["insert_hdu"](path + "[0]")
    assert torchfits.read_num_hdus(path) == 8


def test_the_version_is_1_without_a_card(tmp_path):
    path = str(tmp_path / "a.fits")
    torchfits.write(path, torch.zeros(2, 2), header={"EXTNAME": "A"})
    assert torchfits.read(path, hdu=("A", 1)).shape == (2, 2)
    with pytest.raises(torchfits.HDUNotFoundError):
        torchfits.read(path, hdu=("A", 2))


def test_a_name_with_a_comma(tmp_path):
    path = str(tmp_path / "a.fits")
    hdus = [("A", 1), ("A", 2), ("A,2", 1)]
    images = [
        fits.ImageHDU(np.full((1, 1), i), name=n, ver=v)
        for i, (n, v) in enumerate(hdus)
    ]
    fits.HDUList([fits.PrimaryHDU(), *images]).writeto(path)
    assert _first(torchfits.read(path, hdu=("A", 2))) == 1
    assert _first(torchfits.read(path, hdu="A,2")) == 2
    assert NamedHDU("A", 2) != "A,2" and "A,2" != NamedHDU("A", 2)
    assert len({NamedHDU("A", 2), NamedHDU("A", 2), "A,2"}) == 2


def test_the_name_goes_to_other_processes(path):
    named = pickle.loads(pickle.dumps(NamedHDU("SCI", 2)))
    assert named == NamedHDU("SCI", 2) and repr(named) == "('SCI', 2)"
    dataset = data.FitsImageDataset([path] * 2, hdu=("SCI", 2))
    loader = torch.utils.data.DataLoader(dataset, num_workers=1)
    assert [_first(batch) for batch, _ in loader] == [4, 4]


@pytest.mark.parametrize("hdu", [None, "auto"])
def test_without_an_hdu_a_table_is_the_first_one(path, hdu):
    assert table.read(path, hdu=hdu)["X"][0].as_py() == 3
    assert _first(table.read_torch(path, hdu=hdu)["X"]) == 3
    assert next(iter(table.scan(path, hdu=hdu)))["X"][0].as_py() == 3
    assert _first(torchfits.read(path, hdu=hdu, mode="table")["X"]) == 3
    assert _first(torchfits.read(path, hdu=hdu, columns=["X"])["X"]) == 3
    torchfits.write(path, torch.zeros(2, 2), overwrite=True)
    for read in (table.read, table.read_torch, torchfits.read):
        with pytest.raises(torchfits.HDUTypeError, match="has no table"):
            read(path, hdu=hdu, **({"mode": "table"} if read is torchfits.read else {}))


def test_a_read_begins_with_the_first_hdu_that_has_data(path, tmp_path):
    """It was an empty tensor for each compressed image and each catalog."""
    assert _first(torchfits.read(path)) == 1
    image, header = torchfits.read(path, return_header=True)
    assert (_first(image), header["NUMBER"]) == (1, 1)
    other = str(tmp_path / "a.fits.fz")
    torchfits.write(other, torch.full((4, 5), 7, dtype=torch.int16), compress=True)
    assert torchfits.read(other).shape == (4, 5)
    torchfits.table.write(other, {"X": np.arange(3)}, overwrite=True)
    assert torchfits.read(other)["X"].tolist() == [0, 1, 2]
    assert torchfits.read(other, hdu=0).numel() == 0
    torchfits.write(other, torch.ones(2, 2), overwrite=True)
    assert torchfits.read(other).shape == (2, 2)
    fits.PrimaryHDU().writeto(other, overwrite=True)
    assert torchfits.read(other).numel() == 0


def test_which_hdu_keeps_what_it_does_not_know():
    for path, hdu in [
        ("a.fits", 1),
        ("a.fits", "SCI"),
        ("a.fits[1:2,1:2]", 0),
        ("a.fits[1][1:2,1:2]", 0),
        ("a.fits[SCI,1,B]", 0),
        ("a.fits[X > 1]", 1),
        ("a.fits", [1, 2]),
        ("a.fits", (1, 2)),
        ("a.fits", (True, 2)),
        ("a.fits", ("SCI", True)),
        (b"a.fits[1]", 1),
        (None, None),
    ]:
        assert which_hdu(path, hdu) == (path, hdu)


def test_urls_can_name_an_hdu():
    url = "https://example.org/a.fits"
    assert which_hdu(f"{url}[2]", 0) == (url, 2)
    assert which_hdu(f"{url}[SCI,2]", None) == (url, NamedHDU("SCI", 2))
    with pytest.raises(ValueError, match="another one"):
        which_hdu(f"{url}[2]", 3)
