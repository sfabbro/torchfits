"""Public functions that no other test calls."""

from __future__ import annotations

import json

import pytest
import torch

import torchfits
from torchfits import Header, HDUList, TableHDU, TensorHDU
from torchfits._hdu.groups import RandomGroups
from torchfits.data import datasets, remote
from torchfits.data._packed import PackedBatch
from torchfits.transforms import (
    ArcsinhStretch,
    IvarNoise,
    Payload,
    RandomCutout,
)
from torchfits.transforms.state import DataState, is_payload, set_flux

pa = pytest.importorskip("pyarrow")


@pytest.fixture
def table_file(tmp_path):
    path = str(tmp_path / "table.fits")
    columns = {
        "ID": torch.arange(10),
        "MAG": torch.linspace(15.0, 24.0, 10, dtype=torch.float64),
        "POS": torch.arange(20, dtype=torch.float32).reshape(10, 2),
    }
    torchfits.table.write(path, columns)
    return path


# Headers and lists of HDUs


def test_popitem_takes_the_last_key_with_all_its_cards():
    header = Header({"OBJECT": "M31", "EXPTIME": 30.0})
    header.add_history("first")
    header.add_history("second")
    key, _ = header.popitem()
    assert key == "HISTORY"
    assert "HISTORY" not in header and header.get_history() == []
    assert header.popitem() == ("EXPTIME", 30.0)
    assert header.popitem() == ("OBJECT", "M31")
    assert len(header) == 0 and [card.key for card in header.cards] == []
    with pytest.raises(KeyError):
        header.popitem()


def test_append_adds_an_hdu_that_is_written(tmp_path):
    image = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    hdus = HDUList([TensorHDU(data=image)])
    hdus.append(TensorHDU(data=image + 1, header=Header({"EXTNAME": "MORE"})))
    hdus.append(TableHDU({"ID": torch.arange(4)}, header=Header({"EXTNAME": "ROWS"})))
    assert len(hdus) == 3 and hdus["MORE"] is hdus[1]
    path = str(tmp_path / "three.fits")
    hdus.write(path)
    assert torch.equal(torchfits.read(path, hdu="MORE"), image + 1)
    assert torchfits.read(path, hdu="ROWS")["ID"].tolist() == [0, 1, 2, 3]


# Tables


def test_materialize_and_tensors_of_a_table_in_memory():
    columns = {
        "ID": torch.arange(3).reshape(3, 1),
        "POS": torch.ones(3, 2),
        "NAME": ["a", "b", "c"],
    }
    table = TableHDU(columns)
    assert table.materialize() is table
    tensors = table.to_tensor_dict()
    assert list(tensors) == ["ID", "POS"]
    assert tensors["ID"].shape == (3,) and tensors["POS"].shape == (3, 2)


def test_filter_of_a_table_in_a_file(table_file):
    with torchfits.open(table_file) as hdus:
        some = hdus[1].filter("MAG < 18 AND ID > 0")
        assert isinstance(some, TableHDU)
        assert some["ID"].tolist() == [1, 2]
        assert some["POS"].tolist() == [[2, 3], [4, 5]]
        assert hdus[1].filter("ID > 100").num_rows == 0


@pytest.mark.parametrize("way", ["scan_arrow", "reader_arrow"])
def test_arrow_batches_of_a_part_of_a_table(table_file, way):
    with torchfits.open(table_file) as hdus:
        part = hdus[1].select(["MAG", "ID"]).head(7)
        batches = list(getattr(part, way)(batch_size=3))
        assert [batch.num_rows for batch in batches] == [3, 3, 1]
        rows = pa.Table.from_batches(batches)
        assert rows.column_names == ["MAG", "ID"]
        assert rows["ID"].to_pylist() == list(range(7))
        for name in ("hdu", "columns", "row_slice"):
            with pytest.raises(TypeError, match=name):
                getattr(part, way)(**{name: None})


def test_to_device_keeps_all_of_the_groups():
    groups = RandomGroups(
        data=torch.ones(2, 3), par_array=torch.zeros(2, 1), parnames=("UU",)
    )
    moved = groups.to("meta")
    assert moved.data.device.type == moved.par_array.device.type == "meta"
    assert moved.parnames == ("UU",) and moved.header is groups.header
    assert groups.data.device.type == "cpu"


# Data for training


def test_zeropoints_of_the_bands_of_a_dataset(tmp_path):
    path = str(tmp_path / "bands.fits")
    hdus = HDUList([TensorHDU(data=torch.zeros(4, 4))])
    for band, zeropoint in (("G", 25.5), ("R", 26.25), ("I", None)):
        about = {"EXTNAME": band}
        if zeropoint is not None:
            about["MAGZP"] = zeropoint
        hdus.append(TensorHDU(data=torch.ones(4, 4), header=Header(about)))
    hdus.write(path)
    dataset = datasets.FitsImageDataset([path], hdu=["G", "I"])
    assert dataset.band_zeropoints() == {"G": 25.5, "I": None}
    dataset = datasets.FitsImageDataset([path], hdu=2)
    assert dataset.band_zeropoints() == {"R": 26.25}


def test_pinned_batches_are_the_same(monkeypatch):
    pinned = []

    def pin(tensor):
        pinned.append(tensor)
        return tensor.clone()

    # Real pinned memory needs a GPU.
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    buffer = torch.arange(8, dtype=torch.uint8)
    large = torch.ones(3)
    batch = PackedBatch(buffer, {"large": large, "name": "a"})
    moved = batch.pin_memory()
    assert isinstance(moved, PackedBatch)
    assert {id(tensor) for tensor in pinned} == {id(buffer), id(large)}
    assert torch.equal(moved.buffer, buffer) and moved.buffer is not buffer
    assert torch.equal(moved.unpack()["large"], large)
    assert moved.unpack()["name"] == "a"


def test_payloads_come_from_tensors_and_dicts():
    flux, ivar = torch.ones(2, 2), torch.full((2, 2), 4.0)
    whole = Payload(flux, ivar=ivar, state=DataState.PHYSICAL, meta={"band": "g"})
    assert Payload.coerce(whole) is whole
    as_dict = whole.to_dict()
    assert list(as_dict) == ["flux", "ivar", "state", "meta"]
    assert as_dict["meta"] is not whole.meta
    again = Payload.coerce({**as_dict, "state": "physical", "mask": "no tensor"})
    assert again.flux is flux and again.ivar is ivar and again.mask is None
    assert again.state is DataState.PHYSICAL and again.meta == {"band": "g"}
    assert Payload.coerce(flux).to_dict() == {"flux": flux}
    for wrong in ({"ivar": ivar}, [1.0], None):
        with pytest.raises(TypeError):
            Payload.coerce(wrong)
        assert not is_payload(wrong)
    assert is_payload(whole) and is_payload(as_dict) and not is_payload(flux)


def test_set_flux_keeps_the_container():
    flux, other = torch.ones(2), torch.zeros(2)
    payload = Payload(flux, ivar=flux)
    changed = set_flux(payload, other)
    assert changed.flux is other and changed.ivar is flux and payload.flux is flux
    given = {"flux": flux, "label": 3}
    assert set_flux(given, other) == {"flux": other, "label": 3}
    assert given["flux"] is flux
    assert set_flux(flux, other) is other


def test_a_transform_knows_whether_there_is_an_ivar():
    stretch, flux = ArcsinhStretch(), torch.ones(2)
    assert stretch.carries_companions({"flux": flux, "ivar": flux})
    assert stretch.carries_companions(flux, Payload(flux, ivar=flux))
    assert not stretch.carries_companions(flux, {"flux": flux}, Payload(flux))
    assert not stretch.carries_companions()


@pytest.mark.parametrize("transform", [RandomCutout(2), IvarNoise()])
def test_random_changes_have_no_inverse(transform):
    with pytest.raises(RuntimeError, match=type(transform).__name__):
        transform.inverse(torch.ones(1, 4, 4))


# Caches


def test_directory_for_downloads(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(tmp_path / "here"))
    assert remote.remote_cache_dir() == torchfits.cache.remote_cache_root()
    assert tmp_path in remote.remote_cache_dir().parents


def test_clearing_a_part_of_the_caches(table_file):
    torchfits.read(table_file, hdu=1)
    for name in ("fits_table_data", "fits_header_metadata", "all"):
        torchfits.io.clear_cache_subsystem(name)
        assert torchfits.read(table_file, hdu=1)["ID"].tolist() == list(range(10))
    with pytest.raises(KeyError, match="unknown"):
        torchfits.io.clear_cache_subsystem("unknown")
    torchfits.table.clear_cache()
    assert torchfits.table.read(table_file)["ID"].to_pylist() == list(range(10))


def test_json_of_what_json_does_not_know():
    from torchfits.cli.common import json_default

    values = {"numbers": torch.arange(3), "path": 1 + 2j}
    assert json.loads(json.dumps(values, default=json_default)) == {
        "numbers": [0, 1, 2],
        "path": "(1+2j)",
    }
