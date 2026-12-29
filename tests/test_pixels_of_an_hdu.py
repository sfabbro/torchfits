"""``hdu.data`` for somebody who comes from Astropy, where it is an array.

``numpy.asarray`` made an array of no axes with one Python object of it, and ``mean``, ``*``
and ``data[...] = `` failed with errors that did not say what to call.
"""

import numpy as np
import pytest
import torch

import torchfits

_PIXELS = torch.arange(24.0).reshape(4, 6) - 3


def _file(path, kind):
    data = _PIXELS
    if kind == "cube":
        data = torch.arange(60, dtype=torch.int16).reshape(3, 4, 5)
    elif kind == "line":
        data = torch.arange(7).to(torch.uint16)
    elif kind == "bytes":
        data = torch.arange(12, dtype=torch.uint8).reshape(3, 4)
    torchfits.write(
        path, data, header={"EXTNAME": "SCI"}, compress=kind == "compressed"
    )
    return data


@pytest.mark.parametrize("kind", ["image", "cube", "line", "bytes", "compressed"])
def test_numpy_and_torch_read_all_pixels(tmp_path, kind):
    data = _file(tmp_path / "a.fits", kind)
    with torchfits.open(tmp_path / "a.fits") as hdus:
        hdu = hdus["SCI"]
        view = hdu.data
        assert (view.shape, view.ndim) == (data.shape, data.ndim)
        array = np.asarray(view)
        assert (array.shape, array.dtype) == (tuple(data.shape), data.numpy().dtype)
        np.testing.assert_array_equal(array, data.numpy())
        assert np.asarray(view, dtype="f8").dtype == np.float64
        assert np.array(view, copy=True).sum() == data.sum()
        for tensor in (torch.as_tensor(view), torch.from_dlpack(view)):
            assert tensor.dtype == data.dtype
            assert torch.equal(tensor, data)
        assert np.mean(view) == pytest.approx(data.double().mean().item())
        with pytest.raises(ValueError, match="copy"):
            np.asarray(view, copy=False)
        # What the HDU says without reading.
        assert (hdu.name, hdu.shape, hdu.dtype) == ("SCI", data.shape, data.dtype)
    assert (hdu.name, hdu.shape) == ("SCI", data.shape)


@pytest.mark.parametrize("kind", ["image", "cube", "spectrum"])
def test_parts_and_length_agree(tmp_path, kind):
    """``hdu.data[y, x]`` cuts all planes of a cube, so that it is no list of them."""
    data = {
        "image": torch.arange(12.0).reshape(3, 4),
        "cube": torch.arange(24.0).reshape(2, 3, 4),
        "spectrum": torch.arange(5.0),
    }[kind]
    path = tmp_path / "a.fits"
    torchfits.write(path, data)
    with torchfits.open(path) as hdul:
        view = hdul[0].data
        assert torch.equal(view[...], data)
        assert bool(view)
        if kind == "cube":
            for ask in (len, list, iter):
                with pytest.raises(TypeError, match="3 axes.*hdu.data.shape is"):
                    ask(view)
            assert torch.equal(view[1:3, 0:2], data[:, 1:3, 0:2])
            assert torch.equal(view[1], data[:, 1:2])
        else:
            assert len(view) == len(data) == len(list(view))
            assert torch.equal(torch.cat(list(view)), data)
            assert torch.equal(view[1], data[1:2])


@pytest.mark.parametrize(
    "work",
    [
        lambda view: view * 2,
        lambda view: 2 * view,
        lambda view: view - view,
        lambda view: 1 / view,
        lambda view: -view,
        lambda view: abs(view),
        lambda view: view > 0,
        lambda view: view**2,
        lambda view: view @ view,
        lambda view: np.ones((4, 6)) * view,
        lambda view: torch.ones(4, 6) + view,
    ],
)
def test_calculations_say_how(tmp_path, work):
    _file(tmp_path / "a.fits", "image")
    with torchfits.open(tmp_path / "a.fits") as hdus:
        with pytest.raises(TypeError, match=r"hdu.data\[...\] or hdu.to_tensor"):
            work(hdus[0].data)


def test_attributes_and_changes_say_what_to_call(tmp_path):
    _file(tmp_path / "a.fits", "image")
    with torchfits.open(tmp_path / "a.fits") as hdus:
        hdu = hdus[0]
        for name in ("mean", "T", "astype", "numpy"):
            with pytest.raises(AttributeError, match=f"{name}.*hdu.to_tensor"):
                getattr(hdu.data, name)
        assert not hasattr(hdu.data, "__array_interface__")
        with pytest.raises(TypeError, match="write_subset.*replace_hdu"):
            hdu.data[0, 0] = 5
        with pytest.raises(AttributeError, match="replace_hdu"):
            hdu.data = torch.zeros(4, 6)
    assert torch.equal(torchfits.read(tmp_path / "a.fits"), _PIXELS)


def test_an_hdu_without_pixels(tmp_path):
    torchfits.table.write(tmp_path / "t.fits", {"X": np.arange(3)}, extname="CAT")
    with torchfits.open(tmp_path / "t.fits") as hdus:
        empty, table = hdus
        assert (empty.name, empty.shape) == ("PRIMARY", ())
        with pytest.raises(TypeError, match="without pixels"):
            len(empty.data)
        with pytest.raises(ValueError, match="no data"):
            np.asarray(empty.data)
        assert table.name == "CAT"
    assert torchfits.TableHDU({"X": torch.arange(3)}).name == ""


def test_an_hdu_that_is_in_memory():
    hdu = torchfits.TensorHDU(_PIXELS, header={"EXTNAME": "NEW"})
    assert (hdu.name, hdu.shape, hdu.dtype) == ("NEW", (4, 6), torch.float32)
