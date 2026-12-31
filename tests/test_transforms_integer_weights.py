"""A plane of weights can be stored as integers, and it means the same then."""

from __future__ import annotations

import inspect

import pytest
import torch
from test_transforms_gradients import ARGUMENTS

import torchfits
from torchfits import transforms as T
from torchfits.data import FitsImageDataset
from torchfits.transforms import helpers

# The base class, one for tables, and one that is about the integers of an image.
OTHERS = {"FITSTransform", "FITSScaleColumns", "TNullToNan"}
INTEGERS = [
    *(torch.uint8, torch.int16, torch.uint16, torch.int32, torch.uint32, torch.int64),
]


@pytest.fixture(params=["here", "on a GPU"])
def by(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Whose code does it: that of torchfits for the CPU, or that of PyTorch."""
    monkeypatch.setattr(helpers, "_ALLOW_HOST_SYNC", request.param == "here")


def made(name: str) -> T.FITSTransform:
    kind = getattr(T, name)
    more = {}
    if "propagate_ivar" in inspect.signature(kind).parameters:
        more["propagate_ivar"] = True
    return kind(*ARGUMENTS.get(name, ()), **more)


ALL = [
    name
    for name, kind in inspect.getmembers(T, inspect.isclass)
    if issubclass(kind, T.FITSTransform) and name not in OTHERS
]


@pytest.mark.filterwarnings("ignore:.*companion 'ivar' is passed")
@pytest.mark.parametrize("dtype", INTEGERS, ids=str)
@pytest.mark.parametrize("name", ALL)
def test_weights_of_integers(by: None, name: str, dtype: torch.dtype) -> None:
    """They were multiplied by the square of a factor that was cut to an integer, which
    made 0 of them, "no data"."""
    generator = torch.Generator().manual_seed(5)
    flux = torch.rand(2, 32, 32, generator=generator) * 0.3 + 5
    weights = torch.randint(0, 200, (2, 32, 32), generator=generator)

    def run(ivar: torch.Tensor) -> list[torch.Tensor]:
        transform = made(name)
        torch.manual_seed(7)
        out = transform({"flux": flux, "ivar": ivar})
        found = [out["flux"], out["ivar"]]
        try:
            back = transform.inverse(out)
        except (NotImplementedError, RuntimeError, ValueError):
            return found
        return [*found, back["flux"], back["ivar"]]

    of_floats = run(weights.to(torch.float32))
    of_integers = run(weights.to(dtype))
    assert len(of_floats) == len(of_integers)
    for one, other in zip(of_integers, of_floats):
        assert one.shape == other.shape
        torch.testing.assert_close(
            one.to(torch.float64),
            other.to(torch.float64),
            equal_nan=True,
            rtol=1e-6,
            atol=0,
        )


@pytest.mark.parametrize("dtype", INTEGERS, ids=str)
@pytest.mark.parametrize("kind", ["variance", "sigma", "ivar"])
def test_planes_of_uncertainties_of_integers(dtype: torch.dtype, kind: str) -> None:
    """20 * 20 is 144 in ``uint8``."""
    top = min(torch.iinfo(dtype).max, 60000)
    values = torch.tensor([0, 1, 20, 100, top])
    exact = values.to(torch.float64)
    for of, same in ((T.ivar_from, "ivar"), (T.sigma_from, "sigma")):
        found = of(values.to(dtype), kind)
        if kind == same:
            assert found.dtype == dtype and found.tolist() == values.tolist()
            continue
        assert found.dtype == (torch.float64 if dtype == torch.int64 else torch.float32)
        torch.testing.assert_close(
            found.to(torch.float64), of(exact, kind), rtol=1e-6, atol=0
        )
        assert found[1:].all() and found[1:].isfinite().all()


def test_a_dataset_with_a_weight_map_of_integers(tmp_path) -> None:
    path = str(tmp_path / "image.fits")
    flux = torch.randn(64, 64, generator=torch.Generator().manual_seed(1)) * 0.3 + 5
    sci = torchfits.TensorHDU(flux, header={"EXTNAME": "SCI"})
    weights = torch.full((64, 64), 4, dtype=torch.int16)
    ivar = torchfits.TensorHDU(weights, header={"EXTNAME": "IVAR"})
    torchfits.write(path, torchfits.HDUList([sci, ivar]))
    data = FitsImageDataset(
        [path], hdu="SCI", ivar_hdu="IVAR", transform=T.RobustNormalize()
    )
    found = data[0][0]["ivar"]
    assert found.shape[-2:] == flux.shape
    middle = flux.median()
    scale = 1.4826 * (flux - middle).abs().median()
    torch.testing.assert_close(
        found, torch.full_like(found, 4 * float(scale) ** 2), rtol=1e-3, atol=0
    )


@pytest.mark.parametrize("dtype", [*INTEGERS, torch.uint64], ids=str)
@pytest.mark.parametrize(
    "transform",
    [T.RandomFlip(1.0), T.RandomRot90(), T.RandomCrop(3), T.RandomCutout(2)],
)
def test_images_of_integers_move(
    by: None, transform: T.FITSTransform, dtype: torch.dtype
) -> None:
    """PyTorch 2.12 cannot do that with unsigned ones."""
    top = min(torch.iinfo(dtype).max, 2**63 - 1)
    image = torch.arange(64)
    image[:9] = top
    image = image.reshape(1, 8, 8).to(dtype)
    torch.manual_seed(3)
    found = transform(image)
    torch.manual_seed(3)
    wanted = transform(image.to(torch.float64))
    assert found.dtype in (dtype, torch.float32, torch.float64)
    if isinstance(transform, T.RandomCutout):
        wanted = wanted.nan_to_num(0)
        found = found.to(torch.float64).nan_to_num(0)
    torch.testing.assert_close(found.to(torch.float64), wanted, rtol=1e-6, atol=0)
