"""The HCOMPRESS engines and the core give CFITSIO's pixels, and agree on damage. The gate checks the engines harder."""

import ctypes
import shlex
import struct
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest

from gate import probes
from gate.batches import PADDING, BoxBatch
from gate.sessions import BOX
from torchfits._image.core import library

PLANTED = Path(__file__).resolve().parents[1] / "planted"
TILES = Path(__file__).resolve().parents[2] / "rust/tiles"
REFERENCE = "hcompress_boxes/reference/engine"
ENGINES = [str(path.relative_to(TILES / "engines"))[:-5] for path in TILES.glob("engines/hcompress_boxes/*/*.toml")]
GUARD = 0x5A5A5A5A
SMOOTH = 1


def kernel(about, folder):
    """An engine as a function from a BoxBatch to (is_damaged, the whole array)."""
    engine = tomllib.loads(about.read_text())
    if not set(engine["needs"]) <= set(Path("/proc/cpuinfo").read_text().split()):
        pytest.skip(f"needs {engine['needs']}")
    path = folder / f"{engine['name']}.so"
    command = engine["build"].format(include=TILES / "include", out=path)
    subprocess.run(shlex.split(command), cwd=about.parent, check=True)
    return caller(ctypes.CDLL(path)[engine["symbol"]])


def caller(function):
    function.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p]

    def call(batch):
        out, is_damaged = np.full(batch.room(), GUARD, "i4"), np.full(len(batch.start), 2, "u1")
        boxes = np.zeros(len(batch.start), BOX)
        boxes["src"], boxes["len"] = batch.data.ctypes.data + batch.start, batch.length
        boxes["tile"], boxes["corner"], boxes["size"] = batch.tile, batch.corner, batch.size
        boxes["out"], boxes["pitch"] = out.ctypes.data + 4 * batch.at, batch.pitch
        status = function(boxes.ctypes.data, len(boxes), batch.flags, is_damaged.ctypes.data)
        assert status == -int(is_damaged.any())
        return is_damaged.tolist(), out

    return call


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    return kernel(TILES / f"engines/{REFERENCE}.toml", tmp_path_factory.mktemp("reference"))


@pytest.fixture(scope="module", params=[*ENGINES, "the core without C"])
def decode(request, tmp_path_factory):
    if request.param in ENGINES:
        return kernel(TILES / f"engines/{request.param}.toml", tmp_path_factory.mktemp("engine"))
    return caller(library().bl_hcompress_boxes_scalar)


def expected(batch):
    out = np.full(batch.room(), GUARD, "i4")
    out[batch.places()] = batch.pixels
    return out


def test_pixels(survey_images, decode):
    for label, batch in probes.hcompress_boxes(np.random.default_rng(1), probes.ENOUGH["hcompress_boxes"]):
        is_damaged, out = decode(batch)
        assert not any(is_damaged), label
        np.testing.assert_array_equal(out, expected(batch), label)


def test_damage(survey_images, decode, reference, request):
    """The core also takes tiles that are too large for the engines."""
    is_core = "the core" in request.node.name
    for label, batch in probes.damaged_boxes(np.random.default_rng(2), 400):
        if is_core and "too large" in label:
            continue
        (is_damaged, out), (right, pixels) = decode(batch), reference(batch)
        assert is_damaged == right, label
        kept = ~np.repeat(np.array(right, bool), batch.size.prod(axis=1))
        places = batch.places()[kept]
        np.testing.assert_array_equal(out[places], pixels[places], label)


@pytest.mark.parametrize("shape", [((1 << 22) + 1, 2), (1 << 22, 2)])
def test_the_largest_tile(decode, request, shape):
    """A tile without differences. Only the core decodes one with more rows than the contract allows."""
    stream = struct.pack(">HiiiqBBBB", 0xDD99, *shape, 0, 7 << 44, 0, 0, 0, 0)
    data = np.frombuffer(stream + bytes(PADDING), "u1")
    size, corner = np.array([[3, 2]], "i4"), np.array([[shape[0] - 3, 0]], "i4")
    batch = BoxBatch(2, data, np.zeros(1, "i8"), np.array([len(stream)], "u4"), np.array([shape], "i4"), corner, size,
                     np.zeros(1, "i8"), np.full(1, 2), None)  # fmt: skip
    is_damaged, out = decode(batch)
    assert is_damaged == [shape[0] > 1 << 22 and "the core" not in request.node.name]
    assert is_damaged == [True] or len(set(out.tolist())) == 1 and GUARD not in out


def test_the_planted_engine_is_wrong_only_at_the_edges_of_smoothed_boxes(survey_images, tmp_path):
    decode, wrong = kernel(PLANTED / "forgets-the-neighbours/engine.toml", tmp_path), 0
    for label, batch in probes.hcompress_boxes(np.random.default_rng(3), probes.ENOUGH["hcompress_boxes"]):
        differ = np.flatnonzero(decode(batch)[1] != expected(batch))
        if not batch.flags & SMOOTH or (batch.size == batch.tile).all():
            assert not len(differ), label
        wrong += len(differ) > 0
    assert wrong > 5
