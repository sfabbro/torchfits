"""Tensors of PyTorch, JAX and NumPy, each of which may be missing. So this file imports none of them by itself."""

import array
import ctypes
import importlib
import io
import mmap
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import torchfits
from most_memory import begin_again, most
from torchfits._image.tensors import Numbers

HEIGHT, WIDTH = 60, 70


def pixels(top=0, left=0, height=HEIGHT, width=WIDTH):
    return [[100 * y + x for x in range(left, left + width)] for y in range(top, top + height)]


def write(path, numbers, data):
    """A FITS file with an image, whose header has these numbers."""
    cards = ["SIMPLE  =                    T", *(f"{name:<8}= {value:>20}" for name, value in numbers.items()), "END"]
    data.byteswap()
    header = "".join(card.ljust(80) for card in cards).ljust(2880)
    path.write_bytes(header.encode() + data.tobytes().ljust(2880 * 3, b"\0"))


@pytest.fixture
def path(tmp_path):
    """An image of int16 in which every pixel says where it is."""
    numbers = {"BITPIX": 16, "NAXIS": 2, "NAXIS1": WIDTH, "NAXIS2": HEIGHT}
    write(tmp_path / "image.fits", numbers, array.array("h", sum(pixels(), [])))
    return tmp_path / "image.fits"


@pytest.fixture(params=["torch", "jax", "numpy"])
def library(request):
    pytest.importorskip(request.param)
    return request.param


def module_of(library):
    return importlib.import_module("jax.numpy" if library == "jax" else library)


def tensor(library, numbers, dtype):
    module = module_of(library)
    return module.asarray(numbers, dtype=getattr(module, dtype))


def address(tensor):
    for name in "data_ptr", "unsafe_buffer_pointer":
        if hasattr(tensor, name):
            return getattr(tensor, name)()
    return tensor.ctypes.data


def test_pixels_become_tensors(library, path):
    module, image = module_of(library), torchfits.open_image(path, framework=library)
    kind = {"torch": "Tensor", "jax": "ndarray", "numpy": "ndarray"}[library]
    cutouts = image.cutouts([(3, 20), (50, 5)], 10, 7)
    assert isinstance(cutouts, getattr(module, kind)) and cutouts.dtype == module.float32
    assert cutouts.tolist() == [pixels(3, 20, 10, 7), pixels(50, 5, 10, 7)]
    everything = image.read()
    assert everything.dtype == image.dtype == image.stored == module.int16 and everything.tolist() == pixels()
    assert image.read((3, 20), (10, 7), dtype=module.float32).tolist() == pixels(3, 20, 10, 7)
    assert image.cutouts([], 10, 7).shape == (0, 10, 7)


def test_an_import_loads_what_opens_images_only_when_it_is_needed():
    program = """
import sys, torchfits
from torchfits import _native
assert "torchfits._image.core" not in sys.modules
assert "open_image" in dir(torchfits) and torchfits.open_image is torchfits.image.open
assert not {"torch", "numpy", "jax"} & {*sys.modules}
assert {"ImageWriter", "writer"} <= {*dir(torchfits.image)} and not hasattr(torchfits.image, "close")
from torchfits.image import *
assert Image is torchfits.image.Image is sys.modules["torchfits._image.core"].Image and open is torchfits.open_image
"""
    subprocess.run([sys.executable, "-c", program], check=True)


def test_pytorch_is_the_default(path):
    torch = pytest.importorskip("torch")
    assert isinstance(torchfits.open_image(path).read(), torch.Tensor)


def test_pixels_are_on_the_cpu_whatever_the_default_device_is(path):
    """On a GPU, the address of a new tensor would lead nowhere. The device "meta" is there without one."""
    torch, image = pytest.importorskip("torch"), torchfits.open_image(path)
    with torch.device("meta"):
        for found in image.cutouts([(3, 20)], 10, 7), torchfits.image.cutouts([image], [0], [(3, 20)], 10, 7):
            assert found.device.type == "cpu" and found.tolist() == [pixels(3, 20, 10, 7)]
        assert image.read().tolist() == pixels()


def test_any_library_takes_the_memory_over(library, path):
    numbers = torchfits.open_image(path, framework=None).cutouts([(3, 20)], 10, 7)
    assert (type(numbers), numbers.shape, numbers.dtype) == (Numbers, (1, 10, 7), "float32")
    taken = module_of(library).from_dlpack(numbers)
    assert address(taken) == numbers.address and numbers.address % 64 == 0
    with pytest.raises(BufferError, match="another tensor"):
        numbers.__dlpack__()
    del numbers
    assert taken.tolist() == [pixels(3, 20, 10, 7)]


def test_the_first_version_of_dlpack(path):
    """What libraries ask for that are older than 2024."""
    torch = pytest.importorskip("torch")
    numbers = torchfits.open_image(path, framework=None).read()
    assert torch.from_dlpack(numbers.__dlpack__()).tolist() == pixels()


def test_memory_is_given_back(library):
    """Also when no library takes it over, or when one only asks for the struct."""
    size, module = 64 << 20, module_of(library)

    def use(way):
        numbers = Numbers("uint8", (size,))
        ctypes.memset(numbers.address, 1, size)
        return way(numbers)

    ways = (lambda numbers: None, lambda numbers: numbers.__dlpack__(), lambda numbers: module.from_dlpack(numbers)[-1])
    for way in ways:
        use(way)
    begin_again()
    before = most()
    for way in ways:
        for _ in range(10):
            use(way)
    assert most() < before + 3 * size


def test_corners_in_a_function_that_jax_compiles_have_no_numbers_yet(path):
    jax, image = pytest.importorskip("jax"), torchfits.open_image(path, framework="jax")
    text = "has no numbers yet, because JAX traces this function, .* Read the pixels outside of it, and pass them to it"
    for name, read in (
        ("corners", lambda corners: image.cutouts(corners, 5, 5)),
        ("corners", lambda corners: image.cutouts([(corners[0, 0], 3)], 5, 5)),
        ("which", lambda which: torchfits.image.cutouts([image], which[0], [(0, 0)] * 2, 5, 5)),
        ("start", lambda start: image.read(start[0], (5, 5))),
    ):
        corners = jax.numpy.zeros((2, 2), "int32")
        for transformed, argument in (jax.jit(read), corners), (jax.vmap(read), corners[None]):
            with pytest.raises(ValueError, match=f"^{name} {text}"):
                transformed(argument)
        assert read(corners).shape[-2:] == (5, 5)


def test_rows_and_columns_as_two_tensors_are_an_error(library, path):
    """Two of them look like two corners, if they are about two objects."""
    image, two = (
        torchfits.open_image(path, framework=library),
        tuple(tensor(library, [1, 2], "int32") for _ in range(2)),
    )
    for read in lambda: image.cutouts(two, 5, 5), lambda: image.read(two, (5, 5)):
        with pytest.raises(ValueError, match=r"and not a tuple with an array for each axis, .* np\.stack\("):
            read()
    assert image.cutouts(list(two), 5, 5).shape == (2, 5, 5) and image.read((two[0][0], 3), (5, 5)).shape == (5, 5)


def test_jax_does_not_change_pixels(tmp_path):
    """Unless it is told to have 64 bits, it makes int32 of int64, and 161443 of 4295128739."""
    jax, numbers = pytest.importorskip("jax"), [4295128739, -5]
    write(tmp_path / "image.fits", {"BITPIX": 64, "NAXIS": 1, "NAXIS1": 2}, array.array("q", numbers))
    image = torchfits.open_image(tmp_path / "image.fits", framework="jax")
    with pytest.raises(TypeError, match="made int32 of int64"):
        image.read()
    assert image.read(dtype="float32").tolist() == [4295128576, -5]
    jax.config.update("jax_enable_x64", True)
    try:
        assert image.read().tolist() == numbers
    finally:
        jax.config.update("jax_enable_x64", False)


def test_a_tensor_with_a_sign_for_later(path):
    """PyTorch can put off changing the sign, and then the numbers in memory are not those of the tensor."""
    torch, image = pytest.importorskip("torch"), torchfits.open_image(path)
    corners = torch._neg_view(torch.tensor([(-3, -20), (-50, -5)]))
    assert image.cutouts(corners, 10, 7).tolist() == [pixels(3, 20, 10, 7), pixels(50, 5, 10, 7)]
    assert image.read(corners[0], (10, 7)).tolist() == pixels(3, 20, 10, 7)
    out = torch._neg_view(torch.zeros(2, 10, 7))
    with pytest.raises(ValueError, match="out should be .*, but these numbers have another sign than their memory"):
        image.cutouts(corners, 10, 7, out=out)
    assert (out == 0).all()
    image.cutouts(corners, 10, 7, out=out.resolve_neg())


@pytest.mark.parametrize("bits", [8, 16, 32, 64])
def test_cutouts_hold_every_whole_number(bits, tmp_path):
    """float32 has 24 bits for them, and a mask often uses all of its 32. `dtype` can always ask for something else."""
    most = (1 << bits - 1) - 1  # and its neighbour, which float32 cannot tell from it
    numbers = [0, 1, most, most - 1]
    numpy = pytest.importorskip("numpy")
    for cards, own, scale, is_whole in (
        ({}, f"int{bits}" if bits > 8 else "uint8", 1, True),
        ({"BLANK": 0}, "float32" if bits < 32 else "float64", 1, True),
        ({"BZERO": 10.0}, "float32" if bits < 32 else "float64", 1, True),
        ({"BSCALE": 0.5}, "float32" if bits < 32 else "float64", 0.5, False),
    ):
        head = {"BITPIX": bits, "NAXIS": 2, "NAXIS1": 2, "NAXIS2": 2, **cards}
        write(tmp_path / "image.fits", head, array.array({8: "b", 16: "h", 32: "i", 64: "q"}[bits], numbers))
        image = torchfits.open_image(tmp_path / "image.fits", framework="numpy")
        cutouts = image.cutouts([(0, 0)], 2, 2)
        assert numpy.dtype(image.dtype) == own and cutouts.dtype == (own if bits > 24 and is_whole else "float32"), (
            cards
        )
        expected = numpy.array(numbers, own) * scale + cards.get("BZERO", 0)
        expected[0] = numpy.nan if "BLANK" in cards else expected[0]
        assert numpy.array_equal(cutouts.ravel(), expected.astype(cutouts.dtype), equal_nan=own[0] == "f"), cards
        assert image.cutouts([(0, 0)], 2, 2, dtype="float32").dtype == "float32"
        assert image.cutouts([(0, 0)], 2, 2, dtype=image.dtype).dtype == own


def test_only_whole_numbers_are_sizes(path):
    numpy = pytest.importorskip("numpy")
    image = torchfits.open_image(path, framework="numpy")
    for size in 5, numpy.int64(5), numpy.array(5), True:
        assert image.cutouts([(0, 0)], size, 5).shape == image.read((0, 0), (size, 5))[None].shape == (1, int(size), 5)
    for size in 5.0, 6.5, float("nan"), "5", None, -5, 1 << 64, numpy.float32(5), [5]:
        for name, ask in (
            ("height", lambda size: image.cutouts([(0, 0)], size, 5)),
            ("width", lambda size: image.cutouts([(0, 0)], 5, size)),
            ("height", lambda size: image.explain([(0, 0)], size, 5)),
            ("shape[1]", lambda size: image.read((0, 0), (5, size))),
        ):
            with pytest.raises(ValueError) as error:
                ask(size)
            assert str(error.value) == f"{name} should be a whole number from 0 on, and not {size!r}"


def test_a_framework_can_be_a_module(library, path):
    module = importlib.import_module(library)
    image = torchfits.open_image(path, framework=module)
    assert type(image.read()) is type(torchfits.open_image(path, framework=library).read())
    assert type(pickle.loads(pickle.dumps(image)).read()) is type(image.read())
    for other in "math", importlib.import_module("math"):
        with pytest.raises(ValueError, match="the module math has no from_dlpack"):
            torchfits.open_image(path, framework=other).read()


def test_corners_can_have_any_form(library, path):
    image, corners = torchfits.open_image(path, framework=library), [(3, 20), (50, 5)]
    expected = image.cutouts(corners, 10, 7).tolist()
    for dtype in ("int32", "uint8") if library == "jax" else ("int64", "int32", "uint8"):
        assert image.cutouts(tensor(library, corners, dtype), 10, 7).tolist() == expected
    assert image.cutouts(zip((3, 50), (20, 5)), 10, 7).tolist() == expected
    first = tensor(library, corners, "int32")[0]
    assert image.read(first, (10, 7)).tolist() == image.read(first.tolist(), (10, 7)).tolist() == expected[0]
    for wrong in tensor(library, corners, "float32"), tensor(library, [(3, 20, 1)], "int32"), first:
        with pytest.raises(ValueError, match="corners should be"):
            image.cutouts(wrong, 10, 7)


def test_pixels_go_into_a_tensor(library, path):
    module, image = module_of(library), torchfits.open_image(path, framework=None)
    out = module.zeros((2, 10, 7), dtype=module.float32)
    corners = [(3, 20), (50, 5)]
    if library == "jax":  # nobody may change its arrays
        with pytest.raises(ValueError, match="out should be"):
            image.cutouts(corners, 10, 7, out=out)
        return
    assert image.cutouts(corners, 10, 7, out=out) is out
    assert out.tolist() == [pixels(3, 20, 10, 7), pixels(50, 5, 10, 7)]
    for wrong in out[:1], out[:, ::2], module.zeros((2, 10, 7), dtype=module.float64), out.tolist():
        with pytest.raises(ValueError, match="out should be"):
            image.cutouts(corners, 10, 7, out=wrong)
    if library == "torch":
        with pytest.raises(ValueError, match="out should be"):
            image.cutouts(corners, 10, 7, out=out.requires_grad_())


def test_numpy_takes_an_image_as_it_is(library, path):
    numpy, image = pytest.importorskip("numpy"), torchfits.open_image(path, framework=library)
    whole = numpy.asarray(image)
    assert type(whole) is numpy.ndarray and whole.dtype == "int16" and whole.tolist() == pixels()
    # It has memory of its own, whatever somebody asks for.
    assert whole.flags.writeable and not numpy.shares_memory(whole, numpy.array(image))
    halves = numpy.asarray(image, dtype="float32") / 2
    assert halves.dtype == "float32" and halves[1, 3] == 51.5
    assert numpy.array(image, dtype="uint8")[50, 60] == 5060 % 256
    # NumPy asks for that from its version 2 on. Before that, `copy=False` stood for "if it is needed".
    with pytest.raises(ValueError, match="copy should not be False"):
        image.__array__(copy=False)
    image.close()
    with pytest.raises(ValueError, match="closed"):
        numpy.asarray(image)


def test_a_file_in_memory(library, path):
    data = path.read_bytes()
    with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        for file in data, bytearray(data), mapped, io.BytesIO(data), tensor(library, list(data), "uint8"):
            image = torchfits.open_image(file, framework=library)
            if isinstance(file, io.BytesIO):
                file.close()  # as any other file can be while the image is open
            assert image.read().tolist() == pixels()
            del image  # which keeps `mapped` open


class Cutouts:
    """A dataset, which workers on macOS look up by its name."""

    def __init__(self, path, corners):
        self.image, self.corners = torchfits.open_image(path), corners

    def __len__(self):
        return len(self.corners)

    def __getitems__(self, numbers):
        return self.image.cutouts(self.corners[numbers], 10, 7)


@pytest.mark.parametrize("start", ["fork", "forkserver", "spawn"])
def test_workers_of_a_data_loader(path, start):
    torch = pytest.importorskip("torch")
    cutouts, as_it_is = Cutouts(path, torch.tensor([(y, y) for y in range(40)])), torch.utils.data.default_convert
    options = {"num_workers": 2, "collate_fn": as_it_is, "multiprocessing_context": start}
    loader = torch.utils.data.DataLoader(cutouts, batch_size=16, **options)
    assert torch.cat(list(loader)).tolist() == [pixels(y, y, 10, 7) for y in range(40)]


def test_nothing_else_is_needed(path):
    code = """if True:
        import sys, torchfits
        image = torchfits.open_image(sys.argv[1], framework=None)
        assert image.dtype == "int16" and image.cutouts([(3, 20)], 10, 7).shape == (1, 10, 7)
        assert not {"torch", "jax", "numpy"} & set(sys.modules)
    """
    source = Path(torchfits.__file__).parents[1]
    subprocess.run([sys.executable, "-c", code, path], check=True, cwd=source)


def test_a_library_that_is_missing(path):
    image = torchfits.open_image(path, framework="no_such_library")
    assert image.shape == (HEIGHT, WIDTH)
    with pytest.raises(ModuleNotFoundError, match="no_such_library is not here.*framework="):
        image.read()
