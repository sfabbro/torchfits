"""Memory of the caller for a result: `out`, or what `room` makes. It has the right numbers in it afterwards, or there
is an error that says which argument is wrong."""

import numpy as np
import pytest

from torchfits import _native

torch = pytest.importorskip("torch")
fits = pytest.importorskip("astropy.io.fits")

SHAPE = (4, 300, 300)
IMAGES = np.random.default_rng(3).normal(size=SHAPE).astype("f4")
SAMPLES = [torch.tensor(image) for image in IMAGES]
MARKS = np.arange(300) < np.arange(4)[:, None]


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rooms")
    paths = [f"{folder}/{i}.fits" for i in range(len(IMAGES))]
    for path, image in zip(paths, IMAGES, strict=True):
        fits.PrimaryHDU(image).writeto(path)
    fits.PrimaryHDU(IMAGES).writeto(folder / "cube.fits")
    return paths


@pytest.fixture
def ways(paths):
    """Functions that put numbers into such memory, what it is called, and what is in it afterwards."""
    cube = paths[0].replace("0.fits", "cube.fits")
    corners = [(0, 0)]
    return {
        "read_cutouts": (lambda out: _native.read_cutouts(cube, 0, corners, 300, 300, out=out), "out", IMAGES[None]),
        "ImageReader": (
            lambda out: _native.ImageReader(cube, 0).read_cutouts(corners, 300, 300, out=out),
            "out",
            IMAGES[None],
        ),
        "read_stack": (lambda room: _native.read_stack(paths, 0, lambda *_: room), "room", IMAGES),
        "read_padded": (lambda room: _native.read_padded(paths, 0, lambda *_: room), "room", IMAGES),
        "stack_tensors": (lambda room: _native.stack_tensors(SAMPLES, lambda *_: room), "room", IMAGES),
        "pad_tensors": (lambda room: _native.pad_tensors(SAMPLES, None, lambda *_: room), "room", IMAGES),
        "mark_sizes": (
            lambda room: _native.mark_sizes([[i] for i in range(4)], (300,), lambda *_: room),
            "room",
            MARKS,
        ),
    }


def unaligned(shape, dtype):
    """Whoever reads images leaves this to others, and all others can work with it."""
    size = np.dtype(dtype).itemsize
    return np.frombuffer(bytearray(int(np.prod(shape)) * size + 1), dtype, offset=1).reshape(shape)


KINDS = {
    "plain": (np.zeros, None),
    "unaligned": (unaligned, None),
    "swapped": (lambda shape, dtype: np.zeros(shape, np.dtype(dtype).newbyteorder()), "bytes of these .* other order"),
    "with gaps": (lambda shape, dtype: np.zeros((*shape[:-1], 2 * shape[-1]), dtype)[..., ::2], "gaps"),
    "backwards": (lambda shape, dtype: np.zeros(shape, dtype)[..., ::-1], "gaps"),
    "Fortran": (lambda shape, dtype: np.zeros(shape, dtype, order="F"), "C order"),
    "the same number": (lambda shape, dtype: torch.zeros(1, dtype=getattr(torch, dtype)).expand(shape), "gaps"),
    "read-only": (lambda shape, dtype: np.frombuffer(bytes(np.zeros(shape, dtype)), dtype).reshape(shape), "read-only"),
    "too small": (lambda shape, dtype: np.zeros((*shape[:-1], shape[-1] - 1), dtype), "shape"),
    "a meta tensor": (lambda shape, dtype: torch.zeros(shape, dtype=getattr(torch, dtype), device="meta"), ""),
    "a list": (lambda shape, dtype: [], "no tensor"),
}


@pytest.mark.parametrize("kind", KINDS)
def test_memory_of_the_caller_gets_the_right_numbers_or_is_an_error(ways, kind):
    make, why = KINDS[kind]
    for name, (work, argument, wanted) in ways.items():
        memory = make(wanted.shape, "bool" if wanted.dtype == bool else "float32")
        if kind == "unaligned" and argument == "out":
            with pytest.raises(RuntimeError, match="the output is not aligned"):
                work(memory)
        elif kind == "unaligned" and name in ("read_stack", "read_padded"):
            assert work(memory) is None, name
        elif why is None or (kind == "swapped" and wanted.dtype == bool):
            work(memory)
            assert np.array_equal(memory, wanted), name
        else:
            errors = (ValueError, TypeError, BufferError)
            with pytest.raises(errors, match=f"^{argument}.*{why}"):
                work(memory)


def test_a_gap_has_the_order_of_this_machine():
    samples = [SAMPLES[0], SAMPLES[1][:200]]
    assert _native.pad_tensors(samples, np.array([5], "f4"))[1, 299, 0] == 5
    with pytest.raises(ValueError, match="^gap: the bytes"):
        _native.pad_tensors(samples, np.array([5], ">f4"))


def test_copies_have_the_order_of_this_machine():
    good = np.arange(3, dtype="f4")
    assert _native.copy_tensors([good])[0].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="other order"):
        _native.copy_tensors([good, good.astype(">f4")])


@pytest.mark.parametrize("join", [_native.stack_tensors, lambda all, room: _native.pad_tensors(all, None, room)])
def test_a_stack_does_not_go_into_its_own_tensors(join):
    whole = torch.tensor(IMAGES).repeat(2, 1, 1)
    first, last = whole[:4], whole[4:]
    # Tensors beside the room are fine.
    assert torch.equal(join(list(last), lambda *_: first), last)
    before = whole.clone()
    others = {
        "backwards": ([first[i] for i in (3, 2, 1, 0)], first),
        "one of them": ([*last[:3], first[0]], first),
        "the last bytes": ([*last[:3], whole[3]], first),
        "with gaps": ([one.T for one in first], first),
    }
    for name, (tensors, room) in others.items():
        with pytest.raises(ValueError, match="^room: this is memory of one of the tensors"):
            join(tensors, lambda *_, room=room: room)
        assert torch.equal(whole, before), name


@pytest.mark.parametrize("join", [_native.stack_tensors, lambda all, room: _native.pad_tensors(all, None, room)])
def test_whoever_makes_room_can_change_the_tensors(join):
    ways = {
        "larger": lambda one: one.resize_(3000, 300),
        "smaller": lambda one: one.resize_(3, 3),
        "nothing": lambda one: one.set_(),
        "another type": lambda one: setattr(one, "data", torch.zeros(300, 300, dtype=torch.int16)),
    }
    for change in ways.values():
        samples = [one.clone() for one in SAMPLES]

        def room(shape, dtype, change=change, one=samples[1]):
            change(one)
            return torch.zeros(shape)

        with pytest.raises(ValueError, match="^room: whoever made it has changed one of the tensors"):
            join(samples, room)

    # Other numbers of the same kind are as good.
    samples = [one.clone() for one in SAMPLES]

    def swap(shape, dtype):
        samples[1].set_(SAMPLES[2].clone())

    assert torch.equal(join(samples, swap)[1], SAMPLES[2])


def test_whoever_gives_the_rows_can_change_the_columns():
    column = torch.arange(1e6)

    class Rows:
        def __dlpack__(self, **options):
            column.resize_(10)
            return torch.arange(1000).__dlpack__(**options)

    # They are looked at after that, when there are only ten rows.
    with pytest.raises(IndexError):
        _native.take_rows([[column]], Rows())


def test_numbers_of_rows_can_have_any_order_of_bytes(tmp_path):
    path = f"{tmp_path}/table.fits"
    fits.BinTableHDU.from_columns([fits.Column("x", "J", array=np.arange(9))]).writeto(path)
    table = _native.Table(path, 1)
    for order in "<>":
        assert table.read(rows=np.array([7, 2], f"{order}i8"))["x"].tolist() == [7, 2]
