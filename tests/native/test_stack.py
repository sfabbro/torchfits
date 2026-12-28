"""The images of many files, read straight into one tensor."""

import subprocess
import sys

import numpy as np
import pytest

from torchfits import _native

torch = pytest.importorskip("torch")
fits = pytest.importorskip("astropy.io.fits")

SIDES = (37, 53)


@pytest.fixture
def random():
    return np.random.default_rng(5)


def write(path, *hdus):
    first = [] if isinstance(hdus[0], fits.PrimaryHDU) else [fits.PrimaryHDU()]
    fits.HDUList([*first, *hdus]).writeto(path)
    return str(path)


def files(folder, make, count=7):
    return [write(folder / f"{i}.fits", *make(i)) for i in range(count)]


def check(stack, paths, *hdus):
    """It has what the files have one by one."""
    images = [[_native.read_image(path, hdu) for hdu in hdus] for path in paths]
    assert stack.dtype == images[0][0].dtype
    assert torch.equal(stack, torch.stack([torch.stack(ones) for ones in images]).reshape(stack.shape))


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("dtype", ["u1", "i2", "u2", "i4", "u4", "i8", "f4", "f8"])
def test_it_has_the_images_one_after_the_other(tmp_path, random, dtype, threads):
    def make(i):
        return (fits.ImageHDU(random.integers(0, 200, SIDES).astype(dtype)),)

    paths = files(tmp_path, make)
    before = _native.threads()
    _native.set_threads(threads)
    try:
        for few in (paths, paths[:1], paths[::-1], paths[:3] * 4):
            stack = _native.read_stack(few, 1)
            assert stack.shape == (len(few), *SIDES)
            check(stack, few, 1)
    finally:
        _native.set_threads(before)


def test_images_of_other_kinds(tmp_path, random):
    kinds = {
        "a row": lambda i: fits.ImageHDU(random.normal(size=70).astype("f4")),
        "a cube": lambda i: fits.ImageHDU(random.normal(size=(3, *SIDES)).astype("f4")),
        "scaled": lambda i: fits.ImageHDU(random.integers(0, 99, SIDES).astype("i2")),
        "RICE": lambda i: fits.CompImageHDU(random.integers(0, 99, SIDES).astype("i2"), compression_type="RICE_1"),
        "GZIP": lambda i: fits.CompImageHDU(random.normal(size=SIDES), compression_type="GZIP_2", quantize_level=0),
    }
    for name, make in kinds.items():
        folder = tmp_path / name
        folder.mkdir()
        hdus = [make(i) for i in range(5)]
        for i, hdu in enumerate(hdus):
            if name == "scaled":
                hdu.scale("int16", bscale=0.25, bzero=float(i))
        paths = [write(folder / f"{i}.fits", hdu) for i, hdu in enumerate(hdus)]
        stack = _native.read_stack(paths, 1)
        assert stack.shape == (5, *_native.read_image(paths[0], 1).shape)
        check(stack, paths, 1)


def test_several_hdus_of_each_file(tmp_path, random):
    def make(i):
        return [fits.ImageHDU(random.normal(size=SIDES).astype("f4"), name=band) for band in "GRI"]

    paths = files(tmp_path, make)
    for hdus in ([1, 2, 3], ["R", "I"], [3, "G"], [2]):
        stack = _native.read_stack(paths, hdus)
        assert stack.shape == (len(paths), len(hdus), *SIDES)
        check(stack, paths, *hdus)
    assert _native.read_stack(paths, "R").shape == (len(paths), *SIDES)
    assert _native.read_stack(paths, [1, "NONE"]) is None and _native.read_stack(paths, []) is None


def test_it_is_none_when_the_images_have_to_be_read_one_by_one(tmp_path, random):
    def image(shape=SIDES, dtype="f4"):
        return fits.ImageHDU(random.normal(size=shape).astype(dtype))

    good = files(tmp_path, lambda i: (image(),), 4)
    others = {
        "larger": image((37, 54)),
        "turned": image(SIDES[::-1]),
        "as many": image((53 * 37,)),
        "of another type": image(dtype="f8"),
        "without pixels": fits.ImageHDU(),
        "a table": fits.BinTableHDU.from_columns([fits.Column("A", "E", array=np.zeros(3))]),
    }
    for name, hdu in others.items():
        bad = write(tmp_path / f"{name}.fits", hdu)
        for paths in (good + [bad], [bad] + good, good[:2] + [bad] + good[2:]):
            assert _native.read_stack(paths, 1) is None, name
    short = tmp_path / "short.fits"
    short.write_bytes(open(good[0], "rb").read()[:9000])
    for bad in (str(short), str(tmp_path / "missing.fits"), good[0] + "[1]", ""):
        assert _native.read_stack([*good, bad], 1) is None and _native.read_stack([bad], 1) is None
    assert _native.read_stack([], 1) is None and _native.read_stack(good, 0) is None
    check(_native.read_stack(good, 1), good, 1)


def test_somebody_else_makes_the_room(tmp_path, random):
    paths = files(tmp_path, lambda i: (fits.ImageHDU(random.integers(0, 9, SIDES).astype("u2")),))
    asked = []

    def shared(shape, dtype):
        asked.append((shape, dtype))
        return torch.zeros(shape, dtype=getattr(torch, dtype)).share_memory_()

    stack = _native.read_stack(paths, 1, shared)
    assert asked == [((7, *SIDES), "uint16")] and stack.is_shared()
    check(stack, paths, 1)
    # It can leave it to us, and it is not asked if there is nothing to read.
    check(_native.read_stack(paths, 1, lambda shape, dtype: None), paths, 1)
    assert _native.read_stack(paths, 5, shared) is None and len(asked) == 1

    wrong = [((7, 53, 37), torch.uint16), ((7, *SIDES), torch.int16), ((6, *SIDES), torch.uint16)]
    for shape, dtype in wrong:
        with pytest.raises(ValueError, match=r"room has to give uint16 of the shape \(7, 37, 53\)"):
            _native.read_stack(paths, 1, lambda *_, shape=shape, dtype=dtype: torch.zeros(shape, dtype=dtype))
    with pytest.raises(ZeroDivisionError):
        _native.read_stack(paths, 1, lambda *_: 1 / 0)


@pytest.mark.parametrize("threads", [1, 4])
def test_only_some_rows_of_each_image(tmp_path, random, threads):
    kinds = {
        "a row": lambda i: fits.ImageHDU(random.normal(size=70).astype("f4")),
        "an image": lambda i: fits.ImageHDU(random.integers(0, 99, SIDES).astype("i2")),
        "a cube": lambda i: fits.ImageHDU(random.normal(size=(9, *SIDES)).astype("f4")),
        "unsigned": lambda i: fits.ImageHDU(random.integers(0, 99, SIDES).astype("u2")),
        "RICE": lambda i: fits.CompImageHDU(random.integers(0, 99, SIDES).astype("i2"), compression_type="RICE_1"),
        "a compressed cube": lambda i: fits.CompImageHDU(
            random.integers(0, 99, (9, *SIDES)).astype("i4"), compression_type="GZIP_2", tile_shape=(4, 16, 53)
        ),
    }
    before = _native.threads()
    _native.set_threads(threads)
    try:
        for name, kind in kinds.items():
            folder = tmp_path / name
            folder.mkdir()
            paths = files(folder, lambda i, kind=kind: (kind(i),))
            whole = _native.read_stack(paths, 1)
            for first, end in [(0, 1), (3, 4), (2, 8), (0, 9), (5, 500), (0, 2**40)]:
                rows = _native.read_stack(paths, 1, rows=(first, end))
                assert rows.dtype == whole.dtype and torch.equal(rows, whole[:, first:end]), (name, first, end)
                alone = _native.read_stack(paths, 1, rows=(first, end), apart=True)
                assert all(torch.equal(one, other[first:end]) for one, other in zip(alone, whole, strict=True))
            for first, end in [(500, 600), (4, 4), (5, 3)]:
                assert _native.read_stack(paths, 1, rows=(first, end)) is None
    finally:
        _native.set_threads(before)


def test_rows_of_several_hdus(tmp_path, random):
    paths = files(tmp_path, lambda i: [fits.ImageHDU(random.normal(size=(6, 40)).astype("f4")) for _ in range(3)])
    whole = _native.read_stack(paths, [1, 3])
    rows = _native.read_stack(paths, [1, 3], rows=(2, 5))
    assert rows.shape == (len(paths), 2, 3, 40) and torch.equal(rows, whole[:, :, 2:5])


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("dtype", ["u1", "i2", "u2", "i4", "f4", "f8"])
def test_images_of_different_sizes_get_the_same_room(tmp_path, random, dtype, threads):
    shapes = [(37, 53), (20, 53), (37, 9), (1, 1), (30, 40), (37, 53), (2, 50)]
    paths = files(tmp_path, lambda i: (fits.ImageHDU(random.integers(1, 200, shapes[i]).astype(dtype)),))
    before = _native.threads()
    _native.set_threads(threads)
    try:
        images = [_native.read_image(path, 1) for path in paths]
        for few in (slice(None), slice(1), slice(1, 4)):
            room = [max(sides) for sides in zip(*shapes[few], strict=True)]
            expected = torch.zeros((len(paths[few]), *room), dtype=images[0].dtype)
            inside = torch.zeros(expected.shape, dtype=torch.bool)
            for i, image in enumerate(images[few]):
                expected[i, : image.shape[0], : image.shape[1]] = image
                inside[i, : image.shape[0], : image.shape[1]] = True
            made, marks, found = _native.read_padded(paths[few], 1, marks=True)
            assert made.dtype == expected.dtype and torch.equal(made, expected)
            assert marks.dtype == torch.bool and torch.equal(marks, inside)
            assert found == shapes[few]
            made, marks, found = _native.read_padded(paths[few], 1)
            assert torch.equal(made, expected) and marks is None and found == shapes[few]
    finally:
        _native.set_threads(before)


def test_padding_of_images_of_other_kinds(tmp_path, random):
    def sides(i, *most):
        return tuple(int(side - i * k) for k, side in enumerate(most, 1))

    def rice(i):
        return fits.CompImageHDU(random.integers(0, 99, sides(i, 40, 50)).astype("i2"), compression_type="RICE_1")

    kinds = {
        "rows": lambda i: fits.ImageHDU(random.normal(size=sides(i, 70)).astype("f4")),
        "cubes": lambda i: fits.ImageHDU(random.normal(size=sides(i, 9, 30, 40)).astype("f4")),
        "compressed": rice,
        "some are compressed": lambda i: rice(i) if i % 2 else fits.ImageHDU(rice(i).data.astype("i2")),
    }
    for name, kind in kinds.items():
        folder = tmp_path / name
        folder.mkdir()
        paths = files(folder, lambda i, kind=kind: (kind(i),))
        made, marks, shapes = _native.read_padded(paths, 1, marks=True)
        for path, image, inside, shape in zip(paths, made, marks, shapes, strict=True):
            alone = _native.read_image(path, 1)
            part = tuple(slice(side) for side in shape)
            assert shape == tuple(alone.shape) and torch.equal(image[part], alone), name
            assert inside.sum() == inside[part].sum() == alone.numel()
            image[part] = 0
            assert not image.any()


def test_more_files_than_a_process_may_have_open(tmp_path, random):
    """macOS lets a process have 256, and Linux often 1024."""
    paths = files(tmp_path, lambda i: (fits.ImageHDU(random.normal(size=(3, 4)).astype("f4")),), 150)
    code = """
import resource, sys, torch
from torchfits import _native
paths = sys.argv[1:]
resource.setrlimit(resource.RLIMIT_NOFILE, (100, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
images = _native.read_images(paths, 1)
assert torch.equal(_native.read_stack(paths, 1), torch.stack(images))
assert torch.equal(_native.read_padded(paths, 1)[0], torch.stack(images))
"""
    subprocess.run([sys.executable, "-c", code, *paths], check=True, timeout=120)


def test_padding_is_none_when_the_images_have_to_be_read_one_by_one(tmp_path, random):
    def image(shape, dtype="f4"):
        return fits.ImageHDU(random.integers(0, 99, shape).astype(dtype))

    mixed = {
        "types": [image((4, 5)), image((4, 5), "i2")],
        "axes": [image((4, 5)), image((4, 5, 6))],
        "no pixels": [image((4, 5)), fits.ImageHDU()],
        "a table": [image((4, 5)), fits.BinTableHDU.from_columns([fits.Column("A", "E", array=np.ones(3))])],
    }
    for name, hdus in mixed.items():
        folder = tmp_path / name
        folder.mkdir()
        assert _native.read_padded(files(folder, lambda i, hdus=hdus: (hdus[i],), len(hdus)), 1) is None, name
    assert _native.read_padded([], 1) is None
    assert _native.read_padded([str(tmp_path / "not there.fits")], 1) is None


def test_somebody_else_makes_the_room_for_the_padding(tmp_path, random):
    paths = files(tmp_path, lambda i: (fits.ImageHDU(random.normal(size=(20 + i, 30 - i)).astype("f4")),))
    expected, inside, shapes = _native.read_padded(paths, 1, marks=True)
    asked = []

    def room(shape, dtype):
        asked.append((shape, dtype, torch.full(shape, 7, dtype=getattr(torch, dtype)).share_memory_()))
        return asked[-1][2]

    made, marks, found = _native.read_padded(paths, 1, room, marks=True)
    assert [one[:2] for one in asked] == [((7, 26, 30), "float32"), ((7, 26, 30), "bool")]
    assert made is asked[0][2] and marks is asked[1][2] and found == shapes
    assert torch.equal(made, expected) and torch.equal(marks, inside)


def test_the_first_hdu_with_data_of_each_file(tmp_path, random):
    pixels = random.integers(0, 100, (30, 6, 5)).astype(">i2")
    paths = files(tmp_path, lambda i: [fits.ImageHDU(pixels[i])] if i % 3 else [fits.PrimaryHDU(pixels[i])], 30)
    for i, image in enumerate(_native.read_images(paths, None)):
        assert np.array_equal(image, pixels[i])
    rows = write(tmp_path / "rows.fits", fits.PrimaryHDU(), fits.BinTableHDU.from_columns([]))
    with pytest.raises(RuntimeError, match="rows.fits"):
        _native.read_images([*paths, rows], None)


def test_the_keywords_of_many_files(tmp_path, random):
    def make(i):
        hdu = fits.ImageHDU(np.zeros((2, 2)), name="SCI")
        hdu.header["CLASS"], hdu.header["OBJECT"] = i, f"M{i}"
        return [fits.PrimaryHDU(), hdu]

    paths = files(tmp_path, make, 40)
    for hdu in (1, "sci"):
        found = _native.read_keys_of_files(paths, hdu, ["OBJECT", "CLASS"])
        assert found == [{"OBJECT": f"M{i}", "CLASS": i} for i in range(40)]
        assert found[7] == _native.read_keys(paths[7], hdu, ["OBJECT", "CLASS"])
    assert _native.read_keys_of_files([], 1, ["CLASS"]) == []
    # None if anything is wrong with one of them: a keyword, an HDU, or the file.
    assert _native.read_keys_of_files(paths, 0, ["CLASS"]) is None
    assert _native.read_keys_of_files(paths, 2, ["CLASS"]) is None
    assert _native.read_keys_of_files([*paths, str(tmp_path / "missing.fits")], 1, ["CLASS"]) is None


def test_a_look_ahead_at_files_of_all_kinds(tmp_path, random):
    paths = files(tmp_path, lambda i: [fits.PrimaryHDU(), *[fits.ImageHDU(random.random((2, 3)))] * i], 40)
    (tmp_path / "junk.fits").write_bytes(b"SIMPLE  = what is this")
    _native.look_ahead([*paths, str(tmp_path / "missing.fits"), str(tmp_path / "junk.fits"), str(tmp_path)])
    # Whoever opens a file afterwards finds the same as ever, also what is wrong with it.
    assert [_native.read_num_hdus(path) for path in paths] == list(range(1, 41))
    with pytest.raises(RuntimeError, match="missing.fits"):
        _native.read_num_hdus(str(tmp_path / "missing.fits"))
    _native.look_ahead([])


def test_what_is_wrong_with_the_arguments():
    for paths, hdu in ((["a.fits"], 1.5), ("a.fits", 1), ([b"a.fits"], 1), ([None], 1), (["a.fits"], None)):
        with pytest.raises(TypeError):
            _native.read_stack(paths, hdu)
