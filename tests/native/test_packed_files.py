"""Files that are packed as a whole, and what is known about those that somebody cut or damaged."""

import bz2
import gzip
import io
import lzma
import os
import re
import subprocess
import sys
import warnings
import zlib

import numpy as np
import pytest
from astropy.io import fits

import torchfits
from torchfits import _native

PACKERS = {"gz": lambda file: gzip.compress(file, mtime=0), "bz2": lambda file: bz2.compress(file, 1)}


@pytest.fixture(params=PACKERS)
def packed(request, tmp_path):
    """A name, and what puts bytes of a file there after it has packed them, as far as they should go."""
    path = tmp_path / f"image.fits.{request.param}"

    def write(file, size=None):
        path.write_bytes(PACKERS[request.param](file)[:size])
        return str(path)

    return write


def file_of(*images):
    hdus = [fits.PrimaryHDU(images[0]), *(fits.ImageHDU(image) for image in images[1:])]
    return b"".join(hdu.header.tostring().encode() + padded(hdu.data.tobytes()) for hdu in hdus)


def padded(data):
    return data.ljust(-(-len(data) // 2880) * 2880, b"\0")


def warned(function, *args, **options):
    """The result of a function or its error, and how many warnings came with it, each of them about `path`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = function(*args, **options)
        except RuntimeError as error:
            result = error
    text = "the end of this packed file is missing, so nobody could check its content"
    assert all(one.category is UserWarning and text in str(one.message) for one in caught)
    return result, len(caught)


def codes(data):
    """What the old tool `compress` could have made of these bytes: each one as a number of 9 bits, and the list of what
    has come so far is cleared before it needs numbers with 10 bits."""
    out = b"\x1f\x9d\x90"
    for start in range(0, len(data), 199):
        numbers = [*data[start : start + 199], 256]
        whole = sum(number << 9 * i for i, number in enumerate(numbers))
        out += whole.to_bytes(-(-9 * len(numbers) // 8), "little")
    return out


NOISE = np.random.default_rng(1).integers(0, 1000, (2, 200, 300)).astype(">i2")


def test_a_file_of_the_oldest_tool(tmp_path):
    path = tmp_path / "image.fits.Z"
    path.write_bytes(codes(file_of(*NOISE)))
    assert np.array_equal(torchfits.read(str(path), hdu=1), NOISE[1])


def test_a_cut_file_gives_what_is_there_and_one_warning(packed):
    file = file_of(*NOISE)
    for _version in range(2):
        path = packed(file, -4)
        with pytest.warns(UserWarning, match=f"^{re.escape(path)}: the end of this packed file is missing"):
            image = _native.read_image(path, 0)
        assert np.array_equal(image, NOISE[0])
        # Nobody has to hear that twice about the same version of a file, whatever is still known about it.
        assert warned(_native.read_image, path, 1)[1] == 0
        _native.forget_all_files()
        assert warned(_native.read_num_hdus, path) == (2, 0)
    path = packed(file)
    assert warned(_native.read_num_hdus, path) == (2, 0)


def test_all_ways_to_a_cut_file_have_the_warning(packed):
    file = file_of(*NOISE)
    for read in [
        lambda path: _native.read_image(path, 0),
        lambda path: _native.read_if_image(path, None),
        lambda path: _native.read_images([path], 0),
        lambda path: _native.read_stack([path], 0),
        lambda path: _native.read_padded([path], 0),
        lambda path: _native.read_window(path, 0, 1, 1, 5, 5),
        lambda path: _native.read_windows([(path, 0, 1, 1, 5, 5)]),
        lambda path: _native.cut_if_there(path, 0, [(1, 2)], 4),
        lambda path: _native.read_window(f"{path}[10:20,30:40]", 0, 0, 0, 5, 5),
        lambda path: _native.read_keys_of_files([path], 0, ["NAXIS"]),
        lambda path: _native.read_places(path),
        lambda path: _native.first_with_data(path),
        lambda path: _native.ImageReader(path),
        lambda path: _native.FitsFile(path),
    ]:
        path = packed(file, -4)
        result, count = warned(read, path)
        assert result is not None and not isinstance(result, RuntimeError)
        assert count == 1


def test_whoever_makes_errors_of_warnings_has_one_each_time(packed):
    path = packed(file_of(*NOISE), -4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(3):
            with pytest.raises(UserWarning, match="the end of this packed file"):
                _native.read_image(path, 0)
    assert warned(_native.read_num_hdus, path) == (2, 1)


def test_what_a_cut_file_lacks_is_an_error(packed):
    path = packed(file_of(*NOISE), 75_000)
    error, count = warned(_native.read_image, path, 0)
    assert "truncated" in str(error) and count == 1
    assert warned(_native.read_shape, path, 0) == ((16, (200, 300)), 0)
    error, count = warned(_native.read_shape, path, 1)
    assert isinstance(error, RuntimeError) and count == 0


def test_no_wrong_bit_is_silent(packed):
    image = np.arange(12, dtype=">i2").reshape(3, 4)
    file = file_of(image)
    path = packed(file)
    with open(path, "rb") as whole:
        whole = whole.read()
    silent = 0
    for bit in range(8 * len(whole)):
        damaged = bytearray(whole)
        damaged[bit // 8] ^= 1 << bit % 8
        with open(path, "wb") as damaged_file:
            damaged_file.write(damaged)
        result, count = warned(_native.read_image, path, 0)
        if not isinstance(result, RuntimeError) and count == 0:
            assert np.array_equal(result, image), bit
            silent += 1
    # Some bits hold a time, or who made the file.
    assert silent < 100


def test_a_damaged_file_is_the_same_plain_and_packed(tmp_path):
    header, card = type("Header", (dict,), {}), type("Card", (tuple,), {})
    questions = [
        _native.read_num_hdus,
        _native.first_with_data,
        _native.read_places,
        lambda path: [kind for kind, _header in _native.read_headers(path, header, card)],
        lambda path: _native.find_hdu(path, "nothing"),
        *(lambda path, hdu=hdu: _native.read_image(path, hdu).tolist() for hdu in range(4)),
    ]
    plain, packed = str(tmp_path / "file.fits"), str(tmp_path / "file.fits.gz")
    whole = file_of(np.zeros(0, ">i2"), *(np.arange(12 * i, dtype=">i2").reshape(3, 4 * i) for i in (1, 2, 3)))
    random = np.random.default_rng(2)
    changed = [whole[: random.integers(len(whole))] for _ in range(150)] + [whole[: 2880 * i] for i in range(1, 9)]
    for _ in range(300):
        file = bytearray(whole)
        file[80 * random.integers(len(whole) // 80) + random.integers(30)] = random.choice(list(b" '0123456789-=TFN\0"))
        changed.append(bytes(file))
    errors = 0
    for file in changed:
        for path, bytes_of_file in [(plain, file), (packed, gzip.compress(file, 0))]:
            with open(path, "wb") as out:
                out.write(bytes_of_file)
        for question in questions:
            (ours, count), (theirs, _) = warned(question, packed), warned(question, plain)
            assert str(ours).replace(packed, plain) == str(theirs) and count == 0
            errors += isinstance(ours, RuntimeError)
    assert errors > 500


def pixels_of(source, **options):
    with torchfits.open_image(source, framework="numpy", **options) as image:
        return image.read()


def answer(work, *arguments):
    """What comes out, or the text of the error, and how many warnings there were about a missing end."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = work(*arguments)
        except OSError as error:
            result = str(error)
    assert all("the end of this packed file is missing" in str(one.message) for one in caught)
    return result, len(caught)


def test_everybody_opens_packed_files_as_others(tmp_path):
    """By a name, as an open file, and as bytes. An index is about the file inside, whoever has made it."""
    plain, index = tmp_path / "image.fits", tmp_path / "index"
    names = {"first": NOISE[0], "second": NOISE[1] + 7}
    images = [fits.CompImageHDU(image.astype("i4"), name=name) for name, image in names.items()]
    fits.HDUList([fits.PrimaryHDU(), *images]).writeto(plain)
    torchfits.open_image(plain, hdu="second").save_index(index)
    file = plain.read_bytes()
    for ending, pack in {
        **PACKERS,
        "members": lambda file: gzip.compress(file[:9999]) + gzip.compress(file[9999:]),
    }.items():
        path = tmp_path / f"image.fits.{ending}"
        path.write_bytes(pack(file) + b"\0" * 7)  # as on a tape
        for source in path, path.open("rb"), path.read_bytes(), io.BytesIO(path.read_bytes()):
            assert torchfits.image.info(source) == torchfits.image.info(plain)
            assert np.array_equal(pixels_of(source), names["first"])
            assert np.array_equal(pixels_of(source, hdu="SECOND", index=index), names["second"])
            assert np.array_equal(pixels_of(source, hdu=2, keep=False), names["second"])
        with torchfits.open_image(path, hdu=2, framework="numpy") as image:
            header = file.index(b"XTENSION", file.index(b"XTENSION") + 1)
            assert np.array_equal(pixels_of(path, hdu=2, header=header), image.read())
            assert image._lib.bl_memory(image._handle) > len(file) and image._lib.bl_descriptor(image._handle) == -1
            # It is in memory, so nobody can change it.
            path.write_bytes(b"something else")
            assert np.array_equal(image.read(), names["second"])
            image.save_index(tmp_path / "again")
        assert (tmp_path / "again").read_bytes()[-1000:] == index.read_bytes()[-1000:]


def test_what_is_missing_is_a_warning_or_an_error(tmp_path):
    """Files that end anywhere. Whatever comes out is right, and somebody says that nobody could check it."""
    random = np.random.default_rng(5)
    image = random.integers(0, 50, (30, 40)).astype(">i2")
    path = tmp_path / "image.fits"
    counts = {True: 0, False: 0}
    for pack in PACKERS.values():
        # Two members, and nothing comes out of a block of bzip2 before its end.
        members = [
            pack(file_of(image)),
            pack(file_of(NOISE[0]).replace(b"SIMPLE  =                    T", b"XTENSION= 'IMAGE   '          ")),
        ]
        whole = b"".join(members)
        for size in [*random.integers(0, len(members[0]), 100), *random.integers(len(members[0]) + 2, len(whole), 100)]:
            path.write_bytes(whole[:size])
            for source in path, whole[:size]:
                (result, count), (hdus, _count) = answer(pixels_of, source), answer(torchfits.image.info, source)
                is_there = not isinstance(result, str)
                assert count == is_there and (not is_there or np.array_equal(result, image)), size
                counts[is_there] += 1
                assert is_there or "missing" in result or "nothing of it is there" in result or size < 3, (size, result)
                assert not is_there or hdus[0] == torchfits.image.info(whole)[0], size
        path.write_bytes(whole[:-3])
        assert (
            answer(torchfits.image.info, path)[1] == 1 and answer(torchfits.image.info, path)[1] == 0
        )  # once for each version
        with pytest.warns(UserWarning, match=f"^<torchfits.image.Image '{path}', HDU 0: .*>: the end of this") as said:
            torchfits.open_image(path)
        assert said[0].filename == __file__
    assert min(counts.values()) > 100, counts


def test_no_wrong_bit_is_silent_for_open(tmp_path):
    image = np.arange(12, dtype=">i2").reshape(3, 4)
    for pack in PACKERS.values():
        whole = pack(file_of(image))
        silent = 0
        for bit in range(0, 8 * len(whole), 3):
            damaged = bytearray(whole)
            damaged[bit // 8] ^= 1 << bit % 8
            result, count = answer(pixels_of, bytes(damaged))
            if not isinstance(result, str) and count == 0:
                assert np.array_equal(result, image), bit
                silent += 1
        assert silent < 40, silent


def test_errors_say_what_has_packed_a_file_and_what_is_wrong(tmp_path):
    path, file = tmp_path / "image.fits.gz", file_of(NOISE[0])
    damaged = bytearray(gzip.compress(file))
    damaged[len(damaged) // 2] ^= 8
    for content, text in {
        bytes(damaged): "gzip has packed the whole file, and it is damaged",
        bz2.compress(file)[:100]: "bzip2 has packed the whole file, and nothing of it is there",
        gzip.compress(b"no image" * 1000): "there is no FITS header at byte 0",
        gzip.compress(file)[:20_000]: "in the middle of the image. The end of the packed file is missing",
        gzip.compress(gzip.compress(file)): "there is no FITS header at byte 0",
        b"PK\x03\x04" + file: "zip has packed the whole file, so unpack it first",
        lzma.compress(file): "xz has packed the whole file, so unpack it first",
        b"\x28\xb5\x2f\xfd" + file: "zstd has packed the whole file, so unpack it first",
    }.items():
        path.write_bytes(content)
        with pytest.raises(OSError, match=f"^{re.escape(str(path))}: .*{re.escape(text)}$"):
            torchfits.open_image(path)
        with pytest.raises(OSError, match=re.escape(text)):
            torchfits.open_image(content)
        if "in the middle of the image" not in text:  # which does not matter for its header
            with pytest.raises(OSError, match=re.escape(str(path))):
                torchfits.image.info(path)
            with path.open("rb") as opened, pytest.raises(OSError, match=re.escape(str(path))):
                torchfits.image.info(opened)


TIGHT = """
import re, resource, sys
import torchfits

in_use = int(re.search(r"VmSize:\\s*(\\d+)", open("/proc/self/status").read())[1]) << 10
_, most = resource.getrlimit(resource.RLIMIT_AS)
resource.setrlimit(resource.RLIMIT_AS, (in_use + (300 << 20), most))
for path in sys.argv[1:]:
    try:
        torchfits.open_image(path, framework=None)
    except OSError as error:
        print(error)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="the memory of a process has no limit elsewhere")
def test_a_file_that_does_not_fit_into_memory_is_an_error(tmp_path):
    """A gigabyte of zeros takes a megabyte or less. One of the files says how much comes out, and the others do not."""
    header = fits.PrimaryHDU(np.zeros((1, 1), "i2")).header
    header["NAXIS1"], header["NAXIS2"] = 1 << 14, 1 << 15
    mega = bytes(1 << 20)
    paths = []
    for name, packer in {"gzip": zlib.compressobj(1, zlib.DEFLATED, 31), "bzip2": bz2.BZ2Compressor(1)}.items():
        paths.append(tmp_path / name)
        with paths[-1].open("wb") as file:
            file.write(packer.compress(header.tostring().encode()))
            for _ in range(1024 if name == "gzip" else 500):
                file.write(packer.compress(mega))
            file.write(packer.flush())
    # Otherwise the C library takes 128 MB of addresses for each thread, and then there are none for anything else.
    environment = os.environ | {"MALLOC_ARENA_MAX": "1"}
    program = [sys.executable, "-c", TIGHT, *paths]
    done = subprocess.run(program, capture_output=True, text=True, timeout=100, env=environment)
    text = "there is no memory for what {0} has packed in this file"
    assert done.stdout.splitlines() == [f"{path}: {text.format(path.name)}" for path in paths], done.stderr


def test_info_takes_what_open_takes(tmp_path):
    path = tmp_path / "image.fits"
    path.write_bytes(file_of(*NOISE))
    hdus = torchfits.image.info(path)
    assert [(hdu.shape, hdu.type) for hdu in hdus] == [((200, 300), "int16")] * 2
    file = path.read_bytes()
    with path.open("rb") as opened:
        opened.seek(100)
        for source in str(path), opened, file, bytearray(file), np.frombuffer(file, "u1"), io.BytesIO(file):
            assert torchfits.image.info(source) == hdus
        assert opened.tell() == 100
        # It has no name any more, but it is still open.
        path.unlink()
        assert torchfits.image.info(opened) == hdus
    for wrong, text in (5, "and not 5"), (gzip.GzipFile(fileobj=io.BytesIO(file)), "which has no descriptor"):
        with pytest.raises(TypeError, match=text):
            torchfits.image.info(wrong)
    with pytest.raises(OSError, match="this is not a file"), open("/dev/null", "rb") as nothing:
        torchfits.image.info(nothing)
