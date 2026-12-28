"""The GPU kernels, run on the CPU by the stand-in for the NVIDIA driver, and the package for the machine with a GPU.

Tests that need the survey files or NVRTC are skipped where these are missing.
"""

import ctypes
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

GPU = Path(__file__).resolve().parent.parent / "gpu"
sys.path.insert(0, str(GPU))

import cells
import cuda
import pack
import run as experiment
import toolchain

FIELD = {1: 3, 2: 4, 4: 5}  # bits in front of every block
RAW = {1: 6, 2: 14, 4: 25}  # the number of low bits that stands for raw pixels


@pytest.fixture(scope="module")
def gpu():
    library = os.environ.setdefault("TORCHFITS_LIBCUDA", str(toolchain.emulator()))
    describe = ctypes.CDLL(library).emulated_ptx
    describe.restype = ctypes.c_char_p
    gpu = cuda.GPU()
    gpu.load([describe()], describe())
    return gpu


@pytest.fixture(scope="module")
def host():
    name = cells.usable_libraries()[0]
    toolchain.cpu_library(name)
    return cells.Host(toolchain.BUILD, name)


@pytest.fixture(scope="module", params=pack.SURVEYS)
def survey(request, host):
    """A strip of a real image, with the pixels that CFITSIO and astropy find in it."""
    pytest.importorskip("fitsio")
    path, hdu, first_row, _ = pack.SURVEYS[request.param]
    if not (pack.DATA / path).exists():
        pytest.skip(f"{path} is not in $TORCHFITS_DATA")
    rows = {request.param: (path, hdu, first_row, first_row + 200)}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pack, "SURVEYS", rows)
        parts = pack.extract(request.param)
        integers, floats = pack.answers(request.param, parts)
    return cells.Survey(host, parts), integers, floats


def encode(pixels, bytepix, block, rng):
    """RICE_1 with a random number of low bits in every block, so also with bad choices that make codes long.

    Returns the stream, and the state at the start of every block and at the end.
    """
    width = 8 * bytepix
    bits, states, last, position = [], [], int(pixels[0]), width
    bits.append(format(last % 2**width, f"0{width}b"))
    for start in range(0, len(pixels), block):
        states.append((position, last))
        folded = []
        for p in map(int, pixels[start : start + block]):
            d = (p - last + 2 ** (width - 1)) % 2**width - 2 ** (width - 1)
            folded.append(2 * d if d >= 0 else -2 * d - 1)
            last = p
        fewest = max(max(folded).bit_length() - int(rng.integers(0, 9)), 0)
        n = int(rng.integers(min(fewest, RAW[bytepix]), RAW[bytepix] + 1))
        if not any(folded) and rng.random() < 0.8:
            text = "0" * FIELD[bytepix]
        elif n == RAW[bytepix]:
            text = format(n + 1, f"0{FIELD[bytepix]}b") + "".join(format(u, f"0{width}b") for u in folded)
        else:
            text = format(n + 1, f"0{FIELD[bytepix]}b")
            text += "".join("0" * (u >> n) + "1" + (format(u % 2**n, f"0{n}b") if n else "") for u in folded)
        bits.append(text)
        position += len(text)
    states.append((position, last))
    text = "".join(bits)
    text += "0" * (-len(text) % 8)
    return int(text, 2).to_bytes(len(text) // 8, "big"), np.array(states, cells.STATE)


def random_pixels(rng, n, bytepix):
    """Smooth and wild stretches, constant ones, and jumps between the ends of the range."""
    low, high = (0, 255) if bytepix == 1 else (-(2 ** (8 * bytepix - 1)), 2 ** (8 * bytepix - 1) - 1)
    sigma = np.repeat(2.0 ** rng.uniform(-3, 8 * bytepix - 2, n // 16 + 1), 16)[:n]
    p = np.cumsum(rng.normal(0, sigma)) if rng.random() < 0.5 else rng.normal(0, sigma)
    p[rng.random(n) < 0.02] = low
    p[rng.random(n) < 0.02] = high
    for start in rng.integers(0, n, 2):
        p[start : start + 40] = p[start]
    return np.clip(np.nan_to_num(p), low, high).astype("i8")


@pytest.mark.parametrize("block", [16, 32])
@pytest.mark.parametrize("bytepix", [1, 2, 4])
@pytest.mark.parametrize("n_px", [1, 3, 16, 33, 128, 250])
def test_every_kind_of_block(gpu, bytepix, block, n_px):
    from astropy.io.fits.hdu.compressed._codecs import Rice1

    rng = np.random.default_rng(bytepix * block * n_px)
    streams, starts, want, ends = [], [], [], []
    for i in range(70):
        n = n_px + block * int(rng.integers(0, 4))  # the cell is the end of a tile
        pixels = random_pixels(rng, n, bytepix)
        stream, states = encode(pixels, bytepix, block, rng)
        if i < 10:  # the encoder of this test has to agree with CFITSIO
            codec = Rice1(blocksize=block, bytepix=bytepix, tilesize=n)
            theirs = np.asarray(codec.decode(np.frombuffer(stream, "u1"))).view(f"u{bytepix}")
            assert np.array_equal(theirs, (pixels % 2 ** (8 * bytepix)).astype(f"u{bytepix}"))
        streams.append(stream)
        starts.append(states[(n - n_px) // block])
        ends.append(states[-1])
        want.append(pixels[n - n_px :])
    code, got, to = cells.decode_streams(gpu, streams, np.array(starts, cells.STATE), bytepix, block, n_px)
    assert code == 0
    assert np.array_equal(got, want)
    assert np.array_equal(to, np.array(ends, cells.STATE))


@pytest.mark.parametrize("bytepix", [1, 2, 4])
def test_damaged_streams_are_noticed(gpu, bytepix):
    """Truncated streams, and states past the end."""
    rng = np.random.default_rng(bytepix)
    whole, states = encode(random_pixels(rng, 256, bytepix), bytepix, 32, rng)
    for keep in [0, 1, 2, 3, 5, len(whole) // 2, len(whole) - 1]:
        code, *_ = cells.decode_streams(gpu, [whole[:keep]], states[:1], bytepix, 32, 256)
        assert code == -1, keep
    for bit in [8 * len(whole), 8 * len(whole) + 1, 2**31, 2**32 - 1]:
        code, *_ = cells.decode_streams(gpu, [whole], np.array([(bit, 0)], cells.STATE), bytepix, 32, 256)
        assert code == -1, bit


@pytest.mark.parametrize("bytepix", [1, 2, 4])
def test_garbage_is_harmless(gpu, bytepix):
    rng = np.random.default_rng(bytepix)
    good, _ = encode(random_pixels(rng, 300, bytepix), bytepix, 32, rng)
    flipped = []
    for _ in range(200):
        s = bytearray(good)
        for at in rng.integers(0, 8 * len(s), 3):
            s[at // 8] ^= 1 << at % 8
        flipped.append(bytes(s))
    streams = [rng.bytes(int(n)) for n in rng.integers(1, 600, 200)] + [bytes(500), b"\xff" * 500, b"\0\0\0\1" * 99]
    streams += [bytes(rng.integers(0, 2, 200) * rng.integers(0, 256, 200)) for _ in range(200)] + flipped
    starts = np.zeros(len(streams), cells.STATE)
    starts["bit"] = rng.integers(0, 40, len(streams))
    for n_px in (128, 129):
        for block in (16, 32):
            assert cells.decode_streams(gpu, streams, starts, bytepix, block, n_px)[0] == -1


def test_cells_that_need_more_bits_than_they_have(gpu):
    """Such a cell reads on into the bytes after it. The guard must be long enough, whatever is in there."""
    rng = np.random.default_rng(3)
    table = np.zeros(1, cells.CELL)
    for _ in range(3000):
        bit, n_bits = int(rng.integers(0, 32)), int(rng.integers(0, 1280))
        table["bit"], table["n_bits"], table["n_px"] = bit, n_bits, 4096
        data = rng.integers(0, 256, (bit + n_bits + 31) // 32 * 4 + cells.GUARD, "u1")
        on_gpu = [
            gpu.upload(data),
            gpu.upload(table),
            gpu.allocate(4 * 4096),
            gpu.allocate(8),
            gpu.upload(np.zeros(1, "u4")),
        ]
        cells.rice_cells(gpu, 4, *on_gpu[:2], 1, *on_gpu[2:])
        assert gpu.download(on_gpu[4], 1, "u4")[0] == 1
        gpu.free(*on_gpu)


def test_to_float32(gpu):
    """Against NumPy, where every operation is also rounded by itself."""
    rng = np.random.default_rng(5)
    n = np.array([0, 1, 63, 64, 65, 160, 999] * 30)
    stored = rng.integers(-(2**31), 2**31, sum(n)).astype("i4") >> rng.integers(0, 31, sum(n)).astype("i4")
    stored[rng.random(len(stored)) < 0.1] = -2147483647
    stored[rng.random(len(stored)) < 0.1] = -2147483646
    dither = rng.random(1000, "f4")
    runs, order = np.zeros(len(n), cells.RUN), rng.permutation(len(n))
    runs["n"], runs["in"] = n, np.cumsum(n) - n
    runs["out"][order] = np.cumsum(n[order]) - n[order]
    runs["scale"], runs["zero"] = rng.normal(0, 1e-3, len(n)), rng.normal(0, 10, len(n))
    runs["blank"], runs["flags"] = -2147483647, np.arange(len(n)) % 8
    want = np.full(sum(n), -1, "f4")
    for r in runs:
        x = stored[r["in"] : r["in"] + r["n"]]
        value = x.astype("f8")
        if r["flags"] & cells.DITHER:
            value = value - dither[: r["n"]] + 0.5
        value = (value * r["scale"] + r["zero"]).astype("f4")
        value[(x == -2147483646) & bool(r["flags"] & cells.EXACT_ZERO)] = 0
        value[(x == r["blank"]) & bool(r["flags"] & cells.HAS_BLANK)] = np.nan
        want[r["out"] : r["out"] + r["n"]] = value
    on_gpu = [gpu.upload(a) for a in (stored, runs, dither, np.full(sum(n), -1, "f4"))]
    gpu.launch("to_float32", -(-len(runs) // 6), (40, 6), *on_gpu[:2], len(runs), *on_gpu[2:])
    assert np.array_equal(gpu.download(on_gpu[3], sum(n), "f4"), want, equal_nan=True)
    gpu.free(*on_gpu)


@pytest.mark.parametrize("cell_px", [64, 128, 256])
def test_real_cells(gpu, survey, cell_px):
    s, integers, _ = survey
    assert np.array_equal(s.pixels, integers)
    s.cell_px, data = cell_px, gpu.upload(s.data)
    assert [cells.wrong_cells(gpu, s, data, layout) for layout in ("cells", "warps", "nowhere")] == [0, 0, 0]
    gpu.free(data)


@pytest.mark.parametrize("cell_px", [64, 128, 256])
def test_cutouts_equal_cfitsio(gpu, survey, cell_px):
    """The CPU route, and the GPU route with the bytes of the batch and with those of the whole image."""
    s, _, floats = survey
    s.cell_px = cell_px
    rng, dither, data = np.random.default_rng(cell_px), gpu.upload(s.host.dither), gpu.upload(s.data)
    for size, n in ((64, 20), (160, 6)):
        corners = s.corners(rng, n, size)
        want = np.stack([floats[y : y + size, x : x + size] for y, x in corners])
        got = np.empty_like(want)
        s.cutouts(corners, got)
        assert np.array_equal(got, want, equal_nan=True)
        for batch in (
            cells.CpuBatch(gpu, s, n, size),
            cells.GpuBatch(gpu, s, n, size),
            cells.GpuBatch(gpu, s, n, size, data),
        ):
            batch.prepare(corners)
            batch.send(None, dither)
            gpu.wait(batch.done)
            assert batch.wrong_cutouts() == 0
            batch.close()
    gpu.free(dither, data)


@pytest.mark.parametrize("architecture", ["sm_90", "compute_70"])
def test_compiles_for_the_gpu(gpu, architecture):
    """The real compiler sees the same kernels with the same parameters, and does not fuse float64 operations."""
    try:
        ptx, machine_code = toolchain.compile_kernels(architecture)
    except toolchain.NoCompiler as problem:
        pytest.skip(str(problem))
    assert (machine_code is None) == (architecture == "compute_70")
    assert cuda.declared_types(ptx) == gpu.types
    assert b"mul.rn.f64" in ptx and not re.search(rb"(fma|mad)\S*f64", ptx)


@pytest.mark.parametrize("compiled", [False, True])
def test_no_access_out_of_bounds(compiled):
    """The other tests of the kernels once more, with a build that stops at the first wrong access.

    The second time it runs the PTX that the compiler made, which is as close to a GPU as a CPU gets.
    """
    try:
        library = toolchain.emulator(checked=True, compiled=compiled)
    except toolchain.NoCompiler as problem:
        pytest.skip(str(problem))
    checker = subprocess.run(["g++", "-print-file-name=libasan.so"], capture_output=True, text=True, check=True).stdout
    env = os.environ | {
        "TORCHFITS_LIBCUDA": str(library),
        "LD_PRELOAD": checker.strip(),
        "ASAN_OPTIONS": "detect_leaks=0",
    }
    names = "every_kind or damaged or garbage or more_bits or to_float32 or real_cells or cutouts or training_step"
    command = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", __file__, "-k", names]
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]


def test_what_the_driver_refuses_becomes_an_exception(gpu):
    with pytest.raises(cuda.DriverError, match="cuLaunchKernel: CUDA_ERROR_INVALID_VALUE"):
        gpu.launch("gate", 1, 5000, 0, 0, 0)
    problems = []

    def without_a_context():
        try:
            gpu.allocate(1)
        except cuda.DriverError as problem:
            problems.append(str(problem))

    thread = threading.Thread(target=without_a_context)
    thread.start()
    thread.join()
    assert problems == ["cuMemAlloc_v2: CUDA_ERROR_INVALID_CONTEXT"]


def test_a_training_step_equals_numpy(gpu):
    """The network that shares the GPU with the decoder really trains."""
    rng = np.random.default_rng(7)
    images = rng.normal(0, 30, (2, 16, 16)).astype("f4")
    images[0, 3, 5] = np.nan
    network = experiment.Network(gpu, [64, 12, 8, 64], 8)
    shapes = [(64, 12), (12, 8), (8, 64)]
    before = [gpu.download(p, s, "f4") for p, s in zip(network.weights, shapes)]
    on_gpu = gpu.upload(images)
    network.step(on_gpu, 16, None)

    x = images.reshape(2, 2, 8, 2, 8).swapaxes(2, 3).reshape(8, 64)
    values = [np.nan_to_num(0.1 * np.arcsinh(x))]
    for i, w in enumerate(before):
        y = values[-1] @ w
        values.append(np.maximum(y, 0) if i < 2 else y)
    error = values[-1] - values[0]
    assert np.isclose(gpu.download(network.loss, 1, "f4")[0], (error**2).sum(), rtol=1e-4)
    error = error * 2 / error.size
    for i in (2, 1, 0):
        gradient = values[i].T @ error
        error = error @ before[i].T * (values[i] > 0)
        after = gpu.download(network.weights[i], shapes[i], "f4")
        assert np.allclose(after, before[i] - network.RATE * gradient, rtol=1e-3, atol=1e-6)
        assert not np.array_equal(after, before[i])
    network.close()
    gpu.free(on_gpu)


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """What goes to the machine with the GPU."""
    pytest.importorskip("fitsio")
    folder = tmp_path_factory.mktemp("package") / "torchfits-gpu"
    try:
        pack.main(folder)
    except (toolchain.NoCompiler, FileNotFoundError) as problem:
        pytest.skip(str(problem))
    return folder


def run_package(package, *options, **env):
    """The experiment in a process of its own, and in an empty folder."""
    folder = package.parent / f"run{len(list(package.parent.iterdir()))}"
    folder.mkdir()
    command = [sys.executable, str(package / "run.py"), *options]
    done = subprocess.run(command, cwd=folder, env=os.environ | env, capture_output=True, text=True)
    return done, json.loads((folder / "results.json").read_text())


def test_without_a_gpu(package):
    done, results = run_package(package, TORCHFITS_LIBCUDA="libcuda-that-is-not-here.so.1")
    assert done.returncode == 3
    assert "cannot load the NVIDIA driver, libcuda-that-is-not-here.so.1" in done.stderr
    assert results["steps"]["host"]["status"] == "ok"


def test_the_whole_experiment(package):
    done, results = run_package(package, "--quick", TORCHFITS_LIBCUDA=str(toolchain.emulator()))
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert {v["status"] for v in results["steps"].values()} == {"ok"}
    assert results["gpu"]["kernels"] == "kernels-sm_90.cubin"
    measured = {row["step"] for row in results["rows"]}
    assert measured == set(results["steps"]) - {"summary"}
    expectations = (GPU / "README.md").read_text()
    for line in results["summary"]:
        assert line["measured"] is not None, line["what"]
        assert f"| {line['what']} | {line['expected']} |" in expectations


def test_another_gpu_takes_the_ptx(package):
    """And when there is no time, nothing runs, but the results are still written."""
    here = {"TORCHFITS_LIBCUDA": str(toolchain.emulator()), "EMULATE_OTHER_GPU": "1"}
    done, results = run_package(package, "--quick", "--minutes=0", **here)
    assert done.returncode == 0, done.stderr
    assert results["gpu"]["kernels"] == "kernels-sm_90.ptx"
    assert {v["status"] for k, v in results["steps"].items() if k != "summary"} == {"no time left"}
