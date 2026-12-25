"""``libtorchfits_core`` is the real thing, not a wrapper.

The native stack is two libraries now:

* ``libtorchfits_core`` — the shared per-path metadata cache, the FITS
  inspection rules, and its own thread pool. No libtorch, no nanobind.
* ``torchfits._C`` — the torch-linked extension. It binds the same
  ``FitsFile``/``TableReader`` classes. Both call ``librawlight_compat``, which
  reads and writes the files.

Two things make that split worth anything, and both are easy to lose silently:

1. **One implementation.** ``_core.read_header_dict`` and
   ``_C.read_header_dict`` must not be two code paths that agree today. They
   are separate bindings over one C++ function, and these tests compare their
   output on the same inputs rather than trusting that.
2. **One build.** ``_C``/``_core``/``libtorchfits_core`` carry a build id. A
   mismatch is a cross-version call into a C library, whose symptom is a
   segfault; the guard has to be a loud ``ImportError`` at the boundary.

The remaining cross-library invariants (torch-free import, no libtorch in the
core's link line) live in ``tests/test_torch_boundary.py``, which runs in fresh
interpreters.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torchfits  # noqa: E402
from torchfits.hdu import HDUList, TensorHDU  # noqa: E402

core = pytest.importorskip("torchfits._core")

C = pytest.importorskip("torchfits._C")


@pytest.fixture(scope="module")
def sample(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """A scaled image, a binary table, and a file with several HDUs."""
    root = tmp_path_factory.mktemp("core-library")
    image = root / "image.fits"
    torchfits.write(
        str(image),
        torch.arange(16, dtype=torch.float32).reshape(4, 4) * 3.0,
        header={"OBJECT": "CORE", "EXPTIME": 30.5, "INHERIT": 1},
        overwrite=True,
    )
    table = root / "table.fits"
    torchfits.table.write(
        str(table),
        {
            "RA": torch.tensor([1.5, 2.5], dtype=torch.float64),
            "MAG": torch.tensor([19.5, 20.5], dtype=torch.float32),
            "N": torch.tensor([7, 9], dtype=torch.int32),
        },
        overwrite=True,
        extname="MY_TABLE",
    )
    return {"image": str(image), "table": str(table)}


def test_read_header_dict_matches_the_torch_linked_extension(sample) -> None:
    """Both modules must produce byte-identical card lists."""
    for hdu in (0, 1):
        via_core = core.read_header_dict(sample["table"], hdu)
        via_extension = C.read_header_dict(sample["table"], hdu)
        assert via_core == via_extension
        assert via_core, "a real header is never empty"


def test_read_header_string_matches_the_torch_linked_extension(sample) -> None:
    """The extension's header-text binding is handle-based; open one to compare."""
    for path, hdus in ((sample["table"], (0, 1)), (sample["image"], (0,))):
        for hdu in hdus:
            handle = C.open_fits_file(path, "r")
            try:
                via_extension = C.read_header_string(handle, hdu)
            finally:
                handle.close()
            assert core.read_header_string(path, hdu) == via_extension


def test_structural_probes_match_the_torch_linked_extension(sample) -> None:
    assert core.read_num_hdus(sample["table"]) == C.read_num_hdus(sample["table"])
    assert core.read_nrows(sample["table"], 1) == C.read_nrows(sample["table"], 1)
    assert core.read_colnames(sample["table"], 1) == C.read_colnames(sample["table"], 1)
    assert core.read_hdu_type(sample["table"], 1) == C.read_hdu_type(sample["table"], 1)
    assert core.read_table_info(sample["table"], 1) == C.read_table_info(
        sample["table"], 1
    )
    bitpix_core, shape_core = core.read_shape(sample["image"], 0)
    assert (bitpix_core, shape_core) == C.read_shape(sample["image"], 0)


def test_read_keys_types_match_the_torch_linked_extension(sample) -> None:
    """Keyword typing is the subtle part: ``17`` is an int, ``T`` a bool."""
    keys = ["EXPTIME", "INHERIT", "OBJECT", "NAXIS1", "MISSINGISH"]
    via_core = core.read_keys(
        sample["image"], 0, [k for k in keys if k != "MISSINGISH"]
    )
    via_extension = C.read_keys(
        sample["image"], 0, [k for k in keys if k != "MISSINGISH"]
    )
    assert via_core == via_extension
    assert via_core["EXPTIME"] == pytest.approx(30.5)
    assert via_core["INHERIT"] == 1
    assert via_core["OBJECT"] == "CORE"
    with pytest.raises(RuntimeError, match="keyword not found"):
        core.read_keys(sample["image"], 0, ["NOSUCHKEY"])


def test_metadata_handle_agrees_with_the_public_api(sample) -> None:
    """``Metadata`` is a second door to the same room, not a second room."""
    with core.Metadata(sample["table"]) as md:
        assert md.num_hdus() == torchfits.read_num_hdus(sample["table"])
        assert md.hdu_type(1) == torchfits.read_hdu_type(sample["table"], 1)
        assert md.nrows(1) == torchfits.read_nrows(sample["table"], 1)
        assert md.colnames(1) == torchfits.read_colnames(sample["table"], 1)
        assert md.shape(0) == list(torchfits.read_shape(sample["table"], 0)[1])
        assert md.bitpix(0) == torchfits.read_shape(sample["table"], 0)[0]
        assert md.is_compressed_image(0) is False
        assert md.scale_info(0) == (False, True, 1.0, 0.0)  # primary array, unscaled
        assert len(md.header(1)) == len(torchfits.read_header(sample["table"], 1))
        assert md.keywords(1, ["EXTNAME"])["EXTNAME"] == "MY_TABLE"
        # The primary HDU of a table file is a zero-length array, so compare
        # against what read_shape reports rather than an assumed geometry.
        bitpix, shape = torchfits.read_shape(sample["table"], 0)
        assert md.image_info(0)[:2] == (bitpix, len(shape))
    assert md.closed()


def test_shape_and_image_info_state_their_axis_order(tmp_path) -> None:
    """CP-005: the same dimensions in two orders, and only one of them is a shape.

    ``Metadata.shape`` and ``read_shape`` return the row-major (torch) shape --
    NAXISn reversed. ``Metadata.image_info`` reports ``(bitpix, naxis,
    NAXIS1..NAXISn)`` as written in the header. For any non-square HDU the two
    are exact transposes of one another, and the error is silent: the element
    count is identical, so only the axis labels are swapped, and nothing in
    either name hints that an order is in play.

    A non-square image is therefore the only frame that can prove the contract,
    which is what makes this worth its own test -- the module ``sample`` fixture
    is 4x4, where the two orderings are indistinguishable by construction.

    The contract is asserted twice: as measured behaviour, and as the docstring
    a caller actually gets from ``help()``. The second half is the part that was
    missing; the behaviour was already correct, just undiscoverable. The
    committed ``_core.pyi`` inherits the same text via
    ``scripts/gen_native_stub.py``, and ``tests/test_native_stub.py`` gates the
    stub against the extension, so checking the runtime docstring covers both.
    """
    path = tmp_path / "nonsquare.fits"
    torchfits.write(
        str(path),
        torch.arange(30, dtype=torch.float32).reshape(5, 6),
        overwrite=True,
    )

    with core.Metadata(str(path)) as md:
        shape = tuple(md.shape(0))
        bitpix, naxis, dims = md.image_info(0)
        fits_order = tuple(int(dims[i]) for i in range(naxis))

    # Row-major, i.e. the shape the tensor paths round-trip.
    assert shape == (5, 6)
    assert core.read_shape(str(path), 0) == (bitpix, shape)

    # FITS order, i.e. the header as written -- the transpose of the above.
    assert fits_order == (6, 5)
    assert fits_order == tuple(reversed(shape))
    assert fits_order != shape, "a square frame would prove nothing"

    header = torchfits.read_header(str(path), 0)
    assert (int(header["NAXIS1"]), int(header["NAXIS2"])) == fits_order

    # The part that was actually missing: nothing told the caller which is which.
    shape_doc = (core.Metadata.shape.__doc__ or "").lower()
    image_info_doc = (core.Metadata.image_info.__doc__ or "").lower()
    read_shape_doc = (core.read_shape.__doc__ or "").lower()
    assert "row-major" in shape_doc, core.Metadata.shape.__doc__
    assert "row-major" in read_shape_doc, core.read_shape.__doc__
    assert "not row-major" in image_info_doc, core.Metadata.image_info.__doc__
    # Each names the other, so a caller who landed on the wrong one is told
    # where the right one is.
    assert "image_info()" in shape_doc, core.Metadata.shape.__doc__
    assert "shape()" in image_info_doc, core.Metadata.image_info.__doc__


def test_scaled_image_metadata_round_trips(sample, tmp_path) -> None:
    """The core's BSCALE detection must agree with what a read actually applies.

    If the two disagreed, a ``BZERO`` file would be described one way and read
    another.

    A ``uint16`` image is the real scaled case: torchfits stores it as BITPIX=16
    with ``BZERO=32768``, which is exactly the offset the unsigned convention
    depends on. The float32 fixture is the unscaled control.
    """
    import torchfits._cpp as cpp

    unsigned = tmp_path / "unsigned.fits"
    values = np.arange(5, dtype=np.uint16) + 40000
    torchfits.write(str(unsigned), values, overwrite=True)

    with core.Metadata(str(unsigned)) as md:
        scaled, trusted, bscale, bzero = md.scale_info(0)
    assert scaled is True and trusted is True
    assert (bscale, bzero) == pytest.approx((1.0, 32768.0))
    # The factors turn the stored numbers into what was written, like a read.
    stored = cpp.read_full(str(unsigned), 0, raw=True)
    restored = stored.to(torch.int32) + int(bzero)
    assert torch.equal(restored, torch.from_numpy(values.astype(np.int32)))
    assert torch.equal(cpp.read_full(str(unsigned), 0), torch.from_numpy(values))

    with core.Metadata(sample["image"]) as md:
        assert md.scale_info(0) == (False, True, 1.0, 0.0)
    assert float(cpp.read_full(sample["image"], 0, raw=True).max()) == (
        pytest.approx(45.0)
    )  # arange(16) * 3.0


def test_shapes_and_typenames_stay_correct_for_a_bintable(sample) -> None:
    bitpix, shape = core.read_shape(sample["image"], 0)
    assert (bitpix, shape) == (-32, (4, 4))
    # A BINTABLE's NAXIS2 is its row count, which read_shape reports as a shape.
    assert core.read_nrows(sample["table"], 1) == 2
    naxis2 = [
        value
        for key, value, _ in core.read_header_dict(sample["table"], 1)
        if key == "NAXIS2"
    ]
    assert naxis2 == ["2"]


def _core_build_artifacts(repo_root: Path) -> list[Path] | None:
    """The built core library and the one of rawlight, or None.

    The FitsReader thread probe links the real libraries rather than recompiling
    the sources, because the defect it guards is about the interaction between
    FitsReader and the cursor of the file it holds. Skips when there is no build.
    """
    # The checkout can contain older builds for other wheel tags. The loaded
    # core records the build directory, so the probe links the same build as the
    # extension.
    build_name = core.core_library_build_id().partition(" dir=")[2]
    build_dir = Path(build_name) if build_name else repo_root / "build"
    if build_dir.parent != repo_root / "build":
        return None
    libraries = [
        library
        for folder, name in (
            (build_dir, "libtorchfits_core"),
            (build_dir / "rawlight" / "release", "librawlight_compat"),
        )
        for library in folder.glob(f"{name}.*")
        if library.suffix in {".dylib", ".so"}
    ]
    return libraries if len(libraries) == 2 else None


def _compile_probe(args: list[str]) -> None:
    """Compile a C++ probe with ``$CXX``, showing the compiler's output on failure.

    A probe that links the built core must use the same instrumentation as the
    core: under the sanitizer job the core references the ASan/UBSan runtime,
    so that job sets ``CXX`` to the instrumented compiler line.
    """
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    result = subprocess.run(
        [*compiler, *args], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, (
        f"compiling the probe failed (rc={result.returncode}): "
        f"{shlex.join([*compiler, *args])}\n{result.stdout}\n{result.stderr}"
    )


def test_fitsreader_is_safe_to_share_across_threads(tmp_path: Path) -> None:
    """One ``Metadata`` handle, many threads: every answer must match its HDU.

    There is a single mutable current-HDU cursor per ``fitsfile``, and
    ``FitsReader``'s accessors used to release the lock between the move and the
    query that depended on it. Python could not reach that -- the ``Metadata``
    bindings hold the GIL -- so it needed a C++ probe, and on a 37-HDU
    Rice-compressed MegaCam MEF with four threads it produced wrong answers,
    spurious ``Could not read image dimensions``, and a segfault. The fix holds
    the lock across the whole move-then-read.

    A synthetic MEF is enough: the probe needs HDUs whose type and shape all
    differ, so any cross-HDU answer is visible. Measured: with the accessor
    lock removed from ``FitsReader::hdu_type``/``shape``, this file fails the
    probe; with it in place, it passes.
    """
    repo_root = Path(__file__).resolve().parents[1]
    artifacts = _core_build_artifacts(repo_root)
    if artifacts is None:
        pytest.skip("no build tree with libtorchfits_core; run `pixi run dev` first")

    mef = tmp_path / "mef.fits"
    torchfits.HDUList(
        [
            torchfits.TensorHDU(torch.arange(64, dtype=torch.int16).reshape(8, 8)),
            torchfits.TensorHDU(
                torch.ones(16, 24), header=torchfits.Header({"EXTNAME": "SCI1"})
            ),
            torchfits.TensorHDU(
                torch.zeros(3, 4, 5, dtype=torch.int32),
                header=torchfits.Header({"EXTNAME": "CUBE"}),
            ),
            torchfits.TensorHDU(
                torch.zeros(7, 2, dtype=torch.float64),
                header=torchfits.Header({"EXTNAME": "SCI2"}),
            ),
        ]
    ).write(str(mef), overwrite=True)

    source = repo_root / "tests" / "cpp" / "test_fitsreader_threads.cpp"
    executable = tmp_path / "test_fitsreader_threads"
    _compile_probe(
        [
            "-std=c++17",
            "-O2",
            "-I",
            str(repo_root / "src" / "torchfits" / "cpp_src"),
            "-I",
            str(repo_root / "extern" / "rawlight" / "compat" / "include"),
            "-I",
            str(repo_root / "extern" / "rawlight" / "include"),
            str(source),
            *map(str, artifacts),
            "-lpthread",
            "-o",
            str(executable),
        ]
    )
    env = dict(os.environ)
    folders = os.pathsep.join(str(library.parent) for library in artifacts)
    for variable in ("DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        env[variable] = f"{folders}:{env.get(variable, '')}"
    result = subprocess.run(
        [str(executable), str(mef)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert result.returncode == 0, (
        f"a shared FitsReader returned another HDU's answer or threw spuriously:\n"
        f"{result.stdout}\n{result.stderr}"
    )
    assert "all checks passed" in result.stdout


def test_a_table_can_change_while_readers_have_it_open(tmp_path: Path) -> None:
    """Neither a cached reader nor one from ``open_table_reader`` is in the way of
    a writer, and both then read the rows that the file has now."""
    path = tmp_path / "read_then_write.fits"
    torchfits.table.write(
        str(path),
        {"A": np.array([1, 2], dtype=np.int32)},
        overwrite=True,
        extname="T",
    )
    # Warm the per-thread reader cache for this path.
    assert torchfits.table.read(str(path), hdu=1).column("A").to_pylist() == [1, 2]
    assert torchfits.table.read(str(path), hdu=1).column("A").to_pylist() == [1, 2]

    torchfits.table.append_rows(str(path), rows={"A": np.array([3], dtype=np.int32)})
    assert torchfits.table.read(str(path), hdu=1).column("A").to_pylist() == [1, 2, 3]

    with torchfits.open_table_reader(str(path), hdu=1) as reader:
        assert reader.num_rows() == 3
        torchfits.table.append_rows(
            str(path), rows={"A": np.array([4], dtype=np.int32)}
        )
        assert reader.num_rows() == 4
        assert reader.read_torch()["A"].tolist() == [1, 2, 3, 4]


def test_thread_pool_survives_worker_side_nesting(tmp_path: Path) -> None:
    """A ``parallel_for`` issued from inside a worker must not deadlock.

    The core pool's only current call site is ``xor_sign_bit_u8``, whose body is
    pure arithmetic, so this is a guard on the *next* call site rather than a
    fix for a live hang. It matters because the original comment claimed
    nesting could never deadlock; measured, it deadlocked at every pool size
    >= 2, because a worker that submits and waits needs workers that are
    themselves inside user code. The worker-inline branch in ``run_chunks``
    makes nesting safe without fanning out a second time.

    The C++ probe is compiled and run at several pool sizes with a wall-clock
    timeout, so a regression fails the test rather than hanging the suite.
    """
    repo_root = Path(__file__).resolve().parents[1]
    source = repo_root / "tests" / "cpp" / "test_parallel_for_nesting.cpp"
    parallel_cpp = repo_root / "src" / "torchfits" / "cpp_src" / "core" / "parallel.cpp"
    executable = tmp_path / "test_parallel_for_nesting"
    _compile_probe(
        [
            "-std=c++17",
            "-I",
            str(repo_root / "src" / "torchfits" / "cpp_src"),
            str(source),
            str(parallel_cpp),
            "-lpthread",
            "-o",
            str(executable),
        ]
    )
    for threads in ("1", "2", "4", "8"):
        result = subprocess.run(
            [str(executable), threads],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, (
            f"parallel_for nesting failed at TORCHFITS_NUM_THREADS={threads} "
            f"(rc={result.returncode})\n{result.stdout}\n{result.stderr}"
        )
        assert "all checks passed" in result.stdout
        assert f"thread_count={threads}" in result.stdout


def test_thread_pool_is_bounded_and_pinned(sample) -> None:
    """``thread_count`` honours TORCHFITS_NUM_THREADS and never exceeds 64."""
    assert 1 <= core.thread_count() <= 64

    probe = subprocess.run(
        [sys.executable, "-c", "import torchfits._core as c; print(c.thread_count())"],
        capture_output=True,
        text=True,
        check=False,
        env=dict(os.environ, TORCHFITS_NUM_THREADS="3"),
    )
    assert probe.returncode == 0, (
        f"child failed (rc={probe.returncode})\n{probe.stdout}\n{probe.stderr}"
    )
    assert probe.stdout.strip().splitlines()[-1] == "3"


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="Linux affinity API")
def test_thread_pool_follows_the_cpus_the_process_may_use() -> None:
    """A container or batch job sees every CPU of its node but may use fewer;
    the pool is sized by the CPUs it may use, not the ones it can see."""
    assert 1 <= core.usable_cpus() <= (os.cpu_count() or 1)
    assert core.usable_cpus() <= len(os.sched_getaffinity(0))

    cpu = min(os.sched_getaffinity(0))
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import os; os.sched_setaffinity(0, {{{cpu}}}); "
            "import torchfits._core as c; print(c.usable_cpus(), c.thread_count())",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={k: v for k, v in os.environ.items() if k != "TORCHFITS_NUM_THREADS"},
    )
    assert probe.returncode == 0, (
        f"child failed (rc={probe.returncode})\n{probe.stdout}\n{probe.stderr}"
    )
    assert probe.stdout.split() == ["1", "1"]


def test_parallel_signbit_xor_matches_a_single_threaded_read(tmp_path) -> None:
    """The core's own pool must chunk the sign-bit XOR exactly like a serial run.

    The parallel branch is taken above 256 KiB with
    a 1 MiB grain, so the column has to exceed 2 MiB for more than one chunk to
    exist (below that ``parallel_for`` runs inline by design). A chunked XOR
    that dropped or double-applied a byte would silently corrupt every
    signed-byte column, and nothing else in the suite exercises the core pool.

    The tensor reader is the consumer that applies the XOR; the Arrow path hands
    back the raw FITS bytes, still unsigned, so read via ``read_torch``.
    """
    path = tmp_path / "signed.fits"
    # 3 MiB: three 1 MiB chunks, so two of them are handed to pool workers.
    data = np.arange(-(1 << 21), 1 << 21, dtype=np.int64).astype(np.int8)[::1][
        : 3 << 20
    ]
    torchfits.table.write(str(path), {"B": data}, overwrite=True)

    def read(threads: str) -> list[int]:
        script = (
            "import json\n"
            "import torchfits.table\n"
            f"out = torchfits.table.read_torch({str(path)!r}, 1)\n"
            "print(json.dumps(out['B'].tolist()))\n"
        )
        env = dict(os.environ, TORCHFITS_NUM_THREADS=threads)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        assert proc.returncode == 0, (
            f"child failed (rc={proc.returncode}, "
            f"TORCHFITS_NUM_THREADS={threads})\n{proc.stderr}"
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    assert data.size > 2 << 20, "the fixture must span more than two 1 MiB chunks"
    parallel = read("4")
    assert parallel == read("1"), "chunked sign-bit XOR changed the values"
    assert len(parallel) == data.size


def test_build_ids_agree_across_all_three_artifacts() -> None:
    assert C.__core_build_id__ == core.__build_id__
    assert C.__core_build_id__ == core.core_library_build_id()


def test_mismatched_core_library_build_is_rejected(monkeypatch) -> None:
    """A stale library must raise at the boundary, not segfault later."""
    from torchfits import _core_api

    class _Stale:
        __build_id__ = "torchfits-core/1 build=stale"

        @staticmethod
        def core_library_build_id() -> str:
            return "torchfits-core/1 build=other"

    with pytest.raises(ImportError, match="different builds"):
        _core_api.verify_core_link(_Stale())  # type: ignore[arg-type]


def test_shared_metadata_cache_is_shared_between_the_two_modules(sample) -> None:
    """One cache, or the two modules could disagree after a file is rewritten.

    Two independent registries would both return correct answers and each keep
    its own idea of a file's shape; the failure only shows up as a stale answer
    from whichever module was not told. Assert the entry count, which is a
    direct read of the single registry, and that clearing one clears both.
    """
    core.clear_shared_read_meta_cache()
    assert core.shared_meta_entry_count() == 0

    core.read_num_hdus(sample["table"])
    after_core = core.shared_meta_entry_count()
    assert after_core >= 1

    # Reading through the extension must not create a second entry for the same
    # path: that is exactly what a duplicate registry would do.
    C.read_num_hdus(sample["table"])
    assert core.shared_meta_entry_count() == after_core

    C.read_nrows(sample["table"], 1)
    assert core.shared_meta_entry_count() == after_core

    core.clear_shared_read_meta_cache()
    assert core.shared_meta_entry_count() == 0


# Accessors on the `Metadata` handle that do real work: they move the HDU
# cursor and then ask CFITSIO. Every one of them must release the GIL, because
# nanobind never does it implicitly.
_IO_ACCESSORS = frozenset(
    {
        "num_hdus",
        "hdu_type",
        "shape",
        "bitpix",
        "nrows",
        "colnames",
        "table_info",
        "keywords",
        "header",
        "header_text",
        "scale_info",
        "image_info",
        "is_compressed_image",
    }
)


def _reader_defs() -> dict[str, str]:
    """The source text of each ``.def(...)`` on the `Metadata` binding."""
    source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "torchfits"
        / "cpp_src"
        / "core"
        / "core_bindings.cpp"
    ).read_text(encoding="utf-8")
    start = source.index("nb::class_<c::FitsReader>")
    block = source[start:]
    defs: dict[str, str] = {}
    for match in re.finditer(r'\.def\(\s*"([a-z_0-9]+)"', block):
        name = match.group(1)
        # The binding runs to the start of the next `.def(` at the same level.
        rest = block[match.end() :]
        nxt = rest.find(".def(")
        defs[name] = rest[:nxt] if nxt != -1 else rest
    return defs


def test_num_hdus_does_not_move_the_handles_hdu_cursor(tmp_path: Path) -> None:
    """Asking how many extensions there are must not change which one you read.

    `FitsReader` caches the current HDU and skips `fits_movabs_hdu` when the
    requested HDU matches the cache. `num_hdus()` is the one accessor that calls
    `checked_num_hdus`, which moves the CFITSIO cursor to the last extension as
    part of its truncation check -- and never wrote `current_hdu_`. So after a
    `num_hdus()` call the cache described one HDU while CFITSIO sat on another,
    and the next read of the cached HDU skipped the move and answered with the
    last extension's data.

    Measured before the fix, on a 3-HDU file with 8x8 / 16x16 / 32x32 images:
    `shape(0)` answered `(8, 8)`, then `num_hdus()`, then `shape(0)` answered
    `(32, 32)` -- HDU 2's shape. No exception, no warning; a caller reading a
    primary header's dimensions got another extension's.
    """
    path = tmp_path / "cursor.fits"
    HDUList(
        [
            TensorHDU(torch.zeros(8, 8, dtype=torch.int16)),
            TensorHDU(torch.zeros(16, 16, dtype=torch.int16), {"EXTNAME": "ONE"}),
            TensorHDU(torch.zeros(32, 32, dtype=torch.int16), {"EXTNAME": "TWO"}),
        ]
    ).write(str(path), overwrite=True)

    with core.Metadata(str(path)) as reader:
        assert reader.num_hdus() == 3
        for hdu in range(3):
            first = tuple(reader.shape(hdu))
            reader.num_hdus()  # a query, and it must leave the position alone
            assert tuple(reader.shape(hdu)) == first, (
                f"reading HDU {hdu} gave {first} before num_hdus() and "
                f"{tuple(reader.shape(hdu))} after it: the handle is reporting "
                f"a different extension than the one asked for"
            )


def test_metadata_handle_releases_the_gil_for_every_io_accessor() -> None:
    """A metadata read through the handle must not hold the GIL.

    nanobind releases the GIL only where the binding says so, and the
    module-level entry points (`read_header_dict`, `read_shape`, ...) have always
    wrapped their C++ call in `nb::gil_scoped_release`. The `Metadata` handle's
    methods were bound straight to the C++ member functions, so the same read
    stalled every other Python thread for its duration.

    Measured, unrelated pure-Python iterations during the same 3 s of work:

        handle, before   16,395,508        module-level  31,109,014
        handle, after    32,623,045        module-level  32,285,669

    Timing is too flaky to assert directly, so this asserts the *contract* that
    produces it -- the same structural guard `test_every_cpp_self_check_is_in_the_runner`
    applies to the C++ harness -- which also catches the next accessor added
    without the guard.
    """
    defs = _reader_defs()
    missing = sorted(
        name
        for name in _IO_ACCESSORS
        if name in defs
        and "ReleaseGIL()" not in defs[name]
        and "nb::gil_scoped_release" not in defs[name]
    )
    assert not missing, (
        f"Metadata accessors doing file I/O without releasing the GIL: {missing}. "
        f"Add ReleaseGIL() as a call guard, or -- for the accessors that build a "
        f"dict/list/tuple in the lambda, which must not touch Python objects "
        f"without the GIL -- wrap the C++ call in nb::gil_scoped_release."
    )
    # And the inverse: the handle must still be declared at all, or this test
    # would pass vacuously against a renamed class.
    assert {"header", "shape", "keywords"} <= set(defs), (
        f"the Metadata binding no longer exposes the accessors this guard reads: "
        f"{sorted(defs)}"
    )
