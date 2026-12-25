"""Contracts that read the torchfits source tree.

These checks compile the C++ probes under tests/cpp or read headers in
src/torchfits/cpp_src. They stay with the library. Parity against astropy
and fitsio lives in torchfits-harness.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_contiguous_copy_helper_rejects_count_larger_than_the_array():
    """Structural gate: the shared copy helper must bound ``nelements`` itself.

    ``ensure_c_contiguous_ndarray`` is the memory-safety boundary for every image
    and table write. It takes ``nelements`` — the count the caller will hand to
    CFITSIO — which is *not* the array's size, and its contiguous fast path
    returned the source pointer without ever consulting it, so an over-large count
    meant CFITSIO read past the end of the buffer. Every current caller derives the
    count from the array, so the guard is defence in depth rather than a live fix;
    it is pinned structurally because the code it protects is a header-inline
    function with no Python-reachable entry point to exercise it.
    """
    from pathlib import Path

    header = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "torchfits"
        / "cpp_src"
        / "nb_ndarray_utils.h"
    ).read_text()
    body = header.split("inline void* ensure_c_contiguous_ndarray", 1)[1]
    body = body.split("ndarray_is_c_contiguous(t))", 1)[0]
    assert "t.size()" in body, (
        "ensure_c_contiguous_ndarray must validate nelements against the array "
        "size before returning the contiguous pointer"
    )


def test_every_read_of_an_open_reader_goes_through_run_io() -> None:
    """Each method of ``TableReader`` in Python must read inside ``run_io()``.

    It takes the reader's mutex, and looks whether the file changed. A new
    binding without it would be a silent data race on the handle, with the GIL
    released.
    """
    cpp_src = Path(__file__).resolve().parents[1] / "src" / "torchfits" / "cpp_src"
    table_bindings = (cpp_src / "table_bindings.cpp").read_text()
    methods = re.split(r"\[\]\(torchfits::TableReader& self", table_bindings)[1:]
    assert len(methods) >= 3, "no methods found -- have the bindings moved?"
    for method in methods:
        body = method[: method.index("\n        }")]
        assert "read_open(" in body or "run_io(" in body, body


def test_native_bswap_helpers_match_a_byte_wise_reference(tmp_path) -> None:
    """The SIMD helpers themselves, not just what a FITS read produces with them.

    The rest of this file checks byteswap *through the reader*, which means the
    tests only ever see whatever the vector loops happened to produce. These
    helpers had no direct test, and the real-observation suites cannot reach
    them: the unsigned fast paths in ``read_tensor_canonical`` are gated on
    ``!compressed``, while the CFHT corpus is Rice-compressed throughout. So
    neither the unit tests nor the real-data tests could tell a correct shuffle
    from a wrong one on an uncompressed unsigned frame -- and a wrong shuffle is
    silent, producing plausible pixels that are simply byte-reversed.

    A standalone C++ probe compares all five helpers against a byte-wise
    reference at element counts straddling every vector width and the scalar
    tail, and prints which SIMD branch was compiled in, because a branch that
    silently did nothing would still pass a comparison built from it.
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = os.path.join(repo_root, "tests", "cpp", "test_bswap_helpers.cpp")
    include = os.path.join(repo_root, "src", "torchfits", "cpp_src")
    executable = str(tmp_path / "test_bswap_helpers")
    # CXX may carry flags as well as a program name ("ccache c++", "c++ -pipe"),
    # so split it the way tests/test_security.py does for the same job: passing
    # the raw string as one argv element raises FileNotFoundError on a perfectly
    # ordinary value.
    compiler = shlex.split(os.environ.get("CXX", "c++"))

    subprocess.run(
        [
            *compiler,
            "-std=c++17",
            "-O2",
            "-I",
            include,
            source,
            "-o",
            executable,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        [executable], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, (
        f"a byteswap helper disagrees with the byte-wise reference:\n"
        f"{result.stdout}\n{result.stderr}"
    )
    assert "match the byte-wise reference" in result.stdout, result.stdout
    # Report which branch was exercised, so a run that silently fell through to
    # the scalar tail is visible in CI output rather than mistaken for coverage.
    print(result.stdout.splitlines()[0])


def test_native_bracket_detector_probe_runs(tmp_path: Path):
    """Compile and run the direct C++ detector regression in CI."""
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    repo_root = Path(__file__).resolve().parents[1]
    source = repo_root / "tests" / "cpp" / "test_bracket_detection.cpp"
    executable = tmp_path / "test_bracket_detection"
    subprocess.run(
        [
            *compiler,
            "-std=c++17",
            "-I",
            str(repo_root / "src" / "torchfits" / "cpp_src"),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        [str(executable)], check=True, capture_output=True, text=True
    )
    assert "all checks passed" in result.stdout


def test_file_size_limited_children_lift_the_limit_before_exit() -> None:
    """A child that lowers RLIMIT_FSIZE must raise it again at exit.

    An instrumented build (TORCHFITS_COVERAGE=ON) writes its .gcda files when
    the process exits; under a lowered limit they were cut short, and every
    later process then failed to merge into them ("Merge mismatch"), dropping
    the native coverage of table_ops.cpp, table_bindings.cpp, metadata_api.cpp
    and more to 0 %.
    """
    tests = Path(__file__).parent
    offenders = [
        path.name
        for path in sorted(tests.glob("test_*.py"))
        if path.name != Path(__file__).name
        and "RLIMIT_FSIZE, (" in (text := path.read_text(encoding="utf-8"))
        and not (
            "atexit.register" in text
            and "(resource.RLIM_INFINITY, resource.RLIM_INFINITY)" in text
        )
    ]
    assert offenders == []
