"""`scripts/check_wheel_contents.py` must accept a real wheel of every platform.

It tells extension modules from the libraries under them by their names and not
by their suffixes: a library ends in ``.so`` on Linux, like a module, and in
``.dylib`` on macOS. The tests build small wheels for each platform, so that
every platform is checked on every other one.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_wheel_contents.py"
sys.path.insert(0, str(ROOT / "scripts"))

from archive_safety import MAX_MEMBER_SIZE  # noqa: E402

# What `nanobind_add_module` + `install(TARGETS ...)` produce per platform.
# Linux is the one the contract got wrong.
LAYOUTS = {
    "linux-x86_64": (
        "_C.cpython-313-x86_64-linux-gnu.so",
        "_core.cpython-313-x86_64-linux-gnu.so",
        "libtorchfits_core.so",
        "librawlight_compat.so",
    ),
    "manylinux_2_28_aarch64": (
        "_C.cpython-313-aarch64-linux-gnu.so",
        "_core.cpython-313-aarch64-linux-gnu.so",
        "libtorchfits_core.so",
        "librawlight_compat.so",
    ),
    "macosx_14_0_arm64": (
        "_C.cpython-313-darwin.so",
        "_core.cpython-313-darwin.so",
        "libtorchfits_core.dylib",
        "librawlight_compat.dylib",
    ),
}


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_wheel_contents", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECKER = _load_checker()


def _pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', text, re.MULTILINE)
    assert match, "pyproject.toml must carry a literal project version"
    return match.group(1)


def _make_wheel(tmp_path: Path, tag: str, native: tuple[str, ...]) -> Path:
    """A wheel with every entry the contract requires, on a chosen platform.

    The payload is deliberately minimal: these tests are about which native
    entries are classified as modules and which as the library, so the rest of
    the contract is satisfied once and the platform is the only variable.
    """
    version = _pyproject_version()
    dist_info = f"torchfits-{version}.dist-info"
    entries: dict[str, str] = {
        "torchfits/__init__.py": "# torchfits\n",
        "torchfits/py.typed": "",
        # The three symbols STUB_REQUIRED_SYMBOLS names, so a stub that is
        # present and complete does not add a second failure to the report.
        "torchfits/_C.pyi": "class FITSFile: ...\nclass TableReader: ...\n"
        "def read_full(*args, **kwargs): ...\n",
        "torchfits/_core.pyi": "def read_header_dict(*args, **kwargs): ...\n",
        f"{dist_info}/METADATA": (
            "Metadata-Version: 2.4\n"
            "Name: torchfits\n"
            f"Version: {version}\n"
            "License-Expression: MIT\n"
        ),
        f"{dist_info}/WHEEL": "Wheel-Version: 1.0\n",
        f"{dist_info}/licenses/LICENSE": "MIT\n",
        **{
            f"{dist_info}/licenses/extern/licenses/{name}": f"{name}\n"
            for name in (
                "RAWLIGHT-LICENSES.txt",
                "NANOBIND-LICENSE.txt",
                "ROBIN-MAP-LICENSE.txt",
            )
        },
    }
    for name in native:
        # A name carrying a "/" is a full wheel path and is used verbatim, so a
        # test can place an artifact somewhere other than `torchfits/` (or at a
        # second path inside it) without reaching past this helper.
        entries[name if "/" in name else f"torchfits/{name}"] = ""

    wheel = tmp_path / f"torchfits-{version}-cp313-cp313-{tag}.whl"
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, payload in entries.items():
            zf.writestr(name, payload)
    return wheel


def _run(wheel: Path) -> tuple[int, str]:
    checker = CHECKER
    problems: list[str] = []
    original_fail = checker._fail

    def capture(found: list[str]) -> int:
        problems.extend(found)
        return original_fail(found)

    checker._fail = capture
    try:
        rc = checker.check(wheel)
    finally:
        checker._fail = original_fail
    return rc, "\n".join(problems)


@pytest.mark.parametrize("tag", sorted(LAYOUTS))
def test_a_complete_wheel_passes_on_every_platform(tmp_path: Path, tag: str) -> None:
    wheel = _make_wheel(tmp_path, tag, LAYOUTS[tag])

    rc, report = _run(wheel)

    assert rc == 0, f"{tag}: the contract rejected a complete wheel:\n{report}"


@pytest.mark.parametrize("tag", sorted(LAYOUTS))
@pytest.mark.parametrize("missing", CHECKER.LIBRARY_STEMS)
def test_a_wheel_without_one_of_the_libraries_is_rejected(
    tmp_path: Path, tag: str, missing: str
) -> None:
    """The modules load both libraries, and are of no use without them."""
    native = tuple(name for name in LAYOUTS[tag] if not name.startswith(missing))
    assert len(native) == 3

    rc, report = _run(_make_wheel(tmp_path, tag, native))

    assert rc != 0, f"{tag}: a wheel without {missing} was accepted"
    assert missing in report


@pytest.mark.parametrize("tag", sorted(LAYOUTS))
def test_a_native_artifact_outside_the_package_is_rejected(
    tmp_path: Path, tag: str
) -> None:
    """Native artifacts must all land inside `torchfits/`.

    `_C` resolves the core library through an rpath relative to the module
    (`@loader_path` / `$ORIGIN`), so a copy that landed at the wheel root -- an
    auditwheel-vendored library, a stray install rule -- would not be the one
    that gets loaded, and the mismatch would only surface as an undefined
    symbol in a user's environment.
    """
    c_module, core_module, *libraries = LAYOUTS[tag]
    wheel = _make_wheel(
        tmp_path,
        tag,
        (c_module, core_module, *libraries, f"lib/{libraries[0]}"),
    )

    rc, report = _run(wheel)

    assert rc != 0, f"{tag}: a native artifact outside torchfits/ was accepted"
    assert "must all live under torchfits/" in report


@pytest.mark.parametrize("tag", sorted(LAYOUTS))
def test_a_foreign_native_artifact_is_rejected(tmp_path: Path, tag: str) -> None:
    """A native artifact that is neither `_C`, `_core` nor the core library fails.

    It is a stale build output that rode along, and the wheel's only consumer
    of the native tree is `dlopen`, which picks by path -- so the contract has
    to refuse the wheel rather than let a stale copy shadow a fresh module.
    """
    c_module, core_module, *libraries = LAYOUTS[tag]
    stale = c_module.replace("_C.", "_stale.")
    wheel = _make_wheel(tmp_path, tag, (c_module, core_module, *libraries, stale))

    rc, report = _run(wheel)

    assert rc != 0, f"{tag}: a wheel carrying a foreign native artifact was accepted"
    assert "libtorchfits_core" in report, (
        f"{tag}: the rejection must be about the library set:\n{report}"
    )


@pytest.mark.parametrize("tag", sorted(LAYOUTS))
def test_a_module_installed_at_two_paths_is_rejected(tmp_path: Path, tag: str) -> None:
    """`len(modules) == 2` is not implied by the stem set; pin it directly.

    With the stem-based classifier, a second copy of `_core` under a different
    directory still yields the stem set `{_C, _core}`, so the set comparison
    alone passes. The count is what catches it, and it is the case a stray
    `LIBRARY_OUTPUT_DIRECTORY` or a duplicated install rule would produce.
    """
    c_module, core_module, *libraries = LAYOUTS[tag]
    wheel = _make_wheel(
        tmp_path,
        tag,
        (c_module, core_module, *libraries, f"nested/{core_module}"),
    )

    rc, report = _run(wheel)

    assert rc != 0, f"{tag}: a wheel with _core installed twice was accepted"
    assert "exactly two extension modules" in report, (
        f"{tag}: the rejection must be about the module count:\n{report}"
    )


@pytest.mark.parametrize("tag", sorted(LAYOUTS))
def test_two_copies_of_one_module_do_not_satisfy_the_stem_set(
    tmp_path: Path, tag: str
) -> None:
    """The stem-set comparison is not redundant with `len(modules) == 2`.

    Two copies of `_core` and no `_C` is two extension modules, so the count
    alone is satisfied; only the stem set says the wrong module is missing.
    This is the check that stops a *renamed* module from passing, which is
    what a classifier loosened to a substring or prefix match would produce.
    """
    _c_module, core_module, *libraries = LAYOUTS[tag]
    wheel = _make_wheel(
        tmp_path,
        tag,
        (core_module, *libraries, f"nested/{core_module}"),
    )

    rc, report = _run(wheel)

    assert rc != 0, f"{tag}: a wheel with only _core installed was accepted"
    assert "expected the _C and _core extension modules" in report, (
        f"{tag}: the rejection must name the missing module, not the count:\n{report}"
    )


@pytest.mark.parametrize("tag", sorted(LAYOUTS))
def test_a_wheel_missing_an_extension_module_is_rejected(
    tmp_path: Path, tag: str
) -> None:
    """Dropping either extension module must still fail.

    This is also what pins the stem set: a wheel without `_C` has exactly one
    extension module, and both the count and the `module_stems` comparison have
    to reject it.
    """
    c_module, core_module, *libraries = LAYOUTS[tag]
    for kept, dropped in ((core_module, c_module), (c_module, core_module)):
        wheel = _make_wheel(tmp_path, tag, (kept, *libraries))
        rc, report = _run(wheel)
        assert rc != 0, f"{tag}: a wheel missing {dropped.split('.')[0]} was accepted"
        assert "extension modules" in report


@pytest.mark.parametrize("tag", sorted(LAYOUTS))
def test_a_wheel_with_a_stale_second_core_library_is_rejected(
    tmp_path: Path, tag: str
) -> None:
    """A leftover library from an earlier build must not ride along.

    The changelog records the shape of this failure: a GPU build left the
    first build's `libtorchfits_core` in place, so the wheel carried two
    copies and dlopen picked one of them.
    """
    c_module, core_module, *libraries = LAYOUTS[tag]
    stale = libraries[0].replace("libtorchfits_core", "libtorchfits_core_stale")
    wheel = _make_wheel(tmp_path, tag, (c_module, core_module, *libraries, stale))

    rc, report = _run(wheel)

    assert rc != 0, f"{tag}: a wheel carrying two core libraries was accepted"
    assert "libtorchfits_core" in report


def test_oversized_member_is_rejected_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = tmp_path / "oversized.whl"
    wheel.write_bytes(b"fixture")

    class Archive:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def infolist(self):
            info = zipfile.ZipInfo("torchfits/payload")
            info.file_size = MAX_MEMBER_SIZE + 1
            info.compress_size = 1
            return [info]

        def read(self, *args):
            raise AssertionError("read must not be called")

    monkeypatch.setattr(CHECKER.zipfile, "ZipFile", lambda *args: Archive())
    rc, report = _run(wheel)
    assert rc == 1
    assert "uncompressed size" in report
