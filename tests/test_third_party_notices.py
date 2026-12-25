"""Third-party code in the wheels, and the notices that must ship with it.

torchfits is MIT. Its wheels also carry other people's code, and each of those
licences asks for its notice to travel with binaries: rawlight with its crates
and Rust's standard library in ``librawlight_compat``, and nanobind
(BSD-3-Clause) with its robin-map (MIT), compiled statically into ``_C`` and
``_core``.
"""

from __future__ import annotations

import re
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_wheel_contents  # noqa: E402
import rust_licences  # noqa: E402
import validate_release_sdist  # noqa: E402

# Every licence file the wheels ship, with a line its text must contain.
NOTICES = {
    "LICENSE": "MIT License",
    "extern/licenses/RAWLIGHT-LICENSES.txt": "Julian R Seward",
    "extern/licenses/NANOBIND-LICENSE.txt": "Wenzel Jakob",
    "extern/licenses/ROBIN-MAP-LICENSE.txt": "Thibaut Goetghebuer-Planchon",
}


def test_every_bundled_component_ships_its_notice() -> None:
    """pyproject, the wheel and sdist checks, and conda name the same notices."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert sorted(project["project"]["license-files"]) == sorted(NOTICES)
    for name, holder in NOTICES.items():
        text = (ROOT / name).read_text(encoding="utf-8")
        assert holder in text, f"{name} lost its notice ({holder!r})"
        assert Path(name).name in check_wheel_contents.REQUIRED_LICENCE_SUFFIXES
        assert name in validate_release_sdist.REQUIRED

    recipe = (ROOT / "packaging" / "conda" / "recipe.yaml").read_text(encoding="utf-8")
    listed = []
    for line in recipe.split("license_file:", 1)[1].splitlines()[1:]:
        item = re.match(r"^\s+- (\S+)$", line)
        if not item:
            break
        listed.append(item.group(1))
    assert sorted(listed) == sorted(NOTICES)


def test_the_notices_of_rawlight_are_those_of_its_crates() -> None:
    if shutil.which("cargo") is None or not rust_licences.RAWLIGHT.is_dir():
        pytest.skip("needs cargo and the source of rawlight")
    written = rust_licences.NOTICES.read_text(encoding="utf-8")
    assert written == rust_licences.notices(), "run python scripts/rust_licences.py"


def test_a_crate_without_a_licence_that_can_ship_is_an_error(tmp_path: Path) -> None:
    crate = {
        "name": "x",
        "version": "1.0.0",
        "license": "MIT OR GPL-3.0",
        "source": "registry",
        "manifest_path": str(tmp_path / "Cargo.toml"),
    }
    with pytest.raises(SystemExit, match="x 1.0.0 has no licence"):
        rust_licences.licence(crate)  # the text is missing
    (tmp_path / "LICENSE-MIT").write_text("words\n")
    assert rust_licences.licence(crate) == ("MIT", "words")
    with pytest.raises(SystemExit, match="GPL-3.0"):
        rust_licences.licence(crate | {"license": "GPL-3.0"})
