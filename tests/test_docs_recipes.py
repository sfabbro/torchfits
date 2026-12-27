"""Run the code blocks of the tour-style docs pages, in order, as one script.

`tests/test_docs_integrity.py` parses CLI commands and checks names, and
`tests/test_docs_snippets.py` runs one multi-worker loader snippet. The
cookbook and the performance guide are different: every block on them is
meant to be pasted and run, top to bottom, so they are executed here the same
way a reader would -- one Python process per page, in a fresh directory, the
blocks in page order sharing state. The cookbook carries the astropy and
fitsio comparisons in content tabs, one tab per library; tab bodies are
indented fences and run in page order like any other block.

Rules for a page listed in ``PAGES``:

* A ``python`` block runs as written. A block that imports a comparator
  (``astropy``, ``fitsio``, ``pandas``) only runs where that package is installed (the
  torchfits-harness environment); everywhere else it is compiled, so a typo
  still fails. Comparator blocks must not define names later blocks use,
  and must not change a file a later block asserts on (write a copy).
* A ``bash`` block runs line by line through the shell (``#`` comments and
  blank lines skipped); a line whose command is not on ``PATH`` (``fpack``,
  ``stilts``, ...) is skipped the same way.
* ``<!-- recipe: compile-only -->`` on the line before a block compiles it
  without running it (a block that needs the network or a GPU).
* ``text`` / ``console`` blocks are output and are not run.

The page body is kept in ``page_body.py`` and run from ``page.py`` only in
the main process: where DataLoader workers start with ``spawn`` (macOS),
they re-import the main module as ``__mp_main__``, and re-running every
block of the page there (writes, appends, asserts on row counts) is not what
a reader's one-block script would do.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

PAGES = [
    "quickstart.md",
    "performance.md",
    "cookbook.md",
]

COMPARATORS = ("astropy", "fitsio", "pandas")
# The `torchfits` console script lives next to this interpreter.
_PATH = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])

_FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```(?P<lang>[\w-]*)[^\n]*\n(?P<body>.*?)^(?P=indent)```[ \t]*$",
    re.S | re.M,
)
_COMPILE_ONLY = "<!-- recipe: compile-only -->"


def _blocks(page: str) -> list[tuple[int, str, str, bool]]:
    """(line, lang, dedented body, compile_only) for each fence of a page."""
    text = (DOCS / page).read_text(encoding="utf-8")
    out = []
    for match in _FENCE.finditer(text):
        lang = match.group("lang").lower()
        line = text.count("\n", 0, match.start()) + 1
        before = text[: match.start()].rstrip().rsplit("\n", 1)[-1].strip()
        body = textwrap.dedent(match.group("body"))
        out.append((line, lang, body, before == _COMPILE_ONLY))
    return out


def _imports(body: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(body)):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _script(page: str) -> tuple[str, int]:
    """The page as one Python script, and how many blocks it runs."""
    parts = [
        "import os, shlex, subprocess, sys",
        "def _sh(line):",
        "    print('$', line, flush=True)",
        "    subprocess.run(line, shell=True, check=True)",
    ]
    ran = 0
    for line, lang, body, compile_only in _blocks(page):
        where = f"docs/{page}:{line}"
        if lang in ("python", "py"):
            try:
                compile(body, where, "exec")
            except SyntaxError as exc:
                raise AssertionError(f"{where}: block does not compile: {exc}")
            comparators = _imports(body) & set(COMPARATORS)
            if compile_only or any(not _installed(m) for m in comparators):
                continue
            parts.append(f"# --- {where}")
            parts.append(body)
            ran += 1
        elif lang in ("bash", "sh", "shell"):
            if compile_only:
                continue
            for raw in body.splitlines():
                cmd = raw.strip()
                if not cmd or cmd.startswith("#"):
                    continue
                first = shlex.split(cmd, comments=True)[0]
                if "=" not in first and shutil.which(first, path=_PATH) is None:
                    # A comparator tool (fpack, stilts, ...) may be missing;
                    # torchfits itself never may.
                    assert first != "torchfits", "the torchfits CLI is not on PATH"
                    continue
                parts.append(f"# --- {where}")
                parts.append(f"_sh({cmd!r})")
                ran += 1
    return "\n".join(parts) + "\n", ran


def test_pages_are_listed_in_the_nav() -> None:
    nav = (ROOT / "zensical.toml").read_text(encoding="utf-8")
    missing = [page for page in PAGES if f'"{page}"' not in nav]
    assert not missing, f"recipe pages not in zensical.toml nav: {missing}"


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_top_to_bottom(page: str, tmp_path: Path) -> None:
    script, ran = _script(page)
    assert ran >= 3, f"docs/{page}: only {ran} runnable blocks; extraction broke?"
    body = tmp_path / "page_body.py"
    body.write_text(script, encoding="utf-8")
    path = tmp_path / "page.py"
    path.write_text(
        'if __name__ != "__mp_main__":  # not again in spawned DataLoader workers\n'
        f"    _src = open({str(body)!r}, encoding='utf-8').read()\n"
        f"    exec(compile(_src, {str(body)!r}, 'exec'), globals())\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PATH"] = _PATH
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    work = tmp_path / "work"
    work.mkdir()
    result = subprocess.run(
        [sys.executable, str(path)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if result.returncode != 0:
        numbered = "\n".join(
            f"{i:4d}  {line}" for i, line in enumerate(script.splitlines(), 1)
        )
        pytest.fail(
            f"docs/{page} does not run as written (exit {result.returncode}).\n"
            f"--- stderr ---\n{result.stderr[-6000:]}\n"
            f"--- stdout ---\n{result.stdout[-3000:]}\n"
            f"--- script ---\n{numbered}"
        )


def test_cookbook_carries_every_comparator_recipe() -> None:
    """The astropy and fitsio recipes live in the cookbook's tabs, one per task.

    The migration guides only describe what changes besides the calls; the
    side-by-side code moved here. Losing a tab would silently stop running
    that comparison in the torchfits-harness environment.
    """
    counts = dict.fromkeys(COMPARATORS, 0)
    for _line, lang, body, _compile_only in _blocks("cookbook.md"):
        if lang in ("python", "py"):
            for module in _imports(body) & set(COMPARATORS):
                counts[module] += 1
    assert counts["astropy"] >= 11, counts
    assert counts["fitsio"] >= 11, counts
