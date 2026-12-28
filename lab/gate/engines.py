"""An engine as the gate sees it: a copy of its sources and packages, checked, hashed and built."""

import functools
import hashlib
import importlib.metadata
import importlib.util
import os
import re
import shutil
import signal
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from gate import ledger, machine, sandbox
from gate.sandbox import MB, Ended

BUILDING = 300  # seconds for a build, or for the preparation of a file
SOURCE = MB  # bytes in all sources of an engine


class Rejected(Exception):
    """The engine is wrong or breaks a rule. The message says how, in words that its author can act on."""

    def __init__(self, reason, problem=None):
        super().__init__(f'{reason}, in "{problem[0]}"' if problem else reason)
        self.reason, self.problem = reason, problem
        self.engine = self.how = None  # who it was, and how the problem was put
        self.old = None  # the name of the problem in the ledger, when it comes from there


class NotJudged(Exception):
    """There is no verdict, for a reason that lies in the machine or in the gate."""


@dataclass(eq=False)
class Engine:
    """An engine: a private copy of its sources, and what was made from them."""

    about: dict  # engine.toml
    source: str  # the hash of all sources
    folder: Path  # the copy of the sources
    work: Path  # where everything else goes
    kept: tuple = ()  # copies of the packages that have no version: (name, place)
    sidecars: dict = field(default_factory=dict)  # what `prepare` wrote for each image
    prepared: float = 0.0  # the seconds that it took for all of them

    @property
    def operation(self):
        return self.about["operation"]

    @property
    def packages(self):
        """What a reader works with that is not among its sources: {package: version}."""
        return {name: _version(name, self.kept) for name in self.about["packages"]}

    @property
    def identity(self):
        """What a verdict says about an engine, and all that it takes to judge it again."""
        about = {name: self.about[name] for name in ("name", "operation", "language")}
        return {**about, "source": self.source, "packages": self.packages}


WORD, PLAIN = r"[A-Za-z_]\w{0,99}", r"[^\0]{1,4000}"  # what the fields of engine.toml can hold
FIELDS = {
    "operation": "rice_cells|to_float32|hcompress_boxes|image_cutouts",
    "name": r"[a-z0-9][a-z0-9._-]{0,60}",
    "about": PLAIN,
    "language": r"[\w .+#-]{1,60}",
}
KERNEL_FIELDS = {"symbol": WORD, "build": PLAIN, "checked": PLAIN}
READER_FIELDS = {"module": r"\w[\w.-]{0,99}"}


def read_sources(place, work):
    """Copy the sources of an engine, so that nobody can change them any more. Returns the copy and its hash.

    `place` is the folder of the engine, or one of several .toml files in it, which becomes the engine.toml of the copy.
    """
    folder, about = (place, place / "engine.toml") if place.is_dir() else (place.parent, place)
    copy, digest, total = work / "source", hashlib.sha256(), 0
    copy.mkdir(parents=True)
    files = {path.relative_to(folder): path for path in folder.rglob("*")}
    files = {name: path for name, path in files.items() if name.suffix != ".toml" or len(name.parts) > 1}
    if about.exists():
        files[Path("engine.toml")] = about
    for name, path in sorted(files.items()):
        if any(part.startswith((".", "__pycache__")) or part.endswith((".so", ".o")) for part in name.parts):
            continue  # what git ignores
        if not re.fullmatch(r"[\w .+/-]+", str(name), re.ASCII):
            raise Rejected(f"{str(name)!r} is an unusual name for a file")
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise Rejected(f"{name} is neither a file nor a folder")
        total += 1000 if path.is_dir() else 1000 + path.stat().st_size
        if total > SOURCE:
            raise Rejected(f"its sources take more than {SOURCE:,} bytes, where each file counts 1,000 more")
        if path.is_dir():
            (copy / name).mkdir()
            continue
        content = path.read_bytes()
        try:
            content.decode()
        except UnicodeDecodeError:
            raise Rejected(f"{name} is not text, and an engine consists of sources only") from None
        digest.update(f"{name}\0{len(content)}\0".encode() + content)
        (copy / name).write_bytes(content)
    return copy, digest.hexdigest()


def read_engine(folder, work):
    """Copy an engine, and check its engine.toml."""
    copy, source = read_sources(Path(folder), work)
    try:
        about = tomllib.loads((copy / "engine.toml").read_text())
    except FileNotFoundError:
        raise Rejected("it has no engine.toml") from None
    except tomllib.TOMLDecodeError as error:
        raise Rejected(f"engine.toml cannot be read: {error}") from None
    is_reader = about.get("operation") == "image_cutouts"
    fields = {**FIELDS, **(READER_FIELDS if is_reader else KERNEL_FIELDS)}
    for name, pattern in fields.items():
        if not isinstance(about.get(name), str) or not re.fullmatch(pattern, about[name], re.ASCII):
            raise Rejected(f"the field `{name}` in engine.toml is missing, or is not a string like {pattern}")
    for name in ("needs", "packages") if is_reader else ("needs",):
        words = about.get(name)
        if not isinstance(words, list) or not all(re.fullmatch(WORD, str(word), re.ASCII) for word in words):
            raise Rejected(f"engine.toml needs a list `{name}`, which can be empty")
    if is_reader and about["module"] not in os.listdir(copy):
        raise Rejected(f"there is no {about['module']}, which engine.toml names as the module")
    about["packages"] = about["packages"] if is_reader else []
    lacks = [str(flag) for flag in about["needs"] if flag not in machine.processor()["flags"]]
    if lacks:
        raise NotJudged(f"{about['name']} needs {', '.join(lacks)}, which this processor does not have")
    return Engine(about, source, copy, work)


def find_engine(which, work, home):
    """An engine from its folder, or from the ledger when `which` is what a verdict says about it."""
    if isinstance(which, dict):
        return _recall_engine(which, work, home)
    engine = read_engine(which, work)
    engine.kept = _copy_packages(engine.about["packages"], work)
    return engine


def _recall_engine(identity, work, home):
    """Copy an engine out of the ledger, with the packages that it had."""
    engine = read_engine(ledger.source(identity["source"], home), work)
    if engine.source != identity["source"]:
        raise NotJudged(f"somebody has changed the sources of {identity['name']} in the ledger")
    kept = []
    for name, version in identity["packages"].items():
        if version.startswith("files "):
            (place,) = ledger.source(version.removeprefix("files "), home).iterdir()
            if version != f"files {hash_of(place)}":
                raise NotJudged(f"somebody has changed the package {name} in the ledger")
            kept.append((name, place))
    engine.kept = tuple(kept)
    return engine


def build(engine, command="build"):
    """Build the library of a kernel in the sandbox. Returns its hash."""
    line = engine.about[command].replace("{include}", "/include").replace("{out}", sandbox.OUTPUT)
    shown, library = {"/engine": engine.folder, "/include": sandbox.INCLUDE}, engine.work / f"{command}.so"
    try:
        code, printed, _ = sandbox.run(["/bin/sh", "-ec", line], shown, library, seconds=BUILDING, folder="/engine")
    except Ended as end:
        raise Rejected(f"the command `{command}` {end}") from None
    if code == 128 + signal.SIGSYS:
        raise Rejected(f"the command `{command}` tried to open a network connection")
    check_start(printed)
    if code == 127:
        raise NotJudged(f"the command `{command}` needs a program that is not here: {printed}")
    if code or not library.stat().st_size:
        raise Rejected(f"the command `{command}` failed with exit code {code}: {printed or 'it left no library'}")
    if command == "checked" and b"__asan_init" not in library.read_bytes():
        raise Rejected("the command `checked` builds no memory checker into the library, as -fsanitize=address does")
    library.chmod(0o644)
    return hashlib.sha256(library.read_bytes()).hexdigest()


def check_start(printed):
    """harness.c says its name when it cannot start a program. That is not the fault of the program, but for example of
    another gate, whose engine has all the threads that sandboxes can have together.
    """
    if printed.startswith("harness: "):
        raise NotJudged(f"the sandbox cannot start a program now: {printed}")


# ---- the packages of a reader ----------------------------------------------------------------------------------------


@functools.cache
def files_of(names, kept=()):
    """The packages that a reader imports, with everything that they depend on: {place in the sandbox: path here}.
    Those that were `kept` in the ledger come from there.
    """
    shown, owners, todo, seen = {}, importlib.metadata.packages_distributions(), [], set()
    for name in ("numpy", *names):
        todo += owners.get(name, [])
        place = dict(kept).get(name) or _place_of(name)
        shown[f"/site/{place.name}"] = place
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            package = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue  # a dependency for other machines
        for top in {file.parts[0] for file in package.files or () if file.parts[0] != ".."}:
            shown[f"/site/{top}"] = package.locate_file(top)
        todo += [re.match(r"[\w.-]+", need)[0] for need in package.requires or () if "extra ==" not in need]
    return shown


def _place_of(name):
    """The folder of a package, or the file of a module."""
    found = importlib.util.find_spec(name)
    if not found:
        raise NotJudged(f"the package {name} is not installed here")
    return Path(found.submodule_search_locations[0] if found.submodule_search_locations else found.origin)


def _version(name, kept=()):
    """The version of a package, and a hash of all files that a reader sees with it, because they can change without a
    new version. A package that has none is among those `kept`, and has only the hash of its own files.
    """
    if name in dict(kept):
        return f"files {hash_of(dict(kept)[name])}"
    shown = "".join(f"{at} {hash_of(Path(source))}\n" for at, source in sorted(files_of((name,)).items()))
    return f"{_installed_version(name)}, files {hashlib.sha256(shown.encode()).hexdigest()}"


def _installed_version(name):
    """The version of an installed package, or None, as for torchfits in its repository."""
    place = _place_of(name)
    for owner in importlib.metadata.packages_distributions().get(name, ()):
        package = importlib.metadata.distribution(owner)
        if place.is_relative_to(package.locate_file("")) and package.files:
            return package.version
    return None


def _copy_packages(names, work):
    """Copy the packages that have no version: ((name, place), ...). Somebody may work on them during the verdict, and
    nobody could find them again, so the ledger keeps them.
    """
    kept = []
    for name in names:
        if _installed_version(name) is None:
            place, copy = _place_of(name), work / "packages" / name / _place_of(name).name
            if place.is_dir():
                shutil.copytree(place, copy, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                copy.parent.mkdir(parents=True)
                shutil.copyfile(place, copy)
            kept.append((name, copy))
    return tuple(kept)


@functools.cache
def hash_of(place):
    """The hash of a file, or of everything in a folder."""
    digest, files = hashlib.sha256(), [place]
    if place.is_dir():
        files = sorted(p for p in place.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for file in files:
        digest.update(f"{file.relative_to(place.parent)}\0{file.stat().st_size}\0".encode())
        with open(file, "rb") as content:
            while part := content.read(MB):
                digest.update(part)
    return digest.hexdigest()
