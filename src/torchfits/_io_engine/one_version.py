"""One answer from one version of a file.

Every call of the native library says what is in one version of a file, also while
another program writes another one over it. Two calls can still see two versions. What
takes more than one of them is made inside of a :class:`Watch`, and made again if the
file has changed meanwhile.

Torch-free: metadata-only commands use this too.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar
from weakref import WeakValueDictionary

from torchfits import _native

from .._errors import FileChangedError
from .caches import path_version

_T = TypeVar("_T")

# How long to try for a file that changes all the time, in seconds.
PATIENCE = 2.0
_TRIES_AT_ONCE = 3
# Two changes within one step of the clock can give a file the same version. A step is
# shorter than this, in nanoseconds, but on some file systems it is a second.
_STEP = 20_000_000
_SECOND = 1_000_000_000

# Sparse copies of remote files, which any reader may fill in at any time. They only get
# more complete by it.
_growing: set[str] = set()
_most_growing = 1000


def is_growing(path: str) -> None:
    """Say that changes of this file are no other versions of it."""
    global _most_growing
    _growing.add(path)
    if len(_growing) > _most_growing:
        for name in list(_growing):
            if not os.path.exists(name):
                _growing.discard(name)
        _most_growing = max(1000, 2 * len(_growing))


def has_gone(path: str) -> None:
    """Say that nobody reads this growing file any more."""
    _growing.discard(path)


class Changed(Exception):
    """A file is another version now than at the beginning of a :class:`Watch`."""


def version_of(path: str) -> Any:
    """The version of a file, which every change from now on gives another one. A new
    object for what is no local file, and None if there is no such file."""
    version = path_version(path)
    if type(version) is tuple:
        last = max(version[3], version[4])
        step = _STEP if last % _SECOND else _SECOND + _STEP
        if time.time_ns() - last < step:
            try:
                with _native.FitsFile(path) as file:
                    return file.version()
            except Exception:  # no FITS file, which its reader says better
                pass
    return version


def is_same(version: Any, other: Any) -> bool:
    """Whether two versions of a file have the same contents.

    The time of the last change of anything, which is the last number, does not count.
    An open file gets a new one when another file takes its name.
    """
    if version == other:
        return True
    if type(version) is not tuple or type(other) is not tuple:
        return False
    return bool(version[:4] == other[:4])


def require_open(path: str, version: Any) -> None:
    """Raise :class:`Changed` if the name leads to another file or version than the one
    that is open, for whoever has read something by the name too."""
    if path not in _growing and not is_same(version, path_version(path)):
        raise Changed(path)


class Watch:
    """Raise :class:`Changed` at the end if the file has changed meanwhile, also instead of
    another exception.

    ``look`` gives the version of a file that is open. Without it, this is about the file
    that the name leads to. ``version`` is the one that it has to have, if that is not the
    one that it has now.
    """

    __slots__ = ("_look", "_path", "_version")

    def __init__(
        self,
        path: str,
        look: Callable[[], Any] | None = None,
        version: Any = None,
    ) -> None:
        self._path = path
        self._look = look
        if version is None:
            version = version_of(path) if look is None else look()
        # There is nothing to compare for a remote file, or for one in memory.
        is_file = type(version) is tuple or look is None and version is None
        self._version = version if is_file and path not in _growing else Ellipsis

    def __enter__(self) -> Watch:
        return self

    @property
    def version(self) -> Any:
        """The version at the beginning, or Ellipsis if nobody has to know it."""
        return self._version

    def has_changed(self) -> bool:
        """Whether the file has changed so far."""
        version = self._version
        if version is Ellipsis:
            return False
        look = self._look
        now = path_version(self._path) if look is None else look()
        return now != version and not is_same(now, version)

    def check(self) -> None:
        """Raise it if the file has changed so far."""
        if self.has_changed():
            raise Changed(self._path)

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        if (kind is None or issubclass(kind, Exception)) and self.has_changed():
            raise Changed(self._path) from error


def until_same(path: str, work: Callable[[], _T]) -> _T:
    """What ``work`` gives as soon as it does not raise :class:`Changed`."""
    try:
        return work()
    except Changed:
        pass
    begin = time.monotonic()
    tries = 1
    # Mostly the file has changed only once. Otherwise, threads of this process have to
    # wait before they change it again.
    wait: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    while True:
        try:
            with wait:
                return work()
        except Changed as changed:
            tries += 1
            spent = time.monotonic() - begin
            if spent >= PATIENCE:
                raise FileChangedError.for_path(
                    path,
                    "another program changes the file all the time, so nobody can say "
                    "what is in it",
                ) from changed.__cause__
        if tries >= _TRIES_AT_ONCE:
            from ._file_ops import no_change_of

            wait = no_change_of(path)
            # Any time, so that this does not go in step with the other program.
            time.sleep(time.monotonic_ns() % 1009 / 1009 * min(spent / 4, 0.05))


def read_together(paths: Sequence[str], work: Callable[[], _T]) -> _T | None:
    """``work()``, which reads these files with several calls. None if one of them has
    changed meanwhile, for whoever can read them one by one."""
    if not all(type(path) is str for path in paths):
        return None
    versions = [version_of(path) for path in paths]
    made = work()
    return made if all(map(is_same, versions, map(path_version, paths))) else None


def of_one_version(path: str, work: Callable[..., _T], *args: Any) -> _T:
    """``work(*args)``, which reads this file with several calls, from one version of it."""

    def once() -> _T:
        with Watch(path):
            return work(*args)

    return until_same(path, once)


class _Scanned:
    """The version of a file from which this process reads a table in parts."""

    __slots__ = ("__weakref__", "version")

    def __init__(self, version: Any) -> None:
        self.version = version


# By device and inode, for as long as somebody reads such a table.
_scanned: WeakValueDictionary[Any, _Scanned] = WeakValueDictionary()


class ScanWatch(Watch):
    """A watch over a table that somebody reads in parts, for each part.

    This process may change the file meanwhile, as long as each row keeps its number:
    the parts that come later have the new values then.
    """

    __slots__ = ("_scanned",)

    def __init__(self, path: str, look: Callable[[], Any]) -> None:
        super().__init__(path, look)
        version = self._version
        if version is Ellipsis:
            return
        scanned = _scanned.get(version[:2])
        if scanned is None or not is_same(scanned.version, version):
            scanned = _scanned[version[:2]] = _Scanned(version)
        self._scanned = scanned

    @property
    def version(self) -> Any:
        """The version that the next part has to be of, or None if any will do."""
        return None if self._version is Ellipsis else self._scanned.version

    def follow(self, look: Callable[[], Any] | None) -> None:
        """Watch the file as it was opened once more, or none until then. The next part
        has to be of the same version anyway."""
        self._look = look

    def has_changed(self) -> bool:
        if self._version is Ellipsis:
            return False
        scanned = self._scanned
        look: Any = self._look
        now = look()
        if now == scanned.version or is_same(now, scanned.version):
            return False
        from ._file_ops import no_change_of

        # Another thread could be about to change it, and has not said so yet.
        with no_change_of(self._path):
            return not is_same(look(), scanned.version)


def before_own_change(path: str) -> Any:
    """What :func:`after_own_change` needs, None if nobody reads a table in parts."""
    return path_version(path) if _scanned else None


def after_own_change(path: str, before: Any, *, moves_rows: bool) -> None:
    """Let the scans of a file go on after a change by this process, or end them if the
    rows have other numbers now."""
    scanned = _scanned.get(before[:2]) if type(before) is tuple else None
    if scanned is None:
        return
    now = path_version(path)
    if type(now) is not tuple or now[:2] != before[:2]:
        return  # another file has the name, and those who read the old one keep it
    if moves_rows:
        scanned.version = ()  # which no file has
    elif is_same(scanned.version, before):
        scanned.version = now
