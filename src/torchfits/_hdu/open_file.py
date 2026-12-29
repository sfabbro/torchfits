"""The file that the HDUs of a list have in common."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, TypeVar

from torchfits import _native

from .._core_api import read_headers
from .._errors import FileChangedError, FITSFileNotFoundError
from .._io_engine.one_version import Watch, until_same

_T = TypeVar("_T")


class OpenFile:
    """The file of an HDUList, opened when somebody first asks for data.

    The list has the headers from the beginning, and reads the data of an HDU later. They
    belong together only as long as no other program gives the HDU another header, so
    this looks at the file after each read.
    """

    def __init__(self, path: str, watch: Watch, headers: Sequence[Any]) -> None:
        self._path = path
        self._handle: Any = None
        self._lock = threading.Lock()
        self._watch_of_handle: Watch | None = None
        # None once this process has changed the file. Who does that knows it.
        self._watch: Watch | None = watch
        # By HDU, for those that still had their header after a change.
        self._later: dict[int, Watch] = {}
        # The cards as they are in the file, whatever somebody does to the headers.
        self._cards = [header._cards for header in headers]
        self.is_closed = False
        # Whether the file had not changed yet when it was opened for its data.
        self.has_first_version = True

    def get(self) -> Any:
        with self._lock:
            if self._handle is None:
                self._handle = file = _native.FitsFile(self._path)
                if self._watch is not None:
                    version = self._watch.version
                    watch = Watch(self._path, file.version, version)
                    self._watch_of_handle = watch
                    self.has_first_version = not watch.has_changed()
            return self._handle

    def close(self) -> None:
        self.is_closed = True
        self._watch = None
        with self._lock:
            handle, self._handle = self._handle, None
        if handle is not None:
            handle.close()

    def read(self, hdu: int, work: Callable[[], _T], *, by_name: bool = True) -> _T:
        """What ``work()`` reads of an HDU, which belongs to the header in the list.

        It opens the file by its name, or reads the one that :meth:`get` gives. That can
        still be the one from the beginning if another file has the name now."""
        watch = self._watch if by_name else self._watch_of_handle
        if self._watch is None or watch is None:
            return work()
        if self._later:
            watch = self._later.get(hdu, watch)
        try:
            made = work()
        except Exception:
            if not watch.has_changed():
                raise
        else:
            if not watch.has_changed():
                return made
        return until_same(self._path, partial(self._read_again, hdu, work))

    def _read_again(self, hdu: int, work: Callable[[], _T]) -> _T:
        watch = Watch(self._path)
        with watch:
            try:
                headers = read_headers(self._path)
            except RuntimeError as error:
                if "(os error 2)" not in str(error):
                    raise
                raise FITSFileNotFoundError(
                    f"{self._path} is gone since it was opened; open it again"
                ) from error
            if hdu >= len(headers) or headers[hdu][1]._cards != self._cards[hdu]:
                raise FileChangedError.for_path(
                    self._path,
                    f"another program has changed the header of HDU {hdu} since the "
                    "file was opened; open it again",
                )
            made = work()
        self._later[hdu] = watch
        return made


def read_of(
    file: OpenFile | None, hdu: int, work: Callable[[], _T], *, by_name: bool = True
) -> _T:
    """:meth:`OpenFile.read`, or just ``work()`` without such a file."""
    return work() if file is None else file.read(hdu, work, by_name=by_name)
