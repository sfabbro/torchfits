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

    An HDU has the number that it had at first. Changes by this process say where it is
    now (:meth:`move`).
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
        # Where each HDU is now, None if it is gone.
        self._places: list[int | None] = list(range(len(headers)))
        self._changes = 0  # by this process
        self._has_ended = False
        # Whether the file says the shapes of its images, and no longer the list.
        self.is_closed = False
        # Whether the file had not changed yet when it was opened for its data.
        self.has_first_version = True

    def get(self) -> Any:
        with self._lock:
            if self._handle is None:
                if self._has_ended:
                    raise RuntimeError("the list of HDUs is closed; open it again")
                self._handle = file = _native.FitsFile(self._path)
                if self._watch is not None:
                    version = self._watch.version
                    watch = Watch(self._path, file.version, version)
                    self._watch_of_handle = watch
                    self.has_first_version = not watch.has_changed()
            return self._handle

    def close(self) -> None:
        """What ends with the list: tables that somebody still has go on, as they open
        the file by its name."""
        self._has_ended = True
        with self._lock:
            self._close_handle()

    def follow(self) -> None:
        """Go on with the file as this process is about to change it, or has done so."""
        with self._lock:
            self.has_first_version = False
            self._watch = None
            self._changes += 1
            self._close_handle()

    def _close_handle(self) -> None:
        self.is_closed = True
        handle, self._handle = self._handle, None
        if handle is not None:
            handle.close()

    def move(self, to: Callable[[int], int | None]) -> None:
        """The HDUs have other places now: *to* gives the new one for the last one, or
        None. Nobody can change the file during this call (``no_change_of``)."""
        self._places = [None if at is None else to(at) for at in self._places]
        self.follow()

    def put(self, places: dict[int, int]) -> None:
        """This process has written these HDUs into the file again, at these places."""
        self._places = [places.get(at) for at in range(len(self._places))]
        self.follow()

    def place(self, hdu: int) -> int:
        """The number that this HDU has now."""
        found = self._places[hdu]
        if found is None:
            raise FileChangedError.for_path(
                self._path,
                f"this program has removed HDU {hdu} since the file was opened, or put "
                "another one in its place; open it again",
            )
        return found

    def read(self, hdu: int, work: Callable[[], _T], *, by_name: bool = True) -> _T:
        """What ``work()`` reads of an HDU, which belongs to the header in the list.

        It opens the file by its name, or reads the one that :meth:`get` gives. That can
        still be the one from the beginning if another file has the name now. It asks
        for the :meth:`place` each time, since this can call it more than once."""
        watch = self._watch if by_name else self._watch_of_handle
        if self._watch is None or watch is None:
            return self._read_after_our_change(work)
        if self._later:
            watch = self._later.get(hdu, watch)
        try:
            made = work()
        except Exception:
            if self._watch is not None and not watch.has_changed():
                raise
        else:
            if not watch.has_changed():
                return made
        return until_same(self._path, partial(self._read_again, hdu, work))

    def _have_we_changed_it(self) -> bool:
        """Whether this process has changed the file. If another thread is about to do
        it, this waits for the end."""
        from .._io_engine._file_ops import no_change_of

        if self._watch is None:
            return True
        with no_change_of(self._path):
            return self._watch is None

    def _read_after_our_change(self, work: Callable[[], _T]) -> _T:
        from .._io_engine._file_ops import no_change_of

        while True:
            with self._lock:
                changes = self._changes
            try:
                made = work()
            except Exception:
                with no_change_of(self._path), self._lock:
                    if changes == self._changes:
                        raise
                continue
            with no_change_of(self._path), self._lock:
                if changes == self._changes:
                    return made

    def _read_again(self, hdu: int, work: Callable[[], _T]) -> _T:
        if self._have_we_changed_it():
            return self._read_after_our_change(work)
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
                if self._have_we_changed_it():
                    return self._read_after_our_change(work)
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
