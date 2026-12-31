"""The file that the HDUs of a list have in common."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, TypeVar

from torchfits import _native

from .._core_api import read_headers
from .._errors import FileChangedError, FITSFileNotFoundError
from .._io_engine.caches import _register_open_file, path_version
from .._io_engine.one_version import Watch, is_same, until_same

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
        # None while this process changes the file.
        self._watch: Watch | None = watch
        # Whether the cards are not those from before a change by this process.
        self._has_looked = True
        # By HDU, for those that still had their header after a change.
        self._later: dict[int, Watch] = {}
        # The cards as they are in the file, whatever somebody does to the headers.
        self._cards = [header._cards for header in headers]
        self._count = len(headers)  # of the HDUs in the file
        # Where each HDU is now, None if it is gone.
        self._places: list[int | None] = list(range(len(headers)))
        # HDUs that another program had changed when this one began to change the file.
        self._foreign: set[int] = set()
        self._changes = 0  # by this process
        self._has_ended = False
        # Whether the file says the shapes of its images, and no longer the list.
        self.is_closed = False
        # Whether the file had not changed yet when it was opened for its data.
        self.has_first_version = True

    def __getstate__(self) -> dict[str, Any]:
        """For another process: it opens the file for itself, and still knows which
        version belongs to the headers. Nobody will tell it when a change by this
        process is over, so this waits for the end."""
        state = self._for_a_copy()
        if state["_watch"] is None:
            state["_foreign"].update(range(len(state["_cards"])))
        return state

    def _for_a_copy(self) -> dict[str, Any]:
        from .._io_engine._file_ops import is_changing, no_change_of

        with no_change_of(self._path):
            if self._watch is None and not is_changing(self._path):
                try:
                    until_same(self._path, self._begin_again)
                except Exception:
                    pass  # it is gone, or changes all the time
            with self._lock:
                return {
                    **self.__dict__,
                    "_lock": None,
                    "_handle": None,
                    "_watch_of_handle": None,
                    # Other threads may read while somebody goes through these.
                    "_later": dict(self._later),
                    "_cards": list(self._cards),
                    "_places": list(self._places),
                    "_foreign": set(self._foreign),
                }

    def __setstate__(self, state: dict[str, Any]) -> None:
        from .._io_engine._file_ops import no_change_of

        self.__dict__.update(state)
        self._lock = threading.Lock()
        # In the middle of a change, it would hear of the end and not of the beginning.
        with no_change_of(self._path):
            _register_open_file(self._path, self)

    def __copy__(self) -> OpenFile:
        """One that follows the changes of this process from the same moment on."""
        from .._io_engine._file_ops import no_change_of

        with no_change_of(self._path):
            made = type(self).__new__(type(self))
            made.__setstate__(self._for_a_copy())
            return made

    def __deepcopy__(self, memo: Any) -> OpenFile:
        return self.__copy__()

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
                    if watch.has_changed():
                        self.has_first_version = False
            return self._handle

    def close(self) -> None:
        """What ends with the list: tables that somebody still has go on, as they open
        the file by its name."""
        self._has_ended = True
        with self._lock:
            self._close_handle()

    def follow(self) -> None:
        """Go on with the file as this process is about to change it, or has done so.

        This comes before any change of the places. A thread that reads would find an HDU
        at its new place in the old file otherwise, and nothing would tell it so."""
        with self._lock:
            self.has_first_version = False
            self._watch = self._watch_of_handle = None
            self._has_looked = False
            self._changes += 1
            self._close_handle()

    def before_our_change(self) -> None:
        """Look for the last time whether another program has changed the file. After
        the change of this process, nobody could tell."""
        with self._lock:
            if self._watch is not None and self._watch.has_changed():
                self._look_for_foreign(self._headers_now())

    def _look_for_foreign(self, headers: Sequence[Any]) -> None:
        known = range(len(self._cards))
        self._foreign.update(hdu for hdu in known if not self._is_in(headers, hdu))

    def _headers_now(self) -> Sequence[Any]:
        try:
            return read_headers(self._path)
        except Exception:
            return ()  # so no HDU is as it was

    def in_child(self) -> None:
        """After a fork: a thread of the parent may have had the lock, and it may have
        been about to change the file. This process never hears of the end."""
        self._lock = threading.Lock()
        if self._watch is None:
            self._foreign.update(range(len(self._cards)))

    def after_our_change(self) -> None:
        """The change is over. From now on, the file has to stay as it is now."""
        try:
            self._begin_again()
        except Exception:
            pass  # it is gone, or changes again: whoever reads it hears of that
        finally:
            self._has_looked = True

    def _begin_again(self) -> None:
        with self._lock:
            if self._watch is not None:
                return  # nothing has changed
            with Watch(self._path) as watch:
                headers = self._headers()
                if self._has_looked:  # so another program was here since then
                    self._look_for_foreign(headers)
                for hdu, place in enumerate(self._places):
                    if place is not None and hdu not in self._foreign:
                        if place < len(headers):
                            self._cards[hdu] = headers[place][1]._cards
                self._count = len(headers)
                self._has_looked = True
            self._later.clear()
            self._watch = watch

    def _headers(self) -> Sequence[Any]:
        try:
            return read_headers(self._path)
        except RuntimeError as error:
            if "(os error 2)" not in str(error):
                raise
            raise FITSFileNotFoundError(
                f"{self._path} is gone since it was opened; open it again"
            ) from error

    def _is_in(self, headers: Sequence[Any], hdu: int) -> bool:
        """Whether an HDU is still at its place with the same header."""
        place = self._places[hdu]
        if place is None:
            return True  # which the user hears from place()
        cards = self._cards[hdu]
        if place >= len(headers) or headers[place][1]._cards != cards:
            return False
        # With one HDU more or less, several with the same header can have other places.
        return len(headers) == self._count or (
            sum(header._cards == cards for _, header, *_ in headers) == 1
        )

    def _let_go_of_another_file(self) -> None:
        """Close the file if its name leads to another one now, where an HDU can have
        another place."""
        with self._lock:
            file, version = self._handle, path_version(self._path)
            if file is None or type(version) is not tuple:
                return
            if not is_same(file.version(), version):
                self.has_first_version = False
                self._close_handle()
            elif self._watch_of_handle is None and self._watch is not None:
                # Opened during a change.
                known = self._watch.version
                self._watch_of_handle = Watch(self._path, file.version, known)

    def _close_handle(self) -> None:
        self.is_closed = True
        handle, self._handle = self._handle, None
        if handle is not None:
            handle.close()

    def move(self, to: Callable[[int], int | None]) -> None:
        """The HDUs have other places now: *to* gives the new one for the last one, or
        None. Nobody can change the file during this call (``no_change_of``)."""
        self.follow()
        self._places = [None if at is None else to(at) for at in self._places]

    def put(self, places: dict[int, int]) -> None:
        """This process has written these HDUs into the file again, at these places."""
        self.follow()
        self._places = [places.get(at) for at in range(len(self._places))]
        self._foreign.difference_update(places)

    def put_as_it_was(self, places: list[int | None]) -> None:
        """This process has written HDUs of another list into the file, and those of this
        one have these places now, as far as they still have the same header."""
        self.follow()
        headers = self._headers_now()
        self._places, self._count = places, len(headers)
        for hdu in range(len(places)):
            if not self._is_in(headers, hdu):
                self._places[hdu] = None

    @property
    def path(self) -> str:
        """The name of the file."""
        return self._path

    def cards(self, hdu: int) -> Sequence[Any]:
        """The cards that this HDU has in the file."""
        cards: Sequence[Any] = self._cards[hdu]
        return cards

    def places(self) -> list[int | None]:
        """Where all HDUs are now, None for each that is gone."""
        return list(self._places)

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
        changes = self._changes
        watch = self._watch if by_name else self._watch_of_handle
        if self._watch is not None and watch is not None and hdu not in self._foreign:
            if self._later:
                watch = self._later.get(hdu, watch)
            try:
                made = work()
            except Exception:
                if self._is_as_before(changes, watch):
                    raise
            else:
                if self._is_as_before(changes, watch):
                    return made
        return until_same(self._path, partial(self._read_again, hdu, work))

    def _is_as_before(self, changes: int, watch: Watch) -> bool:
        if changes != self._changes:
            return False
        try:
            return not watch.has_changed()
        except RuntimeError:
            return False  # another thread has just closed the file, to change it

    def _read_again(self, hdu: int, work: Callable[[], _T]) -> _T:
        from .._io_engine._file_ops import is_changing, no_change_of

        # Changes of this process that come one after the other could end each read of
        # a large HDU. They have to wait for the second one.
        wait: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
        while True:
            with wait:
                is_ours = False
                if self._watch is None:
                    with no_change_of(self._path):
                        # The change itself may read the file.
                        is_ours = is_changing(self._path)
                        if not is_ours:
                            self._begin_again()
                changes = self._changes
                try:
                    return work() if is_ours else self._read_with_header(hdu, work)
                except Exception:
                    with no_change_of(self._path), self._lock:
                        if changes == self._changes:
                            raise
            wait = no_change_of(self._path)

    def _read_with_header(self, hdu: int, work: Callable[[], _T]) -> _T:
        with Watch(self._path) as watch:
            self._let_go_of_another_file()
            if hdu in self._foreign or not self._is_in(self._headers(), hdu):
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
