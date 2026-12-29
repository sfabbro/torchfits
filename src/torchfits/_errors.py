"""Public exception types shared by every torchfits route.

Torch-free and import-free on purpose: ``import torchfits`` exposes these
without loading the tensor runtime or the native extension.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, TypeVar


class TorchFitsError(Exception):
    """Base class of every exception torchfits raises on purpose.

    ``except torchfits.TorchFitsError`` catches any torchfits error, local or
    remote. Each subclass also keeps the built-in type earlier releases
    raised (``KeyError``, ``ValueError``, ``OSError``, ...), so existing
    ``except`` clauses keep working. Errors from Python itself, PyTorch or
    the operating system (a ``MemoryError``, an ``OSError`` from a full disk)
    are not wrapped.
    """


def _names_in(path: Any) -> str:
    """Which names the HDUs of a local file have, for who has asked for another one."""
    from . import _native

    try:
        name = str(os.fspath(path))
        return f". {_native.names_of_hdus(name)}" if _native.is_plain(name) else ""
    except Exception:
        return ""  # it is no file, or cannot be read


class HDUNotFoundError(KeyError, IndexError, ValueError, RuntimeError, TorchFitsError):
    """The requested HDU does not exist in the file.

    Raised for an EXTNAME (or HDUNAME) that no HDU carries and for an integer
    index that is negative or past the last HDU. It subclasses ``KeyError``,
    ``IndexError``, ``ValueError`` and ``RuntimeError`` so code written against
    any of the types earlier releases raised keeps catching it.

    Attributes ``hdu``, ``path`` and ``n_hdus`` (``None`` when unknown) carry
    the request and the file's HDU count.
    """

    def __init__(
        self,
        message: str,
        *,
        hdu: Any = None,
        path: str | None = None,
        n_hdus: int | None = None,
    ) -> None:
        super().__init__(message)
        self.hdu = hdu
        self.path = path
        self.n_hdus = n_hdus

    def __str__(self) -> str:
        # KeyError.__str__ repr-quotes its argument; this is a sentence.
        return str(self.args[0]) if self.args else ""

    def __reduce__(self) -> Any:
        # Keep the keyword attributes across pickling (DataLoader workers).
        return (
            _rebuild_hdu_not_found,
            (str(self), self.hdu, self.path, self.n_hdus, type(self)),
        )

    @classmethod
    def for_request(
        cls,
        path: Any,
        hdu: Any,
        n_hdus: int | None = None,
        *,
        negative_ok: bool = False,
    ) -> HDUNotFoundError:
        """Build the standard message for ``hdu`` missing from ``path``.

        ``negative_ok`` is for lookups that count a negative index from the
        end (``HDUList``): the message then does not call it invalid.
        """
        where = path_text(path)
        count = "" if n_hdus is None else f" ({n_hdus} HDU{'s' if n_hdus != 1 else ''})"
        if isinstance(hdu, str):
            message = f"HDU {hdu!r} not found in {where}{count}{_names_in(path)}"
        else:
            message = f"HDU index {hdu} out of range for {where}{count}"
            if isinstance(hdu, int) and hdu < 0 and not negative_ok:
                message += ": an HDU index must be non-negative"
        return cls(message, hdu=hdu, path=where, n_hdus=n_hdus)


class _ImageNotFoundError(HDUNotFoundError, OSError):
    """The same from ``open_image``, where everything wrong with a file is an
    ``OSError``."""


class FITSFileNotFoundError(FileNotFoundError, RuntimeError, TorchFitsError):
    """A local FITS path that does not exist.

    A ``FileNotFoundError`` (so an ``OSError``) that is also a
    ``RuntimeError``, the type most readers raised for a missing file before
    1.3.2, so ``except RuntimeError`` written against those releases keeps
    working.
    """


class FITSPermissionError(PermissionError, RuntimeError, TorchFitsError):
    """A file that the user may not read or change, or a folder without the right to
    make files there.

    A ``PermissionError`` that is also a ``RuntimeError``, the type that the readers and
    writers raised for it before, so ``except RuntimeError`` keeps working.
    """


class UnknownColumnError(KeyError, ValueError, TorchFitsError):
    """A column name the table does not have.

    Raised by the table readers (``columns=``, ``where=``), the file mutation
    helpers (``torchfits.table.update_rows`` and friends) and the
    ``TableHDU`` / ``TableHDURef`` column accessors. It subclasses both
    ``KeyError`` and ``ValueError``: earlier releases raised one or the other
    depending on the call, and code written against either keeps catching it.

    The message names the file and HDU when the route knows them, lists the
    table's columns and suggests a close match (``did you mean 'FLUX'?``).
    Attributes ``columns`` (the unknown names), ``path`` and ``hdu`` carry
    the same values (``None`` when unknown).
    """

    columns: tuple[str, ...] = ()
    path: str | None = None
    hdu: Any = None

    def __str__(self) -> str:
        # KeyError.__str__ repr-quotes its argument; this is a sentence.
        return str(self.args[0]) if self.args else ""

    @classmethod
    def for_names(
        cls,
        names: Iterable[Any],
        available: Iterable[Any] | None = None,
        *,
        path: Any = None,
        hdu: Any = None,
        prefix: str = "",
    ) -> UnknownColumnError:
        """Build the standard message for ``names`` missing from a table."""
        missing = tuple(str(n) for n in names)
        known = None if available is None else [str(n) for n in available]
        noun = "Column" if len(missing) == 1 else "Columns"
        message = f"{prefix}{noun} {_quoted(missing)} not found{_location(path, hdu)}"
        if known is not None:
            message += f"; the table has {_listing(known, 'column')}"
            hint = _close_match(missing, known)
            if hint:
                message += f"; did you mean {hint!r}?"
        error = cls(message)
        error.columns = missing
        error.path = path_text(path)
        error.hdu = hdu
        return error


class ColumnExistsError(KeyError, ValueError, TorchFitsError):
    """A new column name the table already has.

    Raised by ``torchfits.table.insert_column`` and
    ``torchfits.table.rename_columns`` (a target name that collides with a
    column not being renamed) and by ``TableHDU.add_column`` /
    ``TableHDU.rename_column``. Like :class:`UnknownColumnError` it subclasses
    both ``KeyError`` and ``ValueError``: earlier releases raised ``ValueError``
    from the file helpers and ``KeyError`` from ``TableHDU``, and code written
    against either keeps catching it.
    """

    columns: tuple[str, ...] = ()
    path: str | None = None
    hdu: Any = None

    def __str__(self) -> str:
        # KeyError.__str__ repr-quotes its argument; this is a sentence.
        return str(self.args[0]) if self.args else ""

    @classmethod
    def for_names(
        cls,
        names: Iterable[Any],
        *,
        path: Any = None,
        hdu: Any = None,
        prefix: str = "",
        hint: str = "",
    ) -> ColumnExistsError:
        """Build the standard message for new ``names`` the table already has."""
        taken = tuple(str(n) for n in names)
        verb = "already exists" if len(taken) == 1 else "already exist"
        noun = "Column" if len(taken) == 1 else "Columns"
        message = f"{prefix}{noun} {_quoted(taken)} {verb}{_location(path, hdu)}"
        message += "; " + (hint or "choose a name the table does not use")
        error = cls(message)
        error.columns = taken
        error.path = path_text(path)
        error.hdu = hdu
        return error


class KeywordNotFoundError(KeyError, RuntimeError, TorchFitsError):
    """A header keyword that the HDU does not carry.

    Raised by :func:`torchfits.read_keys` (which earlier releases reported as
    ``RuntimeError``) and by ``Header[...]`` lookups (a ``KeyError``, as for
    any mapping), so code written against either type keeps catching it.
    Attributes ``keywords``, ``path`` and ``hdu`` carry the request
    (``None`` when unknown).
    """

    keywords: tuple[str, ...] = ()
    path: str | None = None
    hdu: Any = None

    def __str__(self) -> str:
        # KeyError.__str__ repr-quotes its argument; this is a sentence.
        return str(self.args[0]) if self.args else ""

    @classmethod
    def for_keys(
        cls,
        keys: Iterable[Any],
        available: Iterable[Any] | None = None,
        *,
        path: Any = None,
        hdu: Any = None,
        hint: str = "use header.get(key) for an optional keyword",
    ) -> KeywordNotFoundError:
        """Build the standard message for ``keys`` missing from a header."""
        missing = tuple(str(k) for k in keys)
        noun = "Keyword" if len(missing) == 1 else "Keywords"
        where = _location(path, hdu) or " in this header"
        message = f"{noun} {_quoted(missing)} not found{where}"
        close = _close_match(missing, available or ())
        if close:
            message += f"; did you mean {close!r}?"
        if hint:
            message += f"; {hint}"
        error = cls(message)
        error.keywords = missing
        error.path = path_text(path)
        error.hdu = hdu
        return error


class HDUTypeError(TypeError, RuntimeError, TorchFitsError):
    """The HDU exists but is the wrong kind for the call.

    For example a table reader pointed at an image HDU, ``read_shape`` on a
    table, or ``read(..., mode="image")`` on a binary table. The message names
    the file, the HDU, what it is and which call reads it. It subclasses
    ``RuntimeError`` (what earlier releases raised) and ``TypeError``.
    Attributes ``path``, ``hdu``, ``actual`` and ``expected`` carry the
    details.
    """

    path: str | None = None
    hdu: Any = None
    actual: str | None = None
    expected: str | None = None

    @classmethod
    def for_hdu(
        cls,
        path: Any,
        hdu: Any,
        actual: str,
        expected: str,
        *,
        hint: str = "",
    ) -> HDUTypeError:
        """Build the standard message for an HDU of the wrong kind."""
        kind = _HDU_KIND_TEXT.get(actual.upper(), actual)
        want = _HDU_KIND_TEXT.get(expected.upper(), expected)
        message = f"HDU {hdu}{_location(path, None, sep=' of ')} is {kind}, not {want}"
        if hint:
            message += f"; {hint}"
        error = cls(message)
        error.path = path_text(path)
        error.hdu = hdu
        error.actual = actual
        error.expected = expected
        return error

    @classmethod
    def without_tables(cls, path: Any) -> HDUTypeError:
        """The error of who wants the first table of a file that has none."""
        error = cls(f"{path_text(path)} has no table; torchfits.read() reads images")
        error.path = path_text(path)
        error.expected = "table"
        return error


_FormatT = TypeVar("_FormatT", bound="FITSFormatError")


def _os_sentence(error: OSError) -> str:
    """The message: OSError.__str__ formats (errno, strerror) pairs instead.

    Raised as ``cls(errno, message)`` the first argument is the errno and
    the message is the second, not ``args[0]``.
    """
    args = error.args
    if len(args) >= 2 and isinstance(args[0], int) and isinstance(args[1], str):
        return args[1]
    return str(args[0]) if args else ""


class FITSFormatError(OSError, RuntimeError, TorchFitsError):
    """The file is not a readable FITS file.

    Raised when a local file is empty, does not start with a ``SIMPLE`` card,
    or has a header CFITSIO cannot parse. It subclasses ``OSError`` and
    ``RuntimeError`` (the types the readers and the header calls raised
    before), so code written against either keeps catching it. The ``path``
    attribute names the file.
    """

    path: str | None = None

    def __str__(self) -> str:
        return _os_sentence(self)

    @classmethod
    def for_path(cls: type[_FormatT], path: Any, reason: str) -> _FormatT:
        """``"<path> <reason>"``, with the ``path`` attribute set."""
        error = cls(f"{path_text(path)} {reason}")
        error.path = path_text(path)
        return error


class FileChangedError(OSError, RuntimeError, TorchFitsError):
    """A file has changed while torchfits read it, usually by another program.

    What takes several reads of a file is made again from the beginning if the file
    changes meanwhile. This is the error if it changes all the time, and for a scan of a
    table that has already given batches of the version before. The ``path`` attribute
    names the file.
    """

    path: str | None = None

    @classmethod
    def for_path(cls, path: Any, reason: str) -> FileChangedError:
        """``"<path>: <reason>"``, with the ``path`` attribute set."""
        error = cls(f"{path_text(path)}: {reason}")
        error.path = path_text(path)
        return error


class TruncatedFITSError(FITSFormatError):
    """A FITS file that ends before the data or header its own cards declare.

    Usually an interrupted download or copy: fetch or copy the file again.
    Subclasses :class:`FITSFormatError`. The ``hdu`` attribute is the first
    HDU that is incomplete (``None`` when unknown).
    """

    hdu: Any = None


class _DamagedTableError(ValueError, FITSFormatError):
    """A compressed table with damaged tiles, or without a keyword that they need.

    A ``ValueError`` as before, too, so that ``except ValueError`` keeps working.
    """


class UnsupportedURLSchemeError(ValueError, OSError, RuntimeError, TorchFitsError):
    """A ``scheme://`` path that torchfits does not read.

    The message names the scheme and the supported ones. It subclasses
    ``ValueError`` and, as the CFITSIO open failure it replaces did,
    ``OSError`` and ``RuntimeError``.
    """

    def __str__(self) -> str:
        return _os_sentence(self)


class _CodecRefusedError(ValueError, RuntimeError, TorchFitsError):
    """A ``compress=`` codec torchfits cannot use for the write.

    An unknown codec name, or one that cannot store the image's pixel type
    (``PLIO_1`` on a floating-point image). A ``ValueError`` like the other
    compression refusals; it also subclasses ``RuntimeError``, which the
    writers raised for both before.
    """


class _ColumnKindError(TypeError, ValueError, RuntimeError, TorchFitsError):
    """A table column whose values are of a kind its FITS format cannot store.

    Booleans under a numeric format, text under a numeric one, numbers
    under a logical or character one, cells of different lengths under a
    fixed-width one: every writer refuses them before it writes anything,
    and the message names the column, what it holds and its format. A
    ``TypeError``; it also subclasses ``ValueError`` and ``RuntimeError``,
    the types the writers raised for these values before.
    """


class QuantizeError(ValueError, TorchFitsError):
    """An invalid ``quantize=`` specification, or ``quantize=`` misuse."""


_HDU_KIND_TEXT = {
    "IMAGE": "an image",
    "IMAGE_HDU": "an image",
    "COMPRESSED_IMAGE": "a tile-compressed image",
    "BINARY_TABLE": "a binary table",
    "BINTABLE": "a binary table",
    "ASCII_TABLE": "an ASCII table",
    "TABLE": "a table",
    "RANDOM_GROUPS": "a random-groups array",
}


def path_text(path: Any) -> str | None:
    """The name an error shows for *path*: the address of a copy that was
    fetched (``_io_engine.paths.FetchedCopy``), not the copy's."""
    if path is None:
        return None
    shown = getattr(path, "url", path)
    return os.fspath(shown) if isinstance(shown, (str, os.PathLike)) else str(shown)


def _location(path: Any, hdu: Any, *, sep: str = " in ") -> str:
    """`` in HDU 1 of x.fits`` / `` in x.fits`` / `` in HDU 1`` / ``""``."""
    where = path_text(path)
    if hdu is None:
        return f"{sep}{where}" if where else ""
    label = f"HDU {hdu!r}" if isinstance(hdu, str) else f"HDU {hdu}"
    return f"{sep}{label} of {where}" if where else f"{sep}{label}"


def _quoted(names: tuple[str, ...]) -> str:
    return ", ".join(repr(n) for n in names)


def _listing(names: list[str], noun: str, limit: int = 12) -> str:
    if not names:
        return f"no {noun}s"
    shown = ", ".join(names[:limit])
    more = f", ... ({len(names) - limit} more)" if len(names) > limit else ""
    return f"{len(names)} {noun}{'s' if len(names) != 1 else ''}: {shown}{more}"


def _close_match(missing: tuple[str, ...], known: Iterable[Any]) -> str | None:
    """A known name close to the first missing one (case first, then spelling)."""
    if not missing:
        return None
    names = [str(n) for n in known]
    wanted = missing[0]
    for name in names:
        if name.lower() == wanted.lower():
            return name
    if len(names) > 2000:
        return None  # keep an error on a huge header cheap
    import difflib

    found = difflib.get_close_matches(wanted, names, n=1, cutoff=0.75)
    return found[0] if found else None


def _rebuild_hdu_not_found(
    message: str,
    hdu: Any,
    path: str | None,
    n_hdus: int | None,
    kind: type[HDUNotFoundError] = HDUNotFoundError,
) -> HDUNotFoundError:
    return kind(message, hdu=hdu, path=path, n_hdus=n_hdus)


__all__ = [
    "ColumnExistsError",
    "FITSFormatError",
    "HDUNotFoundError",
    "HDUTypeError",
    "KeywordNotFoundError",
    "QuantizeError",
    "TorchFitsError",
    "TruncatedFITSError",
    "UnknownColumnError",
]
