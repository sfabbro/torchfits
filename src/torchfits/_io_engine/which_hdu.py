"""Which HDU of which file a caller asks for.

There are three ways to name an HDU: ``hdu=`` with its number or its name, a name with
its ``EXTVER`` as in ``hdu=("SCI", 2)``, and an extension behind the name of the file as
in ``"file.fits[SCI,2]"``. Every function that takes ``hdu=`` asks here first, so that
all of them mean the same.
"""

from __future__ import annotations

import functools
import inspect
import operator
from collections.abc import Callable
from typing import Any, TypeVar, cast

from .. import _native
from .._errors import path_text
from .paths import coerce_fits_path, is_remote_read_url

_Function = TypeVar("_Function", bound=Callable[..., Any])


class NamedHDU(str):
    """The name of an HDU with its ``EXTVER``, such as ``("SCI", 2)``.

    It is a string, because so is each other name of an HDU, and what looks for the HDU
    in the file asks for ``name_and_version``.
    """

    __slots__ = ("name_and_version",)
    name_and_version: tuple[str, int]

    def __new__(cls, name: str, version: int) -> NamedHDU:
        self = super().__new__(cls, f"{name},{version}")
        self.name_and_version = (str(name), int(version))
        return self

    def __repr__(self) -> str:
        return repr(self.name_and_version)

    def __eq__(self, other: object) -> bool:
        # There can be an HDU with the name "SCI,2", too.
        if not isinstance(other, NamedHDU):
            return False
        return self.name_and_version == other.name_and_version

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash(self.name_and_version)

    def __reduce__(self) -> tuple[Any, ...]:
        return NamedHDU, self.name_and_version


# What an HDU is for the native library, after :func:`as_hdu`.
PLAIN_HDUS = (int, str, NamedHDU)
_DIRECT = (int, str, NamedHDU, bool, type(None))


def as_hdu(hdu: Any) -> Any:
    """What the caller gave, with ``("SCI", 2)`` as a :class:`NamedHDU`, and with a whole
    number of another library as an ``int``. Other tuples mean several HDUs, for the
    functions that read more than one."""
    if type(hdu) in _DIRECT:
        return hdu
    if isinstance(hdu, tuple) and len(hdu) == 2:
        name, version = hdu
        is_whole = hasattr(type(version), "__index__") and not isinstance(version, bool)
        if isinstance(name, str) and not isinstance(name, NamedHDU) and is_whole:
            return NamedHDU(name, version)
    elif hasattr(type(hdu), "__index__"):
        try:
            return operator.index(hdu)
        except TypeError:  # an array of several
            pass
    return hdu


def is_auto(hdu: Any) -> bool:
    """Whether torchfits has to choose the HDU: for None and for ``"auto"``."""
    if hdu is None:
        return True
    is_name = isinstance(hdu, str) and not isinstance(hdu, NamedHDU)
    return is_name and hdu.strip().lower() == "auto"


def which_hdu(path: Any, hdu: Any, usual: Any = 0) -> tuple[Any, Any]:
    """The file and the HDU in it, where *path* can end with an extension.

    That one takes the place of the default *usual*, of ``"auto"``, and of 0, which is
    what 1.4 called it. If the caller names another HDU besides, nobody knows which one
    is right: ``ValueError``.
    """
    hdu = as_hdu(hdu)
    if not isinstance(path, str) or _native.is_plain(path):
        return path, hdu
    found = _native.split_name(path)
    if found is None:
        return path, hdu
    file, named = found[0], as_hdu(found[1])
    if is_auto(hdu) or any(_is_same(hdu, one) for one in (0, usual, named)):
        return file, named
    # Nobody fetches a file only to compare the two.
    if isinstance(hdu, (int, str)) and _native.is_plain(file):
        # A table and an image can have the same name, and 1 is the default for tables.
        find: Any = _native.find_table if usual == 1 else _native.find_hdu
        numbers = []
        for one in (named, hdu):
            try:
                numbers.append(find(file, one))
            except Exception:
                return file, one  # who reads it says what is wrong
        if numbers[0] == numbers[1]:
            return file, named
    raise ValueError(
        f"{path_text(path)} names an HDU, and hdu={hdu!r} is another one: pass only "
        "one of them"
    )


def with_which_hdu(function: _Function) -> _Function:
    """Let a function with the parameters ``path``, which is the first one, and ``hdu``
    get what :func:`which_hdu` makes of them."""
    parameters = inspect.signature(function).parameters
    parameter, place = parameters["hdu"], list(parameters).index("hdu")
    usual = None if parameter.default is parameter.empty else parameter.default

    @functools.wraps(function)
    def call(path: Any, *args: Any, **kwargs: Any) -> Any:
        is_in_args = "hdu" not in kwargs and len(args) >= place
        hdu = args[place - 1] if is_in_args else kwargs.get("hdu", usual)
        if type(hdu) in _DIRECT and _native.is_plain(path):
            return function(path, *args, **kwargs)
        path, found = which_hdu(coerce_fits_path(path), hdu, usual)
        if found is not hdu and is_in_args:
            args = (*args[: place - 1], found, *args[place:])
        elif found is not hdu:
            kwargs["hdu"] = found
        return function(path, *args, **kwargs)

    return cast(_Function, call)


def whole_file(path: Any, function: str) -> Any:
    """The name of the file for a *function* that has no use for the extension behind it.

    ``ValueError`` if there is one, but ``[0]`` was always the file.
    """
    if not isinstance(path, str) or _native.is_plain(path):
        return path
    found = _native.split_name(path)
    if found is None or found[1] == 0:
        return path if found is None else found[0]
    file = path_text(found[0])
    raise ValueError(
        f"{path_text(path)} names an HDU, and {function}() is about the whole file: "
        f"pass {file!r}"
    )


def names_no_hdu(path: str) -> bool:
    """Whether this is the name of a local file without an extension behind it."""
    if _native.is_plain(path):
        return True
    return not is_remote_read_url(path) and _native.split_name(path) is None


def _is_same(one: Any, other: Any) -> bool:
    return type(one) is type(other) and bool(one == other)
