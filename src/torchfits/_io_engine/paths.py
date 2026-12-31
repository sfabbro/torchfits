"""File names: what a path, a URL or a name with a ``[...]`` section opens."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any, TypeVar

from .. import _posix
from torchfits import _native

from torchfits._errors import UnsupportedURLSchemeError

_T = TypeVar("_T")

__all__ = [
    "cfitsio_base_path",
    "cfitsio_open_name",
    "coerce_fits_path",
    "edit_path",
    "file_url_local_path",
    "guard_edit_path",
    "guard_fits_path",
    "guard_write_path",
    "has_cfitsio_filter",
    "local_read_path",
    "refuse_clobber_prefix",
    "split_clobber_prefix",
]


def cfitsio_open_name(path: str) -> str:
    """The name CFITSIO opens for *path*: ``cfileio.c`` ``ffopen`` skips
    leading spaces (``' '`` only: a tab is part of the name). Only a create
    reads a ``!`` (:func:`split_clobber_prefix`): ``"!f.fits"`` opens a file
    of that name."""
    return path.lstrip(" ")


def split_clobber_prefix(path: str) -> tuple[bool, str]:
    """CFITSIO's prefix of a name it creates, as ``(clobber, name)``.

    ``cfileio.c`` ``ffinit`` skips leading spaces like ``ffopen``
    (:func:`cfitsio_open_name`), reads at most one ``!`` (replace an existing
    file), and ``ffourl`` skips the spaces after it: ``" ! f.fits"`` is
    ``(True, "f.fits")``, ``"!!f.fits"`` is ``(True, "!f.fits")`` and
    ``"\\t!f.fits"`` is ``(False, "\\t!f.fits")``.
    """
    name = cfitsio_open_name(path)
    if not name.startswith("!"):
        return False, name
    return True, cfitsio_open_name(name[1:])


# URLs torchfits reads through its own remote machinery: partial reads for
# http(s) and object stores, the remote cache for VOSpace.
_REMOTE_READ_PREFIXES = (
    "http://",
    "https://",
    "s3://",
    "s3a://",
    "gs://",
    "az://",
    "azure://",
    "abfs://",
    "abfss://",
    "vos:",
    "vault:",
)


_URL_SCHEME = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]+)://")
_SUPPORTED_URL_SCHEMES_SHOWN = "http, https, s3, gs, az, abfs, abfss, vos, file"
_KNOWN_URL_SCHEMES = frozenset(
    {
        "http",
        "https",
        "s3",
        "s3a",
        "gs",
        "az",
        "azure",
        "abfs",
        "abfss",
        "vos",
        "vault",
        "file",
    }
)


def has_url_scheme(path: str) -> bool:
    """True when *path* starts with ``scheme://`` after CFITSIO's prefix
    (:func:`split_clobber_prefix`). A ``://`` elsewhere, as in
    ``/data/http://x.fits`` (a directory named ``http:``), is part of a local
    path."""
    return (
        "://" in path and _URL_SCHEME.match(split_clobber_prefix(path)[1]) is not None
    )


def reject_unknown_url_scheme(
    path: Any, known: frozenset[str] = _KNOWN_URL_SCHEMES
) -> None:
    """Refuse a ``scheme://`` that no torchfits source reads."""
    if not isinstance(path, str):
        return
    match = _URL_SCHEME.match(split_clobber_prefix(path)[1])
    if match is None or match.group(1).lower() in known:
        return
    raise UnsupportedURLSchemeError(
        f"{path}: unsupported URL scheme {match.group(1)!r}; torchfits reads "
        f"{_SUPPORTED_URL_SCHEMES_SHOWN} URLs and local paths. Download the "
        "file first, or check the URL's spelling"
    )


def is_remote_read_url(path: Any) -> bool:
    """Cheap prefix test: is *path* a URL the remote read path handles
    (http(s), s3/gs/az object stores, VOSpace), after CFITSIO's open prefix
    (:func:`cfitsio_open_name`)? Local paths answer at once."""
    return isinstance(path, str) and path.lstrip(" ")[:8].lower().startswith(
        _REMOTE_READ_PREFIXES
    )


def file_url_local_path(url: str) -> str:
    """The local path a ``file:`` URL names (RFC 8089), percent-decoded.

    ``file:///abs``, ``file://localhost/abs`` and ``file:/abs`` all name
    ``/abs``, in any letter case of the scheme, and ``%20`` decodes to a
    space (``Path.as_uri()`` spelling). A URL that names another host is not
    a local file and raises ``ValueError``; anything that is not a ``file:``
    URL is returned unchanged.
    """
    if not isinstance(url, str) or url[:5].lower() != "file:" or url[5:6] != "/":
        return url
    rest = url[5:]
    if rest.startswith("//"):
        host, slash, tail = rest[2:].partition("/")
        if host and host.lower() != "localhost":
            raise ValueError(
                f"{url}: a file URL for host {host!r} does not name a local "
                "file; use file:///path or file://localhost/path"
            )
        rest = slash + tail
    if os.name == "nt":  # /C:/x -> C:\x
        from urllib.request import url2pathname

        return url2pathname(rest)
    from urllib.parse import unquote

    return unquote(rest)


def at_home(path: Any) -> Any:
    """*path* with the folder of a user in the place of ``~`` or ``~name``."""
    is_there = isinstance(path, str) and path.startswith("~")
    return os.path.expanduser(path) if is_there else path


def refuse_contents(path: Any) -> None:
    """Refuse an open file, and the bytes of one, where the name of a file belongs."""
    if isinstance(path, (bytes, bytearray, memoryview)) or (
        hasattr(path, "read") and not isinstance(path, os.PathLike)
    ):
        raise TypeError(
            f"this takes the name of a file, not {type(path).__name__}. Only "
            "torchfits.open_image reads from an open file or from bytes"
        )


def coerce_fits_path(path: Any) -> Any:
    """Normalize an ``os.PathLike`` path to ``str`` at the read boundary.

    Writes have always called ``os.fspath`` (see ``write_api``), but the read
    side rejected ``pathlib.Path`` outright -- ``torchfits.read(Path(...))``
    raised ``ValueError`` while ``torchfits.write(Path(...))`` worked. That is a
    sharp edge for the common ``for p in root.glob("*.fits")`` loop.

    Strings pass through untouched, except names that begin with ``~`` (the
    folder of a user, as in a shell) and two kinds of URL: a ``file:`` URL
    becomes the local path it names (:func:`file_url_local_path`), and one the
    remote read path handles (:func:`is_remote_read_url`) loses CFITSIO's open
    prefix: the remote readers take ``" s3://b/k.fits"`` as
    ``"s3://b/k.fits"``. Open files and bytes are refused
    (:func:`refuse_contents`), and other values are returned as-is so the existing
    argument validation still produces its own error.
    """
    if isinstance(path, str):
        if type(path).__module__ == "numpy":  # an element of an array of names
            path = str(path)
        if path[:1] == " " and is_remote_read_url(path):
            return cfitsio_open_name(path)
        return file_url_local_path(at_home(path))
    if isinstance(path, os.PathLike):
        return at_home(os.fspath(path))
    if isinstance(path, (list, tuple)):
        return type(path)(coerce_fits_path(item) for item in path)
    refuse_contents(path)
    return path


def _guard_url(path: str) -> None:
    """Refuse a URL that is not to be fetched: an unknown scheme, or a web
    address that ``http_util.guard_http_url`` blocks."""
    reject_unknown_url_scheme(path)
    # http_util only for a URL: its imports (ssl, urllib.request) cost every
    # CLI start 25 ms.
    if split_clobber_prefix(path)[1][:8].lower().startswith(("http://", "https://")):
        from torchfits.http_util import guard_http_url

        guard_http_url(path)


def _refuse_iraf_image(path: str) -> None:
    if not path.endswith(".imh"):
        return
    try:
        with _posix.open_file(path) as handle:
            magic = handle.read(10).replace(b"\0", b"")[:5]
    except OSError:
        return  # the read itself reports it
    if magic in (b"imhdr", b"imhv2"):
        raise ValueError(
            f"{path}: IRAF images are not read any more; convert it to FITS first"
        )


def guard_fits_path(path: str) -> str:
    """Check a path before it is read or fetched; return the name to open.

    That is *path* itself, or the local path a ``file:`` URL names (see
    :func:`file_url_local_path`). Raises for a URL that may not be fetched,
    for an IRAF image, and for a ``[...]`` section other than an extension
    and the section of an image (``file.fits[SCI,1][1:100,1:200]``): the
    message names the option to use instead.
    """
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str):
        refuse_contents(path)
        return path  # refused by the caller's own validation
    if _native.is_plain(path):
        return path
    if not path:
        raise ValueError("Path must be a non-empty string")
    _guard_url(path)
    name = file_url_local_path(path)
    if has_cfitsio_filter(name):
        from .. import _core_api

        if has_url_scheme(name):
            from torchfits._sources.base import redact_uri

            name_shown = redact_uri(name).split("://", 1)[1]
        else:
            name_shown = name
        _core_api.check_open_name(name_shown)
    else:
        _refuse_iraf_image(cfitsio_open_name(name))
    return name


class FetchedCopy(str):
    """The name of a local copy of a remote file, which knows the address it
    came from. An edit would change the cache and not the remote file, so
    :func:`edit_path` refuses it."""

    url: str


def name_address(exc: BaseException, copy: str, address: str) -> None:
    """Let an error about a local ``copy`` name the ``address`` that it came from."""
    if copy:
        exc.args = tuple(
            arg.replace(copy, address) if isinstance(arg, str) else arg
            for arg in exc.args
        )
        for name in ("path", "filename"):
            value = getattr(exc, name, None)
            if isinstance(value, str) and copy in value:
                setattr(exc, name, value.replace(copy, address))


def with_whole(path: str, read: Callable[[str], _T]) -> _T:
    """``read(path)``, for a file on a server with its local copy, downloaded whole."""
    if not is_remote_read_url(path):
        return read(path)
    from .remote_partial import read_fetched, whole_file

    return read_fetched(lambda: (whole_file(path), None), lambda copy, _: read(copy))


def refuse_clobber_prefix(path: str, hint: str = "") -> None:
    """Raise ``ValueError`` for a write path with a leading CFITSIO ``!``.

    CFITSIO deletes an existing file named after a leading ``!``. Called by
    ``atomic_write_target``, which every writer publishes through, and by
    ``guard_write_path``, which refuses it before any work is done (and for
    ``write_subset`` and table appends, which never publish through it);
    ``hint`` is appended to the message.
    """
    if split_clobber_prefix(str(path))[0]:
        raise ValueError(
            f"Write path {path!r} starts with '!', which asks CFITSIO to clobber "
            f"an existing file; torchfits does not support it{hint}"
        )


def _refuse_write_sections(path: str) -> None:
    name = os.path.basename(str(path).rstrip(" "))
    for open_, close in (("[", "]"), ("(", ")")):
        if name.endswith(close) and open_ in name:
            raise ValueError(
                f"Write path {path!r} ends with a '{open_}...{close}' "
                "section, which writes do not support; "
                "pass compress= (e.g. compress='RICE') for tile compression "
                "and name the file plainly. A '[' in a directory name is fine."
            )


def guard_write_path(path: str | os.PathLike[str]) -> str:
    """Refuse URLs of unknown schemes and CFITSIO's write-path syntax; return
    the name the write creates (:func:`split_clobber_prefix`: ``" x.fits"``
    creates ``x.fits``, as CFITSIO creates it and every read opens it).

    CFITSIO deletes an existing file named after a leading ``!``, which would
    bypass ``overwrite=False``; the prefix is not part of the torchfits API.
    A trailing ``[compress]`` / ``(template)`` section is refused too: the
    atomic writer takes the name literally, so ``c.fits[compress]`` became a
    file of that name rather than a compressed ``c.fits``. So is a name that
    CFITSIO takes for a program to run, such as ``"| gzip"``: no reader opens it.
    """
    refuse_contents(path)
    path = os.fspath(path)
    refuse_clobber_prefix(path, "; pass overwrite=True instead.")
    if isinstance(path, str):
        _native.refuse_programs(path)
    _refuse_write_sections(path)
    _guard_url(path)
    return str(at_home(split_clobber_prefix(path)[1]))


def edit_path(path: Any) -> Any:
    """The file an edit of the existing *path* changes: CFITSIO opens it as it
    opens a file to read (:func:`cfitsio_open_name`), so ``" x.fits"`` edits
    ``x.fits`` and ``"!x.fits"`` a file of that name (only a create reads the
    ``!``). ``os.PathLike`` becomes ``str``, a remote file is refused, and
    other values pass through to the caller's own validation."""
    path = coerce_fits_path(path)
    if isinstance(path, FetchedCopy) or is_remote_read_url(path):
        from torchfits._sources.base import redact_uri

        raise ValueError(
            f"{redact_uri(getattr(path, 'url', path))}: only a local file can be "
            "edited, not a URL; download it first (torchfits.stage) and edit the copy"
        )
    return cfitsio_open_name(path) if isinstance(path, str) else path


def guard_edit_path(path: str | os.PathLike[str]) -> str:
    """:func:`edit_path` after the checks a write takes, without the refusal
    of a leading ``!`` that only a create needs."""
    refuse_contents(path)
    path = os.fspath(path)
    _refuse_write_sections(path)
    _guard_url(path)
    return str(edit_path(path))


def local_read_path(path: str) -> str:
    """The local file a read of *path* opens: CFITSIO's open prefix skipped
    (:func:`cfitsio_open_name`) and a trailing ``[...]`` section dropped
    (:func:`cfitsio_base_path`). Existence checks and Python-side opens use
    it, so they look at the file CFITSIO reads."""
    if _native.is_plain(path):
        return path
    return cfitsio_base_path(cfitsio_open_name(path))


def _final_component_start(path: str) -> int:
    """Where the final path component of *path* starts, *path* ending in
    ``]`` (spaces after it ignored): after its last ``/`` before the trailing
    ``[...]`` sections, when a file name precedes them, since a ``/`` inside
    a section belongs to a filter (``f.fits[1][X/2 > 3]``); else after its
    last ``/``. The native readers' ``final_component_start`` (security.h)."""
    end = len(path.rstrip(" ")) - 1
    limit = end
    close, sections = end, -1
    while True:
        depth, i, opened = 0, close + 1, False
        while i > 0:
            i -= 1
            if path[i] == "]":
                depth += 1
            elif path[i] == "[":
                depth -= 1
                if depth == 0:
                    opened = True
                    break
        if not opened:
            break
        sections = i
        if i == 0 or path[i - 1] != "]":
            break
        close = i - 1
    if sections > 0 and path[sections - 1] != "/":
        limit = sections
    return path.rfind("/", 0, limit) + 1


def cfitsio_base_path(path: str) -> str:
    """Return the on-disk path, stripping a CFITSIO ``[...]`` filter if present.

    CFITSIO extended filenames look like ``image.fits[10:100,20:200]`` or
    ``file.fits[1]``. Existence checks must use the base file, not the filter.
    Brackets in a directory component (``/tmp/[data]/file.fits``) are not
    filters: only ``[`` after the last ``/`` that closes with a trailing ``]``
    (spaces after it are ignored, as CFITSIO ignores them; any other
    whitespace is part of the name). A ``/`` inside the trailing sections is
    part of a filter (``f.fits[1][X/2 > 3]`` reads ``f.fits``).
    """
    if not path.rstrip(" ").endswith("]"):
        return path
    bracket = path.find("[", _final_component_start(path))
    if bracket < 0:
        return path
    return path[:bracket]


def has_cfitsio_filter(path: str) -> bool:
    """True when the final path component has a CFITSIO ``[...]`` section
    (spaces after it are ignored, as CFITSIO ignores them)."""
    if not path.rstrip(" ").endswith("]"):
        return False
    return "[" in path[_final_component_start(path) :]
