"""Path helpers for CFITSIO extended filenames."""

from __future__ import annotations

import os
import re
from typing import Any

from torchfits._errors import UnsupportedURLSchemeError

__all__ = [
    "cfitsio_base_path",
    "coerce_fits_path",
    "file_url_local_path",
    "guard_fits_path",
    "guard_write_path",
    "has_bz2_support",
    "has_curl_support",
    "has_cfitsio_filter",
    "is_cfitsio_network_url",
    "refuse_clobber_prefix",
]

# Every CFITSIO driver that dials a remote host (cfileio.c fits_init_cfitsio):
# the plain schemes and their file/mem/compress variants, which a caller can
# name directly (``httpmem://host/x.fits``), plus ROOT and GridFTP. Defined
# here rather than in ``http_util`` so that checking a local path does not
# import the HTTP stack (http.client, ssl, urllib.request: ~25 ms of every
# CLI start).
_CFITSIO_NETWORK_SCHEMES = tuple(
    f"{base}{variant}://"
    for base in ("http", "https", "ftp", "ftps")
    for variant in ("", "file", "mem", "compress")
) + ("root://", "gsiftp://")


def _strip_leading_cfitsio_bang(path: str) -> str:
    """Strip CFITSIO forced-overwrite ``!`` prefixes (and interstitial whitespace)."""
    s = path.lstrip()
    while s.startswith("!"):
        s = s[1:].lstrip()
    return s


def is_cfitsio_network_url(path: str) -> bool:
    """True when *path* names a CFITSIO network driver (``http``, ``httpmem``, ...)."""
    return (
        _strip_leading_cfitsio_bang(path).lower().startswith(_CFITSIO_NETWORK_SCHEMES)
    )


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


# Every ``scheme://`` a read or write accepts: torchfits' own remote sources
# (above) and the drivers the vendored CFITSIO registers (``cfileio.c``). Any
# other scheme used to reach CFITSIO and fail with "could not find driver".
_URL_SCHEME = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]+)://")
_SUPPORTED_URL_SCHEMES_SHOWN = (
    "http, https, s3, gs, az, abfs, abfss, vos, file, ftp, ftps, root, mem"
)
_KNOWN_URL_SCHEMES = frozenset(
    {
        # torchfits remote sources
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
        # CFITSIO drivers
        "file",
        "mem",
        "memkeep",
        "stdin",
        "stdinfile",
        "stdout",
        "irafmem",
        "rawfile",
        "compress",
        "compressmem",
        "compressfile",
        "compressoutfile",
        "root",
        "httpfile",
        "httpmem",
        "httpcompress",
        "httpsfile",
        "httpsmem",
        "httpscompress",
        "ftp",
        "ftpfile",
        "ftpmem",
        "ftpcompress",
        "ftps",
        "ftpsfile",
        "ftpsmem",
        "ftpscompress",
        "shmem",
        "gsiftp",
        "stream",
    }
)


def has_url_scheme(path: str) -> bool:
    """True when *path* starts with ``scheme://`` (after CFITSIO's leading
    ``!`` and spaces). A ``://`` elsewhere, as in ``/data/http://x.fits``
    (a directory named ``http:``), is part of a local path."""
    return _URL_SCHEME.match(_strip_leading_cfitsio_bang(path)) is not None


def reject_unknown_url_scheme(
    path: Any,
    known: frozenset[str] = _KNOWN_URL_SCHEMES,
    shown: str = _SUPPORTED_URL_SCHEMES_SHOWN,
) -> None:
    """Refuse a ``scheme://`` no torchfits route or CFITSIO driver handles."""
    if not isinstance(path, str):
        return
    match = _URL_SCHEME.match(_strip_leading_cfitsio_bang(path))
    if match is None or match.group(1).lower() in known:
        return
    raise UnsupportedURLSchemeError(
        f"{path}: unsupported URL scheme {match.group(1)!r}; torchfits reads "
        f"{shown} URLs and local paths. Download the file first, or check "
        "the URL's spelling"
    )


def is_remote_read_url(path: Any) -> bool:
    """Cheap prefix test: is *path* a URL the remote read path handles
    (http(s), s3/gs/az object stores, VOSpace)? Local paths answer at once."""
    return isinstance(path, str) and path[:8].lower().startswith(_REMOTE_READ_PREFIXES)


def has_bz2_support() -> bool:
    """True when this build can read bzip2-wrapped (``.bz2``) FITS files.

    CFITSIO decompresses whole-file ``.bz2`` transparently on open, but only
    when compiled with ``HAVE_BZIP2`` (libbz2 linked). The vendored build
    enables this whenever libbz2 is found; the flag mirrors the compiled-in
    capability so input guards can be honest instead of blanket-rejecting.
    """
    try:
        import torchfits._C as _C

        return bool(getattr(_C, "HAS_BZIP2", False))
    except ImportError:
        return False


def require_bz2_support(path: str) -> None:
    """Raise the actionable error for ``.bz2`` inputs on incapable builds."""
    if path.lower().endswith(".bz2") and not has_bz2_support():
        raise ValueError(
            "This torchfits build was compiled without bzip2 support, so "
            "'.bz2' FITS files cannot be opened. Decompress the file first, "
            "or install a bzip2-enabled wheel/build."
        )


def has_curl_support() -> bool:
    """True when this build's CFITSIO can open ``https://`` / ``ftps://`` URLs.

    CFITSIO reaches TLS URLs through libcurl and is compiled without them when
    libcurl is not found; ``_C.HAS_CURL`` mirrors that build-time result.
    """
    try:
        import torchfits._C as _C

        return bool(getattr(_C, "HAS_CURL", True))
    except ImportError:
        return True


_TLS_URL_PREFIXES = ("https", "ftps")


def require_curl_support(path: str) -> None:
    """Raise the actionable error for TLS URLs on builds without libcurl."""
    lowered = _strip_leading_cfitsio_bang(str(path)).lower()
    scheme, sep, _ = lowered.partition("://")
    if sep and scheme.startswith(_TLS_URL_PREFIXES) and not has_curl_support():
        raise ValueError(
            f"{path}: this torchfits build's CFITSIO was compiled without "
            "libcurl, so https:// and ftps:// URLs cannot be opened. Download "
            "the file first, use an http:// URL, or install a build with "
            "libcurl."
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


def coerce_fits_path(path: Any) -> Any:
    """Normalize an ``os.PathLike`` path to ``str`` at the read boundary.

    Writes have always called ``os.fspath`` (see ``write_api``), but the read
    side rejected ``pathlib.Path`` outright -- ``torchfits.read(Path(...))``
    raised ``ValueError`` while ``torchfits.write(Path(...))`` worked. That is a
    sharp edge for the common ``for p in root.glob("*.fits")`` loop.

    Strings (including CFITSIO network URLs and ``file.fits[1]`` filters) pass
    through untouched, and non-path values are returned as-is so the existing
    argument validation still produces its own error.
    """
    if isinstance(path, os.PathLike):
        return os.fspath(path)
    if isinstance(path, (list, tuple)):
        return type(path)(coerce_fits_path(item) for item in path)
    return path


def guard_fits_path(path: str, *, cfitsio_opens: bool = True) -> str:
    """SSRF-check CFITSIO network URLs; return the path to open.

    That is *path* itself, or the local path a ``file:`` URL names (see
    :func:`file_url_local_path`), so Python-side readers and CFITSIO open the
    same file.

    ``cfitsio_opens=False`` is for callers that fetch ``http(s)`` URLs in
    Python (range cutouts, cached downloads): they need the SSRF check but not
    CFITSIO's libcurl driver.

    Guard-time validation only: CFITSIO-driver connections re-resolve the
    hostname after this check (residual TOCTOU / DNS rebinding); Python-side
    fetches pin instead — see ``http_util.guard_cfitsio_remote_path``.
    """
    reject_unknown_url_scheme(path)
    if is_cfitsio_network_url(str(path)):
        from torchfits.http_util import guard_cfitsio_remote_path

        guard_cfitsio_remote_path(path)
    if cfitsio_opens:
        require_curl_support(path)
    return file_url_local_path(path)


def refuse_clobber_prefix(path: str, hint: str = "") -> None:
    """Raise ``ValueError`` for a write path with a leading CFITSIO ``!``.

    CFITSIO deletes an existing file named after a leading ``!``. Shared by
    ``guard_write_path`` and the CLI's staged outputs; ``hint`` is appended to
    the message.
    """
    if str(path).lstrip(" ").startswith("!"):
        raise ValueError(
            f"Write path {path!r} starts with '!': CFITSIO clobber syntax is not "
            f"supported{hint}"
        )


def guard_write_path(path: str) -> str:
    """``guard_fits_path`` plus a refusal of CFITSIO write-path syntax.

    CFITSIO deletes an existing file named after a leading ``!``, which would
    bypass ``overwrite=False``; the prefix is not part of the torchfits API.
    A trailing ``[compress]`` / ``(template)`` section is refused too: the
    atomic writer takes the name literally, so ``c.fits[compress]`` became a
    file of that name rather than a compressed ``c.fits``.
    """
    refuse_clobber_prefix(path, "; pass overwrite=True instead.")
    name = os.path.basename(str(path).rstrip(" "))
    for open_, close in (("[", "]"), ("(", ")")):
        if name.endswith(close) and open_ in name:
            raise ValueError(
                f"Write path {path!r} ends with a CFITSIO extended-syntax "
                f"'{open_}...{close}' section, which writes do not support; "
                "pass compress= (e.g. compress='RICE') for tile compression "
                "and name the file plainly. A '[' in a directory name is fine."
            )
    return guard_fits_path(path)


def cfitsio_base_path(path: str) -> str:
    """Return the on-disk path, stripping a CFITSIO ``[...]`` filter if present.

    CFITSIO extended filenames look like ``image.fits[10:100,20:200]`` or
    ``file.fits[1]``. Existence checks must use the base file, not the filter.
    Brackets in a directory component (``/tmp/[data]/file.fits``) are not
    filters: only ``[`` after the last ``/`` that closes with a trailing ``]``
    (trailing whitespace after it is ignored, as CFITSIO ignores it).
    """
    if not path.rstrip().endswith("]"):
        return path
    last_slash = path.rfind("/")
    search_start = last_slash + 1 if last_slash >= 0 else 0
    bracket = path.find("[", search_start)
    if bracket < 0:
        return path
    return path[:bracket]


def has_cfitsio_filter(path: str) -> bool:
    """True when the final path component has a CFITSIO ``[...]`` section
    (trailing whitespace after it is ignored, as CFITSIO ignores it)."""
    if not path.rstrip().endswith("]"):
        return False
    last_slash = path.rfind("/")
    search_start = last_slash + 1 if last_slash >= 0 else 0
    return "[" in path[search_start:]
