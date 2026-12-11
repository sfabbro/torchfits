"""Byte sources for the remote cache (internal; see ``base.Source``).

``open_source(uri)`` picks the implementation for a URI:

==========================================  ==============================
``http://`` / ``https://``                  :class:`HttpSource` (own stack)
``vos:`` / ``vos://`` / ``vault:``           :class:`VosSource` (``vos``)
``s3://`` ``gs://`` ``az://`` ``abfs[s]://``  :class:`ObjectStoreSource`
                                            (``obstore``, lazy)
anything else (``/path``, ``file://``)      :class:`FileSource`
==========================================  ==============================
"""

from __future__ import annotations

from torchfits.vos_uri import is_vos_path

from .base import (
    CacheFullError,
    FetchResult,
    IntegrityError,
    OfflineError,
    Source,
    SourceAuthError,
    SourceVersion,
    TransientFetchError,
    canonical_cache_key,
    redact_uri,
    scrub_secrets,
)
from .fs import FileSource
from .http import HttpSource
from .objstore import ObjectStoreSource, is_object_store_url
from .vos import VosSource


def is_http_url(path: str) -> bool:
    return isinstance(path, str) and path[:8].lower().startswith(
        ("http://", "https://")
    )


def is_fetchable_url(path: str) -> bool:
    """True for every URI the cache fetches (not plain local paths)."""
    return is_http_url(path) or is_vos_path(path) or is_object_store_url(path)


def open_source(uri: str) -> Source:
    """The :class:`Source` for *uri* (a URL, VOSpace URI or filesystem path)."""
    uri = str(uri)
    stripped = uri.strip()
    if stripped != uri and (
        is_fetchable_url(stripped) or stripped[:5].lower() == "file:"
    ):
        # Whitespace around a URL is not part of it (a pasted " https://..."
        # is that URL, not a path or an unknown scheme).
        uri = stripped
    if is_http_url(uri):
        return HttpSource(uri)
    if is_vos_path(uri):
        return VosSource(uri)
    if is_object_store_url(uri):
        return ObjectStoreSource(uri)
    from torchfits._io_engine.paths import reject_unknown_url_scheme

    # Anything else is a path: a misspelled or unsupported scheme would
    # otherwise be looked up as a relative directory named "foo:".
    reject_unknown_url_scheme(
        uri,
        frozenset({"file"}),
        "http, https, s3, gs, az, abfs, abfss, vos, file",
    )
    return FileSource(uri)


__all__ = [
    "CacheFullError",
    "FetchResult",
    "FileSource",
    "HttpSource",
    "IntegrityError",
    "ObjectStoreSource",
    "OfflineError",
    "Source",
    "SourceAuthError",
    "SourceVersion",
    "TransientFetchError",
    "VosSource",
    "canonical_cache_key",
    "is_fetchable_url",
    "is_http_url",
    "is_object_store_url",
    "open_source",
    "redact_uri",
    "scrub_secrets",
]
