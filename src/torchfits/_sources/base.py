"""The byte-source interface behind torchfits' remote cache (internal).

Every place torchfits fetches FITS bytes from -- HTTP(S), VOSpace, a local or
shared filesystem, an object store -- is a :class:`Source`: it reports a
version (:meth:`Source.stat`), serves byte ranges (:meth:`Source.read_range`)
and streams the whole object into a local file, resuming a partial one when it
can (:meth:`Source.download`). The cache store (``torchfits._cache_store``)
only talks to this interface.

Everything here is torch-free and standard-library only.
"""

from __future__ import annotations

from torchfits import _posix
from torchfits._errors import TorchFitsError
from torchfits._env import durable as durable
import email.utils
import errno
import http.client
import os
import random
import re
import shutil
import socket
import stat as stat_module
import time
import urllib.error
import urllib.parse
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping


class OfflineError(OSError, TorchFitsError):
    """``TORCHFITS_OFFLINE`` is set and the source is not in the cache."""


class CacheFullError(OSError, TorchFitsError):
    """The cache disk is full even after evicting unpinned entries."""


class IntegrityError(OSError, TorchFitsError):
    """A fetched payload failed its checksum (``DATASUM``) or size check."""


class TransientFetchError(OSError, TorchFitsError):
    """A fetch failure worth retrying (dropped connection, 5xx, throttling).

    ``retry_after`` carries a server-requested delay in seconds, if any.
    """

    def __init__(self, *args: Any, retry_after: float | None = None) -> None:
        super().__init__(*args)
        self.retry_after = retry_after


class SourceAuthError(PermissionError, TorchFitsError):
    """The source rejected the request's credentials (missing or expired)."""


@dataclass(frozen=True)
class SourceVersion:
    """What identifies one version of a source object.

    ``size`` is the byte length when known; ``tag`` is the strongest validator
    the source offers: an HTTP/object-store ETag (or ``Last-Modified``), a
    VOSpace MD5, or ``"<dev>:<ino>:<mtime_ns>"`` for a filesystem path.
    ``modified`` is the ``Last-Modified`` of an HTTP answer, also beside an ETag:
    some servers name both in one answer, and only one of them in the next.
    """

    size: int | None
    tag: str | None
    modified: str | None = None

    def to_json(self) -> dict[str, Any]:
        named = {"size": self.size, "tag": self.tag}
        return named if self.modified is None else {**named, "modified": self.modified}

    @classmethod
    def from_json(cls, data: Any) -> "SourceVersion | None":
        if not isinstance(data, Mapping):
            return None
        size, tag, modified = map(data.get, ("size", "tag", "modified"))
        return cls(
            size if isinstance(size, int) else None,
            tag if isinstance(tag, str) else None,
            modified if isinstance(modified, str) else None,
        )

    def same_as(self, other: "SourceVersion | None") -> bool | None:
        """Whether *other* names the same content. ``None`` if nobody knows: a new version
        can have the same size, and the two may have no name in common."""
        if other is None:
            return None
        if None not in (self.size, other.size) and self.size != other.size:
            return False
        if self.tag is not None and self._name == other._name:
            return True
        if self._etag is not None and other._etag is not None:
            return self._name == other._name
        if self.modified is not None and other.modified is not None:
            return self.modified == other.modified
        return None

    def matches(self, other: "SourceVersion | None") -> bool:
        """True when *other* certainly names the same content."""
        return self.same_as(other) is True

    @property
    def _etag(self) -> str | None:
        return None if self.tag == self.modified else self.tag

    @property
    def _name(self) -> str | None:
        """The tag as every server of a file gives it."""
        return tag_of_file(_weak(self.tag), self.size, self.modified)


def _weak(tag: str | None) -> str | None:
    """An ETag without the mark ``W/``, which some servers put on some answers only."""
    return tag if tag is None else tag.removeprefix("W/")


@dataclass(frozen=True)
class FetchResult:
    """Outcome of :meth:`Source.download`.

    ``framed`` is true when the transfer length was known and checked (a
    Content-Length, an object size, a file size): only an unframed transfer
    needs its compressed payload decompressed to prove completeness.
    """

    framed: bool
    version: SourceVersion | None = None
    #: The whole body, when the source kept a small one in memory: the cache
    #: validates it from here instead of reading the file back.
    payload: bytes | None = None
    #: ``False`` when the transfer left no ``<tmp>.meta`` resume state to
    #: remove on promotion.
    resume_state: bool = True


CancelCheck = Callable[[], None]
Progress = Callable[[int], None]


class Source(ABC):
    """One fetchable object, addressed by a URI.

    ``cache_key`` is the canonical, secret-free identity the cache files the
    object under (signature query parameters and URL credentials removed);
    ``display`` is the redacted form used in logs and error messages.
    """

    #: The cache demands a FITS signature in the payload (an HTTP 200 may be
    #: an HTML error page); other sources serve exactly the stored bytes.
    require_fits_magic = False
    #: What :meth:`stat` has said to the cache when it last compared an entry. An entry
    #: that is fetched after that keeps it, if the transfer brings no name to compare.
    asked: SourceVersion | None = None

    def __init__(self, uri: str) -> None:
        self.uri = uri

    @property
    def cache_key(self) -> str:
        return canonical_cache_key(self.uri)

    @property
    def display(self) -> str:
        return redact_uri(self.uri)

    @abstractmethod
    def stat(self) -> SourceVersion:
        """Current version of the object (may cost one request)."""

    @abstractmethod
    def read_range(self, offset: int, length: int) -> bytes:
        """Bytes ``[offset, offset + length)``; shorter only at end of object."""

    @abstractmethod
    def download(
        self,
        tmp: Path,
        *,
        check: CancelCheck | None = None,
        progress: Progress | None = None,
    ) -> FetchResult:
        """Write the whole object to *tmp*, resuming a partial *tmp* if possible.

        Resume state lives in ``<tmp>.meta``. *check* is called between chunks
        and raises to cancel; *progress* receives byte counts as they land.
        Raises :class:`OSError` (often :class:`TransientFetchError`) on failure;
        *tmp* may be left behind for a later resume.
        """

    def fetch_small(self, limit: int) -> FetchResult | None:
        """The whole object in memory (``payload``) if it is at most *limit*.

        Lets a batch fetch many small objects concurrently before taking any
        entry lock; the cache then promotes each body under its lock. Returns
        ``None`` when the object is larger or the source cannot tell without
        a transfer; the source may then keep the response it opened for the
        next :meth:`download`, which continues it instead of asking again
        (:meth:`release` drops it). Raises like :meth:`download`.
        """
        return None

    def release(self) -> None:
        """Drop a response :meth:`fetch_small` kept for :meth:`download`."""


# --------------------------------------------------------------------------
# Secret hygiene: cache keys, logs and messages never carry credentials.

# Query parameters that authenticate rather than select content. A signed
# URL's identity is the URL without them, so a re-signed URL hits the cache.
_SIGNATURE_PARAM_SETS: tuple[tuple[str, frozenset[str], str], ...] = (
    # (trigger parameter, removable parameter prefixes/names, kind)
    ("x-amz-signature", frozenset({"x-amz-"}), "prefix"),
    ("x-goog-signature", frozenset({"x-goog-"}), "prefix"),
    ("signature", frozenset({"signature", "awsaccesskeyid", "expires"}), "names"),
    (
        "sig",
        frozenset(
            {
                "sig",
                "sv",
                "ss",
                "srt",
                "sp",
                "se",
                "st",
                "spr",
                "sr",
                "si",
                "sdd",
                "sip",
                "skoid",
                "sktid",
                "skt",
                "ske",
                "sks",
                "skv",
                "saoid",
                "suoid",
                "scid",
                "rscc",
                "rscd",
                "rsce",
                "rscl",
                "rsct",
            }
        ),
        "names",
    ),
)
# Always-secret parameter names: redact_uri masks their values in display.
# Cache keys keep them (hashed, never stored in clear); canonical_cache_key
# drops only the signature parameters and TORCHFITS_CACHE_KEY_IGNORE_PARAMS.
_SECRET_PARAMS = frozenset(
    {
        "token",
        "access_token",
        "api_key",
        "apikey",
        "password",
        "passwd",
        "secret",
        "x-amz-security-token",
        "x-amz-signature",
        "x-amz-credential",
        "x-goog-signature",
        "x-goog-credential",
        "signature",
        "sig",
        "awsaccesskeyid",
    }
)


def _removable_params(names: set[str]) -> set[str]:
    """Parameters :func:`redact_uri` masks: every secret-looking one."""
    return {n for n in names if n in _SECRET_PARAMS} | _signature_params(names)


def _key_ignored_params() -> frozenset[str]:
    """``TORCHFITS_CACHE_KEY_IGNORE_PARAMS``: extra query parameters (comma
    separated, case-insensitive) that do not select content and are left
    out of cache keys, e.g. ``token`` for a service whose download tokens
    are per-session credentials rather than object ids."""
    raw = os.environ.get("TORCHFITS_CACHE_KEY_IGNORE_PARAMS", "")
    return frozenset(p.strip().lower() for p in raw.split(",") if p.strip())


def _signature_params(names: set[str]) -> set[str]:
    """The well-known URL-signing parameters present in *names* (AWS SigV4
    and SigV2, GCS V4, Azure SAS): they authenticate a request and change
    with every signing, but never select different content."""
    removable: set[str] = set()
    for trigger, items, kind in _SIGNATURE_PARAM_SETS:
        if trigger not in names:
            continue
        if kind == "prefix":
            removable |= {n for n in names if any(n.startswith(p) for p in items)}
        else:
            removable |= {n for n in names if n in items}
    return removable


def _split(uri: str) -> urllib.parse.SplitResult | None:
    if "://" not in uri:
        return None
    try:
        return urllib.parse.urlsplit(uri)
    except ValueError:
        return None


AZURE_SCHEMES = ("az", "azure", "abfs", "abfss")


def _netloc_without_userinfo(parts: urllib.parse.SplitResult, mask: str) -> str:
    netloc = parts.netloc
    if "@" not in netloc:
        return netloc
    user, host = netloc.rsplit("@", 1)
    if parts.scheme in AZURE_SCHEMES and ":" not in user:
        return netloc  # container@account
    return f"{mask}@{host}" if mask else host


def canonical_cache_key(uri: str) -> str:
    """*uri* without URL credentials or signature query parameters.

    Only the well-known signing parameters are dropped (so a re-signed URL
    hits the same entry); anything else -- ``token=``, ``id=``, ``file=`` --
    may select the object and stays part of the key (it is only ever hashed,
    never stored or logged in clear). ``TORCHFITS_CACHE_KEY_IGNORE_PARAMS``
    names more parameters to drop. Identity for every URI that carries
    none, so existing cache entries keep their names.
    """
    parts = _split(uri)
    if parts is None:
        return uri
    query = parts.query
    netloc = parts.netloc
    changed = False
    if "@" in netloc:
        netloc = _netloc_without_userinfo(parts, "")
        changed = True
    if query:
        pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
        names = {k.lower() for k, _ in pairs}
        removable = _signature_params(names) | (names & _key_ignored_params())
        if removable:
            # The kept parameters stay as the URL spelled them: re-encoding
            # turned ``a%20b`` into ``a+b``, the key of another object.
            query = "&".join(
                item
                for item in query.split("&")
                if urllib.parse.unquote_plus(item.split("=", 1)[0]).lower()
                not in removable
            )
            changed = True
    if not changed:
        return uri
    return urllib.parse.urlunsplit(
        (parts.scheme, netloc, parts.path, query, parts.fragment)
    )


def redact_uri(uri: str) -> str:
    """*uri* with credentials and signature values replaced by ``***``."""
    parts = _split(str(uri))
    if parts is None:
        return str(uri)
    netloc = _netloc_without_userinfo(parts, "***")
    query = parts.query
    if query:
        pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
        removable = _removable_params({k.lower() for k, _ in pairs})
        if removable:
            query = "&".join(
                f"{urllib.parse.quote(k, safe='')}="
                + ("***" if k.lower() in removable else urllib.parse.quote(v, safe=""))
                for k, v in pairs
            )
    if netloc == parts.netloc and query == parts.query:
        return str(uri)
    return urllib.parse.urlunsplit(
        (parts.scheme, netloc, parts.path, query, parts.fragment)
    )


# Credentials torchfits or its backends read from the environment. Their
# values are scrubbed from any message that crosses the public boundary.
SECRET_ENV_VARS: tuple[str, ...] = (
    "TORCHFITS_HTTP_AUTHORIZATION",
    "TORCHFITS_HTTP_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECURITY_TOKEN",
    "GOOGLE_SERVICE_ACCOUNT_KEY",
    "AZURE_STORAGE_ACCOUNT_KEY",
    "AZURE_STORAGE_ACCESS_KEY",
    "AZURE_STORAGE_KEY",
    "AZURE_STORAGE_SAS_KEY",
    "AZURE_STORAGE_SAS_TOKEN",
    "AZURE_STORAGE_TOKEN",
    "AZURE_CLIENT_SECRET",
)

_URL_IN_TEXT = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'\"<>]+")


def scrub_secrets(text: str) -> str:
    """Remove credential values and signed-URL secrets from *text*."""
    out = _URL_IN_TEXT.sub(lambda m: redact_uri(m.group(0)), str(text))
    for name in SECRET_ENV_VARS:
        value = os.environ.get(name, "").strip()
        if len(value) >= 4:
            out = out.replace(value, "***")
            if name == "TORCHFITS_HTTP_AUTHORIZATION" and " " in value:
                out = out.replace(value.split(" ", 1)[1], "***")
    return out


_ENV_KEYS: dict[tuple[str, ...], tuple[Any, ...]] = {}


def env_snapshot(names: tuple[str, ...]) -> tuple[Any, ...]:
    """The values of the environment variables *names*, as a memo key.

    Hot paths (every cached file) key memos on a handful of variables;
    ``os.environ.get`` re-encodes each name and decodes each value, so on
    POSIX the raw mapping behind ``os.environ`` is read instead (same
    contents: every ``os.environ`` update writes through to it).
    """
    data = getattr(os.environ, "_data", None)
    if os.name != "posix" or not isinstance(data, dict):
        return tuple(os.environ.get(name) for name in names)
    keys = _ENV_KEYS.get(names)
    if keys is None:
        keys = _ENV_KEYS[names] = tuple(os.fsencode(name) for name in names)
    return tuple(data.get(key) for key in keys)


#: Flags for files torchfits creates or rewrites inside a cache directory,
#: which may be shared with other users: never follow a planted symlink, and
#: never leak the descriptor into an exec'd child.
O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


def write_resume_state(path: Path, text: str) -> None:
    """Write a download's ``<tmp>.meta`` resume record as a new file.

    Whatever sits at *path* (a stale record, or a symlink planted in a
    shared cache directory) is removed first, never written through.
    """
    path.unlink(missing_ok=True)
    fd = _posix.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o644
    )
    try:
        _posix.pwrite_all(fd, text.encode("utf-8"), 0)
    finally:
        os.close(fd)


#: This host's name, reduced to characters safe in a file name: partial
#: downloads on a shared filesystem carry it.
HOST_TOKEN = "".join(
    c if c.isalnum() or c in "-_" else "_" for c in socket.gethostname()
)[:64]

#: Suffix of a partial download's work root (see :func:`work_root`).
WORK_SUFFIX = ".work"


def work_root(tmp: Path) -> Path:
    """The hidden directory beside the partial download *tmp* where a source
    whose client writes files of its own (``vos``) keeps one directory per
    attempt. The cache store counts its bytes with the partial's and removes
    it with the partial (``remove_work_root``)."""
    return tmp.with_name(f".{tmp.name}{WORK_SUFFIX}")


def remove_work_root(tmp: Path) -> None:
    shutil.rmtree(work_root(tmp), ignore_errors=True)


def tree_bytes(path: str | os.PathLike[str]) -> int:
    """Bytes in the regular files under *path* (0 when it is gone)."""
    total = 0
    for top, _dirs, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(top, name))
            except OSError:
                continue
            if stat_module.S_ISREG(st.st_mode):
                total += st.st_size
    return total


_checked_dirs: set[str] = set()

# flock() errors meaning "this filesystem has no flock" (Lustre mounted with
# noflock, NFSv3 without lockd, some FUSE mounts): callers degrade to their
# lock-free mode instead of failing every fetch.
_FLOCK_UNSUPPORTED = frozenset(
    e
    for e in (
        errno.ENOSYS,
        errno.ENOLCK,
        errno.EOPNOTSUPP,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
        errno.EINVAL,
    )
)
_flock_warned: set[str] = set()


def flock_unsupported(exc: BaseException, where: str | os.PathLike[str]) -> bool:
    """True (and a one-time warning per directory) when *exc* says the
    filesystem of *where* does not support ``flock``."""
    if not (isinstance(exc, OSError) and exc.errno in _FLOCK_UNSUPPORTED):
        return False
    key = os.fspath(where)
    if key not in _flock_warned:
        _flock_warned.add(key)
        import logging

        logging.getLogger("torchfits.cache").warning(
            "%s: the filesystem does not support flock (%s); torchfits uses "
            "per-attempt file names there instead of cross-process locks "
            "(concurrent processes may fetch the same file twice)",
            key,
            os.strerror(exc.errno or 0),
        )
    return True


def check_cache_dir(path: str | os.PathLike[str]) -> None:
    """Warn (once per directory) when a cache directory is group- or
    world-writable and not owned by this user: anyone who can write there
    can plant entries, indexes or links that torchfits would trust."""
    key = os.fspath(path)
    if key in _checked_dirs or not hasattr(os, "getuid"):
        return
    _checked_dirs.add(key)
    try:
        st = os.stat(key)
    except OSError:
        return
    if _posix.owned_by_other_user(st) and st.st_mode & 0o022:
        import warnings

        warnings.warn(
            f"torchfits cache directory {key} is writable by other users and "
            "not owned by you: its entries could be tampered with. Use a "
            "private cache directory (TORCHFITS_CACHE_DIR / "
            "TORCHFITS_REMOTE_CACHE / TORCHFITS_RANGE_CACHE).",
            RuntimeWarning,
            stacklevel=3,
        )


# --------------------------------------------------------------------------
# Cross-process cache locks: bounded waits, and no lock outliving its owner
# through a forked child.

_LOCK_POLL_MAX = 0.05
#: The files of locks that this process has open, whether it has the lock or waits for it.
#: No fork begins while one is opened or closed, and so the child knows all of them.
_lock_files: set[int] = set()
_no_fork = _posix.NoFork()


def open_lock_file(path: str | os.PathLike[str], flags: int, mode: int) -> int:
    with _no_fork():
        fd = _posix.open(path, flags, mode)
        _lock_files.add(fd)
    return fd


def lock_file_without_room(path: Path, other: Path, error: OSError) -> None:
    """Make the file of a lock where *error* says that the disk has no room for one more:
    a second name of *other*, which whoever wants the lock is about to remove.

    So a quota on the number of files does not keep the cache from evicting some.
    """
    if not is_disk_full(error):
        raise error
    try:
        os.link(other, path, follow_symlinks=False)
    except FileExistsError:
        pass  # somebody else has done so
    except (OSError, NotImplementedError):
        raise error from None


def close_lock_file(fcntl_mod: Any, fd: int) -> None:
    """Close what :func:`open_lock_file` has opened, and free its lock."""
    with _no_fork():
        _lock_files.discard(fd)
        try:
            # Another program that has got a copy of the file would keep the lock.
            fcntl_mod.flock(fd, fcntl_mod.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(fd)


#: How often in a row the file of a lock can be gone when the lock has been taken. After
#: that, the file system does not seem to know its files again.
MOST_NEW_LOCKS = 100


def is_removed(fd: int, path: Path) -> bool:
    """Whether the open file *fd* does not have its name *path* any more."""
    # Its number of names is not enough: some file systems do not count them, and NFS
    # gives an open file another name when it is removed.
    try:
        return not os.path.samestat(os.fstat(fd), os.stat(path))
    except FileNotFoundError:
        return True
    except OSError as exc:
        if exc.errno == errno.ESTALE:  # NFS, where another computer has removed it
            return True
        raise


def lock_timeout() -> float:
    """Seconds to wait for a cache lock (``TORCHFITS_LOCK_TIMEOUT``, 3600;
    ``0`` waits forever)."""
    raw = os.environ.get("TORCHFITS_LOCK_TIMEOUT", "").strip()
    if not raw:
        return 3600.0
    try:
        value = float(raw)
    except ValueError:
        return 3600.0
    return value if value == value and value >= 0 else 3600.0


def flock_exclusive(fcntl_mod: Any, fd: int, path: str | os.PathLike[str]) -> bool:
    """Take an exclusive ``flock`` on *fd* (the lock file *path*, from
    :func:`open_lock_file`).

    Returns ``False`` when the filesystem does not support ``flock`` (see
    :func:`flock_unsupported`; the caller degrades). Waits at most
    :func:`lock_timeout` seconds, then raises :class:`TimeoutError` naming
    the lock file: a holder that never lets go (a hung process, or the
    forked child of a killed one on a system where the lock was inherited)
    surfaces as an error instead of a silent hang.
    """
    where = os.path.dirname(os.fspath(path)) or "."
    deadline: float | None = None
    delay = 0.001
    while True:
        try:
            fcntl_mod.flock(fd, fcntl_mod.LOCK_EX | fcntl_mod.LOCK_NB)
        except OSError as exc:
            if flock_unsupported(exc, where):
                return False
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                raise
        else:
            return True
        timeout = lock_timeout()
        now = time.monotonic()
        if deadline is None:
            deadline = now + timeout
        elif timeout > 0 and now >= deadline:
            raise TimeoutError(
                errno.ETIMEDOUT,
                f"torchfits cache lock {os.fspath(path)} has been held by another "
                f"process for more than {timeout:g}s; if no torchfits process "
                "is using this cache any more, a stale holder (for example a "
                "hung DataLoader worker) still has it open. Stop it, or raise "
                "TORCHFITS_LOCK_TIMEOUT",
            )
        time.sleep(delay)
        delay = min(delay * 2, _LOCK_POLL_MAX)


def _drop_inherited_flocks() -> None:
    # A forked child shares the parent's lock file descriptions: if it kept
    # them, a parent killed mid-fetch would leave the lock held for as long
    # as the child lives, and the child would wait for itself. Point the child's
    # copies at /dev/null instead (the descriptor numbers stay valid for whoever
    # closes them later).
    fds = list(_lock_files)
    _lock_files.clear()
    if not fds:
        return
    try:
        null = _posix.open(os.devnull, os.O_RDWR)
    except OSError:
        return
    try:
        for fd in fds:
            try:
                os.dup2(null, fd)
            except OSError:
                pass
    finally:
        os.close(null)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_inherited_flocks)


# --------------------------------------------------------------------------
# Transient-failure classification and retry policy.

_TRANSIENT_HTTP = frozenset({408, 425, 429, 500, 502, 503, 504, 507, 509})
_TRANSIENT_ERRNO = frozenset(
    {
        errno.ECONNRESET,
        errno.ECONNABORTED,
        errno.ECONNREFUSED,
        errno.EPIPE,
        errno.ETIMEDOUT,
        errno.EHOSTUNREACH,
        errno.ENETUNREACH,
        errno.ENETRESET,
    }
)
_DISK_FULL_ERRNO = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EFBIG})


def is_disk_full(exc: BaseException) -> bool:
    return isinstance(exc, OSError) and exc.errno in _DISK_FULL_ERRNO


def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """Seconds from a ``Retry-After`` header (delta-seconds or HTTP-date)."""
    if not value:
        return None
    value = value.strip()
    try:
        # RFC 9110 says delta-seconds is an integer; some throttling
        # proxies send fractions ("0.5"), which mean the same thing.
        seconds = float(value)
    except ValueError:
        pass
    else:
        if seconds == seconds and seconds != float("inf"):
            return max(0.0, seconds)
        return None
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None
    if when is None:
        return None
    return max(0.0, when.timestamp() - (time.time() if now is None else now))


#: Seconds after which the time of a file on a server tells its versions apart. Times have
#: whole seconds, and the clock of a web server is not always the one of its files.
OLD_TIME_S = 60.0


def content_length(raw: str | None) -> int | None:
    """A ``Content-Length`` of ASCII digits, else ``None`` (absent).

    ``str.isdigit`` and ``int`` also take other scripts' digits ("²", "٣"),
    signs, underscores and spaces, none of which frame an HTTP body.
    """
    if raw and raw.isascii() and raw.isdigit():
        return int(raw)
    return None


def tag_of_file(tag: str | None, size: int | None, modified: str | None) -> str | None:
    """The ETag *tag* without the number that a file has on one server's disk.

    Apache makes ETags of the size of a file, and of the time of its last change in
    millionths of a second: ``"7c8a80-4263e1096f8c0"``. Some servers have the number of the
    inode in front, so that each of the machines behind one address names the same file in
    its own way. Any other tag comes back as it is, also one of this form if it doesn't
    fit to the size and the ``Last-Modified`` of the answer."""
    if tag is None or size is None or modified is None:
        return tag
    parts = _APACHE_TAG.fullmatch(tag)
    if parts is None or int(parts["size"], 16) != size:
        return tag
    try:
        seconds = email.utils.parsedate_to_datetime(modified).timestamp()
    except (TypeError, ValueError, OverflowError):
        return tag
    if int(parts["time"], 16) // 1_000_000 != seconds:
        return tag
    return f'"{parts["size"]}-{parts["time"]}"'


_APACHE_TAG = re.compile(
    '"(?:[0-9a-f]{1,16}-)?(?P<size>[0-9a-f]{1,16})-(?P<time>[0-9a-f]{1,16})"'
)


def is_settled(headers: Any) -> bool:
    """Whether the ``Last-Modified`` of an answer is so much older than its ``Date`` that
    a file which changes after the answer cannot keep it (RFC 9110, 8.8.2.2)."""
    try:
        changed, answered = (
            email.utils.parsedate_to_datetime(headers.get(name)).timestamp()
            for name in ("Last-Modified", "Date")
        )
    except (AttributeError, TypeError, ValueError, IndexError, OverflowError):
        return False
    return answered - changed >= OLD_TIME_S


def http_status(exc: BaseException) -> int | None:
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code)
    return None


def is_transient_status(status: int) -> bool:
    """An HTTP status a retry may cure: 408, 425, 429, 500, 502, 503,
    504, 507 or 509."""
    return status in _TRANSIENT_HTTP


def is_transient(exc: BaseException) -> bool:
    """True for failures a retry may cure: dropped connections, timeouts,
    throttling and 5xx. Never for SSRF blocks, 4xx, integrity failures, or
    a full disk (handled by eviction instead)."""
    from torchfits.http_util import HttpBlockedError

    if isinstance(exc, (HttpBlockedError, IntegrityError, OfflineError)):
        return False
    if isinstance(exc, TransientFetchError):
        return True
    status = http_status(exc)
    if status is not None:
        return is_transient_status(status)
    if isinstance(exc, (http.client.IncompleteRead, http.client.RemoteDisconnected)):
        return True
    if isinstance(exc, (socket.timeout, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, socket.gaierror):
        # The name server did not answer, which passes. No host has this name otherwise.
        return exc.errno == socket.EAI_AGAIN
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, BaseException):
            return is_transient(reason)
        return False
    if isinstance(exc, http.client.HTTPException):
        # Another answer can be in order, but not the same URL.
        return not isinstance(exc, http.client.InvalidURL)
    if isinstance(exc, OSError) and exc.errno in _TRANSIENT_ERRNO:
        return True
    return False


def is_no_answer(exc: BaseException) -> bool:
    """True if a server could not be asked, now or without a network, so that nobody
    knows what it would say. False for its refusals (401, 403) and for a 404."""
    return is_transient(exc) or isinstance(exc.__cause__, socket.gaierror)


def transport_error(shown: str, exc: BaseException) -> OSError:
    """*exc* (a transport failure) as an OSError that names the redacted URL; one that
    a retry may cure (a dropped connection, a timeout) as TransientFetchError."""
    cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    what = scrub_secrets(str(cause)) or type(exc).__name__
    message = f"{shown}: {what}"
    return TransientFetchError(message) if is_transient(exc) else OSError(message)


def retry_after_of(exc: BaseException) -> float | None:
    if isinstance(exc, TransientFetchError):
        return exc.retry_after
    if isinstance(exc, urllib.error.HTTPError) and exc.headers is not None:
        return parse_retry_after(exc.headers.get("Retry-After"))
    return None


def fetch_retries() -> int:
    """Retries after the first attempt, from ``TORCHFITS_FETCH_RETRIES`` (3)."""
    raw = os.environ.get("TORCHFITS_FETCH_RETRIES", "").strip()
    if not raw:
        return 3
    try:
        return max(0, int(raw))
    except ValueError:
        return 3


# Exposed for tests (monkeypatched to a no-op so retries cost no wall time).
sleep = time.sleep

_BACKOFF_BASE = 0.5
_BACKOFF_CAP = 30.0
_RETRY_AFTER_CAP = 120.0


def backoff_delay(attempt: int, retry_after: float | None) -> float:
    """Full-jitter exponential backoff; a server ``Retry-After`` wins (capped)."""
    if retry_after is not None:
        return min(retry_after, _RETRY_AFTER_CAP)
    ceiling = min(_BACKOFF_CAP, _BACKOFF_BASE * (2**attempt))
    return random.uniform(0.0, ceiling)
