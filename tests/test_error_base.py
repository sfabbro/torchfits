"""Every torchfits exception shares ``torchfits.TorchFitsError`` as a base.

Each class keeps the built-in bases earlier releases raised, pickles intact
(``DataLoader`` workers send exceptions across processes), and the ones users
need to catch from remote reads are exported at the root.
"""

from __future__ import annotations

import pickle

import pytest

import torchfits
from torchfits import _errors
from torchfits._fits_structure import FitsStructureError
from torchfits._fits_verify import NotFitsBytes
from torchfits._io_engine._write_helpers import QuantizeError, UInt64WriteError
from torchfits._io_engine.range_cache import PartialUnsupported
from torchfits._io_engine.range_fetch import RangeSourceChanged
from torchfits._sources import base as sources_base
from torchfits.cli.common import CliError, IoError, UsageError
from torchfits.data.remote import PrefetchCancelled
from torchfits.http_util import HttpBlockedError, HttpRangeNotSatisfied
from torchfits.transforms import DataStateError

# (class, the built-in bases it must keep)
CLASSES = [
    (_errors.HDUNotFoundError, (KeyError, IndexError, ValueError, RuntimeError)),
    (_errors.FITSFileNotFoundError, (FileNotFoundError, RuntimeError)),
    (_errors.FITSPermissionError, (PermissionError, RuntimeError)),
    (_errors.UnknownColumnError, (KeyError, ValueError)),
    (_errors.ColumnExistsError, (KeyError, ValueError)),
    (_errors.KeywordNotFoundError, (KeyError, RuntimeError)),
    (_errors.HDUTypeError, (TypeError, RuntimeError)),
    (_errors.FITSFormatError, (OSError, RuntimeError)),
    (_errors.TruncatedFITSError, (OSError, RuntimeError)),
    (_errors.FileChangedError, (OSError, RuntimeError)),
    (QuantizeError, (ValueError,)),
    (UInt64WriteError, (ValueError,)),
    (sources_base.OfflineError, (OSError,)),
    (sources_base.CacheFullError, (OSError,)),
    (sources_base.IntegrityError, (OSError,)),
    (sources_base.TransientFetchError, (OSError,)),
    (sources_base.SourceAuthError, (PermissionError,)),
    (HttpBlockedError, (OSError,)),
    (HttpRangeNotSatisfied, (OSError,)),
    (RangeSourceChanged, (OSError,)),
    (PartialUnsupported, (RuntimeError,)),
    (PrefetchCancelled, (OSError,)),
    (NotFitsBytes, (ValueError,)),
    (FitsStructureError, (ValueError,)),
    (DataStateError, (ValueError,)),
    (CliError, (Exception,)),
    (UsageError, (Exception,)),
    (IoError, (Exception,)),
]


@pytest.mark.parametrize(
    "cls,builtins", CLASSES, ids=lambda c: getattr(c, "__name__", "")
)
def test_every_error_is_a_torchfits_error_and_keeps_its_bases(cls, builtins):
    assert issubclass(cls, torchfits.TorchFitsError)
    for base in builtins:
        assert issubclass(cls, base), (cls, base)
    error = cls("boom")
    assert isinstance(error, torchfits.TorchFitsError)
    again = pickle.loads(pickle.dumps(error))
    assert type(again) is cls
    assert str(again) == str(error)


def test_root_exports_the_errors_users_catch():
    assert torchfits.TorchFitsError is _errors.TorchFitsError
    assert torchfits.QuantizeError is QuantizeError
    assert torchfits.TransientFetchError is sources_base.TransientFetchError
    assert torchfits.SourceAuthError is sources_base.SourceAuthError
    assert torchfits.HttpBlockedError is HttpBlockedError
    for name in (
        "TorchFitsError",
        "QuantizeError",
        "TransientFetchError",
        "SourceAuthError",
        "HttpBlockedError",
        "OfflineError",
        "CacheFullError",
        "IntegrityError",
    ):
        assert name in torchfits.__all__
    # The cache errors are at the root too, and stay where they were documented.
    for name in ("OfflineError", "CacheFullError", "IntegrityError"):
        assert getattr(torchfits, name) is getattr(sources_base, name)
        assert getattr(torchfits.cache, name) is getattr(sources_base, name)


def test_pickling_keeps_error_attributes():
    error = _errors.HDUNotFoundError.for_request("x.fits", "SCI", 2)
    again = pickle.loads(pickle.dumps(error))
    assert (again.hdu, again.path, again.n_hdus) == ("SCI", "x.fits", 2)
    changed = _errors.FileChangedError.for_path("x.fits", "it has changed")
    again = pickle.loads(pickle.dumps(changed))
    assert (again.path, str(again)) == ("x.fits", "x.fits: it has changed")
    fetch = sources_base.TransientFetchError("503 from x", retry_after=2.5)
    again = pickle.loads(pickle.dumps(fetch))
    assert again.retry_after == 2.5
    assert isinstance(again, torchfits.TorchFitsError)


def test_a_real_read_error_is_caught_by_the_base(tmp_path):
    path = tmp_path / "missing.fits"
    with pytest.raises(torchfits.TorchFitsError):
        torchfits.read_header(str(path))
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"not a fits file" * 300)
    with pytest.raises(torchfits.TorchFitsError):
        torchfits.read(str(bad))


@pytest.mark.parametrize(
    "cls", [torchfits.FITSFormatError, _errors.UnsupportedURLSchemeError]
)
def test_errno_first_arguments_keep_the_message(cls) -> None:
    # str() was args[0], the errno: "2". OSError(2, msg) keeps msg.
    assert str(cls(2, "the disk is full")) == "the disk is full"
    assert str(cls("a sentence")) == "a sentence"
