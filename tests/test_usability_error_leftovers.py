"""Error leftovers from the usability audit.

- A URL whose scheme no torchfits source or CFITSIO driver reads raised
  CFITSIO's "could not find driver" text (and ``stage`` looked it up as a
  relative path); it now names the scheme and the supported ones.
- A header keyword with a character FITS does not allow was silently
  rewritten (``BAD=K`` became ``BADK``); it is now refused, naming the key.
- A big-endian numpy array (what astropy returns) was refused with torch's
  "byte order" ``ValueError``; it is now written.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits._errors import UnsupportedURLSchemeError


@pytest.mark.parametrize(
    "call",
    [
        torchfits.read,
        torchfits.read_header,
        torchfits.open,
        lambda url: torchfits.table.read(url),
        lambda url: torchfits.stage(url),
        lambda url: torchfits.write(url, torch.ones(2)),
    ],
)
def test_unknown_url_scheme_names_the_scheme(call):
    with pytest.raises(UnsupportedURLSchemeError) as info:
        call("sftp://archive.example.org/data/x.fits")
    message = str(info.value)
    assert "unsupported URL scheme 'sftp'" in message
    assert "https" in message and "s3" in message
    assert "could not find driver" not in message
    # Still the types the CFITSIO failure was, and a torchfits error.
    assert isinstance(info.value, (OSError, RuntimeError, ValueError))
    assert isinstance(info.value, torchfits.TorchFitsError)


@pytest.mark.parametrize("prefix", ["!", "! ", " !  "])
def test_unknown_url_scheme_behind_clobber_prefixes(prefix):
    # CFITSIO's prefix (spaces, one '!', spaces) is stripped before the
    # scheme check: '! zz://host/a' reached CFITSIO's driver lookup. A second
    # '!' is part of the name (tests/test_name_prefix.py).
    from torchfits._io_engine.paths import guard_fits_path

    with pytest.raises(UnsupportedURLSchemeError, match="'zz'"):
        guard_fits_path(prefix + "zz://host/a")
    with pytest.raises(UnsupportedURLSchemeError, match="'zz'"):
        torchfits.read(prefix + "zz://host/a")


def test_known_schemes_and_local_paths_are_not_refused(tmp_path):
    path = tmp_path / "x.fits"
    torchfits.write(str(path), torch.ones(2, 2))
    assert torchfits.read(f"file://{path}").shape == (2, 2)
    # A colon in a local file name is not a scheme.
    odd = tmp_path / "a:b.fits"
    torchfits.write(str(odd), torch.ones(3))
    assert torchfits.read(str(odd)).shape == (3,)


@pytest.mark.parametrize("key,char", [("BAD=K", "="), ("A*B", "*"), ("X/Y", "/")])
def test_invalid_keyword_is_refused_not_rewritten(tmp_path, key, char):
    # Same rule (and message) as update_header / torchfits setkey.
    path = tmp_path / "k.fits"
    with pytest.raises(ValueError) as info:
        torchfits.write(str(path), torch.ones(2, 2), header={key: 1})
    assert f"keyword '{key}' is not a valid FITS keyword" in str(info.value)
    assert not path.exists()


def test_native_writer_refuses_instead_of_dropping(tmp_path):
    # The native key sanitizer is the backstop for any path that skips the
    # Python check: it raises instead of dropping the character.
    import native_calls as cpp

    with pytest.raises(ValueError, match="invalid FITS keyword 'BAD=K'"):
        cpp.write_fits_file(
            str(tmp_path / "n.fits"), [{"header": {"BAD=K": 1}}], True, False
        )


def test_empty_keyword_is_refused(tmp_path):
    with pytest.raises(ValueError, match="is empty"):
        torchfits.write(str(tmp_path / "k.fits"), torch.ones(2), header={"": 1})


def test_valid_and_hierarch_keywords_still_write(tmp_path):
    path = str(tmp_path / "k.fits")
    header = {
        "DATE-OBS": "2026-01-01",
        "A_B": 1,
        "lower": 2,
        "HIERARCH ESO DET CHIP": 3,
        "ESO INS FILT": 4,
        "LONGKEYNAME": 5,
    }
    torchfits.write(path, torch.ones(2, 2), header=header)
    got = torchfits.read_header(path)
    assert got["DATE-OBS"] == "2026-01-01"
    assert got["A_B"] == 1 and got["LOWER"] == 2
    assert got["ESO DET CHIP"] == 3 and got["ESO INS FILT"] == 4
    assert got["LONGKEYNAME"] == 5


@pytest.mark.parametrize("dtype", [">f4", ">f8", ">i2", ">i4", ">u2", ">i8"])
def test_big_endian_image_writes(tmp_path, dtype):
    path = str(tmp_path / "be.fits")
    image = np.arange(12, dtype=dtype).reshape(3, 4)
    torchfits.write(path, image)
    assert torchfits.read(path).tolist() == image.tolist()
    torchfits.write(
        path, torchfits.HDUList([torchfits.TensorHDU(image)]), overwrite=True
    )
    assert torchfits.read(path).tolist() == image.tolist()
    torchfits.write(path, np.zeros((3, 4), dtype="f8"), overwrite=True)
    torchfits.write_subset(path, image[:2, :2], (0, 0))
    assert torchfits.read(path)[:2, :2].tolist() == image[:2, :2].tolist()


def test_big_endian_table_columns_write(tmp_path):
    path = str(tmp_path / "be_table.fits")
    columns = {
        "A": np.arange(3, dtype=">i4"),
        "U": np.arange(3, dtype=">u2"),
        "V": np.arange(6, dtype=">f8").reshape(3, 2),
    }
    torchfits.table.write(path, columns)
    got = torchfits.table.read(path).to_pydict()
    assert got["A"] == [0, 1, 2] and got["U"] == [0, 1, 2]
    assert got["V"] == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
    torchfits.write(path, columns, overwrite=True)
    assert torchfits.table.read(path).to_pydict()["A"] == [0, 1, 2]
    torchfits.table.append_rows(
        path,
        {
            "A": np.array([7], dtype=">i4"),
            "U": np.array([8], dtype=">u2"),
            "V": np.array([[9.0, 10.0]], dtype=">f8"),
        },
    )
    assert torchfits.table.read(path).to_pydict()["A"] == [0, 1, 2, 7]
