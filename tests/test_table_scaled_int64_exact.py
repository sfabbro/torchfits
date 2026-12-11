"""Integer payloads of a scaled 'K' column are scaled exactly.

(value - TZERO) / TSCAL went through float64: 2**62 - 1 with TSCAL 0.5 became
2**63, so update/append/insert refused a value whose code 2**63 - 2 fits,
and replace_column wrapped the code to -2**63 (read back -2**62), for 2**62
too, after the file was changed.
"""

import warnings

import numpy as np
import pytest

import torchfits
from torchfits._fits_structure import iter_fits_hdus

BIG = 2**62 - 1  # exact code 2**63 - 2 fits int64
TOO_BIG = 2**62  # exact code 2**63 does not


def _make(path):
    torchfits.table.write(
        path,
        {"a": np.zeros(3, dtype=np.int64)},
        schema={"a": {"format": "1K", "bscale": 0.5}},
        overwrite=True,
    )
    return open(path, "rb").read()


def _stored_codes(path):
    raw = open(path, "rb").read()
    with open(path, "rb") as fh:
        data_start = list(iter_fits_hdus(fh, len(raw), check_data=False))[1].data_start
    nrows = int(torchfits.read_header(path, 1)["NAXIS2"])
    cells = raw[data_start : data_start + 8 * nrows]
    return np.frombuffer(cells, dtype=">i8").tolist()


def _write(op, path, payload):
    if op == "replace":
        torchfits.table.replace_column(path, "a", payload)
    elif op == "update":
        torchfits.table.update_rows(path, {"a": payload}, slice(0, 3))
    elif op == "append":
        torchfits.table.append_rows(path, {"a": payload})
    else:
        torchfits.table.insert_rows(path, {"a": payload}, row=0)


OPS = ["replace", "update", "append", "insert"]


@pytest.mark.parametrize("op", OPS)
def test_big_integer_is_stored_exactly(tmp_path, op):
    path = str(tmp_path / "k.fits")
    _make(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _write(op, path, np.array([BIG, 1, 2], dtype=np.int64))
    codes = _stored_codes(path)
    assert 2 * BIG in codes  # 9223372036854775806
    assert float(BIG) in torchfits.table.read(path).column("a").to_pylist()


@pytest.mark.parametrize("op", OPS)
def test_code_past_int64_is_refused_before_writing(tmp_path, op):
    path = str(tmp_path / "k.fits")
    before = _make(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="nothing was written"):
            _write(op, path, np.array([TOO_BIG, 1, 2], dtype=np.int64))
    assert open(path, "rb").read() == before


def test_in_range_replace_still_scales(tmp_path):
    path = str(tmp_path / "k.fits")
    _make(path)
    torchfits.table.replace_column(path, "a", np.array([4, 1, 2], dtype=np.int64))
    assert torchfits.table.read(path).column("a").to_pylist() == [4.0, 1.0, 2.0]
    assert _stored_codes(path) == [8, 2, 4]


def test_float_payload_at_two_to_the_63_is_refused_by_replace(tmp_path):
    # float64 2**63 compared with int64's max (also 2**63 in float) passed.
    path = str(tmp_path / "k.fits")
    before = _make(path)
    with pytest.raises(ValueError, match="nothing was written"):
        torchfits.table.replace_column(path, "a", np.array([2.0**62, 1.0, 2.0]))
    assert open(path, "rb").read() == before
