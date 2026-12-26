"""write() keeps the documented ValueError / TypeError for invalid input.

ValueError (e.g. non-ASCII header text) used to be wrapped in RuntimeError,
contradicting docs/api-core-io.md; other failures must name the caller's path.
"""

import pytest
import torch

import torchfits


@pytest.mark.parametrize(
    "data, kwargs",
    [
        (torch.ones(2, 2), {"header": {"UNI": "λ-cold"}}),
        ({"a": torch.arange(2)}, {"header": {"UNI": "λ-cold"}}),
        ({"s": ["λ", "a"]}, {}),
    ],
)
def test_invalid_text_raises_value_error(tmp_path, data, kwargs):
    path = tmp_path / "x.fits"
    with pytest.raises(ValueError) as info:
        torchfits.write(str(path), data, **kwargs)
    assert not isinstance(info.value, RuntimeError)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "data, kwargs",
    [
        ([{"data": "not a tensor"}], {}),
        (torch.ones(2, 2), {"compress": 3}),
    ],
)
def test_argument_type_errors_raise_type_error(tmp_path, data, kwargs):
    # TypeError used to be wrapped in RuntimeError while ValueError passed.
    with pytest.raises(TypeError) as info:
        torchfits.write(str(tmp_path / "x.fits"), data, **kwargs)
    assert not isinstance(info.value, RuntimeError)
    assert list(tmp_path.iterdir()) == []


def test_other_failures_name_the_callers_path(tmp_path):
    path = str(tmp_path / "x.fits")
    # A complex image has no FITS type; the failure names the caller's path.
    with pytest.raises(RuntimeError, match="Failed to write FITS file '" + path):
        torchfits.write(path, torch.ones(2, 2, dtype=torch.complex64))
    # 64-bit integer tile compression is refused as an argument error.
    with pytest.raises(ValueError, match="64-bit integer"):
        torchfits.write(path, torch.ones(2, 2, dtype=torch.int64), compress=True)


def test_plio_float_refusal_is_a_value_error_like_other_codec_refusals(tmp_path):
    # PLIO_1 on a float image raised a bare RuntimeError while the other
    # codec/dtype refusals (64-bit integers, small HCOMPRESS tiles) raise
    # ValueError. It is now a ValueError that is still a RuntimeError, so
    # ``except RuntimeError`` written against earlier releases keeps working.
    import numpy as np

    path = tmp_path / "p.fits"
    for data in (torch.ones(2, 2), np.ones((2, 2), np.float64)):
        with pytest.raises(ValueError, match="PLIO_1.*floating-point") as info:
            torchfits.write(path, data, compress="PLIO_1")
        assert isinstance(info.value, RuntimeError)
        assert isinstance(info.value, torchfits.TorchFitsError)
    with pytest.raises(ValueError, match="PLIO_1.*floating-point") as info:
        torchfits.image.writer(
            tmp_path / "w.fits", (2, 2), torch.float32, compress="PLIO_1"
        )
    assert isinstance(info.value, RuntimeError)
    assert list(tmp_path.iterdir()) == []


def test_failed_column_write_stops_and_names_the_column(tmp_path):
    # the column loop kept going on a poisoned CFITSIO status and
    # reported only "Failed to write table data". It now stops at the first
    # failed column and names it with CFITSIO's reason. table.write refuses
    # these values before CFITSIO sees them (an 'I3' field holds -99..999),
    # so the native writer is driven directly.
    import numpy as np

    import native_calls as cpp

    data = {
        "ok": np.array([1], dtype=np.int64),
        "i": np.array([123456], dtype=np.int64),
        "k": np.array([123456], dtype=np.int64),
    }
    schema = {c: {"format": "I3"} for c in ("ok", "i", "k")}
    with pytest.raises(RuntimeError, match=r"column 'i'.*overflow"):
        cpp.write_fits_table(
            str(tmp_path / "native.fits"), data, {}, True, schema, "ascii"
        )

    path = tmp_path / "a.fits"
    with pytest.raises(ValueError, match=r"Column 'i' .*'I3'.*\[-99, 999\]"):
        torchfits.table.write(
            str(path), data, schema=schema, overwrite=True, table_type="ascii"
        )
    assert not path.exists()


def test_failed_row_update_names_the_ascii_field_range(tmp_path):
    # An ASCII 'I2' field holds -9..99. A value past it used to reach CFITSIO
    # and fail there with "overflow"; it is now refused before anything is
    # written, naming the range, and the stored row is unchanged.
    import numpy as np

    path = str(tmp_path / "u.fits")
    torchfits.table.write(
        path,
        {"a": np.arange(3, dtype=np.int16)},
        schema={"a": {"format": "I2"}},
        overwrite=True,
        table_type="ascii",
    )
    with pytest.raises(ValueError, match=r"outside \[-9, 99\]; nothing was written"):
        torchfits.table.update_rows(
            path, {"a": np.array([1000], dtype=np.int16)}, row_slice=(0, 1)
        )
    assert torchfits.table.read(path)["a"].to_pylist() == [0, 1, 2]
