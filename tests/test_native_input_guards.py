"""The native module must reject or handle inputs the Python layer normally guards.

These calls go straight to ``torchfits._native``. Crash cases run in a subprocess so
a regression fails instead of killing the test session.
"""

import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

import native_calls as C
from torchfits import _native
from torchfits import table
from torchfits._table.write import write as write_table


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_zero_dim_bit_and_string_payloads_write_one_row(tmp_path):
    bit = tmp_path / "bit.fits"
    text = tmp_path / "text.fits"
    write_table(
        str(bit),
        {"F": np.array([True, False, True])},
        schema={"F": {"format": "1X"}},
        overwrite=True,
    )
    write_table(str(text), {"S": ["ab", "cd"]}, overwrite=True)
    res = _run(
        f"""
        import numpy as np
        from torchfits import _native
        _native.update_rows({str(bit)!r}, 1, 0, {{"F": np.array(False)}})
        _native.append_rows({str(bit)!r}, 1, {{"F": np.array(True)}})
        _native.update_rows({str(text)!r}, 1, 0, {{"S": np.array(65, dtype=np.uint8)}})
        print("ok")
        """
    )
    assert res.returncode == 0, res.stderr
    assert C.read_fits_table(str(bit), 1)["F"].flatten().tolist() == [
        False,
        False,
        True,
        True,
    ]
    assert C.read_fits_table(str(text), 1)["S"].tolist() == [[65, 32], [99, 100]]


_MPS = torch.backends.mps.is_available()


@pytest.mark.skipif(not _MPS, reason="needs a non-CPU torch device (MPS)")
def test_native_writes_refuse_device_arrays(tmp_path):
    image = str(tmp_path / "img.fits")
    table = str(tmp_path / "tab.fits")
    dev = torch.ones(4, 4, device="mps")
    col = torch.ones(4, device="mps")
    refused = (RuntimeError, BufferError)

    with pytest.raises(refused, match="CPU"):
        C.write_fits_file(image, [{"data": dev}], True)
    with pytest.raises(refused, match="CPU"):
        C.write_compressed_images(image, [{"data": dev}], "GZIP_1")
    with pytest.raises(refused, match="CPU"):
        C.write_fits_table(table, {"a": col}, {}, True)
    with pytest.raises(refused, match="CPU"):
        C.write_fits_table(table, {"v": [col, col]}, {}, True)

    write_table(table, {"a": np.zeros(4, dtype=np.float32)}, overwrite=True)
    with pytest.raises(refused, match="CPU"):
        C.append_fits_table_rows(table, 1, {"a": col})
    with pytest.raises(refused, match="CPU"):
        C.update_fits_table_rows(table, 1, {"a": col}, 1, 4)
    assert C.read_fits_table(table, 1)["a"].tolist() == [0.0] * 4


def test_ascii_schema_width_follows_the_code_letter(tmp_path):
    path = str(tmp_path / "ascii.fits")
    _native.write_table(
        path, {"s": ["hello", "worlds"]}, schema={"s": {"format": "A10"}}, ascii=True
    )
    rows = C.read_fits_table(path, 1)["s"]
    assert [bytes(r).rstrip().decode() for r in rows.tolist()] == ["hello", "worlds"]


class _TableHDU:  # shape understood by the native write_hdus
    def __init__(self, header):
        self._raw_data = {"a": torch.arange(5, dtype=torch.int32)}
        self.header = header


def test_table_header_cannot_rewrite_the_table_layout(tmp_path):
    path = str(tmp_path / "tab_hdr.fits")
    for header in (
        {"NAXIS2": 2},
        {"NAXIS1": 8},
        {"TFIELDS": 3},
        {"TFORM1": "1E"},
        {"TTYPE1": "b"},
        {"PCOUNT": 100},
    ):
        C.write_fits_file(path, [{"data": torch.zeros(0)}, _TableHDU(header)], True)
        cards = {k: v for k, v, _ in C.read_header_dict(path, 1)}
        assert cards["NAXIS1"] == "4", header
        assert cards["NAXIS2"] == "5", header
        assert cards["TFORM1"].strip("' ") == "1J", header
        assert C.read_fits_table(path, 1)["a"].tolist() == list(range(5)), header

    # A spelling of the same layout is kept, and ordinary cards still land.
    C.write_fits_file(
        path,
        [{"data": torch.zeros(0)}, _TableHDU({"TFORM1": "J", "OBSERVER": "me"})],
        True,
    )
    cards = {k: v for k, v, _ in C.read_header_dict(path, 1)}
    assert cards["TFORM1"].strip("' ") == "J"
    assert cards["OBSERVER"].strip("' ") == "me"


def test_bad_header_value_is_rejected_before_overwriting(tmp_path):
    path = str(tmp_path / "partial.fits")
    writers = (
        lambda hdus: C.write_fits_file(path, hdus, True),
        lambda hdus: C.write_compressed_images(path, hdus, "GZIP_1"),
    )
    for write in writers:
        C.write_fits_file(path, [{"data": torch.ones(4, 4)}], True)
        hdus = [{"data": torch.zeros(4, 4), "header": {"FOO": [1]}}]
        with pytest.raises(RuntimeError, match="Unsupported FITS header value"):
            write(hdus)
        assert torch.equal(C.read_full(path, 0), torch.ones(4, 4))

    # Neither does a bad card on a later HDU.
    hdus = [{"data": torch.zeros(2, 2)}, {"data": torch.zeros(2), "header": {"X": [1]}}]
    with pytest.raises(RuntimeError, match="Unsupported FITS header value"):
        C.write_fits_file(path, hdus, True)
    assert C.read_num_hdus(path) == 1
    assert torch.equal(C.read_full(path, 0), torch.ones(4, 4))


def test_vla_rows_are_converted_to_the_column_type(tmp_path):
    path = str(tmp_path / "vla.fits")
    write_table(
        path,
        {"V": [np.array([1.0, 2.0]), np.array([3.0])], "N": np.array([1, 2], np.int32)},
        schema={"V": {"format": "PD()"}},
        overwrite=True,
    )
    C.update_fits_table_rows(
        path, 1, {"V": [np.arange(4, dtype=np.int8), np.array([-5], np.int8)]}, 1, 2
    )
    C.append_fits_table_rows(
        path,
        1,
        {"V": [np.array([7, 300], np.int16)], "N": np.array([3], np.int32)},
    )
    rows = [r.tolist() for r in C.read_fits_table(path, 1)["V"]]
    assert rows == [[0.0, 1.0, 2.0, 3.0], [-5.0], [7.0, 300.0]]

    with pytest.raises(RuntimeError, match="float16 values do not go into"):
        C.update_fits_table_rows(path, 1, {"V": [np.array([1.0], np.float16)]}, 1, 1)


def test_filtered_read_gathers_complex_columns(tmp_path):
    path = str(tmp_path / "cplx.fits")
    z = np.array([1.5 - 2.5j, 2.5 - 3.5j, 3.5 - 4.5j], dtype=np.complex64)
    w = np.array([[1 + 2j, 3 + 4j]] * 3, dtype=np.complex128)
    write_table(
        path, {"K": np.arange(3, dtype=np.int32), "Z": z, "W": w}, overwrite=True
    )
    out = C.read_fits_table_filtered(path, 1, [], [("K", ">=", 1)])
    assert out["Z"].tolist() == z[1:].tolist()
    assert out["W"].tolist() == w[1:].tolist()


def test_compressed_image_stream_applies_the_filename_policy(tmp_path):
    path = str(tmp_path / "x.fits") + "|"
    with pytest.raises(RuntimeError, match="Security Error"):
        _native.ImageStream(path, [2, 2], "float32", "RICE_1")
    assert list(tmp_path.iterdir()) == []


def test_reads_apply_the_filename_policy():
    with pytest.raises(RuntimeError, match="Security Error"):
        C.read_num_hdus("|not-a-file")


@pytest.mark.parametrize(
    "options", [{}, {"algorithm": "RICE_1"}], ids=["plain", "compressed"]
)
def test_image_writers_apply_the_filename_policy(options, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="Security Error"):
        _native.write_file("!| echo pwned", [], **options)
    assert list(tmp_path.iterdir()) == []


class _Ragged:
    """Rows of a column in one array, as the writers of torchfits hand them over."""

    def __init__(self, values, starts):
        self._fits_ragged = values, starts


def test_rows_in_one_array(tmp_path):
    path = str(tmp_path / "t.fits")
    starts = np.array([1, 3, 3, 4])
    for values in np.arange(5.0), torch.arange(5.0, dtype=torch.float64):
        _native.write_table(path, {"A": _Ragged(values, starts)}, replace=True)
        assert [row.tolist() for row in table.read_torch(path)["A"]] == [
            [1, 2],
            [],
            [3],
        ]


@pytest.mark.parametrize(
    ("values", "starts", "why"),
    [
        (np.arange(5), [0, 2, 6], "do not fit the arrays"),
        (np.arange(5), [0, 4, 3], "do not fit the arrays"),
        (np.arange(5), [-1, 4], "do not fit the arrays"),
        (np.arange(5), [0, 2**62], "do not fit the arrays"),
        (np.arange(5), [], "do not fit the arrays"),
        (np.arange(5), [[0, 1]], "have to be int64"),
        (np.arange(5), [0.0, 1.0], "have to be int64"),
        (np.arange(5), np.array([0, 1], ">i8"), "have to be int64"),
        (np.arange(5)[::2], [0, 1], "one array without gaps"),
        (np.ones((2, 2)), [0, 1], "one array without gaps"),
        (np.arange(5, dtype=">i4"), [0, 1], "one array without gaps"),
    ],
)
def test_rows_that_are_not_in_their_array(tmp_path, values, starts, why):
    path = str(tmp_path / "t.fits")
    starts = np.asarray(starts, dtype=None if len(starts) else np.int64)
    with pytest.raises(ValueError, match=why):
        _native.write_table(path, {"A": _Ragged(values, starts)}, replace=True)
    write_table(path, {"A": [np.arange(2), np.arange(3)]}, overwrite=True)
    before = open(path, "rb").read()
    with pytest.raises(ValueError, match=why):
        _native.append_rows(path, 1, {"A": _Ragged(values, starts)})
    assert open(path, "rb").read() == before
