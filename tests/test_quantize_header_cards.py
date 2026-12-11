"""A quantized column keeps its own TNULL/TSCAL/TZERO over the caller's header.

A caller header card replayed over the quantizer's: TNULL1 = 0 made the NaN
code read back as 0.0009847705666020112 instead of null, and TSCAL1 = 2
turned 0.0 into -65531.5. The caller's cards for a quantized column are
dropped with a warning; other columns keep theirs.
"""

import numpy as np
import pytest

import torchfits
import torchfits.table as table


def _write_stream(path, header):
    with table.writer(path, quantize=True, header=header) as writer:
        writer.write({"F": np.array([0.0, 1.0])})
        writer.write({"F": np.array([np.nan])})


def _write_once(path, header):
    table.write(path, {"F": np.array([0.0, 1.0, np.nan])}, quantize=True, header=header)


@pytest.mark.parametrize("write", [_write_stream, _write_once])
@pytest.mark.parametrize("header", [{"TNULL1": 0}, {"TNULL1": 0, "TSCAL1": 2.0}])
def test_caller_cards_do_not_override_the_quantizer(tmp_path, write, header):
    path = str(tmp_path / "q.fits")
    with pytest.warns(UserWarning, match="quantize= writes its own"):
        write(path, header)
    assert torchfits.read_header(path, hdu=1)["TNULL1"] == -32767
    got = table.read(path)["F"].to_pylist()
    assert got[2] is None
    assert got[0] == pytest.approx(0.0, abs=2e-3)
    assert got[1] == pytest.approx(1.0, abs=2e-3)


def test_unquantized_column_keeps_its_cards(tmp_path):
    path = str(tmp_path / "q.fits")
    table.write(
        path,
        {"F": np.array([0.0, 1.0, np.nan]), "N": np.array([1, -9, 3], np.int32)},
        quantize={"F": True},
        header={"TNULL2": -9},
    )
    assert table.read(path)["N"].to_pylist() == [1, None, 3]
