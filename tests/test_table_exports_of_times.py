"""What a time or a large integer still means in Astropy, in pandas and in a VOTable."""

from __future__ import annotations

import warnings

import numpy as np
import pyarrow as pa
import pytest

import torchfits

START = np.datetime64("2001-01-01T00:00:00")  # MJD 51910


def write(tmp_path, scale, place=None):
    """Seconds since 2001, with one missing."""
    header = {"MJDREF": 51910.0, "TIMESYS": scale}
    if place is not None:
        header["TREFPOS"] = place
    path = str(tmp_path / f"{scale}.fits")
    data = {"TIME": np.array([0.0, 1.5, np.nan]), "RATE": np.arange(3.0)}
    schema = {"TIME": {"unit": "s"}, "RATE": {"unit": "ct/s"}}
    torchfits.table.write(path, data, schema=schema, header=header)
    return path


@pytest.mark.parametrize("scale", ["TT", "TDB", "UTC"])
def test_dates_for_astropy_have_a_scale_and_no_unit(tmp_path, scale):
    """They were dates in seconds, and nothing told that these are not UTC."""
    pytest.importorskip("astropy")
    path = write(tmp_path, scale, "BARYCENTER")
    for table in (
        torchfits.table.read_astropy(path, time_columns=True),
        torchfits.table.to_astropy(torchfits.table.read(path, time_columns=True)),
    ):
        times = table["TIME"]
        assert times.dtype == np.dtype("datetime64[ns]")
        assert times.unit is None
        assert times.meta == {"fits_timesys": scale, "fits_trefpos": "BARYCENTER"}
        assert not table["RATE"].meta
        assert list(times[:2] - START) == [
            np.timedelta64(0, "ns"),
            np.timedelta64(1_500_000_000, "ns"),
        ]
        assert list(times.mask) == [False, False, True]
        assert np.isnat(times.data.data[2])
    assert torchfits.table.read_astropy(path)["TIME"].unit == "s"
    assert torchfits.table.read_astropy(path, time_columns=True)["RATE"].unit == "ct/s"


@pytest.mark.parametrize(
    "scale, place, refposition",
    [
        ("TT", None, "UNKNOWN"),
        ("TDB", "BARYCENTER", "BARYCENTER"),
        ("TT", "TOPOCENT", "TOPOCENTER"),
        ("UTC", "geocenter", "GEOCENTER"),
        ("TT", "CUSTOM", "UNKNOWN"),
    ],
)
def test_a_votable_tells_the_scale_of_its_times(tmp_path, scale, place, refposition):
    """A reader takes ``xtype="timestamp"`` for UTC, 64 seconds off for TT."""
    votable = pytest.importorskip("astropy.io.votable")
    path = write(tmp_path, scale, place)
    out = str(tmp_path / "out.vot")
    torchfits.table.write_votable(out, path, time_columns=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        document = votable.parse(out, verify="exception")
    (frame,) = document.resources[0].time_systems
    assert (frame.timescale, frame.refposition) == (scale, refposition)
    assert frame.timeorigin is None
    times, rate = document.get_first_table().fields
    assert times.ref == frame.ID
    assert times.xtype == "timestamp"
    assert rate.ref is None


def test_a_votable_with_two_scales(tmp_path):
    votable = pytest.importorskip("astropy.io.votable")
    stamps = pa.array([START.astype("M8[ns]"), None], pa.timestamp("ns"))
    fields = [
        pa.field(name, stamps.type, metadata={"fits_timesys": scale} if scale else None)
        for name, scale in zip("ABCD", ("TT", "TDB", "TT", None))
    ]
    table = pa.table([stamps] * 4, schema=pa.schema(fields))
    torchfits.table.write_votable(str(tmp_path / "out.vot"), table)
    out = votable.parse(str(tmp_path / "out.vot"), verify="exception")
    frames = {frame.ID: frame.timescale for frame in out.resources[0].time_systems}
    refs = [field.ref for field in out.get_first_table().fields]
    assert [frames.get(ref) for ref in refs] == ["TT", "TDB", "TT", None]
    assert len(frames) == 2


LARGE = 2**53 + 1


@pytest.mark.parametrize("kind", ["int64", "uint64"])
def test_large_integers_with_nulls_for_pandas(tmp_path, kind):
    """pandas makes float64 of them, which has no 2**53 + 1."""
    pd = pytest.importorskip("pandas")
    values = pa.array([LARGE, None, 5], getattr(pa, kind)())
    small = pa.array([2**53, None, 5], getattr(pa, kind)())
    table = pa.table({"ID": values, "N": small, "ALL": pa.array([LARGE] * 3)})
    frame = torchfits.table.to_pandas(table)
    assert str(frame["ID"].dtype) == {"int64": "Int64", "uint64": "UInt64"}[kind]
    assert frame["ID"][0] == LARGE
    assert frame["ID"][1] is pd.NA
    assert frame["N"].dtype == "float64"  # nothing is lost there
    assert frame["ALL"].dtype == "int64"
    # Who asks for something else gets it.
    objects = torchfits.table.to_pandas(table, integer_object_nulls=True)
    assert objects["ID"].tolist() == [LARGE, None, 5]
    # From a file, whose nulls are the TNULLn, and with an index of its own.
    path = str(tmp_path / "ids.fits")
    data = {"ID": np.array([LARGE, -1, 5]), "K": np.arange(3)}
    torchfits.table.write(path, data, schema={"ID": {"tnull": -1}})
    frame = torchfits.table.to_pandas(path)
    assert frame["ID"].tolist() == [LARGE, pd.NA, 5]
    (part,) = torchfits.table.to_pandas(path, stream=True)
    assert part["ID"][0] == LARGE
