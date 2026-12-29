"""``time_columns=``: FITS time columns as Arrow timestamps.

Expected instants were computed with astropy (``Time(ref) + TimeDelta``),
and the astropy comparison below re-checks them where astropy is installed.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
from torchfits._table.time_columns import _LEAP_SECONDS

UTC = dt.timezone.utc


def _ns(text: str) -> int:
    """POSIX nanoseconds of an ISO time (microsecond precision is enough)."""
    when = dt.datetime.fromisoformat(text).replace(tzinfo=UTC)
    delta = when - dt.datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86400 + delta.seconds) * 10**9 + delta.microseconds * 1000


def _write(path, columns, header):
    torchfits.table.write(str(path), columns, header=header, overwrite=True)
    return str(path)


def _ints(table, name):
    return table.column(name).cast(pa.int64()).to_pylist()


FERMI = {
    "TIMESYS": "TT",
    "MJDREFI": 51910,
    "MJDREFF": 7.428703703703703e-4,
    "TIMEUNIT": "s",
}


def test_relative_tt_times_use_the_split_reference_and_timezero(tmp_path):
    path = _write(
        tmp_path / "ev.fits",
        {
            "TIME": torch.tensor([0.0, 3.5e8, np.nan], dtype=torch.float64),
            "PHA": torch.tensor([1, 2, 3], dtype=torch.int32),
        },
        {**FERMI, "TIMEZERO": 12.5},
    )
    table = torchfits.table.read(path, time_columns=True)
    field = table.schema.field("TIME")
    assert field.type == pa.timestamp("ns")  # TT: naive, not UTC
    assert field.metadata[b"fits_timesys"] == b"TT"
    assert field.metadata[b"fits_time_kind"] == b"relative"
    assert _ints(table, "TIME")[:2] == [
        _ns("2001-01-01T00:01:16.684"),
        _ns("2012-02-03T22:14:36.684"),
    ]
    assert table.column("TIME").null_count == 1  # NaN reads as null
    assert table.schema.field("PHA").type == pa.int32()  # untouched


def test_timeoffs_is_added_like_timezero(tmp_path):
    # TIMEOFFS=12.5 was ignored: TIME=0 read 2000-01-01T00:00:00.
    path = _write(
        tmp_path / "offs.fits",
        {"TIME": torch.tensor([0.0], dtype=torch.float64)},
        {"TIMESYS": "TT", "MJDREF": 51544.0, "TIMEUNIT": "s", "TIMEOFFS": 12.5},
    )
    table = torchfits.table.read(path, time_columns=True)
    assert _ints(table, "TIME") == [_ns("2000-01-01T00:00:12.5")]


@pytest.mark.parametrize(
    "ref",
    [{"MJDREF": 51544.5, "MJDREFI": 51544}, {"JDREF": 2451545.0, "JDREFI": 2451544}],
)
def test_half_a_split_reference_does_not_replace_the_single_value(tmp_path, ref):
    # MJDREFI alone replaced MJDREF (midnight), JDREFI alone replaced JDREF
    # (1999-12-31T12:00:00).
    path = _write(
        tmp_path / "ref.fits",
        {"TIME": torch.tensor([0.0], dtype=torch.float64)},
        {"TIMESYS": "TT", "TIMEUNIT": "s", **ref},
    )
    table = torchfits.table.read(path, time_columns=True)
    assert _ints(table, "TIME") == [_ns("2000-01-01T12:00:00")]


def test_dateref_takes_a_leap_second_and_a_signed_year(tmp_path):
    # Second 60 raised "second must be in 0..59"; '+02000' was not ISO-8601.
    cols = {"TIME": torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)}
    leap = torchfits.table.read(
        _write(
            tmp_path / "leap.fits",
            cols,
            {"TIMESYS": "UTC", "DATEREF": "2016-12-31T23:59:60", "TIMEUNIT": "s"},
        ),
        time_columns=True,
    )
    # The leap second itself reads as the next second (POSIX); one second
    # after it is 2017-01-01T00:00:00, two seconds after it 00:00:01.
    assert _ints(leap, "TIME") == [
        _ns("2017-01-01T00:00:00"),
        _ns("2017-01-01T00:00:00"),
        _ns("2017-01-01T00:00:01"),
    ]
    signed = torchfits.table.read(
        _write(
            tmp_path / "signed.fits",
            cols,
            {"TIMESYS": "TT", "DATEREF": "+02000-01-01T12:00:00", "TIMEUNIT": "s"},
        ),
        time_columns=True,
    )
    assert _ints(signed, "TIME")[0] == _ns("2000-01-01T12:00:00")


def test_mjd_and_jd_columns_are_absolute_days(tmp_path):
    path = _write(
        tmp_path / "lc.fits",
        {
            "MJD": torch.tensor([60000.5, 51544.0], dtype=torch.float64),
            "JD": torch.tensor([2451545.0, 2460000.25], dtype=torch.float64),
        },
        {"TIMESYS": "TDB", "MJDREF": 50000.0, "TIMEZERO": 99.0},
    )
    table = torchfits.table.read(path, time_columns=True)
    assert _ints(table, "MJD") == [
        _ns("2023-02-25T12:00:00"),
        _ns("2000-01-01T00:00:00"),
    ]
    assert _ints(table, "JD") == [
        _ns("2000-01-01T12:00:00"),
        _ns("2023-02-24T18:00:00"),
    ]
    assert table.schema.field("JD").metadata[b"fits_time_kind"] == b"jd"


def test_utc_offsets_count_leap_seconds(tmp_path):
    # 2016-12-31 ended with a leap second: 86401 SI seconds after its
    # midnight is 2017-01-01T00:00:00 UTC.
    path = _write(
        tmp_path / "utc.fits",
        {"TIME": torch.tensor([86399.0, 86401.0, 86402.0], dtype=torch.float64)},
        {"TIMESYS": "UTC", "MJDREF": 57753.0},
    )
    table = torchfits.table.read(path, time_columns=["TIME"])
    assert table.schema.field("TIME").type == pa.timestamp("ns", tz="UTC")
    assert _ints(table, "TIME") == [
        _ns("2016-12-31T23:59:59"),
        _ns("2017-01-01T00:00:00"),
        _ns("2017-01-01T00:00:01"),
    ]


def test_units_and_reference_spellings(tmp_path):
    cols = {"TIME": torch.tensor([0.0, 1.5], dtype=torch.float64)}
    hours = torchfits.table.read(
        _write(
            tmp_path / "h.fits",
            cols,
            {"TIMESYS": "TAI", "DATEREF": "2010-01-01T00:00:00", "TIMEUNIT": "h"},
        ),
        time_columns=True,
    )
    assert _ints(hours, "TIME") == [
        _ns("2010-01-01T00:00:00"),
        _ns("2010-01-01T01:30:00"),
    ]
    # The column's TUNIT wins over TIMEUNIT; JDREF is a reference too.
    days = torchfits.table.read(
        _write(
            tmp_path / "d.fits",
            cols,
            {"TIMESYS": "TT", "JDREF": 2451545.0, "TIMEUNIT": "s", "TUNIT1": "d"},
        ),
        time_columns=True,
    )
    assert _ints(days, "TIME") == [
        _ns("2000-01-01T12:00:00"),
        _ns("2000-01-03T00:00:00"),
    ]
    # TCTYPn names the column's scale; a non-standard name is converted
    # when listed.
    named = torchfits.table.read(
        _write(
            tmp_path / "c.fits",
            {"T_OBS": cols["TIME"]},
            {"TIMESYS": "UTC", "MJDREF": 59000.0, "TCTYP1": "TT"},
        ),
        time_columns=True,
    )
    assert named.schema.field("T_OBS").metadata[b"fits_timesys"] == b"TT"


def test_a_name_takes_the_time_keywords_of_the_table_hdu(tmp_path):
    # Image HDU 1 and table HDU 2 are both EVENTS: the rows come from the
    # table, so must MJDREF/TIMEUNIT (1995-10-11 came from the image's).
    path = str(tmp_path / "clash.fits")
    torchfits.HDUList(
        [
            torchfits.TensorHDU(torch.empty(0)),
            torchfits.TensorHDU(
                torch.zeros(2, 2),
                torchfits.Header(
                    {"EXTNAME": "EVENTS", "MJDREF": 50000.0, "TIMEUNIT": "d"}
                ),
            ),
            torchfits.TableHDU(
                {"TIME": torch.tensor([1.0], dtype=torch.float64)},
                header=torchfits.Header(
                    {"EXTNAME": "EVENTS", "MJDREF": 59000.0, "TIMEUNIT": "s"}
                ),
            ),
        ]
    ).write(path, overwrite=True)
    want = [_ns("2020-05-31T00:00:01")]
    assert _ints(torchfits.table.read(path, hdu=2, time_columns=True), "TIME") == want
    by_name = torchfits.table.read(path, hdu="EVENTS", time_columns=True)
    assert _ints(by_name, "TIME") == want
    assert by_name.schema.equals(
        torchfits.table.schema(path, hdu="EVENTS", time_columns=True)
    )


def test_scan_pandas_and_polars_paths(tmp_path):
    path = _write(
        tmp_path / "ev.fits",
        {"TIME": torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)},
        FERMI,
    )
    batches = list(torchfits.table.scan(path, time_columns=True, batch_size=2))
    assert [b.schema.field("TIME").type for b in batches] == [pa.timestamp("ns")] * 2
    pd = pytest.importorskip("pandas")
    frame = torchfits.table.to_pandas(path, time_columns=True)
    assert str(frame["TIME"].dtype) == "datetime64[ns]"
    assert frame.attrs["fits_time_scales"] == {"TIME": "TT"}
    assert frame["TIME"].iloc[0] == pd.Timestamp("2001-01-01T00:01:04.184")
    # An in-memory converted table keeps the scales too (attrs were {}).
    table = torchfits.table.read(path, time_columns=True)
    for memory in (
        torchfits.table.to_pandas(table),
        torchfits.table.to_pandas(table.to_batches()),
        next(torchfits.table.to_pandas(table, stream=True)),
    ):
        assert memory.attrs["fits_time_scales"] == {"TIME": "TT"}
        assert memory["TIME"].iloc[0] == frame["TIME"].iloc[0]
    pl = pytest.importorskip("polars")
    polars_frame = torchfits.table.to_polars(path, time_columns=True)
    assert polars_frame.schema["TIME"] == pl.Datetime("ns")


def test_reader_and_schema_take_time_columns(tmp_path):
    """``table.reader`` and ``table.schema`` take ``time_columns=`` like
    ``table.read`` / ``table.scan``: same values, same schema, also when a
    ``where=`` selects no row."""
    path = _write(
        tmp_path / "ev.fits",
        {"TIME": torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)},
        FERMI,
    )
    want = torchfits.table.read(path, time_columns=True)
    got = torchfits.table.reader(
        path, time_columns=True, include_fits_metadata=False, batch_size=2
    ).read_all()
    assert got.equals(want, check_metadata=True)
    empty = torchfits.table.reader(path, time_columns=True, where="TIME > 99")
    assert empty.schema.field("TIME").type == pa.timestamp("ns")
    assert empty.read_all().num_rows == 0
    assert torchfits.table.schema(path, time_columns=True).equals(
        want.schema, check_metadata=True
    )
    assert torchfits.table.schema(path).field("TIME").type == pa.float64()


def test_root_converters_take_a_header(tmp_path):
    path = _write(
        tmp_path / "ev.fits",
        {"TIME": torch.tensor([0.0], dtype=torch.float64)},
        FERMI,
    )
    cols, header = torchfits.table.read_torch(path, return_header=True)
    table = torchfits.to_arrow(cols, time_columns=True, header=header)
    assert _ints(table, "TIME") == [_ns("2001-01-01T00:01:04.184")]
    with pytest.raises(TypeError, match="needs header="):
        torchfits.to_arrow(cols, time_columns=True)
    pytest.importorskip("pandas")
    frame = torchfits.to_pandas(cols, time_columns=True, header=header)
    assert frame.attrs["fits_time_scales"] == {"TIME": "TT"}


def test_default_leaves_columns_as_stored(tmp_path):
    path = _write(
        tmp_path / "ev.fits", {"TIME": torch.tensor([1.0], dtype=torch.float64)}, FERMI
    )
    assert torchfits.table.read(path).schema.field("TIME").type == pa.float64()
    assert torchfits.table.read(path, time_columns=False).column(
        "TIME"
    ).to_pylist() == [1.0]


@pytest.mark.parametrize(
    "header,match",
    [
        ({"TIMESYS": "UT1"}, "TIMESYS = 'UT1' cannot be converted"),
        ({"TIMESYS": "LOCAL"}, "TIMESYS = 'LOCAL' cannot be converted"),
        ({"TIMESYS": "MARS"}, "not a FITS time scale"),
        ({"TIMESYS": "TT", "TIMEUNIT": "fortnight"}, "supported time units"),
        ({"TIMESYS": "UTC", "MJDREF": 40000.0}, "before 1972"),
        ({"TIMESYS": "TT", "JDREF": 0.0}, "outside the nanosecond timestamp range"),
    ],
)
def test_unrepresentable_times_are_refused(tmp_path, header, match):
    path = _write(
        tmp_path / "bad.fits",
        {"TIME": torch.tensor([1.0], dtype=torch.float64)},
        header,
    )
    with pytest.raises(ValueError, match=match):
        torchfits.table.read(path, time_columns=True)


def test_bad_column_requests(tmp_path):
    path = _write(
        tmp_path / "ev.fits",
        {"TIME": torch.tensor([1.0], dtype=torch.float64), "NAME": ["a"]},
        FERMI,
    )
    with pytest.raises(torchfits.UnknownColumnError, match="TIMES"):
        torchfits.table.read(path, time_columns=["TIMES"])
    with pytest.raises(TypeError, match="not a numeric column"):
        torchfits.table.read(path, time_columns=["NAME"])
    with pytest.raises(TypeError, match="time_columns must be"):
        torchfits.table.read(path, time_columns=3)
    with pytest.raises(TypeError, match="time_columns must be"):
        torchfits.table.scanner(path, columns=["TIME"], time_columns=3)


@pytest.mark.parametrize("api", ["scan", "reader", "scanner"])
def test_a_one_shot_spec_converts_every_batch(tmp_path, api):
    """A reader converts each batch with the spec: an iterator was used up by
    the first batch (``reader`` then refused the mixed schemas), and the
    scanner's projection used it up before the reader saw it."""
    path = _write(
        tmp_path / "ev.fits",
        {"TIME": torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64), "a": [1, 2, 3]},
        FERMI,
    )
    spec = iter(["TIME"])
    if api == "scan":
        batches = list(torchfits.table.scan(path, time_columns=spec, batch_size=1))
        assert len(batches) == 3
        types = {batch.schema.field("TIME").type for batch in batches}
    elif api == "reader":
        reader = torchfits.table.reader(path, time_columns=spec, batch_size=1)
        types = {reader.read_all().schema.field("TIME").type}
    else:
        scan = torchfits.table.scanner(path, columns=["a", "TIME"], time_columns=spec)
        types = {scan.to_table().schema.field("TIME").type}
    assert types == {pa.timestamp("ns")}


def test_leap_second_table_matches_erfa():
    erfa = pytest.importorskip("erfa")
    for (year, month, day), dat in _LEAP_SECONDS:
        assert erfa.dat(year, month, day, 0.0) == dat
    assert erfa.dat(2026, 1, 1, 0.0) == _LEAP_SECONDS[-1][1]


@pytest.mark.parametrize(
    "header",
    [
        {"TIMESYS": "TT", "MJDREF": 51910.00074287037, "TIMEUNIT": "s"},
        {"TIMESYS": "UTC", "MJDREF": 41500.5, "TIMEUNIT": "s"},
        {"TIMESYS": "UTC", "MJDREF": 50000.25, "TIMEUNIT": "d"},
        {"TIMESYS": "TDB", "JDREF": 2451545.0, "TIMEUNIT": "s"},
    ],
)
def test_matches_astropy_fits_time_reader(tmp_path, header):
    pytest.importorskip("astropy")
    from astropy.table import Table
    from astropy.time import Time

    rng = np.random.default_rng(3)
    scale = 5e8 if header["TIMEUNIT"] == "s" else 3000.0
    values = rng.uniform(0, scale, 40)
    path = _write(
        tmp_path / "t.fits",
        {"TIME": torch.tensor(values, dtype=torch.float64)},
        {**header, "TUNIT1": header["TIMEUNIT"]},
    )
    got = np.array(_ints(torchfits.table.read(path, time_columns=True), "TIME"))
    native = Table.read(path, astropy_native=True)["TIME"]
    assert isinstance(native, Time)
    expected = (
        native.datetime64.astype("datetime64[ns]") - np.datetime64("1970-01-01", "ns")
    ).astype(np.int64)
    assert np.abs(got - expected).max() <= 1
