"""``torchfits convert`` with several tables joins only what means the same, and what a
header says about the columns stays with them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import torchfits
from torchfits.cli.main import main

FORMATS = ["fits", "parquet", "csv", "votable"]
EVENTS = {"MJDREFI": 51910, "MJDREFF": 7.428703703703703e-4, "TIMESYS": "TT"}


def table(
    path: Path, header: dict[str, Any], *, unit: str | None = "Jy", **columns: Any
) -> str:
    columns = columns or {"FLUX": np.arange(3.0), "TIME": np.arange(3.0)}
    cards = dict(header)
    if unit is not None:
        cards["TUNIT1"] = unit
    torchfits.table.write(str(path), columns, header=cards, overwrite=True)
    return str(path)


def join(tmp_path: Path, form: str, *more: str) -> int:
    paths = [str(tmp_path / name) for name in ("a.fits", "b.fits")]
    out = tmp_path / "out"
    code = main(["convert", *paths, str(out), "--to", form, *more])
    assert out.exists() == (code == 0)
    return code


@pytest.mark.parametrize("form", FORMATS)
def test_other_units(tmp_path, capsys, form):
    """1000 mJy behind 2 Jy became 1000 Jy."""
    first = table(tmp_path / "a.fits", {}, unit="Jy")
    second = table(tmp_path / "b.fits", {}, unit="mJy")
    assert join(tmp_path, form) == 2
    said = capsys.readouterr().err
    assert f"{second}: column FLUX is in mJy, but in Jy in {first}" in said
    # Without the column, there is nothing to mix up.
    assert join(tmp_path, form, "-c", "TIME") == 0


@pytest.mark.parametrize("form", FORMATS)
@pytest.mark.parametrize(
    "header, said",
    [
        (EVENTS | {"MJDREFI": 50814}, "TT times in s from MJD 50814.00074287037"),
        (EVENTS | {"TIMESYS": "TDB"}, "TDB times in s from MJD 51910.00074287037"),
        (EVENTS | {"TIMEZERO": 100.0}, "TT times in s from MJD 51910.0019002"),
        ({}, "UTC times in s from MJD 0.0"),
        (EVENTS | {"TUNIT2": "d"}, "TT times in d from"),
        (EVENTS | {"TIMEUNIT": "min"}, "TT times in min from"),
    ],
)
def test_other_times(tmp_path, capsys, form, header, said):
    """Seconds since 1998 and since 2001 became one column."""
    table(tmp_path / "a.fits", EVENTS)
    table(tmp_path / "b.fits", header)
    assert join(tmp_path, form) == 2
    error = capsys.readouterr().err
    assert f"column TIME holds {said}" in error
    assert "but TT times in s from MJD 51910.00074287037" in error


@pytest.mark.parametrize(
    "header",
    [
        EVENTS,
        {"MJDREF": 51910 + 7.428703703703703e-4, "TIMESYS": "tt"},
        {"MJDREFI": 51909, "MJDREFF": 1.0007428703703703, "TIMESYS": "TDT"},
        EVENTS | {"TUNIT2": "s", "TIMEUNIT": "d"},
        {"JDREFI": 2451910, "JDREFF": 0.5007428703703703, "TIMESYS": "TT"},
        EVENTS | {"MJDREFI": 51909, "TIMEZERO": 86400.0},
    ],
)
def test_the_same_time_in_other_words(tmp_path, header):
    table(tmp_path / "a.fits", EVENTS)
    table(tmp_path / "b.fits", header)
    assert join(tmp_path, "fits") == 0
    joined = torchfits.table.read(str(tmp_path / "out"))
    assert joined["TIME"].to_pylist() == [0.0, 1.0, 2.0] * 2


def test_times_at_the_sun_and_at_the_earth(tmp_path, capsys):
    table(tmp_path / "a.fits", EVENTS | {"TREFPOS": "TOPOCENTER"})
    table(tmp_path / "b.fits", EVENTS | {"TREFPOS": "BARYCENTER"})
    assert join(tmp_path, "fits") == 2
    assert "at BARYCENTER, but" in capsys.readouterr().err
    # FITS looks at eight characters, and a place that is not given is unknown.
    for same in ("TOPOCENT", None):
        header = EVENTS if same is None else EVENTS | {"TREFPOS": same}
        table(tmp_path / "b.fits", header)
        assert join(tmp_path, "fits") == 0
        (tmp_path / "out").unlink()


def test_good_time_intervals_and_other_starts(tmp_path, capsys):
    """START is a time where its unit says so, and a pixel elsewhere."""
    rows = {"START": np.arange(2.0), "STOP": np.arange(2.0) + 1}
    table(tmp_path / "a.fits", EVENTS, unit="s", **rows)
    table(tmp_path / "b.fits", EVENTS | {"MJDREFI": 1}, unit="s", **rows)
    assert join(tmp_path, "fits") == 2
    assert "column START holds TT times in s from MJD 1.0007" in capsys.readouterr().err
    table(tmp_path / "a.fits", EVENTS, unit="pixel", STOPS=rows["STOP"], **rows)
    table(tmp_path / "b.fits", {}, unit="pixel", STOPS=rows["STOP"], **rows)
    assert join(tmp_path, "fits", "-c", "STOPS") == 0


def test_julian_dates_need_no_reference(tmp_path, capsys):
    rows = {"FLUX": np.arange(2.0), "MJD": np.arange(2.0) + 6e4}
    table(tmp_path / "a.fits", EVENTS, **rows)
    table(tmp_path / "b.fits", EVENTS | {"MJDREFI": 5}, **rows)
    assert join(tmp_path, "fits") == 0
    (tmp_path / "out").unlink()
    table(tmp_path / "b.fits", {}, **rows)
    assert join(tmp_path, "fits") == 2
    assert "column MJD holds UTC times in d, but TT times in d" in (
        capsys.readouterr().err
    )


def test_positions_of_other_pointings(tmp_path, capsys):
    """The X and Y of an event list are pixels of a plane that the header places."""
    sky = {"TCTYP1": "RA---TAN", "TCRPX1": 100.5, "TCRVL1": 83.6, "TCDLT1": -0.001}
    rows = {"X": np.arange(3.0), "PI": np.arange(3)}
    table(tmp_path / "a.fits", sky, unit="pixel", **rows)
    table(tmp_path / "b.fits", sky, unit="pixel", **rows)
    assert join(tmp_path, "fits") == 0
    (tmp_path / "out").unlink()
    table(tmp_path / "b.fits", sky | {"TCRVL1": 83.7}, unit="pixel", **rows)
    assert join(tmp_path, "fits") == 2
    assert "column X has TCRVL1 = 83.7, but TCRVL1 = 83.6 in" in capsys.readouterr().err
    assert join(tmp_path, "fits", "-c", "PI") == 0


def test_units_that_only_one_table_names(tmp_path):
    table(tmp_path / "a.fits", {}, unit=None)
    table(tmp_path / "b.fits", {}, unit="mJy")
    assert join(tmp_path, "csv") == 0


@pytest.fixture
def described(tmp_path):
    """A table whose header tells what the columns are."""
    fits = pytest.importorskip("astropy.io.fits")

    columns = [
        fits.Column("RA", "D", array=np.arange(3.0), unit="deg"),
        fits.Column("MAG", "E", array=np.arange(3.0), unit="mag", disp="F8.3"),
        fits.Column("N", "J", array=[1, -99, 3], null=-99),
        fits.Column("LONG", "PJ()", array=np.array([[1], [2, 3], []], dtype=object)),
    ]
    hdu = fits.BinTableHDU.from_columns(columns, name="CAT")
    comments = {
        "TTYPE1": "right ascension (ICRS)",
        "TUNIT1": "degrees of arc",
        "TTYPE2": "PSF magnitude",
        "TFORM2": "four bytes",
        "TNULL3": "not seen",
        "TTYPE4": "label for field   4",
    }
    for key, comment in comments.items():
        hdu.header.comments[key] = comment
    hdu.header["TNULLX"] = (3, "of somebody else")
    path = tmp_path / "described.fits"
    hdu.writeto(path)
    return path


def said_about(path: Path) -> dict[str, tuple[Any, str]]:
    header = torchfits.read_header(str(path), 1)
    return {card.key: (card.value, card.comment) for card in header.cards}


@pytest.mark.parametrize(
    "options, first, second",
    [
        (["-c", "RA,MAG"], 1, 2),
        (["-c", "MAG,RA"], 2, 1),
        (["-c", "MAG,RA", "-w", "RA > 0"], 2, 1),
        ([], 1, 2),  # with a column of variable length
    ],
)
def test_comments_of_columns_stay(tmp_path, described, options, first, second):
    """They tell what a column is, and were gone."""
    out = tmp_path / "out.fits"
    assert main(["convert", str(described), str(out), *options]) == 0
    cards = said_about(out)
    assert cards[f"TTYPE{first}"] == ("RA", "right ascension (ICRS)")
    assert cards[f"TUNIT{first}"] == ("deg", "degrees of arc")
    assert cards[f"TTYPE{second}"] == ("MAG", "PSF magnitude")
    assert cards[f"TFORM{second}"][1] == "four bytes"
    assert cards[f"TDISP{second}"][0] == "F8.3"
    assert cards["TNULLX"] == (3, "of somebody else")


def test_a_comment_with_the_number_of_a_column_goes(tmp_path, described):
    out = tmp_path / "out.fits"
    assert main(["convert", str(described), str(out), "-c", "LONG"]) == 0
    assert "4" not in said_about(out)["TTYPE1"][1]


def test_comments_of_columns_through_write(tmp_path, described):
    """A header that goes with the data annotates the columns of the same names."""
    header = torchfits.read_header(str(described), 1)
    data = torchfits.table.read(str(described), columns=["N", "RA"])
    out = tmp_path / "out.fits"
    torchfits.table.write(str(out), data, header=header)
    cards = said_about(out)
    assert cards["TTYPE1"][0] == "N"
    assert "right" not in cards["TTYPE1"][1]
    assert cards["TTYPE2"] == ("RA", "right ascension (ICRS)")
    renamed = data.rename_columns(["N", "DEC"])
    torchfits.table.write(str(out), renamed, header=header, overwrite=True)
    assert "right" not in said_about(out)["TTYPE2"][1]


KEPLER = {"TUNIT1": "BJD - 2454833", "TIMESYS": "TDB", "BJDREFI": 2454833}
TESS = {"TUNIT1": "BJD - 2457000, days", "TIMESYS": "TDB", "BJDREFI": 2457000}


@pytest.mark.parametrize("form", FORMATS)
@pytest.mark.parametrize(
    "header", [KEPLER, TESS, {"TUNIT1": "ticks", "MJDREF": 58849.0}]
)
def test_light_curves_with_a_date_in_their_unit(tmp_path, capsys, form, header):
    """Two of one mission were refused, as their unit is no unit of FITS."""
    for name in ("a.fits", "b.fits"):
        table(tmp_path / name, header, unit=None, TIME=np.arange(3.0))
    assert join(tmp_path, form) == 0, capsys.readouterr().err


@pytest.mark.parametrize(
    "header, said",
    [
        ({"TUNIT1": "ticks"}, "has no MJDREF, but MJDREF = 58849.0"),
        ({"MJDREF": 58849.0}, "has no TUNIT1, but TUNIT1 = 'ticks'"),
        ({"TUNIT1": "ticks", "MJDREF": 5.0}, "has MJDREF = 5.0, but MJDREF = 58849.0"),
    ],
)
def test_units_that_nobody_can_read(tmp_path, capsys, header, said):
    table(
        tmp_path / "a.fits",
        {"TUNIT1": "ticks", "MJDREF": 58849.0},
        unit=None,
        TIME=np.arange(3.0),
    )
    table(tmp_path / "b.fits", header, unit=None, TIME=np.arange(3.0))
    assert join(tmp_path, "fits") == 2
    assert f"column TIME {said} in" in capsys.readouterr().err


def test_light_curves_of_two_missions(tmp_path, capsys):
    table(tmp_path / "a.fits", KEPLER, unit=None, TIME=np.arange(3.0))
    table(tmp_path / "b.fits", TESS, unit=None, TIME=np.arange(3.0))
    assert join(tmp_path, "fits") == 2
    said = "column TIME is in BJD - 2457000, days, but in BJD - 2454833"
    assert said in capsys.readouterr().err


def three(tmp_path: Path, *headers: dict[str, Any], **columns: Any) -> int:
    paths = [
        table(tmp_path / f"{n}.fits", header, unit=None, **columns)
        for n, header in enumerate(headers)
    ]
    (tmp_path / "out.csv").unlink(missing_ok=True)
    return main(["convert", *paths, str(tmp_path / "out.csv")])


def test_a_table_without_a_unit_does_not_join_two_others(tmp_path, capsys):
    """Each table agreed with the first one, and Jy came behind mJy."""
    unit = [{}, {"TUNIT1": "Jy"}, {"TUNIT1": "mJy"}]
    for order in ([0, 1, 2], [1, 0, 2], [1, 2, 0]):
        assert three(tmp_path, *(unit[n] for n in order)) == 2, order
        assert "column FLUX is in mJy, but in Jy in" in capsys.readouterr().err
    assert three(tmp_path, {}, unit[1], {}, unit[1], {"TUNIT1": " Jy"}) == 0


@pytest.mark.parametrize(
    "one, other",
    [
        ("BJD - 2454833", "BJD - 2454833, days"),
        ("d", "day"),
        ("s", "sec"),
        ("hr", "h"),
        ("yr", "a"),
    ],
)
def test_the_same_times_in_other_words(tmp_path, one, other):
    times = {"TIME": np.arange(3.0)}
    assert three(tmp_path, {"TUNIT1": one}, {"TUNIT1": other}, **times) == 0


SKY = {
    **{"TCTYP1": "RA---TAN", "TCTYP2": "DEC--TAN", "TCRPX1": 5.0, "TCRPX2": 5.0},
    **{"TCRVL1": 10.0, "TCRVL2": 20.0, "TCDLT1": -0.1, "TCDLT2": 0.1},
}


@pytest.mark.parametrize(
    "header, other, said",
    [
        ({"TCROT2": 0.0}, {"TCROT2": 45.0}, "column Y has TCROT2 = 45.0, but TCROT2 ="),
        ({}, {"TCROT2": 45.0}, "column Y has TCROT2 = 45.0, but TCROT2 = 0.0"),
        ({}, {"TP1_2": 0.5}, "column X has pixels of the size -0.1 for X, -0.05 for Y"),
        ({}, {"TPC1_2": 0.5}, "column X has pixels of the size"),
        ({"TC1_1": 1.0, "TC1_2": 0.1}, {"TC1_1": 1.0}, "column X has pixels"),
        ({"RADESYS": "ICRS"}, {"RADESYS": "FK4"}, "places in FK4 1950.0, but in ICRS"),
        ({"RADESYS": "FK5"}, {"EQUINOX": 1950.0}, "places in FK4 1950.0, but in FK5"),
        ({"EQUINOX": 2000.0}, {"EQUINOX": 1975.0}, "places in FK4 1975.0, but in FK5"),
    ],
)
def test_planes_that_are_turned(tmp_path, capsys, header, other, said):
    """With another angle, the same X and Y are another place on the sky."""
    rows = {"X": np.arange(3.0), "Y": np.arange(3.0)}
    assert three(tmp_path, SKY | header, SKY | header, **rows) == 0
    assert three(tmp_path, SKY | header, SKY | other, **rows) == 2
    assert said in capsys.readouterr().err


def test_planes_that_are_the_same_in_other_words(tmp_path):
    rows = {"X": np.arange(3.0), "Y": np.arange(3.0)}
    for header in (
        {"TCROT2": 0.0},
        {"TP1_1": 1.0, "TPC2_2": 1.0, "TP1_2": 0.0},
        {"TC1_1": -0.1, "TC2_2": 0.1},
        {"RADESYS": "FK5"},
    ):
        assert three(tmp_path, SKY, SKY | header, **rows) == 0, header
    fk5 = [{"RADESYS": "FK5"}, {"RADECSYS": "FK5", "EQUINOX": 2000.0}]
    assert three(tmp_path, SKY | fk5[0], SKY | fk5[1], **rows) == 0
    # Of places in the galaxy, the frame says nothing.
    galaxy = SKY | {"TCTYP1": "GLON-TAN", "TCTYP2": "GLAT-TAN"}
    assert three(tmp_path, galaxy | {"RADESYS": "FK4"}, galaxy | fk5[0], **rows) == 0


def places(**cards: Any) -> dict[str, Any]:
    plane = {"TCTYP1": "RA---TAN", "TCTYP2": "DEC--TAN", "TCRVL1": 10.0, "TCRVL2": 5.0}
    return {**plane, "TCDLT1": -0.1, "TCDLT2": 0.1, **cards}


@pytest.mark.parametrize(
    ("header", "other", "said"),
    [
        ({"RADE1": "FK4"}, {"RADE1": "FK5"}, "places in FK4 1950.0"),
        ({"RADE1": "FK5"}, {"RADESYS": "FK4"}, "places in FK5 2000.0"),
        ({"RADE1": "FK5", "EQUI1": 1975.0}, {"RADE1": "FK5"}, "places in FK5 1975.0"),
        ({"LONP1": 90.0}, {"LONP1": 180.0}, "LONP1 = 90.0, but LONP1 = 180.0"),
    ],
)
def test_frames_of_columns(tmp_path, capsys, header, other, said):
    rows = {"X": np.arange(3.0), "Y": np.arange(3.0)}
    table(tmp_path / "a.fits", places(**other), unit=None, **rows)
    table(tmp_path / "b.fits", places(**header), unit=None, **rows)
    assert join(tmp_path, "fits") == 2
    assert said in capsys.readouterr().err
    table(tmp_path / "a.fits", places(**header), unit=None, **rows)
    assert join(tmp_path, "fits") == 0


def test_spectra_with_other_wavelengths(tmp_path, capsys):
    """The wavelength of each number in a cell is in cards for the whole column."""
    rows = {"S": np.arange(12.0).reshape(3, 4), "N": np.arange(3.0)}
    cards = {"1CTYP1": "WAVE", "1CRVL1": 400.0, "1CDLT1": 0.5, "1CRPX1": 1.0}
    table(tmp_path / "a.fits", cards, **rows)
    table(tmp_path / "b.fits", {**cards, "1CRVL1": 500.0}, **rows)
    assert join(tmp_path, "fits") == 2
    assert "1CRVLn = 500.0, but with 1CRVLn = 400.0" in capsys.readouterr().err
    assert join(tmp_path, "fits", "-c", "N") == 0
    table(tmp_path / "b.fits", cards, **rows)
    assert join(tmp_path, "fits") == 0


def test_days_at_the_sun_and_at_the_barycenter(tmp_path, capsys):
    """HJD and BJD differ by up to four seconds."""
    rows = {"TIME": np.arange(3.0)}
    table(tmp_path / "a.fits", {}, unit="BJD - 2457000, days", **rows)
    table(tmp_path / "b.fits", {}, unit="HJD - 2457000, days", **rows)
    assert join(tmp_path, "fits") == 2
    assert "in HJD - 2457000, days, but in BJD - 2457000" in capsys.readouterr().err
    # A unit in days and the place in a card of its own say the same.
    there = {"TREFPOS": "BARYCENTER", "MJDREFI": 56999, "MJDREFF": 0.5}
    table(tmp_path / "b.fits", {**there, "TREFPOS": "HELIOCENTER"}, unit="d", **rows)
    assert join(tmp_path, "fits") == 2
    table(tmp_path / "b.fits", there, unit="d", **rows)
    assert join(tmp_path, "fits") == 0


def test_the_same_places_with_other_columns_in_between(tmp_path):
    """``TPC1_2`` and ``TPC1_3`` are the same if the second column has the same name."""
    from torchfits._table.same_meaning import Meanings

    plane = places(TPC1_1=0.8, TPC1_2=-0.6, TPC2_1=0.6, TPC2_2=0.8, TDMIN1=1)
    rows = {"X": np.arange(3.0), "Y": np.arange(3.0)}
    first = table(tmp_path / "a.fits", plane, unit=None, **rows)
    second = table(tmp_path / "b.fits", {**plane, "TDMIN1": 2}, unit=None, **rows)
    torchfits.table.insert_column(second, "N", np.arange(3), index=1)
    assert torchfits.read_header(second, 1)["TPC1_3"] == -0.6
    one, other = (Meanings(torchfits.read_header(path, 1)) for path in (first, second))
    # Limits say nothing of what the numbers are, and nor does the place of a column.
    assert one.of("X") == other.of("X") and one.of("Y") == other.of("Y")
    third = table(tmp_path / "c.fits", {**plane, "TPC1_2": 0.6}, unit=None, **rows)
    assert Meanings(torchfits.read_header(third, 1)).of("X") != one.of("X")


def test_many_tables_are_compared_once_for_each_meaning(tmp_path, monkeypatch):
    """Each was compared with every other one that differed in any card."""
    from torchfits._table import same_meaning

    calls, difference = [], same_meaning.difference
    monkeypatch.setattr(
        same_meaning, "difference", lambda *of: calls.append(of) or difference(*of)
    )
    paths = [
        table(tmp_path / f"{n}.fits", {"TDMIN1": n, "TDMAX1": n + 5, "TUNIT2": "s"})
        for n in range(12)
    ]
    assert main(["convert", *paths, str(tmp_path / "out.fits")]) == 0
    assert not calls


@pytest.mark.parametrize(
    "one, other", [("erg/s/cm2", "erg s-1 cm**-2"), ("10**-16 erg/s", "10-16 erg.s-1")]
)
def test_one_unit_in_two_ways(tmp_path, one, other):
    pytest.importorskip("astropy.units")  # it knows which units are the same
    table(tmp_path / "a.fits", {}, unit=one)
    table(tmp_path / "b.fits", {}, unit=other)
    assert join(tmp_path, "fits") == 0


def test_a_primary_hdu_without_data_is_no_table(tmp_path, capsys):
    """It became a table without rows."""
    table(tmp_path / "a.fits", {})
    for form in FORMATS:
        out = tmp_path / "out"
        assert (
            main(
                ["convert", str(tmp_path / "a.fits"), str(out), "-e", "0", "--to", form]
            )
            == 3
        )
        assert "HDU 0 is not a table" in capsys.readouterr().err
        assert not out.exists()
