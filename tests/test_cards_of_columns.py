"""The cards that describe a column go with it when other columns come and go."""

from __future__ import annotations

import numpy as np
import pytest

import torchfits
from torchfits import table

fits = pytest.importorskip("astropy.io.fits")

# By the number of the column: what the standard has, also for a second coordinate
# system, and what VizieR and STILTS write.
STEMS = {
    "TUNIT": "m",
    "TDISP": "I7",
    "TLMIN": 0,
    "TLMAX": 99,
    "TDMIN": 1,
    "TDMAX": 8,
    "TCTYP": "RA---TAN",
    "TCUNI": "deg",
    "TCRPX": 5.5,
    "TCRVL": 10.25,
    "TCDLT": -0.5,
    "TCROT": 1.5,
    "TCRDE": 0.5,
    "TCSYE": 0.25,
    "TCNAM": "a name",
    "TRPOS": 2.5,
    "TCOMM": "what it is",
    "TUCD": "pos.eq.ra",
    "TUTYP": "a:b.c",
}
OF_OTHERS = {"TCTY2": "x", "TUCD": "y", "TUCD2AB": "z", "TIME2": 3, "TEMP2A": 4}


def cards_of(number: int) -> dict[str, object]:
    found = {f"{stem}{number}": value for stem, value in STEMS.items()}
    letters = ("TCTYP", "TCRPX", "TCRVL", "TCDLT", "TCNAM", "TCUNI", "TRPOS")
    return found | {f"{stem}{number}B": STEMS[stem] for stem in letters}


@pytest.fixture
def path(tmp_path) -> str:
    """Three columns. The one in the middle has all of these cards."""
    path = str(tmp_path / "t.fits")
    rows = {name: np.arange(4) for name in "ABC"}
    table.write(path, rows, header={**cards_of(2), **OF_OTHERS})
    check(path, 2)
    return path


def check(path: str, number: int | None) -> None:
    header = torchfits.read_header(path, 1)
    known = fits.getheader(path, 1)
    names = [header[f"TTYPE{n}"] for n in range(1, header["TFIELDS"] + 1)]
    assert number is None or names[number - 1] == "B"
    expected = {} if number is None else cards_of(number)
    begin = tuple(STEMS)
    found = {key: header[key] for key in header if key.startswith(begin)}
    assert found == expected | {k: v for k, v in OF_OTHERS.items() if k in found}
    for key, value in (expected | OF_OTHERS).items():
        assert header[key] == known[key] == value, key


def test_a_new_column_in_front(path):
    table.insert_column(path, "NEW", np.arange(4), index=0)
    check(path, 3)
    table.insert_column(path, "LAST", np.arange(4))
    check(path, 3)


@pytest.mark.parametrize(
    "gone, number", [("A", 1), ("C", 2), ("B", None), ("AC", 1), ("AB", None)]
)
def test_columns_that_go(path, gone, number):
    table.drop_columns(path, list(gone))
    check(path, number)


def test_a_table_with_two_digits(tmp_path):
    path = str(tmp_path / "t.fits")
    rows = {f"C{n}": np.arange(4) for n in range(1, 13)}
    rows["B"] = rows.pop("C10")  # the last one
    table.write(path, rows, header={**cards_of(12), **OF_OTHERS})
    table.drop_columns(path, ["C1", "C2"])
    check(path, 10)
    table.drop_columns(path, ["C3"])
    check(path, 9)
    table.insert_column(path, "NEW", np.arange(4), index=0)
    check(path, 10)


def test_a_copy_with_fewer_columns(path, tmp_path):
    other = str(tmp_path / "other.fits")
    with torchfits.open(path) as file:
        file[1].select(["C", "B"]).materialize().to_fits(other)
    header = torchfits.read_header(other, 1)
    number = 1 + (header["TTYPE1"] != "B")
    check(other, number)


# About a plane that two columns span, a parameter of a column, and the images in one.
OF_COLUMN_2 = {
    "TPC2_1": 0.6,
    "TP1_2A": -0.6,
    "TCD2_2": 0.9,
    "TC2_1B": 0.1,
    "TPV2_1": 1.25,
    "TV2_3A": 1.5,
    "TPS2_0": "text",
    "TS2_1": "more",
    "TCRD2": 0.01,
    "TCSY2C": 0.02,
    "TCNA2": "axis",
    "TWCS2": "system",
    "TRDIR2": "TOPOCENT",
    "TCTY2A": "DEC--TAN",
    "TCRV2A": 5.0,
    "1CTYP2": "FREQ",
    "2CRPX2A": 1.0,
    "12CD2": 0.5,
    "21PC2A": 0.25,
    "1PV2_1": 7.0,
    "2V2_1A": 8.0,
    "1CRV2B": 9.0,
}
# They look like it, and are cards of somebody else.
NOT_OF_COLUMNS = {
    "TP2": 1,
    "TC2": 2,
    "TV2": 3,
    "TS2": 4,
    "TPV2": 5,
    "TCTY2": 6,
    "2S2": 7,
    "TP2_": 8,
    "T2_1": 9,
    "TPC_2": 10,
    "PC2_1": 11,
    "TPV2_123": 12,
    "10PC2": 13,
}


def as_column(key: str, to: int, first: int = 1) -> str:
    """The name of a card of column 2, if that one is *to*, and column 1 is *first*."""
    pairs = {
        "TPC2_1": f"TPC{to}_{first}",
        "TP1_2A": f"TP{first}_{to}A",
        "TCD2_2": f"TCD{to}_{to}",
        "TC2_1B": f"TC{to}_{first}B",
    }
    if key in pairs:
        return pairs[key]
    axes, rest = (key[:2], key[2:]) if key[:2].isdigit() else (key[:1], key[1:])
    return axes + rest.replace("2", str(to), 1)


def check_others(path: str, to: int | None, first: int | None = 1) -> None:
    header = torchfits.read_header(path, 1)
    known = fits.getheader(path, 1)
    expected = dict(NOT_OF_COLUMNS)
    for key, value in OF_COLUMN_2.items():
        is_gone = to is None or first is None and as_column(key, 7, 8).find("8") > 0
        if not is_gone:
            expected[as_column(key, to, first or 0)] = value
    found = {
        key: header[key]
        for key in header
        if key in expected or key in OF_COLUMN_2 or "_" in key
    }
    assert found == expected
    assert all(known[key] == value for key, value in expected.items())


@pytest.fixture
def plane(tmp_path) -> str:
    path = str(tmp_path / "plane.fits")
    rows = {name: np.arange(4) for name in "ABC"}
    table.write(path, rows, header={**OF_COLUMN_2, **NOT_OF_COLUMNS})
    check_others(path, 2)
    return path


def test_cards_of_two_columns_and_of_images(plane, tmp_path):
    table.insert_column(plane, "NEW", np.arange(4), index=0)
    check_others(plane, 3, 2)
    table.insert_column(plane, "BETWEEN", np.arange(4), index=2)
    check_others(plane, 4, 2)
    table.drop_columns(plane, ["NEW"])
    check_others(plane, 3, 1)
    other = str(tmp_path / "other.fits")
    rows = torchfits.table.read(plane, 1)
    header = torchfits.read_header(plane, 1)
    table.write(other, rows.select(["B", "C", "A"]), header=header)
    check_others(other, 1, 3)
    table.drop_columns(plane, ["A"])
    check_others(plane, 2, None)
    table.drop_columns(plane, ["B"])
    check_others(plane, None)


def test_names_that_get_too_long_take_the_short_ones(tmp_path):
    """There are eight characters for TPC9_10 and for the number 100."""
    path = str(tmp_path / "t.fits")
    rows = {f"C{n}": np.arange(2) for n in range(1, 100)}
    cards = {"TPC98_99": 0.5, "TCTYP99A": "RA---TAN", "TPV99_1A": 2.5, "TCRVL99": 1.0}
    table.write(path, rows, header=cards)
    table.insert_column(path, "NEW", np.arange(2), index=0)
    header = torchfits.read_header(path, 1)
    expected = {"TP99_100": 0.5, "TCTY100A": "RA---TAN", "TV100_1A": 2.5}
    expected["TCRVL100"] = 1.0
    assert {key: header.get(key) for key in expected} == expected
    assert not cards.keys() & set(header)
    table.drop_columns(path, ["NEW"])
    header = torchfits.read_header(path, 1)
    assert header["TP98_99"] == 0.5 and header["TCTY99A"] == "RA---TAN"


def test_an_event_list_that_is_turned_stays_where_it_is(tmp_path):
    """Astropy says where a pixel is, whatever the order of the columns."""
    from astropy.wcs import WCS

    cards = {
        **{"TCTYP1": "RA---TAN", "TCTYP2": "DEC--TAN", "TCUNI1": "deg"},
        **{"TCUNI2": "deg", "TCRPX1": 50.5, "TCRPX2": 60.5, "TCRVL1": 10.0},
        **{"TCRVL2": 20.0, "TCDLT1": -0.1, "TCDLT2": 0.1, "TP1_1": 0.8},
        **{"TP1_2": -0.6, "TP2_1": 0.6, "TP2_2": 0.8},
    }
    first, other = str(tmp_path / "a.fits"), str(tmp_path / "b.fits")
    table.write(first, {name: np.arange(4.0) for name in "XYT"}, header=cards)

    def place(path: str) -> np.ndarray:
        header = fits.getheader(path, 1)
        names = [header[f"TTYPE{n}"] for n in range(1, header["TFIELDS"] + 1)]
        x, y = names.index("X") + 1, names.index("Y") + 1
        plane = WCS(header, keysel=["pixel"], colsel=[x, y])
        pixel = (100.0, 50.0) if x < y else (50.0, 100.0)
        found = plane.wcs_pix2world([pixel], 1)[0]
        return found if x < y else found[::-1]

    expected = place(first)
    rows = table.read(first, 1).select(["Y", "T", "X"])
    table.write(other, rows, header=torchfits.read_header(first, 1))
    np.testing.assert_allclose(place(other), expected, rtol=1e-12)
    table.drop_columns(other, ["T"])
    table.insert_column(other, "NEW", np.arange(4), index=0)
    np.testing.assert_allclose(place(other), expected, rtol=1e-12)


# Table 22 names these without a T or an axis in front.
FRAME = {
    **{"LONP2": 90.0, "LATP2A": 45.0, "RADE2": "FK4", "EQUI2": 1950.0, "WCAX2A": 2},
    **{"WCSN2": "a name", "SPEC2B": "BARYCENT", "SSYS2": "LSRK", "SOBS2": "TOPOCENT"},
    **{"SSRC2": "LSRK", "VSYS2A": 1.5, "ZSOU2": 0.5, "VANG2": 10.0, "RFRQ2": 1.42e9},
    **{"RWAV2": 0.21, "MJDOB2": 51544.0, "MJDA2": 51544.5, "DAVG2": "2000-01-01"},
    **{"DOBS2": "2000-01-02", "OBSGX2": 1.0, "OBSGY2": 2.0, "OBSGZ2": 3.0},
}


@pytest.mark.parametrize(
    "axis", ["1CTYP2", "TCRVL2", "1CRV2A", "2CRPX2", "TCTY2B", None]
)
def test_the_frame_of_a_column_goes_with_its_axes(tmp_path, axis):
    path, out = str(tmp_path / "t.fits"), str(tmp_path / "out.fits")
    rows = {name: np.arange(4.0) for name in "ABC"}
    other = {"RADE7": "ICRS", "SPEC5": "a spectrum", "EQUIP2": "x", "LONP22": 1.0}
    axes = {} if axis is None else {axis: "RA---TAN" if "CT" in axis else 1.0}
    table.write(path, rows, header={**axes, **FRAME, **other})

    def check(path: str, number: int | None) -> None:
        header = torchfits.read_header(path, 1)
        to = 2 if axis is None else number
        expected = (
            {}
            if to is None
            else {key.replace("2", str(to)): value for key, value in FRAME.items()}
        )
        assert {key: header.get(key) for key in expected} == expected
        assert {key: header.get(key) for key in other} == other
        assert to == 2 or not FRAME.keys() & set(header)

    check(path, 2)
    table.insert_column(path, "NEW", np.arange(4), index=0)
    check(path, 3)
    table.drop_columns(path, ["NEW"])
    check(path, 2)
    table.drop_columns(path, ["A"])
    check(path, 1)
    with torchfits.open(path) as file:
        file[1].select(["C", "B"]).materialize().to_fits(out)
    names = torchfits.read_header(out, 1)
    check(out, 1 if names["TTYPE1"] == "B" else 2)
    table.drop_columns(path, ["B"])
    check(path, None)


def test_the_frame_of_images_after_a_change(tmp_path):
    """Astropy says where a pixel is. The image lost its pole and its equinox."""
    from astropy.wcs import WCS

    path = str(tmp_path / "t.fits")
    cards = {
        **{"1CTYP2": "RA---TAN", "2CTYP2": "DEC--TAN", "1CRVL2": 10.0, "2CRVL2": 20.0},
        **{"1CRPX2": 2.0, "2CRPX2": 2.0, "1CDLT2": -0.1, "2CDLT2": 0.1},
        **{"1CUNI2": "deg", "2CUNI2": "deg"},
        **{"LONP2": 90.0, "RADE2": "FK4", "EQUI2": 1950.0},
    }
    images = np.arange(24.0).reshape(2, 3, 4)
    table.write(path, {"A": [1, 2], "I": images}, header={**cards, "TDIM2": "(4,3)"})

    def places(number: int) -> tuple[str, np.ndarray]:
        header = fits.getheader(path, 1)
        image = fits.Header()
        image["NAXIS"] = 2
        long = {"CTYP": "CTYPE", "CRVL": "CRVAL", "CRPX": "CRPIX", "CDLT": "CDELT"}
        for key, name in {**long, "CUNI": "CUNIT"}.items():
            for axis in "12":
                image[f"{name}{axis}"] = header[f"{axis}{key}{number}"]
        for key, name in ("LONP", "LONPOLE"), ("RADE", "RADESYS"), ("EQUI", "EQUINOX"):
            image[name] = header[f"{key}{number}"]
        wcs = WCS(image)
        return wcs.wcs.radesys, wcs.all_pix2world([[5, 1]], 1)

    frame, before = places(2)
    table.drop_columns(path, ["A"])
    assert places(1)[0] == frame == "FK4"
    np.testing.assert_array_equal(places(1)[1], before)


def test_cards_of_images_that_get_too_long(tmp_path):
    """They became ``HIERARCH 1CTYP100A``, in which nobody looks for coordinates."""
    path = str(tmp_path / "t.fits")
    rows = {f"C{n}": np.arange(2) for n in range(1, 100)}
    cards = {
        **{"1CTYP99A": "RA---TAN", "1CUNI99A": "deg", "2CRPX99A": 1.5},
        **{"1CRVL99A": 10.0, "2CDLT99A": 0.5, "1PV99_12": 2.0, "2PS99_12": "text"},
        **{"TCNAM99A": "name", "TCRDE99A": 0.25, "TCSYE99A": 0.125},
    }
    table.write(path, rows, header=cards)
    table.insert_column(path, "NEW", np.arange(2), index=0)
    short = {
        **{"1CTY100A": "RA---TAN", "1CUN100A": "deg", "2CRP100A": 1.5},
        **{"1CRV100A": 10.0, "2CDE100A": 0.5, "1V100_12": 2.0, "2S100_12": "text"},
        **{"TCNA100A": "name", "TCRD100A": 0.25, "TCSY100A": 0.125},
    }
    header = fits.getheader(path, 1)
    assert {key: header.get(key) for key in short} == short
    assert not any("HIERARCH" in str(card) for card in header.cards)
    table.drop_columns(path, ["NEW"])
    header = torchfits.read_header(path, 1)
    expected = {key.replace("100", "99"): value for key, value in short.items()}
    assert {key: header.get(key) for key in expected} == expected


def test_a_long_description_goes_as_a_whole(tmp_path):
    """Its CONTINUE cards, too, and nothing of the next column."""
    path = str(tmp_path / "t.fits")
    texts = {f"TCOMM{n}": f"{n} is " + "long " * 40 for n in (1, 2, 3)}
    table.write(path, {name: np.arange(4) for name in "ABC"}, header=texts)
    table.drop_columns(path, ["B"])
    header = torchfits.read_header(path, 1)
    assert header["TCOMM1"].split() == texts["TCOMM1"].split()
    assert header["TCOMM2"].split() == texts["TCOMM3"].split()
    assert "TCOMM3" not in header
    with open(path, "rb") as file:
        assert file.read().count(b"CONTINUE") == 2 * 3


def test_the_descriptions_stay_with_astropy(path):
    fits = pytest.importorskip("astropy.io.fits")
    table.drop_columns(path, ["A"])
    header = fits.getheader(path, 1)
    assert {key: header[key] for key in cards_of(1)} == cards_of(1)
