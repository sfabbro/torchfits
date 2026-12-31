"""An HDU of an opened file goes into another one with the bytes that it has."""

import gzip
import pickle
import random
import shutil

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table
from torchfits._io_engine import _hdu_copies
from torchfits._io_engine._hdu_splice import scan_hdus

fits = pytest.importorskip("astropy.io.fits")

pytestmark = pytest.mark.filterwarnings(
    "ignore::astropy.utils.exceptions.AstropyWarning"
)

NAMES = ["PRIMARY", "SCALED", "TEXT", "RAGGED", "TILES", "IMAGE"]


def _file(path, *, is_odd=True):
    """A file with something in each HDU that no reader shows. It can also be an *odd*
    one, with parts that no writer accepts."""
    primary = fits.PrimaryHDU(np.arange(12, dtype="i2").reshape(3, 4))
    primary.header["OBSERVER"] = ("Hubble", "who was there")
    primary.header["IPPS_B"] = 1
    primary.header["GAIN"] = (1.50, "e/ADU")
    ints = fits.Column("A", "1J", array=[1, 2, 3])
    nothing = fits.Column("NOTHING", "0D", array=np.zeros((3, 0)))
    scaled = fits.BinTableHDU.from_columns(
        [ints, nothing] if is_odd else [ints], name="SCALED"
    )
    scaled.header["TSCAL1"], scaled.header["TZERO1"] = 2.0, 1.0
    for value in ("one", "two"):
        scaled.header.append(("OBS_ID", value), end=True)
    text = fits.TableHDU.from_columns(
        [
            fits.Column("N", "I6", array=[4, 5]),
            fits.Column("S", "A3", array=["x", "yz"]),
        ],
        name="TEXT",
    )
    lists = np.array([np.arange(n, dtype="i4") for n in (2, 0, 3)], dtype=object)
    ragged = fits.BinTableHDU.from_columns(
        [
            fits.Column("L", "PJ()", array=lists),
            fits.Column("B", "3A", array=["a", "xyz", "c"]),
        ],
        name="RAGGED",
    )
    ragged.header["TUNIT1"] = "adu"
    tiles = fits.CompImageHDU(np.arange(400, dtype="i4").reshape(20, 20), name="TILES")
    tiles.header["GAIN"] = (2.5, "e/ADU")
    image = fits.ImageHDU(np.arange(6, dtype="f4").reshape(2, 3), name="IMAGE")
    image.header["HISTORY"] = "first"
    image.header["GAIN"] = 3.5
    image.header["HISTORY"] = "second"
    hdus = [primary, scaled, text, ragged, tiles, image]
    fits.HDUList(hdus).writeto(path, output_verify="ignore")
    if not is_odd:
        return str(path)
    # A keyword that FITS does not know, and bytes that are no text.
    data = bytearray(path.read_bytes())
    at = data.index(b"IPPS_B  =")
    data[at : at + 9] = b"IPPS-B/P="
    at = data.index(b"xyz")
    data[at : at + 3] = b"\xff\0\1"
    path.write_bytes(bytes(data))
    return str(path)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    return _file(tmp_path_factory.mktemp("made") / "made.fits")


@pytest.fixture
def path(made, tmp_path):
    return shutil.copy(made, tmp_path / "old.fits")


@pytest.fixture
def usual(tmp_path):
    return _file(tmp_path / "usual.fits", is_odd=False)


def _hdus(path):
    """The header and the data of each HDU, as they are in the file."""
    data = (
        gzip.open(path).read() if str(path).endswith(".gz") else open(path, "rb").read()
    )
    return [(raw, data[at:end]) for _, at, end, raw in scan_hdus(str(path))]


def _cards(raw):
    return [
        raw[at : at + 80] for at in range(0, len(raw), 80) if raw[at : at + 80].strip()
    ]


def test_a_list_that_nobody_changed_is_a_copy(path, tmp_path):
    new = str(tmp_path / "new.fits")
    with torchfits.open(path) as hdul:
        assert [hdu.name for hdu in hdul] == NAMES
        # Looking at them changes nothing.
        hdul[0].to_tensor()
        assert hdul["SCALED"].read()["A"].tolist() == [3, 5, 7]
        assert hdul["TILES"].header["GAIN"] == 2.5
        hdul.write(new)
    assert open(new, "rb").read() == open(path, "rb").read()


@pytest.mark.parametrize("wrapped", ["old", "new"])
def test_files_that_are_packed_as_a_whole(path, tmp_path, wrapped):
    data = open(path, "rb").read()
    old, new = path, str(tmp_path / "new.fits")
    if wrapped == "old":
        old = str(tmp_path / "old.fits.gz")
        with gzip.open(old, "wb") as file:
            file.write(data)
    else:
        new += ".gz"
    with torchfits.open(old) as hdul:
        hdul.write(new)
        hdul[5].header["GAIN"] = 4.5
        hdul.write(new, overwrite=True)
    assert _hdus(new)[:5] == _hdus(path)[:5]
    assert torchfits.read_header(new, 5)["GAIN"] == 4.5


def test_hdus_at_other_places(path, tmp_path):
    new = str(tmp_path / "new.fits")
    old = _hdus(path)
    with torchfits.open(path) as hdul:
        torchfits.HDUList([hdul[5], hdul[0], hdul[1], hdul[4]]).write(new)
    image, primary, *others = _hdus(new)
    assert others == [old[1], old[4]]
    assert (image[1], primary[1]) == (old[5][1], old[0][1])
    with fits.open(new) as hdul:
        assert hdul[0].header["SIMPLE"] and hdul[0].header["HISTORY"][1] == "second"
        assert hdul[1].header["XTENSION"] == "IMAGE"
        assert hdul[1].header["OBSERVER"] == "Hubble"
    assert b"IPPS-B/P=" in primary[0]

    # A table needs another HDU in front of it, and so do tiles. Those are pixels then.
    with torchfits.open(path) as hdul:
        torchfits.HDUList([hdul[2], hdul[1]]).write(new, overwrite=True)
        assert _hdus(new)[1:] == [old[2], old[1]]
        torchfits.HDUList([hdul[4], hdul[1]]).write(new, overwrite=True)
    assert _hdus(new)[1:] == [old[1]]
    assert torchfits.read_header(new, 0)["GAIN"] == 2.5
    assert torchfits.read(new).tolist() == np.arange(400).reshape(20, 20).tolist()


def test_new_hdus_between_those_of_a_file(path, tmp_path):
    new = str(tmp_path / "new.fits")
    old = _hdus(path)
    with torchfits.open(path) as hdul:
        hdus = [
            hdul[0],
            torchfits.TensorHDU(torch.ones(2, 2), header={"EXTNAME": "ONES"}),
            hdul[1],
            hdul[2],
            torchfits.TableHDU({"X": torch.arange(3)}, header={"EXTNAME": "X"}),
            hdul[4],
        ]
        torchfits.HDUList(hdus).write(new)
    found = _hdus(new)
    assert [found[at] for at in (0, 2, 3, 5)] == [old[at] for at in (0, 1, 2, 4)]
    assert torchfits.read(new, hdu="ONES").tolist() == [[1, 1], [1, 1]]
    assert torchfits.read(new, hdu="X")["X"].tolist() == [0, 1, 2]


def test_a_part_of_a_table_is_not_the_table(usual, tmp_path):
    new = str(tmp_path / "new.fits")
    with torchfits.open(usual) as hdul:
        torchfits.HDUList([hdul[0], hdul[1].head(2), hdul[1].select(["A"])]).write(new)
    assert torchfits.read(new, hdu=1)["A"].tolist() == [3, 5]
    assert torchfits.read_header(new, 2)["TFIELDS"] == 1


# ---- changed headers ----


@pytest.mark.parametrize("hdu", range(6))
def test_only_changed_cards_are_new(path, tmp_path, hdu):
    new = str(tmp_path / "new.fits")
    old = _hdus(path)
    with torchfits.open(path) as hdul:
        header = hdul[hdu].header
        first = next(card.key for card in header.cards if card.key.startswith("NAXIS"))
        header["NEW"] = (5, "a new one")
        header["LONG"] = "0123456789" * 12
        header["HISTORY"] = "written again"
        header[first] = header[first]
        if "GAIN" in header:
            del header["GAIN"]
        given = list(header.cards)
        hdul.write(new)
    found = _hdus(new)
    assert [data for _, data in found] == [data for _, data in old]
    assert found[:hdu] + found[hdu + 1 :] == old[:hdu] + old[hdu + 1 :]
    shown = torchfits.read_header(new, hdu).cards
    assert [card for card in shown if card.key != "LONGSTRN"] == given
    kept = [card for card in _cards(old[hdu][0]) if not card.startswith(b"GAIN ")]
    cards = _cards(found[hdu][0])
    assert cards[: len(kept) - 1] == kept[:-1]
    assert cards.count(b"NEW     =                    5 / a new one".ljust(80)) == 1


@pytest.mark.parametrize("hdu", range(6))
def test_any_change_of_the_cards(path, tmp_path, hdu):
    """What was changed is what a reader finds, in the same order."""
    derived = ("SIMPLE XTENSION BITPIX NAXIS PCOUNT GCOUNT EXTEND TFIELDS "
               "TFORM TTYPE TBCOL TSCAL TZERO EXTNAME IPPS").split()  # fmt: skip
    chance = random.Random(hdu)
    data = [data for _, data in _hdus(path)]
    for turn in range(40):
        with torchfits.open(path) as hdul:
            header = hdul[hdu].header
            for _ in range(chance.randrange(1, 8)):
                own = [card.key for card in header.cards]
                own = [key for key in own if not key.startswith(tuple(derived))]
                way = chance.randrange(5)
                if way == 0 and own:
                    header.remove(chance.choice(own))
                elif way == 1 and own:
                    header[chance.choice(own)] = chance.choice(["x", "it's", "y" * 70])
                elif way == 2:
                    header[f"KEY{chance.randrange(5)}"] = chance.choice(
                        [True, 1, 1.0, -0.0, None, 1e300, 2 + 1j, 2**70, ""]
                    )
                elif way == 3:
                    header.append(("TWICE", chance.randrange(3)))
                else:
                    first = 1 + next(
                        at
                        for at, card in reversed(list(enumerate(header.cards)))
                        if card.key.startswith(("NAXIS", "PCOUNT", "GCOUNT", "TFIELDS"))
                    )
                    at = chance.randrange(first, len(header.cards) + 1)
                    header.insert(at, ("A VERY LONG KEY", chance.random(), "why"))
            given = [(*card, repr(card.value)) for card in header.cards]
            new = str(tmp_path / f"{turn}.fits")
            hdul.write(new)
        found = torchfits.read_header(new, hdu).cards
        found = [(*card, repr(card.value)) for card in found if card.key != "LONGSTRN"]
        assert found == given
        assert [data for _, data in _hdus(new)] == data


def test_a_value_of_another_type_is_another_value(tmp_path):
    old, new = str(tmp_path / "old.fits"), str(tmp_path / "new.fits")
    torchfits.write(old, torch.zeros(2), header={"A": 1, "B": 0.0, "C": 1, "D": 1.0})
    with torchfits.open(old) as hdul:
        hdul[0].header.update({"A": True, "B": -0.0, "C": 1.0, "D": 1})
        hdul.write(new)
    header = torchfits.read_header(new)
    assert [repr(header[key]) for key in "ABCD"] == ["True", "-0.0", "1.0", "1"]


def test_what_the_data_say_stays(path, tmp_path):
    new = str(tmp_path / "new.fits")
    with torchfits.open(path) as hdul:
        hdul[0].header["NAXIS1"] = 400
        hdul[0].header["BITPIX"] = -64
        hdul[1].header["TFORM1"] = "1D"
        hdul[1].header["TSCAL1"] = 77.0
        del hdul[2].header["TBCOL1"]
        hdul[4].header["ZCMPTYPE"] = "GZIP_1"
        hdul[5].header.clear()
        hdul.write(new)
    old, found = _hdus(path), _hdus(new)
    assert found[:5] == old[:5]
    assert found[5][1] == old[5][1]
    assert [card[:8].strip() for card in _cards(found[5][0])] == [
        b"XTENSION", b"BITPIX", b"NAXIS", b"NAXIS1", b"NAXIS2", b"PCOUNT", b"GCOUNT", b"END"
    ]  # fmt: skip


def test_scales_of_an_image_are_for_its_stored_pixels(path, tmp_path):
    new = str(tmp_path / "new.fits")
    with torchfits.open(path) as hdul:
        for hdu in (0, 4):
            hdul[hdu].header["BSCALE"] = 2.0
            hdul[hdu].header["BZERO"] = 1.0
        hdul.write(new)
    for hdu in (0, 4):
        with torchfits.open(path) as hdul:
            pixels = hdul[hdu].to_tensor().double()
        assert torch.equal(torchfits.read(new, hdu=hdu).double(), 2 * pixels + 1)


def test_another_null_of_a_column(usual, tmp_path):
    new = str(tmp_path / "new.fits")
    with torchfits.open(usual) as hdul:
        hdul[1].header["TNULL1"] = 2  # the stored value, of 5
        hdul.write(new)
    # The column is written anew, so its cells say what they said before.
    assert table.read(new, hdu=1)["A"].to_pylist() == [3, 5, 7]


@pytest.mark.parametrize("hdu", [1, 4, 5])
def test_checksums_follow_a_change(path, tmp_path, hdu):
    new = str(tmp_path / "new.fits")
    with torchfits.open(path) as hdul:
        hdul.write(new)
    torchfits.write_checksums(new, hdu)
    old = _hdus(new)
    with torchfits.open(new) as hdul:
        hdul[hdu].header["GAIN"] = 9
        hdul.write(new, overwrite=True)
        assert hdul[hdu].header["GAIN"] == 9
    assert torchfits.read_header(new, hdu)["GAIN"] == 9
    assert torchfits.verify_checksums(new, hdu)["ok"]
    assert "CHECKSUM" not in torchfits.read_header(new, 0)
    assert _hdus(new)[hdu][1] == old[hdu][1]

    with torchfits.open(new) as hdul:
        if "CHECKSUM" in hdul[hdu].header:  # that of the tiles is not one of the image
            del hdul[hdu].header["CHECKSUM"]
            hdul.write(new, overwrite=True)
            assert "CHECKSUM" not in torchfits.read_header(new, hdu)


def test_checksums_for_all(path, tmp_path):
    new = str(tmp_path / "new.fits")
    with torchfits.open(path) as hdul:
        torchfits.write(new, hdul, checksum=True)
        for hdu in range(len(hdul)):
            assert torchfits.verify_checksums(new, hdu)["ok"]
    with torchfits.open(path) as hdul:
        torchfits.write(
            new, torchfits.HDUList([hdul[1]]), checksum=True, overwrite=True
        )
    assert torchfits.verify_checksums(new, 1)["ok"]


def test_cards_for_the_first_hdu(path, tmp_path):
    new = str(tmp_path / "new.fits")
    old = _hdus(path)
    with torchfits.open(path) as hdul:
        torchfits.write(new, hdul, header={"OBSERVER": "Kepler", "NAXIS1": 99})
        assert hdul[0].header["OBSERVER"] == "Hubble"
    found = _hdus(new)
    assert found[1:] == old[1:] and found[0][1] == old[0][1]
    header = torchfits.read_header(new)
    assert (header["OBSERVER"], header["NAXIS1"]) == ("Kepler", 4)
    assert header.card("OBSERVER").comment == "who was there"
    with pytest.raises(ValueError, match="keyword"):
        with torchfits.open(path) as hdul:
            torchfits.write(new, hdul, header={"BAD=KEY": 1}, overwrite=True)
    assert _hdus(new) == found


def test_an_inherited_header(usual, tmp_path):
    path, new = usual, str(tmp_path / "new.fits")
    torchfits.update_header(path, {"INHERIT": True}, hdu=5)
    with torchfits.open(path, inherit=True) as hdul:
        assert hdul[5].header["OBSERVER"] == "Hubble"
        hdul.write(new)
    assert torchfits.read_header(new, 5)["OBSERVER"] == "Hubble"
    assert [data for _, data in _hdus(new)] == [data for _, data in _hdus(path)]


# ---- random groups ----


def _groups(path):
    data = np.arange(24, dtype="f4").reshape(4, 1, 2, 3)
    values = fits.GroupData(
        data,
        bitpix=16,
        parnames=["UU", "DATE"],
        pardata=[np.arange(4.0), np.arange(4.0)],
    )
    primary = fits.GroupsHDU(values)
    primary.header["OBJECT"] = "3C 273"
    more = fits.ImageHDU(np.ones((2, 2), "i2"), name="MORE")
    fits.HDUList([primary, more]).writeto(path)
    return str(path)


def test_random_groups(tmp_path):
    old, new = _groups(tmp_path / "old.fits"), str(tmp_path / "new.fits")
    with torchfits.open(old) as hdul:
        hdul.write(new)
        assert open(new, "rb").read() == open(old, "rb").read()
        hdul[0].header["OBJECT"] = "M 87"
        hdul.write(new, overwrite=True)
        assert _hdus(new)[0][1] == _hdus(old)[0][1]
        assert torchfits.read_header(new)["OBJECT"] == "M 87"
        # Somebody could have changed these.
        values = hdul[0].data
        values.data[:] = 7
        hdul.write(new, overwrite=True)
    assert set(torchfits.read(new).data.flatten().tolist()) == {7}
    assert _hdus(new)[1] == _hdus(old)[1]
    with torchfits.open(old) as hdul, pytest.raises(ValueError, match="random groups"):
        torchfits.HDUList([hdul[1], hdul[0]]).write(new, overwrite=True)


# ---- files that change ----


def test_a_list_goes_over_its_own_file(path):
    old = _hdus(path)
    with torchfits.open(path) as hdul:
        torchfits.HDUList([hdul[1], hdul[0], hdul[4]]).write(path, overwrite=True)
        assert _hdus(path)[1] == old[1]
        assert _hdus(path)[3] == old[4]
        assert hdul[1].read()["A"].tolist() == [3, 5, 7]
        assert hdul[0].to_tensor().shape == (3, 4)
        # And once more, from the new places.
        torchfits.HDUList([hdul[0], hdul[1]]).write(path, overwrite=True)
    assert _hdus(path)[1] == old[1]


def test_another_program_has_changed_the_header(path, tmp_path):
    with torchfits.open(path) as hdul:
        with fits.open(path, mode="update", output_verify="ignore") as other:
            other[5].header["GAIN"] = 9
        with pytest.raises(torchfits.FileChangedError):
            hdul.write(str(tmp_path / "new.fits"))
    assert not (tmp_path / "new.fits").exists()


def test_the_file_changes_while_it_is_copied(path, tmp_path, monkeypatch):
    new, other = str(tmp_path / "new.fits"), str(tmp_path / "other.fits")
    data = bytearray(open(path, "rb").read())
    data[-2880:-2876] = b"\x40\xe0\0\0"  # 7.0
    calls = []
    write_file = _hdu_copies._native.assemble_file

    def assemble(*arguments, **options):
        write_file(*arguments, **options)
        if not calls:
            open(other, "wb").write(data)
            shutil.move(other, path)
        calls.append(1)

    monkeypatch.setattr(_hdu_copies._native, "assemble_file", assemble)
    with torchfits.open(path) as hdul:
        hdul.write(new)
    assert len(calls) == 2
    assert open(new, "rb").read() == bytes(data)


def test_a_list_from_another_process(path, tmp_path):
    new = str(tmp_path / "new.fits")
    with torchfits.open(path) as hdul:
        hdul[5].header["GAIN"] = 8
        again = pickle.loads(pickle.dumps(hdul))
    again.write(new)
    assert _hdus(new)[:5] == _hdus(path)[:5]
    assert _cards(_hdus(new)[5][0])[:7] == _cards(_hdus(path)[5][0])[:7]
    assert torchfits.read_header(new, 5)["GAIN"] == 8


@pytest.mark.parametrize("hdu", range(1, 6))
def test_the_last_record_has_no_fill(path, tmp_path, hdu):
    old, new = str(tmp_path / "last.fits"), str(tmp_path / "new.fits")
    with torchfits.open(path) as hdul:
        torchfits.HDUList([hdul[0], hdul[hdu]]).write(old)
    header = torchfits.read_header(old, 1, decompress=False)
    cells = header["NAXIS1"] * header["NAXIS2"]
    size = cells * abs(header["BITPIX"]) // 8 + header["PCOUNT"]
    data = open(old, "rb").read()
    end = scan_hdus(old)[1][1] + size
    assert end < len(data)
    open(old, "wb").write(data[:end])
    with torchfits.open(old) as hdul:
        hdul.write(new)
    assert open(new, "rb").read() == data
    open(old, "wb").write(data[: end - 1])
    with torchfits.open(old) as hdul, pytest.raises(torchfits.TruncatedFITSError):
        hdul.write(new, overwrite=True)
    assert open(new, "rb").read() == data


# ---- one HDU ----


def test_put_an_hdu_of_another_file_into_one(path, tmp_path):
    new = str(tmp_path / "new.fits")
    torchfits.write(new, torch.zeros(3))
    old = _hdus(path)
    with torchfits.open(path) as hdul:
        for hdu in (1, 2, 4, 5):
            torchfits.insert_hdu(new, hdul[hdu], index=1)
            assert _hdus(new)[1] == old[hdu]
        torchfits.replace_hdu(new, 1, hdul[3])
        assert _hdus(new)[1:] == [old[3], old[4], old[2], old[1]]
        torchfits.replace_hdu(new, 0, hdul[5])
        assert _hdus(new)[0][1] == old[5][1]
        torchfits.insert_hdu(new, hdul[0], index=0)
        assert _hdus(new)[0] == old[0]
        torchfits.insert_hdu(new, hdul[3].head(2), index=2)
    assert len(table.read(new, hdu=2)) == 2


def test_put_an_hdu_into_its_own_file(path):
    old = _hdus(path)
    with torchfits.open(path) as hdul:
        hdul[1].header["GAIN"] = 3
        torchfits.insert_hdu(path, hdul[1], index=6)
        torchfits.insert_hdu(path, hdul[4], index=1)
        assert hdul[1].read()["A"].tolist() == [3, 5, 7]
    found = _hdus(path)
    assert found[:1] + found[2:7] == old and found[1] == old[4]
    assert found[7][1] == old[1][1]
    assert torchfits.read_header(path, 7)["GAIN"] == 3


def test_an_hdu_with_checksums_and_another_header(path, tmp_path):
    new = str(tmp_path / "new.fits")
    torchfits.write_checksums(path, 1)
    torchfits.write(new, torch.zeros(3))
    with torchfits.open(path) as hdul:
        hdul[1].header["GAIN"] = 3
        torchfits.insert_hdu(new, hdul[1], index=1)
    assert torchfits.verify_checksums(new, 1)["ok"]
    assert "CHECKSUM" not in torchfits.read_header(new, 0)


def test_tiles_become_pixels_on_request(path, tmp_path):
    new = str(tmp_path / "new.fits")
    old = _hdus(path)
    with torchfits.open(path) as hdul:
        torchfits.write(new, hdul, compress="NONE")
    found = _hdus(new)
    assert found[:4] + found[5:] == old[:4] + old[5:]
    assert found[4][0].startswith(b"XTENSION= 'IMAGE   '")
    assert torchfits.read(new, hdu=4).tolist() == torchfits.read(path, hdu=4).tolist()
