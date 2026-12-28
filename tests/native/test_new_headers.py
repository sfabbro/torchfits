"""Headers of new files: what comes first, which of two values wins, and that no text loses its end."""

import random
import re
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import fitsio
import pytest
from astropy.io import fits

from torchfits import _native

torch = pytest.importorskip("torch")

IMAGE = torch.arange(6, dtype=torch.int16).reshape(2, 3)
COLUMNS = {"flux": torch.arange(3.0), "n": torch.arange(3)}
# What the caller wants, with text between the values, and with keywords that follow from the data.
CARDS = [
    ("OBSERVER", "O'Brien", "who was there"),
    ("HISTORY", "bias removed", ""),
    ("EXPTIME", 2.5, "[s]"),
    ("NAXIS1", 77, "of another image"),
    ("", "a blank keyword", ""),
    ("ESO DET ID", "CCD " * 30 + "end", "goes on in more cards"),
    ("COMMENT", "one", ""),
    ("COMMENT", "two", ""),
    ("SEEING", 0.1 + 0.2, ""),
    ("GUIDED", True, "a logical value"),
    ("AIRMASS", None, "nobody knows"),
    ("BIG", 10**25, ""),
]
NAMES = [
    "KEY",
    "EIGHT_CH",
    "ESO DET6",
    "A.B",
    "A LONGER NAME",
    "ESO INS SOMETHING LONGER WL23 NAME",
    "A NAME THAT LEAVES NEARLY NO ROOM FOR TEXT IN ITS OWN CARD",
]


class Hdu:
    """What `write_file` looks at."""

    def __init__(self, data=None, columns=None, header=None, cards=None):
        self.data, self.header, self._cards = data, header, cards
        if columns is not None:
            self._raw_data = columns


def cards_of(path, hdu=0):
    text = _native.read_header_string(str(path), hdu)
    return [text[at : at + 80] for at in range(0, len(text), 80)]


def values_of(path, hdu=0):
    """The value of each keyword, in the order of the file."""
    values = {}
    _native.parse_header(_native.read_header_string(str(path), hdu), tuple, values)
    return {name.removeprefix("HIERARCH "): value for name, value in values.items()}


def write_image(path, algorithm=None, **header):
    _native.write_file(str(path), [Hdu(data=IMAGE, **header)], algorithm=algorithm)


def write_rice(path, **header):
    write_image(path, "RICE_1", **header)


def write_table(path, header=None, cards=None, **options):
    _native.write_table(str(path), COLUMNS, header, cards=cards, **options)


def write_text_table(path, **header):
    write_table(path, ascii=True, **header)


@pytest.mark.parametrize("write", [write_image, write_rice, write_table, write_text_table])
def test_cards_alone_give_the_same_file_as_with_their_values(tmp_path, write):
    values = {name: value for name, value, _ in CARDS if name not in ("", "HISTORY", "COMMENT")}
    write(tmp_path / "both", header=values, cards=CARDS)
    write(tmp_path / "cards", cards=CARDS)
    assert (tmp_path / "both").read_bytes() == (tmp_path / "cards").read_bytes()


@pytest.mark.parametrize("write, hdu", [(write_image, 0), (write_rice, 1), (write_table, 1), (write_text_table, 1)])
def test_values_come_before_the_text(tmp_path, write, hdu):
    write(tmp_path / "file", cards=CARDS)
    names = ["OBSERVER", "EXPTIME", "ESO DET ID", "SEEING", "GUIDED", "AIRMASS", "BIG"]
    assert [name for name in values_of(tmp_path / "file", hdu) if name in names] == names
    cards = [card.rstrip() for card in cards_of(tmp_path / "file", hdu)]
    last = cards.index("BIG     = 10000000000000000000000000")
    texts = ["HISTORY bias removed", "        a blank keyword", "COMMENT one", "COMMENT two"]
    places = [cards.index(text) for text in texts]
    assert last < places[0] and places == sorted(places)


def test_comments_and_numbers(tmp_path):
    write_image(tmp_path / "file", cards=CARDS)
    cards = [card.rstrip() for card in cards_of(tmp_path / "file")]
    assert "OBSERVER= 'O''Brien'           / who was there" in cards
    assert "EXPTIME =                  2.5 / [s]" in cards
    assert "SEEING  =  0.30000000000000004" in cards
    assert "GUIDED  =                    T / a logical value" in cards
    assert "AIRMASS =                      / nobody knows" in cards
    assert "BIG     = 10000000000000000000000000" in cards
    # The image has a size of its own.
    assert sum(card.startswith("NAXIS1 ") for card in cards) == 1
    assert "NAXIS1  =                    3 / length of data axis 1" in cards


def test_a_card_wins_over_the_schema(tmp_path):
    schema = {"flux": {"unit": "Jy"}, "n": {"unit": "count"}}
    cards = [("TUNIT1", "mJy", "of the card"), ("TTYPE2", "other", ""), ("TFORM1", "5A", ""), ("TDISP2", "I5", "")]
    write_table(tmp_path / "file", cards=cards, schema=schema)
    values = values_of(tmp_path / "file", 1)
    assert (values["TUNIT1"], values["TUNIT2"], values["TDISP2"]) == ("mJy", "count", "I5")
    # This would say something else than the data.
    assert values["TFORM1"] == "1E"
    # The name of a column is for the header to say, if it comes with a comment.
    assert values["TTYPE2"] == "other"


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("alphabet", ["abc", "ab &", "a'"])
def test_a_text_of_any_length_comes_back_whole(tmp_path, name, alphabet):
    draw = random.Random(1)
    texts = ["".join(draw.choice(alphabet) for _ in range(length)).rstrip() for length in range(200)]
    path = tmp_path / "file"
    # As the only one with its name in a header, and with a comment for every other one.
    hdus = [Hdu(data=IMAGE, cards=[(name, text, "a comment" * (i % 2))]) for i, text in enumerate(texts)]
    _native.write_file(str(path), hdus)
    for hdu, text in enumerate(texts):
        assert values_of(path, hdu)[name] == text


@pytest.mark.parametrize("name", NAMES)
def test_other_programs_read_the_same_texts(tmp_path, name):
    texts = ["x" * length + "'" * 3 + "end" for length in range(0, 150, 7)]
    path = tmp_path / "file"
    _native.write_file(str(path), [Hdu(data=IMAGE, cards=[(name, text, "")]) for text in texts])
    with fits.open(path) as hdus, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [hdu.header[name] for hdu in hdus] == texts


@pytest.mark.parametrize("value", ["a text", "''", 12, 10**30, 0.1 + 0.2])
def test_a_name_without_room_for_its_value_is_an_error(tmp_path, value):
    path = tmp_path / "file"
    errors = 0
    for length in range(30, 90):
        name = "N" * length
        hdu = Hdu(data=IMAGE, cards=[(name, value, "")])
        try:
            _native.write_file(str(path), [hdu], replace=True)
        except (ValueError, RuntimeError) as error:
            assert name in str(error)
            errors += 1
        else:
            assert values_of(path)[name] == value
    assert 20 < errors < 60


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux counts what a program writes")
def test_data_do_not_move_for_the_checksums(tmp_path):
    def written():
        return int(re.search(r"wchar: (\d+)", Path("/proc/self/io").read_text())[1])

    path, numbers = str(tmp_path / "file"), torch.zeros(300, 300)
    for count in range(36):
        cards = [(f"KEY{i}", i, "") for i in range(count)]
        before = written()
        _native.write_file(path, [Hdu(data=numbers, cards=cards)], checksum=True, replace=True)
        _native.write_table(path, {"flux": numbers}, cards=cards, checksum=True, replace=True)
        assert written() - before < 3 * numbers.nbytes, count
        assert _native.verify_checksums(path, 1) == (1, 1)


@pytest.mark.parametrize("reserve", [0, 1, 30, 40, 1000])
def test_room_for_cards_in_a_stream(tmp_path, reserve):
    """Whoever asks for room can add so many cards later, without moving the pixels."""
    path = tmp_path / "stream.fits"
    stream = _native.ImageStream(str(path), (4, 16), "int16", "RICE_1", reserve=reserve)
    image = torch.arange(64, dtype=torch.int16).reshape(4, 16)
    stream.write(image, 0)
    stream.close()
    text = path.read_bytes()[2880:]
    cards = [text[at : at + 80].rstrip() for at in range(0, len(text), 80)]
    end = cards.index(b"END")
    used = end
    while not cards[used - 1]:  # the blank cards before END are free too
        used -= 1
    room = -(-(end + 1) // 36) * 36 - 1 - used
    assert reserve <= room < reserve + 37
    assert torch.equal(_native.read_image(str(path), 1), image)


def test_more_room_than_a_header_can_have(tmp_path):
    for reserve in (2_000_000, 2**64 - 1):
        with pytest.raises(RuntimeError, match="more than 1048572 cards"):
            _native.ImageStream(str(tmp_path / "stream.fits"), (4, 16), "int16", "RICE_1", reserve=reserve)
        assert not list(tmp_path.iterdir())


def any_value(random):
    number = random.choice([0.0, -1.5, 0.1 + 0.2, 1 / 3, 1e300, -2.5e-300, 1e15, 123456789.123])
    whole = random.choice([0, -7, 2**31, -(2**63), 2**64, 10**40])
    text = "".join(random.choices("ab'& /=~", k=random.choice([0, 1, 8, 9, 60, 200])))
    return random.choice(
        [number, whole, True, False, None, text.rstrip(), complex(number, whole % 1000 / 7), text + "."]
    )


def write_cards(path, header, cards):
    _native.write_file(path, [Hdu(data=IMAGE, header={"FIRST": 1})])
    _native.write_cards(path, 0, [*header.items(), *cards])


def test_random_cards_come_back(tmp_path):
    """Values are in the order in which their names came first, the last one counts, and texts are all there."""
    path = str(tmp_path / "a.fits")
    names = ["A", "B-1", "EIGHT_CH", "ESO DET6", "NINE_CHAR"]
    writers = {
        "a new image": lambda header, cards: _native.write_file(path, [Hdu(IMAGE, header=header, cards=cards)]),
        "a new table": lambda header, cards: _native.write_table(path, COLUMNS, header, cards=cards),
        "an old file": lambda header, cards: write_cards(path, header, cards),
    }
    for seed in range(1500):
        any_of = random.Random(seed)
        header = {any_of.choice(names): any_value(any_of) for _ in range(any_of.randrange(4))}
        right, texts, cards = dict(header), {"": [], "HISTORY": [], "COMMENT": []}, []
        for _ in range(any_of.randrange(8)):
            comment = any_of.choice(["", "why", "it's / so"])
            name = any_of.choice([*names, *texts])
            if name in texts:
                value = any_of.choice([None, "", "x" * any_of.randrange(1, 200)])
                line = comment if value is None else value
                texts[name] += [line[at : at + 72].rstrip() for at in range(0, max(len(line), 1), 72)]
            else:
                value = right[name] = any_value(any_of)
            card = (any_of.choice([name, name.lower()]), value, comment)
            as_object = SimpleNamespace(key=card[0], value=value, comment=comment)
            cards.append(any_of.choice([card, as_object, card[:2] if not comment else card]))
        what = any_of.choice(list(writers))
        writers[what](header, cards)
        hdu = int(what == "a new table")
        found = {name: value for name, value in values_of(path, hdu).items() if name in names}
        redo = (seed, what, header, cards)
        assert list(found.items()) == list(right.items()), redo
        lines = [card.rstrip() for card in cards_of(path, hdu)]
        for name, wanted in texts.items():
            there = [line[8:] for line in lines if line[:8].rstrip() == name and "FITS (Flexible" not in line]
            there = [line for line in there if "volume 376" not in line]
            # Blank cards at the end are room for others.
            both = [x[: max((i + 1 for i, line in enumerate(x) if line or name), default=0)] for x in (there, wanted)]
            assert both[0] == both[1], redo
        others = fits.getheader(path, hdu)
        for name, value in right.items():
            # Astropy loses parts of texts with quotes and slashes. The next test is about these.
            if not isinstance(value, str) or not {"'", "/"} <= set(value):
                other = others[name]
                assert (None if isinstance(other, fits.card.Undefined) else other) == value, redo
        Path(path).unlink()


def test_cfitsio_reads_the_same_long_texts(tmp_path):
    draw = random.Random(1)
    path = str(tmp_path / "a.fits")
    texts = ["".join(draw.choices("ab'& /=~", k=draw.randrange(60, 250))).rstrip() for _ in range(300)]
    _native.write_file(
        path, [Hdu(data=IMAGE, cards=[("A", text, "it's / so" * (i % 2))]) for i, text in enumerate(texts)]
    )
    with fitsio.FITS(path) as file:
        assert [hdu.read_header()["A"] for hdu in file] == texts


def test_texts_of_a_mapping_are_texts(tmp_path):
    """And not values of a keyword COMMENT, which would even take the place of a card that every file has."""
    path = str(tmp_path / "a.fits")
    header = {"HISTORY": "of a mapping", "COMMENT": None, "": "blank", "A": 1}
    _native.write_file(path, [Hdu(data=IMAGE, header=header)])
    lines = [card.rstrip() for card in cards_of(path)]
    assert lines[-5:] == ["A       =                    1", "HISTORY of a mapping", "COMMENT", "        blank", "END"]
    assert any("FITS (Flexible" in line for line in lines)
    # Of several texts, a mapping has only one.
    cards = [("HISTORY", "one"), ("HISTORY", "of a mapping"), ("A", 1)]
    _native.write_file(path, [Hdu(data=IMAGE, header={"HISTORY": "of a mapping", "A": 1}, cards=cards)], replace=True)
    lines = [card.rstrip() for card in cards_of(path)]
    assert lines[-4:] == ["A       =                    1", "HISTORY one", "HISTORY of a mapping", "END"]


# What cannot be a card, and what the error says.
WRONG = [
    (
        ("A", object()),
        "Unsupported FITS header value type for key 'A': expected str, bool, int, float, complex, or None",
    ),
    (("A", [1]), "Unsupported FITS header value type for key 'A'"),
    (("A", 10**70), "FITS header integer has too many digits for one card: A"),
    (("A",), "header card tuples must be"),
    ("ab", "has no attribute 'key'"),
    (("history", 5), "HISTORY text must be a str, got int"),
    (("", 5.0), " text must be a str, got float"),
    ((5, 5), "is not an instance of 'str'"),
    (("A*", 1), r"invalid FITS keyword 'A\*': character '\*' is not allowed"),
    (("A", "\n"), "header value must contain only printable ASCII characters .* unexpected byte 10 at index 0"),
    (("A", 1, "\u00e9"), "header comment must contain only printable ASCII characters"),
    (("\u00e9", 1), "FITS keyword must contain only printable ASCII characters"),
    (("A", "\udc80"), "header value must contain only printable ASCII characters"),
]


@pytest.mark.parametrize("card, why", WRONG)
def test_what_cannot_be_a_card(tmp_path, card, why):
    path = tmp_path / "a.fits"
    errors = (AttributeError, RuntimeError, TypeError, ValueError)
    with pytest.raises(errors, match=why):
        _native.write_file(str(path), [Hdu(data=IMAGE, cards=[("B", 1), card])])
    assert not path.exists()
    write_image(path)
    before = path.read_bytes()
    with pytest.raises(errors, match=why):
        _native.write_cards(str(path), 0, [("B", 1), card])
    assert path.read_bytes() == before
    if len(card) == 2 and isinstance(card[0], str) and card != "ab":
        with pytest.raises(errors, match=why.replace(", got int", "").replace(", got float", "")):
            _native.write_file(str(path), [Hdu(data=IMAGE, header=dict([card]))], replace=True)
        assert path.read_bytes() == before
