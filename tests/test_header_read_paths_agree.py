"""Every header read path gives the same values and cards for the same text.

A corpus of tricky cards goes through read_header, read(return_header=True)
(the dict parser, with fast_header either way), open() HDU headers, their
Card lists, the single-card parser, read_keys and an in-place header edit.
Each path must agree with read_header, and a few values are pinned outright.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

import torchfits
from torchfits import _native as core
from torchfits.hdu import Header
from torchfits.header_parser import (
    FastHeaderParser,
    fast_parse_header,
    fast_parse_header_cards,
)

CASES: dict[str, list[str | bytes]] = {
    "complex": [
        "CPLX1   = (1.0, 2.0)",
        "CPLX2   = (1.0D0, -2.5D-1)",
        "CPLX3   = (1, 2) / ints",
        "CPLX4   = ( 1.5 , -2 )",
        "CPLX5   = (1.0, abc)",
        "CPLX6   = (1.0, 2.0, 3.0)",
        "CPLX7   = (1.0 2.0)",
        "CPLX8   = '(1.0, 2.0)'",
        "CPLX9   = (1.0, 2.0) junk",
        "CPLX10  = ()",
    ],
    "numbers": [
        "DEXP1   = 1.5D3",
        "DEXP2   = 1D5",
        "DEXP3   = -2.5d-2",
        "DEXP4   = 1.5D",
        "BIGINT  = 123456789012345678901234567890",
        "NEGZERO = -0",
        "PLUSINT = +5",
        "FDOT    = 5.",
        "DOTF    = .5",
        "EXPONLY = 1E5",
        "HEXLIKE = 0x10",
        "UNDERSC = 1_000",
        "SPACED  = 1 000",
        "LEADZ   = 007",
        "DOTONLY = .",
        "SIGNONLY= -",
        "NOSPACE =5",
        "TRAIL   = 1.0 /",
        "SLASHES = 1 / c / d",
    ],
    "inf_nan": [
        "INFTOK  = INF",
        "NANTOK  = NaN",
        "PINF    = +inf",
        "NINF    = -Infinity",
        "QINF    = 'INF'",
        "HIERARCH ESO INF = INF",
    ],
    "logical": [
        "LOGT    = T",
        "LOGF    = F / false",
        "LOGLOW  = t",
        "LOGTRUE = TRUE",
        "TELESCOP= T",
        "OBJECT  = F",
    ],
    "strings": [
        "QUOTE1  = 'O''Brien'",
        "QUOTE2  = ''''",
        "QUOTE3  = 'a''b''c' / com",
        "QUOTE4  = 'slash/in' / comment",
        "QUOTE5  = 'with ''/'' slash' / c",
        "EMPTYSTR= ''",
        "BLANKSTR= '   '",
        "LEADSP  = '  lead'",
        "NOCLOSE = 'unterminated",
        "QJUNK   = 'abc' junk",
        "QSLASH  = 'a'/c",
        "QQ      = 'it''s' / it''s",
        "Q2Q     = '''a'''",
    ],
    "empty_values": [
        "EMPTY   =",
        "EMPTY2  =                    / only comment",
        "EMPTY3  = /",
    ],
    "string_keywords": [
        "OBJECT  = M31",
        "EXTNAME = 12",
        "CTYPE1  = 5",
        "DATE    = 2020",
        "ORIGIN  = (1, 2)",
        "INSTRUME= 1.5D0",
    ],
    # Every keyword whose unquoted value stays text (_STRING_KEYWORDS).
    "string_keywords_all": [
        f"{key:<8}= 5"
        for key in (
            "EXTNAME",
            "EXTTYPE",
            "CTYPE1",
            "CTYPE2",
            "CTYPE3",
            "CTYPE4",
            "CUNIT1",
            "CUNIT2",
            "CUNIT3",
            "CUNIT4",
            "OBJECT",
            "TELESCOP",
            "INSTRUME",
            "OBSERVER",
            "DATE-OBS",
            "DATE",
            "ORIGIN",
            "CONTINUE",
        )
    ]
    + ["COMMENT\t= 5", "HISTORY\t= 5"],
    # The mapping shows the latest COMMENT and HISTORY line, comment and all.
    "commentary_valued_then_plain": [
        "COMMENT\t= 'valued' / note",
        "COMMENT   plain",
        "HISTORY   plain",
        "HISTORY\t= 'valued' / note",
    ],
    "amp_chain": ["AMP     = 'abc&'", "CONTINUE  'def'"],
    "amp_then_blanks": ["AMP     = 'abc& '", "CONTINUE  'def& '", "CONTINUE  'ghi'"],
    "amp_not_continued": ["AMP     = 'abc&'", "NEXT    = 1"],
    "amp_comments": ["AMP     = 'abc&' / first", "CONTINUE  'def' / second"],
    "amp_empty_segment": ["AMP     = 'a&'", "CONTINUE  ''", "AFTER   = 2"],
    "amp_at_end": ["AMP     = 'a&'", "CONTINUE  'b&'"],
    "amp_blank_continue": ["AMP     = 'a&'", "CONTINUE", "AFTER   = 2"],
    "amp_blank_continue_comment": ["AMP     = 'a&'", "CONTINUE   / note"],
    "amp_blank_mid_chain": ["AMP     = 'a&'", "CONTINUE", "CONTINUE  'b'"],
    "bare_continue": ["AMP     = 'x'", "CONTINUE  'y'"],
    "amp_twice": ["AMP     = 'a&&'", "CONTINUE  'b'"],
    "amp_only": ["AMP     = '&'", "CONTINUE  'b'"],
    "amp_numeric_text": ["AMP     = '12345&'", "CONTINUE  '678'"],
    "amp_complex_text": ["AMP     = '(1,2)&'", "CONTINUE  'x'"],
    "amp_unquoted_segment": ["AMP     = 'a&'", "CONTINUE  b c"],
    "amp_quoted_segment": ["AMP     = 'a&'", "CONTINUE  'it''s'"],
    "amp_slash_segment": ["AMP     = 'a&'", "CONTINUE  'x/y' / c"],
    "amp_string_keyword": ["OBJECT  = 'long object &'", "CONTINUE  'name'"],
    "amp_repeated_first": [
        "AMP     = 'first&'",
        "CONTINUE  'more'",
        "AMP     = 'second'",
    ],
    # The repeat keeps its own CONTINUE cards (the first value wins).
    "amp_repeated_second": [
        "        blank keyword text",
        "AMP     = 'first'",
        "AMP     = 'second&'",
        "CONTINUE  'more'",
    ],
    "continue_repeated_second": [
        "DUPS    = 'a'",
        "DUPS    = 'b'",
        "CONTINUE  'c'",
        "CONTINUE  'd&'",
    ],
    "continue_after_unquoted": ["OBJECT  = M31", "CONTINUE  'more'"],
    "continue_after_paren": ["PAREN   = (abc)", "CONTINUE  'more'"],
    "hierarch": [
        "HIERARCH ESO A = 1.5",
        "HIERARCH ESO B = 'str' / c",
        "HIERARCH ESO C = (1.0, 2.0)",
        "HIERARCH ESO D = (1.0D0, 2D0)",
        "HIERARCH ESO E = '(1.0, 2.0)'",
        "HIERARCH ESO INS FILT1(2) NAME = 'R'",
        "HIERARCH ESO G = T",
        "HIERARCH TELESCOP X = 1.5",
        "HIERARCH ESO L= 5",
        "HIERARCH  ESO M = 5",
        "HIERARCH ESO N = 'a/b' / c",
        "HIERARCH ESO O = 1 / c / d",
        "HIERARCH ESO P = 'x' = 'y'",
        "HIERARCH ESO Q = 1D3",
        "HIERARCH ESO R(1) = (1, 2)",
        "HIERARCH ESO S = ( 1 , 2 ) / c",
        "HIERARCH ESO T = 'it''s'",
        "HIERARCH ESO V = 5 junk",
        "HIERARCH ESO W = F",
        "HIERARCH ESO X = t",
        "HIERARCH ESO Y = ''",
    ],
    "hierarch_text": ["HIERARCH NOEQUALS"],
    "hierarch_double_quotes": ['HIERARCH ESO I = "dq"', 'HIERARCH ESO J = "5" / c'],
    "hierarch_empty": ["HIERARCH ESO EMPTY =", "HIERARCH ESO EMPTY2 = / c"],
    "hierarch_blank_key": ["HIERARCH = 7"],
    "hierarch_chain": ["HIERARCH ESO LONG = 'hier &'", "CONTINUE  'tail' / c"],
    "hierarch_repeated": ["HIERARCH ESO DUP = 1", "HIERARCH ESO DUP = 2"],
    "hierarch_repeated_chain": [
        "HIERARCH ESO R = 'a'",
        "HIERARCH ESO R = 'b&'",
        "CONTINUE  'c'",
    ],
    "repeated_values": [
        "DUPKEY  = 1",
        "DUPKEY  = 2",
        "DUPSTR  = 'a'",
        "DUPSTR  = 'b'",
    ],
    # fits_hdr2str copies a card up to a NUL byte, then blanks.
    "nul_byte": [
        b"NULN    = 12\0 34 / gone",
        b"NULS    = 'ab' / c\0d",
        b"NULT      text\0 more",
    ],
    "high_bit": [
        b"HIGHV   = 'caf\xe9'",
        b"HIGHC   = 1 / caf\xe9",
        b"HIGHN   = 1\xe9",
        b"HIGHK\xe9  = 1",
        b"HIGHT     text \xe9 here",
    ],
    # Cards named COMMENT or HISTORY that are not commentary cards still
    # map to their latest line.
    "commentary_named_otherwise": [
        "HISTORY first",
        "\tHISTORYsecond",
        "COMMENT   one",
        "HIERARCH COMMENT = 'two'",
        "COMMENT\t= 3",
    ],
    "control_chars": [
        "\tTAB    = 'x'",
        "A\tB     = 1",
        "\tTEXT   text",
        "\t       = 'blank name'",
    ],
    "text_cards": [
        "NOVALUE   just text",
        "lower   = 5",
        "MIXED   = 'Ok' / C",
        "KEY_X   = 1",
        "KEY-Y   = 2",
    ],
    "text_repeated": ["TXTDUP  first", "TXTDUP  second"],
    "hierarch_text_repeated": ["HIERARCH NOEQUALS", "HIERARCH OTHER"],
    "indented": [
        " BSCALE2 = 99.0",
        "  INDENT = 5",
        "        blank keyword text",
        "BSCALE2 =                  2.0",
    ],
    "orphan_after_number": ["NUM     = 5", "CONTINUE  'after num'"],
    "orphan_after_comment": ["STR     = 'x'", "COMMENT   between", "CONTINUE  'y'"],
    "orphan_after_logical": ["LOG     = T", "CONTINUE  'after logical'"],
    "orphan_after_empty": ["EMPTY   =", "CONTINUE  'after empty'"],
    "orphans_first_wins": ["CONTINUE  'first orphan'", "CONTINUE  'second orphan'"],
    "orphan_keeps_amp": ["NUM     = 5", "CONTINUE  'kept&' / c"],
    "orphan_after_blank_card": ["STR     = 'x&'", "", "CONTINUE  'after blank'"],
    "orphan_after_text_amp": ["TEXT    some text&", "CONTINUE  'after text'"],
    "orphan_comment_only": ["NUM     = 5", "CONTINUE  '' / note"],
    "commentary_with_equals": ["COMMENT = 'not a value'", "HISTORY = 5"],
    "commentary_with_equals_amp": ["COMMENT = 'c&'", "CONTINUE  'd'"],
    "commentary_with_equals_continue": ["HISTORY = 'h'", "CONTINUE  'more'"],
    # A value card named CONTINUE, not a segment: '=' in column 9 (CFITSIO).
    "continue_with_equals": ["STR     = 'x'", "CONTINUE= 'eq'"],
    "continue_with_equals_amp": ["STR     = 'x&'", "CONTINUE= 'eq'"],
    "continue_with_equals_orphan": ["NUM     = 1", "CONTINUE= 'eq' / c"],
    "continue_with_equals_chain": [
        "CONTINUE= 'head&'",
        "CONTINUE  'tail'",
        "NUM     = 1",
    ],
}

# Values every path must produce, not merely agree on.
EXPECTED: dict[str, dict[str, object]] = {
    "complex": {
        "CPLX2": complex(1.0, -0.25),
        "CPLX3": complex(1, 2),
        "CPLX5": "(1.0, abc)",
        "CPLX8": "(1.0, 2.0)",
    },
    "numbers": {
        "DEXP1": 1500.0,
        "DEXP2": 100000.0,
        "DEXP4": "1.5D",
        "BIGINT": 123456789012345678901234567890,
    },
    "inf_nan": {"INFTOK": "INF", "PINF": "+inf", "ESO INF": "INF"},
    "logical": {"LOGT": True, "LOGF": False, "TELESCOP": "T", "OBJECT": "F"},
    "strings": {
        "QUOTE1": "O'Brien",
        "QUOTE2": "'",
        "QUOTE5": "with '/' slash",
        "BLANKSTR": "",
        "LEADSP": "  lead",
    },
    "empty_values": {"EMPTY": None, "EMPTY2": None},
    "string_keywords": {"EXTNAME": "12", "OBJECT": "M31"},
    "hierarch": {
        "ESO C": complex(1.0, 2.0),
        "ESO D": complex(1.0, 2.0),
        "ESO E": "(1.0, 2.0)",
        "ESO INS FILT1(2) NAME": "R",
        "TELESCOP X": 1.5,
        "ESO R(1)": complex(1, 2),
        "ESO Y": "",
    },
    "repeated_values": {"DUPKEY": 1, "DUPSTR": "a"},
    "hierarch_repeated": {"ESO DUP": 1},
    "hierarch_repeated_chain": {"ESO R": "a"},
    "amp_repeated_second": {"AMP": "first", "": "blank keyword text"},
    "continue_after_paren": {"PAREN": "(abc)more"},
    "continue_repeated_second": {"DUPS": "a"},
    "hierarch_double_quotes": {"ESO I": "dq", "ESO J": "5"},
    "hierarch_empty": {"ESO EMPTY": None, "ESO EMPTY2": None},
    "hierarch_blank_key": {"HIERARCH": 7},
    "high_bit": {"HIGHV": "caf", "HIGHN": 1},
    "commentary_named_otherwise": {"HISTORY": "second", "COMMENT": "3"},
    "control_chars": {"TAB": "x", "A\tB": 1, "TEXT": "text", "": "blank name"},
    "text_repeated": {"TXTDUP": "first"},
    "indented": {"BSCALE2": 2.0, "": " = 99.0"},
    "orphan_after_number": {"NUM": 5, "CONTINUE": "after num"},
    "orphan_after_comment": {"STR": "x", "CONTINUE": "y"},
    "orphans_first_wins": {"CONTINUE": "first orphan"},
    "orphan_keeps_amp": {"CONTINUE": "kept&"},
    "orphan_after_blank_card": {"STR": "x&", "CONTINUE": "after blank"},
    "orphan_after_text_amp": {"TEXT": "some text&", "CONTINUE": "after text"},
    "orphan_comment_only": {"CONTINUE": ""},
    "commentary_with_equals": {"COMMENT": "= 'not a value'", "HISTORY": "= 5"},
    "commentary_with_equals_amp": {"COMMENT": "= 'c&'", "CONTINUE": "d"},
    "commentary_with_equals_continue": {"HISTORY": "= 'h'", "CONTINUE": "more"},
    "continue_with_equals": {"STR": "x", "CONTINUE": "eq"},
    "continue_with_equals_amp": {"STR": "x&", "CONTINUE": "eq"},
    "continue_with_equals_orphan": {"NUM": 1, "CONTINUE": "eq"},
    "continue_with_equals_chain": {"CONTINUE": "headtail", "NUM": 1},
}

CHAINS = {
    "amp_chain": "abcdef",
    "amp_then_blanks": "abcdefghi",
    "amp_not_continued": "abc&",
    "amp_comments": "abcdef",
    "amp_empty_segment": "a",
    "amp_at_end": "ab&",
    "amp_blank_continue": "a",
    "amp_blank_continue_comment": "a",
    "amp_blank_mid_chain": "ab",
    "bare_continue": "xy",
    "amp_twice": "a&b",
    "amp_only": "b",
    "amp_numeric_text": "12345678",
    "amp_complex_text": "(1,2)x",
    "amp_unquoted_segment": "ab c",
    "amp_quoted_segment": "ait's",
    "amp_slash_segment": "ax/y",
    "amp_repeated_first": "firstmore",
}

PRIMARY = [
    "SIMPLE  =                    T",
    "BITPIX  =                   16",
    "NAXIS   =                    1",
    "NAXIS1  =                    2",
]


def _write(path, cards) -> str:
    raw = b"".join(
        (c if isinstance(c, bytes) else c.encode("ascii")).ljust(80)
        for c in [*PRIMARY, *cards, "END"]
    )
    raw += b" " * (-len(raw) % 2880)
    path.write_bytes(raw + np.array([3, 4], ">i2").tobytes().ljust(2880, b"\0"))
    return str(path)


def _typed(mapping) -> dict:
    # 1, 1.0 and True compare equal: compare the types too.
    return {k: (type(v).__name__, v) for k, v in mapping.items()}


def _without_comment_keys(mapping) -> dict:
    # The dict parser also exposes each card comment as KEY_COMMENT.
    return {k: v for k, v in mapping.items() if not k.endswith("_COMMENT")}


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_read_path_agrees(tmp_path, name):
    path = _write(tmp_path / f"{name}.fits", CASES[name])
    text = core.read_header_string(path, 0)

    header = torchfits.read_header(path)
    want = _typed(header)
    cards = [tuple(c) for c in header.cards]

    # The parsers behind read(return_header=True) and read_header.
    assert _typed(_without_comment_keys(fast_parse_header(text))) == want
    assert [tuple(c) for c in fast_parse_header_cards(text)] == cards
    # A header made of cards has the names that a writer writes.
    assert _typed(Header(fast_parse_header_cards(text))) == {
        key.upper(): value for key, value in want.items()
    }

    _data, from_read = torchfits.read(path, return_header=True)
    assert _typed(from_read) == want
    assert [tuple(c) for c in from_read.cards] == cards
    # Through the unified-reader fallback, which built its header from
    # CFITSIO's card list.
    _data, from_fallback = torchfits.read(
        path, return_header=True, fast_header=False, use_cache=False
    )
    assert _typed(from_fallback) == _typed(from_read)

    with torchfits.open(path) as hdul:
        opened = hdul[0].header
        assert _typed(opened) == want
        assert [tuple(c) for c in opened.cards] == cards

    edited = tmp_path / f"{name}.edited.fits"
    shutil.copy(path, edited)
    torchfits.update_header(str(edited), {"ZZEDIT": 1})
    after = torchfits.read_header(str(edited))
    assert [tuple(c) for c in after.cards if c.key != "ZZEDIT"] == cards

    for key, value in EXPECTED.get(name, {}).items():
        assert _typed({key: header[key]}) == _typed({key: value}), key
    if name in CHAINS:
        assert header[CASES[name][0][:8].rstrip()] == CHAINS[name]


@pytest.mark.parametrize("name", sorted(CASES))
def test_dict_parser_comments_agree(tmp_path, name):
    """The dict of fast_parse_header, which has no cards, gives KEY_COMMENT the
    comment of the card read_header shows for KEY: with its CONTINUE cards'
    comments joined on, a HIERARCH card's too, and none once a later COMMENT or
    HISTORY line without one is shown. No Header has such entries."""
    path = _write(tmp_path / f"{name}.fits", CASES[name])
    header = torchfits.read_header(path)
    want = {}
    for key in header:
        comments = header.comments(key)
        comment = comments[-1] if key in ("COMMENT", "HISTORY") else comments[0]
        if comment:
            want[f"{key}_COMMENT"] = comment
    parsed = fast_parse_header(core.read_header_string(path, 0))
    assert {k: v for k, v in parsed.items() if k.endswith("_COMMENT")} == want


@pytest.mark.parametrize("name", sorted(CASES))
def test_cli_remote_probe_agrees(tmp_path, name):
    """The remote probe reads a header's bytes as read_header does: bytes
    >= 0x80 are blanks and a repeated keyword gives its first value."""
    from torchfits.cli.cmds_probe import _cards_map, _complete_header_text

    path = _write(tmp_path / f"{name}.fits", CASES[name])
    with open(path, "rb") as handle:
        text = _complete_header_text(handle.read(), "remote.fits")
    assert text == core.read_header_string(path, 0)
    assert _typed(_cards_map(text)) == _typed(torchfits.read_header(path))


@pytest.mark.parametrize("name", sorted(CASES))
def test_read_keys_agrees(tmp_path, name):
    """read_keys answers each key as read_header does, alone or together."""
    path = _write(tmp_path / f"{name}.fits", CASES[name])
    header = torchfits.read_header(path)
    keys = [k for k in header if k]
    want = _typed({k: header[k] for k in keys})
    assert _typed({k: core.read_keys(path, 0, [k])[k] for k in keys}) == want
    # Reversed: CFITSIO's lookup searched on from the card it read last.
    assert _typed(torchfits.read_keys(path, keys[::-1])) == want
    assert _typed(core.FitsFile(path).keywords(0, keys)) == want


def test_read_keys_takes_the_names_cfitsio_matched(tmp_path):
    """A name read_header does not hold matches regardless of case, and a
    HIERARCH prefix names the long keyword."""
    path = _write(
        tmp_path / "names.fits",
        ["HIERARCH ESO A = 1.5", "lower   = 5", "LOWER   = 6", "COMMENT x"],
    )
    asked = [
        "HIERARCH ESO A",
        "naxis1",
        " NAXIS ",
        "lower",
        "LOWER",
        "Lower",
        "comment",
    ]
    assert core.read_keys(path, 0, asked) == dict(zip(asked, [1.5, 2, 1, 5, 6, 5, "x"]))


@pytest.mark.parametrize("name", sorted(CASES))
def test_single_card_parser_agrees(name):
    """_parse_card types a lone value card as the header parsers do."""
    for card in CASES[name]:
        if isinstance(card, bytes) or not card.strip():
            continue
        if card.startswith("CONTINUE") and card[8:9] != "=":
            continue  # a segment, not a card of its own
        text = "".join(c.ljust(80) for c in [*PRIMARY, card, "END"])
        key, value, comment = FastHeaderParser._parse_card(card.ljust(80))
        (parsed,) = [c for c in fast_parse_header_cards(text)[4:]]
        assert (key, _typed({0: value}), comment or "") == (
            parsed[0],
            _typed({0: parsed[1]}),
            parsed[2],
        )


def test_native_card_lists_blank_high_bit_keyword_bytes(tmp_path):
    """A keyword byte >= 0x80 is blanked as read_header blanks it; the native
    card lists raised UnicodeDecodeError on it."""
    path = _write(tmp_path / "high_bit.fits", CASES["high_bit"])
    want = [k for k in torchfits.read_header(path) if k.startswith("HIGH")]
    cards = core.read_header_dict(path, 0)
    assert [c[0] for c in cards if c[0].startswith("HIGH")] == want


def test_orphan_continue_card_survives_write(tmp_path):
    """The writer spells an orphan CONTINUE card ``CONTINUE= '...'``."""
    import torch

    path = _write(tmp_path / "orphan.fits", ["NUM     = 1", "CONTINUE  'orphan' / c"])
    out = str(tmp_path / "out.fits")
    data = torch.zeros(2, dtype=torch.int16)
    torchfits.write(out, data, header=torchfits.read_header(path), overwrite=True)
    cards = [tuple(c) for c in torchfits.read_header(out).cards]
    assert cards[-2:] == [("NUM", 1, ""), ("CONTINUE", "orphan", "c")]


def _image():
    import torch

    return torch.tensor([3, 4], dtype=torch.int16)


# Each writes a header= through one writer and returns the HDU it landed in.
def _via_write(path, header):
    torchfits.write(path, _image(), header=header, overwrite=True)
    return 0


def _via_write_table(path, header):
    torchfits.write(path, {"a": np.arange(3)}, header=header, overwrite=True)
    return 1


def _via_write_compressed(path, header):
    torchfits.write(path, _image(), header=header, overwrite=True, compress=True)
    return 1


def _via_table_write(path, header):
    import torchfits.table

    torchfits.table.write(path, {"a": np.arange(3)}, header=header, overwrite=True)
    return 1


def _via_image_writer(path, header):
    import torch

    import torchfits.image

    with torchfits.image.writer(
        path, (2,), torch.int16, header=header, overwrite=True
    ) as writer:
        writer.write(_image())
    return 0


def _via_table_writer(path, header):
    import torchfits.table

    with torchfits.table.writer(path, header=header, overwrite=True) as writer:
        writer.write({"a": np.arange(3)})
    return 1


def _via_hdulist_write(path, header):
    from torchfits.hdu import HDUList, TensorHDU

    HDUList([TensorHDU(_image(), header=header)]).write(path, overwrite=True)
    return 0


def _via_write_over_hdu_header(path, header):
    from torchfits.hdu import HDUList, TensorHDU

    hdu = TensorHDU(_image(), header=Header([("BASEKEY", 1, "")]))
    torchfits.write(path, HDUList([hdu]), header=header, overwrite=True)
    return 0


def _via_update_header(path, header):
    torchfits.write(path, _image(), overwrite=True)
    # It sets named keywords only.
    torchfits.update_header(path, Header([c for c in header.cards if c.key]))
    return 0


WRITERS = {
    f.__name__.removeprefix("_via_"): f
    for f in (
        _via_write,
        _via_write_table,
        _via_write_compressed,
        _via_table_write,
        _via_image_writer,
        _via_table_writer,
        _via_hdulist_write,
        _via_write_over_hdu_header,
        _via_update_header,
    )
}


@pytest.mark.parametrize("writer", sorted(WRITERS))
@pytest.mark.parametrize("name", sorted(n for n in CASES if "repeated" in n))
def test_writers_keep_what_read_header_gave(tmp_path, writer, name):
    """A repeated keyword is written with the value read_header gives it, its
    first; the writers kept the last."""
    path = _write(tmp_path / f"{name}.fits", CASES[name])
    header = Header(torchfits.read_header(path).cards[len(PRIMARY) :])
    out = str(tmp_path / "out.fits")
    back = torchfits.read_header(out, WRITERS[writer](out, header))
    keys = [k for k in header if k]
    assert _typed({k: back.get(k) for k in keys}) == _typed(
        {k: header[k] for k in keys}
    )


_STANDARD_COMMENTS = (
    b"FITS (Flexible Image Transport System) format is defined in 'Astronomy",
    b"and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H",
)


def _card_images(path) -> list[bytes]:
    raw = open(path, "rb").read()
    return [raw[i : i + 80] for i in range(0, len(raw), 80)]


@pytest.mark.parametrize("writer", sorted(set(WRITERS) - {"update_header"}))
def test_a_continue_card_is_added_after_a_long_string(tmp_path, writer):
    """A CONTINUE value card (read_header keeps a detached one) was updated
    in place: it rewrote the first CONTINUE card, the continuation of the
    long string written before it, and that string read back cut short."""
    header = Header(
        [("OBJECT", "x" * 100, ""), ("NUM", 1, ""), ("CONTINUE", "orphan", "c")]
    )
    out = str(tmp_path / "out.fits")
    back = torchfits.read_header(out, WRITERS[writer](out, header))
    assert back["OBJECT"] == "x" * 100
    assert [tuple(c) for c in back.cards if c.key == "CONTINUE"] == [
        ("CONTINUE", "orphan", "c")
    ]


@pytest.mark.parametrize("writer", sorted(set(WRITERS) - {"update_header"}))
@pytest.mark.parametrize("form", ["dict", "cards"])
def test_a_padded_commentary_key_is_written_as_text(tmp_path, writer, form):
    """A padded "COMMENT " / "HISTORY " key passed the dict writers'
    commentary check: written as a value card, "COMMENT " replaced the first
    line of CFITSIO's standard COMMENT block, and a second padded HISTORY
    card was dropped as a repeated keyword."""
    entries = [("COMMENT ", "c", ""), ("HISTORY ", "h", ""), ("HISTORY ", "h2", "")]
    header = (
        Header({"COMMENT ": "c", "HISTORY ": "h"})
        if form == "dict"
        else Header(entries)
    )
    out = str(tmp_path / "out.fits")
    back = torchfits.read_header(out, WRITERS[writer](out, header))
    assert "c" in back.get_comment()
    assert back.get_history() == (["h"] if form == "dict" else ["h", "h2"])
    images = _card_images(out)
    assert not [i for i in images if i.startswith((b"COMMENT =", b"HISTORY ="))]
    for line in _STANDARD_COMMENTS:
        assert sum(line in image for image in images) == 1


@pytest.mark.parametrize("writer", sorted(set(WRITERS) - {"update_header"}))
def test_a_hierarch_spelled_text_key_is_written_once(tmp_path, writer):
    """The writers drop a leading HIERARCH token from a key, so "HIERARCH
    HISTORY" writes HISTORY: the dict writers' check missed it, and it was
    written twice, once as a "HISTORY =" value card. A "HIERARCH CONTINUE"
    card was written twice the same way."""
    header = Header(
        [
            ("NUM", 1, ""),
            ("HIERARCH HISTORY", "h", ""),
            ("HIERARCH COMMENT", "c", ""),
            ("HIERARCH CONTINUE", "orphan", ""),
        ]
    )
    out = str(tmp_path / "out.fits")
    back = torchfits.read_header(out, WRITERS[writer](out, header))
    assert back.get_history() == ["h"]
    assert back.get_comment().count("c") == 1
    images = _card_images(out)
    assert not [i for i in images if i.startswith((b"COMMENT =", b"HISTORY ="))]
    assert [c.value for c in back.cards if c.key == "CONTINUE"] == ["orphan"]
    for line in _STANDARD_COMMENTS:
        assert sum(line in image for image in images) <= 1


@pytest.mark.parametrize("tail", ["", " " * 80], ids=["no-blank", "blank"])
@pytest.mark.parametrize(
    ("cards", "value"),
    [(["AMP     = 'x&'"], "x&"), (["AMP     = 'x&'", "CONTINUE  'y&'"], "xy&")],
    ids=["value", "segment"],
)
def test_parsers_keep_a_last_amp_without_end_card(cards, value, tail):
    """Header text cut before its END card still ends the '&' chain."""
    text = "".join(c.ljust(80) for c in cards) + tail
    assert fast_parse_header_cards(text) == [("AMP", value, "")]
    assert fast_parse_header(text) == {"AMP": value}
