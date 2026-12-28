"""The header of ``read(..., return_header=True)`` has the comments of its cards, and
whoever writes it back writes them, too.

It once had an entry ``KEY_COMMENT`` beside each ``KEY`` with a comment, which the
writers had to take for what it was. A keyword of that name is one like any other now.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

OBJECT = ("M31", "the target")


def _image_header(tmp_path):
    src = str(tmp_path / "src_image.fits")
    torchfits.write(src, torch.ones(2, 2), header={"OBJECT": OBJECT})
    data, header = torchfits.read(src, return_header=True)
    assert header.comments("OBJECT") == ["the target"]
    assert dict(header) == dict(torchfits.read_header(src))
    return data, header


def _table_source(tmp_path):
    src = str(tmp_path / "src_table.fits")
    torchfits.table.write(src, {"x": np.arange(3.0)}, header={"OBJECT": OBJECT})
    return src


def _check(path, hdu):
    header = torchfits.read_header(path, hdu)
    assert [c.key for c in header.cards if c.key.endswith("_COMMENT")] == []
    (card,) = [c for c in header.cards if c.key == "OBJECT"]
    assert (card.value, card.comment) == OBJECT


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
def test_an_image_header_read_back_writes_its_comments(tmp_path, compress):
    data, header = _image_header(tmp_path)
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, header=header, compress="RICE_1" if compress else False)
    _check(out, 1 if compress else 0)


@pytest.mark.parametrize("op", ["insert", "replace"])
def test_hdu_edits_write_a_read_header_s_comments(tmp_path, op):
    data, header = _image_header(tmp_path)
    out = str(tmp_path / "out.fits")
    torchfits.write(out, torch.zeros(1))
    torchfits.insert_hdu(out, torch.zeros(3), index=1)
    if op == "insert":
        torchfits.insert_hdu(out, data, index=1, header=header)
    else:
        torchfits.replace_hdu(out, 1, data, header=header)
    _check(out, 1)


@pytest.mark.parametrize(
    "writer", ["table.write", "write", "writer", "to_fits", "hdulist"]
)
def test_a_table_header_read_back_writes_its_comments(tmp_path, writer):
    src = _table_source(tmp_path)
    cols, header = torchfits.table.read_torch(src, return_header=True)
    assert header.comments("XTENSION") == ["binary table extension"]
    assert dict(header) == dict(torchfits.read_header(src, 1))
    out = str(tmp_path / "out.fits")
    if writer == "table.write":
        torchfits.table.write(out, cols, header=header)
    elif writer == "write":
        torchfits.write(out, cols, header=header)
    elif writer == "writer":
        with torchfits.table.writer(out, header=header) as stream:
            stream.write(cols)
    elif writer == "to_fits":
        torchfits.TableHDU.from_fits(src, 1).to_fits(out)
    else:
        table = torchfits.TableHDU.from_fits(src, 1)
        torchfits.HDUList([torchfits.TensorHDU(torch.zeros(1)), table]).write(out)
    _check(out, 1)


def test_a_card_s_own_comment_comes_first(tmp_path):
    data, header = _image_header(tmp_path)
    header["OBJECT"] = ("M32", "edited")
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, header=header)
    (card,) = [c for c in torchfits.read_header(out).cards if c.key == "OBJECT"]
    assert (card.value, card.comment) == ("M32", "edited")


def _scaled_image(tmp_path):
    # int16 storage with BSCALE/BZERO: read() returns the physical floats.
    src = str(tmp_path / "scaled.fits")
    torchfits.write(
        src,
        torch.arange(16, dtype=torch.int16).reshape(4, 4),
        header={
            "BSCALE": (0.5, "linear factor"),
            "BZERO": (100.0, "zero point"),
            "OBJECT": OBJECT,
        },
    )
    data, header = torchfits.read(src, return_header=True)
    assert data.dtype == torch.float32
    assert header.comments("BSCALE") == ["linear factor"]
    return data, header


def _unsigned_image_as_floats(tmp_path):
    src = str(tmp_path / "unsigned.fits")
    pixels = torch.arange(16, dtype=torch.int32).reshape(4, 4).to(torch.uint16)
    torchfits.write(src, pixels, header={"OBJECT": OBJECT})
    data, header = torchfits.read(src, return_header=True)
    assert data.dtype == torch.uint16
    return data.to(torch.float32) * 1.5, header


@pytest.mark.parametrize("source", ["scaled", "unsigned"])
@pytest.mark.parametrize(
    "writer", ["write", "compressed", "hdulist", "insert", "replace"]
)
def test_new_pixels_under_a_read_header_leave_no_comment_cards(
    tmp_path, source, writer
):
    make = _scaled_image if source == "scaled" else _unsigned_image_as_floats
    data, header = make(tmp_path)
    out = str(tmp_path / "out.fits")
    hdu = 0
    if writer == "write":
        torchfits.write(out, data, header=header)
    elif writer == "compressed":
        torchfits.write(out, data, header=header, compress="GZIP_1")
        hdu = 1
    elif writer == "hdulist":
        torchfits.HDUList([torchfits.TensorHDU(data, header=header)]).write(out)
    else:
        torchfits.write(out, torch.zeros(1))
        torchfits.insert_hdu(out, torch.zeros(3), index=1)
        if writer == "insert":
            torchfits.insert_hdu(out, data, index=1, header=header)
        else:
            torchfits.replace_hdu(out, 1, data, header=header)
        hdu = 1
    _check(out, hdu)
    assert torch.equal(torchfits.read(out, hdu=hdu), data)


def test_random_groups_under_an_image_s_read_header_leave_no_comment_cards(
    tmp_path,
):
    from torchfits.hdu import RandomGroups

    _, header = _image_header(tmp_path)
    groups = RandomGroups(
        torch.arange(12, dtype=torch.float32).reshape(3, 2, 2),
        torch.arange(6, dtype=torch.float32).reshape(3, 2),
        ("UU", "VV"),
    )
    out = str(tmp_path / "out.fits")
    torchfits.write(out, groups, header=header)
    _check(out, 0)


@pytest.mark.parametrize("edit", ["drop", "select"])
def test_a_table_hdu_with_columns_renumbered_keeps_each_comment_on_its_column(
    tmp_path, edit
):
    src = str(tmp_path / "src.fits")
    torchfits.table.write(
        src,
        {"a": np.arange(3.0), "b": np.arange(3), "c": np.arange(3, dtype=np.int16)},
        header={
            "TUNIT1": ("m", "unit a"),
            "TUNIT2": ("kg", "unit b"),
            "TUNIT3": ("s", "unit c"),
            "TNULL3": (7, "null c"),
        },
    )
    hdu = torchfits.TableHDU.from_fits(src, 1)
    hdu = hdu.drop_columns(["a"]) if edit == "drop" else hdu.select(["c", "b"])
    out = str(tmp_path / "out.fits")
    hdu.to_fits(out)
    header = torchfits.read_header(out, 1)
    assert [c.key for c in header.cards if c.key.endswith("_COMMENT")] == []
    index = {header[f"TTYPE{i}"]: i for i in (1, 2)}
    assert {
        name: (header[f"TUNIT{i}"], header.comments(f"TUNIT{i}"))
        for name, i in index.items()
    } == {"b": ("kg", ["unit b"]), "c": ("s", ["unit c"])}
    tnull = f"TNULL{index['c']}"
    assert (header[tnull], header.comments(tnull)) == (7, ["null c"])


@pytest.mark.parametrize("payload", ["list", "hdulist"])
def test_a_compressed_write_keeps_the_comments_of_a_skipped_empty_primary(
    tmp_path, payload
):
    # A compressed write skips an empty primary and replays its header on
    # the primary it writes.
    src = str(tmp_path / "src.fits")
    image = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    torchfits.write(src, [torch.empty(0), image], header={"OBJECT": OBJECT})
    _, primary = torchfits.read(src, hdu=0, return_header=True)
    assert primary.comments("OBJECT") == ["the target"]
    out = str(tmp_path / "out.fits")
    if payload == "list":
        torchfits.write(out, [torch.empty(0), image], header=primary, compress="GZIP_1")
    else:
        # A header-only HDU takes no NAXIS cards.
        cards = [card for card in primary.cards if not card.key.startswith("NAXIS")]
        hdus = torchfits.HDUList(
            [torchfits.TensorHDU(header=cards), torchfits.TensorHDU(image)]
        )
        torchfits.write(out, hdus, compress="GZIP_1")
    _check(out, 0)
    assert torch.equal(torchfits.read(out, hdu=1), image)


@pytest.mark.parametrize(
    "key", ["HIERARCH OBJECT", "OBJECT  "], ids=["hierarch", "padded"]
)
def test_another_spelling_leaves_the_first_card_s_own_comment(tmp_path, key):
    from torchfits import Header

    cards = [
        ("OBJECT", "M31", "own"),
        (key, "M33", ""),
        ("OBJECT_COMMENT", "a keyword", ""),
    ]
    out = str(tmp_path / "out.fits")
    torchfits.write(out, torch.zeros(2, 2), header=Header(cards))
    header = torchfits.read_header(out)
    assert (header["OBJECT"], header.comments("OBJECT")) == ("M33", ["own"])
    assert header["OBJECT_COMMENT"] == "a keyword"


@pytest.mark.parametrize(
    "cards",
    [
        [("OBS", "x", ""), ("OBS_COMMENT", "a real value", "")],
        [("OBS", "x", ""), ("OBS_COMMENT", "a real value", "real kw")],
        [("OBS", "x", ""), ("HIERARCH OBS_COMMENT", "a real value", "")],
        [("OBS", "x", ""), ("OBS_COMMENT  ", "a real value", "")],
        [
            ("HIERARCH ESO OBS NAME", "n", ""),
            ("HIERARCH ESO OBS NAME_COMMENT", "a real value", ""),
        ],
    ],
    ids=["plain", "own-comment", "hierarch", "padded", "eso"],
)
@pytest.mark.parametrize("compress", [False, True], ids=["image", "compressed"])
def test_a_real_key_comment_keyword_is_written_back(tmp_path, cards, compress):
    # Such a keyword was taken for the comment of the one before it, and left the file.
    from torchfits import Header

    out = str(tmp_path / "out.fits")
    torchfits.write(
        out,
        torch.zeros(2, 2),
        header=Header(cards),
        compress="RICE_1" if compress else False,
    )
    header = torchfits.read_header(out, 1 if compress else 0)
    (base, _, comment), (key, value, _) = cards
    assert header[key.replace("HIERARCH ", "").strip()] == value
    assert header.comments(base.replace("HIERARCH ", "")) == [comment]


@pytest.mark.parametrize(
    "how", ["image", "compressed", "hdulist", "table", "writer", "insert"]
)
def test_a_new_comment_replaces_the_one_that_was_read(tmp_path, how):
    data, header = _image_header(tmp_path)
    header["OBJECT"] = ("M33", "new target")
    out = str(tmp_path / "out.fits")
    table = {"x": np.arange(3.0)}
    if how == "image":
        torchfits.write(out, data, header=header)
    elif how == "compressed":
        torchfits.write(out, data, header=header, compress="RICE_1")
    elif how == "hdulist":
        torchfits.write(
            out, torchfits.HDUList([torchfits.TensorHDU(data, header=header)])
        )
    elif how == "table":
        torchfits.table.write(out, table, header=header)
    elif how == "writer":
        with torchfits.table.writer(out, header=header) as writer:
            writer.write(table)
    else:
        torchfits.write(out, torch.zeros(1))
        torchfits.insert_hdu(out, data, index=1, header=header)
    back = torchfits.read_header(out, 0 if how in ("image", "hdulist") else 1)
    assert [c.key for c in back.cards if c.key.endswith("_COMMENT")] == []
    assert (back["OBJECT"], back.comments("OBJECT")) == ("M33", ["new target"])


def test_a_read_header_updated_from_read_header_stays_the_same(tmp_path):
    from torchfits import Header

    data, header = _image_header(tmp_path)
    merged = Header(header)
    merged.update(torchfits.read_header(str(tmp_path / "src_image.fits")))
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, header=merged)
    _check(out, 0)


def test_a_new_value_keeps_the_comment(tmp_path):
    # As in Astropy, and as for update_header(): only a new comment replaces the old one.
    path = str(tmp_path / "in.fits")
    cards = {
        "OBJECT": OBJECT,
        "GAIN": (1.5, "electrons"),
        "LONGKEY": ("L" * 150, "own"),
    }
    torchfits.write(path, torch.ones(2), header=cards)
    data, header = torchfits.read(path, return_header=True)
    header["OBJECT"] = "M33"
    header.update({"GAIN": 2.0})
    header["LONGKEY"] = "M" * 150
    header["NEW"] = 1
    out = str(tmp_path / "out.fits")
    torchfits.write(out, data, header=header)
    back = torchfits.read_header(out)
    changed = [tuple(back.card(key)) for key in ("OBJECT", "GAIN", "LONGKEY", "NEW")]
    assert changed == [
        ("OBJECT", "M33", "the target"),
        ("GAIN", 2.0, "electrons"),
        ("LONGKEY", "M" * 150, "own"),
        ("NEW", 1, ""),
    ]
    for comment in ("", None):
        header["OBJECT"] = ("M34", comment)
        assert tuple(header.card("OBJECT")) == ("OBJECT", "M34", "")


@pytest.mark.parametrize("key", ["GAIN", "gain", "HIERARCH GAIN"])
def test_a_header_beside_that_of_an_hdu_keeps_its_comments(tmp_path, key):
    header = {"GAIN": (1.5, "electrons"), "OBJECT": OBJECT}
    out = str(tmp_path / "out.fits")
    hdu = {"data": torch.ones(2), "header": header}
    torchfits.write(out, hdu, header={key: 2.0})
    back = torchfits.read_header(out)
    assert tuple(back.card("GAIN")) == ("GAIN", 2.0, "electrons")
    torchfits.write(out, hdu, header={key: (3.0, "other")}, overwrite=True)
    assert tuple(torchfits.read_header(out).card("GAIN")) == ("GAIN", 3.0, "other")
