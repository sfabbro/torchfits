"""``torchfits.table.group_members``: the FITS grouping convention."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

import torchfits


def _image(value: float, **cards):
    return torchfits.TensorHDU(
        torch.full((2, 3), value), header=torchfits.Header(cards)
    )


def _grouping(path, rows, **kwargs):
    columns = {
        "MEMBER_XTENSION": np.array([r[0] for r in rows], dtype="S8"),
        "MEMBER_NAME": np.array([r[1] for r in rows], dtype="S16"),
        "MEMBER_VERSION": np.array([r[2] for r in rows], dtype=np.int32),
        "MEMBER_POSITION": np.array([r[3] for r in rows], dtype=np.int32),
        "MEMBER_LOCATION": np.array(
            [r[4] for r in rows], dtype=f"S{max(64, *(len(r[4]) for r in rows))}"
        ),
        "MEMBER_URI_TYPE": np.array([r[5] for r in rows], dtype="S3"),
    }
    with torchfits.table.writer(
        str(path), extname="GROUPING", append=True, **kwargs
    ) as w:
        w.write(columns)


@pytest.fixture
def files(tmp_path):
    main = tmp_path / "obs" / "main.fits"
    main.parent.mkdir()
    torchfits.write(
        str(main),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(header=torchfits.Header({"OBJECT": "M31"})),
                _image(1.0, EXTNAME="SCI", EXTVER=1),
                _image(2.0, EXTNAME="SCI", EXTVER=2),
                _image(3.0, EXTNAME="ERR"),
            ]
        ),
    )
    other = tmp_path / "calib" / "flat.fits"
    other.parent.mkdir()
    torchfits.write(
        str(other),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(header=torchfits.Header({})),
                _image(9.0, EXTNAME="FLAT"),
            ]
        ),
    )
    _grouping(
        main,
        [
            # by name and version (a stale position the name overrides)
            ("IMAGE", "SCI", 2, 7, "", ""),
            # by position only
            ("IMAGE", "", 0, 4, "", ""),
            # in another file, relative to this one
            ("IMAGE", "FLAT", 0, 0, "../calib/flat.fits", "URL"),
            # remote: not opened, the position is used
            ("BINTABLE", "CAT", 1, 2, "https://example.org/cat.fits", "URL"),
        ],
    )
    return main, other


def test_members_resolve_to_path_and_hdu(files):
    main, other = files
    members = torchfits.table.group_members(str(main))
    assert [(m.path, m.hdu) for m in members] == [
        (str(main), 2),
        (str(main), 3),
        (str(other), 1),
        ("https://example.org/cat.fits", 1),
    ]
    first = members[0]
    assert (first.xtension, first.name, first.version, first.position) == (
        "IMAGE",
        "SCI",
        2,
        7,
    )
    assert members[1].name is None and members[1].location is None
    assert members[2].uri_type == "URL"
    # Each resolved member reads as that HDU.
    assert torchfits.read(first.path, hdu=first.hdu).flatten()[0] == 2.0
    assert torchfits.read(members[1].path, hdu=members[1].hdu).flatten()[0] == 3.0
    assert torchfits.read(members[2].path, hdu=members[2].hdu).flatten()[0] == 9.0


def test_hdu_argument_and_not_a_grouping_table(files, tmp_path):
    main, _ = files
    assert len(torchfits.table.group_members(main, hdu=4)) == 4
    plain = tmp_path / "plain.fits"
    torchfits.table.write(str(plain), {"A": np.arange(3)})
    with pytest.raises(ValueError, match="not a grouping table"):
        torchfits.table.group_members(str(plain), hdu=1)


def test_unknown_uri_type_is_refused(tmp_path):
    path = tmp_path / "g.fits"
    torchfits.write(str(path), torchfits.HDUList([_image(0.0)]))
    _grouping(path, [("IMAGE", "X", 1, 0, "x.fits", "ARK")])
    with pytest.raises(ValueError, match="only 'URL' locations"):
        torchfits.table.group_members(str(path))


@pytest.mark.parametrize("spelling", ["file:{}", "file://{}", "file://localhost{}"])
def test_file_url_locations_name_the_absolute_path(tmp_path, spelling):
    # file:/abs was joined onto the grouping file's directory and could not
    # be opened; file:///abs read as 9.0.
    flat = tmp_path / "flat.fits"
    torchfits.write(
        str(flat),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(header=torchfits.Header({})),
                _image(9.0, EXTNAME="FLAT"),
            ]
        ),
    )
    group = tmp_path / "obs" / "g.fits"
    group.parent.mkdir()
    torchfits.write(str(group), torchfits.HDUList([_image(0.0)]))
    location = spelling.format(flat)
    _grouping(group, [("IMAGE", "FLAT", 0, 0, location, "URL")])
    (member,) = torchfits.table.group_members(str(group))
    assert (member.path, member.hdu) == (str(flat), 1)
    assert torchfits.read(member.path, hdu=member.hdu).flatten()[0] == 9.0


def test_a_relative_url_with_escapes(tmp_path):
    """A URL has ``%20`` for a blank. The member was not found, and its HDU stayed a
    name."""
    folder = tmp_path / "raw data"
    folder.mkdir()

    def write(path, value):
        image = _image(value, EXTNAME="SCI")
        torchfits.write(str(path), torchfits.HDUList([image]))

    write(folder / "a b.fits", 1.0)
    main = tmp_path / "group.fits"
    write(main, 0.0)
    location = "raw%20data/a%20b.fits"
    _grouping(main, [("IMAGE", "SCI", 0, 0, location, "URL")])
    (member,) = torchfits.table.group_members(str(main), hdu="GROUPING")
    assert member.path == str(folder / "a b.fits")
    assert member.hdu == 0
    assert member.location == location
    # A file whose name has these characters comes first.
    (tmp_path / "raw%20data").mkdir()
    write(tmp_path / location, 2.0)
    (member,) = torchfits.table.group_members(str(main), hdu="GROUPING")
    assert member.path == str(tmp_path / location)


def test_file_url_for_another_host_is_not_a_local_file(tmp_path):
    # file://not-a-host/abs ignored the host and read the local decoy (42.0).
    decoy = tmp_path / "decoy.fits"
    torchfits.write(
        str(decoy),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(header=torchfits.Header({})),
                _image(42.0, EXTNAME="D"),
            ]
        ),
    )
    group = tmp_path / "g.fits"
    torchfits.write(str(group), torchfits.HDUList([_image(0.0)]))
    _grouping(group, [("IMAGE", "D", 0, 0, f"file://not-a-host{decoy}", "URL")])
    with pytest.raises(ValueError, match="not-a-host"):
        torchfits.table.group_members(str(group))


@pytest.mark.parametrize("absolute", [False, True])
def test_a_scheme_inside_a_location_is_a_local_member(tmp_path, absolute):
    # Only a leading scheme is a URL. Any "://" made a location absolute
    # (a relative one was not joined to the grouping file's directory) and
    # its member remote, so the EXTNAME was never looked up.
    folder = tmp_path / "d" / "http:"
    folder.mkdir(parents=True)
    flat = folder / "flat.fits"
    torchfits.write(
        str(flat),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(header=torchfits.Header({})),
                _image(9.0, EXTNAME="FLAT"),
            ]
        ),
    )
    group = tmp_path / "g.fits"
    torchfits.write(str(group), torchfits.HDUList([_image(0.0)]))
    location = f"{tmp_path}/d/http://flat.fits" if absolute else "d/http://flat.fits"
    _grouping(group, [("IMAGE", "FLAT", 0, 0, location, "URL")])
    (member,) = torchfits.table.group_members(str(group))
    assert os.path.realpath(member.path) == str(flat)
    assert member.hdu == 1
