"""Files of an address behind which there are several web servers.

Apache can put the number of a file on its disk into the ETag, so that each of the
machines gives the same file another one. Those of fits.gsfc.nasa.gov do. Half of the
requests for a part ended with "remote file changed".
"""

from __future__ import annotations

from itertools import count

import numpy as np
import pytest

import torchfits
from torchfits import stage
from torchfits._io_engine.range_fetch import HttpRangeSource, RangeSourceChanged
from torchfits._sources.base import SourceVersion, tag_of_file

IMAGE = np.arange(4_000_000, dtype="f4").reshape(2000, 2000)
FORMS = {
    # as the machines of fits.gsfc.nasa.gov do
    "one inode": ('"{size:x}-{time:x}"', '"23801102-{size:x}-{time:x}"'),
    "two inodes": ('"1f-{size:x}-{time:x}"', '"a2-{size:x}-{time:x}"'),
}


@pytest.fixture
def farm(web, tmp_path):
    """A server that answers with the next one of these tags each time."""
    path = tmp_path / "a.fits"
    torchfits.write(str(path), IMAGE)
    web.files["a.fits"] = path.read_bytes()
    web.has_times = True

    def answer(*forms, time=1_700_000_000_000_250):
        turn = count()
        web.tag = lambda data, _: forms[next(turn) % len(forms)].format(
            size=len(data), time=time
        )
        return web.url("a.fits")

    return answer


@pytest.mark.parametrize("forms", FORMS.values(), ids=FORMS)
def test_parts_of_a_file(web, farm, forms):
    url = farm(*forms)
    for x in range(0, 60, 10):
        got = torchfits.read_subset(url, 0, x, 1500, x + 5, 1510)
        assert np.array_equal(got.numpy(), IMAGE[1500:1510, x : x + 5])
    # One request found it out, and the others have asked for the time.
    assert [status for _, status, _ in web.log].count(200) <= 1


def test_a_whole_file_stays_in_the_cache(web, farm):
    url = farm(*FORMS["one inode"])
    path = stage(url)
    web.sent.clear()
    for _ in range(4):
        assert stage(url, refresh=True) == path
    assert not web.sent


def test_a_new_version_is_an_error(web, farm):
    source = HttpRangeSource(farm(*FORMS["one inode"]))
    before = source.stat()
    for _ in range(4):
        assert source.read_range(0, 9, expect=before)[0] == b"SIMPLE  ="
    # Within the same second, and with the same size.
    farm(*FORMS["one inode"], time=1_700_000_000_000_251)
    for _ in range(4):
        with pytest.raises(RangeSourceChanged):
            source.read_range(0, 9, expect=before)
    # With the same names, but later.
    farm(*FORMS["one inode"])
    web.files["a.fits"] = web.files["a.fits"].replace(b"SIMPLE", b"Simple")
    for _ in range(4):
        with pytest.raises(RangeSourceChanged):
            source.read_range(0, 9, expect=before)


def test_other_tags_are_names_of_versions(farm):
    """A hash that differs means another file, whatever its time is."""
    url = farm(
        '"5d41402abc4b2a76b9719d911017c592"', '"7d793037a0760186574b0282f2f435e7"'
    )
    source = HttpRangeSource(url)
    before = source.stat()
    with pytest.raises(RangeSourceChanged):
        source.read_range(0, 9, expect=before)


def test_tags_of_apache():
    time = "Thu, 04 Jan 2007 21:58:35 GMT"
    short, long = '"7c8a80-4263e1096f8c0"', '"23801102-7c8a80-4263e1096f8c0"'
    assert (
        tag_of_file(long, 8161920, time) == tag_of_file(short, 8161920, time) == short
    )
    for tag, size, modified in [
        (long, 8161921, time),
        (long, 8161920, "Thu, 04 Jan 2007 21:58:36 GMT"),
        (long, 8161920, "yesterday"),
        (long, 8161920, None),
        (long, None, time),
        ('"23801102-7c8a80-4263e1096f8c0-gzip"', 8161920, time),
        ('"4263e1096f8c0"', 8161920, time),
        (None, 8161920, time),
    ]:
        assert tag_of_file(tag, size, modified) == tag
    versions = [SourceVersion(8161920, tag, time) for tag in (short, long, "W/" + long)]
    assert all(one.same_as(other) for one in versions for other in versions)
    other = SourceVersion(8161920, '"23801102-7c8a80-4263e1096f8c1"', time)
    assert versions[0].same_as(other) is False
