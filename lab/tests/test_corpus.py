"""The list of real files is sound, and the download survives what networks and archives do."""

import hashlib
import http.server
import re
import threading
import urllib.request
from pathlib import Path

import pytest

from gate import corpus

CONTENT = bytes(range(251)) * 40000
KEPT = 5_000_000


class Archive(http.server.BaseHTTPRequestHandler):
    """Sends CONTENT. `server.behaviour` says what is odd about it, and `server.asked` holds the ranges it was sent."""

    def do_GET(self):
        how, asked = self.server.behaviour, self.headers.get("Range")
        if self.path == "/link":
            return self.answer(200, b'{"url": "https://archive.test/file"}')
        self.server.asked.append(asked)
        if how == "gone":
            return self.answer(404, b"")
        if how == "busy once" and len(self.server.asked) == 1:
            return self.answer(503, b"")
        first, last = (int(x) for x in re.fullmatch(r"bytes=(\d+)-(\d+)", asked).groups())
        body = CONTENT[::-1] if how == "another file" else CONTENT
        if how == "knows no ranges":
            return self.answer(200, body)
        length = len(CONTENT) + (how == "another length")
        cut = 1_000_000 if how == "breaks once" and len(self.server.asked) == 1 else None
        self.answer(206, body[first : last + 1], cut, {"Content-Range": f"bytes {first}-{last}/{length}"})

    def answer(self, status, body, cut=None, headers=None):
        self.send_response(status)
        for name, value in {"Content-Length": len(body), **(headers or {})}.items():
            self.send_header(name, str(value))
        self.end_headers()
        try:
            self.wfile.write(body[:cut])
        except ConnectionError:  # the client has enough
            pass

    def log_message(self, *_):
        pass


@pytest.fixture
def archive(monkeypatch, tmp_path):
    """A server on this machine that the corpus takes for https://archive.test."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Archive)
    server.behaviour, server.asked = "", []
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    real = urllib.request.urlopen

    def here(request, timeout):
        assert request.full_url.startswith("https://archive.test/")
        local = f"http://127.0.0.1:{server.server_port}/{request.full_url.rsplit('/', 1)[1]}"
        return real(urllib.request.Request(local, headers=dict(request.header_items())), timeout=timeout)

    monkeypatch.setattr(corpus.urllib.request, "urlopen", here)
    monkeypatch.setattr(corpus.time, "sleep", lambda _: None)
    monkeypatch.setenv("TORCHFITS_DATA", str(tmp_path))
    yield server
    server.shutdown()
    server.server_close()


def wanted(**changes):
    content = CONTENT[:KEPT]
    entry = {
        "name": "file",
        "path": "sub/file.fits",
        "address": "https://archive.test/file",
        "size": KEPT,
        "whole": len(CONTENT),
        "sha256": hashlib.sha256(content).hexdigest(),
        "hdus": (1,),
        "tests": "",
    }
    return corpus.File(**{**entry, **changes})


def test_the_list_is_sound():
    files = corpus.files()
    assert len({f.name for f in files}) == len({f.path for f in files}) == len(files)
    kinds = {f.name for f in files if not f.like}
    for f in files:
        assert f.address.startswith("https://")
        assert re.fullmatch("[0-9a-f]{64}", f.sha256)
        assert not Path(f.path).is_absolute() and ".." not in Path(f.path).parts
        assert f.size > 0 and f.hdus and f.tests
        assert f.whole is None or f.whole > f.size
        assert f.like is None or f.like in kinds


def test_only_known_names():
    assert [f.name for f in corpus.files(["LS10", "PS1"])] == ["LS10", "PS1"]
    with pytest.raises(KeyError, match="M31"):
        corpus.files(["LS10", "M31"])


@pytest.mark.parametrize("behaviour", ["", "breaks once", "busy once", "knows no ranges"])
def test_a_file_arrives(archive, behaviour):
    archive.behaviour = behaviour
    file = wanted()
    corpus.fetch(file)
    corpus.check(file)
    assert file.local.read_bytes() == CONTENT[:KEPT]
    assert [p.name for p in file.local.parent.iterdir()] == ["file.fits"]
    requests = len(archive.asked)
    corpus.fetch(file)
    assert len(archive.asked) == requests, "a file that is there was fetched again"


def test_a_broken_download_goes_on_where_it_stopped(archive):
    archive.behaviour = "breaks once"
    corpus.fetch(wanted())
    assert archive.asked == [f"bytes=0-{KEPT - 1}", f"bytes=1000000-{KEPT - 1}"]


def test_a_spoiled_rest_is_thrown_away(archive):
    file = wanted()
    file.local.parent.mkdir()
    file.local.with_name("file.fits.part").write_bytes(b"\0" * 1000)
    corpus.fetch(file)
    corpus.check(file)
    assert archive.asked == [f"bytes=1000-{KEPT - 1}", f"bytes=0-{KEPT - 1}"]


@pytest.mark.parametrize("behaviour", ["gone", "another file", "another length"])
def test_nothing_wrong_gets_into_the_corpus(archive, behaviour):
    archive.behaviour = behaviour
    with pytest.raises(OSError):
        corpus.fetch(wanted())
    assert not wanted().local.exists()
    assert len(archive.asked) == 1, "asking again does not help, and it is not polite"


def test_a_damaged_copy_is_noticed_and_replaced(archive):
    file = wanted()
    file.local.parent.mkdir()
    file.local.write_bytes(b"\0" * KEPT)
    with pytest.raises(OSError, match="is not the file"):
        corpus.check(file)
    corpus.fetch(file)
    corpus.check(file)


def test_an_address_can_answer_with_the_link(archive):
    file = wanted(address="https://archive.test/link", link="url")
    corpus.fetch(file)
    corpus.check(file)


def test_only_https(archive):
    with pytest.raises(ValueError, match="https"):
        corpus.fetch(wanted(address="http://archive.test/file"))


def test_the_exit_status_tells(archive, monkeypatch, capsys):
    monkeypatch.setattr(corpus, "files", lambda names=(): [wanted()])
    assert corpus.main(["check"]) == 1
    assert "python -m gate corpus fetch file" in capsys.readouterr().out
    assert corpus.main(["list"]) == 0
    assert corpus.main(["fetch"]) == 0
    assert corpus.main(["check", "file"]) == 0
    archive.behaviour = "gone"
    wanted().local.unlink()
    assert corpus.main(["fetch"]) == 1
