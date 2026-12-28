"""The real files behind the probes: where they lie, where they come from, and whether they are still the same.

corpus.toml lists them. They are looked up below $TORCHFITS_DATA, by default ~/.cache/torchfits/survey.
"""

import argparse
import fcntl
import hashlib
import http.client
import json
import os
import re
import sys
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CHUNK = 1 << 20
TRIES = 4


@dataclass(frozen=True)
class File:
    """One entry of corpus.toml, which explains the fields."""

    name: str
    path: str
    address: str
    size: int
    sha256: str
    hdus: tuple
    tests: str
    link: str | None = None
    whole: int | None = None
    like: str | None = None
    slow: bool = False
    table: bool = False

    @property
    def local(self):
        return folder() / self.path

    @property
    def is_here(self):
        """Whether the file is there in full. Only `check` reads its content."""
        return self.local.is_file() and self.local.stat().st_size == self.size


def folder():
    return Path(os.environ.get("TORCHFITS_DATA") or Path.home() / ".cache/torchfits/survey")


def files(names=()):
    """The entries of corpus.toml with these names, or all of them."""
    listed = tomllib.loads(Path(__file__).with_name("corpus.toml").read_text())["file"]
    known = {entry["name"]: File(**{**entry, "hdus": tuple(entry["hdus"])}) for entry in listed}
    unknown = sorted(set(names) - set(known))
    if unknown:
        raise KeyError(f"not in the corpus: {', '.join(unknown)}")
    return [known[name] for name in names or known]


def check(file):
    """Raise an error unless the local copy has the right content."""
    if not file.is_here:
        raise FileNotFoundError(f"it is not at {file.local}, `python -m gate corpus fetch {file.name}` gets it")
    if _sha256(file.local) != file.sha256:
        raise OSError(f"{file.local} is not the file that corpus.toml describes")


def fetch(file):
    """Download a file unless the right one is there. An interrupted download goes on where it stopped."""
    if _is_right(file):
        return
    file.local.parent.mkdir(parents=True, exist_ok=True)
    # One download at a time, over all processes, so that no archive sees more than one connection from here.
    with open(folder() / ".fetching", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _is_right(file):  # another process fetched it while this one waited
            return
        part = file.local.with_name(file.local.name + ".part")
        resumed = part.exists()
        _download(file, part)
        if resumed and _sha256(part) != file.sha256:  # what was left of the last attempt can be spoiled: start over
            part.unlink()
            _download(file, part)
        if _sha256(part) != file.sha256:
            part.unlink()
            raise OSError(f"{file.address} does not send the file that corpus.toml describes")
        os.replace(part, file.local)


def _is_right(file):
    return file.is_here and _sha256(file.local) == file.sha256


def _download(file, part):
    """Append what is missing to `part`, and try again when the connection breaks or the server is in trouble."""
    for left in reversed(range(TRIES)):
        try:
            return _append(file, part)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
            refused = isinstance(error, urllib.error.HTTPError) and error.code < 500
            if refused or not left:
                raise
            time.sleep(2 ** (TRIES - left))


def _append(file, part):
    have = part.stat().st_size if part.exists() else 0
    if have >= file.size:
        return
    address = file.address
    if file.link:
        with _open(address) as answer:
            address = json.load(answer)[file.link]
    with _open(address, f"bytes={have}-{file.size - 1}") as answer:
        if answer.status == 206:
            sent = re.fullmatch(r"bytes (\d+)-\d+/(\d+|\*)", answer.headers.get("Content-Range", ""))
            if not sent or int(sent[1]) != have or sent[2] not in ("*", str(file.whole or file.size)):
                raise OSError(f"asked for bytes {have} to {file.size - 1}, got {sent and sent[0]}")
        else:  # the server knows no ranges and sends everything from the start
            have = 0
        with open(part, "r+b" if have else "wb") as out:
            out.seek(have)
            while have < file.size and (data := answer.read(min(CHUNK, file.size - have))):
                have += out.write(data)
    if have < file.size:
        raise ConnectionError(f"the connection ended after {have} of {file.size} bytes")


def _open(address, byte_range=None):
    if not address.startswith("https://"):
        raise ValueError(f"not an https address: {address}")
    headers = {"User-Agent": "torchfits-corpus", "Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = byte_range
    return urllib.request.urlopen(urllib.request.Request(address, headers=headers), timeout=60)


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(argv=None):
    """`python -m gate corpus list|fetch|check [name ...]`. Returns the exit status."""
    parser = argparse.ArgumentParser(prog="python -m gate corpus", description=__doc__)
    parser.add_argument("action", choices=("list", "fetch", "check"))
    parser.add_argument("name", nargs="*", help="only these files")
    asked = parser.parse_args(argv)
    try:
        chosen = files(asked.name)
    except KeyError as error:
        parser.error(error.args[0])
    failed = 0
    for file in chosen:
        about = file.tests
        try:
            if asked.action == "list":
                state = "here" if file.is_here else "missing"
            else:
                {"fetch": fetch, "check": check}[asked.action](file)
                state = "ok"
        except (OSError, ValueError, KeyError, http.client.HTTPException) as error:
            failed, state, about = failed + 1, "FAILED", str(error)
        print(f"{file.name:16}{file.size / 1e6:8.1f} MB  {state:8}{about}", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
