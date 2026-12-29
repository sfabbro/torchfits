"""Seeded stories of files on a server that changes, fails and has moods.

Every version of a file has its number in each pixel, row and header. Whatever happens to
the server and to the cache, a read gives one version and never parts of two. It gives the
newest one if the server names its versions, and it only fails if the server does.
"""

from __future__ import annotations

import gzip
import importlib.util
import random
import shutil
from pathlib import Path
from typing import Any

import _fuzz as fuzz
import pytest
import torch

import torchfits
from _web import Web
from torchfits import cache, staging, table
from torchfits import _cache_store as store
from torchfits import _decoded as decoded
from torchfits._io_engine import range_cache, remote_partial
from torchfits._io_engine.range_fetch import RangeSourceChanged
from torchfits._sources import fs, open_source
from torchfits.data import FitsImageDataset, remote

pytestmark = pytest.mark.fuzz

VERSIONS = range(1, 13)
SCHEMES = ["http", "s3"] if importlib.util.find_spec("obstore") else ["http"]
SIDE = 300
ROWS = 4000


def _file(folder: Path, version: int) -> bytes:
    """An image, a table and a compressed image. Every third version is longer."""
    path = str(folder / f"{version}.fits")
    side = SIDE + 60 * (version % 3 == 0)
    where = torch.arange(side * side).reshape(side, side) % 90
    image = (100 * version + where).to(torch.int16)
    number = 100_000 * version + torch.arange(ROWS)
    rows = {
        "A": number,
        "B": number.to(torch.float64),
        "L": [number[i : i + i % 3] for i in range(ROWS)],
    }
    torchfits.write(path, image, header={"VERSION": version})
    torchfits.insert_hdu(path, rows, 1, header={"EXTNAME": "CAT", "VERSION": version})
    torchfits.insert_hdu(path, image, 2, compress="RICE_1", header={"VERSION": version})
    return Path(path).read_bytes()


@pytest.fixture(scope="module")
def versions(tmp_path_factory) -> dict[str, list[bytes]]:
    folder = tmp_path_factory.mktemp("versions")
    plain = [b"", *(_file(folder, version) for version in VERSIONS)]
    return {"a.fits": plain, "z.fits.gz": [gzip.compress(one, 1) for one in plain]}


def _of_pixels(pixels: Any) -> set[int]:
    return set((torch.as_tensor(pixels).ravel().long() // 100).unique().tolist())


def _of_rows(rows: Any) -> set[int]:
    if not isinstance(rows, dict):
        rows = rows.to_pydict()
    found: set[int] = set()
    for cells in rows.values():
        if isinstance(cells, list) and not isinstance(cells[0], (int, float)):
            cells = torch.cat([torch.as_tensor(cell).ravel() for cell in cells])
        numbers = torch.as_tensor(cells).ravel().long()
        found.update((numbers // 100_000).unique().tolist())
    return found


BOXES = [(0, 0), (250, 3), (130, 250), (9, 140)]


def _cutouts(url: str) -> set[int]:
    return _of_pixels(torchfits.read_cutouts(url, 0, BOXES, 32))


def _opened(url: str) -> set[int]:
    with torchfits.open(url) as file:
        found = {int(hdu.header["VERSION"]) for hdu in file}
        return found | _of_pixels(file[0].to_tensor()) | _of_pixels(file[2].to_tensor())


def _dataset(url: str, layout: str) -> set[int]:
    images = FitsImageDataset([url], hdu=0, return_label=False, cache_layout=layout)
    return _of_pixels(images[0])


# They ask the server whether the file has changed.
PARTS = {
    "read": lambda url: _of_pixels(torchfits.read(url)),
    "read rice": lambda url: _of_pixels(torchfits.read(url, 2)),
    "read all": lambda url: _of_pixels(
        torch.cat([one.ravel() for one in torchfits.read(url, hdu=[0, 2])])
    ),
    "header": lambda url: {torchfits.read_header(url, "CAT")["VERSION"]},
    "image and header": lambda url: (
        lambda both: _of_pixels(both[0]) | {both[1]["VERSION"]}
    )(torchfits.read(url, 0, return_header=True)),
    "subset": lambda url: _of_pixels(torchfits.read_subset(url, 0, 5, 100, 90, 280)),
    "rice subset": lambda url: _of_pixels(torchfits.read_subset(url, 2, 9, 9, 99, 280)),
    "cutouts": _cutouts,
    "table": lambda url: _of_rows(table.read(url, "CAT")),
    "rows": lambda url: _of_rows(table.read(url, 1, rows=[3, 3990, 1700])),
    "slice": lambda url: _of_rows(
        table.read(url, 1, ["A", "L"], row_slice=(1000, 3000))
    ),
    "where": lambda url: _of_rows(table.read(url, 1, ["A"], where="B > 0 AND A > 9")),
    "tensors": lambda url: _of_rows(table.read_torch(url, 1, columns=["B", "L"])),
    "scan": lambda url: set().union(
        *map(_of_rows, table.scan(url, 1, columns=["A", "B"], batch_size=1500))
    ),
}
# They take the copy in the cache as long as it is there.
WHOLE = {
    "open": _opened,
    "dataset": lambda url: _dataset(url, "raw"),
    "dataset fits": lambda url: _dataset(url, "fits"),
    "dataset blocks": lambda url: _dataset(url, "blocks"),
    "stage": lambda url: _opened(torchfits.stage([url]).paths[0]),
}


def _names(kind: str, where: str) -> Any:
    """What a server does to the names of a version in its answers to HEAD or GET."""

    def change(command: str, names: dict[str, str]) -> dict[str, str]:
        if command != where:
            return names
        if kind == "weak":
            return {k: "W/" * (k == "ETag") + name for k, name in names.items()}
        return {k: name for k, name in names.items() if k != kind}

    return change


class Story:
    def __init__(self, web: Web, versions: Any, folder: Path, patch: Any, seed: int):
        self.web, self.versions, self.folder, self.patch = web, versions, folder, patch
        self.chance = random.Random(seed)
        self.told = [f"seed {seed}"]
        self.now = dict.fromkeys(versions, 0)
        #: What whole copies are at least, after a refresh.
        self.least = dict.fromkeys(versions, 1)
        self.is_well = True
        self.is_online = True
        self.has_weak_names = False
        for name in versions:
            self.next_version(name)
        # A budget that has room for one of the files, or less.
        self.has_budget = False
        for budget in ("TORCHFITS_CACHE_MAX_BYTES", "TORCHFITS_RANGE_CACHE_BYTES"):
            most = self.chance.choice([None, None, None, "1M", "200K"])
            if most is not None:
                patch.setenv(budget, most)
                self.has_budget = True
                self.told.append(f"{budget}={most}")
        if self.chance.random() < 0.3:
            patch.setenv("TORCHFITS_LOCAL_CACHE", str(folder / "near"))
            self.told.append("two levels")

    def __str__(self) -> str:
        return "\n".join(self.told)

    def next_version(self, name: str) -> None:
        self.now[name] = min(self.now[name] + 1, VERSIONS[-1])
        self.web.files[f"sky/{name}"] = self.versions[name][self.now[name]]

    def change_a_file(self) -> str:
        name = self.chance.choice(list(self.now))
        self.next_version(name)
        return f"{name} is {self.now[name]}"

    def change_the_server(self) -> str:
        web = self.web
        what = self.chance.choice(
            ["has_etag", "has_times", "has_names_in_get"]
            + ["has_ranges", "has_conditions", "chunk", "names"]
        )
        if what == "names":
            kind = self.chance.choice(["", "weak", "ETag", "Last-Modified"])
            where = self.chance.choice(["HEAD", "GET"])
            web.names, self.has_weak_names = _names(kind, where), kind == "weak"
            return f"names: {kind or 'all'} {where}"
        if what == "chunk":
            web.is_chunked = not web.is_chunked
            return f"chunked: {web.is_chunked}"
        setattr(web, what, not getattr(web, what))
        return f"{what}: {getattr(web, what)}"

    def fail_or_work(self) -> str:
        status = self.chance.choice([None, 503, 404, 403]) if self.is_well else None
        self.is_well = status is None
        self.web.status = lambda path: status
        return f"status {status}"

    def go_offline_or_online(self) -> str:
        self.is_online = not self.is_online
        self.patch.setenv("TORCHFITS_OFFLINE", "0" if self.is_online else "1")
        return f"online: {self.is_online}"

    def clean(self) -> str:
        how = self.chance.choice(["all", "some", "clear_cache", "ranges", "near"])
        if how == "clear_cache":
            cache.clear_cache(disk=True)
        elif how == "all":
            shutil.rmtree(self.folder, ignore_errors=True)
        elif how == "near":
            shutil.rmtree(self.folder / "near", ignore_errors=True)
        else:
            for path in sorted(self.folder.rglob("*")):
                wanted = how == "ranges" and "ranges" in str(path)
                if path.is_file() and (wanted or self.chance.random() < 0.3):
                    path.unlink()
        return how

    def begin_a_process(self) -> str:
        for memo in (
            remote_partial._compared,
            remote_partial._outdated,
            staging._entries,
            decoded._resolve_memo,
            store._verified,
            remote._placements,
        ):
            memo.clear()
        range_cache._default = None
        return ""

    def refresh(self) -> str:
        name, url = self.a_url()
        try:
            torchfits.stage([url], refresh=True)
        except OSError as error:
            assert not (self.is_well and self.is_online), f"{self}\n{error!r}"
            return f"{url} {type(error).__name__}"
        if self.is_well and self.is_online:
            self.least[url] = self.now[name]
        return url

    def a_url(self) -> tuple[str, str]:
        name = self.chance.choice(list(self.now))
        scheme = self.chance.choice(SCHEMES)
        # Every object store gives parts, the length of an object, and names that it
        # knows again.
        web = self.web
        is_store = web.has_ranges and not (web.is_chunked or self.has_weak_names)
        if scheme == "s3" and is_store:
            return name, f"s3://sky/{name}"
        return name, self.web.url(f"sky/{name}")

    def read(self) -> str:
        name, url = self.a_url()
        is_partial = self.chance.random() < 0.7
        how = self.chance.choice(list(PARTS if is_partial else WHOLE))
        before = self.now[name]
        copy_file = fs.copy_file
        trouble = self.trouble(name, url) if self.chance.random() < 0.4 else ""
        self.told.append(f"{how} {url} {trouble}")
        is_fine = self.is_well and self.is_online
        try:
            found = (PARTS if is_partial else WHOLE)[how](url)
        except Exception as error:
            # A scan cannot go on with batches of another version.
            is_other = how == "scan" and isinstance(error, RangeSourceChanged)
            is_expected = not is_fine or is_other and "changes" in trouble
            assert is_expected and isinstance(error, OSError), f"{self}\n{error!r}"
            return f"{type(error).__name__}"
        finally:
            self.web.wait = lambda path: 0.0
            self.web.cut = lambda path: None
            fs.copy_file = copy_file
        assert len(found) == 1, f"{self}\n{found}"
        (version,) = found
        least = self.least.get(url, 1)
        if is_partial and is_fine and self.names_versions():
            least = before
        elif is_partial and not is_fine and self.has_budget:
            # The whole copy can be gone, and then older parts are all that there is.
            least = 1
        assert least <= version <= self.now[name], f"{self}\n{version}"
        return f"gives {version}"

    def names_versions(self) -> bool:
        """Whether the server does so when it is asked."""
        web = self.web
        names = {"ETag": web.has_etag, "Last-Modified": web.has_times}
        there = {name: "" for name, is_there in names.items() if is_there}
        return bool(web.names("HEAD", there))

    def trouble(self, name: str, url: str) -> str:
        """Something that happens at one of the next answers."""
        left = [self.chance.randrange(4)]
        kinds = ["changes", "breaks", "is cleaned"]
        if "two levels" in self.told:
            kinds.append("changes, says another node")
        kind = self.chance.choice(kinds)
        answer = left[0]

        def is_time() -> bool:
            left[0] -= 1
            return left[0] == -1

        if kind == "breaks":
            many = self.chance.choice([0, 1000, 100_000])
            self.web.cut = lambda path: many if is_time() else None
        elif kind == "changes, says another node":
            self.a_node_comes_between(name, url)
            return kind
        elif kind == "changes":
            self.web.wait = lambda path: (
                self.next_version(name) or 0.0 if is_time() else 0
            )
        else:
            self.web.wait = lambda path: (
                shutil.rmtree(self.folder, ignore_errors=True) or 0.0
                if is_time()
                else 0
            )
        return f"{kind} at answer {answer}"

    def a_node_comes_between(self, name: str, url: str) -> None:
        """It replaces the copy that all nodes share while this one copies it."""
        copy_file, times = fs.copy_file, self.chance.randrange(1, 4)

        def copy(there: Path, here: Path) -> None:
            nonlocal times
            copy_file(there, here)
            times -= 1
            if times < 0:  # the last copy has the lock
                return
            self.next_version(name)
            try:
                store.ensure(
                    open_source(url), cache_dir=store.tiers()[1].root, refresh=True
                )
            except OSError as error:
                assert not (self.is_well and self.is_online), f"{self}\n{error!r}"

        fs.copy_file = copy

    def go_on(self) -> None:
        steps = {
            self.read: 12,
            self.change_a_file: 4,
            self.change_the_server: 2,
            self.fail_or_work: 1 if self.is_well else 3,
            self.go_offline_or_online: 0.5 if self.is_online else 3,
            self.clean: 1,
            self.begin_a_process: 1,
            self.refresh: 1,
        }
        step = self.chance.choices(list(steps), list(steps.values()))[0]
        said = step()
        if step == self.read:
            self.told[-1] += f" {said}"
        else:
            self.told.append(f"{step.__name__} {said}")


@pytest.mark.parametrize("seed", fuzz.seeds(40))
def test_a_file_on_a_server(web: Web, versions, tmp_path, monkeypatch, seed):
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    monkeypatch.setenv("AWS_ENDPOINT_URL", web.base)
    monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
    monkeypatch.setenv("AWS_ALLOW_HTTP", "true")
    monkeypatch.setenv("AWS_REGION", "here")
    monkeypatch.setattr("torchfits._sources.base.sleep", lambda seconds: None)
    monkeypatch.setattr(remote_partial, "_compared", {})
    monkeypatch.setattr(remote_partial, "_outdated", {})
    story = Story(web, versions, tmp_path / "cache", monkeypatch, seed)
    for _step in range(30):
        story.go_on()
