"""Files in object stores: what their names mean, on which server they are, and workers
that are forked. A small web server is the store, which obstore asks without a key."""

from __future__ import annotations

import faulthandler
import os
import signal
import sys
import threading
from pathlib import Path

import pyarrow as pa
import pytest
import torch

import torchfits
from _web import image, serve
from torchfits import table
from torchfits._cache_store import entry_name
from torchfits._io_engine import range_cache, range_fetch, remote_partial
from torchfits._sources import ObjectStoreSource, open_source, redact_uri
from torchfits._sources.base import SourceAuthError, TransientFetchError
from torchfits._sources.objstore import _SERVER_ENV, _map_error
from torchfits.data import FitsImageDataset, make_loader, remote
from torchfits.http_util import HttpRangeNotSatisfied


@pytest.fixture(autouse=True)
def usual_servers(monkeypatch, tmp_path):
    for name in _SERVER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("TORCHFITS_OFFLINE", raising=False)


@pytest.fixture
def sky(monkeypatch):
    """A server with one bucket, ``sky``, and what puts an object there."""
    pytest.importorskip("obstore")
    with serve() as web:
        use(monkeypatch, web)
        yield web


def use(monkeypatch, web):
    monkeypatch.setenv("AWS_ENDPOINT_URL", web.base)
    monkeypatch.setenv("AWS_SKIP_SIGNATURE", "true")
    monkeypatch.setenv("AWS_ALLOW_HTTP", "true")
    monkeypatch.setenv("AWS_REGION", "here")


def value_of(url):
    return torchfits.read(url).unique().tolist()


def opened(url):
    with torchfits.open(url) as file:
        return file[0].to_tensor().unique().tolist()


@pytest.mark.parametrize(
    "key",
    [
        "a.fits",
        "a b.fits",
        "a%20b.fits",
        "a#1.fits",
        "a?b.fits",
        "a+b.fits",
        "ä/=&.fits",
    ],
)
def test_a_key_is_taken_as_it_is(key):
    source = ObjectStoreSource(f"s3://sky/{key}")
    assert (source.bucket, source.key, source.version) == ("sky", key, None)
    assert source.cache_key == source.display == f"s3://sky/{key}"
    # The cache finds its entries again by the name that it writes down.
    assert redact_uri(source.cache_key) == source.cache_key


def test_names_that_differ_little_are_different_objects(sky):
    names = ["a b.fits", "a%20b.fits", "a", "a#b.fits", "a?b.fits", "a+b.fits"]
    for number, name in enumerate(names):
        sky.files[f"sky/{name}"] = image(number)
    for number, name in enumerate(names):
        assert value_of(f"s3://sky/{name}") == [number]
    assert torchfits.open(f"s3://sky/{names[3]}")[0].to_tensor().unique() == 3
    assert torchfits.read_subset("s3://sky/a%20b.fits[0]", 0, 0, 0, 2, 2).tolist() == [
        [1, 1],
        [1, 1],
    ]


def test_the_version_and_a_signature_are_no_part_of_the_key():
    source = ObjectStoreSource("s3://sky/a?b.fits?versionId=x%2F7")
    assert (source.key, source.version) == ("a?b.fits", "x/7")
    assert source.cache_key == "s3://sky/a?b.fits?versionId=x%2F7"
    signed = "az://sky/a.fits?sv=2024&sig=SECRET&se=tomorrow"
    source = ObjectStoreSource(signed)
    assert (source.key, source.display) == ("a.fits", "az://sky/a.fits")
    assert "SECRET" not in redact_uri(signed)


@pytest.mark.parametrize("scheme", ["abfs", "abfss", "az", "azure"])
def test_a_container_and_an_account_in_the_name(scheme, monkeypatch):
    name = f"{scheme}://tiles@survey.dfs.core.windows.net/a/b.fits"
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME", "other")
    source = open_source(name)
    assert source.bucket == "tiles@survey.dfs.core.windows.net"
    assert source.key == "a/b.fits"
    assert source.cache_key == source.display == redact_uri(name) == name
    assert "SECRET" not in redact_uri(f"{scheme}://user:SECRET@tiles/b.fits")
    assert open_source(f"{scheme}://user:SECRET@tiles/b.fits").bucket == "tiles"


@pytest.mark.parametrize("scheme", ["abfs", "abfss"])
def test_obstore_understands_a_container_with_an_account(scheme):
    pytest.importorskip("obstore")
    from torchfits._sources.objstore import _store_for

    store = _store_for(scheme, "tiles@survey.dfs.core.windows.net")
    assert store.config["container_name"] == "tiles"
    assert store.config["account_name"] == "survey"


@pytest.mark.parametrize(
    "scheme, variables",
    [
        ("s3", {"AWS_ENDPOINT_URL": "http://user:SECRET@here:9000/"}),
        ("s3", {"AWS_ENDPOINT_URL_S3": "https://there"}),
        ("s3", {"AWS_ENDPOINT": "there"}),
        ("gs", {"GOOGLE_BASE_URL": "http://here"}),
        ("az", {"AZURE_STORAGE_ACCOUNT_NAME": "survey"}),
        ("az", {"AZURE_STORAGE_ACCOUNT_NAME": "s", "AZURE_ENDPOINT": "http://here"}),
        ("az", {"AZURE_STORAGE_USE_EMULATOR": "true"}),
    ],
)
def test_the_same_name_on_another_server_is_another_object(
    scheme, variables, monkeypatch, tmp_path
):
    url = f"{scheme}://sky/a.fits"
    usual, usual_path = open_source(url).cache_key, remote.cache_path_for_url(url)
    usual_given = remote.cache_path_for_url(url, cache_dir=tmp_path)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    source = open_source(url)
    assert source.cache_key != usual and source.display == url
    assert "SECRET" not in source.cache_key
    assert redact_uri(source.cache_key) == source.cache_key
    assert remote.cache_path_for_url(url) != usual_path
    assert remote.cache_path_for_url(url, cache_dir=tmp_path) != usual_given
    assert usual_path.name == entry_name(url)


def test_two_servers_with_the_same_names(sky, monkeypatch):
    sky.files["sky/a.fits"] = image(1)
    with serve() as other:
        other.files["sky/a.fits"] = image(2)
        for read in (value_of, opened):
            use(monkeypatch, sky)
            assert read("s3://sky/a.fits") == [1]
            use(monkeypatch, other)
            assert read("s3://sky/a.fits") == [2]
        # The variable for S3 alone counts more than the one for all services of AWS.
        monkeypatch.setenv("AWS_ENDPOINT_URL_S3", sky.base)
        assert value_of("s3://sky/a.fits") == [1]


@pytest.mark.parametrize("given", [False, True])
@pytest.mark.parametrize("layout", ["staged", "raw", "fits", "blocks"])
def test_a_dataset_and_a_stage_after_a_change_of_the_server(
    sky, monkeypatch, tmp_path, layout, given
):
    """What this process has noted about a name belongs to one server."""
    root = tmp_path / "here" if given else None

    def value():
        if layout == "staged":
            staged = torchfits.stage(["s3://sky/a.fits"], root)
            return value_of(staged.paths[0])
        images = FitsImageDataset(
            ["s3://sky/a.fits"],
            return_label=False,
            cache_dir=root,
            cache_layout=layout,
        )
        return images[0].unique().tolist()

    sky.files["sky/a.fits"] = image(1)
    with serve() as other:
        other.files["sky/a.fits"] = image(2)
        for _again in range(3):
            use(monkeypatch, sky)
            assert value() == [1]
            use(monkeypatch, other)
            assert value() == [2]


def test_an_object_without_any_bytes(sky):
    sky.files["sky/a.fits"] = b""
    for read in (torchfits.read, torchfits.read_header, torchfits.open, table.read):
        with pytest.raises(torchfits.FITSFormatError, match="s3://sky/a.fits.*empty"):
            read("s3://sky/a.fits")
    source = ObjectStoreSource("s3://sky/a.fits")
    assert source.read_range(0, 10) == b""
    found = source.fetch_small(1000)
    assert found is not None and found.payload == b"" and found.version.size == 0


def test_a_status_in_the_name_of_an_object_is_none():
    """The text of an error has the name of the object, often three times."""

    def kind(status):
        name = "timeout-403/416-reset.fits"
        return type(
            _map_error(
                RuntimeError(
                    f"Generic S3 error: Error performing GET http://here/sky/{name} in "
                    f"1ms - Server returned non-2xx status code: {status}: <?xml "
                    f'version="1.0"?>\n<Error><Key>{name}</Key><Resource>/sky/{name}'
                    "</Resource></Error>"
                ),
                f"s3://sky/{name}",
            )
        )

    assert kind(503) is TransientFetchError
    assert kind(400) is OSError
    assert kind(401) is SourceAuthError
    assert kind(416) is HttpRangeNotSatisfied


def test_a_status_in_an_id_or_a_time_is_none():
    """About one of 450 ids of 64 hexadecimal digits has a 416 between two letters. So a
    busy server or a missing file was taken for the end of an object now and then."""

    def kind(status, digits):
        return type(
            _map_error(
                RuntimeError(
                    f"Generic S3 error: Error performing GET http://here/sky/a.fits in "
                    f"{digits}.25ms - Server returned non-2xx status code: {status} : "
                    f'<?xml version="1.0"?>\n<Error><Code>Any</Code><RequestId>18A'
                    f"{digits}F</RequestId><HostId>dd{digits}bab4ad{digits}+/=</HostId>"
                    f"</Error>\n\nDebug source:\nGeneric {{ elapsed: {digits}.25ms }}"
                ),
                "s3://sky/a.fits",
            )
        )

    for digits in (401, 403, 416, 429, 500, 503):
        assert kind(400, digits) is OSError
        assert kind(403, digits) is SourceAuthError
        assert kind(503, digits) is TransientFetchError
        assert kind(416, digits) is HttpRangeNotSatisfied


def test_an_object_without_an_etag(sky, monkeypatch):
    """Its parts cannot be asked for by ``If-Match``, and are read without it."""
    from torchfits._sources import objstore

    monkeypatch.setattr(objstore, "PARALLEL_MIN_BYTES", 1000)
    monkeypatch.setattr(objstore, "PART_BYTES", 3000)
    sky.has_etag = False
    sky.files["sky/a.fits"] = image(7)
    assert value_of("s3://sky/a.fits") == [7]
    local = remote.resolve_local_path("s3://sky/a.fits")
    with open(local, "rb") as file:
        assert file.read() == image(7)


@pytest.mark.parametrize("has_times", [False, True])
def test_fetch_an_object_without_an_etag_again(sky, has_times):
    """``refresh`` keeps a copy only if the store says that it is the newest version, by
    an ETag or a time."""
    sky.has_etag, sky.has_times = False, has_times
    url = "s3://sky/a.fits"
    for value in (1, 2):
        sky.files["sky/a.fits"] = image(value)
        report = torchfits.stage(url, refresh=True)
        assert len(report.fetched) == 1
        assert value_of(report.paths[0]) == [value]
    assert len(torchfits.stage(url, refresh=True).fetched) == (not has_times)
    assert not torchfits.stage(url).fetched


def test_an_object_that_changes_while_its_transfer_breaks(sky, monkeypatch):
    """The rest of the old version does not come, and the new one is fetched."""
    monkeypatch.setattr("torchfits._sources.base.sleep", lambda seconds: None)
    url, name = "s3://sky/a.fits", "sky/a.fits"
    new = image(2, side=900)

    def cut(path):
        if sky.files[name] == new:
            return None
        sky.files[name] = new
        return 2_000_000

    sky.files[name] = image(1, side=900)
    sky.cut = cut
    assert value_of(torchfits.stage(url).paths[0]) == [2]


needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
forks = pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")


@needs_fork
@forks
@pytest.mark.parametrize("before", ["nothing", "a file", "all files"])
def test_workers_that_are_forked(sky, tmp_path, before):
    """They have none of the threads that obstore has started in their parent, and once
    waited for them for ever."""
    for number in range(8):
        sky.files[f"sky/{number}.fits"] = image(number)
    urls = [f"s3://sky/{number}.fits" for number in range(8)]
    images = FitsImageDataset(urls, return_label=False, cache_dir=tmp_path / "c")
    if before == "a file":
        assert images[5].unique() == 5
    elif before == "all files":
        assert [int(images[number].unique()) for number in range(8)] == list(range(8))
        for number in range(8):
            sky.files[f"sky/{number}.fits"] = image(10 + number)
        images = FitsImageDataset(urls, return_label=False, cache_dir=tmp_path / "d")
    for _epoch in range(2):
        loader = make_loader(
            images,
            batch_size=2,
            num_workers=2,
            shuffle=False,
            timeout=30,
            multiprocessing_context="fork",
        )
        values = [int(one.unique()) for batch in loader for one in batch]
        assert values == [number + 10 * (before == "all files") for number in range(8)]
    sky.files["sky/new.fits"] = image(3)
    assert value_of("s3://sky/new.fits") == [3]  # and so does the parent, still


def in_a_child(work):
    """Whether *work* returns true in a child process."""
    child = os.fork()
    if child == 0:
        done = 1
        faulthandler.register(signal.SIGUSR1, file=2)  # sys.stderr can be locked
        try:
            done = 0 if work() else 1
        except BaseException as error:  # noqa: BLE001 - the parent shows it
            print(type(error).__name__, error, file=sys.stderr, flush=True)
        finally:
            os._exit(done)
    # If it hangs, it says where before it is killed.
    timers = [
        threading.Timer(15 + 5 * i, os.kill, (child, what))
        for i, what in enumerate((signal.SIGUSR1, signal.SIGKILL))
    ]
    for timer in timers:
        timer.start()
    _child, status = os.waitpid(child, 0)
    for timer in timers:
        timer.cancel()
    return os.waitstatus_to_exitcode(status) == 0


@needs_fork
@forks
def test_a_child_of_a_child(sky):
    for number in range(4):
        sky.files[f"sky/{number}.fits"] = image(number)
    assert value_of("s3://sky/0.fits") == [0]

    def child():
        first = value_of("s3://sky/1.fits") == [1]
        return first and in_a_child(lambda: value_of("s3://sky/2.fits") == [2])

    assert in_a_child(child)
    # Errors have the types of the copy of obstore that the child has loaded.
    with pytest.raises(FileNotFoundError):
        torchfits.read("s3://sky/none.fits")

    def none():
        try:
            torchfits.read("s3://sky/none.fits")
        except FileNotFoundError:
            return True
        return False

    assert in_a_child(none)
    assert value_of("s3://sky/3.fits") == [3]


@needs_fork
@forks
@pytest.mark.parametrize("has_memfd", [True, False])
def test_a_child_that_cannot_load_a_copy_says_what_to_do(sky, monkeypatch, has_memfd):
    from torchfits._sources import objstore

    sky.files["sky/a.fits"] = image(4)
    assert value_of("s3://sky/a.fits") == [4]
    if not has_memfd:
        monkeypatch.delattr(os, "memfd_create", raising=False)
        sky.files["sky/b.fits"] = image(5)
        assert in_a_child(lambda: value_of("s3://sky/b.fits") == [5])

    def refuse(*_args):
        raise OSError("no space for it")

    def child():
        objstore._posix.pwrite_all = refuse
        try:
            ObjectStoreSource("s3://sky/c.fits").stat()
        except RuntimeError as error:
            return "forkserver" in str(error) and "obstore" in sys.modules
        return False

    assert in_a_child(child)


@pytest.mark.parametrize("changes", [False, True])
def test_a_table_that_is_larger_than_the_disk(sky, tmp_path, monkeypatch, changes):
    """It goes through in parts, and all of them are of one version."""
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 40_000)
    monkeypatch.setattr(range_cache.RangeCache, "room_for", lambda *_: 100_000)
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "ranges"))
    here = str(tmp_path / "t.fits")
    numbers = torch.arange(30_000, dtype=torch.int32)
    table.write(here, {"N": numbers, "X": torch.randn(len(numbers), 7)})
    sky.files["sky/t.fits"] = Path(here).read_bytes()
    batches = table.scan("s3://sky/t.fits", 1, where="N >= 7", batch_size=500)
    got = [next(batches)]
    if changes:
        table.append_rows(here, {"N": numbers[:3], "X": torch.zeros(3, 7)}, hdu=1)
        sky.files["sky/t.fits"] = Path(here).read_bytes()
        with pytest.raises(range_fetch.RangeSourceChanged, match="changed"):
            got.extend(batches)
        return
    got.extend(batches)
    want = table.read(here, 1, where="N >= 7")
    assert pa.Table.from_batches(got).equals(want.replace_schema_metadata())
    assert range_cache.default_range_cache()._usage()[0]
    assert sum(range_cache.default_range_cache()._usage()[0].values()) < 200_000
