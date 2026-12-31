import http.server
import os
import shutil
import socketserver
import sys
import tempfile
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import pytest

import _no_names  # noqa: F401
from clock_ticks import wait_for_tick


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# After `pip install -e .`, the compiled module is in src/, next to the Python files,
# and the tests are for what is there. Without it, they are for the installed wheel.
if any((SRC / "torchfits" / f"_native{end}").exists() for end in EXTENSION_SUFFIXES):
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

from torchfits.cache import CACHE_ENV_SENTINELS  # noqa: E402


# Several CACHE_ENV_SENTINELS (KUBERNETES_SERVICE_HOST, K_SERVICE, WEBSITE_SITE_NAME, ...)
# leak into dev sandboxes and shared CI pods, where CacheConfig auto-detection would
# otherwise mis-classify the env as "cloud" / "hpc". The autouse fixture below clears the
# FULL allowlist (single source of truth: CACHE_ENV_SENTINELS imported above from
# torchfits.cache) before every test so each test starts from a clean env and can opt
# into its expected profile by setenv'ing the relevant sentinel. Tests that explicitly
# opt in (e.g. monkeypatch.setenv SLURM_JOB_ID for hpc tests, AWS_EXECUTION_ENV for cloud
# tests) still work because monkeypatch.setenv runs AFTER the fixture's delenv pass.
# Cache-tier and fetch-policy knobs: a developer shell (or a Slurm job, or a
# CANFAR session) must not change where tests' downloads land or whether they
# may fetch at all. Tests that exercise them opt in with monkeypatch.
_CACHE_POLICY_ENV = (
    "SLURM_TMPDIR",
    "TORCHFITS_LOCAL_CACHE",
    "TORCHFITS_OFFLINE",
    "TORCHFITS_CACHE_MAX_BYTES",
    "TORCHFITS_CACHE_VERIFY",
    "TORCHFITS_FETCH_RETRIES",
    "TORCHFITS_CACHE_KEY_IGNORE_PARAMS",
    "TORCHFITS_LOCK_TIMEOUT",
    "TORCHFITS_RANGE_CACHE",
    "TORCHFITS_REMOTE_CACHE",
    "TORCHFITS_SAMPLE_CACHE",
)

# Tests fill the cache and clear it, and that must not be the cache of the user, who can
# have pinned days of downloads there. This is said before any test or fixture runs, and
# holds for the programs that they start.
CACHE = tempfile.mkdtemp(prefix="cache-of-the-tests-")
for _name in _CACHE_POLICY_ENV:
    os.environ.pop(_name, None)
os.environ["TORCHFITS_CACHE_DIR"] = CACHE


def _bind(server):
    """As HTTPServer does, but for asking the network for the name of 127.0.0.1. No answer
    comes for 35 seconds on the Macs of GitHub."""
    socketserver.TCPServer.server_bind(server)
    server.server_name, server.server_port = server.server_address[:2]


http.server.HTTPServer.server_bind = _bind


def pytest_unconfigure():
    shutil.rmtree(CACHE, ignore_errors=True)


@pytest.fixture(autouse=True)
def _clear_env_profile(monkeypatch, tmp_path_factory):
    for var in CACHE_ENV_SENTINELS + _CACHE_POLICY_ENV:
        monkeypatch.delenv(var, raising=False)
    from torchfits import _cache_store

    # No CANFAR /scratch auto-detection on hosts that happen to have /arc.
    monkeypatch.setattr(
        _cache_store, "_CANFAR_ARC", tmp_path_factory.getbasetemp() / "no-arc"
    )
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", CACHE)
    yield


@pytest.fixture
def next_timestamp_tick():
    """See :func:`clock_ticks.wait_for_tick`."""
    return wait_for_tick


# ``performance`` tests are the large-scale probes (multi-GB sparse files,
# 10,000-HDU / 10,000-file sets): minutes of I/O and several GB of address
# space. ``pixi run test`` runs all of tests/, so they skip unless asked for
# with --run-performance (`pixi run test-scale`); CI also deselects the marker.
def pytest_addoption(parser):
    parser.addoption(
        "--run-performance",
        action="store_true",
        default=False,
        help="run tests marked performance (large-scale file probes)",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-performance"):
        return
    skip = pytest.mark.skip(reason="large-scale probe: pass --run-performance")
    for item in items:
        if "performance" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def table_reads(monkeypatch):
    """The rows that are read of tables from now on, as (kind of read, first, last)."""
    from torchfits._table.rows import OpenTable

    calls = []

    def spy(name, real):
        def read(self, columns=None, start=0, stop=None, **kwargs):
            if stop != start:  # not only a look at the columns
                calls.append((name, start, stop))
            return real(self, columns, start, stop, **kwargs)

        return read

    for name in ("arrow", "tensors"):
        monkeypatch.setattr(OpenTable, name, spy(name, getattr(OpenTable, name)))
    return calls


@pytest.fixture
def web(tmp_path, monkeypatch):
    """A server in a thread, with an empty cache for its files."""
    from _web import serve
    from torchfits import http_util
    from torchfits._io_engine import range_fetch

    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    for name in (
        "TORCHFITS_RANGE_CACHE",
        "TORCHFITS_REMOTE_CACHE",
        "TORCHFITS_OFFLINE",
    ):
        monkeypatch.delenv(name, raising=False)
    range_fetch.close_connection_pools()
    with serve() as server:
        yield server
    range_fetch.close_connection_pools()
