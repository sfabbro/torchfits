"""The tests have a cache of their own.

Once they emptied the cache of whoever ran them, with what was pinned there.
"""

from __future__ import annotations

import os
import tempfile

import pytest

from torchfits.cache import cache_root, remote_cache_root, sample_cache_root


@pytest.fixture(scope="module")
def of_a_module():
    return cache_root(), remote_cache_root(), sample_cache_root()


def test_no_test_can_reach_the_cache_of_the_user(of_a_module):
    here = cache_root(), remote_cache_root(), sample_cache_root()
    for root in (*of_a_module, *here):
        assert root.is_relative_to(tempfile.gettempdir())
        assert "cache-of-the-tests-" in str(root)
    assert "TORCHFITS_CACHE_DIR" in os.environ  # for the programs that tests start
