"""``FitsCutoutDataset`` refuses a window that selects no pixel."""

from __future__ import annotations

import pytest

from torchfits.data import FitsCutoutDataset


def test_float_window_that_truncates_to_no_pixel_is_refused(tmp_path):
    # The read truncates (0, 0)-(0.9, 0.9) to (0, 0)-(0, 0): ds[0] had
    # shape (1, 0, 0) instead of the construction refusing the window.
    with pytest.raises(ValueError, match="selects no pixels"):
        FitsCutoutDataset([(str(tmp_path / "x.fits"), 0, 0, 0, 0.9, 0.9)])
