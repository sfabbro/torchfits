"""vla_policy='drop' drops variable-length cells, not a column of strings."""

from __future__ import annotations

import pytest
import torch

from torchfits.interop import to_arrow

pytest.importorskip("pyarrow")


def test_drop_keeps_a_string_list_column():
    table = to_arrow({"name": ["a", "b"]}, vla_policy="drop")
    assert table.column_names == ["name"]
    assert table.column("name").to_pylist() == ["a", "b"]


def test_drop_still_drops_vla_cells():
    data = {
        "name": ["a", "b"],
        "vla": [torch.tensor([1, 2]), torch.tensor([3])],
    }
    table = to_arrow(data, vla_policy="drop")
    assert table.column_names == ["name"]
    assert to_arrow(data, vla_policy="list").column("vla").to_pylist() == [[1, 2], [3]]
