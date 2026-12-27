"""Batches that a dataset makes at once for PyTorch's ``DataLoader``.

A ``DataLoader`` collects the items of a batch and gives them to its
``collate_fn``. When that is :func:`~torchfits.data.fits_collate_fn`, nobody else
ever sees the items. So a dataset can read all of them straight into the memory
of the batch, and hand over a :class:`MadeBatch` in place of each item. For an
``IterableDataset`` this is also the only way to learn how many items the batch
takes.

PyTorch has no protocol for this. :func:`asked_for_batch` and
:func:`asked_for_items` look at the caller instead: PyTorch's own method
``fetch``, which knows the ``collate_fn``. With any other caller, and if PyTorch
ever changes that method, their answer is ``None``, and the dataset makes every
item by itself, as it does for anybody else. ``tests/test_dataset_made_batches.py``
fails when a ``DataLoader`` is not recognised any more.
"""

from __future__ import annotations

import functools
import sys
from types import CodeType, FrameType
from typing import Any, NamedTuple

import torch
from torch.utils.data import Subset
from torch.utils.data._utils import fetch as _fetch

from ._packed import PackingCollate


class MadeBatch:
    """The items of a batch that were made together, already collated.

    A ``DataLoader`` gets this one object for each of them, and
    :func:`~torchfits.data.fits_collate_fn` hands out ``payload``, with
    ``labels`` if there are any. Nobody else has their memory.
    """

    __slots__ = ("payload", "labels")

    def __init__(self, payload: Any, labels: torch.Tensor | None = None) -> None:
        self.payload = payload
        self.labels = labels


class Ask(NamedTuple):
    """What a ``DataLoader`` wants for the batch that it is collecting."""

    wanted: int
    """How many items are still missing."""
    pin: bool
    """Whether the batch goes into page-locked memory."""
    pad: float | None = None
    """With ``pad=True``, the ``pad_value``."""


def _code_of(owner: Any, name: str) -> CodeType | None:
    return getattr(getattr(owner, name, None), "__code__", None)


_FETCH_ITEMS = _code_of(getattr(_fetch, "_MapDatasetFetcher", None), "fetch")
_FETCH_STREAM = _code_of(getattr(_fetch, "_IterableDatasetFetcher", None), "fetch")
_SUBSET = _code_of(Subset, "__getitems__")


def _ask(collate_fn: Any, count: int, pads: bool) -> Ask | None:
    """What ``collate_fn`` makes of so many items, if it is ours. If it also pads
    them, that is only for a dataset that *pads*, and so can do the same."""
    from .collate import fits_collate_fn

    pin, pad = False, None
    while collate_fn is not fits_collate_fn:
        if type(collate_fn) is PackingCollate:
            collate_fn = collate_fn.collate_fn
        elif type(collate_fn) is functools.partial and not collate_fn.args:
            if collate_fn.keywords.get("pad"):
                if not pads:
                    return None
                pad = collate_fn.keywords.get("pad_value", 0.0)
            pin = pin or bool(collate_fn.keywords.get("pin_memory"))
            collate_fn = collate_fn.func
        else:
            return None
    return Ask(count, pin and torch.cuda.is_available(), pad)


def asked_for_batch(count: int, *, pads: bool = False) -> Ask | None:
    """For a function ``__getitems__`` with so many indices: what the
    ``DataLoader`` that called it wants, also through a ``Subset``."""
    caller = sys._getframe(1).f_back
    while caller is not None and caller.f_code is _SUBSET:
        caller = caller.f_back
    if caller is None or caller.f_code is not _FETCH_ITEMS:
        return None
    return _ask(caller.f_locals["self"].collate_fn, count, pads)


def asked_for_items(*, pads: bool = False) -> Ask | None:
    """For a generator that is the iterator of a dataset: what the
    ``DataLoader`` that asks it for the next item wants."""
    stream: FrameType = sys._getframe(1)
    caller = stream.f_back
    if caller is None or caller.f_code is not _FETCH_STREAM:
        return None
    names = caller.f_locals
    fetcher = names["self"]
    # Something like ``map`` in between has no frame, and sees every item.
    if getattr(fetcher.dataset_iter, "gi_frame", None) is not stream:
        return None
    if not fetcher.auto_collation:
        return None
    missing = len(names["possibly_batched_index"]) - len(names["data"])
    return _ask(fetcher.collate_fn, missing, pads) if missing > 0 else None
