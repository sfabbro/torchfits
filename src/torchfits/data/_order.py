"""In which order the items of a dataset are asked for, and what probably comes next."""

from __future__ import annotations


class Order:
    """What the last items say about the next ones.

    That is only known while the distance from one item to the next stays the same: in a
    loader that does not shuffle, or in one shard of it. Items that a sampler picks are
    known with their batch, and not before.

    The longer an order goes on, the farther it is trusted. So a few items in a row that
    are next to each other by chance never cost more than a few files that nobody needs.
    """

    __slots__ = ("_last", "_step", "_seen", "_until")

    def __init__(self) -> None:
        self._last: int | None = None
        self._step = 0
        self._seen = 0  # items in a row with this step between them
        self._until = 0  # the last one that ``after`` has named

    def after(self, item: int, count: int, most: int) -> range:
        """The items that probably follow ``item`` and were not named yet, at most
        ``most`` of them ahead, in a dataset of ``count`` items."""
        if item < 0:
            item += count
        last, self._last = self._last, item
        if last is None or item == last:
            return range(0)
        step = item - last
        if step != self._step:
            self._step, self._seen, self._until = step, 1, item
        self._seen += 1
        # Any two items have a distance, and three have the same one by chance now and
        # then. Two neighbours in a row are rare.
        if self._seen < 4 and step != 1:
            return range(0)
        until = item + step * min(most, 2 * self._seen)
        first = item + step
        if (self._until - item) * step > 0:
            first = self._until + step
        if (until - first) * step < 0:
            return range(0)
        self._until = until
        if step > 0:
            return range(first, min(until + 1, count), step)
        return range(first, max(until - 1, -1), step)
