"""Move loader batches to a device ahead of the training step."""

from __future__ import annotations

import dataclasses
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import torch

from .._io_engine.device import to_device, validate_device
from ._packed import PackedBatch


def _map_tensors(obj: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    """Apply *fn* to every tensor in a batch, keeping its container types."""
    if torch.is_tensor(obj):
        return fn(obj)
    if isinstance(obj, Mapping):
        return type(obj)((k, _map_tensors(v, fn)) for k, v in obj.items())  # type: ignore[call-arg]
    if isinstance(obj, tuple):
        items = [_map_tensors(v, fn) for v in obj]
        if hasattr(obj, "_fields"):  # namedtuple
            return type(obj)(*items)
        return tuple(items)
    if isinstance(obj, list):
        return [_map_tensors(v, fn) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        # torchfits Payload (and any other dataclass batch): same fields,
        # tensors moved.
        changes = {
            f.name: _map_tensors(getattr(obj, f.name), fn)
            for f in dataclasses.fields(obj)
            if f.init
        }
        return dataclasses.replace(obj, **changes)
    return obj


def _for_each_tensor(obj: Any, fn: Callable[[torch.Tensor], Any]) -> None:
    if torch.is_tensor(obj):
        fn(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _for_each_tensor(v, fn)
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            _for_each_tensor(v, fn)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _for_each_tensor(getattr(obj, f.name), fn)


def batch_to(
    batch: Any,
    device: str | torch.device,
    *,
    non_blocking: bool = True,
    pin_memory: bool = False,
) -> Any:
    """Copy every tensor of a batch (tensor, dict, tuple, list, Payload) to *device*.

    With ``pin_memory=True`` host tensors that are not pinned yet are pinned
    first, so a ``non_blocking`` copy to CUDA is truly asynchronous. MPS
    float64 tensors are downcast to float32 (with a warning), as everywhere
    else in torchfits.
    """
    dev = str(device)

    def move(t: torch.Tensor) -> torch.Tensor:
        if pin_memory and t.device.type == "cpu" and not t.is_pinned():
            t = t.pin_memory()
        return to_device(t, dev, non_blocking=non_blocking)

    return _map_tensors(batch, move)


def _apply_transform(batch: Any, transform: Callable[[Any], Any]) -> Any:
    # (payload, label) batches: the transform sees the payload, as a dataset
    # transform= does; the label passes through. A plain DataLoader's default
    # collate turns each sample's (payload, label) tuple into a two-item list,
    # so a list is the same batch shape and keeps its type.
    if (
        isinstance(batch, (tuple, list))
        and len(batch) == 2
        and not hasattr(batch, "_fields")
    ):
        out = (transform(batch[0]), batch[1])
        return list(out) if isinstance(batch, list) else out
    return transform(batch)


class DevicePrefetcher:
    """Iterate a loader with its batches already on *device*.

    Wraps any iterable of batches (usually a :class:`~torch.utils.data.DataLoader`
    from :func:`make_loader`) and keeps ``depth`` batches in flight:

    - **CUDA**: host tensors are pinned (unless the loader already pinned
      them: :func:`make_loader` without workers stacks each batch straight
      into pinned memory, so a dataset reading a decoded ``blocks`` cache
      entry goes page cache -> pinned batch -> device with one host copy and
      no decode or byte swap) and copied with ``non_blocking=True`` on a
      dedicated copy stream,
      so the copy of batch ``k + 1`` overlaps the training step on batch
      ``k``. Each yielded batch is ordered after its copy on the current
      stream (a CUDA event, no host synchronisation) and its memory is
      recorded against that stream.
    - **MPS**: each copy is waited for, as PyTorch 2.12 does not hold the
      memory that MPS copies from; float64 is downcast to float32.
    - **CPU**: batches pass through unchanged.

    ``transform`` runs on the device copy, on the consuming stream, right
    before the batch is yielded: pass batched device transforms (e.g. a
    ``torchfits.transforms.Compose``, or a ``torch.compile``'d one). For
    ``(payload, label)`` batches it receives the payload only.

    Parameters
    ----------
    loader : iterable
        Source of host batches.
    device : str or torch.device
        Target device (``"cuda"``, ``"cuda:1"``, ``"mps"``, ``"cpu"``).
    transform : callable or None
        Applied to each batch on the device.
    non_blocking : bool
        Issue asynchronous copies (default True), but for MPS.
    pin_memory : bool or None
        Pin unpinned host tensors before a CUDA copy. ``None`` (default) pins
        when the target is CUDA.
    depth : int
        Batches copied ahead of the one being consumed (default 1).
    """

    def __init__(
        self,
        loader: Iterable[Any],
        device: str | torch.device,
        *,
        transform: Callable[[Any], Any] | None = None,
        non_blocking: bool = True,
        pin_memory: bool | None = None,
        depth: int = 1,
    ) -> None:
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError(f"depth must be a positive int, got {depth!r}")
        self.loader = loader
        self.device = torch.device(validate_device(device))
        self.transform = transform
        self.non_blocking = bool(non_blocking)
        is_cuda = self.device.type == "cuda"
        self.pin_memory = is_cuda if pin_memory is None else bool(pin_memory)
        self.depth = depth

    def __len__(self) -> int:
        return len(self.loader)  # type: ignore[arg-type]

    def __getattr__(self, name: str) -> Any:
        # dataset, sampler, batch_size, ... of the wrapped DataLoader.
        if name == "loader":
            raise AttributeError(name)
        return getattr(self.loader, name)

    def __iter__(self) -> Iterator[Any]:
        device = self.device
        if device.type == "cpu":
            for batch in self.loader:
                if type(batch) is PackedBatch:
                    batch = batch.unpack()
                yield (
                    batch
                    if self.transform is None
                    else _apply_transform(batch, self.transform)
                )
            return
        use_stream = device.type == "cuda" and torch.cuda.is_available()
        if device.type == "cuda" and not use_stream:
            raise RuntimeError(
                f"DevicePrefetcher(device={str(device)!r}): CUDA is not available"
            )
        pin = self.pin_memory and use_stream
        stream = torch.cuda.Stream(device=device) if use_stream else None  # type: ignore[no-untyped-call]
        source = iter(self.loader)
        in_flight: deque[tuple[Any, Any]] = deque()

        def issue() -> bool:
            try:
                batch = next(source)
            except StopIteration:
                return False
            if stream is None:
                if type(batch) is PackedBatch:
                    # MPS: the host views, moved (and downcast) one by one.
                    batch = batch.unpack()
                moved = batch_to(
                    batch, device, non_blocking=self.non_blocking, pin_memory=pin
                )
                in_flight.append((moved, None))
                return True
            # Host batches have no device-side producer, so the copy stream
            # does not wait on the compute stream: the copy of the next batch
            # runs while the current training step does.
            with torch.cuda.stream(stream):
                if type(batch) is PackedBatch:
                    # One copy of the packed buffer; its tensors are views of
                    # the device copy. Unpacked tensors move below.
                    buffer = batch.buffer
                    if pin and not buffer.is_pinned():
                        buffer = buffer.pin_memory()
                    batch = batch.unpack(
                        buffer.to(device, non_blocking=self.non_blocking)
                    )
                moved = batch_to(
                    batch, device, non_blocking=self.non_blocking, pin_memory=pin
                )
                ready = torch.cuda.Event()  # type: ignore[no-untyped-call]
                ready.record(stream)
            in_flight.append((moved, ready))
            return True

        for _ in range(self.depth):
            if not issue():
                break
        while in_flight:
            batch, ready = in_flight.popleft()
            if ready is not None:
                current = torch.cuda.current_stream(device)
                current.wait_event(ready)
                # Memory allocated on the copy stream is used on this one:
                # keep the allocator from recycling it too early.
                _for_each_tensor(
                    batch, lambda t: t.record_stream(current) if t.is_cuda else None
                )
            issue()
            if self.transform is not None:
                batch = _apply_transform(batch, self.transform)
            yield batch

    def __repr__(self) -> str:
        return (
            f"DevicePrefetcher(device={str(self.device)!r}, depth={self.depth}, "
            f"pin_memory={self.pin_memory})"
        )
