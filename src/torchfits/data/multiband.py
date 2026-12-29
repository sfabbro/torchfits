"""Multi-band, multi-HDU samples.

:class:`FitsMultiBandDataset` assembles one sample from several image HDUs --
science, uncertainty, validity mask and DQ bitfield per band -- living in one
multi-extension file (HST/JWST ``SCI``/``ERR``/``DQ`` with ``EXTVER``, Rubin
``image``/``mask``/``variance``) or spread over several files per sample
(Legacy Survey ``image-g`` / ``invvar-g``, Euclid ``BGSUB`` / ``RMS`` /
``FLAG``). Bands are registered by HDU name (``EXTNAME`` and ``EXTVER``), every
plane is checked to be pixel-aligned with the first band's science image, and
every error names the file, the HDU, the band and the plane involved.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch.utils.data import Dataset

from .._errors import HDUNotFoundError
from .._io_engine.one_version import of_one_version, version_of
from .._io_engine.paths import coerce_fits_path
from .._io_engine.which_hdu import NamedHDU, as_hdu
from .datasets import (
    Name,
    _decoded_item,
    _fetch_batch,
    _item_read_path,
    _label_tensor,
    _local_read_path,
    _promote_dtypes,
    _read_again,
    _read_decoded_images,
    _read_image,
    _read_images,
    _resolve_paths,
)
from .._worker_threads import share_cpus_in_worker

__all__ = ["Band", "Ext", "FitsMultiBandDataset"]

# Plane name -> payload role. "ivar" / "variance" / "sigma" all become the
# payload's ``ivar``.
_PLANES = ("sci", "ivar", "variance", "sigma", "mask", "dq")
_UNCERTAINTY = ("ivar", "variance", "sigma")


@dataclass(frozen=True)
class Ext:
    """Where one image plane lives: an HDU of one of the sample's files.

    ``hdu`` is an index or an ``EXTNAME``; ``ver`` selects the ``EXTVER``
    among HDUs sharing that name (``None``: the first one, as ``read()``
    does). ``hdu=("SCI", 2)`` is the same as ``hdu="SCI", ver=2``. ``file`` names
    the sample's file when a sample is a mapping of several files (``None``: the
    band's ``file``, or the sample's only file).
    """

    hdu: int | str | tuple[str, int] = 0
    ver: int | None = None
    file: str | None = None

    def __post_init__(self) -> None:
        named = as_hdu(self.hdu)
        if isinstance(named, NamedHDU):
            name, version = named.name_and_version
            if self.ver not in (None, version):
                raise ValueError(
                    f"Ext.hdu={self.hdu!r} has another EXTVER than ver={self.ver}"
                )
            object.__setattr__(self, "hdu", name)
            object.__setattr__(self, "ver", version)
        if isinstance(self.hdu, bool) or not isinstance(self.hdu, (int, str)):
            raise TypeError(f"Ext.hdu must be an int or an EXTNAME, got {self.hdu!r}")
        if isinstance(self.hdu, int) and self.hdu < 0:
            raise ValueError(f"Ext.hdu index must be >= 0, got {self.hdu}")
        if self.ver is not None:
            if isinstance(self.ver, bool) or not isinstance(self.ver, int):
                raise TypeError(f"Ext.ver must be an int EXTVER, got {self.ver!r}")
            if not isinstance(self.hdu, str):
                raise ValueError("Ext.ver needs an EXTNAME hdu, not an index")

    def __str__(self) -> str:
        if self.ver is not None:
            return f"[{self.hdu!r}, {self.ver}]"
        return f"[{self.hdu!r}]"


def _as_ext(value: Any, default_file: str | None, what: str) -> Ext | None:
    if value is None:
        return None
    if isinstance(value, Ext):
        ext = value
    elif isinstance(value, (int, str)) and not isinstance(value, bool):
        ext = Ext(value)
    elif (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
    ):
        ext = Ext(value[0], value[1])
    else:
        raise TypeError(
            f"{what} must be an HDU index, an EXTNAME, an (EXTNAME, EXTVER) "
            f"tuple or an Ext; got {value!r}"
        )
    if ext.file is None and default_file is not None:
        ext = replace(ext, file=default_file)
    return ext


@dataclass(frozen=True)
class Band:
    """One band of a multi-band sample: its science plane and companions.

    Each plane is an HDU index, an ``EXTNAME``, an ``(EXTNAME, EXTVER)``
    tuple or an :class:`Ext` (which can also name another file of the
    sample). Give the uncertainty as **one** of ``ivar`` (inverse variance),
    ``variance`` (Rubin ``VARIANCE``) or ``sigma`` (HST/JWST ``ERR``, Euclid
    ``RMS``); it becomes the payload's ``ivar`` (``0`` where the variance is
    not positive and finite). ``mask`` is a validity plane (non-zero =
    valid); ``dq`` an integer bitfield decoded through
    :func:`~torchfits.transforms.mask_from_dq` with ``bad_bits`` (``None``:
    any set bit is bad). ``file`` is the key, in a multi-file sample, of the
    file holding this band's planes.
    """

    name: str
    sci: Any
    _: KW_ONLY
    ivar: Any = None
    variance: Any = None
    sigma: Any = None
    mask: Any = None
    dq: Any = None
    file: str | None = None
    bad_bits: int | Sequence[int] | None = None

    def planes(self) -> list[tuple[str, Ext]]:
        """``[(plane, Ext), ...]`` for the planes this band declares."""
        given = [p for p in _UNCERTAINTY if getattr(self, p) is not None]
        if len(given) > 1:
            raise ValueError(
                f"band {self.name!r}: give one of ivar=, variance= or sigma=, "
                f"not {given}"
            )
        out: list[tuple[str, Ext]] = []
        for plane in _PLANES:
            ext = _as_ext(
                getattr(self, plane), self.file, f"band {self.name!r} {plane}="
            )
            if ext is not None:
                out.append((plane, ext))
        if not out or out[0][0] != "sci":
            raise ValueError(f"band {self.name!r} needs a sci= plane")
        return out


def _float_dtype(dtypes: Sequence[torch.dtype]) -> torch.dtype:
    # An integer wider than 2 bytes does not fit float32 exactly, whatever
    # float the other bands are: promoting it with them would truncate it.
    if any(d.itemsize > 2 for d in dtypes if not d.is_floating_point):
        return torch.float64
    result = _promote_dtypes(dtypes)
    return result if result.is_floating_point else torch.float32


class FitsMultiBandDataset(Dataset[Any]):
    """Samples assembled from several image HDUs per band.

    Parameters
    ----------
    samples :
        One entry per sample: a path (or glob) of a multi-extension file
        holding every band, or a mapping ``{file_key: path}`` when the planes
        are spread over several files (``Band.file`` / ``Ext.file`` name the
        keys).
    bands :
        :class:`Band` specs, one per output channel, in order.
    transform :
        Called on each assembled payload.
    labels :
        One integer label per sample; items are then ``(payload, label)``.
    return_label :
        ``None`` pairs a label exactly when ``labels`` is given.
    keep_dq :
        Also return the raw ``dq`` bitfields (``(C, H, W)``, zeros for a band
        without one), e.g. for augmentations that carry them.
    device, mmap, cache_dir :
        As for :class:`FitsImageDataset`; remote paths are fetched into the
        cache.
    cache_layout :
        ``"blocks"`` or ``"fits"``: read each file through a decoded cache
        entry, derived on first use, as :class:`FitsImageDataset` does
        (``None``: read the files themselves). Items are identical.

    Each item is a dict payload ``{"flux": (C, H, W)}`` plus ``"ivar"`` when
    the bands give an uncertainty (all of them, or none), ``"mask"`` (boolean,
    ``True`` = valid) when any band has a ``mask`` or ``dq`` plane, and
    ``"dq"`` with ``keep_dq=True``. Flux is floating point (integers are
    promoted, never truncated).
    """

    def __init__(
        self,
        samples: Name | Sequence[Name | Mapping[str, Name]],
        bands: Sequence[Band],
        *,
        transform: Callable[..., Any] | None = None,
        labels: Sequence[int] | None = None,
        return_label: bool | None = None,
        keep_dq: bool = False,
        device: str = "cpu",
        mmap: bool | str = True,
        cache_dir: str | Path | None = None,
        cache_layout: str | None = None,
    ) -> None:
        from .._decoded import check_layout

        self.cache_layout = check_layout(cache_layout)
        if isinstance(samples, (str, os.PathLike)):
            resolved: list[str | Mapping[str, str]] = list(_resolve_paths(samples))
        else:
            resolved = [
                {key: coerce_fits_path(path) for key, path in sample.items()}
                if isinstance(sample, Mapping)
                else coerce_fits_path(sample)
                for sample in samples
            ]
            if not resolved:
                raise ValueError("samples must be non-empty; got an empty list")
        self.bands = list(bands)
        if not self.bands:
            raise ValueError("bands must be non-empty")
        names = [b.name for b in self.bands]
        if len(set(names)) != len(names):
            raise ValueError(f"band names must be unique, got {names}")
        self._planes = [b.planes() for b in self.bands]
        with_unc = [
            b.name
            for b, planes in zip(self.bands, self._planes)
            if any(p in _UNCERTAINTY for p, _ in planes)
        ]
        if with_unc and len(with_unc) != len(self.bands):
            missing = [n for n in names if n not in with_unc]
            raise ValueError(
                f"bands {with_unc} give an uncertainty plane but {missing} do not; "
                "the payload's ivar covers every band or none"
            )
        self._has_ivar = bool(with_unc)
        self._has_mask = any(
            p in ("mask", "dq") for planes in self._planes for p, _ in planes
        )
        self._has_dq = any(p == "dq" for planes in self._planes for p, _ in planes)
        self.keep_dq = bool(keep_dq)
        self._check_samples(resolved)
        self.samples = resolved
        # The remote/prefetch helpers index ``files``: only single-file
        # samples have one path per item.
        self._single_file = all(isinstance(s, str) for s in resolved)
        self.files = list(resolved) if self._single_file else []
        if labels is not None:
            if len(labels) != len(resolved):
                raise ValueError(
                    f"labels length {len(labels)} != samples length {len(resolved)}"
                )
            self._labels: list[int] | None = [int(v) for v in labels]
        else:
            self._labels = None
        if return_label is None:
            return_label = labels is not None
        elif not isinstance(return_label, bool):
            raise TypeError("return_label must be a bool or None")
        if return_label and labels is None:
            raise ValueError("return_label=True needs labels=")
        self._return_label = return_label
        self.transform = transform
        self.device = device
        self.mmap = mmap
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        # path -> (file version, {(EXTNAME, EXTVER): index})
        self._directories: dict[str, tuple[Any, dict[tuple[str, int], int]]] = {}

    @property
    def band_names(self) -> list[str]:
        """Output channel names, in order."""
        return [b.name for b in self.bands]

    def _check_samples(self, samples: list[str | Mapping[str, str]]) -> None:
        keys = {ext.file for planes in self._planes for _, ext in planes if ext.file}
        for index, sample in enumerate(samples):
            if isinstance(sample, str):
                if keys:
                    raise ValueError(
                        f"sample {index} is the single file {sample!r}, but the "
                        f"bands name the file keys {sorted(keys)}; pass each "
                        "sample as a {key: path} mapping"
                    )
                continue
            if not isinstance(sample, Mapping):
                raise TypeError(
                    f"sample {index} must be a path or a {{key: path}} mapping, "
                    f"got {type(sample).__name__}"
                )
            unnamed = [
                f"{b.name}.{p}"
                for b, planes in zip(self.bands, self._planes)
                for p, ext in planes
                if ext.file is None
            ]
            if unnamed and len(sample) != 1:
                raise ValueError(
                    f"sample {index} maps several files, so planes {unnamed} must "
                    "name theirs (Band(file=...) or Ext(file=...))"
                )
            absent = sorted(k for k in keys if k not in sample)
            if absent:
                raise ValueError(
                    f"sample {index} has no file for the keys {absent} "
                    f"(it has {sorted(sample)})"
                )

    def __len__(self) -> int:
        return len(self.samples)

    # -- reading ----------------------------------------------------------

    def _local(self, idx: int, key: str | None) -> tuple[str, Callable[[], str]]:
        """``(source path, local path resolver)`` of file *key* of sample *idx*.

        The resolver fetches a remote source (once) only when it is called:
        a read served by a decoded cache entry never needs the raw file.
        """
        sample = self.samples[idx]
        if isinstance(sample, str) and self._single_file:
            # ``files`` (which make_loader(stage=) rewrites) holds the path.
            source = sample

            def fetch() -> str:
                return _item_read_path(self, idx)
        elif isinstance(sample, str):
            # A string among mapping samples: ``files`` is empty, the
            # string is the path.
            source = sample

            def fetch() -> str:
                return _local_read_path(source, cache_dir=self.cache_dir)
        else:
            source = sample[key] if key is not None else next(iter(sample.values()))

            def fetch() -> str:
                return _local_read_path(source, cache_dir=self.cache_dir)

        resolved: list[str] = []

        def local() -> str:
            if not resolved:
                resolved.append(fetch())
            return resolved[0]

        return source, local

    def _directory(self, local: str) -> dict[tuple[str, int], int]:
        """``{(EXTNAME, EXTVER): index}`` of *local*, scanned once per file
        version (a rewrite that moves the extensions is scanned again)."""
        version = version_of(local)
        found = self._directories.get(local)
        if found is not None and found[0] == version:
            return found[1]
        import torchfits

        directory: dict[tuple[str, int], int] = {}
        for index in range(int(torchfits.read_num_hdus(local))):
            header = torchfits.read_header(local, index)
            name = header.get("EXTNAME")
            if name is None:
                continue
            try:
                ver = int(header.get("EXTVER", 1))
            except (TypeError, ValueError):
                ver = 1
            directory.setdefault((str(name).strip().upper(), ver), index)
        self._directories[local] = (version, directory)
        return directory

    def _file_directory(
        self, decoded: tuple[str, str] | None, local: Callable[[], str]
    ) -> dict[tuple[str, int], int]:
        """The ``(EXTNAME, EXTVER)`` directory of a file: from its decoded
        entry when it has one, so a pruned raw copy is not fetched again
        (offline works), else from the source's local copy."""
        if decoded is not None:
            entry, layout = decoded
            if layout == "fits":
                return self._directory(entry)
            from .. import _decoded

            try:
                found = _decoded.blocks_directory(entry)
            except (OSError, ValueError):
                found = None  # damaged or gone: the read below drops it
            if found is not None:
                return found
        return self._directory(local())

    def _ref(
        self,
        source: str,
        directory: Callable[[], dict[tuple[str, int], int]],
        band: Band,
        plane: str,
        ext: Ext,
    ) -> int | str | tuple[str, int]:
        if ext.ver is None:
            return ext.hdu
        found = directory()
        key = (str(ext.hdu).strip().upper(), ext.ver)
        if key in found:
            return found[key]
        present = ", ".join(f"({n!r}, {v})" for n, v in sorted(found)) or "none"
        raise HDUNotFoundError(
            f"HDU {ext} not found in {source} (band {band.name!r} {plane}); "
            f"EXTNAME/EXTVER present: {present}",
            hdu=(ext.hdu, ext.ver),
            path=source,
        )

    def _read_file(
        self, idx: int, key: str | None, wanted: list[tuple[int, str, Ext]]
    ) -> tuple[str, list[torch.Tensor]]:
        """The source path of file *key* of sample *idx*, and these planes of it. A
        cached copy that is gone or cut short is fetched again."""
        source, local = self._local(idx, key)
        read = functools.partial(self._read_wanted, source, wanted=wanted)
        return source, _read_again(
            source, read, local, lambda: self._local(idx, key)[1]
        )

    def _read_wanted(
        self,
        source: str,
        local: Callable[[], str],
        wanted: list[tuple[int, str, Ext]],
    ) -> list[torch.Tensor]:
        decoded = _decoded_item(self, source, lambda _item: local())
        read = functools.partial(self._read_planes, source, local, wanted, decoded)
        if decoded is not None or all(ext.ver is None for _, _, ext in wanted):
            return read()
        # The numbers of the HDUs and their pixels take several calls.
        return of_one_version(local(), read)

    def _read_planes(
        self,
        source: str,
        local: Callable[[], str],
        wanted: list[tuple[int, str, Ext]],
        decoded: tuple[str, str] | None,
    ) -> list[torch.Tensor]:
        scanned: list[dict[tuple[str, int], int]] = []

        def directory() -> dict[tuple[str, int], int]:
            if not scanned:
                scanned.append(self._file_directory(decoded, local))
            return scanned[0]

        refs = [
            self._ref(source, directory, self.bands[b], plane, ext)
            for b, plane, ext in wanted
        ]
        if decoded is not None:
            entry, layout = decoded
            try:
                return _read_decoded_images(
                    entry,
                    refs,
                    layout=layout,
                    device=self.device,
                    mmap=self.mmap,
                    fallback=local,
                )
            except (HDUNotFoundError, TypeError):
                pass  # the plain read below names the failing plane
        path = local()
        try:
            return _read_images(path, refs, device=self.device, mmap=self.mmap)
        except (HDUNotFoundError, TypeError):
            # Find the plane that failed so the error can name it.
            for (b, plane, ext), ref in zip(wanted, refs):
                try:
                    _read_image(path, ref, device=self.device, mmap=self.mmap)
                except HDUNotFoundError as exc:
                    raise HDUNotFoundError(
                        f"{exc} (band {self.bands[b].name!r} {plane})",
                        hdu=exc.hdu,
                        path=exc.path,
                        n_hdus=exc.n_hdus,
                    ) from exc
                except TypeError as exc:
                    raise TypeError(
                        f"{source}{ext} (band {self.bands[b].name!r} {plane}) is "
                        f"not an image HDU: {exc}"
                    ) from exc
            raise

    def _assemble(self, idx: int) -> dict[str, torch.Tensor]:
        by_file: dict[str | None, list[tuple[int, str, Ext]]] = {}
        for b, planes in enumerate(self._planes):
            for plane, ext in planes:
                by_file.setdefault(ext.file, []).append((b, plane, ext))
        planes_read: dict[tuple[int, str], tuple[torch.Tensor, str, Ext]] = {}
        for key, wanted in by_file.items():
            source, tensors = self._read_file(idx, key, wanted)
            for (b, plane, ext), tensor in zip(wanted, tensors):
                planes_read[(b, plane)] = (tensor, source, ext)

        ref_tensor, ref_source, ref_ext = planes_read[(0, "sci")]
        ref_shape = tuple(ref_tensor.shape)
        for (b, plane), (tensor, source, ext) in planes_read.items():
            if tuple(tensor.shape) != ref_shape:
                raise ValueError(
                    f"{source}{ext} (band {self.bands[b].name!r} {plane}) has shape "
                    f"{tuple(tensor.shape)}, but band {self.bands[0].name!r} sci "
                    f"{ref_source}{ref_ext} has {ref_shape}; every band and "
                    "companion of a sample must be pixel-aligned"
                )

        n = len(self.bands)
        sci = [planes_read[(b, "sci")][0] for b in range(n)]
        dtype = _float_dtype([t.dtype for t in sci])
        payload: dict[str, torch.Tensor] = {
            "flux": torch.stack([t.to(dtype) for t in sci])
        }
        if self._has_ivar:
            payload["ivar"] = torch.stack(
                [self._ivar(planes_read, b, dtype) for b in range(n)]
            )
        if self._has_mask:
            payload["mask"] = torch.stack(
                [self._valid(planes_read, b, ref_tensor) for b in range(n)]
            )
        if self.keep_dq and self._has_dq:
            dqs = [planes_read.get((b, "dq")) for b in range(n)]
            dq_dtype = _int_dtype([d[0].dtype for d in dqs if d is not None])
            payload["dq"] = torch.stack(
                [
                    d[0].to(dq_dtype)
                    if d is not None
                    else torch.zeros(
                        ref_shape, dtype=dq_dtype, device=ref_tensor.device
                    )
                    for d in dqs
                ]
            )
        return payload

    @staticmethod
    def _ivar(
        planes: dict[tuple[int, str], tuple[torch.Tensor, str, Ext]],
        b: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        for kind in _UNCERTAINTY:
            found = planes.get((b, kind))
            if found is None:
                continue
            from torchfits.transforms import ivar_from

            return ivar_from(found[0].to(dtype), kind)
        raise AssertionError("unreachable: every band has an uncertainty plane")

    def _valid(
        self,
        planes: dict[tuple[int, str], tuple[torch.Tensor, str, Ext]],
        b: int,
        like: torch.Tensor,
    ) -> torch.Tensor:
        from torchfits.transforms import mask_from_dq

        valid = torch.ones(like.shape, dtype=torch.bool, device=like.device)
        found = planes.get((b, "mask"))
        if found is not None:
            valid = valid & found[0].to(torch.bool)
        found = planes.get((b, "dq"))
        if found is not None:
            tensor, source, ext = found
            try:
                valid = valid & mask_from_dq(tensor, bad_bits=self.bands[b].bad_bits)
            except TypeError as exc:
                raise TypeError(
                    f"{source}{ext} (band {self.bands[b].name!r} dq): {exc}"
                ) from exc
        return valid

    def __getitems__(self, indices: Sequence[int]) -> list[Any]:
        """``[self[i] for i in indices]``. Remote files are fetched together."""
        _fetch_batch(self, [source for i in indices for source in self._sources(i)])
        return [self[i] for i in indices]

    def _sources(self, idx: int) -> list[str]:
        """The files that sample *idx* is read from."""
        sample = self.samples[idx]
        if isinstance(sample, str):
            return [str(self.files[idx]) if self._single_file else sample]
        keys = {ext.file for planes in self._planes for _, ext in planes}
        return [
            sample[key] if key is not None else next(iter(sample.values()))
            for key in keys
        ]

    def __getitem__(self, idx: int) -> Any:
        share_cpus_in_worker()
        payload: Any = self._assemble(idx)
        if self.transform is not None:
            payload = self.transform(payload)
        if not self._return_label:
            return payload
        assert self._labels is not None
        return payload, _label_tensor(self._labels[idx])

    def __repr__(self) -> str:
        return (
            f"FitsMultiBandDataset(n={len(self.samples)}, "
            f"bands={self.band_names!r}, device={self.device!r})"
        )


def _int_dtype(dtypes: Sequence[torch.dtype]) -> torch.dtype:
    return _promote_dtypes(dtypes)
