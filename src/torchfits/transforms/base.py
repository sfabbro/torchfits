from __future__ import annotations

import dataclasses
import functools
import warnings
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterator, NamedTuple, Sequence

import torch
from torchfits import _native

from .helpers import (
    _all_finite,
    _as_float,
    _broadcast_shape,
    _by_pixel,
    _finite,
    _for_gradients,
    _goes_in_parts,
    _half_up,
    _is_plain,
    _stats_upcast,
    _ThreadedAttr,
    _where,
)
from .state import (
    DataState,
    check_state,
    get_flux,
    get_ivar,
    get_mask,
    get_meta,
    get_state,
    is_payload,
    single_state,
    stamp_state,
)

_UNSET: Any = object()

# ``id()`` of instances already warned about a non-propagated companion
# ``ivar``.  The bookkeeping lives here — never on the instance — so ``__call__``
# keeps ``__dict__`` byte-stable and one transform can be shared across ``-J``
# worker threads.  Keyed by ``id()`` rather than held in a ``WeakSet`` because a
# subclass written as a ``@dataclass`` gets ``__eq__`` and therefore
# ``__hash__ = None``: a WeakSet membership test raised ``TypeError:
# unhashable`` at exactly the moment the warning was due, turning a warning into
# a crash.  A finaliser drops the key when the instance dies, so a recycled
# ``id()`` cannot alias a stale entry.
_IVAR_WARNED: set[int] = set()


def _blank_invalid(
    flux: torch.Tensor, invalid: torch.Tensor | None, *, inplace: bool = False
) -> torch.Tensor:
    """Return *flux* with every *invalid* position set to NaN.

    A mask means "there is no data here", so a transform must not hand back a
    finite value for it: the value is not merely unreliable but usually
    *amplified*, because the mask excluded the pixel from the statistics and so
    removed it from the very min/max/median the transform then divides by.  On a
    3x4 frame with a masked-out 900.0 against a flat 10.0 background,
    ``RobustNormalize`` returned ``8.9e11`` for that pixel and
    ``mask_from_nan`` -- the library's own validity helper -- called it valid.

    Non-finite inputs are blanked on the same rule, so a transform never
    converts a NaN into a plausible number (``SigmaClip(fill="mean")`` did).

    Integer flux is promoted with the same rule :func:`transforms.apply_mask`
    uses (a NaN sentinel cannot be built in an integer dtype).

    ``inplace=True`` lets the caller hand over a tensor it owns (a fresh
    transform result) so the blanking writes into it instead of allocating a
    second full-size output.
    """
    if invalid is None:
        return flux
    keep = invalid.to(device=flux.device, dtype=torch.bool)
    if not flux.dtype.is_floating_point:
        flux = flux.to(
            torch.float32
            if flux.dtype.itemsize <= 2 or flux.device.type == "mps"
            else torch.float64
        )
    nan = torch.full((), float("nan"), dtype=flux.dtype, device=flux.device)
    if (
        inplace
        and not _is_plain(flux, keep)
        and keep.shape == flux.shape
        and not (flux.requires_grad and torch.is_grad_enabled())
    ):
        return torch.where(keep, flux, nan, out=flux)
    return _where(keep, flux, nan)


def _to_input_dtype(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast a float result back to the input's float *dtype*.

    The statistics behind a float16/bfloat16 input are computed in float32;
    the result returns in the input's dtype. Casting to float16 saturates at
    its largest finite value instead of overflowing a finite float32 result
    (a degenerate ``x / eps``) to ``inf``; NaN stays NaN.
    """
    if t.dtype == dtype or not t.dtype.is_floating_point:
        return t
    if dtype == torch.float16:
        big = torch.finfo(torch.float16).max
        t = t.clamp(-big, big)
    return t.to(dtype)


def _blank_ivar(
    ivar: torch.Tensor | None, invalid: torch.Tensor | None
) -> torch.Tensor | None:
    """Zero the ``ivar`` of invalid positions (0 = no information)."""
    if ivar is None or invalid is None:
        return ivar
    keep = invalid.to(device=ivar.device, dtype=torch.bool)
    return _where(keep, ivar, torch.zeros((), dtype=ivar.dtype, device=ivar.device))


def _with_data(flux: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor | None:
    """True where a pixel has data: *mask* and a finite number. ``None`` if
    all have."""
    if mask is None and (not flux.is_floating_point() or _all_finite(flux)):
        return None
    return _finite(flux, mask)


def _native_ivar(factor: Any) -> Callable[..., torch.Tensor | None]:
    """The ivar times the square of *factor*, for :meth:`_Invalid._natively`, which only
    calls it for numbers in the memory of the CPU: MPS has no ``float64``."""

    def of_ivar(flux: torch.Tensor, ivar: torch.Tensor, **keep: Any) -> Any:
        wide = factor.to(torch.float64) if torch.is_tensor(factor) else factor
        return _native.scaled_ivar(flux, ivar, square=wide * wide, **keep)

    return of_ivar


class _NotLooked(NamedTuple):
    """Stands for :func:`_with_data` with this mask until somebody asks."""

    mask: torch.Tensor | None


class _Invalid:
    """The field ``invalid`` of a :class:`PayloadView`, which looks at the
    pixels when somebody asks for it.

    The view keeps the value as ``_looked``: with the same name, the compiler
    of PyTorch 2.12 takes what is in the view and does not ask here."""

    def __get__(self, view: Any, owner: Any = None) -> torch.Tensor | None:
        if view is None:
            return None  # the default of the field
        value = view.__dict__["_looked"]
        if type(value) is _NotLooked:
            value = view.__dict__["_looked"] = _with_data(view.flux, value.mask)
        return value  # type: ignore[no-any-return]

    def __set__(self, view: Any, value: torch.Tensor | _NotLooked | None) -> None:
        view.__dict__["_looked"] = value


@dataclass
class PayloadView:
    """A normalized view over a tensor / dict payload / :class:`Payload`.

    Gives transforms one code path for flux, companion inverse variance,
    validity mask and declared processing state, and a :meth:`replace` that
    rebuilds the *same kind* of container the caller passed in.
    """

    original: Any
    flux: torch.Tensor
    ivar: torch.Tensor | None
    mask: torch.Tensor | None
    state: DataState | None
    meta: dict[str, Any]
    invalid: _Invalid = _Invalid()

    @property
    def is_plain(self) -> bool:
        return torch.is_tensor(self.original)

    def _input_storages(self) -> set[int]:
        """Storage addresses of every tensor the caller handed in."""
        tensors = [self.flux, self.ivar, self.mask]
        if isinstance(self.original, dict):
            tensors.extend(v for v in self.original.values() if torch.is_tensor(v))
        return {
            t.untyped_storage().data_ptr()
            for t in tensors
            if t is not None and t.numel() > 0
        }

    def effective_mask(self, mask: torch.Tensor | None = None) -> torch.Tensor | None:
        """Explicit ``mask=`` argument wins over the payload's own mask."""
        return mask if mask is not None else self.mask

    def replace(
        self,
        flux: torch.Tensor,
        *,
        ivar: Any = _UNSET,
        state: Any = _UNSET,
    ) -> Any:
        """Rebuild the original container with new flux (and optionally ivar).

        Positions :attr:`invalid` marks -- the caller's mask (or the payload's
        own) plus every non-finite input -- are blanked here rather than in each
        transform, so "a mask means no data" is one rule with one
        implementation instead of a convention every transform has to remember.
        """
        # Floating input keeps its dtype (integers promote to float: see
        # _stats_upcast).
        if self.flux.dtype.is_floating_point:
            flux = _to_input_dtype(flux, self.flux.dtype)
        # A result that shares no memory with the input is the transform's
        # own: blank it in place rather than allocating another output.
        # (Not while torch.compile traces: storage pointers graph-break, and
        # the compiler fuses the blanking anyway.)
        fresh = (
            not torch.compiler.is_compiling()
            and flux.untyped_storage().data_ptr() not in self._input_storages()
        )
        flux = _blank_invalid(flux, self.invalid, inplace=fresh)
        return self._rebuild(flux, ivar, state)

    def apply(
        self,
        f: Callable[..., torch.Tensor],
        *others: Any,
        ivar: Any = _UNSET,
        state: Any = _UNSET,
    ) -> Any:
        """:meth:`replace` with ``f(flux, *others)``, where each pixel of the
        answer only depends on the same pixel of these tensors.

        A large image on the CPU is computed and blanked in parts, which takes
        a fraction of the time (see :func:`~.helpers._by_pixel`).
        """
        looked = self.__dict__["_looked"]
        mask = looked.mask if type(looked) is _NotLooked else looked
        if not _goes_in_parts(self.flux, mask, *others):
            return self.replace(f(self.flux, *others), ivar=ivar, state=state)

        def blanked(
            flux: torch.Tensor, mask: torch.Tensor | None, *others: Any
        ) -> torch.Tensor:
            out = f(flux, *others)
            if flux.dtype.is_floating_point:
                out = _to_input_dtype(out, flux.dtype)
            return _blank_invalid(out, _with_data(flux, mask))

        flux = _by_pixel(blanked, self.flux, mask, *others)
        return self._rebuild(flux, ivar, state)

    def scaled(
        self,
        offset: torch.Tensor | float | None = None,
        scale: torch.Tensor | float | None = None,
        *,
        least: torch.Tensor | None = None,
        most: torch.Tensor | None = None,
        propagate_ivar: bool = True,
    ) -> Any:
        """:meth:`replace` with ``(flux - offset) / scale``, after the flux is
        brought between *least* and *most*, and ``ivar * scale**2``."""

        def line(
            flux: torch.Tensor,
            offset: torch.Tensor | float | None,
            scale: torch.Tensor | float | None,
            least: torch.Tensor | None,
            most: torch.Tensor | None,
        ) -> torch.Tensor:
            flux = _stats_upcast(_for_gradients(flux, offset, scale))
            if least is not None:
                flux = torch.clamp(flux, least, most)
            if offset is not None:
                flux = flux - offset
            return flux if scale is None else flux / scale

        def natively(flux: torch.Tensor, keep: torch.Tensor | None) -> Any:
            tensors = {
                name: torch.tensor(v, dtype=flux.dtype) if isinstance(v, float) else v
                for name, v in numbers.items()
            }
            return _native.scaled(flux, keep=keep, **tensors)

        numbers = {"offset": offset, "scale": scale, "least": least, "most": most}
        factor = scale if propagate_ivar else None
        of_ivar = _native_ivar(1.0 if factor is None else factor)
        done = self._natively(_stats_upcast, natively, of_ivar, *numbers.values())
        if done is not None:
            return done
        ivar = _UNSET
        if self.ivar is not None and factor is not None:
            ivar = FITSTransform.divide_ivar(self.ivar, factor)
        return self.apply(line, *numbers.values(), ivar=ivar)

    def scaled_back(
        self,
        scale: torch.Tensor | float = 1.0,
        offset: torch.Tensor | float | None = None,
        *,
        propagate_ivar: bool = True,
    ) -> Any:
        """:meth:`replace` with ``flux * scale + offset``, the way back from
        :meth:`scaled`, and ``ivar / scale**2``."""

        def line(
            flux: torch.Tensor,
            scale: torch.Tensor | float,
            offset: torch.Tensor | float | None,
        ) -> torch.Tensor:
            flux = _half_up(_for_gradients(flux, scale, offset)) * scale
            return flux if offset is None else flux + offset

        def natively(flux: torch.Tensor, keep: torch.Tensor | None) -> Any:
            given = [v for v in (scale, offset) if isinstance(v, torch.Tensor)]
            if any(tensor.dtype != flux.dtype for tensor in given):
                return None  # PyTorch computes in the wider type
            by = 0.0 if offset is None else offset
            return _native.scaled_back(flux, scale, by, keep=keep)

        factor = 1.0 / scale if propagate_ivar else 1.0
        of_ivar = _native_ivar(factor)
        done = self._natively(_half_up, natively, of_ivar, scale, offset)
        if done is not None:
            return done
        ivar = _UNSET
        if self.ivar is not None and propagate_ivar:
            ivar = FITSTransform.divide_ivar(self.ivar, factor)
        return self.apply(line, scale, offset, ivar=ivar)

    def stretched(
        self,
        f: Callable[[torch.Tensor], torch.Tensor],
        curve: str,
        *numbers: float,
        slope: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> Any:
        """:meth:`apply` with *f*, which is this *curve* of _native. With its
        *slope*, the ivar follows (see :meth:`FITSTransform.delta_ivar`)."""

        def upcast(flux: torch.Tensor) -> torch.Tensor:
            is_small = not flux.dtype.is_floating_point and flux.dtype.itemsize <= 2
            return flux.to(torch.float32) if is_small else flux

        def natively(flux: torch.Tensor, keep: torch.Tensor | None) -> Any:
            return _native.stretched(flux, curve, *numbers, keep=keep)

        def of_ivar(
            flux: torch.Tensor, ivar: torch.Tensor, keep: torch.Tensor | None
        ) -> Any:
            if slope is None:
                return _native.scaled_ivar(flux, ivar, 1.0, keep=keep)
            return _native.stretched_ivar(flux, ivar, curve, *numbers, keep=keep)

        done = self._natively(upcast, natively, of_ivar)
        if done is not None:
            return done
        ivar = _UNSET
        if self.ivar is not None and slope is not None:
            ivar = FITSTransform.delta_ivar(self.ivar, slope(self.flux))
        return self.apply(f, ivar=ivar)

    def _natively(
        self,
        upcast: Callable[[torch.Tensor], torch.Tensor],
        f: Callable[..., torch.Tensor | None],
        of_ivar: Callable[..., torch.Tensor | None],
        *others: Any,
    ) -> Any | None:
        """:meth:`replace` with ``f(flux, keep=keep)`` for the *upcast* flux,
        and ``of_ivar(flux, ivar, keep=keep)``. Both are functions of _native,
        which blank by themselves.

        ``None`` if they have nothing for this image: it is not in the memory
        of the CPU, as the tensors among the *others*, or its numbers have
        another type."""
        looked = self.__dict__["_looked"]
        keep = looked.mask if type(looked) is _NotLooked else looked
        tensors = [v for v in others if isinstance(v, torch.Tensor)]
        if not _is_plain(self.flux, self.ivar, keep, *tensors):
            return None
        if keep is not None:
            if _broadcast_shape(keep.shape, self.flux.shape) != self.flux.shape:
                return None
            keep = keep.to(torch.bool).expand(self.flux.shape).contiguous()
        flux = upcast(self.flux).contiguous()
        out, ivar = f(flux, keep=keep), self.ivar
        if out is None:
            return None
        if ivar is not None:
            # (No integer is without data.)
            seen = flux if flux.is_floating_point() else flux.to(torch.float32)
            ivar = of_ivar(seen, ivar.contiguous(), keep=keep)
            if ivar is None:
                return None
        if self.flux.dtype.is_floating_point:
            out = _to_input_dtype(out, self.flux.dtype)
        return self._rebuild(out, _UNSET if ivar is None else ivar, is_blank=True)

    def _rebuild(
        self,
        flux: torch.Tensor,
        ivar: Any,
        state: Any = _UNSET,
        *,
        is_blank: bool = False,
    ) -> Any:
        """The container of the caller with this flux, which is blanked, and
        this ivar, which may be so."""
        new_ivar = self.ivar if ivar is _UNSET else ivar
        # A floating ivar keeps its dtype like the flux.
        if (
            new_ivar is not None
            and self.ivar is not None
            and self.ivar.dtype.is_floating_point
        ):
            new_ivar = _to_input_dtype(new_ivar, self.ivar.dtype)
        if new_ivar is not None and not is_blank:
            new_ivar = _blank_ivar(new_ivar, self.invalid)
        if self.is_plain:
            return flux
        if isinstance(self.original, dict):
            out = dict(self.original)
            out["flux"] = flux
            if ivar is not _UNSET:
                if new_ivar is None:
                    out.pop("ivar", None)
                else:
                    out["ivar"] = new_ivar
            elif new_ivar is not None:
                # The caller's ivar, blanked where the flux is: a NaN pixel
                # carries no information here as it does in a Payload.
                out["ivar"] = new_ivar
            if state is not _UNSET:
                if state is None:
                    out.pop("state", None)
                else:
                    out["state"] = state
            return out
        # Payload container.  A state the input never declared must not be
        # fabricated here (dict payloads keep their exact shape): only an
        # explicitly requested state change replaces it.
        from .state import Payload

        return Payload(
            flux=flux,
            ivar=new_ivar,
            mask=self.mask,
            state=state if state is not _UNSET else self.original.state,
            meta=dict(self.meta),
        )


# Payload.meta key holding the inverse statistics forward() passes computed
# on that payload: a tuple of ``(owner, {attr: value})`` entries, used as a
# stack so a transform applied twice unwinds in order.
INVERSE_STATS_META_KEY = "torchfits.inverse_stats"


def _threaded_attr_names(cls: type) -> tuple[str, ...]:
    """Names of the ``_ThreadedAttr`` inverse caches a transform class keeps.

    Computed once per class by ``FITSTransform.__init_subclass__`` and read
    back as a plain class attribute, so a ``torch.compile`` trace of
    ``forward``/``inverse`` neither inspects ``cls.__dict__`` nor mutates the
    class (both graph-break).
    """
    return getattr(cls, "_inverse_cache_names", ())


def _scan_threaded_attrs(cls: type) -> tuple[str, ...]:
    from .helpers import _ThreadedAttr

    caches = sorted(
        {
            name
            for klass in cls.__mro__
            for name, value in vars(klass).items()
            if isinstance(value, _ThreadedAttr) and name != "_last_input_state"
        }
    )
    # The state forward() started from is not a statistic: it travels with
    # the statistics of a class that keeps some (every normalizer accepting
    # several states does), and a class with none stays off the Payload
    # push/pop path.
    return (*caches, "_last_input_state") if caches else ()


def _stats_owner(transform: Any) -> tuple[str, int]:
    # id(), not a token in __dict__: __call__ must leave the instance's
    # __dict__ untouched (shared -J worker threads), and a weakref would make
    # the payload unpicklable for DataLoader worker queues. The class name
    # guards against an id recycled by an unrelated transform.
    return (type(transform).__qualname__, id(transform))


def _push_inverse_stats(out: Any, transform: Any, names: tuple[str, ...]) -> Any:
    from .state import Payload

    if not isinstance(out, Payload):
        return out
    snapshot = {name: getattr(transform, name) for name in names}
    if all(value is None for value in snapshot.values()):
        return out
    meta = dict(out.meta)
    stack = tuple(meta.get(INVERSE_STATS_META_KEY, ()))
    meta[INVERSE_STATS_META_KEY] = stack + ((_stats_owner(transform), snapshot),)
    # A new Payload: forward() may hand back its own input (identity paths),
    # which must never be mutated.
    return dataclasses.replace(out, meta=meta)


def _pop_inverse_stats(x: Any, transform: Any) -> tuple[dict[str, Any] | None, Any]:
    from .state import Payload

    if not isinstance(x, Payload):
        return None, x
    stack = tuple(x.meta.get(INVERSE_STATS_META_KEY, ()))
    owner = _stats_owner(transform)
    for position in range(len(stack) - 1, -1, -1):
        entry_owner, snapshot = stack[position]
        if tuple(entry_owner) == owner:
            rest = stack[:position] + stack[position + 1 :]
            meta = dict(x.meta)
            if rest:
                meta[INVERSE_STATS_META_KEY] = rest
            else:
                meta.pop(INVERSE_STATS_META_KEY, None)
            return dict(snapshot), dataclasses.replace(x, meta=meta)
    return None, x


def _wrap_forward(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def forward(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
        declared = get_state(x)
        if declared is not None and self.produces is not None:
            # The numbers returned are in the produced domain: say so (here,
            # so a direct forward() and __call__ agree), and keep the state an
            # inverse() goes back to when the class accepts more than one.
            if self.inverse_state() is None:
                self._last_input_state = declared
        out = fn(self, x, *args, **kwargs)
        if declared is not None and self.produces is not None:
            out = stamp_state(out, self.produces)
        names = _threaded_attr_names(type(self))
        return _push_inverse_stats(out, self, names) if names else out

    forward._torchfits_inverse_stats = True  # type: ignore[attr-defined]
    return forward


def _restore_state(self: Any, out: Any, declared: DataState | None) -> Any:
    """``inverse()`` output labelled with the state ``forward()`` started from."""
    if declared is None or self.produces is None:
        return out
    state = self.inverse_state() or self._last_input_state
    return out if state is None else stamp_state(out, state)


def _wrap_inverse(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def inverse(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
        declared = get_state(x)
        if declared is not None and self.produces is not None:
            if declared != self.produces:
                # Not in the domain forward() produces. This is the one place
                # an inverse() of a state-producing transform checks its input
                # state; subclasses do not check it again. A storage transform
                # (strict_inverse_state) refuses it, since undoing a scale that
                # was never applied corrupts the data; any other transform has
                # nothing to undo (e.g. still physical after a normalizer).
                if self.strict_inverse_state:
                    check_state(x, self.inverse_expects(), type(self).__name__)
                return x
        names = _threaded_attr_names(type(self))
        snapshot, x = _pop_inverse_stats(x, self) if names else (None, x)
        if snapshot is None:
            return _restore_state(self, fn(self, x, *args, **kwargs), declared)
        # The caches are per-(instance, thread), so swapping the payload's
        # statistics in for the duration of this call is invisible to other
        # threads; the previous values (the instance's last forward) return
        # afterwards.
        previous = {name: getattr(self, name) for name in names}
        try:
            for name in names:
                setattr(self, name, snapshot.get(name))
            return _restore_state(self, fn(self, x, *args, **kwargs), declared)
        finally:
            for name, value in previous.items():
                setattr(self, name, value)

    inverse._torchfits_inverse_stats = True  # type: ignore[attr-defined]
    return inverse


class FITSTransform:
    """Protocol for astronomy transforms with forward and inverse passes.

    Subclasses should override ``forward`` and ``inverse``.
    Calling an instance directly delegates to :meth:`forward`.

    All transforms accept an optional ``mask`` parameter
    (``torch.Tensor | None``) on both :meth:`forward` and
    :meth:`inverse`.  The mask is a boolean tensor where ``True`` marks a
    valid pixel; ``False`` means **no data there**, not merely "leave this
    out of the statistics".  Every transform therefore does two things with a
    masked-out pixel: the statistics that need it exclude it, and the result
    marks it NaN (:attr:`PayloadView.replace` does this in one place, so no
    transform can forget).  Masking an outlier is the point -- otherwise
    the pixel is divided by limits computed without it and comes back
    amplified.  A payload's own ``mask`` field counts the same way, and
    non-finite input is always treated as no data.

    A transform that is a *declared* identity for its input returns that input
    untouched, mask included -- there is no statistic to exclude the masked
    pixels from and nothing was amplified.  Two classes do this and document
    it: ``FITSHeaderScale`` with ``bscale=1``/``bzero=0``, and
    ``FITSHeaderNormalize`` on a float header with ``scale_floats=False``.
    Measured: on the TR-001 fixture those two return the masked pixel's
    ``900.0`` while every scaling branch returns ``NaN``.

    Inputs may be a bare :class:`torch.Tensor`, the
    ``{"flux", "ivar"?, "mask"?}`` dict payload emitted by
    :mod:`torchfits.data`, or a :class:`~torchfits.transforms.state.Payload`.
    Transforms that support it propagate ``ivar`` exactly through the
    operation; transforms that cannot (nonlinear stretches and clipping)
    pass it through unchanged and warn once.

    Class attributes
    ----------------
    expects : frozenset[DataState] or None
        Processing states this transform accepts. ``None`` accepts anything.
    produces : DataState or None
        State of the output payload, when the transform changes it.
    propagates_ivar : bool
        Whether ``ivar`` is transformed consistently with ``flux``.
    """

    expects: frozenset[DataState] | None = None
    produces: DataState | None = None
    # inverse() of a payload declaring a state other than ``produces``:
    # raise DataStateError when True, else return the payload unchanged.
    strict_inverse_state: bool = False
    propagates_ivar: bool = False
    _inverse_cache_names: tuple[str, ...] = ()
    # The declared state forward() started from, for an inverse() of a
    # transform that accepts several (travels with a Payload like the stats).
    _last_input_state = _ThreadedAttr()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Data-dependent transforms keep their inverse statistics in
        # per-thread ``_last_*`` caches, so ``forward(a); forward(b);
        # inverse(a)`` restored ``a`` with ``b``'s statistics. For a typed
        # :class:`Payload` the statistics now also travel with the output
        # (``meta[INVERSE_STATS_META_KEY]``) and ``inverse()`` uses those;
        # tensors and dict payloads keep using the instance caches.
        super().__init_subclass__(**kwargs)
        cls._inverse_cache_names = _scan_threaded_attrs(cls)
        for name, wrap in (("forward", _wrap_forward), ("inverse", _wrap_inverse)):
            fn = cls.__dict__.get(name)
            if callable(fn) and not getattr(fn, "_torchfits_inverse_stats", False):
                setattr(cls, name, wrap(fn))

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        raise NotImplementedError

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        raise NotImplementedError

    def __call__(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        # The wrapped forward() stamps the produced state (_wrap_forward).
        return self.forward(x, mask=mask)

    def inverse_state(self) -> DataState | None:
        """State an ``inverse()`` pass restores: the one state it accepts."""
        if self.produces is None:
            return None
        return single_state(self.expects)

    def inverse_expects(self) -> frozenset[DataState] | None:
        """States an ``inverse()`` pass accepts — what :meth:`forward` produced.

        Undoing a transform must accept the state that transform produced, not
        the state it consumed, or ``t.inverse(t(payload))`` would reject its own
        output for every state-carrying payload. When ``produces`` is set, any
        other declared state makes ``inverse()`` return its input unchanged,
        or raise :class:`DataStateError` when ``strict_inverse_state`` is set
        (the FITS storage transforms).
        """
        if self.produces is None:
            return self.expects
        return frozenset({self.produces})

    # -- helpers for subclasses ------------------------------------------

    def view(
        self,
        x: Any,
        *,
        mask: torch.Tensor | None = None,
        state: DataState | None = None,
        expects: Any = _UNSET,
    ) -> PayloadView:
        """Validate the declared state and return a :class:`PayloadView`.

        ``expects`` overrides the class-level whitelist — the ``inverse()`` of
        a state-producing transform passes ``None``: its wrapper has already
        handled a state outside :meth:`inverse_expects`.

        ``mask`` is the caller's validity mask.  It is recorded on the view so
        :meth:`PayloadView.replace` can honour it on the way out; a payload's
        own ``mask`` field is used when no explicit mask is passed, and
        non-finite input is always treated as no-data.
        """
        check_state(
            x,
            self.expects if expects is _UNSET else expects,
            type(self).__name__,
            state=state,
        )
        flux = get_flux(x)
        own = get_mask(x)
        return PayloadView(
            original=x,
            flux=flux,
            ivar=get_ivar(x),
            mask=own,
            state=get_state(x) if state is None else state,
            meta=get_meta(x),
            invalid=_NotLooked(mask if mask is not None else own),
        )

    @staticmethod
    def _as_factor(
        ivar: torch.Tensor, factor: Any, *, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        dtype = ivar.dtype if dtype is None else dtype
        f = (
            factor
            if torch.is_tensor(factor)
            else torch.full((), float(factor), dtype=dtype, device=ivar.device)
        )
        return f.to(device=ivar.device, dtype=dtype)

    @staticmethod
    def _wide_dtype(ivar: torch.Tensor) -> torch.dtype | None:
        """float64 (float32 on MPS) for a narrower floating ivar, else None."""
        if not ivar.dtype.is_floating_point or ivar.dtype == torch.float64:
            return None
        if ivar.device.type == "mps":
            return None if ivar.dtype == torch.float32 else torch.float32
        return torch.float64

    @classmethod
    def _ivar_by_square(
        cls,
        ivar: torch.Tensor,
        factor: Any,
        op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """``op(ivar, factor**2)`` squared and applied in float64 (float32 on
        MPS), then narrowed back: float16 256 * 256 overflows to inf. Integers become
        floating-point numbers, as those of the flux do."""
        ivar = _as_float(ivar)
        wide = cls._wide_dtype(ivar)

        def scaled(ivar: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
            if wide is None:
                return op(ivar, f * f)
            return op(ivar.to(wide), f * f).to(ivar.dtype)

        return _by_pixel(scaled, ivar, cls._as_factor(ivar, factor, dtype=wide))

    @classmethod
    def scale_ivar(cls, ivar: torch.Tensor | None, factor: Any) -> torch.Tensor | None:
        """Propagate ``ivar`` when flux is multiplied by *factor*.

        Since ``var(a*x) = a**2 * var(x)``, the transformed inverse variance is
        ``ivar / factor**2``. An additive offset leaves ``ivar`` unchanged, so
        a pure offset passes ``factor=1.0``.
        """
        if ivar is None:
            return None
        return cls._ivar_by_square(ivar, factor, torch.div)

    @classmethod
    def divide_ivar(
        cls, ivar: torch.Tensor | None, divisor: Any
    ) -> torch.Tensor | None:
        """Propagate ``ivar`` when flux is *divided* by *divisor*.

        The reciprocal of :meth:`scale_ivar`: ``ivar * divisor**2``.
        """
        if ivar is None:
            return None
        return cls._ivar_by_square(ivar, divisor, torch.mul)

    @classmethod
    def delta_ivar(cls, ivar: torch.Tensor | None, slope: Any) -> torch.Tensor | None:
        """Propagate ``ivar`` through a pointwise *nonlinear* map.

        First-order (delta-method) error propagation: since
        ``var(f(x)) ≈ (df/dx)**2 var(x)``, the transformed inverse variance is
        ``ivar / (df/dx)**2``.

        Where *slope* is non-positive, zero or non-finite the map has clamped
        or collapsed locally and is no longer injective, so the output carries
        no first-order information about the input. Those entries get
        ``ivar = 0`` (infinite variance) rather than a spuriously finite value
        — or, at a singular point, a spuriously *infinite* one.
        """
        if ivar is None:
            return None
        ivar = _as_float(ivar)
        s = cls._as_factor(ivar, slope, dtype=cls._wide_dtype(ivar))
        good = torch.isfinite(s) & (s > 0)
        safe = torch.where(good, s, torch.ones_like(s))
        out = cls._ivar_by_square(ivar, safe, torch.div)
        return torch.where(good, out, torch.zeros_like(out))

    def _warn_ivar_not_propagated(self) -> None:
        """Warn once per instance that ``ivar`` is passed through unchanged."""
        if torch.compiler.is_compiling():
            # warnings.warn graph-breaks a torch.compile trace; the eager
            # call (or any uncompiled one) still warns once per instance.
            return
        key = id(self)
        if key in _IVAR_WARNED:
            return
        _IVAR_WARNED.add(key)
        try:
            # Drop the key with the instance so a recycled id() cannot alias it.
            weakref.finalize(self, _IVAR_WARNED.discard, key)
        except TypeError:
            # Not weak-referenceable: the key can outlive the instance, which
            # costs at most one skipped warning.
            pass
        warnings.warn(
            f"{type(self).__name__} is nonlinear: companion 'ivar' is passed "
            "through unchanged and no longer strictly describes the transformed "
            "flux. Drop the ivar field or carry the transform in the model.",
            UserWarning,
            stacklevel=3,
        )

    def carries_companions(self, *args: Any) -> bool:
        """True when any input carries an ``ivar`` tensor."""
        return any(is_payload(a) and get_ivar(a) is not None for a in args)


# ---------------------------------------------------------------------------
# Compose
# ---------------------------------------------------------------------------


class Compose(FITSTransform):
    """Chain transforms; ``.inverse()`` unwinds them in reverse order.

    A child that is not a :class:`FITSTransform` (a lambda, a small class with
    ``__call__``) is called as ``t(x)``: it receives no ``mask`` and has no
    inverse, so ``inverse()`` raises ``TypeError`` when it reaches one.
    """

    def __init__(
        self, transforms: Sequence[FITSTransform | Callable[[Any], Any]]
    ) -> None:
        self.transforms = list(transforms)
        self.expects = (
            getattr(self.transforms[0], "expects", None) if self.transforms else None
        )
        self.propagates_ivar = all(
            getattr(t, "propagates_ivar", False) for t in self.transforms
        )

    def __len__(self) -> int:
        return len(self.transforms)

    def __getitem__(self, idx: int) -> FITSTransform | Callable[[Any], Any]:
        return self.transforms[idx]

    def __iter__(self) -> Iterator[FITSTransform | Callable[[Any], Any]]:
        return iter(self.transforms)

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        for t in self.transforms:
            x = t(x, mask=mask) if isinstance(t, FITSTransform) else t(x)
        return x

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        for t in reversed(self.transforms):
            if not isinstance(t, FITSTransform):
                raise TypeError(
                    f"Compose.inverse(): {t!r} is a plain callable and has no "
                    "inverse; subclass FITSTransform to make it invertible"
                )
            x = t.inverse(x, mask=mask)
        return x

    def __repr__(self) -> str:
        inner = ",\n    ".join(repr(t) for t in self.transforms)
        return f"Compose([\n    {inner}\n])"


class AsModule(torch.nn.Module):
    """Thin ``nn.Module`` adapter around a :class:`FITSTransform`.

    Lets callers write ``torch.nn.Sequential(AsModule(pipeline), model)``.
    Only the forward pass is exposed; use ``transform.inverse`` for undo.
    """

    def __init__(self, transform: FITSTransform) -> None:
        super().__init__()
        self.transform = transform

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        # Delegate to __call__ (not the raw forward) so the wrapped
        # transform's state stamping still happens inside nn.Sequential
        # pipelines — otherwise a payload keeps a stale state label and the
        # double-scaling guard never fires past this adapter.
        return self.transform(x, mask=mask)


def as_module(transform: FITSTransform) -> AsModule:
    """Wrap *transform* as an :class:`AsModule` for ``nn.Sequential``."""
    return AsModule(transform)
