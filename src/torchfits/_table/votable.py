"""A streaming VOTable 1.4 writer (``TABLEDATA`` serialization).

Arrow record batches become ``<TR>`` rows one batch at a time, so a table
larger than memory converts in bounded memory. Each Arrow type maps to the
VOTable ``datatype`` that holds it exactly; FITS units (``TUNITn``, carried as
``fits_tunit`` field metadata) become ``unit=`` attributes and ``TDIMn`` cell
shapes become ``arraysize``. Nulls are empty cells, as VOTable 1.3+ defines
them for every datatype; float NaN is written ``NaN``. The time scale of a
converted time column is a ``TIMESYS`` element, to which its field refers:
times in ``xtype="timestamp"`` are in UTC for a reader who finds none.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional, TextIO
from xml.sax.saxutils import quoteattr

from torchfits import _native

VOTABLE_NS = "http://www.ivoa.net/xml/VOTable/v1.3"

# XML 1.0 cannot carry these characters at all, escaped or not.
_XML_INVALID = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


# The places where a time is measured, which FITS cuts to eight characters, in the
# words of the IVOA. It has none for the others.
_PLACES = {
    name[:8]: name
    for name in ("TOPOCENTER", "GEOCENTER", "BARYCENTER", "HELIOCENTER", "EMBARYCENTER")
}


def _xml_attr(value: str) -> str:
    """*value* as a quoted XML attribute (quotes included)."""
    return quoteattr(_XML_INVALID.sub("\ufffd", value))


def _scalar_datatype(pa: Any, typ: Any, name: str) -> str:
    """The VOTable datatype holding Arrow scalar type *typ* exactly."""
    t = pa.types
    if t.is_boolean(typ):
        return "boolean"
    if t.is_uint8(typ):
        return "unsignedByte"
    if t.is_int8(typ) or t.is_int16(typ):
        return "short"
    if t.is_uint16(typ) or t.is_int32(typ):
        return "int"
    if t.is_uint32(typ) or t.is_int64(typ):
        return "long"
    if t.is_uint64(typ):
        # VOTable has no unsigned 64-bit type; values past 2**63 - 1 are
        # refused when they occur.
        return "long"
    if t.is_float16(typ) or t.is_float32(typ):
        return "float"
    if t.is_float64(typ):
        return "double"
    if t.is_string(typ) or t.is_large_string(typ):
        return "char"
    if t.is_timestamp(typ) or t.is_date(typ):
        return "char"  # ISO 8601 text, xtype="timestamp"
    raise TypeError(
        f"column {name!r}: Arrow type {typ} has no VOTable datatype; select "
        "other columns or convert to parquet or arrow"
    )


class _Field:
    """How one column is declared and how its cells are written."""

    def __init__(self, pa: Any, field: Any) -> None:
        self.name = str(field.name)
        typ = field.type
        dims: list[str] = []
        while True:
            if pa.types.is_fixed_size_list(typ):
                dims.append(str(typ.list_size))
            elif pa.types.is_list(typ) or pa.types.is_large_list(typ):
                dims.append("*")
            else:
                break
            typ = typ.value_type
        self.array = bool(dims)
        self.datatype = _scalar_datatype(pa, typ, self.name)
        self.time = pa.types.is_timestamp(typ) or pa.types.is_date(typ)
        #: Time scale and place, of a column that ``time_columns=`` has converted.
        self.clock: Optional[tuple[str, str]] = None
        self.ref: Optional[str] = None
        self.text = self.datatype == "char"  # 'unicodeChar' below is text too
        # Arrow nests the outermost axis first; VOTable lists the fastest
        # (innermost) axis first, as FITS TDIM does.
        sizes = list(reversed(dims))
        meta = field.metadata or {}
        if self.time and b"fits_timesys" in meta:
            place = meta.get(b"fits_trefpos", b"").decode("ascii", "replace").upper()
            scale = meta[b"fits_timesys"].decode("ascii", "replace")
            self.clock = scale, _PLACES.get(place[:8], "UNKNOWN")
        if self.text:  # strings and ISO 8601 times: one char array per cell
            tdim = meta.get(b"fits_tdim")
            axes = (
                tdim.decode("ascii", "replace").strip(" ()").split(",") if tdim else []
            )
            if self.array or len(axes) > 1:
                # A FITS string array (nA with a TDIM of 2+ axes) reads as
                # one string per row: its elements would merge into one.
                what = "times" if self.time else "strings"
                raise TypeError(
                    f"column {self.name!r}: arrays of {what} have no VOTable "
                    "TABLEDATA form; select other columns or convert to "
                    "parquet or arrow"
                )
            sizes = ["*"]
            if not self.time and b"fits_tform" not in meta:
                # Text that did not come from a FITS (ASCII) column may hold
                # any Unicode character: 'char' declares ASCII.
                self.datatype = "unicodeChar"
        # Only the last (slowest) axis of a VOTable array may be variable.
        if "*" in sizes[:-1]:
            raise TypeError(
                f"column {self.name!r}: a variable-length axis must be the "
                "outermost one in VOTable"
            )
        if len(sizes) == 1 and sizes[0] != "*":
            # A flat FITS vector whose TDIMn gives its cell shape (VOTable,
            # like TDIM, lists the fastest axis first).
            from ._cell_shape import cell_shape_from_tdim

            tdim = meta.get(b"fits_tdim")
            shape = cell_shape_from_tdim(
                tdim.decode("ascii", "replace") if tdim else None, int(sizes[0])
            )
            if shape is not None:
                sizes = [str(n) for n in reversed(shape)]
        self.arraysize = "x".join(sizes) if sizes else None
        unit = meta.get(b"fits_tunit") or meta.get(b"unit")
        self.unit = unit.decode("utf-8", "replace").strip() if unit else None
        # An empty cell is a null scalar, but an array element has no empty
        # form: integer arrays declare a sentinel in <VALUES null=...> -- the
        # column's FITS TNULL, when the values are its stored integers (no
        # TSCAL/TZERO) -- and booleans use VOTable's '?'.
        self.null: Optional[str] = None
        if self.array and self.datatype in ("unsignedByte", "short", "int", "long"):
            from ..fits_schema import decoded_tnull

            def text(key: bytes) -> Optional[str]:
                raw = meta.get(key)
                return raw.decode("ascii", "replace") if raw is not None else None

            null = decoded_tnull(
                text(b"fits_tnull"),
                text(b"fits_tform"),
                text(b"fits_tscal"),
                text(b"fits_tzero"),
            )
            if isinstance(null, int):  # NaN: a scaled column, no integer null
                self.null = str(null)

    def declaration(self) -> str:
        attrs = [f"name={_xml_attr(self.name)}", f'datatype="{self.datatype}"']
        if self.arraysize:
            attrs.append(f'arraysize="{self.arraysize}"')
        if self.time:
            attrs.append('xtype="timestamp"')
        if self.ref:
            attrs.append(f"ref={_xml_attr(self.ref)}")
        if self.unit:
            attrs.append(f"unit={_xml_attr(self.unit)}")
        if self.null is not None:
            return f'<FIELD {" ".join(attrs)}><VALUES null="{self.null}"/></FIELD>'
        return f"<FIELD {' '.join(attrs)}/>"

    def null_text(self) -> Optional[str]:
        """How a null array element is written, or ``None`` if it has no form."""
        if self.datatype in ("float", "double"):
            return "NaN"
        if self.datatype == "boolean":
            return "?"
        return self.null

    def times_as_text(self, pa: Any, column: Any) -> Any:
        """A column of times as ISO 8601 text, and any other one as it is."""
        if not self.time:
            return column

        def text(value: Any) -> Optional[str]:
            if value is None:
                return None
            if getattr(value, "tzinfo", None) is not None:
                # xtype="timestamp" (DALI) is UTC with no zone designator.
                import datetime

                value = value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
            return value.isoformat() if hasattr(value, "isoformat") else str(value)

        return pa.array([text(value) for value in column.to_pylist()], pa.string())


def write_batches(
    out: TextIO,
    schema: Any,
    batches: Iterable[Any],
    *,
    name: Optional[str] = None,
    path: Optional[str] = None,
) -> None:
    """Write a VOTable of *schema* holding *batches* to *out*.

    If *out* is a file open for appending, _native writes the rows straight to
    its *path*. Every column is checked (a type VOTable cannot hold raises) before the
    first byte is written.
    """
    import pyarrow as pa

    fields = [_Field(pa, field) for field in schema]
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    out.write(f'<VOTABLE version="1.4" xmlns="{VOTABLE_NS}">\n')
    out.write('<RESOURCE type="results">\n')
    for number, clock in enumerate(dict.fromkeys(field.clock for field in fields)):
        if clock is not None:
            # A date says for itself from when it counts, so there is no timeorigin.
            scale, place = clock
            out.write(
                f'<TIMESYS ID="timesys_{number}" timescale={_xml_attr(scale)} '
                f'refposition="{place}"/>\n'
            )
            for field in fields:
                if field.clock == clock:
                    field.ref = f"timesys_{number}"
    table_attr = f" name={_xml_attr(name)}" if name else ""
    out.write(f"<TABLE{table_attr}>\n")
    for field in fields:
        out.write(field.declaration() + "\n")
    out.write("<DATA><TABLEDATA>\n")
    nulls = [field.null_text() for field in fields]
    for batch in batches:
        rows = batch
        if any(field.time for field in fields):
            rows = pa.RecordBatch.from_arrays(
                [
                    field.times_as_text(pa, column)
                    for field, column in zip(fields, batch.columns)
                ],
                names=[field.name for field in fields],
            )
        if path is None:
            out.write(_native.votable_rows(rows, nulls).decode())
        else:
            out.flush()
            _native.append_votable_rows(path, rows, nulls)
    out.write("</TABLEDATA></DATA>\n</TABLE>\n</RESOURCE>\n</VOTABLE>\n")
