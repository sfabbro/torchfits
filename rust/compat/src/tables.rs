//! Creating tables, what is known about their columns, and rows and columns that come and go.

use std::ffi::c_int;

use crate::cards;
use crate::errors::{Done, Fail, fail, push};
use crate::file::{File, Insert};
use crate::formats::{
    self, Binary, TBIT, TBYTE, TCOMPLEX, TDBLCOMPLEX, TDOUBLE, TFLOAT, TLOGICAL, TLONG, TLONGLONG, TSBYTE, TSHORT,
    TSTRING, TULONG, TULONGLONG, TUSHORT,
};
use crate::header;
use crate::heap;
use crate::images;
use crate::keys::Value;
use crate::status;
use crate::structure::{ASCII_TBL, BINARY_TBL, Column, IMAGE_HDU, RECORD, whole_records};

const MOST_COLUMNS: usize = 999;
/// Bytes of rows that are moved at once.
const CHUNK: i64 = 1 << 18;

/// A column that is about to be made. Without a name or a unit, there is no card for it.
#[derive(Clone, Copy, Debug)]
pub struct New<'a> {
    pub name: &'a [u8],
    pub format: &'a [u8],
    pub unit: &'a [u8],
}

fn put(file: &mut File, name: &str, value: Value, comment: &str) -> Done {
    file.add_key(name.as_bytes(), value, Some(comment.as_bytes()))
}

/// Begin a new table at the end of the file (`ffcrtb`). The first HDU of a file is an image, so a file without any HDU
/// gets an empty one.
pub fn create(file: &mut File, kind: c_int, rows: i64, columns: &[New], name: &[u8]) -> Done {
    file.add_hdu()?;
    if file.current() == 0 {
        images::create(file, 16, &[])?;
        file.add_hdu()?;
    }
    let (kind, function) = match kind {
        ASCII_TBL => ("ASCII", "ffphtb"),
        BINARY_TBL => ("binary", "ffphbn"),
        _ => return Err(Fail(status::NOT_TABLE)),
    };
    if rows < 0 {
        return Err(Fail(status::NEG_ROWS));
    } else if columns.len() > MOST_COLUMNS {
        return Err(Fail(status::BAD_TFIELDS));
    }
    let work = |file: &mut File| {
        if kind == "ASCII" {
            begin_ascii(file, rows, columns)?;
        } else {
            begin_binary(file, rows, columns)?;
        }
        if !name.is_empty() {
            let comment = format!("name of this {kind} table extension");
            put(file, "EXTNAME", Value::Text(name), &comment)?;
        }
        Ok(())
    };
    work(file).inspect_err(|_| push(format!("Failed to write {kind} table header keywords ({function})")))
}

/// The header of a binary table (`ffphbn`).
fn begin_binary(file: &mut File, rows: i64, columns: &[New]) -> Done {
    let count = columns.len() as i64;
    put(file, "XTENSION", Value::Text(b"BINTABLE"), "binary table extension")?;
    put(file, "BITPIX", Value::Integer(8), "8-bit bytes")?;
    put(file, "NAXIS", Value::Integer(2), "2-dimensional binary table")?;
    let mut width: i64 = 0;
    for column in columns {
        width = width.saturating_add(bytes(column.format)?);
    }
    put(file, "NAXIS1", Value::Integer(width), "width of table in bytes")?;
    put(file, "NAXIS2", Value::Integer(rows), "number of rows in table")?;
    put(file, "PCOUNT", Value::Integer(0), "size of special data area")?;
    put(file, "GCOUNT", Value::Integer(1), "one data group (required keyword)")?;
    put(file, "TFIELDS", Value::Integer(count), "number of fields in each row")?;
    for (number, column) in (1..).zip(columns) {
        put_name(file, number, column.name)?;
        check_length(column.format, "BIN", "ffphbn")?;
        put_format(file, number, column.format, &describe(column.format)?)?;
        put_unit(file, number, column.unit)?;
    }
    Ok(())
}

/// The header of an ASCII table, with a blank between its columns (`ffphtb`).
fn begin_ascii(file: &mut File, rows: i64, columns: &[New]) -> Done {
    let count = columns.len() as i64;
    let mut starts = Vec::new();
    let mut width: i64 = 0;
    for column in columns {
        starts.push(width.saturating_add(1));
        width = width.saturating_add(formats::ascii(column.format)?.width + 1);
    }
    width = (width - 1).max(0);
    put(file, "XTENSION", Value::Text(b"TABLE"), "ASCII table extension")?;
    put(file, "BITPIX", Value::Integer(8), "8-bit ASCII characters")?;
    put(file, "NAXIS", Value::Integer(2), "2-dimensional ASCII table")?;
    put(file, "NAXIS1", Value::Integer(width), "width of table in characters")?;
    put(file, "NAXIS2", Value::Integer(rows), "number of rows in table")?;
    put(
        file,
        "PCOUNT",
        Value::Integer(0),
        "no group parameters (required keyword)",
    )?;
    put(file, "GCOUNT", Value::Integer(1), "one data group (required keyword)")?;
    put(file, "TFIELDS", Value::Integer(count), "number of fields in each row")?;
    for ((number, column), start) in (1..).zip(columns).zip(starts) {
        put_name(file, number, column.name)?;
        if start > width {
            return Err(Fail(status::BAD_TBCOL));
        }
        let comment = format!("beginning column of field {number:3}");
        put(file, &format!("TBCOL{number}"), Value::Integer(start), &comment)?;
        check_length(column.format, "ASCII", "ffphtb")?;
        let format = column.format.to_ascii_uppercase();
        let comment = "Fortran-77 format of field";
        put(file, &format!("TFORM{number}"), Value::Text(&format), comment)?;
        put_unit(file, number, column.unit)?;
    }
    Ok(())
}

fn put_name(file: &mut File, number: usize, name: &[u8]) -> Done {
    if name.is_empty() {
        return Ok(());
    }
    let comment = format!("label for field {number:3}");
    put(file, &format!("TTYPE{number}"), Value::Text(name), &comment)
}

fn put_unit(file: &mut File, number: usize, unit: &[u8]) -> Done {
    if unit.is_empty() {
        return Ok(());
    }
    let comment = "physical unit of field";
    put(file, &format!("TUNIT{number}"), Value::Text(unit), comment)
}

fn check_length(format: &[u8], kind: &str, function: &str) -> Done {
    if format.len() > 29 {
        let message = format!("Error: {kind} table TFORM code is too long ({function})");
        return fail(status::BAD_TFORM, message);
    }
    Ok(())
}

/// Bytes that a column of a binary table takes in a row.
fn bytes(format: &[u8]) -> Done<i64> {
    let Binary { code, repeat, .. } = formats::binary(format)?;
    Ok(match code {
        ..=0 if format.to_ascii_uppercase().contains(&b'Q') => 16,
        ..=0 => 8,
        TBIT => repeat.saturating_add(7) / 8,
        TSTRING => repeat,
        _ => repeat.saturating_mul((code / 10).into()),
    })
}

/// The comment of TFORM in a binary table.
fn describe(format: &[u8]) -> Done<String> {
    let Binary { code, repeat, .. } = formats::binary(format)?;
    let what = match code {
        TSTRING => {
            // Somebody may have taken A8 for 8A. This is no error, but it is worth a remark.
            let after = format.iter().position(|c| c.eq_ignore_ascii_case(&b'A'));
            let (_, width, _) = cards::leading_integer(&format[after.map_or(0, |at| at + 1)..]);
            match width {
                Some(width) if width as i64 > repeat && repeat == 1 => {
                    return Ok("ERROR??  USING ASCII TABLE SYNTAX BY MISTAKE??".into());
                }
                Some(width) if width as i64 > repeat => {
                    return Ok("rAw FORMAT ERROR! UNIT WIDTH w > COLUMN WIDTH r".into());
                }
                _ => "ASCII Character",
            }
        }
        TBIT => "BIT",
        TBYTE => "BYTE",
        TLOGICAL => "1-byte LOGICAL",
        TSHORT | TUSHORT => "2-byte INTEGER",
        TLONG | TULONG => "4-byte INTEGER",
        TLONGLONG | TULONGLONG => "8-byte INTEGER",
        TFLOAT => "4-byte REAL",
        TDOUBLE => "8-byte DOUBLE",
        TCOMPLEX => "COMPLEX",
        TDBLCOMPLEX => "DOUBLE COMPLEX",
        TSBYTE => return Ok("data format of field".into()),
        _ => "variable length array",
    };
    Ok(format!("data format of field: {what}"))
}

/// Write TFORM of a binary table. FITS has no letters S, U, V and W. It stores these numbers as those of another type,
/// minus an offset.
fn put_format(file: &mut File, number: usize, format: &[u8], comment: &str) -> Done {
    let mut format = format.to_ascii_uppercase();
    let integers = "offset for unsigned integers";
    let offset = match formats::binary(&format)?.code.abs() {
        TSBYTE => Some((b'S', b'B', Value::Integer(-128), "offset for signed bytes")),
        TUSHORT => Some((b'U', b'I', Value::Integer(1 << 15), integers)),
        TULONG => Some((b'V', b'J', Value::Integer(1 << 31), integers)),
        TULONGLONG => Some((b'W', b'K', Value::Unsigned(1 << 63), integers)),
        _ => None,
    };
    if let Some((letter, stored, ..)) = offset
        && let Some(found) = format.iter_mut().find(|c| **c == letter)
    {
        *found = stored;
    }
    put(file, &format!("TFORM{number}"), Value::Text(&format), comment)?;
    if let Some((.., zero, what)) = offset {
        put(file, &format!("TZERO{number}"), zero, what)?;
        let comment = "data are not scaled";
        put(file, &format!("TSCAL{number}"), Value::Integer(1), comment)?;
    }
    Ok(())
}

// ---- columns ----

/// The column with this number, counted from 1.
pub fn column(file: &mut File, number: c_int) -> Done<&mut Column> {
    file.define()?;
    let index = usize::try_from(number).ok().and_then(|number| number.checked_sub(1));
    let column = index.and_then(|index| file.columns.get_mut(index));
    column.ok_or(Fail(status::BAD_COL_NUM))
}

/// What a column holds (`ffgtclll`).
pub fn format(file: &mut File, number: c_int) -> Done<Binary> {
    let is_ascii = file.layout.hdutype == ASCII_TBL;
    let column = column(file, number)?;
    if is_ascii {
        let format = formats::ascii(column.format())?;
        return Ok(Binary {
            code: format.code,
            repeat: 1,
            width: format.width,
        });
    }
    Ok(Binary {
        code: column.tdatatype,
        repeat: column.trepeat,
        width: column.twidth,
    })
}

/// The same, but with the smallest type that can hold the numbers when they are scaled (`ffeqtyll`).
pub fn scaled_format(file: &mut File, number: c_int) -> Done<Binary> {
    let mut format = format(file, number)?;
    let column = column(file, number)?;
    let (scale, zero) = (column.tscale, column.tzero);
    let (lowest, highest) = match format.code.abs() {
        _ if scale == 1.0 && zero == 0.0 => return Ok(format),
        TBYTE => (0.0, 255.0),
        TSHORT => (-32768.0, 32767.0),
        TLONG => (-2147483648.0, 2147483647.0),
        TLONGLONG => (-9223372036854775808.0, 9223372036854775807.0),
        _ => return Ok(format),
    };
    let ends = (zero + scale * lowest, zero + scale * highest);
    let (lowest, highest) = if scale >= 0.0 { ends } else { (ends.1, ends.0) };
    let is_whole = |number: f64| number as i64 as f64 == number;
    let has_offset = zero == 2147483648.0 || zero == 9223372036854775808.0;
    let code = if !has_offset && !(zero < 2147483648.0 && is_whole(zero) && is_whole(scale)) {
        match format.code.abs() {
            TBYTE | TSHORT => TFLOAT,
            _ => TDOUBLE,
        }
    } else if lowest == -128.0 && highest == 127.0 {
        TSBYTE
    } else if lowest >= -32768.0 && highest <= 32767.0 {
        TSHORT
    } else if lowest >= 0.0 && highest <= 65535.0 {
        TUSHORT
    } else if lowest >= -2147483648.0 && highest <= 2147483647.0 {
        TLONG
    } else if lowest >= 0.0 && highest < 4294967296.0 {
        TULONG
    } else if lowest >= -9223372036854775808.0 && highest <= 9223372036854775807.0 {
        TLONGLONG
    } else if lowest >= 0.0 && highest <= 18446744073709551616.0 {
        TULONGLONG
    } else {
        TDOUBLE
    };
    format.code = if format.code < 0 { -code } else { code };
    Ok(format)
}

/// Say what the numbers in a column mean, whatever its TSCAL and TZERO are (`fftscl`). The next change to the header
/// forgets that.
pub fn set_scale(file: &mut File, number: c_int, scale: f64, zero: f64) -> Done {
    if scale == 0.0 {
        return Err(Fail(status::ZERO_SCALE));
    } else if file.kind()? == IMAGE_HDU {
        return Err(Fail(status::NOT_TABLE));
    }
    let column = column(file, number)?;
    (column.tscale, column.tzero) = (scale, zero);
    Ok(())
}

// ---- rows ----

/// The number of rows (`ffgnrw`).
pub fn rows(file: &mut File) -> Done<i64> {
    file.define()?;
    if file.layout.hdutype == IMAGE_HDU {
        return Err(Fail(status::NOT_TABLE));
    }
    Ok(file.layout.numrows)
}

/// Where bytes of some rows are, and which row the last of them belongs to. The numbers of the first row and of its
/// first byte are counted from 1.
fn place(file: &File, row: i64, first: i64, count: usize) -> Done<(u64, i64)> {
    if row < 1 {
        return Err(Fail(status::BAD_ROW_NUM));
    } else if first < 1 {
        return Err(Fail(status::BAD_ELEM_NUM));
    }
    let layout = &file.layout;
    let place = || {
        let last = (first - 1).checked_add(count as i64 - 1)?;
        let last_row = last.checked_div(layout.rowlength)?.checked_add(row)?;
        let at = layout.rowlength.checked_mul(row - 1)?.checked_add(first - 1)?;
        let at = at.checked_add(layout.datastart)?;
        Some((u64::try_from(at).ok()?, last_row))
    };
    place().ok_or(Fail(status::BAD_ROW_NUM))
}

/// Read bytes of rows as they are (`ffgtbb`).
pub fn read_bytes(file: &mut File, row: i64, first: i64, out: &mut [u8]) -> Done {
    if out.is_empty() {
        return Ok(());
    }
    file.define()?;
    let (at, last_row) = place(file, row, first, out.len())?;
    if last_row > file.layout.numrows {
        return fail(status::BAD_ROW_NUM, "attempt to read past end of table (ffgtbb)");
    }
    file.read_at(at, out)
}

/// Write bytes of rows as they are (`ffptbb`). The table gets longer when they are behind its end.
pub fn write_bytes(file: &mut File, row: i64, first: i64, bytes: &[u8]) -> Done {
    if bytes.is_empty() {
        return Ok(());
    }
    file.define()?;
    let (at, last_row) = place(file, row, first, bytes.len())?;
    grow(file, last_row)?;
    file.write_at(at, bytes)
}

/// Give a table at least so many rows, because something is about to be written into the last of them.
pub fn grow(file: &mut File, rows: i64) -> Done {
    let more = rows.saturating_sub(file.layout.numrows);
    if more <= 0 {
        return Ok(());
    }
    if file.is_last && file.ends_with_rows() {
        let layout = &mut file.layout;
        // Nothing is in the way. The file gets longer when the rows are written.
        let bytes = more.checked_mul(layout.rowlength).ok_or(Fail(status::BAD_ROW_NUM))?;
        layout.numrows = rows;
        move_heap(file, bytes);
        return Ok(());
    }
    let last = file.layout.numrows;
    insert_rows(file, last, more).inspect_err(|_| push(format!("Failed to add space for {more} new rows in table.")))
}

/// Take back what [`grow`] has done to a table with nothing behind it, because the new rows could not be written.
pub fn shrink(file: &mut File, rows: i64) -> Done {
    let bytes = (file.layout.numrows - rows) * file.layout.rowlength;
    file.layout.numrows = rows;
    move_heap(file, -bytes);
    file.cut()
}

/// Insert rows behind the row number `after` (`ffirow`). Their bytes are 0, or blank in an ASCII table.
pub fn insert_rows(file: &mut File, after: i64, count: i64) -> Done {
    file.define()?;
    let layout = &file.layout;
    let (row, rows) = (layout.rowlength, layout.numrows);
    if layout.hdutype == IMAGE_HDU {
        let message = "Can only add rows to TABLE or BINTABLE extension (ffirow)";
        return fail(status::NOT_TABLE, message);
    } else if count < 0 {
        return Err(Fail(status::NEG_BYTES));
    } else if count == 0 {
        return Ok(());
    } else if after > rows {
        let message = "Insert position greater than the number of rows in the table (ffirow)";
        return fail(status::BAD_ROW_NUM, message);
    } else if after < 0 {
        return fail(status::BAD_ROW_NUM, "Insert position is less than 0 (ffirow)");
    }
    let new_rows = rows.checked_add(count).ok_or(Fail(status::BAD_ROW_NUM))?;
    get_ready(file)?;
    let (at, bytes) = (row * after, row.checked_mul(count).ok_or(Fail(status::BAD_ROW_NUM))?);
    let layout = &file.layout;
    let (start, end) = (layout.datastart, layout.heapstart.saturating_add(layout.heapsize));
    let missing = bytes.saturating_sub(whole_records(end) - end);
    file.insert_blocks(whole_records(missing.max(0)) / RECORD, Insert::Data)?;
    if bytes > 0 {
        file.shift(start.saturating_add(at), end.saturating_sub(at), bytes)?;
    }
    move_heap(file, bytes);
    set_rows(file, new_rows)?;
    // CFITSIO adds `count`, which is less when rows were written behind the end before. Then it believes that somebody
    // has changed NAXIS2, and leaves out the rows that come after these.
    file.layout.origrows = new_rows;
    Ok(())
}

/// Delete rows, of which the first one has the number `first`, and what they had in the heap (`ffdrow`).
pub fn delete_rows(file: &mut File, first: i64, count: i64) -> Done {
    remove_rows(file, first, count)?;
    if count > 0 { heap::compact(file, true) } else { Ok(()) }
}

/// The same without a change to the heap.
pub fn remove_rows(file: &mut File, first: i64, count: i64) -> Done {
    file.define()?;
    let layout = &file.layout;
    let (row, rows) = (layout.rowlength, layout.numrows);
    if layout.hdutype == IMAGE_HDU {
        let message = "Can only delete rows in TABLE or BINTABLE extension (ffdrow)";
        return fail(status::NOT_TABLE, message);
    } else if count < 0 {
        return Err(Fail(status::NEG_BYTES));
    } else if count == 0 {
        return Ok(());
    } else if first > rows {
        let message = "Delete position greater than the number of rows in the table (ffdrow)";
        return fail(status::BAD_ROW_NUM, message);
    } else if first < 1 {
        return fail(status::BAD_ROW_NUM, "Delete position is less than 1 (ffdrow)");
    } else if count > rows - first + 1 {
        let message = "No. of rows to delete exceeds size of table (ffdrow)";
        return fail(status::BAD_ROW_NUM, message);
    }
    // When the header has no value for it, the rows have no bytes, but they cannot go away.
    file.header.integer(b"NAXIS1")?;
    get_ready(file)?;
    let (at, bytes) = (row * (first + count - 1), row * count);
    let layout = &file.layout;
    let end = layout.heapstart.saturating_add(layout.heapsize);
    file.shift(layout.datastart.saturating_add(at), end.saturating_sub(at), -bytes)?;
    file.remove_blocks((whole_records(end) - end).saturating_add(bytes) / RECORD)?;
    move_heap(file, -bytes);
    set_rows(file, rows - count)?;
    file.layout.origrows -= count;
    Ok(())
}

/// Get a table ready for a change that moves its rows. Nothing moves if a part of it is missing in the file, or if its
/// heap does not come behind the rows. If THEAP leaves a gap between both, the heap moves up to the rows.
///
/// The FITS standard counts the gap in PCOUNT. CFITSIO takes all that PCOUNT counts for the heap behind the gap. So
/// with a gap, they do not agree where the heap ends and where the next HDU begins, and CFITSIO writes over it. Without
/// one, both mean the same.
fn get_ready(file: &mut File) -> Done {
    if file.is_cut_off {
        return fail(status::END_OF_FILE, "the file ends before the end of this table");
    }
    check_heap(file)?;
    // Nobody may have written the last rows of a new table yet. Then the file is still shorter.
    file.fill_up()?;
    let gap = file.layout.gap();
    if file.layout.hdutype != BINARY_TBL || gap <= 0 {
        return Ok(());
    }
    let (heap, size) = (file.layout.datastart + file.layout.heapstart, heap_size(file));
    if size == 0 && file.layout.heapsize > 0 {
        return fail(status::BAD_HEAP_PTR, "the heap of this table starts behind its end");
    }
    if size > 0 {
        file.shift(heap, size, -gap)?;
    }
    if size != file.layout.heapsize {
        file.layout.heapsize = size;
        file.change_size(b"PCOUNT", size)?;
    }
    file.remove_blocks((file.next_start() - whole_records(heap - gap + size)) / RECORD)?;
    move_heap(file, -gap);
    Ok(())
}

/// How many bytes the heap of a table has. With a gap before it, the file does not say whether PCOUNT counts the gap as
/// well. So these are all that can belong to the heap: no more than PCOUNT says, and none of the next HDU.
pub fn heap_size(file: &File) -> i64 {
    let layout = &file.layout;
    if layout.gap() <= 0 {
        return layout.heapsize;
    }
    let heap = layout.datastart.saturating_add(layout.heapstart);
    let end = file.next_start().min(file.size());
    layout.heapsize.min(end.saturating_sub(heap)).max(0)
}

/// The same for a change of the heap alone, which only needs it if there is a gap.
pub fn close_gap(file: &mut File) -> Done {
    file.define()?;
    if file.layout.gap() > 0 { get_ready(file) } else { Ok(()) }
}

/// Make sure that the heap comes behind the rows, and that both can be counted in bytes. A heap without a byte begins
/// there, whatever THEAP says, because programs that change the rows of such a table can forget that card.
pub fn check_heap(file: &mut File) -> Done {
    let rows = file.layout.rowlength.checked_mul(file.layout.numrows);
    let inside = rows.map_or(0, |rows| rows.saturating_sub(file.layout.heapstart));
    if file.layout.heapsize == 0 && inside > 0 {
        move_heap(file, inside);
    }
    let layout = &file.layout;
    if rows.is_none_or(|rows| rows > layout.heapstart) || layout.heapstart.checked_add(layout.datastart).is_none() {
        return fail(status::BAD_HEAP_PTR, "the heap of this table starts within its rows");
    }
    Ok(())
}

/// The heap starts so many bytes further back now. THEAP says that too, if it is there.
fn move_heap(file: &mut File, bytes: i64) {
    let start = file.layout.heapstart.saturating_add(bytes);
    file.layout.heapstart = start;
    let _ = file.change_heap(start);
}

/// Give the table so many rows, without a change to its data.
pub fn set_rows(file: &mut File, rows: i64) -> Done {
    file.layout.numrows = rows;
    file.change_size(b"NAXIS2", rows)
}

/// Delete a column (`ffdcol`). What it has in the heap stays there.
pub fn delete_column(file: &mut File, number: c_int, about: About) -> Done {
    file.define()?;
    if file.layout.hdutype == IMAGE_HDU {
        let message = "Can only delete column from TABLE or BINTABLE extension (ffdcol)";
        return fail(status::NOT_TABLE, message);
    }
    column(file, number)?;
    get_ready(file)?;
    let (at, width) = cells(file, number, about)?;
    let layout = &file.layout;
    let bytes = width * layout.numrows;
    let end = layout.heapstart.saturating_add(layout.heapsize);
    let blocks = (whole_records(end) - end).saturating_add(bytes) / RECORD;

    narrow_rows(file, at, width)?;
    let layout = &file.layout;
    if layout.heapsize > 0 {
        let heap = layout.datastart.saturating_add(layout.heapstart);
        file.shift(heap, layout.heapsize, -bytes)?;
    }
    file.remove_blocks(blocks)?;
    forget_column(file, number, about)
}

/// Where the cells of a column begin in the rows, and how many bytes of each row go away with it.
fn cells(file: &mut File, number: c_int, about: About) -> Done<(i64, i64)> {
    column(file, number)?;
    if about == About::All && file.layout.hdutype == ASCII_TBL {
        return Ok(fields(&file.columns, number as usize - 1, file.layout.rowlength));
    }
    let (mut at, mut width) = {
        let column = column(file, number)?;
        (column.tbcol, column.twidth)
    };
    let (index, layout) = (number as usize - 1, &file.layout);
    let next = file.columns.get(index + 1);
    if layout.hdutype != ASCII_TBL {
        width = next.map_or(layout.rowlength, |next| next.tbcol) - at;
    } else if let Some(next) = next {
        // The blank between two columns goes away with the first of them, or with the last one of the table.
        width += i64::from(next.tbcol.saturating_sub(at) > width);
    } else if let Some(last) = index.checked_sub(1).map(|index| &file.columns[index])
        && at.saturating_sub(last.tbcol) > last.twidth
    {
        (at, width) = (at - 1, width + 1);
    }
    if at < 0 || at.saturating_add(width) > layout.rowlength {
        return Err(Fail(status::BAD_ROW_WIDTH));
    }
    Ok((at, width))
}

/// The same for an ASCII table. Its columns can be in any order there, with or without a blank between them, and several
/// can have the same bytes, such as a date and its month. CFITSIO takes the next column for the neighbor. So it takes a
/// byte away from another column here and there.
fn fields(columns: &[Column], index: usize, row: i64) -> (i64, i64) {
    let end = |column: &Column| column.tbcol.saturating_add(column.twidth);
    let (start, behind) = (columns[index].tbcol, end(&columns[index]));
    // Whether another column has one of these bytes.
    let is_shared = |from: i64, to: i64| {
        let mut others = columns.iter().enumerate().filter(|&(other, _)| other != index);
        others.any(|(_, other)| other.tbcol < to && from < end(other))
    };
    if start < 0 || behind > row || is_shared(start, behind) {
        return (start.clamp(0, row), 0);
    }
    // The blank between two columns goes away with the first of them, or with the last one of the row.
    if columns.iter().any(|other| other.tbcol >= behind) {
        return (start, behind - start + i64::from(!is_shared(behind, behind + 1)));
    }
    if start > 0 && !is_shared(start - 1, start) {
        return (start - 1, behind - start + 1);
    }
    (start, behind - start)
}

/// Take a column out of the header, with everything that says so. This is the last step of [`delete_column`].
pub fn forget_column(file: &mut File, number: c_int, about: About) -> Done {
    let ((at, width), count) = (cells(file, number, about)?, file.columns.len());
    let row = file.layout.rowlength - width;
    move_heap(file, -width * file.layout.numrows);
    move_starts(file, at, width)?;
    file.change_size(b"TFIELDS", count as i64 - 1)?;
    file.change_size(b"NAXIS1", row)?;
    renumber(file, number as usize, count, about)?;
    file.redefine()
}

/// Remove `width` bytes from every row, `at` bytes behind its start (`ffcdel`).
fn narrow_rows(file: &mut File, at: i64, width: i64) -> Done {
    let (start, row, rows) = (file.layout.datastart, file.layout.rowlength, file.layout.numrows);
    let new = row - width;
    if width == 0 {
        return Ok(());
    }
    let at_once = CHUNK / row;
    let mut done = 0;
    if at_once == 0 {
        while done < rows {
            let (from, to) = (start + done * row, start + done * new);
            file.move_bytes(from, at, to - from)?;
            file.move_bytes(from + at + width, new - at, to - from - width)?;
            done += 1;
        }
        return Ok(());
    }
    let mut chunk = Vec::new();
    while done < rows {
        let count = (rows - done).min(at_once);
        chunk.resize((count * row) as usize, 0);
        file.read_at((start + done * row) as u64, &mut chunk)?;
        for index in 0..count {
            let (from, to) = ((index * row) as usize, (index * new) as usize);
            let (at, width, row) = (at as usize, width as usize, row as usize);
            chunk.copy_within(from..from + at, to);
            chunk.copy_within(from + at + width..from + row, to + at);
        }
        file.write_at((start + done * new) as u64, &chunk[..(count * new) as usize])?;
        done += count;
    }
    Ok(())
}

/// Columns of an ASCII table that start behind `at` start so many bytes further to the front now.
fn move_starts(file: &mut File, at: i64, bytes: i64) -> Done {
    if file.layout.hdutype != ASCII_TBL {
        return Ok(());
    }
    for number in 1..=file.columns.len() {
        let name = format!("TBCOL{number}").into_bytes();
        let start = file.header.integer(&name)?;
        if start > at {
            file.change_key(&name, Value::Integer(start.saturating_sub(bytes)), None)?;
        }
    }
    Ok(())
}

/// Which keywords are about a column, and go with it.
#[derive(Clone, Copy, PartialEq)]
pub enum About {
    /// Those that CFITSIO knows. The others stay where they are, and are then about the next column.
    Cfitsio,
    /// All of the standard, with the letter of another coordinate system behind the number, and those that VizieR and
    /// STILTS write. The same as `column_card` in `src/torchfits/fits_schema.py`.
    All,
}

/// Keywords that belong to a column and end with its number.
const NUMBERED: [&[u8]; 19] = [
    b"TBCOL", b"TFORM", b"TTYPE", b"TSCAL", b"TUNIT", b"TNULL", b"TZERO", b"TDISP", b"TLMIN", b"TLMAX", b"TDMIN",
    b"TDMAX", b"TCTYP", b"TCRPX", b"TCRVL", b"TCDLT", b"TCROT", b"TCUNI", b"TDIM",
];
/// Those that CFITSIO does not know.
const MORE: [&[u8]; 12] = [
    b"TCRDE", b"TCSYE", b"TCNAM", b"TCRD", b"TCSY", b"TCNA", b"TWCS", b"TRPOS", b"TRDIR", b"TCOMM", b"TUCD", b"TUTYP",
];
/// Behind the `T` of a list of events, or the number of an axis of the images in a column. They need a letter.
const SHORT: [&[u8]; 5] = [b"CTY", b"CUN", b"CRP", b"CRV", b"CDE"];
/// Behind the number of an axis of the images in a column.
const OF_IMAGES: [&[u8]; 9] = [
    b"CTYP", b"CUNI", b"CRPX", b"CRVL", b"CDLT", b"CROT", b"CNA", b"CRD", b"CSY",
];
/// Parameters of a projection, with their own number behind that of the column.
const PARAMETERS: [&[u8]; 4] = [b"PV", b"V", b"PS", b"S"];
/// About two columns, which are the axes of a plane.
const PAIRS: [&[u8]; 4] = [b"TPC", b"TP", b"TCD", b"TC"];

/// The frame, the times and the place of the observer. Other programs may have cards of these names for something else,
/// because they begin with neither a `T` nor the number of an axis. They are about a column that has axes of its own.
const FRAMES: [&[u8]; 22] = [
    b"LONP", b"LATP", b"WCAX", b"WCSN", b"RADE", b"EQUI", b"SPEC", b"SSYS", b"SOBS", b"SSRC", b"VSYS", b"ZSOU",
    b"VANG", b"RFRQ", b"RWAV", b"MJDOB", b"MJDA", b"DAVG", b"DOBS", b"OBSGX", b"OBSGY", b"OBSGZ",
];
/// What says that a column has axes, behind a `T` or the number of one.
const AXES: [&[u8]; 6] = [b"CTYP", b"CTY", b"CRVL", b"CRV", b"CRPX", b"CRP"];

/// The name of a card that is about a column.
struct Parts<'a> {
    root: &'a [u8],
    number: i64,
    /// The second column.
    other: Option<i64>,
    /// The number of a parameter, and a letter.
    rest: &'a [u8],
}

impl<'a> Parts<'a> {
    fn of(name: &'a [u8], about: About) -> Option<Self> {
        if name.len() > 8 {
            return None;
        }
        if about == About::Cfitsio {
            let root = NUMBERED.iter().find(|root| name.starts_with(root))?;
            let (root, number) = name.split_at(root.len());
            return Some(Self {
                root,
                number: cards::whole_long(number).ok()?,
                other: None,
                rest: &[],
            });
        }
        let letter = usize::from(name.last()?.is_ascii_uppercase());
        let (root, digits, rest) = split_number(name, letter)?;
        let number = |digits| cards::whole_long(digits).ok();
        if let Some(first) = root.strip_suffix(b"_") {
            let (root, column, _) = split_number(first, 0)?;
            let (other, rest) = match PAIRS.contains(&root) {
                true => (Some(number(digits)?), rest),
                false if digits.len() < 3 && PARAMETERS.contains(&split_axis(root)?.1) => (None, &name[first.len()..]),
                false => return None,
            };
            return Some(Self {
                root,
                number: number(column)?,
                other,
                rest,
            });
        }
        let is_known = NUMBERED.iter().chain(&MORE).any(|known| *known == root)
            || split_axis(root).is_some_and(|(axis, kind)| match axis {
                b"T" => letter == 1 && SHORT.contains(&kind),
                [_, b'1'..=b'9'] if matches!(kind, b"PC" | b"CD") => true,
                _ => OF_IMAGES.contains(&kind) || letter == 1 && SHORT.contains(&kind),
            });
        is_known.then_some(Self {
            root,
            number: number(digits)?,
            other: None,
            rest,
        })
    }

    /// The same for a card about the frame of a column, which is one of those `with_axes`.
    fn of_frame(name: &'a [u8], with_axes: &[i64]) -> Option<Self> {
        let letter = usize::from(name.last()?.is_ascii_uppercase());
        let (root, digits, rest) = split_number(name, letter).filter(|_| name.len() <= 8)?;
        let number = cards::whole_long(digits).ok()?;
        (FRAMES.contains(&root) && with_axes.contains(&number)).then_some(Self {
            root,
            number,
            other: None,
            rest,
        })
    }

    /// Whether it says that its column has axes.
    fn is_about_axes(&self) -> bool {
        self.other.is_none() && split_axis(self.root).is_some_and(|(_, kind)| AXES.contains(&kind))
    }

    /// Its name without the column `gone`, or none if it is about this one. The last column has the number `last`.
    fn without(&self, gone: i64, last: i64) -> Option<Vec<u8>> {
        let new = |number: i64| (number != gone).then_some(number - i64::from((gone..=last).contains(&number)));
        let mut name = [self.root, new(self.number)?.to_string().as_bytes()].concat();
        if let Some(other) = self.other {
            name.extend(format!("_{}", new(other)?).bytes());
        }
        name.extend(self.rest);
        Some(name)
    }
}

/// What stands before the one to three digits in front of the last `rest` bytes, these digits, and the rest.
fn split_number(name: &[u8], rest: usize) -> Option<(&[u8], &[u8], &[u8])> {
    let (body, rest) = name.split_at(name.len() - rest);
    let digits = body.iter().rev().take_while(|byte| byte.is_ascii_digit()).count();
    let (root, number) = body.split_at(body.len() - digits);
    (1..=3).contains(&digits).then_some((root, number, rest))
}

/// `T`, or the number of an axis, and what is behind it.
fn split_axis(root: &[u8]) -> Option<(&[u8], &[u8])> {
    let digits = root.iter().take_while(|byte| byte.is_ascii_digit()).count();
    match root.first()? {
        b'T' => Some(root.split_at(1)),
        b'1'..=b'9' if digits <= 2 => Some(root.split_at(digits)),
        _ => None,
    }
}

/// Remove the keywords of the column `gone`. Those of the columns behind it, of which the last one has the number
/// `last`, get a number that is one less (`ffkshf`).
fn renumber(file: &mut File, gone: usize, last: usize, about: About) -> Done {
    let with_axes: Vec<i64> = match about {
        About::Cfitsio => Vec::new(),
        _ => {
            let parts = file
                .cards()
                .iter()
                .filter_map(|card| Parts::of(header::name(card), about));
            parts.filter(Parts::is_about_axes).map(|parts| parts.number).collect()
        }
    };
    // The first 8 cards are those that every table begins with.
    let mut at = 8;
    while let Some(card) = file.cards().get(at) {
        let name = header::name(card);
        let parts = Parts::of(name, about).or_else(|| Parts::of_frame(name, &with_axes));
        let Some(parts) = parts else {
            at += 1;
            continue;
        };
        let Some(new_name) = parts.without(gone as i64, last as i64) else {
            let value = cards::parse(cards::text(card)).map_or(Vec::new(), |(value, _)| value);
            file.remove(at)?;
            // CFITSIO leaves the cards CONTINUE of a long text. Then they belong to the card before.
            file.remove_rest(&value, true)?;
            continue;
        };
        if new_name != name {
            // The name is not always the first of a card, because of HIERARCH, and some have their `=` right behind it.
            let mut new = *card;
            let at_name = card.windows(name.len()).position(|part| part == name).unwrap_or(0);
            let place = &mut new[at_name..][..name.len()];
            place.fill(b' ');
            place[..new_name.len()].copy_from_slice(&new_name);
            file.replace(at, &new)?;
        }
        at += 1;
    }
    Ok(())
}
