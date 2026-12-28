//! Writing values into the columns of a table: numbers, truth values, bits and texts. torchfits reads them on its own.
//!
//! Rows and elements are counted from 1, as in C. When there are more elements than a cell has left, the next ones are
//! those of the next row. Only an array of variable length ends with its row.

use std::ffi::c_int;
use std::ops::Range;

use crate::errors::{Done, Fail, fail, fail_line, push, push_line};
use crate::file::File;
use crate::formats::{
    self, TBIT, TBYTE, TCOMPLEX, TDOUBLE, TFLOAT, TLOGICAL, TLONG, TLONGLONG, TSBYTE, TSHORT, TSTRING, TULONG, TUSHORT,
};
use crate::heap;
use crate::numbers::{self, Meaning, NO_BLANK, Number};
use crate::status;
use crate::structure::{ASCII_NULL_UNDEFINED, ASCII_TBL, Column, RECORD, c_text};
use crate::tables;

/// Bytes that are written at once.
const WINDOW: i64 = 1 << 18;
/// No text has a field that is longer.
const LONGEST_FIELD: i64 = 1 << 30;

/// Elements of a column that come one after the other, and where they are in the file.
#[derive(Clone, Copy, Debug)]
struct Run {
    /// The type in the file. Complex numbers are pairs of others, and bits are bytes here.
    code: i32,
    /// The first cell in the file, and how far the next one is behind it.
    cell: i64,
    row: i64,
    /// Elements of a cell, and the one to begin with, counted from 0.
    repeat: i64,
    first: i64,
    /// Bytes of an element.
    size: i64,
}

impl Run {
    /// Let `work` write `count` elements, in pieces. It gets some bytes, the distance between two elements in them, and
    /// which of the elements they are. When it `changes_bits`, it finds the old bytes there, and otherwise anything.
    fn each(
        &self,
        file: &mut File,
        count: usize,
        changes_bits: bool,
        mut work: impl FnMut(&mut [u8], usize, Range<usize>) -> Done,
    ) -> Done {
        let Run { size, row, .. } = *self;
        if size < 1 {
            return Err(Fail(status::BAD_ELEM_NUM));
        }
        // When nothing else is in the rows, all cells together are like a single one.
        let is_solid = self.repeat.checked_mul(size) == Some(row);
        let repeat = if is_solid { i64::MAX } else { self.repeat };
        // Longer rows are not written as a whole. An array in the heap has none.
        let rows_at_once = if (1..=RECORD).contains(&row) { WINDOW / row } else { 1 };
        let most = (WINDOW / size).max(1);

        let count = count as i64;
        let mut bytes = Vec::new();
        let mut done = 0;
        while done < count {
            let (rows, within) = ((self.first + done) / repeat, (self.first + done) % repeat);
            let at = self.cell + rows * row + within * size;
            let mut now = rows_at_once
                .saturating_mul(repeat)
                .saturating_sub(within)
                .min(count - done);
            if rows_at_once == 1 || is_solid {
                now = now.min(most);
            }
            let is_vector = rows_at_once == 1 || is_solid || repeat > 1;
            let last = within + now - 1;
            let length = last / repeat * row + last % repeat * size + size - within * size;
            bytes.resize(length as usize, 0);
            // Bytes that lie between the elements are written back as they were.
            if changes_bits || now * size != length {
                read_old(file, at, &mut bytes)?;
            }
            let elements = |from: i64, to: i64| (done + from) as usize..(done + to) as usize;
            if !is_vector {
                work(&mut bytes, row as usize, elements(0, now))?;
            } else {
                let mut from = 0;
                while from < now {
                    let (rows, here) = ((within + from) / repeat, (within + from) % repeat);
                    let to = now.min(from + repeat - here);
                    let start = rows * row + (here - within) * size;
                    let end = start + (to - from) * size;
                    work(
                        &mut bytes[start as usize..end as usize],
                        size as usize,
                        elements(from, to),
                    )?;
                    from = to;
                }
            }
            file.write_at(at as u64, &bytes)?;
            done += now;
        }
        Ok(())
    }
}

/// Read bytes that are about to change. What the file does not have yet is filled up.
fn read_old(file: &mut File, at: i64, out: &mut [u8]) -> Done {
    let there = file.size().saturating_sub(at).clamp(0, out.len() as i64);
    let fill = file.fill();
    let (old, new) = out.split_at_mut(there as usize);
    new.fill(fill);
    if old.is_empty() {
        Ok(())
    } else {
        file.read_at(at as u64, old)
    }
}

/// The column with this number, after a look at the other numbers, in the order of CFITSIO (`ffgcprll`).
fn check(file: &mut File, number: c_int, row: i64, first: i64) -> Done<Column> {
    file.define()?;
    if row < 1 {
        let message = format!("Starting row number is less than 1: {row}");
        return fail_line(status::BAD_ROW_NUM, message);
    } else if file.layout.hdutype != ASCII_TBL && first < 1 {
        let message = format!("Starting element number less than 1: {first}");
        return fail_line(status::BAD_ELEM_NUM, message);
    }
    tables::column(file, number).cloned().inspect_err(|_| {
        push(format!("Specified column number is out of range: {number}"));
        push(format!("  There are {} columns in this table.", file.columns.len()));
    })
}

/// The elements of a column, without a place yet. As bytes, the text in a binary table is a vector of them.
fn elements(file: &File, column: &Column, first: i64, as_bytes: bool) -> Run {
    let is_ascii = file.layout.hdutype == ASCII_TBL;
    let mut run = Run {
        code: column.tdatatype.abs(),
        cell: 0,
        row: file.layout.rowlength,
        repeat: column.trepeat,
        // A cell of an ASCII table has only one.
        first: if is_ascii { 0 } else { first - 1 },
        size: column.twidth,
    };
    match run.code {
        TBIT => {
            (run.code, run.repeat) = (TBYTE, run.repeat.saturating_add(7) / 8);
        }
        // The offset for unsigned numbers of 16 bits means signed ones in the file, as torchfits reads them.
        TUSHORT if column.tscale == 1.0 && column.tzero == 32768.0 => run.code = TSHORT,
        TSTRING if as_bytes && !is_ascii => (run.code, run.size) = (TBYTE, 1),
        TSTRING if column.tdatatype < 0 => run.size = 1,
        TSTRING if !is_ascii => run.repeat = run.repeat.checked_div(run.size).unwrap_or(0),
        TCOMPLEX.. => {
            // From 83 to 42, and from 163 to 82.
            run.code = (run.code + 1) / 2;
            (run.repeat, run.size) = (run.repeat.saturating_mul(2), run.size / 2);
        }
        _ => {}
    }
    run
}

/// Where the first cell is, and in which row the last element. Then all of them can be counted in bytes.
fn locate(file: &File, column: &Column, run: &mut Run, row: i64, count: i64) -> Done<i64> {
    if run.first >= run.repeat {
        let (first, most) = (run.first + 1, run.repeat);
        let message = format!("First element to write is too large: {first}; max allowed value is {most}");
        return fail_line(status::BAD_ELEM_NUM, message);
    }
    let place = || {
        let last = run.first.checked_add(count)?.checked_sub(1)?;
        let last_row = (last / run.repeat).checked_add(row)?;
        let end = last_row.checked_mul(run.row)?.checked_add(file.layout.datastart)?;
        end.checked_add(RECORD)?;
        let cell = file.layout.datastart + (row - 1) * run.row;
        let is_inside = column.tbcol >= 0 && run.repeat.checked_mul(run.size)? <= run.row - column.tbcol;
        is_inside.then(|| (cell + column.tbcol, last_row))
    };
    let Some((cell, last_row)) = place() else {
        return fail(status::BAD_ROW_NUM, "these elements cannot be in a file");
    };
    if run.size > LONGEST_FIELD {
        return fail(status::COL_TOO_WIDE, "ASCII string column is too wide");
    }
    run.cell = cell;
    Ok(last_row)
}

/// Find elements of an array of variable length, and how many of `count` there are. The first one has to be there.
fn find(file: &mut File, column: &Column, number: c_int, mut run: Run, row: i64, count: i64) -> Done<(Run, i64)> {
    let rows = file.layout.numrows;
    if row > rows {
        push("Attempt to read past end of table");
        let message = format!("  Table has {rows} rows and tried to read row {row}.");
        return fail_line(status::BAD_ROW_NUM, message);
    }
    let mut found = heap::Descriptor::default();
    heap::descriptors(file, number, row, 1, |descriptor| found = descriptor)?;
    run.repeat = match column.tdatatype.abs() {
        TCOMPLEX.. => found.length.saturating_mul(2),
        TBIT => found.length.saturating_add(7) / 8,
        _ => found.length,
    };
    if run.first >= run.repeat {
        let (first, most) = (run.first + 1, run.repeat);
        push_line(format!(
            "Starting element to read in variable length column is too large: {first}"
        ));
        return fail_line(
            status::BAD_ELEM_NUM,
            format!("  This row only contains {most} elements"),
        );
    }
    // CFITSIO goes on somewhere behind the array, and overwrites what is there.
    let count = count.min(run.repeat - run.first);
    let start = file.layout.datastart.saturating_add(file.layout.heapstart);
    let cell = start.saturating_add(found.offset);
    let end = (run.first + count)
        .checked_mul(run.size)
        .and_then(|bytes| cell.checked_add(bytes));
    if cell < 0 || end.is_none() {
        return Err(Fail(status::NEG_FILE_POS));
    }
    (run.cell, run.row) = (cell, 0);
    Ok((run, count))
}

/// Find a place for elements that are written. The table gets longer when they are behind its end, and an array of
/// variable length gets a place in the heap, for these elements and those before them.
fn find_room(file: &mut File, column: &Column, mut run: Run, row: i64, count: i64) -> Done<Run> {
    if column.tdatatype > 0 {
        let last_row = locate(file, column, &mut run, row, count)?;
        if count > 0 {
            tables::grow(file, last_row)?;
        }
        return Ok(run);
    }
    let total = run.first.checked_add(count);
    let Some((total, size)) = total.and_then(|total| Some((total, total.checked_mul(run.size)?))) else {
        return Err(Fail(status::BAD_ELEM_NUM));
    };
    let length = match column.tdatatype.abs() {
        TCOMPLEX.. => total / 2,
        TBIT => total.saturating_mul(8),
        _ => total,
    };
    (run.cell, run.row, run.repeat) = (heap::place(file, column, row, length, size)?, 0, total.max(1));
    Ok(run)
}

fn meaning(column: &Column, run: &Run) -> Meaning {
    // The bytes of a text are not scaled.
    if column.tdatatype.abs() == TSTRING && run.code == TBYTE {
        return Meaning { scale: 1.0, zero: 0.0 };
    }
    Meaning {
        scale: column.tscale,
        zero: column.tzero,
    }
}

/// A blank field of an ASCII table means a missing number, unless TNULL says something else.
fn blanks(column: &Column) -> &'static [u8] {
    &[b' '; 17][..column.twidth.clamp(0, 17) as usize]
}

fn wrong_type(file: &File, column: &Column, number: c_int) -> Done {
    let message = format!("Cannot write numbers to column {number} which has format ");
    push_line([message.as_bytes(), column.format()].concat());
    Err(Fail(if file.layout.hdutype == ASCII_TBL {
        status::BAD_ATABLE_FORMAT
    } else {
        status::BAD_BTABLE_FORMAT
    }))
}

// ---- numbers ----

/// Write numbers, or the bytes of a text (`ffpcl`).
pub fn write<T: Number>(file: &mut File, number: c_int, row: i64, first: i64, values: &[T]) -> Done {
    let column = check(file, number, row, first)?;
    let run = elements(file, &column, first, size_of::<T>() == 1);
    let print = formats::print(column.format()).filter(|_| file.layout.hdutype == ASCII_TBL);
    if run.code == TLOGICAL || (run.code == TSTRING && print.is_none()) {
        return wrong_type(file, &column, number);
    }
    let run = find_room(file, &column, run, row, values.len() as i64)?;
    let mut overflow = false;
    if let (TSTRING, Some(print)) = (run.code, print) {
        let (meaning, width) = (meaning(&column, &run), run.size as usize);
        run.each(file, values.len(), false, |bytes, stride, range| {
            overflow |= numbers::write_text(&values[range], print, meaning, width, bytes, stride);
            Ok(())
        })?;
    } else {
        let meaning = meaning(&column, &run);
        run.each(file, values.len(), false, |bytes, stride, range| {
            overflow |= numbers::write(run.code, &values[range], meaning, bytes, stride)?;
            Ok(())
        })?;
    }
    numbers::check(overflow)
}

/// Write numbers, of which those that are equal to `missing` are missing (`ffpcn`).
pub fn write_with_missing<T: Number>(
    file: &mut File,
    number: c_int,
    row: i64,
    first: i64,
    values: &[T],
    missing: T,
) -> Done {
    let column = check(file, number, row, first)?;
    let is_variable = column.tdatatype < 0;
    if is_variable {
        // The heap needs a place for all of them first. Those that are missing need not fit into its type.
        match write(file, number, row, first, values) {
            Err(Fail(status::NUM_OVERFLOW)) => {}
            done => done?,
        }
    }
    let is_missing = |value: &T| *value == missing;
    write_parts(
        file,
        number,
        row,
        first,
        values,
        is_missing,
        |file, row, first, part| {
            if is_variable {
                Ok(())
            } else {
                write(file, number, row, first, part)
            }
        },
    )
}

/// Write texts, of which those that are equal to `missing` are missing (`ffpcns`).
pub fn write_texts_with_missing(
    file: &mut File,
    number: c_int,
    row: i64,
    first: i64,
    texts: &[&[u8]],
    missing: &[u8],
) -> Done {
    let is_missing = |text: &&[u8]| *text == missing;
    write_parts(file, number, row, first, texts, is_missing, |file, row, first, part| {
        write_texts(file, number, row, first, part)
    })
}

/// Mark the elements that are missing, and let `write` do its work for the runs of others between them.
fn write_parts<T>(
    file: &mut File,
    number: c_int,
    mut row: i64,
    mut first: i64,
    values: &[T],
    is_missing: impl Fn(&T) -> bool,
    write: impl Fn(&mut File, i64, i64, &[T]) -> Done,
) -> Done {
    file.define()?;
    if file.layout.hdutype == ASCII_TBL {
        // A cell has only one element. Other functions take the first one of the row, whatever `first` is. This one
        // goes on to later rows, as CFITSIO does.
        (row, first) = (row.saturating_add(first).saturating_sub(1), 1);
    }
    let column = check(file, number, row, first)?;
    let run = elements(file, &column, first, false);
    let mut overflow = false;
    let mut done = 0;
    for part in values.chunk_by(|a, b| is_missing(a) == is_missing(b)) {
        let (mut row, mut first) = (row, run.first.saturating_add(done as i64));
        if column.tdatatype > 0 && run.repeat > 0 {
            (row, first) = (row.saturating_add(first / run.repeat), first % run.repeat);
        }
        if is_missing(&part[0]) {
            write_missing_parts(file, number, row, first + 1, part.len() as i64)?;
        } else {
            match write(file, row, first + 1, part) {
                Err(Fail(status::NUM_OVERFLOW)) => overflow = true,
                done => done?,
            }
        }
        done += part.len();
    }
    // The message is there already.
    if overflow {
        Err(Fail(status::NUM_OVERFLOW))
    } else {
        Ok(())
    }
}

/// Mark elements as missing (`ffpclu`). In an array of variable length, this ends with the last one that is there.
pub fn write_missing(file: &mut File, number: c_int, row: i64, first: i64, count: i64) -> Done {
    if count < 0 {
        let message = format!("Tried to read or write less than 0 elements: {count}");
        return fail_line(status::NEG_BYTES, message);
    }
    let parts = heap::parts(tables::format(file, number)?.code);
    let first = first.saturating_sub(1).saturating_mul(parts).saturating_add(1);
    write_missing_parts(file, number, row, first, count.saturating_mul(parts))
}

/// The same, with both parts of a complex number on their own.
fn write_missing_parts(file: &mut File, number: c_int, row: i64, first: i64, mut count: i64) -> Done {
    let column = check(file, number, row, first)?;
    let is_ascii = file.layout.hdutype == ASCII_TBL;
    let mut run = elements(file, &column, first, false);
    // As in CFITSIO, the table gets longer before we know that nothing stands for a missing value.
    if column.tdatatype < 0 {
        (run, count) = find(file, &column, number, run, row, count)?;
    } else {
        run = find_room(file, &column, run, row, count)?;
    }
    let text = c_text(&column.strnull);
    let mut field = Vec::new();
    let missing: &[u8] = match run.code {
        TSTRING if text.first() == Some(&ASCII_NULL_UNDEFINED) => {
            let message = "Null value string for ASCII table column is not defined (FTPCLU).";
            return fail(status::NO_NULL, message);
        }
        TSTRING if is_ascii => {
            field.extend_from_slice(if text.is_empty() { blanks(&column) } else { text });
            &field
        }
        // A binary table has no text for it. An empty one ends with its first byte.
        TSTRING => b"\0",
        TBYTE | TSBYTE | TSHORT | TUSHORT | TLONG | TULONG | TLONGLONG if column.tnull == NO_BLANK => {
            let message = "Null value for integer table column is not defined (FTPCLU).";
            return fail(status::NO_NULL, message);
        }
        TBYTE | TSBYTE | TSHORT | TUSHORT | TLONG | TULONG | TLONGLONG => {
            field.extend_from_slice(&column.tnull.to_be_bytes()[8 - run.size as usize..]);
            &field
        }
        TFLOAT | TDOUBLE => &[0xff; 8],
        _ => &[0; 8],
    };
    let size = run.size as usize;
    let missing = &missing[..missing.len().min(size)];
    run.each(file, count as usize, false, |bytes, stride, _| {
        for bytes in bytes.chunks_mut(stride) {
            let (text, blanks) = bytes[..size].split_at_mut(missing.len());
            text.copy_from_slice(missing);
            blanks.fill(b' ');
        }
        Ok(())
    })
}

// ---- truth values and bits ----

/// Write truth values (`ffpcll`), of which those that are equal to `missing` are missing.
pub fn write_logicals(
    file: &mut File,
    number: c_int,
    row: i64,
    first: i64,
    values: &[u8],
    missing: Option<u8>,
) -> Done {
    let column = check(file, number, row, first)?;
    let run = elements(file, &column, first, false);
    if run.code != TLOGICAL {
        return Err(Fail(status::NOT_LOGICAL_COL));
    }
    let run = find_room(file, &column, run, row, values.len() as i64)?;
    run.each(file, values.len(), false, |bytes, stride, range| {
        for (stored, &value) in bytes.iter_mut().step_by(stride).zip(&values[range]) {
            *stored = match value {
                _ if Some(value) == missing => 0,
                0 => b'F',
                _ => b'T',
            };
        }
        Ok(())
    })
}

/// Write bits (`ffpclx`). The other ones in the same bytes stay.
pub fn write_bits(file: &mut File, number: c_int, row: i64, first: i64, bits: &[u8]) -> Done {
    let skipped = first.saturating_sub(1).rem_euclid(8) as usize;
    let count = (skipped + bits.len()).div_ceil(8);
    let first_byte = first.saturating_sub(1).div_euclid(8) + 1;
    let column = check(file, number, row, first_byte)?;
    if column.tdatatype.abs() > TBYTE {
        return Err(Fail(status::NOT_LOGICAL_COL));
    }
    let run = elements(file, &column, first_byte, false);
    let run = find_room(file, &column, run, row, count as i64)?;
    if column.tdatatype == -TBIT {
        // The descriptor counts bits, and not whole bytes.
        heap::set_length(
            file,
            &column,
            row,
            first.saturating_sub(1).saturating_add(bits.len() as i64),
        )?;
    }
    run.each(file, count, true, |bytes, stride, range| {
        for (index, byte) in range.zip(bytes.iter_mut().step_by(stride)) {
            let start = (index * 8).max(skipped);
            let end = (index * 8 + 8).min(skipped + bits.len());
            for bit in start..end {
                let mask = 0x80 >> (bit % 8);
                *byte = if bits[bit - skipped] != 0 {
                    *byte | mask
                } else {
                    *byte & !mask
                };
            }
        }
        Ok(())
    })
}

// ---- texts ----

/// Write texts, cut or filled up with blanks (`ffpcls`). In a column of variable length, only the first one counts.
pub fn write_texts(file: &mut File, number: c_int, row: i64, first: i64, texts: &[&[u8]]) -> Done {
    let column = check(file, number, row, first)?;
    if column.tdatatype.abs() != TSTRING {
        return Err(Fail(status::NOT_ASCII_COL));
    }
    if column.tdatatype < 0 {
        let Some(&text) = texts.first() else {
            return Ok(());
        };
        // C has a 0 at the end of an empty text, and that is what it writes.
        let text = if text.is_empty() { b"\0" } else { text };
        let run = elements(file, &column, 1, false);
        let run = find_room(file, &column, run, row, text.len() as i64)?;
        return file.write_at(run.cell as u64, text);
    }
    let run = elements(file, &column, first, false);
    let run = find_room(file, &column, run, row, texts.len() as i64)?;
    let size = run.size as usize;
    run.each(file, texts.len(), false, |bytes, stride, range| {
        for (field, text) in bytes.chunks_mut(stride).zip(&texts[range]) {
            let (start, blanks) = field[..size].split_at_mut(text.len().min(size));
            start.copy_from_slice(&text[..start.len()]);
            blanks.fill(b' ');
        }
        Ok(())
    })
}
