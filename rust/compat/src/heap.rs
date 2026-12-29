//! Arrays of variable length: their descriptors in the rows of a table, and the heap behind the rows, which holds them.

use std::ffi::c_int;
use std::mem;
use std::ops::Range;

use crate::errors::{Done, Fail, fail, push};
use crate::file::{File, Insert};
use crate::formats::{TBIT, TCOMPLEX};
use crate::status;
use crate::structure::{BINARY_TBL, Column, RECORD};
use crate::tables;

/// Bytes that are read or written at once.
const CHUNK: usize = 1 << 18;
/// So many when a large part of the heap moves.
const LONG_CHUNK: i64 = 4 << 20;
/// So many parts of the heap move at once at most.
const PARTS: usize = 1 << 16;

/// What a row says about its array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Descriptor {
    /// How many elements it has. Those of a column of bits are bits.
    pub length: i64,
    /// Where it starts in the heap.
    pub offset: i64,
}

/// The descriptors of a column.
#[derive(Clone, Copy)]
struct Descriptors {
    /// Of the first row.
    start: i64,
    row: i64,
    rows: i64,
    /// Whether they consist of numbers with 4 bytes, and not 8.
    is_short: bool,
}

impl Descriptors {
    /// The most bytes that are read at once.
    const ROOM: usize = CHUNK + 16;

    fn new(file: &File, column: &Column) -> Done<Descriptors> {
        if column.tdatatype >= 0 {
            return Err(Fail(status::NOT_VARI_LEN));
        } else if column.trepeat < 1 {
            return fail(status::BAD_ELEM_NUM, "this column has no room for descriptors");
        }
        let letter = column.format().iter().find(|c| !c.is_ascii_digit());
        let layout = &file.layout;
        let start = layout.datastart.checked_add(column.tbcol);
        let end = layout.rowlength.checked_mul(layout.numrows);
        if start.zip(end).and_then(|(start, end)| start.checked_add(end)).is_none() {
            return Err(Fail(status::BAD_ROW_NUM));
        }
        Ok(Descriptors {
            start: layout.datastart + column.tbcol,
            row: layout.rowlength,
            rows: layout.numrows,
            is_short: letter == Some(&b'P'),
        })
    }

    fn size(&self) -> usize {
        if self.is_short { 8 } else { 16 }
    }

    fn unpack(&self, bytes: &[u8]) -> Descriptor {
        let (length, offset) = bytes[..self.size()].split_at(self.size() / 2);
        let number = |bytes: &[u8]| bytes.iter().fold(0u64, |number, &byte| number << 8 | u64::from(byte)) as i64;
        Descriptor {
            length: number(length),
            offset: number(offset),
        }
    }

    fn pack(self, descriptor: Descriptor, bytes: &mut [u8]) -> Done {
        let Descriptor { length, offset } = descriptor;
        let range = if self.is_short {
            0..=i64::from(u32::MAX)
        } else {
            0..=i64::MAX
        };
        if !range.contains(&length) || !range.contains(&offset) {
            let message = "P variable length column descriptor is out of range";
            return fail(status::NUM_OVERFLOW, message);
        }
        let half = self.size() / 2;
        bytes[..half].copy_from_slice(&length.to_be_bytes()[8 - half..]);
        bytes[half..2 * half].copy_from_slice(&offset.to_be_bytes()[8 - half..]);
        Ok(())
    }

    fn read(&self, file: &mut File, row: i64) -> Done<Descriptor> {
        let mut bytes = [0; 16];
        file.read_at((self.start + (row - 1) * self.row) as u64, &mut bytes[..self.size()])?;
        Ok(self.unpack(&bytes))
    }

    fn write(&self, file: &mut File, row: i64, descriptor: Descriptor) -> Done {
        let mut bytes = [0; 16];
        self.pack(descriptor, &mut bytes)?;
        file.write_at((self.start + (row - 1) * self.row) as u64, &bytes[..self.size()])
    }

    /// Let `work` see the bytes of `count` descriptors from the row number `first` on. When it says so, they are
    /// written back. `chunk` is where they are meanwhile, which takes no more than [`Descriptors::ROOM`].
    fn each(
        &self,
        file: &mut File,
        first: i64,
        count: i64,
        writes: bool,
        chunk: &mut Vec<u8>,
        mut work: impl FnMut(&mut [u8]) -> Done,
    ) -> Done {
        let size = self.size() as i64;
        let at_once = (CHUNK as i64 / self.row.max(1)).max(1);
        let mut done = 0;
        while done < count {
            // Long rows are not read as a whole.
            let rows = if self.row <= RECORD {
                at_once.min(count - done)
            } else {
                1
            };
            let at = (self.start + (first - 1 + done) * self.row) as u64;
            chunk.resize(((rows - 1) * self.row + size) as usize, 0);
            file.read_at(at, chunk)?;
            for bytes in chunk.chunks_mut(self.row.max(1) as usize) {
                work(bytes)?;
            }
            if writes {
                file.write_at(at, chunk)?;
            }
            done += rows;
        }
        Ok(())
    }
}

/// Read the descriptors of some rows (`ffgdessll`).
pub fn descriptors(file: &mut File, number: c_int, first: i64, count: i64, mut take: impl FnMut(Descriptor)) -> Done {
    let column = tables::column(file, number)?.clone();
    let found = Descriptors::new(file, &column)?;
    if count <= 0 {
        return Ok(());
    } else if first < 1 || count > found.rows - first + 1 {
        return Err(Fail(status::BAD_ROW_NUM));
    }
    found.each(file, first, count, false, &mut Vec::new(), |bytes| {
        take(found.unpack(bytes));
        Ok(())
    })
}

/// Bytes of an array, or nothing if there cannot be so many.
pub fn bytes(code: i32, length: i64) -> Option<i64> {
    match -code {
        _ if length < 0 => None,
        TBIT => Some(length / 8 + i64::from(length % 8 > 0)),
        code => length.checked_mul((code / 10).into()),
    }
}

/// Find a place in the heap for an array of so many bytes, and write the descriptor that says so. An array that was
/// there before leaves its place to one that is not longer.
pub fn place(file: &mut File, column: &Column, row: i64, length: i64, size: i64) -> Done<i64> {
    tables::check_heap(file)?;
    tables::close_gap(file)?;
    if row <= file.layout.numrows {
        let found = Descriptors::new(file, column)?;
        if let Ok(Descriptor { length: old, offset }) = found.read(file, row)
            && let Some(old) = bytes(column.tdatatype, old)
            && old >= size
            && offset >= 0
            && offset.checked_add(old).is_some_and(|end| end <= file.layout.heapsize)
            && let Some(at) = (file.layout.datastart + file.layout.heapstart).checked_add(offset)
        {
            found.write(file, row, Descriptor { length, offset })?;
            return Ok(at);
        }
    } else {
        let more = row - file.layout.numrows;
        tables::insert_rows(file, file.layout.numrows, more)
            .inspect_err(|_| push(format!("Failed to add space for {more} new rows in table.")))?;
    }
    let found = Descriptors::new(file, column)?;
    let offset = file.layout.heapsize;
    let start = file.layout.datastart.checked_add(file.layout.heapstart);
    let at = start.and_then(|start| start.checked_add(offset));
    let (Some(at), Some(end)) = (at, at.and_then(|at| at.checked_add(size))) else {
        return Err(Fail(status::BAD_HEAP_PTR));
    };
    // The row keeps its old array if there is no room for the new one.
    make_room(file, end)?;
    found.write(file, row, Descriptor { length, offset })?;
    file.layout.heapsize += size;
    Ok(at)
}

/// Let the heap go on up to this place in the file. What follows moves out of the way.
fn make_room(file: &mut File, end: i64) -> Done {
    let next = file.next_start();
    if file.is_last {
        return file.take_room_ahead(end);
    } else if end <= next {
        return Ok(());
    }
    let blocks = (end - 1 - next) / RECORD + 1;
    file.insert_blocks(blocks, Insert::Data).inspect_err(|_| {
        push(format!(
            "Failed to extend the size of the variable length heap by {blocks} blocks."
        ));
    })
}

/// Remove from the heap what no row points to (`ffcmph`).
///
/// If this `is_strict`, everything is as in CFITSIO: the heap holds the arrays of one column after the other then, each
/// row with an own one, and it is an error if a row points to a place outside of the heap, even if the array has no
/// element.
///
/// Otherwise the arrays keep their order, rows that share bytes go on with that, and only what has a gap before it moves.
/// Arrays without elements can be anywhere. All of the heap stays as it is, gaps included, if a row points to a place
/// outside of it, or if there is no memory for the places of the arrays.
///
/// The rows still have the old places while the arrays move, so nothing that can fail for want of memory may come after
/// the first move.
pub fn compact(file: &mut File, is_strict: bool) -> Done {
    file.redefine()?;
    let size = file.layout.heapsize;
    if file.layout.hdutype != BINARY_TBL || size == 0 {
        return Ok(());
    }
    let mut columns = Vec::new();
    for (index, column) in file.columns.iter().enumerate() {
        if column.tdatatype < 0 && column.trepeat >= 1 {
            columns.push((index + 1, column.tdatatype, Descriptors::new(file, column)?));
        }
    }
    let count = columns.iter().map(|(.., found)| found.rows.max(0) as usize).sum();
    let (mut arrays, mut chunk) = match (room(count), room(Descriptors::ROOM.max(LONG_CHUNK as usize))) {
        (Ok(arrays), Ok(chunk)) => (arrays, chunk),
        _ if !is_strict => return Ok(()),
        (Err(fail), _) | (_, Err(fail)) => return Err(fail),
    };

    // Where each array is, as its first byte and its size.
    let mut is_valid = true;
    for (column, code, found) in &columns {
        let mut row = 0;
        found.each(file, 1, found.rows, false, &mut chunk, |stored| {
            row += 1;
            let Descriptor { length, offset } = found.unpack(stored);
            match bytes(*code, length) {
                Some(0) if !is_strict => arrays.push((0, 0)),
                Some(length) if offset >= 0 && offset.checked_add(length).is_some_and(|end| end <= size) => {
                    arrays.push((offset, length));
                }
                _ => {
                    is_valid = false;
                    if is_strict {
                        push(format!(
                            "Descriptor in row {row}, column {column} has invalid heap address"
                        ));
                    }
                }
            }
            Ok(())
        })?;
    }
    if !is_valid {
        return if is_strict {
            Err(Fail(status::BAD_HEAP_PTR))
        } else {
            Ok(())
        };
    }

    let start = file.layout.datastart + file.layout.heapstart;
    let new_size = if is_strict {
        line_up(file, start, size, &mut arrays)?
    } else {
        close_gaps(file, start, size, &mut arrays, &mut chunk)?
    };
    let Some(new_size) = new_size else {
        return Ok(());
    };
    let mut arrays = arrays.into_iter();
    for (.., found) in columns {
        found.each(file, 1, found.rows, true, &mut chunk, |stored| {
            let (length, (offset, _)) = (found.unpack(stored).length, arrays.next().unwrap_or_default());
            found.pack(Descriptor { length, offset }, stored)
        })?;
    }

    let blocks = (file.next_start() - start - new_size) / RECORD;
    file.remove_blocks(blocks)?;
    file.layout.heapsize = new_size;
    file.header.next = 1;
    if file.header.integer(b"PCOUNT")? != new_size {
        file.change_size(b"PCOUNT", new_size)?;
    }
    file.redefine()
}

/// Room for so many things, or an error and not the end of the program.
fn room<T>(count: usize) -> Done<Vec<T>> {
    let mut room = Vec::new();
    let taken = room.try_reserve_exact(count);
    taken.map_or(Err(Fail(status::MEMORY_ALLOCATION)), |()| Ok(room))
}

/// The numbers of the arrays that have elements, as these follow each other in the heap.
fn in_order(arrays: &[(i64, i64)]) -> Done<Vec<usize>> {
    let mut order = room(arrays.len())?;
    order.extend((0..arrays.len()).filter(|&i| arrays[i].1 > 0));
    order.sort_unstable_by_key(|&i| arrays[i]);
    Ok(order)
}

/// Put these arrays, each with its place and its size, one after the other into the heap. Each has its new place
/// afterwards, and the heap a new size. There is none if the heap stays as it is. All of it is in memory for that.
fn line_up(file: &mut File, start: i64, size: i64, arrays: &mut [(i64, i64)]) -> Done<Option<i64>> {
    // Arrays that share bytes would need more room when each of them gets its own.
    let mut lengths = arrays.iter().map(|(_, length)| *length);
    let new_size = lengths.try_fold(0i64, |sum, length| sum.checked_add(length));
    let Some(new_size) = new_size.filter(|&new| new <= size) else {
        return Ok(None);
    };
    if new_size == size {
        let order = in_order(arrays)?;
        let end = |i: usize| arrays[i].0 + arrays[i].1;
        if order.windows(2).all(|pair| end(pair[0]) <= arrays[pair[1]].0) {
            return Ok(None); // there is no gap
        }
    }
    let (mut old, mut new) = (room(size as usize)?, room(new_size as usize)?);
    old.resize(size as usize, 0);
    file.read_at(start as u64, &mut old)?;
    for (place, length) in arrays {
        let offset = mem::replace(place, new.len() as i64);
        new.extend_from_slice(&old[offset as usize..][..*length as usize]);
    }
    file.write_at(start as u64, &new)?;
    Ok(Some(new_size))
}

/// Close the gaps between arrays, and say the same as [`line_up`]. What has no gap in it moves as a whole, always to the
/// front, so what is written never covers what nobody has read yet.
fn close_gaps(
    file: &mut File,
    start: i64,
    size: i64,
    arrays: &mut [(i64, i64)],
    chunk: &mut Vec<u8>,
) -> Done<Option<i64>> {
    let (Ok(order), Ok(parts)) = (in_order(arrays), room(PARTS)) else {
        return Ok(None);
    };
    let mut moves = Moves {
        file,
        start,
        done: 0,
        parts,
        chunk,
    };
    // A part of the heap without a gap, and where it begins afterwards.
    let (mut part, mut place) = (0..0, 0);
    for i in order {
        let (offset, length) = arrays[i];
        if offset > part.end {
            place += part.end - part.start;
            moves.add(mem::replace(&mut part, offset..offset))?;
        }
        part.end = part.end.max(offset + length);
        arrays[i].0 = place + (offset - part.start);
    }
    place += part.end - part.start;
    moves.add(part)?;
    moves.go()?;
    Ok((place < size).then_some(place))
}

/// Parts of the heap that move to its front, one behind the other.
struct Moves<'a> {
    file: &'a mut File,
    /// Where the heap begins in the file.
    start: i64,
    /// Up to here the heap is as it will be.
    done: i64,
    /// What moves next, all of it from one chunk of the heap.
    parts: Vec<Range<i64>>,
    chunk: &'a mut Vec<u8>,
}

impl Moves<'_> {
    /// The next one of these parts.
    fn add(&mut self, mut part: Range<i64>) -> Done {
        if self.parts.is_empty() && part.start == self.done {
            self.done = part.end; // it is there already
            return Ok(());
        }
        while !part.is_empty() {
            let limit = self.parts.first().map_or(part.start, |first| first.start) + LONG_CHUNK;
            if part.start >= limit || self.parts.len() == PARTS {
                self.go()?;
                continue;
            }
            let end = part.end.min(limit);
            self.parts.push(part.start..end);
            part.start = end;
        }
        Ok(())
    }

    /// Move those that are waiting.
    fn go(&mut self) -> Done {
        let (Some(first), Some(last)) = (self.parts.first(), self.parts.last()) else {
            return Ok(());
        };
        let first = first.start;
        self.chunk.resize((last.end - first) as usize, 0);
        self.file.read_at((self.start + first) as u64, self.chunk)?;
        let mut size = 0;
        for part in self.parts.drain(..) {
            self.chunk
                .copy_within((part.start - first) as usize..(part.end - first) as usize, size);
            size += (part.end - part.start) as usize;
        }
        self.file
            .write_at((self.start + self.done) as u64, &self.chunk[..size])?;
        self.done += size as i64;
        Ok(())
    }
}

/// How many numbers an element of a column consists of.
pub fn parts(code: i32) -> i64 {
    if code.abs() >= TCOMPLEX { 2 } else { 1 }
}

/// Change the length in a descriptor that [`place`] has written.
pub fn set_length(file: &mut File, column: &Column, row: i64, length: i64) -> Done {
    let found = Descriptors::new(file, column)?;
    let Descriptor { offset, .. } = found.read(file, row)?;
    found.write(file, row, Descriptor { length, offset })
}
