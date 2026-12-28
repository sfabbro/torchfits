//! Arrays of variable length: their descriptors in the rows of a table, and the heap behind the rows, which holds them.

use std::ffi::c_int;

use crate::errors::{Done, Fail, fail, push};
use crate::file::{File, Insert};
use crate::formats::{TBIT, TCOMPLEX};
use crate::keys::Value;
use crate::status;
use crate::structure::{BINARY_TBL, Column, RECORD};
use crate::tables;

/// Bytes that are read or written at once.
const CHUNK: usize = 1 << 18;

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
    /// written back.
    fn each(
        &self,
        file: &mut File,
        first: i64,
        count: i64,
        writes: bool,
        mut work: impl FnMut(&mut [u8]) -> Done,
    ) -> Done {
        let size = self.size() as i64;
        let at_once = (CHUNK as i64 / self.row.max(1)).max(1);
        let mut chunk = Vec::new();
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
            file.read_at(at, &mut chunk)?;
            for bytes in chunk.chunks_mut(self.row.max(1) as usize) {
                work(bytes)?;
            }
            if writes {
                file.write_at(at, &chunk)?;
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
    found.each(file, first, count, false, |bytes| {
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

/// Remove from the heap what no row points to (`ffcmph`). Then it holds the arrays of one column after the other.
///
/// A row can point to a place outside of the heap. If this `is_strict`, that is an error, as in CFITSIO, even if the
/// array has no element. Otherwise it only means that the heap stays as it is, and arrays without elements can be
/// anywhere.
pub fn compact(file: &mut File, is_strict: bool) -> Done {
    file.redefine()?;
    let size = file.layout.heapsize;
    if file.layout.hdutype != BINARY_TBL || size == 0 {
        return Ok(());
    }

    // Where each array is, as its first byte and its size.
    let mut arrays = Vec::new();
    let mut columns = Vec::new();
    let mut is_valid = true;
    for (index, column) in file.columns.clone().iter().enumerate() {
        if column.tdatatype >= 0 || column.trepeat < 1 {
            continue;
        }
        let found = Descriptors::new(file, column)?;
        let mut row = 0;
        found.each(file, 1, found.rows, false, |stored| {
            row += 1;
            let Descriptor { length, offset } = found.unpack(stored);
            match bytes(column.tdatatype, length) {
                Some(0) if !is_strict => arrays.push((0, 0)),
                Some(length) if offset >= 0 && offset.checked_add(length).is_some_and(|end| end <= size) => {
                    arrays.push((offset, length));
                }
                _ => {
                    is_valid = false;
                    if is_strict {
                        let column = index + 1;
                        push(format!(
                            "Descriptor in row {row}, column {column} has invalid heap address"
                        ));
                    }
                }
            }
            Ok(())
        })?;
        columns.push(found);
    }
    if !is_valid {
        return if is_strict {
            Err(Fail(status::BAD_HEAP_PTR))
        } else {
            Ok(())
        };
    }
    // Arrays that share bytes would need more room when each of them gets its own.
    let new_size = arrays
        .iter()
        .try_fold(0i64, |sum, (_, length)| sum.checked_add(*length));
    let Some(new_size) = new_size.filter(|&new| new <= size && !is_dense(&arrays, size)) else {
        return Ok(());
    };

    let start = file.layout.datastart + file.layout.heapstart;
    let mut old = vec![0; size as usize];
    file.read_at(start as u64, &mut old)?;
    let mut new = Vec::with_capacity(new_size as usize);
    for &(offset, length) in &arrays {
        new.extend_from_slice(&old[offset as usize..][..length as usize]);
    }
    drop(old);
    file.write_at(start as u64, &new)?;

    let mut offset = 0;
    let mut lengths = arrays.iter().map(|(_, length)| length);
    for found in columns {
        found.each(file, 1, found.rows, true, |stored| {
            let length = found.unpack(stored).length;
            found.pack(Descriptor { length, offset }, stored)?;
            offset += lengths.next().unwrap_or(&0);
            Ok(())
        })?;
    }

    let blocks = (file.next_start() - start - new_size) / RECORD;
    file.remove_blocks(blocks)?;
    file.layout.heapsize = new_size;
    file.header.next = 1;
    if file.header.integer(b"PCOUNT")? != new_size {
        file.change_key(b"PCOUNT", Value::Integer(new_size), None)?;
    }
    file.redefine()
}

/// Whether the arrays fill the heap without a gap, and none of them shares a byte with another one.
fn is_dense(arrays: &[(i64, i64)], size: i64) -> bool {
    let mut sorted: Vec<_> = arrays.iter().filter(|(_, length)| *length > 0).collect();
    sorted.sort_unstable();
    let end = sorted
        .iter()
        .try_fold(0, |end, (offset, length)| (*offset == end).then_some(end + length));
    end == Some(size)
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
