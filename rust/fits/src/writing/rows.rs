//! Rows of tables: new ones, other values for old ones, and those that go away.
//!
//! Rows behind the last one of a file change no byte that it had, except for the header, which comes last. So a program
//! that is stopped leaves the old table. If the table has arrays of different lengths, or if something follows it,
//! other bytes have to move for new rows. Whoever is stopped in the middle of that leaves a damaged file, unless the
//! change [`At::is_atomic`].

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::Range;

use bolide_base::{Error, Result};
use torchfits_compat::errors::{Done, Fail};
use torchfits_compat::file::{File, Insert};
use torchfits_compat::keys::Value;
use torchfits_compat::storage::Pieces;
use torchfits_compat::structure::{ASCII_TBL, BINARY_TBL, Column, IMAGE_HDU, RECORD, find_column, whole_records};
use torchfits_compat::{errors, heap, status, tables};

use super::cards;
use super::columns::{Arrays, How, Payload, Put, Ready, Target};
use super::sums::{Moves, What};
use super::tables::{check_name, same_name};
use super::{At, Edit, failed};
use crate::about;
use crate::checksums::Sum;

/// The largest number in a descriptor of 8 bytes, which has two of them.
pub const MOST_SHORT: u64 = 0x7FFF_FFFF;

/// So many bytes of rows get all of their columns before the next ones do, because they stay in the nearest cache.
const NEAR: usize = 24 << 10;

/// Values for some columns of some rows.
pub struct Batch<'a> {
    /// The values of each column, under its name.
    pub columns: Vec<(String, Payload<'a>)>,
    /// How many rows they are for.
    pub rows: usize,
    /// The columns whose values are what the file has.
    pub stored: Stored,
}

/// The columns whose values are what the file has, whatever TSCAL and TZERO say.
#[derive(Clone, Debug)]
pub enum Stored {
    /// All of them.
    All,
    /// The ones with these names.
    Those(Vec<String>),
}

/// How a change is made.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// How many threads may work on it.
    pub threads: usize,
    /// The heap can have so many bytes before its descriptors get 16 bytes.
    pub most_heap: u64,
    /// Whether the descriptors may get longer, for which every row has to move.
    pub may_widen: bool,
}

/// Which rows are written.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rows {
    /// Counted from 0.
    pub first: usize,
    pub count: usize,
    /// Whether nothing is in them yet.
    pub are_new: bool,
}

/// The names that readers give to the columns.
pub fn names(columns: &[Column]) -> Vec<String> {
    let name = |column: &Column| String::from_utf8_lossy(column.name()).into_owned();
    about::complete(columns.iter().map(name).collect())
}

/// The index of a column: the one that readers call so, or else the one that CFITSIO finds, for which `a` is `A`.
fn find(file: &File, names: &[String], name: &str) -> Option<usize> {
    if let Some(index) = names.iter().position(|other| other == name) {
        return Some(index);
    }
    match find_column(&file.columns, name.as_bytes(), false) {
        (number @ 1.., Ok(())) => Some(number as usize - 1),
        _ => {
            errors::clear();
            None
        }
    }
}

/// Whether a column has descriptors of 8 bytes. One of the format 0PJ has none.
fn is_short(column: &Column) -> bool {
    column.tdatatype < 0 && column.trepeat > 0 && !column.format().contains(&b'Q')
}

/// Everything about a change of rows that is known before the first byte of the file changes.
struct Plan<'a> {
    rows: Rows,
    ready: Vec<Ready<'a>>,
    /// So many bytes does the heap have then.
    heap: u64,
    /// Whether all descriptors get longer.
    is_wider: bool,
    /// Whether the rows come behind everything that the file has.
    is_behind_all: bool,
}

/// Write a batch of rows, for which nobody has made room yet if they are new. It is false, and nothing has changed,
/// when the descriptors have to get longer first and that is not allowed.
fn write(file: &mut Edit, batch: Batch<'_>, rows: Rows, way: Way, what: &str) -> Result<bool> {
    let Some(plan) = plan(file, batch, rows, way, what)? else {
        return Ok(false);
    };
    carry_out(file, plan, way.threads, what)?;
    Ok(true)
}

/// Find out everything that is wrong with a batch, and take room on the disk for all of it if other bytes have to move.
/// It is None when the descriptors have to get longer and that is not allowed.
fn plan<'a>(file: &mut Edit, batch: Batch<'a>, rows: Rows, way: Way, what: &str) -> Result<Option<Plan<'a>>> {
    let mut ready = prepare(file, batch, rows.count, what)?;
    let cannot = |fail| failed(format_args!("Failed to write rows of a FITS table ({what})"), fail);
    let heap = place_arrays(file, &mut ready, rows).map_err(cannot)?;
    let is_wider = arrays(&mut ready).any(|column| {
        let mut counts = column.lists.counts();
        !column.is_long && (heap > way.most_heap || counts.any(|count| count as u64 > way.most_heap))
    });
    if is_wider && !way.may_widen {
        return Ok(None);
    }
    let has_arrays = arrays(&mut ready).next().is_some();
    let is_behind = rows.are_new && rows.first as i64 >= file.layout.numrows;
    let is_behind_all = is_behind && !has_arrays && is_last_without_heap(file);
    make_ready(file, rows, heap, is_wider, is_behind_all).map_err(cannot)?;
    Ok(Some(Plan {
        rows,
        ready,
        heap,
        is_wider,
        is_behind_all,
    }))
}

/// Change the file as planned.
fn carry_out(file: &mut File, plan: Plan<'_>, threads: usize, what: &str) -> Result<()> {
    let Plan {
        rows, mut ready, heap, ..
    } = plan;
    if plan.is_wider || arrays(&mut ready).next().is_some() {
        // Where rows move, this happens anyway.
        tables::close_gap(file).map_err(|fail| failed("Failed to close the gap before the heap of a table", fail))?;
    }
    if plan.is_wider {
        widen(file).map_err(|fail| failed("Failed to make room for long arrays", fail))?;
        ready.iter_mut().for_each(|column| column.follow(&file.columns));
    }
    if rows.count == 0 {
        return Ok(());
    }
    if rows.are_new {
        let (first, count) = (rows.first as i64, rows.count as i64);
        let done = if plan.is_behind_all {
            tables::grow(file, first.saturating_add(count))
        } else {
            tables::insert_rows(file, first, count)
        };
        done.map_err(|fail| failed(format_args!("Failed to write rows of a FITS table ({what})"), fail))?;
    }
    put(file, ready, rows, heap, None, threads, what)
}

/// Bring what the caller has into the form that the columns need.
fn prepare<'a>(file: &mut File, batch: Batch<'a>, rows: usize, what: &str) -> Result<Vec<Ready<'a>>> {
    let names = names(&file.columns);
    let mut columns = BTreeMap::new();
    for (name, payload) in batch.columns {
        let index = find(file, &names, &name);
        let index = index.ok_or_else(|| Error::Internal(format!("Column not found for {what}: {name}")))?;
        if columns.insert(index, (name, payload)).is_some() {
            return Err(Error::Argument(format!(
                "{what}: a column has two names here: {}",
                names[index]
            )));
        }
    }
    let mut ready = Vec::new();
    for (index, (name, payload)) in columns {
        let is_stored = match &batch.stored {
            Stored::All => true,
            Stored::Those(stored) => stored.contains(&name),
        };
        let target = Target {
            index,
            name: &name,
            is_stored,
            what,
        };
        ready.push(target.prepare(file, payload, rows)?);
    }
    Ok(ready)
}

fn arrays<'r, 'a>(ready: &'r mut [Ready<'a>]) -> impl Iterator<Item = &'r mut Arrays<'a>> {
    ready.iter_mut().filter_map(|column| match column {
        Ready::Arrays(arrays) => Some(arrays),
        Ready::Cells(_) => None,
    })
}

/// Whether new rows behind the last one change nothing that the file has.
fn is_last_without_heap(file: &File) -> bool {
    file.is_last && file.ends_with_rows()
}

/// Take room on the disk for everything that comes, unless it only makes the file longer.
fn make_ready(file: &mut Edit, rows: Rows, heap: u64, is_wider: bool, is_behind_all: bool) -> Done {
    file.free_fill()?;
    if is_behind_all && !file.lacks_sum() {
        return Ok(());
    }
    let layout = &file.layout;
    let new_rows = if rows.are_new { rows.count as i64 } else { 0 };
    let wider = if is_wider {
        8 * file.columns.iter().filter(|column| is_short(column)).count() as i64
    } else {
        0
    };
    let size = || {
        let row = layout.rowlength.checked_add(wider)?;
        let rows = row.checked_mul(layout.numrows.checked_add(new_rows)?)?;
        let gap = layout.heapstart - layout.rowlength.checked_mul(layout.numrows)?;
        let data = rows.checked_add(gap)?.checked_add(i64::try_from(heap).ok()?)?;
        let behind = (file.size() - file.next_start()).max(0);
        whole_records(layout.datastart.checked_add(data)?).checked_add(behind)
    };
    let size = size().ok_or(Fail(status::BAD_ROW_NUM))?;
    file.take_room(size)
}

/// Write columns that are ready into rows that the table has. `heap` is what [`place_arrays`] has told, and `sum` gets
/// what is written.
pub(super) fn put(
    file: &mut File,
    ready: Vec<Ready<'_>>,
    rows: Rows,
    heap: u64,
    sum: Option<&Sum>,
    threads: usize,
    what: &str,
) -> Result<()> {
    let (mut cells, mut arrays) = (Vec::new(), Vec::new());
    for column in ready {
        match column {
            Ready::Cells(put) => cells.push(put),
            Ready::Arrays(column) => arrays.push(column),
        }
    }
    let work = || {
        // Arrays come first, so that no row ever points to something that is not there.
        if !arrays.is_empty() {
            let is_longer = heap > file.layout.heapsize as u64;
            cells.extend(put_arrays(file, arrays, heap, sum, threads)?);
            if is_longer && !rows.are_new {
                // The header has to know them as well, before a row points to them that was there already.
                file.redefine()?;
                file.settle()?;
            }
        }
        put_cells(file, &cells, rows, sum, threads)
    };
    work().map_err(|fail| failed(format_args!("Failed to write rows of a FITS table ({what})"), fail))
}

fn put_cells(file: &mut File, cells: &[Put<'_>], rows: Rows, sum: Option<&Sum>, threads: usize) -> Done {
    let row = file.layout.rowlength.max(0) as usize;
    let Some(begin) = cells.iter().map(|put| put.start).min().filter(|_| row > 0) else {
        return Ok(());
    };
    let end = cells.iter().map(|put| put.start + put.size).max().unwrap_or(row);
    // In an ASCII table, several columns can have the same bytes, and others none.
    let is_ascii = file.layout.hdutype == ASCII_TBL;
    let is_whole = !is_ascii && cells.iter().map(|put| put.size).sum::<usize>() == row;
    let keeps = !is_whole && !rows.are_new;
    // Nothing outside of the cells has to be read when the rest of the rows stays.
    let (skipped, end) = if keeps { (begin, end) } else { (0, row) };
    let length = (rows.count - 1) * row + end - skipped;
    let at = file.layout.datastart as u64 + (rows.first * row + skipped) as u64;
    let blank = if is_ascii { b' ' } else { 0 };
    let pieces = Pieces {
        unit: row,
        keeps,
        threads,
    };
    let at_once = (NEAR / row).max(1);
    file.put_pieces(at, length, pieces, |from, out| {
        if !is_whole && !keeps {
            out.fill(blank);
        }
        let mut room = Vec::new();
        let count = out.len().div_ceil(row);
        for first in (0..count).step_by(at_once) {
            for put in cells {
                let rows = at_once.min(count - first);
                put.write(
                    from / row + first,
                    rows,
                    &mut out[first * row..],
                    row,
                    skipped,
                    &mut room,
                );
            }
        }
        if let Some(sum) = sum {
            sum.add(from, out);
        }
    })
}

/// Find a place in the heap for each array, and tell how many bytes the heap has then. An array takes the place of the
/// one that its row had, if that is not shorter, and if no other row has a byte of it. All others come behind the end.
pub(super) fn place_arrays(file: &mut File, ready: &mut [Ready<'_>], rows: Rows) -> Done<u64> {
    // If there is a gap before the heap, this is what is left when that is closed.
    let mut end = tables::heap_size(file).max(0) as u64;
    let mut columns: Vec<_> = arrays(ready).collect();
    if columns.is_empty() {
        return Ok(end);
    }
    tables::check_heap(file)?;
    let old = if rows.are_new {
        Vec::new()
    } else {
        old_places(file, &columns, rows)?
    };
    for (index, column) in columns.iter_mut().enumerate() {
        column.places = Vec::with_capacity(rows.count);
        for (row, count) in column.lists.counts().enumerate() {
            let mut place = old.get(index).and_then(|old| old[row]);
            let place = *place.get_or_insert(end);
            if place == end {
                let bytes = column.bytes(count as u64);
                end = end.checked_add(bytes).ok_or(Fail(status::BAD_HEAP_PTR))?;
            }
            column.places.push((count as u64, place));
        }
    }
    Ok(end)
}

/// Where the arrays begin that the rows have now, for each column, as far as the new ones can take their places.
fn old_places(file: &mut File, columns: &[&mut Arrays<'_>], rows: Rows) -> Done<Vec<Vec<Option<u64>>>> {
    let size = tables::heap_size(file).max(0) as u64;
    let mut found = Vec::new();
    for (index, column) in columns.iter().enumerate() {
        let mut wanted = column
            .lists
            .counts()
            .map(|count| column.bytes(count as u64))
            .enumerate();
        let (first, count) = (rows.first as i64 + 1, rows.count as i64);
        heap::descriptors(file, column.index as i32 + 1, first, count, |old| {
            if let (Some((row, wanted)), Some(place)) = (wanted.next(), place_of(column.code, old))
                && (1..=place.end - place.start).contains(&wanted)
                && place.end <= size
            {
                found.push((place, index, row));
            }
        })?;
    }
    found.sort_unstable_by_key(|(place, ..)| (place.start, place.end));
    let (mut alone, mut end) = (Vec::with_capacity(found.len()), 0);
    for found in found {
        let place = found.0.clone();
        if place.start >= end {
            alone.push(found);
        } else {
            alone.pop_if(|(last, ..)| last.end > place.start);
        }
        end = end.max(place.end);
    }

    // These have no byte in common. So each array of the table covers some that follow each other, and at the first one
    // of them, there is one more owner than before it.
    let mut more = vec![0i64; alone.len() + 1];
    let all = file.columns.iter().map(|column| (column.tdatatype, column.trepeat));
    let codes: Vec<_> = (1..).zip(all).collect();
    // The format 0PJ makes a column without descriptors.
    let with_arrays = |&(_, (code, repeat)): &(i32, (i32, i64))| code < 0 && repeat > 0;
    for (number, (code, _)) in codes
        .into_iter()
        .filter(|column| with_arrays(column) && !alone.is_empty())
    {
        heap::descriptors(file, number, 1, file.layout.numrows, |array| {
            if let Some(place) = place_of(code, array) {
                more[alone.partition_point(|(other, ..)| other.end <= place.start)] += 1;
                more[alone.partition_point(|(other, ..)| other.start < place.end)] -= 1;
            }
        })?;
    }
    let mut places = vec![vec![None; rows.count]; columns.len()];
    let mut owners = 0;
    for ((place, column, row), more) in alone.into_iter().zip(more) {
        owners += more;
        if owners == 1 {
            places[column][row] = Some(place.start);
        }
    }
    Ok(places)
}

/// The bytes of the heap that belong to an array, if it has any.
fn place_of(code: i32, array: heap::Descriptor) -> Option<Range<u64>> {
    let (length, start) = (heap::bytes(code, array.length)?, u64::try_from(array.offset).ok()?);
    (length > 0).then(|| start..start.saturating_add(length as u64))
}

/// Write arrays to their places in the heap, which has so many bytes then. What is left to write are the cells that say
/// where they are.
fn put_arrays<'a>(
    file: &mut File,
    columns: Vec<Arrays<'_>>,
    size: u64,
    sum: Option<&Sum>,
    threads: usize,
) -> Done<Vec<Put<'a>>> {
    let start = file.layout.datastart + file.layout.heapstart;
    let end = i64::try_from(size)
        .ok()
        .and_then(|size| size.checked_add(start))
        .ok_or(Fail(status::BAD_HEAP_PTR))?;
    if !file.is_last && end > file.next_start() {
        file.insert_blocks((end - 1 - file.next_start()) / RECORD + 1, Insert::Data)?;
    }
    file.layout.heapsize = size as i64;
    let heap = file.layout.heapstart as usize;

    let mut cells = Vec::new();
    for column in columns {
        let mut first = 0;
        let end = |&(count, offset): &(u64, u64)| offset + column.bytes(count);
        // Arrays that lie side by side are written together.
        for run in column.places.chunk_by(|a, b| end(a) == b.1) {
            let begins = run[0].1;
            let length = end(&run[run.len() - 1]) - begins;
            let pieces = Pieces {
                unit: column.unit(),
                keeps: false,
                threads,
            };
            file.put_pieces(start as u64 + begins, length as usize, pieces, |from, out| {
                let at = begins + from as u64;
                let (mut row, mut done) = (run.partition_point(|place| end(place) <= at), 0);
                while done < out.len() {
                    let skipped = (at + done as u64 - run[row].1) as usize;
                    done += column.write(first + row, skipped, &mut out[done..]);
                    row += 1;
                }
                if let Some(sum) = sum {
                    sum.add(heap + (begins as usize) + from, out);
                }
            })?;
            first += run.len();
        }
        cells.push(Put {
            index: column.index,
            start: column.start,
            size: if column.is_long { 16 } else { 8 },
            how: How::Places {
                places: column.places,
                is_long: column.is_long,
            },
            missing: Default::default(),
        });
    }
    Ok(cells)
}

/// Make all descriptors of a table 16 bytes long. The rows get longer, and the heap moves with them.
fn widen(file: &mut File) -> Done {
    // The header has to know all rows and the whole heap, because the layout is read from it again in the end.
    file.redefine()?;
    if file.layout.hdutype != BINARY_TBL {
        return Err(Fail(status::NOT_TABLE));
    }
    let row = file.layout.rowlength;
    // Each cell with its first byte, and whether it is a descriptor that gets longer.
    let starts: Vec<_> = file
        .columns
        .iter()
        .map(|column| (column.tbcol, is_short(column)))
        .collect();
    let ends = starts.iter().skip(1).map(|&(start, _)| start).chain([row]);
    let cells: Vec<_> = starts
        .iter()
        .zip(ends)
        .map(|(&(start, wide), end)| (start as usize..end as usize, wide))
        .collect();
    if cells.iter().any(|(cell, wide)| *wide && cell.len() != 8) {
        return Err(Fail(status::BAD_TFORM));
    }
    let numbers: Vec<_> = (1..)
        .zip(&cells)
        .filter(|(_, (_, wide))| *wide)
        .map(|(number, _): (i32, _)| number)
        .collect();
    let (rows, new_row) = (file.layout.numrows, row + 8 * numbers.len() as i64);
    let more = (new_row - row) * rows;
    if more > 0 {
        let layout = &file.layout;
        let end = layout.heapstart + layout.heapsize;
        let free = (end + RECORD - 1) / RECORD * RECORD - end;
        let missing = (more - free).max(0);
        file.insert_blocks((missing + RECORD - 1) / RECORD, Insert::Data)?;
        let (start, heap, size) = (file.layout.datastart, file.layout.heapstart, file.layout.heapsize);
        if size > 0 {
            file.shift(start + heap, size, more)?;
        }
        file.layout.heapstart += more;
        if file.find("THEAP", 0).is_some() {
            file.header.next = 0;
            file.change_key(b"THEAP", Value::Integer(heap + more), None)?;
        }
        // From the last row to the first one, so that no row is overwritten before it was read.
        let at_once = ((4 << 20) / new_row).max(1);
        let mut last = rows;
        while last > 0 {
            let first = (last - at_once).max(0);
            let mut old = vec![0; ((last - first) * row) as usize];
            file.read_at((start + first * row) as u64, &mut old)?;
            let mut new = Vec::with_capacity(((last - first) * new_row) as usize);
            for old in old.chunks_exact(row as usize) {
                for (cell, wide) in &cells {
                    let cell = &old[cell.clone()];
                    if *wide {
                        for half in cell.as_chunks::<4>().0 {
                            new.extend_from_slice(&[0; 4]);
                            new.extend_from_slice(half);
                        }
                    } else {
                        new.extend_from_slice(cell);
                    }
                }
            }
            file.write_at((start + first * new_row) as u64, &new)?;
            last = first;
        }
    }
    for number in numbers {
        let name = format!("TFORM{number}").into_bytes();
        file.header.next = 0;
        let format = file.header.text(&name)?;
        let long: Vec<_> = format
            .iter()
            .map(|&c| if c.eq_ignore_ascii_case(&b'P') { b'Q' } else { c })
            .collect();
        file.header.next = 0;
        file.change_key(&name, Value::Text(&long), None)?;
    }
    file.header.next = 0;
    file.change_key(b"NAXIS1", Value::Integer(new_row), None)?;
    file.redefine()
}

// ---- changes to files ----

/// Open a file at a table, and count its rows.
fn table(at: At<'_>) -> Result<(Edit, usize)> {
    let At { path, hdu, .. } = at;
    let mut edit = Edit::open(at, "for writing")?;
    edit.header.next = 1;
    let is_packed = edit.header.value(b"ZTABLE").is_ok_and(|value| value.starts_with(b"T"));
    errors::clear();
    if is_packed || edit.layout.compressimg != 0 {
        let what = if is_packed { "table" } else { "image" };
        let why = format!("is a compressed {what}. Its rows are tiles, which cannot be changed one by one");
        return Err(Error::Internal(format!("HDU {hdu} of {path} {why}")));
    } else if edit.layout.hdutype == IMAGE_HDU {
        return Err(Error::Internal(format!("HDU {hdu} of {path} is not a table")));
    }
    let rows = tables::rows(&mut edit).map_err(|fail| failed("Failed to get table row count", fail))?;
    Ok((edit, rows.max(0) as usize))
}

/// What it means for the data that some rows make room for `new` ones. Only for a table without a heap is that easy to
/// tell.
fn moves(file: &File, first: usize, old: usize, new: usize) -> What {
    let layout = &file.layout;
    if !file.ends_with_rows() || file.is_cut_off || file.columns.iter().any(|column| column.tdatatype < 0) {
        return What::Anything;
    }
    let moves = || {
        let (start, row) = (
            u64::try_from(layout.datastart).ok()?,
            u64::try_from(layout.rowlength).ok()?,
        );
        let at = |rows: usize| row.checked_mul(rows as u64)?.checked_add(start);
        Some(Moves {
            old: at(first)?..at(first.checked_add(old)?)?,
            new: row.checked_mul(new as u64)?,
            end: at(usize::try_from(layout.numrows).ok()?)?,
        })
    };
    moves().map_or(What::Anything, What::Rows)
}

/// Add rows behind the last one. It is false, and nothing has changed, when the descriptors have to get longer first
/// and that is not allowed.
pub fn append(at: At<'_>, batch: Batch<'_>, way: Way) -> Result<bool> {
    let (edit, first) = table(at)?;
    edit.change_if("appending rows", |file| append_to(file, first, batch, way))
}

/// Add rows if every column gets the very numbers that the table stores. It is false, and nothing has changed, when
/// anything about them or about the table is left to decide.
pub fn append_plain(at: At<'_>, batch: Batch<'_>, threads: usize) -> Result<bool> {
    // `append` tells what is wrong with a table that cannot be changed.
    let Ok((edit, first)) = table(at) else {
        return Ok(false);
    };
    edit.change_if("appending rows", |file| {
        if file.layout.hdutype != BINARY_TBL || batch.rows == 0 || !fits(file, &batch) {
            return Ok(false);
        }
        let way = Way {
            threads,
            most_heap: MOST_SHORT,
            may_widen: false,
        };
        append_to(file, first, batch, way)
    })
}

/// Whether each column of a table gets numbers of the type that it stores.
fn fits(file: &File, batch: &Batch<'_>) -> bool {
    let given = &batch.columns;
    // They usually come in the order of the table.
    let of = |(index, name): (usize, String)| {
        let there = given.get(index).filter(|(other, _)| *other == name);
        there.or_else(|| given.iter().find(|(other, _)| *other == name))
    };
    let mut columns = names(&file.columns).into_iter().enumerate().map(of).zip(&file.columns);
    given.len() == file.columns.len()
        && columns.all(|(given, column)| given.is_some_and(|(_, numbers)| numbers.is_as_stored(column, batch.rows)))
}

fn append_to(file: &mut Edit, first: usize, batch: Batch<'_>, way: Way) -> Result<bool> {
    let rows = Rows {
        first,
        count: batch.rows,
        are_new: true,
    };
    file.keep_sums(moves(file, first, 0, batch.rows))?;
    write(file, batch, rows, way, "append_rows")
}

/// Insert rows before the one with the number `first`, counted from 0.
pub fn insert(at: At<'_>, first: usize, batch: Batch<'_>, way: Way) -> Result<bool> {
    if batch.rows == 0 {
        return Ok(true);
    }
    let (edit, there) = table(at)?;
    if first > there {
        return Err(Error::Internal("insert_rows start_row out of range".into()));
    }
    let rows = Rows {
        first,
        count: batch.rows,
        are_new: true,
    };
    edit.change_if("inserting rows", |file| {
        file.keep_sums(moves(file, first, 0, batch.rows))?;
        write(file, batch, rows, way, "insert_rows")
    })
}

/// Give columns other values in rows that exist. A program that is stopped meanwhile leaves some of these rows, or
/// cells of them, with their old values. All other rows stay as they are.
pub fn update(at: At<'_>, first: usize, batch: Batch<'_>, way: Way) -> Result<bool> {
    if batch.rows == 0 {
        return Ok(true);
    }
    let (edit, there) = table(at)?;
    if first.checked_add(batch.rows).is_none_or(|end| end > there) {
        return Err(Error::Internal(format!(
            "update_rows goes beyond the last of {there} rows"
        )));
    }
    let rows = Rows {
        first,
        count: batch.rows,
        are_new: false,
    };
    edit.change_if("updating rows", |file| {
        file.keep_sums(moves(file, first, batch.rows, batch.rows))?;
        write(file, batch, rows, way, "update_rows")
    })
}

/// Delete up to so many rows from the one with the number `first` on, counted from 0. What they had in the heap goes
/// away too, unless some row says that its array is outside of the heap. Then nobody can tell what the heap has for
/// whom.
pub fn delete(at: At<'_>, first: usize, count: usize) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let (edit, there) = table(at)?;
    if first >= there {
        return Err(Error::Internal("delete_rows start_row out of range".into()));
    }
    let count = count.min(there - first);
    edit.change("deleting rows", |file| {
        file.keep_sums(moves(file, first, count, 0))?;
        let done = if file.layout.rowlength == 0 {
            // Rows without bytes are no more than their number. As CFITSIO, `remove_rows` fails when they end the file.
            tables::set_rows(file, (there - count) as i64)
        } else {
            tables::remove_rows(file, first as i64 + 1, count as i64)
        };
        done.and_then(|()| heap::compact(file, false))
            .map_err(|fail| failed("Failed to delete rows from FITS table", fail))
    })
}

/// Give columns other names. All of them get theirs at once, so two can trade names.
pub fn rename(at: At<'_>, names_of: &BTreeMap<String, String>) -> Result<()> {
    let (edit, _) = table(at)?;
    let there = names(&edit.columns);
    let mut new: BTreeMap<usize, &str> = BTreeMap::new();
    for (old, name) in names_of.iter().filter(|(old, name)| old != name) {
        let index = find(&edit, &there, old);
        let index = index.ok_or_else(|| Error::Internal(format!("Column not found for rename_columns: {old}")))?;
        if new.insert(index, name).is_some() {
            return Err(Error::Internal(format!("Column renamed more than once: {old}")));
        }
    }
    // Two of the others can have the same name already. That is not for us to decide.
    let others = edit
        .columns
        .iter()
        .enumerate()
        .filter(|(index, _)| !new.contains_key(index));
    let mut taken: HashSet<_> = others
        .map(|(_, column)| same_name(&String::from_utf8_lossy(column.name())))
        .collect();
    for name in new.values() {
        check_name(name)?;
        if !taken.insert(same_name(name)) {
            return Err(Error::Internal(format!("Target column already exists: {name}")));
        }
    }
    let put = |header: &mut File| {
        let mut names = new.into_iter();
        names.try_for_each(|(index, name)| {
            let key = format!("TTYPE{}", index + 1);
            cards::put(header, &key, &cards::Value::Text(name.into()), "", cards::Put::Set)
        })
    };
    edit.change("renaming columns", |file| {
        file.keep_sums(What::Header)?;
        file.change_header(put)
    })
}

/// Remove columns. What they have in the heap stays there.
pub fn drop(at: At<'_>, columns: &[String]) -> Result<()> {
    let (edit, _) = table(at)?;
    let names = names(&edit.columns);
    let mut numbers = BTreeSet::new();
    for name in columns {
        let index = find(&edit, &names, name);
        let index = index.ok_or_else(|| Error::Internal(format!("Column not found for drop_columns: {name}")))?;
        numbers.insert(index as i32 + 1);
    }
    edit.change("dropping columns", |file| {
        file.keep_sums(What::Anything)?;
        let mut drop = || {
            // Whatever is wrong with the header shows before a row changes.
            let mut header = file.header_alone();
            for &number in numbers.iter().rev() {
                tables::forget_column(&mut header, number)?;
            }
            numbers
                .iter()
                .rev()
                .try_for_each(|&number| tables::delete_column(file, number))
        };
        drop().map_err(|fail| failed("Failed to delete column", fail))
    })
}

/// A table that gets rows one batch after the other. After an error, it has all rows of the batches before. Usually the
/// header tells of them in the end, so if the program is stopped before, the table is as it was. But if other bytes of
/// the file have to move for a batch, the header tells of it at once.
pub struct Stream {
    file: Edit,
    /// So many rows had the table before, and so many has it now.
    old: usize,
    rows: usize,
    /// Whether the file is complete, or damaged.
    is_over: bool,
}

/// What [`Stream`] does, for the text of an error.
const STREAM: &str = "write_rows";

impl Stream {
    /// Open the table in this HDU, to add rows behind those that it has. That happens in the file itself, not in a
    /// copy.
    pub fn open(at: At<'_>) -> Result<Stream> {
        if at.is_atomic {
            return Err(Error::Argument(
                "a stream of rows has no copy of the file to write to".into(),
            ));
        }
        let (mut file, rows) = table(at)?;
        // Others can read the file until the first rows come.
        file.rest();
        let moves = moves(&file, rows, 0, 0);
        file.keep_sums(moves)?;
        Ok(Stream {
            file,
            old: rows,
            rows,
            is_over: false,
        })
    }

    /// So many rows does the table have.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The bytes of a row in the file.
    pub fn row_bytes(&self) -> usize {
        self.file.layout.rowlength.max(0) as usize
    }

    /// Add rows at the end.
    pub fn append(&mut self, batch: Batch<'_>, way: Way) -> Result<()> {
        let done = self.append_columns(batch, way);
        self.file.rest();
        done
    }

    fn append_columns(&mut self, batch: Batch<'_>, way: Way) -> Result<()> {
        let rows = self.next(batch.rows)?;
        let Some(plan) = plan(&mut self.file, batch, rows, way, STREAM)? else {
            return Err(Error::Internal("the descriptors of this table are too short".into()));
        };
        let is_behind_all = plan.is_behind_all;
        let done = carry_out(&mut self.file, plan, way.threads, STREAM);
        self.count(rows, is_behind_all, done)
    }

    /// The same for rows as their bytes.
    pub fn append_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let done = if bytes.is_empty() {
            Ok(())
        } else {
            self.append_whole(bytes)
        };
        self.file.rest();
        done
    }

    fn append_whole(&mut self, bytes: &[u8]) -> Result<()> {
        let cannot = |fail| failed("Failed to write rows of a FITS table", fail);
        let rows = self.next(bytes.len() / self.row_bytes())?;
        let (heap, is_behind_all) = (
            self.file.layout.heapsize.max(0) as u64,
            is_last_without_heap(&self.file),
        );
        make_ready(&mut self.file, rows, heap, false, is_behind_all).map_err(cannot)?;
        let done = tables::write_bytes(&mut self.file, rows.first as i64 + 1, 1, bytes);
        self.count(rows, is_behind_all, done.map_err(cannot))
    }

    fn next(&self, count: usize) -> Result<Rows> {
        self.check()?;
        Ok(Rows {
            first: self.rows,
            count,
            are_new: true,
        })
    }

    fn check(&self) -> Result<()> {
        if self.is_over {
            return Err(Error::Internal("an error has ended this stream".into()));
        }
        Ok(())
    }

    /// Count rows that are written now, or take them back.
    fn count(&mut self, rows: Rows, is_behind_all: bool, mut done: Result<()>) -> Result<()> {
        if !is_behind_all {
            done = done.and_then(|()| self.file.save_rows("rows of a table stream"));
        }
        let Err(mut error) = done else {
            self.rows += rows.count;
            return Ok(());
        };
        if is_behind_all {
            self.is_over = tables::shrink(&mut self.file, self.rows as i64).is_err();
        } else {
            let hdu = self.file.current() as usize;
            error = self.file.give_up(error);
            // What the header says holds again.
            self.is_over = self.file.undo().is_some() || self.file.go_to(hdu, "for writing").is_err();
        }
        errors::clear();
        Err(error)
    }

    /// Let the header tell of all rows, and bring the checksums up to date. If a disk has failed so that nobody can do
    /// that, this is an error, because the file may lack rows of the batches that were written before.
    pub fn finish(mut self) -> Result<()> {
        self.check()?;
        self.complete()
    }

    fn complete(&mut self) -> Result<()> {
        // Whatever happens now, it is not tried again.
        if std::mem::replace(&mut self.is_over, true) || self.rows == self.old {
            return Ok(());
        }
        let bytes = (self.rows - self.old) * self.row_bytes();
        self.file.count_new(bytes as u64);
        self.file.complete("a table stream")
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.file.is_ours() {
            let _ = self.complete();
        }
    }
}
