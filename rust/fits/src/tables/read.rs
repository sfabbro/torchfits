//! Reading rows and columns.

use std::cell::RefCell;
use std::ops::{Deref, Range};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bolide_base::direct::{self, Loaded, Way};
use bolide_base::file::Look;
use bolide_base::rows::Rows;
use bolide_base::slow::{self, Soon};
use bolide_base::{Array, DType, Error, File, Result, Source, pool};
use bolide_pack::wide::{Work, with_wide_vectors};
use torchfits_tiles::kernels::prefetch;

use super::cells::{Cells, How};
use super::layout::{Column, Element, Form, Table};

/// Values are made in pieces of this size, which fit into the cache of a core together with the bytes they come from.
/// Several threads take turns, so a thread on a busy core holds up a small part only.
const PIECE: usize = 128 << 10;
/// Rows are read from the file in pieces of this size. Fewer and larger pieces are better then.
const READ_PIECE: usize = 256 << 10;
/// The most rows of a piece, and the most of them that are not side by side, because each of those is a read of its
/// own.
const MOST_ROWS: usize = 16 << 10;
const APART: usize = 256;
/// It takes about as long to read so many bytes as to begin another read.
const GAP: usize = 4 << 10;
/// A look at the file where the system has it is faster than reads, unless so many bytes lie between two rows on
/// average.
const SEEN_GAP: usize = 16 << 10;
/// The rows that come to the cache at once, before they are made into values. Together they fit into the smallest
/// cache. But every block of rows has a cost for each column, so there are more rows in it if they are long.
const SMALLEST_CACHE: usize = 32 << 10;
pub(super) const LEAST_ROWS: usize = 256;
/// With more than this part of each row, all of it comes to the cache, and otherwise only the cells that somebody
/// wants.
const MOST_SEEN_PART: usize = 4;
/// The bytes that a processor takes from memory at once. Some take twice as many.
const LINE: usize = 64;
/// Behind so many bytes of a cell, a processor has found out for itself what comes next. A damaged table can say that
/// its cells are longer than any memory.
const LONG_CELL: usize = 64 << 10;
/// It takes some microseconds to give the file a place in memory, so a few rows are not worth it.
const LEAST_SEEN: usize = 256 << 10;
/// Of the rows in a list, the cell that is needed so many rows later is on its way to the cache.
const AHEAD_ROWS: usize = 128;
/// The largest cells that are copied out of the rows of a list before they are made into values.
pub(super) const MOST_PICKED: usize = 4 << 10;
/// After so many bytes, somebody looks again how long the file takes to answer.
const STRETCH: u64 = 8 << 20;
/// If a read takes longer than this, the bytes were not in memory.
const SLOW: Duration = Duration::from_micros(50);
/// A bit takes a byte in memory, and a byte with a scale becomes a number of 64 bits. Nothing else gets as much longer.
const MOST_LONGER: usize = 8;
/// Rows can have their arrays at the same place, or no bytes at all. Then a small file could fill all memory, so what
/// one call gets may only have more bytes than this if the size of the table explains it.
const MOST_SHARED: usize = 256 << 20;
/// What a row without bytes can take for each column: the place where its array or its text ends, or its number.
const LEAST_OF_ROW: usize = 8;

/// Rows of a table, counted from 0.
#[derive(Clone, Copy, Debug)]
pub enum Choice<'a> {
    /// From one to another, without the last one.
    Span(usize, usize),
    /// Any rows in any order, also more than once.
    List(&'a [usize]),
}

/// The values of a column.
#[derive(Hash)]
pub enum Values {
    /// Every row has the same number of them.
    Same(Array),
    /// Every row has a number of values of its own.
    Ragged {
        /// The values of all rows, one after the other.
        values: Array,
        /// Those of row `i` go from `offsets[i]` to `offsets[i + 1]`.
        offsets: Array,
    },
}

/// A table and the place where its bytes come from.
#[derive(Clone, Copy)]
pub struct Reader<'a> {
    /// What the header says about it.
    pub table: &'a Table,
    /// Where the bytes come from.
    pub source: &'a dyn Source,
    /// The same as a file, if it is one, because parts of that can be mapped.
    pub file: Option<&'a File>,
    /// How many threads may work on a request.
    pub threads: usize,
}

/// Rows of the file that lie side by side.
pub(super) struct Run {
    pub first: usize,
    pub count: usize,
    /// The place of the first one among those that were asked for.
    pub at: usize,
}

impl Choice<'_> {
    /// How many rows these are.
    pub fn len(&self) -> usize {
        match self {
            Choice::Span(start, end) => end.saturating_sub(*start),
            Choice::List(rows) => rows.len(),
        }
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number in the table of the row that comes out as number `at`.
    pub fn row(&self, at: usize) -> usize {
        match self {
            Choice::Span(start, _) => start + at,
            Choice::List(rows) => rows[at],
        }
    }

    /// Some of these rows, which are counted from the first one of them.
    fn part(&self, rows: Range<usize>) -> Choice<'_> {
        match self {
            Choice::Span(start, _) => Choice::Span(start + rows.start, start + rows.end),
            Choice::List(all) => Choice::List(&all[rows]),
        }
    }

    /// The first and the last row of the file among them.
    fn extent(&self) -> Option<(usize, usize)> {
        match self {
            Choice::Span(start, end) => (start < end).then(|| (*start, end - 1)),
            Choice::List(rows) => {
                let first = *rows.first()?;
                let both = |(least, most): (usize, usize), &row: &usize| (least.min(row), most.max(row));
                Some(rows.iter().fold((first, first), both))
            }
        }
    }

    pub(super) fn runs(&self, part: Range<usize>) -> impl Iterator<Item = Run> {
        let mut at = part.start;
        std::iter::from_fn(move || {
            if at >= part.end {
                return None;
            }
            let (first, start) = (self.row(at), at);
            at = match self {
                Choice::Span(..) => part.end,
                Choice::List(rows) => {
                    let rest = &rows[start..part.end];
                    let same = rest.iter().zip(first..).take_while(|(row, next)| *row == next);
                    start + same.count()
                }
            };
            Some(Run {
                first,
                count: at - start,
                at: start,
            })
        })
    }
}

/// What becomes of one column.
#[derive(Clone)]
pub(super) struct Job {
    pub how: How,
    /// The bytes in a row.
    pub cell: Range<usize>,
    pub repeat: usize,
}

impl Job {
    /// The values of a column, or the places of its arrays.
    pub fn new(column: &Column) -> Job {
        Job {
            how: match column.form {
                Form::Array { .. } if column.cell.is_empty() => How::NoPlaces,
                Form::Array { is_long } => How::Places { is_long },
                _ => How::new(column),
            },
            cell: column.cell.clone(),
            repeat: column.repeat,
        }
    }

    /// One of the values of each cell, or one of its texts. It is None if the cells have fewer.
    pub fn of_one(column: &Column, element: usize) -> Option<Job> {
        let width = column.split.unwrap_or(1);
        if element >= column.repeat / width {
            return None;
        }
        let (how, start, size) = match column.element {
            Element::Bit => (How::Bit(0x80 >> (element % 8)), element / 8, 1),
            _ => {
                // The field of a number in a table of text has as many bytes as the number has letters.
                let size = column.cell.len() / column.repeat * width;
                (How::new(column), element * size, size)
            }
        };
        let start = column.cell.start + start;
        Some(Job {
            how,
            cell: start..start + size,
            repeat: width,
        })
    }
}

/// The rows that somebody has asked for, and the part of them that is needed.
pub(super) struct Near<'a> {
    reader: Reader<'a>,
    choice: Choice<'a>,
    jobs: &'a [Job],
    /// The rows that a thread reads at once.
    pub at_once: usize,
    /// The bytes of each row from the first to the last one that is wanted.
    part: Range<usize>,
    /// The whole file, if a look at it is better than reads.
    look: Option<Look<'a>>,
    /// Where a processor asks for the bytes of each row, or None if it asks for all of them, because most are wanted.
    lines: Option<Vec<usize>>,
    /// Whether the processor has not seen the bytes yet, because it was not a read that brought them.
    are_new: bool,
    /// Whether the rows seem to be in memory although the storage was very slow a moment ago.
    is_here: bool,
    was_slow: AtomicBool,
}

/// Where to ask for the cells of a row, whose wanted part begins at `first`. That is once for all that begin in the
/// same line, or nearly so: a processor that takes a line often brings the one next to it.
fn lines(jobs: &[Job], first: usize) -> Vec<usize> {
    let mut cells: Vec<_> = jobs.iter().map(|job| job.cell.clone()).collect();
    cells.sort_unstable_by_key(|cell| cell.start);
    let mut lines: Vec<usize> = Vec::new();
    for cell in cells {
        let mut at = cell.start - first;
        if let Some(last) = lines.last() {
            at = at.max(last + LINE);
        }
        let end = cell.end.min(cell.start + LONG_CELL) - first;
        lines.extend((at..end).step_by(LINE));
    }
    lines
}

/// The largest piece that a thread keeps the memory for.
const ROOM_SIZE: usize = 2 * READ_PIECE;

thread_local! {
    /// Bytes from the file. The threads stay, and with them the pages of this memory.
    static ROOM: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

impl<'a> Near<'a> {
    pub fn new(reader: Reader<'a>, choice: Choice<'a>, jobs: &'a [Job]) -> Result<Near<'a>> {
        let extent = choice.extent();
        reader.check_extent(extent)?;
        let row = reader.table.row.max(1);
        let part = jobs
            .iter()
            .map(|job| job.cell.clone())
            .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end))
            .unwrap_or(0..0);
        let wanted: usize = jobs.iter().map(|job| job.cell.len()).sum();
        let mut near = Near {
            reader,
            choice,
            jobs,
            at_once: (READ_PIECE / row).clamp(1, MOST_ROWS),
            lines: (wanted <= row / MOST_SEEN_PART).then(|| lines(jobs, part.start)),
            part,
            look: None,
            are_new: false,
            is_here: false,
            was_slow: AtomicBool::new(false),
        };
        if let (Some(file), Some((first, last))) = (reader.file, extent) {
            let range = near.range(first, last - first + 1);
            let span = (range.end - range.start) as usize;
            if span / SEEN_GAP <= choice.len()
                && span >= LEAST_SEEN
                && let Some(look) = file.look()
            {
                (near.look, near.are_new) = (Some(look), true);
                let most = (STRETCH as usize / row).clamp(1, MOST_ROWS);
                near.at_once = (PIECE / wanted.max(1)).clamp(1, most);
            }
        }
        if near.look.is_none() && matches!(choice, Choice::List(_)) {
            near.at_once = near.at_once.min(APART);
        }
        near.is_here = slow::is_very_slow() && near.seems_here();
        Ok(near)
    }

    /// Whether the page cache has the rows, as far as a few of them tell.
    fn seems_here(&self) -> bool {
        const SAMPLES: usize = 4;
        let count = self.choice.len();
        let (Some(file), true) = (self.reader.file, count > 0) else {
            return false;
        };
        let ranges = match self.choice {
            Choice::Span(first, _) => vec![self.range(first, count)],
            Choice::List(rows) => (0..SAMPLES).map(|i| self.range(rows[i * count / SAMPLES], 1)).collect(),
        };
        direct::seems_cached(file.file(), &ranges) == Some(true)
    }

    /// The way past the page cache, if that is the best one. It is only for those who take nearly everything that the
    /// rows have. Everybody else may come back for other columns, and wants to find the rows in memory then. So do
    /// those who want the same again, because it takes hardly any time to gather what is there.
    fn way(&mut self) -> Option<Way<'a>> {
        let wanted: usize = self.jobs.iter().map(|job| job.cell.len()).sum();
        if wanted < self.reader.table.row / 4 * 3 {
            return None;
        }
        let Choice::Span(first, end) = self.choice else {
            return None;
        };
        let (file, table) = (self.reader.file?, self.reader.table);
        let range = self.range(first, end.checked_sub(first).filter(|&count| count > 0)?);
        let way = table.direct.way(file.file(), &[range]).filter(|way| !way.stays())?;
        (self.look, self.are_new) = (None, true);
        self.at_once = (READ_PIECE / table.row.max(1)).clamp(1, MOST_ROWS);
        Some(way)
    }

    /// Where the wanted part of these rows is in the file.
    fn range(&self, first: usize, count: usize) -> Range<u64> {
        let Table { data, row, .. } = self.reader.table;
        let start = data.start + (first * row) as u64;
        start + self.part.start as u64..start + ((count - 1) * row + self.part.end) as u64
    }

    /// Calls `each` with the parts of the file that a piece of rows needs.
    fn ranges(&self, piece: usize, each: &mut dyn FnMut(Range<u64>)) {
        let start = piece * self.at_once;
        let rows = start..self.choice.len().min(start + self.at_once);
        let runs = self.choice.runs(rows);
        runs.for_each(|run| each(self.range(run.first, run.count)));
    }

    /// Let `work` have what [`Near::gather`] needs to ask for rows ahead of time.
    pub fn with_soon<T>(&self, work: impl FnOnce(&Soon<'_>) -> T) -> T {
        let ranges = |piece: usize, each: &mut dyn FnMut(Range<u64>)| self.ranges(piece, each);
        let bytes = (self.part.len() * self.choice.len()) as u64;
        let pieces = self.choice.len().div_ceil(self.at_once);
        work(&Soon::new(self.reader.source, pieces, bytes, &ranges))
    }

    /// See that the bytes for these rows are on their way, before anybody waits for the first of them.
    fn prepare(&self, rows: &Range<usize>, soon: &Soon<'_>) -> Result<()> {
        if self.reader.file.is_none() || rows.is_empty() {
            return Ok(());
        }
        let first = self.choice.runs(rows.clone()).next();
        let range = first.map_or(0..0, |run| self.range(run.first, run.count));
        let at = match self.choice {
            // Who comes to the next stretch first looks how far away it is.
            Choice::Span(..) if rows.start > 0 => range.start.next_multiple_of(STRETCH),
            Choice::List(_) if rows.len() == 1 => range.end,
            _ => range.start,
        };
        if at < range.end && is_slow(self.reader.source, at)? {
            self.was_slow.store(true, Ordering::Relaxed);
        }
        // Once it was far away it stays so, because what somebody has asked for in time looks near.
        if self.was_slow.load(Ordering::Relaxed) || slow::is_very_slow() && !self.is_here {
            soon.ask(rows.start / self.at_once);
        }
        Ok(())
    }

    /// The same as `Gather` with the widest vectors.
    fn gather_from(
        &self,
        bytes: &[u8],
        all: usize,
        rows: Range<usize>,
        out: &mut [&mut [u8]],
    ) -> Result<(), (Option<usize>, Error)> {
        let work = Gather {
            near: self,
            bytes,
            out,
            all,
            rows,
        };
        with_wide_vectors(work).map_err(|(index, why)| (Some(index), Error::File(why)))
    }

    /// How many rows, or how much of them as is wanted, have room in the cache.
    fn rows_in_cache(&self) -> usize {
        let row = match &self.lines {
            Some(lines) => lines.len() * LINE,
            None => self.reader.table.row,
        };
        let row = row.max(1);
        (SMALLEST_CACHE / row).max(LEAST_ROWS.min(READ_PIECE / row)).max(1)
    }

    /// Have these rows on their way to the cache, or the wanted cells in them. The processor asks for as many lines at
    /// the same time as it can, so nobody waits for them one after the other.
    #[inline(always)]
    fn fetch(&self, bytes: &[u8]) {
        let Some(lines) = &self.lines else {
            return prefetch(bytes);
        };
        for start in (0..bytes.len()).step_by(self.reader.table.row.max(1)) {
            for line in lines {
                // With an array of one byte, the compiler knows that there is nothing to count.
                if let Some(first) = bytes.get(start + line..).and_then(<[u8]>::first_chunk::<1>) {
                    prefetch(first);
                }
            }
        }
    }

    /// Whether the file is in memory, so that [`Near::pick`] works.
    pub fn is_seen(&self) -> bool {
        self.look.is_some()
    }

    /// The most rows for one call of [`Near::pick`].
    pub fn most_picked(&self) -> usize {
        let largest = self.jobs.iter().map(|job| job.cell.len()).max();
        (ROOM_SIZE / largest.unwrap_or(0).max(1)).clamp(1, MOST_ROWS)
    }

    /// Fill `out`, which has a part for each job, with the values in any rows of the file. No cell has more than
    /// [`MOST_PICKED`] bytes. An error can say which of the jobs failed.
    pub fn pick(&self, rows: &[usize], out: &mut [&mut [u8]]) -> Result<(), (Option<usize>, Error)> {
        let Some(look) = &self.look else {
            return Err((None, Error::Internal("the file is not in memory".into())));
        };
        let work = Pick {
            near: self,
            bytes: look.bytes(),
            rows,
            out,
        };
        let done = with_wide_vectors(work).map_err(|(index, why)| (Some(index), Error::File(why)));
        look.check().map_err(|error| (None, error))?;
        done
    }

    /// Fill `out`, which has a part for each job, with the values in a piece of the rows, which has `at_once` of them.
    /// An error can say which of the jobs failed.
    pub fn gather(
        &self,
        rows: Range<usize>,
        out: &mut [&mut [u8]],
        soon: &Soon<'_>,
    ) -> Result<(), (Option<usize>, Error)> {
        let outside = |error| (None, error);
        self.prepare(&rows, soon).map_err(outside)?;
        let mut gather = |run: Run, bytes: &[u8]| {
            let at = run.at - rows.start;
            self.gather_from(bytes, rows.len(), at..at + run.count, out)
        };
        let mut runs = self.choice.runs(rows.clone());
        if let Some(look) = &self.look {
            let done = match self.choice {
                Choice::List(list) if self.jobs.iter().all(|job| job.cell.len() <= MOST_PICKED) => {
                    return self.pick(&list[rows.clone()], out);
                }
                _ => runs.try_for_each(|run| {
                    let Range { start, end } = self.range(run.first, run.count);
                    gather(run, &look.bytes()[start as usize..end as usize])
                }),
            };
            // Cells that are gone from the file were 0, and any other error can come from that.
            look.check().map_err(outside)?;
            return done;
        }
        runs.try_for_each(|run| {
            let range = self.range(run.first, run.count);
            with_bytes(self.reader.source, range, |bytes| Ok(gather(run, bytes))).map_err(outside)?
        })?;
        self.reader.check_file().map_err(outside)
    }
}

/// Why nobody can have the values, and which of the jobs failed.
struct Failed(Option<usize>, Error);

impl From<Error> for Failed {
    fn from(error: Error) -> Failed {
        Failed(None, error)
    }
}

/// Whether the byte at this place comes from slow storage.
fn is_slow(source: &dyn Source, at: u64) -> Result<bool> {
    let start = Instant::now();
    slow::read_at(source, &mut [0], at)?;
    Ok(start.elapsed() > SLOW)
}

/// Let `work` have these bytes of a file.
pub(super) fn with_bytes<T>(
    source: &dyn Source,
    range: Range<u64>,
    work: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    if let Some(bytes) = source.view(range.clone()) {
        return work(bytes);
    }
    let size = (range.end - range.start) as usize;
    if size > ROOM_SIZE {
        let mut room = Array::new(DType::UInt8, &[size])?;
        slow::read_at(source, room.bytes_mut(), range.start)?;
        return work(room.bytes());
    }
    ROOM.with_borrow_mut(|room| {
        room.resize(ROOM_SIZE, 0);
        slow::read_at(source, &mut room[..size], range.start)?;
        work(&room[..size])
    })
}

/// Bytes of a file, where they are in memory or in room of their own.
pub(super) enum Bytes<'a> {
    There(&'a [u8]),
    Read(Array),
}

impl<'a> Bytes<'a> {
    pub fn of(source: &'a dyn Source, range: Range<u64>) -> Result<Bytes<'a>> {
        if let Some(bytes) = source.view(range.clone()) {
            return Ok(Bytes::There(bytes));
        }
        let mut room = Array::new(DType::UInt8, &[(range.end - range.start) as usize])?;
        source.read_at(room.bytes_mut(), range.start)?;
        Ok(Bytes::Read(room))
    }
}

impl Deref for Bytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::There(bytes) => bytes,
            Bytes::Read(room) => room.bytes(),
        }
    }
}

/// Make the values of all jobs in rows that lie side by side.
struct Gather<'a, 'b> {
    near: &'a Near<'a>,
    /// The part of the rows that is wanted.
    bytes: &'a [u8],
    out: &'a mut [&'b mut [u8]],
    /// The rows that `out` has, and those of them that are filled now.
    all: usize,
    rows: Range<usize>,
}

impl Work for Gather<'_, '_> {
    type Result = Result<(), (usize, String)>;

    #[inline(always)]
    fn run(self) -> Self::Result {
        let stride = self.near.reader.table.row;
        let rows = self.rows.len();
        // What a read has just copied is in the cache already.
        let block = match self.near.are_new {
            true => self.near.rows_in_cache(),
            false => rows.max(1),
        };
        for first in (0..rows).step_by(block) {
            let last = rows.min(first + block);
            let bytes = &self.bytes[first * stride..];
            if self.near.are_new {
                self.near.fetch(&bytes[..bytes.len().min(block * stride)]);
            }
            for (index, (job, out)) in self.near.jobs.iter().zip(&mut *self.out).enumerate() {
                let size = out.len() / self.all;
                let cells = Cells {
                    bytes: &bytes[job.cell.start - self.near.part.start..],
                    stride,
                    repeat: job.repeat,
                };
                let out = &mut out[(self.rows.start + first) * size..(self.rows.start + last) * size];
                job.how.run(cells, out).map_err(|why| (index, why))?;
            }
        }
        Ok(())
    }
}

/// Make the values of all jobs in rows from anywhere in a file that is in memory.
struct Pick<'a, 'b> {
    near: &'a Near<'a>,
    /// The whole file.
    bytes: &'a [u8],
    rows: &'a [usize],
    out: &'a mut [&'b mut [u8]],
}

impl Work for Pick<'_, '_> {
    type Result = Result<(), (usize, String)>;

    #[inline(always)]
    fn run(self) -> Self::Result {
        let Table { data, row, .. } = self.near.reader.table;
        ROOM.with_borrow_mut(|room| {
            for (index, (job, out)) in self.near.jobs.iter().zip(self.out).enumerate() {
                let (size, first) = (job.cell.len(), data.start as usize + job.cell.start);
                room.resize(ROOM_SIZE, 0);
                let picked = &mut room[..self.rows.len() * size];
                // The cells come side by side first, because values are made a lot faster from there.
                let cells = &self.bytes[first..];
                match size {
                    0 => {}
                    1 => pick::<1>(cells, *row, self.rows, picked),
                    2 => pick::<2>(cells, *row, self.rows, picked),
                    4 => pick::<4>(cells, *row, self.rows, picked),
                    8 => pick::<8>(cells, *row, self.rows, picked),
                    _ => {
                        for (at, (&number, out)) in self.rows.iter().zip(picked.chunks_exact_mut(size)).enumerate() {
                            fetch_row(cells, *row, self.rows, at);
                            out.copy_from_slice(&cells[number * row..][..size]);
                        }
                    }
                }
                let cells = Cells {
                    bytes: picked,
                    stride: size,
                    repeat: job.repeat,
                };
                job.how.run(cells, out).map_err(|why| (index, why))?;
            }
            Ok(())
        })
    }
}

#[inline(always)]
fn pick<const N: usize>(cells: &[u8], stride: usize, rows: &[usize], out: &mut [u8]) {
    for (at, (&row, out)) in rows.iter().zip(out.as_chunks_mut::<N>().0).enumerate() {
        fetch_row(cells, stride, rows, at);
        *out = *cells[row * stride..].first_chunk().expect("a row has the whole cell");
    }
}

/// Let the cell come to the cache that is wanted some time after the one `at` this place of `rows`.
#[inline(always)]
fn fetch_row(cells: &[u8], stride: usize, rows: &[usize], at: usize) {
    if let Some(row) = rows.get(at + AHEAD_ROWS)
        && let Some(cell) = cells.get(row * stride..).and_then(<[u8]>::first_chunk::<1>)
    {
        prefetch(cell);
    }
}

/// Columns for somebody who has room for the values and takes some rows at a time. Each row has the same number of
/// them.
pub struct Parts<'a> {
    reader: Reader<'a>,
    choice: Choice<'a>,
    columns: Vec<&'a Column>,
    jobs: Vec<Job>,
}

impl Parts<'_> {
    /// All rows.
    pub fn rows(&self) -> usize {
        self.choice.len()
    }

    /// The type of the values of each column, and the shape that they have in all rows.
    pub fn kinds(&self) -> Vec<(DType, Vec<usize>)> {
        let rows = self.rows();
        let kind = |column: &&Column| (column.dtype(), column.shape(rows));
        self.columns.iter().map(kind).collect()
    }

    /// Fill the bytes for each column with its values in some of the rows, which are counted from the first one.
    pub fn read(&self, rows: Range<usize>, out: Vec<&mut [u8]>) -> Result<()> {
        let done = self.reader.fill(self.choice.part(rows), &self.jobs, out);
        done.map_err(|(index, error)| of_column(index.map(|index| self.columns[index]), error))
    }
}

/// An error that says in which column it was, if that is known.
fn of_column(column: Option<&Column>, error: Error) -> Error {
    match column {
        Some(column) => error.at(format_args!("Failed to read column {}", column.name)),
        None => error,
    }
}

impl<'a> Reader<'a> {
    /// The same columns and rows as [`Reader::read`] has them, in parts. The result is None if the table has to be
    /// unpacked first, or if rows of a column have different numbers of values.
    pub fn parts(&self, choice: Choice<'a>, indexes: &[usize]) -> Result<Option<Parts<'a>>> {
        let columns: Vec<_> = indexes.iter().map(|&index| &self.table.columns[index]).collect();
        columns.iter().try_for_each(|column| column.check())?;
        self.check(&choice)?;
        if self.table.packed.is_some() || columns.iter().any(|column| column.is_ragged()) {
            return Ok(None);
        }
        Ok(Some(Parts {
            reader: *self,
            choice,
            jobs: columns.iter().map(|column| Job::new(column)).collect(),
            columns,
        }))
    }
}

impl Reader<'_> {
    /// The values of some columns in some rows, in the order in which both are given.
    pub fn read(&self, choice: Choice<'_>, indexes: &[usize]) -> Result<Vec<Values>> {
        let columns: Vec<_> = indexes.iter().map(|&index| &self.table.columns[index]).collect();
        columns.iter().try_for_each(|column| column.check())?;
        self.check_empty(choice.len(), indexes)?;
        if let Some(packed) = &self.table.packed {
            let values = self.unpack(packed, choice, indexes)?;
            return self.check_file().map(|()| values);
        }
        let n = choice.len();
        let room = |column: &&Column| {
            if column.is_ragged() {
                Array::new(DType::Int64, &[n, 2])
            } else {
                Array::new(column.dtype(), &column.shape(n))
            }
        };
        let mut arrays = columns.iter().map(room).collect::<Result<Vec<_>>>()?;
        let jobs: Vec<_> = columns.iter().map(|column| Job::new(column)).collect();
        self.fill(choice, &jobs, arrays.iter_mut().map(Array::bytes_mut))
            .map_err(|(index, error)| of_column(index.map(|index| columns[index]), error))?;
        let mut most = self.most();
        let finish = |(array, column): (Array, &&Column)| {
            if column.is_ragged() {
                self.arrays(column, array.numbers::<i64>().as_chunks().0, &mut most)
            } else {
                Ok(Values::Same(array))
            }
        };
        arrays.into_iter().zip(&columns).map(finish).collect()
    }

    /// The most bytes that one call gets for something that the rows can share.
    pub(super) fn most(&self) -> usize {
        let Table { data, heap, packed, .. } = self.table;
        let bytes = packed.as_ref().map_or(heap.end - data.start, |packed| packed.unpacked);
        let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
        bytes.saturating_mul(MOST_LONGER).max(MOST_SHARED)
    }

    /// See that so many rows of the columns that have no bytes do not take all memory.
    pub(super) fn check_empty(&self, rows: usize, indexes: &[usize]) -> Result<()> {
        let is_empty = |&&index: &&usize| self.table.columns[index].cell.is_empty();
        let bytes = rows.saturating_mul(LEAST_OF_ROW * indexes.iter().filter(is_empty).count());
        if bytes > self.most() {
            return Err(Error::File(format!(
                "Invalid table geometry: there are no bytes for {rows} rows of a column"
            )));
        }
        Ok(())
    }

    /// Whether the table has all of these rows.
    pub fn check(&self, choice: &Choice<'_>) -> Result<()> {
        self.check_extent(choice.extent())
    }

    fn check_extent(&self, extent: Option<(usize, usize)>) -> Result<()> {
        match extent {
            Some((_, last)) if last >= self.table.rows => Err(Error::Argument(format!(
                "there is no row {last} in a table with {} rows",
                self.table.rows
            ))),
            _ => Ok(()),
        }
    }

    /// Fill the bytes for each job.
    fn fill<'b>(
        &self,
        choice: Choice<'_>,
        jobs: &[Job],
        out: impl IntoIterator<Item = &'b mut [u8]>,
    ) -> Result<(), (Option<usize>, Error)> {
        let mut near = Near::new(*self, choice, jobs).map_err(|error| (None, error))?;
        let way = near.way();
        let rows = Rows::new(out, choice.len(), near.at_once);
        if let Some(way) = way {
            let range = |piece| {
                let mut range = 0..0;
                near.ranges(piece, &mut |of| range = of);
                (piece, vec![range])
            };
            let work = |piece, loaded: Vec<Loaded>| match (rows.take(piece), loaded.first()) {
                (Some((rows, mut out)), Some(loaded)) => near
                    .gather_from(loaded.bytes(), rows.len(), 0..rows.len(), &mut out)
                    .map_err(|(index, error)| Failed(index, error)),
                _ => Ok(()),
            };
            let done = way.read_each((0..rows.pieces()).map(range).collect(), self.threads, work);
            done.map_err(|Failed(index, error)| (index, error))?;
            return self.check_file().map_err(|error| (None, error));
        }
        near.with_soon(|soon| {
            pool::try_run(rows.pieces(), self.threads, |i| match rows.take(i) {
                Some((rows, mut out)) => near.gather(rows, &mut out, soon),
                None => Ok(()),
            })
        })
    }

    /// The arrays of a ragged column. `places` has the length of each and its first byte in the heap. All values may
    /// have `most` bytes, and what they take is no longer there for the next column.
    fn arrays(&self, column: &Column, places: &[[i64; 2]], most: &mut usize) -> Result<Values> {
        let element = column.element;
        let wrong = |row: usize, why: String| {
            Error::File(format!(
                "Invalid VLA geometry for column {} row {}: {why}",
                column.name,
                row + 1
            ))
        };
        let heap = &self.table.heap;
        let size = (heap.end - heap.start) as usize;
        let mut offsets = Array::new(DType::Int64, &[places.len() + 1])?;
        let ends = offsets.numbers_mut::<i64>();
        ends[0] = 0;
        let (mut total, mut stretches) = (0usize, Vec::<Stretch>::new());
        for (row, (&[length, start], end)) in places.iter().zip(&mut ends[1..]).enumerate() {
            let fits = || {
                let (length, start) = (usize::try_from(length).ok()?, usize::try_from(start).ok()?);
                let end = start.checked_add(element.bytes(length)?)?;
                (end <= size).then_some((length, start))
            };
            // Some programs leave anything in the place of an array without values.
            let (length, start) = if length == 0 {
                (0, 0)
            } else {
                fits().ok_or_else(|| {
                    let why = format!("{length} values from byte {start} on are not in a heap with {size} bytes");
                    wrong(row, why)
                })?
            };
            total = total
                .checked_add(length)
                .ok_or_else(|| wrong(row, "too many values".into()))?;
            *end = total as i64;
            if length == 0 {
                continue;
            }
            let begins = heap.start + start as u64;
            match stretches.last_mut() {
                // Most programs write one array right behind the other.
                Some(last) if last.goes_on_at(begins, element) => last.count += length,
                _ => stretches.push(Stretch { begins, count: length }),
            }
        }
        let left = total.checked_mul(column.dtype().size());
        *most = left.and_then(|bytes| most.checked_sub(bytes)).ok_or_else(|| {
            Error::File(format!(
                "Invalid VLA geometry for column {}: its rows have {total} values, which are more than there are in a \
                 heap with {size} bytes",
                column.name
            ))
        })?;
        let mut values = Array::new(column.dtype(), &[total])?;
        self.read_stretches(column, &stretches, values.bytes_mut())?;
        Ok(Values::Ragged { values, offsets })
    }

    /// Fill `out` with the values of these stretches of the heap.
    fn read_stretches(&self, column: &Column, stretches: &[Stretch], out: &mut [u8]) -> Result<()> {
        let (element, how) = (column.element, How::new(column));
        let (value, wanted) = (column.dtype().size(), out.len());
        let most = match element {
            Element::Bit => PIECE * 8,
            _ => PIECE / element.dtype().size(),
        };
        let stretches: Vec<_> = stretches
            .iter()
            .flat_map(|stretch| stretch.split(most, element))
            .collect();
        // What is close to each other is read at once.
        let (mut pieces, mut rest) = (Vec::new(), out);
        for part in stretches.chunk_by(|a, b| {
            let end = a.range(element).end;
            b.begins >= end && b.begins - end <= GAP as u64
        }) {
            let mut part = part;
            while let Some(first) = part.first() {
                let is_near = |stretch: &&Stretch| stretch.range(element).end - first.begins <= 2 * PIECE as u64;
                let (piece, more) = part.split_at(part.iter().take_while(is_near).count().max(1));
                let values: usize = piece.iter().map(|stretch| stretch.count).sum();
                let (out, room) = std::mem::take(&mut rest).split_at_mut(values * value);
                pieces.push((piece, out));
                (part, rest) = (more, room);
            }
        }
        // Here every byte is wanted, and a look saves the copy.
        let look = self.file.filter(|_| wanted >= LEAST_SEEN).and_then(File::look);
        let range = |piece: &[Stretch]| piece[0].begins..piece[piece.len() - 1].range(element).end;
        let ranges: Vec<_> = pieces.iter().map(|(piece, _)| range(piece)).collect();
        let bytes = ranges.iter().map(|range| range.end - range.start).sum();
        let ask = |piece: usize, each: &mut dyn FnMut(Range<u64>)| each(ranges[piece].clone());
        let soon = Soon::new(self.source, ranges.len(), bytes, &ask);
        let pieces = pieces.into_iter().enumerate().collect();
        pool::run_each(
            pieces,
            self.threads,
            |(i, (piece, out)): (usize, (&[Stretch], &mut [u8]))| {
                let range = ranges[i].clone();
                if self.file.is_some() && is_slow(self.source, range.start)? {
                    soon.ask(i);
                }
                let work = |bytes: &[u8]| {
                    let mut rest = out;
                    for stretch in piece {
                        let (out, more) = rest.split_at_mut(stretch.count * value);
                        rest = more;
                        let Range { start, end } = stretch.range(element);
                        let cells = Cells {
                            bytes: &bytes[(start - range.start) as usize..(end - range.start) as usize],
                            stride: (end - start) as usize,
                            repeat: stretch.count,
                        };
                        with_wide_vectors(Convert { how: &how, cells, out }).map_err(Error::File)?;
                    }
                    Ok(())
                };
                match &look {
                    Some(look) => {
                        let done = work(&look.bytes()[range.start as usize..range.end as usize]);
                        look.check()?;
                        done
                    }
                    _ => with_bytes(self.source, range.clone(), work),
                }
            },
        )?;
        if look.is_some() { Ok(()) } else { self.check_file() }
    }

    /// See [`File::check`].
    pub(super) fn check_file(&self) -> Result<()> {
        self.file.map_or(Ok(()), File::check)
    }
}

/// Values in the heap that lie side by side.
#[derive(Clone, Copy)]
struct Stretch {
    /// Their first byte in the file.
    begins: u64,
    count: usize,
}

impl Stretch {
    fn range(&self, element: Element) -> Range<u64> {
        self.begins..self.begins + element.bytes(self.count).unwrap_or(0) as u64
    }

    /// Whether values that begin there follow this one without a gap. After bits, none may be left in the last byte.
    fn goes_on_at(&self, begins: u64, element: Element) -> bool {
        self.range(element).end == begins && (element != Element::Bit || self.count.is_multiple_of(8))
    }

    /// Parts with at most so many values, which is a multiple of 8.
    fn split(self, most: usize, element: Element) -> impl Iterator<Item = Stretch> {
        (0..self.count).step_by(most).map(move |start| Stretch {
            begins: self.begins + element.bytes(start).unwrap_or(0) as u64,
            count: most.min(self.count - start),
        })
    }
}

pub(super) struct Convert<'a> {
    pub how: &'a How,
    pub cells: Cells<'a>,
    pub out: &'a mut [u8],
}

impl Work for Convert<'_> {
    type Result = Result<(), String>;

    #[inline(always)]
    fn run(self) -> Self::Result {
        self.how.run(self.cells, self.out)
    }
}
