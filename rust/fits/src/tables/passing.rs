//! The values of rows that pass a test, taken in the same go as the test itself.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use bolide_base::slow::Soon;
use bolide_base::{Array, DType, Error, Result, pool};

use super::filter::{Plan, chosen, in_pieces};
use super::layout::Column;
use super::read::{Choice, Job, LEAST_ROWS, MOST_PICKED, Near, Reader, Values};

/// Rows with so many bytes stay in the cache of a core while it tests them and takes what is wanted.
const IN_CACHE: usize = 1 << 20;
/// If at least one of so many rows passed in the last piece, all rows of the next one get their values together with
/// the test, and the others go away again. That is faster than to come back for those that passed.
const MANY: usize = 4;
/// If the values of a row have more bytes, only the rows that passed get them.
const SMALL: usize = 16;
/// The bytes that an array may have too many of at its end, unless they are less than a quarter of it.
const SPARE: usize = 2 << 20;

/// Which rows and columns somebody wants, and how to come to them.
struct Passing<'a> {
    plan: &'a Plan,
    choice: Choice<'a>,
    columns: &'a [&'a Column],
    /// The bytes that the values of a row have in each column.
    sizes: &'a [usize],
    /// For the columns of the test, for the wanted ones, and for the wanted ones behind those of the test.
    test: Near<'a>,
    wanted: Near<'a>,
    both: Near<'a>,
    /// Whether the values of a row take little time, and cannot fail, as text that is no number does.
    are_easy: bool,
    /// Whether many rows passed in the last piece.
    are_many: AtomicBool,
}

impl Reader<'_> {
    /// The values of some columns in the rows of `choice` that pass a test, and how many rows these are, as long as the
    /// bytes that the test has seen are still in the cache. It is None if the rows have to be read from the file, or if
    /// a value takes much memory.
    pub(super) fn read_in_passing(
        &self,
        choice: Choice<'_>,
        plan: &Plan,
        indexes: &[usize],
    ) -> Result<Option<(usize, Vec<Values>)>> {
        let columns: Vec<_> = indexes.iter().map(|&index| &self.table.columns[index]).collect();
        let largest = columns.iter().map(|column| column.cell.len()).max().unwrap_or(0);
        if self.table.packed.is_some() || columns.iter().any(|column| column.is_ragged()) || largest > MOST_PICKED {
            return Ok(None);
        }
        columns.iter().try_for_each(|column| column.check())?;
        let jobs = |indexes: &mut dyn Iterator<Item = &usize>| -> Vec<_> {
            indexes.map(|&index| Job::new(&self.table.columns[index])).collect()
        };
        let (tested, wanted) = (jobs(&mut plan.indexes.iter()), jobs(&mut indexes.iter()));
        let (test, wanted) = (Near::new(*self, choice, &tested)?, Near::new(*self, choice, &wanted)?);
        if !test.is_seen() || !wanted.is_seen() {
            return Ok(None);
        }
        let both = jobs(&mut plan.indexes.iter().chain(indexes));
        let mut both = Near::new(*self, choice, &both)?;
        // Both ask for the same pieces ahead of time.
        both.at_once = test.at_once;
        let size = |column: &&Column| column.dtype().size() * column.shape(1).iter().product::<usize>();
        let sizes: Vec<_> = columns.iter().map(size).collect();
        let at_once = (IN_CACHE / self.table.row.max(1)).max(LEAST_ROWS);
        let at_once = at_once.min(wanted.most_picked()).min(test.at_once);
        let passing = Passing {
            plan,
            choice,
            columns: &columns,
            sizes: &sizes,
            test,
            wanted,
            both,
            are_easy: !self.table.is_text && sizes.iter().all(|&size| size <= SMALL),
            are_many: AtomicBool::new(false),
        };
        let (rows, arrays) = passing.test.with_soon(|soon| {
            if self.threads == 1 || choice.len() <= at_once {
                passing.one_by_one(at_once, soon)
            } else {
                passing.side_by_side(at_once, self.threads, soon)
            }
        })?;
        Ok(Some((rows, arrays.into_iter().map(Values::Same).collect())))
    }
}

impl Passing<'_> {
    /// One piece after the other, so that everybody knows where the next values belong.
    fn one_by_one(&self, at_once: usize, soon: &Soon<'_>) -> Result<(usize, Vec<Array>)> {
        let all = self.choice.len();
        let mut found = Growing::new(self.columns, self.sizes)?;
        for start in (0..all).step_by(at_once) {
            let rows = start..all.min(start + at_once);
            let (places, values) = self.ask(rows.clone(), soon)?;
            if found.rows + places.len() > found.room {
                let part = |some: usize, of: usize| some as f64 / of as f64;
                let until_now = part(found.rows + places.len(), rows.end);
                let share = part(places.len(), rows.len()).max(until_now);
                found.make_room(places.len(), all - rows.end, share)?;
            }
            self.fill(start, &places, &values, &mut found.next(places.len()))?;
        }
        found.done()
    }

    /// Pieces that threads take at the same time. The values come together when all are there.
    fn side_by_side(&self, at_once: usize, threads: usize, soon: &Soon<'_>) -> Result<(usize, Vec<Array>)> {
        let found = in_pieces(self.choice, at_once, threads, |rows| {
            let (places, all) = self.ask(rows.clone(), soon)?;
            let mut values = Array::new(DType::UInt8, &[places.len() * self.sizes.iter().sum::<usize>()])?;
            let mut out = parts(values.bytes_mut(), self.sizes.iter().map(|size| places.len() * size));
            self.fill(rows.start, &places, &all, &mut out)?;
            Ok((places.len(), values))
        })?;
        let rows = found.iter().map(|(rows, _)| rows).sum();
        let mut arrays = self.room(rows)?;
        let mut parts_of: Vec<_> = found.iter().map(|_| Vec::new()).collect();
        for (array, size) in arrays.iter_mut().zip(self.sizes) {
            let places = parts(array.bytes_mut(), found.iter().map(|(rows, _)| rows * size));
            parts_of.iter_mut().zip(places).for_each(|(all, place)| all.push(place));
        }
        let work = found.iter().zip(parts_of).collect();
        pool::run_each(work, threads, |((_, values), out)| {
            let mut values = values.bytes();
            for out in out {
                let (now, later) = values.split_at(out.len());
                out.copy_from_slice(now);
                values = later;
            }
            Ok::<_, Error>(())
        })?;
        Ok((rows, arrays))
    }

    fn room(&self, rows: usize) -> Result<Vec<Array>> {
        self.columns.iter().map(|column| room(column, rows)).collect()
    }

    /// The places of the rows of a piece that pass, and the values of all its rows if they came with the test.
    fn ask(&self, rows: Range<usize>, soon: &Soon<'_>) -> Result<(Vec<u32>, Vec<Array>)> {
        let takes_all = self.are_easy && self.are_many.load(Ordering::Relaxed);
        let mut all = if takes_all { self.room(rows.len())? } else { Vec::new() };
        let from = if takes_all { &self.both } else { &self.test };
        let answers = self.plan.answers(rows.len(), |tested| {
            let all = all.iter_mut().map(Array::bytes_mut);
            let mut out: Vec<&mut [u8]> = tested.into_iter().chain(all).collect();
            from.gather(rows.clone(), &mut out, soon)
                .map_err(|(index, error)| self.failed(index, error))
        })?;
        let places = chosen(&answers);
        self.are_many
            .store(places.len() >= rows.len().div_ceil(MANY), Ordering::Relaxed);
        Ok((places, all))
    }

    /// Fill `out` with the values in the rows at these places of a piece, which has its first row at `start`.
    fn fill(&self, start: usize, places: &[u32], all: &[Array], out: &mut [&mut [u8]]) -> Result<()> {
        if !all.is_empty() {
            for ((all, out), size) in all.iter().zip(out).zip(self.sizes) {
                keep(all.bytes(), *size, places, out);
            }
            return Ok(());
        }
        let row = |&place: &u32| self.choice.row(start + place as usize);
        let rows: Vec<_> = places.iter().map(row).collect();
        let done = self.wanted.pick(&rows, out);
        done.map_err(|(index, error)| self.failed(index.map(|index| self.plan.columns.len() + index), error))
    }

    /// An error with the name of the column where it was, if that is known.
    fn failed(&self, index: Option<usize>, error: Error) -> Error {
        let tested = self.plan.columns.iter().map(|column| &column.name);
        let mut names = tested.chain(self.columns.iter().map(|column| &column.name));
        match index.and_then(|index| names.nth(index)) {
            Some(name) => error.at(format_args!("Failed to read column {name}")),
            None => error,
        }
    }
}

/// Arrays that get more rows at their end.
struct Growing<'a> {
    columns: &'a [&'a Column],
    sizes: &'a [usize],
    arrays: Vec<Array>,
    /// The rows that are there, and those that have room.
    rows: usize,
    room: usize,
}

impl<'a> Growing<'a> {
    fn new(columns: &'a [&'a Column], sizes: &'a [usize]) -> Result<Growing<'a>> {
        Ok(Growing {
            columns,
            sizes,
            arrays: columns.iter().map(|column| room(column, 0)).collect::<Result<_>>()?,
            rows: 0,
            room: 0,
        })
    }

    /// Room for so many more rows, and for those that are to be expected if this share of `left` rows follows later.
    fn make_room(&mut self, count: usize, left: usize, share: f64) -> Result<()> {
        let needed = self.rows + count;
        // With a little more than that it is probably the last time.
        let later = (left as f64 * share * 1.06) as usize + LEAST_ROWS;
        let wished = (needed + later).max(self.room / 2 * 3).min(needed + left);
        // There may be no memory for what never comes.
        self.resize(wished).or_else(|_| self.resize(needed))
    }

    fn resize(&mut self, rows: usize) -> Result<()> {
        let larger = self.columns.iter().zip(self.sizes).zip(&self.arrays);
        let larger = larger.map(|((column, size), array)| {
            let mut larger = room(column, rows)?;
            let there = self.rows * size;
            larger.bytes_mut()[..there].copy_from_slice(&array.bytes()[..there]);
            Ok(larger)
        });
        self.arrays = larger.collect::<Result<_>>()?;
        self.room = rows;
        Ok(())
    }

    /// Where the values of the next rows belong.
    fn next(&mut self, count: usize) -> Vec<&mut [u8]> {
        let rows = self.rows..self.rows + count;
        self.rows = rows.end;
        let arrays = self.arrays.iter_mut().zip(self.sizes);
        arrays
            .map(|(array, size)| &mut array.bytes_mut()[rows.start * size..rows.end * size])
            .collect()
    }

    fn done(mut self) -> Result<(usize, Vec<Array>)> {
        let spare = self.room - self.rows;
        let largest = self.sizes.iter().max().copied().unwrap_or(0);
        if spare > self.rows / 4 && spare * largest > SPARE {
            self.resize(self.rows)?;
        }
        let arrays = self.arrays.into_iter().map(|array| array.first_rows(self.rows));
        Ok((self.rows, arrays.collect()))
    }
}

fn room(column: &Column, rows: usize) -> Result<Array> {
    Array::new(column.dtype(), &column.shape(rows))
}

/// Cut some bytes into parts of these sizes.
fn parts(mut bytes: &mut [u8], sizes: impl Iterator<Item = usize>) -> Vec<&mut [u8]> {
    let part = |size| bytes.split_off_mut(..size).expect("there is room for all of them");
    sizes.map(part).collect()
}

/// Fill `out` with the cells at these places, which are in order. Each cell has `size` bytes.
fn keep(cells: &[u8], size: usize, places: &[u32], out: &mut [u8]) {
    if out.len() == cells.len() {
        return out.copy_from_slice(cells);
    }
    fn sized<const N: usize>(cells: &[u8], places: &[u32], out: &mut [u8]) {
        let cells = cells.as_chunks::<N>().0;
        for (&place, out) in places.iter().zip(out.as_chunks_mut::<N>().0) {
            *out = cells[place as usize];
        }
    }
    match size {
        0 => {}
        1 => sized::<1>(cells, places, out),
        2 => sized::<2>(cells, places, out),
        4 => sized::<4>(cells, places, out),
        8 => sized::<8>(cells, places, out),
        _ => {
            for (&place, out) in places.iter().zip(out.chunks_exact_mut(size)) {
                out.copy_from_slice(&cells[place as usize * size..][..size]);
            }
        }
    }
}
