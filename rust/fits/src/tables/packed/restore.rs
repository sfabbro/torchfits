//! The data of a compressed table as they were before, byte by byte. That is what `funpack` writes.

use std::ops::Range;

use bolide_base::{Array, Result, pool};

use super::super::cells::copy_cells;
use super::super::read::{Choice, Reader};
use super::{PIECE, Packed, Part, Unpacker, corrupt, pieces, tiles_at_once};

impl Packed {
    /// Where the heap was in the data, and where the data ended.
    pub fn old_heap(&self) -> Result<Range<u64>> {
        let wrong = || corrupt("invalid ZNAXISn, ZPCOUNT or THEAP");
        let size = |number: i64| u64::try_from(number).map_err(|_| wrong());
        let rows = size(self.plain.rows)?.checked_mul(size(self.plain.row)?);
        let more = size(self.plain.integer(b"PCOUNT").unwrap_or(0))?;
        let end = rows.and_then(|rows| rows.checked_add(more)).ok_or_else(wrong)?;
        let heap = size(self.plain.heap)?;
        if heap < end - more || heap > end {
            return Err(wrong());
        }
        self.check_size("ZNAXIS1 x ZNAXIS2 + ZPCOUNT", end, self.stored)?;
        Ok(heap..end)
    }
}

impl Reader<'_> {
    /// Give `write` the rows and the arrays that the table had, with their places in the data. The bytes that it never
    /// gets were not in use, and are 0.
    pub fn restore(&self, packed: &Packed, write: impl Fn(&[u8], u64) -> Result<()> + Sync) -> Result<()> {
        let table = self.table;
        let heap = packed.old_heap()?;
        let columns: Vec<_> = (0..table.columns.len())
            .filter(|&index| !table.columns[index].cell.is_empty())
            .collect();
        if columns.is_empty() {
            return Ok(());
        }
        let at_once = packed.rows * tiles_at_once(packed.rows * table.row, columns.len(), self.threads);
        for first in (0..table.rows).step_by(at_once) {
            let rows = Choice::Span(first, table.rows.min(first + at_once));
            let unpacker = Unpacker::new(*self, packed, rows)?;
            let wanted = |part| columns.iter().map(move |&index| (index, part));
            let blocks = unpacker.all_blocks(unpacker.parts.iter().flat_map(wanted).collect())?;
            let jobs = unpacker.parts.iter().flat_map(wanted).zip(&blocks);
            let ragged = jobs.filter(|((index, _), _)| table.columns[*index].is_ragged());
            pool::run_each(ragged.collect(), self.threads, |((index, part), block)| {
                unpacker.restore_arrays(index, part, block, &heap, &write)
            })?;

            // Rows are put together in pieces that stay in the cache.
            let near = (PIECE / table.row).max(1);
            let pieces = unpacker.parts.iter().enumerate().flat_map(|(tile, part)| {
                let count = part.at.len();
                (0..count)
                    .step_by(near)
                    .map(move |row| (tile, row..count.min(row + near)))
            });
            pool::run_each(pieces.collect(), self.threads, |(tile, rows): (usize, Range<usize>)| {
                let mut out = vec![0; rows.len() * table.row];
                for (&index, block) in columns.iter().zip(&blocks[tile * columns.len()..]) {
                    let cell = &table.columns[index].cell;
                    let cells = &block.bytes()[rows.start * cell.len()..rows.end * cell.len()];
                    copy_cells(cells, cell.len(), &mut out[cell.start..], table.row, cell.len());
                }
                let row = first + unpacker.parts[tile].at.start + rows.start;
                write(&out, (row * table.row) as u64)
            })?;
        }
        Ok(())
    }
}

impl Unpacker<'_> {
    /// The arrays of a column in a tile. Those that follow each other are written at once.
    fn restore_arrays(
        &self,
        index: usize,
        part: &Part,
        block: &Array,
        heap: &Range<u64>,
        write: impl Fn(&[u8], u64) -> Result<()>,
    ) -> Result<()> {
        let column = &self.reader.table.columns[index];
        let mut arrays = Vec::with_capacity(part.at.len());
        for row in 0..part.at.len() {
            let wrong = |why: &str| {
                let row = part.tile * self.packed.rows + row + 1;
                corrupt(format_args!("array of row {row} of column {} {why}", index + 1))
            };
            let array = self.place_of(column, block, row).map_err(wrong)?;
            let end = array.before.checked_add(array.size);
            if array.size > 0 && end.is_none_or(|end| end as u64 > heap.end - heap.start) {
                return Err(wrong("lies outside the heap that the table had"));
            }
            arrays.push(array);
        }
        let (mut run, mut start) = (Vec::new(), 0);
        for piece in pieces(&arrays, |array| array.bytes) {
            let done = self.each_array(column, self.packed.columns[index].codec, piece, |array, bytes| {
                if array.before != start + run.len() || run.len() >= PIECE {
                    write(&run, heap.start + start as u64)?;
                    run.clear();
                    start = array.before;
                }
                run.extend_from_slice(bytes);
                Ok(())
            });
            done.map_err(|error| error.at(format_args!("column {}", index + 1)))?;
        }
        write(&run, heap.start + start as u64)
    }
}
