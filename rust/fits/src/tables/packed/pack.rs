//! Compress a table in tiles of rows, as `fpack` does.
//!
//! Three things differ from what CFITSIO writes. All of its places have 64 bits. GZIP_1 is the name for columns whose
//! bytes are not shuffled, because `funpack` refuses them as GZIP_2. And the compressed arrays of a tile come before
//! the blocks that say where they are.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use bolide_base::lock::Lock;
use bolide_base::{Array, DType, Error, Result, pool};
use bolide_pack::deflate::{self, Wrapper};
use bolide_pack::wide::{Work, with_wide_vectors};
use torchfits_tiles::blocks;
use torchfits_tiles::encode::rice::Writer;

use super::super::cells::copy_cells;
use super::super::layout::{Column, Element};
use super::super::read::{Reader, with_bytes};
use super::{Codec, GAP, PIECE, place, takes_rice, tiles_at_once, unit};

/// Bytes for the length and the place of a block.
const DESCRIPTOR: usize = 16;
/// The smallest thing that gzip makes. What is not larger stays as it is.
const LEAST_GZIP: usize = 20;

/// What the header of the compressed table says.
pub struct Summary {
    /// How many tiles there are.
    pub tiles: usize,
    /// The rows of a tile.
    pub rows: usize,
    /// The bytes of the heap, which holds all blocks.
    pub heap: u64,
    /// The bytes of the longest block of each column.
    pub longest: Vec<usize>,
    /// ZCTYPn, the codec of each column.
    pub codecs: Vec<&'static str>,
}

/// A column of a tile.
#[derive(Default)]
struct Block {
    bytes: Vec<u8>,
    /// Its arrays of variable length, compressed one by one, and where the one of each row is.
    arrays: Vec<u8>,
    places: Vec<Range<usize>>,
}

/// The memory of a thread.
#[derive(Default)]
struct Room {
    cells: Vec<u8>,
    packer: Packer,
}

#[derive(Default)]
struct Packer {
    deflate: deflate::Packer,
    rice: Writer,
    shuffled: Vec<u8>,
    packed: Vec<u8>,
}

impl Reader<'_> {
    /// Compress the table in tiles of so many rows, with a codec for each column, and give `write` the data of the new
    /// one with their places.
    pub fn pack(
        &self,
        codecs: &[String],
        rows: usize,
        mut write: impl FnMut(&[u8], u64) -> Result<()>,
    ) -> Result<Summary> {
        let table = self.table;
        let count = table.columns.len();
        if codecs.len() != count {
            return Err(Error::Argument("one codec per column is required".into()));
        }
        if count == 0 || table.rows == 0 {
            return Err(Error::Argument("an empty table is not tile-compressed".into()));
        }
        if rows == 0 {
            return Err(Error::Argument("tile_rows must be positive".into()));
        }
        let codecs = (table.columns.iter().zip(codecs))
            .map(|(column, codec)| codec_for(column, codec))
            .collect::<Result<Vec<_>>>()?;

        let rows = rows.min(table.rows);
        let tiles = table.rows.div_ceil(rows);
        if table.row == 0 {
            self.check_empty(tiles, &Vec::from_iter(0..count))?;
        }
        let mut descriptors = Array::new(DType::UInt8, &[tiles, count, DESCRIPTOR])?;
        descriptors.bytes_mut().fill(0);
        let start = descriptors.bytes().len() as u64;
        let mut longest = vec![0; count];
        let mut heap = 0;

        let size = rows * table.row;
        let at_once = tiles_at_once(size, count, self.threads);
        let mut bytes = Array::new(DType::UInt8, &[(at_once * size).min(table.rows * table.row)])?;
        let left = AtomicUsize::new(self.most());
        let rooms: Lock<Vec<Room>> = Lock::default();
        let with_room = |work: &mut dyn FnMut(&mut Room) -> Result<()>| {
            let mut room = rooms.lock().pop().unwrap_or_default();
            let done = work(&mut room);
            rooms.lock().push(room);
            done
        };
        for first in (0..tiles).step_by(at_once) {
            let bytes = {
                let first = first * size;
                let bytes = bytes.bytes_mut();
                let end = bytes.len().min(table.rows * table.row - first);
                self.source
                    .read_at(&mut bytes[..end], table.data.start + first as u64)?;
                &bytes[..end]
            };
            let mut blocks: Vec<_> = (bytes.chunks(size.max(1)))
                .flat_map(|_| 0..count)
                .map(|_| Block::default())
                .collect();
            let jobs = blocks.iter_mut().enumerate().collect();
            pool::run_each(jobs, self.threads, |(job, block): (usize, &mut Block)| {
                let (tile, index) = (job / count, job % count);
                let cells = &bytes[tile * size..];
                let cells = &cells[..cells.len().min(size)];
                let first = (first + tile) * rows;
                with_room(&mut |room| {
                    *block = self.pack_block(index, codecs[index], (first, cells), room, &left)?;
                    Ok(())
                })
            })?;

            for block in blocks.iter_mut().filter(|block| !block.places.is_empty()) {
                write(&block.arrays, start + heap)?;
                for array in &block.places {
                    let at = if array.is_empty() { 0 } else { heap + array.start as u64 };
                    block.bytes.extend((array.len() as u64).to_be_bytes());
                    block.bytes.extend(at.to_be_bytes());
                }
                heap += block.arrays.len() as u64;
                block.arrays = Vec::new();
            }
            let jobs = blocks.iter_mut().filter(|block| !block.places.is_empty()).collect();
            pool::run_each(jobs, self.threads, |block: &mut Block| {
                with_room(&mut |room| {
                    block.bytes = room.packer.pack(&block.bytes, Codec::Gzip, 1).to_vec();
                    Ok(())
                })
            })?;

            let places = descriptors.bytes_mut()[first * count * DESCRIPTOR..].as_chunks_mut::<DESCRIPTOR>();
            for (job, (block, place)) in blocks.iter().zip(places.0).enumerate() {
                if block.bytes.is_empty() {
                    continue;
                }
                write(&block.bytes, start + heap)?;
                place[..8].copy_from_slice(&(block.bytes.len() as u64).to_be_bytes());
                place[8..].copy_from_slice(&heap.to_be_bytes());
                heap += block.bytes.len() as u64;
                let longest = &mut longest[job % count];
                *longest = block.bytes.len().max(*longest);
            }
        }
        write(descriptors.bytes(), 0)?;
        Ok(Summary {
            tiles,
            rows,
            heap,
            longest,
            codecs: codecs.iter().map(|codec| codec.name()).collect(),
        })
    }

    /// Compress a column in the rows of a tile, of which this is the number of the first one, and their bytes. If the
    /// column has arrays of variable length, the block has only what the rows say about them. All arrays together may
    /// have `left` bytes, because rows can have theirs at the same place.
    fn pack_block(
        &self,
        index: usize,
        codec: Codec,
        (first, rows): (usize, &[u8]),
        room: &mut Room,
        left: &AtomicUsize,
    ) -> Result<Block> {
        let table = self.table;
        let column = &table.columns[index];
        let width = column.cell.len();
        if width == 0 {
            return Ok(Block::default());
        }
        let Room { cells, packer } = room;
        cells.resize(rows.len() / table.row * width, 0);
        copy_cells(&rows[column.cell.start..], table.row, cells, width, width);
        if !column.is_ragged() {
            return Ok(Block {
                bytes: packer.pack(cells, codec, unit(column)).to_vec(),
                ..Block::default()
            });
        }
        let heap = (table.heap.end - table.heap.start) as usize;
        let place_of = |cell| {
            let (count, start) = place(cell)?;
            let end = start.checked_add(column.element.bytes(count)?)?;
            (end <= heap).then_some(start..end)
        };
        let mut places = Vec::with_capacity(cells.len() / width);
        for (row, cell) in (first + 1..).zip(cells.chunks_exact(width)) {
            places.push(place_of(cell).ok_or_else(|| {
                let name = &column.name;
                Error::File(format!(
                    "Invalid VLA geometry for column {name} row {row}: its array is not in a heap with {heap} bytes"
                ))
            })?);
        }
        let size = places
            .iter()
            .fold(0, |size: usize, place| size.saturating_add(place.len()));
        // The newest Rust calls it `try_update`, which older ones do not know.
        #[allow(deprecated)]
        let is_enough = left.fetch_update(Relaxed, Relaxed, |left| left.checked_sub(size));
        is_enough.map_err(|_| {
            Error::File(format!(
                "Invalid VLA geometry for column {}: many rows have their arrays at the same place, and together they \
                 are far longer than a heap with {heap} bytes",
                column.name
            ))
        })?;
        let mut arrays = Vec::new();
        self.each_array(&mut places, |bytes, place| {
            let start = arrays.len();
            let packed = match bytes.len() {
                ..=LEAST_GZIP if codec != Codec::Rice => bytes,
                _ => packer.pack(bytes, codec, unit(column)),
            };
            arrays.extend_from_slice(if packed.len() < bytes.len() { packed } else { bytes });
            *place = start..arrays.len();
        })?;
        Ok(Block {
            bytes: cells.clone(),
            arrays,
            places,
        })
    }

    /// Read the arrays in these parts of the heap, and call `work` with the bytes of each one and its place.
    fn each_array(&self, places: &mut [Range<usize>], mut work: impl FnMut(&[u8], &mut Range<usize>)) -> Result<()> {
        let heap = self.table.heap.start;
        let mut left = places;
        while let Some(first) = left.first() {
            // What is close to each other is read at once.
            let (first, mut end) = (first.start, first.end);
            let near = left[1..].iter().take_while(|next| {
                let is_near =
                    next.is_empty() || next.start >= end && next.start - end <= GAP && next.end - first <= PIECE;
                if is_near && !next.is_empty() {
                    end = next.end;
                }
                is_near
            });
            let count = 1 + near.count();
            let (near, more) = left.split_at_mut(count);
            with_bytes(self.source, heap + first as u64..heap + end as u64, |bytes| {
                for place in near {
                    let array = if place.start == place.end {
                        &[]
                    } else {
                        &bytes[place.start - first..place.end - first]
                    };
                    work(array, place);
                }
                Ok(())
            })?;
            left = more;
        }
        Ok(())
    }
}

/// The codec with this name, as the header says it for a column.
fn codec_for(column: &Column, name: &str) -> Result<Codec> {
    let wrong = |what: &str| Error::Argument(format!("column {}: {what}", column.name));
    let codec =
        Codec::from_name(name.as_bytes()).ok_or_else(|| wrong(&format!("unsupported column compression {name:?}")))?;
    if column.is_ragged() && column.element == Element::Bit {
        return Err(wrong("variable-length bit columns cannot be tile-compressed"));
    }
    if codec == Codec::Rice && !takes_rice(column) {
        return Err(wrong("RICE_1 is only for integers of 8, 16 and 32 bits"));
    }
    let is_shuffled = column.is_ragged() || unit(column) > 1;
    Ok(match codec {
        Codec::ShuffledGzip if !is_shuffled => Codec::Gzip,
        codec => codec,
    })
}

impl Packer {
    /// Compress numbers that take `size` bytes each, or any bytes.
    fn pack(&mut self, bytes: &[u8], codec: Codec, size: usize) -> &[u8] {
        let bytes = match codec {
            Codec::Rice => return blocks::rice_encode(bytes, size, &mut self.rice),
            Codec::ShuffledGzip if matches!(size, 2 | 4 | 8) => {
                self.shuffled.resize(bytes.len(), 0);
                with_wide_vectors(Shuffle(bytes, size, &mut self.shuffled));
                &self.shuffled
            }
            _ => bytes,
        };
        let most = deflate::Packer::most(bytes.len());
        if self.packed.len() < most {
            self.packed.resize(most, 0);
        }
        let size = self.deflate.pack(bytes, Wrapper::Gzip, &mut self.packed);
        &self.packed[..size.expect("there is room for all")]
    }
}

struct Shuffle<'a>(&'a [u8], usize, &'a mut [u8]);

impl Work for Shuffle<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        match self.1 {
            2 => shuffle::<2>(self.0, self.2),
            4 => shuffle::<4>(self.0, self.2),
            _ => shuffle::<8>(self.0, self.2),
        }
    }
}

/// Put the first bytes of all numbers first, then the second ones, and so on.
#[inline(always)]
fn shuffle<const N: usize>(bytes: &[u8], out: &mut [u8]) {
    let numbers = bytes.as_chunks::<N>().0;
    if numbers.is_empty() {
        return;
    }
    for (byte, plane) in out.chunks_exact_mut(numbers.len()).enumerate() {
        for (out, number) in plane.iter_mut().zip(numbers) {
            *out = number[byte];
        }
    }
}
