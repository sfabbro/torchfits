//! Tables that are compressed in tiles of rows (section 10.3 of the FITS standard), as `fpack` writes them.
//!
//! Each row of the table in the file holds one tile: for every column the place of a block in the heap. The block has
//! the bytes that the column has in all rows of the tile, one row after the other, compressed with the codec in ZCTYPn.
//! Where a column has arrays of variable length, each of them is compressed on its own. Then the block has what the
//! rows say about the arrays before they were compressed, and after that a length and a place for each compressed
//! array.
//!
//! CFITSIO writes more than it reads: it says GZIP_2 for columns whose bytes it does not shuffle, such as complex
//! numbers. Here they are read as what they are.

mod pack;
mod restore;

use std::ops::Range;
use std::sync::Arc;

use bolide_base::recent::Recent;
use bolide_base::{Array, DType, Error, Result, pool};
use bolide_pack::wide::{Work, with_wide_vectors};
use torchfits_compat::cards::{self, Card};
use torchfits_compat::header::name;
use torchfits_tiles::blocks;

use super::cells::{Cells, How};
use super::layout::{Column, Element, Form, Table};
use super::read::{Bytes, Choice, Convert, Reader, Values};
use crate::about::number_in_name;
use crate::fits::Hdu;

pub use pack::Summary;

/// Compressed arrays are read and unpacked in pieces of about this size.
const PIECE: usize = 256 << 10;
/// It takes about as long to read so many bytes as to begin another read.
const GAP: usize = 4 << 10;
/// Whole tiles that are in memory at once take no more bytes than this, if there are several.
const MOST_TILES: usize = 256 << 20;
/// One thread unpacks so many blocks at once, because a core is faster when it goes on with several streams in turns.
/// All of them take no more bytes than this, if there are several.
const MOST_TOGETHER: usize = 6;
const MOST_TOGETHER_BYTES: usize = 16 << 20;

/// How a table is compressed.
pub struct Packed {
    /// The header of the table as it was.
    pub plain: Arc<Hdu>,
    /// The rows of a tile. The last one can have fewer.
    rows: usize,
    /// Bytes of a row of the file, and where the first one begins.
    row: usize,
    data: u64,
    heap: Range<u64>,
    /// Whether the file ends before the heap does.
    is_cut: bool,
    /// Bytes that the file has for this table at most, and those that the table had, as far as these can hold them.
    stored: u64,
    pub(super) unpacked: u64,
    columns: Vec<Stored>,
    /// Blocks of which somebody has had a part of the rows, or all of them more than once.
    recent: Recent<Key, Arc<Array>>,
}

/// How a column is compressed.
#[derive(Clone, Debug)]
struct Stored {
    codec: Codec,
    /// Where a row of the file says where the block is.
    place: Range<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Codec {
    Gzip,
    /// The same, after the first bytes of all numbers, then the second ones, and so on.
    ShuffledGzip,
    Rice,
}

/// A tile and a column.
type Key = (usize, usize);

/// Rows of one tile that somebody wants, by their places among all that are wanted.
#[derive(Clone)]
struct Part {
    tile: usize,
    at: Range<usize>,
}

/// What a tile has for a column in the heap, and room for what comes out of it.
struct Found<'a> {
    packed: Bytes<'a>,
    codec: Codec,
    room: Array,
}

impl Codec {
    /// What ZCTYPn says.
    fn from_name(name: &[u8]) -> Option<Codec> {
        match name {
            b"GZIP_1" | b"GZIP" => Some(Codec::Gzip),
            b"GZIP_2" => Some(Codec::ShuffledGzip),
            b"RICE_1" => Some(Codec::Rice),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Codec::Gzip => "GZIP_1",
            Codec::ShuffledGzip => "GZIP_2",
            Codec::Rice => "RICE_1",
        }
    }
}

/// How each error about a damaged table begins.
pub const DAMAGED: &str = "corrupt tile-compressed table";

/// What is wrong with a compressed table. Whoever knows the file puts its name in front.
pub fn corrupt(what: impl std::fmt::Display) -> Error {
    Error::File(format!("{DAMAGED}: {what}"))
}

/// Something is wrong with what a tile has for a column.
fn wrong(index: usize, part: &Part, what: &str) -> Error {
    corrupt(format_args!("tile {} of column {} {what}", part.tile + 1, index + 1))
}

/// The same card with another name. The `=` can stand right behind the old one, where it should not be.
fn renamed(card: &Card, name: &[u8]) -> Card {
    let rest = card[..8].iter().position(|&letter| letter == b'=').unwrap_or(8);
    let mut new = [b' '; 80];
    new[..name.len()].copy_from_slice(name);
    new[8..].copy_from_slice(&card[rest..][..72]);
    new
}

/// The header that `funpack` gives the table back.
pub fn plain_cards(cards: &[Card]) -> Result<Vec<Card>> {
    let find = |wanted: &[u8]| cards.iter().find(|card| name(card) == wanted);
    let integer = |card: Option<&Card>| {
        let (value, _) = cards::parse(cards::text(card?)).ok()?;
        cards::integer(&value).ok()
    };
    let needed = |wanted: &str| {
        let without = || corrupt(format_args!("missing {wanted} keyword"));
        find(wanted.as_bytes()).ok_or_else(without)
    };
    let sizes = [("NAXIS1", needed("ZNAXIS1")?), ("NAXIS2", needed("ZNAXIS2")?)];
    let fields = integer(find(b"TFIELDS")).unwrap_or(0).clamp(0, 999) as usize;
    let mut forms = vec![None; fields];
    for card in cards.iter().filter(|card| card.starts_with(b"ZFORM")) {
        if let Some(form) = number_in_name(card).and_then(|number| forms.get_mut(number - 1)) {
            form.get_or_insert(card);
        }
    }
    let of_column = |card: &Card| number_in_name(card).filter(|&number| number <= fields);
    // A heap that begins among the rows is that of the compressed table.
    let bytes = sizes.map(|(_, card)| integer(Some(card)).unwrap_or(0));
    let heap = integer(find(b"THEAP"));
    let is_ours = heap.is_none_or(|heap| heap >= bytes[0].saturating_mul(bytes[1]));

    let mut out = Vec::with_capacity(cards.len());
    for card in cards {
        let name = name(card);
        let form = card.starts_with(b"TFORM").then(|| of_column(card)).flatten();
        out.push(match name {
            b"ZTABLE" | b"ZTILELEN" | b"ZNAXIS1" | b"ZNAXIS2" | b"ZPCOUNT" | b"CHECKSUM" | b"DATASUM" => continue,
            b"THEAP" if !is_ours => continue,
            b"NAXIS1" => renamed(sizes[0].1, name),
            b"NAXIS2" => renamed(sizes[1].1, name),
            b"PCOUNT" => renamed(find(b"ZPCOUNT").unwrap_or(card), name),
            b"ZHECKSUM" => renamed(card, b"CHECKSUM"),
            b"ZDATASUM" => renamed(card, b"DATASUM"),
            _ if card.starts_with(b"ZFORM") || card.starts_with(b"ZCTYP") => match of_column(card) {
                Some(_) => continue,
                None => *card,
            },
            _ => match form {
                Some(number) => {
                    let without = || corrupt(format_args!("missing ZFORM{number} keyword"));
                    renamed(forms[number - 1].ok_or_else(without)?, name)
                }
                None => *card,
            },
        });
    }
    Ok(out)
}

impl Packed {
    /// Understand how the table `hdu` holds the one that `plain` describes. The file has `size` bytes.
    pub fn new(hdu: &Hdu, plain: Arc<Hdu>, size: u64) -> Result<Packed> {
        let integer = |name: &str| {
            let missing = || corrupt(format_args!("missing or invalid {name} keyword"));
            hdu.integer(name.as_bytes()).ok_or_else(missing)
        };
        let count = |number: i64, what: &str| usize::try_from(number).map_err(|_| corrupt(what));
        let what = "negative ZNAXIS1/ZNAXIS2";
        let rows = count(plain.rows, what)?;
        count(plain.row, what)?;
        let tile = count(integer("ZTILELEN")?, "ZTILELEN must be positive")?;
        if tile < 1 && rows > 0 {
            return Err(corrupt("ZTILELEN must be positive"));
        }
        let what = "compressed heap outside the data unit (THEAP/PCOUNT)";
        let more = count(hdu.integer(b"PCOUNT").unwrap_or(0), what)? as u64;
        let (packed_rows, packed_row) = (count(hdu.rows, what)?, count(hdu.row, what)?);
        // So a place in a row is a place in memory, too.
        let bytes = packed_rows.checked_mul(packed_row).ok_or_else(|| corrupt(what))? as u64;
        let heap = hdu
            .integer(b"THEAP")
            .map_or(Some(bytes), |heap| u64::try_from(heap).ok());
        let heap = heap.filter(|&heap| heap >= bytes).ok_or_else(|| corrupt(what))?;
        if packed_rows < rows.div_ceil(tile.max(1)) {
            return Err(corrupt(
                "fewer compressed rows than row tiles (NAXIS2 < ZNAXIS2 / ZTILELEN)",
            ));
        }

        let begins = hdu.data.start.checked_add(heap).ok_or_else(|| corrupt(what))?;
        let heap_size = heap_size(size.checked_sub(begins), heap - bytes, more)?;
        let stored = bytes.saturating_add(more).min(size);
        let heap_was = plain.integer(b"PCOUNT").and_then(|more| u64::try_from(more).ok());
        let was = (plain.rows as u64)
            .saturating_mul(plain.row as u64)
            .saturating_add(heap_was.unwrap_or(0));
        Ok(Packed {
            rows: tile.min(rows).max(1),
            row: packed_row,
            data: hdu.data.start,
            heap: begins..begins + heap_size,
            is_cut: heap > bytes && heap_size < more,
            stored,
            unpacked: was.min(most_unpacked(stored)),
            columns: stored_columns(hdu, packed_row)?,
            recent: Recent::default(),
            plain,
        })
    }

    /// Refuse sizes that no codec could reach. They would make a small file take all memory.
    fn check_size(&self, what: &str, bytes: u64, stored: u64) -> Result<()> {
        if bytes > stored.saturating_mul(4096).saturating_add(1 << 20) {
            return Err(corrupt(format_args!(
                "{what} = {bytes} bytes cannot come from {stored} compressed bytes"
            )));
        }
        Ok(())
    }

    /// See that the codecs fit to the columns of the table.
    pub fn check(&self, table: &Table) -> Result<()> {
        let width: usize = table.columns.iter().map(|column| column.cell.len()).sum();
        if self.columns.len() != table.columns.len() || width != table.row {
            return Err(corrupt("ZNAXIS1 does not match the column widths in ZFORMn"));
        }
        for (number, (column, stored)) in (1..).zip(table.columns.iter().zip(&self.columns)) {
            if stored.codec == Codec::Rice && !takes_rice(column) && !column.cell.is_empty() {
                return Err(corrupt(format_args!(
                    "RICE_1 is not valid for column {number} ({})",
                    column.name
                )));
            }
        }
        Ok(())
    }

    fn parts(&self, choice: &Choice<'_>) -> Vec<Part> {
        let (mut parts, mut start) = (Vec::new(), 0);
        while start < choice.len() {
            let row = choice.row(start);
            let tile = row / self.rows;
            let next = (tile + 1) * self.rows;
            let end = match choice {
                Choice::Span(..) => choice.len().min(start + next - row),
                Choice::List(rows) => start + rows[start..].partition_point(|&row| row < next),
            };
            parts.push(Part { tile, at: start..end });
            start = end;
        }
        parts
    }
}

/// The bytes of a heap that begins `gap` bytes behind the rows, where `there` are left in the file.
///
/// The standard counts the gap in PCOUNT. CFITSIO keeps the THEAP of the uncompressed table and writes the heap there,
/// with the heap alone in PCOUNT. So its heap goes on behind the end of the HDU, and `funpack` reads it.
fn heap_size(there: Option<u64>, gap: u64, more: u64) -> Result<u64> {
    if gap == 0 {
        // A tile behind the end of the file is an error only for whoever wants it.
        return Ok(more);
    }
    let there = there.ok_or_else(|| {
        corrupt("THEAP puts the heap past the end of the file (a THEAP gap that PCOUNT does not count?)")
    })?;
    if gap > more && there < more {
        return Err(corrupt(
            "the heap at THEAP (a THEAP gap that PCOUNT does not count, as fpack writes it) runs past the end of the file",
        ));
    }
    Ok(more.min(there).max(more.saturating_sub(gap)))
}

fn stored_columns(hdu: &Hdu, row: usize) -> Result<Vec<Stored>> {
    let mut codecs = vec![None; hdu.columns.len()];
    for card in hdu.header.cards().iter().filter(|card| card.starts_with(b"ZCTYP")) {
        if let Some(codec) = number_in_name(card).and_then(|number| codecs.get_mut(number - 1)) {
            codec.get_or_insert(card);
        }
    }
    let mut start = 0;
    let mut columns = Vec::with_capacity(codecs.len());
    for (number, (column, codec)) in (1..).zip(hdu.columns.iter().zip(codecs)) {
        let codec = match codec {
            // So does CFITSIO.
            None => Codec::ShuffledGzip,
            Some(card) => {
                let text = cards::parse(cards::text(card)).and_then(|(value, _)| cards::string(&value));
                let text = text.unwrap_or_default().to_ascii_uppercase();
                Codec::from_name(text.trim_ascii()).ok_or_else(|| {
                    let other = String::from_utf8_lossy(text.trim_ascii());
                    corrupt(format_args!("unsupported column compression ZCTYP '{other}'"))
                })?
            }
        };
        if column.tdatatype != -torchfits_compat::formats::TBYTE {
            return Err(corrupt(format_args!(
                "compressed column {number} is not a variable-length byte array"
            )));
        }
        let size = if column.format().contains(&b'Q') { 16 } else { 8 };
        columns.push(Stored {
            codec,
            place: start..start + size,
        });
        start += size;
    }
    if start > row {
        return Err(corrupt("compressed row narrower than its descriptors"));
    }
    Ok(columns)
}

/// A length and a place. Those of `P` have 32 bits without a sign, as CFITSIO writes them, and those of `Q` have a
/// sign. Some programs leave anything in the place of an array without values.
fn place(bytes: &[u8]) -> Option<(usize, usize)> {
    let number = |bytes: &[u8]| match bytes.try_into() {
        Ok(half) => Some(u32::from_be_bytes(half) as usize),
        Err(_) => usize::try_from(i64::from_be_bytes(bytes.try_into().ok()?)).ok(),
    };
    let (length, start) = bytes.split_at(bytes.len() / 2);
    match number(length)? {
        0 => Some((0, 0)),
        length => Some((length, number(start)?)),
    }
}

/// The most that so many compressed bytes can become. Deflate ends at 1032 to 1, and RICE_1 at about 205 to 1.
fn most_unpacked(packed: u64) -> u64 {
    packed.saturating_mul(1040).saturating_add(1024)
}

fn is_plausible(packed: usize, full: usize) -> bool {
    full as u64 <= most_unpacked(packed as u64)
}

/// A compressed block, whose numbers have a size of `unit` bytes, and exactly the room that it needs.
struct Block<'a> {
    packed: &'a [u8],
    codec: Codec,
    unit: usize,
    out: &'a mut [u8],
}

/// Unpack blocks, which become the bytes of their numbers as they are in a FITS file. An error comes with the number of
/// its block, and is that of the first one that has any.
fn unpack_each(blocks: Vec<Block>) -> Result<(), (usize, String)> {
    let is_shuffled = |block: &Block| block.codec == Codec::ShuffledGzip && matches!(block.unit, 2 | 4 | 8);
    let size = blocks
        .iter()
        .filter(|block| is_shuffled(block))
        .map(|block| block.out.len());
    let mut shuffled =
        Array::new(DType::UInt8, &[size.sum::<usize>()]).map_err(|error| (0, error.text().to_owned()))?;
    let mut rest = shuffled.bytes_mut();
    let (mut gzipped, mut numbers, mut sorted) = (Vec::with_capacity(blocks.len()), Vec::new(), Vec::new());
    let mut failed = None;
    for (number, block) in blocks.into_iter().enumerate() {
        if block.codec == Codec::Rice {
            if let Err(error) = blocks::rice_decode(block.packed, block.unit, block.out) {
                failed.get_or_insert((number, error.to_string()));
            }
            continue;
        }
        numbers.push(number);
        if is_shuffled(&block) {
            let (room, more) = std::mem::take(&mut rest).split_at_mut(block.out.len());
            gzipped.push((block.packed, room));
            sorted.push((block.unit, block.out));
            rest = more;
        } else {
            gzipped.push((block.packed, block.out));
        }
    }
    if let Err((at, error)) = blocks::gunzip_each(gzipped)
        && failed.as_ref().is_none_or(|&(first, _)| numbers[at] < first)
    {
        failed = Some((numbers[at], error.to_string()));
    }
    if let Some(failed) = failed {
        return Err(failed);
    }
    let mut rest = shuffled.bytes();
    for (unit, out) in sorted {
        let (bytes, more) = rest.split_at(out.len());
        with_wide_vectors(Unshuffle(bytes, unit, out));
        rest = more;
    }
    Ok(())
}

struct Unshuffle<'a>(&'a [u8], usize, &'a mut [u8]);

impl Work for Unshuffle<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        match self.1 {
            2 => unshuffle::<2>(self.0, self.2),
            4 => unshuffle::<4>(self.0, self.2),
            _ => unshuffle::<8>(self.0, self.2),
        }
    }
}

/// Put the bytes of each number together again.
#[inline(always)]
fn unshuffle<const N: usize>(shuffled: &[u8], out: &mut [u8]) {
    let n = shuffled.len() / N;
    let planes: [&[u8]; N] = std::array::from_fn(|byte| &shuffled[byte * n..][..n]);
    for (at, number) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        *number = std::array::from_fn(|byte| planes[byte][at]);
    }
}

/// How large the numbers are whose bytes are shuffled, or that RICE_1 packs.
fn unit(column: &Column) -> usize {
    match (column.element, column.form) {
        (Element::Number(DType::Complex64), Form::Array { .. }) => 8,
        // CFITSIO does not shuffle those of the rows.
        (Element::Number(DType::Complex64 | DType::Complex128), _) => 1,
        (Element::Number(dtype), _) => dtype.size(),
        _ => 1,
    }
}

fn takes_rice(column: &Column) -> bool {
    matches!(
        column.element,
        Element::Number(DType::UInt8 | DType::Int16 | DType::Int32)
    )
}

/// How many tiles of so many bytes are done together, so that all threads have something to do until the end.
fn tiles_at_once(size: usize, columns: usize, threads: usize) -> usize {
    (8 * threads)
        .div_ceil(columns.max(1))
        .min(MOST_TILES / size.max(1))
        .max(1)
}

/// Give each thread several blocks at once, when there are so many that all threads have something to do until the end.
/// `size` says how many bytes come out of one.
fn groups<T>(blocks: Vec<T>, threads: usize, size: impl Fn(&T) -> usize) -> Vec<Vec<T>> {
    let all: usize = blocks.iter().map(&size).sum();
    let share = if threads > 1 { all / (2 * threads) } else { all };
    let most = share.min(MOST_TOGETHER_BYTES);
    let (mut groups, mut bytes) = (Vec::<Vec<T>>::new(), 0);
    for block in blocks {
        bytes += size(&block);
        match groups.last_mut() {
            Some(group) if group.len() < MOST_TOGETHER && bytes <= most => group.push(block),
            _ => {
                bytes = size(&block);
                groups.push(vec![block]);
            }
        }
    }
    groups
}

/// A read of some rows of a compressed table.
struct Unpacker<'a> {
    reader: Reader<'a>,
    packed: &'a Packed,
    /// In their order, whatever was asked for.
    choice: Choice<'a>,
    parts: Vec<Part>,
    /// The rows of the file for the tiles from this one on.
    first: usize,
    places: Vec<u8>,
}

impl Reader<'_> {
    /// [`Reader::read`] for a compressed table.
    pub(super) fn unpack(&self, packed: &Packed, choice: Choice<'_>, columns: &[usize]) -> Result<Vec<Values>> {
        self.check(&choice)?;
        if columns.is_empty() {
            return Ok(Vec::new());
        }
        let Choice::List(rows) = choice else {
            return Unpacker::new(*self, packed, choice)?.read(columns);
        };
        if rows.is_sorted() {
            return Unpacker::new(*self, packed, choice)?.read(columns);
        }
        let mut order: Vec<_> = (0..rows.len()).collect();
        order.sort_by_key(|&at| rows[at]);
        let sorted: Vec<_> = order.iter().map(|&at| rows[at]).collect();
        let values = Unpacker::new(*self, packed, Choice::List(&sorted))?.read(columns)?;
        values.iter().map(|values| in_order(values, &order)).collect()
    }
}

/// Give row `i` the place `order[i]`.
fn in_order(values: &Values, order: &[usize]) -> Result<Values> {
    match values {
        Values::Same(array) => {
            let mut out = Array::new(array.dtype(), array.shape())?;
            let size = array.bytes().len() / order.len().max(1);
            if size > 0 {
                for (row, &at) in array.bytes().chunks_exact(size).zip(order) {
                    out.bytes_mut()[at * size..][..size].copy_from_slice(row);
                }
            }
            Ok(Values::Same(out))
        }
        Values::Ragged { values, offsets } => {
            let from = offsets.numbers::<i64>();
            let mut to = Array::new(DType::Int64, &[from.len()])?;
            let ends = to.numbers_mut::<i64>();
            ends[0] = 0;
            for (row, &at) in order.iter().enumerate() {
                ends[at + 1] = from[row + 1] - from[row];
            }
            for row in 1..ends.len() {
                ends[row] += ends[row - 1];
            }
            let mut out = Array::new(values.dtype(), values.shape())?;
            let size = values.dtype().size();
            for (row, &at) in order.iter().enumerate() {
                let bytes = &values.bytes()[from[row] as usize * size..from[row + 1] as usize * size];
                out.bytes_mut()[ends[at] as usize * size..][..bytes.len()].copy_from_slice(bytes);
            }
            Ok(Values::Ragged {
                values: out,
                offsets: to,
            })
        }
    }
}

impl<'a> Unpacker<'a> {
    fn new(reader: Reader<'a>, packed: &'a Packed, choice: Choice<'a>) -> Result<Unpacker<'a>> {
        let tiles = match choice.len() {
            0 => 0..0,
            n => choice.row(0) / packed.rows..choice.row(n - 1) / packed.rows + 1,
        };
        let start = packed.data + (tiles.start * packed.row) as u64;
        let end = packed.data + (tiles.end * packed.row) as u64;
        if end > reader.source.size() {
            return Err(corrupt("data unit is truncated"));
        }
        let parts = packed.parts(&choice);
        // A file that ends early still has its first tiles.
        let rows: usize = parts.iter().map(|part| rows_of(reader.table, packed, part.tile)).sum();
        let bytes = (rows as u64).saturating_mul(reader.table.row as u64);
        packed.check_size("the rows of the tiles read", bytes, packed.stored)?;
        Ok(Unpacker {
            reader,
            packed,
            choice,
            parts,
            first: tiles.start,
            places: reader.source.read_range(start..end)?,
        })
    }

    fn read(&self, columns: &[usize]) -> Result<Vec<Values>> {
        let table = self.reader.table;
        let n = self.choice.len();
        let mut values = Vec::with_capacity(columns.len());
        for &index in columns {
            let column = &table.columns[index];
            values.push(if column.is_ragged() {
                None
            } else {
                Some(Array::new(column.dtype(), &column.shape(n))?)
            });
        }
        // All tiles of all columns at once, because a table can have few of either.
        let mut jobs = Vec::new();
        for (&index, array) in columns.iter().zip(&mut values) {
            let Some(array) = array.as_mut().filter(|array| !array.bytes().is_empty()) else {
                continue;
            };
            let size = array.bytes().len() / n;
            let mut rest = array.bytes_mut();
            for part in &self.parts {
                let (out, more) = rest.split_at_mut(part.at.len() * size);
                jobs.push((index, part, out));
                rest = more;
            }
        }
        let threads = self.reader.threads;
        let groups = groups(jobs, threads, |&(index, part, _)| self.size(index, part));
        pool::run_each(groups, threads, |group| {
            let blocks = self.blocks(group.iter().map(|&(index, part, _)| (index, part)))?;
            let mut jobs = group.into_iter().zip(blocks);
            jobs.try_for_each(|((index, part, out), block)| self.fill(index, part, &block, out))
        })?;
        let mut most = self.reader.most();
        let values = values.into_iter().zip(columns);
        values
            .map(|(array, &index)| array.map_or_else(|| self.arrays(index, &mut most), |array| Ok(Values::Same(array))))
            .collect()
    }

    /// The values of a column in the rows that are wanted of one tile, of which this is the block.
    fn fill(&self, index: usize, part: &Part, block: &Array, out: &mut [u8]) -> Result<()> {
        let column = &self.reader.table.columns[index];
        let (how, width) = (How::new(column), column.cell.len());
        let size = out.len() / part.at.len();
        for run in self.choice.runs(part.at.clone()) {
            let first = run.first - part.tile * self.packed.rows;
            let cells = Cells {
                bytes: &block.bytes()[first * width..][..run.count * width],
                stride: width,
                repeat: column.repeat,
            };
            let out = &mut out[(run.at - part.at.start) * size..][..run.count * size];
            with_wide_vectors(Convert { how: &how, cells, out }).map_err(Error::File)?;
        }
        Ok(())
    }

    /// The bytes of the block that a tile has for a column.
    fn size(&self, index: usize, part: &Part) -> usize {
        let column = &self.reader.table.columns[index];
        let pair = if column.is_ragged() { 16 } else { 0 };
        rows_of(self.reader.table, self.packed, part.tile) * (column.cell.len() + pair)
    }

    /// What tiles have of columns: the bytes of their rows as they were, and for arrays of variable length also where
    /// the compressed ones are.
    fn blocks<'p>(&self, wanted: impl Iterator<Item = (usize, &'p Part)>) -> Result<Vec<Arc<Array>>> {
        let recent = &self.packed.recent;
        let (mut blocks, mut new, mut end) = (Vec::new(), Vec::new(), Ok(()));
        for (index, part) in wanted {
            let block = recent.get((part.tile, index));
            if block.is_none() {
                match self.find(index, part) {
                    Ok(found) => new.push((blocks.len(), index, part, found)),
                    Err(error) => {
                        // One of those before it can be wrong as well.
                        end = Err(error);
                        break;
                    }
                }
            }
            blocks.push(block);
        }
        let packed = new.iter_mut().map(|(_, index, _, found)| Block {
            packed: &found.packed,
            codec: found.codec,
            unit: unit(&self.reader.table.columns[*index]),
            out: found.room.bytes_mut(),
        });
        unpack_each(packed.collect()).map_err(|(at, error)| {
            let (_, index, part, _) = &new[at];
            wrong(*index, part, &format!("fails: {error}"))
        })?;
        end?;
        for (at, index, part, found) in new {
            let block = Arc::new(found.room);
            let was_whole = part.at.len() == rows_of(self.reader.table, self.packed, part.tile);
            let key = (part.tile, index);
            if !was_whole || recent.was_seen(key) {
                recent.keep(key, block.clone(), block.bytes().len(), !was_whole);
            }
            blocks[at] = Some(block);
        }
        Ok(blocks.into_iter().flatten().collect())
    }

    /// All of these blocks, for which the threads share the work.
    fn all_blocks(&self, wanted: Vec<(usize, &Part)>) -> Result<Vec<Arc<Array>>> {
        let mut blocks = vec![None; wanted.len()];
        let jobs = wanted.into_iter().zip(&mut blocks).collect();
        let threads = self.reader.threads;
        let groups = groups(jobs, threads, |&((index, part), _)| self.size(index, part));
        pool::run_each(groups, threads, |group| {
            let found = self.blocks(group.iter().map(|&(wanted, _)| wanted))?;
            for ((_, out), block) in group.into_iter().zip(found) {
                *out = Some(block);
            }
            Ok(())
        })?;
        Ok(blocks.into_iter().flatten().collect())
    }

    /// The block that a tile has for a column, and room for what comes out of it.
    fn find(&self, index: usize, part: &Part) -> Result<Found<'a>> {
        let packed = self.packed;
        let (column, stored) = (&self.reader.table.columns[index], &packed.columns[index]);
        let row = &self.places[(part.tile - self.first) * packed.row..][..packed.row];
        let heap = (packed.heap.end - packed.heap.start) as usize;
        let found = place(&row[stored.place.clone()])
            .filter(|&(length, start)| length > 0 && start.checked_add(length).is_some_and(|end| end <= heap));
        let (length, start) = found.ok_or_else(|| {
            let hint = " (the file ends before THEAP + PCOUNT: a THEAP gap that PCOUNT does not count, as fpack writes \
                        it, with the heap truncated?)";
            let hint = if packed.is_cut { hint } else { "" };
            wrong(index, part, &format!("has an invalid heap descriptor{hint}"))
        })?;
        let size = self.size(index, part);
        if !is_plausible(length, size) {
            let what = "declares more bytes than its compressed size can hold";
            return Err(wrong(index, part, what));
        }
        let start = packed.heap.start + start as u64;
        Ok(Found {
            packed: self.heap(start..start + length as u64)?,
            // What says where the arrays are is never shuffled.
            codec: if column.is_ragged() { Codec::Gzip } else { stored.codec },
            room: Array::new(DType::UInt8, &[size])?,
        })
    }

    /// Bytes of the heap, by their place in the file.
    fn heap(&self, range: Range<u64>) -> Result<Bytes<'a>> {
        if range.end > self.reader.source.size() {
            return Err(corrupt("heap extends past the end of the file"));
        }
        Bytes::of(self.reader.source, range)
    }

    /// The arrays of a column, for which the same holds as for [`Reader::arrays`].
    fn arrays(&self, index: usize, most: &mut usize) -> Result<Values> {
        let (table, packed) = (self.reader.table, self.packed);
        let column = &table.columns[index];
        let n = self.choice.len();
        let mut offsets = Array::new(DType::Int64, &[n + 1])?;
        let ends = offsets.numbers_mut::<i64>();
        ends.fill(0);
        let width = column.cell.len();
        let mut arrays = Vec::new();
        if width > 0 {
            let parts = self.parts.iter().map(|part| (index, part)).collect();
            for (part, block) in self.parts.iter().zip(self.all_blocks(parts)?) {
                for at in part.at.clone() {
                    let row = self.choice.row(at);
                    let array = self.place_of(column, &block, row - part.tile * packed.rows);
                    let array = array.map_err(|why| {
                        corrupt(format_args!("array of row {} of column {} {why}", row + 1, index + 1))
                    })?;
                    ends[at + 1] = ends[at] + array.count as i64;
                    arrays.push(array);
                }
            }
        }
        let total = ends[n] as usize;
        let left = total.checked_mul(column.dtype().size());
        *most = left.and_then(|bytes| most.checked_sub(bytes)).ok_or_else(|| {
            corrupt(format_args!(
                "the {total} values in the arrays of column {} cannot come from {} compressed bytes",
                index + 1,
                packed.stored
            ))
        })?;
        let mut values = Array::new(column.dtype(), &[total])?;

        let size = column.dtype().size();
        let (mut jobs, mut rest) = (Vec::new(), values.bytes_mut());
        for piece in pieces(&arrays, |array| array.bytes) {
            let count: usize = piece.iter().map(|array| array.count).sum();
            let (out, more) = std::mem::take(&mut rest).split_at_mut(count * size);
            jobs.push((piece, out));
            rest = more;
        }
        let codec = packed.columns[index].codec;
        pool::run_each(jobs, self.reader.threads, |(arrays, out)| {
            self.unpack_arrays(column, codec, arrays, out)
                .map_err(|error| error.at(format_args!("column {}", index + 1)))
        })?;
        Ok(Values::Ragged { values, offsets })
    }

    /// Where the array of a row of this block is, or why it cannot be there.
    fn place_of(&self, column: &Column, block: &Array, row: usize) -> Result<Stretch, &'static str> {
        let width = column.cell.len();
        let (said, found) = block.bytes().split_at(block.bytes().len() / (width + 16) * width);
        let there = place(&said[row * width..][..width]).zip(place(&found[row * 16..][..16]));
        let ((count, before), (bytes, start)) = there.ok_or("has a negative descriptor")?;
        let heap = (self.packed.heap.end - self.packed.heap.start) as usize;
        if bytes > 0 && start.checked_add(bytes).is_none_or(|end| end > heap) {
            return Err("lies outside the heap");
        }
        let size = column.element.bytes(count);
        let size = size.filter(|&size| is_plausible(bytes, size) && (bytes > 0 || size == 0));
        let size = size.ok_or("declares more bytes than its compressed size can hold")?;
        let count = if bytes == 0 { 0 } else { count };
        Ok(Stretch {
            count,
            size,
            before,
            start,
            bytes,
        })
    }

    /// Fill `out` with these arrays, one after the other.
    fn unpack_arrays(&self, column: &Column, codec: Codec, arrays: &[Stretch], out: &mut [u8]) -> Result<()> {
        let (how, size) = (How::new(column), column.dtype().size());
        let mut rest = out;
        self.each_array(column, codec, arrays, |array, bytes| {
            let (out, more) = std::mem::take(&mut rest).split_at_mut(array.count * size);
            rest = more;
            let cells = Cells {
                bytes,
                stride: array.size,
                repeat: array.count,
            };
            with_wide_vectors(Convert { how: &how, cells, out }).map_err(Error::File)
        })
    }

    /// Call `work` with the bytes of each of these arrays, but for empty ones.
    fn each_array(
        &self,
        column: &Column,
        codec: Codec,
        arrays: &[Stretch],
        mut work: impl FnMut(&Stretch, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let heap = self.packed.heap.start;
        let there = |array: &&Stretch| array.bytes > 0;
        let some: Vec<_> = arrays.iter().filter(there).collect();
        // Some were not worth it, and are there as they were.
        let is_packed = |array: &Stretch| array.bytes != array.size;
        let mut plain = Vec::new();
        // What is close to each other is read at once.
        for near in some.chunk_by(|a, b| b.start >= a.start + a.bytes && b.start - (a.start + a.bytes) <= GAP) {
            let (first, last) = (near[0], near[near.len() - 1]);
            let bytes = self.heap(heap + first.start as u64..heap + (last.start + last.bytes) as u64)?;
            let stored = |array: &Stretch| &bytes[array.start - first.start..][..array.bytes];
            for arrays in pieces(near, |array| array.size) {
                let packed = || arrays.iter().filter(|array| is_packed(array));
                plain.resize(plain.len().max(packed().map(|array| array.size).sum()), 0);
                let mut rest = &mut plain[..];
                let blocks = packed().map(|array| {
                    let (out, more) = std::mem::take(&mut rest).split_at_mut(array.size);
                    rest = more;
                    Block {
                        packed: stored(array),
                        codec,
                        unit: unit(column),
                        out,
                    }
                });
                unpack_each(blocks.collect()).map_err(|(_, error)| corrupt(format_args!("an array fails: {error}")))?;
                let mut rest = &plain[..];
                for array in arrays {
                    if is_packed(array) {
                        let (bytes, more) = rest.split_at(array.size);
                        rest = more;
                        work(array, bytes)?;
                    } else {
                        work(array, stored(array))?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// A compressed array.
#[derive(Clone, Copy)]
struct Stretch {
    /// Its values, the bytes that they take, and where those were in the heap of the table that was compressed.
    count: usize,
    size: usize,
    before: usize,
    /// Where it is in the heap, and how many bytes it takes there.
    start: usize,
    bytes: usize,
}

/// Several arrays at a time, which take about [`PIECE`] of these `bytes`.
fn pieces<T>(mut arrays: &[T], bytes: impl Fn(&T) -> usize) -> impl Iterator<Item = &[T]> {
    std::iter::from_fn(move || {
        let mut all = 0;
        let count = arrays.iter().take_while(|array| {
            let is_first = all == 0;
            all += bytes(array).max(1);
            is_first || all <= PIECE
        });
        let (piece, more) = arrays.split_at(count.count());
        arrays = more;
        (!piece.is_empty()).then_some(piece)
    })
}

fn rows_of(table: &Table, packed: &Packed, tile: usize) -> usize {
    packed.rows.min(table.rows - tile * packed.rows)
}
