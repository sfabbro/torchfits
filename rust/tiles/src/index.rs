//! The cell index: decoder states inside the tiles, so that decoding can start near the pixels that are wanted.
//!
//! Every tile has a state at the start of each cell, and one more after its last pixel. A cell was decoded correctly
//! when its decoder ends in the state that comes next. The index fills itself: a tile gets its states from a saved
//! index when it is first touched, or without one when it is decoded for the second time. Those of a long tile are
//! found by a [`scan`], which takes less time than to decode it from its start. `rust/docs/index-format.md` describes
//! the file.

use std::fmt::Display;
use std::fs;
use std::io::{Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use bolide_base::lock::Once;
use bolide_base::publish::Draft;

use crate::disk::{Disk, Reading};
use crate::kernels::{Cell, FEW_CELLS, Kernels, PADDING, aligned, prefetch};
use crate::layout::{Coding, Layout};
use crate::rice::{State, unzigzag, wrap, zigzag};
use crate::{Error, Result, file_error, hash, scan};

/// The name of the format, and its version in the last byte.
const MAGIC: [u8; 8] = *b"BLCELLS\x02";
const HEAD: usize = 64;
/// Bytes that the directory has for each tile.
const ENTRY: usize = 8;

/// A cutout of 64 x 64 pixels needs two of these cells per row, one or two of twice the size, and so on.
const SMALLEST_CELL: usize = 64;
/// Larger cells would need large buffers and gain nothing.
const LARGEST_CELL: usize = 1 << 20;
/// Unless the caller chooses the size of the cells, the states of all tiles stay below this in memory.
const MOST_MEMORY: usize = 48 << 20;
/// Unless the caller chooses the size of the cells, the image has at least this many times the bytes of the file.
const IMAGE_PER_FILE: u64 = 10;

/// A tile with more pixels than this gets its states even from somebody who wants all of it.
const SMALL_TILE: usize = 1 << 16;
/// So many pixels are decoded before somebody sees them, so that they are still in the cache.
const AT_ONCE: usize = 1 << 15;
/// To decode a tile with so many pixels from its start takes longer than to [`scan`] it first.
pub const LONG_TILE: usize = 1 << 20;

/// On shared storage, so many bytes of a saved index are read at once.
pub const WHOLE_INDEX: u64 = 1 << 22;
/// Bytes that are fetched ahead in every tile, for the next cell or two.
const NEXT_BYTES: usize = 192;

/// A tile that is decoded from its start, because it has no states.
pub struct Visit<'a> {
    pub tile: usize,
    /// Its bytes, followed by the padding.
    pub stream: &'a [u8],
    /// Of its pixels, only so many from the start are wanted.
    pub n_px: usize,
    /// Whether these are all pixels of the tile, and nobody needs its states.
    pub is_whole: bool,
}

/// How far a visit has come.
struct Progress {
    state: State,
    /// The states of all cells so far, if they are wanted.
    noted: Option<Vec<State>>,
}

impl Progress {
    /// Go on to these states, which a kernel has found after every `n_px` pixels.
    fn go(&mut self, visit: &Visit, pixels: &[i32], n_px: usize, ends: &[State]) -> Result<()> {
        let bits = 8 * (visit.stream.len() - PADDING) as u64;
        for (end, pixels) in ends.iter().zip(pixels.chunks(n_px)) {
            // There is no saved state to compare with. But every cell takes some bits, and a kernel that does not
            // return its own last pixel is broken.
            if u64::from(end.bit) > bits || end.bit <= self.state.bit || Some(&end.last) != pixels.last() {
                return Err(file_error!("tile {}: the compressed data are damaged", visit.tile));
            }
            self.state = *end;
        }
        if let Some(states) = &mut self.noted {
            states.extend(ends);
        }
        // So many streams at once are more than the processor recognizes and fetches by itself.
        let next = &visit.stream[self.state.bit as usize / 8..];
        prefetch(&next[..next.len().min(NEXT_BYTES)]);
        Ok(())
    }
}

pub struct Index {
    pub cell_px: usize,
    /// Whether the caller chose the size of the cells.
    is_fixed: bool,
    /// Nothing at all for an image without any tiles that should have states.
    tiles: Vec<Once<Box<[State]>>>,
    /// The number of tiles that should have states and do not have them yet.
    missing: AtomicUsize,
    /// Which tiles were decoded before.
    visited: Vec<AtomicBool>,
    /// The number of all states so far.
    count: AtomicUsize,
    saved: Option<Saved>,
}

impl Index {
    /// An index that has no states yet. A saved one says how large its cells are.
    pub fn new(layout: &Layout, cell_px: Option<usize>, saved: Option<Saved>) -> Result<Index> {
        let block = layout.rice.block as usize;
        let is_fixed = cell_px.is_some();
        let saved = saved.filter(|saved| saved.head.cell_px > 0);
        let cell_px = saved.as_ref().map(|saved| saved.head.cell_px).or(cell_px);
        if let Some(cell_px) = cell_px.filter(|&px| px == 0 || px > LARGEST_CELL || !px.is_multiple_of(block)) {
            let text = format!("cell_px = {cell_px} is not a multiple of {block} between {block} and {LARGEST_CELL}");
            return Err(saved.map_or(Error::Argument(text.clone()), |saved| saved.error(&text)));
        }
        let automatic = || {
            let bytes = layout.grid.size() * size_of::<State>();
            let mut cell_px = SMALLEST_CELL;
            while bytes / cell_px > MOST_MEMORY && cell_px < LARGEST_CELL {
                cell_px *= 2;
            }
            cell_px
        };
        let tiles = if layout.with_rice > 0 { layout.tiles.len() } else { 0 };
        Ok(Index {
            cell_px: cell_px.unwrap_or_else(automatic),
            is_fixed,
            tiles: std::iter::repeat_with(Once::new).take(tiles).collect(),
            missing: AtomicUsize::new(layout.with_rice),
            visited: std::iter::repeat_with(AtomicBool::default).take(tiles).collect(),
            count: AtomicUsize::new(0),
            saved,
        })
    }

    /// Bytes that all states take.
    pub fn memory(&self) -> usize {
        self.count.load(Relaxed) * size_of::<State>()
    }

    /// The states of a tile. Cell `i` is between `[i]` and `[i + 1]`. None as long as nobody touched the tile, and
    /// always for a tile that is not compressed with RICE_1.
    pub fn states(&self, tile: usize) -> Option<&[State]> {
        self.tiles.get(tile)?.get().map(|states| &**states)
    }

    /// Whether [`Index::load`] can still find something.
    pub fn is_loading(&self) -> bool {
        self.saved.is_some() && self.missing.load(Relaxed) > 0
    }

    /// Those of these tiles that should have states and do not have them yet.
    pub fn missing(&self, layout: &Layout, tiles: impl Iterator<Item = usize>) -> Vec<usize> {
        let is_missing = |&tile: &usize| layout.tiles[tile].coding == Coding::Rice && self.states(tile).is_none();
        tiles.filter(is_missing).collect()
    }

    /// Whether it pays to [`scan`](Index::scan) this tile for somebody who wants its pixels up to `end`. Whoever wants
    /// only its first ones may be the only one who ever comes.
    pub fn is_worth_a_scan(&self, layout: &Layout, tile: usize, end: usize) -> bool {
        let n_px = layout.grid.pixels(tile);
        n_px >= LONG_TILE
            && layout.tile(tile).is_ok_and(|tile| tile.coding == Coding::Rice)
            && self.states(tile).is_none()
            && (end >= n_px / 2 || self.visited[tile].load(Relaxed))
    }

    /// Find the states of a long tile, whose stream comes with its padding. If that does not work out, the tile has
    /// none, and whoever decodes it from its start says what is wrong with it.
    pub fn scan(&self, layout: &Layout, kernels: &Kernels, tile: usize, stream: &[u8], threads: usize) {
        let n_px = layout.grid.pixels(tile);
        if let Some(states) = scan::states(stream, n_px, self.cell_px, layout.rice, kernels, threads) {
            self.set(tile, states);
        }
    }

    fn set(&self, tile: usize, states: Vec<State>) {
        // When two threads were at it, both found the same states.
        let count = states.len();
        if self.tiles[tile].set(states.into()).is_ok() {
            self.missing.fetch_sub(1, Relaxed);
            self.count.fetch_add(count, Relaxed);
        }
    }

    /// Decode tiles from their starts, and give their pixels to `see`, in pieces that follow each other in the tile:
    /// the place of the tile in `visits`, the number of the first pixel, and the pixels.
    ///
    /// The first visit of a tile ends after the last pixel that is wanted, because there may never be another one. The
    /// second visit goes on to the end of the tile and notes its states, and then there is no third. Those who want all
    /// of a small tile gain nothing from its states, and they may be the only ones who ever come.
    pub fn visit(
        &self,
        layout: &Layout,
        kernels: &Kernels,
        visits: &[Visit],
        buffer: &mut Vec<i32>,
        mut see: impl FnMut(usize, usize, &[i32]) -> Result<()>,
    ) -> Result<()> {
        let begin = |visit: &Visit| {
            let tile_px = layout.grid.pixels(visit.tile);
            let is_passing = visit.is_whole && tile_px <= SMALL_TILE;
            let is_last = !is_passing && (visit.n_px == tile_px || self.visited[visit.tile].swap(true, Relaxed));
            let end = if is_last {
                tile_px
            } else {
                tile_px.min(visit.n_px.next_multiple_of(self.cell_px))
            };
            let state = State::first(visit.stream, layout.rice);
            let noted = (end == tile_px && !is_passing).then(|| {
                let mut states = Vec::with_capacity(self.states_for(end));
                states.push(state);
                states
            });
            (end, Progress { state, noted })
        };
        // Where each visit ends, and how far it is.
        let (goals, mut paths): (Vec<usize>, Vec<Progress>) = visits.iter().map(begin).unzip();
        let is_noting = paths.iter().any(|path| path.noted.is_some());
        let (mut first, mut under_way) = (0, (0..visits.len()).collect::<Vec<_>>());
        let (mut cells, mut ends) = (Vec::new(), Vec::new());
        // All tiles go forward together, so that the kernel gets many cells at once.
        loop {
            under_way.retain(|&i| first < goals[i]);
            if under_way.len() < FEW_CELLS {
                break;
            }
            let left = |i: usize| goals[i] - first;
            let least = under_way.iter().map(|&i| left(i)).min().unwrap_or(0);
            let most = if is_noting {
                self.cell_px
            } else {
                AT_ONCE / under_way.len()
            };
            // The last cell of a tile can be shorter than the others. Then its tile goes on without them.
            let is_shorter = least < self.cell_px && under_way.iter().any(|&i| left(i) > least);
            let step = if least <= most && !is_shorter && under_way.iter().all(|&i| left(i) == least) {
                least
            } else {
                (least.min(most) / self.cell_px).max(1) * self.cell_px
            };
            let n_px = |i: usize| step.min(left(i));
            if is_shorter {
                under_way.sort_by_key(|&i| n_px(i));
            }
            for group in under_way.chunk_by(|&i, &j| n_px(i) == n_px(j)) {
                let n_px = n_px(group[0]);
                cells.clear();
                cells.extend(group.iter().map(|&i| Cell::new(visits[i].stream, paths[i].state)));
                ends.clear();
                ends.resize(group.len(), State::default());
                let pixels = aligned(buffer, group.len() * n_px);
                let is_damaged = kernels.rice_cells(&cells, layout.rice, n_px, pixels, &mut ends);
                for ((&i, end), pixels) in group.iter().zip(&ends).zip(pixels.chunks_exact(n_px)) {
                    paths[i].go(&visits[i], pixels, n_px, std::slice::from_ref(end))?;
                    see(i, first, pixels)?;
                }
                if is_damaged {
                    return Err(damaged_group(
                        visits[group[0]].tile,
                        visits[group[group.len() - 1]].tile,
                    ));
                }
            }
            first += step;
        }
        // The others go alone, which is quicker when it takes many cells at a time.
        for i in under_way {
            let mut first = first;
            while first < goals[i] {
                let n_px = AT_ONCE.max(self.cell_px).min(goals[i] - first);
                ends.clear();
                ends.resize(n_px.div_ceil(self.cell_px), State::default());
                let (Visit { tile, stream, .. }, pixels) = (&visits[i], aligned(buffer, n_px));
                let is_damaged = kernels.rice_run(stream, paths[i].state, layout.rice, self.cell_px, pixels, &mut ends);
                paths[i].go(&visits[i], pixels, self.cell_px, &ends)?;
                see(i, first, pixels)?;
                if is_damaged {
                    return Err(damaged_group(*tile, *tile));
                }
                first += n_px;
            }
        }
        for (Visit { tile, .. }, path) in visits.iter().zip(paths) {
            if let Some(states) = path.noted {
                self.set(*tile, states);
            }
        }
        Ok(())
    }

    /// The error when a cell ends in another state than the next one begins with. A saved index can be older than the
    /// tiles, because it knows nothing of the file but its header and its table.
    pub fn is_wrong_about(&self, tile: usize, cell: usize) -> Error {
        let text = format!("tile {tile}, cell {cell}: it does not end where the index says");
        match &self.saved {
            Some(saved) => saved.error(&format!("{text}. It may be older than the image, so save it again")),
            None => Error::File(text),
        }
    }

    /// The number of states of a tile with so many pixels.
    fn states_for(&self, n_px: usize) -> usize {
        n_px.div_ceil(self.cell_px) + 1
    }
}

/// A kernel does not say which of its cells is damaged.
pub fn damaged_group(from: usize, to: usize) -> Error {
    file_error!("tiles {from} to {to}: the kernel says that one of them is damaged")
}

/// A saved index, of which only the head has been read.
pub struct Saved {
    path: PathBuf,
    pub disk: Disk,
    pub head: Head,
}

/// What must match before the states can be used.
pub struct Head {
    pub file_size: u64,
    /// Where the header of the HDU and its table are in the FITS file, and a hash of these bytes.
    pub range: Range<u64>,
    pub fingerprint: u64,
    pub hdu: usize,
    /// 0 when the file has no states.
    pub cell_px: usize,
}

impl Head {
    fn to_bytes(&self) -> Vec<u8> {
        let numbers = [
            self.file_size,
            self.range.start,
            self.range.end,
            self.fingerprint,
            self.hdu as u64,
            self.cell_px as u64,
        ];
        let mut bytes = MAGIC.to_vec();
        bytes.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
        bytes.extend(hash(0, &bytes).to_le_bytes());
        bytes
    }

    fn from_bytes(bytes: &[u8; HEAD]) -> Head {
        let number = |i: usize| u64::from_le_bytes(bytes.as_chunks().0[i]);
        Head {
            file_size: number(1),
            range: number(2)..number(3),
            fingerprint: number(4),
            hdu: number(5) as usize,
            cell_px: number(6) as usize,
        }
    }
}

impl Saved {
    pub fn open(path: &Path, reading: Reading) -> Result<Saved> {
        let open = || {
            let disk = Disk::open(path, reading)?;
            // Together with the head, this reads the directory, or its first 8184 entries. On shared storage it reads
            // all states as well, unless there are very many, because that takes less time than one more round trip.
            let first = if disk.is_far() { WHOLE_INDEX } else { HEAD as u64 };
            let start = disk.read(0..disk.size.min(first))?;
            if !start.starts_with(&MAGIC) {
                return Err(file_error!("this is not a cell index of version {}", MAGIC[7]));
            }
            let head = start.first_chunk().map(Head::from_bytes);
            let head = head.filter(|head| start.starts_with(&head.to_bytes()));
            Ok(Saved {
                path: path.to_owned(),
                disk,
                head: head.ok_or_else(|| file_error!("it is damaged"))?,
            })
        };
        open().map_err(|error| file_error!("the index {}: {error}", path.display()))
    }

    pub fn error(&self, text: &str) -> Error {
        file_error!("the index {}: {text}", self.path.display())
    }

    /// Whether this index was made from this image. When it was, header and table are now in the window of `disk`.
    pub fn check(&self, disk: &Disk, hdu: Option<usize>) -> Result<()> {
        if let Some(hdu) = hdu.filter(|&hdu| hdu != self.head.hdu) {
            return Err(self.error(&format!("it is about HDU {}, and not HDU {hdu}", self.head.hdu)));
        }
        let is_same = disk.size == self.head.file_size
            && disk
                .read(self.head.range.clone())
                .is_ok_and(|bytes| hash(0, &bytes) == self.head.fingerprint);
        if is_same {
            Ok(())
        } else {
            Err(self.error("it belongs to another image"))
        }
    }
}

/// The file.
impl Index {
    /// Load the states of these tiles, which are in the order of the file, unless they are there already.
    pub fn load(&self, layout: &Layout, tiles: &[usize]) -> Result<()> {
        let Some(saved) = &self.saved else { return Ok(()) };
        let tiles = self.missing(layout, tiles.iter().copied());
        let (Some(first), Some(last)) = (tiles.first(), tiles.last()) else {
            return Ok(());
        };
        // Where the states of a tile start is in the entry of the tile before.
        let first = first.saturating_sub(1);
        let [from, to, states] = [first, last + 1, layout.tiles.len()].map(|tile| (HEAD + ENTRY * tile) as u64);
        let read = || {
            let directory = saved.disk.read(from..to)?;
            let entry = |tile: usize| -> [u32; 2] {
                let entry: &[u8; ENTRY] = &directory.as_chunks().0[tile - first];
                [0, 1].map(|i| u32::from_le_bytes(entry.as_chunks().0[i]))
            };
            let damaged = |tile: usize| file_error!("tile {tile}: it is damaged");
            let mut ranges = Vec::with_capacity(tiles.len());
            for &tile in &tiles {
                let start = if tile == 0 { 0 } else { entry(tile - 1)[0] };
                let end = entry(tile)[0];
                if start >= end {
                    return Err(damaged(tile));
                }
                ranges.push(states + u64::from(start)..states + u64::from(end));
            }
            let bytes = saved.disk.read_many(ranges.clone())?;
            for (&tile, range) in tiles.iter().zip(ranges) {
                let packed = bytes.get(range);
                let is_whole = hash(tile as u64, packed) as u32 == entry(tile)[1];
                let states = if is_whole {
                    self.unpack(layout, tile, packed)
                } else {
                    None
                };
                self.set(tile, states.ok_or_else(|| damaged(tile))?);
            }
            Ok(())
        };
        read().map_err(|error| saved.error(&error.to_string()))
    }

    /// Write a complete index to a file. Unless the caller chose the size of the cells, they become larger until the
    /// file is small enough. When it never is, it holds no states, and tells only where the image is.
    pub fn save(&self, layout: &Layout, disk: &Disk, path: &Path) -> Result<()> {
        let tiles: u64 = layout.tiles.iter().map(|tile| u64::from(tile.len)).sum();
        let most = if self.is_fixed {
            u64::MAX
        } else {
            (layout.head.end - layout.head.start + tiles) / IMAGE_PER_FILE - HEAD as u64
        };
        let mut found = (0, Vec::new());
        let has_cells = layout.tiles.iter().any(|tile| tile.coding == Coding::Rice);
        for step in (0..).map(|i| 1 << i).take_while(|_| has_cells) {
            let cell_px = self.cell_px * step;
            let body = self.pack(layout, step);
            if let Some(body) = body.filter(|body| body.len() as u64 <= most) {
                found = (cell_px, body);
                break;
            }
            if self.is_fixed {
                let text = format!("an index with cells of {cell_px} pixels would be larger than 4 GB");
                return Err(Error::Argument(text));
            }
            if cell_px >= layout.grid.pixels(0) || 2 * cell_px > LARGEST_CELL {
                break;
            }
        }
        let head = Head {
            file_size: disk.size,
            range: layout.head.clone(),
            fingerprint: hash(0, &disk.read(layout.head.clone())?),
            hdu: layout.hdu,
            cell_px: found.0,
        };
        // Many threads, processes and machines can write the same index, and nobody should ever find half of one.
        let write = || {
            let (draft, mut file) = Draft::new(path, true, ".tmp")?;
            file.write_all(&[head.to_bytes(), found.1].concat())?;
            draft.publish(file, false)
        };
        write().map_err(|error| not_written(path, error))
    }

    /// Whether an index may be written here. A slip like `save_index("image.fits")` should cost nobody the image, so
    /// what is there already has to be an index, of any version, that somebody may write.
    pub fn check_place(path: &Path) -> Result<()> {
        // When nothing is there, or no file, `save` finds out.
        let Some(about) = fs::metadata(path).ok().filter(fs::Metadata::is_file) else {
            return Ok(());
        };
        let name = &MAGIC[..MAGIC.len() - 1];
        let mut start = Vec::new();
        let read = fs::File::open(path).and_then(|file| file.take(name.len() as u64).read_to_end(&mut start));
        read.map_err(|error| not_written(path, error))?;
        if start != name {
            return Err(not_written(path, "this file is no index, and stays as it is"));
        }
        if about.permissions().readonly() {
            return Err(not_written(path, "nobody may write this file, and it stays as it is"));
        }
        Ok(())
    }

    /// The directory and the states of all tiles, for cells that are `step` times as large as those of this index.
    /// None when the states take more than 4 GB.
    fn pack(&self, layout: &Layout, step: usize) -> Option<Vec<u8>> {
        let (mut directory, mut packed) = (Vec::with_capacity(ENTRY * layout.tiles.len()), Vec::new());
        for tile in 0..layout.tiles.len() {
            let start = packed.len();
            if let Some([first, rest @ ..]) = self.states(tile) {
                write_number(&mut packed, zigzag(first.last));
                let (mut before, mut length) = (*first, 0);
                for cell in rest.chunks(step) {
                    let state = cell[cell.len() - 1];
                    let bits = state.bit - before.bit;
                    write_number(&mut packed, zigzag(bits.wrapping_sub(length) as i32));
                    write_number(&mut packed, zigzag(state.last.wrapping_sub(before.last)));
                    (before, length) = (state, bits);
                }
            }
            directory.extend(u32::try_from(packed.len()).ok()?.to_le_bytes());
            directory.extend((hash(tile as u64, &packed[start..]) as u32).to_le_bytes());
        }
        directory.extend(packed);
        Some(directory)
    }

    /// The states of a tile, or None when they are not possible.
    fn unpack(&self, layout: &Layout, tile: usize, mut packed: &[u8]) -> Option<Vec<State>> {
        let (rice, most_bits) = (layout.rice, 8 * u64::from(layout.tiles[tile].len));
        let mut state = State {
            bit: rice.first_bits(),
            last: unzigzag(read_number(&mut packed)?),
        };
        let (count, mut length) = (self.states_for(layout.grid.pixels(tile)), 0_u32);
        let mut states = Vec::with_capacity(count);
        states.push(state);
        // A pixel is no wider than the image says.
        let mut is_possible = wrap(state.last as u32, rice.bytepix) == state.last;
        for _ in 1..count {
            length = length.wrapping_add(unzigzag(read_number(&mut packed)?) as u32);
            state.bit = state.bit.checked_add(length)?;
            state.last = state.last.wrapping_add(unzigzag(read_number(&mut packed)?));
            // Every cell takes some bits.
            is_possible &= length > 0 && wrap(state.last as u32, rice.bytepix) == state.last;
            states.push(state);
        }
        (is_possible && u64::from(state.bit) <= most_bits && packed.is_empty()).then_some(states)
    }
}

fn not_written(path: &Path, why: impl Display) -> Error {
    file_error!("writing the index {}: {why}", path.display())
}

/// Seven bits per byte, the lowest first. The highest bit says that more follow.
fn write_number(bytes: &mut Vec<u8>, mut number: u32) {
    while number >= 0x80 {
        bytes.push(number as u8 | 0x80);
        number >>= 7;
    }
    bytes.push(number as u8);
}

#[inline]
fn read_number(bytes: &mut &[u8]) -> Option<u32> {
    let mut number = 0;
    for shift in (0..u32::BITS).step_by(7) {
        let byte;
        (byte, *bytes) = bytes.split_first()?;
        number |= u32::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(number);
        }
    }
    None
}
