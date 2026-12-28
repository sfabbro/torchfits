//! An open image: from the corners of cutouts to their pixels.

use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use bolide_base::lock::{Lock, Once};
use bolide_base::memory::populate;
use bolide_base::{Array, DType, pool, recent, stores};

use crate::bands::Bands;
use crate::cards;
use crate::disk::{Bytes, Disk, First, Keep, Numbers, Reading, Store, in_parallel, merge, middle_of};
use crate::fits::Header;
use crate::index::{Index, LONG_TILE, Saved, Visit, WHOLE_INDEX, damaged_group};
use crate::kernels::{ALIGNMENT, Cell, Kernels, prefetch};
use crate::layout::{Coding, Layout, Rules};
use crate::numbers::{Request, Rows, Type};
use crate::outputs::Outputs;
use crate::plain::{Boxes, Piece};
use crate::plan::{Chunk, Job, Place, Segment, TileCell, places, split, walk};
use crate::rice::State;
use crate::tiles::{self, Kept, Ready, Room};
use crate::{Error, Result, file_error};

/// So many pixels are decoded before they are converted, so that they are still in the cache. The fastest kernel takes
/// 48 cells at once, and these are a multiple of that for cells of any size.
const PIXELS_AT_ONCE: usize = 3 << 14;
/// Cells that follow each other are decoded together, up to so many pixels.
const MOST_TOGETHER: usize = PIXELS_AT_ONCE / 48;
/// There are more of them only when the cells are large, and never many more than this.
const MOST_PIXELS: usize = 1 << 20;
/// A request is carried out in parts with about this many bytes of output, so that the bytes from the file are still in
/// the processor's cache when they are decoded.
const PART: usize = 1 << 20;
/// They are larger when every read is a round trip through a network.
const FAR_PART: usize = 1 << 22;
/// A request for so many bytes of a plain image takes less time from the mapped page cache than with reads, if it is
/// the only one, and if there are others. The second numbers are for a system that shows pages slowly.
const MAPPED_ALONE: [u64; 2] = [1 << 18, 1 << 20];
const MAPPED_WITH_OTHERS: [u64; 2] = [1 << 22, u64::MAX];
/// Otherwise a map only pays after so many requests, or after one if there are no others.
const READS_BEFORE_MAPPING: u64 = 3;
/// Of a file at the other end of a network, the system shows each page alone, even if it has them all. That takes as
/// long as several copies.
const READS_BEFORE_MAPPING_FROM_AFAR: u64 = 8;
/// Every thread gets several parts of a request, so that nobody waits long for the slowest one.
const PARTS_PER_THREAD: usize = 8;
/// When a part has taken as long as from a disk, but the page cache has the others, so many times all go on as before.
const MOST_LOOKS: usize = 4;
/// So many tiles without states are decoded side by side, unless their cells are large.
const VISITS_AT_ONCE: usize = 64;
/// Whole tiles are decoded in groups of about this many bytes.
const LARGEST_GROUP: u64 = 1 << 20;
/// Somebody who wants so many whole tiles gets them from their starts, side by side and without a look at their states.
const MANY_TILES: usize = 16;
/// Of more long tiles than this, a kernel decodes one cell each at a time, which is as quick as to scan them.
const MOST_SCANS: usize = 7;
/// The memory of a request is kept for the next ones of any image, but not if it is more than this, and only for so
/// many threads.
const LARGEST_SPARE: usize = 1 << 20;
const MOST_SPARE: usize = 64;
/// Another thread is only worth its start when there are so many more bytes to copy, or pixels to decode.
const COPIED_PER_THREAD: usize = 1 << 20;
const fn pixels_per_thread(coding: Coding, size: usize) -> usize {
    match coding {
        Coding::Plain(_) => COPIED_PER_THREAD / size,
        Coding::Rice | Coding::Hcompress { .. } => 1 << 17,
        Coding::Gzip { .. } | Coding::Plio { .. } => 1 << 14,
        Coding::Bzip2(_) => 1 << 12,
    }
}

/// So many tiles make the best use of a decoder, which takes several of them side by side. With one of HCOMPRESS_1, it
/// finds enough to do.
const fn tiles_side_by_side(coding: Coding) -> usize {
    match coding {
        Coding::Rice => 32,
        Coding::Gzip { .. } | Coding::Plio { .. } => 8,
        Coding::Plain(_) | Coding::Hcompress { .. } | Coding::Bzip2(_) => 1,
    }
}

/// How to open an image. The default is what `torchfits.open_image` does: the first image, a copy in memory once that pays, and
/// reads as the storage likes them.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    /// The HDU, counted from 0, or None for the one that the index is about, or for the first one that holds pixels of
    /// an image.
    pub hdu: Option<usize>,
    /// Where the header of this HDU starts in the file, if somebody knows it already.
    pub header: Option<u64>,
    /// A saved index. Without it, tiles are decoded from their starts until they were visited twice.
    pub index: Option<&'a Path>,
    /// Pixels per cell when there is no saved index. None lets the index choose.
    pub cell_px: Option<usize>,
    /// Which copy of the compressed image stays, once that has paid off.
    pub keep: Keep,
    /// How many reads there are at the same time, and how large they are.
    pub reading: Reading,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            hdu: None,
            header: None,
            index: None,
            cell_px: None,
            keep: Keep::Copied,
            reading: Reading::default(),
        }
    }
}

/// `bl_cost`: what a request takes when the index is complete and the image is not in memory.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Cost {
    /// Compressed bytes, and the number of ranges in which they are read.
    pub bytes: u64,
    pub requests: u64,
    /// Cells, and the pixels in them. A tile without cells counts as one, and so does a row of a cutout from an image
    /// that is not compressed.
    pub cells: u64,
    pub pixels: u64,
}

pub struct Image {
    layout: Arc<Layout>,
    index: Index,
    store: Store,
    /// Whole tiles that somebody has read more than once, unless nothing may stay.
    kept: Option<Kept>,
    /// The same for whole rows, since somebody has read a part of the image.
    bands: Once<Bands>,
    kernels: Lock<Kernels>,
    /// Whether somebody has put kernels of his own there, and wants to see them at work.
    has_guests: AtomicBool,
}

/// Where the parts of a request are decoded.
struct Scratch {
    chunk: Chunk,
    room: Room,
}

/// So many requests read a whole plain image from its file at this moment.
static AT_WORK: AtomicUsize = AtomicUsize::new(0);

/// One of them.
struct AtWork;

impl AtWork {
    /// Another one, and whether it is alone.
    fn begin() -> (AtWork, bool) {
        (AtWork, AT_WORK.fetch_add(1, Relaxed) == 0)
    }
}

impl Drop for AtWork {
    fn drop(&mut self) {
        AT_WORK.fetch_sub(1, Relaxed);
    }
}

/// What finished parts have left, for the next ones.
static SPARE: Lock<Vec<Scratch>> = Lock::new(Vec::new());

impl Scratch {
    fn new(cell_px: usize) -> Scratch {
        let Some(mut spare) = SPARE.lock().pop() else {
            return Scratch {
                chunk: Chunk::new(cell_px, PIXELS_AT_ONCE),
                room: Room::default(),
            };
        };
        spare.chunk.start(cell_px);
        spare
    }

    /// Leave it to the next one.
    fn end(self) {
        let mut spare = SPARE.lock();
        if spare.len() < MOST_SPARE {
            spare.push(self);
        }
    }

    /// Give back what is only good for more parts of the same request.
    fn forget_large_ones() {
        let is_small =
            |spare: &mut Scratch| spare.chunk.pixels.capacity() * size_of::<i32>() + spare.room.size() <= LARGEST_SPARE;
        let large: Vec<_> = SPARE.lock().extract_if(.., |spare| !is_small(spare)).collect();
        drop(large);
    }
}

/// Read the header and the table of an image, and its saved index if there is one.
fn find(disk: &Disk, options: &Options, rules: Rules) -> Result<(Layout, Index)> {
    // On shared storage, one round trip brings the index and the start of the image, where the header often is.
    // The next one brings the header and the states, or whatever is still missing.
    let saved = options
        .index
        .map(|path| disk.while_reading(1, || Saved::open(path, options.reading)))
        .transpose()?;
    let layout = match (&saved, options.header) {
        (Some(saved), _) => saved.disk.while_reading(WHOLE_INDEX, || {
            saved.check(disk, options.hdu)?;
            Layout::read(
                disk,
                Some(saved.head.hdu),
                saved.head.hdu,
                saved.head.range.start,
                rules,
            )
        })?,
        (None, Some(start)) => {
            let hdu = options.hdu.unwrap_or(0);
            Layout::read(disk, Some(hdu), hdu, start, rules)?
        }
        (None, None) => Layout::read(disk, options.hdu, 0, 0, rules)?,
    };
    let index = Index::new(&layout, options.cell_px, saved)?;
    Ok((layout, index))
}

impl Image {
    /// Open an image in the file with this name, which something like gzip can have packed as a whole.
    pub fn open(path: &Path, options: &Options) -> Result<Image> {
        let disk = || Disk::open(path, options.reading);
        let image = disk().and_then(|disk| Image::from(disk, options));
        let image = image.or_else(|error| match Disk::unpacked(disk)? {
            Some(disk) => Image::from(disk, options),
            None => Err(error),
        });
        image.map_err(|error| match error {
            Error::File(text) => file_error!("{}: {text}", path.display()),
            error => error,
        })
    }

    /// Read the header and the table. Everything else is read when it is first needed.
    pub fn from(disk: Disk, options: &Options) -> Result<Image> {
        Image::by_rules(disk, options, Rules::Cfitsio)
    }

    /// The same for somebody who chooses what the header means.
    pub fn by_rules(disk: Disk, options: &Options, rules: Rules) -> Result<Image> {
        let found = find(&disk, options, rules);
        if found.is_err() {
            // Another program may write the file right now.
            disk.look_at_file();
        }
        let (layout, index) = found?;
        let kept = (layout.is_compressed && options.keep != Keep::Nothing).then(Kept::default);
        let store = Store::new(disk, layout.span.clone(), options.keep, layout.is_compressed);
        Ok(Image {
            layout: Arc::new(layout),
            index,
            store,
            kept,
            bands: Once::new(),
            kernels: Lock::default(),
            has_guests: AtomicBool::new(false),
        })
    }

    pub fn layout(&self) -> &Arc<Layout> {
        &self.layout
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    /// The file, unless its bytes are in the memory of the caller.
    pub fn file(&self) -> Option<&File> {
        self.disk().file()
    }

    pub fn disk(&self) -> &Disk {
        self.store.disk()
    }

    /// Where the numbers are in the file, if [`Image::read`] has nothing to do but to turn their bytes. A disk can
    /// write them straight to memory that [`fits`](bolide_base::direct::Direct::fits) to that place.
    pub fn place(&self, to: Type, is_raw: bool) -> Option<u64> {
        let layout = &self.layout;
        let first = layout.tiles.first()?;
        let request = Request {
            layout,
            kernels: *self.kernels.lock(),
            to,
            is_raw,
            is_long: false,
            kept: None,
        };
        let is_plain = !layout.is_compressed && request.writer(0).keeps_bits(layout.kind);
        is_plain.then_some(first.start)
    }

    /// Whether the system seems to have all bytes of this image in memory. Then it does not matter in how many parts
    /// somebody reads it.
    pub fn is_near(&self) -> Result<bool> {
        self.store.disk().is_near(slice::from_ref(&self.layout.span))
    }

    /// About how many bytes of memory the image takes, without what is in [`Kept`] and [`Bands`], which have a limit of
    /// their own.
    pub fn memory(&self) -> usize {
        self.layout.memory() + self.index.memory() + self.store.copied() + self.disk().memory()
    }

    /// Complete the index, on up to `threads` threads. As for [`read`](Self::read), they are never more than
    /// [`pool::available`] says, and 0 counts as 1.
    pub fn build_index(&self, threads: usize) -> Result<()> {
        let threads = as_many_as_there_are(threads);
        let tiles: Vec<usize> = (0..self.layout.tiles.len()).collect();
        self.complete(&tiles, threads)
    }

    /// Complete the index and write it to a file, which may replace another index and nothing else.
    pub fn save_index(&self, path: &Path) -> Result<()> {
        Index::check_place(path)?;
        self.build_index(1)?;
        self.index.save(&self.layout, self.store.disk(), path)
    }

    /// The states of a tile, or None when it is not compressed with RICE_1.
    pub fn states(&self, tile: usize) -> Result<Option<&[State]>> {
        self.complete(&[tile], 1)?;
        Ok(self.index.states(tile))
    }

    /// Give these tiles, which are in the order of the image, the states that they do not have yet.
    fn complete(&self, tiles: &[usize], threads: usize) -> Result<()> {
        for &tile in tiles {
            self.layout.tile(tile)?;
        }
        self.index.load(&self.layout, tiles)?;
        let tiles = self.index.missing(&self.layout, tiles.iter().copied());
        if tiles.is_empty() {
            return Ok(());
        }
        let ranges = |tiles: &[usize]| tiles.iter().map(|&tile| self.layout.tiles[tile].range()).collect();
        let all = merge(ranges(&tiles), self.store.disk().gap());
        let bytes: u64 = all.iter().map(|range| range.end - range.start).sum();
        let held = self
            .store
            .pay(&(all[0].start..all[all.len() - 1].end), &all, First::Buys)?;
        let kernels = *self.kernels.lock();
        let groups = (bytes / LARGEST_GROUP) as usize + 1;
        let parts = tiles.chunks(tiles.len().div_ceil(groups));
        let parts = parts.map(|tiles| (tiles, merge(ranges(tiles), self.store.disk().gap())));
        let mut parts: Vec<_> = parts.collect();
        let threads_of_part = if parts.len() == 1 { threads } else { 1 };
        self.in_parts(threads, held, &mut parts, nothing, |tiles, bytes, chunk, _| {
            let ends = tiles.iter().map(|&tile| (tile, self.layout.grid.pixels(tile)));
            self.scan(&self.long_tiles(ends), bytes, &kernels, threads_of_part);
            let tiles = self.index.missing(&self.layout, tiles.iter().copied());
            tiles.chunks(self.visits_at_once()).try_for_each(|tiles| {
                let visit = |&tile: &usize| {
                    let range = self.layout.tiles[tile].range();
                    Visit {
                        tile,
                        stream: bytes.padded(range.start, range.end),
                        n_px: self.layout.grid.pixels(tile),
                        is_whole: false,
                    }
                };
                let visits: Vec<Visit> = tiles.iter().map(visit).collect();
                self.index
                    .visit(&self.layout, &kernels, &visits, &mut chunk.pixels, |_, _, _| Ok(()))
            })
        })
    }

    /// Those of these tiles that should be scanned before somebody reads their pixels up to these ends.
    fn long_tiles(&self, ends: impl Iterator<Item = (usize, usize)>) -> Vec<usize> {
        if self.layout.grid.pixels(0) < LONG_TILE || self.has_guests.load(Relaxed) {
            return Vec::new();
        }
        let is_worth_it = |&(tile, end): &(usize, usize)| self.index.is_worth_a_scan(&self.layout, tile, end);
        let tiles: Vec<usize> = ends.filter(is_worth_it).map(|(tile, _)| tile).collect();
        if tiles.len() > MOST_SCANS { Vec::new() } else { tiles }
    }

    /// Find the states of these tiles, which are in memory.
    fn scan(&self, tiles: &[usize], bytes: &Bytes, kernels: &Kernels, threads: usize) {
        for &tile in tiles {
            let range = self.layout.tiles[tile].range();
            let stream = bytes.padded(range.start, range.end);
            self.index.scan(&self.layout, kernels, tile, stream, threads);
        }
    }

    /// One cell of each of these tiles is in memory at a time.
    fn visits_at_once(&self) -> usize {
        VISITS_AT_ONCE.min(MOST_PIXELS / self.index.cell_px)
    }

    /// Change the kernels for all requests that start later. As long as one of them is no built-in one, all requests
    /// decode what they need.
    pub fn set_kernels(&self, change: impl FnOnce(&mut Kernels)) {
        let mut kernels = self.kernels.lock();
        change(&mut kernels);
        self.has_guests.store(kernels.has_guests(), Relaxed);
    }

    /// Take the kernels of another image.
    #[cfg(feature = "c")]
    pub(crate) fn take_kernels_of(&self, other: &Image) {
        let new = *other.kernels.lock();
        self.set_kernels(|kernels| *kernels = new);
    }

    /// The compressed bytes of a tile.
    pub fn stream(&self, tile: usize) -> Result<Vec<u8>> {
        let range = self.layout.tile(tile)?.range();
        let held = self.store.pay(&range, slice::from_ref(&range), First::Buys)?;
        let mut stream = Vec::new();
        let mut part = (&mut stream, vec![range.clone()]);
        self.in_parts(1, held, slice::from_mut(&mut part), nothing, |stream, bytes, _, _| {
            stream.extend_from_slice(bytes.get(range.clone()));
            Ok(())
        })?;
        Ok(stream)
    }

    /// Fill `out` with boxes of pixels, as numbers of the type `to`. `starts` holds the lowest pixel of every box, with
    /// a number for each axis, and `shape` is the size of all boxes. The type is a float, or the one that can hold all
    /// values of this image. When BSCALE and BZERO are left out (`is_raw`), it is the type of the stored numbers.
    ///
    /// Another program can write to the file meanwhile. If the image comes from a [file](bolide_base::File) that others
    /// know as well, whoever does all of this within [`steady`](bolide_base::steady::steady) gets the right numbers.
    /// Everybody else can ask [`Image::has_changed`] afterwards.
    pub fn read(
        &self,
        to: Type,
        is_raw: bool,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        out: &mut [u8],
    ) -> Result<()> {
        self.read_with(to, is_raw, starts, shape, threads, stores::pays(out), out)
    }

    /// The same for somebody who fills many outputs, and knows whether it is best to do that [past the caches of the
    /// processor](stores::pays_for_each).
    #[allow(clippy::too_many_arguments)]
    pub fn read_with(
        &self,
        to: Type,
        is_raw: bool,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        is_long: bool,
        out: &mut [u8],
    ) -> Result<()> {
        let size = to.size();
        self.layout.check_type(to, is_raw)?;
        self.layout.check_boxes(starts, shape)?;
        let outs = Outputs::together(starts.len() / shape.len(), shape, size, out)?;
        self.read_to(to, is_raw, starts, shape, threads, is_long, outs)
    }

    /// The same for boxes whose pixels can go to different places. The image has all of them, and numbers of this type,
    /// and each box has an output of its size.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_to(
        &self,
        to: Type,
        is_raw: bool,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        is_long: bool,
        outs: Outputs,
    ) -> Result<()> {
        if outs.bytes() == 0 {
            return self.look_at_file();
        }
        let (layout, threads) = (&self.layout, as_many_as_there_are(threads));
        if !outs.are_aligned(to.size()) {
            return Err(Error::Argument("the output is not aligned".to_string()));
        }
        let request = Request {
            layout,
            kernels: *self.kernels.lock(),
            to,
            is_raw,
            is_long,
            kept: self.kept.as_ref(),
        };
        if layout.is_compressed {
            let done = self.read_tiles(request, starts, shape, threads, outs);
            // An error can come from bytes of another version of the file.
            done.inspect_err(|_| drop(self.look_at_file()))
        } else {
            let done = self.read_plain(&request, starts, shape, threads, outs);
            self.store.check().and(done)
        }
    }

    /// The header of the image as it is in the file now: cards of 80 characters with nothing between them, and END as
    /// the last one. For a compressed image, it is the header that the image had before, and not that of the table that
    /// holds its tiles.
    pub fn header(&self) -> Result<String> {
        let header = Header::read(self.disk(), self.layout.head.start)?;
        let text = cards::text(&header, self.layout.is_compressed)?;
        self.look_at_file()?;
        Ok(text)
    }

    /// How many threads have enough to do with so many boxes of so many pixels each.
    pub(crate) fn threads_for(&self, boxes: usize, pixels: usize, size: usize) -> f64 {
        let coding = self
            .layout
            .tiles
            .first()
            .map_or(Coding::Plain(self.layout.kind), |tile| tile.coding);
        let pixels = match coding {
            Coding::Plain(_) | Coding::Rice | Coding::Hcompress { .. } => pixels,
            Coding::Gzip { .. } | Coding::Bzip2(_) | Coding::Plio { .. } => pixels.max(self.layout.grid.pixels(0)),
        };
        boxes as f64 * pixels as f64 / pixels_per_thread(coding, size) as f64
    }

    /// Let go of the bytes from which the image was opened. This is for an image that stays open without a request.
    pub fn rest(&self) {
        self.store.disk().rest();
    }

    /// Ask the system about the file, as every request does when it is done.
    pub fn look_at_file(&self) -> Result<()> {
        self.store.check()
    }

    /// Whether somebody has written to the file since the image was opened, as far as the last request has found out,
    /// or whether [nobody can know](bolide_base::File::is_young). What it has read can be from before that or from
    /// later. It is also true if a disk could not [show](bolide_base::lost) a part of the file, because zeros can have
    /// come from there. So open the image again then. For a file that somebody has in memory, it is always false.
    pub fn has_changed(&self) -> bool {
        self.store.disk().has_changed()
    }

    /// Whether nobody could know that somebody has written to the file since the image was opened, because it is
    /// [fresh](bolide_base::File::is_fresh). So open the image again for another request.
    pub fn is_fresh(&self) -> bool {
        self.store.disk().is_fresh()
    }

    /// The same as [`Image::read_to`] for the tiles of a compressed image.
    fn read_tiles(
        &self,
        request: Request,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        mut outs: Outputs,
    ) -> Result<()> {
        let grid = &self.layout.grid;
        let (places, width) = (places(grid, starts, shape), shape[shape.len() - 1]);
        let of_place = places[0].rows * width * request.to.size();
        // A box with several planes has a place for each of them.
        let mut jobs: Vec<Job> = outs.for_each(places, of_place);
        jobs.sort_unstable_by_key(|(place, _)| (place.y, place.x));
        let bands = match self.kept.is_some() && !request.is_raw && !self.has_guests.load(Relaxed) {
            true if Bands::are_for(width, grid.width) => Some(self.bands.get_or_init(|| Bands::new(grid))),
            true => self.bands.get(),
            false => None,
        };
        if let Some(bands) = bands {
            let decode = |rows: &Range<usize>, since| self.decode_rows(request, rows, since, threads);
            jobs = bands.read(request.to, jobs, width, threads, decode)?;
            if jobs.is_empty() {
                return self.store.check();
            }
        }
        self.do_jobs(request, jobs, width, threads)
    }

    /// Whole rows for [`Bands`], if there is room for them, or can be. An error does not matter here: a request finds
    /// it if it is about one of its tiles.
    fn decode_rows(&self, request: Request, rows: &Range<usize>, since: u64, threads: usize) -> Option<Array> {
        let (grid, kept) = (&self.layout.grid, self.kept.as_ref()?);
        let tiles = grid.tile_at(rows.start, 0)..grid.tile_at(rows.end - 1, grid.width - 1) + 1;
        let bytes = rows.len() * grid.width * request.to.size();
        // They take the place of their tiles, which nobody needs any more.
        let more = bytes.saturating_sub(kept.memory_of(tiles.clone()));
        if !recent::make_room_for(more, since) {
            return None;
        }
        let mut numbers = Array::new(DType::UInt8, &[bytes]).ok()?;
        let place = Place {
            y: rows.start,
            x: 0,
            rows: rows.len(),
            depth: 0,
        };
        let request = Request {
            is_long: false,
            kept: None,
            ..request
        };
        self.do_jobs(request, vec![(place, numbers.bytes_mut())], grid.width, threads)
            .ok()?;
        kept.let_go(tiles);
        (!self.has_changed()).then_some(numbers)
    }

    /// Fill the outputs of these jobs, which are in the order of the image, and all have rows of `width` pixels.
    fn do_jobs(&self, request: Request, jobs: Vec<Job>, width: usize, threads: usize) -> Result<()> {
        if self.layout.grid.pixels(0) < LONG_TILE {
            return self.decode_jobs(request, jobs, width, threads, None);
        }
        let places: Vec<Place> = jobs.iter().map(|(place, _)| *place).collect();
        let mut ends = Vec::new();
        walk(&self.layout.grid, &places, width, |tile, _, segments| {
            let end = segments.iter().map(|segment| segment.pixel + segment.n).max();
            ends.push((tile, end.unwrap_or(0)));
            Ok(())
        })?;
        if self.index.is_loading() {
            let tiles: Vec<usize> = ends.iter().map(|(tile, _)| *tile).collect();
            self.index.load(&self.layout, &tiles)?;
        }
        let tiles = self.long_tiles(ends.into_iter());
        if tiles.is_empty() {
            return self.decode_jobs(request, jobs, width, threads, None);
        }
        // As soon as their states are known, many cells of them are decoded side by side, and by several threads.
        let way = Way {
            has_many_tiles: false,
            ..self.way(&places, width)
        };
        let ranges = self.ranges(&places, width, way, &Ready::default(), self.store.disk().gap())?;
        let span = ranges[0].start..ranges[ranges.len() - 1].end;
        let held = match self.store.all(&span, middle_of(&span))? {
            None => self.store.pay(&span, &ranges, First::RentsAll)?,
            all => all,
        };
        let prepare = |jobs: &mut Vec<Job>| populate(jobs.iter_mut().map(|(_, out)| &mut **out));
        self.in_parts(1, held, &mut [(jobs, ranges)], prepare, |jobs, bytes, _, _| {
            self.scan(&tiles, bytes, &request.kernels, threads);
            self.decode_jobs(request, std::mem::take(jobs), width, threads, Some(bytes))
        })
    }

    /// The same without a look at how long the tiles are. The caller can have `loaded` the bytes that [`Image::ranges`]
    /// finds. Otherwise they come from the file.
    fn decode_jobs(
        &self,
        request: Request,
        jobs: Vec<Job>,
        width: usize,
        threads: usize,
        loaded: Option<&Bytes>,
    ) -> Result<()> {
        let (layout, size) = (&self.layout, request.to.size());
        let row_size = width * size;
        let bytes: usize = jobs.iter().map(|(_, out)| out.len()).sum();
        let (first, last) = (&jobs[0].0, &jobs[jobs.len() - 1].0);
        let first = layout.tiles[layout.grid.tile_at(first.y, first.x)];
        let last = layout.tiles[layout.grid.tile_at(last.y + last.rows - 1, last.x + width - 1)];
        let span = first.start.min(last.start)..first.range().end.max(last.range().end);
        // Tiles that are unpacked already need nothing from the file.
        let (mut ready, mut are_all_ready) = (Ready::default(), false);
        if let Some(kept) = self.kept.as_ref().filter(|kept| !kept.is_empty()) {
            let places: Vec<Place> = jobs.iter().map(|(place, _)| *place).collect();
            let tiles = self.touched(&places, width)?;
            ready = Ready::of(kept, &tiles);
            are_all_ready = ready.count() == tiles.len();
            if are_all_ready && (threads == 1 || bytes < COPIED_PER_THREAD) {
                let mut outputs: Vec<&mut [u8]> = jobs.into_iter().map(|(_, out)| out).collect();
                let done = ready.write(&request, &places, width, &mut outputs);
                return self.store.check().and(done);
            }
        }
        let nothing = Bytes::default();
        let mut held = match loaded {
            _ if are_all_ready => Some(&nothing),
            None => self.store.all(&span, middle_of(&span))?,
            loaded => loaded,
        };
        let pixels = match first.coding {
            _ if are_all_ready => bytes / size,
            Coding::Plain(_) | Coding::Rice | Coding::Hcompress { .. } => bytes / size,
            // Such a tile is decoded as a whole, however little of it is wanted.
            Coding::Gzip { .. } | Coding::Bzip2(_) | Coding::Plio { .. } => {
                let (grid, rows) = (&layout.grid, |place: &Place| place.y..place.y + place.rows);
                let touched = |(place, _): &Job| grid.touched(rows(place), place.x..place.x + width);
                jobs.iter().map(touched).sum::<usize>().saturating_mul(grid.pixels(0))
            }
        };
        let per_thread = if are_all_ready {
            COPIED_PER_THREAD / size
        } else {
            pixels_per_thread(first.coding, size)
        };
        let threads = threads.min(pixels / per_thread + 1);
        let mut parts = match threads {
            1 => 1,
            _ if are_all_ready => threads * PARTS_PER_THREAD,
            _ => self.parts_for(threads, first.coding, &jobs, width),
        };
        if held.is_none() {
            parts = parts.max(bytes.div_ceil(self.size_of_parts(&span, bytes)?));
        }
        let parts = split(self.rows_together(&jobs, width)?, jobs, row_size, parts);
        let parts: Vec<(Vec<Place>, Vec<&mut [u8]>)> = parts.into_iter().map(|jobs| jobs.into_iter().unzip()).collect();
        if self.index.is_loading() {
            let mut tiles = Vec::new();
            for (places, _) in &parts {
                tiles.extend(self.touched(places, width)?);
            }
            self.index.load(layout, &tiles)?;
        }
        let way = |places: &[Place]| {
            let way = self.way(places, width);
            // What the caller has loaded can lack the first bytes of a tile whose states are known.
            let has_many_tiles = way.has_many_tiles && loaded.is_none();
            Way { has_many_tiles, ..way }
        };
        // The whole request is planned before anything is read, to know what all of its reads would cost.
        let mut ranges = vec![Vec::new(); parts.len()];
        if held.is_none() {
            for (ranges, (places, _)) in ranges.iter_mut().zip(&parts) {
                *ranges = self.ranges(places, width, way(places), &ready, self.store.disk().gap())?;
            }
            held = self.store.pay(&span, &ranges.concat(), First::RentsAll)?;
        }
        let mut parts: Vec<_> = parts.into_iter().zip(ranges).collect();
        let prepare = |(_, outputs): &mut (_, Vec<&mut [u8]>)| populate(outputs.iter_mut().map(|out| &mut **out));
        let done = self.in_parts(
            threads,
            held,
            &mut parts,
            prepare,
            |(places, outputs), bytes, chunk, room| {
                let way = way(places);
                chunk.start(self.index.cell_px * way.together);
                let mut worker = Worker {
                    image: self,
                    request,
                    ready: &ready,
                    bytes,
                    outputs,
                    chunk,
                    room,
                    way,
                    visits: Vec::new(),
                    wanted: Vec::new(),
                    begins: Vec::new(),
                };
                walk(&layout.grid, places, width, |tile, pixels, segments| {
                    worker.add(tile, pixels, segments)
                })?;
                worker.visit()?;
                worker.decode()?;
                tiles::finish(&worker.request, bytes, worker.outputs, worker.room)
            },
        );
        self.store.check().and(done)
    }

    /// The number of parts for several threads. If there are enough tiles, each part has as many as a decoder makes the
    /// best use of.
    fn parts_for(&self, threads: usize, coding: Coding, jobs: &[Job], width: usize) -> usize {
        let (grid, most) = (&self.layout.grid, threads * PARTS_PER_THREAD);
        if jobs.len() >= most {
            return most;
        }
        let (mut rows_of_tiles, mut tiles) = (0, 0);
        for (place, _) in jobs {
            let rows = place.y..place.y + place.rows;
            rows_of_tiles += grid.touched(rows.clone(), 0..1);
            tiles += grid.touched(rows, place.x..place.x + width);
        }
        let full = tiles / tiles_side_by_side(coding);
        // A part ends where a row of tiles does. If one has enough of them, or if there are only a few rows, each is a
        // part.
        if tiles < MANY_TILES || rows_of_tiles <= full || rows_of_tiles < 2 * threads {
            return most;
        }
        full.clamp(threads, most)
    }

    /// So many rows go to the same thread: those of the tiles, or any if these are long and their states are known.
    fn rows_together(&self, jobs: &[Job], width: usize) -> Result<usize> {
        let grid = &self.layout.grid;
        if grid.pixels(0) < LONG_TILE {
            return Ok(grid.tile_height);
        }
        let places: Vec<Place> = jobs.iter().map(|(place, _)| *place).collect();
        let tiles = self.touched(&places, width)?;
        let are_known = tiles.iter().all(|&tile| self.index.states(tile).is_some());
        Ok(if are_known { 1 } else { grid.tile_height })
    }

    /// The size of the parts of a request for `bytes` bytes, which come from this range of the file.
    fn size_of_parts(&self, span: &Range<u64>, bytes: usize) -> Result<usize> {
        let disk = self.store.disk();
        // A small request is a single part. It makes no difference then, and the answer can take a read.
        let is_far = bytes > PART && !disk.is_near(slice::from_ref(span))? && disk.is_far();
        Ok(if is_far { FAR_PART } else { PART })
    }

    /// The same for an image that is not compressed. Its numbers go straight from the file to their places.
    fn read_plain(
        &self,
        request: &Request,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        mut outs: Outputs,
    ) -> Result<()> {
        let (layout, store, writer) = (&self.layout, &self.store, request.writer(0));
        let (bytes, size) = (outs.bytes(), request.to.size());
        let threads = threads.min(bytes / COPIED_PER_THREAD + 1);
        let boxes = Boxes::new(layout, starts, shape);
        let span = boxes.span();
        if let Some(bytes) = store.in_memory() {
            boxes.fetch(bytes);
        }
        let copy = |held: &Bytes, shows_all: bool, mut outs: Outputs| {
            let parts = if threads > 1 { threads * PARTS_PER_THREAD } else { 1 };
            let rows = (bytes / size / boxes.row).div_ceil(parts);
            let mut pieces = boxes.pieces(rows, size, &mut outs);
            let each = pieces.len().div_ceil(parts);
            let pieces = pool::far_apart(pieces.chunks_mut(each).collect(), threads);
            in_parallel(threads, pieces, |pieces| {
                if let (true, [(first, _), ..], [.., (last, _)]) = (shows_all, &*pieces, &*pieces) {
                    held.show(&(first.start..last.end));
                }
                boxes.copy(&writer, held, pieces);
                Ok(())
            })
        };
        if let Some(held) = store.all(&span, |sample, samples| boxes.place(sample, samples))? {
            return copy(held, false, outs);
        }
        let is_one = starts.len() == shape.len() && boxes.is_whole;
        if is_one {
            let (_work, is_alone) = AtWork::begin();
            let length = span.end - span.start;
            let [least, least_if_slow] = if is_alone { MAPPED_ALONE } else { MAPPED_WITH_OTHERS };
            let shows_quickly = length >= least && store.disk().shows_quickly(&span);
            let first = match (shows_quickly || length >= least_if_slow, is_alone) {
                _ if store.disk().is_remote() => First::Rents(READS_BEFORE_MAPPING_FROM_AFAR),
                (true, _) => First::Buys,
                (false, true) => First::Rents(1),
                (false, false) => First::Rents(READS_BEFORE_MAPPING),
            };
            if let Some(held) = store.pay(&span, slice::from_ref(&span), first)? {
                // Where the system shows pages slowly, threads that ask for many at once wait for each other.
                return copy(held, shows_quickly || is_alone && threads == 1, outs);
            }
            let (kind, turn) = (layout.kind, |numbers: &mut [u8]| writer.turn(numbers));
            let write = |stored: &[u8], out: &mut [u8]| {
                let (row, pitch) = (stored.len() / kind.size(), stored.len());
                writer.rows(
                    Rows {
                        stored,
                        row,
                        pitch,
                        out,
                    },
                    kind,
                );
            };
            let numbers = Numbers {
                sizes: (kind.size(), size),
                // Those that keep their bits need no other place than their own.
                turn: if writer.keeps_bits(kind) { Some(&turn) } else { None },
                write: &write,
                is_long: request.is_long,
            };
            if store.disk().read_whole(span.clone(), outs.one(), threads, &numbers)? {
                return Ok(());
            }
        }
        let mut rows = boxes.pieces(1, size, &mut outs);
        let ranges = |rows: &[Piece]| {
            merge(
                rows.iter().map(|(range, _)| range.clone()).collect(),
                store.disk().gap(),
            )
        };
        let held = match is_one {
            true => None,
            false => store.pay(&span, &ranges(&rows), First::RentsAll)?,
        };
        // In the order of the file, no two parts need the same bytes.
        rows.sort_unstable_by_key(|(range, _)| range.start);
        let mut parts = if threads > 1 { threads * PARTS_PER_THREAD } else { 1 };
        if held.is_none() {
            parts = parts.max(bytes.div_ceil(self.size_of_parts(&span, bytes)?));
        }
        let each = rows.len().div_ceil(parts);
        let parts = rows.chunks_mut(each).map(|rows| {
            let ranges = if held.is_none() { ranges(rows) } else { Vec::new() };
            (rows, ranges)
        });
        let mut parts: Vec<_> = parts.collect();
        let prepare = |rows: &mut &mut [Piece]| populate(rows.iter_mut().map(|(_, out)| &mut **out));
        self.in_parts(threads, held, &mut parts, prepare, |rows, bytes, _, _| {
            boxes.copy(&writer, bytes, rows);
            Ok(())
        })
    }

    /// What a request takes when the index is complete and the image is not in memory. To find out, tiles that nobody
    /// touched before get their states.
    pub fn explain(&self, starts: &[i64], shape: &[usize]) -> Result<Cost> {
        self.layout.check_boxes(starts, shape)?;
        let (mut places, width) = (places(&self.layout.grid, starts, shape), shape[shape.len() - 1]);
        places.sort_unstable_by_key(|place| place.y);
        self.complete(&self.touched(&places, width)?, 1)?;
        let way = Way {
            has_many_tiles: false,
            ..self.way(&places, width)
        };
        let ranges = self.ranges(&places, width, way, &Ready::default(), self.store.disk().gap())?;
        let mut cost = Cost {
            bytes: ranges.iter().map(|range| range.end - range.start).sum(),
            requests: ranges.len() as u64,
            cells: 0,
            pixels: 0,
        };
        let cell_px = self.index.cell_px * way.together;
        let (mut chunk, mut others) = (Chunk::new(cell_px, usize::MAX), Vec::new());
        walk(&self.layout.grid, &places, width, |tile, pixels, segments| {
            if self.layout.tiles[tile].coding != Coding::Rice {
                cost.pixels += tiles::locate(&self.layout, tile, segments, &mut others) as u64;
                return Ok(());
            }
            chunk.clear();
            chunk.add(tile, pixels, segments);
            cost.cells += chunk.cells.len() as u64;
            cost.pixels += chunk.n_px as u64;
            Ok(())
        })?;
        cost.cells += others.len() as u64;
        Ok(cost)
    }

    /// The tiles that a request touches, in the order of the image.
    fn touched(&self, places: &[Place], width: usize) -> Result<Vec<usize>> {
        let mut tiles = Vec::new();
        walk(&self.layout.grid, places, width, |tile, _, _| {
            tiles.push(tile);
            Ok(())
        })?;
        Ok(tiles)
    }

    /// How to decode the tiles for somebody who wants these places.
    fn way(&self, places: &[Place], width: usize) -> Way {
        let mut way = Way {
            has_many_tiles: false,
            together: 1,
        };
        let (grid, cell_px) = (&self.layout.grid, self.index.cell_px);
        if let Some(first) = places.first() {
            let rows: usize = places.iter().map(|place| place.rows).sum();
            way.has_many_tiles = rows * width / MANY_TILES >= grid.pixels(0);
            // So many pixels are next to each other in a tile. A cell takes about as long to begin as to decode 64
            // pixels that nobody wants. So the best cells are as long as the root of what is wanted, in cells.
            let rows_together = if width == grid.tile_width {
                first.rows.min(grid.tile_height)
            } else {
                1
            };
            let long = width.min(grid.tile_width) * rows_together;
            while (2 * way.together).pow(2) * cell_px <= long && 2 * way.together * cell_px <= MOST_TOGETHER {
                way.together *= 2;
            }
        }
        way
    }

    /// The states of a tile for somebody who wants these segments, if they are known and it is quicker to use them.
    fn states_for(&self, tile: usize, segments: &[Segment], way: Way) -> Option<&[State]> {
        let is_whole = || segments.iter().map(|segment| segment.n).sum::<usize>() >= self.layout.grid.pixels(tile);
        self.index.states(tile).filter(|_| !(way.has_many_tiles && is_whole()))
    }

    /// Where the bytes are that a request needs, but for the tiles that are `ready`. Ranges that are closer than `gap`
    /// become one.
    fn ranges(&self, places: &[Place], width: usize, way: Way, ready: &Ready, gap: u64) -> Result<Vec<Range<u64>>> {
        let mut ranges: Vec<Range<u64>> = Vec::new();
        if let [place] = places
            && ready.count() == 0
            && let Some(tiles) = self.layout.grid.whole_tiles(place, width)
        {
            // That is a part of a whole image. Its tiles are usually in the order of the file.
            for tile in &self.layout.tiles[tiles] {
                let next = tile.range();
                match ranges.last_mut() {
                    Some(last) if last.start <= next.start && next.start <= last.end.saturating_add(gap) => {
                        last.end = last.end.max(next.end);
                    }
                    _ => ranges.push(next),
                }
            }
            return Ok(merge(ranges, gap));
        }
        walk(&self.layout.grid, places, width, |tile, _, segments| {
            if ready.get(tile).is_none() {
                self.ranges_in_tile(tile, segments, way, &mut ranges);
            }
            Ok(())
        })?;
        Ok(merge(ranges, gap))
    }

    /// The bytes that these segments of a tile need.
    fn ranges_in_tile(&self, tile: usize, segments: &[Segment], way: Way, ranges: &mut Vec<Range<u64>>) {
        let place = &self.layout.tiles[tile];
        if place.coding != Coding::Rice {
            tiles::locate(&self.layout, tile, segments, ranges);
            return;
        }
        // Otherwise the tile is decoded from its start, and nobody knows where in its bytes that will end.
        let Some(states) = self.states_for(tile, segments, way) else {
            ranges.push(place.range());
            return;
        };
        let (start, cell_px) = (place.start, self.index.cell_px * way.together);
        ranges.extend(segments.iter().map(|segment| {
            let (first, end) = (segment.pixel / cell_px, (segment.pixel + segment.n).div_ceil(cell_px));
            let (from, to) = (way.state(states, first), way.state(states, end));
            start + u64::from(from.bit / 8)..start + u64::from(to.bit.div_ceil(8))
        }));
    }

    /// A cell for the kernel, and the state in which it should end. Its bytes start to move into the cache.
    fn prepare<'a>(&self, cell: &TileCell, way: Way, bytes: &'a Bytes) -> (Cell<'a>, State) {
        let tile = self.layout.tiles[cell.tile].range();
        let states = self.index.states(cell.tile).expect("only tiles with states have cells");
        let (from, to) = (way.state(states, cell.cell), way.state(states, cell.cell + 1));
        let first = from.bit / 8;
        let stream = bytes.padded(tile.start + u64::from(first), tile.end);
        prefetch(&stream[..(to.bit.div_ceil(8) - first) as usize]);
        (Cell::new(stream, from.later(8 * first)), to.later(8 * first))
    }

    /// Do the parts of a request: some work with ranges of the file, which are ignored when all tiles are `held` in
    /// memory. It gets a chunk that is empty, and room for other tiles. If the bytes come from a disk, another thread
    /// does what it can to `prepare` a part.
    ///
    /// The parts stay with the caller, because threads that free what another one has allocated wait for each other.
    fn in_parts<T: Send>(
        &self,
        threads: usize,
        held: Option<&Bytes>,
        parts: &mut [(T, Vec<Range<u64>>)],
        prepare: impl Fn(&mut T) + Sync,
        work: impl Fn(&mut T, &Bytes, &mut Chunk, &mut Room) -> Result<()> + Sync,
    ) -> Result<()> {
        let with_bytes = |part: &mut T, bytes: &Bytes| {
            let mut scratch = Scratch::new(self.index.cell_px);
            let result = work(part, bytes, &mut scratch.chunk, &mut scratch.room);
            // That says more than an error about zeros in a stream.
            bytes.check()?;
            result?;
            scratch.end();
            Ok(())
        };
        // As long as the page cache has everything, nobody waits for it. When a disk or a server turns out to have the
        // bytes of some parts, those that are left are read ahead.
        let (disk, only_one) = (self.store.disk(), parts.len() == 1);
        if held.is_none()
            && let Some(done) = disk.read_past_cache(threads, parts, &prepare, with_bytes)
        {
            Scratch::forget_large_ones();
            return done;
        }
        let is_near = || held.is_some() || only_one || disk.seems_near();
        let (mut done, mut left): (_, Vec<_>) = (Ok(()), parts.iter_mut().enumerate().collect());
        for _ in 0..MOST_LOOKS {
            if held.is_none() && !only_one {
                disk.look_again(left.iter().flat_map(|(_, (_, ranges))| ranges.clone()));
            }
            if done.is_err() || left.is_empty() || !is_near() {
                break;
            }
            let far = Mutex::new(Vec::new());
            done = in_parallel(threads, left, |(i, part)| {
                let (what, ranges) = &mut *part;
                if let Some(held) = held {
                    return with_bytes(what, held);
                }
                if only_one {
                    return with_bytes(what, &self.store.read(ranges.clone())?);
                }
                if is_near()
                    && let Some(bytes) = self.store.read_if_near(ranges.clone())?
                {
                    return with_bytes(what, &bytes);
                }
                far.lock().unwrap().push((i, part));
                Ok(())
            });
            left = far.into_inner().unwrap();
            left.sort_unstable_by_key(|(i, _)| *i);
        }
        if done.is_ok() && !left.is_empty() {
            let parts = left.into_iter();
            let parts = parts.map(|(_, (part, ranges))| (part, std::mem::take(ranges)));
            done = disk.read_ahead(threads, parts.collect(), |part| prepare(part), with_bytes);
        }
        Scratch::forget_large_ones();
        done
    }
}

/// The threads that a request gets when somebody asks for so many. Memory and work are shared out by this number, so it
/// is never larger than what the pool can give.
pub(crate) fn as_many_as_there_are(threads: usize) -> usize {
    if threads > 1 { threads.min(pool::available()) } else { 1 }
}

/// There is nothing to prepare.
fn nothing<T>(_: &mut T) {}

/// How a request decodes its tiles. What it plans to read depends on that.
#[derive(Clone, Copy)]
struct Way {
    /// Whether somebody wants about as many pixels as [`MANY_TILES`] have.
    has_many_tiles: bool,
    /// So many cells that follow each other are decoded as one.
    together: usize,
}

impl Way {
    /// The state in front of such a cell, or that after the last pixel of the tile.
    fn state(self, states: &[State], cell: usize) -> State {
        states[(cell * self.together).min(states.len() - 1)]
    }
}

/// Carries out one part of a request.
struct Worker<'a, 'o> {
    image: &'a Image,
    request: Request<'a>,
    ready: &'a Ready,
    bytes: &'a Bytes,
    outputs: &'a mut [&'o mut [u8]],
    chunk: &'a mut Chunk,
    room: &'a mut Room,
    way: Way,
    /// Tiles that are decoded from their starts, and what is wanted from all of them. That of each tile is in the order
    /// of its pixels, and begins at one of these places.
    visits: Vec<Visit<'a>>,
    wanted: Vec<Segment>,
    begins: Vec<usize>,
}

impl Worker<'_, '_> {
    /// Read what is wanted from a tile of `tile_px` pixels, now or together with others.
    fn add(&mut self, tile: usize, tile_px: usize, segments: &mut [Segment]) -> Result<()> {
        let layout = &self.image.layout;
        let place = layout.tile(tile)?;
        if place.coding != Coding::Rice {
            let ready = self.ready.get(tile);
            return tiles::read(
                &self.request,
                tile,
                ready,
                self.bytes,
                segments,
                self.outputs,
                self.room,
            );
        }
        let Some(states) = self.image.states_for(tile, segments, self.way) else {
            let is_whole = segments.iter().map(|segment| segment.n).sum::<usize>() >= tile_px;
            segments.sort_unstable_by_key(|segment| segment.pixel);
            let ends = segments.iter().map(|segment| segment.pixel + segment.n);
            let (range, n_px) = (place.range(), ends.max().unwrap_or(0));
            self.visits.push(Visit {
                tile,
                stream: self.bytes.padded(range.start, range.end),
                n_px,
                is_whole,
            });
            self.begins.push(self.wanted.len());
            self.wanted.extend_from_slice(segments);
            return if self.visits.len() < self.image.visits_at_once() {
                Ok(())
            } else {
                self.visit()
            };
        };
        for segment in &*segments {
            prefetch(&states[segment.pixel / self.chunk.cell_px() * self.way.together..][..1]);
        }
        let pieces: Vec<Segment>;
        let mut rest = &*segments;
        if tile_px > PIXELS_AT_ONCE {
            // This can take more than one chunk. In order of the pixels, the chunks have few cells in common.
            segments.sort_unstable_by_key(|segment| segment.pixel);
            pieces = segments
                .iter()
                .flat_map(|segment| self.chunk.pieces(*segment))
                .collect();
            rest = &pieces;
        }
        while !rest.is_empty() {
            rest = self.chunk.add(tile, tile_px, rest);
            if self.chunk.n_px >= PIXELS_AT_ONCE {
                self.decode()?;
            }
        }
        Ok(())
    }

    /// Decode the tiles without states from their starts, and put their values where they are wanted.
    fn visit(&mut self) -> Result<()> {
        let (visits, wanted) = (&self.visits, &self.wanted);
        // The next segment of each tile that is not complete yet, and where the last one ends.
        let mut next = std::mem::take(&mut self.begins);
        let ends: Vec<usize> = next.iter().skip(1).copied().chain([wanted.len()]).collect();
        // Between two calls of the kernel, nobody uses the pixels of the chunk.
        let (index, buffer) = (&self.image.index, &mut self.chunk.pixels);
        let (request, size) = (&self.request, self.request.to.size());
        let writers: Vec<_> = visits.iter().map(|visit| request.writer(visit.tile)).collect();
        index.visit(
            &self.image.layout,
            &request.kernels,
            visits,
            buffer,
            |i, first, stored| {
                let (end, segments) = (first + stored.len(), &wanted[next[i]..ends[i]]);
                for segment in segments.iter().take_while(|segment| segment.pixel < end) {
                    let (from, to) = (segment.pixel.max(first), end.min(segment.pixel + segment.n));
                    if from < to {
                        let at = segment.at + from - segment.pixel;
                        let out = &mut self.outputs[segment.place][at * size..][..(to - from) * size];
                        writers[i].integers(from, &stored[from - first..to - first], out)?;
                    }
                }
                let is_done = |segment: &&Segment| segment.pixel + segment.n <= end;
                next[i] += segments.iter().take_while(is_done).count();
                Ok(())
            },
        )?;
        next.clear();
        self.begins = next;
        self.visits.clear();
        self.wanted.clear();
        Ok(())
    }

    /// Decode the cells of the chunk, and put their values where they are wanted.
    fn decode(&mut self) -> Result<()> {
        let starts = self.run_kernel()?;
        let (chunk, size) = (&mut *self.chunk, self.request.to.size());
        let cell_px = chunk.cell_px();
        let Some(first) = chunk.cells.first() else {
            return Ok(());
        };
        let mut writer = self.request.writer(first.tile);
        for run in &chunk.runs {
            let (cell, skip) = (&chunk.cells[run.cell], run.skip);
            if cell.tile != writer.tile {
                writer = self.request.writer(cell.tile);
            }
            let stored = &chunk.pixels[starts[run.cell] + skip..][..run.n];
            let out = &mut self.outputs[run.place][run.at * size..][..run.n * size];
            writer.integers(cell.cell * cell_px + skip, stored, out)?;
        }
        chunk.clear();
        Ok(())
    }

    /// Decode the cells of the chunk, and check where they end. Returns where the pixels of each cell start.
    fn run_kernel(&mut self) -> Result<Vec<usize>> {
        let (image, way, bytes, chunk) = (self.image, self.way, self.bytes, &mut *self.chunk);
        let wanted = &chunk.cells;
        // All bytes are on their way to the cache when the first cell is decoded.
        let located: Vec<(Cell, State)> = wanted.iter().map(|cell| image.prepare(cell, way, bytes)).collect();

        let room = chunk.n_px + ALIGNMENT * (wanted.len() + 1);
        if chunk.pixels.len() < room {
            chunk.pixels.resize(room, 0);
        }
        let first = chunk.pixels.as_ptr().align_offset(ALIGNMENT * size_of::<i32>());
        let mut used = 0; // pixels, counted from the first one that is aligned
        let mut starts = vec![0; wanted.len()];
        // A kernel takes cells of one length at a time, and those at the end of a tile can be shorter than the others.
        let mut order: Vec<usize> = (0..wanted.len()).collect();
        order.sort_by_key(|&i| wanted[i].n_px);
        for group in order.chunk_by(|&i, &j| wanted[i].n_px == wanted[j].n_px) {
            let n_px = wanted[group[0]].n_px;
            let cells: Vec<Cell> = group.iter().map(|&i| located[i].0).collect();
            let mut ends = vec![NOWHERE; cells.len()];
            let pixels = &mut chunk.pixels[first + used..][..cells.len() * n_px];
            let kernels = &self.request.kernels;
            let is_damaged = kernels.rice_cells(&cells, image.layout.rice, n_px, pixels, &mut ends);
            for (&i, end) in group.iter().zip(ends) {
                let TileCell { tile, cell, .. } = wanted[i];
                if end != located[i].1 {
                    return Err(image.index.is_wrong_about(tile, cell));
                }
                starts[i] = first + used;
                used += n_px;
            }
            if is_damaged {
                let (from, to) = (wanted[group[0]].tile, wanted[group[group.len() - 1]].tile);
                return Err(damaged_group(from, to));
            }
            used = used.next_multiple_of(ALIGNMENT);
        }
        Ok(starts)
    }
}

/// No cell ends here, so a kernel that forgets to write a state is noticed.
const NOWHERE: State = State { bit: u32::MAX, last: 0 };
