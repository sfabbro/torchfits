//! Tiles without cells: plain numbers, of which only the wanted ones are read, and tiles that can only be decoded as a
//! whole. `image` calls [`locate`] to find out which bytes a tile needs, [`read`] once they are there, and [`finish`]
//! at the end, because some tiles are decoded together.

use std::ops::Range;
use std::sync::Arc;

use bolide_base::recent::{self, Recent};
use bolide_pack::bzip2;
use bolide_pack::deflate::{self, Job, Jobs, Trouble, Wrapper};
use bolide_pack::wide::{Work, with_wide_vectors};

use crate::disk::Bytes;
use crate::kernels::prefetch;
use crate::layout::{Coding, Layout, Tile};
use crate::numbers::{Kind, Request, Type};
use crate::plan::{Place, Segment, walk};
use crate::{Error, Result, file_error, plio};

/// So many numbers of GZIP_2 are put together at once.
const SHUFFLED_AT_ONCE: usize = 256;
/// So many tiles that GZIP packed wait for each other. Of these, only the last ones are decoded alone.
const GZIPPED_AT_ONCE: usize = 64;
/// Whole images keep a tile after so many readings.
const READINGS: u32 = 2;
/// A stream that is so many times shorter than its tile is unpacked nearly as fast as somebody can read the tile from
/// memory, so it takes more of them until that pays off.
const SHORT_STREAM: usize = 32;
const READINGS_OF_SHORT: u32 = 7;

/// Memory for one tile after the other, and for those that wait.
#[derive(Default)]
pub struct Room {
    unpacked: Vec<u8>,
    sorted: Vec<u8>,
    bzip2: bzip2::Unpacker,
    deflate: deflate::Unpacker,
    /// Room for the tiles that DEFLATE is busy with.
    rooms: Vec<u8>,
    gzipped: Vec<Gzipped>,
    /// What is wanted from them.
    wanted: Vec<Segment>,
}

/// A tile that GZIP packed.
struct Gzipped {
    tile: usize,
    /// Which segments are wanted from it.
    wanted: Range<usize>,
    /// How often somebody has read it before.
    readings: u32,
}

impl Room {
    pub fn size(&self) -> usize {
        let own = self.unpacked.capacity() + self.sorted.capacity() + self.rooms.capacity();
        own + self.bzip2.size() + self.deflate.size() + self.wanted.capacity() * size_of::<Segment>()
    }
}

/// A whole tile with its big-endian numbers one after the other.
pub struct Unpacked {
    kind: Kind,
    numbers: Vec<u8>,
}

/// Tiles that somebody has unpacked more than once.
pub type Kept = Recent<usize, Arc<Unpacked>>;

/// Those of them that a request needs, in the order of their numbers.
#[derive(Default)]
pub struct Ready(Vec<(usize, Arc<Unpacked>)>);

impl Ready {
    /// Some of these tiles, which are in the order of their numbers.
    pub fn of(kept: &Kept, tiles: &[usize]) -> Ready {
        let found = kept.get_each(tiles.iter().copied());
        let ready = tiles
            .iter()
            .zip(found)
            .filter_map(|(&tile, found)| Some((tile, found?)));
        Ready(ready.collect())
    }

    pub fn count(&self) -> usize {
        self.0.len()
    }

    pub fn get(&self, tile: usize) -> Option<&Unpacked> {
        let at = self.0.binary_search_by_key(&tile, |(tile, _)| *tile).ok()?;
        Some(&self.0[at].1)
    }

    /// Put everything that these places want into their outputs, when all their tiles are here.
    pub fn write(&self, request: &Request, places: &[Place], width: usize, outputs: &mut [&mut [u8]]) -> Result<()> {
        // Every tile has its own memory. If it is no longer in a cache, all of them are on their way before the first
        // one is read.
        let (grid, mut tiles) = (&request.layout.grid, self.0.iter());
        walk(grid, places, width, |_, _, segments| {
            let (_, unpacked) = tiles.next().expect("every tile is ready");
            segments.iter().for_each(|segment| prefetch(unpacked.stored(segment)));
            Ok(())
        })?;
        let mut tiles = self.0.iter();
        walk(grid, places, width, |tile, _, segments| {
            let (this, unpacked) = tiles.next().expect("every tile is ready");
            debug_assert_eq!(*this, tile);
            unpacked.write(request, tile, segments, outputs)
        })
    }
}

/// Add the ranges of the file that these segments of a tile need, and return the number of pixels in them.
pub fn locate(layout: &Layout, tile: usize, segments: &[Segment], ranges: &mut Vec<Range<u64>>) -> usize {
    let place = &layout.tiles[tile];
    if let Coding::Plain(kind) = place.coding {
        ranges.extend(segments.iter().map(|segment| plain_range(place, kind, segment)));
        segments.iter().map(|segment| segment.n).sum()
    } else {
        ranges.push(place.range());
        layout.grid.pixels(tile)
    }
}

fn plain_range(tile: &Tile, kind: Kind, segment: &Segment) -> Range<u64> {
    let at = |pixel: usize| tile.start + (pixel * kind.size()) as u64;
    at(segment.pixel)..at(segment.pixel + segment.n)
}

/// Put the numbers of these segments of a tile into the outputs, now or together with those of others. `bytes` holds
/// the ranges that `locate` returns, unless the tile is `ready`.
pub fn read(
    request: &Request,
    tile: usize,
    ready: Option<&Unpacked>,
    bytes: &Bytes,
    segments: &[Segment],
    outputs: &mut [&mut [u8]],
    room: &mut Room,
) -> Result<()> {
    let (layout, size, writer) = (request.layout, request.to.size(), request.writer(tile));
    if let Some(unpacked) = ready {
        return unpacked.write(request, tile, segments, outputs);
    }
    let place = &layout.tiles[tile];
    let pixels = layout.grid.pixels(tile);
    // Every segment as the number of its first pixel, their number, and its output.
    let wanted = segments
        .iter()
        .map(|&Segment { pixel, n, place, at }| (pixel, n, place, at * size..(at + n) * size));
    match place.coding {
        Coding::Plain(kind) => {
            for (segment, (pixel, _, i, at)) in segments.iter().zip(wanted) {
                let stored = bytes.get(plain_range(place, kind, segment));
                writer.bytes(pixel, stored, kind, &mut outputs[i][at])?;
            }
        }
        Coding::Gzip { .. } => {
            let first = room.wanted.len();
            room.wanted.extend_from_slice(segments);
            room.gzipped.push(Gzipped {
                tile,
                wanted: first..room.wanted.len(),
                readings: 0,
            });
            if room.gzipped.len() == GZIPPED_AT_ONCE {
                finish(request, bytes, outputs, room)?;
            }
        }
        Coding::Bzip2(_) => {
            let data = &mut room.unpacked;
            data.clear();
            room.bzip2
                .unpack(bytes.get(place.range()), pixels * size_of::<f64>(), data)
                .ok_or_else(|| damaged(tile))?;
            let readings = request.kept.map_or(0, |kept| kept.times(tile));
            let whole = Whole { tile, readings, data };
            write(request, &whole, segments, outputs, &mut room.sorted, &mut Same::of(1))?;
        }
        Coding::Plio { shift } => {
            let mut stored = plio::decode(bytes.get(place.range()), pixels).ok_or_else(|| damaged(tile))?;
            // CFITSIO ignores this shift when it calculates floats, and `Layout::scaling` does what it does instead.
            if !request.to.is_float() && shift != 0 {
                stored
                    .iter_mut()
                    .for_each(|number| *number = number.wrapping_sub(shift));
            }
            for (pixel, n, i, at) in wanted {
                writer.integers(pixel, &stored[pixel..][..n], &mut outputs[i][at])?;
            }
        }
        Coding::Hcompress { wide, smooth } => {
            let (height, width) = layout.grid.as_rows(tile);
            // One box around everything that is wanted.
            let (mut top, mut bottom, mut left, mut right) = (height, 0, width, 0);
            for segment in segments {
                let (y, x) = (segment.pixel / width, segment.pixel % width);
                // A segment with more than one row has whole ones.
                let (rows, end) = ((x + segment.n).div_ceil(width), width.min(x + segment.n));
                (top, bottom) = (top.min(y), bottom.max(y + rows));
                (left, right) = (left.min(x), right.max(end));
            }
            let stream = bytes.padded(place.range().start, place.range().end);
            let mut stored = vec![0; (bottom - top) * (right - left)];
            let wanted_box = (top..bottom, left..right);
            request
                .kernels
                .hcompress_box(stream, (height, width), wanted_box, wide, smooth, &mut stored)
                .ok_or_else(|| damaged(tile))?;
            if request.to == Type::I16 {
                // The codec can leave the range of the type when it is lossy, and CFITSIO allows it for this type.
                let (least, most) = (i16::MIN.into(), i16::MAX.into());
                stored
                    .iter_mut()
                    .for_each(|number| *number = (*number).clamp(least, most));
            }
            for (pixel, n, i, at) in wanted {
                let first = (pixel / width - top) * (right - left) + pixel % width - left;
                writer.integers(pixel, &stored[first..][..n], &mut outputs[i][at])?;
            }
        }
        Coding::Rice => unreachable!("a tile of cells"),
    }
    Ok(())
}

fn pixels_of(segments: &[Segment]) -> usize {
    segments.iter().map(|segment| segment.n).sum()
}

fn damaged(tile: usize) -> Error {
    file_error!("tile {tile}: the compressed data are damaged")
}

/// Decode the tiles that [`read`] has left for later.
pub fn finish(request: &Request, bytes: &Bytes, outputs: &mut [&mut [u8]], room: &mut Room) -> Result<()> {
    if room.gzipped.is_empty() {
        return Ok(());
    }
    let (layout, rooms) = (request.layout, room.gzipped.len().min(deflate::AT_ONCE));
    let size = layout.grid.pixels(0) * layout.kind.size().max(size_of::<i32>()) + deflate::SPARE;
    if room.rooms.len() < rooms * size {
        // New memory costs nothing where nobody uses it, other than zeros that somebody writes.
        room.rooms = vec![0; rooms * size];
    }
    if let Some(kept) = request.kept {
        let is_whole = |one: &Gzipped| pixels_of(&room.wanted[one.wanted.clone()]) >= layout.grid.pixels(one.tile);
        if room.gzipped.iter().all(is_whole) {
            // Somebody who reads whole images gets the same tiles together each time, so one of them counts for all.
            // Threads that count every tile take the numbers away from each other.
            let readings = kept.times(room.gzipped[0].tile);
            room.gzipped.iter_mut().for_each(|one| one.readings = readings);
        } else {
            kept.times_of_each(room.gzipped.iter_mut().map(|one| (one.tile, &mut one.readings)));
        }
    }
    let mut unpacking = Unpacking {
        request,
        bytes,
        tiles: &room.gzipped,
        wanted: &room.wanted,
        outputs,
        rooms: room.rooms.chunks_exact_mut(size).take(rooms).collect(),
        sorted: &mut room.sorted,
        result: Ok(()),
    };
    room.deflate.unpack_each(Wrapper::Gzip, &mut unpacking);
    let result = unpacking.result;
    room.gzipped.clear();
    room.wanted.clear();
    result
}

/// Tiles that GZIP packed, one after the other.
struct Unpacking<'a, 'r, 'o> {
    request: &'r Request<'r>,
    bytes: &'a Bytes,
    /// Those that are left.
    tiles: &'r [Gzipped],
    wanted: &'r [Segment],
    outputs: &'r mut [&'o mut [u8]],
    rooms: Vec<&'a mut [u8]>,
    sorted: &'r mut Vec<u8>,
    /// The first error. After it, nobody wants the other tiles.
    result: Result<()>,
}

impl<'a, 'r> Jobs<'a> for Unpacking<'a, 'r, '_> {
    /// Tiles that are the same in the file and mean the same numbers, one after the other. In a mask every second one
    /// can be like the one before.
    type Label = &'r [Gzipped];

    fn next(&mut self) -> Option<Job<'a, Self::Label>> {
        let (first, others) = self.tiles.split_first().filter(|_| self.result.is_ok())?;
        let layout = self.request.layout;
        // The same bytes can be integers in one tile and floats in the next one.
        let form = |one: &Gzipped| (layout.grid.pixels(one.tile), layout.tiles[one.tile].coding);
        let packed = |one: &Gzipped| self.bytes.get(layout.tiles[one.tile].range());
        let (form_of_all, packed_of_all) = (form(first), packed(first));
        let is_same = |one: &&Gzipped| form(one) == form_of_all && packed(one) == packed_of_all;
        let n = others.iter().take_while(is_same).count();
        let (label, rest) = self.tiles.split_at(1 + n);
        self.tiles = rest;
        Some(Job {
            packed: packed_of_all,
            out: self.rooms.pop().expect("there is one for each that is under way"),
            label,
        })
    }

    fn done(&mut self, job: Job<'a, Self::Label>, result: Result<(usize, usize), Trouble>) {
        let tile = job.label[0].tile;
        let mut more = Vec::new();
        let data = match result {
            Ok((_, size)) => Ok(&job.out[..size]),
            // The header does not say how long the numbers are.
            Err(Trouble::TooLong) => {
                let most = self.request.layout.grid.pixels(tile) * size_of::<f64>();
                deflate::unpack_more(job.packed, Wrapper::Gzip, most, &mut more).map(|_| &more[..])
            }
            Err(trouble) => Err(trouble),
        };
        let written = data.map_err(|_| damaged(tile)).and_then(|data| {
            let mut same = Same::of(job.label.len());
            job.label.iter().try_for_each(|one| {
                let segments = &self.wanted[one.wanted.clone()];
                let whole = Whole {
                    tile: one.tile,
                    readings: one.readings,
                    data,
                };
                write(self.request, &whole, segments, self.outputs, self.sorted, &mut same)
            })
        });
        self.result = std::mem::replace(&mut self.result, Ok(())).and(written);
        self.rooms.push(job.out);
    }
}

/// So many tiles with the same numbers. If they are kept, they share them. So whoever reads one after the other finds
/// those of the second one in the cache.
struct Same {
    count: usize,
    unpacked: Option<Arc<Unpacked>>,
}

impl Same {
    fn of(count: usize) -> Same {
        Same { count, unpacked: None }
    }
}

/// All of a tile, unpacked.
struct Whole<'a> {
    tile: usize,
    /// How often it was read before.
    readings: u32,
    /// Its numbers, big-endian.
    data: &'a [u8],
}

/// Put the numbers of these segments into the outputs.
fn write(
    request: &Request,
    &Whole { tile, readings, data }: &Whole,
    segments: &[Segment],
    outputs: &mut [&mut [u8]],
    sorted: &mut Vec<u8>,
    same: &mut Same,
) -> Result<()> {
    let (coding, pixels) = (request.layout.tiles[tile].coding, request.layout.grid.pixels(tile));
    // Old files have 32-bit integers for BITPIX = 16.
    let kind = match (coding, data.len() / pixels) {
        _ if !data.len().is_multiple_of(pixels) => None,
        (Coding::Bzip2(kind), size) => Some(kind).filter(|kind| kind.size() == size),
        (Coding::Gzip { floats: true, .. }, 4) => Some(Kind::F32),
        (Coding::Gzip { floats: true, .. }, 8) => Some(Kind::F64),
        (Coding::Gzip { floats: false, .. }, 1) => Some(Kind::U8),
        (Coding::Gzip { floats: false, .. }, 2) => Some(Kind::I16),
        (Coding::Gzip { floats: false, .. }, 4) => Some(Kind::I32),
        (Coding::Gzip { floats: false, .. }, 8) => Some(Kind::I64),
        _ => None,
    };
    let kind = kind.ok_or_else(|| damaged(tile))?;
    let is_shuffled = matches!(coding, Coding::Gzip { shuffled: true, .. }) && kind.size() > 1;
    let is_whole = pixels_of(segments) >= pixels;
    // It takes about as long to keep a tile as to unpack it again. That pays off soon for somebody who wants a part of
    // it, but whoever reads whole images has to come more often. They often read all tiles, so none of these drives out
    // others.
    let is_short = (request.layout.tiles[tile].len as usize).saturating_mul(SHORT_STREAM) < data.len();
    let enough = if is_short { READINGS_OF_SHORT } else { READINGS };
    let pays = match is_whole {
        true => readings >= enough && recent::has_room(data.len()),
        false => readings > 0,
    };
    if let Some(kept) = request.kept.filter(|_| pays) {
        let unpacked = same.unpacked.get_or_insert_with(|| {
            let mut numbers = Vec::new();
            if is_shuffled {
                unshuffle(data, kind.size(), 0, pixels, &mut numbers);
            } else {
                numbers.extend_from_slice(data);
            }
            Arc::new(Unpacked { kind, numbers })
        });
        kept.keep(tile, unpacked.clone(), data.len().div_ceil(same.count), !is_whole);
        return unpacked.write(request, tile, segments, outputs);
    }
    let (writer, size) = (request.writer(tile), request.to.size());
    for &Segment { pixel, n, place, at } in segments {
        let stored = if is_shuffled {
            unshuffle(data, kind.size(), pixel, n, sorted);
            &sorted[..]
        } else {
            &data[pixel * kind.size()..][..n * kind.size()]
        };
        writer.bytes(pixel, stored, kind, &mut outputs[place][at * size..(at + n) * size])?;
    }
    Ok(())
}

impl Unpacked {
    fn stored(&self, segment: &Segment) -> &[u8] {
        let size = self.kind.size();
        &self.numbers[segment.pixel * size..(segment.pixel + segment.n) * size]
    }

    fn write(&self, request: &Request, tile: usize, segments: &[Segment], outputs: &mut [&mut [u8]]) -> Result<()> {
        let (writer, size) = (request.writer(tile), request.to.size());
        segments.iter().try_for_each(|segment| {
            let &Segment { pixel, n, place, at } = segment;
            let out = &mut outputs[place][at * size..(at + n) * size];
            writer.bytes(pixel, self.stored(segment), self.kind, out)
        })
    }
}

/// Collect the bytes of `n` numbers of GZIP_2 from `first` on. All first bytes come first in `data`, then all second
/// ones, and so on.
fn unshuffle(data: &[u8], size: usize, first: usize, n: usize, out: &mut Vec<u8>) {
    out.resize(n * size, 0);
    with_wide_vectors(Unshuffle { data, size, first, out });
}

struct Unshuffle<'a> {
    data: &'a [u8],
    size: usize,
    first: usize,
    out: &'a mut [u8],
}

impl Work for Unshuffle<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        #[inline(always)]
        fn pairs<T: Copy>(left: &[T], right: &[T], out: &mut [[T; 2]]) {
            for ((out, &left), &right) in out.iter_mut().zip(left).zip(right) {
                *out = [left, right];
            }
        }
        let Unshuffle { data, size, first, out } = self;
        let count = data.len() / size;
        for (i, out) in out.chunks_mut(SHUFFLED_AT_ONCE * size).enumerate() {
            let n = out.len() / size;
            let bytes = |place: usize| &data[place * count + first + i * SHUFFLED_AT_ONCE..][..n];
            let mut twos = [[[0; 2]; SHUFFLED_AT_ONCE]; 4];
            if size == 2 {
                pairs(bytes(0), bytes(1), out.as_chunks_mut().0);
                continue;
            }
            for (k, twos) in twos.iter_mut().enumerate().take(size / 2) {
                pairs(bytes(2 * k), bytes(2 * k + 1), &mut twos[..n]);
            }
            let mut fours = [[[[0; 2]; 2]; SHUFFLED_AT_ONCE]; 2];
            for (fours, twos) in fours.iter_mut().zip(twos.chunks(2)) {
                pairs(&twos[0][..n], &twos[1][..n], &mut fours[..n]);
            }
            if size == 4 {
                out.copy_from_slice(fours[0][..n].as_flattened().as_flattened());
            } else {
                for (out, four) in out
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(fours[0].iter().zip(&fours[1]))
                {
                    out[..4].copy_from_slice(four.0.as_flattened());
                    out[4..].copy_from_slice(four.1.as_flattened());
                }
            }
        }
    }
}
