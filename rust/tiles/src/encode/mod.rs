//! From pixels to compressed tiles, as CFITSIO writes them: the inverse of [`crate::tiles`].
//!
//! [`image`] cuts an image into tiles and compresses them on several threads, and [`tile`] does one of them.
//! [`quantize`] makes integers of floats, with the help of [`noise`]. The codecs [`rice`], [`plio`] and [`hcompress`]
//! turn integers into bytes. DEFLATE and bzip2 are in the crate `bolide-pack`.
//!
//! All bytes and scales are the same as those of CFITSIO 4.7.0, with these exceptions:
//!
//! - DEFLATE unpacks to the same numbers, but its bytes differ.
//! - PLIO_1 keeps a single pixel after 4095 zeros or a multiple of them, where CFITSIO moves it and all later ones.
//! - HCOMPRESS_1 with 28 bit planes or more is right here, while CFITSIO reads outside of a table. So are integers of 16
//!   bits in tiles with a side of more than 2^15 pixels, whose sums CFITSIO cuts off.
//! - A tile stays as it is when its steps would be so fine that its lowest pixels take the integer of missing ones.
//! - NaN is the only missing pixel. CFITSIO can also take a number for it, and forgets NaN in the first tile that has
//!   some when it estimates the noise for the scale of HCOMPRESS_1.

mod bits;
pub mod hcompress;
pub mod noise;
pub mod plio;
pub mod quantize;
pub mod rice;

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use bolide_pack::bzip2;
use bolide_pack::deflate::{self, Wrapper};
use bolide_pack::wide::{Work, with_wide_vectors};

use crate::disk::in_parallel;
use crate::hcompress::most_side;
pub use crate::layout::Dither;
use crate::{Error, Result};

/// The most axes that a compressed image can have.
pub const MOST_AXES: usize = 6;
/// PLIO_1 holds numbers from 0 to this one.
const PLIO_MOST: u32 = (1 << 24) - 1;
/// Jobs per thread, so that nobody waits long for the slowest one.
const JOBS_PER_THREAD: usize = 16;
/// Jobs that are done, but wait for one before them, per thread.
const JOBS_BEHIND: usize = 4;
/// The most pixels of a job, unless one tile has more, so that little memory waits for large images too.
const PIXELS_PER_JOB: usize = 1 << 16;
/// The work for so many pixels takes about as long as to start a thread.
const PIXELS_PER_THREAD: usize = 1 << 15;

/// How to compress an image.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub codec: Codec,
    /// How floats become integers. Without it they stay as they are, and only `Codec::Gzip` takes them.
    pub quantize: Option<Quantize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Codec {
    /// RICE_1, with BLOCKSIZE = 32, and as BYTEPIX the bytes of a pixel, or 4 for floats.
    Rice,
    /// GZIP_1, or GZIP_2 when it is `shuffled`.
    Gzip { shuffled: bool },
    /// BZIP2_1.
    Bzip2,
    /// PLIO_1, for numbers from 0 to 2^24 - 1.
    Plio,
    /// HCOMPRESS_1. With a scale of 0 nothing is lost. A positive one is a multiple of the noise of each tile, and a
    /// negative one stands for itself.
    Hcompress { scale: f32 },
}

#[derive(Clone, Copy, Debug)]
pub struct Quantize {
    /// Steps per standard deviation of the noise, 4 by default, or a negative number: minus the size of a step.
    pub level: f32,
    /// CFITSIO does not keep exact zeros with HCOMPRESS_1. It takes SUBTRACTIVE_DITHER_1 there.
    pub dither: Option<Dither>,
}

/// The pixels of an image or of a tile, row by row.
#[derive(Clone, Copy, Debug)]
pub enum Pixels<'a> {
    U8(&'a [u8]),
    I8(&'a [i8]),
    U16(&'a [u16]),
    I16(&'a [i16]),
    U32(&'a [u32]),
    I32(&'a [i32]),
    F32(&'a [f32]),
    F64(&'a [f64]),
}

/// One compressed tile, and everything that goes into its row of the table.
#[derive(Clone, Debug, PartialEq)]
pub struct Tile {
    pub data: Vec<u8>,
    pub column: Column,
    /// ZSCALE and ZZERO, for images of floats that are quantized.
    pub scale: f64,
    pub zero: f64,
    /// The stored number of the missing pixels, if there are any. ZBLANK has to say so in the header.
    pub blank: Option<i32>,
}

impl Tile {
    fn plain(data: Vec<u8>) -> Tile {
        Tile {
            data,
            column: Column::Compressed,
            scale: 1.0,
            zero: 0.0,
            blank: None,
        }
    }
}

/// The column in which a tile is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Column {
    /// COMPRESSED_DATA, with 16-bit integers for PLIO_1 and otherwise bytes.
    Compressed,
    /// GZIP_COMPRESSED_DATA, for floats that could not be quantized.
    GzipCompressed,
}

/// Do something with a slice of any type.
macro_rules! each {
    ($pixels:expr, $slice:ident => $result:expr) => {
        match $pixels {
            Pixels::U8($slice) => $result,
            Pixels::I8($slice) => $result,
            Pixels::U16($slice) => $result,
            Pixels::I16($slice) => $result,
            Pixels::U32($slice) => $result,
            Pixels::I32($slice) => $result,
            Pixels::F32($slice) => $result,
            Pixels::F64($slice) => $result,
        }
    };
}

/// A type of pixels.
trait Pixel: Copy + Send + Sync {
    fn slice(pixels: &[Self]) -> Pixels<'_>;
}

macro_rules! pixel {
    ($($pixel:ty, $variant:ident;)*) => {$(
        impl Pixel for $pixel {
            fn slice(pixels: &[Self]) -> Pixels<'_> {
                Pixels::$variant(pixels)
            }
        }
    )*};
}
pixel!(u8, U8; i8, I8; u16, U16; i16, I16; u32, U32; i32, I32; f32, F32; f64, F64;);

/// Compress one tile. The last axis of its `shape` is the fastest one. `number` counts all tiles of the image from 0.
pub fn tile(settings: &Settings, pixels: Pixels, shape: &[usize], number: usize) -> Result<Tile> {
    let n = each!(pixels, pixels => pixels.len());
    if n == 0 || shape.iter().try_fold(1, |n: usize, &side| n.checked_mul(side)) != Some(n) {
        return Err(argument(format!("{n} pixels are no tile of {shape:?}")));
    }
    Encoder::new(settings).tile(pixels, shape, number)
}

/// Compress an image, or some rows of its tiles, on up to `threads` threads. `give` gets every tile with its number, in
/// their order, but not always on the same thread.
///
/// The last axis is the fastest one in both shapes. `first` is the number of the first tile, when `shape` is only a
/// part of the image.
pub fn image(
    settings: &Settings,
    pixels: Pixels,
    shape: &[usize],
    tile_shape: &[usize],
    first: usize,
    threads: usize,
    give: impl FnMut(usize, Tile) -> Result<()> + Send,
) -> Result<()> {
    let grid = Grid::new(shape, tile_shape)?;
    each!(pixels, pixels => all_tiles(settings, pixels, &grid, first, threads, give))
}

fn all_tiles<T: Pixel, G: FnMut(usize, Tile) -> Result<()> + Send>(
    settings: &Settings,
    pixels: &[T],
    grid: &Grid,
    first: usize,
    threads: usize,
    give: G,
) -> Result<()> {
    if pixels.len() != grid.shape.iter().product::<usize>() {
        return Err(argument(format!("{} pixels do not fill the image", pixels.len())));
    }
    let threads = threads.min(1 + pixels.len() / PIXELS_PER_THREAD);
    let count = grid.tiles();
    let most = (PIXELS_PER_JOB / grid.tile.iter().product::<usize>()).max(1);
    let size = count.div_ceil(threads.max(1) * JOBS_PER_THREAD).min(most);
    let jobs = (0..count).step_by(size).map(|start| start..count.min(start + size));
    // The tiles that nobody has given away yet, by the first one of each job, and the number of the next one to give.
    let (done, giver) = (Mutex::new(BTreeMap::new()), Mutex::new((0, give)));
    let give_all = |(next, give): &mut (usize, G)| {
        loop {
            let Some(tiles): Option<Result<Vec<Tile>>> = done.lock().unwrap().remove(next) else {
                return Ok(());
            };
            for tile in tiles? {
                give(first + *next, tile)?;
                *next += 1;
            }
        }
    };
    let has_failed = AtomicBool::new(false);
    // Encoders have much memory of their own, so the next job takes the one of a job before it.
    let encoders = Mutex::new(Vec::new());
    in_parallel(threads, jobs.collect(), |job: Range<usize>| {
        if has_failed.load(Relaxed) {
            return Ok(());
        }
        let start = job.start;
        let free = encoders.lock().unwrap().pop();
        let (mut encoder, mut room) = free.unwrap_or_else(|| (Encoder::new(settings), Vec::new()));
        let tiles = job.map(|i| {
            let (pixels, shape) = grid.cut(pixels, i, &mut room);
            encoder.tile(T::slice(pixels), &shape, first + i)
        });
        let tiles = tiles.collect();
        encoders.lock().unwrap().push((encoder, room));
        let behind = {
            let mut done = done.lock().unwrap();
            done.insert(start, tiles);
            done.len()
        };
        // Whoever comes while another thread gives tiles away leaves its own to that one, unless there are too many.
        let turn = if behind > threads * JOBS_BEHIND {
            giver.lock().ok()
        } else {
            giver.try_lock().ok()
        };
        let result = turn.map_or(Ok(()), |mut turn| give_all(&mut turn));
        has_failed.fetch_or(result.is_err(), Relaxed);
        result
    })?;
    give_all(&mut giver.lock().unwrap())
}

/// How an image is cut into tiles, with all axes that there can be. Missing ones have one pixel.
struct Grid {
    shape: [usize; MOST_AXES],
    tile: [usize; MOST_AXES],
}

impl Grid {
    fn new(shape: &[usize], tile: &[usize]) -> Result<Grid> {
        let pixels = shape.iter().try_fold(1, |n: usize, &side| n.checked_mul(side));
        let is_right = (1..=MOST_AXES).contains(&shape.len()) && shape.len() == tile.len() && !tile.contains(&0);
        if !is_right || pixels.is_none_or(|n| n == 0) {
            return Err(argument(format!(
                "an image of {shape:?} pixels cannot have tiles of {tile:?}"
            )));
        }
        let mut grid = Grid {
            shape: [1; MOST_AXES],
            tile: [1; MOST_AXES],
        };
        for (axis, (&side, &tile)) in (MOST_AXES - shape.len()..).zip(shape.iter().zip(tile)) {
            (grid.shape[axis], grid.tile[axis]) = (side, tile.min(side));
        }
        Ok(grid)
    }

    fn tiles(&self) -> usize {
        self.shape
            .iter()
            .zip(&self.tile)
            .map(|(side, tile)| side.div_ceil(*tile))
            .product()
    }

    /// The pixels of a tile, and its shape. They are copied into `room` when they do not lie side by side.
    fn cut<'a, T: Copy>(&self, pixels: &'a [T], number: usize, room: &'a mut Vec<T>) -> (&'a [T], [usize; MOST_AXES]) {
        let (mut start, mut rest) = ([0; MOST_AXES], number);
        for axis in (0..MOST_AXES).rev() {
            let across = self.shape[axis].div_ceil(self.tile[axis]);
            start[axis] = rest % across * self.tile[axis];
            rest /= across;
        }
        let sides = std::array::from_fn(|axis| self.tile[axis].min(self.shape[axis] - start[axis]));
        // Whole axes of the image join the pixels of the next slower one into one run.
        let whole = (0..MOST_AXES)
            .rev()
            .take_while(|&axis| sides[axis] == self.shape[axis])
            .count();
        let split = (MOST_AXES - whole).saturating_sub(1);
        let run: usize = sides[split..].iter().product();
        let at = |mut row: usize| {
            let (mut at, mut step) = (0, 1);
            for axis in (0..MOST_AXES).rev() {
                let mut place = start[axis];
                if axis < split {
                    place += row % sides[axis];
                    row /= sides[axis];
                }
                at += place * step;
                step *= self.shape[axis];
            }
            at
        };
        let rows: usize = sides[..split].iter().product();
        if rows == 1 {
            return (&pixels[at(0)..][..run], sides);
        }
        room.clear();
        for row in 0..rows {
            room.extend_from_slice(&pixels[at(row)..][..run]);
        }
        (room, sides)
    }
}

/// The rows of a tile of HCOMPRESS_1 for an image with so many of them, where nobody asks for other ones: 16, as fpack.
///
/// CFITSIO makes a tile longer when it leaves less than 4 rows to the last one, but only once, and refuses the image when
/// that is not enough, as for 241 rows. Then it is the first of the other numbers that CFITSIO tries by itself.
pub fn rows_of_hcompress(height: usize) -> usize {
    if height <= 16 {
        return height;
    }
    let is_enough = |rows: &usize| !(1..4).contains(&(height % rows));
    let grown = |rows: usize| match height % rows {
        rest @ 1..4 if height >= rows => rows + rest.div_ceil(height / rows),
        _ => rows,
    };
    let known = [16, 24, 20, 30, 28, 26, 22, 18, 14].into_iter().map(grown);
    // One tile with all rows is always enough.
    known.chain(17..=height).find(is_enough).unwrap_or(height)
}

/// The shape of the tiles that CFITSIO uses when `wanted` is asked for. HCOMPRESS_1 has rules of its own: two sides of
/// at least 4 pixels, also at the far edges. By default a tile is a row, or 16 rows for HCOMPRESS_1.
pub fn tile_shape(codec: Codec, shape: &[usize], wanted: Option<&[usize]>) -> Result<Vec<usize>> {
    let is_flat = matches!(codec, Codec::Hcompress { .. });
    let usual = |(axis, &side): (usize, &usize)| match shape.len() - axis {
        1 => side,
        2 if is_flat => rows_of_hcompress(side),
        _ => 1,
    };
    let mut tile = wanted.map_or_else(|| shape.iter().enumerate().map(usual).collect(), <[usize]>::to_vec);
    Grid::new(shape, &tile)?;
    if !is_flat {
        return Ok(tile);
    }
    let sides = tile.iter().filter(|&&side| side > 1).count();
    if sides != 2 || tile.iter().any(|side| (2..4).contains(side)) {
        return Err(argument(
            "tiles of HCOMPRESS_1 have two sides of at least 4 pixels".into(),
        ));
    }
    for (side, &whole) in tile.iter_mut().zip(shape).filter(|(side, _)| **side > 1) {
        // The tiles grow until the last one is large enough, or gone.
        if let (rest @ 1..4, Some(tiles)) = (whole % *side, (whole / *side).checked_sub(1)) {
            *side += rest.div_ceil(tiles + 1);
        }
        if (1..4).contains(&(whole % *side)) {
            return Err(argument(format!(
                "tiles of {side} pixels leave less than 4 of {whole} to the last one"
            )));
        }
    }
    Ok(tile)
}

/// Compresses tiles one after the other, in the same memory.
struct Encoder<'a> {
    settings: &'a Settings,
    bits: bits::Writer,
    integers: Vec<i32>,
    bytes: Vec<u8>,
    packed: Vec<u8>,
    deflate: deflate::Packer,
    bzip2: bzip2::Packer,
}

impl<'a> Encoder<'a> {
    fn new(settings: &'a Settings) -> Self {
        Encoder {
            settings,
            bits: bits::Writer::default(),
            integers: Vec::new(),
            bytes: Vec::new(),
            packed: Vec::new(),
            deflate: deflate::Packer::default(),
            bzip2: bzip2::Packer::default(),
        }
    }

    fn tile(&mut self, pixels: Pixels, shape: &[usize], number: usize) -> Result<Tile> {
        // The codecs and the estimate of the noise know two axes. The fastest one that is no single pixel is a row.
        let columns = shape.iter().rev().copied().find(|&side| side > 1).unwrap_or(1);
        let data = match pixels {
            // Numbers without a sign are stored minus half of their range, and signed bytes plus that. PLIO_1 has no
            // negative numbers, so CFITSIO makes an exception.
            Pixels::U16(pixels) if self.settings.codec == Codec::Plio => plio::encode(&turned(pixels, i32::from)),
            Pixels::U8(pixels) => self.integers(pixels, columns, false)?,
            Pixels::I8(pixels) => self.integers(&turned(pixels, |pixel| pixel as u8 ^ 0x80), columns, false)?,
            Pixels::I16(pixels) => self.integers(pixels, columns, false)?,
            Pixels::U16(pixels) => self.integers(&turned(pixels, |pixel| (pixel ^ 0x8000) as i16), columns, false)?,
            Pixels::I32(pixels) => self.integers(pixels, columns, false)?,
            Pixels::U32(pixels) => self.integers(&turned(pixels, |pixel| (pixel ^ 1 << 31) as i32), columns, false)?,
            Pixels::F32(pixels) => return self.floats(pixels, columns, number),
            Pixels::F64(pixels) => return self.floats(pixels, columns, number),
        };
        Ok(Tile::plain(data))
    }

    fn floats<T: quantize::Float + Bytes>(&mut self, pixels: &[T], columns: usize, number: usize) -> Result<Tile> {
        let Some(how) = &self.settings.quantize else {
            let Codec::Gzip { shuffled } = self.settings.codec else {
                return Err(argument(
                    "only GZIP_1 and GZIP_2 hold floats that are not quantized".into(),
                ));
            };
            return Ok(Tile::plain(self.gzip(pixels, shuffled)));
        };
        let mut integers = std::mem::take(&mut self.integers);
        let quantized = quantize::quantize(pixels, columns, how, number, &mut integers);
        let has_missing = quantized.has_missing;
        let (data, column, (scale, zero)) = match quantized.scaling {
            Some(scaling) => (
                self.integers(&integers, columns, has_missing)?,
                Column::Compressed,
                scaling,
            ),
            // CFITSIO leaves the scale out, which makes it 0 in the table, and writes missing pixels in its own way.
            None if has_missing => {
                let missing = |pixel| if quantize::is_missing(pixel) { T::MISSING } else { pixel };
                (
                    self.gzip(&turned(pixels, missing), false),
                    Column::GzipCompressed,
                    (0.0, 0.0),
                )
            }
            None => (self.gzip(pixels, false), Column::GzipCompressed, (0.0, 0.0)),
        };
        self.integers = integers;
        Ok(Tile {
            data,
            column,
            scale,
            zero,
            blank: has_missing.then_some(quantize::MISSING),
        })
    }

    fn integers<T: rice::Number + Bytes + Into<i32>>(
        &mut self,
        pixels: &[T],
        columns: usize,
        has_missing: bool,
    ) -> Result<Vec<u8>> {
        match self.settings.codec {
            Codec::Rice => Ok(rice::encode(pixels, &mut self.bits).to_vec()),
            Codec::Gzip { shuffled } => Ok(self.gzip(pixels, shuffled)),
            Codec::Bzip2 => {
                T::write(pixels, false, &mut self.bytes);
                let mut packed = Vec::new();
                self.bzip2.pack(&self.bytes, &mut packed);
                Ok(packed)
            }
            Codec::Plio => {
                let pixels = turned(pixels, T::into);
                // Negative numbers have the highest bit, and so do all bits together if any number has it.
                if pixels.iter().fold(0, |bits, &pixel| bits | pixel.cast_unsigned()) > PLIO_MOST {
                    return Err(argument(format!("PLIO_1 only holds integers from 0 to {PLIO_MOST}")));
                }
                Ok(plio::encode(&pixels))
            }
            Codec::Hcompress { scale } => {
                let pixels = turned(pixels, T::into);
                let scale = if scale > 0.0 {
                    let missing: fn(i32) -> bool = |pixel| pixel == quantize::MISSING;
                    let noise = noise::estimate(&pixels, columns, has_missing.then_some(missing));
                    (f64::from(scale) * noise) as f32
                } else {
                    -scale
                };
                let rows = pixels.len() / columns;
                let is_wide = T::BITS > 16 || rows.max(columns) > most_side(T::BITS as usize / 8);
                Ok(hcompress::encode(
                    &pixels,
                    rows,
                    quantize::nearest(scale.into()),
                    is_wide,
                ))
            }
        }
    }

    fn gzip<T: Bytes>(&mut self, numbers: &[T], shuffled: bool) -> Vec<u8> {
        T::write(numbers, shuffled, &mut self.bytes);
        self.packed.resize(deflate::Packer::most(self.bytes.len()), 0);
        let size = self.deflate.pack(&self.bytes, Wrapper::Gzip, &mut self.packed);
        self.packed[..size.expect("there is room for all")].to_vec()
    }
}

fn turned<T: Copy, U>(pixels: &[T], turn: impl Fn(T) -> U) -> Vec<U> {
    pixels.iter().map(|&pixel| turn(pixel)).collect()
}

fn argument(text: String) -> Error {
    Error::Argument(text)
}

/// Numbers that can be written as big-endian bytes.
trait Bytes: Copy {
    /// Fill `out` with all numbers. When they are `shuffled`, the first bytes of all come first, then the second ones.
    fn write(numbers: &[Self], shuffled: bool, out: &mut Vec<u8>);
}

macro_rules! bytes {
    ($($number:ty)*) => {$(
        impl Bytes for $number {
            fn write(numbers: &[Self], shuffled: bool, out: &mut Vec<u8>) {
                with_wide_vectors(Write { numbers, shuffled, out, bytes: <$number>::to_be_bytes });
            }
        }
    )*};
}
bytes!(u8 i16 i32 f32 f64);

struct Write<'a, T, F> {
    numbers: &'a [T],
    shuffled: bool,
    out: &'a mut Vec<u8>,
    bytes: F,
}

impl<T: Copy, const SIZE: usize, F: Fn(T) -> [u8; SIZE]> Work for Write<'_, T, F> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let Write {
            numbers,
            shuffled,
            out,
            bytes,
        } = self;
        out.resize(numbers.len() * SIZE, 0);
        if shuffled {
            for (i, plane) in out.chunks_exact_mut(numbers.len()).enumerate() {
                for (out, &number) in plane.iter_mut().zip(numbers) {
                    *out = bytes(number)[i];
                }
            }
        } else {
            for (out, &number) in out.as_chunks_mut().0.iter_mut().zip(numbers) {
                *out = bytes(number);
            }
        }
    }
}
