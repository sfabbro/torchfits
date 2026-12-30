//! Compressed images: how the caller wants them, the table that holds one, and writing its tiles.
//!
//! The pixels of a compressed image are written once, right after it was created: all of them, or whole rows of tiles,
//! one band behind the other.

use torchfits_tiles::encode::{self, Codec, Column, Dither, MOST_AXES, Pixels, Quantize, Settings, Tile, quantize};
use torchfits_tiles::hcompress::most_side;
use torchfits_tiles::layout::{LARGEST_TILE, LONGEST_TILE};
use torchfits_tiles::{Error, Result};

use crate::cards;
use crate::errors::{Done, fail};
use crate::file::File;
use crate::images;
use crate::keys::Value::{self, Integer, Logical, Real32, Text};
use crate::status::{BAD_DATATYPE, DATA_COMPRESSION_ERR};
use crate::storage::Storage;

/// Compressed bytes wait until there are so many, and are written at once.
const CHUNK: usize = 1 << 20;
/// CFITSIO writes images of up to 3 axes, and reads boxes of those that have up to 5.
const MOST_AXES_WRITTEN: usize = 5;
/// The most bytes of the cells for one tile.
const MOST_CELLS: usize = 48;

/// The cells for one tile: where its bytes are, and for floats ZSCALE and ZZERO. When a tile could not become
/// integers, the place of its bytes follows in another cell.
#[derive(Clone, Copy, Debug)]
struct Cells {
    /// Whether the place has 64 bits, as `Q` in TFORM says. Astropy wants that behind the first 2 GiB, although the
    /// standard gives `P` numbers without a sign to CFITSIO.
    is_long: bool,
}

impl Cells {
    /// The cells that are long enough for all tiles of an image.
    fn of(codec: Codec, bitpix: i32, shape: &[usize], tiles: usize) -> Cells {
        let bytes = bitpix.unsigned_abs() as usize / 8;
        // Noise gets longer, and small tiles get a header each.
        let most = match codec {
            Codec::Plio => 4,
            Codec::Hcompress { .. } => 2,
            _ => 1,
        };
        let pixels = shape.iter().fold(bytes * most, |n, &side| n.saturating_mul(side));
        let size = pixels
            .saturating_add(pixels / 8)
            .saturating_add(tiles.saturating_mul(64));
        Cells {
            is_long: size > i32::MAX as usize,
        }
    }

    fn format(self) -> &'static str {
        if self.is_long { "1QB" } else { "1PB" }
    }

    /// The bytes of a cell that says where an array is.
    fn array(self) -> usize {
        if self.is_long { 16 } else { 8 }
    }

    /// The bytes of the first three cells.
    fn scaled(self) -> usize {
        self.array() + 16
    }

    /// The bytes of all cells.
    fn all(self) -> usize {
        self.scaled() + self.array()
    }

    /// What the cell of an array says.
    fn put(self, length: usize, place: u64, cell: &mut [u8]) -> Result<()> {
        if self.is_long {
            cell.copy_from_slice(&[(length as u64).to_be_bytes(), place.to_be_bytes()].concat());
        } else {
            let (Ok(length), Ok(place)) = (u32::try_from(length), u32::try_from(place)) else {
                return Err(Error::Argument("the compressed tiles need more than 4 GB".into()));
            };
            cell.copy_from_slice(&[length.to_be_bytes(), place.to_be_bytes()].concat());
        }
        Ok(())
    }
}

/// How the next images are compressed, as the caller wants it.
#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// None for images that stay as they are.
    pub codec: Option<Codec>,
    /// The sides of a tile, the fastest axis first. A negative number stands for the whole side. 0 stands for 1, but on
    /// the first axis for the whole side as well.
    pub tile: [i64; MOST_AXES],
    /// How fine floats become integers: steps per standard deviation of the noise, minus the size of a step, or 0 for
    /// the usual number of steps. Without it, they stay floats.
    pub level: Option<f32>,
    pub dithering: Dithering,
    /// ZDITHER0, from 1 to 10000, or 0 for another one every time. A negative number stands for one that comes from the
    /// first tile, so that the same image always gets the same.
    pub seed: i32,
}

/// What ZQUANTIZ can say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dithering {
    No,
    Subtractive,
    /// Pixels that are exactly 0 stay 0.
    SubtractiveButZero,
}

impl Default for Request {
    fn default() -> Self {
        Request {
            codec: None,
            tile: [0; MOST_AXES],
            level: Some(0.0),
            dithering: Dithering::Subtractive,
            seed: 0,
        }
    }
}

/// The current HDU, when it is a compressed image that was created here and is not left yet.
#[derive(Clone, Debug)]
pub struct Encoding {
    /// The type of the pixels, as for [`images::create`].
    kind: i32,
    settings: Settings,
    /// The sides of the image and of a tile, the slowest axis first.
    shape: Vec<usize>,
    tile: Vec<usize>,
    /// So many tiles are written.
    done: usize,
    cells: Cells,
    /// Whether the table has the column GZIP_COMPRESSED_DATA.
    has_gzip: bool,
    /// The number of cards that say how the image is compressed. Those of the caller follow.
    cards: usize,
    /// Whether the first tile still has to say where the dither begins.
    needs_seed: bool,
}

/// Begin a table for a compressed image, in the way that [`File::request`] says (`imcomp_init_table`).
pub fn create(file: &mut File, codec: Codec, kind: i32, axes: &[i64]) -> Done {
    let request = file.request;
    let (bitpix, offset) = images::bitpix(kind)?;
    if bitpix == 64 {
        return fail(BAD_DATATYPE, "unsupported datatype for compressing image");
    }
    if axes.len() > MOST_AXES_WRITTEN {
        return fail(
            DATA_COMPRESSION_ERR,
            format!(
                "a compressed image can have {MOST_AXES_WRITTEN} axes, and not {}",
                axes.len()
            ),
        );
    }
    if bitpix < 0 && request.level.is_none() && !matches!(codec, Codec::Gzip { .. }) {
        let message = "Lossless compression of floating point images must use GZIP (imcomp_init_table)";
        return fail(DATA_COMPRESSION_ERR, message);
    }
    let shape: Vec<usize> = axes.iter().rev().map(|&side| side as usize).collect();
    let mut tile = shape.clone();
    for (axis, side) in tile.iter_mut().rev().enumerate() {
        match request.tile[axis] {
            0 if axis > 0 => *side = 1,
            wanted @ 1.. => *side = wanted as usize,
            _ => {}
        }
    }
    let tile = encode::tile_shape(codec, &shape, Some(&tile))
        .or_else(|error| fail(DATA_COMPRESSION_ERR, error.to_string()))?;
    let most = most_side(bitpix.unsigned_abs() as usize / 8);
    if matches!(codec, Codec::Hcompress { .. }) && tile.iter().any(|&side| side > most) {
        let message =
            format!("HCOMPRESS_1 loses integers of {bitpix} bits in tiles with a side of more than {most} pixels");
        return fail(DATA_COMPRESSION_ERR, message);
    }
    let pixels = tile
        .iter()
        .fold(1, |pixels: u64, &side| pixels.saturating_mul(side as u64));
    if matches!(codec, Codec::Hcompress { .. } | Codec::Bzip2) && pixels > LARGEST_TILE {
        // The reader refuses them.
        let message =
            format!("{pixels} pixels are too many for one tile of this codec, which has at most {LARGEST_TILE}");
        return fail(DATA_COMPRESSION_ERR, message);
    }
    let rows = count_tiles(&shape, &tile);
    let cells = Cells::of(codec, bitpix, &shape, rows);
    let seed = match request.seed {
        0 => any_seed(),
        seed => seed,
    };
    let dither = Dither {
        first: seed.max(1) as usize - 1,
        // CFITSIO does not keep exact zeros with HCOMPRESS_1.
        exact_zero: request.dithering == Dithering::SubtractiveButZero && !matches!(codec, Codec::Hcompress { .. }),
    };
    let dither = (request.dithering != Dithering::No).then_some(dither);
    let quantize = request.level.filter(|_| bitpix < 0).map(|level| Quantize {
        level: match level {
            0.0 if dither.is_none() => 16.0,
            0.0 => 4.0,
            level => level,
        },
        dither,
    });

    file.add_hdu()?;
    let is_first = file.current() == 0;
    if is_first {
        // A table cannot be the first HDU.
        images::create_plain(file, 16, &[])?;
        file.add_hdu()?;
    }
    let mut put =
        |name: &str, value: Value, comment: &str| file.add_key(name.as_bytes(), value, Some(comment.as_bytes()));
    put("XTENSION", Text(b"BINTABLE"), "binary table extension")?;
    put("BITPIX", Integer(8), "8-bit bytes")?;
    put("NAXIS", Integer(2), "2-dimensional binary table")?;
    let (fields, width) = if quantize.is_some() {
        (3, cells.scaled())
    } else {
        (1, cells.array())
    };
    put("NAXIS1", Integer(width as i64), "width of table in bytes")?;
    put("NAXIS2", Integer(rows as i64), "number of rows in table")?;
    put("PCOUNT", Integer(0), "size of special data area")?;
    put("GCOUNT", Integer(1), "one data group (required keyword)")?;
    put("TFIELDS", Integer(fields as i64), "number of fields in each row")?;
    let arrays = match codec {
        Codec::Plio => cells.format().replace('B', "I"),
        _ => cells.format().into(),
    };
    let columns = [
        ("COMPRESSED_DATA", &arrays[..], "variable length array"),
        ("ZSCALE", "1D", "8-byte DOUBLE"),
        ("ZZERO", "1D", "8-byte DOUBLE"),
    ];
    for (number, (name, format, what)) in (1..).zip(&columns[..fields]) {
        put(
            &format!("TTYPE{number}"),
            Text(name.as_bytes()),
            &format!("label for field {number:3}"),
        )?;
        put(
            &format!("TFORM{number}"),
            Text(format.as_bytes()),
            &format!("data format of field: {what}"),
        )?;
    }
    put("ZIMAGE", Logical(true), "extension contains compressed image")?;
    if is_first {
        put("ZSIMPLE", Logical(true), "file does conform to FITS standard")?;
    }
    put("ZBITPIX", Integer(bitpix.into()), "data type of original image")?;
    put("ZNAXIS", Integer(axes.len() as i64), "dimension of original image")?;
    for (axis, side) in (1..).zip(axes) {
        put(
            &format!("ZNAXIS{axis}"),
            Integer(*side),
            "length of original image axis",
        )?;
    }
    for (axis, side) in (1..).zip(tile.iter().rev()) {
        put(
            &format!("ZTILE{axis}"),
            Integer(*side as i64),
            "size of tiles to be compressed",
        )?;
    }
    if bitpix < 0 {
        let (method, comment) = match quantize {
            None => ("NONE", "Lossless compression without quantization"),
            Some(Quantize { dither: None, .. }) => ("NO_DITHER", "No dithering during quantization"),
            Some(_) if dither.is_some_and(|dither| dither.exact_zero) => {
                ("SUBTRACTIVE_DITHER_2", "Pixel Quantization Algorithm")
            }
            Some(_) => ("SUBTRACTIVE_DITHER_1", "Pixel Quantization Algorithm"),
        };
        put("ZQUANTIZ", Text(method.as_bytes()), comment)?;
        if quantize.is_some() && dither.is_some() {
            put(
                "ZDITHER0",
                Integer(seed.into()),
                "dithering offset when quantizing floats",
            )?;
        }
    }
    let name = match codec {
        Codec::Rice => "RICE_1",
        Codec::Gzip { shuffled: false } => "GZIP_1",
        Codec::Gzip { shuffled: true } => "GZIP_2",
        Codec::Bzip2 => "BZIP2_1",
        Codec::Plio => "PLIO_1",
        Codec::Hcompress { .. } => "HCOMPRESS_1",
    };
    put("ZCMPTYPE", Text(name.as_bytes()), "compression algorithm")?;
    match codec {
        Codec::Rice => {
            put("ZNAME1", Text(b"BLOCKSIZE"), "compression block size")?;
            put("ZVAL1", Integer(32), "pixels per block")?;
            put("ZNAME2", Text(b"BYTEPIX"), "bytes per pixel (1, 2, 4, or 8)")?;
            put(
                "ZVAL2",
                Integer((bitpix.abs() / 8).min(4).into()),
                "bytes per pixel (1, 2, 4, or 8)",
            )?;
        }
        Codec::Hcompress { scale } => {
            put("ZNAME1", Text(b"SCALE"), "HCOMPRESS scale factor")?;
            put("ZVAL1", Real32(scale, 7), "HCOMPRESS scale factor")?;
            put("ZNAME2", Text(b"SMOOTH"), "HCOMPRESS smooth option")?;
            put("ZVAL2", Integer(0), "HCOMPRESS smooth option")?;
        }
        _ => {}
    }
    images::put_offset(file, offset)?;
    file.encoding = Some(Encoding {
        kind,
        settings: Settings { codec, quantize },
        shape,
        tile,
        done: 0,
        cells,
        has_gzip: false,
        cards: file.cards().len(),
        needs_seed: seed < 0 && dither.is_some(),
    });
    Ok(())
}

fn count_tiles(shape: &[usize], tile: &[usize]) -> usize {
    shape
        .iter()
        .zip(tile)
        .map(|(side, tile)| side.div_ceil(*tile))
        .product()
}

/// A number from 1 to 10000 that nobody can foresee.
fn any_seed() -> i32 {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    (now.unwrap_or_default().as_micros() % 10_000) as i32 + 1
}

/// The sum of all bytes in the first tile, as they are in memory. Only floats are dithered.
fn sum_of_first_tile(pixels: Pixels, shape: &[usize], tile: &[usize]) -> usize {
    fn sum(shape: &[usize], tile: &[usize], from: usize, row: &impl Fn(usize, usize) -> usize) -> usize {
        let count = tile[0].min(shape[0]);
        if shape.len() == 1 {
            return row(from, count);
        }
        let stride: usize = shape[1..].iter().product();
        (0..count)
            .map(|index| sum(&shape[1..], &tile[1..], from + index * stride, row))
            .sum()
    }
    let add = |sum: usize, byte: u8| sum + usize::from(byte);
    sum(shape, tile, 0, &|from, count| match pixels {
        Pixels::F32(pixels) => pixels[from..][..count]
            .iter()
            .flat_map(|pixel| pixel.to_ne_bytes())
            .fold(0, add),
        Pixels::F64(pixels) => pixels[from..][..count]
            .iter()
            .flat_map(|pixel| pixel.to_ne_bytes())
            .fold(0, add),
        _ => 0,
    })
}

/// Write `count` pixels of the type `kind` from the one with the number `first` on, counted from 1. `progress` hears
/// how many tiles that will be, and that another one is done. It runs on any thread, but only on one at a time.
pub fn write(
    file: &mut File,
    kind: i32,
    first: i64,
    pixels: Pixels,
    count: i64,
    threads: usize,
    progress: &mut (dyn FnMut(i64, i64) + Send),
) -> Done {
    file.define()?;
    // It does not come back after an error, because nobody knows then what the file holds.
    let Some(mut encoding) = file.encoding.take() else {
        let message = "the pixels of a compressed image can only be written right after it was created";
        return fail(DATA_COMPRESSION_ERR, message);
    };
    if kind != encoding.kind {
        let message = "Implicit datatype conversion is not supported when writing to compressed images";
        return fail(DATA_COMPRESSION_ERR, message);
    }
    let Some(band) = encoding.band(first, count) else {
        let message = "a compressed image is written in whole rows of tiles, one behind the other";
        return fail(DATA_COMPRESSION_ERR, message);
    };
    if encoding.needs_seed {
        encoding.needs_seed = false;
        let quantize = encoding.settings.quantize.as_mut();
        if let Some(dither) = quantize.and_then(|quantize| quantize.dither.as_mut()) {
            dither.first = sum_of_first_tile(pixels, &band, &encoding.tile) % 10_000;
            let seed = Integer(dither.first as i64 + 1);
            file.header.next = 1;
            file.change_key(b"ZDITHER0", seed, None)?;
        }
    }
    progress(count_tiles(&band, &encoding.tile) as i64, 0);
    let rows = count_tiles(&encoding.shape, &encoding.tile);
    let cells = encoding.cells;
    let mut writer = Writer {
        cells,
        start: file.layout.datastart.saturating_add(file.layout.heapstart) as u64,
        length: file.layout.heapsize as u64,
        waiting: Vec::new(),
        rows: Vec::new(),
        bytes: if encoding.settings.codec == Codec::Plio { 2 } else { 1 },
        has_missing: false,
        has_gzip: encoding.has_gzip,
        gzip_cells: rows as u64 * cells.array() as u64,
    };
    file.write_behind(writer.start.saturating_add(writer.length), |storage| {
        let give = |_, tile| {
            writer.take(storage, tile)?;
            progress(0, 1);
            Ok(())
        };
        encode::image(
            &encoding.settings,
            pixels,
            &band,
            &encoding.tile,
            encoding.done,
            threads,
            give,
        )?;
        writer.flush(storage)?;
        Ok(writer.start + writer.length)
    })?;
    file.layout.heapsize = writer.length as i64;

    let width = match (encoding.settings.quantize.is_some(), writer.has_gzip) {
        (false, _) => cells.array(),
        (true, false) => cells.scaled(),
        (true, true) => cells.all(),
    };
    let mut table: Vec<u8> = writer.rows.iter().flat_map(|row| &row[..width]).copied().collect();
    let mut row = encoding.done;
    encoding.done += writer.rows.len();
    if writer.has_gzip && !encoding.has_gzip {
        // All rows of the table get longer.
        encoding.has_gzip = true;
        let mut old = vec![0; row * cells.scaled()];
        file.read_at(file.layout.datastart as u64, &mut old)?;
        let old = old.chunks_exact(cells.scaled());
        let longer = old.flat_map(|row| [row, &[0; 16][..cells.array()]].concat());
        table = longer.chain(table).collect();
        table.resize(rows * width, 0);
        row = 0;
        add_gzip_column(file, encoding.cards, cells)?;
        encoding.cards += 2;
    }
    file.write_at(file.layout.datastart as u64 + (row * width) as u64, &table)?;
    if writer.has_missing {
        let (name, missing) = (b"ZBLANK", Integer(quantize::MISSING.into()));
        file.header.next = 1;
        if file.change_key(name, missing, None).is_err() {
            file.header.next = 1;
            file.header.search(b"ZCMPTYPE")?;
            file.insert_key(name, missing, Some(b"null value in the compressed integer array"))?;
            encoding.cards += 1;
        }
    }
    file.encoding = Some(encoding);
    Ok(())
}

/// Tell the header about the column for tiles of floats that could not become integers. Its cards follow the first
/// `cards` ones.
fn add_gzip_column(file: &mut File, cards: usize, cells: Cells) -> Done {
    let name = cards::make(b"TTYPE4", &cards::quote(b"GZIP_COMPRESSED_DATA"), b"label for field")?;
    let format = cards::make(b"TFORM4", &cards::quote(cells.format().as_bytes()), b"format of field")?;
    file.insert(cards, &cards::legal(&name)?)?;
    file.insert(cards + 1, &cards::legal(&format)?)?;
    file.change_size(b"NAXIS1", cells.all() as i64)?;
    file.change_size(b"TFIELDS", 4)?;
    file.redefine()
}

impl Encoding {
    /// The shape of these pixels, if they are the next rows of tiles.
    fn band(&self, first: i64, count: i64) -> Option<Vec<usize>> {
        let (first, count) = (
            usize::try_from(first.checked_sub(1)?).ok()?,
            usize::try_from(count).ok()?,
        );
        let (length, tile) = (self.shape[0], self.tile[0]);
        // Pixels and tiles that lie side by side along the slowest axis.
        let pixels: usize = self.shape[1..].iter().product();
        let tiles = count_tiles(&self.shape[1..], &self.tile[1..]);
        let (start, end) = (first / pixels, first.checked_add(count)? / pixels);
        let is_next = start % tile == 0 && start / tile * tiles == self.done;
        let is_whole = start * pixels == first && end * pixels == first + count && (end % tile == 0 || end == length);
        let mut shape = self.shape.clone();
        shape[0] = end - start;
        (is_next && is_whole && start < end && end <= length).then_some(shape)
    }
}

/// Puts tiles into the heap of the table one after the other, and remembers what goes into their rows.
struct Writer {
    cells: Cells,
    /// Where the heap begins in the file, and how many of its bytes are written.
    start: u64,
    length: u64,
    /// Bytes that follow them.
    waiting: Vec<u8>,
    /// The cells of COMPRESSED_DATA, ZSCALE, ZZERO and GZIP_COMPRESSED_DATA, of which not every table has all.
    rows: Vec<[u8; MOST_CELLS]>,
    /// The bytes of a number in COMPRESSED_DATA.
    bytes: usize,
    has_missing: bool,
    has_gzip: bool,
    /// So many bytes before the heap does GZIP_COMPRESSED_DATA need.
    gzip_cells: u64,
}

impl Writer {
    fn take(&mut self, storage: &mut Storage, tile: Tile) -> Result<()> {
        let is_gzip = tile.column == Column::GzipCompressed;
        if is_gzip && !self.has_gzip {
            self.has_gzip = true;
            self.move_heap(storage)?;
        }
        let bytes = tile.data.len();
        if bytes as u64 > LONGEST_TILE {
            // The reader refuses it.
            let message = format!("a compressed tile has {bytes} bytes, more than the {LONGEST_TILE} that can be read");
            return Err(Error::Argument(format!("{message}: take smaller tiles")));
        }
        let place = self.length + self.waiting.len() as u64;
        let length = bytes / if is_gzip { 1 } else { self.bytes };
        let (array, scaled) = (self.cells.array(), self.cells.scaled());
        let mut row = [0; MOST_CELLS];
        let cell = if is_gzip { scaled } else { 0 };
        self.cells.put(length, place, &mut row[cell..][..array])?;
        row[array..][..8].copy_from_slice(&tile.scale.to_be_bytes());
        row[array + 8..][..8].copy_from_slice(&tile.zero.to_be_bytes());
        self.rows.push(row);
        self.has_missing |= tile.blank.is_some();
        self.waiting.extend(tile.data);
        if self.waiting.len() >= CHUNK {
            self.flush(storage)
        } else {
            Ok(())
        }
    }

    fn flush(&mut self, storage: &mut Storage) -> Result<()> {
        storage
            .write(self.start + self.length, &self.waiting)
            .map_err(unwritten)?;
        self.length += self.waiting.len() as u64;
        self.waiting.clear();
        Ok(())
    }

    /// Make room for the cells of one more column before the heap.
    fn move_heap(&mut self, storage: &mut Storage) -> Result<()> {
        let mut chunk = vec![0; self.length.min(CHUNK as u64) as usize];
        let mut rest = self.length;
        while rest > 0 {
            // The last bytes first, so that none is overwritten before it was read.
            let part = &mut chunk[..rest.min(CHUNK as u64) as usize];
            rest -= part.len() as u64;
            let from = self.start + rest;
            storage.read(from, part).map_err(unwritten)?;
            storage.write(from + self.gzip_cells, part).map_err(unwritten)?;
        }
        self.start += self.gzip_cells;
        Ok(())
    }
}

fn unwritten(error: std::io::Error) -> Error {
    Error::File(error.to_string())
}
