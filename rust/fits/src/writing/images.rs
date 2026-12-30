//! New images, plain ones and compressed ones.

use bolide_base::array::typed;
use bolide_base::{Array, DType, Error, Numbers, Result};
use torchfits_compat::compressed::{self, Dithering, Request};
use torchfits_compat::file::File;
use torchfits_compat::images;
use torchfits_compat::keys;
use torchfits_compat::storage::Pieces;
use torchfits_tiles::encode::{Codec, Pixels, rows_of_hcompress};
use torchfits_tiles::hcompress::most_side;

use super::cards::{self, Header};
use super::columns::Change;
use super::{Edit, failed, set_checksums};
use crate::checksums::Sum;

/// A tile has no more columns than this, unless somebody asks for them. An image with one axis is one row, and readers
/// refuse a tile whose bytes are too many.
const MOST_COLUMNS: usize = 1 << 25;
/// As many for HCOMPRESS_1, where a tile has some rows of them.
const MOST_COLUMNS_OF_BANDS: usize = 1 << 23;

/// How an image is compressed.
#[derive(Clone, Debug)]
pub struct Compression {
    /// How the numbers of a tile become fewer bytes.
    pub codec: Codec,
    /// The sides of a tile, in the order of the axes of a tensor. Without them, a tile is a row, or 16 rows for
    /// HCOMPRESS_1.
    pub tile: Option<Vec<usize>>,
    /// Steps per standard deviation of the noise that floats keep, or 0 to keep all of them.
    pub level: Option<f32>,
    /// How floats are rounded, if `level` rounds them.
    pub dithering: Dithering,
    /// ZDITHER0, or 0 for another one every time.
    pub seed: i32,
}

/// The name of a codec, or the first letter of it.
pub fn codec(name: &str) -> Result<Option<Codec>> {
    Ok(Some(match name.to_ascii_uppercase().as_str() {
        "R" | "RICE" | "RICE_1" | "" => Codec::Rice,
        "G" | "GZIP" | "GZIP_1" => Codec::Gzip { shuffled: false },
        "GZIP_2" => Codec::Gzip { shuffled: true },
        "H" | "HCOMPRESS" | "HCOMPRESS_1" => Codec::Hcompress { scale: 0.0 },
        "P" | "PLIO" | "PLIO_1" => Codec::Plio,
        "B" | "BZIP2" | "BZIP2_1" => Codec::Bzip2,
        "NONE" => return Ok(None),
        _ => return Err(Error::Internal(format!("Unsupported compression algorithm: {name}"))),
    }))
}

/// The type of images for these pixels, as CFITSIO counts them: BITPIX, or a number of its own when FITS has only a
/// BZERO for it.
fn kind(dtype: DType) -> Result<i32> {
    Ok(match dtype {
        DType::UInt8 => 8,
        DType::Int8 => 10,
        DType::Int16 => 16,
        DType::UInt16 => 20,
        DType::Int32 => 32,
        DType::UInt32 => 40,
        DType::Int64 => 64,
        DType::UInt64 => 80,
        DType::Float32 => -32,
        DType::Float64 => -64,
        _ => {
            return Err(Error::Internal(format!(
                "Unsupported tensor dtype for an image: {}",
                dtype.name()
            )));
        }
    })
}

fn axes(shape: &[usize]) -> Vec<i64> {
    shape.iter().rev().map(|&side| side as i64).collect()
}

/// Add an image to a file, or an HDU without data. The pixels are the numbers that the file stores, whatever BSCALE and
/// BZERO of the caller say they mean.
pub fn add(
    file: &mut File,
    pixels: Option<&dyn Numbers>,
    header: Header<'_>,
    has_checksums: bool,
    threads: usize,
) -> Result<()> {
    let cannot = |fail| failed("Error creating image", fail);
    if pixels.is_some_and(|pixels| pixels.shape().is_empty()) {
        return Err(Error::Argument(
            "a number alone is no image, because it has no axis".into(),
        ));
    }
    let kind = pixels.map_or(Ok(8), |pixels| kind(pixels.dtype()))?;
    let (bitpix, offset) = images::bitpix(kind).map_err(cannot)?;
    let axes = axes(pixels.map_or(&[], |pixels| pixels.shape()));
    images::create_plain(file, bitpix, &axes).map_err(cannot)?;
    // The cards come before the pixels, which would have to move when the header gets longer later.
    let left = cards::put_keys(file, header)?;
    cards::put_all(file, left)?;
    put_offset(file, offset.map(|(zero, _)| zero))?;
    cards::end(file, if has_checksums { 2 } else { 0 }).map_err(cannot)?;
    let sum = has_checksums.then(Sum::default);
    if let Some(pixels) = pixels.filter(|pixels| pixels.count() > 0) {
        put_pixels(file, pixels, offset.is_some(), sum.as_ref(), threads)?;
    }
    match sum {
        Some(sum) => set_checksums(file, Some(sum.get())),
        None => Ok(()),
    }
}

/// BSCALE and BZERO belong to numbers that FITS has no type for. The caller's own ones would make others of them.
fn put_offset(file: &mut File, zero: Option<&str>) -> Result<()> {
    let Some(zero) = zero else { return Ok(()) };
    let mut work = || {
        file.set_key(b"BSCALE", keys::Value::Real(1.0, -15), None)?;
        // All digits, which a float would not have.
        file.set_card(b"BZERO", format!("BZERO   = {zero:>20}").as_bytes())
    };
    work().map_err(|fail| failed("Error writing image header", fail))
}

fn put_pixels(file: &mut File, pixels: &dyn Numbers, flips: bool, sum: Option<&Sum>, threads: usize) -> Result<()> {
    let dtype = pixels.dtype();
    let size = dtype.size();
    let change = Change::swap(dtype, flips, pixels.is_swapped());
    // The checksum needs whole numbers of 4 bytes.
    let pieces = Pieces {
        unit: size.max(4),
        keeps: false,
        threads,
    };
    let at = file.layout.datastart as u64;
    let done = file.put_pieces(at, pixels.count() * size, pieces, |from, out| {
        let mut room = Vec::new();
        change.run(pixels.part(from / size, out.len() / size, &mut room), 1, out, size);
        if let Some(sum) = sum {
            sum.add(from, out);
        }
    });
    done.map_err(|fail| failed("Error writing image", fail))
}

// ---- compressed images ----

/// Somebody who hears that there are so many more tiles to compress, and that so many more are done.
pub type Progress<'a> = &'a mut (dyn FnMut(i64, i64) + Send);

fn compressed_kind(dtype: DType) -> Result<i32> {
    let kind = kind(dtype).ok().filter(|kind| !matches!(kind, 40 | 64 | 80));
    let text = "Unsupported tensor dtype for compressed write";
    kind.ok_or_else(|| Error::Internal(format!("{text}: {}", dtype.name())))
}

/// Add a compressed image to a file.
pub fn add_compressed(
    file: &mut File,
    pixels: &dyn Numbers,
    compression: &Compression,
    header: Header<'_>,
    threads: usize,
    progress: Progress<'_>,
) -> Result<()> {
    let shape = pixels.shape();
    if shape.is_empty() {
        return Err(Error::Internal("Unsupported image ndim for compressed write".into()));
    }
    compressed_kind(pixels.dtype())?;
    if pixels.count() == 0 {
        // It has no tiles.
        return add(file, Some(pixels), header, false, threads);
    }
    begin_compressed(file, pixels.dtype(), shape, compression, header)?;
    put_tiles(file, pixels, 0, threads, progress)
}

/// Everything but the tiles.
fn begin_compressed(
    file: &mut File,
    dtype: DType,
    shape: &[usize],
    compression: &Compression,
    header: Header<'_>,
) -> Result<()> {
    let is_real = matches!(dtype, DType::Float32 | DType::Float64);
    let codec = compression.codec;
    if codec == Codec::Plio && is_real {
        let text = "PLIO_1 compression algorithm does not support floating-point image data";
        return Err(Error::Internal(text.into()));
    }
    let is_bands = matches!(codec, Codec::Hcompress { .. });
    if is_bands && compression.tile.is_none() && shape.len() < 2 {
        let text = "HCOMPRESS compression requires a 2D or higher-dimensional image";
        return Err(Error::Internal(text.into()));
    }
    let mut request = Request {
        codec: Some(codec),
        dithering: compression.dithering,
        seed: compression.seed,
        ..Request::default()
    };
    // Floats are quantized as usual, except by the codec that can keep them.
    let keeps_all = codec == Codec::Gzip { shuffled: false } || (codec == Codec::Rice && !is_real);
    let level = compression.level.unwrap_or(if keeps_all { 0.0 } else { 4.0 });
    request.level = Some(level).filter(|&level| level != 0.0);
    match &compression.tile {
        Some(tile) if tile.len() != shape.len() => {
            return Err(Error::Internal("a tile must have one side per image axis".into()));
        }
        Some(tile) if tile.contains(&0) => return Err(Error::Internal("the sides of a tile must be positive".into())),
        Some(tile) => {
            // An image with more axes than that is refused below.
            for (wanted, &side) in request.tile.iter_mut().zip(tile.iter().rev()) {
                *wanted = i64::try_from(side).unwrap_or(i64::MAX);
            }
        }
        None if is_bands => {
            let (mut width, most) = (
                shape[shape.len() - 1],
                most_side(dtype.size()).min(MOST_COLUMNS_OF_BANDS),
            );
            if width > most {
                width = width.div_ceil(width.div_ceil(most / 2));
            }
            (request.tile[0], request.tile[1]) = (width as i64, rows_of_hcompress(shape[shape.len() - 2]) as i64);
        }
        // 0 is what makes rows.
        None => {
            let width = shape[shape.len() - 1];
            if width > MOST_COLUMNS {
                request.tile[0] = MOST_COLUMNS as i64;
            }
        }
    }
    file.request = request;
    let done = images::create(file, compressed_kind(dtype)?, &axes(shape));
    file.request = Request::default();
    done.map_err(|fail| failed("Error creating compressed image", fail))?;
    let left = cards::put_keys(file, header)?;
    cards::put_all(file, left)
}

/// Compress pixels, from the one with the index `first` on, and add their tiles to the image that was begun last.
fn put_tiles(
    file: &mut File,
    pixels: &dyn Numbers,
    first: usize,
    threads: usize,
    progress: Progress<'_>,
) -> Result<()> {
    let (dtype, count) = (pixels.dtype(), pixels.count());
    let kind = compressed_kind(dtype)?;
    let mut room = Vec::new();
    let bytes = pixels.part(0, count, &mut room);
    let mut copy;
    let mut numbers = if pixels.is_swapped() {
        None
    } else {
        numbers_of(dtype, bytes)
    };
    if numbers.is_none() {
        // They have the wrong order of bytes, or begin at an odd place.
        copy = Array::new(dtype, &[count])?;
        copy.bytes_mut().copy_from_slice(bytes);
        if pixels.is_swapped() {
            copy.bytes_mut()
                .chunks_exact_mut(dtype.size())
                .for_each(<[u8]>::reverse);
        }
        numbers = numbers_of(dtype, copy.bytes());
    }
    let numbers = numbers.expect("only types that the encoder knows come here");
    let done = compressed::write(file, kind, first as i64 + 1, numbers, count as i64, threads, progress);
    done.map_err(|fail| failed("Error writing compressed image", fail))
}

fn numbers_of(dtype: DType, bytes: &[u8]) -> Option<Pixels<'_>> {
    Some(match dtype {
        DType::UInt8 => Pixels::U8(bytes),
        DType::Int8 => Pixels::I8(typed(bytes)?),
        DType::UInt16 => Pixels::U16(typed(bytes)?),
        DType::Int16 => Pixels::I16(typed(bytes)?),
        DType::Int32 => Pixels::I32(typed(bytes)?),
        DType::Float32 => Pixels::F32(typed(bytes)?),
        DType::Float64 => Pixels::F64(typed(bytes)?),
        _ => return None,
    })
}

/// A new file with one compressed image, whose rows come one block after the other. It goes away unless it is finished.
pub struct Stream {
    file: Edit,
    dtype: DType,
    shape: Vec<usize>,
    /// So many rows make a row of tiles.
    tile_rows: usize,
    /// So many rows are written.
    done: usize,
}

impl Stream {
    /// Create a file for an image, with room for so many more cards.
    pub fn create(
        path: &str,
        dtype: DType,
        shape: &[usize],
        compression: &Compression,
        header: Header<'_>,
        reserve: usize,
    ) -> Result<Stream> {
        let wrong = |text: &str| Err(Error::Argument(text.into()));
        if !(1..=3).contains(&shape.len()) {
            return wrong("a compressed image stream has 1 to 3 axes");
        } else if shape.contains(&0) {
            return wrong("a compressed image stream needs every axis > 0");
        } else if compressed_kind(dtype).is_err() {
            let text = "Unsupported storage dtype for a compressed image stream";
            return wrong(&format!("{text}: {}", dtype.name()));
        }
        let mut file = Edit::create_now(path)?;
        add(&mut file, None, Header::default(), false, 1)?;
        begin_compressed(&mut file, dtype, shape, compression, header)?;
        // HCOMPRESS_1 can have larger tiles than those that the caller wants.
        file.header.next = 0;
        let rows = file.header.integer(format!("ZTILE{}", shape.len()).as_bytes());
        let rows = rows.map_err(|fail| failed("Error creating compressed image", fail))?;
        file.reserve(i64::try_from(reserve).unwrap_or(i64::MAX))
            .map_err(|fail| failed("Error reserving header space", fail))?;
        let tile_rows = usize::try_from(rows).unwrap_or(1).clamp(1, shape[0]);
        Ok(Stream {
            file,
            dtype,
            shape: shape.to_vec(),
            tile_rows,
            done: 0,
        })
    }

    /// The rows of a tile. Every block for [`Stream::write`] but the last one has a multiple of them.
    pub fn tile_rows(&self) -> usize {
        self.tile_rows
    }

    /// Write the next rows. All blocks but the last one hold whole rows of tiles.
    pub fn write(&mut self, block: &dyn Numbers, first: usize, threads: usize, progress: Progress<'_>) -> Result<()> {
        let wrong = |text: &str| Err(Error::Argument(text.into()));
        if block.dtype() != self.dtype {
            return wrong("image block dtype does not match the stream's storage dtype");
        }
        let (rows, others) = match block.shape() {
            shape if shape.len() == self.shape.len() => (shape[0], &shape[1..]),
            _ => return wrong("image block must have the stream's number of axes"),
        };
        if *others != self.shape[1..] {
            return wrong("image block must span the full trailing axes");
        } else if first != self.done {
            return wrong("compressed image rows must be written in order");
        } else if rows == 0 {
            return Ok(());
        }
        let end = first + rows;
        if end > self.shape[0] {
            return wrong("image block runs past the end of the image");
        } else if !first.is_multiple_of(self.tile_rows)
            || (!rows.is_multiple_of(self.tile_rows) && end != self.shape[0])
        {
            return wrong("compressed image bands must hold whole tile rows");
        }
        let row: usize = others.iter().product();
        put_tiles(&mut self.file, block, first * row, threads, progress)?;
        self.done = end;
        Ok(())
    }

    /// Put everything in order and hand it to the system.
    pub fn finish(self) -> Result<()> {
        let (rows, missing) = (self.shape[0], self.shape[0] - self.done);
        if missing > 0 {
            return Err(Error::Argument(format!(
                "the image is not complete: {missing} of its {rows} rows are missing, from row {} on",
                self.done
            )));
        }
        self.file.finish("a compressed image stream")
    }
}
