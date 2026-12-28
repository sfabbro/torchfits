//! The encoders as C functions, for `tests/native/test_encode.py`, which compares them with CFITSIO. This is no part of
//! the library.

use std::slice;

use torchfits_tiles::encode::{Codec, Column, Dither, Pixels, Quantize, Settings};
use torchfits_tiles::encode::{hcompress, image, noise, plio, rice, tile_shape};

/// One codec alone. `kind` is the number of bits of a pixel for RICE_1, 0 for PLIO_1, and -32 or -64 for HCOMPRESS_1.
///
/// # Safety
/// `pixels` points to `n` pixels, and `out` to more than enough bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn encode(
    kind: i32,
    pixels: *const u8,
    n: usize,
    rows: usize,
    scale: i32,
    out: *mut u8,
) -> usize {
    let mut bits = rice::Writer::default();
    let integers = || unsafe { slice::from_raw_parts(pixels.cast::<i32>(), n) };
    let bytes = match kind {
        8 => rice::encode(unsafe { slice::from_raw_parts(pixels, n) }, &mut bits),
        16 => rice::encode(unsafe { slice::from_raw_parts(pixels.cast::<i16>(), n) }, &mut bits),
        32 => rice::encode(integers(), &mut bits),
        0 => &plio::encode(integers()),
        _ => &hcompress::encode(integers(), rows, scale, kind == -64),
    };
    unsafe { out.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    bytes.len()
}

/// The noise of rows of floats, where NaN is missing, or of 32-bit integers.
///
/// # Safety
/// `pixels` points to `n` pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn estimate(pixels: *const u8, n: usize, columns: usize, is_float: bool) -> f64 {
    if is_float {
        let pixels: &[f32] = unsafe { slice::from_raw_parts(pixels.cast(), n) };
        let is_missing: fn(f32) -> bool = |pixel| pixel.is_nan();
        let missing = pixels.iter().any(|&pixel| is_missing(pixel)).then_some(is_missing);
        noise::estimate(pixels, columns, missing)
    } else {
        noise::estimate(unsafe { slice::from_raw_parts(pixels.cast::<i32>(), n) }, columns, None)
    }
}

#[repr(C)]
pub struct Row {
    len: usize,
    scale: f64,
    zero: f64,
    is_gzip: i32,
    blank: i32,
}

/// A whole image. The answer is the number of its tiles, or -1.
///
/// # Safety
/// `pixels` points to the pixels of an image of `shape`, both shapes have `axes` numbers, and `out` and `rows` point to
/// more than enough room. The first number of `tile` is 0 for the usual tiles, and all of them are overwritten.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn encode_image(
    codec: i32,
    hcompress_scale: f32,
    level: f32,
    dither: i32,
    seed: usize,
    bitpix: i32,
    pixels: *const u8,
    axes: usize,
    shape: *const usize,
    tile: *mut usize,
    threads: usize,
    mut out: *mut u8,
    rows: *mut Row,
) -> i64 {
    let (shape, tile) = unsafe {
        (
            slice::from_raw_parts(shape, axes),
            slice::from_raw_parts_mut(tile, axes),
        )
    };
    let n = shape.iter().product();
    macro_rules! pixels {
        ($variant:ident) => {
            Pixels::$variant(unsafe { slice::from_raw_parts(pixels.cast(), n) })
        };
    }
    let pixels = match bitpix {
        8 => pixels!(U8),
        10 => pixels!(I8),
        16 => pixels!(I16),
        20 => pixels!(U16),
        32 => pixels!(I32),
        40 => pixels!(U32),
        -32 => pixels!(F32),
        _ => pixels!(F64),
    };
    // These are the numbers in fitsio.h.
    let codec = match codec {
        11 => Codec::Rice,
        21 | 22 => Codec::Gzip { shuffled: codec == 22 },
        31 => Codec::Plio,
        41 => Codec::Hcompress { scale: hcompress_scale },
        _ => Codec::Bzip2,
    };
    let dither = (dither > 0).then_some(Dither {
        first: seed.wrapping_sub(1),
        exact_zero: dither == 2,
    });
    let quantize = (level != 0.0).then_some(Quantize { level, dither });
    let wanted = (tile[0] > 0).then(|| tile.to_vec());
    let mut count = 0;
    let result = tile_shape(codec, shape, wanted.as_deref()).and_then(|shape_of_tiles| {
        tile.copy_from_slice(&shape_of_tiles);
        let out = std::sync::atomic::AtomicPtr::new(&mut out);
        let rows = std::sync::atomic::AtomicPtr::new(rows);
        image(
            &Settings { codec, quantize },
            pixels,
            shape,
            tile,
            0,
            threads,
            |number, tile| {
                assert_eq!(number, count);
                unsafe {
                    let end = &mut **out.as_ptr();
                    end.copy_from_nonoverlapping(tile.data.as_ptr(), tile.data.len());
                    *end = end.add(tile.data.len());
                    (*rows.as_ptr()).add(number).write(Row {
                        len: tile.data.len(),
                        scale: tile.scale,
                        zero: tile.zero,
                        is_gzip: (tile.column == Column::GzipCompressed).into(),
                        blank: tile.blank.unwrap_or(0),
                    });
                }
                count += 1;
                Ok(())
            },
        )
    });
    match result {
        Ok(()) => count as i64,
        Err(error) => {
            eprintln!("{error}");
            -1
        }
    }
}
