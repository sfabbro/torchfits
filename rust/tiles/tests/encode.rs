//! What the encoders write comes back from the decoders. `test_encode.py` compares every byte with CFITSIO.

mod common;

use std::io::Read;

use common::Random;
use torchfits_tiles::encode::{
    Codec, Column, Dither, MOST_AXES, Pixels, Quantize, Settings, Tile, image, rows_of_hcompress, tile, tile_shape,
};
use torchfits_tiles::rice::{Rice, State};
use torchfits_tiles::{Error, dither, hcompress, plio, rice};

const CODECS: [Codec; 6] = [
    Codec::Rice,
    Codec::Gzip { shuffled: false },
    Codec::Gzip { shuffled: true },
    Codec::Bzip2,
    Codec::Plio,
    Codec::Hcompress { scale: 0.0 },
];

/// The 32-bit integers of a tile.
fn decode(codec: Codec, data: &[u8], (rows, columns): (usize, usize)) -> Vec<i32> {
    let (n, mut out) = (rows * columns, vec![0; rows * columns]);
    let integers = |bytes: &[u8]| {
        bytes
            .as_chunks()
            .0
            .iter()
            .map(|&bytes| i32::from_be_bytes(bytes))
            .collect()
    };
    let mut bytes = Vec::new();
    match codec {
        Codec::Rice => {
            rice::decode(data, State::first(data, Rice::DEFAULT), Rice::DEFAULT, &mut out);
        }
        Codec::Gzip { shuffled } => {
            flate2::read::GzDecoder::new(data).read_to_end(&mut bytes).unwrap();
            if shuffled {
                bytes = (0..4 * n).map(|i| bytes[i / 4 + i % 4 * n]).collect();
            }
            out = integers(&bytes);
        }
        Codec::Bzip2 => {
            bzip2::read::BzDecoder::new(data).read_to_end(&mut bytes).unwrap();
            out = integers(&bytes);
        }
        Codec::Plio => out = plio::decode(data, n).unwrap(),
        Codec::Hcompress { .. } => {
            let lines = out.chunks_mut(columns);
            hcompress::decode(data, (rows, columns), (0..rows, 0..columns), true, false, lines).unwrap();
        }
    }
    assert_eq!(out.len(), n);
    out
}

#[test]
fn integers_come_back_in_order_from_any_number_of_threads() {
    for seed in 0..200 {
        let random = &mut Random(seed);
        let codec = random.pick(&CODECS);
        let (rows, columns) = (4 + random.below(12), 4 + random.below(90));
        let (tiles, first, threads) = (1 + random.below(40), random.below(3), 1 + random.below(4));
        let mut pixels = random.pixels(tiles * rows * columns, 4);
        if codec == Codec::Plio {
            pixels.iter_mut().for_each(|pixel| *pixel &= 0xff_ffff);
        }
        let settings = Settings { codec, quantize: None };
        let (mut back, mut next) = (Vec::new(), first);
        let give = |number, tile: Tile| {
            assert_eq!((number, tile.column), (next, Column::Compressed));
            next += 1;
            back.extend(decode(codec, &tile.data, (rows, columns)));
            Ok(())
        };
        let (shape, tile_shape) = ([tiles, rows, columns], [1, rows, columns]);
        image(
            &settings,
            Pixels::I32(&pixels),
            &shape,
            &tile_shape,
            first,
            threads,
            give,
        )
        .unwrap();
        assert!(back == pixels, "seed {seed}, {codec:?}");
    }
}

#[test]
fn quantized_floats_are_half_a_step_away_at_most() {
    for seed in 0..200 {
        let random = &mut Random(seed);
        let (n, noise) = (10 + random.below(30_000), 10_f64.powi(random.below(12) as i32 - 6));
        let mut pixels: Vec<f64> = (0..n).map(|_| random.below(1 << 20) as f64 * noise).collect();
        for special in [0.0, f64::NAN] {
            for _ in 0..random.below(20) {
                pixels[random.below(n)] = special;
            }
        }
        let dither = random.pick(&[None, Some(false), Some(true)]);
        let dither = dither.map(|exact_zero| Dither {
            first: 9_990,
            exact_zero,
        });
        let number = random.below(30);
        let settings = Settings {
            codec: Codec::Rice,
            quantize: Some(Quantize { level: 4.0, dither }),
        };
        let tile = tile(&settings, Pixels::F64(&pixels), &[n], number).unwrap();
        assert_eq!(tile.column, Column::Compressed);
        let integers = decode(Codec::Rice, &tile.data, (1, n));
        for (i, (&pixel, &integer)) in pixels.iter().zip(&integers).enumerate() {
            if Some(integer) == tile.blank {
                assert!(pixel.is_nan());
            } else if dither.is_some_and(|dither| dither.exact_zero) && pixel == 0.0 {
                assert_eq!(integer, -2147483646);
            } else {
                let random = dither.map_or(0.5, |dither| dither::numbers(dither.first + number, i)[0].into());
                let away = (f64::from(integer) - random + 0.5) * tile.scale + tile.zero - pixel;
                assert!(
                    away.abs() <= 0.5001 * tile.scale,
                    "seed {seed}, pixel {i}: {away}, {}",
                    tile.scale
                );
            }
        }
    }
}

/// The integers of missing pixels and of zeros come right before the lowest one, and the zero of a tile is not exact.
#[test]
fn no_step_is_so_fine_that_the_lowest_pixels_get_lost() {
    let mut quantized = 0;
    for seed in 0..600 {
        let random = &mut Random(seed);
        let (n, base) = (20 + random.below(500), 10_f64.powi(random.below(20) as i32));
        let base = if random.below(2) == 0 { base } else { -base };
        let mut pixels: Vec<f64> = (0..n).map(|_| base + random.below(9) as f64).collect();
        let has_missing = random.below(2) == 0;
        if has_missing {
            pixels[random.below(n)] = f64::NAN;
        }
        let dither = random.pick(&[None, Some(false), Some(true)]);
        let dither = dither.map(|exact_zero| Dither { first: 77, exact_zero });
        let level = -(10_f32.powi(-(random.below(9) as i32)));
        let settings = Settings {
            codec: Codec::Rice,
            quantize: Some(Quantize { level, dither }),
        };
        let tile = tile(&settings, Pixels::F64(&pixels), &[n], 0).unwrap();
        if tile.column != Column::Compressed {
            continue;
        }
        quantized += 1;
        let integers = decode(Codec::Rice, &tile.data, (1, n));
        for (i, (&pixel, &integer)) in pixels.iter().zip(&integers).enumerate() {
            if pixel.is_nan() || pixel == 0.0 {
                continue;
            }
            let is_reserved =
                Some(integer) == tile.blank || dither.is_some_and(|dither| dither.exact_zero) && integer == -2147483646;
            assert!(!is_reserved, "seed {seed}, pixel {i}: {pixel} is gone");
            let random = dither.map_or(0.5, |dither| dither::numbers(dither.first, i)[0].into());
            let away = (f64::from(integer) - random + 0.5) * tile.scale + tile.zero - pixel;
            let most = 0.51 * tile.scale + 4.0 * (base.abs().next_up() - base.abs());
            assert!(away.abs() <= most, "seed {seed}, pixel {i}: {away}, {}", tile.scale);
        }
    }
    assert!((100..600).contains(&quantized), "{quantized}");
}

#[test]
fn long_tiles_of_small_integers_with_hcompress() {
    for (rows, columns) in [(4, 32_768), (4, 32_769), (5, 70_000), (40_000, 4)] {
        let n = rows * columns;
        let random = &mut Random(columns as u64);
        let highest = vec![i16::MAX; n];
        let lowest = vec![i16::MIN; n];
        let noise = (0..n).map(|_| random.below(1 << 16) as u16 as i16).collect();
        for pixels in [highest, lowest, noise] {
            let codec = Codec::Hcompress { scale: 0.0 };
            let settings = Settings { codec, quantize: None };
            let tile = tile(&settings, Pixels::I16(&pixels), &[rows, columns], 0).unwrap();
            let back = decode(codec, &tile.data, (rows, columns));
            assert!(back.iter().zip(&pixels).all(|(&back, &pixel)| back == i32::from(pixel)));
        }
    }
    for columns in [1 << 22, (1 << 22) + 1, 6_000_000] {
        let codec = Codec::Hcompress { scale: 0.0 };
        let settings = Settings { codec, quantize: None };
        let pixels = vec![u8::MAX; 4 * columns];
        let tile = tile(&settings, Pixels::U8(&pixels), &[4, columns], 0).unwrap();
        assert!(decode(codec, &tile.data, (4, columns)).iter().all(|&back| back == 255));
    }
}

/// With steps between them, the largest numbers would come back as infinite ones, or as none.
#[test]
fn floats_close_to_the_largest_one_stay_as_they_are() {
    fn check(pixels: &[f64], is_quantized: bool) {
        let single: Vec<f32> = pixels
            .iter()
            .map(|&pixel| (pixel / f64::MAX * f64::from(f32::MAX)) as f32)
            .collect();
        for exact_zero in [None, Some(false), Some(true)] {
            let dither = exact_zero.map(|exact_zero| Dither { first: 0, exact_zero });
            let settings = Settings {
                codec: Codec::Rice,
                quantize: Some(Quantize { level: 4.0, dither }),
            };
            let shape = [pixels.len()];
            for pixels in [Pixels::F64(pixels), Pixels::F32(&single)] {
                let column = tile(&settings, pixels, &shape, 0).unwrap().column;
                assert_eq!(column == Column::Compressed, is_quantized, "{exact_zero:?}");
            }
        }
    }
    let pixels = |largest: f64| {
        (0..60)
            .map(|i| f64::from(i * i * 7 % 61) / 60.0 * largest)
            .collect::<Vec<_>>()
    };
    check(&pixels(1e300), true);
    check(&pixels(1.79e308), false);
    check(&pixels(-1.79e308), false);
}

/// The last tile has at least 4 rows, or is a whole one. CFITSIO finds no such tiles for 241 rows and others.
#[test]
fn an_image_of_any_height_has_tiles_for_hcompress() {
    let codec = Codec::Hcompress { scale: 0.0 };
    // None of the numbers that CFITSIO tries is enough for the last one.
    let heights = (4..200_000).chain([(1 << 31) - 1, 720_720 * 17 * 19 * 23 * 29 * 31 * 15 + 1]);
    for height in heights {
        let rows = rows_of_hcompress(height);
        let rest = height % rows;
        assert!(rows >= 4 && (rest == 0 || rest >= 4), "{rows} of {height}");
        let shape = tile_shape(codec, &[height, 9], None).unwrap();
        assert_eq!(shape, [rows, 9], "{height}");
    }
    for (height, rows) in [
        (4, 4),
        (16, 16),
        (17, 17),
        (20, 16),
        (33, 17),
        (35, 18),
        (241, 25),
        (257, 24),
        (513, 24),
        (2049, 17),
        (2721, 24),
    ] {
        assert_eq!(rows_of_hcompress(height), rows, "{height}");
    }
}

#[test]
fn wrong_arguments_and_failed_writes_are_errors() {
    let (pixels, settings) = (
        [1; 60],
        Settings {
            codec: Codec::Plio,
            quantize: None,
        },
    );
    let compress = |shape: &[usize], tile_shape: &[usize], give: fn(usize, Tile) -> torchfits_tiles::Result<()>| {
        image(&settings, Pixels::I32(&pixels), shape, tile_shape, 0, 3, give)
    };
    assert!(compress(&[6, 10], &[1, 99], |_, _| Ok(())).is_ok());
    for (shape, tile_shape) in [
        (&[6, 11][..], &[1, 11][..]),
        (&[60], &[0]),
        (&[60], &[1, 60]),
        (&[], &[]),
        (&[60, 0], &[1, 1]),
        (&[usize::MAX, usize::MAX], &[1, 1]),
        (&[1; MOST_AXES + 1], &[1; MOST_AXES + 1]),
    ] {
        assert!(
            compress(shape, tile_shape, |_, _| Ok(())).is_err(),
            "{shape:?} {tile_shape:?}"
        );
    }
    let full = |_, _| Err(Error::Argument("the disk is full".into()));
    assert!(compress(&[60, 1], &[1, 1], full).is_err());
    assert!(tile(&settings, Pixels::I32(&[-1]), &[1], 0).is_err());
    assert!(tile(&settings, Pixels::F32(&[1.0]), &[1], 0).is_err());
}
