//! New images: what somebody writes is what comes back, whatever its type, its shape and its codec.

use std::fs;

use bolide_base::DType;
use bolide_base::numbers::Plain;
use torchfits::writing::cards::Header;
use torchfits::writing::images::{Compression, add, add_compressed};
use torchfits::writing::{Edit, sum_up};
use torchfits::{Fits, checksums, images};
use torchfits_compat::compressed::Dithering;
use torchfits_tiles::encode::Codec;

use crate::files::Temporary;
use crate::limits::{USUAL, within};
use crate::{Choices, engines};

const TYPES: [DType; 7] = [
    DType::UInt8,
    DType::Int8,
    DType::Int16,
    DType::UInt16,
    DType::Int32,
    DType::Float32,
    DType::Float64,
];

const CODECS: [Codec; 6] = [
    Codec::Rice,
    Codec::Gzip { shuffled: false },
    Codec::Gzip { shuffled: true },
    Codec::Hcompress { scale: 0.0 },
    Codec::Plio,
    Codec::Bzip2,
];

/// The numbers of an image as bytes: some repeat what the case has, and floats can be anything.
fn numbers(choices: &mut Choices, dtype: DType, count: usize) -> Vec<u8> {
    let (is_bits, step) = (choices.yes(), choices.pick(&[1.0, 0.1, 1e-3, 1e30, 1e-40]));
    let whole = choices.numbers(count, if dtype.size() == 1 { 2 } else { 4 });
    let bytes = |&number: &i32| match dtype {
        DType::Float32 if is_bits => number.to_ne_bytes().to_vec(),
        DType::Float32 => ((f64::from(number) * step) as f32).to_ne_bytes().to_vec(),
        DType::Float64 if is_bits => (i64::from(number) << 32 | 1).to_ne_bytes().to_vec(),
        DType::Float64 => (f64::from(number) * step).to_ne_bytes().to_vec(),
        // The lowest bytes, wherever this machine has them.
        _ => (0..dtype.size()).map(|byte| (number >> (8 * byte)) as u8).collect(),
    };
    whole.iter().flat_map(bytes).collect()
}

fn floats(dtype: DType, bytes: &[u8]) -> Vec<f64> {
    if dtype == DType::Float32 {
        bytes
            .as_chunks()
            .0
            .iter()
            .map(|&bytes| f32::from_ne_bytes(bytes).into())
            .collect()
    } else {
        bytes
            .as_chunks()
            .0
            .iter()
            .map(|&bytes| f64::from_ne_bytes(bytes))
            .collect()
    }
}

pub fn written(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (dtype, codec) = (choices.pick(&TYPES), choices.pick(&CODECS));
    let axes = 1 + choices.below(3);
    let shape: Vec<usize> = (0..axes).map(|axis| 1 + choices.below([60, 40, 5][axis])).collect();
    let tile = choices
        .yes()
        .then(|| shape.iter().map(|side| 1 + choices.below(side + 3)).collect::<Vec<_>>());
    let level = choices.pick(&[None, Some(0.0), Some(4.0), Some(100.0), Some(-0.5), Some(0.01)]);
    let dithering = choices.pick(&[Dithering::No, Dithering::Subtractive, Dithering::SubtractiveButZero]);
    let (seed, threads, is_plain) = (
        choices.below(10_001) as i32,
        1 + choices.below(2),
        choices.below(8) == 7,
    );
    let count = shape.iter().product();
    let stored = numbers(choices, dtype, count);
    let pixels = Plain {
        bytes: &stored,
        dtype,
        shape: &shape,
    };
    let has_tile = tile.is_some();
    let how = Compression {
        codec,
        tile,
        level,
        dithering,
        seed,
    };
    within(USUAL + 1000 * stored.len(), || {
        let disk = Temporary::new(&[]);
        // Nobody writes a new file over one that is there.
        fs::remove_file(disk.name()).expect("it is ours");
        let write = || {
            let mut file = Edit::create(disk.name(), None)?;
            add(&mut file, None, Header::default(), false, 1)?;
            if is_plain {
                add(&mut file, Some(&pixels), Header::default(), true, threads)?;
            } else {
                add_compressed(&mut file, &pixels, &how, Header::default(), threads, &mut |_, _| {})?;
                sum_up(&mut file, threads)?;
            }
            file.finish("a test")
        };
        let is_real = matches!(dtype, DType::Float32 | DType::Float64);
        if let Err(why) = write() {
            // PLIO_1 has no negative numbers, HCOMPRESS_1 wants tiles with two sides, and only GZIP keeps all floats.
            let is_picky = matches!(codec, Codec::Plio | Codec::Hcompress { .. })
                || is_real && level == Some(0.0) && !matches!(codec, Codec::Gzip { .. });
            assert!(is_picky && !is_plain, "{dtype:?} {shape:?} {how:?}: {why}");
            return;
        }
        let fits = Fits::open_path(disk.name()).expect("it was written");
        let sums = checksums::verify(&fits, 1, 1, |_, _| {}).expect("it was written");
        assert_eq!(sums, (checksums::Answer::Right, checksums::Answer::Right));
        for (name, kernels) in engines::all() {
            let image = fits
                .image(1)
                .unwrap_or_else(|why| panic!("{dtype:?} {shape:?} {how:?}: {why}"));
            image.set_kernels(|own| *own = kernels);
            let found = images::read_whole(&image, false, threads);
            let found = found.unwrap_or_else(|why| panic!("{name}: {dtype:?} {shape:?} {how:?}: {why}"));
            assert_eq!((found.dtype(), found.shape()), (dtype, &shape[..]));
            if !is_real || is_plain {
                assert!(found.bytes() == stored, "{name}: {dtype:?} {shape:?} {how:?}");
                continue;
            }
            let is_exact = level == Some(0.0) || level.is_none() && codec == (Codec::Gzip { shuffled: false });
            for (new, old) in floats(dtype, found.bytes()).into_iter().zip(floats(dtype, &stored)) {
                let is_same = new == old || new.is_nan() && old.is_nan();
                // An infinite pixel has no place among steps, but it keeps its tile from having any.
                let is_near = !is_exact && new.is_finite() == old.is_finite();
                let is_zero = old == 0.0 && dithering == Dithering::SubtractiveButZero;
                let is_zero = is_zero && !matches!(codec, Codec::Hcompress { .. });
                assert!(
                    is_same || is_near && !is_zero,
                    "{name}: {old:e} is {new:e}: {shape:?} {how:?}"
                );
                if let Some(step) = level.filter(|&level| level < 0.0 && !has_tile && old.abs() < 1e6) {
                    assert!(
                        (new - old).abs() <= f64::from(-step),
                        "{name}: {old:e} is {new:e}: {shape:?} {how:?}"
                    );
                }
            }
        }
    });
}
