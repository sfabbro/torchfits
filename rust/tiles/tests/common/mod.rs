//! Random numbers, and small compressed images made from them.
#![allow(dead_code)] // no test needs all of it

use std::io::Write;
use std::ops::Range;

/// The same seed always gives the same numbers (splitmix64).
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// From 0 up to `n`, without `n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }

    /// Pixels of `bytepix` bytes: noise of any width, with some spikes and some flat parts.
    pub fn pixels(&mut self, n: usize, bytepix: i32) -> Vec<i32> {
        let noise = self.below(8 * bytepix as usize + 1) as u32;
        let (spikes, flat) = (self.pick(&[0, 0, 50]), self.pick(&[0, 100]));
        let mut last = 0;
        let pixel = |i| {
            let bits = if spikes > 0 && self.below(spikes) == 0 {
                8 * bytepix as u32
            } else {
                noise
            };
            if flat == 0 || i % flat < flat / 2 {
                last = wrap((self.next() as u32).checked_shr(32 - bits).unwrap_or(0), bytepix);
            }
            last
        };
        (0..n).map(pixel).collect()
    }
}

fn wrap(pixel: u32, bytepix: i32) -> i32 {
    match bytepix {
        1 => pixel as u8 as i32,
        2 => pixel as i16 as i32,
        _ => pixel as i32,
    }
}

/// Bits, the highest one of a byte first.
#[derive(Default)]
pub struct Bits {
    pub bytes: Vec<u8>,
    pub count: usize,
}

impl Bits {
    fn push(&mut self, number: u64, bits: u32) {
        for i in (0..bits).rev() {
            if self.count.is_multiple_of(8) {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= ((number.checked_shr(i).unwrap_or(0) & 1) as u8) << (7 - self.count % 8);
            self.count += 1;
        }
    }
}

/// Compress a tile bit by bit, as section 10.4.1 of the FITS standard 4.0 describes it. Every block takes a random
/// number of low bits, as long as its codes stay reasonably short.
pub fn encode(random: &mut Random, pixels: &[i32], bytepix: i32, block: usize) -> Bits {
    let (width, field_bits, most) = match bytepix {
        1 => (8, 3, 6),
        2 => (16, 4, 14),
        _ => (32, 5, 25),
    };
    let mut bits = Bits::default();
    let mut last = pixels[0];
    bits.push(u64::from(last as u32) & ((1 << width) - 1), width);
    for block in pixels.chunks(block) {
        let differences: Vec<u64> = block
            .iter()
            .map(|&pixel| {
                // The difference wraps around in the width of a pixel, and its sign moves into the lowest bit.
                let difference = i64::from(pixel.wrapping_sub(last) << (32 - width) >> (32 - width));
                last = pixel;
                (difference << 1 ^ difference >> 63) as u64
            })
            .collect();
        if differences.iter().all(|&difference| difference == 0) && random.below(10) > 0 {
            bits.push(0, field_bits);
            continue;
        }
        let low = random.below(most as usize + 1) as u32;
        if low == most || differences.iter().map(|difference| difference >> low).sum::<u64>() > 40 * block.len() as u64
        {
            bits.push(most as u64 + 1, field_bits);
            differences.iter().for_each(|&difference| bits.push(difference, width));
        } else {
            bits.push(u64::from(low) + 1, field_bits);
            for difference in differences {
                bits.push(0, (difference >> low) as u32);
                bits.push(1, 1);
                bits.push(difference & ((1 << low) - 1), low);
            }
        }
    }
    bits
}

/// Parts of an axis in all combinations with those of other axes, the last axis fastest.
pub fn boxes(parts: &[Vec<Range<usize>>]) -> Vec<Vec<Range<usize>>> {
    parts.iter().fold(vec![Vec::new()], |boxes, parts| {
        let with = |known: &[Range<usize>]| {
            parts
                .iter()
                .map(|part| [known, std::slice::from_ref(part)].concat())
                .collect()
        };
        boxes.iter().flat_map(|known| -> Vec<_> { with(known) }).collect()
    })
}

/// The numbers of the pixels in a box, counted through an image of this shape.
pub fn pixels_of(wanted: &[Range<usize>], shape: &[usize]) -> Vec<usize> {
    wanted.iter().zip(shape).fold(vec![0], |numbers, (range, side)| {
        numbers
            .iter()
            .flat_map(|number| range.clone().map(move |i| number * side + i))
            .collect()
    })
}

/// The parts of an axis that its tiles cover.
pub fn tiles_of(side: usize, tile: usize) -> Vec<Range<usize>> {
    (0..side)
        .step_by(tile)
        .map(|start| start..side.min(start + tile))
        .collect()
}

/// Let `fill` write `n` numbers of 4 bytes.
pub fn filled<E>(n: usize, fill: impl FnOnce(&mut [u8]) -> Result<(), E>) -> Result<Vec<[u8; 4]>, E> {
    let mut bytes = vec![0; 4 * n + 4];
    let first = bytes.as_ptr().align_offset(4);
    let numbers = &mut bytes[first..][..4 * n];
    fill(numbers)?;
    Ok(numbers.as_chunks().0.to_vec())
}

/// A small file with a compressed image in HDU 1, and the values that a reader should find.
pub struct Example {
    pub file: Vec<u8>,
    pub values: Vec<f32>,
}

impl Example {
    /// Any shape, any tiles, integers or quantized floats, with missing pixels, and with some tiles that hold floats.
    pub fn new(random: &mut Random) -> Example {
        let axes = random.pick(&[1, 2, 2, 2, 3, 4]);
        let most = [8000, 90, 20, 9][axes - 1];
        let shape: Vec<usize> = (0..axes).map(|_| 1 + random.below(most)).collect();
        let tile: Vec<usize> = shape.iter().map(|side| 1 + random.below(side + 9)).collect();
        let size = shape.iter().product();
        let (bytepix, block, is_float) = (random.pick(&[1, 2, 4]), random.pick(&[16, 32]), random.below(2) == 0);
        let stored = random.pixels(size, bytepix);
        let blank = stored[random.below(stored.len())];
        // How the tiles that hold floats are stored. Both ways are described in `src/layout.rs`.
        let is_packed = random.below(2) == 0;
        let (column, form) = if is_packed {
            ("GZIP_COMPRESSED_DATA", "1PB")
        } else {
            ("UNCOMPRESSED_DATA", "1PE")
        };
        let (mut table, mut heap, mut values) = (Vec::new(), Vec::new(), vec![0.0; size]);
        let parts: Vec<_> = shape
            .iter()
            .zip(&tile)
            .map(|(&side, &tile)| tiles_of(side, tile))
            .collect();
        for tile in boxes(&parts) {
            let places = pixels_of(&tile, &shape);
            let (scale, zero) = if is_float {
                (random.pick(&[0.5, -3.0, 1e-3]), random.pick(&[0.0, 7.5]))
            } else {
                (1.0, 0.0)
            };
            for &i in &places {
                let value = (f64::from(stored[i]) * scale + zero) as f32;
                values[i] = if stored[i] == blank { f32::NAN } else { value };
            }
            let has_floats = is_float && random.below(8) == 0;
            let bytes = if has_floats {
                let floats: Vec<u8> = places.iter().flat_map(|&i| values[i].to_be_bytes()).collect();
                if is_packed { gzip(&floats) } else { floats }
            } else {
                let pixels: Vec<i32> = places.iter().map(|&i| stored[i]).collect();
                encode(random, &pixels, bytepix, block).bytes
            };
            // The table counts floats when they are not packed.
            let count = if has_floats && !is_packed {
                places.len()
            } else {
                bytes.len()
            };
            let (used, unused) = ([count as u32, heap.len() as u32], [0, 0]);
            let row = if has_floats { [unused, used] } else { [used, unused] };
            table.extend(row.as_flattened().iter().flat_map(|number| number.to_be_bytes()));
            table.extend([scale, zero].iter().flat_map(|number: &f64| number.to_be_bytes()));
            heap.extend(bytes);
        }
        let text = |text: &str| format!("'{text}'");
        let mut file = header(&[("SIMPLE", "T".into()), ("BITPIX", "8".into()), ("NAXIS", "0".into())]);
        let sides = |name: &str, sides: &[usize]| -> Vec<(String, String)> {
            let side = |(i, side): (usize, &usize)| (format!("{name}{}", i + 1), side.to_string());
            sides.iter().rev().enumerate().map(side).collect()
        };
        let sides = [sides("ZNAXIS", &shape), sides("ZTILE", &tile)].concat();
        let mut cards = vec![
            ("XTENSION", text("BINTABLE")),
            ("BITPIX", "8".into()),
            ("NAXIS", "2".into()),
            ("NAXIS1", "32".into()),
            ("NAXIS2", (table.len() / 32).to_string()),
            ("PCOUNT", heap.len().to_string()),
            ("GCOUNT", "1".into()),
            ("TFIELDS", "4".into()),
            ("TTYPE1", text("COMPRESSED_DATA")),
            ("TFORM1", text("1PB")),
            ("TTYPE2", text(column)),
            ("TFORM2", text(form)),
            ("TTYPE3", text("ZSCALE")),
            ("TFORM3", text("1D")),
            ("TTYPE4", text("ZZERO")),
            ("TFORM4", text("1D")),
            ("ZIMAGE", "T".into()),
            ("ZCMPTYPE", text("RICE_1")),
            ("ZBITPIX", if is_float { -32 } else { 8 * bytepix }.to_string()),
            ("ZNAXIS", axes.to_string()),
            ("ZNAME1", text("BLOCKSIZE")),
            ("ZVAL1", block.to_string()),
            ("ZNAME2", text("BYTEPIX")),
            ("ZVAL2", bytepix.to_string()),
            ("ZBLANK", blank.to_string()),
        ];
        cards.extend(sides.iter().map(|(name, side)| (name.as_str(), side.clone())));
        file.extend(header(&cards));
        file.extend(table);
        file.extend(heap);
        file.resize(file.len().next_multiple_of(2880), 0);
        Example { file, values }
    }
}

fn header(cards: &[(&str, String)]) -> Vec<u8> {
    let cards = cards.iter().map(|(name, value)| format!("{name:8}= {value:70}"));
    let text = cards.chain([format!("{:80}", "END")]).collect::<String>();
    format!("{text:width$}", width = text.len().next_multiple_of(2880)).into_bytes()
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

/// Same bits, or both NaN.
pub fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan())
}
