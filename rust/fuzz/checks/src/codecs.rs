//! Everything that packs and unpacks numbers: what was packed comes back, and any bytes give the same numbers or the
//! same error in every way that there is to unpack them.

use torchfits_tiles::dither;
use torchfits_tiles::encode::{hcompress as pack_hcompress, plio as pack_plio, rice as pack_rice};
use torchfits_tiles::kernels::{Cell, PADDING, Scaling, ZERO_CODE, aligned};
use torchfits_tiles::packed;
use torchfits_tiles::rice::{self, Rice, State};
use torchfits_tiles::scan;

use crate::Choices;
use crate::engines;
use crate::limits::{USUAL, within};

/// Change some bytes, or cut the end off, or add something behind it.
fn damage(choices: &mut Choices, bytes: &mut Vec<u8>) {
    for _ in 0..choices.below(4) {
        let at = choices.below(bytes.len() + 1);
        match choices.below(8) {
            0 => bytes.truncate(at),
            1 => bytes.extend(choices.bytes(9)),
            2 => bytes.extend_from_within(at..),
            // The first bytes decide the most.
            3 => _ = bytes.get_mut(at % 32).map(|byte| *byte = choices.byte()),
            _ => _ = bytes.get_mut(at).map(|byte| *byte ^= choices.byte()),
        }
    }
}

/// A stream behind which stands something that nobody may take for a part of it.
fn padded(stream: &[u8]) -> Vec<u8> {
    [stream, &[0xa5; PADDING]].concat()
}

/// RICE_1, with several cells at the same time.
pub fn rice(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (bytepix, block) = (choices.pick(&[1, 2, 4]), choices.pick(&[32, 16, 32]));
    let rice = Rice { bytepix, block };
    let (n, n_px) = (1 + choices.below(2000), 1 + choices.below(300));
    let (is_packed, odd) = (choices.yes(), choices.below(40));
    let odd_state = State {
        bit: choices.number() as u32,
        last: rice::wrap(choices.byte().into(), bytepix),
    };
    let mut writer = pack_rice::Writer::default();
    let (stream, pixels) = if is_packed && block == 32 {
        let mut damages = Choices::new(choices.bytes(12));
        let pixels = choices.numbers(n, bytepix as usize);
        let packed = match bytepix {
            1 => pack_rice::encode(
                &pixels.iter().map(|&pixel| pixel as u8).collect::<Vec<_>>(),
                &mut writer,
            ),
            2 => pack_rice::encode(
                &pixels.iter().map(|&pixel| pixel as i16).collect::<Vec<_>>(),
                &mut writer,
            ),
            _ => pack_rice::encode(&pixels, &mut writer),
        };
        let mut stream = packed.to_vec();
        damage(&mut damages, &mut stream);
        let pixels = (stream == packed).then_some(pixels);
        (stream, pixels)
    } else {
        (choices.rest().to_vec(), None)
    };
    if stream.len() < bytepix as usize {
        return;
    }
    // As big-endian bytes, which tables have.
    let mut numbers = vec![0; n * bytepix as usize];
    let all = torchfits_tiles::blocks::rice_decode(&stream, bytepix as usize, &mut numbers);
    let mut decoded = vec![0; n];
    let end = rice::decode(&stream, State::first(&stream, rice), rice, &mut decoded);
    let is_cut = u64::from(end.bit) > 8 * stream.len() as u64;
    if block == 32 {
        assert_eq!(all.is_err(), is_cut, "{all:?}, {end:?} of {} bytes", stream.len());
        for (bytes, &pixel) in numbers.chunks(bytepix as usize).zip(&decoded) {
            assert!(is_cut || *bytes == pixel.to_be_bytes()[4 - bytepix as usize..]);
        }
    }
    if let Some(pixels) = pixels {
        let same = decoded.iter().zip(&pixels);
        assert!(
            same.map(|(a, b)| (a, rice::wrap(*b as u32, bytepix)))
                .all(|(a, b)| *a == b)
        );
        assert!(!is_cut && u64::from(end.bit).div_ceil(8) == stream.len() as u64);
    }

    // Cells begin where blocks do.
    let n_px = n_px.next_multiple_of(block as usize).min(n);
    let mut from = vec![State::first(&stream, rice)];
    for pixels in decoded.chunks_mut(n_px).take(39) {
        from.push(rice::decode(&stream, from[from.len() - 1], rice, pixels));
    }
    if odd < from.len() {
        from[odd] = odd_state;
    }
    let padded = padded(&stream);
    let cells: Vec<_> = from.iter().map(|&from| Cell::new(&padded, from)).collect();
    let mut found = Vec::new();
    for (name, kernels) in engines::all() {
        let (mut room, mut ends) = (
            vec![0x5a5a; cells.len() * n_px + 64],
            vec![State::default(); cells.len()],
        );
        let out = aligned(&mut room, cells.len() * n_px);
        let is_damaged = kernels.rice_cells(&cells, rice, n_px, out, &mut ends);
        found.push((name, is_damaged, out.to_vec(), ends));
    }
    let (_, _, expected, right) = &found[0];
    for (name, is_damaged, pixels, ends) in &found[1..] {
        for cell in 0..cells.len() {
            let beyond = |state: State| u64::from(state.bit) > 8 * stream.len() as u64;
            if beyond(right[cell]) || beyond(from[cell]) {
                assert!(
                    *is_damaged || beyond(from[cell]) || beyond(ends[cell]),
                    "{name}: cell {cell} ends inside"
                );
                continue;
            }
            assert!(
                !is_damaged || right.iter().chain(&from).any(|&state| beyond(state)),
                "{name} finds damage"
            );
            if !is_damaged {
                assert_eq!(ends[cell], right[cell], "{name}: the end of cell {cell}");
                let range = cell * n_px..(cell + 1) * n_px;
                assert!(
                    pixels[range.clone()] == expected[range],
                    "{name}: the pixels of cell {cell}"
                );
            }
        }
    }
}

/// The states of a long tile of RICE_1, for which many decoders begin anywhere in the stream.
pub fn states(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (bytepix, threads) = (choices.pick(&[1, 2, 4]), 1 + choices.below(3));
    let (cell_px, times) = (32 << choices.below(6), 1 + choices.below(60));
    let rice = Rice { bytepix, block: 32 };
    let damages = &mut Choices::new(choices.bytes(12));
    let some = choices.numbers(4000, bytepix as usize);
    let n = 1 + damages.below(some.len() * times);
    // Every time a little further away, so that no block is like the one before.
    let pixels: Vec<i32> = (0..n)
        .map(|i| some[i % some.len()].wrapping_add((i / some.len()) as i32))
        .collect();
    let mut writer = pack_rice::Writer::default();
    let packed = match bytepix {
        1 => pack_rice::encode(
            &pixels.iter().map(|&pixel| pixel as u8).collect::<Vec<_>>(),
            &mut writer,
        ),
        2 => pack_rice::encode(
            &pixels.iter().map(|&pixel| pixel as i16).collect::<Vec<_>>(),
            &mut writer,
        ),
        _ => pack_rice::encode(&pixels, &mut writer),
    };
    let mut stream = packed.to_vec();
    damage(damages, &mut stream);
    if stream.len() < bytepix as usize {
        return;
    }
    let (padded, mut state) = (padded(&stream), State::first(&stream, rice));
    let mut expected = vec![state];
    let mut decoded = vec![0; cell_px];
    for cell in pixels.chunks(cell_px) {
        state = rice::decode(&stream, state, rice, &mut decoded[..cell.len()]);
        expected.push(state);
    }
    let expected = (u64::from(state.bit) <= 8 * stream.len() as u64).then_some(expected);
    for (name, kernels) in engines::all() {
        let found = within(USUAL, || scan::states(&padded, n, cell_px, rice, &kernels, threads));
        assert!(
            found == expected,
            "{name}: {n} pixels in cells of {cell_px}, with {threads} threads"
        );
    }
}

/// PLIO_1.
pub fn plio(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let n = 1 + choices.below(20_000);
    if choices.yes() {
        let pixels: Vec<_> = choices.numbers(n, 4).iter().map(|&pixel| pixel & 0xfff_ffff).collect();
        let packed = pack_plio::encode(&pixels);
        assert!(torchfits_tiles::plio::decode(&packed, n).unwrap() == pixels);
        // Fewer pixels are the first ones.
        assert!(torchfits_tiles::plio::decode(&packed, n / 2).unwrap() == pixels[..n / 2]);
    } else {
        let list = choices.rest();
        let pixels = within(USUAL, || torchfits_tiles::plio::decode(list, n));
        assert!(pixels.is_none_or(|pixels| pixels.len() == n));
    }
}

/// HCOMPRESS_1, whole and in boxes.
pub fn hcompress(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (rows, columns) = (1 + choices.below(70), 1 + choices.below(140));
    let (wide, smooth, scale) = (choices.yes(), choices.yes(), choices.pick(&[0, 1, 2, 5, 1000]));
    let y = choices.below(rows);
    let x = choices.below(columns);
    let (height, width) = (1 + choices.below(rows - y), 1 + choices.below(columns - x));
    let is_packed = choices.yes();
    let (stream, pixels) = if is_packed {
        let mut damages = Choices::new(choices.bytes(12));
        let pixels = choices.numbers(rows * columns, 4);
        let packed = pack_hcompress::encode(&pixels, rows, scale, wide);
        let mut stream = packed.clone();
        damage(&mut damages, &mut stream);
        // Without 64 bits, large numbers wrap around.
        let is_exact = scale <= 1 && !smooth && (wide || pixels.iter().all(|pixel| pixel.unsigned_abs() < 1 << 20));
        let is_right = stream == packed && rows > 1 && columns > 1;
        (stream, is_right.then_some((pixels, is_exact)))
    } else {
        let header = [
            &[0xdd, 0x99][..],
            &(rows as u32).to_be_bytes(),
            &(columns as u32).to_be_bytes(),
        ]
        .concat();
        ([&header, choices.rest()].concat(), None)
    };
    let (padded, shape) = (padded(&stream), (rows, columns));
    let whole = (0..rows, 0..columns);
    let mut found = Vec::new();
    for (name, kernels) in engines::all() {
        let mut out = vec![0; rows * columns];
        let done = kernels.hcompress_box(&padded, shape, whole.clone(), wide, smooth, &mut out);
        found.push((name, done.map(|()| out)));
        let mut part = vec![0; height * width];
        let wanted = (y..y + height, x..x + width);
        let done = kernels.hcompress_box(&padded, shape, wanted, wide, smooth, &mut part);
        let (_, whole) = found.last().unwrap();
        assert_eq!(
            done.is_some(),
            whole.is_some(),
            "{name}: only a box, or only the tile, is damaged"
        );
        let rows = whole.iter().flat_map(|whole| whole.chunks(columns).skip(y));
        for (part, whole) in part.chunks(width).zip(rows) {
            assert!(
                *part == whole[x..x + width],
                "{name}: {height} x {width} pixels from ({y}, {x})"
            );
        }
    }
    for (name, pixels) in &found[1..] {
        assert_eq!(pixels.is_some(), found[0].1.is_some(), "{name} finds other damage");
        assert!(*pixels == found[0].1, "{name} finds other pixels");
    }
    if let Some((pixels, is_exact)) = pixels {
        let decoded = found[0].1.as_ref().expect("what was packed can be unpacked");
        assert!(!is_exact || *decoded == pixels);
    }
}

/// A file that is packed as a whole, with gzip, bzip2 or compress.
pub fn packed_file(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let start: &[u8] = choices.pick(&[&[0x1f, 0x9d][..], b"BZh9", &[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3], &[]]);
    let packed = [start, choices.rest()].concat();
    // `compress` has a list of what the codes mean, and a byte of a gzip file can stand for a thousand. A block of
    // bzip2 holds up to 47 MB, and a list that grows is there twice for a moment.
    let most = (64 << 20) + 5000 * packed.len() + (150 << 20) * blocks(&packed);
    let unpacked = within(most, || packed::unpack(&packed));
    if let Ok(unpacked) = unpacked {
        assert!(!unpacked.bytes.is_empty());
    }
}

/// How many blocks of bzip2 can begin here: each of them does with the same 48 bits, behind any bit.
fn blocks(packed: &[u8]) -> usize {
    let mut last = 0_u64;
    let bits = packed
        .iter()
        .flat_map(|byte| (0..8).rev().map(move |bit| byte >> bit & 1));
    let begins = |bit: &u8| {
        last = last << 1 | u64::from(*bit);
        last << 16 >> 16 == 0x3141_5926_5359
    };
    bits.filter(begins).count()
}

/// Stored integers that become floats, with dithers and without.
pub fn floats(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let n = choices.below(400);
    let mut number = || match choices.below(8) {
        0 => f64::from_bits(choices.number()),
        1 => f64::from(f32::from_bits(choices.number() as u32)),
        how => [0.0, 1.0, -3.0, 0.1, 1e-30, 1e38][how - 2],
    };
    let (scale, zero) = (number(), number());
    let blank = choices.pick(&[None, Some(0), Some(ZERO_CODE.into()), Some(-1), Some(1 << 40)]);
    let (exact_zero, tile, pixel) = (choices.yes(), choices.below(1 << 16), choices.below(1 << 20));
    let random = choices.yes().then(|| dither::numbers(tile, pixel));
    let n = random.map_or(n, |random| random.len().min(n));
    // The kernels may begin at any distance from the start of a vector.
    let skip = choices.below(16).min(n);
    let mut stored = choices.numbers(n, 4);
    stored
        .iter_mut()
        .step_by(7)
        .for_each(|number| *number = if exact_zero { ZERO_CODE } else { *number });
    let (stored, random) = (&stored[skip..], random.map(|random| &random[skip..n]));
    let how = Scaling { scale, zero, blank };
    let mut found = Vec::new();
    for (name, kernels) in engines::all() {
        let mut out = vec![0_f32; stored.len()];
        let mut bytes = vec![0; 4 * stored.len() + 4];
        let first = bytes.as_ptr().align_offset(4);
        let room = &mut bytes[first..][..4 * stored.len()];
        kernels.to_float32(stored, &how, random, exact_zero, room);
        for (value, bytes) in out.iter_mut().zip(room.as_chunks().0) {
            *value = f32::from_ne_bytes(*bytes);
        }
        found.push((name, out));
    }
    for (i, &number) in stored.iter().enumerate() {
        let expected = match random {
            _ if blank == Some(number.into()) => f32::NAN,
            _ if exact_zero && number == ZERO_CODE => 0.0,
            Some(random) => ((f64::from(number) - f64::from(random[i]) + 0.5) * scale + zero) as f32,
            None => (f64::from(number) * scale + zero) as f32,
        };
        for (name, values) in &found {
            let is_same = values[i].to_bits() == expected.to_bits() || values[i].is_nan() && expected.is_nan();
            assert!(is_same, "{name}: {number} becomes {} instead of {expected}", values[i]);
        }
    }
}
