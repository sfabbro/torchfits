//! Everything that packs and unpacks numbers: what was packed comes back, and any bytes give the same numbers or the
//! same error in every way that there is to unpack them.

use std::io::{Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::thread;

use bolide_pack::bzip2 as packed_bzip2;
use bolide_pack::deflate::{self, Job, Jobs, Packer, Parts, Trouble, Unpacker, Wrapper};
use flate2::{Compression, Decompress, FlushDecompress, Status};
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

/// What another library makes of a stream: all bytes that come out, and how many go in when it is right.
fn inflate(stream: &[u8], wrapper: Wrapper, room: usize) -> (Vec<u8>, Result<usize, Trouble>) {
    let mut inflate = match wrapper {
        Wrapper::None => Decompress::new(false),
        Wrapper::Zlib => Decompress::new(true),
        Wrapper::Gzip => Decompress::new_gzip(15),
    };
    let mut out = vec![0; room + 1];
    let result = loop {
        let before = (inflate.total_in() as usize, inflate.total_out() as usize);
        let status = inflate.decompress(&stream[before.0..], &mut out[before.1..], FlushDecompress::None);
        let after = (inflate.total_in() as usize, inflate.total_out() as usize);
        match status {
            _ if after.1 > room => break Err(Trouble::TooLong),
            Ok(Status::StreamEnd) => break Ok(after.0),
            Ok(_) if after == before => break Err(Trouble::Cut),
            Ok(_) => {}
            Err(_) => break Err(Trouble::Invalid),
        }
    };
    out.truncate(inflate.total_out() as usize);
    (out, result)
}

/// Some bytes that a packer can make smaller: the ones that are there, more than once.
fn content(choices: &mut Choices) -> Vec<u8> {
    let (times, step) = (choices.pick(&[1, 1, 2, 40, 300]), choices.byte());
    let some = choices.rest();
    (0..times)
        .flat_map(|i| {
            some.iter()
                .map(move |&byte| byte.wrapping_add((i as u8).wrapping_mul(step)))
        })
        .collect()
}

/// A stream of DEFLATE: any bytes, or something that was packed and then damaged.
fn stream(choices: &mut Choices, wrapper: Wrapper) -> Vec<u8> {
    match choices.below(4) {
        0 => {
            let start: &[u8] = match wrapper {
                Wrapper::None => &[],
                Wrapper::Zlib => &[0x78, 0x9c],
                Wrapper::Gzip => &[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3],
            };
            [start, choices.rest()].concat()
        }
        1 => {
            let mut damages = Choices::new(choices.bytes(16));
            let bytes = content(choices);
            let mut out = vec![0; Packer::most(bytes.len())];
            let size = Packer::default()
                .pack(&bytes, wrapper, &mut out)
                .expect("there is room");
            out.truncate(size);
            let (again, read) = inflate(&out, wrapper, bytes.len());
            assert!(
                again == bytes && read == Ok(size),
                "what we have packed is not what others unpack: {read:?}"
            );
            damage(&mut damages, &mut out);
            out
        }
        _ => {
            let level = Compression::new(choices.below(10) as u32);
            let mut damages = Choices::new(choices.bytes(16));
            let bytes = content(choices);
            let mut out = Vec::new();
            match wrapper {
                Wrapper::None => _ = flate2::read::DeflateEncoder::new(&bytes[..], level).read_to_end(&mut out),
                Wrapper::Zlib => _ = flate2::read::ZlibEncoder::new(&bytes[..], level).read_to_end(&mut out),
                Wrapper::Gzip => _ = flate2::read::GzEncoder::new(&bytes[..], level).read_to_end(&mut out),
            }
            damage(&mut damages, &mut out);
            out
        }
    }
}

const WRAPPERS: [Wrapper; 3] = [Wrapper::None, Wrapper::Zlib, Wrapper::Gzip];

/// See that a result is the one of the other library.
fn compare(
    how: &str,
    unpacked: Result<(usize, usize), Trouble>,
    out: &[u8],
    (bytes, result): &(Vec<u8>, Result<usize, Trouble>),
) {
    match *result {
        Ok(size) => {
            assert_eq!(unpacked, Ok((size, bytes.len())), "{how}");
            assert!(out[..bytes.len()] == *bytes, "{how}");
        }
        // Where a stream is also too long, nobody has to find the same first.
        Err(Trouble::TooLong) => assert!(unpacked.is_err(), "{how}"),
        Err(trouble) => assert_eq!(unpacked, Err(trouble), "{how}"),
    }
}

/// DEFLATE, one stream in every way.
pub fn deflate(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let wrapper = choices.pick(&WRAPPERS);
    let room = choices.pick(&[1 << 16, 0, 1, 100, 4000, 1 << 16]) + choices.below(256);
    let (width, mostly_literals, size) = (4 + choices.below(8), choices.yes(), 1 + choices.below(3000));
    let stream = stream(choices, wrapper);
    let expected = inflate(&stream, wrapper, room);
    // Each time in a room of its own, so that a sanitizer sees when somebody leaves it.
    let mut out = vec![0; room];
    compare("alone", deflate::unpack(&stream, wrapper, &mut out), &out, &expected);
    let mut out = vec![0; room];
    let unpacked = deflate::unpack_with_tables(&stream, wrapper, &mut out, width, mostly_literals);
    compare("with chosen tables", unpacked, &out, &expected);

    let mut more = b"before".to_vec();
    let read = deflate::unpack_more(&stream, wrapper, room, &mut more);
    match expected.1 {
        Err(Trouble::TooLong) => assert!(read.is_err()),
        result => assert_eq!(read, result),
    }
    assert!(more.starts_with(b"before") && more.len() <= 6 + room);
    // Files that are cut can be read as far as they go.
    assert!(matches!(read, Err(Trouble::Invalid | Trouble::TooLong)) || more[6..] == expected.0);

    if wrapper == Wrapper::Gzip {
        let parts = Parts::of(&stream, size).and_then(|parts| {
            (0..parts.count()).for_each(|part| parts.unpack(part));
            parts.finish()
        });
        if let Some((bytes, read)) = parts {
            let mut whole = Vec::new();
            assert_eq!(deflate::unpack_more(&stream, wrapper, usize::MAX, &mut whole), Ok(read));
            assert!(bytes == whole, "parts of {size} bytes give something else");
        }
    }
}

/// Content for a stream with many blocks, in pieces, and whether a block ends behind each of them. Matches reach as far
/// back as they can.
fn pieces(choices: &mut Choices) -> Vec<(Vec<u8>, bool)> {
    let (mut all, mut pieces) = (Vec::new(), Vec::new());
    for number in 0..4 + choices.below(28) {
        let (how, size, far) = (choices.byte(), 1 + choices.below(12_000), 1 + choices.below(1 << 15));
        let mut state = (usize::from(how) + number) as u64;
        let first = all.len();
        for i in 0..size {
            state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29) ^ 0x55;
            let letter = b' ' + (state >> 20) as u8 % (2 + how / 4);
            all.push(match how % 4 {
                0 | 1 => letter,
                2 if i % 300 > 2 && far <= all.len() => all[all.len() - far],
                2 => letter,
                _ => how,
            });
        }
        pieces.push((all[first..].to_vec(), how & 32 == 0));
    }
    pieces
}

/// One long stream of gzip in parts on several threads, which guess where its blocks begin.
pub fn deflate_parts(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (is_ours, level) = (choices.below(4) == 0, choices.below(10) as u32);
    let (size, threads) = (choices.pick(&[1000, 300, 5000, 20_000, 60_000]), 1 + choices.below(3));
    let mut damages = Choices::new(choices.bytes(16));
    let is_damaged = choices.below(4) == 3;
    let pieces = pieces(choices);
    let content: Vec<u8> = pieces.iter().flat_map(|(piece, _)| piece).copied().collect();
    let mut stream = Vec::new();
    if is_ours {
        stream.resize(Packer::most(content.len()), 0);
        let used = Packer::default().pack(&content, Wrapper::Gzip, &mut stream);
        stream.truncate(used.expect("there is room for all"));
    } else {
        let mut packer = flate2::write::GzEncoder::new(&mut stream, Compression::new(level));
        for (piece, ends) in &pieces {
            packer.write_all(piece).expect("it goes to memory");
            if *ends {
                packer.flush().expect("it goes to memory");
            }
        }
        packer.finish().expect("it goes to memory");
    }
    if is_damaged {
        damage(&mut damages, &mut stream);
    }
    let mut whole = Vec::new();
    let read = deflate::unpack_more(&stream, Wrapper::Gzip, 1 << 24, &mut whole);
    assert!(is_damaged || read == Ok(stream.len()) && whole == content);
    let Some(parts) = Parts::of(&stream, size) else {
        return;
    };
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(part) = Some(next.fetch_add(1, Relaxed)).filter(|&part| part < parts.count()) {
                    parts.unpack(part);
                }
            });
        }
    });
    if let Some((bytes, used)) = parts.finish() {
        assert!(
            (Ok(used), &bytes) == (read, &whole),
            "parts of {size} bytes give something else"
        );
    }
}

/// Streams that are unpacked at the same time.
struct Together<'a> {
    left: Vec<Job<'a, usize>>,
    done: Vec<Option<Result<(usize, usize), Trouble>>>,
}

impl<'a> Jobs<'a> for Together<'a> {
    type Label = usize;

    fn next(&mut self) -> Option<Job<'a, usize>> {
        self.left.pop()
    }

    fn done(&mut self, job: Job<'a, usize>, result: Result<(usize, usize), Trouble>) {
        assert!(self.done[job.label].replace(result).is_none(), "a job is done twice");
    }
}

/// DEFLATE, several streams at the same time.
pub fn deflate_together(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let wrapper = choices.pick(&WRAPPERS);
    let count = 1 + choices.below(7);
    let mut streams = Vec::new();
    for _ in 0..count {
        let room = choices.below(1 << 13);
        let size = choices.below(1 << 10);
        streams.push((stream(&mut Choices::new(choices.bytes(size)), wrapper), room));
    }
    let mut rooms: Vec<Vec<u8>> = streams.iter().map(|(_, room)| vec![0; *room]).collect();
    let left = streams.iter().zip(&mut rooms).enumerate();
    let mut jobs = Together {
        left: left
            .map(|(label, ((packed, _), out))| Job { packed, out, label })
            .collect(),
        done: vec![None; streams.len()],
    };
    Unpacker::default().unpack_each(wrapper, &mut jobs);
    for (i, unpacked) in jobs.done.into_iter().enumerate() {
        let (packed, room) = &streams[i];
        let unpacked = unpacked.expect("every job is done");
        compare(
            &format!("stream {i}"),
            unpacked,
            &rooms[i],
            &inflate(packed, wrapper, *room),
        );
    }
}

/// BZIP2, one stream and all that follow each other.
pub fn bzip2(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (most, at_once) = (
        choices.pick(&[1 << 20, 0, 1, 1000]) + choices.below(100),
        1 + choices.below(8),
    );
    let stream = match choices.below(4) {
        0 => [b"BZh1", choices.rest()].concat(),
        how => {
            let mut damages = Choices::new(choices.bytes(16));
            let split = usize::from(choices.byte());
            let bytes = content(choices);
            let (first, second) = bytes.split_at(split.min(bytes.len()));
            let mut out = Vec::new();
            for bytes in [first, second] {
                if how == 1 {
                    packed_bzip2::Packer::default().pack(bytes, &mut out);
                } else {
                    let level = bzip2::Compression::new(1 + split as u32 % 9);
                    _ = bzip2::read::BzEncoder::new(bytes, level).read_to_end(&mut out);
                }
            }
            damage(&mut damages, &mut out);
            out
        }
    };
    let theirs = {
        let mut out = Vec::new();
        let done = bzip2::read::BzDecoder::new(&stream[..])
            .take(most as u64 + 1)
            .read_to_end(&mut out);
        done.ok().filter(|_| out.len() <= most).map(|_| out)
    };
    let mut ours = vec![1; 3];
    let done = packed_bzip2::Unpacker::default().unpack(&stream, most, &mut ours);
    assert!(done.map(|()| ours) == theirs, "one stream");

    let run = |count: usize, work: &(dyn Fn(usize) + Sync)| (0..count).for_each(work);
    let mut all = b"before".to_vec();
    let read = packed_bzip2::unpack_together(&stream, at_once, &run, &mut all);
    let (mut expected, mut rest) = (b"before".to_vec(), &stream[..read]);
    while !rest.is_empty() {
        let mut one = bzip2::bufread::BzDecoder::new(rest);
        one.read_to_end(&mut expected).expect("these streams are right");
        rest = one.into_inner();
    }
    assert!(all == expected, "{at_once} blocks at once");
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
