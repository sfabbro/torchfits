//! The states of a long tile, found from many places of its stream at once.
//!
//! Nothing in a RICE_1 stream says where a block begins. So a tile without states is decoded from its start, one code
//! after the other, which takes about four times as long as many cells side by side, and only one thread can do it.
//!
//! But a decoder that starts anywhere in the stream is right before long. What it finds first is nonsense, until one of
//! its blocks ends by chance where a true one begins. From there on it finds the true blocks. It only does not know how
//! many pixels came before them, and all of its pixels are wrong by the same number. Both are clear as soon as the
//! decoder that comes from the start of the stream arrives at a block that this one has seen.
//!
//! So the stream is cut into regions, and a decoder notes the blocks of each. In the end one walk goes through all of
//! them, from the first block of the tile to the last one. It believes a region only from a block on that it has
//! reached itself, so the states are the same as those of a single decoder, whatever is in the stream.

use std::iter;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use crate::disk::in_parallel;
use crate::kernels::{Cell, Kernels, PADDING, aligned};
use crate::rice::{self, Rice, State, field_bits, wrap};

/// Each thread has so many decoders side by side, as many as the fastest kernel takes at once.
const SIDE_BY_SIDE: usize = 48;
/// A region has about so many blocks, or fewer if all decoders get one then. Every region takes a search, and with
/// large ones, some decoders have nothing left to do at the end while others are not done yet.
const BLOCKS: usize = 2048;
const FEWEST_BLOCKS: usize = 512;
/// A decoder notes no more blocks than this. Blocks without differences take so few bits that a damaged stream could
/// have any number of them.
const MOST_BLOCKS: usize = 1 << 16;
/// Whether a block starts at some bit shows in the numbers of low bits there and in the next blocks. In an image they
/// change slowly. So many of them in a row have to look right.
const SEEN: u32 = 4;
/// A block with a larger number is so rare that nobody looks for it.
const WIDEST: u32 = 14;
/// The search for a start ends after so many bits. Then the decoder starts anywhere.
const SEARCHED: u32 = 4096;
/// So many blocks are decoded alone at once, on the way to one that a region knows.
const ALONE: usize = 32;

/// The states of all cells of a tile with `n_px` pixels, whose stream comes with its padding. None if the stream ends
/// before the tile does, or is too long for the numbers here.
pub fn states(
    padded: &[u8],
    n_px: usize,
    cell_px: usize,
    rice: Rice,
    kernels: &Kernels,
    threads: usize,
) -> Option<Vec<State>> {
    let bits = 8 * (padded.len() - PADDING) as u64;
    let stream = Stream {
        padded,
        rice,
        end: u32::try_from(bits).ok()?,
    };
    let first = State::first(padded, rice);
    let length = bits.checked_sub(first.bit.into())?;
    let blocks = n_px / rice.block as usize;
    let count = (blocks / BLOCKS).max(SIDE_BY_SIDE * threads);
    let count = count.min(blocks / FEWEST_BLOCKS).max(1);
    let cut = |i: usize| first.bit + (length * i as u64 / count as u64) as u32;
    let regions: Vec<Region> = (0..count).map(|i| (cut(i)..cut(i + 1), Mutex::default())).collect();
    let next = AtomicUsize::new(0);
    in_parallel(threads, (0..threads.clamp(1, count)).collect(), |_| {
        stream.decode_regions(&regions, &next, kernels);
        Ok(())
    })
    .ok()?;

    let mut walk = Walk {
        stream,
        states: Vec::with_capacity(n_px.div_ceil(cell_px) + 1),
        at: first,
        blocks: 0,
        all: blocks,
        per_cell: cell_px / rice.block as usize,
    };
    walk.states.push(first);
    for (_, noted) in regions {
        walk.through(&noted.into_inner().unwrap())?;
    }
    walk.finish(n_px, cell_px)
}

struct Stream<'a> {
    padded: &'a [u8],
    rice: Rice,
    /// The number of its bits.
    end: u32,
}

/// Its bits, and the states in front of the blocks that a decoder has found there.
type Region = (Range<u32>, Mutex<Vec<State>>);

impl Stream<'_> {
    /// Decode one region after the other, many at a time, until nobody has begun one that is left.
    fn decode_regions(&self, regions: &[Region], next: &AtomicUsize, kernels: &Kernels) {
        let block = self.rice.block as usize;
        let mut waiting = iter::from_fn(|| {
            let region = next.fetch_add(1, Relaxed);
            Some(Decoder::new(self, region, regions.get(region)?.0.clone()))
        })
        .fuse();
        let (mut decoders, mut cells) = (Vec::new(), Vec::new());
        let (mut ends, mut buffer) = ([State::default(); SIDE_BY_SIDE], Vec::new());
        loop {
            decoders.extend(waiting.by_ref().take(SIDE_BY_SIDE - decoders.len()));
            let new = decoders[cells.len()..].iter();
            cells.extend(new.map(|decoder| Cell::new(self.padded, decoder.state())));
            if cells.is_empty() {
                return;
            }
            let (ends, pixels) = (&mut ends[..cells.len()], aligned(&mut buffer, cells.len() * block));
            // Nonsense can look like damage. Whether the stream is damaged shows on the walk.
            kernels.rice_cells(&cells, self.rice, block, pixels, ends);
            let mut is_one_done = false;
            for ((decoder, cell), end) in decoders.iter_mut().zip(&mut cells).zip(ends) {
                let state = decoder.go(self, *end);
                cell.go_on(state);
                is_one_done |= decoder.is_done(state);
            }
            for i in (0..decoders.len()).rev().filter(|_| is_one_done) {
                if decoders[i].is_done(decoders[i].state()) {
                    cells.swap_remove(i);
                    let Decoder { region, states, .. } = decoders.swap_remove(i);
                    *regions[region].1.lock().unwrap() = states;
                }
            }
        }
    }

    /// The bits from this one on, the first one highest. At least 57 of them are in the stream or its padding.
    #[inline(always)]
    fn bits(&self, at: u32) -> u64 {
        let first = (at / 8) as usize;
        let bytes = self.padded.get(first..first + 8);
        bytes.map_or(0, |bytes| u64::from_be_bytes(bytes.try_into().unwrap())) << (at % 8)
    }

    /// The number in front of a block that would start here, if it is one of those that a search looks for.
    #[inline(always)]
    fn field(&self, at: u32) -> Option<u32> {
        let field = (self.bits(at) >> (64 - field_bits(self.rice.bytepix))) as u32;
        (1..=WIDEST).contains(&field).then_some(field)
    }
}

/// Decodes a region, one block after the other.
struct Decoder {
    region: usize,
    end: u32,
    /// The states in front of all blocks since the start, which is never empty.
    states: Vec<State>,
    /// The search looks no further than this.
    limit: u32,
    /// The number in front of the last block, and how many of them in a row have looked right.
    field: u32,
    seen: u32,
}

impl Decoder {
    fn new(stream: &Stream, region: usize, bits: Range<u32>) -> Decoder {
        let mut states = Vec::with_capacity(BLOCKS);
        // Only the first region is known to start with a block.
        states.push(State {
            bit: bits.start,
            last: 0,
        });
        let mut decoder = Decoder {
            region,
            end: bits.end,
            states,
            limit: bits.end.min(bits.start.saturating_add(SEARCHED)),
            field: 0,
            seen: SEEN,
        };
        if region > 0 {
            decoder.search(stream, bits.start);
        }
        decoder
    }

    #[inline(always)]
    fn state(&self) -> State {
        self.states[self.states.len() - 1]
    }

    /// Whether it has come to the end of its region with this state.
    #[inline(always)]
    fn is_done(&self, state: State) -> bool {
        state.bit >= self.end || self.states.len() >= MOST_BLOCKS
    }

    /// Start again at the first bit from this one on where a block could begin. If there is none, any start will do.
    fn search(&mut self, stream: &Stream, from: u32) -> State {
        let found = (from..self.limit).find_map(|bit| Some((bit, stream.field(bit)?)));
        self.states.truncate(1);
        self.seen = SEEN;
        if let Some((bit, field)) = found {
            (self.states[0].bit, self.field, self.seen) = (bit, field, 0);
        }
        self.states[0]
    }

    /// Go on to the state after one more block, which a kernel has found. Returns where the next block starts.
    #[inline]
    fn go(&mut self, stream: &Stream, end: State) -> State {
        if self.seen < SEEN {
            match stream.field(end.bit) {
                Some(field) if field.abs_diff(self.field) <= 1 => (self.field, self.seen) = (field, self.seen + 1),
                _ => return self.search(stream, self.states[0].bit + 1),
            }
        }
        let before = self.states[self.states.len() - 1].bit;
        self.states.push(end);
        // Where an image is empty, there are very many blocks without differences in a row. They have nothing but the
        // number in front, which is 0.
        let width = field_bits(stream.rice.bytepix);
        if end.bit - before == width {
            return self.pass_empty_blocks(stream, end, width);
        }
        end
    }

    fn pass_empty_blocks(&mut self, stream: &Stream, mut state: State, width: u32) -> State {
        while !self.is_done(state) {
            let count = stream.bits(state.bit).leading_zeros().min(57) / width;
            if count == 0 {
                break;
            }
            let bits = (1..=count).map(|i| state.bit + i * width);
            self.states.extend(bits.map(|bit| State { bit, ..state }));
            state.bit += count * width;
        }
        state
    }
}

/// The way through all blocks of a tile.
struct Walk<'a> {
    stream: Stream<'a>,
    /// Those of the cells so far.
    states: Vec<State>,
    /// The state after so many blocks.
    at: State,
    blocks: usize,
    /// The blocks that have all of their pixels, and those of a cell.
    all: usize,
    per_cell: usize,
}

impl Walk<'_> {
    /// Go on through a region with the states that its decoder has noted. None if the stream ends before the tile does.
    fn through(&mut self, mut noted: &[State]) -> Option<()> {
        while self.blocks < self.all {
            noted = &noted[noted.partition_point(|state| state.bit < self.at.bit)..];
            match noted {
                // The next region can know the way.
                [] => break,
                [known, next @ ..] if known.bit == self.at.bit => {
                    self.follow(next, self.at.last.wrapping_sub(known.last));
                    break;
                }
                _ => self.go_alone(noted)?,
            }
        }
        Some(())
    }

    /// Go on to the states after the next blocks, whose pixels are too low by `offset`.
    fn follow(&mut self, next: &[State], offset: i32) {
        let bytepix = self.stream.rice.bytepix;
        let right = |state: &State| State {
            bit: state.bit,
            last: wrap(state.last.wrapping_add(offset) as u32, bytepix),
        };
        let next = &next[..next.len().min(self.all - self.blocks)];
        let to_the_next_cell = self.per_cell - self.blocks % self.per_cell;
        let ends = next.iter().skip(to_the_next_cell - 1).step_by(self.per_cell);
        self.states.extend(ends.map(right));
        self.blocks += next.len();
        self.at = next.last().map_or(self.at, right);
    }

    /// Decode some blocks, up to one that is noted.
    fn go_alone(&mut self, noted: &[State]) -> Option<()> {
        let Stream { padded, rice, end } = self.stream;
        let count = ALONE.min(self.all - self.blocks);
        let mut ends = [State::default(); ALONE];
        let mut pixels = vec![0; count * rice.block as usize];
        let stream = &padded[..padded.len() - PADDING];
        rice::decode_cells(
            stream,
            self.at,
            rice,
            rice.block as usize,
            &mut pixels,
            &mut ends[..count],
        );
        let is_noted = |end: &State| noted.binary_search_by_key(&end.bit, |state| state.bit).is_ok();
        let n = ends[..count].iter().position(is_noted).map_or(count, |i| i + 1);
        self.follow(&ends[..n], 0);
        (self.at.bit <= end).then_some(())
    }

    /// Go on to the last pixel of the tile.
    fn finish(mut self, n_px: usize, cell_px: usize) -> Option<Vec<State>> {
        while self.blocks < self.all {
            self.go_alone(&[])?;
        }
        let Stream { padded, rice, end } = self.stream;
        if !n_px.is_multiple_of(cell_px) {
            let mut rest = vec![0; n_px % rice.block as usize];
            if !rest.is_empty() {
                self.at = rice::decode(&padded[..padded.len() - PADDING], self.at, rice, &mut rest);
            }
            self.states.push(self.at);
        }
        (self.at.bit <= end).then_some(self.states)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::rice::{Number, Writer, encode};

    /// The states as a single decoder finds them.
    fn one_by_one(padded: &[u8], n_px: usize, cell_px: usize, rice: Rice) -> Option<Vec<State>> {
        let stream = &padded[..padded.len() - PADDING];
        let mut states = vec![State::first(stream, rice); n_px.div_ceil(cell_px) + 1];
        let mut pixels = vec![0; n_px];
        rice::decode_cells(stream, states[0], rice, cell_px, &mut pixels, &mut states[1..]);
        (u64::from(states[states.len() - 1].bit) <= 8 * stream.len() as u64).then_some(states)
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            ((self.0 >> 33) % n as u64) as usize
        }
    }

    /// Noise that is stronger in some places, with stars and with empty stretches.
    fn image(n: usize, random: &mut Random) -> Vec<i32> {
        let (mut noise, mut left, mut star) = (1, 0, 0);
        let mut pixels = Vec::with_capacity(n);
        while pixels.len() < n {
            if left == 0 {
                (noise, left) = ([1, 8, 40, 50, 60, 3000][random.below(6)], 1 + random.below(50_000));
            }
            left -= 1;
            star = if random.below(5000) == 0 { 90_000 } else { star / 2 };
            let sum: usize = (0..4).map(|_| random.below(noise)).sum();
            pixels.push(sum as i32 + star);
        }
        pixels
    }

    fn padded<T: Number>(pixels: &[T], writer: &mut Writer) -> Vec<u8> {
        [encode(pixels, writer), &[0xa5; PADDING]].concat()
    }

    #[test]
    fn all_states_are_those_of_a_single_decoder() {
        let (kernels, mut random, mut writer) = (Kernels::default(), Random(1), Writer::default());
        for (n_px, cell_px, threads) in [
            (1, 64, 1),
            (31, 32, 1),
            (32, 32, 2),
            (4000, 64, 1),
            (70_001, 128, 1),
            (300_000, 64, 3),
            (999_968, 64, 1),
            (2_000_000, 96, 4),
        ] {
            let pixels = image(n_px, &mut random);
            for bytepix in [1, 2, 4] {
                let stream = match bytepix {
                    1 => padded(
                        &pixels.iter().map(|&pixel| pixel as u8).collect::<Vec<_>>(),
                        &mut writer,
                    ),
                    2 => padded(
                        &pixels.iter().map(|&pixel| pixel as i16).collect::<Vec<_>>(),
                        &mut writer,
                    ),
                    _ => padded(&pixels, &mut writer),
                };
                let rice = Rice { bytepix, block: 32 };
                let expected = one_by_one(&stream, n_px, cell_px, rice);
                assert!(expected.is_some());
                let found = states(&stream, n_px, cell_px, rice, &kernels, threads);
                assert!(found == expected, "{n_px} pixels, {cell_px} in a cell, {bytepix} bytes");
            }
        }
    }

    #[test]
    fn a_damaged_stream_gives_the_same_states_or_none() {
        let (kernels, mut random, mut writer) = (Kernels::default(), Random(2), Writer::default());
        let (n_px, rice) = (250_000, Rice::DEFAULT);
        let stream = padded(&image(n_px, &mut random), &mut writer);
        let mut counts = [0; 2];
        for round in 0..40 {
            let mut stream = stream.clone();
            match round % 4 {
                0 => stream.truncate(PADDING + 4 + random.below(stream.len() - PADDING - 4)),
                1 => {
                    let at = random.below(stream.len() - 1000);
                    stream[at..at + 1000].fill(0);
                }
                2 => (0..20).for_each(|_| {
                    let at = random.below(stream.len());
                    stream[at] = random.below(256) as u8;
                }),
                _ => stream.iter_mut().for_each(|byte| *byte = random.below(256) as u8),
            }
            // The stream can go on for much longer than the tile.
            let n_px = if round % 8 < 4 { n_px } else { n_px / 3 };
            let expected = one_by_one(&stream, n_px, 64, rice);
            assert!(
                states(&stream, n_px, 64, rice, &kernels, 2) == expected,
                "round {round}"
            );
            counts[usize::from(expected.is_some())] += 1;
        }
        assert!(counts[0] > 5 && counts[1] > 5, "{counts:?}");
        // Nothing but blocks without differences, and more of them than anybody would note.
        let stream = vec![0; 3_000_000];
        for n_px in [600_000, 40_000_000] {
            let expected = one_by_one(&stream, n_px, 1024, rice);
            assert!(states(&stream, n_px, 1024, rice, &kernels, 1) == expected);
        }
    }
}
