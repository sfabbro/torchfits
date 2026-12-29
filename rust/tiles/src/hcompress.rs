//! HCOMPRESS_1, section 10.4.4 of the FITS standard 4.0. `rust/docs/hcompress.md` explains the method in plain words.
//!
//! An image tile is stored as a pyramid. Four neighbouring pixels are replaced by their sum h0 and three differences:
//! hx between the rows, hy between the columns, hc across the diagonals. The sums form a picture of half the size,
//! which is treated in the same way, until one number is left. The coefficients of a tile fill an array of the tile's
//! size:
//!
//! ```text
//! h0 | hy        and the quarter h0 is divided again in the same way
//! ---+---
//! hx | hc
//! ```
//!
//! The stream holds the four quarters one after the other. Each quarter is cut into bit planes, the highest one first,
//! and each plane is a tree whose nodes have four children, or a plain bitmap where the tree would be longer. One sign
//! for every coefficient that is not zero ends the stream.
//!
//! All coefficients have to be read, but a pixel depends only on those above it in the pyramid. So the way back to
//! pixels is computed for the wanted box only. Damaged streams can make the numbers overflow. They wrap around then, as
//! in CFITSIO.

use std::num::Wrapping;
use std::ops::{Add, BitAnd, BitOrAssign, BitXor, Mul, Neg, Range, Shl, Shr, Sub};

use bolide_pack::wide::{Work, with_wide_vectors};

/// The stream starts with the magic number, rows, columns, scale, the sum of all pixels and the number of bit planes.
const HEADER: usize = 2 + 4 + 4 + 4 + 8 + 3;
/// CFITSIO calculates with 32 bits for integers of 1 and 2 bytes. They are enough for all numbers of such a type in tiles
/// whose sides are not longer than this.
pub const fn most_side(bytes: usize) -> usize {
    match bytes {
        1 => 1 << 22,
        2 => 1 << 15,
        _ => usize::MAX,
    }
}
/// Even a tile of equal pixels has the zero that ends the bit planes.
pub const LEAST_BYTES: u64 = HEADER as u64 + 1;

/// Decode a box, which is a range of rows and one of columns, of a tile with `shape` = (rows, columns). `out` has a
/// slice for each row. None means that the stream is damaged.
pub fn decode<'a>(
    stream: &[u8],
    shape: (usize, usize),
    wanted: (Range<usize>, Range<usize>),
    wide: bool,
    smooth: bool,
    out: impl Iterator<Item = &'a mut [i32]>,
) -> Option<()> {
    let header = Header::new(stream)?;
    if (header.height, header.width) != shape || shape.0 < 2 || shape.1 < 2 {
        return None;
    }
    if wide && !header.fits_32_bits(smooth) {
        decode_as::<Wrapping<i64>>(stream, header, wanted, smooth, out)
    } else {
        decode_as::<Wrapping<i32>>(stream, header, wanted, smooth, out)
    }
}

/// The first bytes of a stream.
struct Header {
    height: usize,
    width: usize,
    /// All coefficients are multiples of this number, or of 1 when it is lower.
    scale: i32,
    /// The sum of all pixels.
    sum: i64,
    /// The bit planes of the quarter h0, of hx and hy, and of hc.
    planes: [usize; 3],
}

impl Header {
    fn new(stream: &[u8]) -> Option<Header> {
        let bytes = stream
            .first_chunk::<HEADER>()
            .filter(|bytes| bytes[..2] == [0xdd, 0x99])?;
        let number = |at: usize| i32::from_be_bytes(*bytes[at..].first_chunk().unwrap());
        Some(Header {
            height: number(2) as usize,
            width: number(6) as usize,
            scale: number(10).max(1),
            sum: i64::from_be_bytes(*bytes[14..].first_chunk().unwrap()),
            planes: [bytes[22], bytes[23], bytes[24]].map(usize::from),
        })
    }

    /// Whether 32 bits are enough on the way to the pixels. They are twice as fast as 64.
    ///
    /// A difference is less than d = `scale` * 2^`planes`. Rounding, at any level, changes a number by less than twice
    /// r = 2^`levels`. A pixel is half of a sum and three differences, so its size is at most the larger one of that
    /// sum and of 3 * (d + 2r) + 2r. No number in between is larger than this and three more differences.
    fn fits_32_bits(&self, smooth: bool) -> bool {
        let planes = self.planes.into_iter().max().unwrap_or(0);
        let (scale, r) = (i128::from(self.scale), 1 << halvings(self.height, self.width));
        let d = scale << planes.min(64);
        !smooth && i128::from(self.sum).abs() * scale + 8 * d + 32 * r <= i32::MAX.into()
    }
}

/// A coefficient of 32 or 64 bits that wraps around.
trait Number:
    Copy
    + Ord
    + Default
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + BitAnd<Output = Self>
    + BitXor<Output = Self>
    + BitOrAssign
    + Shl<usize, Output = Self>
    + Shr<usize, Output = Self>
{
    const BITS: usize;
    fn new(number: i64) -> Self;
    fn low(self) -> i32;
}

impl Number for Wrapping<i32> {
    const BITS: usize = 32;
    #[inline(always)]
    fn new(number: i64) -> Self {
        Wrapping(number as i32)
    }
    #[inline(always)]
    fn low(self) -> i32 {
        self.0
    }
}

impl Number for Wrapping<i64> {
    const BITS: usize = 64;
    #[inline(always)]
    fn new(number: i64) -> Self {
        Wrapping(number)
    }
    #[inline(always)]
    fn low(self) -> i32 {
        self.0 as i32
    }
}

/// The size of an axis after `k` halvings, each rounded up.
fn shrink(size: usize, k: usize) -> usize {
    size.div_ceil(1 << k)
}

/// How many halvings it takes until both axes have the size 1.
fn halvings(height: usize, width: usize) -> usize {
    height.max(width).next_power_of_two().ilog2() as usize
}

fn decode_as<'a, N: Number>(
    stream: &[u8],
    header: Header,
    (rows, columns): (Range<usize>, Range<usize>),
    smooth: bool,
    out: impl Iterator<Item = &'a mut [i32]>,
) -> Option<()> {
    let (height, width, levels) = (header.height, header.width, halvings(header.height, header.width));
    let (scale, top) = (N::new(header.scale.into()), N::new(header.sum));
    let top = nearest(top * scale, N::new(2) << levels);
    if header.planes == [0; 3] {
        // All differences are zero, so the sum is only divided. This is common in masks.
        let mut bits = Bits { stream, at: 8 * HEADER };
        let is_intact = bits.take(4) == 0 && !bits.is_past_the_end();
        return is_intact.then(|| out.for_each(|row| row.fill((top >> (levels + 1)).low())));
    }
    let coefficients = read_coefficients(stream, &header)?;

    // The pyramid from its top, which is one number, to the wanted box. At every level only the blocks that the box
    // depends on are computed, and when differences are smoothed, their neighbours too.
    let margin = usize::from(smooth && header.scale > 1);
    let mut boxes = vec![Box { rows, columns }];
    for k in 1..=levels {
        let Box { rows, columns } = &boxes[k - 1];
        let blocks = |range: &Range<usize>, size: usize| {
            (range.start / 2).saturating_sub(margin)..(range.end.div_ceil(2) + margin).min(shrink(size, k))
        };
        boxes.push(Box {
            rows: blocks(rows, height),
            columns: blocks(columns, width),
        });
    }
    let limit = if margin > 0 { scale >> 1 } else { N::default() };
    let mut picture = Picture {
        top: 0,
        left: 0,
        width: 1,
        pixels: vec![top],
    };
    for k in (0..levels).rev() {
        let pyramid = Level {
            coefficients: &coefficients,
            pitch: width,
            height: shrink(height, k),
            width: shrink(width, k),
            k,
            scale,
            limit,
        };
        picture = pyramid.expand(&picture, &boxes[k]);
    }
    let Box { rows, columns } = &boxes[0];
    for (y, row) in rows.clone().zip(out) {
        let pixels = &picture.row(y)[columns.start - picture.left..];
        row.iter_mut().zip(pixels).for_each(|(out, pixel)| *out = pixel.low());
    }
    Some(())
}

// ---- from pyramid to pixels ----------------------------------------------------------------------------------------

struct Box {
    rows: Range<usize>,
    columns: Range<usize>,
}

/// A part of a level of the pyramid, with whole blocks of 2 x 2 pixels.
struct Picture<N> {
    top: usize,
    left: usize,
    width: usize,
    pixels: Vec<N>,
}

impl<N> Picture<N> {
    fn row(&self, y: usize) -> &[N] {
        &self.pixels[(y - self.top) * self.width..][..self.width]
    }
}

/// Level 0 is the tile, and level k + 1 has half the rows and columns of level k.
struct Level<'a, N> {
    coefficients: &'a [N],
    pitch: usize,
    height: usize,
    width: usize,
    k: usize,
    scale: N,
    /// The most that smoothing changes, or 0.
    limit: N,
}

impl<N: Number> Level<'_, N> {
    /// Compute the pixels of a box from the level above, which holds one sum for every block.
    fn expand(&self, sums: &Picture<N>, wanted: &Box) -> Picture<N> {
        let halve = |range: &Range<usize>| range.start / 2..range.end.div_ceil(2);
        let (rows, columns) = (halve(&wanted.rows), halve(&wanted.columns));
        let (n, skip) = (columns.len(), columns.start - sums.left);
        let mut out = Picture {
            top: 2 * rows.start,
            left: 2 * columns.start,
            width: 2 * n,
            pixels: vec![N::default(); 4 * n * rows.len()],
        };
        let [mut hx, mut hy, mut hc] = [(); 3].map(|()| vec![N::default(); n]);
        let (lower, right) = (self.height.div_ceil(2), self.width.div_ceil(2));
        for (y, pixels) in rows.zip(out.pixels.chunks_exact_mut(4 * n)) {
            self.load(y + lower, columns.start, &mut hx);
            self.load(y, columns.start + right, &mut hy);
            self.load(y + lower, columns.start + right, &mut hc);
            if self.limit > N::default() {
                for (i, x) in columns.clone().enumerate() {
                    let inner = (y > 0 && y + 1 < lower, x > 0 && x + 1 < right);
                    smooth(sums, y, x, inner, self.limit, [&mut hx[i], &mut hy[i], &mut hc[i]]);
                }
            }
            let (upper, lower) = pixels.split_at_mut(2 * n);
            with_wide_vectors(RowOfBlocks {
                sums: &sums.row(y)[skip..][..n],
                differences: [&hx, &hy, &hc],
                k: self.k,
                upper,
                lower,
            });
        }
        out
    }

    /// Coefficients that lie side by side. Where an axis is odd, the last blocks are cut in half and lack some of them.
    fn load(&self, y: usize, x: usize, out: &mut [N]) {
        out.fill(N::default());
        if y < self.height && x < self.width {
            let stored = &self.coefficients[y * self.pitch..][x..self.width];
            out.iter_mut()
                .zip(stored)
                .for_each(|(out, &stored)| *out = stored * self.scale);
        }
    }
}

/// Turn the sums and differences of some blocks of level `k` into two rows of pixels.
struct RowOfBlocks<'a, N> {
    sums: &'a [N],
    differences: [&'a [N]; 3],
    k: usize,
    upper: &'a mut [N],
    lower: &'a mut [N],
}

impl<N: Number> Work for RowOfBlocks<'_, N> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let ([hx, hy, hc], zero) = (self.differences, N::default());
        let shift = if self.k == 0 { 2 } else { 1 };
        // Where a mask does not change, there is nothing to compute.
        if self
            .differences
            .iter()
            .all(|line| line.iter().all(|&number| number == zero))
        {
            for (two, &h0) in self.upper.as_chunks_mut::<2>().0.iter_mut().zip(self.sums) {
                two.fill(h0 >> shift);
            }
            return self.lower.copy_from_slice(self.upper);
        }
        let (upper, lower) = (self.upper.as_chunks_mut::<2>().0, self.lower.as_chunks_mut::<2>().0);
        let rows = upper.iter_mut().zip(lower);
        let differences = hx.iter().zip(hy).zip(hc);
        for (((upper, lower), &h0), ((&hx, &hy), &hc)) in rows.zip(self.sums).zip(differences) {
            [upper[0], upper[1], lower[0], lower[1]] = split(h0, hx, hy, hc, self.k).map(|pixel| pixel >> shift);
        }
    }
}

/// Turn one sum and three differences of level `k` back into four pixels, which still have to be divided. The
/// compressor dropped the lowest bits of h0, hx and hy, because they follow from the bits of hc and from each other.
#[inline(always)]
fn split<N: Number>(h0: N, hx: N, hy: N, hc: N, k: usize) -> [N; 4] {
    let (bit0, bit1) = (N::new(1) << k, N::new(2) << k);
    let hc = nearest(hc, bit0);
    let low0 = hc & bit0;
    let hx = towards_zero(nearest(hx, bit1), low0);
    let hy = towards_zero(nearest(hy, bit1), low0);
    let low1 = (hc ^ hx ^ hy) & bit1;
    let zero = N::default();
    let h0 = if h0 < zero && low0 == zero {
        h0 + low1
    } else {
        h0 + low0 - low1
    };
    [
        h0 - hx - hy + hc,
        h0 - hx + hy - hc,
        h0 + hx - hy - hc,
        h0 + hx + hy + hc,
    ]
}

/// The nearest multiple of `unit`, a power of two. Halves go away from zero.
#[inline(always)]
fn nearest<N: Number>(number: N, unit: N) -> N {
    let half = unit >> 1;
    // one less for negative numbers, unless `unit` is 1 and there is nothing to round
    let below = if half > N::default() { half - N::new(1) } else { half };
    (number + if number >= N::default() { half } else { below }) & -unit
}

#[inline(always)]
fn towards_zero<N: Number>(number: N, step: N) -> N {
    if number >= N::default() {
        number - step
    } else {
        number + step
    }
}

/// Smoothing changes the differences of a block so that it fits the sums of its eight neighbours. A block at an edge
/// has no neighbour to compare with, and `inner` says where it has some: above and below, left and right.
fn smooth<N: Number>(sums: &Picture<N>, y: usize, x: usize, inner: (bool, bool), limit: N, [hx, hy, hc]: [&mut N; 3]) {
    let zero = N::default();
    let sum = |down: usize, right: usize| sums.row(y + down - 1)[x + right - 1 - sums.left];
    let here = sums.row(y)[x - sums.left];
    // the range between two steps that go in the same direction, or an empty one
    let range = |a: N, b: N| (a.max(b).min(zero) << 2, a.min(b).max(zero) << 2);
    if inner.0 {
        let (above, below) = (sum(0, 1), sum(2, 1));
        *hx = adjust(*hx, below - above, range(here - above, below - here), 3, limit);
    }
    if inner.1 {
        let (left, right) = (sum(1, 0), sum(1, 2));
        *hy = adjust(*hy, right - left, range(here - left, right - here), 3, limit);
    }
    if inner.0 && inner.1 {
        let [a, b, c, d] = [sum(2, 2) - here, here - sum(2, 0), here - sum(0, 2), sum(0, 0) - here];
        let (x, y) = (*hx << 1, *hy << 1);
        let high = [
            a.max(zero) - x - y,
            b.max(zero) + x - y,
            c.max(zero) - x + y,
            d.max(zero) + x + y,
        ];
        let low = [
            a.min(zero) - x - y,
            b.min(zero) + x - y,
            c.min(zero) - x + y,
            d.min(zero) + x + y,
        ];
        let (low, high) = (low.into_iter().max().unwrap(), high.into_iter().min().unwrap());
        let slope = sum(2, 2) + sum(0, 0) - sum(0, 2) - sum(2, 0);
        *hc = adjust(*hc, slope, (low << 4, high << 4), 6, limit);
    }
}

/// Move a difference towards the slope that its surroundings suggest, by at most `limit`. The slope has the scale of
/// the difference times 2^`unit`.
fn adjust<N: Number>(number: N, slope: N, (low, high): (N, N), unit: usize, limit: N) -> N {
    if low >= high {
        return number;
    }
    let step = slope.min(high).max(low) - (number << unit);
    // divide, and round towards zero, also for the lowest number, which has no positive one
    let below = if step < N::default() {
        (N::new(1) << unit) - N::new(1)
    } else {
        N::default()
    };
    let step = (step + below) >> unit;
    number + step.min(limit).max(-limit)
}

// ---- from the stream to the pyramid --------------------------------------------------------------------------------

/// The bits of a stream, the highest of each byte first. Bits after the end are zero, so the reader checks the
/// position.
struct Bits<'a> {
    stream: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    /// So many bits are ready after [`Bits::peek`].
    const READY: usize = 57;

    /// The next bits, the first one highest.
    #[inline(always)]
    fn peek(&self) -> u64 {
        let rest = self.stream.get(self.at / 8..).unwrap_or_default();
        let next = match rest.first_chunk() {
            Some(bytes) => u64::from_be_bytes(*bytes),
            None => {
                let mut bytes = [0; 8];
                bytes[..rest.len()].copy_from_slice(rest);
                u64::from_be_bytes(bytes)
            }
        };
        next << (self.at % 8)
    }

    fn take(&mut self, n: usize) -> u64 {
        let bits = self.peek() >> (64 - n);
        self.at += n;
        bits
    }

    fn is_past_the_end(&self) -> bool {
        self.at > 8 * self.stream.len()
    }

    /// Nodes of a bitmap, four bits each.
    fn read_plain_nodes(&mut self, nodes: &mut [u8]) {
        for nodes in nodes.chunks_mut(Bits::READY / 4) {
            let next = self.peek();
            self.at += 4 * nodes.len();
            for (i, node) in nodes.iter_mut().enumerate() {
                *node = (next >> (60 - 4 * i)) as u8 & 15;
            }
        }
    }

    /// Nodes of a tree, each with its code from [`CODES`].
    fn read_nodes(&mut self, nodes: &mut [u8]) {
        let (n, mut done) = (nodes.len(), 0);
        while done < n {
            let mut next = self.peek();
            for _ in 0..Bits::READY / WINDOW {
                let window = &WINDOWS[(next >> (64 - WINDOW)) as usize];
                let Some(room) = nodes[done..].first_chunk_mut() else {
                    // the last ones, one at a time
                    if let Some(node) = nodes.get_mut(done) {
                        *node = window.nodes[0];
                        self.at += CODES[usize::from(*node)].0;
                        done += 1;
                    }
                    break;
                };
                *room = window.nodes;
                done += usize::from(window.count);
                self.at += usize::from(window.length);
                next <<= window.length;
            }
        }
    }
}

/// The codes of the nodes of a tree, as (length, bits) for the nodes 0 to 15. The four bits of a node say which of its
/// children hold a one: 8 upper left, 4 upper right, 2 lower left, 1 lower right.
const CODES: [(usize, usize); 16] = [
    (6, 0b111110),
    (3, 0b000),
    (3, 0b001),
    (4, 0b1000),
    (3, 0b010),
    (4, 0b1001),
    (5, 0b11010),
    (5, 0b11011),
    (3, 0b011),
    (5, 0b11100),
    (4, 0b1010),
    (5, 0b11101),
    (4, 0b1011),
    (5, 0b11110),
    (6, 0b111111),
    (4, 0b1100),
];

/// So many bits are looked up at once. They can hold up to four codes.
const WINDOW: usize = 12;

/// The whole codes at the start of a window: their nodes, their number and the length of all of them.
#[derive(Clone, Copy)]
struct Window {
    nodes: [u8; 4],
    count: u8,
    length: u8,
}

static WINDOWS: [Window; 1 << WINDOW] = {
    let empty = Window {
        nodes: [0; 4],
        count: 0,
        length: 0,
    };
    let mut windows = [empty; 1 << WINDOW];
    let mut bits = 0;
    while bits < windows.len() {
        let window = &mut windows[bits];
        let mut node = 0;
        while node < CODES.len() {
            let (length, code) = CODES[node];
            let end = window.length as usize + length;
            if end <= WINDOW && bits >> (WINDOW - end) & ((1 << length) - 1) == code {
                window.nodes[window.count as usize] = node as u8;
                window.count += 1;
                window.length = end as u8;
                node = 0; // the next code
            } else {
                node += 1;
            }
        }
        bits += 1;
    }
    windows
};

/// All coefficients of a tile, and after them a row and a number that stay zero. The first coefficient should be the
/// sum of all pixels, but nobody needs it here.
fn read_coefficients<N: Number>(stream: &[u8], header: &Header) -> Option<Vec<N>> {
    let &Header {
        height, width, planes, ..
    } = header;
    let mut coefficients = vec![N::default(); (height + 1) * width + 1];
    let mut bits = Bits { stream, at: 8 * HEADER };
    let mut scratch = Scratch::default();
    for (lower, right) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let mut quarter = Quarter {
            coefficients: &mut coefficients[lower * height.div_ceil(2) * width + right * width.div_ceil(2)..],
            pitch: width,
            height: (height - lower).div_ceil(2),
            width: (width - right).div_ceil(2),
        };
        let planes = planes[lower + right];
        if planes >= N::BITS {
            return None;
        }
        for plane in (0..planes).rev() {
            match bits.take(4) {
                0 => quarter.read_bitmap(&mut bits, plane, &mut scratch)?,
                15 => quarter.read_tree(&mut bits, plane, &mut scratch)?,
                _ => return None,
            }
        }
    }
    if bits.take(4) != 0 {
        return None;
    }
    bits.at = bits.at.next_multiple_of(8);
    read_signs(&mut bits, &mut coefficients);
    (!bits.is_past_the_end()).then_some(coefficients)
}

/// A sign for every coefficient that is not zero.
fn read_signs<N: Number>(bits: &mut Bits, coefficients: &mut [N]) {
    for coefficients in coefficients.chunks_mut(8) {
        if coefficients.iter().all(|&number| number == N::default()) {
            continue;
        }
        let mut next = bits.peek();
        for number in coefficients {
            let has_sign = u32::from(*number != N::default());
            // all ones for a negative number, whose bits are turned around before 1 is added
            let sign = N::new(-i64::from((next >> 63) as u32 & has_sign));
            *number = (*number ^ sign) - sign;
            next <<= has_sign;
            bits.at += has_sign as usize;
        }
    }
}

/// Memory that every plane uses again.
#[derive(Default)]
struct Scratch {
    /// Where the nodes of a level are, y in the high half and x in the low one.
    places: Vec<u64>,
    /// The same for the level below.
    below: Vec<u64>,
    /// Their bits.
    nodes: Vec<u8>,
}

/// The bits of a node for the coefficients or nodes on its right side, and for those in its lower half.
const RIGHT: u8 = 0b0101;
const LOWER: u8 = 0b0011;

/// One of the four quarters of the coefficients. The slice starts with the first one of them.
struct Quarter<'a, N> {
    coefficients: &'a mut [N],
    pitch: usize,
    height: usize,
    width: usize,
}

impl<N: Number> Quarter<'_, N> {
    /// A bitmap has the four bits of all blocks of 2 x 2 coefficients.
    fn read_bitmap(&mut self, bits: &mut Bits, plane: usize, scratch: &mut Scratch) -> Option<()> {
        let (rows, columns) = (self.height.div_ceil(2), self.width.div_ceil(2));
        if 8 * bits.stream.len() < bits.at + 4 * rows * columns {
            return None;
        }
        let nodes = &mut scratch.nodes;
        nodes.resize(columns, 0);
        for y in 0..rows {
            bits.read_plain_nodes(nodes);
            let is_cut = 2 * y + 1 == self.height && nodes.iter().any(|node| node & LOWER != 0);
            if is_cut || self.width % 2 == 1 && nodes[columns - 1] & RIGHT != 0 {
                return None;
            }
            let (upper, lower) = self.coefficients[2 * y * self.pitch..].split_at_mut(self.pitch);
            with_wide_vectors(RowOfBits {
                nodes,
                plane,
                upper,
                lower,
            });
        }
        Some(())
    }

    /// A tree goes level by level from the root to the blocks of 2 x 2 coefficients. Each level goes from its last node
    /// to its first, and only nodes that hold a one are in the stream.
    fn read_tree(&mut self, bits: &mut Bits, plane: usize, scratch: &mut Scratch) -> Option<()> {
        let (rows, columns) = (self.height.div_ceil(2), self.width.div_ceil(2));
        let Scratch { places, below, nodes } = scratch;
        places.clear();
        places.push(0);
        for level in (0..=halvings(rows, columns)).rev() {
            nodes.resize(places.len(), 0);
            bits.read_nodes(nodes);
            // This also bounds the number of nodes, because each of them has taken some bits.
            if bits.is_past_the_end() {
                return None;
            }
            if level > 0 {
                let is_inside = are_inside(places, nodes, shrink(rows, level - 1), shrink(columns, level - 1));
                is_inside.then(|| children(places, nodes, below))?;
                std::mem::swap(places, below);
            }
        }
        are_inside(places, nodes, self.height, self.width).then_some(())?;
        for (&place, &node) in places.iter().zip(&*nodes) {
            let (y, x) = ((place >> 32) as usize, place as u32 as usize);
            let block = &mut self.coefficients[2 * (y * self.pitch + x)..][..self.pitch + 2];
            block[0] |= bit(node, 3, plane);
            block[1] |= bit(node, 2, plane);
            block[self.pitch] |= bit(node, 1, plane);
            block[self.pitch + 1] |= bit(node, 0, plane);
        }
        Some(())
    }
}

/// A bit of a node, moved to this bit plane.
#[inline(always)]
fn bit<N: Number>(node: u8, bit: u8, plane: usize) -> N {
    N::new((node >> bit & 1).into()) << plane
}

/// Set the bits of a row of blocks.
struct RowOfBits<'a, N> {
    nodes: &'a [u8],
    plane: usize,
    upper: &'a mut [N],
    lower: &'a mut [N],
}

impl<N: Number> Work for RowOfBits<'_, N> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let (upper, lower) = (self.upper.as_chunks_mut::<2>().0, self.lower.as_chunks_mut::<2>().0);
        let rows = upper.iter_mut().zip(lower);
        for ((upper, lower), &node) in rows.zip(self.nodes) {
            upper[0] |= bit(node, 3, self.plane);
            upper[1] |= bit(node, 2, self.plane);
            lower[0] |= bit(node, 1, self.plane);
            lower[1] |= bit(node, 0, self.plane);
        }
    }
}

/// Whether all children are inside of a level of this size. Where an axis is odd, the last nodes lack some.
fn are_inside(places: &[u64], nodes: &[u8], height: usize, width: usize) -> bool {
    let has = |side: u8, is_last: &dyn Fn(u64) -> bool| {
        let mut parents = places.iter().zip(nodes);
        parents.any(|(&place, &node)| node & side != 0 && is_last(place))
    };
    let is_cut_below = height % 2 == 1 && has(LOWER, &|place| (place >> 32) as usize == height / 2);
    let is_cut_right = width % 2 == 1 && has(RIGHT, &|place| place as u32 as usize == width / 2);
    !is_cut_below && !is_cut_right
}

/// Collect the places of all children, from the last one to the first.
fn children(places: &[u64], nodes: &[u8], below: &mut Vec<u64>) {
    // Every child is written, but only those that hold a one are counted. So there is no branch to be guessed.
    below.resize(4 * places.len(), 0);
    let mut count = 0;
    let mut add = |place: u64, holds_one: u8| {
        below[count] = place;
        count += usize::from(holds_one & 1);
    };
    let mut start = 0;
    while start < places.len() {
        let is_in_row = |place: &&u64| **place >> 32 == places[start] >> 32;
        let row = start..start + places[start..].iter().take_while(is_in_row).count();
        for (down, right_bit, left_bit) in [(1, 0, 1), (0, 2, 3)] {
            for (&place, &node) in places[row.clone()].iter().zip(&nodes[row.clone()]) {
                let left = 2 * place + (down << 32);
                add(left + 1, node >> right_bit);
                add(left, node >> left_bit);
            }
        }
        start = row.end;
    }
    below.truncate(count);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_is_rounded_towards_zero() {
        let (all, limit) = ((Wrapping(i32::MIN), Wrapping(i32::MAX)), Wrapping(1 << 30));
        for step in [i32::MIN, i32::MIN + 1, -9, -8, -7, -1, 0, 1, 7, 8, 9, i32::MAX] {
            let difference = adjust(Wrapping(0), Wrapping(step), all, 3, limit);
            assert_eq!(difference, Wrapping(step / 8), "{step}");
        }
    }

    /// The same as `smooth`, as the original program has it, with a name for each neighbour.
    fn smoothed(sums: [[i64; 3]; 3], inner: (bool, bool), most: i64, [mut hx, mut hy, mut hc]: [i64; 3]) -> [i64; 3] {
        let [[mm, m0, mp], [zm, z0, zp], [pm, p0, pp]] = sums;
        let step = |now: i64, slope: i64, low: i64, high: i64, scale: i64| {
            if low >= high {
                return now;
            }
            now + ((slope.min(high).max(low) - now * scale) / scale).clamp(-most, most)
        };
        if inner.0 {
            let (up, down) = (z0 - m0, p0 - z0);
            hx = step(hx, p0 - m0, 4 * up.max(down).min(0), 4 * up.min(down).max(0), 8);
        }
        if inner.1 {
            let (left, right) = (z0 - zm, zp - z0);
            hy = step(hy, zp - zm, 4 * left.max(right).min(0), 4 * left.min(right).max(0), 8);
        }
        if inner == (true, true) {
            let corners = [
                (pp - z0, -2 * hx - 2 * hy),
                (z0 - pm, 2 * hx - 2 * hy),
                (z0 - mp, -2 * hx + 2 * hy),
                (mm - z0, 2 * hx + 2 * hy),
            ];
            let high = corners.map(|(rise, others)| rise.max(0) + others);
            let low = corners.map(|(rise, others)| rise.min(0) + others);
            let (low, high) = (low.into_iter().max().unwrap(), high.into_iter().min().unwrap());
            hc = step(hc, pp + mm - mp - pm, 16 * low, 16 * high, 64);
        }
        [hx, hy, hc]
    }

    #[test]
    fn smoothing_is_the_one_of_the_original_program() {
        let mut state = 1_u64;
        let mut any = |most: i64| {
            state = state
                .wrapping_mul(0x5851_F42D_4C95_7F2D)
                .wrapping_add(0x1405_7B7E_F767_814F);
            (state >> 33) as i64 % (2 * most + 1) - most
        };
        let mut changed = [0; 3];
        for i in 0..20_000 {
            // Slopes in all directions, some with noise that is as large, so that each of the limits counts at times.
            let (down, right, bend, noise) = (any(500), any(500), any(200), any(300).abs());
            let sums: [[i64; 3]; 3] = std::array::from_fn(|y| {
                std::array::from_fn(|x| {
                    let (y, x) = (y as i64 - 1, x as i64 - 1);
                    down * y + right * x + bend * x * y + any(noise)
                })
            });
            let (inner, most) = ((i % 7 > 0, i % 5 > 0), [1, 20, 1000][i % 3]);
            let before = [any(100), any(100), any(20)];
            let picture = Picture {
                top: 4,
                left: 9,
                width: 3,
                pixels: sums.concat().into_iter().map(Wrapping).collect(),
            };
            let [mut hx, mut hy, mut hc] = before.map(Wrapping);
            smooth(&picture, 5, 10, inner, Wrapping(most), [&mut hx, &mut hy, &mut hc]);
            let after = [hx.0, hy.0, hc.0];
            assert_eq!(
                after,
                smoothed(sums, inner, most, before),
                "{sums:?} {inner:?} {most} {before:?}"
            );
            (0..3).for_each(|k| changed[k] += usize::from(after[k] != before[k]));
        }
        assert!(changed.iter().all(|&count| count > 2000), "{changed:?}");
    }
}
