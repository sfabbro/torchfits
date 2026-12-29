//! HCOMPRESS_1, as CFITSIO writes it. [`crate::hcompress`] describes the format and decodes it.
//!
//! The coefficients of the transform are written bit plane by bit plane, from the highest to the lowest one. A plane is
//! a tree: a node has 4 bits, one for each of its children, and a node of the lowest level has one bit of each of 4
//! coefficients. Here one u64 holds the nodes of 16 planes, so that all their trees grow at once.

use std::marker::PhantomData;
use std::ops::{BitAnd, Neg, Shl, Shr};

use bolide_pack::wide::{Work, with_wide_vectors};

use super::bits::Writer;

/// Planes in a group.
const PLANES: u32 = 16;
/// Bit 0 of every node in a group.
const LOWEST: u64 = 0x1111_1111_1111_1111;

/// The codes of nodes, and how long they are. A node without bits has one only when it is the root of an empty tree.
const CODES: [(u16, u16); 16] = [
    (0x3e, 6),
    (0x00, 3),
    (0x01, 3),
    (0x08, 4),
    (0x02, 3),
    (0x09, 4),
    (0x1a, 5),
    (0x1b, 5),
    (0x03, 3),
    (0x1c, 5),
    (0x0a, 4),
    (0x1d, 5),
    (0x0b, 4),
    (0x1e, 5),
    (0x3f, 6),
    (0x0c, 4),
];

/// The codes of two nodes, the higher one first: the length in the lowest 4 bits, and the code above. Empty nodes have
/// none.
static PAIRS: [u16; 256] = {
    let mut pairs = [0; 256];
    let mut pair = 1;
    while pair < 256 {
        let (mut code, mut n) = (0, 0);
        if pair >> 4 != 0 {
            (code, n) = CODES[pair >> 4];
        }
        if pair & 15 != 0 {
            let (second, bits) = CODES[pair & 15];
            (code, n) = (code << bits | second, n + bits);
        }
        pairs[pair] = code << 4 | n;
        pair += 1;
    }
    pairs
};

/// What the transform calculates with.
trait Number:
    Copy
    + Default
    + PartialOrd
    + Neg<Output = Self>
    + Shl<u32, Output = Self>
    + Shr<u32, Output = Self>
    + BitAnd<Output = Self>
    + 'static
{
    fn new(value: i64) -> Self;
    fn wide(self) -> i64;
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn over(self, other: Self) -> Self;
    fn size(self) -> Self;
}

macro_rules! number {
    ($($number:ty)*) => {$(
        impl Number for $number {
            #[inline(always)]
            fn new(value: i64) -> Self {
                value as $number
            }
            #[inline(always)]
            fn wide(self) -> i64 {
                self as i64
            }
            #[inline(always)]
            fn plus(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn minus(self, other: Self) -> Self {
                self.wrapping_sub(other)
            }
            #[inline(always)]
            fn over(self, other: Self) -> Self {
                self.wrapping_div(other)
            }
            #[inline(always)]
            fn size(self) -> Self {
                self.wrapping_abs()
            }
        }
    )*};
}
number!(i32 i64);

/// Write a tile of `rows` rows. A `scale` above 1 divides all coefficients by it. CFITSIO calculates with 64 bits when
/// the pixels are `wide`. Otherwise tiles that are longer than [`most_side`](crate::hcompress::most_side) wrap around.
pub fn encode(pixels: &[i32], rows: usize, scale: i32, wide: bool) -> Vec<u8> {
    assert!(rows > 0 && !pixels.is_empty() && pixels.len().is_multiple_of(rows));
    // No number on the way to the coefficients is larger than this. Mostly 32 bits are enough for it.
    let largest = pixels
        .iter()
        .fold(0, |largest, pixel| pixel.unsigned_abs().max(largest));
    let levels = levels(rows, pixels.len() / rows);
    let most = (u64::from(largest) + 4) << (levels + 2).min(32) | u64::from(scale.unsigned_abs());
    if wide && most > i32::MAX as u64 / 2 {
        with_wide_vectors(Encode::<i64> {
            pixels,
            rows,
            scale,
            number: PhantomData,
        })
    } else {
        with_wide_vectors(Encode::<i32> {
            pixels,
            rows,
            scale,
            number: PhantomData,
        })
    }
}

/// How often the sides are cut in halves until one coefficient is left.
fn levels(rows: usize, columns: usize) -> u32 {
    rows.max(columns).next_power_of_two().trailing_zeros()
}

struct Encode<'a, T> {
    pixels: &'a [i32],
    rows: usize,
    scale: i32,
    number: PhantomData<T>,
}

impl<T: Number> Work for Encode<'_, T> {
    type Result = Vec<u8>;

    #[inline(always)]
    fn run(self) -> Vec<u8> {
        let Encode {
            pixels, rows, scale, ..
        } = self;
        let columns = pixels.len() / rows;
        let mut coefficients = transform::<T>(pixels, rows, columns);
        if scale > 1 {
            let half = T::new((i64::from(scale) + 1) / 2 - 1);
            for number in &mut coefficients {
                let away = if *number > T::default() { half } else { -half };
                *number = number.plus(away).over(T::new(scale.into()));
            }
        }
        let mut stream = vec![0xdd, 0x99];
        for number in [rows as i32, columns as i32, scale] {
            stream.extend(number.to_be_bytes());
        }
        stream.extend(std::mem::take(&mut coefficients[0]).wide().to_be_bytes());

        let mut signs = Writer::default();
        for group in coefficients.chunks_mut(32) {
            let (mut bits, mut n) = (0, 0);
            for number in group {
                let is_there = u32::from(*number != T::default());
                bits = bits << is_there | u64::from(*number < T::default());
                n += is_there;
                *number = number.size();
            }
            signs.put(bits, n);
        }

        // The quadrants, with the first row and column, the size, and the bit planes of each.
        let (top, left) = (rows.div_ceil(2), columns.div_ceil(2));
        let quadrants = [
            (0, 0, top, left),
            (0, left, top, columns - left),
            (top, 0, rows - top, left),
            (top, left, rows - top, columns - left),
        ];
        let planes = quadrants.map(|(y, x, height, width)| {
            let rows = coefficients.chunks_exact(columns).skip(y).take(height);
            let largest = rows
                .flat_map(|row| &row[x..x + width])
                .fold(
                    T::default(),
                    |largest, &number| {
                        if number > largest { number } else { largest }
                    },
                );
            i64::BITS - largest.wide().leading_zeros()
        });
        let planes = [planes[0], planes[1].max(planes[2]), planes[1].max(planes[2]), planes[3]];
        stream.extend([planes[0], planes[1], planes[3]].map(|n| n as u8));
        let (mut out, mut room) = (Writer::default(), Room::default());
        for ((y, x, height, width), planes) in quadrants.into_iter().zip(planes) {
            let rows = coefficients[y * columns..]
                .chunks(columns)
                .take(height)
                .map(|row| &row[x..x + width]);
            encode_quadrant(rows, (height, width), planes, &mut room, &mut out);
        }
        out.put(0, 4);
        stream.extend(out.finish());
        stream.extend(signs.finish());
        stream
    }
}

/// The transform. Each level turns 2 x 2 numbers into their sum and three differences, and the next one goes on with
/// the sums.
#[inline(always)]
fn transform<T: Number>(pixels: &[i32], rows: usize, columns: usize) -> Vec<T> {
    let mut sums: Vec<T> = pixels.iter().map(|&pixel| T::new(pixel.into())).collect();
    let mut next = vec![T::default(); rows.div_ceil(2) * columns.div_ceil(2)];
    let mut out = vec![T::default(); pixels.len()];
    let (mut height, mut width) = (rows, columns);
    for level in 0..levels(rows, columns) {
        let (top, left) = (height.div_ceil(2), width.div_ceil(2));
        let (upper, lower) = out.split_at_mut(top * columns);
        let round = Round::<T>::new(level);
        for (y, pair) in sums[..height * width].chunks(2 * width).enumerate() {
            let sum = &mut next[y * left..][..left];
            let (_, x) = upper[y * columns..][..width].split_at_mut(left);
            if pair.len() > width {
                let (first, second) = pair.split_at(width);
                let (below, both) = lower[y * columns..][..width].split_at_mut(left);
                round.rows(first, second, [sum, x, below, both]);
            } else {
                round.last_row(pair, sum, x);
            }
        }
        std::mem::swap(&mut sums, &mut next);
        (height, width) = (top, left);
    }
    out[0] = sums[0];
    out
}

/// How one level divides and rounds.
struct Round<T> {
    shift: u32,
    half: T,
    mask: T,
}

impl<T: Number> Round<T> {
    fn new(level: u32) -> Self {
        Round {
            shift: level.min(1),
            half: T::new(1 << level),
            mask: T::new(-2 << level),
        }
    }

    /// A sum of four numbers, without its lowest bits.
    #[inline(always)]
    fn sum(&self, sum: T) -> T {
        let bias = if sum >= T::default() {
            self.half << 1
        } else {
            (self.half << 1).minus(T::new(1))
        };
        sum.plus(bias) & self.mask << 1
    }

    /// A difference along one axis, without its lowest bit.
    #[inline(always)]
    fn difference(&self, difference: T) -> T {
        let bias = if difference >= T::default() {
            self.half
        } else {
            T::default()
        };
        difference.plus(bias) & self.mask
    }

    /// Two rows of numbers become the sums, and the differences along x, along y, and along both axes.
    #[inline(always)]
    fn rows(&self, first: &[T], second: &[T], [sums, x, y, both]: [&mut [T]; 4]) {
        let ((firsts, last), (seconds, last_below)) = (first.as_chunks(), second.as_chunks());
        let n = firsts.len();
        let (seconds, pairs) = (&seconds[..n], &mut sums[..n]);
        let (x, y_pairs, both) = (&mut x[..n], &mut y[..n], &mut both[..n]);
        for i in 0..n {
            let ([a, b], [c, d]) = (firsts[i], seconds[i]);
            let (above, below) = (a.plus(b), c.plus(d));
            let (step_above, step_below) = (b.minus(a), d.minus(c));
            pairs[i] = self.sum(below.plus(above) >> self.shift);
            x[i] = self.difference(step_below.plus(step_above) >> self.shift);
            y_pairs[i] = self.difference(below.minus(above) >> self.shift);
            both[i] = step_below.minus(step_above) >> self.shift;
        }
        if let (&[a], &[c]) = (last, last_below) {
            sums[n] = self.sum(c.plus(a) << (1 - self.shift));
            y[n] = self.difference(c.minus(a) << (1 - self.shift));
        }
    }

    /// The last row of an odd number of them.
    #[inline(always)]
    fn last_row(&self, row: &[T], sums: &mut [T], x: &mut [T]) {
        let (pairs, last) = row.as_chunks();
        for ((&[a, b], sum), x) in pairs.iter().zip(&mut *sums).zip(x) {
            *sum = self.sum(b.plus(a) << (1 - self.shift));
            *x = self.difference(b.minus(a) << (1 - self.shift));
        }
        if let (&[a], Some(sum)) = (last, sums.last_mut()) {
            *sum = self.sum(a << (2 - self.shift));
        }
    }
}

/// Memory for the trees of a quadrant.
#[derive(Default)]
struct Room {
    nodes: Vec<u64>,
    pairs: Vec<u8>,
}

#[inline(always)]
fn encode_quadrant<'a, T: Number>(
    rows: impl Iterator<Item = &'a [T]> + Clone,
    (height, width): (usize, usize),
    planes: u32,
    room: &mut Room,
    out: &mut Writer,
) {
    let (across, down) = (width.div_ceil(2), height.div_ceil(2));
    for group in (0..planes.div_ceil(PLANES)).rev() {
        room.nodes.clear();
        let mut rows = rows.clone();
        while let Some(first) = rows.next() {
            lowest_nodes(first, rows.next(), group * PLANES, &mut room.nodes);
        }
        let mut level = (down, across);
        for _ in 1..levels(height, width) {
            level = next_level(level, &mut room.nodes);
        }
        for plane in (0..PLANES.min(planes - group * PLANES)).rev() {
            encode_plane(&room.nodes, across * down, plane, &mut room.pairs, out);
        }
    }
}

/// The nodes over two rows of coefficients, of which the second can be missing, for the 16 planes from `lowest` on.
#[inline(always)]
fn lowest_nodes<T: Number>(first: &[T], second: Option<&[T]>, lowest: u32, nodes: &mut Vec<u64>) {
    let bits = |number: T| (number.wide() >> lowest) as u64 & 0xffff;
    let node = |a, b, c, d| transposed(bits(a) << 48 | bits(b) << 32 | bits(c) << 16 | bits(d));
    let zero = T::default();
    let (pairs, last) = first.as_chunks();
    let (pairs_below, last_below) = second.unwrap_or_default().as_chunks();
    if second.is_some() {
        nodes.extend(pairs.iter().zip(pairs_below).map(|(&[a, b], &[c, d])| node(a, b, c, d)));
    } else {
        nodes.extend(pairs.iter().map(|&[a, b]| node(a, b, zero, zero)));
    }
    if let &[a] = last {
        nodes.push(node(a, zero, last_below.first().copied().unwrap_or(zero), zero));
    }
}

/// Turn four numbers of 16 bits into 16 nodes with a bit of each number.
#[inline(always)]
fn transposed(mut bits: u64) -> u64 {
    // The place of a bit is a number of 6 bits, two for the number and four inside of it. Each step swaps two of them.
    for (by, places) in [
        (24, 0x0000_0000_ff00_ff00),
        (12, 0x0000_f0f0_0000_f0f0),
        (6, 0x00cc_00cc_00cc_00cc),
        (3, 0x0a0a_0a0a_0a0a_0a0a),
    ] {
        let differ = (bits >> by ^ bits) & places;
        bits ^= differ ^ differ << by;
    }
    bits
}

/// Append the nodes over the last level, and return its height and width.
#[inline(always)]
fn next_level((height, width): (usize, usize), nodes: &mut Vec<u64>) -> (usize, usize) {
    let start = nodes.len() - height * width;
    let (down, across) = (height.div_ceil(2), width.div_ceil(2));
    nodes.resize(nodes.len() + down * across, 0);
    let (below, above) = nodes[start..].split_at_mut(height * width);
    let is_there = |node: u64| (node | node >> 1 | node >> 2 | node >> 3) & LOWEST;
    if across == 0 {
        return (down, across);
    }
    for (rows, above) in below.chunks(2 * width).zip(above.chunks_exact_mut(across)) {
        for (i, row) in rows.chunks_exact(width).enumerate() {
            let (pairs, last) = row.as_chunks();
            for (&[a, b], above) in pairs.iter().zip(&mut *above) {
                *above |= (is_there(a) << 3 | is_there(b) << 2) >> (2 * i);
            }
            if let &[a] = last {
                above[across - 1] |= is_there(a) << 3 >> (2 * i);
            }
        }
    }
    (down, across)
}

/// Write one plane. `lowest` nodes are on the first level.
#[inline(always)]
fn encode_plane(nodes: &[u64], lowest: usize, plane: u32, pairs: &mut Vec<u8>, out: &mut Writer) {
    let shift = 4 * plane;
    let (twos, last) = nodes.as_chunks();
    pairs.clear();
    pairs.extend(
        twos.iter()
            .map(|&[a, b]| (a >> shift) as u8 & 15 | (b >> shift << 4) as u8),
    );
    pairs.extend(last.iter().map(|&a| (a >> shift) as u8 & 15));
    let bits: usize = pairs
        .iter()
        .map(|&pair| usize::from(PAIRS[usize::from(pair)] & 15))
        .sum();
    if bits == 0 {
        // A tree without any bits still has a root.
        let (code, n) = CODES[0];
        out.put(0xf << n | u64::from(code), 4 + n as u32);
    } else if bits / 8 < lowest.div_ceil(2) {
        out.put(0xf, 4);
        for group in pairs.rchunks(4) {
            let (mut codes, mut n) = (0, 0);
            for &pair in group.iter().rev() {
                let code = PAIRS[usize::from(pair)];
                codes = codes << (code & 15) | u64::from(code >> 4);
                n += u32::from(code & 15);
            }
            out.put(codes, n);
        }
    } else {
        // The codes would take more room than the nodes of the first level as they are.
        out.put(0, 4);
        for &pair in &pairs[..lowest / 2] {
            out.put(pair.rotate_left(4).into(), 8);
        }
        if lowest % 2 == 1 {
            out.put(nodes[lowest - 1] >> shift & 15, 4);
        }
    }
}
