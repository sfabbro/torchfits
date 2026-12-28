//! Statistics of many numbers: those at a place of the sorted order, and the usual ones of an image.

use std::ops::{Add, Div, Mul, Range, Sub};

use bolide_base::{Array, Element, Result};
use bolide_pack::wide::{Work, with_wide_vectors};

use crate::each;
use crate::math::not_above;

/// Real numbers with an order.
pub trait Number: Element + PartialOrd {
    /// An unsigned integer of the same size, which has the order of the numbers.
    type Key: Ord + Copy + Send + Sync;

    fn key(self) -> Self::Key;
    fn of_key(key: Self::Key) -> Self;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    fn to_f32(self) -> f32;
    fn to_f64(self) -> f64;
}

macro_rules! integers {
    ($($type:ty, $key:ty, $flip:expr);*) => {$(
        impl Number for $type {
            type Key = $key;

            fn key(self) -> $key {
                self as $key ^ $flip
            }
            fn of_key(key: $key) -> $type {
                (key ^ $flip) as $type
            }
            fn is_finite(self) -> bool {
                true
            }
            fn is_nan(self) -> bool {
                false
            }
            fn to_f32(self) -> f32 {
                self as f32
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}
integers!(
    u8, u8, 0;
    i8, u8, 1 << 7;
    u16, u16, 0;
    i16, u16, 1 << 15;
    u32, u32, 0;
    i32, u32, 1 << 31;
    u64, u64, 0;
    i64, u64, 1 << 63
);

macro_rules! floats {
    ($($type:ty, $key:ty, $signed:ty);*) => {$(
        impl Number for $type {
            type Key = $key;

            // All bits of a negative number turn around, and only the sign of any other.
            fn key(self) -> $key {
                let bits = self.to_bits();
                bits ^ ((bits as $signed >> (<$key>::BITS - 1)) as $key | 1 << (<$key>::BITS - 1))
            }
            fn of_key(key: $key) -> $type {
                let is_negative = key >> (<$key>::BITS - 1) == 0;
                <$type>::from_bits(if is_negative { !key } else { key ^ 1 << (<$key>::BITS - 1) })
            }
            fn is_finite(self) -> bool {
                <$type>::is_finite(self)
            }
            fn is_nan(self) -> bool {
                <$type>::is_nan(self)
            }
            fn to_f32(self) -> f32 {
                self as f32
            }
            fn to_f64(self) -> f64 {
                self.into()
            }
        }
    )*};
}
floats!(f32, u32, i32; f64, u64, i64);

/// Puts numbers in rising order. A processor compares their keys twice as fast.
pub(crate) fn sort<T: Number>(numbers: &mut [T]) {
    let mut keys: Vec<T::Key> = numbers.iter().map(|x| x.key()).collect();
    keys.sort_unstable();
    for (x, key) in numbers.iter_mut().zip(keys) {
        *x = T::of_key(key);
    }
}

/// So many numbers are one piece of work for a thread.
pub(crate) const PIECE: usize = 1 << 17;
/// So many are compared at a time, for the vector units of the processor.
const LANES: usize = 32;
/// So many of the numbers at least, and so many at most, say where to look for a place. Of fewer numbers than four
/// times that, all are sorted.
pub(crate) const SAMPLE: [usize; 2] = [1 << 10, 1 << 14];

/// Numbers of which some are missing: those that are not finite, and those where `keep` is there and says 0.
#[derive(Clone, Copy)]
pub struct Partial<'a, T> {
    pub(crate) numbers: &'a [T],
    pub(crate) keep: Option<&'a [u8]>,
}

impl<'a, T: Number> Partial<'a, T> {
    /// # Panics
    /// If `keep` has another length.
    pub fn new(numbers: &'a [T], keep: Option<&'a [u8]>) -> Partial<'a, T> {
        assert!(keep.is_none_or(|keep| keep.len() == numbers.len()));
        Partial { numbers, keep }
    }

    /// Parts of it, each for one thread at a time.
    pub(crate) fn pieces(self) -> impl ExactSizeIterator<Item = Partial<'a, T>> {
        self.parts(PIECE)
    }

    /// Parts with so many numbers. The last one can have fewer.
    pub(crate) fn parts(self, size: usize) -> impl ExactSizeIterator<Item = Partial<'a, T>> {
        let starts = (0..self.numbers.len()).step_by(size);
        starts.map(move |start| self.part(start..self.numbers.len().min(start + size)))
    }

    pub(crate) fn part(self, places: Range<usize>) -> Partial<'a, T> {
        Partial {
            numbers: &self.numbers[places.clone()],
            keep: self.keep.map(|keep| &keep[places]),
        }
    }

    /// How many numbers there are with the missing ones.
    pub fn len(&self) -> usize {
        self.numbers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.numbers.is_empty()
    }

    pub(crate) fn get(&self, i: usize) -> Option<T> {
        let x = self.numbers[i];
        (x.is_finite() && self.keep.is_none_or(|keep| keep[i] != 0)).then_some(x)
    }

    /// Shows all numbers to `f`, so many at a time, and which of them are to keep. What follows after the last one is
    /// not. The numbers stay where they are, and `f` is copied into both loops, or the compiler finds no vectors for
    /// it.
    #[inline(always)]
    pub(crate) fn visit(self, mut f: impl FnMut(&[T; LANES], &[u8; LANES])) {
        let (blocks, rest) = self.numbers.as_chunks::<LANES>();
        let (keep, rest_keep) = self.keep.unwrap_or_default().as_chunks::<LANES>();
        if self.keep.is_some() {
            for (block, keep) in blocks.iter().zip(keep) {
                f(block, keep);
            }
        } else {
            for block in blocks {
                f(block, &[1; LANES]);
            }
        }
        if let Some(&filler) = rest.first() {
            let (mut block, mut keep) = ([filler; LANES], [0; LANES]);
            block[..rest.len()].copy_from_slice(rest);
            keep[..rest.len()].fill(1);
            if self.keep.is_some() {
                keep[..rest.len()].copy_from_slice(rest_keep);
            }
            f(&block, &keep);
        }
    }

    /// How many numbers are there, and the least and the greatest of them.
    pub fn extremes(self) -> (usize, Option<(T, T)>) {
        let mut found = vec![(0, None); self.pieces().len()];
        each(found.iter_mut().zip(self.pieces()), |(found, piece)| {
            *found = with_wide_vectors(Extremes { piece });
        });
        let count = found.iter().map(|(count, _)| count).sum();
        let all = found.iter().filter_map(|(_, extremes)| *extremes);
        (count, all.reduce(|a, b| (smaller(a.0, b.0), larger(a.1, b.1))))
    }
}

fn smaller<T: Number>(a: T, b: T) -> T {
    if b < a { b } else { a }
}

fn larger<T: Number>(a: T, b: T) -> T {
    if b > a { b } else { a }
}

struct Extremes<'a, T> {
    piece: Partial<'a, T>,
}

impl<T: Number> Work for Extremes<'_, T> {
    type Result = (usize, Option<(T, T)>);

    #[inline(always)]
    fn run(self) -> Self::Result {
        let Some(first) = (0..self.piece.numbers.len()).find_map(|i| self.piece.get(i)) else {
            return (0, None);
        };
        let (mut min, mut max, mut count) = ([first; LANES], [first; LANES], [0_u32; LANES]);
        self.piece.visit(
            #[inline(always)]
            |numbers, keep| {
                for i in 0..LANES {
                    let is_there = numbers[i].is_finite() & (keep[i] != 0);
                    let x = if is_there { numbers[i] } else { first };
                    min[i] = smaller(min[i], x);
                    max[i] = larger(max[i], x);
                    count[i] += u32::from(is_there);
                }
            },
        );
        let all = min.into_iter().reduce(smaller).zip(max.into_iter().reduce(larger));
        (count.iter().sum::<u32>() as usize, all)
    }
}

impl<T: Real> Partial<'_, T> {
    /// Puts `f` of each number in the other slice, which has the same length, and NaN for those that are missing.
    #[inline(always)]
    pub(crate) fn put(self, out: &mut [T], f: impl Fn(T) -> T) {
        let all = out.iter_mut().zip(self.numbers);
        if let Some(keep) = self.keep {
            for ((out, &x), &keep) in all.zip(keep) {
                let y = f(x);
                *out = if x.is_finite() & (keep != 0) { y } else { T::NAN };
            }
        } else {
            for (out, &x) in all {
                let y = f(x);
                *out = if x.is_finite() { y } else { T::NAN };
            }
        }
    }
}

/// The numbers at these places of a tensor, in the type `R`, and NaN for those that are missing. The answer is how many
/// are there, or None if there is no such place.
///
/// # Panics
/// If the lengths differ.
pub fn pick<T: Number, R: Real>(numbers: Partial<'_, T>, places: &[i64], out: &mut [R]) -> Option<usize> {
    const AT_ONCE: usize = 1 << 14;
    assert_eq!(places.len(), out.len());
    let mut counts = vec![Some(0); places.len().div_ceil(AT_ONCE)];
    let parts = places.chunks(AT_ONCE).zip(out.chunks_mut(AT_ONCE));
    each(counts.iter_mut().zip(parts), |(count, (places, out))| {
        let mut missing = 0;
        for (out, &place) in out.iter_mut().zip(places) {
            let Some(place) = usize::try_from(place).ok().filter(|&i| i < numbers.len()) else {
                *count = None;
                return;
            };
            let found = numbers.get(place);
            missing += usize::from(found.is_none());
            *out = found.map_or(R::NAN, |x| R::of(x.to_f64()));
        }
        *count = Some(places.len() - missing);
    });
    counts.into_iter().sum()
}

/// The numbers that are at these places when all that are there are sorted. `places` gets their count, and gives places
/// in any order. It is None if there is no number.
///
/// It takes one look at the numbers for places next to each other: a sample says between which two numbers they are,
/// and only what is there has to be sorted.
pub fn at_places<T: Number>(numbers: Partial<'_, T>, places: impl FnOnce(usize) -> Vec<usize>) -> Option<Vec<T>> {
    let (count, _) = numbers.extremes();
    if count == 0 {
        return None;
    }
    let places = places(count);
    let mut order: Vec<usize> = (0..places.len()).collect();
    order.sort_unstable_by_key(|&i| places[i]);
    let mut sorted = Vec::new();
    if count > 4 * SAMPLE[0] {
        sorted = sample(numbers);
    }
    let doubt = doubt(sorted.len());
    // One look finds all places that are this close to the first one.
    let near = count.checked_div(sorted.len()).map_or(count, |step| step * doubt);
    let mut found: Vec<Option<T>> = vec![None; places.len()];
    let mut rest = &order[..];
    while let Some(&first) = rest.first() {
        let first = places[first];
        let some;
        (some, rest) = rest.split_at(rest.partition_point(|&i| places[i] <= first + near));
        let last = places[some[some.len() - 1]];
        // Where these places are in the sample.
        let [least, most] = [first, last].map(|i| (i as u128 * sorted.len() as u128 / count as u128) as usize);
        let least = least.checked_sub(doubt).and_then(|i| sorted.get(i)).copied();
        let most = sorted.get(most + doubt).copied();
        let mut seen = between(numbers, least, most);
        if first < seen.below || last >= seen.below + seen.at_least + seen.keys.len() + seen.at_most {
            seen = between(numbers, None, None);
        }
        let before = seen.below + seen.at_least;
        let mut keys = seen.keys;
        let (mut done, mut last_key) = (0, None);
        for &i in some {
            let place = places[i].wrapping_sub(before);
            let key = if places[i] < before {
                least
            } else if place >= keys.len() {
                most
            } else if place + 1 == done {
                last_key
            } else {
                // All keys before `done` are at their places, or before the last place that was wanted.
                Some(*keys[done..].select_nth_unstable(place - done).1)
            };
            if place < keys.len() {
                (done, last_key) = (place + 1, key);
            }
            found[i] = key.map(T::of_key);
        }
    }
    found.into_iter().collect()
}

/// Some keys from all over the numbers, sorted.
fn sample<T: Number>(numbers: Partial<'_, T>) -> Vec<T::Key> {
    let places = any_places(numbers.numbers.len());
    let mut keys: Vec<T::Key> = places.filter_map(|i| numbers.get(i)).map(Number::key).collect();
    keys.sort_unstable();
    keys
}

/// Some places all over this many numbers. They have no pattern, because an image can have one.
pub(crate) fn any_places(count: usize) -> impl Iterator<Item = usize> {
    let size = (count / 256).clamp(SAMPLE[0], SAMPLE[1]);
    let step = count / size;
    let mut state = 1_u64;
    (0..size).map(move |i| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        i * step + (state >> 33) as usize % step
    })
}

/// How far a place can be from where it is in a sample of this size. It is four times the standard deviation, at least,
/// so there is hardly ever a second look at the numbers.
fn doubt(size: usize) -> usize {
    2 * size.isqrt() + 1
}

/// What one look at some numbers finds between two limits.
#[derive(Clone)]
struct Seen<K> {
    below: usize,
    /// Many numbers of an image can be the same, for example its sky in integers. They are only counted.
    at_least: usize,
    at_most: usize,
    /// The keys between the limits, in any order.
    keys: Vec<K>,
}

/// None stands for no limit.
fn between<T: Number>(numbers: Partial<'_, T>, least: Option<T::Key>, most: Option<T::Key>) -> Seen<T::Key> {
    let mut seen = vec![None; numbers.pieces().len()];
    each(seen.iter_mut().zip(numbers.pieces()), |(seen, piece)| {
        *seen = Some(with_wide_vectors(Between { piece, least, most }));
    });
    let mut seen: Vec<Seen<T::Key>> = seen.into_iter().flatten().collect();
    if seen.len() == 1 {
        return seen.swap_remove(0);
    }
    Seen {
        below: seen.iter().map(|seen| seen.below).sum(),
        at_least: seen.iter().map(|seen| seen.at_least).sum(),
        at_most: seen.iter().map(|seen| seen.at_most).sum(),
        keys: seen.into_iter().map(|seen| seen.keys).collect::<Vec<_>>().concat(),
    }
}

struct Between<'a, T: Number> {
    piece: Partial<'a, T>,
    least: Option<T::Key>,
    most: Option<T::Key>,
}

impl<T: Number> Work for Between<'_, T> {
    type Result = Seen<T::Key>;

    #[inline(always)]
    fn run(self) -> Seen<T::Key> {
        let mut keys = Vec::with_capacity(self.piece.numbers.len() / 4);
        let [mut below, mut at_least, mut at_most] = [[0_u32; LANES]; 3];
        self.piece.visit(
            #[inline(always)]
            |numbers, keep| {
                // Without a branch for each number, because nobody can predict it.
                let mut is_inside = [0_u32; LANES];
                for i in 0..LANES {
                    let is_there = numbers[i].is_finite() & (keep[i] != 0);
                    let key = numbers[i].key();
                    let is_less = self.least.is_some_and(|least| key < least);
                    let is_first = self.least.is_some_and(|least| key == least);
                    let is_last = !is_first & self.most.is_some_and(|most| key == most);
                    let is_more = self.most.is_some_and(|most| key > most);
                    below[i] += u32::from(is_less & is_there);
                    at_least[i] += u32::from(is_first & is_there);
                    at_most[i] += u32::from(is_last & is_there);
                    is_inside[i] = u32::from(!(is_less | is_first | is_last | is_more) & is_there);
                }
                let mut inside = 0;
                for (i, is_inside) in is_inside.into_iter().enumerate() {
                    inside |= is_inside << i;
                }
                while inside != 0 {
                    keys.push(numbers[inside.trailing_zeros() as usize].key());
                    inside &= inside - 1;
                }
            },
        );
        let [below, at_least, at_most] = [below, at_least, at_most].map(|n| n.iter().sum::<u32>() as usize);
        Seen {
            below,
            at_least,
            at_most,
            keys,
        }
    }
}

/// The numbers next to a quantile, and how far it is on the way from the lower one to the upper one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quantile<T> {
    pub below: T,
    pub above: T,
    pub weight: T,
}

/// Numbers that a quantile can be between.
pub trait Real: Number + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> {
    const NAN: Self;
    const MAX: Self;

    fn of(number: f64) -> Self;
    /// The number of this type that is nearest to any other.
    fn of_number<T: Number>(number: T) -> Self;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;

    /// The places next to a quantile among so many sorted numbers, and how far it is from the first one. The quantile
    /// is rounded to this type first, as `torch.nanquantile` does.
    fn place(q: f64, count: usize) -> (usize, usize, Self);
}

macro_rules! reals {
    ($($type:ty, $of_number:ident);*) => {$(
        impl Real for $type {
            const NAN: $type = <$type>::NAN;
            const MAX: $type = <$type>::MAX;

            fn of(number: f64) -> $type {
                number as $type
            }
            fn of_number<T: Number>(number: T) -> $type {
                number.$of_number()
            }
            fn abs(self) -> $type {
                self.abs()
            }
            fn sqrt(self) -> $type {
                self.sqrt()
            }
            fn place(q: f64, count: usize) -> (usize, usize, $type) {
                let place = f64::from(q as $type) * (count - 1) as f64;
                let below = place as usize;
                (below.min(count - 1), (place.ceil() as usize).min(count - 1), (place - below as f64) as $type)
            }
        }
    )*};
}
reals!(f32, to_f32; f64, to_f64);

/// Quantiles of the numbers that are there. They are NaN if there is none.
pub fn quantiles<T: Real>(numbers: Partial<'_, T>, q: &[f64]) -> Vec<Quantile<T>> {
    let mut weights = Vec::with_capacity(q.len());
    let places = |count: usize| {
        let place = |&q| {
            let (below, above, weight) = T::place(q, count);
            weights.push(weight);
            [below, above]
        };
        q.iter().flat_map(place).collect()
    };
    let Some(found) = at_places(numbers, places) else {
        let (nan, weight) = (T::NAN, T::place(0.0, 1).2);
        return vec![
            Quantile {
                below: nan,
                above: nan,
                weight
            };
            q.len()
        ];
    };
    let pairs = found.as_chunks().0.iter().zip(weights);
    pairs
        .map(|(&[below, above], weight)| Quantile { below, above, weight })
        .collect()
}

/// The median, and 1.4826 times the median of the distances from it, or infinity if that is too large for the type. For
/// numbers with a normal distribution, that is their standard deviation, and outliers hardly change it. Both are NaN if
/// there is no number. `room` is as long as the numbers, and anything can be in it afterwards.
pub fn median_and_deviation<T: Real>(numbers: Partial<'_, T>, room: &mut [T]) -> [T; 2] {
    let median = |numbers| {
        let of_all = quantiles(numbers, &[0.5])[0];
        middle(of_all.below, of_all.above, of_all.weight == T::of(0.0))
    };
    let centre = median(numbers);
    each(room.chunks_mut(PIECE).zip(numbers.pieces()), |(room, piece)| {
        with_wide_vectors(Distances { piece, centre, room });
    });
    [centre, median(Partial::new(room, None)) * T::of(1.4826)]
}

struct Distances<'a, T> {
    piece: Partial<'a, T>,
    centre: T,
    room: &'a mut [T],
}

impl<T: Real> Work for Distances<'_, T> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        self.piece.put(
            self.room,
            // Infinity would count as missing, so what is too large for the type becomes the largest number in it.
            #[inline(always)]
            |x| not_above((x - self.centre).abs(), T::MAX),
        );
    }
}

/// The mean of two numbers next to each other, or the first one if the place is `exact`. It is rounded as
/// `torch.lerp` does.
fn middle<T: Real>(below: T, above: T, exact: bool) -> T {
    if exact {
        return below;
    }
    let (distance, half) = (above - below, T::of(0.5));
    if distance.is_finite() {
        above - distance * half
    } else {
        below * half + above * half
    }
}

impl<T: Real> Partial<'_, T> {
    /// The numbers that are there. Each one is written, and the next one takes its place if it is missing: to guess
    /// which ones are would take longer.
    #[cfg(any(test, feature = "python"))]
    pub(crate) fn kept(self) -> Vec<T> {
        let (mut kept, mut count) = (vec![T::NAN; self.len()], 0);
        for (i, &x) in self.numbers.iter().enumerate() {
            kept[count] = x;
            count += usize::from(x.is_finite() & self.keep.is_none_or(|keep| keep[i] != 0));
        }
        kept.truncate(count);
        kept
    }
}

/// The median of what is left after some passes that each take out all numbers which are more than `limit` deviations
/// away from the median. The deviation is 1.4826 times the median of the distances. Nothing is taken out if that is 0
/// or not finite. The numbers are sorted then. The median of no numbers is NaN.
pub fn clipped_median<T: Real>(numbers: &mut [T], limit: f64, passes: usize) -> T {
    sort(numbers);
    // What is left is always a part of the sorted numbers without gaps.
    let mut left = &*numbers;
    for pass in 0..=passes {
        let Some(last) = left.len().checked_sub(1) else {
            return T::NAN;
        };
        let median = middle(left[last / 2], left[last.div_ceil(2)], last.is_multiple_of(2));
        if pass == passes {
            return median;
        }
        let centre = left.partition_point(|&x| x < median);
        let most = median_distance(left, median, centre) * T::of(1.4826) * T::of(limit);
        if !most.is_finite() || most.to_f64() <= 0.0 {
            return median;
        }
        let start = left[..centre].partition_point(|&x| (x - median).abs() > most);
        let end = centre + left[centre..].partition_point(|&x| (x - median).abs() <= most);
        if end - start == left.len() {
            return median;
        }
        left = &left[start..end];
    }
    unreachable!("the last pass returns")
}

/// The median of the distances of sorted numbers from one between them. Those before `centre` are less than it.
fn median_distance<T: Real>(sorted: &[T], from: T, centre: usize) -> T {
    let (before, after) = sorted.split_at(centre);
    // The distances grow from the centre to both sides.
    let before = |i: usize| before.iter().rev().nth(i).map(|&x| (x - from).abs());
    let after = |i: usize| after.get(i).map(|&x| (x - from).abs());
    let last = sorted.len() - 1;
    let nearest = last / 2 + 1;
    // So many of the nearest numbers are before the centre.
    let count = first(
        nearest.saturating_sub(sorted.len() - centre)..nearest.min(centre),
        |i| before(i) >= after(nearest - i - 1),
    );
    let of_both = |i: usize, j: usize| [before(i), after(j)].into_iter().flatten();
    let largest = of_both(count.wrapping_sub(1), (nearest - count).wrapping_sub(1));
    let below = largest.reduce(|a, b| if a < b { b } else { a });
    let above = of_both(count, nearest - count).reduce(|a, b| if b < a { b } else { a });
    middle(below.unwrap_or(T::NAN), above.unwrap_or(T::NAN), last.is_multiple_of(2))
}

/// The first place in this range from which on something is true, or its end.
fn first(mut range: Range<usize>, is_true: impl Fn(usize) -> bool) -> usize {
    while !range.is_empty() {
        let half = range.start + range.len() / 2;
        if is_true(half) {
            range.end = half;
        } else {
            range.start = half + 1;
        }
    }
    range.start
}

/// At how many places two slices have different numbers. Two that are not a number count as the same.
///
/// # Panics
/// If the lengths differ.
pub fn count_differences<T: Number>(one: &[T], other: &[T]) -> usize {
    count_pairs(
        one,
        other,
        #[inline(always)]
        |a, b| (a != b) & !(a.is_nan() & b.is_nan()),
    )
}

/// The same for numbers that are farther apart than `absolute + relative * |b|`, where `b` is from the second slice. It
/// is computed in the type of the numbers, as `numpy.isclose` does.
///
/// # Panics
/// If the lengths differ.
pub fn count_distant<T: Real>(one: &[T], other: &[T], relative: T, absolute: T) -> usize {
    count_pairs(
        one,
        other,
        #[inline(always)]
        |a, b| {
            let is_close = b.is_finite() & ((a - b).abs() <= absolute + relative * b.abs());
            !(is_close | (a == b) | (a.is_nan() & b.is_nan()))
        },
    )
}

fn count_pairs<T: Number>(one: &[T], other: &[T], counts: impl Fn(T, T) -> bool + Copy + Send + Sync) -> usize {
    assert_eq!(one.len(), other.len());
    let mut found = vec![0; one.len().div_ceil(PIECE)];
    let parts = one.chunks(PIECE).zip(other.chunks(PIECE));
    each(found.iter_mut().zip(parts), |(found, (one, other))| {
        *found = with_wide_vectors(Pairs { one, other, counts });
    });
    found.into_iter().sum()
}

struct Pairs<'a, T, F> {
    one: &'a [T],
    other: &'a [T],
    counts: F,
}

impl<T: Number, F: Fn(T, T) -> bool> Work for Pairs<'_, T, F> {
    type Result = usize;

    #[inline(always)]
    fn run(self) -> usize {
        let pairs = self.one.iter().zip(self.other);
        let found: u32 = pairs.map(|(&a, &b)| u32::from((self.counts)(a, b))).sum();
        found as usize
    }
}

/// The statistics of an image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary<T> {
    /// Numbers that are not finite, and are left out of everything else.
    pub bad: usize,
    pub min: T,
    pub max: T,
    pub mean: f64,
    /// Around the mean of all numbers, not of a sample.
    pub deviation: f64,
    /// The mean of the two in the middle, if there are two.
    pub median: f64,
}

/// The statistics of the finite numbers, computed in 64 bits. It is None if there are none.
pub fn summary<T: Number>(numbers: &[T]) -> Result<Option<Summary<T>>> {
    let (count, extremes) = Partial::new(numbers, None).extremes();
    let Some((min, max)) = extremes else {
        return Ok(None);
    };
    let mut only_finite = None;
    if count < numbers.len() {
        let mut array = Array::new(T::DTYPE, &[count])?;
        let mut rest = array.numbers_mut::<T>();
        let mut parts = Vec::new();
        for piece in Partial::new(numbers, None).pieces() {
            let out;
            (out, rest) = rest.split_at_mut(piece.extremes().0);
            parts.push((out, piece.numbers));
        }
        each(parts.into_iter(), |(out, piece)| {
            for (out, x) in out.iter_mut().zip(piece.iter().filter(|x| x.is_finite())) {
                *out = *x;
            }
        });
        only_finite = Some(array);
    }
    let finite = only_finite.as_ref().map_or(numbers, |array| array.numbers::<T>());
    let mean = mean(finite, min, max);
    let middle = at_places(Partial::new(finite, None), |count| vec![(count - 1) / 2, count / 2]).unwrap_or_default();
    let middle: Vec<f64> = middle.into_iter().map(T::to_f64).collect();
    Ok(Some(Summary {
        bad: numbers.len() - count,
        min,
        max,
        mean,
        deviation: deviation(finite, mean, min, max),
        median: f64::midpoint(middle[0], middle[1]),
    }))
}

/// The mean of some finite numbers, of which these are the least and the greatest one.
fn mean<T: Number>(numbers: &[T], min: T, max: T) -> f64 {
    let count = numbers.len() as f64;
    let mut mean = sum(numbers, T::to_f64) / count;
    if !mean.is_finite() {
        // Their sum is too large, but no part of the mean is.
        mean = sum(numbers, |x| x.to_f64() / count);
    }
    // Rounding can bring the mean of numbers that are alike out of their range.
    mean.clamp(min.to_f64(), max.to_f64())
}

/// The square root of the mean of the squares of the distances from the mean.
fn deviation<T: Number>(numbers: &[T], mean: f64, min: T, max: T) -> f64 {
    /// There is room for the sum of the squares of such distances.
    const USUAL: Range<f64> = 1e-140..1e140;
    let count = numbers.len() as f64;
    let (min, max) = (min.to_f64(), max.to_f64());
    let farthest = (max - mean).max(mean - min);
    if farthest == 0.0 || USUAL.contains(&farthest) {
        let squares = sum(numbers, |x| (x.to_f64() - mean) * (x.to_f64() - mean));
        return (squares / count).sqrt();
    }
    let unit = max.abs().max(min.abs());
    let distance = |x: T| x.to_f64() / unit - mean / unit;
    (sum(numbers, |x| distance(x) * distance(x)) / count).sqrt() * unit
}

/// Sums of so many numbers are added up one after the other, so that the answer does not depend on the threads.
const SUMMED: usize = 1 << 20;

fn sum<T: Number>(numbers: &[T], f: impl Fn(T) -> f64 + Copy + Sync) -> f64 {
    let pieces: Vec<&[T]> = numbers.chunks(SUMMED).collect();
    let mut sums = vec![0.0; pieces.len()];
    each(sums.iter_mut().zip(pieces), |(sum, piece)| {
        *sum = sum_in_pairs(piece, f)
    });
    sums.into_iter().sum()
}

/// The sum of the sums of both halves, and so on. That keeps rounding errors small, and is how NumPy does it, down to
/// the last bit. For more than [`SUMMED`] numbers the last digits can differ, because there is one such sum for each
/// piece.
fn sum_in_pairs<T: Number>(numbers: &[T], f: impl Fn(T) -> f64 + Copy) -> f64 {
    const AT_ONCE: usize = 128;
    let n = numbers.len();
    if n < 8 {
        return numbers.iter().fold(0.0, |sum, &x| sum + f(x));
    }
    if n > AT_ONCE {
        let (one, other) = numbers.split_at(n / 2 / 8 * 8);
        return sum_in_pairs(one, f) + sum_in_pairs(other, f);
    }
    let (blocks, rest) = numbers.as_chunks::<8>();
    let mut sums = blocks[0].map(f);
    for block in &blocks[1..] {
        for (sum, &x) in sums.iter_mut().zip(block) {
            *sum += f(x);
        }
    }
    let [a, b, c, d, e, g, h, i] = sums;
    rest.iter()
        .fold(((a + b) + (c + d)) + ((e + g) + (h + i)), |sum, &x| sum + f(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that look random, some of them more than once.
    fn many(count: usize) -> Vec<f32> {
        let mut state = 7_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        (0..count).map(|_| (next() % 90_001) as f32 / 7.0 - 5_000.0).collect()
    }

    #[test]
    fn a_sample_that_misleads_costs_time_and_nothing_else() {
        let q = [0.0, 1e-4, 0.25, 0.5, 0.75, 0.9999, 1.0];
        for count in [4097, 5000, 300_000] {
            let mut sorted = many(count);
            let mut numbers = sorted.clone();
            for (i, place) in any_places(count).enumerate() {
                // Everybody whom the sample asks is an outlier, or most of them, or they are all the same.
                numbers[place] = [1e9, -1e9, 5.0][count % 3] + if i % 8 == 0 { i as f32 } else { 0.0 };
            }
            sorted.copy_from_slice(&numbers);
            sorted.sort_by(f32::total_cmp);
            for (part, found) in q.iter().zip(quantiles(Partial::new(&numbers, None), &q)) {
                let (below, above, weight) = f32::place(*part, count);
                let right = (sorted[below], sorted[above], weight);
                assert_eq!((found.below, found.above, found.weight), right, "{part} of {count}");
            }
        }
    }

    #[test]
    fn keys_have_the_order_of_the_numbers() {
        let floats = [
            f32::NEG_INFINITY,
            -1e30,
            -1.0,
            -1e-40,
            -0.0,
            0.0,
            1e-40,
            1.0,
            1e30,
            f32::INFINITY,
        ];
        assert!(floats.is_sorted_by_key(|x| x.key()));
        assert!(floats.iter().all(|x| f32::of_key(x.key()).to_bits() == x.to_bits()));
        assert!([-5_i16, -1, 0, 7].is_sorted_by_key(|x| x.key()) && i16::of_key((-5_i16).key()) == -5);
        assert!([-2.5_f64, -0.5, 3.0].is_sorted_by_key(|x| x.key()) && f64::of_key((-2.5_f64).key()) == -2.5);
        assert!([i64::MIN, -1, 0, i64::MAX].is_sorted_by_key(|x| x.key()));
    }

    #[test]
    fn the_largest_numbers_have_statistics() {
        let numbers = [-3e38_f32, 0.9e38, 1e38, 2e38, 3e38];
        assert_eq!(
            median_and_deviation(Partial::new(&numbers, None), &mut [0.0; 5]),
            [1e38, 1e38 * 1.4826]
        );
        assert_eq!(
            median_and_deviation(Partial::new(&[-3e38_f32, 3e38], None), &mut [0.0; 2])[0],
            0.0
        );
        let of = |numbers: &[f64]| {
            let Summary {
                mean,
                deviation,
                median,
                ..
            } = summary(numbers).unwrap().unwrap();
            [mean, deviation, median]
        };
        assert_eq!(of(&[1.7e308, 1.7e308]), [1.7e308, 0.0, 1.7e308]);
        assert_eq!(of(&[-1.7e308, 1.7e308]), [0.0, 1.7e308, 0.0]);
        assert_eq!(of(&[5e-324, 5e-324]), [5e-324, 0.0, 5e-324]);
        // The same numbers in other units have the same statistics in these units.
        for scale in [1e-300, 1e-200, 1e-140, 1e-100, 1.0, 1e100, 1e141, 1e200, 1e305] {
            let numbers: Vec<f64> = [3.0, -5.0, 8.0, 9.0, 100.0, 0.5].iter().map(|x| x * scale).collect();
            for (found, expected) in of(&numbers).into_iter().zip([19.25, (7955.875_f64 / 6.0).sqrt(), 5.5]) {
                assert!((found / scale - expected).abs() < 1e-6, "{scale}: {found}");
            }
        }
    }

    #[test]
    fn the_mean_of_numbers_that_are_alike_is_one_of_them() {
        for count in [2, 10, 1000, (1 << 20) + 3] {
            for x in [0.1, 1.0 / 3.0, 1e10 / 3.0, 16_777_217.0 / 7.0] {
                let Summary { mean, deviation, .. } = summary(&vec![x; count]).unwrap().unwrap();
                assert_eq!([mean, deviation], [x, 0.0], "{count}");
            }
        }
    }

    #[test]
    fn a_median_after_clipping_is_that_of_the_numbers_which_stay() {
        // The same without any order: the median of the distances, and all numbers again in each pass.
        fn slowly(mut numbers: Vec<f32>, limit: f64, passes: usize) -> f32 {
            let median = |mut x: Vec<f32>| {
                x.sort_by(f32::total_cmp);
                let last = x.len().wrapping_sub(1);
                x.get(last / 2).map_or(f32::NAN, |&below| {
                    middle(below, x[last.div_ceil(2)], last.is_multiple_of(2))
                })
            };
            for _ in 0..passes {
                let centre = median(numbers.clone());
                let most = median(numbers.iter().map(|x| (x - centre).abs()).collect()) * 1.4826 * limit as f32;
                if most.is_finite() && most > 0.0 {
                    numbers.retain(|x| (x - centre).abs() <= most);
                }
            }
            median(numbers)
        }
        for count in (0..40).chain([500, 4096]) {
            for (limit, passes) in [(3.0, 5), (1.0, 3), (0.5, 9), (2.0, 0)] {
                for steps in [1.0, 1e4] {
                    // Few different numbers have many equal distances.
                    let numbers: Vec<f32> = many(count).iter().map(|x| (x * steps).round() / steps).collect();
                    let found = clipped_median(&mut numbers.clone(), limit, passes);
                    let expected = slowly(numbers, limit, passes);
                    assert!(
                        found == expected || found.is_nan() && expected.is_nan(),
                        "{count}: {found}, not {expected}"
                    );
                }
            }
        }
        assert_eq!(clipped_median(&mut [f64::INFINITY, 1.0, 2.0], 3.0, 5), 1.5);
    }

    #[test]
    fn places_are_those_of_the_sorted_numbers() {
        for count in [1, 2, 1000, PIECE, 3 * PIECE + 17] {
            let mut numbers = many(count);
            if count > 10 {
                numbers[3] = f32::NAN;
            }
            let mut sorted: Vec<_> = numbers.iter().copied().filter(|x| !x.is_nan()).collect();
            sorted.sort_by(f32::total_cmp);
            let last = sorted.len() - 1;
            let places = vec![last, 0, last / 2, last / 2, last / 3];
            let found = at_places(Partial::new(&numbers, None), |n| {
                assert_eq!(n, last + 1);
                places.clone()
            });
            assert_eq!(found.unwrap(), places.iter().map(|&i| sorted[i]).collect::<Vec<_>>());
            let small: Vec<i16> = numbers.iter().map(|&x| x as i16).collect();
            let mut in_order = small.clone();
            in_order.sort_unstable();
            assert_eq!(
                at_places(Partial::new(&small, None), |n| vec![n / 2]).unwrap(),
                [in_order[count / 2]]
            );
        }
        assert!(at_places(Partial::new(&[f32::NAN], None), |_| unreachable!()).is_none());
        assert!(at_places::<u8>(Partial::new(&[], None), |_| unreachable!()).is_none());
    }

    #[test]
    fn differences_are_counted() {
        const NAN: f32 = f32::NAN;
        const INF: f32 = f32::INFINITY;
        let one = [1.0, NAN, NAN, INF, -INF, 0.0, 100.0, 5.0];
        let other = [1.0, NAN, 1.0, INF, INF, -0.0, 100.5, 4.0];
        assert_eq!(count_differences(&one, &other), 4);
        assert_eq!(count_distant(&one, &other, 0.01, 0.0), 3);
        assert_eq!(count_distant(&one, &other, 0.0, 1.0), 2);
        assert_eq!(count_differences(&[1_u64 << 60, 7], &[(1 << 60) + 1, 7]), 1);
        let many: Vec<i16> = (0..300_000).map(|i| i as i16).collect();
        let more: Vec<i16> = many.iter().map(|&x| if x % 5 == 0 { x + 1 } else { x }).collect();
        let expected = many.iter().filter(|x| *x % 5 == 0).count();
        assert_eq!(count_differences(&many, &more), expected);
    }

    #[test]
    fn picked_numbers_are_those_of_their_places() {
        let numbers = [3_i16, -4, 5, 6];
        let mut out = [0.0_f32; 3];
        assert_eq!(
            pick(Partial::new(&numbers, Some(&[1, 1, 0, 1])), &[3, 2, 0], &mut out),
            Some(2)
        );
        assert_eq!((out[0], out[2]), (6.0, 3.0));
        assert!(out[1].is_nan());
        assert_eq!(
            pick(Partial::new(&[f32::INFINITY], None), &[0, 0, 0], &mut out),
            Some(0)
        );
        for place in [-1, 4, i64::MAX, i64::MIN] {
            assert_eq!(pick(Partial::new(&numbers, None), &[0, place, 1], &mut out), None);
        }
    }

    #[test]
    fn missing_numbers_are_left_out() {
        let numbers = [1.0_f32, f32::NAN, 3.0, f32::INFINITY, 5.0, -0.0];
        assert_eq!(Partial::new(&numbers, None).kept(), [1.0, 3.0, 5.0, 0.0]);
        assert_eq!(Partial::new(&numbers, Some(&[0, 1, 1, 1, 255, 0])).kept(), [3.0, 5.0]);
        assert!(Partial::<f64>::new(&[], None).kept().is_empty());
    }

    #[test]
    fn missing_numbers_do_not_count() {
        for count in [40, 70_001, 2 * PIECE + 77] {
            let mut numbers = many(count);
            let keep: Vec<u8> = (0..count).map(|i| u8::from(i % 3 != 1)).collect();
            numbers[0] = f32::INFINITY;
            numbers[6] = f32::NAN;
            let there = numbers
                .iter()
                .zip(&keep)
                .filter(|(x, keep)| x.is_finite() && **keep != 0);
            let there: Vec<f32> = there.map(|(x, _)| *x).collect();
            let (some, all) = (Partial::new(&numbers, Some(&keep)), Partial::new(&there, None));
            assert_eq!(some.extremes(), all.extremes());
            assert_eq!(some.extremes().0, there.len());
            assert_eq!(
                quantiles(some, &[0.1, 0.5, 0.501, 1.0]),
                quantiles(all, &[0.1, 0.5, 0.501, 1.0])
            );

            let (mut room, mut sorted) = (vec![0.0; count], there.clone());
            let found = median_and_deviation(some, &mut room);
            assert_eq!(found, median_and_deviation(all, &mut room[..there.len()]));
            let median = |numbers: &mut [f32]| {
                numbers.sort_by(f32::total_cmp);
                let last = numbers.len() - 1;
                middle(numbers[last / 2], numbers[last.div_ceil(2)], last.is_multiple_of(2))
            };
            let centre = median(&mut sorted);
            sorted.iter_mut().for_each(|x| *x = (*x - centre).abs());
            assert_eq!(found, [centre, median(&mut sorted) * 1.4826]);
        }
        let none = median_and_deviation(Partial::new(&[1.0_f64], Some(&[0])), &mut [0.0]);
        assert!(none.iter().all(|x| x.is_nan()));
    }

    #[test]
    fn many_equal_numbers_are_only_counted() {
        let numbers: Vec<u8> = (0..500_000_usize).map(|i| [0, 0, 0, 0, 0, 7, 9][i % 7]).collect();
        let places = vec![0, 300_000, 499_999, 360_000];
        assert_eq!(
            at_places(Partial::new(&numbers, None), |_| places),
            Some(vec![0, 0, 9, 7])
        );
    }

    #[test]
    fn a_quantile_is_between_two_numbers() {
        let found = quantiles(
            Partial::new(&[4.0_f32, f32::NAN, 1.0, 3.0, 2.0], None),
            &[0.0, 0.5, 1.0],
        );
        let one = |below, above, weight| Quantile { below, above, weight };
        assert_eq!(found, [one(1.0, 1.0, 0.0), one(2.0, 3.0, 0.5), one(4.0, 4.0, 0.0)]);
        assert!(quantiles(Partial::new(&[f64::NAN], None), &[0.5])[0].below.is_nan());
    }

    #[test]
    fn a_summary_leaves_out_what_is_not_finite() {
        let all = [3.0_f32, f32::NAN, 1.0, f32::INFINITY, 2.0, 6.0];
        let found = summary(&all).unwrap().unwrap();
        assert_eq!(
            (found.bad, found.min, found.max, found.mean, found.median),
            (2, 1.0, 6.0, 3.0, 2.5)
        );
        assert_eq!(found.deviation, 3.5_f64.sqrt());
        assert!(summary(&[f32::NAN]).unwrap().is_none() && summary::<u8>(&[]).unwrap().is_none());

        let mut numbers = many(3 * SUMMED + 5);
        let found = summary(&numbers).unwrap().unwrap();
        numbers.sort_by(f32::total_cmp);
        assert_eq!((found.min, found.max), (numbers[0], numbers[3 * SUMMED + 4]));
        assert_eq!(found.median, f64::from(numbers[(3 * SUMMED + 5) / 2]));
        numbers.push(f32::NAN);
        let with_bad = summary(&numbers).unwrap().unwrap();
        assert!((with_bad.mean - found.mean).abs() < 1e-9 && with_bad.bad == 1);
        let wide = summary(&[i64::MAX, i64::MAX - 1]).unwrap().unwrap();
        assert_eq!((wide.min, wide.max), (i64::MAX - 1, i64::MAX));
    }
}
