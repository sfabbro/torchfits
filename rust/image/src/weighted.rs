//! Statistics of numbers that do not all count the same.

use bolide_pack::wide::{Work, with_wide_vectors};

use crate::each;
use crate::statistics::{Number, PIECE, Partial, Real, SAMPLE, any_places};

/// Sums are kept for so many numbers next to each other, for the vector units of the processor.
const LANES: usize = 16;

/// Numbers with a weight for each. One whose weight is not finite or not greater than 0 does not count. Without
/// weights, all numbers have the same one.
#[derive(Clone, Copy)]
pub struct Weighted<'a, T, W> {
    numbers: Partial<'a, T>,
    weights: Option<&'a [W]>,
}

/// A number and its weight, to sort them.
type Pair<T> = (<T as Number>::Key, f64);

impl<'a, T: Real, W: Real> Weighted<'a, T, W> {
    /// # Panics
    /// If there are not as many weights as numbers.
    pub fn new(numbers: Partial<'a, T>, weights: Option<&'a [W]>) -> Weighted<'a, T, W> {
        assert!(weights.is_none_or(|weights| weights.len() == numbers.len()));
        Weighted { numbers, weights }
    }

    fn pieces(self) -> impl ExactSizeIterator<Item = Weighted<'a, T, W>> {
        let pieces = self.numbers.pieces().enumerate();
        pieces.map(move |(i, numbers)| Weighted {
            numbers,
            weights: self.weights.map(|weights| &weights[i * PIECE..][..numbers.len()]),
        })
    }

    fn get(&self, i: usize) -> Option<Pair<T>> {
        let weight = self.weights.map_or(1.0, |weights| weights[i].to_f64());
        let number = self.numbers.get(i)?;
        (weight.is_finite() && weight > 0.0).then_some((number.key(), weight))
    }

    /// For each of these parts of the sum of all weights: the first number, in rising order, at which the sum of the
    /// weights reaches it. For a part of 0 that is the least number, also if it has no weight, and from 1 on it is the
    /// greatest one that counts. The answers are NaN if no number counts.
    ///
    /// For numbers with the same weight, 0.5 gives the median, or the lower one of the two in the middle.
    pub fn quantiles(self, parts: &[f64]) -> Vec<T> {
        let mut sample = Vec::new();
        if self.numbers.len() > 4 * SAMPLE[0] {
            sample.extend(any_places(self.numbers.len()).filter_map(|i| self.get(i)));
            sample.sort_unstable_by_key(|pair| pair.0);
        }
        let quantile = |&part: &f64| {
            let [least, most] = limits(&sample, part);
            let mut seen = self.between(least, most);
            if seen.total <= 0.0 {
                return T::NAN;
            } else if part * seen.total <= 0.0 {
                return self.numbers.extremes().1.map_or(T::NAN, |(min, _)| min);
            }
            let found = seen.reach(part);
            let found = found.or_else(|| self.between(None, None).reach(part));
            found.map_or(T::NAN, T::of_key)
        };
        parts.iter().map(quantile).collect()
    }

    /// The square root of the mean of the squares of the distances from a number. It is NaN if no number counts.
    pub fn deviation(self, centre: T) -> T {
        let mut sums = vec![[0.0; 2]; self.pieces().len()];
        each(sums.iter_mut().zip(self.pieces()), |(sums, piece)| {
            *sums = with_wide_vectors(Distances { piece, centre });
        });
        let sum = |i: usize| sums.iter().map(|sums| sums[i]).sum::<f64>();
        T::of((sum(0) / sum(1)).sqrt())
    }

    /// The median, as [`Weighted::quantiles`] has it, after some passes that each take out all numbers which are more
    /// than `limit` times the deviation away from it. Nothing is taken out if the deviation is 0 or not finite.
    pub fn clipped_median(self, limit: f64, passes: usize) -> T {
        let mut pairs: Vec<_> = (0..self.numbers.len()).filter_map(|i| self.get(i)).collect();
        pairs.sort_unstable_by_key(|pair| pair.0);
        // What is left is always a part of the sorted numbers without gaps.
        let mut left = &pairs[..];
        for pass in 0..=passes {
            let total: f64 = left.iter().map(|pair| pair.1).sum();
            let mut sum = 0.0;
            let median = left.iter().find(|pair| {
                sum += pair.1;
                sum >= 0.5 * total
            });
            let Some(&(median, _)) = median.or(left.last()) else {
                return T::NAN;
            };
            let median = T::of_key(median);
            if pass == passes {
                return median;
            }
            // In 64 bits, because 32 have no room for the squares of numbers that are faint in ordinary units.
            let distance = |pair: &Pair<T>| (T::of_key(pair.0).to_f64() - median.to_f64()).abs();
            let square = |pair: &Pair<T>| pair.1 * (distance(pair) * distance(pair));
            let most = (left.iter().map(square).sum::<f64>() / total).sqrt() * limit;
            if !most.is_finite() || most <= 0.0 {
                return median;
            }
            let centre = left.partition_point(|pair| T::of_key(pair.0) < median);
            let start = left[..centre].partition_point(|pair| distance(pair) > most);
            let end = centre + left[centre..].partition_point(|pair| distance(pair) <= most);
            if end - start == left.len() {
                return median;
            }
            left = &left[start..end];
        }
        unreachable!("the last pass returns")
    }

    /// What one look at the numbers finds between two limits, where None stands for no limit.
    fn between(self, least: Option<T::Key>, most: Option<T::Key>) -> Seen<T::Key> {
        let mut seen = vec![None; self.pieces().len()];
        each(seen.iter_mut().zip(self.pieces()), |(seen, piece)| {
            *seen = Some(with_wide_vectors(Between { piece, least, most }));
        });
        let seen: Vec<Seen<T::Key>> = seen.into_iter().flatten().collect();
        let sum = |f: fn(&Seen<T::Key>) -> f64| seen.iter().map(f).sum();
        Seen {
            total: sum(|seen| seen.total),
            below: sum(|seen| seen.below),
            at_least: sum(|seen| seen.at_least),
            at_most: sum(|seen| seen.at_most),
            limits: [least, most],
            pairs: seen.into_iter().map(|seen| seen.pairs).collect::<Vec<_>>().concat(),
        }
    }
}

/// The keys between which this part of the sum of all weights is, most likely, by a sorted sample of the numbers.
fn limits<K: Copy>(sample: &[(K, f64)], part: f64) -> [Option<K>; 2] {
    let total: f64 = sample.iter().map(|pair| pair.1).sum();
    let squares: f64 = sample.iter().map(|pair| pair.1 * pair.1).sum();
    // As many numbers with the same weight would say as much.
    let count = total * total / squares;
    // Three times the standard deviation, and what one number of the sample stands for.
    let doubt = 3.0 * (part * (1.0 - part) / count).sqrt() + 2.0 / count;
    let mut limits = [None, None];
    let mut sum = 0.0;
    for &(key, weight) in sample {
        sum += weight;
        if sum < (part - doubt) * total {
            limits[0] = Some(key);
        } else if sum - weight > (part + doubt) * total {
            limits[1] = Some(key);
            break;
        }
    }
    limits
}

/// Sums of weights, and the numbers between two limits.
#[derive(Clone)]
struct Seen<K> {
    /// Of all numbers.
    total: f64,
    below: f64,
    /// Many numbers of an image can be the same, for example its sky in integers. For those that are a limit, there is
    /// only the sum.
    at_least: f64,
    at_most: f64,
    limits: [Option<K>; 2],
    /// Those between the limits, in any order.
    pairs: Vec<(K, f64)>,
}

impl<K: Ord + Copy> Seen<K> {
    /// The first number, in rising order, at which the sum of the weights reaches this part of the total. It is None if
    /// that is not between the limits.
    fn reach(&mut self, part: f64) -> Option<K> {
        let [least, most] = self.limits;
        // The sum of all weights can be a little less than the total, which was added up in another order. So the
        // greatest number is the one that is left when nothing else has reached the target, and for all of the total
        // nothing does.
        let target = if part < 1.0 { part * self.total } else { f64::INFINITY };
        let mut sum = self.below;
        if sum >= target {
            return None;
        }
        sum += self.at_least;
        if sum >= target {
            return least;
        }
        let mut pairs = &mut self.pairs[..];
        // Rounding can make a sum too small for the target although it was not a moment ago.
        let mut next = None;
        while !pairs.is_empty() {
            let (before, &mut (key, weight), after) = pairs.select_nth_unstable_by_key(pairs.len() / 2, |pair| pair.0);
            let below = sum + before.iter().map(|pair| pair.1).sum::<f64>();
            if below >= target {
                (pairs, next) = (before, Some(key));
            } else if below + weight >= target {
                return Some(key);
            } else {
                (pairs, sum) = (after, below + weight);
            }
        }
        if next.is_some() {
            return next;
        }
        match most {
            Some(_) => most.filter(|_| sum + self.at_most >= target),
            None => self.pairs.iter().map(|pair| pair.0).max().or(least),
        }
    }
}

struct Between<'a, T: Number, W> {
    piece: Weighted<'a, T, W>,
    least: Option<T::Key>,
    most: Option<T::Key>,
}

impl<T: Real, W: Real> Work for Between<'_, T, W> {
    type Result = Seen<T::Key>;

    #[inline(always)]
    fn run(self) -> Seen<T::Key> {
        let mut pairs = Vec::new();
        let [mut total, mut below, mut at_least, mut at_most] = [[0.0; LANES]; 4];
        self.piece.visit(
            #[inline(always)]
            |numbers, weights| {
                // Without a branch for each number, because nobody can predict it.
                let mut is_inside = [0_u16; LANES];
                for i in 0..LANES {
                    let key = numbers[i].key();
                    let is_less = self.least.is_some_and(|least| key < least);
                    let is_first = self.least.is_some_and(|least| key == least);
                    let is_last = !is_first & self.most.is_some_and(|most| key == most);
                    let is_more = self.most.is_some_and(|most| key > most);
                    let weight = |is_it: bool| if is_it { weights[i] } else { 0.0 };
                    total[i] += weights[i];
                    below[i] += weight(is_less);
                    at_least[i] += weight(is_first);
                    at_most[i] += weight(is_last);
                    is_inside[i] = u16::from(!(is_less | is_first | is_last | is_more) & (weights[i] > 0.0));
                }
                let mut inside = 0;
                for (i, is_inside) in is_inside.into_iter().enumerate() {
                    inside |= is_inside << i;
                }
                while inside != 0 {
                    let i = inside.trailing_zeros() as usize;
                    pairs.push((numbers[i].key(), weights[i]));
                    inside &= inside - 1;
                }
            },
        );
        let [total, below, at_least, at_most] = [total, below, at_least, at_most].map(|sums| sums.iter().sum());
        Seen {
            total,
            below,
            at_least,
            at_most,
            limits: [self.least, self.most],
            pairs,
        }
    }
}

struct Distances<'a, T, W> {
    piece: Weighted<'a, T, W>,
    centre: T,
}

impl<T: Real, W: Real> Work for Distances<'_, T, W> {
    type Result = [f64; 2];

    #[inline(always)]
    fn run(self) -> [f64; 2] {
        let [mut squares, mut total] = [[0.0; LANES]; 2];
        let centre = self.centre.to_f64();
        self.piece.visit(
            #[inline(always)]
            |numbers, weights| {
                for i in 0..LANES {
                    // The square of a number with 32 bits often has no room in 32 bits.
                    let distance = numbers[i].to_f64() - centre;
                    let square = distance * distance * weights[i];
                    squares[i] += if weights[i] > 0.0 { square } else { 0.0 };
                    total[i] += weights[i];
                }
            },
        );
        [squares, total].map(|sums| sums.iter().sum())
    }
}

impl<T: Real, W: Real> Weighted<'_, T, W> {
    /// Shows all numbers to `f`, so many at a time, with the weights that they have. It is 0 for those that do not
    /// count.
    #[inline(always)]
    fn visit(self, mut f: impl FnMut(&[T; LANES], &[f64; LANES])) {
        let (blocks, rest) = self.numbers.numbers.as_chunks::<LANES>();
        let (weights, rest_weights) = self.weights.unwrap_or_default().as_chunks::<LANES>();
        let (keep, rest_keep) = self.numbers.keep.unwrap_or_default().as_chunks::<LANES>();
        let ones = [W::of(1.0); LANES];
        for (i, block) in blocks.iter().enumerate() {
            let weights = weights.get(i).unwrap_or(&ones);
            f(block, &counted(block, weights, keep.get(i).unwrap_or(&[1; LANES])));
        }
        if let Some(&number) = rest.first() {
            let (mut block, mut weights, mut keep) = ([number; LANES], ones, [0; LANES]);
            block[..rest.len()].copy_from_slice(rest);
            keep[..rest.len()].fill(1);
            if self.weights.is_some() {
                weights[..rest.len()].copy_from_slice(rest_weights);
            }
            if self.numbers.keep.is_some() {
                keep[..rest.len()].copy_from_slice(rest_keep);
            }
            f(&block, &counted(&block, &weights, &keep));
        }
    }
}

/// The weights of numbers that count, and 0 for the others.
#[inline(always)]
fn counted<T: Real, W: Real>(numbers: &[T; LANES], weights: &[W; LANES], keep: &[u8; LANES]) -> [f64; LANES] {
    let mut counted = [0.0; LANES];
    for i in 0..LANES {
        let weight = weights[i].to_f64();
        let counts = numbers[i].is_finite() & (keep[i] != 0) & (weight > 0.0) & (weight < f64::INFINITY);
        counted[i] = if counts { weight } else { 0.0 };
    }
    counted
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(11);
            (self.0 >> 33) as f64 / (1_u64 << 31) as f64
        }
    }

    /// Numbers with weights, of which some do not count.
    fn many(count: usize) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
        let mut random = Random(count as u64);
        let numbers = (0..count).map(|i| {
            let x = (random.next() + random.next() - 1.0) as f32 * 100.0;
            // Every third number is one of a few.
            if i % 3 == 0 { x.round() } else { x }
        });
        let mut numbers: Vec<f32> = numbers.collect();
        let mut weights: Vec<f32> = (0..count).map(|_| random.next().powi(3) as f32 * 1e3).collect();
        let keep = (0..count).map(|_| u8::from(random.next() > 0.1)).collect();
        for i in (0..count).step_by(17) {
            (numbers[i], weights[(i * 3) % count]) = (f32::NAN, 0.0);
            weights[(i * 5) % count] = [f32::NAN, -3.0, f32::INFINITY][i % 3];
        }
        (numbers, weights, keep)
    }

    /// What counts, in rising order.
    fn sorted(numbers: &[f32], weights: &[f32], keep: &[u8]) -> Vec<(f32, f64)> {
        let all = numbers.iter().zip(weights).zip(keep);
        let counts = |x: f32, w: f32, keep: u8| x.is_finite() && w.is_finite() && w > 0.0 && keep != 0;
        let some = all.filter(|((x, w), keep)| counts(**x, **w, **keep));
        let mut some: Vec<_> = some.map(|((x, w), _)| (*x, f64::from(*w))).collect();
        some.sort_by(|a, b| a.0.total_cmp(&b.0));
        some
    }

    fn slowly(sorted: &[(f32, f64)], part: f64) -> f32 {
        let total: f64 = sorted.iter().map(|pair| pair.1).sum();
        let mut sum = 0.0;
        let found = sorted.iter().find(|pair| {
            sum += pair.1;
            sum >= part * total
        });
        found.map_or(f32::NAN, |pair| pair.0)
    }

    #[test]
    fn a_sample_that_misleads_costs_time_and_nothing_else() {
        for (count, outlier, weight) in [
            (5000, 1e9, 1.0),
            (5000, -1e9, 1e3),
            (4099, 0.0, 1e-3),
            (5000, 7.0, 0.0),
            (300_000, 1e9, 1e-9),
            (300_000, -1e9, 1e4),
        ] {
            let (mut numbers, mut weights, keep) = many(count);
            for place in any_places(count) {
                (numbers[place], weights[place]) = (outlier, weight);
            }
            let sorted = sorted(&numbers, &weights, &keep);
            let parts = [1e-6, 0.05, 0.3, 0.5, 0.95, 0.999_999];
            let some = Weighted::new(Partial::new(&numbers[..], Some(&keep)), Some(&weights[..]));
            for (part, found) in parts.iter().zip(some.quantiles(&parts)) {
                let total: f64 = sorted.iter().map(|pair| pair.1).sum();
                // Sums in another order have other last digits, so any number with the sum close to the part is right.
                let near = |part: f64| slowly(&sorted, part);
                let (least, most) = (near(part - 1e-12), near(part + 1e-12));
                assert!(
                    (least..=most).contains(&found),
                    "{part} of {total} in {count}: {found}, not {least}..{most}"
                );
            }
        }
    }

    #[test]
    fn a_quantile_is_where_the_weights_reach_it() {
        for count in [1, 5, 1000, 50_000, 2 * PIECE + 1234] {
            let (numbers, weights, keep) = many(count);
            let some = Weighted::new(Partial::new(&numbers, Some(&keep)), Some(&weights));
            let sorted = sorted(&numbers, &weights, &keep);
            let parts = [0.5, 0.01, 0.99, 0.25, 1e-6, 0.7];
            let expected = parts.map(|part| slowly(&sorted, part));
            for (found, expected) in some.quantiles(&parts).into_iter().zip(expected) {
                assert!(
                    found == expected || found.is_nan() && sorted.is_empty(),
                    "{count}: {found}, not {expected}"
                );
            }
        }
    }

    #[test]
    fn numbers_with_the_same_weight_have_their_lower_median() {
        for (count, weight) in [(6, 0.1_f32), (10_000, 0.3), (9_999, 7.0)] {
            let numbers: Vec<f64> = (0..count).map(|i| f64::from(i * 7919 % count)).collect();
            let weights = vec![weight; numbers.len()];
            let some = Weighted::new(Partial::new(&numbers, None), Some(&weights));
            assert_eq!(
                some.quantiles(&[0.5, 1.0]),
                [f64::from((count - 1) / 2), f64::from(count - 1)]
            );
            assert_eq!(some.clipped_median(3.0, 5), f64::from((count - 1) / 2));
        }
    }

    #[test]
    fn without_weights_all_numbers_count_the_same() {
        for count in [17, 9_999, PIECE + 3] {
            let (numbers, _, keep) = many(count);
            let numbers = Partial::new(&numbers, Some(&keep));
            let ones = vec![1.0_f32; count];
            let (with, without) = (
                Weighted::new(numbers, Some(&ones)),
                Weighted::<_, f32>::new(numbers, None),
            );
            assert_eq!(with.quantiles(&[0.2, 0.5]), without.quantiles(&[0.2, 0.5]));
            assert_eq!(with.deviation(2.0), without.deviation(2.0));
            assert_eq!(with.clipped_median(1.0, 3), without.clipped_median(1.0, 3));
        }
    }

    #[test]
    fn all_of_the_weight_is_at_the_greatest_number_that_counts() {
        let mut random = Random(5);
        for round in 0..2_000 {
            let count = [1, 2, 7, 100, 700, 5_000][round % 6] / (1 + round % 3) + 1;
            // Weights of all sizes, and in both types.
            let size = [0.0, 1.0, 30.0][round / 7 % 3];
            let numbers: Vec<f32> = (0..count).map(|_| random.next() as f32 - 0.5).collect();
            let wide: Vec<f64> = (0..count)
                .map(|_| (size * (random.next() - 0.5)).exp() * random.next())
                .collect();
            let narrow: Vec<f32> = wide.iter().map(|&weight| weight as f32).collect();
            let greatest = |counts: &dyn Fn(usize) -> bool| {
                (0..count)
                    .filter(|&i| counts(i))
                    .map(|i| numbers[i])
                    .fold(f32::NAN, f32::max)
            };
            let numbers = Partial::new(&numbers, None);
            for (found, greatest) in [
                (
                    Weighted::new(numbers, Some(&wide)).quantiles(&[1.0, 1.0 - 1e-15]),
                    greatest(&|i| wide[i] > 0.0),
                ),
                (
                    Weighted::new(numbers, Some(&narrow)).quantiles(&[1.0, 1.0 - 1e-15]),
                    greatest(&|i| narrow[i] > 0.0),
                ),
            ] {
                assert_eq!(found[0], greatest, "{count} numbers");
                assert!(found[1] <= greatest, "{count} numbers");
            }
        }
    }

    #[test]
    fn faint_and_bright_numbers_have_their_deviation() {
        let (numbers, weights, keep) = many(3000);
        let of = |scale: f64| -> (f64, f64) {
            let numbers: Vec<f32> = numbers.iter().map(|&x| (f64::from(x) * scale) as f32).collect();
            let some = Weighted::new(Partial::new(&numbers, Some(&keep)), Some(&weights));
            let median = f64::from(some.clipped_median(1.0, 5)) / scale;
            (f64::from(some.deviation((3.0 * scale) as f32)) / scale, median)
        };
        let (deviation, median) = of(1.0);
        for scale in [1e-34, 1e-28, 1e-25, 1e-20, 1e18, 1e25, 1e35] {
            let (scaled, scaled_median) = of(scale);
            assert!(
                (scaled / deviation - 1.0).abs() < 1e-5,
                "{scale}: {scaled}, not {deviation}"
            );
            assert!(
                (scaled_median - median).abs() < 1e-4,
                "{scale}: {scaled_median}, not {median}"
            );
        }
    }

    #[test]
    fn many_equal_numbers_are_one_place() {
        let numbers: Vec<f32> = (0..100_000).map(|i| [0.0, 0.0, 0.0, 1.0, 5.0][i % 5]).collect();
        let weights: Vec<f64> = (0..100_000).map(|i| 1.0 + (i % 7) as f64).collect();
        let some = Weighted::new(Partial::new(&numbers, None), Some(&weights));
        assert_eq!(some.quantiles(&[0.0, 0.3, 0.7, 0.9, 1.0]), [0.0, 0.0, 1.0, 5.0, 5.0]);
    }

    #[test]
    fn nothing_has_no_statistics() {
        let none = Weighted::new(Partial::new(&[1.0_f32, f32::NAN], None), Some(&[0.0_f64, 1.0]));
        assert!(none.quantiles(&[0.0, 0.5])[1].is_nan());
        assert!(none.deviation(1.0).is_nan() && none.clipped_median(3.0, 5).is_nan());
        // The least number does not need a weight.
        let some = Weighted::new(Partial::new(&[1.0_f32, -2.0, 0.5], None), Some(&[1.0_f64, 0.0, 1.0]));
        assert_eq!(some.quantiles(&[0.0, 0.5]), [-2.0, 0.5]);
    }

    #[test]
    fn a_deviation_is_the_mean_of_squares() {
        for count in [9, 100_000, PIECE + 5] {
            let (numbers, weights, keep) = many(count);
            let some = Weighted::new(Partial::new(&numbers, Some(&keep)), Some(&weights));
            let sorted = sorted(&numbers, &weights, &keep);
            let total: f64 = sorted.iter().map(|pair| pair.1).sum();
            let squares: f64 = sorted.iter().map(|(x, w)| w * f64::from((x - 3.0) * (x - 3.0))).sum();
            let (found, expected) = (some.deviation(3.0), (squares / total).sqrt() as f32);
            assert!((found - expected).abs() <= 1e-6 * expected, "{found}, not {expected}");
        }
    }

    #[test]
    fn a_median_after_clipping_is_that_of_the_numbers_which_stay() {
        for count in [3, 40, 700, 5000] {
            for (limit, passes) in [(3.0, 5), (1.0, 3), (0.3, 9), (2.0, 0)] {
                let (numbers, weights, mut keep) = many(count);
                let some = Weighted::new(Partial::new(&numbers, Some(&keep)), Some(&weights));
                let found = some.clipped_median(limit, passes);
                for _ in 0..passes {
                    let left = Weighted::new(Partial::new(&numbers, Some(&keep)), Some(&weights));
                    let median = left.quantiles(&[0.5])[0];
                    let most = left.deviation(median) * limit as f32;
                    if most > 0.0 {
                        let is_near = |x: f32| u8::from((x - median).abs() <= most);
                        keep = keep.iter().zip(&numbers).map(|(keep, x)| keep & is_near(*x)).collect();
                    }
                }
                let left = Weighted::new(Partial::new(&numbers, Some(&keep)), Some(&weights));
                let expected = left.quantiles(&[0.5])[0];
                assert!(
                    found == expected || found.is_nan() && expected.is_nan(),
                    "{count} {limit}: {found}, not {expected}"
                );
            }
        }
    }
}
