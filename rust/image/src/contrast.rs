//! The limits between which a screen shows an image best, as `zscale` of IRAF finds them.

use bolide_pack::wide::{Work, with_wide_vectors};

use crate::math::{not_above, not_below};
use crate::statistics::{Partial, Real, sort};

/// Fewer numbers than this do not make a line.
const LEAST: usize = 5;
const PASSES: usize = 5;
/// What is so many deviations away from the line does not belong to it.
const LIMIT: f64 = 2.5;
const LANES: usize = 8;

/// The limits for the numbers that are there. They are NaN if there is none.
///
/// The sky and faint things make most of an image, so if one sorts some of its numbers, those in the middle are close
/// to a line. The limits are where this line, made steeper by one over `contrast`, comes to the first and the last
/// place. There are up to `samples` numbers, which have the same distance from each other in the image.
pub fn zscale<T: Real>(numbers: Partial<'_, T>, contrast: f64, samples: usize) -> [T; 2] {
    let mut sample = sample(numbers, samples);
    sort(&mut sample);
    let sample: Vec<f64> = sample.into_iter().map(T::to_f64).collect();
    let (Some(&least), Some(&most)) = (sample.first(), sample.last()) else {
        return [T::NAN; 2];
    };
    let Some(slope) = with_wide_vectors(Slope { sample: &sample }) else {
        return [least, most].map(T::of);
    };
    let slope = if contrast > 0.0 { slope / contrast } else { slope };
    let centre = (sample.len() - 1) / 2;
    let median = 0.5 * (sample[centre] + sample[sample.len() / 2]);
    let low = median - (centre as f64 - 1.0) * slope;
    let high = median + (sample.len() - centre) as f64 * slope;
    [not_below(low, least), not_above(high, most)].map(T::of)
}

/// Up to so many of the numbers that are there. From one to the next, there is always the same count of them.
fn sample<T: Real>(numbers: Partial<'_, T>, most: usize) -> Vec<T> {
    let (count, _) = numbers.extremes();
    let step = (count / most.max(1)).max(1);
    let size = count.div_ceil(step).min(most);
    if count == numbers.len() {
        return (0..size).map(|i| numbers.numbers[i * step]).collect();
    }
    let mut found = Vec::with_capacity(size);
    let mut seen = 0;
    numbers.visit(|block, keep| {
        let is_there = |i: &usize| block[*i].is_finite() & (keep[*i] != 0);
        let count = (0..block.len()).filter(is_there).count();
        while found.len() < size && found.len() * step < seen + count {
            let place = found.len() * step - seen;
            found.extend((0..block.len()).filter(is_there).nth(place).map(|i| block[i]));
        }
        seen += count;
    });
    found
}

struct Slope<'a> {
    sample: &'a [f64],
}

impl Work for Slope<'_> {
    /// The slope of the line through the numbers in the middle, or None if too few of them are close to one.
    type Result = Option<f64>;

    #[inline(always)]
    fn run(self) -> Option<f64> {
        let count = self.sample.len();
        let least = ((count as f64 * 0.5) as usize).max(LEAST);
        let width = ((count as f64 * 0.01) as usize).max(1);
        // A weight is 1 for a number that counts, and 0 for the others and for what fills the last block.
        let (mut sample, mut weights) = (self.sample.to_vec(), vec![1.0; count]);
        sample.resize(count.next_multiple_of(LANES), 0.0);
        weights.resize(sample.len(), 0.0);
        let mut distances = vec![0.0; sample.len()];
        let (mut left, mut before) = (count, usize::MAX);
        let mut slope = 0.0;
        for _ in 0..PASSES {
            if left >= before || left < least {
                break;
            }
            before = left;
            let [sum, x, y, xx, xy] = sums(
                &sample,
                &weights,
                #[inline(always)]
                |x, y| [1.0, x, y, x * x, x * y],
            );
            let spread = sum * xx - x * x;
            slope = if spread == 0.0 {
                0.0
            } else {
                (sum * xy - x * y) / spread
            };
            let start = (y - slope * x) / sum;
            for (i, (distance, y)) in distances.iter_mut().zip(&sample).enumerate() {
                *distance = y - (slope * i as f64 + start);
            }
            let [mean] = sums(
                &distances,
                &weights,
                #[inline(always)]
                |_, distance| [distance / sum],
            );
            let [square] = sums(
                &distances,
                &weights,
                #[inline(always)]
                |_, distance| [(distance - mean) * (distance - mean) / sum],
            );
            let most = LIMIT * square.sqrt();
            // The neighbours of what is far away do not count either: `width` places with that one in the middle, or
            // one more before it than after it if there is none.
            let mut is_far = vec![0; count + 1];
            for i in 0..count {
                let far = weights[i] == 0.0 || distances[i] < -most || distances[i] > most;
                is_far[i + 1] = is_far[i] + usize::from(far);
            }
            left = 0;
            for (i, weight) in weights[..count].iter_mut().enumerate() {
                let end = i + width.div_ceil(2);
                let counts = is_far[end.saturating_sub(width)] == is_far[end.min(count)];
                *weight = f64::from(u8::from(counts));
                left += usize::from(counts);
            }
        }
        (left >= least).then_some(slope)
    }
}

/// The sums of what `f` makes of the places and numbers, each times its weight.
#[inline(always)]
fn sums<const N: usize>(numbers: &[f64], weights: &[f64], f: impl Fn(f64, f64) -> [f64; N]) -> [f64; N] {
    let mut sums = [[0.0; LANES]; N];
    let blocks = numbers
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(weights.as_chunks::<LANES>().0);
    for (block, (numbers, weights)) in blocks.enumerate() {
        for i in 0..LANES {
            let all = f((block * LANES + i) as f64, numbers[i]);
            for (sums, one) in sums.iter_mut().zip(all) {
                sums[i] += one * weights[i];
            }
        }
    }
    sums.map(|sums| sums.iter().sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_has_the_limits_of_its_ends() {
        let line: Vec<f32> = (0..1000).map(|i| (i * 7 % 1000) as f32 + 5.0).collect();
        assert_eq!(zscale(Partial::new(&line, None), 1.0, 1000), [6.5, 1004.0]);
        // With a contrast, the limits would be outside of what is there.
        assert_eq!(zscale(Partial::new(&line, None), 0.25, 1000), [5.0, 1004.0]);
        // A contrast of more than 1 makes the line less steep.
        assert_eq!(zscale(Partial::new(&line, None), 2.0, 1000), [255.5, 755.0]);
    }

    #[test]
    fn a_few_bright_numbers_do_not_change_the_limits() {
        let mut numbers: Vec<f64> = (0..100_000).map(|i| f64::from(i % 997 * 419 % 997)).collect();
        let without = zscale(Partial::new(&numbers, None), 1.5, 1000);
        for i in 0..2000 {
            numbers[i * 49 + 3] = 1e6 + i as f64;
        }
        let with = zscale(Partial::new(&numbers, None), 1.5, 1000);
        assert!(
            with.iter().zip(without).all(|(a, b)| (a - b).abs() < 25.0),
            "{with:?} {without:?}"
        );
    }

    #[test]
    fn missing_numbers_do_not_count() {
        let all: Vec<f32> = (0..10_000).map(|i| ((i * 7919) % 5000) as f32).collect();
        let (mut numbers, mut keep) = (Vec::<f32>::new(), Vec::new());
        for (i, &x) in all.iter().enumerate() {
            numbers.extend(&[x, f32::NAN, -1e9][..1 + i % 3]);
            keep.extend(&[1, 1, 0][..1 + i % 3]);
        }
        for samples in [1000, 77, 9_999, 10_000, 1_000_000] {
            assert_eq!(
                zscale(Partial::new(&numbers, Some(&keep)), 0.25, samples),
                zscale(Partial::new(&all, None), 0.25, samples)
            );
        }
    }

    #[test]
    fn few_numbers_have_their_own_limits() {
        let nothing = zscale(Partial::new(&[f32::NAN, 1.0], Some(&[1, 0])), 0.25, 1000);
        assert!(nothing.iter().all(|x| x.is_nan()));
        assert_eq!(zscale(Partial::new(&[3.0_f32], None), 0.25, 1000), [3.0, 3.0]);
        assert_eq!(
            zscale(Partial::new(&[9.0, 3.0, f64::NAN, 4.0], None), 0.25, 1000),
            [3.0, 9.0]
        );
        assert_eq!(zscale(Partial::new(&[7.0_f32; 500], None), 0.25, 1000), [7.0, 7.0]);
    }
}
