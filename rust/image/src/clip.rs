//! Outliers, and what is there without them.

use bolide_pack::wide::{Work, with_widest_vectors};

use crate::pixels::map;
use crate::statistics::{Number, Partial, Real};
use crate::{PIECE, each};

/// Take out all numbers that are more than `limit` standard deviations away from the mean, and again with those that
/// are left, until nothing changes or so many passes are over. Only finite numbers that are to `keep` count. These are
/// the ones where that is not 0, and afterwards it is 1 for those that are left. The answer is their mean, or 0 if
/// there are none. If the deviation is too large for 64 bits, all of them stay.
///
/// # Panics
/// If the lengths differ.
pub fn by_deviation<T: Real>(numbers: &[T], keep: &mut [u8], limit: f64, passes: usize) -> f64 {
    assert_eq!(numbers.len(), keep.len());
    let all = [f64::MIN, f64::MAX];
    // The squares are those of the distances from a number close to the mean, because otherwise digits get lost.
    let mut mean = look(numbers, keep, all, 0.0).mean(0.0);
    let mut sums = look(numbers, keep, all, mean);
    for _ in 0..passes {
        let most = limit * sums.deviation();
        if !most.is_finite() {
            break;
        }
        mean = sums.mean(mean);
        sums = look(numbers, keep, [mean - most, mean + most], mean);
        if !sums.has_changed {
            break;
        }
    }
    sums.mean(mean)
}

/// What one look at the numbers that are kept finds.
#[derive(Clone, Copy, Default)]
struct Sums {
    has_changed: bool,
    count: usize,
    distances: f64,
    squares: f64,
}

impl Sums {
    /// `from` is where the distances begin.
    fn mean(&self, from: f64) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            from + self.distances / self.count as f64
        }
    }

    fn deviation(&self) -> f64 {
        let count = self.count.max(1) as f64;
        let distance = self.distances / count;
        (self.squares / count - distance * distance).max(0.0).sqrt()
    }
}

/// Keep only what is within these limits, and sum up the rest.
fn look<T: Number>(numbers: &[T], keep: &mut [u8], limits: [f64; 2], from: f64) -> Sums {
    let mut sums = vec![Sums::default(); numbers.len().div_ceil(PIECE)];
    let parts = numbers.chunks(PIECE).zip(keep.chunks_mut(PIECE));
    each(sums.iter_mut().zip(parts), |(sums, (numbers, keep))| {
        *sums = with_widest_vectors(Look {
            numbers,
            keep,
            limits,
            from,
        });
    });
    // One after the other, so that the answer does not depend on the threads.
    sums.iter().fold(Sums::default(), |all, sums| Sums {
        has_changed: all.has_changed | sums.has_changed,
        count: all.count + sums.count,
        distances: all.distances + sums.distances,
        squares: all.squares + sums.squares,
    })
}

struct Look<'a, T> {
    numbers: &'a [T],
    keep: &'a mut [u8],
    limits: [f64; 2],
    from: f64,
}

impl<T: Number> Work for Look<'_, T> {
    type Result = Sums;

    #[inline(always)]
    fn run(self) -> Sums {
        // Several at a time, for the vector units of the processor.
        const LANES: usize = 16;
        let [least, most] = self.limits;
        let (mut count, mut distances, mut squares) = ([0_u64; LANES], [0.0; LANES], [0.0; LANES]);
        let mut changed = false;
        let mut look = |lane: usize, x: T, keep: &mut u8| {
            let x = x.to_f64();
            let stays = (*keep != 0) & (x >= least) & (x <= most);
            changed |= stays != (*keep != 0);
            *keep = u8::from(stays);
            let distance = if stays { x - self.from } else { 0.0 };
            count[lane] += u64::from(stays);
            distances[lane] += distance;
            squares[lane] += distance * distance;
        };
        let (blocks, rest) = self.numbers.as_chunks::<LANES>();
        let (kept_blocks, kept_rest) = self.keep.as_chunks_mut::<LANES>();
        for (block, keep) in blocks.iter().zip(kept_blocks) {
            for lane in 0..LANES {
                look(lane, block[lane], &mut keep[lane]);
            }
        }
        for (lane, (&x, keep)) in rest.iter().zip(kept_rest).enumerate() {
            look(lane, x, keep);
        }
        Sums {
            has_changed: changed,
            count: count.iter().sum::<u64>() as usize,
            distances: distances.iter().sum(),
            squares: squares.iter().sum(),
        }
    }
}

/// The numbers that are to `keep`, where that is not 0, and `fill` in place of the others.
///
/// # Panics
/// If the lengths differ.
pub fn or_else<T: Number>(numbers: &[T], keep: &[u8], fill: T, out: &mut [T]) {
    map(
        Partial::new(numbers, Some(keep)),
        out,
        #[inline(always)]
        move |x, is_there| if is_there { x } else { fill },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outliers_go_and_the_mean_of_the_rest_stays() {
        // Alternating around 1000, with outliers of several sizes: each pass finds some more.
        let mut numbers: Vec<f64> = (0..200_000).map(|i| 1000.0 + f64::from(i % 5 - 2)).collect();
        let bad = [(7, 1e9), (70_000, -1e5), (199_999, 1100.0), (5, 1010.0)];
        for (i, x) in bad {
            numbers[i] = x;
        }
        numbers[9] = f64::NAN;
        let mut keep: Vec<u8> = numbers.iter().map(|x| u8::from(!x.is_nan())).collect();
        keep[11] = 0;
        let mean = by_deviation(&numbers, &mut keep, 3.0, 9);
        let left: Vec<f64> = numbers
            .iter()
            .zip(&keep)
            .filter(|(_, keep)| **keep != 0)
            .map(|(x, _)| *x)
            .collect();
        assert_eq!(left.len(), numbers.len() - bad.len() - 2);
        assert!((mean - left.iter().sum::<f64>() / left.len() as f64).abs() < 1e-9);

        let mut out = vec![0.0; numbers.len()];
        or_else(&numbers, &keep, mean, &mut out);
        assert!(out[5] == mean && out[11] == mean && out[12] == numbers[12]);
        // One pass is not enough, and none takes nothing out.
        let mut keep: Vec<u8> = numbers.iter().map(|x| u8::from(!x.is_nan())).collect();
        by_deviation(&numbers, &mut keep, 3.0, 0);
        assert_eq!(keep.iter().filter(|keep| **keep != 0).count(), numbers.len() - 1);
        by_deviation(&numbers, &mut keep, 3.0, 1);
        assert_eq!(keep.iter().filter(|keep| **keep != 0).count(), numbers.len() - 2);
    }

    #[test]
    fn what_is_not_finite_goes_and_the_rest_stays() {
        let numbers = [1.0_f32, 2.0, 3.0, f32::INFINITY, f32::NAN, f32::NEG_INFINITY];
        for passes in [0, 5] {
            let mut keep = [1; 6];
            assert_eq!(by_deviation(&numbers, &mut keep, 3.0, passes), 2.0);
            assert_eq!(keep, [1, 1, 1, 0, 0, 0]);
        }
        // Without a limit nothing goes, whatever the deviation is.
        let mut keep = [1; 3];
        assert_eq!(by_deviation(&[5.0_f64; 3], &mut keep, f64::INFINITY, 5), 5.0);
        by_deviation(&[1e200_f64, 2e200, 3e200], &mut keep, 3.0, 5);
        assert_eq!(keep, [1; 3]);
    }

    #[test]
    fn nothing_is_left_of_nothing() {
        assert_eq!(by_deviation::<f32>(&[], &mut [], 3.0, 5), 0.0);
        let mut keep = [0; 3];
        assert_eq!(by_deviation(&[1.0_f32, 2.0, f32::NAN], &mut keep, 3.0, 5), 0.0);
        assert_eq!(keep, [0; 3]);
    }
}
