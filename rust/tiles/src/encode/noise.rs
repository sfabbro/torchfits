//! How much noise a tile has, as CFITSIO estimates it: from differences between pixels of a row that lie 2, 4 and 8
//! apart. The median of a row stands for the row, and the median of the rows for the tile.

use std::cmp::Ordering;

use bolide_pack::wide::{Work, with_wide_vectors};

/// Pixels that a row needs for one difference of each kind.
const SPAN: usize = 9;

/// A type of pixels.
pub trait Pixel: Copy + PartialOrd {
    type Difference: Copy + PartialOrd + Default;
    /// The absolute differences of second, third and fifth order, from every other one of 9 pixels.
    fn differences(pixels: [Self; 5]) -> [Self::Difference; 3];
    fn wide(difference: Self::Difference) -> f64;
    fn narrow(difference: f64) -> Self::Difference;
}

macro_rules! pixel {
    ($pixel:ty, $difference:ty) => {
        impl Pixel for $pixel {
            type Difference = $difference;

            #[inline(always)]
            fn differences(pixels: [Self; 5]) -> [$difference; 3] {
                let [a, b, c, d, e] = pixels.map(<$difference>::from);
                let [two, four, six] = [2 as $difference, 4 as $difference, 6 as $difference];
                [
                    (c - d).abs(),
                    (two * c - b - d).abs(),
                    (six * c - four * b - four * d + a + e).abs(),
                ]
            }

            #[inline(always)]
            fn wide(difference: $difference) -> f64 {
                difference as f64
            }

            #[inline(always)]
            fn narrow(difference: f64) -> $difference {
                difference as $difference
            }
        }
    };
}
pixel!(f32, f32);
pixel!(f64, f64);
// The differences of integers are integers of at most 36 bits, which this holds as they are.
pixel!(i32, f64);

/// The smallest of the three estimates, where those of second and fifth order count only when they are not 0. Pixels
/// that are `missing` are left out.
pub fn estimate<T: Pixel>(pixels: &[T], columns: usize, missing: Option<fn(T) -> bool>) -> f64 {
    // Rows that are too short are one row together.
    let columns = if columns < SPAN { pixels.len() } else { columns };
    let medians = with_wide_vectors(Medians {
        pixels,
        columns,
        missing,
    });
    let [second, third, fifth] = medians;
    let (second, third, fifth) = (1.0483579 * second, 0.6052697 * third, 0.1772048 * fifth);
    let least = if second != 0.0 && second < third { second } else { third };
    if fifth != 0.0 && fifth < least { fifth } else { least }
}

/// The medians of the differences.
struct Medians<'a, T> {
    pixels: &'a [T],
    columns: usize,
    missing: Option<fn(T) -> bool>,
}

impl<T: Pixel> Work for Medians<'_, T> {
    type Result = [f64; 3];

    #[inline(always)]
    fn run(self) -> [f64; 3] {
        let [mut seconds, mut thirds, mut fifths] = [(); 3].map(|()| vec![T::Difference::default(); self.columns]);
        // The differences of second order as CFITSIO leaves them behind, but the first `unsearched` ones are still in
        // the order in which they were before its search for their median, which only repeats when a row needs it.
        let (mut left_behind, mut unsearched) = (seconds.clone(), 0);
        let (mut good, mut room, mut has_nans) = (Vec::new(), Vec::new(), false);
        let mut medians = [(); 3].map(|()| Vec::new());
        for mut row in self.pixels.chunks(self.columns) {
            if let Some(is_missing) = self.missing {
                good.clear();
                good.extend(row.iter().filter(|&&pixel| !is_missing(pixel)));
                row = &good;
            }
            let count = (row.len() + 1).saturating_sub(SPAN);
            if count == 0 {
                continue;
            }
            // The compiler has to see that all slices are equally long, or it does not use vectors.
            let at = |offset: usize| &row[offset..][..count];
            let (a, c, d, e, f, g, i) = (at(0), at(2), at(3), at(4), at(5), at(6), at(8));
            let (seconds, thirds, fifths) = (&mut seconds[..count], &mut thirds[..count], &mut fifths[..count]);
            let (mut nans, mut equals) = (0, 0);
            for k in 0..count {
                [seconds[k], thirds[k], fifths[k]] = T::differences([a[k], c[k], e[k], g[k], i[k]]);
                // When another difference is NaN, this one is too.
                nans |= u32::from(T::wide(fifths[k]).is_nan());
                equals |= u32::from((e[k] == f[k]) & (f[k] == g[k]));
            }
            // Where the background is constant, there is nothing to learn about the noise.
            let (mut n_seconds, mut n) = (count, count);
            if equals != 0 {
                (n_seconds, n) = (0, 0);
                for k in 0..count {
                    let is_equal = (e[k] == f[k]) & (f[k] == g[k]);
                    seconds[n_seconds] = seconds[k];
                    n_seconds += usize::from(!is_equal);
                    (thirds[n], fifths[n]) = (thirds[k], fifths[k]);
                    n += usize::from(!(is_equal & (c[k] == d[k]) & (d[k] == e[k])));
                }
            }
            if n == 0 {
                continue;
            }
            // With NaNs, the median depends on the order of the numbers.
            has_nans |= nans != 0;
            let mut find = |list: &mut [T::Difference]| {
                T::wide(if has_nans {
                    median_in_steps(list)
                } else {
                    median::<T>(list, &mut room)
                })
            };
            // CFITSIO takes the median of `n` differences of second order too, although there can be fewer of them.
            // The others are what its search for a median left behind in the rows before.
            if unsearched > 0 && n_seconds < unsearched.max(n) {
                median_in_steps(&mut left_behind[..unsearched]);
                unsearched = 0;
            }
            left_behind[..n_seconds].copy_from_slice(&seconds[..n_seconds]);
            if n_seconds.min(2) == n.min(2) {
                medians[0].push(find(&mut left_behind[..n]));
                unsearched = if has_nans { 0 } else { n };
            }
            medians[1].push(find(&mut thirds[..n]));
            medians[2].push(find(&mut fifths[..n]));
        }
        medians.map(median_of_rows)
    }
}

/// The number in the middle, or the lower one of two. None of them is NaN.
#[inline(always)]
fn median<T: Pixel>(numbers: &[T::Difference], room: &mut Vec<T::Difference>) -> T::Difference {
    const SAMPLE: usize = 32;
    let order = |a: &T::Difference, b: &T::Difference| a.partial_cmp(b).unwrap_or(Ordering::Equal);
    let middle = (numbers.len() - 1) / 2;
    room.clear();
    // `low <= median < high`, and how many numbers are less than each of these two.
    let (mut low, mut high, mut below, mut until) = (numbers[0], numbers[0], 0, 0);
    if (16 * SAMPLE..1 << 32).contains(&numbers.len()) {
        let mut sample: [_; SAMPLE] = std::array::from_fn(|i| numbers[i * numbers.len() / SAMPLE]);
        sample.sort_unstable_by(order);
        (low, high) = (sample[SAMPLE / 4], sample[SAMPLE * 3 / 4]);
        [below, until] = count_below(numbers, [low, high]);
    }
    if !(below..until).contains(&middle) {
        room.extend_from_slice(numbers);
        return *room.select_nth_unstable_by(middle, order).1;
    }
    // Counting runs on vectors, so it pays to do it a few times, until few numbers are left between the two.
    let few = 64.max(numbers.len() / 64);
    for _ in 0..4 {
        let before = until - below;
        if before <= few {
            break;
        }
        let margin = before as f64 / 16.0 + 2.0 * (before as f64).sqrt();
        let step = (T::wide(high) - T::wide(low)) / before as f64;
        let limits = [-margin, margin].map(|more| T::narrow(T::wide(low) + ((middle - below) as f64 + more) * step));
        for (limit, count) in limits.into_iter().zip(count_below(numbers, limits)) {
            if limit > low && limit < high {
                if count <= middle {
                    (low, below) = (limit, count);
                } else {
                    (high, until) = (limit, count);
                }
            }
        }
        if until - below == before {
            break;
        }
    }
    if until - below > few {
        // Many numbers are equal, as in images of integers. The lowest one that is left may be the right one.
        let lower = |a, b| if (b >= low) & (b < a) { b } else { a };
        let (mut least, (groups, rest)) = ([high; 16], numbers.as_chunks::<16>());
        for group in groups {
            least = std::array::from_fn(|i| lower(least[i], group[i]));
        }
        let least = least
            .iter()
            .chain(rest)
            .fold(high, |least, &number| lower(least, number));
        let equal: u32 = numbers.iter().map(|&number| u32::from(number == least)).sum();
        if middle < below + equal as usize {
            return least;
        }
    }
    let is_between = |number| (number >= low) & (number < high);
    room.resize(until - below + 1, low);
    let mut n = 0;
    for group in numbers.chunks(8) {
        if group.iter().fold(false, |any, &number| any | is_between(number)) {
            for &number in group {
                room[n] = number;
                n += usize::from(is_between(number));
            }
        }
    }
    *room[..n].select_nth_unstable_by(middle - below, order).1
}

/// How many numbers are less than each of the limits.
#[inline(always)]
fn count_below<T: Copy + PartialOrd>(numbers: &[T], limits: [T; 2]) -> [usize; 2] {
    let mut counts = [0_u32; 2];
    for &number in numbers {
        counts[0] += u32::from(number < limits[0]);
        counts[1] += u32::from(number < limits[1]);
    }
    counts.map(|count| count as usize)
}

/// The same, but it leaves the numbers in the order in which CFITSIO leaves them, and does the same with NaN.
fn median_in_steps<T: Copy + PartialOrd>(numbers: &mut [T]) -> T {
    let middle = (numbers.len() - 1) / 2;
    let (mut low, mut high) = (0, numbers.len() - 1);
    while high > low + 1 {
        // The pivot is the median of three. It goes to `low`, and the smallest one goes next to it.
        let center = (low + high) / 2;
        for (a, b) in [(center, high), (low, high), (center, low)] {
            if numbers[a] > numbers[b] {
                numbers.swap(a, b);
            }
        }
        numbers.swap(center, low + 1);
        let pivot = numbers[low];
        let (mut up, mut down) = (low + 1, high);
        loop {
            up += 1;
            while pivot > numbers[up] {
                up += 1;
            }
            down -= 1;
            while numbers[down] > pivot {
                down -= 1;
            }
            if down < up {
                break;
            }
            numbers.swap(up, down);
        }
        numbers.swap(low, down);
        if down <= middle {
            low = up;
        }
        if down >= middle {
            high = down - 1;
        }
    }
    if high > low && numbers[low] > numbers[high] {
        numbers.swap(low, high);
    }
    numbers[middle]
}

/// The number in the middle, or the mean of two.
fn median_of_rows(mut medians: Vec<f64>) -> f64 {
    medians.sort_unstable_by(f64::total_cmp);
    match medians[..] {
        [] => 0.0,
        [one] => one,
        _ => (medians[(medians.len() - 1) / 2] + medians[medians.len() / 2]) / 2.0,
    }
}
