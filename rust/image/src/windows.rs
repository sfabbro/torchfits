//! Parts of images, also mirrored or turned by quarters, and blocks of pixels that become one.

use bolide_base::{Error, Result};
use bolide_pack::wide::{Work, with_wide_vectors};

use crate::each;
use crate::statistics::{PIECE, Partial, Real};

/// Where a window finds its pixels: that at row `i` and column `j` is number `first + i * by_row + j * by_column` of
/// the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub first: isize,
    pub by_row: isize,
    pub by_column: isize,
}

impl Window {
    /// Whether all pixels of this window, which has some, are in an image of so many.
    fn is_inside(&self, [rows, columns]: [usize; 2], count: usize) -> bool {
        let last = |by: isize, n: usize| by.checked_mul(isize::try_from(n - 1).ok()?);
        let Some((down, right)) = last(self.by_row, rows).zip(last(self.by_column, columns)) else {
            return false;
        };
        // All others are between the corners.
        [[0, 0], [down, 0], [0, right], [down, right]]
            .iter()
            .all(|[down, right]| {
                let corner = self.first.checked_add(*down).and_then(|n| n.checked_add(*right));
                corner.and_then(|n| usize::try_from(n).ok()).is_some_and(|n| n < count)
            })
    }

    /// The number of the pixel at this place, for a window that is inside of its image.
    #[inline(always)]
    fn at(&self, i: usize, j: usize) -> usize {
        (self.first + i as isize * self.by_row + j as isize * self.by_column) as usize
    }
}

/// Copies a window of each image to `out`, one after the other. The images follow each other as well, and `planes` of
/// them share a window. `size` has the rows and columns of a window. It is an error if one is not inside of its image.
///
/// # Panics
/// If the lengths do not fit together.
pub fn copy<T: Copy + Send + Sync>(
    images: &[T],
    windows: &[Window],
    planes: usize,
    size: [usize; 2],
    out: &mut [T],
) -> Result<()> {
    let [rows, columns] = size;
    let (count, area) = (windows.len() * planes, rows * columns);
    assert_eq!(out.len(), count * area);
    if out.is_empty() {
        return Ok(());
    }
    let pixels = images.len() / count;
    if !windows.iter().all(|window| window.is_inside(size, pixels)) {
        return Err(Error::Argument("a window has to be inside of its image".into()));
    }
    let at_once = (PIECE / columns).next_multiple_of(TILE);
    let mut parts = Vec::new();
    for ((n, image), out) in images.chunks_exact(pixels).enumerate().zip(out.chunks_exact_mut(area)) {
        for (part, out) in out.chunks_mut(at_once * columns).enumerate() {
            let mut window = windows[n / planes];
            window.first = window.at(part * at_once, 0) as isize;
            parts.push(Part {
                image,
                window,
                columns,
                out,
            });
        }
    }
    each(parts.into_iter(), with_wide_vectors);
    Ok(())
}

/// Rows and columns that turn around at once. They are close together in the caches then.
const TILE: usize = 8;

struct Part<'a, T> {
    image: &'a [T],
    window: Window,
    columns: usize,
    out: &'a mut [T],
}

impl<T: Copy> Work for Part<'_, T> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let Part {
            image,
            window,
            columns,
            out,
        } = self;
        match window.by_column {
            1 => {
                for (i, out) in out.chunks_exact_mut(columns).enumerate() {
                    out.copy_from_slice(&image[window.at(i, 0)..][..columns]);
                }
            }
            -1 => {
                for (i, out) in out.chunks_exact_mut(columns).enumerate() {
                    let row = &image[window.at(i, columns - 1)..][..columns];
                    for (out, x) in out.iter_mut().zip(row.iter().rev()) {
                        *out = *x;
                    }
                }
            }
            _ => {
                for (block, out) in out.chunks_mut(TILE * columns).enumerate() {
                    let rows = out.len() / columns;
                    for j in 0..columns {
                        for i in 0..rows {
                            out[i * columns + j] = image[window.at(block * TILE + i, j)];
                        }
                    }
                }
            }
        }
    }
}

/// Sums up blocks of so many rows and columns. The images follow each other, each row has `width` numbers, and all of
/// it is a whole number of blocks. The sums are computed in 64 bits, and `counts` gets how many numbers of the block
/// are there.
///
/// # Panics
/// If the lengths do not fit together.
pub fn sum_blocks<T: Real>(numbers: Partial<'_, T>, width: usize, block: [usize; 2], sums: &mut [T], counts: &mut [T]) {
    let [rows, columns] = block;
    let row = width / columns;
    assert!(sums.len() * rows * columns == numbers.len() && sums.len() == counts.len());
    if sums.is_empty() {
        return;
    }
    let at_once = (PIECE / (width * rows)).max(1);
    let parts = sums.chunks_mut(at_once * row).zip(counts.chunks_mut(at_once * row));
    let numbers = numbers.parts(at_once * rows * width);
    each(parts.zip(numbers), |((sums, counts), numbers)| {
        with_wide_vectors(Blocks {
            numbers,
            width,
            block,
            sums,
            counts,
        });
    });
}

struct Blocks<'a, T> {
    numbers: Partial<'a, T>,
    width: usize,
    block: [usize; 2],
    sums: &'a mut [T],
    counts: &'a mut [T],
}

impl<T: Real> Work for Blocks<'_, T> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let [rows, columns] = self.block;
        let row = self.width / columns;
        let (mut row_sums, mut row_counts) = (vec![0.0; row], vec![0; row]);
        let out = self.sums.chunks_exact_mut(row).zip(self.counts.chunks_exact_mut(row));
        for ((sums, counts), numbers) in out.zip(self.numbers.parts(rows * self.width)) {
            row_sums.fill(0.0);
            row_counts.fill(0);
            for numbers in numbers.parts(self.width) {
                // The compiler knows some common sizes, and finds vectors for them.
                match columns {
                    2 => add_row::<T, 2>(numbers, columns, &mut row_sums, &mut row_counts),
                    3 => add_row::<T, 3>(numbers, columns, &mut row_sums, &mut row_counts),
                    4 => add_row::<T, 4>(numbers, columns, &mut row_sums, &mut row_counts),
                    8 => add_row::<T, 8>(numbers, columns, &mut row_sums, &mut row_counts),
                    _ => add_row::<T, 0>(numbers, columns, &mut row_sums, &mut row_counts),
                }
            }
            for (sum, &all) in sums.iter_mut().zip(&row_sums) {
                *sum = T::of(all);
            }
            for (count, &all) in counts.iter_mut().zip(&row_counts) {
                *count = T::of(f64::from(all));
            }
        }
    }
}

/// Adds so many `columns` to each sum. `N` is the same, or 0.
#[inline(always)]
fn add_row<T: Real, const N: usize>(numbers: Partial<'_, T>, columns: usize, sums: &mut [f64], counts: &mut [u32]) {
    let columns = if N == 0 { columns } else { N };
    let Partial { numbers, keep } = numbers;
    for (n, (sum, count)) in sums.iter_mut().zip(counts).enumerate() {
        let block = n * columns..(n + 1) * columns;
        let numbers = &numbers[block.clone()];
        let keep = keep.map(|keep| &keep[block]);
        for i in 0..columns {
            let is_there = numbers[i].is_finite() & keep.is_none_or(|keep| keep[i] != 0);
            *sum += if is_there { numbers[i].to_f64() } else { 0.0 };
            *count += u32::from(is_there);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window whose pixel at row `i` and column `j` is the one of the image at `[row, column]`.
    fn window(width: usize, at: impl Fn(isize, isize) -> [isize; 2]) -> Window {
        let number = |i, j| at(i, j)[0] * width as isize + at(i, j)[1];
        let first = number(0, 0);
        Window {
            first,
            by_row: number(1, 0) - first,
            by_column: number(0, 1) - first,
        }
    }

    #[test]
    fn windows_have_the_pixels_that_they_should() {
        const SIDE: usize = 150;
        let images: Vec<u32> = (0..4 * SIDE as u32 * SIDE as u32).collect();
        let last = SIDE as isize - 1;
        type At = fn(isize, isize, isize) -> [isize; 2];
        let all: [At; 8] = [
            |i, j, _| [i, j],
            |i, j, last| [j, last - i],
            |i, j, last| [last - i, last - j],
            |i, j, last| [last - j, i],
            |i, j, last| [i, last - j],
            |i, j, _| [j, i],
            |i, j, last| [last - i, j],
            |i, j, last| [last - j, last - i],
        ];
        for at in all {
            // The second one takes less of its image.
            for size in [[SIDE, SIDE], [70, 101], [1, 3]] {
                let whole = window(SIDE, |i, j| at(i, j, last));
                let part = Window {
                    first: whole.at(2.min(SIDE - size[0]), 0) as isize,
                    ..whole
                };
                let mut out = vec![0; 4 * size[0] * size[1]];
                copy(&images, &[whole, part], 2, size, &mut out).unwrap();
                for (n, out) in out.chunks(size[0] * size[1]).enumerate() {
                    let start = if n < 2 { 0 } else { 2.min(SIDE - size[0]) };
                    for (place, &x) in out.iter().enumerate() {
                        let [row, column] = at((place / size[1] + start) as isize, (place % size[1]) as isize, last);
                        let expected = n * SIDE * SIDE + row as usize * SIDE + column as usize;
                        assert_eq!(x as usize, expected, "{size:?} {n} {place}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_window_outside_of_its_image_is_an_error() {
        let image = [0_u8; 12];
        let copy = |first, by_row, by_column| {
            copy(
                &image,
                &[Window {
                    first,
                    by_row,
                    by_column,
                }],
                1,
                [3, 4],
                &mut [0; 12],
            )
            .is_ok()
        };
        assert!(copy(0, 4, 1) && copy(11, -4, -1));
        assert!(!copy(1, 4, 1) && !copy(-1, 4, 1) && !copy(10, -4, -1) && !copy(0, 5, 1));
        assert!(!copy(0, isize::MAX, 1) && !copy(isize::MAX, 1, 1) && !copy(0, 4, isize::MIN));
    }

    #[test]
    fn blocks_add_up_what_is_there() {
        for (block, [height, width]) in [
            ([2, 2], [6, 1000]),
            ([3, 5], [9, 35]),
            ([1, 8], [2, 16]),
            ([4, 1], [8, 7]),
        ] {
            let mut numbers: Vec<f32> = (0..2 * height * width).map(|i| (i as f32 * 0.37).sin()).collect();
            numbers[3] = f32::NAN;
            let mut keep = vec![1; numbers.len()];
            keep[17] = 0;
            let n = numbers.len() / (block[0] * block[1]);
            for keep in [None, Some(&keep[..])] {
                let (mut sums, mut counts) = (vec![0.0; n], vec![0.0; n]);
                sum_blocks(Partial::new(&numbers, keep), width, block, &mut sums, &mut counts);
                let mut expected = vec![(0.0, 0.0); n];
                for (i, &x) in numbers.iter().enumerate() {
                    if x.is_finite() && keep.is_none_or(|keep| keep[i] != 0) {
                        let place = i / width / block[0] * (width / block[1]) + i % width / block[1];
                        expected[place].0 += f64::from(x);
                        expected[place].1 += 1.0;
                    }
                }
                for (i, (sum, count)) in expected.into_iter().enumerate() {
                    assert_eq!((sums[i], counts[i]), (sum as f32, count), "{block:?} {i}");
                }
            }
        }
    }
}
