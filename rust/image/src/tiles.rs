//! The brightness of the sky in each part of an image, as SExtractor finds it: tiles that cover the image, and in each
//! of them the median of what is not a star.

use std::convert::Infallible;

use bolide_base::pool;

use crate::statistics::{Number, Partial, Real, clipped_median};

/// Tiles next to each other that cover an image, and which of their pixels one looks at.
#[derive(Clone, Copy, Debug)]
pub struct Tiles<'a> {
    /// The rows of the image where the tiles begin, and the end of the last ones.
    pub rows: &'a [usize],
    /// The same for the columns.
    pub columns: &'a [usize],
    /// Row and column in a tile of each pixel that counts. A tile can be too small for some of them. None stands for
    /// all pixels.
    pub places: Option<&'a [(usize, usize)]>,
}

/// How the median of a tile is found (see [`clipped_median`]).
#[derive(Clone, Copy, Debug)]
pub struct Clip {
    pub limit: f64,
    pub passes: usize,
    /// With fewer pixels in all of a tile, it has no median. If one looks at a part of them, that part says how many
    /// there are.
    pub least: usize,
}

impl Tiles<'_> {
    /// How many tiles there are.
    pub fn count(&self) -> usize {
        self.rows.len().saturating_sub(1) * self.columns.len().saturating_sub(1)
    }

    /// The median of each tile, for one row of tiles after the other. It is NaN if there are too few pixels.
    ///
    /// # Panics
    /// If the tiles are not in the image, which has rows of this `width`, or if there is not one place for each answer.
    pub fn medians<T: Number, R: Real>(&self, image: Partial<'_, T>, width: usize, clip: Clip, medians: &mut [R]) {
        assert_eq!(medians.len(), self.count());
        let columns = self.columns.len().saturating_sub(1).max(1);
        let work = medians.chunks_mut(columns).enumerate().collect();
        let done = pool::run_each(work, usize::MAX, |(row, medians)| {
            let mut found = Vec::new();
            for (column, median) in medians.iter_mut().enumerate() {
                found.clear();
                let looked_at = self.collect(image, width, [row, column], &mut found);
                let size = self.size([row, column]);
                let has_enough = times(found.len(), size) >= times(clip.least, looked_at);
                *median = if has_enough {
                    clipped_median(&mut found, clip.limit, clip.passes)
                } else {
                    R::NAN
                };
            }
            Ok::<_, Infallible>(())
        });
        let Ok(()) = done;
    }

    /// The median of all tiles together.
    ///
    /// # Panics
    /// If the tiles are not in the image, which has rows of this `width`.
    pub fn median_of_all<T: Number, R: Real>(&self, image: Partial<'_, T>, width: usize, clip: Clip) -> R {
        let mut found = Vec::new();
        for row in 1..self.rows.len() {
            for column in 1..self.columns.len() {
                self.collect(image, width, [row - 1, column - 1], &mut found);
            }
        }
        clipped_median(&mut found, clip.limit, clip.passes)
    }

    fn size(&self, [row, column]: [usize; 2]) -> usize {
        (self.rows[row + 1] - self.rows[row]) * (self.columns[column + 1] - self.columns[column])
    }

    /// Adds the pixels of a tile that are there, and says at how many places it has looked for them.
    fn collect<T: Number, R: Real>(
        &self,
        image: Partial<'_, T>,
        width: usize,
        [row, column]: [usize; 2],
        found: &mut Vec<R>,
    ) -> usize {
        let (rows, columns) = (
            self.rows[row]..self.rows[row + 1],
            self.columns[column]..self.columns[column + 1],
        );
        assert!(columns.end <= width);
        if let Some(places) = self.places {
            let has = |&&(row, column): &&(usize, usize)| row < rows.len() && column < columns.len();
            let mut count = 0;
            for &(row, column) in places.iter().filter(has) {
                count += 1;
                let pixel = image.get((rows.start + row) * width + columns.start + column);
                found.extend(pixel.map(R::of_number));
            }
            return count;
        }
        for row in rows.clone() {
            let part = image.part(row * width + columns.start..row * width + columns.end);
            found.extend((0..part.len()).filter_map(|i| part.get(i)).map(R::of_number));
        }
        rows.len() * columns.len()
    }
}

/// A product that has room for all of its digits.
fn times(a: usize, b: usize) -> u128 {
    a as u128 * b as u128
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image that gets brighter from the left to the right, with stars.
    fn image() -> (Vec<i16>, usize) {
        let width = 90;
        let pixel =
            |i: usize| (i % width) as i16 / 30 * 100 + (i * 7 % 5) as i16 + if i.is_multiple_of(41) { 9000 } else { 0 };
        ((0..60 * width).map(pixel).collect(), width)
    }

    const CLIP: Clip = Clip {
        limit: 3.0,
        passes: 5,
        least: 4,
    };

    #[test]
    fn each_tile_has_its_sky() {
        let (image, width) = image();
        let mut keep = vec![1; image.len()];
        // One tile has three pixels left, and another one four.
        for row in 0..20 {
            keep[row * width..][..60].fill(0);
        }
        keep[..3].fill(1);
        keep[30..34].fill(1);
        let places: Vec<_> = (0..600).step_by(3).map(|i| (i / 30, i % 30)).collect();
        for places in [None, Some(&places[..])] {
            let tiles = Tiles {
                rows: &[0, 20, 40, 60],
                columns: &[0, 30, 60, 90],
                places,
            };
            let mut medians = [0.0_f32; 9];
            tiles.medians(Partial::new(&image, Some(&keep)), width, CLIP, &mut medians);
            assert!(medians[0].is_nan());
            // Of the four, one looks at two if it looks at every third pixel. They stand for six.
            assert!((100.0..105.0).contains(&medians[1]), "{medians:?}");
            for (i, median) in medians.iter().enumerate().skip(2) {
                assert_eq!(*median, 100.0 * (i % 3) as f32 + 2.0, "{medians:?}");
            }
            let all: f32 = tiles.median_of_all(Partial::new(&image, Some(&keep)), width, CLIP);
            assert!((100.0..105.0).contains(&all), "{all}");
        }
    }

    #[test]
    fn tiles_can_have_several_sizes() {
        let image: Vec<f64> = (0..35).map(f64::from).collect();
        let places = [(0, 0), (1, 1), (0, 2), (2, 0), (2, 2)];
        let tiles = Tiles {
            rows: &[0, 3, 5],
            columns: &[0, 3, 5, 7],
            places: Some(&places),
        };
        let mut medians = [0.0_f64; 6];
        let clip = Clip {
            limit: 3.0,
            passes: 0,
            least: 1,
        };
        tiles.medians(Partial::new(&image, None), 7, clip, &mut medians);
        // The smaller ones do not have the places in the third row or column.
        assert_eq!(medians, [8.0, 11.0, 13.0, 23.0, 28.0, 30.0]);
        for least in [10, 1 << 62, usize::MAX] {
            tiles.medians(Partial::new(&image, None), 7, Clip { least, ..clip }, &mut medians);
            assert!(medians.iter().all(|median| median.is_nan()), "{least}: {medians:?}");
        }
    }
}
