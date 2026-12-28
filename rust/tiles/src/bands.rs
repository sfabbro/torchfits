//! Whole rows of a compressed image that were wanted often, as the numbers that somebody wants.
//!
//! Whoever reads many small parts of such an image, one after the other, loses time with each of them: its tiles have
//! to be found, and some of each tile has to be decoded. So an image keeps bands of whole rows in memory, but only
//! those of which somebody has wanted as many pixels as they have. All these requests together have lost about as much
//! time as it takes to decode the band. So whatever comes later, nobody needs much more than twice the time of the best
//! choice.
//!
//! The limit for everything that was [unpacked](recent) holds for them too. When there is no room, a new band only
//! takes the place of what nobody has used since somebody wanted its first pixels. Otherwise an image that is larger
//! than the limit would lose each band before it has paid off.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use bolide_base::Array;
use bolide_base::recent::{self, Recent};

use crate::Result;
use crate::disk::in_parallel;
use crate::layout::Grid;
use crate::numbers::Type;
use crate::plan::{Job, Place};

/// A band has up to so many pixels, or one row of tiles if that has more. With numbers of four bytes it fills a large
/// page then, and the processor finds all rows of a cutout with one look at its tables.
const PIXELS: usize = 1 << 19;
/// Only requests count that are so many times narrower than the image. Whoever wants most of each tile gains little.
const NARROW: usize = 4;
/// A row of a cutout takes about as long as so many pixels, however short it is.
const LEAST: usize = 64;
/// Another thread is only worth its start when there are so many more bytes to copy. It copies so many at once.
const PART: usize = 1 << 20;

/// The bands of an image.
pub struct Bands {
    kept: Recent<(Type, usize), Arc<Array>>,
    all: Vec<Band>,
    /// The pixels in a row of the image.
    width: usize,
}

/// What an image knows about a band, whether or not it is in memory.
struct Band {
    /// Its rows, as a [`Place`] counts them.
    rows: Range<usize>,
    /// So many of its pixels were wanted while it was not there, and since [when](recent::now).
    wanted: AtomicUsize,
    since: AtomicU64,
}

impl Band {
    /// Somebody wants so many pixels, but the band is not there. If it is time to make it, this says since when
    /// somebody has wanted it, and counts from the start again.
    fn is_due(&self, wanted: usize, pixels: usize) -> Option<u64> {
        let before = self.wanted.fetch_add(wanted, Relaxed);
        if before == 0 {
            self.since.store(recent::now(), Relaxed);
        }
        // Of several threads, only one gets here.
        (before < pixels && before + wanted >= pixels).then(|| {
            self.wanted.store(0, Relaxed);
            self.since.load(Relaxed)
        })
    }
}

impl Bands {
    /// Without any band when tiles reach over several planes: all of these would have to be decoded for each one.
    pub fn new(grid: &Grid) -> Bands {
        let band = |rows| Band {
            rows,
            wanted: AtomicUsize::new(0),
            since: AtomicU64::new(0),
        };
        Bands {
            kept: Recent::default(),
            all: grid.bands(PIXELS).into_iter().map(band).collect(),
            width: grid.width,
        }
    }

    /// Whether requests with rows of so many pixels count in an image of this width.
    pub fn are_for(width: usize, of: usize) -> bool {
        width.saturating_mul(NARROW) <= of
    }

    /// The bands that have rows of a place, and which these are.
    fn parts(&self, place: Place) -> impl Iterator<Item = (usize, Range<usize>)> {
        let (start, end) = (place.y, place.y + place.rows);
        let first = self.all.partition_point(|band| band.rows.end <= start);
        let bands = self.all[first..].iter().take_while(move |band| band.rows.start < end);
        bands
            .enumerate()
            .map(move |(i, band)| (first + i, band.rows.start.max(start)..band.rows.end.min(end)))
    }

    /// Copy what these jobs want from bands of numbers of this type. When it is time for another band, `decode` gets
    /// its rows, and since [when](recent::now) somebody has wanted them. This returns the jobs that are left, in the
    /// order of the image as before.
    pub fn read<'o>(
        &self,
        to: Type,
        jobs: Vec<Job<'o>>,
        width: usize,
        threads: usize,
        decode: impl Fn(&Range<usize>, u64) -> Option<Array>,
    ) -> Result<Vec<Job<'o>>> {
        let counts = Bands::are_for(width, self.width);
        if !counts && self.kept.is_empty() {
            return Ok(jobs);
        }
        // Each band, and how many of its pixels somebody wants.
        let of_place = |(place, _): &Job| {
            let parts = self.parts(*place);
            parts.map(|(band, rows)| (band, rows.len() * width.max(LEAST)))
        };
        let mut wanted: Vec<(usize, usize)> = jobs.iter().flat_map(of_place).collect();
        if jobs.len() > 1 {
            wanted.sort_unstable();
            wanted.dedup_by(|next, band| {
                let is_same = next.0 == band.0;
                band.1 += if is_same { next.1 } else { 0 };
                is_same
            });
        }
        let mut found = self.kept.get_each(wanted.iter().map(|&(band, _)| (to, band)));
        if counts {
            for (&(number, wanted), found) in wanted.iter().zip(&mut found).filter(|(_, found)| found.is_none()) {
                let band = &self.all[number];
                let since = band.is_due(wanted, band.rows.len() * self.width);
                *found = since.and_then(|since| decode(&band.rows, since)).map(|numbers| {
                    let (numbers, bytes) = (Arc::new(numbers), band.rows.len() * self.width * to.size());
                    self.kept.keep((to, number), numbers.clone(), bytes, false);
                    numbers
                });
            }
        }
        if found.iter().all(Option::is_none) {
            return Ok(jobs);
        }
        let (row, pitch) = (width * to.size(), self.width * to.size());
        let (mut copies, mut left) = (Vec::with_capacity(wanted.len()), Vec::new());
        for (place, mut out) in jobs {
            for (number, rows) in self.parts(place) {
                let part;
                (part, out) = out.split_at_mut(rows.len() * row);
                if let Some(numbers) = &found[wanted.partition_point(|&(other, _)| other < number)] {
                    let first = (rows.start - self.all[number].rows.start) * pitch + place.x * to.size();
                    copies.push((&numbers.bytes()[first..], part));
                } else {
                    let (y, rows) = (rows.start, rows.len());
                    left.push((Place { y, rows, ..place }, part));
                }
            }
        }
        // The processor sees by itself how such rows go on. To ask for the next ones early only holds it up.
        let copy = |(stored, out): (&[u8], &mut [u8])| {
            let rows = stored.chunks(pitch).zip(out.chunks_exact_mut(row));
            rows.for_each(|(stored, out)| out.copy_from_slice(&stored[..row]));
            Ok(())
        };
        let bytes: usize = copies.iter().map(|(_, out)| out.len()).sum();
        let threads = threads.min(bytes / PART + 1);
        if threads > 1 {
            let rows = (PART / row).max(1);
            let parts = |(stored, out): (_, _)| {
                let (stored, out): (&[u8], &mut [u8]) = (stored, out);
                stored.chunks(rows * pitch).zip(out.chunks_mut(rows * row))
            };
            copies = copies.into_iter().flat_map(parts).collect();
        }
        in_parallel(threads, copies, copy)?;
        // When a place goes on in the next band, others can begin before that part of it.
        left.sort_unstable_by_key(|(place, _)| (place.y, place.rows));
        Ok(left)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use bolide_base::DType;

    use super::*;

    /// The number of a pixel in an image whose rows have 1000 pixels.
    fn number(y: usize, x: usize) -> u32 {
        (y * 1000 + x) as u32
    }

    #[test]
    fn rows_stay_that_somebody_has_wanted_often() {
        // Two planes with 1450 rows, in tiles of 100 rows. The last ones have fewer, but the next plane does not begin
        // earlier because of that.
        let grid = Grid::compressed(vec![2, 1450, 1000], vec![1, 100, 300]);
        let bands = Bands::new(&grid);
        let all: Vec<Range<usize>> = bands.all.iter().map(|band| band.rows.clone()).collect();
        assert_eq!(all, [0..500, 500..1000, 1000..1450, 1500..2000, 2000..2500, 2500..2950]);
        assert!(grid.bands(1).iter().all(|rows| [50, 100].contains(&rows.len())));
        assert_eq!(Grid::compressed(vec![4, 10, 10], vec![2, 10, 10]).bands(1000), []);

        let decoded = RefCell::new(Vec::new());
        let decode = |rows: &Range<usize>, _| {
            decoded.borrow_mut().push(rows.clone());
            let mut band = Array::new(DType::UInt8, &[rows.len() * 1000 * 4]).unwrap();
            let numbers = rows.clone().flat_map(|y| (0..1000).map(move |x| number(y, x)));
            let bytes = band.bytes_mut().as_chunks_mut().0;
            bytes
                .iter_mut()
                .zip(numbers)
                .for_each(|(bytes, number)| *bytes = number.to_ne_bytes());
            Some(band)
        };
        // Read places with so many rows, and check them. Returns the rows that did not come from a band.
        let read = |corners: &[(usize, usize)], rows: usize, width: usize, threads: usize| {
            let mut out = vec![0; corners.len() * rows * width * 4];
            let places = corners.iter().map(|&(y, x)| Place { y, x, rows, depth: 0 });
            let jobs = places.zip(out.chunks_exact_mut(rows * width * 4)).collect();
            let left = bands.read(Type::U32, jobs, width, threads, decode).unwrap();
            let check = |(place, out): Job| {
                assert!(out.len() == place.rows * width * 4 && out.iter().all(|&byte| byte == 0));
                // So that it is as if the tiles had been read.
                for (i, bytes) in out.as_chunks_mut().0.iter_mut().enumerate() {
                    *bytes = number(place.y + i / width, place.x + i % width).to_ne_bytes();
                }
                (place.y, place.rows)
            };
            let left: Vec<(usize, usize)> = left.into_iter().map(check).collect();
            let mut numbers = out.as_chunks().0.iter().map(|&bytes| u32::from_ne_bytes(bytes));
            for &(y, x) in corners {
                for y in y..y + rows {
                    assert!(numbers.by_ref().take(width).eq(number(y, x)..number(y, x + width)));
                }
            }
            left
        };
        // The fifth cutout has the last pixels that are needed.
        for i in 0..4 {
            assert_eq!(read(&[(10 * i, 20 * i)], 400, 250, 1), [(10 * i, 400)]);
        }
        assert!(decoded.borrow().is_empty());
        assert_eq!(read(&[(100, 750)], 400, 250, 1), []);
        assert_eq!(*decoded.borrow(), [all[0].clone()]);
        // Some of them are partly in another band, and those of the last plane have their own.
        assert_eq!(
            read(&[(490, 0), (495, 990), (1500, 3)], 10, 10, 1),
            [(500, 5), (1500, 10)]
        );
        // What is left of many places is in the order of the image, although one goes on in the next band before
        // another one begins.
        assert_eq!(
            read(&[(480, 1), (900, 2), (910, 3), (990, 4), (995, 5)], 100, 1, 1),
            [
                (500, 80),
                (900, 100),
                (910, 90),
                (990, 10),
                (995, 5),
                (1000, 10),
                (1000, 90),
                (1000, 95)
            ]
        );
        // Whoever wants most of each row gets what is there, but does not count.
        for threads in [1, 3] {
            for _ in 0..10 {
                assert_eq!(read(&[(0, 0)], 1450, 1000, threads), [(500, 500), (1000, 450)]);
            }
        }
        assert_eq!(*decoded.borrow(), [all[0].clone()]);
        // Many cutouts at once count together. A row counts as 64 pixels if it has fewer.
        let corners: Vec<(usize, usize)> = (0..80).map(|i| (1500 + i, 7 * i)).collect();
        assert_eq!(read(&corners, 100, 1, 2), []);
        assert_eq!(*decoded.borrow(), [all[0].clone(), all[3].clone()]);
        // Numbers of another type need their own.
        let mut out = [0; 8];
        let place = |y| Place {
            y,
            x: 0,
            rows: 1,
            depth: 0,
        };
        let left = bands.read(Type::F64, vec![(place(0), &mut out)], 1, 1, decode);
        assert_eq!(left.unwrap().len(), 1);
    }

    #[test]
    fn only_one_of_many_threads_makes_a_band() {
        let bands = Bands::new(&Grid::compressed(vec![100, 1000], vec![1, 1000]));
        let made = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for i in 0..500 {
                        let mut out = [0; 250];
                        let place = Place {
                            y: i % 100,
                            x: i,
                            rows: 1,
                            depth: 0,
                        };
                        let decode = |_: &Range<usize>, _| {
                            made.fetch_add(1, Relaxed);
                            None
                        };
                        let left = bands.read(Type::U8, vec![(place, &mut out)], 250, 1, decode);
                        assert_eq!(left.unwrap().len(), 1);
                    }
                });
            }
        });
        // Together they want five times as many pixels as there are, and some do not count while a band is made.
        assert!((1..=5).contains(&made.into_inner()));
    }
}
