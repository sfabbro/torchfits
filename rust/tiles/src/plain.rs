//! Boxes of an image that is not compressed. Their rows are ranges of the file, and equally far apart, so nothing has
//! to be planned.

use std::ops::Range;

use crate::disk::Bytes;
use crate::kernels::prefetch;
use crate::layout::{Layout, MOST_AXES};
use crate::numbers::{Rows, Writer};
use crate::outputs::Outputs;

/// Rows that follow each other in the file are cut into new ones with so many numbers.
const LONGEST_ROW: usize = 1 << 17;
/// So many rows are on their way to the cache while one is copied, unless they have more bytes than this.
pub const ROWS_AHEAD: usize = 16;
pub const LONG_ROW: usize = 1 << 12;
/// Only so many bytes of each of them, because the processor sees by itself how a row goes on. More would push out what
/// is about to be read, and hold up what is written.
pub const ROW_START: usize = 512;

/// Some rows of a box: where they are in the file, from the first byte to the last, and where their numbers go.
pub type Piece<'a> = (Range<u64>, &'a mut [u8]);

/// Boxes of the same shape in a plain image.
pub struct Boxes<'a> {
    layout: &'a Layout,
    starts: &'a [i64],
    shape: &'a [usize],
    /// From a number to the next one on each axis of the image.
    steps: [usize; MOST_AXES],
    /// The numbers in a row, from there to the next row, and the number of rows on the axis that they follow.
    pub row: usize,
    pitch: usize,
    rows: usize,
    /// The axes that come before that one.
    outer: usize,
    /// Whether all numbers of a box follow each other in the file.
    pub is_whole: bool,
}

impl<'a> Boxes<'a> {
    /// The boxes have pixels, and lie inside of the image.
    pub fn new(layout: &'a Layout, starts: &'a [i64], shape: &'a [usize]) -> Boxes<'a> {
        let (image, axes) = (&layout.grid.shape, shape.len());
        let mut steps = [1; MOST_AXES];
        for axis in (1..axes).rev() {
            steps[axis - 1] = steps[axis] * image[axis];
        }
        // When a box is as wide as the image, its rows follow each other, and so on.
        let mut inner = axes - 1;
        while inner > 0 && shape[inner] == image[inner] {
            inner -= 1;
        }
        let row = shape[inner] * steps[inner];
        let is_whole = shape[..inner].iter().all(|&side| side == 1);
        let (row, pitch, rows, outer) = if is_whole {
            (row.min(LONGEST_ROW), row.min(LONGEST_ROW), row.div_ceil(LONGEST_ROW), 0)
        } else {
            (row, steps[inner - 1], shape[inner - 1], inner - 1)
        };
        Boxes {
            layout,
            starts,
            shape,
            steps,
            row,
            pitch,
            rows,
            outer,
            is_whole,
        }
    }

    /// The number of the first pixel of a box, counted from the first one of the image.
    fn corner(&self, start: &[i64]) -> usize {
        start
            .iter()
            .zip(&self.steps)
            .map(|(&at, step)| at as usize * step)
            .sum()
    }

    /// Where `n` pixels are in the file, together with what is between their rows. The first one is number `from`.
    fn range(&self, from: usize, n: usize) -> Range<u64> {
        let end = from + n + (n.div_ceil(self.row) - 1) * (self.pitch - self.row);
        let byte = |pixel: usize| self.layout.tiles[0].start + (pixel * self.layout.kind.size()) as u64;
        byte(from)..byte(end)
    }

    /// From the first byte that the boxes need to the last one.
    pub fn span(&self) -> Range<u64> {
        let ranges = self.starts.chunks_exact(self.shape.len()).map(|start| {
            let last = self.shape.iter().zip(&self.steps).map(|(side, step)| (side - 1) * step);
            let first = self.corner(start);
            self.range(first, 1).start..self.range(first + last.sum::<usize>(), 1).end
        });
        ranges
            .reduce(|a, b| a.start.min(b.start)..a.end.max(b.end))
            .unwrap_or(0..0)
    }

    /// The boxes in pieces of up to `most` rows, for outputs with numbers of `size` bytes.
    pub(crate) fn pieces<'o>(&self, most: usize, size: usize, outs: &'o mut Outputs) -> Vec<Piece<'o>> {
        let of_box: usize = self.shape[..self.outer].iter().product();
        let (of_plane, most) = (self.shape.iter().product::<usize>() / of_box, most.min(self.rows));
        let of_piece = most * self.row * size;
        let mut pieces = Vec::with_capacity(outs.bytes() / of_piece + 1);
        let mut planes = outs.parts(of_plane * size);
        for start in self.starts.chunks_exact(self.shape.len()) {
            let (mut first, mut done) = (self.corner(start), [0; MOST_AXES]);
            for plane in planes.by_ref().take(of_box) {
                for (i, out) in plane.chunks_mut(of_piece).enumerate() {
                    pieces.push((self.range(first + i * most * self.pitch, out.len() / size), out));
                }
                for axis in (0..self.outer).rev() {
                    (first, done[axis]) = (first + self.steps[axis], done[axis] + 1);
                    if done[axis] < self.shape[axis] {
                        break;
                    }
                    (first, done[axis]) = (first - self.shape[axis] * self.steps[axis], 0);
                }
            }
        }
        pieces
    }

    /// Where to look for one of so many samples: at the first byte of a box in the middle of its part of them, which is
    /// needed first and may be on its way since [`Boxes::fetch`].
    pub fn place(&self, sample: u64, samples: u64) -> u64 {
        let axes = self.shape.len();
        let boxes = (self.starts.len() / axes) as u64;
        let i = ((2 * sample + 1) * boxes / (2 * samples)) as usize * axes;
        self.range(self.corner(&self.starts[i..i + axes]), 1).start
    }

    /// Get the first rows on their way to the cache. It takes about as long to get one of them from the memory as to do
    /// everything else for a small box.
    pub fn fetch(&self, bytes: &Bytes) {
        let start = self.corner(&self.starts[..self.shape.len()]);
        let rows = self.shape.iter().product::<usize>() / self.row;
        self.fetch_rows(bytes, self.range(start, self.row * rows.min(ROWS_AHEAD).min(self.rows)));
    }

    fn fetch_rows(&self, bytes: &Bytes, range: Range<u64>) {
        let kind = self.layout.kind;
        let (row, pitch) = (self.row * kind.size(), self.pitch * kind.size());
        if row <= LONG_ROW {
            let rows = bytes.get(range).chunks(pitch).take(ROWS_AHEAD);
            rows.for_each(|stored| prefetch(&stored[..row.min(ROW_START)]));
        }
    }

    /// Copy pieces from these bytes of the file. The first rows are on their way to the cache.
    pub fn copy(&self, writer: &Writer, bytes: &Bytes, pieces: &mut [Piece]) {
        let kind = self.layout.kind;
        let (row, pitch) = (self.row * kind.size(), self.pitch * kind.size());
        for i in 0..pieces.len() {
            if let Some((range, _)) = pieces.get(i + 1) {
                self.fetch_rows(bytes, range.clone());
            }
            let (range, out) = &mut pieces[i];
            let stored = bytes.get(range.clone());
            // Rows that follow each other are one row.
            let (row, pitch) = if self.is_whole {
                (stored.len(), stored.len())
            } else {
                (row, pitch)
            };
            let row = row / kind.size();
            writer.rows(
                Rows {
                    stored,
                    row,
                    pitch,
                    out,
                },
                kind,
            );
        }
    }
}
