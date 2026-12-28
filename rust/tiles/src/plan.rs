//! The plan: the smallest set of cells that covers a request, and what becomes of their pixels.
//!
//! All cutouts of a request are planned together. The plan walks down the image one row of tiles at a time, so that
//! cutouts that share a cell meet there, and so that the file is used in the order in which it is stored.

use std::ops::Range;

use crate::Result;
use crate::layout::{Grid, MOST_AXES};

/// A cutout, or some rows of one: `rows` rows of the image from `y` on. All places of a request have the same width.
///
/// A box with more than two axes is a place for each of its planes.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub y: usize,
    pub x: usize,
    pub rows: usize,
    /// So many other planes come first in the tiles of this one.
    pub depth: usize,
}

/// The places of boxes that lie inside of the image. `starts` holds the lowest pixel of each box, with a number for
/// every axis, and `shape` is the size of all of them. Every box has the same number of places, in the order of its
/// pixels, and none when it is empty.
pub fn places(grid: &Grid, starts: &[i64], shape: &[usize]) -> Vec<Place> {
    if shape.contains(&0) {
        return Vec::new();
    }
    let axes = shape.len();
    let outer = axes.saturating_sub(2);
    let rows = if axes > 1 { shape[axes - 2] } else { 1 };
    let planes: usize = shape[..outer].iter().product();
    // Without tiles that reach over several planes, whole planes can follow each other. Then they are one place.
    let is_flat = grid.tile[..outer].iter().all(|&side| side == 1);
    let mut places: Vec<Place> = Vec::with_capacity(starts.len() / axes * planes);
    for start in starts.chunks_exact(axes) {
        let mut at = [0; MOST_AXES];
        at.iter_mut().zip(start).for_each(|(at, &start)| *at = start as usize);
        let (y, x) = (if axes > 1 { at[axes - 2] } else { 0 }, at[axes - 1]);
        let first = places.len();
        for _ in 0..planes {
            let (row, depth) = grid.plane(&at[..outer]);
            let y = row + y;
            match places[first..].last_mut() {
                Some(place) if is_flat && place.y + place.rows == y => place.rows += rows,
                _ => places.push(Place { y, x, rows, depth }),
            }
            for axis in (0..outer).rev() {
                at[axis] += 1;
                if at[axis] < start[axis] as usize + shape[axis] {
                    break;
                }
                at[axis] = start[axis] as usize;
            }
        }
    }
    places
}

/// Wanted pixels that are next to each other in a tile.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    /// The number of the first one, counted from the start of the tile.
    pub pixel: usize,
    pub n: usize,
    /// Which place wants them, and where in its output they go.
    pub place: usize,
    pub at: usize,
}

/// Visit every tile that some places touch, together with the number of its pixels and all that they want from it. The
/// places are sorted by their first row, and by their last one too.
pub fn walk(
    grid: &Grid,
    places: &[Place],
    width: usize,
    mut visit: impl FnMut(usize, usize, &mut [Segment]) -> Result<()>,
) -> Result<()> {
    debug_assert!(places.is_sorted_by(|a, b| a.y <= b.y && a.y + a.rows <= b.y + b.rows));
    let (mut touched, mut segments) = (Vec::new(), Vec::new());
    let mut first = 0; // the places before this one are done
    let mut top = 0; // the rows above this one are done
    while first < places.len() {
        let tile_row = top.max(places[first].y) / grid.tile_height;
        top = (tile_row + 1) * grid.tile_height;
        touched.clear();
        for (i, place) in places
            .iter()
            .enumerate()
            .skip(first)
            .take_while(|(_, place)| place.y < top)
        {
            for column in place.x / grid.tile_width..=(place.x + width - 1) / grid.tile_width {
                touched.push((column, i));
            }
        }
        touched.sort_unstable();
        let (rows, depth) = grid.rows(tile_row);
        for group in touched.chunk_by(|a, b| a.0 == b.0) {
            let column = group[0].0;
            let columns = grid.columns(column);
            segments.clear();
            for &(_, i) in group {
                let place = &places[i];
                let (left, right) = (place.x.max(columns.start), columns.end.min(place.x + width));
                let (top, bottom) = (place.y.max(rows.start), rows.end.min(place.y + place.rows));
                let mut segment = Segment {
                    pixel: (place.depth * rows.len() + top - rows.start) * columns.len() + left - columns.start,
                    n: right - left,
                    place: i,
                    at: (top - place.y) * width + left - place.x,
                };
                if segment.n == width && width == columns.len() {
                    // The rows follow each other both in the tile and in the output.
                    segment.n *= bottom - top;
                    segments.push(segment);
                    continue;
                }
                for _ in top..bottom {
                    segments.push(segment);
                    segment.pixel += columns.len();
                    segment.at += width;
                }
            }
            let tile = tile_row * grid.across() + column;
            visit(tile, rows.len() * depth * columns.len(), &mut segments)?;
        }
        first += places[first..]
            .iter()
            .take_while(|place| place.y + place.rows <= top)
            .count();
    }
    Ok(())
}

/// Cells that are decoded together, and what becomes of their pixels.
pub struct Chunk {
    pub cells: Vec<TileCell>,
    /// The number of pixels in all these cells.
    pub n_px: usize,
    pub runs: Vec<Run>,
    /// Room for the decoded pixels, which is kept when the chunk is used again.
    pub pixels: Vec<i32>,
    cell_px: usize,
    most_px: usize,
    /// For each cell of the tile that is being added, its place in `cells`, or `NONE`.
    listed: Vec<usize>,
}

const NONE: usize = usize::MAX;

#[derive(Clone, Copy, Debug)]
pub struct TileCell {
    pub tile: usize,
    pub cell: usize,
    pub n_px: usize,
}

/// Pixels that are next to each other both after decoding and in an output.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    /// Where the first pixel is: a place in `Chunk::cells`, and the number of pixels before it in that cell. A run can
    /// go on into the cells that are listed next.
    pub cell: usize,
    pub skip: usize,
    pub n: usize,
    /// Which place wants them, and where in its output they go.
    pub place: usize,
    pub at: usize,
}

impl Chunk {
    /// The chunk is full when its cells have at least `most_px` pixels.
    pub fn new(cell_px: usize, most_px: usize) -> Chunk {
        Chunk {
            cells: Vec::new(),
            n_px: 0,
            runs: Vec::new(),
            pixels: Vec::new(),
            cell_px,
            most_px,
            listed: Vec::new(),
        }
    }

    /// Use it for another image, or for cells of another size.
    pub fn start(&mut self, cell_px: usize) {
        self.cell_px = cell_px;
        self.clear();
    }

    /// The pixels of each cell, but for the last one of a tile.
    pub fn cell_px(&self) -> usize {
        self.cell_px
    }

    pub fn clear(&mut self) {
        self.cells.clear();
        self.n_px = 0;
        self.runs.clear();
    }

    /// Add what is wanted from a tile of `tile_px` pixels, and return the segments for which there was no room. Each
    /// cell is listed once, however many of these segments need it.
    pub fn add<'s>(&mut self, tile: usize, tile_px: usize, mut segments: &'s [Segment]) -> &'s [Segment] {
        let (first, count) = (self.cells.len(), tile_px.div_ceil(self.cell_px));
        if self.listed.len() < count {
            self.listed.resize(count, NONE);
        }
        while let [segment, rest @ ..] = segments {
            // A full chunk still takes what needs no other cells. Otherwise the next one would decode these again.
            if self.n_px >= self.most_px && self.cells_of(segment).any(|cell| self.listed[cell] == NONE) {
                break;
            }
            self.add_segment(tile, tile_px, segment);
            segments = rest;
        }
        for cell in &self.cells[first..] {
            self.listed[cell.cell] = NONE;
        }
        segments
    }

    /// Cut a segment into pieces that fit into a chunk, between two cells.
    pub fn pieces(&self, segment: Segment) -> impl Iterator<Item = Segment> + use<> {
        let long = (self.most_px / self.cell_px).max(1) * self.cell_px;
        let mut rest = segment;
        std::iter::from_fn(move || {
            let n = rest.n.min(long - rest.pixel % long);
            let piece = Segment { n, ..rest };
            (rest.pixel, rest.at, rest.n) = (rest.pixel + n, rest.at + n, rest.n - n);
            (n > 0).then_some(piece)
        })
    }

    fn cells_of(&self, segment: &Segment) -> Range<usize> {
        segment.pixel / self.cell_px..(segment.pixel + segment.n).div_ceil(self.cell_px)
    }

    fn add_segment(&mut self, tile: usize, tile_px: usize, segment: &Segment) {
        let cell_px = self.cell_px;
        let (mut pixel, end, mut at) = (segment.pixel, segment.pixel + segment.n, segment.at);
        let mut follows = NONE;
        for cell in self.cells_of(segment) {
            let n = end.min((cell + 1) * cell_px) - pixel;
            let is_whole = (cell + 1) * cell_px <= tile_px;
            if self.listed[cell] == NONE {
                self.listed[cell] = self.cells.len();
                let n_px = if is_whole { cell_px } else { tile_px % cell_px };
                self.cells.push(TileCell { tile, cell, n_px });
                self.n_px += n_px;
            }
            // Whole cells that are listed one after the other are also decoded side by side.
            match self.runs.last_mut() {
                Some(run) if self.listed[cell] == follows && is_whole => run.n += n,
                _ => {
                    let (cell, skip) = (self.listed[cell], pixel - cell * cell_px);
                    self.runs.push(Run {
                        cell,
                        skip,
                        n,
                        place: segment.place,
                        at,
                    });
                }
            }
            follows = self.listed[cell] + 1;
            pixel += n;
            at += n;
        }
    }
}

/// A place, and the part of the output that it fills.
pub type Job<'a> = (Place, &'a mut [u8]);

/// Cut a request into up to `count` parts of about the same size, for threads or because it is large. A cut is where a
/// group of `height` rows of the image ends. If these are the rows of its tiles, no two parts share a cell. A row of a
/// place has `row_size` bytes in the output.
pub fn split(height: usize, jobs: Vec<Job>, row_size: usize, count: usize) -> Vec<Vec<Job>> {
    let Some(each) = jobs.first().map(|(place, _)| place.rows) else {
        return Vec::new();
    };
    // Every part starts after the same number of wanted rows, counted through all jobs from the first one on.
    let rows = jobs.len() * each;
    let count = count.min(rows);
    let mut cuts: Vec<usize> = (1..count)
        .map(|part| part * rows / count)
        .map(|row| (jobs[row / each].0.y + row % each) / height * height)
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut parts: Vec<Vec<_>> = Vec::new();
    parts.resize_with(cuts.len() + 1, Vec::new);
    for (mut place, mut out) in jobs {
        let mut part = cuts.partition_point(|&cut| cut <= place.y);
        while let Some(&cut) = cuts.get(part).filter(|&&cut| cut < place.y + place.rows) {
            let rows = cut - place.y;
            let (above, below) = out.split_at_mut(rows * row_size);
            parts[part].push((Place { rows, ..place }, above));
            let rows = place.rows - rows;
            (place, out) = (Place { y: cut, rows, ..place }, below);
            part += 1;
        }
        parts[part].push((place, out));
    }
    parts.retain(|part| !part.is_empty());
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_tiles_are_those_that_a_walk_finds() {
        let mut found = [0; 2];
        for (shape, tile) in [
            (vec![7, 10], vec![2, 10]),
            (vec![7, 10], vec![3, 4]),
            (vec![6, 5], vec![1, 5]),
            (vec![1, 9], vec![1, 2]),
            (vec![3, 7, 10], vec![1, 2, 10]),
            (vec![3, 7, 10], vec![2, 2, 10]),
        ] {
            let grid = Grid::compressed(shape.clone(), tile);
            let (height, all) = (shape[shape.len() - 2], shape[shape.len() - 1]);
            for (y, end) in (0..height).flat_map(|y| (y + 1..=height).map(move |end| (y, end))) {
                for (x, width) in [(0, all), (0, all - 1), (1, all - 1)] {
                    let (rows, depth) = (end - y, 0);
                    let place = Place { y, x, rows, depth };
                    let (mut tiles, mut is_whole) = (Vec::new(), true);
                    walk(&grid, &[place], width, |tile, pixels, segments| {
                        tiles.push(tile);
                        is_whole &= segments.iter().map(|segment| segment.n).sum::<usize>() == pixels;
                        Ok(())
                    })
                    .unwrap();
                    let whole = grid.whole_tiles(&place, width);
                    let expected = (is_whole && width == all && shape.len() == 2).then_some(tiles);
                    assert_eq!(
                        whole.clone().map(Iterator::collect),
                        expected,
                        "{grid:?}, {place:?}, {width}"
                    );
                    found[usize::from(whole.is_some())] += 1;
                }
            }
        }
        assert!(found[0] > 100 && found[1] > 20, "{found:?}");
    }
}
