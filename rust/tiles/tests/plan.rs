//! The plan against a slow one that looks at every pixel.

mod common;

use std::collections::HashSet;

use common::{Random, boxes, filled, pixels_of, tiles_of};
use torchfits_tiles::layout::Grid;
use torchfits_tiles::plan::{Chunk, Run, places, split, walk};

/// Here the value of a pixel is the number of its tile and its number in that tile, so the outputs show where each
/// value came from.
#[test]
fn every_wanted_pixel_comes_from_the_smallest_set_of_cells() {
    for seed in 0..3000 {
        let random = &mut Random(seed);
        let axes = random.pick(&[1, 2, 2, 3, 4]);
        let most = [3000, 60, 15, 8][axes - 1];
        let shape: Vec<usize> = (0..axes).map(|_| 1 + random.below(most)).collect();
        let tile: Vec<usize> = shape
            .iter()
            .map(|&side| match random.below(3) {
                0 => 1,
                1 => side,
                _ => 1 + random.below(side),
            })
            .collect();
        let parts: Vec<_> = shape
            .iter()
            .zip(&tile)
            .map(|(&side, &tile)| tiles_of(side, tile))
            .collect();
        let mut image = vec![[0; 2]; shape.iter().product()];
        for (tile, wanted) in boxes(&parts).iter().enumerate() {
            for (pixel, place) in pixels_of(wanted, &shape).into_iter().enumerate() {
                image[place] = [tile as u16, pixel as u16];
            }
        }
        let grid = Grid::compressed(shape.clone(), tile);
        let cell_px = 16 * (1 + random.below(4));
        let most_px = random.pick(&[usize::MAX, usize::MAX, 1, 100]);

        let sides: Vec<usize> = shape
            .iter()
            .map(|&side| {
                if random.below(2) == 0 {
                    side
                } else {
                    1 + random.below(side)
                }
            })
            .collect();
        let width = sides[axes - 1];
        let mut expected = Vec::new();
        let mut starts = Vec::new();
        for _ in 0..random.below(20) {
            let start: Vec<usize> = (0..axes).map(|i| random.below(shape[i] - sides[i] + 1)).collect();
            let wanted: Vec<_> = start
                .iter()
                .zip(&sides)
                .map(|(&start, side)| start..start + side)
                .collect();
            expected.extend(pixels_of(&wanted, &shape).into_iter().map(|place| image[place]));
            starts.extend(start.iter().map(|&start| start as i64));
        }

        // Threads can also share the tiles.
        let together = random.pick(&[grid.tile_height, grid.tile_height, 1]);
        let mut listed = Vec::new();
        let fill = |out: &mut [u8]| -> torchfits_tiles::Result<()> {
            let places = places(&grid, &starts, &sides);
            let of_place = places.first().map_or(1, |place| 4 * width * place.rows);
            assert_eq!(places.len() * of_place, out.len());
            let mut jobs: Vec<_> = places.into_iter().zip(out.chunks_exact_mut(of_place)).collect();
            jobs.sort_by_key(|(place, _)| (place.y, place.x));
            for part in split(together, jobs, 4 * width, random.pick(&[1, 2, 5, usize::MAX])) {
                let (places, mut outputs): (Vec<_>, Vec<_>) = part.into_iter().unzip();
                let mut chunk = Chunk::new(cell_px, most_px);
                walk(&grid, &places, width, |tile, pixels, segments| {
                    assert_eq!(pixels, grid.pixels(tile));
                    let mut rest = &*segments;
                    while !rest.is_empty() {
                        rest = chunk.add(tile, pixels, rest);
                        listed.extend(chunk.cells.iter().map(|cell| (cell.tile, cell.cell)));
                        assert_eq!(chunk.n_px, chunk.cells.iter().map(|cell| cell.n_px).sum::<usize>());
                        if let Some(next) = rest.first() {
                            let mut cells = next.pixel / cell_px..(next.pixel + next.n).div_ceil(cell_px);
                            let is_new = |cell| !chunk.cells.iter().any(|old| (old.tile, old.cell) == (tile, cell));
                            assert!(
                                cells.any(is_new),
                                "seed {seed}: these cells are decoded again for nothing"
                            );
                        }
                        for run in chunk.runs.drain(..) {
                            let Run {
                                mut cell,
                                mut skip,
                                n,
                                place,
                                at,
                            } = run;
                            for value in outputs[place][4 * at..4 * (at + n)].as_chunks_mut::<4>().0 {
                                if skip == chunk.cells[cell].n_px {
                                    assert_eq!(skip, cell_px, "seed {seed}: a run goes on after a short cell");
                                    (cell, skip) = (cell + 1, 0);
                                }
                                let pixel = chunk.cells[cell].cell * cell_px + skip;
                                let [a, b] =
                                    [chunk.cells[cell].tile, pixel].map(|number| (number as u16).to_ne_bytes());
                                value.copy_from_slice(&[a, b].concat());
                                skip += 1;
                            }
                        }
                        chunk.clear();
                    }
                    Ok(())
                })?;
            }
            Ok(())
        };
        let values = filled(expected.len(), fill).unwrap();
        let values: Vec<[u16; 2]> = values
            .iter()
            .map(|&[a, b, c, d]| [[a, b], [c, d]].map(u16::from_ne_bytes))
            .collect();
        assert!(values == expected, "seed {seed}");

        let wanted: HashSet<_> = expected
            .iter()
            .map(|&[tile, pixel]| (tile as usize, pixel as usize / cell_px))
            .collect();
        assert_eq!(listed.iter().copied().collect::<HashSet<_>>(), wanted, "seed {seed}");
        assert!(
            most_px < usize::MAX || together < grid.tile_height || listed.len() == wanted.len(),
            "seed {seed}: a cell is listed twice"
        );
    }
}

#[test]
fn parts_of_an_image_follow_each_other_in_memory() {
    let mut are_parts = [0; 2];
    for seed in 0..3000 {
        let random = &mut Random(seed);
        let axes = random.pick(&[1, 2, 2, 3, 4]);
        let most = [3000, 60, 15, 8][axes - 1];
        let shape: Vec<usize> = (0..axes).map(|_| 1 + random.below(most)).collect();
        let n: usize = shape.iter().product();
        let most_px = random.pick(&[10, 200, 4000]);
        let of_part = 1 + random.below(most_px);
        let grid = if random.below(3) == 0 {
            Grid::plain(shape.clone())
        } else {
            // Mostly one row in a tile, or some of them, and seldom more than one plane.
            let tile = (0..axes).map(|axis| match (axes - axis, random.below(4)) {
                (1, 1..) => shape[axis],
                (2, 2..) => 1 + random.below(shape[axis]),
                (1.., 1..) => 1,
                _ => 1 + random.below(shape[axis]),
            });
            Grid::compressed(shape.clone(), tile.collect())
        };
        let tiles: Vec<_> = shape
            .iter()
            .zip(&grid.tile)
            .map(|(&side, &tile)| tiles_of(side, tile))
            .collect();
        let mut tile_of = vec![0; n];
        for (tile, wanted) in boxes(&tiles).iter().enumerate() {
            pixels_of(wanted, &shape)
                .into_iter()
                .for_each(|pixel| tile_of[pixel] = tile);
        }

        let parts = grid.parts(of_part);
        are_parts[usize::from(parts.is_empty())] += 1;
        let (mut next, mut done) = (0, HashSet::new());
        for (start, sides) in &parts {
            let wanted: Vec<_> = start
                .iter()
                .zip(sides)
                .map(|(&at, side)| at as usize..at as usize + side)
                .collect();
            let pixels = pixels_of(&wanted, &shape);
            assert!(
                pixels.len() <= of_part,
                "seed {seed}: a part of {} pixels",
                pixels.len()
            );
            assert!(
                pixels.iter().copied().eq(next..next + pixels.len()),
                "seed {seed}: {start:?} {sides:?}"
            );
            next += pixels.len();
            let tiles: HashSet<_> = pixels.iter().map(|&pixel| tile_of[pixel]).collect();
            assert!(tiles.is_disjoint(&done), "seed {seed}: a tile is in two parts");
            done.extend(tiles);
        }
        let is_possible = (0..axes).any(|axis| {
            let row = grid.tile[axis] * shape[axis + 1..].iter().product::<usize>();
            row <= of_part && grid.tile[..axis].iter().all(|&side| side == 1)
        });
        assert_eq!(!parts.is_empty(), is_possible, "seed {seed}: {grid:?} {of_part}");
        assert!(parts.is_empty() || next == n, "seed {seed}: pixels are missing");
    }
    assert!(are_parts.iter().all(|&count| count > 500), "{are_parts:?}");
}
