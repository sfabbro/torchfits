//! Which pixels are where in the file, for tile-compressed images (section 10 of the FITS standard 4.0) and plain ones.
//!
//! A plain image is cut into tiles too, for those who ask for tiles. Where files differ from the standard, this follows
//! CFITSIO.

use std::ffi::CStr;
#[cfg(feature = "c")]
use std::hash::Hash;
use std::ops::Range;

use crate::disk::{Disk, Piece, merge};
use crate::fits::{Column, Header, Numbered, loose_number, number};
use crate::hcompress;
use crate::hdus::{Hdu, hdus, listed};
use crate::kernels::Scaling;
use crate::numbers::{Kind, Type, UNSIGNED};
use crate::plan::{Place, places, walk};
use crate::rice::{Rice, wrap};
use crate::tiles;
use crate::{Error, Result, file_error};

/// DEFLATE cannot pack anything more tightly than this.
const MOST_INFLATION: u64 = 1032;
/// Neither can bzip2: a block of it takes more than 10 bytes and holds up to 900,000, of which 5 stand for up to 259.
const MOST_BZIP2_INFLATION: u64 = 900_000 / 5 * 259 / 10;
/// The longest run that a word of PLIO_1 can stand for.
const LONGEST_RUN: u64 = 4095;
/// Unsigned 16-bit integers have BZERO = 32768. CFITSIO adds this number to the stored integers before it compresses
/// them with PLIO_1, which knows no negative numbers.
const PLIO_SHIFT: i32 = 32768;
/// More pixels than this are never decoded at once from HCOMPRESS_1 and BZIP2_1, which can store so many equal ones in a
/// few bytes. The other codecs need more bytes for more pixels.
pub const LARGEST_TILE: u64 = 1 << 28;
/// The number of bits of a tile has 32 bits.
pub const LONGEST_TILE: u64 = u32::MAX as u64 / 8;
/// An image with more damaged tiles than this cannot be opened, because an error for each would take a lot of memory.
const MOST_DAMAGED: usize = 1 << 20;
/// Pixels in the tiles into which a plain image is cut.
const PLAIN_TILE: usize = 1 << 18;
/// The most axes that an image can have, and one that is compressed.
pub const MOST_AXES: usize = 9;
const MOST_COMPRESSED_AXES: usize = 6;
const UNREAD_SCALE: i32 = 1;
const UNREAD_ZERO: i32 = 2;
const UNREAD_BLANK: i32 = 4;
/// The bits of [`Layout::unread`].
pub const UNREAD: [(i32, &str); 3] = [
    (UNREAD_SCALE, "BSCALE"),
    (UNREAD_ZERO, "BZERO"),
    (UNREAD_BLANK, "BLANK"),
];
/// What errors say about boxes with pixels that the image does not have.
pub(crate) const OUTSIDE: [&str; 2] = ["reaches out of", "do not fit into"];
/// The values of ZCMPTYPE.
const CODECS: [&CStr; 7] = [
    c"RICE_1",
    c"GZIP_1",
    c"GZIP_2",
    c"BZIP2_1",
    c"PLIO_1",
    c"HCOMPRESS_1",
    c"NOCOMPRESS",
];

/// What a header means where CFITSIO and the standard do not agree, see rules 1 and 3 of "Images of any type" in
/// `rust/docs/contract.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rules {
    /// For whoever takes the place of CFITSIO. ZBLANK does not make the values floats, so they can hold the numbers of
    /// missing pixels. In a plain image, a BSCALE without a value is 0, and then all pixels are equal.
    Cfitsio,
    /// Missing pixels are always NaN, and a BSCALE or BZERO without a value is as good as none.
    Standard,
}

/// How an image is cut into tiles. Tiles at the far edges can be smaller.
///
/// Whatever the number of axes, the rest of the core sees rows of pixels. A plane has the last two axes, and planes
/// that share their tiles are a layer. The rows are counted through all layers, one after the other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grid {
    /// All axes of the image and of its tiles, the fastest one last.
    pub shape: Vec<usize>,
    pub tile: Vec<usize>,
    pub width: usize,
    pub tile_height: usize,
    pub tile_width: usize,
    /// Rows in a layer.
    height: usize,
    /// Tiles next to each other, and on top of each other in a layer.
    across: usize,
    down: usize,
    /// For each layer, the number of planes in its tiles.
    depths: Vec<usize>,
    /// From the first row of a layer to the first one of the next. In a plain image, this is from plane to plane.
    pitch: usize,
}

impl Grid {
    /// The tiles of a compressed image, which can reach over several planes.
    pub fn compressed(shape: Vec<usize>, tile: Vec<usize>) -> Grid {
        // A tile can be larger than the image, but beyond the edge there is nothing in it.
        let tile: Vec<usize> = shape
            .iter()
            .zip(tile)
            .map(|(&side, tile)| tile.min(side).max(1))
            .collect();
        let (height, width, outer) = planes(&shape);
        let (tile_height, tile_width, _) = planes(&tile);
        let mut depths = vec![1];
        for (&side, &tile) in outer.iter().zip(&tile) {
            let depth = |first: usize| tile.min(side - first);
            let parts: Vec<usize> = (0..side).step_by(tile).map(depth).collect();
            depths = depths
                .iter()
                .flat_map(|depth| parts.iter().map(move |part| depth * part))
                .collect();
        }
        let down = height.div_ceil(tile_height);
        Grid {
            width,
            tile_height,
            tile_width,
            height,
            across: width.div_ceil(tile_width),
            down,
            depths,
            pitch: down * tile_height,
            shape,
            tile,
        }
    }

    /// The tiles of a plain image are whole rows or parts of one, so that the pixels of each lie side by side.
    pub fn plain(shape: Vec<usize>) -> Grid {
        let (plane, width, outer) = planes(&shape);
        let height = plane * outer.iter().product::<usize>();
        let tile_height = (PLAIN_TILE / width.max(1)).clamp(1, height.max(1));
        let tile_width = PLAIN_TILE.min(width).max(1);
        let mut tile = vec![1; shape.len()];
        for (tile, size) in tile.iter_mut().rev().zip([tile_width, tile_height.min(plane.max(1))]) {
            *tile = size;
        }
        Grid {
            width,
            tile_height,
            tile_width,
            height,
            across: width.div_ceil(tile_width),
            down: height.div_ceil(tile_height),
            depths: vec![1],
            pitch: plane,
            shape,
            tile,
        }
    }

    /// The number of tiles side by side.
    pub fn across(&self) -> usize {
        self.across
    }

    /// The number of rows of tiles, in all layers.
    pub fn down(&self) -> usize {
        self.down * self.depths.len()
    }

    /// The number of all tiles.
    pub fn tiles(&self) -> usize {
        self.across * self.down()
    }

    /// The rows that a row of tiles covers, and the number of planes in its tiles.
    pub fn rows(&self, row: usize) -> (Range<usize>, usize) {
        let (layer, start) = (row / self.down, row * self.tile_height);
        let end = layer * self.down * self.tile_height + self.height;
        (start..end.min(start + self.tile_height), self.depths[layer])
    }

    /// The columns that the tiles above and below each other cover.
    pub fn columns(&self, column: usize) -> Range<usize> {
        let start = column * self.tile_width;
        start..self.width.min(start + self.tile_width)
    }

    /// The number of pixels in a tile.
    pub fn pixels(&self, tile: usize) -> usize {
        let (rows, depth) = self.rows(tile / self.across);
        rows.len() * depth * self.columns(tile % self.across).len()
    }

    /// The image in bands of whole rows of tiles, one after the other. Each has up to so many pixels, or one row of
    /// tiles if that has more. There are none if a tile can hold pixels of several planes.
    pub fn bands(&self, pixels: usize) -> Vec<Range<usize>> {
        if self.depths.iter().any(|&depth| depth > 1) {
            return Vec::new();
        }
        let most = (pixels / (self.tile_height * self.width).max(1)).max(1);
        let of_layer = |layer: usize| {
            let rows = move |row: usize| self.rows(layer * self.down + row).0;
            let first = (0..self.down).step_by(most);
            first.map(move |first| rows(first).start..rows((first + most).min(self.down) - 1).end)
        };
        (0..self.depths.len()).flat_map(of_layer).collect()
    }

    /// The image in boxes whose pixels follow each other in memory, for somebody who has no room for all of it at once:
    /// the first pixel of each, and its sides. They have up to so many pixels, and hold whole tiles. There are none if
    /// a tile has more, or if no box of whole tiles has all of its pixels next to each other.
    pub fn parts(&self, pixels: usize) -> Vec<(Vec<i64>, Vec<usize>)> {
        let after = |axis: usize| self.shape[axis + 1..].iter().product::<usize>();
        let fits = |&axis: &usize| self.tile[axis] * after(axis) <= pixels;
        let Some(axis) = (0..self.shape.len()).find(fits) else {
            return Vec::new();
        };
        // On the axes before that one, a box has a single place.
        let (outer, side) = (&self.shape[..axis], self.shape[axis]);
        if self.size() == 0 || self.tile[..axis].iter().any(|&side| side > 1) {
            return Vec::new();
        }
        let step = pixels / (self.tile[axis] * after(axis)) * self.tile[axis];
        let mut parts = Vec::new();
        for mut place in 0..outer.iter().product() {
            let mut start = vec![0; self.shape.len()];
            for (at, &side) in start.iter_mut().zip(outer).rev() {
                (*at, place) = ((place % side) as i64, place / side);
            }
            for first in (0..side).step_by(step) {
                start[axis] = first as i64;
                let mut sides = self.shape.clone();
                sides[..axis].fill(1);
                sides[axis] = step.min(side - first);
                parts.push((start.clone(), sides));
            }
        }
        parts
    }

    /// The number of tiles that hold some of these rows and columns.
    pub fn touched(&self, rows: Range<usize>, columns: Range<usize>) -> usize {
        let count = |range: Range<usize>, tile: usize| range.end.div_ceil(tile) - range.start / tile;
        count(rows, self.tile_height) * count(columns, self.tile_width)
    }

    /// The tiles of a place that is as wide as the image, if it needs all of each of them. This is for images with two
    /// axes.
    pub fn whole_tiles(&self, place: &Place, width: usize) -> Option<Range<usize>> {
        let (first, end) = (place.y, place.y + place.rows);
        let is_whole = self.depths == [1]
            && width == self.width
            && first.is_multiple_of(self.tile_height)
            && (end.is_multiple_of(self.tile_height) || end == self.height);
        let tiles_above = |row: usize| row.div_ceil(self.tile_height) * self.across;
        is_whole.then(|| tiles_above(first)..tiles_above(end))
    }

    /// The number of the tile that holds a pixel.
    pub fn tile_at(&self, y: usize, x: usize) -> usize {
        y / self.tile_height * self.across + x / self.tile_width
    }

    /// The number of pixels in all tiles.
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// Where a plane is, which `at` names by its place on all axes but the last two: its first row, and how many planes
    /// come before it in the same tiles.
    pub fn plane(&self, at: &[usize]) -> (usize, usize) {
        let (mut layer, mut depth) = (0, 0);
        for ((at, side), tile) in at.iter().zip(&self.shape).zip(&self.tile) {
            let first = at / tile * tile;
            layer = layer * side.div_ceil(*tile) + at / tile;
            depth = depth * tile.min(&(side - first)) + at - first;
        }
        (layer * self.pitch, depth)
    }

    /// The rows and columns that a codec for two axes sees in the tile of a compressed image. As in CFITSIO, axes of
    /// length 1 do not count, and all but the fastest one of the others are one axis.
    pub fn as_rows(&self, tile: usize) -> (usize, usize) {
        let (mut rest, mut width) = (tile, 1);
        for (&side, &tile) in self.shape.iter().zip(&self.tile).rev() {
            let count = side.div_ceil(tile);
            if width == 1 {
                width = tile.min(side - rest % count * tile);
            }
            rest /= count;
        }
        (self.pixels(tile) / width, width)
    }
}

/// The last two axes and the others. An image with one axis has one row.
fn planes(shape: &[usize]) -> (usize, usize, &[usize]) {
    match shape {
        [outer @ .., height, width] => (*height, *width, outer),
        [width] => (1, *width, &[]),
        [] => (0, 0, &[]),
    }
}

/// How the pixels of a tile are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coding {
    /// Integers, compressed with RICE_1. Only this codec can start in the middle of a tile.
    Rice,
    /// Numbers as they are.
    Plain(Kind),
    /// Numbers packed with DEFLATE. GZIP_2 is `shuffled`: it puts the first bytes of all numbers first, then the second
    /// ones, and so on. The numbers are integers, or `floats` that were not turned into integers.
    Gzip { shuffled: bool, floats: bool },
    /// Integers of this type, packed with bzip2.
    Bzip2(Kind),
    /// Integers, compressed with PLIO_1 after `shift` was added to them.
    Plio { shift: i32 },
    /// Integers, compressed with HCOMPRESS_1. CFITSIO calculates with 64 bits when they are `wide`. Long tiles need them
    /// as well.
    Hcompress { wide: bool, smooth: bool },
}

/// One tile: where its bytes are in the file, and how they are stored.
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub start: u64,
    pub len: u32,
    pub coding: Coding,
}

impl Tile {
    pub fn range(&self) -> Range<u64> {
        self.start..self.start + u64::from(self.len)
    }

    /// What stands for a tile that cannot be read.
    fn without_bytes(start: u64) -> Tile {
        let (len, coding) = (0, Coding::Plain(Kind::U8));
        Tile { start, len, coding }
    }
}

/// Subtractive dithering: a random number was added to every pixel before it was rounded, and is taken away again.
#[derive(Clone, Copy, Debug)]
pub struct Dither {
    /// The sequence of random numbers for the first tile, counted from 0.
    pub first: usize,
    /// Pixels that are exactly 0 have a code of their own.
    pub exact_zero: bool,
}

impl Dither {
    /// What the header of a compressed image says. That counts only when integers stand for floats, because some
    /// headers of integers were copied from an image of floats.
    fn new(header: &Header, is_quantized: bool) -> Result<Option<Dither>> {
        if !is_quantized {
            return Ok(None);
        }
        let exact_zero = match header.text("ZQUANTIZ") {
            None | Some("NO_DITHER" | "NONE") => return Ok(None),
            Some("SUBTRACTIVE_DITHER_1") => false,
            Some("SUBTRACTIVE_DITHER_2") => true,
            Some(other) => return Err(file_error!("ZQUANTIZ = {other} is not supported")),
        };
        // It counts from 1 to 10000. Other numbers go round in the same circle.
        let seed = header.integer("ZDITHER0")?.unwrap_or(1).rem_euclid(10_000);
        Ok(Some(Dither {
            first: (seed as usize + 9_999) % 10_000,
            exact_zero,
        }))
    }
}

/// What turns the stored integers of each tile into values, before BSCALE and BZERO are applied.
enum Scalings {
    /// All tiles have the same.
    Same(Scaling),
    /// The one of a tile is in its row of the table. Few tiles are needed at a time, so it is only read then.
    Table {
        rows: Piece,
        row_size: usize,
        columns: Columns,
    },
}

/// Everything that is known about an image before any pixel is decoded.
pub struct Layout {
    pub hdu: usize,
    pub grid: Grid,
    pub is_compressed: bool,
    /// What ZCMPTYPE says, if the image is compressed.
    pub codec: Option<&'static CStr>,
    /// The type of the stored numbers, which BITPIX or ZBITPIX names, and the one that can hold their values.
    pub kind: Kind,
    pub values: Type,
    scalings: Scalings,
    /// BSCALE and BZERO, which come on top of the scaling of each tile. CFITSIO applies them twice when both together
    /// are 1 and 0.
    scale: (f64, f64),
    /// Which of BSCALE, BZERO and BLANK hold no number that anybody can read, as a sum of `UNREAD_*`. They do not
    /// count, so the pixels can be others than their writer meant.
    pub unread: i32,
    /// The parameters of the tiles with `Coding::Rice`, or the standard's defaults when there are none.
    pub rice: Rice,
    pub dither: Option<Dither>,
    pub tiles: Vec<Tile>,
    /// The range of the file from the first byte of a tile to the last one.
    pub span: Range<u64>,
    /// The number of tiles with `Coding::Rice`.
    pub with_rice: usize,
    /// Which tiles have a damaged row in the table, and what is wrong with it. They have no bytes.
    damaged: Vec<(usize, Error)>,
    /// Where the header and the table are in the file. They tell this image from others.
    pub head: Range<u64>,
}

impl Layout {
    /// Whether all values are whole numbers, also if their type is a float, as with BLANK.
    pub fn is_whole(&self) -> bool {
        !self.kind.is_float() && self.scale.0.fract() == 0.0 && self.scale.1.fract() == 0.0
    }

    /// What a caller knows about the image and its tiles, but not where they are.
    #[cfg(feature = "c")]
    pub(crate) fn face(&self) -> impl Hash + PartialEq {
        let shapes = (&self.grid.shape, &self.grid.tile, self.tiles.len());
        let types = (self.kind, self.values, self.is_whole());
        (self.hdu, shapes, self.codec, types, self.rice, self.unread)
    }

    /// Read the description of one HDU, counted from 0, or of the first one that holds pixels of an image. The search
    /// begins with the HDU number `first`, whose header is at byte `start`.
    pub fn read(disk: &Disk, wanted: Option<usize>, first: usize, start: u64, rules: Rules) -> Result<Layout> {
        let mut count = first;
        for hdu in hdus(disk, first, start) {
            let hdu = hdu?;
            count += 1;
            if wanted.is_some_and(|wanted| wanted != hdu.number) {
                continue;
            }
            match shape_of(&hdu)? {
                // For CFITSIO, this is an image without pixels.
                Some(_) if wanted.is_some() && rules == Rules::Standard && has_no_axes(&hdu)? => {
                    return Err(file_error!("HDU {} has no pixels{}", hdu.number, listed(disk)));
                }
                Some(shape) if wanted.is_some() || !shape.contains(&0) => {
                    let read = if hdu.header.is_table {
                        Layout::compressed
                    } else {
                        Layout::plain
                    };
                    return read(disk, &hdu, shape, rules);
                }
                None if wanted.is_some() => {
                    return Err(file_error!("HDU {} is not an image{}", hdu.number, listed(disk)));
                }
                _ => {}
            }
        }
        if start > 0 && count == first {
            return Err(file_error!("there is no FITS header at byte {start}"));
        }
        let wanted = wanted.map_or("an image".to_owned(), |wanted| format!("HDU {wanted}"));
        let listed = listed(disk);
        Err(file_error!(
            "the file ends after {count} HDUs, without {wanted}{listed}"
        ))
    }

    fn plain(disk: &Disk, hdu: &Hdu, shape: Vec<usize>, rules: Rules) -> Result<Layout> {
        let (header, start, hdu) = (&hdu.header, hdu.start + hdu.header.size, hdu.number);
        // They say so with a first axis of 0.
        if hdu == 0 && shape.ends_with(&[0]) && header.size("NAXIS", None)? > 0 && header.is_true("GROUPS") {
            return Err(file_error!("HDU {hdu} holds random groups"));
        }
        let (grid, kind) = (Grid::plain(shape), Kind::of_header(header, "BITPIX")?);
        let size = kind.size() as u64;
        // There can be parameters before the pixels, but never fewer than none. `shape` has checked that the size of
        // the image fits into 64 bits.
        let parameters = header.count("PCOUNT", 0)?.max(0) as u64;
        let first = parameters.saturating_mul(size).saturating_add(start);
        check_end(disk, &grid, first.saturating_add(grid.size() as u64 * size))?;
        let (scale, unread) = scale(header, false, rules);
        // It means nothing for floats.
        let card = header.values("BLANK").last().filter(|_| !kind.is_float());
        let blank = card.and_then(|text| text.parse().ok());
        let is_unread = blank.is_none() && card.is_some_and(|text| !is_empty(text));
        let tile = |i| {
            let (y, x) = (
                i / grid.across() * grid.tile_height,
                i % grid.across() * grid.tile_width,
            );
            Tile {
                start: first + (y * grid.width + x) as u64 * size,
                len: (grid.pixels(i) as u64 * size) as u32, // a tile has at most `PLAIN_TILE` pixels
                coding: Coding::Plain(kind),
            }
        };
        Ok(Layout {
            hdu,
            is_compressed: false,
            codec: None,
            kind,
            values: type_of_values(kind, scale, blank.is_some()),
            scalings: Scalings::Same(Scaling { blank, ..Scaling::NONE }),
            scale,
            unread: unread | if is_unread { UNREAD_BLANK } else { 0 },
            rice: Rice::DEFAULT,
            dither: None,
            tiles: (0..grid.tiles()).map(tile).collect(),
            span: first..first + grid.size() as u64 * size,
            with_rice: 0,
            damaged: Vec::new(),
            grid,
            head: start - header.size..start,
        })
    }

    fn compressed(disk: &Disk, hdu: &Hdu, shape: Vec<usize>, rules: Rules) -> Result<Layout> {
        let (header, start, hdu) = (&hdu.header, hdu.start + hdu.header.size, hdu.number);
        let (row_size, rows) = (header.size("NAXIS1", None)?.max(1), header.size("NAXIS2", None)?);
        // Without these keywords, every row of the image is a tile.
        let tile = (0..shape.len()).map(|i| {
            let default = if i + 1 == shape.len() { shape[i] } else { 1 };
            header.size(&Numbered::new("ZTILE", shape.len() - i), Some(default as u64))
        });
        let tile: Vec<u64> = tile.collect::<Result<_>>()?;
        if tile.contains(&0) {
            return Err(file_error!("a tile has no pixels"));
        }
        // As in CFITSIO, an axis without pixels has one tile, unless the tiles have a length of 1.
        let count = |(&side, &tile): (&usize, &u64)| {
            if side == 0 {
                u64::from(tile > 1)
            } else {
                (side as u64).div_ceil(tile)
            }
        };
        let count = shape.iter().zip(&tile).map(count).try_fold(1, u64::checked_mul);
        if count != Some(rows) || rows == 0 || rows > u64::from(u32::MAX) {
            return Err(file_error!(
                "the table should have a row for every tile, but it has {rows}"
            ));
        }
        let table_size = row_size.saturating_mul(rows);
        let table = disk.read_alone(start..start.saturating_add(table_size))?;
        let mut tiles = Vec::new();
        let no_memory = |_| file_error!("there is no memory for a table of {rows} tiles");
        tiles.try_reserve_exact(rows as usize).map_err(no_memory)?;
        let grid = Grid::compressed(shape, tile.iter().map(|&tile| tile as usize).collect());
        let end = start
            .saturating_add(table_size)
            .saturating_add(header.count("PCOUNT", 0)?.max(0) as u64);
        check_end(disk, &grid, end)?;
        let (rice, (scale, unread)) = (rice(header)?, scale(header, true, rules));
        let heap = start.saturating_add(header.size("THEAP", Some(table_size))?);
        let row_size = row_size as usize;
        let columns = Columns::new(header, rice, heap, &table[..row_size], scale.1, rules)?;
        let mut damaged = columns.tiles(&table, row_size, &grid, disk.size, &mut tiles);
        // When this is true for all tiles, the header is wrong, and nobody should make room for the pixels it promises.
        if damaged.len() > MOST_DAMAGED || !damaged.is_empty() && damaged.len() == tiles.len() {
            return Err(damaged.swap_remove(0).1);
        }
        let (bytes, span) = together(&tiles);
        // If tiles could share bytes, a small file could claim any number of pixels.
        if bytes > disk.size {
            return Err(file_error!("the tiles overlap"));
        }
        let has_blank = match rules {
            Rules::Cfitsio => header.first_integer("BLANK").is_some(),
            Rules::Standard => columns.blank.is_some() || columns.blanks.is_some(),
        };
        Ok(Layout {
            hdu,
            grid,
            is_compressed: true,
            codec: Some(columns.codec),
            kind: columns.kind,
            values: type_of_values(columns.kind, scale, has_blank),
            scale,
            unread: unread | if columns.is_blank_unread { UNREAD_BLANK } else { 0 },
            rice,
            dither: Dither::new(header, columns.is_quantized)?,
            scalings: Scalings::Table {
                rows: table,
                row_size,
                columns,
            },
            span,
            with_rice: tiles.iter().filter(|tile| tile.coding == Coding::Rice).count(),
            tiles,
            damaged,
            head: start - header.size..start + table_size,
        })
    }

    /// A tile that somebody wants to read. When its row in the table is damaged, that is an error only now.
    pub fn tile(&self, tile: usize) -> Result<&Tile> {
        match self.damaged.binary_search_by_key(&tile, |(tile, _)| *tile) {
            Ok(i) => Err(self.damaged[i].1.clone()),
            Err(_) => Ok(&self.tiles[tile]),
        }
    }

    /// Whether somebody can have the pixels as numbers of this type. Stored numbers come in their own type, and values
    /// as floats or in the type of the image.
    pub fn check_type(&self, to: Type, is_raw: bool) -> Result<()> {
        let (stored, values) = (self.kind.into(), self.values);
        let text = match is_raw {
            true if to != stored => format!("the stored numbers of this image are {stored}, and not {to}"),
            false if !to.is_float() && to != values => {
                let other = if values.is_float() {
                    String::new()
                } else {
                    format!("{values}, ")
                };
                format!("this image can be read as {other}float32 or float64, and not as {to}")
            }
            _ => return Ok(()),
        };
        Err(Error::Argument(text))
    }

    /// Whether the image is large enough for boxes of this shape.
    fn fits(&self, shape: &[usize]) -> bool {
        let image = &self.grid.shape;
        let fits = |(&side, &most): (&usize, &usize)| side <= most && (side > 0 || most == 0);
        shape.len() == image.len() && shape.iter().zip(image).all(fits)
    }

    /// Whether a box lies inside of an image that is large enough for it.
    fn is_inside(&self, start: &[i64], shape: &[usize]) -> bool {
        let mut sides = start.iter().zip(self.grid.shape.iter().zip(shape));
        sides.all(|(&at, (&most, &side))| (0..=(most - side) as i64).contains(&at))
    }

    /// Whether these boxes lie inside of the image. Only an image without pixels has boxes without any.
    pub fn check_boxes(&self, starts: &[i64], shape: &[usize]) -> Result<()> {
        let each = starts.chunks(shape.len().max(1)).enumerate();
        self.check_each(each, shape)
    }

    /// The same for some of the boxes of a request, with their numbers.
    pub(crate) fn check_each<'s>(
        &self,
        mut boxes: impl Iterator<Item = (usize, &'s [i64])>,
        shape: &[usize],
    ) -> Result<()> {
        self.check_sides(shape)?;
        let is_outside = |(_, start): &(usize, &[i64])| start.len() != shape.len() || !self.is_inside(start, shape);
        let Some((i, start)) = boxes.find(is_outside) else {
            return Ok(());
        };
        let at: Vec<String> = start.iter().map(i64::to_string).collect();
        Err(Error::Argument(format!(
            "box {i} at ({}) with {} pixels {} the image of {}",
            at.join(", "),
            by(shape),
            OUTSIDE[0],
            by(&self.grid.shape)
        )))
    }

    /// Whether boxes of this shape have as many axes as the image.
    pub(crate) fn check_axes(&self, shape: &[usize]) -> Result<()> {
        if shape.len() == self.grid.shape.len() {
            return Ok(());
        }
        let (shape, image) = (by(shape), by(&self.grid.shape));
        let text = format!("boxes of {shape} pixels do not have as many axes as an image of {image}");
        Err(Error::Argument(text))
    }

    fn check_sides(&self, shape: &[usize]) -> Result<()> {
        self.check_axes(shape)?;
        if self.fits(shape) {
            return Ok(());
        }
        let (what, image) = (by(shape), by(&self.grid.shape));
        let are_empty = shape
            .iter()
            .zip(&self.grid.shape)
            .any(|(&side, &most)| side == 0 && most > 0);
        Err(Error::Argument(match are_empty {
            true => format!("boxes of {what} pixels have none"),
            false => format!("boxes of {what} pixels {} an image of {image}", OUTSIDE[1]),
        }))
    }

    /// Where the file has what these boxes need, in its order. Compressed tiles count as a whole. Ranges that are
    /// closer than `gap` become one.
    pub fn ranges_of(&self, starts: &[i64], shape: &[usize], gap: u64) -> Result<Vec<Range<u64>>> {
        self.check_boxes(starts, shape)?;
        let (mut places, mut ranges) = (places(&self.grid, starts, shape), Vec::new());
        places.sort_unstable_by_key(|place| place.y);
        walk(
            &self.grid,
            &places,
            shape.last().copied().unwrap_or(0),
            |tile, _, segments| {
                tiles::locate(self, tile, segments, &mut ranges);
                Ok(())
            },
        )?;
        Ok(merge(ranges, gap))
    }

    /// Bytes of memory that all of this takes.
    pub fn memory(&self) -> usize {
        let table = match &self.scalings {
            Scalings::Same(_) => 0,
            Scalings::Table { rows, .. } => rows.memory(),
        };
        self.tiles.len() * size_of::<Tile>() + table
    }

    /// What a pixel is that has 0 in its tile.
    pub fn value_of_zero(&self, is_raw: bool) -> f64 {
        if is_raw { 0.0 } else { self.scale.1 }
    }

    /// What turns the stored integers of a tile into values, or into the numbers to which BSCALE and BZERO apply.
    pub fn scaling(&self, tile: usize, is_raw: bool) -> Scaling {
        let how = match &self.scalings {
            Scalings::Same(how) => *how,
            Scalings::Table {
                rows,
                row_size,
                columns,
            } => columns.scaling_of(&rows[tile * row_size..][..*row_size]),
        };
        if is_raw || self.scale == (1.0, 0.0) {
            return how;
        }
        let (scale, zero) = self.scale;
        let (scale, zero, mut blank) = (how.scale * scale, how.zero * scale + zero, how.blank);
        let mut shift = 0;
        if let Coding::Plio { shift: added } = self.tiles[tile].coding {
            shift = added;
            blank = blank.map(|blank| blank + i64::from(shift));
        }
        Scaling {
            scale,
            zero: zero - f64::from(shift),
            blank,
        }
    }
}

/// The number of bytes in these tiles, and the range of the file that holds all of them.
fn together(tiles: &[Tile]) -> (u64, Range<u64>) {
    let (mut bytes, mut first, mut last) = (0, u64::MAX, 0);
    for tile in tiles {
        let Range { start, end } = tile.range();
        (bytes, first, last) = (bytes + end - start, first.min(start), last.max(end));
    }
    (bytes, first.min(last)..last)
}

/// Refuse a file that was cut off in the data of an image, also when the pixels that somebody wants are still there.
fn check_end(disk: &Disk, grid: &Grid, end: u64) -> Result<()> {
    if end > disk.size && grid.size() > 0 {
        return Err(file_error!(
            "the file ends at byte {}, in the middle of the image",
            disk.size
        ));
    }
    Ok(())
}

/// The axes of the image in an HDU, the fastest one last, or None if there is no image.
pub(crate) fn shape_of(hdu: &Hdu) -> Result<Option<Vec<usize>>> {
    if !hdu.header.is_image() {
        return Ok(None);
    }
    let (name, most) = axes_of(hdu);
    shape(&hdu.header, name, most).map(Some)
}

/// The keyword with the number of axes of an image, and how many there can be.
fn axes_of(hdu: &Hdu) -> (&'static str, usize) {
    match hdu.header.is_table {
        false => ("NAXIS", MOST_AXES),
        true => ("ZNAXIS", MOST_COMPRESSED_AXES),
    }
}

/// Many files begin with such an HDU, which holds nothing but a header.
fn has_no_axes(hdu: &Hdu) -> Result<bool> {
    Ok(hdu.header.size(axes_of(hdu).0, None)? == 0)
}

/// The same from keywords that begin with this name. An image without any axes has one that is empty.
fn shape(header: &Header, name: &str, most: usize) -> Result<Vec<usize>> {
    let axes = header.size(name, None)?;
    if axes > most as u64 {
        return Err(file_error!(
            "{name} = {axes}, but an image can have {most} axes at most"
        ));
    }
    let shape: Vec<u64> = (1..=axes as usize)
        .rev()
        .map(|axis| header.size(&Numbered::new(name, axis), None))
        .collect::<Result<_>>()?;
    let bytes = shape
        .iter()
        .try_fold(size_of::<f64>() as u64, |size, &side| size.checked_mul(side.max(1)));
    if bytes.is_none_or(|bytes| bytes > i64::MAX as u64) {
        return Err(file_error!("an image of {shape:?} pixels is larger than any file"));
    }
    if shape.is_empty() {
        return Ok(vec![0]);
    }
    Ok(shape.into_iter().map(|side| side as usize).collect())
}

/// Whether a card has no value, or an empty text.
fn is_empty(value: &str) -> bool {
    value.trim_matches(['\'', ' ']).is_empty()
}

/// BSCALE and BZERO, and which of them [nobody can read](Layout::unread). The last card with such a name counts for a
/// plain image, and the first one for a compressed image.
fn scale(header: &Header, is_compressed: bool, rules: Rules) -> ((f64, f64), i32) {
    let mut unread = 0;
    let mut find = |name, none, bit| {
        let mut cards = header
            .values(name)
            .filter(|text| rules == Rules::Cfitsio || !is_empty(text));
        let (text, read): (_, fn(&str) -> Option<f64>) = if is_compressed {
            (cards.next(), loose_number)
        } else {
            (cards.last(), number)
        };
        let found = text.and_then(read);
        if found.is_none() && text.is_some_and(|text| !is_empty(text)) {
            unread |= bit;
        }
        found.unwrap_or(none)
    };
    let scale = (find("BSCALE", 1.0, UNREAD_SCALE), find("BZERO", 0.0, UNREAD_ZERO));
    (scale, unread)
}

/// The type that can hold the values of an image. Integers become others when BZERO only moves them into the range of
/// that type, and floats when anything else scales them or when some can be missing.
fn type_of_values(kind: Kind, (scale, zero): (f64, f64), has_blank: bool) -> Type {
    if kind.is_float() || !has_blank && (scale, zero) == (1.0, 0.0) {
        return kind.into();
    }
    // CFITSIO is as generous as this.
    let is_near = |number: f64| (zero - number).abs() < 1e-5;
    match kind {
        Kind::U8 if !has_blank && (scale, zero) == (1.0, -128.0) => Type::I8,
        Kind::I16 if !has_blank && scale == 1.0 && is_near(32_768.0) => Type::U16,
        Kind::I32 if !has_blank && scale == 1.0 && is_near(2_147_483_648.0) => Type::U32,
        Kind::I64 if !has_blank && (scale, zero) == (1.0, UNSIGNED) => Type::U64,
        Kind::U8 | Kind::I16 => Type::F32,
        _ => Type::F64,
    }
}

/// A parameter of the codec. The header gives it a name, in letters of any size, or else its place counts.
fn parameter(header: &Header, wanted: &str, place: usize) -> Result<Option<i64>> {
    let name = |i: usize| header.text(&Numbered::new("ZNAME", i));
    let named = (1..=9).find(|&i| name(i).is_some_and(|name| name.eq_ignore_ascii_case(wanted)));
    let place = named.or_else(|| Some(place).filter(|&place| name(place).is_none()));
    let Some(place) = place else { return Ok(None) };
    let keyword = Numbered::new("ZVAL", place);
    match header.text(&keyword) {
        // Astropy writes this for SMOOTH if somebody has said `True`.
        Some("T") => Ok(Some(1)),
        Some("F") => Ok(Some(0)),
        _ => header.integer(&keyword),
    }
}

/// The parameters of RICE_1. Files with another codec have none, and get the defaults.
fn rice(header: &Header) -> Result<Rice> {
    if !matches!(header.text("ZCMPTYPE"), Some("RICE_1" | "RICE_ONE")) {
        return Ok(Rice::DEFAULT);
    }
    let block = parameter(header, "BLOCKSIZE", 1)?.unwrap_or(Rice::DEFAULT.block.into());
    let bytepix = parameter(header, "BYTEPIX", 2)?.unwrap_or(Rice::DEFAULT.bytepix.into());
    if ![16, 32].contains(&block) || ![1, 2, 4].contains(&bytepix) {
        return Err(file_error!(
            "RICE_1 with BLOCKSIZE = {block} and BYTEPIX = {bytepix} is not supported"
        ));
    }
    Ok(Rice {
        bytepix: bytepix as i32,
        block: block as i32,
    })
}

/// How to read a tile from its row of the table.
struct Columns {
    /// One of [`CODECS`].
    codec: &'static CStr,
    heap: u64,
    /// The column COMPRESSED_DATA, and how the tiles in it are stored.
    compressed: Option<(Column, Coding)>,
    /// Another column, for the tiles that the codec could not compress.
    other: Option<(Column, Coding)>,
    rice: Rice,
    scale: Number,
    zero: Number,
    /// The value of missing pixels, which can also be different from tile to tile.
    blank: Option<i64>,
    blanks: Option<Column>,
    /// Whether there should be such a value, and nobody can read it.
    is_blank_unread: bool,
    /// Bytes of a stored integer.
    int_size: usize,
    kind: Kind,
    /// Whether integers stand for floats.
    is_quantized: bool,
    /// Whether the rows say what the integers of a tile mean, for the tiles in each of the two columns.
    has_scaling: [bool; 2],
    /// Whether the second column, if there is one, can say where the bytes of a tile are.
    other_is_sound: bool,
}

/// The tiles as nearly all of them are: the codec has packed them, nothing is wrong with them, and they have more bytes
/// than the largest one needs. That is much quicker to see than what is wrong with any other.
struct Usual {
    column: Column,
    /// Bytes for each thing that the column counts.
    size: u64,
    coding: Coding,
    heap: u64,
    least: u64,
    /// Bytes in the file from the start of the heap on.
    room: u64,
}

impl Usual {
    /// Add the tile of a row, or else say that it is an unusual one.
    #[inline(always)]
    fn add(&self, row: &[u8], tiles: &mut Vec<Tile>) -> bool {
        let Some((count, offset)) = self.column.descriptor(row) else {
            return false;
        };
        let len = count.saturating_mul(self.size);
        let is_usual = len >= self.least && len <= LONGEST_TILE && offset <= self.room && len <= self.room - offset;
        if is_usual {
            tiles.push(Tile {
                start: self.heap + offset,
                len: len as u32,
                coding: self.coding,
            });
        }
        is_usual
    }
}

/// A number that has a column in the table, or a keyword when it is the same for all tiles.
#[derive(Clone, Copy)]
enum Number {
    Column(Column),
    Same(f64),
}

impl Number {
    fn get(&self, row: &[u8]) -> Option<f64> {
        match self {
            Number::Column(column) => column.number(row),
            Number::Same(number) => Some(*number),
        }
    }
}

impl Columns {
    /// All rows are like the first one. `zero` is BZERO.
    fn new(header: &Header, rice: Rice, heap: u64, first: &[u8], zero: f64, rules: Rules) -> Result<Columns> {
        let columns = header.columns()?;
        let column = |name: &str| columns.get(name).copied();
        let number = |name: &str| {
            let same = || header.first_number(name).map(Number::Same);
            column(name).map(Number::Column).or_else(same)
        };
        let (kind, scale) = (Kind::of_header(header, "ZBITPIX")?, number("ZSCALE"));
        let is_quantized = kind.is_float() && scale.is_some() && header.text("ZQUANTIZ") != Some("NONE");
        let floats = kind.is_float() && !is_quantized;
        let name = match header.text("ZCMPTYPE") {
            Some("RICE_ONE") => "RICE_1",
            name => name.unwrap_or("a missing ZCMPTYPE"),
        };
        let codec = CODECS.into_iter().find(|codec| codec.to_bytes() == name.as_bytes());
        let codec = codec.ok_or_else(|| file_error!("{name} is not supported"))?;
        let coding = match name {
            "RICE_1" => Coding::Rice,
            "GZIP_1" | "GZIP_2" => Coding::Gzip {
                shuffled: name == "GZIP_2",
                floats,
            },
            "BZIP2_1" => Coding::Bzip2(if is_quantized { Kind::I32 } else { kind }),
            "PLIO_1" => Coding::Plio {
                shift: match kind {
                    Kind::I16 | Kind::I32 if zero == f64::from(PLIO_SHIFT) => PLIO_SHIFT,
                    _ => 0,
                },
            },
            "HCOMPRESS_1" => Coding::Hcompress {
                wide: !matches!(kind, Kind::U8 | Kind::I16),
                smooth: parameter(header, "SMOOTH", 2)?.unwrap_or(0) != 0,
            },
            _ => Coding::Plain(if is_quantized { Kind::I32 } else { kind }),
        };
        let can_hold = match coding {
            Coding::Gzip { .. } | Coding::Plain(_) => true,
            Coding::Bzip2(kind) => kind.size() <= 4, // as in CFITSIO
            // Without a scale, the integers are the floats: Astropy writes that for quantize_level=0.
            _ => kind != Kind::I64,
        };
        if !can_hold {
            let bitpix = header.text("ZBITPIX").unwrap_or_default();
            return Err(file_error!("{name} cannot hold the numbers of ZBITPIX = {bitpix}"));
        }
        let int_size = match coding {
            Coding::Rice => rice.bytepix as usize,
            Coding::Gzip { .. } | Coding::Bzip2(_) | Coding::Plain(_) if !is_quantized => kind.size(),
            _ => 4,
        };
        // Until May 2011, CFITSIO stored the floats of a tile as they are when it could not turn them into integers,
        // and it still stores whole images in this way. Now it packs such floats with GZIP.
        let plain = column("UNCOMPRESSED_DATA").and_then(|column| Some((column, Coding::Plain(column.elements?))));
        let packed = Coding::Gzip {
            shuffled: false,
            floats: true,
        };
        let packed = column("GZIP_COMPRESSED_DATA").map(|column| (column, packed));
        // What the first card says, and whether it says anything.
        let marks = ["ZBLANK", "BLANK"].map(|name| {
            let text = header.values(name).next().unwrap_or_default();
            if rules == Rules::Standard && is_empty(text) {
                return (None, false);
            }
            let mark = text.parse().ok().or_else(|| Some(loose_number(text)? as i64));
            (mark, !text.is_empty())
        });
        let (blank, blanks) = (marks[0].0.or(marks[1].0), column("ZBLANK"));
        let columns = Columns {
            codec,
            heap,
            compressed: column("COMPRESSED_DATA").map(|column| (column, coding)),
            other: plain.or(packed.filter(|_| kind.is_float())),
            rice,
            scale: scale.unwrap_or(Number::Same(1.0)),
            zero: number("ZZERO").unwrap_or(Number::Same(0.0)),
            blank,
            blanks,
            is_blank_unread: !floats && blank.is_none() && blanks.is_none() && (marks[0].1 || marks[1].1),
            int_size,
            kind,
            is_quantized,
            has_scaling: [false; 2],
            other_is_sound: false,
        };
        Ok(Columns {
            has_scaling: [false, true].map(|is_other| columns.scaling(first, is_other).is_some()),
            other_is_sound: Columns::find(first, columns.other).is_some(),
            ..columns
        })
    }

    /// Add the tiles of all rows, and return which of them are damaged, but not many more than an image may have.
    fn tiles(
        &self,
        table: &[u8],
        row_size: usize,
        grid: &Grid,
        file_size: u64,
        tiles: &mut Vec<Tile>,
    ) -> Vec<(usize, Error)> {
        let mut damaged = Vec::new();
        if grid.tiles() == 0 {
            return damaged;
        }
        let usual = self.usual(grid.pixels(0) as u64, file_size);
        let mut rows = table.chunks_exact(row_size).take(grid.tiles()).enumerate();
        while damaged.len() <= MOST_DAMAGED {
            let next = match &usual {
                Some(usual) => rows.find(|(_, row)| !usual.add(row, tiles)),
                None => rows.next(),
            };
            let Some((i, row)) = next else { break };
            let tile = self.tile(row, grid.pixels(i) as u64, file_size);
            tiles.push(tile.unwrap_or_else(|error| {
                damaged.push((i, file_error!("tile {i}: {error}")));
                Tile::without_bytes(self.heap)
            }));
        }
        damaged
    }

    /// How many bytes so many pixels need at least. Every pixel takes some room, so no header can claim more of them
    /// than the file has bytes for.
    fn least(&self, coding: Coding, pixels: u64) -> Result<u64> {
        Ok(match coding {
            Coding::Rice => self.rice.least_bits(pixels).div_ceil(8),
            Coding::Plain(kind) => pixels * kind.size() as u64,
            Coding::Gzip { .. } => pixels.div_ceil(MOST_INFLATION),
            Coding::Plio { .. } => Kind::I16.size() as u64 * pixels.div_ceil(LONGEST_RUN),
            _ if pixels > LARGEST_TILE => {
                return Err(file_error!("{pixels} pixels are too many for one tile"));
            }
            Coding::Bzip2(_) => pixels.div_ceil(MOST_BZIP2_INFLATION),
            Coding::Hcompress { .. } => hcompress::LEAST_BYTES,
        })
    }

    /// What nearly all tiles are like if none has more pixels than this, unless something is unusual about the columns.
    fn usual(&self, pixels: u64, file_size: u64) -> Option<Usual> {
        let (column, coding) = self.compressed?;
        (self.other_is_sound && self.has_scaling[0]).then_some(())?;
        Some(Usual {
            column,
            size: column.size_of_elements(),
            coding,
            heap: self.heap,
            least: self.least(coding, pixels).ok()?.max(1),
            room: file_size.checked_sub(self.heap)?,
        })
    }

    /// Where a column says that the bytes of a tile are: their number, and the first one in the heap. There can be
    /// none.
    fn find(row: &[u8], place: Option<(Column, Coding)>) -> Option<(u64, u64)> {
        let Some((column, _)) = place else { return Some((0, 0)) };
        let (count, offset) = column.descriptor(row)?;
        Some((count.saturating_mul(column.size_of_elements()), offset))
    }

    /// The tile of a row.
    fn tile(&self, row: &[u8], pixels: u64, file_size: u64) -> Result<Tile> {
        let unreadable = || file_error!("its row in the table cannot be read");
        let find = |place| Columns::find(row, place).ok_or_else(unreadable);
        let (compressed, other) = (find(self.compressed)?, find(self.other)?);
        let is_other = compressed.0 == 0;
        let ((len, offset), place) = if is_other {
            (other, self.other)
        } else {
            (compressed, self.compressed)
        };
        let coding = place.filter(|_| len > 0).map(|(_, coding)| coding);
        let coding = coding.ok_or_else(|| file_error!("it has no data"))?;
        if len < self.least(coding, pixels)? || len > LONGEST_TILE {
            return Err(file_error!("{len} bytes cannot hold {pixels} pixels"));
        }
        let start = self.heap.saturating_add(offset);
        if start.saturating_add(len) > file_size {
            return Err(file_error!("it reaches past the end of the file"));
        }
        if !self.has_scaling[usize::from(is_other)] {
            return Err(unreadable());
        }
        let len = len as u32;
        Ok(Tile { start, len, coding })
    }

    /// What the integers of a tile mean that has this row.
    fn scaling_of(&self, row: &[u8]) -> Scaling {
        let is_other = Columns::find(row, self.compressed).is_none_or(|(len, _)| len == 0);
        // A row without this has no tile.
        self.scaling(row, is_other).unwrap_or(Scaling::NONE)
    }

    fn scaling(&self, row: &[u8], is_other: bool) -> Option<Scaling> {
        let (scale, zero) = if is_other {
            (1.0, 0.0)
        } else {
            (self.scale.get(row)?, self.zero.get(row)?)
        };
        let blank = match self.blanks {
            Some(column) => Some(column.number(row)? as i64),
            None => self.blank,
        };
        let blank = match self.int_size {
            8 => blank,
            // CFITSIO does not know a number that is larger than this.
            size => blank
                .and_then(|blank| i32::try_from(blank).ok())
                .map(|blank| wrap(blank as u32, size as i32).into()),
        };
        Some(Scaling { scale, zero, blank })
    }
}

/// The sides of a box or an image, for people.
pub(crate) fn by(shape: &[usize]) -> String {
    let sides: Vec<String> = shape.iter().map(usize::to_string).collect();
    sides.join(" x ")
}
