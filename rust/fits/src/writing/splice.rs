//! Files made of parts of other files, so that an HDU that stays the same keeps all of its bytes.

use std::fs;
use std::io;
use std::ops::Range;

use bolide_base::publish::Draft;
use bolide_base::system::FileExt;
use bolide_base::{Error, Result, copying, file, pool};

use super::check_source;
use super::edit::Out;
use crate::Fits;
use crate::fits::{CUT_OFF, Kind};
use crate::tables::copy_cells;

/// What comes next in a new file.
pub enum Piece {
    /// These bytes.
    Bytes(Vec<u8>),
    /// What a FITS file has in this range, or from here to its end.
    Part {
        /// The file that has them.
        path: String,
        /// The first byte.
        from: u64,
        /// The one before which they end, or None for the end of the file.
        to: Option<u64>,
    },
    /// Rows of a new table, whose cells come from the same rows of others.
    Rows {
        /// How many rows there are.
        count: usize,
        /// The tables with the cells.
        tables: Vec<Rows>,
        /// The cells of a new row, in this order.
        cells: Vec<Cells>,
    },
}

/// The rows of a table: where the first one is, and the bytes of each.
pub struct Rows {
    /// The file that has them.
    pub path: String,
    /// Where the first row begins.
    pub from: u64,
    /// The bytes of a row.
    pub size: usize,
}

/// Some bytes that every row of a table has at the same place.
pub struct Cells {
    /// Which of the tables.
    pub table: usize,
    /// Where they begin in a row.
    pub start: usize,
    /// How many bytes these are.
    pub size: usize,
}

/// So many bytes of rows are read at once.
const AT_ONCE: usize = 256 << 10;
/// So many of them get all of their cells before the next ones do, because they stay in the nearest cache.
const NEAR: usize = 16 << 10;

/// Where an HDU is in its file, and its header.
#[derive(Hash)]
pub struct Place {
    /// Where its header begins.
    pub start: u64,
    /// Where its data begin, and where the next HDU does.
    pub data: Range<u64>,
    /// The bytes of its header, up to where the data begin.
    pub header: Vec<u8>,
}

/// The places of all HDUs, in the bytes of the FITS file, which are others than those on the disk if it is packed.
pub fn places(fits: &Fits) -> Result<Vec<Place>> {
    let count = fits.count()?;
    let first = fits.first() as i64;
    let place = |index: usize| {
        let hdu = fits.hdu(index as i64 - first, "layout")?;
        Ok(Place {
            start: hdu.start,
            data: hdu.data.clone(),
            header: fits.source().read_range(hdu.start..hdu.data.start)?,
        })
    };
    (0..count).map(place).collect()
}

/// Where the last HDU ends, which can be behind the end of a file that is cut off.
fn ends_at(fits: &Fits) -> Result<u64> {
    let last = fits.count()? as i64 - 1 - fits.first() as i64;
    Ok(fits.hdu(last, "layout")?.data.end)
}

/// If the file ends within the last record of the HDU that ends here, and all of its data are there: the byte that
/// fills this record.
fn only_lacks_fill(fits: &Fits, end: u64) -> Result<Option<u8>> {
    let size = fits.source().size();
    let last = fits.hdu(fits.count()? as i64 - 1 - fits.first() as i64, "layout")?;
    let rows = last.row.saturating_mul(last.rows);
    let (data, fill) = match last.kind {
        Kind::Image => (last.heap.saturating_add(last.heap_size), 0),
        Kind::AsciiTable => (rows, b' '),
        _ => (rows.saturating_add(last.integer(b"PCOUNT").unwrap_or(i64::MAX)), 0),
    };
    let is_whole = last.data.end == end && last.data.start.saturating_add_signed(data) <= size;
    Ok(is_whole.then_some(fill))
}

/// Create a file of these pieces, or put them behind what a file has already. After an error, nothing is left of them.
pub fn assemble(path: &str, pieces: &[Piece], at_end: bool) -> Result<()> {
    if at_end {
        let out = Out::open(path)?;
        return out.grow(|at| {
            End {
                file: &out.file,
                path,
                at,
            }
            .write_all(pieces)
        });
    }
    let failed = |error: io::Error| Error::io(path.as_ref(), &error);
    let (draft, file) = Draft::with_its_name(path.as_ref()).map_err(failed)?;
    let mut end = End {
        file: &file,
        path,
        at: 0,
    };
    end.write_all(pieces)?;
    draft.publish(file, false).map_err(failed)
}

/// Where a file grows.
struct End<'a> {
    file: &'a fs::File,
    path: &'a str,
    at: u64,
}

impl End<'_> {
    fn failed(&self, error: &io::Error) -> Error {
        Error::io(self.path.as_ref(), error)
    }

    fn write_all(&mut self, pieces: &[Piece]) -> Result<()> {
        pieces.iter().try_for_each(|piece| match piece {
            Piece::Bytes(bytes) => self.write(bytes),
            Piece::Part { path, from, to } => self.copy(path, *from, *to),
            Piece::Rows { count, tables, cells } => self.write_rows(*count, tables, cells),
        })
    }

    fn write(&mut self, bytes: &[u8]) -> Result<()> {
        self.file
            .write_all_at(bytes, self.at)
            .map_err(|error| self.failed(&error))?;
        self.at += bytes.len() as u64;
        Ok(())
    }

    fn copy(&mut self, path: &str, from: u64, to: Option<u64>) -> Result<()> {
        let fits = Fits::open_path(path)?;
        let source = fits.source();
        let size = source.size();
        if to.is_none() && from > size && from == ends_at(&fits)? {
            // Nothing is behind an HDU that is itself cut off.
            return Ok(());
        }
        let mut range = from..to.unwrap_or(size);
        let mut fill = Vec::new();
        if range.end > size && range.start <= size {
            let Some(byte) = only_lacks_fill(&fits, range.end)? else {
                return Err(Error::File(format!(
                    "{path}: {CUT_OFF} data through offset {} but the file holds only {size} bytes",
                    range.end
                )));
            };
            fill.resize((range.end - size) as usize, byte);
            range.end = size;
        }
        file::check(&range, size)?;
        let Some(file) = fits.file().filter(|_| source.version().is_some()) else {
            // It was packed as a whole, and is in memory now.
            return self.write(&[&source.read_range(range)?[..], &fill].concat());
        };
        copying::copy(file.file(), range.clone(), self.file, self.at, pool::available())
            .map_err(|error| self.failed(&error))?;
        check_source(&fits, self.file)?;
        self.at += range.end - range.start;
        self.write(&fill)
    }

    fn write_rows(&mut self, count: usize, tables: &[Rows], cells: &[Cells]) -> Result<()> {
        let is_inside = |cells: &Cells| {
            let end = cells.start.checked_add(cells.size);
            end.zip(tables.get(cells.table))
                .is_some_and(|(end, table)| end <= table.size)
        };
        if !cells.iter().all(is_inside) {
            return Err(Error::Argument("some of the cells are outside of their rows".into()));
        }
        let files: Vec<Fits> = tables
            .iter()
            .map(|table| Fits::open(&table.path))
            .collect::<Result<_>>()?;
        for (table, file) in tables.iter().zip(&files) {
            let bytes = (count as u64).checked_mul(table.size as u64);
            let end = bytes.and_then(|bytes| bytes.checked_add(table.from));
            file::check(&(table.from..end.unwrap_or(u64::MAX)), file.source().size())?;
        }
        let size = cells
            .iter()
            .try_fold(0, |size: usize, cells| size.checked_add(cells.size));
        let end = size.and_then(|size| (count as u64).checked_mul(size as u64)?.checked_add(self.at));
        let Some(size) = size.filter(|_| end.is_some()) else {
            return Err(Error::Argument("no file can hold so many rows of this length".into()));
        };
        if size == 0 {
            return Ok(());
        }
        let longest = tables.iter().map(|table| table.size).fold(size, usize::max);
        let (at_once, near) = ((AT_ONCE / longest).max(1), (NEAR / longest).max(1));
        let rooms = tables.iter().map(|table| zeros(at_once.min(count) * table.size));
        let mut room: Vec<Vec<u8>> = rooms.collect::<Result<_>>()?;
        let mut out = zeros(at_once.min(count) * size)?;
        for first in (0..count).step_by(at_once) {
            let rows = at_once.min(count - first);
            for ((table, file), room) in tables.iter().zip(&files).zip(&mut room) {
                let at = table.from + (first * table.size) as u64;
                file.source().read_at(&mut room[..rows * table.size], at)?;
            }
            let out = &mut out[..rows * size];
            for (block, out) in out.chunks_mut(near * size).enumerate() {
                let mut place = 0;
                for cells in cells {
                    let row = tables[cells.table].size;
                    let from = &room[cells.table][block * near * row + cells.start..];
                    copy_cells(from, row, &mut out[place..], size, cells.size);
                    place += cells.size;
                }
            }
            self.write(out)?;
        }
        files.iter().try_for_each(|fits| check_source(fits, self.file))
    }
}

/// Memory for so many bytes, if there is any.
fn zeros(size: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let taken = bytes.try_reserve_exact(size);
    taken.map_err(|_| Error::Memory(format!("there is no room for rows of {size} bytes")))?;
    bytes.resize(size, 0);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_of_two_tables_become_rows() {
        let folder = std::env::temp_dir();
        let name = |name: &str| {
            folder
                .join(format!("torchfits-splice-{}-{name}", std::process::id()))
                .display()
                .to_string()
        };
        // Any FITS file has bytes that can be taken for rows.
        let mut header = String::new();
        for card in [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
        ] {
            header += &format!("{card:80}");
        }
        header += &format!("{:80}", "END");
        let mut bytes = format!("{header:2880}").into_bytes();
        bytes.extend((0..40_000u32).map(|i| (i % 251) as u8));
        let (a, b, new) = (name("a"), name("b"), name("new"));
        std::fs::write(&a, &bytes).unwrap();
        std::fs::write(&b, &bytes).unwrap();
        let tables = |from| {
            let a = Rows {
                path: a.clone(),
                from,
                size: 50,
            };
            vec![
                a,
                Rows {
                    path: b.clone(),
                    from: 2880,
                    size: 7,
                },
            ]
        };
        let cells = |start| {
            vec![
                Cells {
                    table: 0,
                    start: 0,
                    size: 3,
                },
                Cells {
                    table: 1,
                    start: 0,
                    size: 7,
                },
                Cells {
                    table: 0,
                    start,
                    size: 43,
                },
            ]
        };
        let pieces = [
            Piece::Bytes(b"start".to_vec()),
            Piece::Rows {
                count: 700,
                tables: tables(2900),
                cells: cells(5),
            },
        ];
        assemble(&new, &pieces, false).unwrap();
        let found = std::fs::read(&new).unwrap();
        let mut wanted = b"start".to_vec();
        for row in 0..700 {
            let (a, b) = (&bytes[2900 + row * 50..][..50], &bytes[2880 + row * 7..][..7]);
            wanted.extend([&a[..3], b, &a[5..48]].concat());
        }
        assert!(found == wanted);
        let rest = Piece::Part {
            path: a.clone(),
            from: 42_000,
            to: None,
        };
        assemble(&new, &[rest], true).unwrap();
        wanted.extend(&bytes[42_000..]);
        assert!(std::fs::read(&new).unwrap() == wanted);
        std::fs::remove_file(&new).unwrap();
        assert!(assemble(&new, &[Piece::Bytes(vec![0])], true).is_err());
        // No row has a byte.
        let nothing = Piece::Rows {
            count: usize::MAX,
            tables: Vec::new(),
            cells: Vec::new(),
        };
        assemble(&new, &[nothing], false).unwrap();
        assert!(std::fs::read(&new).unwrap().is_empty());
        std::fs::write(&new, &wanted).unwrap();
        // Nothing is behind the last HDU, be it there or not.
        let image = header.replace("NAXIS   =                    0", "NAXIS   =                    1");
        let image = image.replace(
            &format!("{:80}", "END"),
            &format!("{:80}{:80}", "NAXIS1  = 5000", "END"),
        );
        let mut image = format!("{image:2880}").into_bytes();
        image.resize(3 * 2880, 7);
        let (whole, cut, end) = (name("whole"), name("cut"), 3 * 2880);
        std::fs::write(&whole, &image).unwrap();
        std::fs::write(&cut, &image[..4000]).unwrap();
        let behind = |path: &String| Piece::Part {
            path: path.clone(),
            from: end,
            to: None,
        };
        assemble(&new, &[behind(&whole), behind(&cut)], true).unwrap();
        assert!(std::fs::read(&new).unwrap() == wanted);
        // What the files or their rows do not have.
        for piece in [
            Piece::Rows {
                count: 900,
                tables: tables(2900),
                cells: cells(5),
            },
            Piece::Rows {
                count: 1,
                tables: tables(2900),
                cells: cells(8),
            },
            Piece::Rows {
                count: usize::MAX,
                tables: tables(u64::MAX - 5),
                cells: cells(5),
            },
            Piece::Rows {
                count: 1,
                tables: vec![Rows {
                    path: a.clone(),
                    from: 0,
                    size: 1 << 40,
                }],
                cells: Vec::new(),
            },
            Piece::Part {
                path: a.clone(),
                from: 50_000,
                to: None,
            },
            Piece::Part {
                path: cut.clone(),
                from: end + 1,
                to: None,
            },
            Piece::Part {
                path: cut.clone(),
                from: end - 2880,
                to: Some(end),
            },
        ] {
            let pieces = [Piece::Bytes(vec![1; 9000]), piece];
            assert!(assemble(&new, &pieces, true).is_err());
            assert!(std::fs::read(&new).unwrap() == wanted);
            let other = name("other");
            assert!(assemble(&other, &pieces, false).is_err());
            assert!(!std::fs::exists(&other).unwrap());
        }
        std::fs::remove_file(&new).unwrap();
        assert!(places(&Fits::open(&a).unwrap()).unwrap()[0].header == bytes[..2880]);
        for path in [&a, &b, &whole, &cut] {
            std::fs::remove_file(path).unwrap();
        }
    }
}
