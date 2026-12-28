//! Whether two HDUs hold the same data, as far as their bytes can tell.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use bolide_base::{Result, pool};
use torchfits_compat::cards::{self as raw, Card};

use crate::tables::layout::{Form, Table};
use crate::{Fits, Hdu, Kind, about};

/// So many bytes, or one row if it has more, are read and compared at a time.
const PIECE: usize = 256 << 10;

/// The numbers of the columns whose bytes differ, for tables with the same columns and as many rows. For an image, and
/// for what is compressed, there are none if all bytes are the same.
///
/// None says that only the values can tell. They can still be the same then: a value can have more than one form.
pub fn changed_columns(one: (&Fits, &Hdu), other: (&Fits, &Hdu), threads: usize) -> Result<Option<Vec<usize>>> {
    let (a, b) = (one.1, other.1);
    let length = a.data.end - a.data.start;
    let is_there = |(fits, hdu): (&Fits, &Hdu)| hdu.data.end <= fits.source().size();
    let are_alike = length == b.data.end - b.data.start && mean_the_same(a, b);
    if !are_alike || !is_there(one) || !is_there(other) || !has_all_pixels(a) {
        return Ok(None);
    }
    // Hears of the pieces that are not the same.
    let compare = |range: Range<u64>, piece: usize, hear: &(dyn Fn(&[u8], &[u8]) + Sync)| {
        thread_local! {
            static ROOM: RefCell<[Vec<u8>; 2]> = const { RefCell::new([Vec::new(), Vec::new()]) };
        }
        let count = (range.end - range.start).div_ceil(piece as u64);
        pool::try_run(count as usize, threads, |i| {
            let at = range.start + i as u64 * piece as u64;
            let size = (range.end - at).min(piece as u64) as usize;
            ROOM.with_borrow_mut(|room| {
                for (room, (fits, hdu)) in room.iter_mut().zip([one, other]) {
                    room.resize(size, 0);
                    fits.source().read_at(room, hdu.data.start + at)?;
                }
                if room[0] != room[1] {
                    hear(&room[0], &room[1]);
                }
                Ok(())
            })
        })
    };
    let mut table = None;
    if a.kind == Kind::BinaryTable && a.row > 0 && !about::is_packed(a) {
        table = Table::new(a, one.0.source().size()).ok();
    }
    let Some(table) = table else {
        let is_same = AtomicBool::new(true);
        compare(0..length, PIECE, &|_, _| is_same.store(false, Ordering::Relaxed))?;
        return Ok(is_same.into_inner().then(Vec::new));
    };
    let changed: Vec<AtomicBool> = table.columns.iter().map(|_| AtomicBool::new(false)).collect();
    let rows = length.min(table.rows as u64 * table.row as u64);
    compare(0..rows, (PIECE / table.row).max(1) * table.row, &|one, other| {
        for (column, changed) in table.columns.iter().zip(&changed) {
            let mut rows = one.chunks_exact(table.row).zip(other.chunks_exact(table.row));
            let cell = &column.cell;
            if !changed.load(Ordering::Relaxed) && !rows.all(|(a, b)| a[cell.clone()] == b[cell.clone()]) {
                changed.store(true, Ordering::Relaxed);
            }
        }
    })?;
    // Nobody knows which column has the part of the heap that differs.
    compare(rows..length, PIECE, &|_, _| {
        for (column, changed) in table.columns.iter().zip(&changed) {
            if matches!(column.form, Form::Array { .. }) {
                changed.store(true, Ordering::Relaxed);
            }
        }
    })?;
    let changed = changed.into_iter().enumerate();
    Ok(Some(
        changed
            .filter(|(_, changed)| changed.load(Ordering::Relaxed))
            .map(|(i, _)| i)
            .collect(),
    ))
}

/// Whether the pixels of an image are in its data. They are behind them if GCOUNT is 0: then CFITSIO looks for the next
/// HDU right behind the header, and reads the pixels there as well.
fn has_all_pixels(hdu: &Hdu) -> bool {
    let sides = hdu.axes.iter().map(|&side| u64::try_from(side).unwrap_or(0));
    let pixels = sides.reduce(u64::saturating_mul).unwrap_or(0);
    let bytes = pixels.saturating_mul(u64::from(hdu.bitpix.unsigned_abs() / 8));
    hdu.kind != Kind::Image || bytes <= hdu.data.end - hdu.data.start
}

/// Whether both headers say the same about what the bytes of the data are.
fn mean_the_same(a: &Hdu, b: &Hdu) -> bool {
    fn values(hdu: &Hdu) -> impl Iterator<Item = (&[u8], Option<Vec<u8>>)> {
        let cards = hdu.header.cards().iter().filter(|card| is_about_data(card));
        cards.map(|card| (&card[..8], raw::parse(raw::text(card)).map(|(value, _)| value).ok()))
    }
    a.kind == b.kind && values(a).eq(values(b))
}

fn is_about_data(card: &Card) -> bool {
    const NAMES: [&[u8]; 21] = [
        b"XTENSION",
        b"BITPIX",
        b"NAXIS",
        b"PCOUNT",
        b"GCOUNT",
        b"GROUPS",
        b"BSCALE",
        b"BZERO",
        b"BLANK",
        b"THEAP",
        b"TFIELDS",
        b"TTYPE",
        b"TFORM",
        b"TSCAL",
        b"TZERO",
        b"TNULL",
        b"TDIM",
        b"TBCOL",
        b"PTYPE",
        b"PSCAL",
        b"PZERO",
    ];
    let name = card[..8].trim_ascii_end();
    let digits = name.iter().rev().take_while(|c| c.is_ascii_digit()).count();
    // All keywords of the compression begin with this letter.
    name.first() == Some(&b'Z') || NAMES.contains(&&name[..name.len() - digits])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(text: &str) -> [u8; 80] {
        let mut card = [b' '; 80];
        card[..text.len()].copy_from_slice(text.as_bytes());
        card
    }

    /// A table with a number, an array of variable length and a text in each of three rows.
    fn table(change: impl Fn(&mut Vec<u8>), more: &str) -> Fits {
        let cards = [
            "XTENSION= 'BINTABLE'",
            "BITPIX  =                    8",
            "NAXIS   =                    2",
            "NAXIS1  =                   12",
            "NAXIS2  =                    3",
            "PCOUNT  =                    6",
            "GCOUNT  =                    1",
            "TFIELDS =                    3",
            "TTYPE1  = 'A       '",
            "TFORM1  = 'I       '",
            "TTYPE2  = 'B       '",
            "TFORM2  = '1PB(2)  '",
            "TTYPE3  = 'C       '",
            "TFORM3  = '2A      '",
            more,
            "END",
        ];
        let mut bytes: Vec<u8> = [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
            "END",
        ]
        .iter()
        .flat_map(|text| card(text))
        .collect();
        bytes.resize(2880, b' ');
        bytes.extend(cards.iter().flat_map(|text| card(text)));
        bytes.resize(5760, b' ');
        for i in 0..3_u8 {
            bytes.extend([0, i, 0, 0, 0, 2, 0, 0, 0, 2 * i, b'x', b'y']);
        }
        bytes.extend(0..6);
        bytes.resize(8640, 0);
        change(&mut bytes);
        Fits::in_memory(bytes)
    }

    fn changed(change: impl Fn(&mut Vec<u8>), more: &str) -> Option<Vec<usize>> {
        let (one, other) = (table(|_| (), ""), table(change, more));
        let (a, b) = (one.hdu(1, "").unwrap(), other.hdu(1, "").unwrap());
        changed_columns((&one, &a), (&other, &b), 2).unwrap()
    }

    #[test]
    fn a_change_belongs_to_its_column() {
        const DATA: usize = 5760;
        assert_eq!(changed(|_| (), "EXTNAME = 'another'"), Some(vec![]));
        assert_eq!(changed(|bytes| bytes[DATA + 13] ^= 1, ""), Some(vec![0]));
        assert_eq!(changed(|bytes| bytes[DATA + 35] ^= 1, ""), Some(vec![2]));
        assert_eq!(changed(|bytes| bytes[DATA + 37] ^= 1, ""), Some(vec![1]));
        let both = |bytes: &mut Vec<u8>| {
            bytes[DATA] = 7;
            bytes[DATA + 2880 - 1] = 1;
        };
        assert_eq!(changed(both, ""), Some(vec![0, 1]));
    }

    /// With this GCOUNT, an image has no data, as far as anybody can tell who looks for the next HDU. But whoever wants
    /// its pixels gets those behind the header.
    #[test]
    fn pixels_can_be_behind_the_data() {
        let image = |groups: &str, pixel: u8| {
            let cards = [
                "SIMPLE  = T",
                "BITPIX  = 8",
                "NAXIS   = 1",
                "NAXIS1  = 3000",
                groups,
                "END",
            ];
            let mut bytes: Vec<u8> = cards.iter().flat_map(|text| card(text)).collect();
            bytes.resize(2880, b' ');
            bytes.resize(8640, pixel);
            Fits::in_memory(bytes)
        };
        for (groups, same) in [("GCOUNT  = 1", Some(vec![])), ("GCOUNT  = 0", None)] {
            let compare = |a: u8, b: u8| {
                let (one, other) = (image(groups, a), image(groups, b));
                let (a, b) = (one.hdu(0, "").unwrap(), other.hdu(0, "").unwrap());
                changed_columns((&one, &a), (&other, &b), 1).unwrap()
            };
            assert_eq!((compare(1, 1), compare(1, 2)), (same, None), "{groups}");
        }
    }

    #[test]
    fn another_meaning_is_not_a_change_of_bytes() {
        assert_eq!(changed(|_| (), "TNULL1  =                    1"), None);
        assert_eq!(changed(|_| (), "TZERO1  =                32768"), None);
        // Bytes at the end are missing.
        assert_eq!(changed(|bytes| bytes.truncate(8000), ""), None);
    }
}
