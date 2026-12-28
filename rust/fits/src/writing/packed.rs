//! Compress a table of one file into another one, and the other way round.

use std::sync::Arc;

use bolide_base::{Error, Result, pool};

use super::check_source;
use super::edit::Out;
use crate::Fits;
use crate::fits::BLOCK;
use crate::tables::Table;
use crate::tables::packed::Summary;

/// Compress a table, and write the data of the new one from the byte `at` of the file `out`, which exists. After an
/// error, that has its old length.
pub fn pack(path: &str, hdu: usize, out: &str, at: u64, codecs: &[String], rows: usize) -> Result<Summary> {
    let (fits, table) = open(path, hdu)?;
    if table.is_text || table.packed.is_some() {
        return Err(Error::Argument("only binary tables can be tile-compressed".into()));
    }
    let out = Out::open(out)?;
    let reader = fits.reader(&table, pool::available());
    out.grow(|_| {
        let made = reader.pack(codecs, rows, |bytes, place| out.write(bytes, at.saturating_add(place)))?;
        check_source(&fits, &out.file)?;
        Ok(made)
    })
}

/// Write a compressed table as it was before, with its header, from the byte `at` of the file `out`, which exists and
/// ends there. After an error, it still does. Return where the file ends then.
pub fn unpack(path: &str, hdu: usize, out: &str, at: u64) -> Result<u64> {
    let (fits, table) = open(path, hdu)?;
    let without = || Error::Argument("not a tile-compressed table (ZTABLE is not T)".into());
    let packed = table.packed.as_ref().ok_or_else(without)?;
    let size = packed.old_heap()?.end;
    let out = Out::open(out)?;
    let mut header = packed.plain.header.cards().as_flattened().to_vec();
    header.extend(b"END");
    header.resize(header.len().next_multiple_of(BLOCK as usize), b' ');
    let start = at.saturating_add(header.len() as u64);
    let end = size
        .checked_next_multiple_of(BLOCK)
        .and_then(|size| start.checked_add(size));
    let end = end.ok_or_else(|| Error::Argument("no file can be as long as this table".into()))?;
    out.grow(|_| {
        out.write(&header, at)?;
        out.file.set_len(end).map_err(|error| out.failed(&error))?;
        fits.reader(&table, pool::available())
            .restore(packed, |bytes, place| out.write(bytes, start + place))?;
        check_source(&fits, &out.file)?;
        Ok(end)
    })
}

fn open(path: &str, hdu: usize) -> Result<(Fits, Arc<Table>)> {
    let fits = Fits::open(path)?;
    let table = fits.table(hdu as i64 - fits.first() as i64)?;
    Ok((fits, table))
}
