//! New files, and changes to files that exist.
//!
//! `torchfits-compat` knows where everything is in a file and what follows from a change, as CFITSIO does. What takes time
//! happens here: threads bring pixels, rows and arrays into the form of the file, and each writes its own pieces.
//!
//! Whatever is wrong with what the caller has is found before the first old byte of a file changes, see [`edit`]. A new
//! file is gone after an error.

pub mod boxes;
pub mod cards;
pub mod columns;
pub mod edit;
pub mod images;
pub mod packed;
pub mod rows;
pub mod splice;
pub mod sums;
pub mod tables;
pub mod texts;

use std::fs;

use bolide_base::{Error, Result, Version};
use torchfits_compat::errors::Fail;
use torchfits_compat::file::File;

use crate::{Fits, fits};
pub use edit::{At, Edit};

/// Why something could not be written.
pub(crate) fn failed(what: impl std::fmt::Display, fail: Fail) -> Error {
    let Error::File(text) = fits::error(what, fail) else {
        unreachable!("it is always the file")
    };
    Error::Internal(text)
}

/// An error if another program has written to a file while somebody has made a new one of it, unless both are the same.
fn check_source(fits: &Fits, new: &fs::File) -> Result<()> {
    let Some(file) = fits.file() else { return Ok(()) };
    let place = |version: Version| (version.device, version.inode);
    if Version::now(new).is_ok_and(|new| place(new) == place(file.opened())) {
        return Ok(());
    }
    file.check_all()
}

/// Write DATASUM and CHECKSUM of the current HDU. Somebody may know the sum of its data already.
pub fn set_checksums(file: &mut File, sum: Option<u32>) -> Result<()> {
    file.header.next = 0;
    let done = file.set_checksums_with(sum);
    done.map_err(|fail| failed("Failed to write FITS checksums", fail))
}

/// The same for all of the data that are there, which several threads read.
pub fn sum_up(file: &mut File, threads: usize) -> Result<()> {
    file.finish()
        .map_err(|fail| failed("Failed to write FITS checksums", fail))?;
    sums::sum_all(file, threads)
}

/// Put both cards into a header whose data come later, so that it has its final size. [`sum_up`] brings them up to date
/// when the data are there.
pub fn make_room_for_sums(at: At<'_>, what: &str) -> Result<()> {
    let edit = Edit::open_alone(at, what)?;
    edit.change("writing FITS checksums", |file| {
        file.change_header(|header| set_checksums(header, Some(0)))
    })
}

/// Write DATASUM as the caller has computed it, and bring CHECKSUM up to date if there is one.
pub fn set_datasum(file: &mut File, sum: &str) -> Result<()> {
    file.header.next = 0;
    let mut work = || {
        let sum = torchfits_compat::keys::Value::Text(sum.as_bytes());
        file.change_key(b"DATASUM", sum, None)?;
        if file.find("CHECKSUM", 0).is_some() {
            file.update_checksum()?;
        }
        Ok(())
    };
    work().map_err(|fail| failed("Failed to update FITS checksums", fail))
}
