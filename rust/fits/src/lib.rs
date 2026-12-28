//! FITS files: headers, images and tables.
//!
//! [`names`] says which names of files are allowed and what they ask for. [`fits`] finds the HDUs of a file and
//! remembers them for as long as the file does not change. [`cut`] knows which packed files lack their end. [`guess`]
//! asks a disk for what the next file will need. [`cards`] turns a header into keywords, values and comments, and
//! [`about`] answers questions about an HDU. [`images`] reads pixels, which the crate `torchfits_tiles` decodes, and
//! [`stacks`] those of many files at once. [`tables`] reads tables, [`writing`] makes files and changes them,
//! [`checksums`] tells whether they are as somebody wrote them, and [`compare`] whether two are the same.
//!
//! What a header means is decided in `torchfits-compat`, which follows CFITSIO. Only for pixels, `torchfits_tiles` has
//! a small parser of its own, because it needs nothing else. It follows the same rules, and a test in
//! `tests/native/test_headers.py` compares both. With the feature `python`, there is `python::register`, which adds the
//! functions for Python to a module.
//!
//! ```no_run
//! use torchfits::{Fits, images};
//!
//! let fits = Fits::open_path("image.fits")?;
//! for number in 0..fits.count()? as i64 {
//!     let hdu = fits.hdu(number, "this program")?; // who asks, for errors
//!     println!("{number}: {:?} {:?}, OBJECT = {:?}", hdu.kind, hdu.axes, hdu.string(b"OBJECT"));
//! }
//! let pixels = images::read_whole(&*fits.image(0)?, false, 4)?; // with BSCALE and BZERO, on four threads
//! println!("{} {:?}", pixels.dtype().name(), pixels.shape());
//! # Ok::<_, bolide_base::Error>(())
//! ```
//!
//! `rust/docs/from-rust.md` in the repository shows tables and cutouts as well, and what to do when other programs
//! write to the file.
#![deny(unsafe_code)]

pub mod about;
pub mod cards;
pub mod checksums;
pub mod compare;
pub mod cut;
pub mod fits;
pub mod guess;
pub mod images;
pub mod names;
#[cfg(feature = "python")]
#[allow(unsafe_code)]
pub mod python;
mod skim;
pub mod stacks;
pub mod tables;
pub mod writing;

pub use fits::{Fits, Hdu, Held, Kind, Needs, Which};

#[cfg(doctest)]
#[doc = include_str!("../../docs/from-rust.md")]
struct FromRust;
