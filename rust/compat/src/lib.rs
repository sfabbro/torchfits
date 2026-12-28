//! The functions of CFITSIO that torchfits calls, without CFITSIO.
//!
//! `README.md` says what they have in common and where they differ. The modules here are safe Rust, and [`c`] is the
//! way in from C, with one function for each name in `include/fitsio.h`.
//!
//! They are for crates that need the rules of CFITSIO, for example for a card of a header. To read and write files in
//! Rust, use `torchfits`, which stands on them.
//!
//! ```
//! use torchfits_compat::cards;
//!
//! let card = cards::make(b"EXPTIME", &cards::exactly(90.5)?, b"in seconds")?;
//! assert_eq!(card, b"EXPTIME =                 90.5 / in seconds");
//! let (value, comment) = cards::parse(&card)?;
//! assert_eq!((cards::real(&value)?, comment), (90.5, &b"in seconds"[..]));
//! # Ok::<_, torchfits_compat::Fail>(())
//! ```
#![deny(unsafe_code)]

#[cfg(feature = "c")]
#[allow(unsafe_code)]
pub mod c;
pub mod cards;
pub mod cells;
pub mod compressed;
pub mod decimal;
pub mod errors;
pub mod file;
pub mod formats;
pub mod header;
pub mod heap;
pub mod images;
pub mod keys;
pub mod names;
pub mod numbers;
pub mod open;
pub mod section;
pub mod status;
pub mod storage;
pub mod structure;
pub mod tables;

pub use errors::{Done, Fail, fail};
/// Brings its C interface, `bl_open` and so on, into the same library.
pub use torchfits_tiles;
