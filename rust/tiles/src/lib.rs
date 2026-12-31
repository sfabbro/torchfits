//! Pixels: from a FITS image, compressed or not, to the pixels of any boxes, as fast as the kernels
//! allow.
//!
//! Read the modules in this order: [`fits`], `hdus` and [`layout`] understand the file, [`index`] remembers where
//! decoding can start, and [`scan`] finds that out for long tiles. [`plan`] finds the cells that a request needs, and
//! [`image`] carries the plan out. [`kernels`] is the border to the code that decodes, and [`rice`] is the built-in
//! decoder. [`tiles`] reads tiles that have no cells, with the codecs [`plio`] and [`hcompress`], and [`numbers`] turns
//! stored numbers into values of any type. [`bands`] keeps the rows of a compressed image that were wanted often.
//! [`plain`] finds the rows of boxes in images that are not compressed, `edges` is for boxes that reach out of an
//! image, and `many` for those of many images. [`encode`] compresses images, and [`blocks`] has the codecs of
//! compressed tables. The crate `bolide-pack` has DEFLATE and BZIP2 for all of them, and [`packed`] unpacks files that
//! something like gzip has packed as a whole. [`disk`] reads bytes from a file or from memory, [`dither`] holds the
//! random numbers of dithered images, and `c_api` is the way in from C, with `held` for images that stay open while
//! other programs write to their files.
//!
//! Files and indexes are untrusted, so everything except [`kernels`] and `c_api` is safe Rust.
//!
//! For everything else that is in a FITS file, use the crate `torchfits`, which stands on this one. This reads two
//! boxes of 64 x 64 pixels:
//!
//! ```no_run
//! use torchfits_tiles::image::{Image, Options};
//! use torchfits_tiles::numbers::Type;
//!
//! // The first image of the file. `Options { hdu: Some(2), ..Options::default() }` takes the one in HDU 2.
//! let image = Image::open("stk-r.fits".as_ref(), &Options::default())?;
//! assert_eq!(image.layout().grid.shape.len(), 2); // a box has a number for each axis
//! let starts = [3000, 2000, 10, 4500]; // the row and the column of the first pixel of each box
//! let mut pixels = vec![0u8; 2 * 64 * 64 * size_of::<f32>()];
//! image.read(Type::F32, false, &starts, &[64, 64], 1, &mut pixels)?;
//! let first = f32::from_ne_bytes(*pixels.first_chunk().unwrap());
//! # Ok::<_, torchfits_tiles::Error>(())
//! ```
#![deny(unsafe_code)]

pub mod bands;
pub mod blocks;
#[allow(unsafe_code)]
#[cfg(feature = "c")]
mod c_api;
#[allow(unsafe_code)]
#[cfg(feature = "c")]
mod c_files;
pub mod cards;
pub mod disk;
pub mod dither;
mod edges;
pub mod encode;
pub mod fits;
pub mod hcompress;
mod hdus;
#[cfg(feature = "c")]
mod held;
pub mod image;
pub mod index;
#[allow(unsafe_code)]
pub mod kernels;
pub mod layout;
mod many;
pub mod numbers;
mod outputs;
pub mod packed;
pub mod plain;
pub mod plan;
pub mod plio;
pub mod rice;
pub mod scan;
pub mod tiles;

pub use image::Image;

/// Why something could not be done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The caller asked for something impossible.
    Argument(String),
    /// A file is missing or damaged, or holds something that is not supported.
    File(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Error::Argument(text) | Error::File(text)) = self;
        f.write_str(text)
    }
}

impl std::error::Error for Error {}

impl From<bolide_base::Error> for Error {
    fn from(error: bolide_base::Error) -> Error {
        match error {
            bolide_base::Error::Argument(text) => Error::Argument(text),
            other => Error::File(other.text().to_owned()),
        }
    }
}

/// The same error for [`steady`](bolide_base::steady::steady), which belongs to the crate below. With a `From` for it,
/// the compiler would not know any more which error a `?` makes in the crates above.
pub(crate) fn below(error: Error) -> bolide_base::Error {
    match error {
        Error::Argument(text) => bolide_base::Error::Argument(text),
        Error::File(text) => bolide_base::Error::File(text),
    }
}

/// An [`Error::File`] with a formatted text.
macro_rules! file_error {
    ($($text:tt)*) => { $crate::Error::File(format!($($text)*)) };
}
pub(crate) use file_error;

/// A checksum that takes 32 bytes at a time. It notices every change within one group of 8 bytes, and others with
/// near certainty. `rust/docs/index-format.md` defines it.
pub(crate) fn hash(start: u64, bytes: &[u8]) -> u64 {
    let step = |hash: u64, word: u64| (hash ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32);
    let mut lanes = [start; 4];
    let mut add = |group: &[u8; 32]| {
        for (lane, word) in lanes.iter_mut().zip(group.as_chunks().0) {
            *lane = step(*lane, u64::from_le_bytes(*word));
        }
    };
    let (groups, rest) = bytes.as_chunks();
    groups.iter().for_each(&mut add);
    if !rest.is_empty() {
        let mut group = [0; 32];
        group[..rest.len()].copy_from_slice(rest);
        add(&group);
    }
    lanes.into_iter().fold(bytes.len() as u64, step)
}
