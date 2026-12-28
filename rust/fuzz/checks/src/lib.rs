//! What must hold for torchfits whatever bytes it gets. Every function in [`TARGETS`] takes any bytes, makes something odd
//! or damaged of them, and panics if torchfits does not behave. `fuzz/README.md` says what to do with them.
//!
//! Two programs call them. `tests/replay.rs` goes through the files in `fuzz/corpus` and some thousand cases that it
//! makes from them, on any Rust. The targets of `cargo fuzz` in the folder above look for bytes that reach new lines.
#![deny(unsafe_code)]

mod changes;
mod choices;
mod codecs;
mod conditions;
#[allow(unsafe_code)]
mod engines;
mod files;
mod headers;
mod large;
#[allow(unsafe_code)]
pub mod limits;
mod made;
pub mod short;
mod stacks;
mod tables;
mod texts;
mod written;

pub use choices::Choices;

/// A check that takes any bytes.
pub type Target = fn(&[u8]);

/// All of them with their names, which are those of the folders in `fuzz/corpus` as well.
pub const TARGETS: &[(&str, Target)] = &[
    ("rice", codecs::rice),
    ("states", codecs::states),
    ("plio", codecs::plio),
    ("hcompress", codecs::hcompress),
    ("deflate", codecs::deflate),
    ("deflate_together", codecs::deflate_together),
    ("deflate_parts", codecs::deflate_parts),
    ("bzip2", codecs::bzip2),
    ("packed_file", codecs::packed_file),
    ("floats", codecs::floats),
    ("cards", headers::cards),
    ("headers", headers::headers),
    ("names", headers::names),
    ("file", files::file),
    ("compare", files::compare),
    ("image", files::image),
    ("parts", files::parts),
    ("section", files::section),
    ("stacks", stacks::stacks),
    ("index", files::index),
    ("table", tables::table),
    ("seen", large::seen),
    ("packed_table", made::packed_table),
    ("created", made::created),
    ("numbers", texts::numbers),
    ("formats", texts::formats),
    ("conditions", conditions::conditions),
    ("changes", changes::changes),
    ("heap", changes::heap),
    ("unpacked", changes::unpacked),
    ("written", written::written),
];

/// Run one of [`TARGETS`] by its name.
pub fn run(name: &str, bytes: &[u8]) {
    let target = TARGETS.iter().find(|(known, _)| *known == name);
    let (_, target) = target.unwrap_or_else(|| panic!("there is no target {name}"));
    target(bytes);
}
