//! Turns a case for one of the targets that take a file into that file, and a small file into a case.
//!
//!     cargo run -p torchfits-checks --example short -- expand  CASE SKIP FILE   # without so many bytes at its beginning
//!     cargo run -p torchfits-checks --example short -- shorten FILE SKIP CASE   # with so many zeros at its beginning
//!
//! The bytes at the beginning are choices of the target. `fuzz/README.md` says how many there are.

use std::{env, error::Error, fs};

use torchfits_checks::short;

fn main() -> Result<(), Box<dyn Error>> {
    let all: Vec<String> = env::args().skip(1).collect();
    let [how, from, skip, to] = &all[..] else {
        return Err("expand or shorten, a file, a number of bytes, and another file".into());
    };
    let (bytes, skip) = (fs::read(from)?, skip.parse::<usize>()?);
    let made = match &how[..] {
        "expand" => short::expand(bytes.get(skip..).unwrap_or_default()),
        "shorten" => [vec![0; skip], short::shorten(&bytes)].concat(),
        _ => return Err(format!("{how} is neither expand nor shorten").into()),
    };
    Ok(fs::write(to, made)?)
}
