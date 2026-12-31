//! Opening and creating files.

#[cfg(unix)]
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::{self, Read};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::time::Instant;

use torchfits_tiles::packed;

use crate::cards;
use crate::errors::{self, Done, Fail, fail, push, push_line};
use crate::file::{ANY_HDU, File};
use crate::names::{Existing, Extension, New};
use crate::section;
use crate::status;
use crate::storage::Storage;
use crate::structure::IMAGE_HDU;

/// What a name can lack, in the order in which CFITSIO tries it.
const ENDINGS: [&str; 8] = ["", ".gz", ".bz2", ".Z", ".z", ".zip", "-z", "-gz"];

/// Types of HDUs, as XTENSION calls them.
const KINDS: [&str; 3] = ["IMAGE", "TABLE", "BINTABLE"];

/// The bytes that a name stands for. What is packed gets unpacked into memory, and nobody can write to it.
pub fn find(name: &Existing, is_writable: bool) -> Done<Storage> {
    let found = ENDINGS.iter().find_map(|ending| {
        let path = path(&[&name.path, ending.as_bytes()].concat());
        let begin = Instant::now();
        // Also a file that cannot be written says more when it can be read.
        let opened = OpenOptions::new().read(true).write(is_writable).open(&path);
        let (file, can_write) = match opened {
            Err(_) if is_writable => (fs::File::open(&path).ok()?, false),
            opened => (opened.ok()?, is_writable),
        };
        Some((path, Storage::disk(file, begin).ok()?, can_write))
    });
    let done = match found {
        None => Err(Fail(status::FILE_NOT_OPENED)),
        Some((path, mut storage, can_write)) => {
            let mut start = [0; 2];
            if storage.size() >= 2 && storage.read(0, &mut start).is_ok() && packed::is_packed(start) {
                if is_writable {
                    push("cannot open compressed file with WRITE access (mem_compress_open)");
                    fail(status::READONLY_FILE, path.as_os_str().as_encoded_bytes())
                } else {
                    unpack(&storage)
                }
            } else if can_write == is_writable {
                Ok(storage)
            } else {
                Err(Fail(status::FILE_NOT_OPENED))
            }
        }
    };
    done.inspect_err(|_| {
        push("failed to find or open the following file: (ffopen)");
        push(&name.name);
    })
}

fn unpack(storage: &Storage) -> Done<Storage> {
    let read = |mut file: &fs::File| {
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).inspect_err(errors::push_reason)?;
        packed::unpack(&bytes)
    };
    match storage.file().map(read) {
        Some(Ok(unpacked)) => {
            let mut storage = Storage::memory(unpacked.bytes);
            storage.is_cut = unpacked.is_cut;
            Ok(storage)
        }
        _ => fail(
            status::DATA_DECOMPRESSION_ERR,
            "failed to uncompress file into memory (compress_open)",
        ),
    }
}

/// Read the first header.
pub fn begin(name: &Existing, storage: Storage, is_writable: bool) -> Done<File> {
    let mut file = File::new(&name.name, storage, is_writable);
    file.begin().inspect_err(|&error| {
        push("ffopen could not interpret primary array header of file: ");
        push(&name.name);
        if error == Fail(status::UNKNOWN_REC) {
            push("This does not look like a FITS file.");
        }
    })?;
    Ok(file)
}

/// Move to the HDU that a name asks for.
pub fn go_to(file: &mut File, extension: &Extension) -> Done {
    let done = match extension {
        Extension::Number(number) => file.move_to(number + 1),
        Extension::Name { kind, name, version } => file.move_to_name(*kind, name, *version),
    };
    done.inspect_err(|_| {
        push("ffopen could not move to the specified extension:");
        match extension {
            Extension::Number(number) => {
                push(format!(
                    " extension number {number} doesn't exist or couldn't be opened."
                ));
            }
            Extension::Name { kind, name, version } => {
                push_line([b" extension with EXTNAME = ", &name[..], b","].concat());
                if *version != 0 {
                    push(format!("           and with EXTVERS = {version},"));
                }
                if *kind != ANY_HDU {
                    push(format!("           and with XTENSION = {},", KINDS[*kind as usize]));
                }
                push(" doesn't exist or couldn't be opened.");
            }
        }
    })
}

/// Copy the file with nothing but a section of the current image.
pub fn copy_section(file: &mut File, name: &Existing, section: &[u8]) -> Done<File> {
    if name.extension.is_none() {
        go_to_data(file)?;
    }
    if file.kind()? != IMAGE_HDU {
        push("names cannot select rows of a table here:");
        return fail(status::NOT_IMAGE, section);
    }
    section::copy(file, section, name.is_alone).inspect_err(|_| {
        push("on-the-fly selection of image section failed (ffopen)");
        push(" while trying to use the following section filter:");
        push(section);
    })
}

/// When the first HDU has no pixels, move to the next one with pixels or rows. Some tables are not worth it for
/// CFITSIO.
fn go_to_data(file: &mut File) -> Done {
    file.move_to(1)?;
    let is_empty = match file.axes[..] {
        [0, ref others @ ..] => others.contains(&0) || file.find("GROUPS", 1).is_none(),
        ref axes => axes.is_empty() || axes.contains(&0),
    };
    if !is_empty {
        return Ok(());
    }
    loop {
        match file.move_to(file.current() + 2) {
            Err(Fail(status::END_OF_FILE)) => return file.move_to(1),
            done => done?,
        }
        let is_worth_it = if file.kind()? == IMAGE_HDU {
            !file.size_of_image()?.is_empty()
        } else {
            let name = file.header.value(b"EXTNAME").and_then(|value| cards::string(&value));
            let name = name.unwrap_or_default();
            let is_log = name
                .get(..8)
                .is_some_and(|start| start.eq_ignore_ascii_case(b"OBSTABLE"));
            !is_log && !name.windows(3).any(|part| part == b"GTI" || part == b"gti")
        };
        if is_worth_it {
            return Ok(());
        }
    }
}

/// Create a file. It is on disk at once, but empty.
pub fn create(name: &New) -> Done<File> {
    let begin = Instant::now();
    let path = path(&name.path);
    if name.replaces {
        let _ = fs::remove_file(&path);
    }
    let created = create_empty(&path).and_then(|file| {
        if name.is_packed {
            Ok(Storage::packed(file))
        } else {
            Storage::disk(file, begin)
        }
    });
    let Ok(storage) = created else {
        push("failed to create new file (already exists?):");
        return fail(status::FILE_NOT_CREATED, &name.name);
    };
    let mut file = File::new(&name.name, storage, true);
    file.seek(0, true)?;
    Ok(file)
}

fn create_empty(path: &PathBuf) -> io::Result<fs::File> {
    // As in CFITSIO, a link to a file that is not there yet creates it where the link points to.
    let is_dangling = path.is_symlink() && !path.exists();
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true);
    options.create_new(!is_dangling).open(path)
}

/// Where a file is. As in a shell, `~` is the home of the user.
fn path(name: &[u8]) -> PathBuf {
    #[cfg(unix)]
    let text = OsStr::from_bytes;
    #[cfg(not(unix))]
    let text = |name| String::from_utf8_lossy(name).into_owned();
    match (name.strip_prefix(b"~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(text(rest)),
        _ => PathBuf::from(text(name)),
    }
}
