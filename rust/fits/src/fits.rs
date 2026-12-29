//! A FITS file and its HDUs.
//!
//! The way to an HDU leads over the headers of all HDUs before it. What was found there belongs to what is known about
//! this version of the file, and nobody has to go there again.

use std::collections::HashMap;
use std::ffi::CStr;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::files::{self, Fact};
use bolide_base::lock::{Lock, Once, process};
use bolide_base::memory::Buffer;
use bolide_base::steady::steady;
use bolide_base::{Error, File, Result, Source, Version};
use torchfits_compat::cards::Card;
use torchfits_compat::errors::{self, Done, Fail};
use torchfits_compat::header::Header;
use torchfits_compat::structure::{self, ASCII_TBL, Column, IMAGE_HDU};
use torchfits_compat::{cards, names as compat_names, open, status};
use torchfits_tiles::Image;
use torchfits_tiles::disk::{self, Disk, Keep, Reading, Shared};
use torchfits_tiles::image::Options;
use torchfits_tiles::layout::Rules;
use torchfits_tiles::numbers::Type;
use torchfits_tiles::packed::{self, Unpacked};

use crate::about::{self, Columns};
use crate::cut;
use crate::guess::Guess;
use crate::images;
use crate::names;
use crate::skim::Skim;
use crate::tables::{self, Reader, Table};

/// Headers have whole blocks, and so do data.
pub const BLOCK: u64 = 2880;
const CARD: u64 = 80;
/// Read so many blocks of a header at once at the beginning, and at most so many.
const FIRST_BLOCKS: u64 = 2;
const MOST_BLOCKS: u64 = 64;
/// Most headers are not longer than this.
const MOST_HEADERS: u64 = 1 << 14;
const NO_HDU: &str = "Could not move to HDU";
/// How the text about a file begins that ends too early.
pub(crate) const CUT_OFF: &str = "it is truncated: its header declares";
/// What comes first for somebody who opens a file. The first image is never compressed, so no table follows its header,
/// and a part of it can be anywhere.
fn first_reads(hdu: i64, needs: Needs) -> &'static [Range<u64>] {
    match (hdu, needs) {
        (0, Needs::Some | Needs::Boxes { .. }) => slice::from_ref(&(0..MOST_HEADERS)),
        _ => &disk::FIRST_READS,
    }
}

/// Let a disk begin with the header here and what follows it. Whoever opened the file has done that for the first ones.
pub(crate) fn begin_at(source: &dyn Source, start: u64) {
    if start >= disk::FIRST_READS[1].end {
        source
            .begin(&disk::FIRST_READS.map(|range| start.saturating_add(range.start)..start.saturating_add(range.end)));
    }
}

/// What somebody needs of an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Needs<'a> {
    /// All of its pixels.
    All,
    /// Some of them, or nobody knows.
    Some,
    /// Boxes of one size.
    Boxes {
        /// The first column and the first row of each box.
        corners: &'a [i64],
        /// So many columns and rows.
        size: [i64; 2],
    },
}

/// What a name can lack, in the order in which CFITSIO tries it.
const ENDINGS: [&str; 7] = [".gz", ".bz2", ".Z", ".z", ".zip", "-z", "-gz"];
/// What an HDU holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// An image, or a header with nothing behind it.
    Image,
    /// An image that a table holds in compressed tiles.
    CompressedImage,
    /// A table whose rows are text, which is `XTENSION= 'TABLE'`.
    AsciiTable,
    /// A table whose rows are bytes, which is `XTENSION= 'BINTABLE'`.
    BinaryTable,
}

/// What the header of an HDU says.
pub struct Hdu {
    /// Counted from 0.
    pub index: usize,
    /// The first byte of the header.
    pub start: u64,
    /// What it holds.
    pub kind: Kind,
    /// Where the data begin, and where the next HDU does.
    pub data: Range<u64>,
    /// The cards.
    pub header: Header,
    /// The type and the size of an image, also of a compressed one, in the order of NAXISn.
    pub bitpix: i32,
    /// NAXIS1, NAXIS2 and so on. The pixels of one row lie side by side along the first one.
    pub axes: Vec<i64>,
    /// The rows of a table.
    pub rows: i64,
    /// Bytes of a row.
    pub row: i64,
    /// Where the heap begins in the data, and its size.
    pub heap: i64,
    /// How many bytes the heap has.
    pub heap_size: i64,
    /// Those of a table. An image has two: its parameters and its pixels.
    pub columns: Vec<Column>,
    /// The scale of a compressed image.
    pub scale: f64,
    /// What to add when the pixels of a compressed image have been multiplied with `scale`.
    pub zero: f64,
    /// What users call the columns, once somebody has asked.
    pub(crate) names: Once<Columns>,
}

/// An HDU by its number, counted from 0, or by its name.
#[derive(Clone, Debug)]
pub enum Which {
    /// Its number, counted from 0.
    Number(i64),
    /// Its EXTNAME or HDUNAME, in letters of any size.
    Name(String),
    /// Its name and its EXTVER, which is 1 where there is none. With 0, any will do.
    Version(String, i64),
}

/// What is known about one version of a file.
#[derive(Default)]
struct Known {
    facts: Lock<Facts>,
    /// The images that somebody has read. It takes longer to find out where the tiles of one are than to read some.
    images: Lock<HashMap<usize, Arc<Image>>>,
    tables: Lock<HashMap<usize, Arc<Table>>>,
}

#[derive(Clone, Default)]
struct Facts {
    /// Whether somebody has looked if the file is packed.
    was_seen: bool,
    /// The whole file, if it was packed with gzip or something else.
    unpacked: Option<Arc<dyn Source>>,
    /// Whether the end of the packed file was missing.
    is_cut: bool,
    /// Where the HDUs begin, and what the headers say that somebody has read.
    hdus: Vec<(u64, Option<Arc<Hdu>>)>,
    /// Where the one behind them begins.
    next: u64,
    /// How many there are, once somebody has looked for the last one.
    count: Option<usize>,
    /// The HDUs that somebody has looked for, by name and version.
    numbers: HashMap<(Vec<u8>, Option<i64>), usize>,
    /// How often somebody has added something that was in the file, and how much of that is from before somebody has
    /// seen that nobody had written to the file.
    added: usize,
    sure: usize,
}

impl Facts {
    /// Remember an HDU. Another thread can have been here meanwhile.
    fn put(&mut self, index: usize, start: u64, next: u64, hdu: Option<Arc<Hdu>>) {
        self.added += 1;
        if index == self.hdus.len() {
            self.hdus.push((start, hdu));
            self.next = next;
        } else if let Some((_, known @ None)) = self.hdus.get_mut(index) {
            *known = hdu;
        }
    }
}

impl Fact for Known {
    fn memory(&self) -> usize {
        let images: usize = self.images.lock().values().map(|image| image.memory()).sum();
        let facts = self.facts.lock();
        let headers = facts.hdus.iter().filter_map(|(_, hdu)| hdu.as_ref());
        let headers: usize = headers.map(|hdu| hdu.memory()).sum::<usize>() + size_of_val(&facts.hdus[..]);
        let tables: usize = self.tables.lock().values().map(|table| table.memory()).sum();
        images + tables + headers + facts.unpacked.as_ref().map_or(0, |bytes| bytes.size() as usize)
    }
}

/// A FITS file that is open for reading.
#[derive(Clone)]
pub struct Fits {
    source: Arc<dyn Source>,
    file: Option<Arc<File>>,
    known: Arc<Known>,
    /// The HDU that the name of the file asked for. All others are counted from it.
    first: usize,
    /// Which copy of the tiles of an image stays.
    keep: Keep,
}

/// Two are the same if they are the same version of the same file, because everything else follows from that.
impl Hash for Fits {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.version(), self.first).hash(state);
    }
}

/// Why an HDU could not be read, as an exception says it.
pub(crate) fn error(what: impl std::fmt::Display, Fail(status): Fail) -> Error {
    let mut text = String::new();
    while let Some(message) = errors::pop_message() {
        // Messages quote cards, and those can hold any byte.
        let message = message.trim_ascii_end();
        if !message.is_empty() {
            let separator = if text.is_empty() { "" } else { "; " };
            text.push_str(separator);
            text.extend(
                message
                    .iter()
                    .map(|&c| if (b' '..=b'~').contains(&c) { c as char } else { '?' }),
            );
        }
    }
    let text = if text.is_empty() { status::text(status) } else { &text };
    Error::File(format!("{what} ({text})"))
}

/// The file at this path, which can lack some endings. `name` is what the caller asked for. For the rest, see
/// [`files::open_with`].
fn find_file(
    path: &str,
    name: &str,
    first: &[Range<u64>],
    start: u64,
    more: impl FnOnce(&File) -> Vec<Range<u64>>,
) -> Result<(Arc<File>, Option<Buffer>)> {
    let at_home = || Some(PathBuf::from(std::env::var_os("HOME")?).join(path.strip_prefix("~/")?));
    let at_home = if path.starts_with("~/") { at_home() } else { None };
    let place = at_home.as_deref().unwrap_or(Path::new(path));
    let mut file = files::open_with(place, first, start as usize, more);
    if let Err(Error::Missing(_)) = file {
        let packed = ENDINGS.iter().find_map(|ending| {
            let mut place = place.as_os_str().to_owned();
            place.push(ending);
            files::open(place).ok()
        });
        file = packed.map_or(file, |file| Ok((file, None)));
    }
    file.map_err(|error| {
        let why = error.text();
        let why = why
            .strip_prefix(path)
            .and_then(|why| why.strip_prefix(": "))
            .unwrap_or(why);
        let text = format!("Could not open FITS file: {name} ({why})");
        match error {
            Error::Missing(_) => Error::Missing(text),
            Error::Forbidden(_) => Error::Forbidden(text),
            _ => Error::File(text),
        }
    })
}

impl Fits {
    /// Open what a name asks for, see [`names`].
    pub fn open(name: &str) -> Result<Fits> {
        let parts = names::parse(name)?;
        errors::clear();
        let failed = |fail| error(format_args!("Could not open FITS file: {name}"), fail);
        let mut fits = if parts.has_section {
            // The file with nothing but this section, in memory. CFITSIO reads some names, such as `stdin.fits`, from
            // somewhere else, but none that has a folder.
            let folder = if parts.path.starts_with(['/', '~']) { "" } else { "./" };
            let in_folder = format!("{folder}{}{}", parts.path, parts.rest);
            let text = name;
            let name = compat_names::Existing::parse(in_folder.as_bytes()).map_err(failed)?;
            let cut = || {
                let storage = open::find(&name, false)?;
                let is_cut = storage.is_cut;
                let mut file = open::begin(&name, storage, false)?;
                if let Some(extension) = &name.extension {
                    open::go_to(&mut file, extension)?;
                }
                let file = open::copy_section(&mut file, &name, name.section.as_deref().unwrap_or_default())?;
                let first = file.current() as usize;
                Ok((file.storage().bytes().unwrap_or_default().to_vec(), first, is_cut))
            };
            let (bytes, first, is_cut) = match cut() {
                Err(Fail(status::NOT_IMAGE)) => {
                    return names::refuse(
                        text,
                        "a section selects pixels of an image, and this HDU is a table; pass row_slice= to \
                         torchfits.table.read",
                    );
                }
                cut => cut.map_err(failed)?,
            };
            if is_cut {
                cut::found(&find_file(parts.path, text, &[], 0, |_| Vec::new())?.0);
            }
            let fits = Fits {
                first,
                ..Fits::in_memory(bytes)
            };
            fits.check(text, &[])?;
            fits
        } else {
            let start = FIRST_BLOCKS * BLOCK;
            let (file, start) = find_file(parts.path, name, &disk::FIRST_READS, start, |_| Vec::new())?;
            Fits::new(file, start, name)?
        };
        if !parts.rest.is_empty() && !parts.has_section {
            let name = compat_names::Existing::parse(name.as_bytes()).map_err(failed)?;
            if let Some(extension) = name.extension {
                fits.first = fits.make(|fits| fits.go_to(&extension).map_err(failed))?;
            }
        }
        Ok(fits)
    }

    /// Open the file at this path. Brackets in it are a part of the path, and no extension or section.
    pub fn open_path(path: impl AsRef<Path>) -> Result<Fits> {
        let path = path.as_ref();
        let start = (FIRST_BLOCKS * BLOCK) as usize;
        let (file, start) = files::open_with(path, &disk::FIRST_READS, start, |_| Vec::new())?;
        Fits::new(file, start, &path.to_string_lossy())
    }

    /// The image in an HDU of what a name asks for.
    pub fn open_image_of(name: &str, hdu: &Which, needs: Needs) -> Result<Arc<Image>> {
        Ok(Fits::open_with_image(name, hdu, needs)?.2)
    }

    /// The same with its file, and with the number of the HDU.
    pub fn open_with_image(name: &str, hdu: &Which, needs: Needs) -> Result<(Fits, i64, Arc<Image>)> {
        // The first two HDUs are found without everything that the headers say, which takes longer than a small image.
        if let &Which::Number(number @ 0..=1) = hdu
            && names::is_plain(name)
        {
            let mut guess = Guess::new(name, number as usize, needs);
            let first = first_reads(number, needs);
            let start = if number == 0 { MOST_HEADERS } else { first[0].end };
            if let Ok((file, start)) = find_file(name, name, first, start, |file| guess.ranges(file)) {
                let size = file.size();
                let (mut fits, was_seen) = Fits::begin(file);
                if let Some(image) = fits.known_image(number) {
                    return Ok((fits, number, image));
                }
                if let Some(image) = fits.open_first_image(number as usize, start, was_seen) {
                    guess.learn(size, image.layout());
                    return Ok((fits, number, image));
                }
            }
        }
        let fits = Fits::open(name)?;
        let number = match hdu {
            Which::Number(number) => *number,
            _ => fits.make(|fits| fits.number(hdu))?,
        };
        let image = fits.image(number)?;
        Ok((fits, number, image))
    }

    /// Make something of this version of the file. Afterwards, this looks whether another program has written to it
    /// meanwhile, so that whoever does this and opens the file within [`steady`] gets what is right.
    pub fn make<T>(&self, work: impl FnOnce(&Fits) -> Result<T>) -> Result<T> {
        let made = work(self);
        let Some(file) = &self.file else {
            return made;
        };
        // What finds a table damaged does not know in which file it is.
        let made = made.map_err(|error| match &error {
            Error::File(text) if text.starts_with(tables::packed::DAMAGED) => error.at(file.path().display()),
            _ => error,
        });
        let added = self.known.facts.lock().added;
        if !file.is_unchanged() {
            return file.check().and(made);
        }
        let mut facts = self.known.facts.lock();
        facts.sure = facts.sure.max(added);
        made
    }

    /// The same for a request to an image. Each of these looks at the file when it is done, unless that was unpacked.
    pub fn ask<T>(&self, image: &Image, work: impl FnOnce(&Image) -> Result<T>) -> Result<T> {
        if image.file().is_some() {
            work(image)
        } else {
            self.make(|_| work(image))
        }
    }

    /// The same as [`Fits::make`] for what follows from headers alone. If somebody has read these before, and the file
    /// was still the same afterwards, nobody has to look at it again.
    pub fn make_from_headers<T>(&self, work: impl FnOnce(&Fits) -> Result<T>) -> Result<T> {
        let made = work(self);
        let is_sure = {
            let facts = self.known.facts.lock();
            facts.sure == facts.added
        };
        if made.is_ok() && is_sure {
            made
        } else {
            self.make(|_| made)
        }
    }

    /// Whether another program has written to the file since it was opened, or whether [nobody can
    /// know](File::is_young). This is for those who cannot do all of their work within [`steady`].
    pub fn has_changed(&self) -> bool {
        self.file.as_ref().is_some_and(|file| !file.is_unchanged())
    }

    /// The image in one of the first two HDUs, if that is quickly found. One read takes the header, and also shows
    /// whether the file is packed. That can be the one that brought the `start` of the file.
    fn open_first_image(&mut self, index: usize, start: Option<Buffer>, was_seen: bool) -> Option<Arc<Image>> {
        if self.known_hdu(index).is_some() {
            return None;
        }
        let mut disk = self.disk().ok()?;
        // If somebody has seen the file, it can be one that was unpacked.
        if let Some(start) = start.filter(|_| !was_seen) {
            disk = disk.with_start(start);
        }
        if !was_seen {
            let start = if index == 0 {
                disk.read_at_least(MOST_HEADERS, 0..2)
            } else {
                disk.read(0..2)
            };
            let start = start.ok()?;
            if packed::is_packed([start[0], start[1]]) {
                return None;
            }
            self.keep_source(None);
        }
        let image = self.image_from(disk, index, None).ok()?;
        Some(self.keep_image(index, image))
    }

    /// A file that is open already, and of which the first bytes may be here. CFITSIO reads the first header at once,
    /// so a file that is none does not open.
    fn new(file: Arc<File>, start: Option<Buffer>, name: &str) -> Result<Fits> {
        let made = Fits::new_from(&file, start, name);
        // An error can come from bytes of another version of the file.
        made.inspect_err(|_| drop(file.check()))
    }

    fn new_from(file: &Arc<File>, start: Option<Buffer>, name: &str) -> Result<Fits> {
        let (mut fits, was_seen) = Fits::begin(file.clone());
        // If somebody has seen the file, it can be one that was unpacked.
        let mut known = start.as_deref().filter(|_| !was_seen).unwrap_or_default();
        if !was_seen {
            let mut first = [0; 2];
            if let Some(&known) = known.first_chunk() {
                first = known;
            } else if file.size() >= 2 {
                file.read_at(&mut first, 0)?;
            }
            let mut unpacked = None;
            if packed::is_packed(first) {
                known = &[];
                let all = packed::unpack(&file.read_all()?);
                unpacked = Some(all.map_err(|_| {
                    let why = "failed to uncompress file into memory (compress_open)";
                    Error::File(format!("Could not open FITS file: {name} ({why})"))
                })?);
            }
            fits.keep_source(unpacked);
        }
        fits.check(name, known)?;
        Ok(fits)
    }

    /// The file with what is known about it, and whether somebody has looked if it is packed. If not, it is taken as it
    /// is.
    fn begin(file: Arc<File>) -> (Fits, bool) {
        let known = file.known::<Known>();
        let (was_seen, unpacked, is_cut) = {
            let facts = known.facts.lock();
            (facts.was_seen, facts.unpacked.clone(), facts.is_cut)
        };
        if is_cut {
            cut::found(&file);
        }
        let fits = Fits {
            source: unpacked.unwrap_or_else(|| file.clone()),
            file: Some(file),
            known,
            first: 0,
            keep: Keep::Mapped,
        };
        (fits, was_seen)
    }

    /// Remember that somebody has looked, and the whole file if it was packed.
    fn keep_source(&mut self, unpacked: Option<Unpacked>) {
        let is_cut = unpacked.as_ref().is_some_and(|unpacked| unpacked.is_cut);
        if let Some(file) = self.file.as_ref().filter(|_| is_cut) {
            cut::found(file);
        }
        let source = unpacked.map(|Unpacked { bytes, .. }| Arc::new(Bytes(Arc::new(bytes))) as Arc<dyn Source>);
        let mut facts = self.known.facts.lock();
        (facts.was_seen, facts.unpacked, facts.is_cut) = (true, source.clone(), is_cut);
        drop(facts);
        if let Some(bytes) = source {
            self.source = bytes;
        }
    }

    /// A file of which somebody has all bytes, maybe packed as a whole. The second result says whether it was, and its
    /// end is missing.
    pub fn from_bytes(bytes: Shared) -> Result<(Fits, bool)> {
        let start = (*bytes).as_ref().first_chunk().copied();
        let (source, is_cut) = if start.is_some_and(packed::is_packed) {
            let unpacked = packed::unpack((*bytes).as_ref());
            let Unpacked { bytes, is_cut } =
                unpacked.map_err(|_| Error::File("failed to uncompress a file in memory".into()))?;
            (Bytes(Arc::new(bytes)), is_cut)
        } else {
            (Bytes(bytes), false)
        };
        let fits = Fits {
            source: Arc::new(source),
            ..Fits::in_memory(Vec::new())
        };
        fits.check("bytes in memory", &[])?;
        Ok((fits, is_cut))
    }

    /// A file of which somebody has all bytes already.
    pub fn in_memory(bytes: Vec<u8>) -> Fits {
        Fits {
            source: Arc::new(Bytes(Arc::new(bytes))),
            file: None,
            known: Arc::default(),
            first: 0,
            keep: Keep::Mapped,
        }
    }

    /// The same file for somebody who will read many small parts of its images, for which it can pay to keep a copy of
    /// all their tiles.
    pub fn for_many_parts(&self) -> Fits {
        let facts = Lock::new(self.known.facts.lock().clone());
        let (images, tables) = Default::default();
        Fits {
            known: Arc::new(Known { facts, images, tables }),
            keep: Keep::Copied,
            ..self.clone()
        }
    }

    /// Read the first header, of which the first bytes may be `known`.
    fn check(&self, name: &str, known: &[u8]) -> Result<()> {
        errors::clear();
        let header = self.load_with(0, known);
        let header = header.and_then(|header| header.ok_or(Fail(status::END_OF_FILE)));
        header.map_err(|fail| error(format_args!("Could not open FITS file: {name}"), fail))?;
        Ok(())
    }

    /// The same file as it is now, with nothing known about it.
    fn again(&self) -> Result<Fits> {
        let known = Arc::default();
        let Some(file) = &self.file else {
            return Ok(Fits { known, ..self.clone() });
        };
        let (first, keep) = (self.first, self.keep);
        let file = Arc::new(file.again()?);
        let name = file.path().display().to_string();
        Ok(Fits {
            first,
            keep,
            ..Fits::new(file, None, &name)?
        })
    }

    /// Where the bytes come from.
    pub fn source(&self) -> &Arc<dyn Source> {
        &self.source
    }

    /// The file on disk, if there is one.
    pub fn file(&self) -> Option<&Arc<File>> {
        self.file.as_ref()
    }

    /// The version of the file on disk, if there is one.
    pub fn version(&self) -> Option<Version> {
        self.file.as_ref().and_then(|file| file.version())
    }

    /// Whether the file on disk is packed as a whole, so that nobody can change it in its place.
    pub fn is_packed(&self) -> bool {
        self.known.facts.lock().unpacked.is_some()
    }

    /// Whether the end of the packed file is missing, so that nobody knows if this is all.
    pub fn is_cut(&self) -> bool {
        self.known.facts.lock().is_cut
    }

    /// The HDU that the name of the file asked for, counted from 0.
    pub fn first(&self) -> usize {
        self.first
    }

    /// The number of an HDU, counted from [`Fits::first`].
    pub fn number(&self, hdu: &Which) -> Result<i64> {
        match hdu {
            Which::Number(number) => Ok(*number),
            Which::Name(name) => self.find(name),
            Which::Version(name, version) => self.find_version(name, *version),
        }
    }

    fn index(&self, number: i64) -> Option<usize> {
        usize::try_from(number).ok()?.checked_add(self.first)
    }

    /// An HDU, counted from [`Fits::first`]. `reader` is who asks, for the message, or nothing.
    pub fn hdu(&self, number: i64, reader: &str) -> Result<Arc<Hdu>> {
        let cannot = || match reader {
            "" => NO_HDU.to_owned(),
            _ => format!("{reader}: could not move to HDU"),
        };
        let index = self.index(number).ok_or_else(|| Error::File(cannot()))?;
        errors::clear();
        let hdu = self.load(index).map_err(|fail| error(cannot(), fail))?;
        hdu.ok_or_else(|| Error::File(cannot()))
    }

    /// The same for somebody who goes through a file: None behind the last one, and also at a header that is damaged.
    /// Then [`Fits::count`] says what is wrong.
    pub fn hdu_if_there(&self, number: i64) -> Result<Option<Arc<Hdu>>> {
        errors::clear();
        let index = self.index(number);
        let hdu = index.map_or(Ok(None), |index| self.load_if_sound(index));
        hdu.map_err(|fail| error(NO_HDU, fail))
    }

    /// The HDU with this index, or None behind the last one.
    fn load(&self, index: usize) -> Done<Option<Arc<Hdu>>> {
        self.load_with(index, &[])
    }

    /// The same for somebody who looks for one. As for CFITSIO, nothing follows a header that is damaged. But when the
    /// disk fails, nobody knows what there is.
    fn load_if_sound(&self, index: usize) -> Done<Option<Arc<Hdu>>> {
        match self.load(index) {
            Err(Fail(why)) if why != status::READ_ERROR => Ok(None),
            hdu => hdu,
        }
    }

    /// The same as [`Fits::load`] if the first bytes of it may be `known`.
    fn load_with(&self, index: usize, known: &[u8]) -> Done<Option<Arc<Hdu>>> {
        if let Some(hdu) = self.known_hdu(index) {
            return Ok(Some(hdu));
        }
        let Some(start) = self.start(index)? else {
            return Ok(None);
        };
        let hdu = Arc::new(self.read(index, start, known)?);
        let mut facts = self.known.facts.lock();
        facts.put(index, start, hdu.data.end, Some(hdu.clone()));
        Ok(Some(hdu))
    }

    fn known_hdu(&self, index: usize) -> Option<Arc<Hdu>> {
        let facts = self.known.facts.lock();
        facts.hdus.get(index).and_then(|(_, hdu)| hdu.clone())
    }

    /// Where the header of the HDU with this index begins, or None behind the last one.
    fn start(&self, index: usize) -> Done<Option<u64>> {
        let mut skim = Skim::default();
        loop {
            let (known, start) = {
                let facts = self.known.facts.lock();
                match facts.hdus.get(index) {
                    Some((start, _)) => return Ok(Some(*start)),
                    None => (facts.hdus.len(), facts.next),
                }
            };
            if start >= self.source.size() {
                return Ok(None);
            }
            if known == index {
                return Ok(Some(start));
            }
            self.pass(known, start, &mut skim)?;
        }
    }

    /// The image in an HDU, counted from [`Fits::first`], ready to give its pixels. Each request to it looks at the
    /// file when it is done, so nobody needs [`Fits::make`] for that.
    pub fn image(&self, number: i64) -> Result<Arc<Image>> {
        if let Some(image) = self.known_image(number) {
            return Ok(image);
        }
        errors::clear();
        let no_image = |why| self.make(|_| Err(why));
        let Some(index) = self.index(number) else {
            return no_image(Error::File(NO_HDU.into()));
        };
        let start = match self.start(index) {
            Ok(Some(start)) => start,
            Ok(None) => return no_image(Error::File(NO_HDU.into())),
            Err(fail) => return no_image(error(NO_HDU, fail)),
        };
        if self.known_hdu(index).is_some_and(|hdu| !hdu.is_image()) {
            return no_image(Error::File("Could not read image parameters".into()));
        }
        match self.open_image(index, Some(start)) {
            Ok(image) => Ok(self.keep_image(index, image)),
            Err(error) => self.make(|fits| Err(fits.why_no_image(number, &error))),
        }
    }

    /// The type that holds all values of an image, and the codec of its tiles, as `torchfits.open_image` has them. That follows
    /// the [standard](Rules::Standard), and [`Fits::image`] follows CFITSIO. None for what cannot be read.
    pub fn type_of_values(&self, number: i64) -> Result<Option<(Type, Option<&'static CStr>)>> {
        let hdu = self.hdu(number, "")?;
        let options = Options {
            hdu: Some(hdu.index),
            header: Some(hdu.start),
            ..Options::default()
        };
        let image = self
            .disk()
            .and_then(|disk| Image::by_rules(disk, &options, Rules::Standard));
        Ok(image.ok().map(|image| (image.layout().values, image.layout().codec)))
    }

    /// The table in an HDU, counted from [`Fits::first`], ready to give its rows.
    pub fn table(&self, number: i64) -> Result<Arc<Table>> {
        let index = self.index(number);
        if let Some(table) = index.and_then(|index| self.known.tables.lock().get(&index).cloned()) {
            return Ok(table);
        }
        let hdu = self.hdu(number, "read_table")?;
        let size = self.source.size();
        let table = Arc::new(if about::is_packed(&hdu) {
            Table::unpacked(&hdu, Arc::new(hdu.unpacked()?), size)?
        } else {
            Table::new(&hdu, size)?
        });
        self.known.tables.lock().insert(hdu.index, table.clone());
        Ok(table)
    }

    /// What reads the rows of a table.
    pub fn reader<'a>(&'a self, table: &'a Table, threads: usize) -> Reader<'a> {
        let is_plain = self.source.whole().is_none();
        Reader {
            table,
            source: &*self.source,
            file: self.file.as_deref().filter(|_| is_plain),
            threads,
        }
    }

    /// The image in an HDU, if somebody has asked for it before.
    pub fn known_image(&self, number: i64) -> Option<Arc<Image>> {
        let index = self.index(number)?;
        self.known.images.lock().get(&index).cloned()
    }

    fn keep_image(&self, index: usize, image: Image) -> Arc<Image> {
        let image = Arc::new(image);
        let old = self.known.images.lock().insert(index, image.clone());
        drop(old);
        image
    }

    fn open_image(&self, index: usize, start: Option<u64>) -> torchfits_tiles::Result<Image> {
        self.image_from(self.disk()?, index, start)
    }

    /// Where an image reads its bytes.
    fn disk(&self) -> torchfits_tiles::Result<Disk> {
        match (self.source.whole(), &self.file) {
            (Some(bytes), None) => Ok(Disk::from_memory(bytes)),
            // It was packed, and all of it is in memory now.
            (Some(bytes), Some(file)) => Ok(Disk::from_memory(bytes).named(file.path())),
            (None, Some(file)) => Ok(Disk::of(file, Reading::default())),
            (None, None) => Err(torchfits_tiles::Error::File("its bytes are not here".into())),
        }
    }

    fn image_from(&self, disk: Disk, index: usize, start: Option<u64>) -> torchfits_tiles::Result<Image> {
        let options = Options {
            hdu: Some(index),
            header: start,
            keep: self.keep,
            ..Options::default()
        };
        Image::from(disk, &options)
    }

    /// What a user can understand about an HDU that did not open as an image.
    fn why_no_image(&self, number: i64, error: &torchfits_tiles::Error) -> Error {
        let hdu = match self.hdu(number, "") {
            Ok(hdu) => hdu,
            Err(error) => return error,
        };
        if !hdu.is_image() {
            return Error::File("Could not read image parameters".into());
        }
        if hdu.axes.len() > torchfits_tiles::layout::MOST_AXES {
            return Error::File(format!(
                "an image can have at most {} axes; got NAXIS={}",
                torchfits_tiles::layout::MOST_AXES,
                hdu.axes.len()
            ));
        }
        if about::kind(&hdu) == "RANDOM_GROUPS" {
            return Error::File(
                "Random Groups FITS images (GROUPS=T) are not a single image: read them with torchfits.read(path, \
                 hdu=0), which returns torchfits.hdu.RandomGroups"
                    .into(),
            );
        }
        let cells = if hdu.kind == Kind::Image {
            hdu.heap
        } else {
            hdu.row.saturating_mul(hdu.rows)
        };
        let declared = cells.saturating_add(hdu.heap_size);
        let (end, size) = (declared.saturating_add_unsigned(hdu.data.start), self.source.size());
        let about = images::about_pixels(number, self.file.as_ref().map(|file| file.path()));
        if end > size as i64 {
            return Error::File(format!(
                "{about}: {CUT_OFF} {declared} data bytes through offset {end} but the file \
                 holds only {size} bytes; the copy is incomplete or the header is corrupt"
            ));
        }
        Error::File(format!("{about}: {error}"))
    }

    /// Find out where the HDU behind this one begins. That needs little of the header if it is a usual one.
    fn pass(&self, index: usize, start: u64, skim: &mut Skim) -> Done {
        let next = if index == 0 {
            None
        } else {
            skim.next(&*self.source, start).ok().flatten()
        };
        let (next, hdu) = match next {
            Some(next) => (next, None),
            None => {
                let hdu = self.read(index, start, skim.known(start))?;
                (hdu.data.end, Some(Arc::new(hdu)))
            }
        };
        self.known.facts.lock().put(index, start, next, hdu);
        Ok(())
    }

    /// Read a header, of which the first bytes may be `known`.
    fn read(&self, index: usize, start: u64, known: &[u8]) -> Done<Hdu> {
        let size = self.source.size();
        if known.is_empty() {
            begin_at(&*self.source, start);
        }
        let mut is_unread = false;
        let mut more = |cards: &mut Vec<Card>| {
            let at = start + cards.len() as u64 * CARD;
            // As many as there are already.
            let blocks = (cards.len() as u64 * CARD / BLOCK).clamp(FIRST_BLOCKS, MOST_BLOCKS);
            // The last block can be cut. That is an error only for somebody who needs what it lacks.
            let count = (size.saturating_sub(at) / CARD).min(blocks * BLOCK / CARD) as usize;
            if count == 0 {
                return Err(Fail(status::END_OF_FILE));
            }
            let known = cards.len();
            cards.resize(known + count, [0; CARD as usize]);
            let done = self.source.read_at(cards[known..].as_flattened_mut(), at);
            done.map_err(|error| {
                is_unread = true;
                errors::push(error.text());
                Fail(status::READ_ERROR)
            })
        };
        let cards = structure::Cards {
            found: known.as_chunks().0.to_vec(),
            more: &mut more,
        };
        let hdu = understand(cards, index, start, |hdu| self.end_of(hdu));
        // Whatever a header looks like without some of its cards.
        if is_unread { Err(Fail(status::READ_ERROR)) } else { hdu }
    }

    /// Where the next HDU begins. If the heap of a table begins behind a gap, that is where the FITS standard says, or
    /// where CFITSIO writes it, for which PCOUNT does not count the gap.
    fn end_of(&self, hdu: &structure::Hdu) -> Done<i64> {
        let (at, mut name) = (hdu.next_by_standard as u64, [0; 8]);
        let there = self.source.size().saturating_sub(at);
        if hdu.next != hdu.next_by_standard && there >= name.len() as u64 {
            self.source.read_at(&mut name, at).map_err(|error| {
                errors::push(error.text());
                Fail(status::READ_ERROR)
            })?;
        }
        let is_there = there == 0 || name == *b"XTENSION";
        Ok(if is_there { hdu.next_by_standard } else { hdu.next })
    }

    /// How many HDUs the file has.
    ///
    /// The count ends at the first header that is damaged. Anything may follow after the last HDU, but the beginning of
    /// a header says that one was cut or damaged there, which is an error. Only if the file was packed, and the end of
    /// that is missing, the user [knows](cut) already that there is no more. When the disk fails, there is no count.
    pub fn count(&self) -> Result<usize> {
        let is_cut = {
            let facts = self.known.facts.lock();
            if let Some(count) = facts.count {
                return Ok(count);
            }
            facts.is_cut
        };
        errors::clear();
        let mut skim = Skim::default();
        let (count, end, wrong) = loop {
            let (count, end) = {
                let facts = self.known.facts.lock();
                (facts.hdus.len(), facts.next)
            };
            if end >= self.source.size() {
                break (count, end, None);
            }
            match self.pass(count, end, &mut skim) {
                Ok(()) => {}
                Err(fail @ Fail(status::READ_ERROR)) => return Err(error("Could not count the HDUs", fail)),
                Err(fail) => break (count, end, Some(fail)),
            }
        };
        let mut start = [0; 9];
        if end.saturating_add(9) <= self.source.size() {
            self.source.read_at(&mut start, end)?;
        }
        if let Some(fail) = wrong
            && !is_cut
            && (&start == b"SIMPLE  =" || &start == b"XTENSION=")
        {
            let name = self.file.as_ref().map(|file| format!(" of {}", file.path().display()));
            let what = format!(
                "FITS file appears truncated or corrupt: the HDU scan parsed {count} HDU(s) but another HDU header at \
                 byte {end}{} could not be parsed",
                name.unwrap_or_default()
            );
            return Err(error(what, fail));
        }
        let mut facts = self.known.facts.lock();
        facts.count = Some(count);
        facts.added += 1;
        Ok(count)
    }

    /// The number of the first HDU with this EXTNAME or HDUNAME, counted from [`Fits::first`]. As in the header, blanks
    /// at its end do not matter, but those at its beginning do. The first HDU is also PRIMARY, if no other one is.
    pub fn find(&self, name: &str) -> Result<i64> {
        self.find_with(name, None)
    }

    /// The same with this EXTVER.
    pub fn find_version(&self, name: &str, version: i64) -> Result<i64> {
        self.find_with(name, Some(version))
    }

    fn find_with(&self, name: &str, version: Option<i64>) -> Result<i64> {
        let name = name.trim_end_matches(' ');
        if name.is_empty() {
            return Err(Error::File("HDU name cannot be empty".into()));
        }
        let key = (name.to_ascii_uppercase().into_bytes(), version);
        let known = self.known.facts.lock().numbers.get(&key).copied();
        let index = match known {
            Some(index) => index,
            None => {
                errors::clear();
                let index = match self.search(None, name.as_bytes(), version) {
                    Ok(index) => index,
                    Err(Fail(status::BAD_HDU_NUM)) if key.0 == b"PRIMARY" && version.is_none_or(|one| one == 1) => 0,
                    Err(fail) => return Err(self.why_no_name(name, version, fail)),
                };
                self.known.facts.lock().numbers.insert(key, index);
                index
            }
        };
        Ok(index as i64 - self.first as i64)
    }

    /// What to say about a name that nobody found, and which ones there are.
    fn why_no_name(&self, name: &str, version: Option<i64>, fail: Fail) -> Error {
        let which = match version {
            None => Which::Name(name.into()),
            Some(version) => Which::Version(name.into(), version),
        };
        let cannot = format!("Could not resolve HDU name {which}");
        let Fail(status::BAD_HDU_NUM) = fail else {
            return error(cannot, fail);
        };
        Error::File(format!(
            "{cannot}: {}. {}",
            status::text(status::BAD_HDU_NUM),
            self.names()
        ))
    }

    /// A sentence with the names of the HDUs that somebody has read, which are all after a search for a name.
    pub fn names(&self) -> String {
        const MOST: usize = 20;
        let facts = self.known.facts.lock();
        let hdus = facts.hdus.iter().filter_map(|(_, hdu)| hdu.as_ref());
        let named = hdus.filter_map(|hdu| Some((hdu.index as i64 - self.first as i64, hdu.name()?, hdu.version())));
        let mut names: Vec<_> = named
            .map(|(number, name, version)| {
                let name = about::printable(&name);
                let which = match version {
                    1 => Which::Name(name),
                    _ => Which::Version(name, version),
                };
                format!("{number} {which}")
            })
            .take(MOST + 1)
            .collect();
        if names.len() > MOST {
            names[MOST] = "more".into();
        }
        match &names[..] {
            [] => "No HDU has a name".into(),
            names => format!("The HDUs with names are {}", names.join(", ")),
        }
    }

    /// The number of a table. An image can have the same name as a table, and then it does not count.
    pub fn number_of_table(&self, hdu: &Which) -> Result<i64> {
        let (name, version) = match hdu {
            Which::Number(number) => return Ok(*number),
            Which::Name(name) => (name, None),
            Which::Version(name, version) => (name, Some(*version)),
        };
        let name = name.trim_end_matches(' ');
        errors::clear();
        for index in 0.. {
            let found = self.load_if_sound(index);
            let Some(hdu) = found.map_err(|fail| self.why_no_name(name, version, fail))? else {
                break;
            };
            if matches!(hdu.kind, Kind::AsciiTable | Kind::BinaryTable) && hdu.is(name.as_bytes(), version) {
                return Ok(index as i64 - self.first as i64);
            }
        }
        self.find_with(name, version)
    }

    /// The number of the first table, if there is one.
    pub fn first_table(&self) -> Result<Option<i64>> {
        errors::clear();
        for index in 0.. {
            let found = self.load_if_sound(index);
            let Some(hdu) = found.map_err(|fail| error("Could not find a table", fail))? else {
                break;
            };
            if matches!(hdu.kind, Kind::AsciiTable | Kind::BinaryTable) {
                return Ok(Some(index as i64 - self.first as i64));
            }
        }
        Ok(None)
    }

    fn go_to(&self, extension: &compat_names::Extension) -> Done<usize> {
        let found = match extension {
            compat_names::Extension::Number(number) => {
                let index = *number as usize;
                self.load(index)
                    .and_then(|hdu| hdu.map(|_| index).ok_or(Fail(status::END_OF_FILE)))
            }
            compat_names::Extension::Name { kind, name, version } => {
                let kind = usize::try_from(*kind).ok();
                // In the name of a file, 0 is any version.
                self.search(kind, name, (*version != 0).then_some((*version).into()))
            }
        };
        found.inspect_err(|_| {
            errors::push("ffopen could not move to the specified extension:");
            match extension {
                compat_names::Extension::Number(number) => {
                    errors::push(format!(
                        " extension number {number} doesn't exist or couldn't be opened."
                    ));
                }
                compat_names::Extension::Name { name, version, .. } => {
                    errors::push_line([b" extension with EXTNAME = ", &name[..], b","].concat());
                    if *version != 0 {
                        errors::push(format!("           and with EXTVERS = {version},"));
                    }
                    errors::push(" doesn't exist or couldn't be opened.");
                }
            }
        })
    }

    /// The first HDU with this name, and with this type and version if they matter.
    fn search(&self, kind: Option<usize>, name: &[u8], version: Option<i64>) -> Done<usize> {
        const KINDS: [&[Kind]; 3] = [
            &[Kind::Image, Kind::CompressedImage],
            &[Kind::AsciiTable],
            &[Kind::BinaryTable, Kind::CompressedImage],
        ];
        for index in 0.. {
            let Some(hdu) = self.load_if_sound(index)? else { break };
            let fits = kind
                .and_then(|kind| KINDS.get(kind))
                .is_none_or(|kinds| kinds.contains(&hdu.kind));
            if fits && hdu.is(name, version) {
                return Ok(index);
            }
        }
        Err(Fail(status::BAD_HDU_NUM))
    }
}

/// What the cards of a header say about the HDU that begins at `start`. `end_of` tells where the next one does.
fn understand(
    cards: structure::Cards<'_>,
    index: usize,
    start: u64,
    end_of: impl FnOnce(&structure::Hdu) -> Done<i64>,
) -> Done<Hdu> {
    let hdu = structure::read(cards, index, start as i64)?;
    let end = end_of(&hdu)?;
    let layout = hdu.layout;
    let is_compressed = layout.compressimg != 0;
    let mut hdu = Hdu {
        index,
        start,
        kind: match layout.hdutype {
            _ if is_compressed => Kind::CompressedImage,
            IMAGE_HDU => Kind::Image,
            ASCII_TBL => Kind::AsciiTable,
            _ => Kind::BinaryTable,
        },
        data: layout.datastart as u64..end as u64,
        header: hdu.header,
        bitpix: if is_compressed { layout.zbitpix } else { hdu.bitpix },
        axes: hdu.axes,
        rows: layout.numrows,
        row: layout.rowlength,
        heap: layout.heapstart,
        heap_size: layout.heapsize,
        columns: hdu.columns,
        scale: layout.cn_bscale,
        zero: layout.cn_bzero,
        names: Once::new(),
    };
    if is_compressed {
        hdu.axes = layout.znaxis[..layout.zndim as usize].to_vec();
    }
    Ok(hdu)
}

/// A file that somebody keeps open, whatever its name leads to later.
pub struct Held {
    name: String,
    state: Lock<State>,
}

#[derive(Clone, Default)]
enum State {
    /// Another thread was at work on it when the parent of this process made it.
    #[default]
    Lost,
    /// With the process that opened it.
    Open(Fits, u32),
    Closed,
}

impl Held {
    /// Keep this file. `name` is where [`Held::now`] looks for it in a child process.
    pub fn new(fits: Fits, name: &str) -> Held {
        Held {
            name: name.to_owned(),
            state: Lock::new(State::Open(fits, process())),
        }
    }

    /// The file as it is now, or None if somebody has closed it. Another program may have written to it since the last
    /// call. In a child process, it is opened once more, because threads of the parent may have been at work on it.
    pub fn now(&self) -> Result<Option<Fits>> {
        let state = self.state.lock().clone();
        let us = process();
        let (now, is_ours) = match state {
            State::Closed => return Ok(None),
            State::Lost => (Fits::open(&self.name)?, false),
            State::Open(fits, owner) => {
                let is_known = |file: &Arc<File>| !file.is_fresh() && file.is_unchanged();
                if owner == us && fits.file.as_ref().is_none_or(is_known) {
                    return Ok(Some(fits));
                }
                let now = fits.again();
                if owner != us {
                    std::mem::forget(fits);
                }
                (now?, owner == us)
            }
        };
        let mut state = self.state.lock();
        // Somebody else can have closed it meanwhile, and then it stays closed.
        if matches!(*state, State::Closed) {
            return Ok(None);
        }
        let old = std::mem::replace(&mut *state, State::Open(now.clone(), us));
        drop(state);
        if !is_ours {
            std::mem::forget(old);
        }
        Ok(Some(now))
    }

    /// The file as the last call found it. Nobody asks the system here whether it is still the same, so this is only
    /// for work that finds out afterwards. The result is None if it is not known, and then [`Held::now`] tells more.
    pub fn last(&self) -> Option<Fits> {
        match &*self.state.lock() {
            State::Open(fits, owner) if *owner == process() => {
                Some(fits.clone()).filter(|fits| !fits.file.as_ref().is_some_and(|file| file.is_fresh()))
            }
            _ => None,
        }
    }

    /// Make something of the file as it is now, and make it again if another program writes to it meanwhile. `closed`
    /// is what to say if somebody has closed it.
    pub fn make<T: Hash>(&self, closed: &str, mut work: impl FnMut(&Fits) -> Result<T>) -> Result<T> {
        self.watch(closed, |fits| fits.make(&mut work))
    }

    /// The same for a request to one of its images.
    pub fn ask<T: Hash>(&self, closed: &str, number: i64, mut work: impl FnMut(&Image) -> Result<T>) -> Result<T> {
        self.watch(closed, |fits| match fits.known_image(number) {
            Some(image) => fits.ask(&image, &mut work),
            // If there is no such image, another program may be writing to the file.
            None => fits.make(|fits| work(&*fits.image(number)?)),
        })
    }

    /// Do something that looks at the file at its end, until nobody has written to the file meanwhile.
    fn watch<T: Hash>(&self, closed: &str, mut work: impl FnMut(&Fits) -> Result<T>) -> Result<T> {
        // If nobody has written to the file until the end, nobody had before, and one question to the system is enough.
        let mut last = self.last();
        steady(|| {
            let fits = match last.take() {
                Some(fits) => fits,
                None => self.now()?.ok_or_else(|| Error::File(closed.into()))?,
            };
            work(&fits)
        })
    }

    /// Let go of the file. What others got from [`Held::now`] still works.
    pub fn close(&self) {
        let old = std::mem::replace(&mut *self.state.lock(), State::Closed);
        if let State::Open(_, owner) = &old
            && *owner != process()
        {
            std::mem::forget(old);
        }
    }

    /// Whether somebody has closed it.
    pub fn is_closed(&self) -> bool {
        matches!(*self.state.lock(), State::Closed)
    }
}

impl std::fmt::Display for Which {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Which::Number(number) => write!(f, "{number}"),
            Which::Name(name) => write!(f, "'{name}'"),
            Which::Version(name, version) => write!(f, "('{name}', {version})"),
        }
    }
}

/// The place and the header, because everything else follows from these.
impl Hash for Hdu {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self.index, self.start).hash(state);
        state.write(self.header.cards().as_flattened());
    }
}

impl Hdu {
    /// Whether it holds an image, compressed or not, also one without pixels.
    pub fn is_image(&self) -> bool {
        matches!(self.kind, Kind::Image | Kind::CompressedImage)
    }

    fn memory(&self) -> usize {
        size_of::<Hdu>() + self.header.cards().len() * 88 + self.columns.len() * size_of::<Column>()
    }

    /// The value of the first card with this name, as it is written.
    pub fn value(&self, name: &[u8]) -> Option<Vec<u8>> {
        let at = self.header.find(name, 0)?;
        cards::parse(cards::text(&self.header.cards()[at]))
            .ok()
            .map(|(value, _)| value)
    }

    /// The value of the first card with this name as text, without the quotes of a string. None if there is no such
    /// card, or if it has no value.
    pub fn string(&self, name: &[u8]) -> Option<Vec<u8>> {
        cards::string(&self.value(name)?).ok()
    }

    /// The value of the first card with this name as an integer, whatever it is written as. None if there is no such
    /// card, or if its value is no number.
    pub fn integer(&self, name: &[u8]) -> Option<i64> {
        cards::integer(&self.value(name)?).ok()
    }

    /// The value of the first card with this name as a number that need not be whole, such as an exposure time. An
    /// integer and a number in a string count too, and T is 1. None if there is no such card, or if its value is no
    /// number.
    pub fn real(&self, name: &[u8]) -> Option<f64> {
        cards::real(&self.value(name)?).ok()
    }

    /// The same as [`Hdu::integer`], for those who need to know if a card is damaged: None says that there is no such
    /// card or that it has no value, and a value that is no number is an error.
    pub fn try_integer(&self, name: &[u8]) -> Result<Option<i64>> {
        self.checked(name, cards::integer)
    }

    /// The same as [`Hdu::real`], for those who need to know if a card is damaged: None says that there is no such card
    /// or that it has no value, and a value that is no number is an error.
    pub fn try_real(&self, name: &[u8]) -> Result<Option<f64>> {
        self.checked(name, cards::real)
    }

    fn checked<T>(&self, name: &[u8], convert: fn(&[u8]) -> Done<T>) -> Result<Option<T>> {
        let Some(at) = self.header.find(name, 0) else {
            return Ok(None);
        };
        let card = cards::text(&self.header.cards()[at]);
        let number = cards::parse(card).and_then(|(value, _)| match value.is_empty() {
            true => Ok(None),
            false => convert(&value).map(Some),
        });
        number.map_err(|_| {
            Error::File(format!(
                "this is no number: {}",
                String::from_utf8_lossy(card).trim_end()
            ))
        })
    }

    /// What the header of a compressed table would say if it were not compressed.
    pub fn unpacked(&self) -> Result<Hdu> {
        let mut found = tables::packed::plain_cards(self.header.cards())?;
        let mut end = [b' '; CARD as usize];
        end[..3].copy_from_slice(b"END");
        found.push(end);
        let more = &mut |_: &mut Vec<Card>| Err(Fail(status::END_OF_FILE));
        let hdu = understand(structure::Cards { found, more }, self.index, self.start, |hdu| {
            Ok(hdu.next)
        });
        errors::clear();
        hdu.map_err(|Fail(code)| {
            let what = status::text(code);
            tables::packed::corrupt(format_args!("its columns make no table ({what})"))
        })
    }

    /// EXTNAME, or HDUNAME if that is absent or empty. [`Fits::find`] finds the HDU by both of them.
    pub fn name(&self) -> Option<Vec<u8>> {
        let mut names = [&b"EXTNAME"[..], b"HDUNAME"]
            .into_iter()
            .filter_map(|key| self.string(key));
        names.find(|name| !name.is_empty())
    }

    /// EXTVER, which is 1 in a header without it, or without a number there.
    pub fn version(&self) -> i64 {
        self.integer(b"EXTVER").unwrap_or(1)
    }

    /// Whether it has this name, and this version if that matters.
    fn is(&self, name: &[u8], version: Option<i64>) -> bool {
        let has = |root: &[u8]| {
            self.string(root)
                .is_some_and(|value| torchfits_compat::header::matches(name, &value, false).1)
        };
        (has(b"EXTNAME") || has(b"HDUNAME")) && version.is_none_or(|version| self.version() == version)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::*;

    /// A disk that cannot read what lies behind some byte.
    struct Failing {
        bytes: Vec<u8>,
        from: Arc<AtomicU64>,
    }

    impl Source for Failing {
        fn size(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
            if at + out.len() as u64 > self.from.load(Relaxed) {
                return Err(Error::File("Input/output error".into()));
            }
            out.copy_from_slice(&self.bytes[at as usize..][..out.len()]);
            Ok(())
        }
    }

    /// Two rows of so many bytes, and so many comments.
    fn hdu(first: &str, name: &str, row: usize, more: usize) -> Vec<u8> {
        let mut cards = vec![
            first.to_owned(),
            "BITPIX  =                    8".into(),
            "NAXIS   =                    2".into(),
            format!("NAXIS1  = {row:20}"),
            "NAXIS2  =                    2".into(),
        ];
        if first.contains("BINTABLE") {
            let more = ["PCOUNT  =  0", "GCOUNT  =  1", "TFIELDS =  1", "TFORM1  = '6A'"];
            cards.extend(more.map(String::from));
        }
        cards.extend((0..more).map(|i| format!("COMMENT {i}")));
        cards.extend([format!("EXTNAME = '{name}'"), "END".into()]);
        let mut bytes: Vec<u8> = cards
            .iter()
            .flat_map(|card| format!("{card:80}").into_bytes())
            .collect();
        bytes.resize(bytes.len().next_multiple_of(BLOCK as usize), b' ');
        bytes.resize(bytes.len() + if row > 0 { BLOCK as usize } else { 0 }, 0);
        bytes
    }

    fn file(names: &[&str]) -> Vec<u8> {
        let image = |(i, name): (usize, &&str)| match i {
            0 => hdu("SIMPLE  =                    T", name, 0, 0),
            2 => hdu("XTENSION= 'BINTABLE'", name, 6, 150),
            _ => hdu("XTENSION= 'IMAGE   '", name, 6, if i == 3 { 300 } else { 0 }),
        };
        names.iter().enumerate().flat_map(image).collect()
    }

    fn name(name: &str) -> Which {
        Which::Name(name.into())
    }

    type Question = fn(&Fits) -> Result<String>;

    /// What somebody can ask, and the right answers for the file below.
    const QUESTIONS: [(Question, &str); 8] = [
        (|fits| fits.find("FOUR").map(|number| number.to_string()), "4"),
        (
            |fits| fits.number_of_table(&name("TWO")).map(|number| number.to_string()),
            "2",
        ),
        (|fits| fits.count().map(|count| count.to_string()), "6"),
        (
            |fits| about::first_with_data(fits).map(|found| format!("{found:?}")),
            "Some(1)",
        ),
        (|fits| fits.hdu(3, "").map(|hdu| format!("{:?}", hdu.axes)), "[6, 2]"),
        (
            |fits| {
                let extension = compat_names::Extension::Name {
                    kind: -1,
                    name: b"THREE".to_vec(),
                    version: 0,
                };
                let found = fits.go_to(&extension).map_err(|fail| error("no", fail));
                found.map(|index| index.to_string())
            },
            "3",
        ),
        (
            |fits| {
                let all = (0..).map_while(|number| fits.hdu_if_there(number).transpose());
                all.map(|hdu| hdu.map(|hdu| hdu.index.to_string())).collect()
            },
            "012345",
        ),
        // Nobody knows before the last header that there is none.
        (
            |fits| match fits.find("SIX") {
                Err(error) if error.text().contains(". The HDUs with names are 1 'ONE', 2 'TWO', ") => {
                    Ok("none".into())
                }
                found => found.map(|number| number.to_string()),
            },
            "none",
        ),
    ];

    #[test]
    fn an_answer_is_right_unless_the_disk_fails() {
        let bytes = file(&["", "ONE", "TWO", "THREE", "FOUR", "FIVE"]);
        for (question, right) in QUESTIONS {
            let mut failed = 0;
            for from in (0..=bytes.len() as u64).step_by(720) {
                let from = Arc::new(AtomicU64::new(from));
                let source = Arc::new(Failing {
                    bytes: bytes.clone(),
                    from: from.clone(),
                });
                let fits = Fits {
                    source,
                    ..Fits::in_memory(Vec::new())
                };
                match question(&fits) {
                    Ok(answer) => assert_eq!(answer, right, "{from:?}"),
                    Err(error) => {
                        assert!(
                            error.text().contains("Input/output error"),
                            "{right}, {from:?}: {error}"
                        );
                        failed += 1;
                    }
                }
                // Nothing stays of that when it works again.
                from.store(u64::MAX, Relaxed);
                for (question, right) in QUESTIONS {
                    assert_eq!(question(&fits).unwrap(), right);
                }
            }
            assert!(failed > 5, "{right}");
        }
    }

    #[test]
    fn the_count_has_only_hdus_that_somebody_can_read() {
        let bytes = file(&["", "ONE", "TWO", "THREE"]);
        let at = bytes.windows(13).position(|some| some == b"EXTNAME = 'ON").unwrap();
        for (card, count) in [
            ("GCOUNT  =                    1", 4),
            ("GCOUNTS = 1.5", 4),
            ("GCOUNT  = 1.5", 1),
            ("GCOUNT ESO = 1.5", 1),
            ("PCOUNT= 'a'", 1),
        ] {
            let mut bytes = bytes.clone();
            bytes[at..at + 80].copy_from_slice(format!("{card:80}").as_bytes());
            let fits = Fits::in_memory(bytes.clone());
            assert_eq!((0..).map_while(|i| fits.hdu_if_there(i).ok()?).count(), count, "{card}");
            assert!(
                Fits::in_memory(bytes).count().is_ok_and(|found| found == count) == (count > 1),
                "{card}"
            );
        }
    }

    #[test]
    fn nobody_looks_behind_the_first_image_with_pixels() {
        let bytes = file(&["", "ONE", "TWO", "THREE"]);
        let from = Arc::new(AtomicU64::new(3 * BLOCK));
        let source = Arc::new(Failing { bytes, from });
        let fits = Fits {
            source,
            ..Fits::in_memory(Vec::new())
        };
        assert_eq!(about::first_with_data(&fits).unwrap(), Some(1));
        assert!(fits.count().is_err());
    }

    #[test]
    fn a_name_finds_the_same_hdu_whatever_was_asked_before() {
        let names = ["SCI", " SCI", "sci  ", "LEAD", "  LEAD", "Primary", "", "SCI ", "x"];
        let bytes = file(&names);
        let ask = [
            "SCI", " SCI", "sci", "Sci  ", " sci ", "LEAD", " LEAD", "  lead ", "PRIMARY", " PRIMARY", "X", "Y",
        ];
        let answer = |fits: &Fits, name: &str| fits.find(name).map_err(|error| error.text().to_owned());
        let alone = ask.map(|name| answer(&Fits::in_memory(bytes.clone()), name).ok());
        assert_eq!(
            alone,
            [0, 1, 0, 0, 1, 3, -1, 4, 5, -1, 8, -1].map(|index| (index >= 0).then_some(index))
        );
        for start in 0..ask.len() {
            for step in [1, 5, 7, 11] {
                let fits = Fits::in_memory(bytes.clone());
                for i in (0..2 * ask.len()).map(|i| (start + i * step) % ask.len()) {
                    assert_eq!(answer(&fits, ask[i]).ok(), alone[i], "{:?}", ask[i]);
                }
            }
        }
    }

    #[test]
    fn the_first_hdu_is_called_primary_if_no_other_one_is() {
        let fits = Fits::in_memory(file(&["", "ONE"]));
        assert_eq!(fits.find("primary ").unwrap(), 0);
        let error = fits.find("SCI").unwrap_err();
        assert_eq!(
            error.text(),
            "Could not resolve HDU name 'SCI': illegal HDU number. The HDUs with names are 1 'ONE'"
        );
        let error = Fits::in_memory(file(&[""])).find("SCI").unwrap_err();
        assert!(error.text().ends_with(". No HDU has a name"));
        assert!(fits.find("  ").unwrap_err().text().contains("cannot be empty"));
    }
}
