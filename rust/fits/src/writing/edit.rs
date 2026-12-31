//! A file that somebody makes or changes, from the beginning until it is whole again.
//!
//! Every change has three steps. First comes everything that can be wrong with what the caller has, and with the file.
//! Then the disk has to have room for all of the new file, see [`Edit::take_room`]. Only then the first byte changes
//! that the file had before. So an error leaves the file as it was. The exceptions are a disk that breaks, and a
//! program that is stopped while it moves old bytes to another place. A change in a copy is safe from both, see
//! [`At::is_atomic`].
//!
//! Two of them never change a file at the same time, also in different programs, and whoever opens the file to read it
//! waits until it is whole again, see [`Changing`].

use std::fmt::Display;
use std::fs;
use std::io;
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bolide_base::changing::{self, Changing};
use bolide_base::file::is_folder_far;
use bolide_base::lock::{self, Lock};
use bolide_base::publish::Draft;
use bolide_base::system::FileExt;
use bolide_base::{Error, Result, Version, copying, pool};
use torchfits_compat::errors::{Done, Fail};
use torchfits_compat::file::File;
use torchfits_compat::storage::{Make, Storage};
use torchfits_compat::structure::{DATA_UNDEFINED, IMAGE_HDU, RECORD, whole_records};
use torchfits_compat::{errors, status};
use torchfits_tiles::packed;

use super::failed;
use super::sums::{Sums, What};
use crate::{Fits, names};

/// The end of the name that a new file has until it is complete. When a program dies meanwhile, whoever finds such a
/// file can tell what it is.
pub const ENDING: &str = ".tmp.fits";

/// A new file of no more bytes is written with one call: on a disk of this machine, where a call takes about as long as
/// to copy so many, and where each of them goes to a server.
const MOST_AT_ONCE: u64 = 1 << 16;
const MOST_AT_ONCE_FROM_AFAR: u64 = 1 << 20;

/// So long does a change wait for another one of the same file.
pub const PATIENCE: Duration = Duration::from_secs(10);

/// Where somebody changes a file, and how.
#[derive(Clone, Copy, Debug)]
pub struct At<'a> {
    /// The name of the file.
    pub path: &'a str,
    /// The number of the HDU, counted from the one that the name asks for.
    pub hdu: usize,
    /// Whether the change happens in a copy, which takes the place of the file when it is complete. That takes longer,
    /// but the file is whole at any time, whatever happens to the program, and whoever reads it meanwhile.
    pub is_atomic: bool,
}

impl<'a> At<'a> {
    /// In the file itself.
    pub fn new(path: &'a str, hdu: usize) -> At<'a> {
        At {
            path,
            hdu,
            is_atomic: false,
        }
    }
}

/// A file with an HDU that is about to change, or a new file. Unless it comes to [`Edit::finish`], it is as it was
/// before.
pub struct Edit {
    file: File,
    path: String,
    /// What gets its name or its place in the end: a new file, or a changed copy.
    draft: Place,
    /// What somebody has said about whether a [new file](Edit::create) may take the place of another one.
    replaces: Option<bool>,
    /// The file that the draft is a copy of, and what was known about it then.
    original: Option<(Changing, Version)>,
    /// What becomes of the checksums of the HDU, if it has some.
    sums: Option<Sums>,
    lacks_sum: bool,
    /// Whether it adds HDUs to those of a file.
    is_behind: bool,
    is_finished: bool,
    /// The process that has begun it.
    process: u32,
}

/// Why something new did not become a file.
#[derive(Debug)]
pub enum NoFile {
    /// What the system says about its name.
    System(io::Error),
    /// Everything else.
    Other(Error),
}

/// Where a draft is once there is one, or why there is none although there should be.
type Place = Arc<Lock<Option<io::Result<Draft>>>>;

impl Deref for Edit {
    type Target = File;

    fn deref(&self) -> &File {
        &self.file
    }
}

impl DerefMut for Edit {
    fn deref_mut(&mut self) -> &mut File {
        &mut self.file
    }
}

impl Edit {
    // ---- the beginning ----

    /// Open a file to change one of its HDUs. `what` says what for. A name means the same as for a reader, except that
    /// nobody can change a section of an image.
    pub fn open(at: At<'_>, what: &str) -> Result<Edit> {
        let edit = Edit::open_header(at, what)?;
        refuse_short_data(&edit, at)?;
        Ok(edit)
    }

    /// The same for the header of the last HDU, in a file that ends with it, and gets the data later.
    pub fn open_alone(at: At<'_>, what: &str) -> Result<Edit> {
        let mut edit = Edit::open_header(at, what)?;
        edit.is_alone = true;
        Ok(edit)
    }

    fn open_header(At { path, hdu, is_atomic }: At<'_>, what: &str) -> Result<Edit> {
        let name = names::parse(path)?;
        if name.has_section {
            let why = "an edit cannot be limited to the section of an image; see write_subset";
            return names::refuse(path, why);
        }
        let begin = Instant::now();
        let about = |why: &dyn Display| format!("Could not open FITS file {what}: {path}: {why}");
        let cannot = |why: &dyn Display| Error::Internal(about(why));
        let change = changing::open(name.path.as_ref(), PATIENCE).map_err(|error| match error.kind() {
            io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem => Error::Forbidden(about(&error)),
            _ => cannot(&error),
        })?;
        // The change before this one can have moved the HDU with this name.
        let hdu = if name.rest.is_empty() {
            hdu
        } else {
            hdu.saturating_add(Fits::open(path)?.first())
        };
        let mut edit = if is_atomic {
            // Others can read this one until the copy takes its place.
            change.rest();
            let copied = copy_beside(&change, name.path.as_ref());
            let (draft, copy, version) = copied.map_err(|error| cannot(&error))?;
            let mut edit = Edit::begin(draft, copy, path, begin)?;
            edit.original = Some((change, version));
            edit
        } else {
            Edit::in_place(change, path, begin)?
        };

        let mut start = [0; 2];
        if edit.size() >= 2 && edit.read_at(0, &mut start).is_ok() && packed::is_packed(start) {
            return Err(cannot(
                &"it is compressed as a whole, and cannot be changed in its place",
            ));
        }
        edit.go_to(hdu, what)?;
        Ok(edit)
    }

    /// Read the header of an HDU, which is the one that changes. `what` says what for.
    pub fn go_to(&mut self, hdu: usize, what: &str) -> Result<()> {
        let Edit { file, path, .. } = self;
        let opened = file.begin();
        opened.map_err(|fail| failed(format_args!("Could not open FITS file {what}: {path}"), fail))?;
        let number = i32::try_from(hdu).ok().and_then(|hdu| hdu.checked_add(1));
        let moved = number
            .ok_or(Fail(status::BAD_HDU_NUM))
            .and_then(|number| file.go_to(number));
        moved.map_err(|fail| failed(format_args!("Could not move to HDU {hdu} of {path}"), fail))
    }

    /// Write a new file. `replaces` says whether it may take the place of another one, which stays as it is until this
    /// one is complete. Without it, nothing may have the name, and the new file gets it as soon as there is one.
    ///
    /// As long as it is small, it is only in memory, and [`Edit::publish`] makes it [at once](Draft::at_once). So it
    /// can turn out late that there cannot be such a file, and [`Edit::no_file`] knows why.
    pub fn create(path: &str, replaces: Option<bool>) -> Result<Edit> {
        names::refuse_programs(path)?;
        let draft = Place::default();
        let storage = Storage::until(once_long(path.into(), replaces, draft.clone()));
        let mut edit = Edit::with(Ok(storage), path)?;
        (edit.draft, edit.replaces) = (draft, replaces);
        Ok(edit)
    }

    /// Create a file where none is, now. Others can find it, and wait until it is complete.
    pub fn create_now(path: &str) -> Result<Edit> {
        names::refuse_programs(path)?;
        let begin = Instant::now();
        let made = Draft::with_its_name(path.as_ref());
        let (draft, file) = made.map_err(|error| not_created(path, &error))?;
        Edit::begin(draft, file, path, begin)
    }

    /// Write to a draft. Its name should be one that [`names::refuse_programs`] accepts.
    pub fn begin(draft: Draft, file: fs::File, path: &str, begin: Instant) -> Result<Edit> {
        let edit = Edit::with(Storage::disk(file, begin), path)?;
        *edit.draft.lock() = Some(Ok(draft));
        Ok(edit)
    }

    /// Write to a file that was opened just now, in its place.
    pub fn in_place(change: Changing, path: &str, begin: Instant) -> Result<Edit> {
        Edit::with(Storage::shared(change, begin), path)
    }

    fn with(storage: io::Result<Storage>, path: &str) -> Result<Edit> {
        let storage = ready(storage, path)?;
        Ok(Edit::new(File::new(path.as_bytes(), storage, true), path))
    }

    /// Add HDUs to a file that exists. What it has already does not change. It has to end where its last HDU does: what
    /// is missing there would come from the first new one, and nobody would find that behind something else.
    pub fn behind(path: &str) -> Result<Edit> {
        let begin = Instant::now();
        let change = changing::open(path.as_ref(), PATIENCE).map_err(|error| Error::io(path.as_ref(), &error))?;
        check_end(&change, path)?;
        let storage = ready(Storage::shared(change, begin), path)?;
        let mut edit = Edit::new(File::behind(path.as_bytes(), storage), path);
        edit.is_behind = true;
        Ok(edit)
    }

    fn new(mut file: File, path: &str) -> Edit {
        // A file that ends too early should not look whole after a change.
        file.keeps_cut = true;
        Edit {
            file,
            path: path.to_owned(),
            draft: Place::default(),
            replaces: None,
            original: None,
            sums: None,
            lacks_sum: false,
            is_behind: false,
            is_finished: false,
            process: lock::process(),
        }
    }

    /// Whether this process has begun it. A child of that one has it as well, and leaves it alone unless it is told to
    /// go on with it.
    pub(super) fn is_ours(&self) -> bool {
        self.process == lock::process()
    }

    /// The file on the disk, for somebody who writes to it past everything else here.
    pub fn disk(&self) -> &fs::File {
        self.storage().file().expect("nobody makes one of a file in memory")
    }

    // ---- before the first byte changes ----

    /// Look at the checksums of the HDU, which are right in the end if they are right now. `what` is about to change.
    /// Nothing happens if there are none.
    pub fn keep_sums(&mut self, what: What) -> Result<()> {
        let has = |file: &mut File, name| file.find(name, 0).is_some();
        self.lacks_sum = has(self, "CHECKSUM") != has(self, "DATASUM");
        self.sums = Sums::before(self, what, pool::available())?;
        if self.lacks_sum {
            let done = self.take_room(self.size());
            done.map_err(|fail| incomplete("the checksums", fail))?;
        }
        Ok(())
    }

    /// The same for an HDU that gets checksums if it has none.
    pub fn renew_sums(&mut self, what: What) -> Result<()> {
        self.keep_sums(what)?;
        self.sums.get_or_insert(Sums::Unknown);
        Ok(())
    }

    /// Whether the HDU has one of the two checksums, and gets the other one.
    pub fn lacks_sum(&self) -> bool {
        self.lacks_sum
    }

    /// So many bytes come in the place of the old ones, and not as many as [`Edit::keep_sums`] has heard.
    pub fn count_new(&mut self, bytes: u64) {
        if let Some(Sums::Changed(_, moves)) = &mut self.sums {
            moves.new = bytes;
        }
    }

    /// Make sure that the disk has room for a file that is so long, and for what the checksums need beyond that.
    pub fn take_room(&mut self, size: i64) -> Done {
        // The card that is missing can be the first one of another block.
        let more = if self.lacks_sum { RECORD } else { 0 };
        self.file.take_room(whole_records(size).saturating_add(more))
    }

    // ---- the change ----

    /// Let `work` change the file, and finish that. After an error, all of it is taken back.
    pub fn change(self, what: &str, work: impl FnOnce(&mut Edit) -> Result<()>) -> Result<()> {
        self.change_if(what, |edit| work(edit).map(|()| true)).map(|_| ())
    }

    /// The same for somebody who may find out that nothing changes, and says false then.
    pub fn change_if(mut self, what: &str, work: impl FnOnce(&mut Edit) -> Result<bool>) -> Result<bool> {
        match work(&mut self) {
            Ok(true) => self.finish(what).map(|()| true),
            Ok(false) => Ok(false),
            Err(error) => Err(self.give_up(error)),
        }
    }

    /// Change nothing but the header. `work` gets a copy of it, so that the file does not change before all of it is
    /// right, and what is behind it moves only once.
    pub fn change_header(&mut self, work: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
        let mut header = self.header_alone();
        work(&mut header)?;
        let take = || {
            header.redefine()?;
            let more = header.layout.datastart - (self.layout.datastart - self.start());
            if more > 0 {
                self.take_room(self.size().saturating_add(more))?;
            }
            self.take_header(header)
        };
        take().map_err(|fail| failed("Failed to write a FITS header", fail))
    }

    // ---- the end ----

    /// Put everything in order, and hand it to the system. A draft gets its name.
    pub fn finish(mut self, what: &str) -> Result<()> {
        self.complete(what)?;
        let path = self.path.clone();
        self.publish(what, false).map_err(|why| match why {
            NoFile::System(error) => Error::io(path.as_ref(), &error),
            NoFile::Other(error) => error,
        })
    }

    /// The same without the name.
    pub fn complete(&mut self, what: &str) -> Result<()> {
        self.save(what).map_err(|error| self.give_up(error))?;
        self.is_finished = true;
        if self.is_behind {
            *LAST.lock() = Version::now(self.disk()).ok();
        }
        Ok(())
    }

    /// Hand all rows to the system, for somebody who goes on with more. From here on, nobody can take them back. What
    /// needs a look at all of the data waits for the end, such as the checksums.
    pub fn save_rows(&mut self, what: &str) -> Result<()> {
        self.file.save_rows().map_err(|fail| incomplete(what, fail))
    }

    fn save(&mut self, what: &str) -> Result<()> {
        let wrong = |fail| incomplete(what, fail);
        self.file.finish().map_err(wrong)?;
        if let Some(sums) = self.sums.take() {
            sums.after(&mut self.file, pool::available())?;
            self.file.redefine().map_err(wrong)?;
        }
        if !self.file.is_small().map_err(wrong)? {
            // As long as this can go wrong, the old bytes may come back.
            self.file.settle().map_err(wrong)?;
            self.file.hand_over().map_err(wrong)?;
            self.file.flush().map_err(wrong)?;
        }
        Ok(())
    }

    /// Why there is no file for something new that got long, if that is what went wrong.
    pub fn no_file(&self) -> Option<NoFile> {
        let error = self.draft.lock().take_if(|draft| draft.is_err())?.err()?;
        Some(self.not_created(error))
    }

    /// Whoever has said whether something new may replace a file hears from the system why it cannot be there.
    fn not_created(&self, error: io::Error) -> NoFile {
        match self.replaces {
            Some(_) => NoFile::System(error),
            None => NoFile::Other(not_created(&self.path, &error)),
        }
    }

    /// Give a draft its name, or the place of the file that it is a copy of. If it `lasts`, it survives a power
    /// failure, and so does what has become of any other file. `what` is the same as in [`Edit::complete`].
    pub fn publish(self, what: &str, lasts: bool) -> Result<(), NoFile> {
        if let Some((original, version)) = &self.original
            && Version::now(original).map_err(NoFile::System)? != *version
        {
            let changed = io::Error::other("another program has changed it meanwhile");
            return Err(NoFile::System(changed));
        }
        let draft = self.draft.lock().take();
        let done = match (draft, self.storage().bytes()) {
            (Some(draft), _) => draft.and_then(|draft| draft.publish(self.disk().try_clone()?, lasts)),
            (None, Some(bytes)) => {
                let made = Draft::at_once(self.path.as_ref(), self.replaces == Some(true), ENDING);
                let (mut draft, file) = made.map_err(|error| self.not_created(error))?;
                draft.fill(&file, bytes).map_err(|error| {
                    let text = format!("Failed to finish {what}, {INCOMPLETE} ({}: {error})", self.path);
                    NoFile::Other(Error::Internal(text))
                })?;
                draft.publish(file, lasts)
            }
            (None, None) if lasts => self.disk().try_clone().and_then(|disk| {
                // The disk can take long, and the file is whole for whoever waits for it.
                drop(self);
                disk.sync_all()
            }),
            (None, None) => Ok(()),
        };
        done.map_err(NoFile::System)
    }

    /// Take everything back. The error says so if that is not possible any more.
    pub fn give_up(&mut self, error: Error) -> Error {
        let place = format!("from HDU {} on", self.current());
        self.give_up_at(&place, error)
    }

    /// The same for somebody who knows better which part of the file is damaged then.
    pub fn give_up_at(&mut self, place: &str, error: Error) -> Error {
        let Some(lost) = self.file.undo().filter(|_| self.draft.lock().is_none()) else {
            return error;
        };
        let (path, first, last) = (&self.path, lost.start, lost.end - 1);
        error.at(format_args!(
            "{path} is damaged {place}, because only a part of the bytes {first} to {last} has changed"
        ))
    }
}

impl Drop for Edit {
    fn drop(&mut self) {
        if self.is_ours() && !self.is_finished {
            self.file.undo();
        }
    }
}

/// Makes a [new file](Edit::create) once it is so long that one call would not be the quickest way to write it.
fn once_long(path: PathBuf, replaces: Option<bool>, place: Place) -> Make {
    let mut most = None;
    let mut most_here = move |path: &Path| {
        *most.get_or_insert_with(|| {
            let folder = path.parent().filter(|folder| !folder.as_os_str().is_empty());
            if is_folder_far(folder.unwrap_or(".".as_ref())) {
                MOST_AT_ONCE_FROM_AFAR
            } else {
                MOST_AT_ONCE
            }
        })
    };
    Box::new(move |size| {
        if size <= MOST_AT_ONCE || size <= most_here(&path) {
            return Ok(None);
        }
        let made = match replaces {
            Some(replaces) => Draft::new(&path, replaces, ENDING),
            None => Draft::with_its_name(&path),
        };
        let (draft, file) = match made {
            Ok((draft, file)) => (Ok(draft), Ok(Some(file))),
            // Its text comes along on the way through the layer below, and its kind does not.
            Err(error) => {
                let text = error.to_string();
                (Err(error), Err(io::Error::other(text)))
            }
        };
        *place.lock() = Some(draft);
        file
    })
}

/// A file that exists, to which somebody only adds bytes, past everything else here.
pub(super) struct Out<'a> {
    pub file: Changing,
    path: &'a str,
}

impl Out<'_> {
    pub fn open(path: &str) -> Result<Out<'_>> {
        let file = changing::open(path.as_ref(), PATIENCE);
        let file = file.map_err(|error| Error::io(path.as_ref(), &error))?;
        Ok(Out { file, path })
    }

    /// Do something that makes the file longer. `work` gets the byte where it ends, and after an error it still does.
    pub fn grow<T>(&self, work: impl FnOnce(u64) -> Result<T>) -> Result<T> {
        let old = self.file.metadata().map_err(|error| self.failed(&error))?.len();
        let done = work(old).and_then(|done| match self.file.hand_over() {
            Ok(()) => Ok(done),
            Err(error) => Err(self.failed(&error)),
        });
        done.inspect_err(|_| {
            let _ = self.file.set_len(old);
        })
    }

    pub fn write(&self, bytes: &[u8], at: u64) -> Result<()> {
        self.file.write_all_at(bytes, at).map_err(|error| self.failed(&error))
    }

    pub fn failed(&self, error: &io::Error) -> Error {
        Error::io(self.path.as_ref(), error)
    }
}

/// The file that got new HDUs last, as it was then. It ends with them, and whoever adds one after the other does not
/// have to look at all of them again each time.
static LAST: Lock<Option<Version>> = Lock::new(None);

/// Refuse a file that does not end where its last HDU does.
fn check_end(file: &fs::File, path: &str) -> Result<()> {
    let failed = |error: io::Error| Error::io(path.as_ref(), &error);
    let version = Version::now(file).map_err(failed)?;
    if *LAST.lock() == Some(version) {
        return Ok(());
    }
    let refuse = |why: String| Err(Error::File(format!("{path}: no HDU can follow, because {why}")));
    let fits = Fits::open_path(path)?;
    if fits.source().version().is_none() {
        return refuse("the file is compressed as a whole".into());
    }
    let last = fits.count()?.checked_sub(1);
    let end = last.map_or(Ok(0), |last| {
        let hdu = fits.hdu(last as i64, "at the end")?;
        Ok(hdu.data.end)
    })?;
    let size = version.size;
    match end {
        0 => refuse("the file has none yet".into()),
        _ if end > size => refuse(format!(
            "the file is cut off: its last one ends at byte {end}, and it has {size} bytes"
        )),
        _ if end < size => refuse(format!(
            "behind the last one, which ends at byte {end}, are {} bytes that are none. If nobody needs them, `truncate \
             -s {end}` takes them away",
            size - end
        )),
        _ => Ok(()),
    }
}

fn ready(storage: io::Result<Storage>, path: &str) -> Result<Storage> {
    errors::clear();
    let mut storage = storage.map_err(|error| Error::io(path.as_ref(), &error))?;
    storage.threads = pool::available();
    Ok(storage)
}

/// Copy a file, and tell what is known about it.
fn copy_beside(file: &fs::File, path: &Path) -> io::Result<(Draft, fs::File, Version)> {
    let version = Version::now(file)?;
    let (draft, copy) = Draft::new(path, true, ENDING)?;
    copying::copy(file, 0..version.size, &copy, 0, pool::available())?;
    Ok((draft, copy, version))
}

/// Whatever is written into an HDU that ends too early would hide that something is missing.
fn refuse_short_data(file: &File, At { path, hdu, .. }: At<'_>) -> Result<()> {
    let layout = &file.layout;
    if layout.datastart == DATA_UNDEFINED {
        return Ok(());
    }
    // THEAP can count the gap before the heap twice, together with PCOUNT.
    let rows = if layout.hdutype == IMAGE_HDU {
        layout.heapstart
    } else {
        layout.rowlength.saturating_mul(layout.numrows)
    };
    let declared = rows.saturating_add(layout.heapsize);
    let there = file.size().saturating_sub(layout.datastart).max(0);
    if there >= declared {
        return Ok(());
    }
    Err(Error::File(format!(
        "{path}: HDU {hdu}: data truncated ({there} of {declared} bytes)"
    )))
}

const INCOMPLETE: &str = "the file is incomplete: disk full, quota or file-size limit?";

pub(super) fn incomplete(what: &str, fail: Fail) -> Error {
    failed(format_args!("Failed to finish {what}, {INCOMPLETE}"), fail)
}

fn not_created(path: &str, error: &io::Error) -> Error {
    Error::Internal(format!("Could not create FITS file {path}: {error}"))
}
