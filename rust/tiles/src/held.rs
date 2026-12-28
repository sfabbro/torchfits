//! An image that stays open for a caller, who gets one version of its file with every request, although other programs
//! can write to it at any time.

use std::ffi::{CStr, CString};
use std::fs::File;
use std::hash::Hash;
use std::path::{self, Path, PathBuf};
use std::sync::Arc;
use std::thread::sleep;
use std::time::{Duration, Instant};

use bolide_base::lock::{Latest, Lock};
use bolide_base::steady::{print, steady, steady_by};

use crate::disk::{Disk, Shared};
use crate::fits::Header;
use crate::hdus::Name;
use crate::image::{Image, Options};
use crate::kernels::Kernels;
use crate::layout::{Rules, UNREAD};
use crate::{Error, Result, below, file_error};

/// So long does somebody wait who has to notice every change of a file from then on, and whose file is [still too
/// fresh](Image::is_fresh) for that. The largest steps in which a file system counts the time are 2 s.
const LONGEST: Duration = Duration::from_millis(2100);
const PAUSE: Duration = Duration::from_millis(1);

/// `bl_image`
pub struct Held {
    /// As the last request has found it.
    image: Latest<Image>,
    /// None until the caller knows something that is only true for this version of the file. From then on, these are
    /// the images of this version that had to be opened again, because the caller can point to something in them.
    /// Whoever puts another image into the place of the last one has this lock, and so does whoever changes the last
    /// one.
    known: Lock<Option<Vec<Arc<Image>>>>,
    /// As the caller has given it, for errors.
    path: Option<PathBuf>,
    /// How to open the image once more. None if its bytes are in memory, where nobody changes them.
    again: Option<Again>,
    /// What the user should know about the image, although it can be read.
    warning: Option<CString>,
}

struct Again {
    file: Arc<File>,
    /// Its name from the root, because the process can go to another folder.
    index: Option<PathBuf>,
    hdu: Option<Name>,
    /// Without the index.
    options: Options<'static>,
}

impl Held {
    /// Open an image in the file at this path. `hdu` is its name, unless the options have its number.
    pub fn open(path: &Path, hdu: Option<Name>, options: &Options) -> Result<Held> {
        let held = Held::new(hdu, options, || Disk::open(path, options.reading));
        let mut held = held.map_err(|error| match error {
            Error::File(text) => file_error!("{}: {text}", path.display()),
            error => error,
        })?;
        held.path = Some(path.to_owned());
        Ok(held)
    }

    /// The same for a file that is open already.
    pub fn from_file(file: File, hdu: Option<Name>, options: &Options) -> Result<Held> {
        let file = Arc::new(file);
        Held::new(hdu, options, || Disk::from_file(file.clone(), options.reading))
    }

    /// The same for the bytes of a file, which nobody changes.
    pub fn from_memory(bytes: Shared, hdu: Option<Name>, options: &Options) -> Result<Held> {
        Held::new(hdu, options, || Ok(Disk::from_memory(bytes.clone())))
    }

    fn new(hdu: Option<Name>, options: &Options, disk: impl Fn() -> Result<Disk>) -> Result<Held> {
        if hdu.is_some() && (options.hdu.is_some() || options.header.is_some()) {
            let text = "the name of an HDU leaves no choice, so give neither its number nor its header";
            return Err(Error::Argument(text.to_owned()));
        }
        let open = |disk| named(disk, hdu.as_ref(), options);
        let image = at_rest(|| open(disk()?)).or_else(|error| match Disk::unpacked(disk)? {
            Some(disk) if disk.is_cut() => open(disk).map_err(|error| match error {
                Error::File(text) => file_error!("{text}. The end of the packed file is missing"),
                error => error,
            }),
            Some(disk) => open(disk),
            None => Err(error),
        });
        let image = Arc::new(image?);
        image.rest();
        let again = image.disk().shared_file().map(|file| Again {
            file: file.clone(),
            index: options
                .index
                .map(|index| path::absolute(index).unwrap_or(index.to_owned())),
            hdu,
            options: Options {
                index: None,
                hdu: options.hdu,
                // Other HDUs can have moved it.
                header: options.header.filter(|_| options.hdu.is_none()),
                cell_px: options.cell_px,
                keep: options.keep,
                reading: options.reading,
            },
        });
        Ok(Held {
            warning: warning_about(&image),
            image: Latest::new(image),
            known: Lock::default(),
            path: None,
            again,
        })
    }

    /// The same error with the image that it is about. Somebody who reads thousands of files has to know which one is
    /// damaged. What the caller has asked for wrongly has nothing to do with the file.
    fn about(&self, error: Error) -> Error {
        let Error::File(text) = error else { return error };
        let hdu = self.last().layout().hdu;
        let path = self.path.iter().map(|path| format!("{}, ", path.display()));
        file_error!("{}HDU {hdu}: {text}", path.collect::<String>())
    }

    /// The image as the last request has found it. All that `bl_describe` says is true for every version.
    pub fn last(&self) -> Arc<Image> {
        self.image.get()
    }

    /// What the user should know about the image, although it can be read.
    pub fn warning(&self) -> Option<&CStr> {
        self.warning.as_deref()
    }

    /// Make something of the image as it is now, and make it again if another program writes to the file meanwhile.
    /// `work` ends with a [look at the file](Image::look_at_file), as [`Image::read`] does, unless it fails.
    pub fn with<T: Hash>(&self, mut work: impl FnMut(&Image) -> Result<T>) -> Result<T> {
        // If nobody has written to the file until the end, nobody had before, and one question to the system is enough.
        let mut last = Some(self.last()).filter(|image| !image.is_fresh());
        let mut work = || {
            let image = last.take().map_or_else(|| self.now(), Ok)?;
            let made = work(&image);
            if made.is_err() {
                // What seems damaged can be a new version, whose tiles are elsewhere.
                image.look_at_file()?;
            }
            made
        };
        steady(|| work().map_err(below)).map_err(|error| self.about(error.into()))
    }

    /// The same for somebody who learns something about the tiles of the image, or relies on that. From then on, a
    /// change of the file is an error, because that would not be true any more. What belongs to the image stays where
    /// it is until this is dropped.
    pub fn with_tiles<T: Hash>(&self, mut work: impl FnMut(&Image) -> Result<T>) -> Result<T> {
        // An earlier change concerns nobody, unless somebody has been here before. A later one has to be seen.
        let start = Instant::now();
        loop {
            self.with(Image::look_at_file)?;
            let mut known = self.known.lock();
            if known.is_some() || !self.last().is_fresh() || start.elapsed() > LONGEST {
                known.get_or_insert_default();
                break;
            }
            drop(known);
            sleep(PAUSE);
        }
        self.with(|image| {
            let made = work(image)?;
            image.look_at_file()?;
            Ok(made)
        })
    }

    /// The image in the file as it is after a change.
    fn now(&self) -> Result<Arc<Image>> {
        let image = self.last();
        // Another thread may have been here already.
        let Some(again) = self.again.as_ref().filter(|_| image.has_changed() || image.is_fresh()) else {
            return Ok(image);
        };
        let new = Arc::new(again.open()?);
        let is_same = new.layout().face() == image.layout().face() && new.index().cell_px == image.index().cell_px;
        if !is_same {
            let text = "another program has put another image into the file since it was opened, so open it again";
            return Err(Error::File(text.to_owned()));
        }
        let mut known = self.known.lock();
        let last = self.last();
        if known.is_some() {
            // Another thread can have opened it again too, and asked for its tiles. If the file has changed since then,
            // `work` finds that out.
            if !Arc::ptr_eq(&last, &image) && !last.is_fresh() {
                return Ok(last);
            }
            // If only its disk has failed for a moment, the tiles are the same.
            if !new.disk().is_same_version(last.disk()) {
                return Err(is_known());
            }
        }
        new.take_kernels_of(&last);
        let old = self.image.replace(new.clone());
        known.iter_mut().for_each(|known| known.push(old.clone()));
        Ok(new)
    }

    /// Change the kernels for all requests that start later.
    pub fn set_kernels(&self, change: impl FnOnce(&mut Kernels)) {
        let _known = self.known.lock();
        self.last().set_kernels(change);
    }
}

impl Again {
    fn open(&self) -> Result<Image> {
        let options = Options {
            index: self.index.as_deref(),
            ..self.options
        };
        let disk = Disk::from_file(self.file.clone(), options.reading);
        let image = disk.and_then(|disk| named(disk, self.hdu.as_ref(), &options));
        image.map_err(|error| file_error!("another program has written to the file since it was opened: {error}"))
    }
}

/// The image with this name if there is one, and else the one that the options ask for.
fn named(disk: Disk, name: Option<&Name>, options: &Options) -> Result<Image> {
    let open = |disk, options: &Options| Image::by_rules(disk, options, Rules::Standard);
    let Some(name) = name else { return open(disk, options) };
    if options.index.is_none() {
        let hdu = name.find(&disk).inspect_err(|_| {
            // Another program may write the file right now.
            disk.look_at_file();
        })?;
        let (hdu, header) = (Some(hdu.number), Some(hdu.start));
        return open(
            disk,
            &Options {
                hdu,
                header,
                ..*options
            },
        );
    }
    // The index knows where its image is. So nobody has to look at the HDUs in front of it.
    let image = open(disk, options)?;
    let (hdu, head) = (image.layout().hdu, &image.layout().head);
    if !name.is_of(&Header::read(image.disk(), head.start)?) {
        return Err(file_error!("the index is about HDU {hdu}, which is not {name}"));
    }
    Ok(image)
}

/// See [`Held::warning`].
fn warning_about(image: &Image) -> Option<CString> {
    let is_unread = |(bit, name): (i32, &'static str)| (image.layout().unread & bit != 0).then_some(name);
    let unread: Vec<_> = UNREAD.into_iter().filter_map(is_unread).collect();
    let cards = (!unread.is_empty()).then(|| {
        let cards = unread.join(" and ");
        format!("ignoring {cards}, because no number can be read there")
    });
    let end = "the end of this packed file is missing, so nobody could check its content";
    let end = image.disk().is_cut().then(|| end.to_owned());
    let all: Vec<_> = end.into_iter().chain(cards).collect();
    let text = CString::new(all.join("; ")).expect("these texts have no zeros");
    (!all.is_empty()).then_some(text)
}

fn is_known() -> Error {
    file_error!("another program has written to the file since somebody asked for its tiles, so open it again")
}

/// Open an image when nobody writes to its file.
fn at_rest(mut open: impl FnMut() -> Result<Image>) -> Result<Image> {
    let mut open = || {
        let image = open()?;
        image.look_at_file()?;
        Ok(image)
    };
    Ok(steady_by(
        || open().map_err(below),
        |image| print(&image.layout().face()),
    )?)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use std::thread;

    use super::*;
    use crate::disk::{Keep, Reading};
    use crate::numbers::Type;

    pub(crate) const SEEN: Options = Options {
        hdu: None,
        header: None,
        index: None,
        cell_px: None,
        keep: Keep::Mapped,
        reading: Reading {
            readers: None,
            gap: None,
        },
    };

    /// A FITS file with one row of numbers.
    pub(crate) fn row(numbers: &[u8]) -> Vec<u8> {
        let sides = format!("NAXIS1  = {:>20}", numbers.len());
        let mut file = String::new();
        for card in [
            "SIMPLE  = T",
            "BITPIX  = 8",
            "NAXIS   = 2",
            &sides,
            "NAXIS2  = 1",
            "END",
        ] {
            file += &format!("{card:80}");
        }
        let mut file = file.into_bytes();
        file.resize(2880, b' ');
        file.extend(numbers);
        file.resize(5760, 0);
        file
    }

    fn numbers(held: &Held) -> Result<Vec<u8>> {
        held.with(|image| {
            let shape = image.layout().grid.shape.clone();
            let mut out = vec![0; shape.iter().product()];
            image.read(Type::U8, false, &[0, 0], &shape, 1, &mut out)?;
            Ok(out)
        })
    }

    #[test]
    fn a_caller_gets_each_version_until_they_know_the_tiles() {
        let path = std::env::temp_dir().join(format!("torchfits-held-{}", std::process::id()));
        std::fs::write(&path, row(&[1, 2, 3])).unwrap();
        let held = Held::open(&path, None, &SEEN).unwrap();
        for version in [[1, 2, 3], [4, 5, 6]] {
            std::fs::write(&path, row(&version)).unwrap();
            assert_eq!(numbers(&held).unwrap(), version);
        }
        std::fs::write(&path, row(&[7, 8])).unwrap();
        let error = numbers(&held).unwrap_err().to_string();
        assert!(error.contains("another image"), "{error}");
        std::fs::write(&path, row(&[9, 9, 9])).unwrap();
        // It is the new version whose tiles they know.
        assert_eq!(held.with_tiles(|image| Ok(image.layout().tiles.len())).unwrap(), 1);
        assert_eq!(numbers(&held).unwrap(), [9; 3]);
        std::fs::write(&path, row(&[1, 1, 1])).unwrap();
        assert!(numbers(&held).unwrap_err().to_string().contains("its tiles"));
        assert!(held.with_tiles(|_| Ok(())).is_err());
        assert_eq!(numbers(&Held::open(&path, None, &SEEN).unwrap()).unwrap(), [1; 3]);
        std::fs::remove_file(&path).unwrap();
    }

    /// All of them open the image again, some of them more than once, and only one gets to know its tiles.
    #[test]
    fn a_thread_that_asks_for_tiles_is_no_error_for_others() {
        let path = std::env::temp_dir().join(format!("torchfits-held-threads-{}", std::process::id()));
        for _ in 0..200 {
            std::fs::write(&path, row(&[1, 2, 3])).unwrap();
            let held = Held::open(&path, None, &SEEN).unwrap();
            std::fs::write(&path, row(&[4, 5, 6])).unwrap();
            let (start, is_known) = (Barrier::new(9), AtomicBool::new(false));
            thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(|| {
                        start.wait();
                        loop {
                            let is_last = is_known.load(Relaxed);
                            assert_eq!(numbers(&held).unwrap(), [4, 5, 6]);
                            if is_last {
                                break;
                            }
                        }
                    });
                }
                start.wait();
                held.with_tiles(|image| Ok(image.layout().tiles.len())).unwrap();
                is_known.store(true, Relaxed);
            });
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_disk_that_failed_for_a_moment_leaves_the_tiles_as_they_are() {
        let path = std::env::temp_dir().join(format!("torchfits-held-lost-{}", std::process::id()));
        std::fs::write(&path, row(&[1, 2, 3])).unwrap();
        for knows_tiles in [false, true] {
            let held = Held::open(&path, None, &SEEN).unwrap();
            if knows_tiles {
                held.with_tiles(|_| Ok(())).unwrap();
            }
            let before = Arc::downgrade(&held.last());
            held.last().disk().lose();
            assert_eq!(numbers(&held).unwrap(), [1, 2, 3]);
            // The caller can point to something in the old one.
            assert_eq!(before.upgrade().is_some(), knows_tiles);
            assert_eq!(held.with_tiles(|image| Ok(image.layout().tiles.len())).unwrap(), 1);
        }
        std::fs::remove_file(&path).unwrap();
    }
}
