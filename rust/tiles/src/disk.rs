//! Bytes of a file. At first every request reads the ranges that it needs, and when that was done often enough, all
//! tiles are read once and stay in memory. Those that the page cache has are not copied, but mapped, and a file that
//! the caller has in memory is used where it is. How many reads there are at the same time, and how large they are,
//! depends on how fast the storage answers.
//!
//! `ahead` is for requests with many parts: it reads the next ones while others are decoded.

mod ahead;

use std::cell::RefCell;
use std::fs::{File, Metadata};
use std::hint::black_box;
use std::io::{self, ErrorKind};
use std::ops::{Deref, Range};
use std::panic::resume_unwind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use bolide_base::direct::{self, Direct, Loaded, Way};
use bolide_base::file::{self, Source as _, Version, fill, look_up, read_from_afar, will_need, will_need_from_afar};
use bolide_base::lock::{Lock, Once};
use bolide_base::lost::{self, Since};
use bolide_base::memory::{ALIGNED, Buffer};
use bolide_base::steady::{Rest, print, steady_by};
use bolide_base::{changing, pool, steady};
use bolide_map::Map;

use crate::kernels::PADDING;
use crate::packed::{Unpacked, packer, unpack};
use crate::{Error, Result, below, file_error};

/// Longer ranges are read in parts of this size, so that all readers have work.
const LONGEST_READ: usize = 1 << 20;
/// These parts are smaller when something else happens to the bytes, which should still be in the processor's cache.
const LONGEST_TURN: usize = 1 << 19;
/// A thread that writes what becomes of the bytes past its caches reads so many at once, always to the same place. They
/// are in the second cache of any processor then, and the memory only has to take the result.
const THROUGH: usize = 1 << 17;
/// When a disk has to bring a long range, it comes in pieces of this size.
const LONG_PIECE: usize = 4 << 20;
/// Every thread gets several pieces of a whole range, so that nobody waits long for the slowest one.
const PIECES_PER_THREAD: usize = 8;
/// [`Disk::read`] takes at least this many bytes at once. Most headers are shorter.
const SHORTEST_READ: u64 = 1 << 15;
/// If a disk has to bring them, it brings so many together. While it is busy with the rest, somebody can read what has
/// come first. In a compressed image, a table follows the header, and nobody knows how long it is before that.
const SOON: u64 = 1 << 17;
/// What a disk can [begin](file::begin) with when somebody opens a file for one of its images.
pub const FIRST_READS: [Range<u64>; 2] = [0..SHORTEST_READ, SHORTEST_READ..SOON];
/// It takes this many times less to use the page cache's own copy of some bytes than to make another one. For files
/// from far away it is the other way around, because the system cannot show many of their pages at once.
const MAPPING: u64 = 8;
const MAPPING_FROM_AFAR: u64 = 3;
/// A read through a network counts as much as so many from memory, and all of them count no more than this together.
const FAR: u32 = 2;
const MOST_FAR: u32 = 4 * FAR;
/// The system knows about so many of the bytes that come next, if they come from a disk. Every read counts as at least
/// so many, because a disk does not work on more than some hundred at once.
const KNOWN: u64 = 4 << 20;
const LEAST_KNOWN: u64 = KNOWN / 128;
/// A network takes far more of them, as [`file::known_from_afar`] says. Each request is a round trip, so the system
/// gets to know no less than this at once.
const MORE_FROM_AFAR: u64 = 8 << 20;
/// So many short reads are one piece of work, unless each of them is a round trip.
const READS_AT_ONCE: usize = 64;
/// If a disk brings this many ranges soon, it takes less time to map the file and to wait for its pages than to read
/// each of them.
const MAPPED_SOON: usize = 32;
/// The system reads so many bytes in one go, and needs no hint for that.
const AT_ONCE: u64 = 1 << 19;
/// No disk needs less time than this, so much for each read, and a quarter of a nanosecond for each byte.
const NO_DISK: Duration = Duration::from_micros(5);
const NO_DISK_EACH: Duration = Duration::from_nanos(500);
/// Reads of fewer bytes are short.
const SHORT: usize = 1 << 16;
/// When fewer than one of so many reads had to wait, the page cache has nearly everything.
const FEW_WAIT: u32 = 8;
/// A compressed image is mapped when requests with many small pieces have cost so many times as much as to read
/// everything between these pieces.
const PIECES_BEFORE_MAPPING: u64 = 3;
/// From the other end of a network, a whole file with so many bytes comes in one read, because it takes hardly longer
/// than a part of it, and the next round trip twice as long.
pub const WHOLE_FROM_AFAR: u64 = 2 << 20;
/// Between all ranges of a request, so many bytes may come that nobody needs, if there are fewer reads then.
const BETWEEN_FROM_AFAR: u64 = 4 << 20;
/// No system has smaller pages.
const PAGE: u64 = 1 << 12;
/// One byte of so many tells whether the page cache has them, but there are never more samples than this.
const SAMPLED: u64 = 1 << 22;
const MOST_SAMPLES: u64 = 8;

/// Where bytes come from, and how they are read best from there.
struct Source {
    /// Reads that take longer than this many microseconds each, and so many nanoseconds for every byte, came from
    /// farther away. For the page cache, that only counts where the system does not say whether a thread had to wait.
    wait_us: u64,
    byte_ns: u64,
    /// Reads at the same time.
    readers: usize,
    /// One more read costs this thread as much as so many bytes. Ranges that are closer than this are read as one.
    gap: u64,
    /// The same for a disk, which gets the hints. What lies between two ranges comes to the page cache then, but nobody
    /// copies it.
    gap_on_disk: u64,
}

/// The nearest one first.
const SOURCES: [Source; 4] = [
    // The page cache. No disk answers in 25 microseconds.
    Source {
        wait_us: 25,
        byte_ns: 1,
        readers: 1,
        gap: 1 << 11,
        gap_on_disk: 0,
    },
    // A disk without moving parts, in this machine. It works on many reads at once.
    Source {
        wait_us: 250,
        byte_ns: 2,
        readers: 8,
        gap: 1 << 11,
        gap_on_disk: 1 << 13,
    },
    // Any other disk. Those in a cloud often do no more than some thousand reads in a second, however small they are.
    Source {
        wait_us: 1000,
        byte_ns: 10,
        readers: 8,
        gap: 1 << 11,
        gap_on_disk: 1 << 15,
    },
    // Storage at the other end of a network, which answers slowly, but many reads at once.
    Source {
        wait_us: u64::MAX,
        byte_ns: 0,
        readers: 64,
        gap: 1 << 18,
        gap_on_disk: 1 << 18,
    },
];
/// The places of the first and of the last one there.
const NEAR: usize = 0;
const FAR_AWAY: usize = SOURCES.len() - 1;

fn is_gone() -> Error {
    file_error!("a part of the file is gone since it was opened, or cannot be read")
}

/// Where to look for one of so many samples of a range: in the middle of its part. The system has often read the
/// beginning already, because it follows what was read last.
pub fn middle_of(range: &Range<u64>) -> impl Fn(u64, u64) -> u64 {
    let (start, length) = (range.start, range.end - range.start);
    move |i, samples| start + (2 * i + 1) * length / (2 * samples)
}

/// Whether reads that were planned for one of these need another plan, because their bytes come from the other one.
fn needs_other_plan(planned: usize, found: usize) -> bool {
    found > planned && (planned == NEAR || found == FAR_AWAY)
}

/// What some reads have taken together. One of them alone says little when there are many, because the system can
/// interrupt any of them for longer than a disk needs.
#[derive(Clone, Copy, Default)]
struct Effort {
    reads: u32,
    bytes: u64,
    time: Duration,
    /// So many of them had to wait for something, if the system tells.
    waited: Option<u32>,
}

impl Effort {
    /// Measure so many reads of `bytes` bytes together, or anything else that takes some from the file.
    fn of<T>(reads: usize, bytes: usize, read: impl FnOnce() -> T) -> (T, Effort) {
        // To ask the system takes as long as a short read from memory. If a disk brings such a read, what this thread
        // has waited for since the last question counts as well.
        let before = if bytes > SHORT {
            pool::waits()
        } else {
            pool::last_waits()
        };
        let start = Instant::now();
        let result = read();
        let time = start.elapsed();
        let (reads, bytes) = (reads as u32, bytes as u64);
        let no_disk = NO_DISK + NO_DISK_EACH * reads + Duration::from_nanos(bytes / 4);
        let waited = if time < no_disk {
            Some(0)
        } else {
            let waits = before.zip(pool::waits()).map(|(before, after)| after - before);
            waits.map(|waits| u32::try_from(waits).unwrap_or(reads).min(reads))
        };
        let effort = Effort {
            reads,
            bytes,
            time,
            waited,
        };
        (result, effort)
    }

    /// The same for reads that the system knew about before. Most of them do not wait then, and those that do tell how
    /// far away the bytes are.
    fn of_waits(self) -> Effort {
        let reads = self.waited.unwrap_or(1).max(1);
        Effort { reads, ..self }
    }

    fn add(&mut self, other: Effort) {
        self.waited = if self.reads == 0 {
            other.waited
        } else {
            self.waited.zip(other.waited).map(|(some, more)| some + more)
        };
        self.reads += other.reads;
        self.bytes += other.bytes;
        self.time += other.time;
    }

    /// The place in [`SOURCES`] of the one that these reads came from, on average.
    fn source(&self) -> usize {
        let is_near = |source: &Source| {
            let transfer = Duration::from_nanos(source.byte_ns * self.bytes);
            let wait = Duration::from_micros(source.wait_us).saturating_mul(self.reads);
            self.time <= wait.saturating_add(transfer)
        };
        let nearest = match self.waited {
            // On a busy machine, a copy can take longer than a disk.
            Some(waited) if waited <= self.reads / FEW_WAIT => return NEAR,
            Some(_) => NEAR + 1,
            None => NEAR,
        };
        let place = SOURCES[nearest..].iter().position(is_near);
        place.map_or(FAR_AWAY, |place| nearest + place)
    }
}

/// What the caller decides about reads. Everything else depends on the storage.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reading {
    /// The number of reads at the same time.
    pub readers: Option<usize>,
    /// Ranges of the file that are closer than this many bytes are read as one.
    pub gap: Option<u64>,
}

/// Which copy of the compressed image stays, once that has paid off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// None. Every request reads from the file.
    Nothing,
    /// The one that the page cache has. Decoding takes so much longer than a copy that a compressed image only uses it
    /// for those who would read many small pieces.
    Mapped,
    /// The one that the page cache has, or else one in memory.
    Copied,
}

/// The bytes of a whole file, which somebody has in memory.
pub type Shared = Arc<dyn AsRef<[u8]> + Send + Sync>;

enum Origin {
    /// With the version that was opened.
    File(Arc<File>, Version),
    Memory(Shared),
}

pub struct Disk {
    origin: Origin,
    /// What somebody has called the file, for errors.
    path: Option<PathBuf>,
    pub size: u64,
    /// So many bytes from the start on were in memory or on their way when somebody opened the file.
    begun: u64,
    /// Whether the storage is at the other end of a network, as far as it tells. The bytes can be in the page cache
    /// even so.
    is_remote: bool,
    reading: Reading,
    /// What [`Disk::read`] read last, as long as somebody may still need it.
    window: Lock<Option<Piece>>,
    /// Where the last reads came from.
    source: AtomicUsize,
    /// How sure it is that reads are round trips through a network.
    far: AtomicU32,
    /// Reads of the image that go past the page cache.
    direct: Direct,
    /// See [`file::File::is_fresh`].
    is_fresh: bool,
    /// See [`file::File::is_young`].
    is_young: bool,
    since: Since,
    /// Whether somebody has written to the file since it was opened, or a map of it was [lost].
    has_changed: AtomicBool,
    /// Whether the file has been shorter than it was when it was opened.
    was_cut: AtomicBool,
    /// What came out of a packed file is in memory of its own: how many bytes, and whether the end of the file is
    /// missing.
    unpacked: usize,
    is_cut: bool,
}

/// Bytes of a file from `start` on. Pieces of the same read share their memory.
#[derive(Clone)]
pub struct Piece {
    data: Arc<Buffer>,
    start: u64,
    part: Range<usize>,
}

impl Piece {
    fn part(&self, range: &Range<u64>) -> Option<Piece> {
        let place = |at: u64| usize::try_from(at.checked_sub(self.start)?).ok();
        let part = place(range.start)?..place(range.end)?;
        (part.end <= self.data.len()).then(|| Piece { part, ..self.clone() })
    }

    /// Everything from here on that was read together, if this place is in it or right behind it.
    fn from(&self, start: u64) -> Option<Piece> {
        let end = self.start + self.data.len() as u64;
        (start <= end).then(|| self.part(&(start..end)))?
    }

    /// This piece, and everything behind it that was read together with it.
    pub fn with_the_rest(self) -> Piece {
        let part = self.part.start..self.data.len();
        Piece { part, ..self }
    }

    /// Bytes of memory that stay as long as this piece does.
    pub fn memory(&self) -> usize {
        self.data.len()
    }
}

impl Deref for Piece {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.data[self.part.clone()]
    }
}

/// The version of an open file. Windows only tells it for the file, and not with the rest that is known about it.
#[cfg_attr(unix, allow(clippy::unnecessary_wraps))]
fn version(_file: &File, _about: &Metadata) -> io::Result<Version> {
    #[cfg(unix)]
    return Ok(Version::of(_about));
    #[cfg(not(unix))]
    Version::now(_file)
}

/// Whether an open file is far away.
#[cfg_attr(unix, allow(clippy::unnecessary_wraps))]
fn is_far(_file: &File, _about: &Metadata) -> io::Result<bool> {
    #[cfg(unix)]
    return Ok(file::is_far(_about));
    #[cfg(not(unix))]
    file::comes_from_afar(_file)
}

impl Disk {
    pub fn open(path: &Path, reading: Reading) -> Result<Disk> {
        let open = || {
            // Opening a pipe would wait for its other end.
            let about = look_up(path)?;
            if !about.is_file() {
                return Err(io::Error::other("not a file"));
            }
            let file = File::open(path)?;
            if is_far(&file, &about)? {
                file::read_nothing_else(&file);
            }
            Ok(file)
        };
        let (file, effort) = Effort::of(1, 0, open);
        let file = file.map_err(|error| file_error!("{error}"))?;
        let disk = Disk::from_file(Arc::new(file), reading)?;
        disk.remember(&effort);
        Ok(disk)
    }

    /// Read from a file that is open already, and that others may read as well.
    pub fn from_file(file: Arc<File>, reading: Reading) -> Result<Disk> {
        let about = file.metadata().map_err(|error| file_error!("{error}"))?;
        if !about.is_file() {
            return Err(file_error!("not a file"));
        }
        let at_rest = steady::at_rest(&file);
        if at_rest.is_none() && changing::is_under_way(&file) {
            return Err(file_error!("{}", changing::UNDER_WAY));
        }
        let Rest {
            version,
            is_fresh,
            is_young,
        } = at_rest.unwrap_or(Rest {
            version: version(&file, &about).map_err(|error| file_error!("{error}"))?,
            is_fresh: true,
            is_young: true,
        });
        let is_far = is_far(&file, &about).map_err(|error| file_error!("{error}"))?;
        Ok(Disk {
            is_fresh,
            is_young,
            ..Disk::new(Origin::File(file, version), version.size, is_far, reading)
        })
    }

    /// The same for a file about which somebody knows more.
    pub fn of(file: &file::File, reading: Reading) -> Disk {
        let origin = Origin::File(file.file().clone(), file.opened());
        Disk {
            begun: file.begun(),
            is_fresh: file.is_fresh(),
            is_young: file.is_young(),
            ..Disk::new(origin, file.size(), file.is_far(), reading).named(file.path())
        }
    }

    /// The same with the name of the file, for errors.
    pub fn named(self, path: &Path) -> Disk {
        let path = Some(path.to_owned()).filter(|path| !path.as_os_str().is_empty());
        Disk { path, ..self }
    }

    /// The name of the file, if somebody has given it.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// The same for somebody who has the first bytes of the file already.
    pub fn with_start(self, start: Buffer) -> Disk {
        let window = Lock::new(Some(Piece {
            part: 0..start.len(),
            data: Arc::new(start),
            start: 0,
        }));
        Disk { window, ..self }
    }

    /// Use the bytes of a file that is in memory.
    pub fn from_memory(bytes: Shared) -> Disk {
        let size = (*bytes).as_ref().len() as u64;
        Disk::new(Origin::Memory(bytes), size, false, Reading::default())
    }

    /// What is in a file that something like gzip has packed as a whole, or None if nothing has. All of it is in memory
    /// then, and whatever happens to the file does not matter any more. It looks for that when a file turns out to be
    /// no FITS file as it is, so nobody else has to wait for the answer. `open` gives the file as it is.
    pub fn unpacked(open: impl Fn() -> Result<Disk>) -> Result<Option<Disk>> {
        let open = || {
            let disk = open()?;
            let start = disk.read(0..disk.size.min(8))?;
            let packed = packer(&start).map(|packer| Ok((packer, disk.all()?)));
            disk.look_at_file();
            packed.transpose()
        };
        let print = |packed: &Option<(_, Shared)>| packed.as_ref().map_or(0, |(_, bytes)| print((**bytes).as_ref()));
        let packed = steady_by(|| open().map_err(below), print)?;
        let Some((packer, packed)) = packed else {
            return Ok(None);
        };
        let unpacked = unpack((*packed).as_ref());
        let Unpacked { bytes, is_cut } = unpacked.map_err(|error| match error.kind() {
            ErrorKind::Unsupported => file_error!("{packer} has packed the whole file, so unpack it first"),
            ErrorKind::OutOfMemory => file_error!("there is no memory for what {packer} has packed in this file"),
            ErrorKind::UnexpectedEof => file_error!("{packer} has packed the whole file, and nothing of it is there"),
            _ => file_error!("{packer} has packed the whole file, and it is damaged"),
        })?;
        Ok(Some(Disk {
            unpacked: bytes.len(),
            is_cut,
            ..Disk::from_memory(Arc::new(bytes))
        }))
    }

    /// All bytes of the file.
    fn all(&self) -> Result<Shared> {
        match &self.origin {
            Origin::Memory(bytes) => Ok(bytes.clone()),
            Origin::File(..) => {
                let all = 0..self.size;
                Ok(Arc::new(All(self.read_many(vec![all])?, self.size)))
            }
        }
    }

    /// Whether this is what was there of a packed file whose end is missing. Its checksum stood there, so nobody could
    /// check these bytes.
    pub fn is_cut(&self) -> bool {
        self.is_cut
    }

    /// So many bytes were [unpacked](Disk::unpacked) into memory.
    pub fn memory(&self) -> usize {
        self.unpacked
    }

    fn new(origin: Origin, size: u64, is_remote: bool, reading: Reading) -> Disk {
        let (window, source, far, direct, has_changed, was_cut) = Default::default();
        Disk {
            origin,
            path: None,
            size,
            begun: 0,
            is_remote,
            reading,
            window,
            source,
            far,
            direct,
            is_fresh: false,
            is_young: false,
            since: Since::now(),
            has_changed,
            was_cut,
            unpacked: 0,
            is_cut: false,
        }
    }

    /// The file, unless its bytes are in the memory of the caller.
    pub fn file(&self) -> Option<&File> {
        self.shared_file().map(|file| &**file)
    }

    /// The same for somebody who keeps it open.
    pub fn shared_file(&self) -> Option<&Arc<File>> {
        match &self.origin {
            Origin::File(file, _) => Some(file),
            Origin::Memory(_) => None,
        }
    }

    /// Whether this is still about the version of the file that the other one is about. If one of them is
    /// [fresh](file::File::is_fresh), nobody knows.
    pub fn is_same_version(&self, other: &Disk) -> bool {
        let version = |disk: &Disk| match disk.origin {
            Origin::File(_, version) if !disk.is_fresh => Some(version),
            _ => None,
        };
        version(self).is_some_and(|this| version(other) == Some(this))
    }

    /// Say that a [map](Bytes::check) of the file was lost. Whatever comes from it can be made of zeros.
    pub(crate) fn lose(&self) {
        if let Origin::File(_, opened) = &self.origin {
            self.since.note(opened);
        }
    }

    /// Ask the system about the file, which other programs can write to at any time. The result is false from the
    /// moment on when a part of it was gone. Every other change is only remembered, and [`steady`] gets to know of it.
    pub fn look_at_file(&self) -> bool {
        let Origin::File(file, opened) = &self.origin else {
            return true;
        };
        let now = Version::now(file);
        if now.as_ref().ok() != Some(opened) || self.since.is_lost(opened) {
            self.has_changed.store(true, Relaxed);
            if !now.is_ok_and(|now| now.size >= opened.size) {
                self.was_cut.store(true, Relaxed);
            }
        }
        if self.has_changed() {
            // Whoever reads the file again must not see the same half of a long write.
            if !self.is_remote {
                steady::wait_for_write(file);
            }
            steady::note();
        }
        !self.was_cut.load(Relaxed)
    }

    /// Whether the file has to be opened again: somebody has written to it, as far as the last request has found out,
    /// or [nobody can know](file::File::is_young), or a disk could [not show](lost) a part of it.
    pub fn has_changed(&self) -> bool {
        self.is_young || self.has_changed.load(Relaxed)
    }

    /// Whether whoever has another request later has to open the file again, see [`file::File::is_fresh`].
    pub fn is_fresh(&self) -> bool {
        self.is_fresh
    }

    /// Ranges should be read as one when they are closer than this, because one more read costs as much as so many
    /// bytes.
    pub fn gap(&self) -> u64 {
        self.gap_of(self.source.load(Relaxed))
    }

    fn gap_of(&self, source: usize) -> u64 {
        self.reading.gap.unwrap_or(SOURCES[source].gap)
    }

    fn remember(&self, effort: &Effort) {
        let source = effort.source();
        let is_from_afar = source > NEAR && self.is_remote;
        self.source.store(if is_from_afar { FAR_AWAY } else { source }, Relaxed);
        // The system can hold up a single read for as long as a network does.
        // If two threads count at once, one of them does not matter.
        let far = self.far.load(Relaxed);
        let far = if self.is_far() {
            MOST_FAR.min(far + FAR)
        } else {
            far.saturating_sub(1)
        };
        self.far.store(far, Relaxed);
    }

    /// Whether the page cache seems to have these ranges, which are in the order of the file. A few bytes tell, if it
    /// had all of the last ones.
    pub fn is_near(&self, ranges: &[Range<u64>]) -> Result<bool> {
        let (Some(first), Some(last)) = (ranges.first(), ranges.last()) else {
            return Ok(self.seems_near());
        };
        let span = first.start..last.end;
        if span.end - span.start >= direct::LEAST
            && let Some(file) = self.file()
            && let Some(is_near) = direct::seems_cached(file, ranges)
        {
            self.source.store(
                match is_near {
                    true => NEAR,
                    false if self.is_remote => FAR_AWAY,
                    // The next reads will tell.
                    false => self.source.load(Relaxed).max(NEAR + 1),
                },
                Relaxed,
            );
            return Ok(is_near);
        }
        self.is_near_in(&span, middle_of(&span), |at| self.read_one(at, &mut [0]))
    }

    /// If the last reads have taken as long as from a disk, ask the system whether the page cache has these ranges
    /// after all. On a busy machine, a thread may have waited for something else, and somebody may have read them
    /// since.
    pub fn look_again(&self, ranges: impl Iterator<Item = Range<u64>>) {
        let is_cached = |file| direct::seems_cached(file, &merge(ranges.collect(), 0)) == Some(true);
        if !self.seems_near() && self.file().is_some_and(is_cached) {
            self.source.store(NEAR, Relaxed);
        }
    }

    /// The way past the page cache for these ranges, which are in the order of the file, if it is the best one.
    fn way(&self, ranges: &[Range<u64>]) -> Option<Way<'_>> {
        self.direct.way(self.file_up_to(ranges.last()?.end)?, ranges)
    }

    /// The same for a range that goes to one place in memory.
    fn way_into(&self, range: &Range<u64>) -> Option<Way<'_>> {
        self.direct.way_into(self.file_up_to(range.end)?, range)
    }

    /// The file, if it has so many bytes. Somebody who sets the number of reads wants to see what they do.
    fn file_up_to(&self, end: u64) -> Option<&File> {
        self.file()
            .filter(|_| end <= self.size && self.reading.readers.is_none())
    }

    /// The same, when `place` says where to look for one of so many samples, and `look` takes that byte of the file
    /// from somewhere and remembers how long it took.
    fn is_near_in(
        &self,
        range: &Range<u64>,
        place: impl Fn(u64, u64) -> u64,
        look: impl Fn(u64) -> Result<()>,
    ) -> Result<bool> {
        let samples = (range.end - range.start).div_ceil(SAMPLED).min(MOST_SAMPLES);
        for i in 0..samples {
            if self.seems_near() {
                look(place(i, samples))?;
            }
        }
        Ok(self.seems_near())
    }

    /// The same, as far as the last reads tell.
    pub fn seems_near(&self) -> bool {
        self.source.load(Relaxed) == NEAR
    }

    /// Whether a read is a round trip through a network.
    pub fn is_far(&self) -> bool {
        self.source.load(Relaxed) == FAR_AWAY
    }

    /// Whether the file is at the other end of a network, even if this machine has its bytes by now.
    pub fn is_remote(&self) -> bool {
        self.is_remote
    }

    /// Whether the system shows these bytes of the file in less time than it takes to copy them.
    pub fn shows_quickly(&self, range: &Range<u64>) -> bool {
        match &self.origin {
            Origin::File(file, opened) if !self.is_remote => direct::shows_quickly(file, opened.device, range),
            _ => false,
        }
    }

    /// How much the system may know about what comes next, if this source takes hints. All storage that is known to be
    /// at the other end of a network does. Where only slow answers tell that, most hints may get lost, and threads have
    /// to wait instead.
    fn known(&self, source: usize) -> Option<u64> {
        match source {
            NEAR => None,
            FAR_AWAY => self.file().filter(|_| self.is_remote).map(file::known_from_afar),
            _ => Some(KNOWN),
        }
    }

    /// Read a range of a header, a table or an index. What follows it is read as well, so that the next call may not
    /// have to: on shared storage, every read is a round trip. To read several ranges in one go, read all of them
    /// first.
    pub fn read(&self, range: Range<u64>) -> Result<Piece> {
        self.read_with(range, self.shortest(), SOON)
    }

    /// The same for somebody who knows how much of what follows is worth a read: at least so many bytes.
    pub fn read_at_least(&self, least: u64, range: Range<u64>) -> Result<Piece> {
        self.read_with(range, least, 0)
    }

    /// The same when nothing is worth it, unless a read is a round trip.
    pub fn read_alone(&self, range: Range<u64>) -> Result<Piece> {
        let least = if self.is_remote || self.is_far() {
            self.shortest()
        } else {
            0
        };
        self.read_with(range, least, 0)
    }

    fn shortest(&self) -> u64 {
        let shortest = if self.is_remote { file::AROUND } else { SHORTEST_READ };
        shortest.max(SOURCES[self.source.load(Relaxed)].gap)
    }

    /// Read this range, and at least so many bytes behind what the last read has of it. A disk should begin to bring so
    /// many `soon`.
    fn read_with(&self, range: Range<u64>, least: u64, soon: u64) -> Result<Piece> {
        self.check(&range)?;
        let mut window = self.window.lock();
        if let Some(piece) = window.as_ref().and_then(|window| window.part(&range)) {
            return Ok(piece);
        }
        let least = if self.is_remote && self.size <= WHOLE_FROM_AFAR {
            self.size
        } else {
            least
        };
        let all = self.read_after(window.as_ref(), &range, least, soon)?;
        Ok(window.insert(all).part(&range).expect("it was just read"))
    }

    /// The same without a look at what is there already, which is the `last` read.
    fn read_after(&self, last: Option<&Piece>, range: &Range<u64>, least: u64, soon: u64) -> Result<Piece> {
        let known = last.and_then(|last| last.from(range.start));
        let count = known.as_ref().map_or(0, |known| known.len() as u64);
        let from = range.start + count;
        let after = |bytes| range.end.max(from.saturating_add(bytes).min(self.size));
        // What is known is copied, so whoever reads on and on gets more each time.
        let end = after(least.max(count));
        let mut data = room((end - range.start) as usize)?;
        let (start, rest) = data.split_at_mut((from - range.start) as usize);
        if let Some(known) = &known {
            start.copy_from_slice(known);
        } else if !self.is_remote
            && end < after(soon)
            && end > self.begun
            && let Some(file) = self.file()
        {
            file::begin(file, self.size, &[from..end, end..after(soon)]);
        }
        let effort = match self.read_exact(&mut [(from, rest)]) {
            // It can be in what follows, and nobody has asked for that.
            Err(_) if end > range.end => return self.read_after(None, range, 0, 0),
            done => done?,
        };
        // The system reads ahead. So when it has what follows the last read, that says nothing about the rest.
        if effort.source() > NEAR || known.is_none() {
            self.remember(&effort);
        }
        Ok(Piece {
            part: 0..data.len(),
            data: Arc::new(data),
            start: range.start,
        })
    }

    /// Let go of what was read last. That is for a file that stays open for long, maybe with thousands of others. All
    /// of a small file stays, because that saves the next read, and so does what came from far away. Of a longer file
    /// this was the beginning, and the page cache has it for whoever comes back.
    pub fn rest(&self) {
        let is_near = !self.is_remote && !self.is_far();
        let is_part = |piece: &Piece| (piece.data.len() as u64) < self.size;
        let mut window = self.window.lock();
        if is_near && window.as_ref().is_some_and(is_part) {
            window.take();
        }
    }

    /// Do something else. On shared storage, [`Disk::read`] takes the first `n` bytes of the file at the same time.
    pub fn while_reading<T>(&self, n: u64, work: impl FnOnce() -> T) -> T {
        thread::scope(|scope| {
            // Whatever goes wrong here goes wrong again when somebody needs these bytes.
            let read = || self.read(0..n.min(self.size));
            let other = self
                .is_far()
                .then(|| thread::Builder::new().spawn_scoped(scope, read).ok());
            let made = work();
            // At the end of the scope, this thread would park, which a child process on macOS cannot always do. See
            // `bolide_base::lock::Awaited`.
            if let Some(Err(panic)) = other.flatten().map(|other| other.join()) {
                resume_unwind(panic);
            }
            made
        })
    }

    /// Read these ranges, and what is between those that are close.
    pub fn read_many(&self, mut ranges: Vec<Range<u64>>) -> Result<Bytes> {
        loop {
            ranges = self.together(ranges);
            // From farther away, fewer and larger reads can be better.
            let has_other_plan = || self.together(ranges.clone()).len() < ranges.len();
            if let Some(bytes) = self.read_as_planned(&ranges, has_other_plan)? {
                return Ok(bytes);
            }
        }
    }

    /// The reads for these ranges.
    fn together(&self, ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
        if self.is_far() && self.reading.gap.is_none() {
            reads_from_afar(ranges)
        } else {
            merge(ranges, self.gap())
        }
    }

    /// The same as long as the bytes come from the page cache. If they do not, the result can be None. Then the caller
    /// should ask for them together with everything else that it needs.
    pub fn read_if_near(&self, ranges: Vec<Range<u64>>) -> Result<Option<Bytes>> {
        self.read_as_planned(&merge(ranges, self.gap()), || true)
    }

    /// Read these ranges, or give up when that takes longer than it should, and there `has_other_plan`.
    fn read_as_planned(&self, ranges: &[Range<u64>], has_other_plan: impl Fn() -> bool) -> Result<Option<Bytes>> {
        let window = self.window.lock().clone();
        let mut buffer = self.room_for(ranges)?;
        let (mut jobs, mut rest) = (Vec::with_capacity(ranges.len()), &mut buffer[..]);
        for range in ranges {
            let (part, after) = rest.split_at_mut((range.end - range.start) as usize);
            rest = after;
            match window.as_ref().and_then(|window| window.part(range)) {
                Some(piece) => part.copy_from_slice(&piece),
                None => jobs.extend((range.start..).step_by(LONGEST_READ).zip(part.chunks_mut(LONGEST_READ))),
            }
        }
        loop {
            let place = |(at, bytes): &Read| *at..*at + bytes.len() as u64;
            jobs = self.do_reads(1, LONGEST_TURN as u64, jobs, place, |mut group| {
                self.read_exact(&mut group)
            })?;
            if jobs.is_empty() {
                let mut bytes = Bytes::default();
                bytes.add(buffer, ranges);
                return Ok(Some(bytes));
            }
            if has_other_plan() {
                return Ok(None);
            }
        }
    }

    /// Room for these ranges, one after the other, and for the padding, which is there already.
    fn room_for(&self, ranges: &[Range<u64>]) -> Result<Buffer> {
        let sizes = ranges.iter().map(|range| self.check(range));
        let size = sizes.sum::<Result<usize>>()?;
        let mut buffer = room(size + PADDING)?;
        buffer[size..].fill(0);
        Ok(buffer)
    }

    /// Read a range whose numbers follow each other, all of them, and put what becomes of them into `out`. There are at
    /// least so many `threads`, as long as they have something to do. The result is false if that is not the best way,
    /// and nothing has happened then.
    pub fn read_whole(&self, range: Range<u64>, out: &mut [u8], threads: usize, numbers: &Numbers) -> Result<bool> {
        self.check(&range)?;
        let window = self.window.lock().take();
        if let Some(piece) = window.and_then(|window| window.part(&range)) {
            (numbers.write)(&piece, out);
            return Ok(true);
        }
        // From afar, nothing comes past the page cache for somebody who has to put the numbers somewhere else.
        let may_have_way = numbers.turn.is_some() || !self.is_remote;
        if let Some(way) = may_have_way.then(|| self.way_into(&range)).flatten() {
            let (from, to) = numbers.sizes;
            match numbers.turn {
                Some(turn) => way.read_into(range.start, out, threads, turn)?,
                None if way.is_usual() => {
                    let places = out.chunks_mut(LONG_PIECE / from * to);
                    let jobs = places.zip((range.start..).step_by(LONG_PIECE)).map(|(out, at)| {
                        let piece = at..at + (out.len() / to * from) as u64;
                        (out, vec![piece])
                    });
                    way.read_each(jobs.collect(), threads, |out, loaded| {
                        (numbers.write)(loaded[0].bytes(), out);
                        Ok::<_, Error>(())
                    })?;
                }
                None => return Ok(false),
            }
            return Ok(true);
        }
        // The numbers of a large result go past the caches. So they come through a small room, and do not wait where
        // they belong.
        let turn = numbers.turn.filter(|_| !numbers.is_long);
        let piece = if turn.is_some() { LONGEST_TURN } else { THROUGH };
        let most = (range.end - range.start) / (threads * PIECES_PER_THREAD) as u64;
        let most = most.clamp(THROUGH as u64, LONGEST_TURN as u64);
        let (from, to) = numbers.sizes;
        let places = (range.start..).step_by(piece).zip(out.chunks_mut(piece / from * to));
        let mut jobs: Vec<Whole> = places
            .map(|(at, out)| (at..at + (out.len() / to * from) as u64, out))
            .collect();
        while !jobs.is_empty() {
            jobs = self.do_reads(
                threads,
                most,
                jobs,
                |(place, _)| place.clone(),
                |group| match turn {
                    Some(turn) => {
                        let mut reads: Vec<Read> = group.into_iter().map(|(place, out)| (place.start, out)).collect();
                        let effort = self.read_exact(&mut reads)?;
                        reads.into_iter().for_each(|(_, numbers)| turn(numbers));
                        Ok(effort)
                    }
                    None => self.read_through(group, numbers.write),
                },
            )?;
            self.look_again(jobs.iter().map(|(place, _)| place.clone()));
        }
        Ok(true)
    }

    /// Read some pieces, one after the other, into the room of this thread, and let `write` do the rest.
    fn read_through(&self, pieces: Vec<Whole>, write: impl Fn(&[u8], &mut [u8])) -> Result<Effort> {
        let bytes = pieces.iter().map(|(place, _)| place.end - place.start).sum::<u64>() as usize;
        let (done, effort) = Effort::of(pieces.len(), bytes, || {
            ROOM.with_borrow_mut(|room| {
                room.resize(THROUGH + ALIGNED, 0);
                let first = room.as_ptr().align_offset(ALIGNED);
                let room = &mut room[first..];
                pieces.into_iter().try_for_each(|(place, out)| {
                    let bytes = &mut room[..(place.end - place.start) as usize];
                    self.read_at(place.start, bytes)?;
                    write(bytes, out);
                    Ok(())
                })
            })
        });
        done.map(|()| effort)
    }

    /// Do these reads, and something with the bytes of each, in groups of about so many bytes. `place` says where the
    /// bytes of a read are, and `read` does a group of them. When they come from farther away than the last ones, some
    /// are left over, because another plan can be better for them.
    fn do_reads<J: Send>(
        &self,
        threads: usize,
        most: u64,
        jobs: Vec<J>,
        place: impl Fn(&J) -> Range<u64>,
        read: impl Fn(Vec<J>) -> Result<Effort> + Sync,
    ) -> Result<Vec<J>> {
        if jobs.is_empty() {
            return Ok(jobs);
        }
        let (source, effort) = (self.source.load(Relaxed), Mutex::<Effort>::default());
        let known = self.known(source);
        let places: Vec<_> = known.map_or(Vec::new(), |_| jobs.iter().map(&place).collect());
        let more = if source == FAR_AWAY { MORE_FROM_AFAR } else { 0 };
        let hints = Hints::new(self, &places, known.unwrap_or(0), more);
        let length = |place: Range<u64>| place.end - place.start;
        let readers = self.reading.readers.unwrap_or_else(|| match source {
            NEAR => 1,
            FAR_AWAY if known.is_some() => threads,
            FAR_AWAY => SOURCES[source].readers,
            // The hints do more than other threads, which would only take the processor from this one.
            _ if places.iter().cloned().map(length).sum::<u64>() > KNOWN => pool::cores().min(threads + 1),
            _ => 1,
        });
        let (mut groups, mut end, all) = (Vec::new(), 0, jobs.len());
        let mut jobs = jobs.into_iter();
        while end < all {
            let count = match source {
                FAR_AWAY if known.is_none() => 1,
                // The first one of each thread shows where the bytes come from.
                NEAR if groups.len() < threads => 1,
                _ => group(jobs.as_slice().iter().map(|job| length(place(job))), most),
            };
            end += count;
            groups.push((end, jobs.by_ref().take(count).collect()));
        }
        let left = Mutex::new(Vec::new());
        let read = |(end, group): (usize, Vec<J>)| {
            let found = effort.lock().unwrap().source();
            if needs_other_plan(source, found) {
                left.lock().unwrap().push((end, group));
                return Ok(());
            }
            hints.give(end);
            let this = read(group)?;
            let this = if places.is_empty() { this } else { this.of_waits() };
            effort.lock().unwrap().add(this);
            Ok(())
        };
        if readers > threads {
            with_more_threads(readers, groups, read)?;
        } else {
            in_parallel(threads, groups, read)?;
        }
        self.remember(&effort.into_inner().unwrap());
        let mut left = left.into_inner().unwrap();
        left.sort_unstable_by_key(|(end, _)| *end);
        Ok(left.into_iter().flat_map(|(_, group)| group).collect())
    }

    /// Whether the copy of this range can be used that the page cache or the caller has. That needs some bytes behind
    /// the range, and storage that would not take long to read a page again which the cache had to drop, and that has
    /// not just [failed](lost) to show one.
    fn can_map(&self, range: &Range<u64>) -> bool {
        let end = match &self.origin {
            Origin::File(_, opened) if lost::is_recent(opened) => return false,
            // The last page of a file is filled up with zeros.
            Origin::File(..) => self.size.next_multiple_of(PAGE),
            Origin::Memory(_) => self.size,
        };
        range.end.saturating_add(PADDING as u64) <= end && self.far.load(Relaxed) <= FAR
    }

    #[allow(unsafe_code)]
    fn map(&self, range: &Range<u64>) -> io::Result<Bytes> {
        let (memory, at) = match &self.origin {
            Origin::File(file, _) => {
                let size = (range.end - range.start) as usize + PADDING;
                // SAFETY: the numbers of an image become other numbers, and decoders check every place that they find
                // in their streams.
                let map = unsafe { Map::new(file.clone(), range.start..range.start + size as u64) }?;
                (Memory::Map(map), 0)
            }
            Origin::Memory(bytes) => (Memory::Shared(bytes.clone()), range.start as usize),
        };
        let (range, buffer) = (range.clone(), 0);
        Ok(Bytes {
            memory,
            parts: vec![Part { range, buffer, at }],
        })
    }

    /// The length of a range. It is compared with the size of the file before any memory is set aside.
    fn check(&self, range: &Range<u64>) -> Result<usize> {
        if range.start > range.end || range.end > self.size {
            return Err(file_error!(
                "the file ends at byte {}, before byte {}",
                self.size,
                range.end
            ));
        }
        Ok((range.end - range.start) as usize)
    }

    /// Tell the system that these ranges are needed soon.
    fn hint<'r>(&self, ranges: impl IntoIterator<Item = &'r Range<u64>>) {
        let Origin::File(file, _) = &self.origin else {
            return;
        };
        let (gap, mut whole) = (SOURCES[self.source.load(Relaxed)].gap_on_disk, 0..0_u64);
        let will_need = if self.is_remote { will_need_from_afar } else { will_need };
        for range in ranges {
            if (whole.start..=whole.end.saturating_add(gap)).contains(&range.start) && !whole.is_empty() {
                whole.end = whole.end.max(range.end);
            } else {
                will_need(file, std::mem::replace(&mut whole, range.clone()));
            }
        }
        will_need(file, whole);
    }

    /// Let a disk in this machine bring these ranges, if they are many, but not more than it can work on at once.
    fn brings(&self, ranges: &[Range<u64>]) -> bool {
        let is_disk = !self.is_remote && !self.is_far() && self.file().is_some() && self.reading.readers.is_none();
        let pays = ranges.len() >= MAPPED_SOON && ranges.iter().map(weight).sum::<u64>() <= KNOWN;
        if is_disk && pays {
            self.hint(ranges);
        }
        is_disk && pays
    }

    /// Fill `bytes`, and remember where they came from.
    fn read_one(&self, at: u64, bytes: &mut [u8]) -> Result<()> {
        self.remember(&self.read_exact(&mut [(at, bytes)])?);
        Ok(())
    }

    /// Do some reads one after the other, and count what they took together.
    fn read_exact(&self, reads: &mut [Read]) -> Result<Effort> {
        let size = reads.iter().map(|(_, bytes)| bytes.len()).sum();
        let (done, this) = Effort::of(reads.len(), size, || {
            reads.iter_mut().try_for_each(|(at, bytes)| self.read_at(*at, bytes))
        });
        done.map(|()| this)
    }

    fn read_at(&self, at: u64, bytes: &mut [u8]) -> Result<()> {
        let done = match &self.origin {
            Origin::File(file, _) if self.is_remote => read_from_afar(file, bytes, at),
            Origin::File(file, _) => fill(file, bytes, at),
            Origin::Memory(all) => {
                bytes.copy_from_slice(&(**all).as_ref()[at as usize..][..bytes.len()]);
                Ok(())
            }
        };
        done.map_err(|error| file_error!("{error}"))
    }
}

/// Where some bytes are in the file, and where they go.
type Read<'a> = (u64, &'a mut [u8]);

/// Changes numbers where they are.
type Turn<'a> = dyn Fn(&mut [u8]) + Sync + 'a;

/// What somebody does with numbers that follow each other in the file.
pub struct Numbers<'a> {
    /// The bytes that each of them has there, and those of what becomes of it.
    pub sizes: (usize, usize),
    /// Turn them where they are, if they have the same size then.
    pub turn: Option<&'a Turn<'a>>,
    /// Write what becomes of these bytes of the file to its place.
    pub write: &'a (dyn Fn(&[u8], &mut [u8]) + Sync),
    /// Whether `write` goes past the caches of the processor.
    pub is_long: bool,
}

/// A piece of the file, and the place for what becomes of its numbers.
type Whole<'a> = (Range<u64>, &'a mut [u8]);

thread_local! {
    /// [`THROUGH`] bytes for one piece of a file after the other, and enough to begin where a line of the cache does.
    static ROOM: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// How many of these reads, which have so many bytes each, are one piece of work with up to `most` bytes.
fn group(sizes: impl Iterator<Item = u64>, most: u64) -> usize {
    let mut all = 0;
    let fitting = sizes.take(READS_AT_ONCE).take_while(|size| {
        all += size;
        all <= most
    });
    fitting.count().max(1)
}

/// What the system is told about reads that come later. While a thread waits for its first bytes, and works with them,
/// the disk is busy with the next ones.
struct Hints<'a> {
    disk: &'a Disk,
    places: &'a [Range<u64>],
    /// So many bytes of the next ones it may know about, and so many more each time, except for the last ones.
    known: u64,
    more: u64,
    /// The system knows about the reads before this one.
    next: AtomicUsize,
}

impl Hints<'_> {
    fn new<'a>(disk: &'a Disk, places: &'a [Range<u64>], known: u64, more: u64) -> Hints<'a> {
        let next = match places {
            // It learns about a single read soon enough.
            [only] if only.end - only.start <= AT_ONCE => 1,
            _ => 0,
        };
        Hints {
            disk,
            places,
            known,
            more,
            next: next.into(),
        }
    }

    /// Say what comes for somebody who now does the reads before `end`.
    fn give(&self, end: usize) {
        self.disk.hint(&self.places[self.news(end)]);
    }

    /// What the system does not know then, but should.
    fn news(&self, end: usize) -> Range<usize> {
        let later = self.places.get(end..).unwrap_or_default().iter();
        let mut known = 0;
        let later = later.take_while(|place| {
            let is_near = known < self.known;
            known += weight(place);
            is_near
        });
        let end = end.min(self.places.len()) + later.count();
        let new = self.places.get(self.next.load(Relaxed)..end).unwrap_or_default();
        if end < self.places.len() && new.iter().map(weight).sum::<u64>() < self.more {
            return end..end;
        }
        let first = self.next.fetch_max(end, Relaxed);
        first.min(end)..end
    }
}

/// What a read counts among those that the system knows about.
fn weight(range: &Range<u64>) -> u64 {
    (range.end - range.start).max(LEAST_KNOWN)
}

/// A small file can claim to be larger than the memory, when most of it is a hole.
fn room(size: usize) -> Result<Buffer> {
    Buffer::new(size).map_err(|error| Error::File(format!("{error} of the file")))
}

/// Parts of a file in memory. At least [`PADDING`] more bytes follow each of them.
#[derive(Default)]
pub struct Bytes {
    memory: Memory,
    parts: Vec<Part>,
}

enum Memory {
    Own(Vec<Buffer>),
    /// The same, with bytes that did not come through the page cache.
    Loaded(Vec<Loaded>),
    /// The page cache has the bytes.
    Map(Map),
    /// The caller has them.
    Shared(Shared),
}

impl Default for Memory {
    fn default() -> Memory {
        Memory::Own(Vec::new())
    }
}

/// A range of the file, and where its bytes are: from `at` on in one of the buffers, if there are some.
struct Part {
    range: Range<u64>,
    buffer: usize,
    at: usize,
}

impl Bytes {
    /// Add a buffer with these ranges of the file one after the other, and with the padding. They follow those that are
    /// there already.
    fn add(&mut self, buffer: Buffer, ranges: &[Range<u64>]) {
        let Memory::Own(buffers) = &mut self.memory else {
            unreachable!("nobody adds anything to bytes of others");
        };
        let mut at = 0;
        self.parts.extend(ranges.iter().map(|range| {
            let part = Part {
                range: range.clone(),
                buffer: buffers.len(),
                at,
            };
            at += (range.end - range.start) as usize;
            part
        }));
        debug_assert_eq!(at + PADDING, buffer.len());
        buffers.push(buffer);
    }

    /// What was read past the page cache.
    fn of_loaded(loaded: Vec<Loaded>) -> Bytes {
        let part = |(buffer, loaded): (usize, &Loaded)| Part {
            range: loaded.range().clone(),
            buffer,
            at: 0,
        };
        Bytes {
            parts: loaded.iter().enumerate().map(part).collect(),
            memory: Memory::Loaded(loaded),
        }
    }

    /// These bytes of the file, all of which must be in memory.
    pub fn get(&self, range: Range<u64>) -> &[u8] {
        let padded = self.padded(range.start, range.end);
        &padded[..(range.end - range.start) as usize]
    }

    /// The bytes of the file from `start` to `end`, or as many of them as are in memory, followed by the padding.
    pub fn padded(&self, start: u64, end: u64) -> &[u8] {
        let (range, data) = self.part(start);
        let at = (start - range.start) as usize;
        &data[at..at + (range.end.min(end) - start) as usize + PADDING]
    }

    /// The part that has byte `at` of the file, as a range of it and as bytes, which are followed by the padding.
    pub fn part(&self, at: u64) -> (Range<u64>, &[u8]) {
        let part = &self.parts[self.parts.partition_point(|part| part.range.end <= at)];
        let data = match &self.memory {
            Memory::Own(buffers) => &buffers[part.buffer][part.at..],
            Memory::Loaded(loaded) => &loaded[part.buffer].and_more()[part.at..],
            Memory::Map(map) => &map.bytes()[part.at..],
            Memory::Shared(data) => &(**data).as_ref()[part.at..],
        };
        let size = (part.range.end - part.range.start) as usize + PADDING;
        (part.range.clone(), &data[..size])
    }

    /// Somebody looks at all of these bytes next. If they are in a map that nobody has used yet, the system shows them
    /// together, which takes less time than one page after the other.
    pub fn show(&self, range: &Range<u64>) {
        if let (Memory::Map(map), [part]) = (&self.memory, &self.parts[..]) {
            let at = |byte: u64| part.at + (byte - part.range.start) as usize;
            map.show(at(range.start)..at(range.end));
        }
    }

    /// An error if somebody saw empty pages instead of those that the file does not have any more, or that nobody could
    /// read. [`Store::check`] finds the rest.
    pub fn check(&self) -> Result<()> {
        match &self.memory {
            Memory::Map(map) if map.is_lost() => Err(is_gone()),
            _ => Ok(()),
        }
    }

    /// So many bytes are in memory of their own.
    pub fn room(&self) -> usize {
        match &self.memory {
            Memory::Own(buffers) => buffers.iter().map(|buffer| buffer.len()).sum(),
            Memory::Loaded(loaded) => loaded.iter().map(Loaded::room).sum(),
            _ => 0,
        }
    }
}

/// All bytes of a file with this size.
struct All(Bytes, u64);

impl AsRef<[u8]> for All {
    fn as_ref(&self) -> &[u8] {
        self.0.get(0..self.1)
    }
}

/// What the first requests for an image do. Often there are no others, and then a copy would only take memory.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum First {
    /// They do what every later one would do.
    Buys,
    /// The first one makes no copy when it needs everything, because it reads everything only once anyway.
    RentsAll,
    /// So many of them, each of which needs the same as this one, read the file. To map it would take them longer, but
    /// those that follow gain from that.
    Rents(u64),
}

/// The compressed tiles of an image.
///
/// Nobody knows how many requests will follow, so their bytes are rented until they are bought: every request reads
/// what it needs, until these reads would have cost as much as reading all tiles. Then all tiles are read and kept.
/// However many requests come, this costs less than twice as much as the better one of always renting and buying at
/// once. Tiles that the page cache has are mapped instead, which costs less and takes no memory.
pub struct Store {
    disk: Disk,
    /// From the first tile to the last.
    tiles: Range<u64>,
    is_compressed: bool,
    keep: Keep,
    /// What the requests so far have cost.
    spent: AtomicU64,
    all: Once<Bytes>,
    buying: Lock<()>,
}

impl Store {
    pub fn new(mut disk: Disk, tiles: Range<u64>, keep: Keep, is_compressed: bool) -> Store {
        disk.direct = Direct::new(tiles.clone());
        let (spent, mut all, buying) = Default::default();
        if matches!(disk.origin, Origin::Memory(_)) && disk.can_map(&tiles) {
            all = disk.map(&tiles).map_or_else(|_| Once::new(), Once::from);
        }
        Store {
            disk,
            tiles,
            is_compressed,
            keep,
            spent,
            all,
            buying,
        }
    }

    /// All tiles, if they are in memory. `span` is about what the caller needs, and `place` says where to look for one
    /// of so many samples. When the tiles are mapped, and the page cache does not have it any more, reading it is
    /// faster than waiting for one page after the other. After the work, [`Store::check`] tells whether the bytes were
    /// right.
    pub fn all(&self, span: &Range<u64>, place: impl Fn(u64, u64) -> u64) -> Result<Option<&Bytes>> {
        let all = self.all.get();
        let (Origin::File(..), Some(Memory::Map(map))) = (&self.disk.origin, all.map(|all| &all.memory)) else {
            return Ok(all);
        };
        map.prepare();
        let look = |at: u64| {
            // A small cutout takes about as long as a question to the system whether this had to wait.
            let start = Instant::now();
            black_box(map.bytes()[(at - self.tiles.start) as usize]);
            self.disk.remember(&Effort {
                reads: 1,
                bytes: 1,
                time: start.elapsed(),
                waited: None,
            });
            Ok(())
        };
        let is_near = self.disk.is_near_in(span, place, look)?;
        Ok(all.filter(|_| is_near))
    }

    /// All tiles, if they are in memory, whether or not it takes long to get there.
    pub fn in_memory(&self) -> Option<&Bytes> {
        self.all.get()
    }

    /// Do this at the end of each request, because other programs can write to the file while it is at work. If
    /// somebody cuts the file off meanwhile, the rest of its last page is zeros, and reads can bring them without an
    /// error. A disk can also fail to show a page of a map, which has zeros then. Tiles in memory can come from such
    /// bytes too, because another request has just unpacked them. So nothing is right any more after that.
    pub fn check(&self) -> Result<()> {
        let shown = self.all.get().map_or(Ok(()), Bytes::check);
        if shown.is_err() {
            self.disk.lose();
        }
        if self.disk.look_at_file() {
            shown
        } else {
            Err(is_gone())
        }
    }

    /// Pay for reading these ranges, which are merged already. When it is time to buy, this returns all tiles instead.
    pub fn pay(&self, span: &Range<u64>, ranges: &[Range<u64>], first: First) -> Result<Option<&Bytes>> {
        if self.all.get().is_some() || self.keep == Keep::Nothing {
            return self.all(span, middle_of(span));
        }
        let length = |range: &Range<u64>| range.end - range.start;
        let bytes = ranges.iter().map(length).fold(0, u64::saturating_add);
        let gap = self.disk.gap();
        let costs = gap.saturating_mul(ranges.len() as u64).saturating_add(bytes);
        let before = self.spent.fetch_add(costs, Relaxed);
        let is_early = |times: u64| before < times.saturating_mul(length(span));
        let (maps, copies) = match first {
            First::Buys => (true, true),
            First::RentsAll => (true, before > 0 || bytes < length(&self.tiles)),
            First::Rents(times) => (!is_early(times), !is_early(times)),
        };
        let maps = if self.is_compressed && self.keep == Keep::Mapped {
            // The calls take longer than the copies.
            costs - bytes > bytes && !self.disk.is_remote && !is_early(PIECES_BEFORE_MAPPING)
        } else {
            maps
        };
        let (spent, price) = (before.saturating_add(costs), length(&self.tiles).saturating_add(gap));
        // Only the pages that a request touches have a price, and one more read stands for the mapping itself.
        let of_pages = if self.disk.is_remote {
            length(span) * MAPPING_FROM_AFAR
        } else {
            (length(span) / MAPPING).saturating_add(gap).min(price / MAPPING)
        };
        let can_be_mapped = maps && spent >= of_pages && self.disk.can_map(&self.tiles);
        let is_mapped = can_be_mapped && (self.disk.is_near(ranges)? || self.disk.brings(ranges));
        if (spent < price || !copies || self.keep == Keep::Mapped) && !is_mapped {
            return Ok(None);
        }
        // While one thread buys, the others go on renting.
        let Some(_buying) = self.buying.try_lock() else {
            return Ok(None);
        };
        if self.all.get().is_none() {
            self.spent.store(0, Relaxed);
            let Some(all) = self.buy(is_mapped) else {
                return Ok(None);
            };
            self.all.set(all).ok();
        }
        Ok(self.all.get())
    }

    /// This can fail because of tiles that nobody wants. Then it is tried again when it has paid off once more.
    fn buy(&self, is_mapped: bool) -> Option<Bytes> {
        if is_mapped && let Ok(map) = self.disk.map(&self.tiles) {
            return Some(map);
        }
        if self.keep == Keep::Mapped {
            return None;
        }
        self.disk.read_many(vec![self.tiles.clone()]).ok()
    }

    pub fn read(&self, ranges: Vec<Range<u64>>) -> Result<Bytes> {
        let bytes = self.disk.read_many(ranges)?;
        // Header and table are hardly ever needed again.
        self.disk.window.lock().take();
        Ok(bytes)
    }

    /// See [`Disk::read_if_near`].
    pub fn read_if_near(&self, ranges: Vec<Range<u64>>) -> Result<Option<Bytes>> {
        let bytes = self.disk.read_if_near(ranges)?;
        if bytes.is_some() {
            self.disk.window.lock().take();
        }
        Ok(bytes)
    }

    /// The header of the image, or anything else that is not a tile.
    pub fn disk(&self) -> &Disk {
        &self.disk
    }

    /// Bytes that the copy of the tiles takes, if there is one in memory.
    pub fn copied(&self) -> usize {
        self.all.get().map_or(0, Bytes::room)
    }
}

/// The reads for these ranges if each of them is a round trip through a network. A few may be farther apart than many.
pub fn reads_from_afar(ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    let ranges = merge(ranges, SOURCES[FAR_AWAY].gap);
    let gap = BETWEEN_FROM_AFAR / ranges.len().max(1) as u64;
    merge(ranges, gap)
}

/// Put ranges into the order of the file, and make one of those that are closer than `gap` bytes.
pub fn merge(mut ranges: Vec<Range<u64>>, gap: u64) -> Vec<Range<u64>> {
    ranges.sort_unstable_by_key(|range| range.start);
    ranges.dedup_by(|next, range| {
        let close = next.start <= range.end.saturating_add(gap);
        if close {
            range.end = range.end.max(next.end);
        }
        close
    });
    ranges
}

/// Do all jobs on up to `threads` threads. The calling one is among them, and with fewer than two it is the only one.
pub fn in_parallel<T: Send>(threads: usize, jobs: Vec<T>, work: impl Fn(T) -> Result<()> + Sync) -> Result<()> {
    if threads.min(jobs.len()) < 2 {
        return jobs.into_iter().try_for_each(work);
    }
    pool::run_each(jobs, threads, work)
}

/// The same for jobs that wait most of the time, on more threads than there are processors.
pub fn with_more_threads<T: Send>(threads: usize, jobs: Vec<T>, work: impl Fn(T) -> Result<()> + Sync) -> Result<()> {
    let helpers = 1..threads.min(jobs.len());
    if helpers.is_empty() {
        return jobs.into_iter().try_for_each(work);
    }
    let jobs = Mutex::new(jobs.into_iter());
    let next = || jobs.lock().unwrap().next();
    let run = || {
        while let Some(job) = next() {
            work(job)?;
        }
        Ok(())
    };
    thread::scope(|scope| {
        // When the system refuses another thread, the ones that are there do all the work.
        let helpers: Vec<_> = helpers
            .map_while(|_| thread::Builder::new().spawn_scoped(scope, run).ok())
            .collect();
        helpers
            .into_iter()
            .fold(run(), |result, helper| result.and(helper.join().unwrap()))
    })
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::FileExt;

    use super::*;

    /// Read a byte again and again, and count how often that needs the file.
    fn reads_until_bought(keep: Keep, gap: u64) -> usize {
        let path = std::env::temp_dir().join(format!("torchfits-store-{}-{keep:?}-{gap}", std::process::id()));
        std::fs::write(&path, [7; 1000]).unwrap();
        let reading = Reading {
            gap: Some(gap),
            ..Reading::default()
        };
        let store = Store::new(Disk::open(&path, reading).unwrap(), 100..900, keep, true);
        // As if it came through a network.
        store.disk.far.store(MOST_FAR, Relaxed);
        std::fs::remove_file(&path).unwrap();
        let range = 100..101;
        let count = (0..5000)
            .take_while(|_| {
                store
                    .pay(&range, std::slice::from_ref(&range), First::Buys)
                    .unwrap()
                    .is_none()
            })
            .count();
        let all = store.all(&range, middle_of(&range)).unwrap();
        assert_eq!(all.is_some(), count < 5000);
        if let Some(all) = all {
            assert_eq!(all.get(100..900), [7; 800]);
        }
        count
    }

    #[test]
    fn what_a_disk_cannot_read_only_concerns_those_who_want_it() {
        let path = std::env::temp_dir().join(format!("torchfits-bad-place-{}", std::process::id()));
        let bytes: Vec<u8> = (0..=255).cycle().take(300_000).collect();
        std::fs::write(&path, &bytes).unwrap();
        for is_remote in [false, true] {
            // It cannot read what is behind the end of the file.
            let disk = Disk {
                size: 400_000,
                is_remote,
                ..Disk::open(&path, Reading::default()).unwrap()
            };
            let read = |range: Range<u64>| disk.read(range).map(|piece| piece.to_vec());
            for range in [0..5, 5..9000, 299_000..300_000, 3..100_000, 299_999..300_000] {
                let wanted = &bytes[range.start as usize..range.end as usize];
                assert_eq!(read(range.clone()).unwrap(), wanted, "{range:?}");
                assert!(read(range.start..300_001).is_err());
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn the_end_of_a_request_shows_what_other_programs_have_done() {
        let path = std::env::temp_dir().join(format!("torchfits-changes-{}", std::process::id()));
        std::fs::write(&path, [7; 10_000]).unwrap();
        let open = || {
            let store = Store::new(
                Disk::open(&path, Reading::default()).unwrap(),
                0..10_000,
                Keep::Mapped,
                false,
            );
            let tiles = 0..10_000;
            store.all.set(store.disk.map(&tiles).unwrap()).ok().unwrap();
            store
        };
        let end = |store: &Store| (store.check().is_ok(), store.disk.has_changed());
        let store = open();
        assert_eq!([end(&store), end(&store)], [(true, false); 2]);
        let file = File::options().append(true).open(&path).unwrap();
        file.write_all_at(&[8; 100], 10_000).unwrap();
        assert_eq!(end(&store), (true, true));
        // Its last page is still there, and has zeros where the bytes were.
        let store = open();
        file.set_len(9_990).unwrap();
        assert!(
            store
                .in_memory()
                .unwrap()
                .get(9_990..10_000)
                .iter()
                .all(|&byte| byte == 0)
        );
        assert_eq!([end(&store), end(&store)], [(false, true); 2]);
        // Nobody knows what the requests have seen before it grew again.
        file.set_len(20_000).unwrap();
        assert_eq!([end(&store), end(&store)], [(false, true); 2]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn one_slow_read_among_many_says_nothing() {
        let source = |reads: u32, each_us: u64, slowest_ms: u64| {
            let time = Duration::from_micros(each_us) * reads + Duration::from_millis(slowest_ms);
            let bytes = u64::from(reads) * 200;
            let waited = None;
            Effort {
                reads,
                bytes,
                time,
                waited,
            }
            .source()
        };
        assert_eq!(
            [source(1, 5, 0), source(1, 80, 0), source(1, 700, 0), source(1, 0, 30)],
            [0, 1, 2, 3]
        );
        assert_eq!([source(1000, 1, 4), source(1000, 80, 0), source(10, 1, 30)], [0, 1, 3]);
    }

    #[test]
    fn reads_that_did_not_wait_came_from_the_page_cache() {
        let source = |reads: u32, waited: u32, each_us: u64| {
            let effort = Effort {
                reads,
                bytes: u64::from(reads) << 20,
                time: Duration::from_micros(each_us) * reads,
                waited: Some(waited),
            };
            effort.source()
        };
        // However long they took, because other programs can take their turn as well.
        assert_eq!(
            [source(1, 0, 90), source(1, 0, 90_000), source(80, 10, 9000)],
            [0, 0, 0]
        );
        // Even if they were quick.
        assert_eq!([source(1, 1, 90), source(80, 11, 90), source(1, 1, 90_000)], [1, 1, 3]);
    }

    #[test]
    fn the_page_cache_knows_better_than_a_clock() {
        let path = std::env::temp_dir().join(format!("torchfits-again-{}", std::process::id()));
        std::fs::write(&path, vec![7; 1 << 20]).unwrap();
        let disk = Disk::open(&path, Reading::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        // The system does not have to say what it has.
        let all = 0..1 << 20;
        let has_all = direct::seems_cached(disk.file().unwrap(), std::slice::from_ref(&all)) == Some(true);
        disk.source.store(FAR_AWAY, Relaxed);
        disk.look_again(std::iter::empty());
        assert!(disk.is_far());
        // The parts of an image are not always in the order of the file.
        disk.look_again([5 << 17..6 << 17, 0..1 << 17].into_iter());
        assert_eq!(disk.seems_near(), has_all);
    }

    #[test]
    fn hints_from_afar_are_for_many_bytes() {
        let disk = Disk::from_memory(Arc::new(Vec::new()));
        let places: Vec<_> = (0..32).map(|i| i << 20..(i + 1) << 20).collect();
        let news = |more: u64| {
            let hints = Hints::new(&disk, &places, 8 << 20, more << 20);
            [1, 2, 4, 5, 6, 29].map(|end| hints.news(end)).map(|range| range.len())
        };
        // The system knows about the next 8 MB, and gets to know about each new one, or about four together.
        assert_eq!(news(0), [9, 1, 2, 1, 1, 18]);
        assert_eq!(news(4), [9, 0, 0, 4, 0, 19]);
        let hints = Hints::new(&disk, &places[..1], 8 << 20, 0);
        assert_eq!(
            [hints.news(1).len(), Hints::new(&disk, &[], 0, 0).news(3).len()],
            [1, 0]
        );
    }

    #[test]
    fn a_whole_range_becomes_numbers_of_any_size() {
        const SIZE: usize = 2 << 20;
        let path = std::env::temp_dir().join(format!("torchfits-whole-{}", std::process::id()));
        let bytes: Vec<u8> = (0..SIZE as u32)
            .flat_map(|i| (i.wrapping_mul(0x9e37_79b9) >> 7).to_le_bytes())
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let disk = Disk::open(&path, Reading::default()).unwrap();
        std::fs::remove_file(&path).unwrap();
        // Numbers with 4 bytes: their two halves, or themselves with their bytes turned.
        let half = |stored: &[u8], out: &mut [u8]| {
            let stored = stored.as_chunks::<4>().0.iter();
            out.as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(stored)
                .for_each(|(out, &[a, b, ..])| *out = [a, b]);
        };
        let turn = |numbers: &mut [u8]| {
            numbers
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .for_each(|number| number.reverse())
        };
        let turned = |stored: &[u8], out: &mut [u8]| {
            out.copy_from_slice(stored);
            turn(out);
        };
        let read = |range: Range<usize>, threads: usize, numbers: Numbers| {
            let (from, to) = numbers.sizes;
            let mut out = vec![0; range.len() / from * to];
            let range = range.start as u64..range.end as u64;
            assert!(disk.read_whole(range, &mut out, threads, &numbers).unwrap());
            out
        };
        for start in [0, 2880, 4097] {
            for size in [4, THROUGH - 4, THROUGH, THROUGH + 4, 3 * LONGEST_TURN + 12, 6 << 20] {
                let (range, threads) = (start..start + size, 1 + size % 3);
                let mut expected = [vec![0; size / 2], vec![0; size]];
                half(&bytes[range.clone()], &mut expected[0]);
                turned(&bytes[range.clone()], &mut expected[1]);
                for is_long in [false, true] {
                    let halves = Numbers {
                        sizes: (4, 2),
                        turn: None,
                        write: &half,
                        is_long,
                    };
                    assert!(read(range.clone(), threads, halves) == expected[0]);
                    let whole = Numbers {
                        sizes: (4, 4),
                        turn: Some(&turn),
                        write: &turned,
                        is_long,
                    };
                    assert!(read(range.clone(), threads, whole) == expected[1]);
                }
            }
        }
        let end = bytes.len() as u64;
        let numbers = Numbers {
            sizes: (4, 4),
            turn: None,
            write: &turned,
            is_long: false,
        };
        assert!(disk.read_whole(end - 4..end + 4, &mut [0; 8], 1, &numbers).is_err());
    }

    #[test]
    fn a_compressed_image_is_mapped_for_many_small_pieces() {
        let path = std::env::temp_dir().join(format!("torchfits-pieces-{}", std::process::id()));
        std::fs::write(&path, vec![7; 4 << 20]).unwrap();
        let open = || {
            let disk = Disk {
                is_remote: false,
                ..Disk::open(&path, Reading::default()).unwrap()
            };
            Store::new(disk, 0..3 << 20, Keep::Mapped, true)
        };
        let mapped = |size: u64| {
            let (store, span) = (open(), 0..1 << 19);
            let pieces: Vec<_> = (0..64).map(|i| i << 13..(i << 13) + size).collect();
            // The system may not have the pages at hand any more, and then it says so.
            store.disk.read(0..1).unwrap();
            let pays = |_: &usize| store.pay(&span, &pieces, First::RentsAll).unwrap().is_some();
            (0..100).find(pays)
        };
        // Each piece costs a call, which is worth 2 KB, so that 12 requests cost three times as much as their span.
        assert_eq!(mapped(100), Some(12));
        assert_eq!(mapped(3000), None);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_copy_of_the_tiles_counts_and_a_map_does_not() {
        let path = std::env::temp_dir().join(format!("torchfits-copied-{}", std::process::id()));
        std::fs::write(&path, vec![7; 200_000]).unwrap();
        let disk = Disk {
            is_remote: false,
            ..Disk::open(&path, Reading::default()).unwrap()
        };
        let store = Store::new(disk, 1000..151_000, Keep::Copied, true);
        assert_eq!(store.copied(), 0);
        let copy = store.buy(false).unwrap();
        assert!((150_000..=200_000).contains(&copy.room()), "{}", copy.room());
        assert_eq!(store.buy(true).map_or(0, |map| map.room()), 0);
        store.all.set(copy).ok().unwrap();
        assert!(store.copied() >= 150_000);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn everything_is_bought_when_renting_would_have_cost_as_much() {
        assert_eq!(reads_until_bought(Keep::Copied, 0), 799);
        // Now a read costs as much as 99 more bytes, so all tiles cost 899 and a request costs 100.
        assert_eq!(reads_until_bought(Keep::Copied, 99), 8);
        // Nothing here can be mapped.
        assert_eq!(reads_until_bought(Keep::Mapped, 0), 5000);
        assert_eq!(reads_until_bought(Keep::Nothing, 0), 5000);
    }
}
