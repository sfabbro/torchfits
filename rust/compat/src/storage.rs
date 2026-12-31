//! Bytes of a file, on disk or in memory, that can be read and written at any place.
//!
//! On disk, small reads and writes go through a few windows, so that not every one of them is a call to the system. One
//! is for the header, one for the rows of a table, one for its heap, and one to spare. Arrays go past them.
//!
//! A disk can be full, and a program can be stopped at any moment. So whatever makes a file longer is written before
//! one of its old bytes changes, and what the windows have for those follows from the end of the file to its front. The
//! header, which says what all the rest means, comes last. As long as no old byte has changed, [`Storage::undo`] takes
//! everything back. A server can say later than the call that it has no room, so that somebody asks for it in between.

use std::cmp::Reverse;
use std::collections::TryReserveError;
use std::fs::File;
use std::io::{self, ErrorKind};
use std::ops::{Deref, Range};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use bolide_base::changing::{Changing, take_room};
use bolide_base::direct::write_new;
use bolide_base::system::FileExt;
use torchfits_tiles::disk::in_parallel;
use torchfits_tiles::packed;

/// Windows at the same time.
const MOST_WINDOWS: usize = 4;
/// Reads and writes from this size on go directly between the file and the caller.
const DIRECT: usize = 1 << 15;
/// Windows start at multiples of this. No system has smaller pages.
const PAGE: u64 = 1 << 12;
/// A window remembers so many parts that have changed, with others between them that have not.
const MOST_PARTS: usize = 4;
/// What is read bit by bit from one end to the other gets windows that are up to so many times longer.
const GROWTH: usize = 16;

/// What [`Storage::write_pieces`] writes at once. It fits into the cache of a processor.
const PIECE: usize = 1 << 19;
/// Another thread helps when there are so many bytes to write.
const BYTES_PER_THREAD: usize = 1 << 22;
/// Only one thread at a time can write to a file that others read. More threads than these get into each other's way
/// when they move bytes in it, and do nothing else.
const MOST_MOVERS: usize = 4;

/// How much to read at once from storage that needs up to so many microseconds for any read, and up to so many
/// nanoseconds for each byte: from the page cache, from a disk without moving parts, and through a network, where a
/// read of 256 KB takes hardly longer than one of a byte.
const SOURCES: [(u128, u128, usize); 3] = [(25, 1, 1 << 12), (1000, 10, 1 << 15), (u128::MAX / 1000, 0, 1 << 18)];

/// How [`Storage::write_pieces`] takes bytes to pieces.
#[derive(Clone, Copy, Debug)]
pub struct Pieces {
    pub unit: usize,
    pub keeps: bool,
    pub threads: usize,
}

impl Pieces {
    /// The bytes of each piece but the last one, if there are so many bytes.
    fn size(&self, length: usize) -> usize {
        let unit = self.unit.max(1);
        (PIECE / unit).max(1).saturating_mul(unit).min(length)
    }
}

/// Hears how long something in memory gets, before it is so long, and makes the file in which it goes on once that is
/// too long.
pub type Make = Box<dyn FnMut(u64) -> io::Result<Option<File>> + Send + Sync>;

pub struct Storage {
    /// Whether these bytes are the only ones: a copy of a section, and not a file that is packed.
    pub is_scratch: bool,
    /// Whether they were packed and the end is missing, so that nobody could check them.
    pub is_cut: bool,
    place: Place,
    /// Where the bytes in memory go in the end.
    target: Option<Target>,
    /// Bytes that are in the file itself.
    stored: u64,
    /// Bytes with those that are only in windows. What nobody wrote is zero.
    size: u64,
    /// How long the file on the disk is. It can have room for more than was written, see [`Storage::reserve`].
    length: u64,
    /// How long it was when the system last [said](Disk::hand_over) that it had room for all of it.
    taken: u64,
    old: Old,
    /// The one that was used last comes last. They do not overlap.
    windows: Vec<Window>,
    /// Bytes to read at once at a new place.
    least: usize,
    /// How many threads may move bytes to another place in the file.
    pub threads: usize,
}

enum Place {
    Disk(Disk),
    /// The file can be longer than these bytes. The rest is zero, and takes no memory.
    Memory(Vec<u8>),
}

enum Target {
    /// They are packed into this file.
    Packed(File),
    /// They go on in a file once they are too many, see [`Storage::until`].
    Later(Make),
}

/// A file on the disk. Whoever writes to it gets it from [`Disk::change`].
enum Disk {
    Alone(File),
    /// Others hear about its changes.
    Shared(Changing),
}

impl Deref for Disk {
    type Target = File;

    fn deref(&self) -> &File {
        match self {
            Disk::Alone(file) => file,
            Disk::Shared(change) => change,
        }
    }
}

impl Disk {
    /// The file, now that others can [know that it changes](Changing::go_on).
    fn change(&self) -> &File {
        if let Disk::Shared(change) = self {
            change.go_on();
        }
        self
    }

    /// Hear whether everything that was written so far [has a place](Changing::hand_over). For a file that nobody else
    /// has seen, that can wait until somebody closes it.
    fn hand_over(&self) -> io::Result<()> {
        match self {
            Disk::Alone(_) => Ok(()),
            Disk::Shared(change) => change.hand_over(),
        }
    }
}

/// What a file on the disk had when the last change to it was complete.
struct Old {
    /// So many bytes. What is behind them is new.
    size: u64,
    /// How long it was. Behind the others, all bytes were the same, and nobody needs them, see [`Storage::free_end`].
    length: u64,
    fill: u8,
    /// Where the first and the last one of them are that somebody has written over since then.
    first: AtomicU64,
    end: AtomicU64,
}

impl Old {
    fn new(size: u64) -> Old {
        Old {
            size,
            length: size,
            fill: 0,
            first: AtomicU64::new(u64::MAX),
            end: AtomicU64::new(0),
        }
    }

    /// Write bytes to the file. Those that make it longer come first, because there may be no room for them.
    fn write(&self, disk: &Disk, bytes: &[u8], at: u64) -> io::Result<()> {
        let (old, new) = bytes.split_at(self.size.saturating_sub(at).min(bytes.len() as u64) as usize);
        let file = disk.change();
        if !new.is_empty() {
            file.write_all_at(new, at + old.len() as u64)?;
            if !old.is_empty() {
                disk.hand_over()?;
            }
        }
        let mut done = 0;
        while done < old.len() {
            let place = at + done as u64;
            match file.write_at(&old[done..], place) {
                Ok(0) => return Err(ErrorKind::WriteZero.into()),
                Ok(count) => {
                    self.lose(place..place + count as u64);
                    done += count;
                }
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    /// These bytes are not what they were any more.
    fn lose(&self, range: Range<u64>) {
        self.first.fetch_min(range.start, Relaxed);
        self.end.fetch_max(range.end, Relaxed);
    }

    /// Where all bytes are that are not what they were.
    fn lost(&self) -> Option<Range<u64>> {
        let range = self.first.load(Relaxed)..self.end.load(Relaxed);
        (range.start < range.end).then_some(range)
    }
}

/// See [`Storage::over`]. Several threads can use it at once.
#[derive(Clone, Copy)]
pub struct Over<'a> {
    disk: &'a Disk,
    old: &'a Old,
}

impl Over<'_> {
    pub fn write(&self, at: u64, bytes: &[u8]) -> io::Result<()> {
        self.old.write(self.disk, bytes, at)
    }
}

/// A copy of a part of the file, or what this part will be.
struct Window {
    start: u64,
    bytes: Vec<u8>,
    /// Which of the bytes have to be written, from the front to the back. Those between two of these parts are what the
    /// file has. If reads take long, a window is long, and the header in it can have a write of its own, as the last one.
    changed: Vec<Range<usize>>,
}

impl Window {
    fn end(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }

    /// Where the first byte goes that has to be written.
    fn first_change(&self) -> Option<u64> {
        self.changed.first().map(|part| self.start + part.start as u64)
    }

    /// Which bytes of the window, and which ones of a range of the file from `at` on, are the same.
    fn shared(&self, at: u64, length: usize) -> Option<(Range<usize>, Range<usize>)> {
        let start = at.max(self.start);
        let end = (at + length as u64).min(self.end());
        let part = |from: u64| (start - from) as usize..(end - from) as usize;
        (start < end).then(|| (part(self.start), part(at)))
    }

    /// Say that these bytes have to be written. They go together with others that are less than a page away.
    fn change(&mut self, mut part: Range<usize>) {
        let (near, changed) = (PAGE as usize, &mut self.changed);
        let first = changed.partition_point(|other| other.end + near < part.start);
        let count = changed[first..].partition_point(|other| other.start <= part.end + near);
        if let [start, .., end] | [start @ end] = &changed[first..first + count] {
            part = part.start.min(start.start)..part.end.max(end.end);
        }
        changed.splice(first..first + count, [part]);
        if changed.len() > MOST_PARTS {
            let gap = |&at: &usize| changed[at].start - changed[at - 1].end;
            let at = (1..changed.len()).min_by_key(gap).unwrap_or(1);
            changed[at - 1].end = changed[at].end;
            changed.remove(at);
        }
    }
}

impl Storage {
    /// A file on disk, and when somebody began to open it.
    pub fn disk(file: File, begin: Instant) -> io::Result<Storage> {
        Storage::on_disk(Disk::Alone(file), begin)
    }

    /// The same for a file that others can read meanwhile, in this program or another one. They hear about its changes.
    pub fn shared(change: Changing, begin: Instant) -> io::Result<Storage> {
        Storage::on_disk(Disk::Shared(change), begin)
    }

    fn on_disk(disk: Disk, begin: Instant) -> io::Result<Storage> {
        let size = disk.metadata()?.len();
        let mut storage = Storage::new(Place::Disk(disk), size);
        storage.adapt(begin, 0);
        Ok(storage)
    }

    pub fn memory(bytes: Vec<u8>) -> Storage {
        let size = bytes.len() as u64;
        Storage::new(Place::Memory(bytes), size)
    }

    /// Nothing yet, in memory. In the end, it is packed into this file.
    pub fn packed(target: File) -> Storage {
        Storage {
            target: Some(Target::Packed(target)),
            ..Storage::memory(Vec::new())
        }
    }

    /// Nothing yet, in memory, until `make` makes a file. Whoever wants to make a file of a small one in another way
    /// has to ask whether it [is small](Storage::is_small) before the end.
    pub fn until(make: Make) -> Storage {
        Storage {
            target: Some(Target::Later(make)),
            ..Storage::memory(Vec::new())
        }
    }

    fn new(place: Place, size: u64) -> Storage {
        Storage {
            is_scratch: false,
            is_cut: false,
            place,
            target: None,
            stored: size,
            size,
            length: size,
            taken: size,
            old: Old::new(size),
            windows: Vec::new(),
            least: SOURCES[0].2,
            threads: 1,
        }
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// The file, unless everything is in memory.
    pub fn file(&self) -> Option<&File> {
        match &self.place {
            Place::Disk(disk) => Some(disk),
            Place::Memory(_) => None,
        }
    }

    /// Say that the file is [whole now](Changing::rest), although more changes can follow.
    pub fn rest(&self) {
        if let Place::Disk(Disk::Shared(change)) = &self.place {
            change.rest();
        }
    }

    /// What takes memory. Behind it are only zeros. A file on disk has nothing there.
    pub fn bytes(&self) -> Option<&[u8]> {
        match &self.place {
            Place::Disk(_) => None,
            Place::Memory(bytes) => Some(bytes),
        }
    }

    /// Whether it never got [too long for the memory](Storage::until). Then [`Storage::bytes`] has all of it now.
    pub fn is_small(&mut self) -> io::Result<bool> {
        self.leave_memory(self.size)?;
        let is_small = matches!(self.target, Some(Target::Later(_)));
        if is_small {
            self.fill(self.size)?;
        }
        Ok(is_small)
    }

    /// Go on in a file if so many bytes are too many for the memory.
    fn leave_memory(&mut self, size: u64) -> io::Result<()> {
        let Some(Target::Later(make)) = &mut self.target else {
            return Ok(());
        };
        if let Some(file) = make(size)?
            && let Place::Memory(bytes) = std::mem::replace(&mut self.place, Place::Disk(Disk::Alone(file)))
        {
            (self.target, self.stored, self.length) = (None, 0, 0);
            if !bytes.is_empty() {
                let mut window = Window {
                    start: 0,
                    bytes,
                    changed: Vec::new(),
                };
                window.change(0..window.bytes.len());
                self.windows.push(window);
            }
        }
        Ok(())
    }

    /// Come to an end. What remains is a file that has to be closed, if there is one. Only that tells whether
    /// everything [has a place](bolide_base::file::close).
    pub fn finish(mut self) -> io::Result<Option<File>> {
        if let Some(Target::Later(_)) = self.target {
            // Nobody has asked whether it is small, so it becomes a file, like one that is not.
            self.leave_memory(u64::MAX)?;
            self.flush()?;
        }
        if self.target.is_some() {
            self.fill(self.size)?;
        }
        match (self.place, self.target) {
            (Place::Disk(Disk::Alone(file)), _) => Ok(Some(file)),
            // Others can go on with the file from here on, so this is another handle.
            (Place::Disk(Disk::Shared(change)), _) => Ok(change.try_clone().ok()),
            (Place::Memory(bytes), Some(Target::Packed(file))) => packed::pack(&bytes, &file).map(|()| Some(file)),
            (Place::Memory(_), _) => Ok(None),
        }
    }

    /// Fill `out` from one place on. All of it has to be there.
    pub fn read(&mut self, at: u64, out: &mut [u8]) -> io::Result<()> {
        if at.checked_add(out.len() as u64).is_none_or(|end| end > self.size) {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        // What is in no file yet needs no window.
        if at >= self.stored || out.len() >= DIRECT || self.file().is_none() {
            return self.read_directly(at, out);
        }
        let mut done = 0;
        while done < out.len() {
            let window = self.window(at + done as u64, out.len() - done)?;
            let Some((from, to)) = window.shared(at, out.len()) else {
                return Err(ErrorKind::UnexpectedEof.into());
            };
            out[to.clone()].copy_from_slice(&window.bytes[from]);
            done = to.end;
        }
        Ok(())
    }

    fn read_directly(&mut self, at: u64, out: &mut [u8]) -> io::Result<()> {
        self.load(at, out)?;
        self.show_changes(at, out);
        Ok(())
    }

    /// The same for several threads at once, each of which reads many bytes.
    pub fn read_shared(&self, at: u64, out: &mut [u8]) -> io::Result<()> {
        if at.checked_add(out.len() as u64).is_none_or(|end| end > self.size) {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        self.load_shared(at, out)?;
        self.show_changes(at, out);
        Ok(())
    }

    /// Put in what only the windows have.
    fn show_changes(&self, at: u64, out: &mut [u8]) {
        for window in &self.windows {
            if let Some((from, to)) = window.shared(at, out.len()) {
                out[to].copy_from_slice(&window.bytes[from]);
            }
        }
    }

    /// Read what the file itself has. Behind its end there are zeros.
    fn load(&mut self, at: u64, out: &mut [u8]) -> io::Result<()> {
        let begin = Instant::now();
        let there = self.load_shared(at, out)?;
        if there > 0 && self.file().is_some() {
            self.adapt(begin, there);
        }
        Ok(())
    }

    /// The same without any thought of the next read. It tells how many bytes the file has.
    fn load_shared(&self, at: u64, out: &mut [u8]) -> io::Result<usize> {
        let there = self.stored.saturating_sub(at).min(out.len() as u64) as usize;
        let (old, new) = out.split_at_mut(there);
        new.fill(0);
        match &self.place {
            _ if there == 0 => {}
            Place::Memory(bytes) => old.copy_from_slice(&bytes[at as usize..][..there]),
            Place::Disk(file) => file.read_exact_at(old, at)?,
        }
        Ok(there)
    }

    /// Tell from the time that a read of so many bytes took how much to read at once from now on.
    fn adapt(&mut self, begin: Instant, bytes: usize) {
        let time = begin.elapsed().as_nanos();
        let is_from = |source: &&(u128, u128, usize)| time <= source.0 * 1000 + source.1 * bytes as u128;
        self.least = SOURCES.iter().find(is_from).unwrap_or(&SOURCES[2]).2;
    }

    /// The window with one byte of the file, which has to exist. If it has to be read, so are the next `wanted` bytes.
    fn window(&mut self, at: u64, wanted: usize) -> io::Result<&mut Window> {
        if let Some(found) = self.window_with(at) {
            return Ok(self.used(found));
        }
        // It ends where the next one starts, and starts where the last one ends. Then it is longer than that one,
        // because somebody goes through the file.
        let (mut start, mut length) = (at - at % PAGE, self.least);
        for window in &self.windows {
            if window.end() <= at && window.end() >= start {
                start = window.end();
                length = (window.bytes.len() * 2).clamp(self.least, self.least * GROWTH);
            }
        }
        let end = (start + length as u64).max(at + wanted as u64);
        let end = end.min(self.size).min(self.next_window(at));
        let mut bytes = self.spare()?;
        bytes.resize((end - start) as usize, 0);
        self.load(start, &mut bytes)?;
        self.windows.push(Window {
            start,
            bytes,
            changed: Vec::new(),
        });
        Ok(self.used(self.windows.len() - 1))
    }

    fn window_with(&self, at: u64) -> Option<usize> {
        self.windows
            .iter()
            .rposition(|window| window.start <= at && at < window.end())
    }

    /// Where the first window behind this place starts.
    fn next_window(&self, at: u64) -> u64 {
        let starts = self.windows.iter().map(|window| window.start);
        starts.filter(|&start| start > at).min().unwrap_or(u64::MAX)
    }

    /// Make this window the last one.
    fn used(&mut self, index: usize) -> &mut Window {
        self.windows[index..].rotate_left(1);
        let last = self.windows.len() - 1;
        &mut self.windows[last]
    }

    /// Make room for one more window, and give the memory of the one that was not used for the longest time. Those that
    /// change old bytes of the file stay as long as there is another one, so that a change can be taken back.
    fn spare(&mut self) -> io::Result<Vec<u8>> {
        if self.windows.len() < MOST_WINDOWS {
            return Ok(Vec::new());
        }
        let is_old = |window: &Window| window.first_change().is_some_and(|first| first < self.old.size);
        let index = self.windows.iter().position(|window| !is_old(window)).unwrap_or(0);
        self.save(index)?;
        let mut bytes = self.windows.remove(index).bytes;
        bytes.clear();
        Ok(bytes)
    }

    /// Write what changed in a window. If that is not possible, it still has to be written.
    fn save(&mut self, index: usize) -> io::Result<()> {
        match self.windows[index].first_change() {
            Some(first) if first < self.old.size => self.save_from(first),
            _ => self.save_new(index),
        }
    }

    /// Write what a window has behind the old end of the file.
    fn save_new(&mut self, index: usize) -> io::Result<()> {
        let window = &mut self.windows[index];
        let old = self
            .old
            .size
            .saturating_sub(window.start)
            .min(window.bytes.len() as u64) as usize;
        let first = window.changed.partition_point(|part| part.end <= old);
        if let Place::Disk(disk) = &self.place
            && let [start, .., end] | [start @ end] = &window.changed[first..]
        {
            // What nobody has written between them is new as well, and zero.
            let (start, new) = (start.start, start.start.max(old)..end.end);
            disk.change()
                .write_all_at(&window.bytes[new.clone()], window.start + new.start as u64)?;
            self.stored = self.stored.max(window.start + new.end as u64);
            self.length = self.length.max(self.stored);
            window.changed.truncate(first);
            if start < old {
                window.changed.push(start..old);
            }
        }
        Ok(())
    }

    /// Give the file everything that makes it longer, from its end to its front, so that the header of a new HDU comes
    /// last. This comes before any change to its old bytes, so the disk has to have room for all of that now.
    fn save_all_new(&mut self) -> io::Result<()> {
        let mut order: Vec<usize> = (0..self.windows.len()).collect();
        order.sort_unstable_by_key(|&index| Reverse(self.windows[index].start));
        for index in order {
            self.save_new(index)?;
        }
        let Place::Disk(disk) = &self.place else { return Ok(()) };
        if self.length < self.size {
            disk.change().set_len(self.size)?;
            self.length = self.size;
        }
        if self.length > self.taken {
            disk.hand_over()?;
            self.taken = self.length;
        }
        Ok(())
    }

    /// Write what changed in the windows from this place on, from the end of the file to its front.
    fn save_from(&mut self, at: u64) -> io::Result<()> {
        self.save_all_new()?;
        let Place::Disk(disk) = &self.place else { return Ok(()) };
        let changes = |window: &&mut Window| window.first_change().is_some_and(|first| first >= at);
        while let Some(window) = self
            .windows
            .iter_mut()
            .filter(changes)
            .max_by_key(|window| window.start)
        {
            while let Some(part) = window.changed.last() {
                self.old
                    .write(disk, &window.bytes[part.clone()], window.start + part.start as u64)?;
                window.changed.pop();
            }
        }
        Ok(())
    }

    /// Write bytes to any place. Between the old end of the file and them, there are zeros.
    pub fn write(&mut self, at: u64, bytes: &[u8]) -> io::Result<()> {
        let Some(end) = at.checked_add(bytes.len() as u64) else {
            return Err(ErrorKind::FileTooLarge.into());
        };
        self.leave_memory(end)?;
        self.fill(end)?;
        if at < self.old.size && bytes.len() >= DIRECT {
            self.save_all_new()?;
        }
        match &mut self.place {
            Place::Memory(all) => all[at as usize..end as usize].copy_from_slice(bytes),
            Place::Disk(disk) if bytes.len() >= DIRECT => {
                self.old.write(disk, bytes, at)?;
                self.stored = self.stored.max(end);
                self.length = self.length.max(end);
                for window in &mut self.windows {
                    if let Some((to, from)) = window.shared(at, bytes.len()) {
                        window.bytes[to.clone()].copy_from_slice(&bytes[from]);
                        if to.len() == window.bytes.len() {
                            window.changed.clear();
                        }
                    }
                }
            }
            Place::Disk(_) => self.write_to_windows(at, bytes)?,
        }
        self.size = self.size.max(end);
        Ok(())
    }

    /// To write over old bytes of the file that no window has. This is for somebody who has written nothing new.
    pub fn over(&self) -> io::Result<Over<'_>> {
        debug_assert!(self.length <= self.taken);
        match &self.place {
            Place::Disk(disk) => Ok(Over { disk, old: &self.old }),
            Place::Memory(_) => Err(ErrorKind::Unsupported.into()),
        }
    }

    /// Write many bytes, of which `make` makes one piece after the other. It gets the distance of a piece from `at`,
    /// and runs on up to `threads` threads. A piece is a multiple of `unit` long, except for the last one. When `keeps`
    /// is true, it holds what is there now, and `make` changes only a part of it. After an error, the file does not get
    /// longer.
    pub fn write_pieces(
        &mut self,
        at: u64,
        length: usize,
        pieces: Pieces,
        make: impl Fn(usize, &mut [u8]) + Sync,
    ) -> io::Result<()> {
        let Some(end) = at.checked_add(length as u64) else {
            return Err(ErrorKind::FileTooLarge.into());
        };
        if pieces.keeps && end > self.size {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        self.leave_memory(end)?;
        let old = self.old.size;
        if self.file().is_none() || pieces.keeps || length < DIRECT || !(at + 1..end).contains(&old) {
            return self.write_part(at, length, pieces, &make);
        }
        // The first ones take the place of others, such as the zeros behind the last row of a table. They come last,
        // because there may be no room for the rest.
        let size = pieces.size(length);
        let before = (old - at) as usize / size * size;
        let mut both = vec![0; size.min(length - before)];
        make(before, &mut both);
        let (first, rest) = both.split_at((old - at) as usize - before);
        let after = before + both.len();
        self.write(old, rest)?;
        self.write_part(at + after as u64, length - after, pieces, &|from, out| {
            make(after + from, out)
        })?;
        self.write_part(at, before, pieces, &make)?;
        self.write(at + before as u64, first)
    }

    /// The same for bytes that are all new, or all in the place of others.
    fn write_part(
        &mut self,
        at: u64,
        length: usize,
        pieces: Pieces,
        make: &(dyn Fn(usize, &mut [u8]) + Sync),
    ) -> io::Result<()> {
        let Pieces { keeps, threads, .. } = pieces;
        if length < DIRECT {
            let mut bytes = vec![0; length];
            if keeps {
                self.read(at, &mut bytes)?;
            }
            make(0, &mut bytes);
            return self.write(at, &bytes);
        }
        let end = at + length as u64;
        self.fill(end)?;
        self.leave(at, end)?;
        if at < self.old.size {
            self.save_all_new()?;
        }
        let threads = threads.clamp(1, length / BYTES_PER_THREAD + 1);
        let piece = pieces.size(length);
        match &mut self.place {
            Place::Memory(all) => {
                let pieces = all[at as usize..end as usize].chunks_mut(piece).enumerate().collect();
                let _ = in_parallel(threads, pieces, |(i, bytes)| {
                    make(i * piece, bytes);
                    Ok(())
                });
            }
            Place::Disk(disk) if !keeps && at >= self.stored => {
                let file = disk.change();
                if let Err(error) = write_new(file, at, length, piece, threads, make) {
                    let _ = file.set_len(self.length);
                    return Err(error);
                }
                (self.stored, self.length) = (end, self.length.max(end));
            }
            Place::Disk(disk) => {
                // What was never written is zero, and the file may end before it.
                let (file, stored, old) = (disk.change(), self.stored, &self.old);
                let disk = &*disk;
                let next = AtomicUsize::new(0);
                let work = |room: &mut [u8]| -> io::Result<bool> {
                    let from = next.fetch_add(piece, Relaxed);
                    if from >= length {
                        return Ok(false);
                    }
                    let (bytes, start) = (&mut room[..piece.min(length - from)], at + from as u64);
                    if keeps {
                        let there = stored.saturating_sub(start).min(bytes.len() as u64) as usize;
                        file.read_exact_at(&mut bytes[..there], start)?;
                        bytes[there..].fill(0);
                    }
                    make(from, bytes);
                    old.write(disk, bytes, start)?;
                    Ok(true)
                };
                let done = in_parallel(threads, vec![(); threads], |()| {
                    let mut room = vec![0; piece];
                    while work(&mut room).map_err(|error| torchfits_tiles::Error::File(error.to_string()))? {}
                    Ok(())
                });
                if let Err(error) = done {
                    if end > self.length {
                        let _ = file.set_len(self.length);
                    }
                    return Err(io::Error::other(error));
                }
                (self.stored, self.length) = (self.stored.max(end), self.length.max(end));
            }
        }
        self.size = self.size.max(end);
        Ok(())
    }

    /// Move bytes by so many, forward or back, on several threads. The file has all of them, and the place that they go
    /// to. If threads are of no use for that, nothing happens, and the result is false.
    pub fn shift(&mut self, at: u64, length: u64, by: i64) -> io::Result<bool> {
        let gap = by.unsigned_abs();
        let threads = self
            .threads
            .min(MOST_MOVERS)
            .min((length / BYTES_PER_THREAD as u64) as usize);
        let end = at.saturating_add(length);
        let ends = (at.checked_add_signed(by), end.checked_add_signed(by));
        let (Some(to), Some(new_end)) = ends else {
            return Err(ErrorKind::InvalidInput.into());
        };
        if threads < 2 || gap > BYTES_PER_THREAD as u64 / 2 || end.max(new_end) > self.length {
            return Ok(false);
        }
        self.leave(at.min(to), end.max(new_end))?;
        self.save_all_new()?;
        let Place::Disk(disk) = &self.place else {
            return Ok(false);
        };
        let file = disk.change();
        let each = length.div_ceil(threads as u64);
        let mut parts = Vec::new();
        for start in (at..end).step_by(each as usize) {
            // Another thread writes over the edge of this part, maybe before it was read. So that comes first.
            let part = start..(start + each).min(end);
            let is_first = if by > 0 { part.start == at } else { part.end == end };
            let mut edge = vec![0; if is_first { 0 } else { gap as usize }];
            let (edge_at, rest) = if by > 0 {
                (part.start, part.start + edge.len() as u64..part.end)
            } else {
                let begins = part.end - edge.len() as u64;
                (begins, part.start..begins)
            };
            file.read_exact_at(&mut edge, edge_at)?;
            parts.push((rest, edge, edge_at));
        }
        let (to, old) = (|from: u64| from.wrapping_add_signed(by), &self.old);
        let done = in_parallel(threads, parts, |(mut rest, edge, edge_at)| {
            let mut room = vec![0; PIECE];
            let mut work = || {
                while !rest.is_empty() {
                    let piece = &mut room[..(rest.end - rest.start).min(PIECE as u64) as usize];
                    // The last bytes first when they move forward, so that none is overwritten before it was read.
                    let from = if by > 0 {
                        rest.end -= piece.len() as u64;
                        rest.end
                    } else {
                        rest.start += piece.len() as u64;
                        rest.start - piece.len() as u64
                    };
                    file.read_exact_at(piece, from)?;
                    old.write(disk, piece, to(from))?;
                }
                old.write(disk, &edge, to(edge_at))
            };
            work().map_err(|error: io::Error| torchfits_tiles::Error::File(error.to_string()))
        });
        self.stored = self.stored.max(new_end);
        done.map(|()| true).map_err(io::Error::other)
    }

    /// Forget the windows that show any of these bytes, and save them before that.
    fn leave(&mut self, at: u64, end: u64) -> io::Result<()> {
        let is_apart = |window: &Window| window.end() <= at || window.start >= end;
        for index in 0..self.windows.len() {
            if !is_apart(&self.windows[index]) {
                self.save(index)?;
            }
        }
        self.windows.retain(is_apart);
        Ok(())
    }

    fn write_to_windows(&mut self, at: u64, bytes: &[u8]) -> io::Result<()> {
        let mut done = 0;
        while done < bytes.len() {
            let (at, rest) = (at + done as u64, &bytes[done..]);
            // The room behind a window belongs to it up to the next one.
            let (most, next) = (self.least * GROWTH, self.next_window(at));
            let window = match self.window_with(at).or_else(|| self.window_before(at, most)) {
                Some(found) => self.used(found),
                // Somebody who changes a few bytes goes on to change others near them.
                None if at < self.stored => self.window(at, rest.len())?,
                None => {
                    let bytes = self.spare()?;
                    self.windows.push(Window {
                        start: at,
                        bytes,
                        changed: Vec::new(),
                    });
                    self.used(self.windows.len() - 1)
                }
            };
            let start = (at - window.start) as usize;
            let end = (next - window.start).min(window.bytes.len().max(most) as u64) as usize;
            let part = rest.len().min(end - start);
            if window.bytes.len() < start + part {
                window.bytes.resize(start + part, 0);
            }
            window.bytes[start..start + part].copy_from_slice(&rest[..part]);
            window.change(start..start + part);
            done += part;
            self.size = self.size.max(at + part as u64);
        }
        Ok(())
    }

    /// The window that ends at this place and can grow, or that ends a little before it when nothing was ever written
    /// in between.
    fn window_before(&self, at: u64, most: usize) -> Option<usize> {
        let ends = self.windows.iter().enumerate().filter(|(_, window)| window.end() <= at);
        let (index, window) = ends.max_by_key(|(_, window)| window.end())?;
        let is_near = window.end() == at || (window.end() >= self.stored && at - window.end() <= PAGE);
        (is_near && at - window.start < most as u64).then_some(index)
    }

    /// Make the file longer, with zeros.
    pub fn grow(&mut self, size: u64) {
        self.size = self.size.max(size);
    }

    /// Make sure that there is memory for the bytes up to `end`, if that is where they are.
    fn take_memory(&mut self, end: u64) -> io::Result<()> {
        if let Place::Memory(bytes) = &mut self.place {
            let more = usize::try_from(end.saturating_sub(self.stored)).unwrap_or(usize::MAX);
            let taken = bytes.try_reserve(more);
            taken.map_err(|_: TryReserveError| ErrorKind::OutOfMemory)?;
        }
        Ok(())
    }

    /// Fill the memory up to `end` with zeros.
    fn fill(&mut self, end: u64) -> io::Result<()> {
        self.take_memory(end)?;
        if let Place::Memory(bytes) = &mut self.place
            && end > self.stored
        {
            bytes.resize(end as usize, 0);
            self.stored = end;
        }
        Ok(())
    }

    /// Cut the file.
    pub fn truncate(&mut self, size: u64) -> io::Result<()> {
        match &mut self.place {
            Place::Memory(bytes) => bytes.truncate(size as usize),
            Place::Disk(disk) => {
                // After a write that failed, the file can be longer than anybody knows. And Btrfs can have cut some of the
                // bytes when it says that a quota has no room for that.
                let done = disk.change().set_len(size.min(self.length));
                if size < self.old.size {
                    self.old.lose(size..self.old.size);
                }
                done?;
                self.old.size = self.old.size.min(size);
            }
        }
        self.length = self.length.min(size);
        self.taken = self.taken.min(size);
        self.stored = self.stored.min(size);
        self.size = self.size.min(size);
        for window in &mut self.windows {
            let length = size.saturating_sub(window.start).min(window.bytes.len() as u64) as usize;
            window.bytes.truncate(length);
            window.changed.retain_mut(|part| {
                part.end = part.end.min(length);
                part.start < part.end
            });
        }
        self.windows.retain(|window| !window.bytes.is_empty());
        Ok(())
    }

    /// Make sure that there is room for so many bytes, before anything changes that needs them. Nobody sees anything of
    /// that room, and the file loses what it does not need of it in the end.
    pub fn reserve(&mut self, size: u64) -> io::Result<()> {
        self.leave_memory(size)?;
        if let Place::Disk(disk) = &self.place
            && size > self.length
        {
            take_room(disk.change(), self.length..size)?;
            self.length = size;
        }
        self.take_memory(size)
    }

    /// Say that nobody needs the last bytes of the file, from this place on, if all of them are `fill`. So others can
    /// take their place as if they made the file longer, and [`Storage::undo`] brings them back. This has to come
    /// before anything else changes.
    pub fn free_end(&mut self, at: u64, fill: u8) -> io::Result<()> {
        if self.file().is_some() && at < self.old.size && self.lost().is_none() {
            let mut there = vec![0; (self.old.size - at) as usize];
            self.read(at, &mut there)?;
            if are_all(&there, fill) {
                (self.old.size, self.old.fill, self.stored) = (at, fill, at);
            }
        }
        Ok(())
    }

    /// Hand everything that is not in the file yet to the system, before anything else changes.
    pub fn settle(&mut self) -> io::Result<()> {
        self.save_from(0)
    }

    /// The same when a change is complete, so that nothing can [take it back](Storage::undo) anymore. If there is no
    /// room for new bytes, no old one has changed here, and it can be tried again. What is in memory stays there.
    pub fn flush(&mut self) -> io::Result<()> {
        self.settle()?;
        if let Place::Disk(disk) = &self.place {
            if self.length > self.size {
                disk.change().set_len(self.size)?;
                self.length = self.size;
                self.taken = self.taken.min(self.size);
            }
            self.stored = self.size;
            self.old = Old::new(self.size);
        }
        Ok(())
    }

    /// Hear whether everything that is in the file has a place (`Disk::hand_over`). This comes between
    /// [`Storage::settle`] and [`Storage::flush`], for somebody who does not close the file, but goes away.
    pub fn hand_over(&mut self) -> io::Result<()> {
        if let Place::Disk(disk) = &self.place {
            disk.hand_over()?;
            self.taken = self.length;
        }
        Ok(())
    }

    /// Where old bytes of the file are that somebody has written over since the last [`Storage::flush`]. Until that is
    /// complete, they do not fit the others.
    pub fn lost(&self) -> Option<Range<u64>> {
        self.old.lost()
    }

    /// Take back everything since the last [`Storage::flush`], unless old bytes of the file are [lost](Storage::lost).
    /// What is in memory stays as it is, because there is no file that others read.
    pub fn undo(&mut self) {
        let Place::Disk(disk) = &self.place else { return };
        if self.lost().is_some() {
            return;
        }
        let (at, length) = (self.old.size, self.old.length);
        let fill = vec![self.old.fill; (length - at) as usize];
        let mut there = vec![0; fill.len()];
        let is_same = disk.metadata().is_ok_and(|about| about.len() == length)
            && disk.read_exact_at(&mut there, at).is_ok()
            && there == fill;
        // A file that nobody has written to keeps the time of its last change.
        let restore = |file: &File| file.set_len(at).and_then(|()| file.write_all_at(&fill, at));
        if !is_same && restore(disk.change()).is_err() {
            self.old.lose(at..length);
            return;
        }
        self.windows.clear();
        (self.stored, self.size, self.length, self.taken) = (length, length, length, length);
        self.old = Old::new(length);
    }
}

/// Whether every one of these bytes is `byte`. If each is like the one before it, that takes hardly any time to find
/// out.
pub fn are_all(bytes: &[u8], byte: u8) -> bool {
    let Some((first, rest)) = bytes.split_first() else {
        return true;
    };
    *first == byte && *rest == bytes[..rest.len()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::sync::Arc;

    /// Numbers that look random, below `most`.
    fn next(state: &mut u64, most: u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) % most
    }

    #[test]
    fn bytes_that_are_all_the_same() {
        for length in [0, 1, 2, 31, 32, 33, 2880] {
            let mut bytes = vec![b' '; length];
            assert!(are_all(&bytes, b' '));
            assert_eq!(are_all(&bytes, 0), length == 0);
            for at in 0..length.min(40) {
                bytes[at] = 0;
                assert!(!are_all(&bytes, b' '));
                bytes[at] = b' ';
            }
        }
    }

    /// A new file that is in memory until it gets too long has all of its bytes in the end, also when nobody asked
    /// whether it is small, and after an error when the file could not be made at first.
    #[test]
    fn a_file_that_begins_in_memory() {
        let path = std::env::temp_dir().join(format!("torchfits-storage-until-{}", std::process::id()));
        for (length, is_asked) in [(0, false), (100, false), (100, true), (5000, false), (5000, true)] {
            let (at, mut fails) = (path.clone(), length > 1000);
            let mut storage = Storage::until(Box::new(move |size| {
                if size <= 1000 {
                    return Ok(None);
                } else if std::mem::take(&mut fails) {
                    return Err(ErrorKind::StorageFull.into());
                }
                let mut options = OpenOptions::new();
                options.read(true).write(true).create(true).truncate(true);
                options.open(&at).map(Some)
            }));
            let bytes: Vec<u8> = (0..length).map(|i| (i % 251) as u8).collect();
            if length > 1000 {
                assert!(storage.write(0, &bytes).is_err());
                assert_eq!(storage.size(), 0);
            }
            storage.write(0, &bytes).unwrap();
            storage.flush().unwrap();
            assert_eq!(storage.size(), length);
            let mut there = vec![0; length as usize];
            storage.read(0, &mut there).unwrap();
            assert!(there == bytes);
            if is_asked {
                assert_eq!(storage.is_small().unwrap(), length <= 1000);
                assert_eq!(storage.bytes(), (length <= 1000).then_some(&bytes[..]));
            }
            assert!(storage.finish().unwrap().is_some());
            assert!(std::fs::read(&path).unwrap() == bytes);
        }
        std::fs::remove_file(path).unwrap();
    }

    /// Several threads move bytes to the same place as one.
    #[test]
    fn threads_move_bytes() {
        let path = std::env::temp_dir().join(format!("torchfits-storage-shift-{}", std::process::id()));
        let size = 5 * BYTES_PER_THREAD as u64 + 12_345;
        let mut state = 7;
        let mut all: Vec<u8> = (0..size).map(|_| next(&mut state, 256) as u8).collect();
        std::fs::write(&path, &all).unwrap();
        let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let mut storage = Storage::disk(file, Instant::now()).unwrap();
        let half = BYTES_PER_THREAD as i64 / 2;
        let steps = [1, -1, 2880, -2880, 70_001, -70_001, half, -half];
        for (i, by) in steps.into_iter().enumerate() {
            storage.threads = 2 + i % 3;
            // One byte that only a window has goes along.
            all[1_000_000] = i as u8;
            storage.write(1_000_000, &[i as u8]).unwrap();
            let at = by.unsigned_abs() + next(&mut state, 5000);
            let length = size - at - by.unsigned_abs() - next(&mut state, 1 << 20);
            assert!(storage.shift(at, length, by).unwrap());
            let to = at.wrapping_add_signed(by) as usize;
            all.copy_within(at as usize..(at + length) as usize, to);
            storage.flush().unwrap();
            assert!(std::fs::read(&path).unwrap() == all, "by {by}");
        }
        assert!(!storage.shift(100, size - 200, half + 1).unwrap());
        assert!(!storage.shift(100, BYTES_PER_THREAD as u64, 1).unwrap());
        assert!(!storage.shift(0, size, 1).unwrap());
        assert!(storage.shift(100, size - 100, -101).is_err());
        assert!(std::fs::read(&path).unwrap() == all);
        std::fs::remove_file(path).unwrap();
    }

    /// Whatever changes, everything can be taken back until an old byte is another one, and then it is known where.
    #[test]
    fn a_change_that_is_given_up_leaves_the_old_bytes() {
        let path = std::env::temp_dir().join(format!("torchfits-storage-undo-{}", std::process::id()));
        let mut lost_some = 0;
        for seed in 0..80 {
            let mut state = seed;
            let fill = next(&mut state, 5000) as usize * (seed % 2) as usize;
            let mut old: Vec<u8> = (0..next(&mut state, 200_000)).map(|i| i as u8).collect();
            let needed = old.len();
            old.resize(needed + fill, 7);
            std::fs::write(&path, &old).unwrap();
            let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
            let mut storage = Storage::disk(file, Instant::now()).unwrap();
            storage.free_end(needed as u64, 7).unwrap();
            let needed = &old[..needed];
            for step in 0..next(&mut state, 12) {
                let at = next(&mut state, old.len() as u64 + 50_000);
                let length = [1, 80, 5000, 40_000, 700_000][next(&mut state, 5) as usize];
                let bytes: Vec<u8> = (0..length).map(|i| (i * 7 + step as usize) as u8).collect();
                match next(&mut state, 8) {
                    0 => storage.reserve(at).unwrap(),
                    1 => storage.grow(at),
                    2 => storage.truncate(at.max((old.len() as u64).saturating_sub(1))).unwrap(),
                    3 | 4 => {
                        let pieces = Pieces {
                            unit: 7,
                            keeps: false,
                            threads: 2,
                        };
                        let make = |from: usize, out: &mut [u8]| out.copy_from_slice(&bytes[from..from + out.len()]);
                        storage.write_pieces(at, length, pieces, make).unwrap();
                    }
                    _ => storage.write(at, &bytes).unwrap(),
                }
            }
            storage.undo();
            let found = std::fs::read(&path).unwrap();
            match storage.lost() {
                None => assert!(found == old, "seed {seed}"),
                Some(lost) => {
                    let (first, end) = (lost.start as usize, (lost.end as usize).min(needed.len()));
                    assert!(found[..first] == needed[..first], "seed {seed}");
                    assert!(
                        end == needed.len() || found[end..needed.len()] == needed[end..],
                        "seed {seed}"
                    );
                    lost_some += 1;
                }
            }
        }
        assert!((20..60).contains(&lost_some), "{lost_some}");
        std::fs::remove_file(path).unwrap();
    }

    /// A long window writes what has changed, from its end to its front, and nothing in between. Here somebody else
    /// changes that meanwhile.
    /// Btrfs had made zeros of the last bytes of an image, and the error did not say so.
    #[test]
    fn a_cut_that_fails_can_have_changed_the_file() {
        let path = std::env::temp_dir().join(format!("torchfits-storage-cut-{}", std::process::id()));
        std::fs::write(&path, [1; 100]).unwrap();
        let mut storage = Storage::disk(File::open(&path).unwrap(), Instant::now()).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(storage.truncate(60).is_err()); // nobody may write to it
        storage.undo();
        assert_eq!((storage.lost(), storage.size()), (Some(60..100), 100));
    }

    #[test]
    fn a_window_writes_only_what_has_changed() {
        let path = std::env::temp_dir().join(format!("torchfits-storage-parts-{}", std::process::id()));
        let old = vec![1; 200_000];
        std::fs::write(&path, &old).unwrap();
        let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let mut storage = Storage::disk(file, Instant::now()).unwrap();
        let parts = |storage: &Storage| storage.windows[0].changed.clone();
        // The two at the front are near each other.
        for (at, length) in [(3000, 80), (150_000, 5), (100, 80), (190_000, 20_000)] {
            storage.least = 1 << 18; // whatever the last read took
            storage.write(at, &vec![2; length]).unwrap();
        }
        assert_eq!(storage.windows.len(), 1);
        assert_eq!(parts(&storage), [100..3080, 150_000..150_005, 190_000..210_000]);
        std::fs::write(&path, vec![3; 200_000]).unwrap();
        storage.save_all_new().unwrap();
        assert_eq!((parts(&storage).pop(), storage.lost()), (Some(190_000..200_000), None));
        storage.flush().unwrap();
        assert!(parts(&storage).is_empty());
        let mut wanted = vec![3; 200_000];
        wanted.resize(210_000, 2);
        wanted[190_000..].fill(2);
        wanted[150_000..150_005].fill(2);
        wanted[100..3080].copy_from_slice(&storage.windows[0].bytes[100..3080]);
        assert!(std::fs::read(&path).unwrap() == wanted);

        // If there are too many of them, those with the least between them go together.
        for at in [0, 20_000, 40_000, 49_000, 100_000] {
            storage.write(at, &[4]).unwrap();
        }
        assert_eq!(
            parts(&storage),
            [0..1, 20_000..20_001, 40_000..49_001, 100_000..100_001]
        );
        storage.write(10_000, &[4; 31_000]).unwrap();
        assert_eq!(parts(&storage), [0..1, 10_000..49_001, 100_000..100_001]);
        storage.truncate(30_000).unwrap();
        assert_eq!(parts(&storage), [0..1, 10_000..30_000]);
        storage.truncate(10_000).unwrap();
        assert_eq!((parts(&storage).len(), storage.lost()), (1, Some(10_000..210_000)));
        std::fs::remove_file(path).unwrap();
    }

    /// Whatever is read, written, grown and cut, it looks like plain bytes, on disk and in memory, and where these
    /// begin in memory and go on in a file.
    #[test]
    fn windows_hide_nothing() {
        let path = std::env::temp_dir().join(format!("torchfits-storage-{}", std::process::id()));
        let long = path.with_extension("long");
        let mut lasts_in_memory = 0;
        for seed in 0..20 {
            let mut state = seed;
            let mut all: Vec<u8> = (0..next(&mut state, 200_000)).map(|i| i as u8).collect();
            std::fs::write(&path, &all).unwrap();
            let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
            let mut disk = Storage::disk(file, Instant::now()).unwrap();
            let mut memory = Storage::memory(all.clone());
            // Some of these files get long at once, some after a while, and some never.
            let (most, made) = (30_000 << (seed % 8), Arc::new(AtomicUsize::new(0)));
            let make = {
                let (long, made) = (long.clone(), made.clone());
                move |size: u64| {
                    let mut options = OpenOptions::new();
                    options.read(true).write(true).create(true).truncate(true);
                    (size > most)
                        .then(|| options.open(&long).inspect(|_| _ = made.fetch_add(1, Relaxed)))
                        .transpose()
                }
            };
            let mut later = Storage::until(Box::new(make));
            later.write(0, &all).unwrap();
            for step in 0..1000 {
                let at = next(&mut state, all.len() as u64 + 10_000) as usize;
                let length = [1, 80, 2880, 5000, 40_000][next(&mut state, 5) as usize];
                let bytes: Vec<u8> = (0..length).map(|i| (i * 7 + step) as u8).collect();
                let what = next(&mut state, 40);
                (disk.least, later.least) = (SOURCES[seed as usize % 3].2, SOURCES[seed as usize % 3].2);
                for storage in [&mut disk, &mut memory, &mut later] {
                    match what {
                        0 => storage.flush().unwrap(),
                        1 => storage.truncate(at as u64).unwrap(),
                        2 => storage.grow(at as u64),
                        3 => storage.reserve(at as u64).unwrap(),
                        4..20 => storage.write(at as u64, &bytes).unwrap(),
                        _ => {
                            let mut bytes = vec![0; length];
                            let done = if what.is_multiple_of(4) {
                                storage.read_shared(at as u64, &mut bytes)
                            } else {
                                storage.read(at as u64, &mut bytes)
                            };
                            assert_eq!(done.is_ok(), at + length <= all.len());
                            if done.is_ok() {
                                assert!(bytes == all[at..at + length], "seed {seed}, step {step}");
                            }
                        }
                    }
                }
                match what {
                    0 => assert_eq!(std::fs::read(&path).unwrap(), all, "seed {seed}, step {step}"),
                    1 => all.truncate(at),
                    2 => all.resize(all.len().max(at), 0),
                    4..20 => {
                        all.resize(all.len().max(at + length), 0);
                        all[at..at + length].copy_from_slice(&bytes);
                    }
                    _ => {}
                }
                assert_eq!([disk.size(), memory.size(), later.size()], [all.len() as u64; 3]);
            }
            let is_small = later.is_small().unwrap();
            assert_eq!(made.load(Relaxed), usize::from(!is_small));
            if is_small {
                assert_eq!(later.bytes(), Some(&all[..]));
            } else {
                later.flush().unwrap();
                assert_eq!(std::fs::read(&long).unwrap(), all, "seed {seed}");
                std::fs::remove_file(&long).unwrap();
            }
            lasts_in_memory += usize::from(is_small);
        }
        std::fs::remove_file(&path).unwrap();
        assert!((1..20).contains(&lasts_in_memory));
    }

    /// If no file can be made, nothing is lost, and another try can work.
    #[test]
    fn what_is_in_memory_stays_there_until_there_is_a_file() {
        let path = std::env::temp_dir().join(format!("torchfits-storage-late-{}", std::process::id()));
        let make = {
            let (path, mut tries) = (path.clone(), 0);
            move |size: u64| {
                tries += u32::from(size > 100);
                match tries {
                    0 => Ok(None),
                    1 | 2 => Err(ErrorKind::PermissionDenied.into()),
                    _ => File::options()
                        .read(true)
                        .write(true)
                        .create_new(true)
                        .open(&path)
                        .map(Some),
                }
            }
        };
        let mut storage = Storage::until(Box::new(make));
        storage.write(0, &[1; 100]).unwrap();
        assert!(storage.is_small().unwrap());
        storage.grow(200);
        assert_eq!(storage.is_small().unwrap_err().kind(), ErrorKind::PermissionDenied);
        assert_eq!(
            storage.write(100, &[2; 50]).unwrap_err().kind(),
            ErrorKind::PermissionDenied
        );
        storage.write(100, &[2; 50]).unwrap();
        assert!(!storage.is_small().unwrap() && storage.file().is_some());
        storage.flush().unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            [[1; 50], [1; 50], [2; 50], [0; 50]].concat()
        );
        std::fs::remove_file(path).unwrap();
    }
}
