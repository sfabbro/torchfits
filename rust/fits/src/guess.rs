//! What the last files say about the next one.
//!
//! A training reads a part of an image from one file after the other, and the files of a survey have their pixels at
//! nearly the same places. A disk takes a while for each answer, and a network much longer. So when a file is not in
//! memory yet, what the request will need is asked for together with the header, at the places where the last file of
//! this kind had it. A wrong guess costs some bytes that nobody needs. How far it was from the truth decides about the
//! next one.

use std::hash::{DefaultHasher, Hasher};
use std::ops::Range;
use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::{File, Source};
use torchfits_tiles::disk::{WHOLE_FROM_AFAR, merge, reads_from_afar};
use torchfits_tiles::layout::Layout;

use crate::{Needs, images};

/// So many kinds of files are known, because a training may read an image, its mask and more for each example.
const KINDS: usize = 8;
/// A layout that takes more memory than this is not kept.
const MOST_MEMORY: usize = 1 << 20;
/// So many tiles show how far the places in a file are from a guess.
const SAMPLES: usize = 16;

/// Which guesses are worth it.
struct Worth {
    /// The bytes may be so far away from the place where they should be.
    miss: u64,
    /// There may be so many, together with those around them.
    bytes: u64,
    /// How ranges become reads.
    reads: fn(Vec<Range<u64>>) -> Vec<Range<u64>>,
}

/// While a disk in this machine gives its first answer, it can read some hundred kilobytes.
const NEAR: Worth = Worth {
    miss: 16 << 10,
    bytes: 2 << 20,
    reads: |ranges| merge(ranges, 8 << 10),
};
const FAR: Worth = Worth {
    miss: 512 << 10,
    bytes: 16 << 20,
    reads: reads_from_afar,
};

/// The last file of a kind whose image came from a disk or from farther away.
#[derive(Clone)]
struct Last {
    hdu: usize,
    /// See [`name_of_kind`].
    name: u64,
    size: u64,
    layout: Arc<Layout>,
    /// How far its tiles were from where the file before it said, if that one was alike. What came before counts for
    /// half.
    miss: Option<u64>,
}

/// The one that was used last is at the end.
static LAST: Lock<Vec<Last>> = Lock::new(Vec::new());

/// Forget all of this.
pub fn forget() {
    let gone = std::mem::take(&mut *LAST.lock());
    drop(gone);
}

/// The files of a survey have the same name, apart from some numbers.
fn name_of_kind(path: &str) -> u64 {
    let name = path.rsplit('/').next().unwrap_or_default();
    let mut hasher = DefaultHasher::new();
    let letters = name.bytes().filter(|byte| !byte.is_ascii_digit());
    letters.for_each(|byte| hasher.write_u8(byte));
    hasher.finish()
}

/// A request for an image in a file that is about to be opened.
pub(crate) struct Guess<'a> {
    hdu: usize,
    path: &'a str,
    needs: Needs<'a>,
    /// Whether the file was not in memory, and the last one of its kind.
    asked: Option<Option<Last>>,
}

impl<'a> Guess<'a> {
    pub fn new(path: &'a str, hdu: usize, needs: Needs<'a>) -> Guess<'a> {
        Guess {
            hdu,
            path,
            needs,
            asked: None,
        }
    }

    /// Where this file should have what the request needs. Nobody asks this for a file that is in memory.
    pub fn ranges(&mut self, file: &File) -> Vec<Range<u64>> {
        let last = self.last(file.size());
        let worth = if file.is_far() { &FAR } else { &NEAR };
        // The first read takes all of a small file from far away.
        let comes_whole = file.is_far() && file.size() <= WHOLE_FROM_AFAR;
        let ranges = last.as_ref().filter(|_| !comes_whole);
        let ranges = ranges.and_then(|last| last.guess(self.needs, file.size(), worth));
        self.asked = Some(last);
        ranges.unwrap_or_default()
    }

    /// The last file of this kind. If the names say nothing, equal sizes do.
    fn last(&self, size: u64) -> Option<Last> {
        let (name, last) = (name_of_kind(self.path), LAST.lock());
        let find =
            |is_it: &dyn Fn(&Last) -> bool| last.iter().rfind(|last| last.hdu == self.hdu && is_it(last)).cloned();
        find(&|last| last.name == name).or_else(|| find(&|last| last.is_plain_with(size)))
    }

    /// Remember where the file had its image, if that is worth it.
    pub fn learn(self, size: u64, layout: &Arc<Layout>) {
        let Some(last) = self.asked.filter(|_| layout.memory() <= MOST_MEMORY) else {
            return;
        };
        let miss = last.as_ref().and_then(|last| {
            let miss = last.miss(size, layout)?;
            Some(miss.max(last.miss.unwrap_or(0) / 2))
        });
        let new = Last {
            hdu: self.hdu,
            name: name_of_kind(self.path),
            size,
            layout: layout.clone(),
            miss,
        };
        let is_old = |other: &Last| {
            let is_kind = (other.hdu, other.name) == (new.hdu, new.name);
            is_kind
                || last
                    .as_ref()
                    .is_some_and(|last| Arc::ptr_eq(&last.layout, &other.layout))
        };
        let mut all = LAST.lock();
        let gone = all.extract_if(.., |other| is_old(other)).collect::<Vec<_>>();
        let first = if all.len() < KINDS { None } else { Some(all.remove(0)) };
        all.push(new);
        drop(all);
        drop((gone, first));
    }
}

impl Last {
    /// Whether the pixels of a file with so many bytes should be at exactly the same places.
    fn is_plain_with(&self, size: u64) -> bool {
        size == self.size && !self.layout.is_compressed
    }

    /// Where a file of this kind with so many bytes should have what somebody needs, if it is worth it to ask for that.
    fn guess(&self, needs: Needs, size: u64, worth: &Worth) -> Option<Vec<Range<u64>>> {
        let miss = match self.miss {
            Some(miss) => 2 * miss,
            None if self.is_plain_with(size) => 0,
            None => return None,
        };
        if miss > worth.miss {
            return None;
        }
        let ranges = match needs {
            Needs::All => vec![self.layout.span.clone()],
            Needs::Some => return None,
            Needs::Boxes { corners, size } => {
                let (starts, shape) = images::boxes(&self.layout.grid.shape, corners, size).ok()?;
                self.layout.ranges_of(&starts, &shape, 0).ok()?
            }
        };
        let around = |range: Range<u64>| {
            let (start, end) = (self.place(range.start, size), self.place(range.end, size));
            start.saturating_sub(miss)..end.saturating_add(miss).min(size)
        };
        let ranges = (worth.reads)(ranges.into_iter().map(around).collect());
        let bytes: u64 = ranges.iter().map(|range| range.end.saturating_sub(range.start)).sum();
        (bytes <= worth.bytes).then_some(ranges)
    }

    /// Where a file with so many bytes should have what this one has at `at`. Compressed tiles grow and shrink with it.
    fn place(&self, at: u64, size: u64) -> u64 {
        let start = self.layout.span.start;
        if !self.layout.is_compressed || at.min(size).min(self.size) <= start {
            return at;
        }
        let grown = (size - start) as f64 / (self.size - start) as f64;
        start + ((at - start) as f64 * grown) as u64
    }

    /// How far the tiles of another file are from where this one says, or None if the files are not alike.
    fn miss(&self, size: u64, other: &Layout) -> Option<u64> {
        let layout = &*self.layout;
        let is_alike = layout.is_compressed == other.is_compressed
            && layout.grid.shape == other.grid.shape
            && layout.grid.tile == other.grid.tile
            && layout.kind == other.kind;
        let last = other.tiles.len().checked_sub(1).filter(|_| is_alike)?;
        let misses = (0..SAMPLES).map(|i| {
            let tile = i * last / (SAMPLES - 1);
            let (here, there) = (layout.tiles[tile].range(), other.tiles[tile].range());
            let away = |at: u64, is_at: u64| self.place(at, size).abs_diff(is_at);
            away(here.start, there.start).max(away(here.end, there.end))
        });
        misses.max()
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::{Fits, Which};

    /// They all use [`LAST`].
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let folder = std::env::temp_dir().join(format!("torchfits-guess-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&folder).unwrap();
            forget();
            Folder(folder)
        }

        /// A file with an image of 16-bit integers in the first HDU, which has so many blocks of cards. Its pixels
        /// count from `first` on.
        fn image(&self, name: &str, blocks: usize, [rows, columns]: [usize; 2], first: usize) -> String {
            let card = |text: String| format!("{text:<80}");
            let mut bytes: String = [
                format!("SIMPLE  = {:>20}", "T"),
                format!("BITPIX  = {:>20}", 16),
                format!("NAXIS   = {:>20}", 2),
                format!("NAXIS1  = {columns:>20}"),
                format!("NAXIS2  = {rows:>20}"),
            ]
            .map(card)
            .concat();
            let size = blocks * 2880 - 80;
            while bytes.len() < size {
                bytes += &card("COMMENT".into());
            }
            let mut bytes = (bytes + &card("END".into())).into_bytes();
            bytes.extend((first..first + rows * columns).flat_map(|pixel| (pixel as i16).to_be_bytes()));
            bytes.resize(bytes.len().next_multiple_of(2880), 0);
            let path = self.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            path.to_str().unwrap().to_owned()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            forget();
            std::fs::remove_dir_all(&self.0).ok();
        }
    }

    /// What a guess says about this file, and what the file says then.
    fn guess(path: &str, needs: Needs) -> Vec<Range<u64>> {
        let mut guess = Guess::new(path, 0, needs);
        let file = File::open(path).unwrap();
        let ranges = guess.ranges(&file);
        let image = Fits::open(path).unwrap().image(0).unwrap();
        guess.learn(file.size(), image.layout());
        ranges
    }

    const BOX: Needs = Needs::Boxes {
        corners: &[10, 20],
        size: [30, 2],
    };

    /// Where these rows of an image with 300 columns are in a file with so many blocks before it.
    fn rows(blocks: u64) -> Vec<Range<u64>> {
        let start = |row: u64| blocks * 2880 + (row * 300 + 10) * 2;
        let both = start(20)..start(21) + 60;
        vec![both]
    }

    /// Small files from there come as a whole, so nobody has to guess.
    fn is_far() -> bool {
        bolide_base::file::is_folder_far(&std::env::temp_dir())
    }

    #[test]
    fn files_of_a_kind_have_their_pixels_at_the_same_places() {
        if is_far() {
            return;
        }
        let _alone = ALONE.lock().unwrap_or_else(|error| error.into_inner());
        let folder = Folder::new("same");
        let image = |name: &str, blocks| folder.image(name, blocks, [200, 300], 0);
        // Nobody knows anything about the first one.
        assert_eq!(guess(&image("night-1.fits", 1), BOX), []);
        assert_eq!(guess(&image("night-22.fits", 1), BOX), rows(1));
        let all = 2880..2880 + 200 * 300 * 2;
        assert_eq!(guess(&image("night-3.fits", 1), Needs::All), vec![all]);
        assert_eq!(guess(&image("night-4.fits", 1), Needs::Some), []);

        // A longer header. After that, it looks around the place where the pixels should be, and less far each time.
        assert_eq!(guess(&image("night-5.fits", 2), BOX), rows(1));
        let around = |blocks, miss: u64| {
            let mut rows = rows(blocks);
            rows[0] = rows[0].start.saturating_sub(miss)..rows[0].end + miss;
            rows
        };
        assert_eq!(guess(&image("night-6.fits", 2), BOX), around(2, 5760));
        assert_eq!(guess(&image("night-7.fits", 2), BOX), around(2, 2880));
        // This one is much longer, and then the next guess would cost too much.
        assert_eq!(guess(&image("night-8.fits", 9), BOX), around(2, 1440));
        assert_eq!(guess(&image("night-9.fits", 9), BOX), []);

        // Another name with the same size is of the same kind as well, but not if the size is another one too.
        assert_eq!(guess(&image("noon.fits", 4), BOX), []);
        assert_eq!(guess(&image("day.fits", 4), BOX), rows(4));
    }

    #[test]
    fn other_images_are_not_of_the_same_kind() {
        if is_far() {
            return;
        }
        let _alone = ALONE.lock().unwrap_or_else(|error| error.into_inner());
        let folder = Folder::new("other");
        folder.image("a.fits", 1, [200, 300], 0);
        assert_eq!(guess(&folder.image("a1.fits", 1, [200, 300], 0), BOX), []);
        // As many pixels, but the box is not in this image.
        assert_eq!(guess(&folder.image("a2.fits", 1, [10, 6000], 0), BOX), rows(1));
        assert_eq!(guess(&folder.image("a3.fits", 1, [200, 300], 0), BOX), []);
        assert_eq!(guess(&folder.image("a4.fits", 1, [200, 300], 0), BOX), rows(1));
        // Only the last kinds are known.
        for kind in 0..KINDS {
            let name = "b".repeat(kind + 1);
            assert_eq!(guess(&folder.image(&name, 1, [30 * (kind + 1), 48], 0), BOX), []);
        }
        assert_eq!(guess(&folder.image("a5.fits", 1, [200, 300], 0), BOX), []);
        assert_eq!(LAST.lock().len(), KINDS);
    }

    /// Take a file out of memory. Nobody guesses otherwise.
    #[cfg(target_os = "linux")]
    #[allow(unsafe_code)]
    fn forget_pages(file: &std::fs::File) {
        use std::os::fd::AsRawFd;
        file.sync_all().unwrap();
        // SAFETY: this only gives advice about a file that is open.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }

    #[cfg(not(target_os = "linux"))]
    fn forget_pages(_: &std::fs::File) {}

    #[test]
    fn a_wrong_guess_changes_no_pixel() {
        let _alone = ALONE.lock().unwrap_or_else(|error| error.into_inner());
        let folder = Folder::new("pixels");
        let shapes = [
            (1, [200, 300]),
            (1, [200, 300]),
            (3, [200, 300]),
            (1, [300, 200]),
            (2, [199, 301]),
        ];
        for (i, (blocks, shape)) in shapes.into_iter().cycle().take(20).enumerate() {
            let name = folder.image(&format!("{i}.fits"), blocks, shape, i);
            forget_pages(&std::fs::File::open(&name).unwrap());
            let cutouts = images::cutouts_if_there(&name, &Which::Number(0), &[10, 20], 30, 2).unwrap();
            let cutout = cutouts.read(1).unwrap();
            let pixel = |row: usize, column: usize| (i + (20 + row) * shape[1] + 10 + column) as i16;
            let pixels: Vec<i16> = (0..60).map(|k| pixel(k / 30, k % 30)).collect();
            assert_eq!(cutout.numbers::<i16>(), pixels);
        }
    }
}
