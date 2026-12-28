//! Finding the next HDU without understanding this one.
//!
//! A file with a thousand images has a thousand headers on the way to the last of them. All that matters of them there
//! is how long they are, and how long their data are. For a usual header of an image, a few cards say that.

use bolide_base::{Result, Source};
use torchfits_compat::cards::Card;

use crate::fits::{BLOCK, begin_at};

const CARD: usize = 80;
/// Read so much of a header at first, and so much where the last HDUs were small images, because more of them will
/// follow.
const HEADER: u64 = 4 * BLOCK;
const MANY: u64 = 64 << 10;

/// The part of a file that was read last.
#[derive(Default)]
pub struct Skim {
    start: u64,
    bytes: Vec<u8>,
    /// Where the last HDU began, if it was an image that is a usual one.
    last: Option<u64>,
}

impl Skim {
    /// Where the HDU behind the one at `start` begins. `None` says that this header is not a usual one, and somebody
    /// has to read all of it.
    pub fn next(&mut self, source: &dyn Source, start: u64) -> Result<Option<u64>> {
        let near = self.last.is_some_and(|last| start.saturating_sub(last) < MANY);
        let known = self.known(start);
        let mut size = image(known);
        if size.is_none() {
            let count = if near { MANY } else { HEADER };
            let count = count.min(source.size().saturating_sub(start)) as usize;
            if count <= known.len() {
                return Ok(None);
            }
            self.bytes.resize(count, 0);
            self.start = start;
            begin_at(source, start);
            source
                .read_at(&mut self.bytes, start)
                .inspect_err(|_| self.bytes.clear())?;
            size = image(&self.bytes);
        }
        self.last = size.map(|_| start);
        Ok(size.and_then(|size| start.checked_add(size)))
    }

    /// What there is of the file from this place on.
    pub fn known(&self, start: u64) -> &[u8] {
        let at = start.checked_sub(self.start).and_then(|at| usize::try_from(at).ok());
        at.and_then(|at| self.bytes.get(at..)).unwrap_or_default()
    }
}

/// The first 6 letters of a card as a number, which is quicker to compare than bytes. It goes through every card.
const fn first_six(card: &[u8]) -> u64 {
    match card.first_chunk() {
        Some(word) => u64::from_le_bytes(*word) & 0xffff_ffff_ffff,
        None => 0,
    }
}

/// The size of the HDU that begins with these bytes, if they have the whole header of an image extension, and nothing
/// in it is unusual.
fn image(bytes: &[u8]) -> Option<u64> {
    const PCOUNT: u64 = first_six(b"PCOUNT  ");
    const GCOUNT: u64 = first_six(b"GCOUNT  ");
    const HIERARCH: u64 = first_six(b"HIERARCH");
    let cards: &[Card] = bytes.as_chunks::<CARD>().0;
    let ends = |rest: &[u8]| {
        let first = rest.iter().find(|&&c| c != b' ');
        first.is_none_or(|&c| c == b'/')
    };
    let first = cards.first()?.strip_prefix(b"XTENSION= 'IMAGE   '")?;
    if !ends(first) {
        return None;
    }
    // A number that stands where the standard wants it.
    let number = |index: usize, name: &[u8]| {
        let card = cards.get(index)?;
        if &card[..8] != name || &card[8..10] != b"= " || !ends(&card[30..]) {
            return None;
        }
        let text = std::str::from_utf8(&card[10..30]).ok()?.trim_start_matches(' ');
        if text.starts_with('+') {
            return None;
        }
        text.parse::<i64>().ok()
    };
    let pixel = match number(1, b"BITPIX  ")? {
        8 => 1,
        16 => 2,
        32 | -32 => 4,
        64 | -64 => 8,
        _ => return None,
    };
    let axes = usize::try_from(number(2, b"NAXIS   ")?)
        .ok()
        .filter(|&axes| axes <= 9)?;
    let mut size = if axes == 0 { 0 } else { pixel };
    for axis in 0..axes {
        let mut name = *b"NAXIS1  ";
        name[5] += axis as u8;
        // With a first axis of 0, these can be random groups.
        let length = u64::try_from(number(3 + axis, &name)?)
            .ok()
            .filter(|&length| length > 0)?;
        size = length.checked_mul(size)?;
    }
    for (index, card) in cards.iter().enumerate().skip(3 + axes) {
        if card.starts_with(b"END     ") {
            let is_end = card.iter().skip(8).all(|&c| c == b' ');
            let header = (index * CARD) as u64 / BLOCK * BLOCK + BLOCK;
            return is_end
                .then(|| header.checked_add(size.checked_next_multiple_of(BLOCK)?))
                .flatten();
        }
        // This looks at all of them at once, which `all` would not do.
        let is_text = || card.iter().fold(true, |good, c| good & (b' '..=b'~').contains(c));
        // A name can also end at a blank, and whatever stands there before the value is unusual.
        let is_usual = match first_six(card) {
            PCOUNT => number(index, b"PCOUNT  ") == Some(0),
            GCOUNT => number(index, b"GCOUNT  ") == Some(1),
            // Both names can stand behind this word as well.
            HIERARCH => is_text() && !matches!(first_six(card[8..].trim_ascii_start()), PCOUNT | GCOUNT),
            _ => is_text() && !card.starts_with(b"END"),
        };
        if !is_usual {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: usize = super::BLOCK as usize;

    fn header(more: &[&str]) -> Vec<u8> {
        let usual = [
            "XTENSION= 'IMAGE   '           / an image",
            "BITPIX  =                  -32 / floats",
            "NAXIS   =                    2",
            "NAXIS1  =                   30",
            "NAXIS2  =                   25",
        ];
        let cards = usual.iter().chain(more).chain(&["END"]);
        let mut bytes: Vec<u8> = cards.flat_map(|card| format!("{card:80}").into_bytes()).collect();
        bytes.resize(bytes.len().next_multiple_of(BLOCK), b' ');
        bytes
    }

    #[test]
    fn usual_headers_say_how_long_they_are() {
        assert_eq!(image(&header(&[])), Some(3 * BLOCK as u64));
        assert_eq!(image(&header(&["COMMENT"; 40])), Some(4 * BLOCK as u64));
        assert_eq!(image(&header(&["COMMENT"; 40])[..BLOCK]), None);
        assert_eq!(image(&header(&["HIERARCH ESO COUNT = 2"])), Some(3 * BLOCK as u64));
        for more in [
            "HIERARCH GCOUNT = 2",
            "GCOUNT  =                    2",
            "PCOUNT  =                    8",
            "END  X",
            "A\n",
        ] {
            assert_eq!(image(&header(&[more])), None, "{more}");
        }
        for (from, to) in [
            ("IMAGE", "BINTA"),
            ("  25", "2 25"),
            ("  30", "   0"),
            ("NAXIS1", "NAXIS3"),
            ("-32", "-31"),
        ] {
            let text = String::from_utf8(header(&[])).unwrap().replacen(from, to, 1);
            assert_eq!(image(text.as_bytes()), None, "{to}");
        }
    }

    #[test]
    fn many_small_ones_take_few_reads() {
        struct Counted(Vec<u8>, std::sync::atomic::AtomicUsize);
        impl Source for Counted {
            fn size(&self) -> u64 {
                self.0.len() as u64
            }
            fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
                self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                out.copy_from_slice(&self.0[at as usize..][..out.len()]);
                Ok(())
            }
        }
        let mut one = header(&[]);
        one.resize(3 * BLOCK, 0);
        let source = Counted(one.repeat(100), Default::default());
        let (mut skim, mut start, mut count) = (Skim::default(), 0, 0);
        while start < source.size() {
            start = skim.next(&source, start).unwrap().unwrap();
            count += 1;
        }
        assert_eq!(count, 100);
        assert!(source.1.into_inner() < 20);
    }
}
