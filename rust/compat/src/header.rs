//! The cards of the current HDU: finding, reading, adding, changing and removing them.
//!
//! They are in memory, and every change goes to the file at once. The card END is not among them, because it is written
//! only when the HDU is left, like the blanks before the data.

use std::borrow::Cow;
use std::ops::Range;

use crate::cards::{self, Card};
use crate::errors::{Done, Fail, fail};
use crate::file::{File, Insert};
use crate::status;
use crate::structure::{CARD, DATA_UNDEFINED, RECORD};

#[derive(Default)]
pub struct Header {
    cards: Vec<Card>,
    /// One for each card, see [`key`].
    keys: Vec<u64>,
    /// The next card in line. Looking for a name starts here, and goes on at the first card (`nextkey` in CFITSIO).
    pub next: usize,
}

/// The name of a card. Most cards show it in their first characters, and nothing else of them has to be looked at.
pub fn name(card: &Card) -> &[u8] {
    match card[..9].iter().position(|c| matches!(c, b' ' | b'=' | 0)) {
        Some(end) if &card[..end] != b"HIERARCH" => &card[..end],
        _ => cards::name(cards::text(card)),
    }
}

/// A byte in each of eight, and the highest bit of each.
const EACH: u64 = u64::from_le_bytes([1; 8]);
const HIGHEST: u64 = EACH << 7;

/// The name of a card as a number, see [`short`]. It is None if the name has more than 8 characters, or could have.
#[inline]
pub fn short_name(card: &Card) -> Option<u64> {
    let (word, rest) = card.split_first_chunk().expect("a card has 80 characters");
    let word = u64::from_le_bytes(*word);
    // The highest bit of every byte that is `c`. A byte behind the first one can have it, too, if it is not.
    let is = |c: u8| {
        let same = word ^ (EACH * u64::from(c));
        same.wrapping_sub(EACH) & !same & HIGHEST
    };
    match is(b' ') | is(b'=') | is(0) {
        // Without what comes behind the name.
        ends if ends != 0 => Some(word & ((ends & ends.wrapping_neg()) >> 7).wrapping_sub(1)),
        _ => (matches!(rest[0], b' ' | b'=' | 0) && word != short(b"HIERARCH")).then_some(word),
    }
}

/// A name of up to 8 characters as a number.
pub const fn short(name: &[u8]) -> u64 {
    let (mut word, mut at) = ([0; 8], 0);
    while at < name.len() {
        word[at] = name[at];
        at += 1;
    }
    u64::from_le_bytes(word)
}

/// The same characters with capitals.
#[inline]
fn capitals(name: u64) -> u64 {
    // The highest bit of every byte that is `c` or more, but for those that are not ASCII.
    let is_from = |c: u8| (name & !HIGHEST) + EACH * u64::from((1 << 7) - c);
    let is_small = is_from(b'a') & !is_from(b'z' + 1) & !name & HIGHEST;
    name ^ (is_small >> 2)
}

/// A number for the name of a card. Equal names have the same one, no matter how they are written, so that finding a
/// card compares few names.
#[inline]
fn key_of(card: &Card) -> u64 {
    match short_name(card) {
        Some(name) => u64::from_ne_bytes(capitals(name).to_le_bytes()),
        None => key(name(card)),
    }
}

/// A number for a name of any length, in which the case of letters makes no difference.
fn key(name: &[u8]) -> u64 {
    name.chunks(8).fold(0, |key: u64, chunk| {
        let mut part = [0; 8];
        part[..chunk.len()].copy_from_slice(chunk);
        part.make_ascii_uppercase();
        key.wrapping_mul(31) ^ u64::from_ne_bytes(part)
    })
}

/// What [`Header::find`] looks for.
enum Wanted<'a> {
    Name(Cow<'a, [u8]>, u64),
    /// Any card that begins with HIERARCH.
    Hierarch,
    /// A name with `?`, `*` or `#`, and the length of the shortest name that can match.
    Pattern(Vec<u8>, usize),
}

impl<'a> Wanted<'a> {
    fn new(name: &'a [u8]) -> Wanted<'a> {
        // Nearly all names are like this, and mean nothing but themselves.
        let is_plain = |c| matches!(c, b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_');
        if (1..8).contains(&name.len()) && name.iter().copied().all(is_plain) {
            return Wanted::Name(name.into(), key(name));
        }
        let blanks = name.iter().take_while(|&&c| c == b' ').count();
        let name = &name[blanks..];
        let mut name = cards::without_blanks_at_end(&name[..name.len().min(74)]).to_ascii_uppercase();
        if name == b"HIERARCH" {
            return Wanted::Hierarch;
        }
        if let Some(rest) = name.strip_prefix(b"HIERARCH") {
            name = rest[rest.iter().take_while(|&&c| c == b' ').count()..].to_vec();
        }
        let has = |wildcard| name.contains(wildcard);
        if name.len() < 9 && (has(&b'?') || has(&b'*') || has(&b'#')) {
            // A star can stand for nothing, and there can be two of them.
            let shortest = if has(&b'*') && !has(&b'?') {
                name.len().saturating_sub(2)
            } else {
                name.len()
            };
            return Wanted::Pattern(name, shortest);
        }
        let key = key(&name);
        Wanted::Name(name.into(), key)
    }

    /// The first of these cards that is one.
    fn find(&self, header: &Header, mut within: Range<usize>) -> Option<usize> {
        match self {
            Wanted::Name(wanted, key) => loop {
                let more = header.keys[within.clone()].iter().position(|there| there == key)?;
                let index = within.start + more;
                if name(&header.cards[index]).eq_ignore_ascii_case(wanted) {
                    return Some(index);
                }
                within.start = index + 1;
            },
            Wanted::Hierarch => within.find(|&index| header.cards[index].starts_with(b"HIERARCH")),
            Wanted::Pattern(wanted, shortest) => within.find(|&index| {
                let name = name(&header.cards[index]);
                name.len() >= *shortest && matches(wanted, &name.to_ascii_uppercase(), true).0
            }),
        }
    }
}

impl Header {
    pub fn new(cards: Vec<Card>) -> Header {
        let keys = cards.iter().map(key_of).collect();
        Header { cards, keys, next: 0 }
    }

    pub fn cards(&self) -> &[Card] {
        &self.cards
    }

    /// Where the first card with this name is, from the card number `from` on. Cards are counted from 0. A name can
    /// have wildcards: `?` stands for a character, `*` for any number of them, and `#` for digits.
    pub fn find(&self, name: &[u8], from: usize) -> Option<usize> {
        let end = self.cards.len();
        Wanted::new(name).find(self, from.min(end)..end)
    }

    /// The same for a name without HIERARCH and without wildcards, so that `A*` is only itself.
    pub fn find_itself(&self, name: &[u8], from: usize) -> Option<usize> {
        let end = self.cards.len();
        Wanted::Name(name.into(), key(name)).find(self, from.min(end)..end)
    }

    /// Find the next card with this name, as `ffgkey` does: from the next card in line to the end, and then from the
    /// first one on, unless there are wildcards. The one behind it is then the next in line.
    pub fn search(&mut self, name: &[u8]) -> Done<usize> {
        let wanted = Wanted::new(name);
        let (next, end) = (self.next.min(self.cards.len()), self.cards.len());
        let mut found = wanted.find(self, next..end);
        if found.is_none() {
            if let Wanted::Pattern(..) = wanted {
                self.next = end;
            } else {
                found = wanted.find(self, 0..next);
            }
        }
        let Some(found) = found else {
            // The search has read all cards up to this place, and it cannot be behind all of them any more.
            self.next = self.next.min(end + 1);
            return Err(Fail(status::KEY_NO_EXIST));
        };
        self.next = found + 1;
        Ok(found)
    }

    /// The value of the next card with this name, as it is written.
    pub fn value(&mut self, name: &[u8]) -> Done<Vec<u8>> {
        let found = self.search(name)?;
        Ok(cards::parse(cards::text(&self.cards[found]))?.0)
    }

    pub fn integer(&mut self, name: &[u8]) -> Done<i64> {
        cards::integer(&self.value(name)?)
    }

    pub fn real(&mut self, name: &[u8]) -> Done<f64> {
        cards::real(&self.value(name)?)
    }
}

impl File {
    /// The cards of the current HDU, without END and the blank ones before it.
    pub fn cards(&self) -> &[Card] {
        self.header.cards()
    }

    /// See [`Header::find`].
    pub fn find(&self, name: impl AsRef<[u8]>, from: usize) -> Option<usize> {
        self.header.find(name.as_ref(), from)
    }

    /// See [`Header::find_itself`].
    pub fn find_itself(&self, name: impl AsRef<[u8]>, from: usize) -> Option<usize> {
        self.header.find_itself(name.as_ref(), from)
    }

    /// The text of the card number `number`, counted from 1 (`ffgrec`). The one behind it is the next in line. Up to
    /// the card END, there may be blank ones that do not belong to [`File::cards`].
    pub fn record(&mut self, number: usize) -> Done<Vec<u8>> {
        self.header.next = number.saturating_sub(1);
        let at = self
            .start()
            .saturating_add((self.header.next as i64).saturating_mul(CARD));
        if number == 0 {
            return Ok(Vec::new());
        } else if at > self.layout.headend.max(self.layout.datastart - RECORD) {
            return fail(
                status::KEY_OUT_BOUNDS,
                format!("Cannot get keyword number {number}.  It does not exist."),
            );
        }
        let card = match self.cards().get(self.header.next) {
            Some(card) => *card,
            None => {
                let mut card = [0; CARD as usize];
                self.read_at(at as u64, &mut card)?;
                card
            }
        };
        self.header.next += 1;
        Ok(cards::text(&card).to_vec())
    }

    /// Add a card behind the last one (`ffprec`). It can be shorter than 80 bytes.
    pub fn append(&mut self, text: &[u8]) -> Done {
        self.make_room()?;
        self.insert(self.cards().len(), &cards::legal(text)?)
    }

    /// Add a card of another file, whatever name it has.
    pub fn append_known(&mut self, card: &Card) -> Done {
        self.make_room()?;
        self.insert(self.cards().len(), &cards::known(cards::text(card)))
    }

    /// The header needs one more block when there is room for nothing but the card END.
    fn make_room(&mut self) -> Done {
        self.check_header(self.layout.headend + CARD)?;
        if self.layout.datastart != DATA_UNDEFINED && self.layout.datastart - self.layout.headend <= CARD {
            self.insert_blocks(1, Insert::Header)?;
        }
        Ok(())
    }

    /// Insert a card before the card number `at`, counted from 0. The next one in line does not change.
    pub fn insert(&mut self, at: usize, card: &Card) -> Done {
        self.make_room()?;
        let at = at.min(self.cards().len());
        let start = self.start() + at as i64 * CARD;
        if at == self.cards().len() {
            self.put(start as u64, card)?;
        } else {
            let moved = [&[*card], &self.cards()[at..]].concat();
            self.put(start as u64, moved.as_flattened())?;
        }
        self.header.cards.insert(at, *card);
        self.header.keys.insert(at, key_of(card));
        self.layout.headend += CARD;
        Ok(())
    }

    /// Write another card in the place of the one with the number `at`, counted from 0.
    pub fn replace(&mut self, at: usize, card: &Card) -> Done {
        if at >= self.cards().len() {
            return Err(Fail(status::KEY_OUT_BOUNDS));
        }
        self.put((self.start() + at as i64 * CARD) as u64, card)?;
        self.header.cards[at] = *card;
        self.header.keys[at] = key_of(card);
        Ok(())
    }

    /// Remove the card number `at`, counted from 0 (`ffdrec`). The one behind it is the next in line.
    pub fn remove(&mut self, at: usize) -> Done {
        self.header.next = at;
        if at >= self.cards().len() {
            let message = format!("Cannot delete keyword number {}.  It does not exist.", at + 1);
            return fail(status::KEY_OUT_BOUNDS, message);
        }
        let start = self.start() + at as i64 * CARD;
        let moved = [&self.cards()[at + 1..], &[[b' '; CARD as usize]]].concat();
        self.put(start as u64, moved.as_flattened())?;
        self.header.cards.remove(at);
        self.header.keys.remove(at);
        self.layout.headend -= CARD;
        Ok(())
    }

    /// Take cards from the file that were changed there without the functions here.
    pub(crate) fn refresh_cards(&mut self, at: u64, length: usize) -> Done {
        let start = self.start() as u64;
        let first = at.saturating_sub(start) / CARD as u64;
        let end = (at + length as u64)
            .saturating_sub(start)
            .div_ceil(CARD as u64)
            .min(self.cards().len() as u64);
        for index in first as usize..end as usize {
            let mut card = [0; CARD as usize];
            self.read_at(start + index as u64 * CARD as u64, &mut card)?;
            self.header.cards[index] = card;
            self.header.keys[index] = key_of(&card);
        }
        Ok(())
    }
}

/// Whether a name matches a template, and whether it does so without wildcards (`ffcmps`): `?` stands for a character,
/// `*` for any number of them, and `#` for digits. All of them stand for themselves as well.
pub fn matches(template: &[u8], name: &[u8], sees_case: bool) -> (bool, bool) {
    let tidy = |text: &[u8]| {
        let text = cards::without_blanks_at_end(&text[..text.len().min(70)]);
        if sees_case {
            text.to_vec()
        } else {
            text.to_ascii_uppercase()
        }
    };
    let (template, name) = (tidy(template), tidy(name));
    if template == name {
        return (true, true);
    }
    let (mut t, mut n) = (0, 0);
    // The last star, and where in the name it was tried.
    let mut star = None;
    let is_match = loop {
        let (wanted, there) = (template.get(t), name.get(n));
        match (wanted, there) {
            (None, None) => break true,
            (Some(b'*'), None) => break t + 1 == template.len(),
            (Some(_), None) => break false,
            (Some(a), Some(b)) if a == b || *a == b'?' => {
                // The last star has met one in the name. It moves on with it, or this would never end, as in CFITSIO.
                if star.is_some_and(|(at, _)| at == t) {
                    star = Some((t, n));
                }
                t += 1;
                n += 1;
                continue;
            }
            (Some(b'#'), Some(b'0'..=b'9')) => {
                t += 1;
                n += name[n..].iter().take_while(|c| c.is_ascii_digit()).count();
                continue;
            }
            (Some(b'*'), Some(_)) => {
                star = Some((t, n));
                t += 1;
                match template.get(t) {
                    None | Some(b' ') => break true,
                    Some(next) => match name[n..].iter().position(|c| c == next) {
                        Some(more) => {
                            t += 1;
                            n += more + 1;
                        }
                        None => break false,
                    },
                }
                continue;
            }
            _ => {}
        }
        // That was a blind alley, unless the last star can stand for one character more.
        match star {
            Some((at, from)) => (t, n) = (at, from + 1),
            None => break false,
        }
    };
    (is_match, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The short way to the name of a card finds the same as the long one, for all texts of a few characters.
    #[test]
    fn names_are_found_quickly() {
        let parts: [&[u8]; 8] = [b" ", b"=", b"\0", b"A", b"NAXIS1", b"HIERARCH", b"/", b"LONGER_THAN_8"];
        for number in 0..8usize.pow(5) {
            let text: Vec<u8> = (0..5).flat_map(|i| parts[number >> (3 * i) & 7]).copied().collect();
            let mut card = [b' '; 80];
            card[..text.len()].copy_from_slice(&text);
            let name = name(&card);
            assert_eq!(name, cards::name(cards::text(&card)));
            assert!(short_name(&card).is_none_or(|found| name.len() <= 8 && found == short(name)));
            assert!(short_name(&card).is_some() || name.len() > 8 || card.starts_with(b"HIERARCH"));
            assert_eq!(key_of(&card), key(name));
        }
        for c in 0..=255_u8 {
            for text in [[c; 8], [b'a', c, b'Z', b'z', c, 0xff, b'5', c]] {
                let expected = text.map(|c| c.to_ascii_uppercase());
                assert_eq!(capitals(u64::from_le_bytes(text)).to_le_bytes(), expected);
            }
        }
    }
}
