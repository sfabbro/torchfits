//! Just enough of the FITS standard 4.0 to find images and binary tables: headers, the sizes of HDUs, and columns.
//!
//! Every number comes from the file, so each one is checked before it is used as a size or a position.

use std::collections::HashMap;
use std::ops::{Deref, RangeInclusive};

use bolide_pack::wide::{Work, with_widest_vectors};

use crate::disk::{Disk, Piece};
use crate::numbers::Kind;
use crate::{Result, file_error};

const BLOCK: u64 = 2880;
pub(crate) const CARD: usize = 80;
pub(crate) type Card = [u8; CARD];
const CARDS: usize = BLOCK as usize / CARD;
/// The highest number that a keyword such as NAXIS or TFIELDS can have.
const MOST: u64 = 999;
/// The search for END gives up after so many cards. A damaged file can have none, and any size.
const MOST_CARDS: usize = 1 << 20;
/// Stands for a value that nobody can read.
const UNKNOWN: &str = "?";
/// A header begins with room for the names of so many blocks.
const FIRST_BLOCKS: usize = 16;
/// So many names are compared in one go.
const TOGETHER: usize = 32;

pub struct Header {
    /// The header as it is in the file, and maybe what follows it there.
    bytes: Piece,
    /// The names of the cards before END, see [`name_of`]. Few of the cards are ever looked at, and that is quicker
    /// when their names lie side by side.
    names: Vec<u64>,
    /// Bytes in the file.
    pub size: u64,
    /// Whether this is the header of a table, as its first card says. CFITSIO takes all other extensions for images.
    pub is_table: bool,
}

impl Header {
    pub fn read(disk: &Disk, start: u64) -> Result<Header> {
        let first = if start == 0 { b"SIMPLE  " } else { b"XTENSION" };
        let (mut names, mut size) = (Vec::new(), 0);
        let check_start = |bytes: &[u8]| match bytes.starts_with(first) {
            true => Ok(()),
            false => Err(file_error!("there is no FITS header at byte {start}")),
        };
        // What is shorter than any header still shows that it is none, such as the message of a server.
        if (1..BLOCK).contains(&disk.size.saturating_sub(start)) {
            check_start(&disk.read(start..disk.size)?)?;
        }
        loop {
            let bytes = disk.read(start..start + size + BLOCK)?.with_the_rest();
            if size == 0 {
                check_start(&bytes)?;
            }
            let (blocks, _) = bytes[size as usize..].as_chunks::<{ BLOCK as usize }>();
            names.reserve(blocks.len().min(FIRST_BLOCKS) * CARDS);
            for block in blocks {
                size += BLOCK;
                let mut all = [0; CARDS];
                let (cards, _) = block.as_chunks();
                let end = with_widest_vectors(Names { cards, names: &mut all });
                names.extend_from_slice(&all[..end.unwrap_or(CARDS)]);
                if end.is_some() {
                    let is_table = is_table(bytes.first_chunk().expect("a block has more than one card"));
                    let header = Header {
                        bytes,
                        names,
                        size,
                        is_table,
                    };
                    header.check()?;
                    return Ok(header);
                }
                if names.len() >= MOST_CARDS {
                    return Err(file_error!("the header at byte {start} has no END"));
                }
            }
        }
    }

    /// The cards before END.
    pub(crate) fn cards(&self) -> &[Card] {
        &self.bytes.as_chunks().0[..self.names.len()]
    }

    /// Every header begins with the same keywords. Like CFITSIO, this refuses the ones where a keyword is missing or
    /// elsewhere, or where its number is no plain integer. A card without a number says 0.
    fn check(&self) -> Result<()> {
        let first = |name| self.cards().first().and_then(|card| value(card, name));
        let is_simple = first("SIMPLE").is_some_and(|value| value.starts_with(['T', 'F']));
        if !is_simple && first("XTENSION").is_none_or(|value| value.is_empty() || value == UNKNOWN) {
            return Err(file_error!("the first card of a header has no value"));
        }
        let expect = |place: usize, name: &str, allowed: RangeInclusive<i64>| {
            let value = self.cards().get(place).and_then(|card| value(card, name));
            let number = value.and_then(|value| if value.is_empty() { Some(0) } else { whole(value) });
            let number = number.filter(|number| allowed.contains(number));
            number.ok_or_else(|| file_error!("card {} should be {name} with a number that fits", place + 1))
        };
        let is_table = self.is_table;
        let bitpix = expect(1, "BITPIX", if is_table { 8..=8 } else { -64..=64 })?;
        // As for CFITSIO, nothing follows an image whose type nobody knows, also if it has no pixels.
        Kind::of_bitpix(bitpix, "BITPIX")?;
        let axes = expect(2, "NAXIS", if is_table { 2..=2 } else { 0..=MOST as i64 })? as usize;
        for axis in 1..=axes {
            expect(2 + axis, &Numbered::new("NAXIS", axis), 0..=i64::MAX)?;
        }
        if is_table {
            expect(5, "PCOUNT", 0..=i64::MAX)?;
            expect(6, "GCOUNT", 1..=1)?;
            expect(7, "TFIELDS", 0..=MOST as i64)?;
        }
        Ok(())
    }

    /// What is on the cards with this keyword, in the order of the file: numbers and words without the comment, and
    /// text with its quotes. A card without a value is empty.
    pub fn values(&self, name: &str) -> impl Iterator<Item = &str> {
        let (wanted, mut from) = (first_bytes(name.as_bytes()), 0);
        let cards = std::iter::from_fn(move || {
            let names = &self.names[from..];
            let place = from + with_widest_vectors(Search { names, wanted })?;
            from = place + 1;
            Some(&self.cards()[place])
        });
        cards.filter_map(move |card| value(card, name))
    }

    /// Whether the first card with this name says so. CFITSIO looks only at the first letter.
    pub fn is_true(&self, name: &str) -> bool {
        self.values(name).next().is_some_and(|value| value.starts_with('T'))
    }

    /// Whether this is an image, maybe without any pixels. A compressed one is a table that says so. As for CFITSIO,
    /// one of the cards with this name is enough.
    pub fn is_image(&self) -> bool {
        !self.is_table || self.values("ZIMAGE").any(|value| value.starts_with('T'))
    }

    /// The value of a keyword as text, or None when it is absent or empty. When it is there twice, the first one
    /// counts.
    pub fn text(&self, name: &str) -> Option<&str> {
        let value = self.values(name).next()?;
        Some(unquoted(value).trim()).filter(|text| !text.is_empty())
    }

    /// The text of EXTNAME or HDUNAME, or None when it is absent or empty. The first card counts, and it can have the
    /// keyword in small letters, as for CFITSIO. Blanks at the end of the text do not matter, but those at its
    /// beginning do.
    pub(crate) fn title(&self, name: &str) -> Option<String> {
        let value = self.value_of_any_case(name)?;
        // A quote in a text is there twice.
        let is_quoted = value.starts_with('\'');
        let text = if is_quoted {
            unquoted(value).replace("''", "'")
        } else {
            value.into()
        };
        let text = text.trim_end_matches(' ');
        (!text.is_empty()).then(|| text.to_owned())
    }

    /// EXTVER, whatever it is written as: `2`, `'2'`, or `2.0`. As for CFITSIO, T is 1, and digits behind the point do
    /// not count. None when there is no such card, or no number on it.
    pub(crate) fn version(&self) -> Option<i64> {
        const LIMIT: f64 = -(i64::MIN as f64);
        let value = self.value_of_any_case("EXTVER")?;
        let loose = || loose_number(value).filter(|number| number.abs() < LIMIT);
        whole(value).or_else(|| loose().map(|number| number as i64))
    }

    /// What is on the first card with this name of up to 8 letters, which can be small ones there.
    fn value_of_any_case(&self, name: &str) -> Option<&str> {
        // The bit in which small letters differ from others.
        const SMALL: u64 = u64::from_le_bytes([b' '; 8]);
        let wanted = first_bytes(name.as_bytes()) | SMALL;
        let place = self.names.iter().position(|there| there | SMALL == wanted)?;
        let card = &self.cards()[place];
        value(card, std::str::from_utf8(&card[..name.len()]).ok()?)
    }

    /// The first number with this name, as CFITSIO reads it for compressed images. None when there is no such card, or
    /// nothing that it can read.
    pub fn first_number(&self, name: &str) -> Option<f64> {
        self.values(name).next().and_then(loose_number)
    }

    /// The first integer with this name. Neither a decimal point nor quotes are allowed.
    pub fn first_integer(&self, name: &str) -> Option<i64> {
        whole(self.values(name).next()?)
    }

    pub fn integer(&self, name: &str) -> Result<Option<i64>> {
        let Some(text) = self.text(name) else { return Ok(None) };
        integer(name, text).map(Some)
    }

    /// An integer that cannot be negative, and that must be there when it has no default.
    pub fn size(&self, name: &str, default: Option<u64>) -> Result<u64> {
        match self.integer(name)? {
            Some(number) => number.try_into().map_err(|_| file_error!("{name} is negative")),
            None => default.ok_or_else(|| file_error!("{name} is missing")),
        }
    }

    /// PCOUNT or GCOUNT. When the header of an image has one of them twice, the last one counts, but all of them have
    /// to be integers. An empty one is 0.
    pub fn count(&self, name: &str, default: i64) -> Result<i64> {
        let read = |count: &str| match count {
            "" => Ok(0),
            _ => whole(count).ok_or_else(|| file_error!("{name} = {count} is not a count")),
        };
        // Those of a table have their places.
        let counts = self.values(name).take(if self.is_table { 1 } else { usize::MAX });
        counts.map(read).try_fold(default, |_, count| count)
    }

    /// Where the next header starts, if this one does at `start`.
    pub fn next(&self, disk: &Disk, start: u64) -> Result<u64> {
        let [end, other] = self.data_sizes()?.map(|size| (start + self.size).saturating_add(size));
        let is_there = end == other || end >= disk.size || disk.read(end..end + 8)?.starts_with(b"XTENSION");
        Ok(if is_there { end } else { other })
    }

    /// Bytes from the end of this header to the start of the next one.
    ///
    /// THEAP can leave a gap between the rows of a table and its heap. The FITS standard counts it in PCOUNT, but
    /// CFITSIO does not, also when it packs a table that has a THEAP. The second number is for such a table.
    fn data_sizes(&self) -> Result<[u64; 2]> {
        let axes = self.size("NAXIS", Some(0))?.min(MOST);
        let mut size = Some(i64::from(axes > 0));
        for axis in 1..=axes {
            let length = self.size(&Numbered::new("NAXIS", axis as usize), Some(0))?;
            // Random groups say with a first axis of 0 what they are. It does not count.
            if axis > 1 || length > 0 || !self.is_true("GROUPS") {
                size = size.and_then(|size| size.checked_mul(length.try_into().ok()?));
            }
        }
        let (parameters, groups) = (self.count("PCOUNT", 0)?, self.count("GCOUNT", 1)?);
        let bytes = self.integer("BITPIX")?.unwrap_or(8).abs() / 8;
        let whole = |gap: i64| {
            let all = size?.checked_add(parameters)?.checked_add(gap)?;
            // As for CFITSIO, nothing is there a negative number of times.
            let bytes = all.checked_mul(groups)?.checked_mul(bytes)?.max(0) as u64;
            bytes.checked_next_multiple_of(BLOCK)
        };
        let usual = whole(0).ok_or_else(|| file_error!("an HDU claims to be larger than any file"))?;
        let heap = if self.is_table {
            self.first_integer("THEAP")
        } else {
            None
        };
        let gap = heap
            .zip(size)
            .map_or(0, |(heap, rows)| heap.saturating_sub(rows).max(0));
        Ok([usual, whole(gap).unwrap_or(usual)])
    }

    /// The columns of a binary table by their names, in capitals.
    pub fn columns(&self) -> Result<HashMap<String, Column>> {
        let (mut columns, mut start) = (HashMap::new(), 0_usize);
        for i in 1..=self.size("TFIELDS", None)?.min(MOST) as usize {
            let form = self.text(&Numbered::new("TFORM", i)).unwrap_or_default();
            let (count, rest) = form.split_at(form.find(|c: char| !c.is_ascii_digit()).unwrap_or(form.len()));
            let kind = *rest.as_bytes().first().unwrap_or(&b' ');
            let width = match kind {
                b'X' | b'L' | b'B' | b'A' => 1,
                b'I' => 2,
                b'J' | b'E' => 4,
                b'K' | b'D' | b'C' | b'P' => 8,
                b'M' | b'Q' => 16,
                _ => return Err(file_error!("TFORM{i} = {form:?} is not a type")),
            };
            let count = if count.is_empty() { Some(1) } else { count.parse().ok() };
            let count = count.map(|count: usize| if kind == b'X' { count.div_ceil(8) } else { count });
            if let Some(name) = self.text(&Numbered::new("TTYPE", i)) {
                let elements = match rest.as_bytes().get(1) {
                    Some(b'B') => Some(Kind::U8),
                    Some(b'I') => Some(Kind::I16),
                    Some(b'J') => Some(Kind::I32),
                    Some(b'K') => Some(Kind::I64),
                    Some(b'E') => Some(Kind::F32),
                    Some(b'D') => Some(Kind::F64),
                    _ => None,
                };
                columns.insert(name.to_uppercase(), Column { start, kind, elements });
            }
            let end = count.and_then(|count| count.checked_mul(width)?.checked_add(start));
            start = end.ok_or_else(|| file_error!("TFORM{i} = {form:?} is too long"))?;
        }
        Ok(columns)
    }
}

/// The integer that is on the card with this name.
pub(crate) fn integer(name: &str, text: &str) -> Result<i64> {
    // Some writers put a decimal point behind whole numbers.
    let whole = |number: &f64| number.fract() == 0.0;
    let number = text.parse().ok();
    let number = number.or_else(|| text.parse().ok().filter(whole).map(|number| number as i64));
    number.ok_or_else(|| file_error!("{name} should be an integer, but it is {text:?}"))
}

/// Whether the first card of a header says that this is one of a table. The name can be without quotes, but a quote
/// only at its end belongs to the name.
fn is_table(card: &Card) -> bool {
    let name = unquoted(value(card, "XTENSION").unwrap_or_default());
    ["BINTABLE", "TABLE", "A3DTABLE", "3DTABLE"].contains(&name.trim_matches(' '))
}

/// Text without the quotes around it. Its end can be missing.
pub(crate) fn unquoted(value: &str) -> &str {
    let text = value.strip_prefix('\'');
    text.map_or(value, |text| text.strip_suffix('\'').unwrap_or(text))
}

/// The first 8 bytes as a number. There can be fewer, and it has zeros for the others.
fn first_bytes(bytes: &[u8]) -> u64 {
    let mut first = [0; 8];
    let n = bytes.len().min(8);
    first[..n].copy_from_slice(&bytes[..n]);
    u64::from_le_bytes(first)
}

/// The same for the name of a card that begins with this word. It ends before a blank or a `=`.
#[inline(always)]
fn name_of(word: u64) -> u64 {
    const EACH: u64 = u64::from_le_bytes([1; 8]);
    // The highest bit of the first byte that is `c`. One behind it can have that bit as well, even if it is not.
    let is = |c: u8| {
        let same = word ^ (EACH * u64::from(c));
        same.wrapping_sub(EACH) & !same & (EACH << 7)
    };
    let ends = is(b' ') | is(b'=');
    // All bits below that one, or all of them if there is none.
    word & ((ends & ends.wrapping_neg()) >> 7).wrapping_sub(1)
}

/// Take the names of the cards in a block, see [`name_of`], and find out which one is END.
struct Names<'a> {
    cards: &'a [Card],
    names: &'a mut [u64; CARDS],
}

impl Work for Names<'_> {
    type Result = Option<usize>;

    #[inline(always)]
    fn run(self) -> Option<usize> {
        // As for CFITSIO, whatever else is on that card.
        const END: u64 = u64::from_le_bytes(*b"END\0\0\0\0\0");
        let mut words = [0; CARDS];
        for (word, card) in words.iter_mut().zip(self.cards) {
            *word = u64::from_le_bytes(*card.first_chunk().expect("a card has 80 characters"));
        }
        for (name, word) in self.names.iter_mut().zip(words) {
            *name = name_of(word);
        }
        let (names, wanted) = (&*self.names, END);
        Search { names, wanted }.run()
    }
}

/// Find the first of these names that is like another one.
struct Search<'a> {
    names: &'a [u64],
    wanted: u64,
}

impl Work for Search<'_> {
    type Result = Option<usize>;

    #[inline(always)]
    fn run(self) -> Option<usize> {
        let is_it = |name: &u64| *name == self.wanted;
        let has_it = |names: &[u64]| names.iter().fold(false, |has, name| has | is_it(name));
        let start = self.names.chunks(TOGETHER).position(has_it)? * TOGETHER;
        Some(start + self.names[start..].iter().position(is_it)?)
    }
}

/// A keyword with a number below 1000 behind it, such as NAXIS1.
pub struct Numbered {
    text: [u8; 16],
    length: usize,
}

impl Numbered {
    pub fn new(word: &str, number: usize) -> Numbered {
        let digits = [number / 100 % 10, number / 10 % 10, number % 10].map(|digit| b'0' + digit as u8);
        let digits = &digits[usize::from(number < 100) + usize::from(number < 10)..];
        let (mut text, length) = ([0; 16], word.len() + digits.len());
        text[..word.len()].copy_from_slice(word.as_bytes());
        text[word.len()..length].copy_from_slice(digits);
        Numbered { text, length }
    }
}

impl Deref for Numbered {
    type Target = str;

    fn deref(&self) -> &str {
        std::str::from_utf8(&self.text[..self.length]).expect("it was made of text")
    }
}

/// What a card with this name says: a number or a word without the comment, or text with its quotes. None when the card
/// has another name. A `=` belongs into the ninth column, but if none is there, this takes the first one like CFITSIO,
/// wherever it is. And like there, a card ends at a zero byte.
pub(crate) fn value<'a>(card: &'a Card, name: &str) -> Option<&'a str> {
    let text = card.split(|&byte| byte == 0).next().unwrap_or_default();
    let rest = text.strip_prefix(name.as_bytes())?;
    if !matches!(rest.first(), Some(b' ' | b'=') | None) {
        return None;
    }
    let equals = match text.get(8..) {
        None | Some([]) => None,
        Some([b'=', b' ', ..]) => Some(8),
        Some(_) => text.iter().position(|&byte| byte == b'='),
    };
    let field = equals.map_or(&[][..], |equals| &text[equals + 1..]);
    let field = &field[field.iter().take_while(|&&byte| byte == b' ').count()..];
    let end = match field.first() {
        Some(b'\'') => end_of_text(field),
        // A complex number, whose end has to be there.
        Some(b'(') => match field.iter().position(|&byte| byte == b')') {
            Some(end) => Some(end + 1),
            None => return Some(UNKNOWN),
        },
        _ => field.iter().position(|byte| b" /".contains(byte)),
    };
    // A value holds nothing but ASCII. Whatever this is instead, it is none that anybody knows.
    Some(std::str::from_utf8(&field[..end.unwrap_or(field.len())]).unwrap_or(UNKNOWN))
}

/// Where a text ends that this field begins with: behind the next quote, unless that is one of two, which stand for one
/// in the text.
fn end_of_text(field: &[u8]) -> Option<usize> {
    let mut end = 1;
    loop {
        end += field[end..].iter().position(|&byte| byte == b'\'')? + 1;
        if field.get(end) != Some(&b'\'') {
            return Some(end);
        }
        end += 1;
    }
}

/// An integer of a card. As in C, there can be tabs and the like in front of it.
fn whole(value: &str) -> Option<i64> {
    value
        .trim_start_matches(|c| matches!(c, ' ' | '\t'..='\r'))
        .parse()
        .ok()
}

/// A number on a card of a compressed image, as CFITSIO reads it: `T` is 1, `F` is 0, and text can hold a number.
pub fn loose_number(value: &str) -> Option<f64> {
    match value.as_bytes().first()? {
        b'T' => Some(1.0),
        b'F' => Some(0.0),
        _ => number(value.trim_matches('\'').trim()),
    }
}

/// A number on a card of a plain image, which can have a D before its exponent. Nothing at all counts as 0, as in C.
pub fn number(text: &str) -> Option<f64> {
    if text.is_empty() {
        return Some(0.0);
    }
    text.replacen('D', "E", 1)
        .parse()
        .ok()
        .filter(|number: &f64| number.is_finite())
}

/// A column of a binary table: its first byte in a row, and the letter of its type.
#[derive(Clone, Copy, Debug)]
pub struct Column {
    start: usize,
    kind: u8,
    /// What its arrays hold, when it has arrays of numbers in the heap.
    pub elements: Option<Kind>,
}

impl Column {
    /// The number in a row, or None when the column does not hold numbers.
    pub fn number(&self, row: &[u8]) -> Option<f64> {
        let bytes = row.get(self.start..)?;
        Some(match self.kind {
            b'B' => f64::from(*bytes.first()?),
            b'I' => f64::from(i16::from_be_bytes(*bytes.first_chunk()?)),
            b'J' => f64::from(i32::from_be_bytes(*bytes.first_chunk()?)),
            b'K' => i64::from_be_bytes(*bytes.first_chunk()?) as f64,
            b'E' => f64::from(f32::from_be_bytes(*bytes.first_chunk()?)),
            b'D' => f64::from_be_bytes(*bytes.first_chunk()?),
            _ => return None,
        })
    }

    /// Bytes for each element of its arrays.
    pub fn size_of_elements(&self) -> u64 {
        self.elements.map_or(1, Kind::size) as u64
    }

    /// The number of elements of an array in the heap and its first byte there, or None when the column does not hold
    /// arrays.
    pub fn descriptor(&self, row: &[u8]) -> Option<(u64, u64)> {
        let bytes = row.get(self.start..)?;
        let narrow = |at: usize| Some(u64::from(u32::from_be_bytes(*bytes.get(at..)?.first_chunk()?)));
        let wide = |at: usize| Some(u64::from_be_bytes(*bytes.get(at..)?.first_chunk()?));
        match self.kind {
            b'P' => Some((narrow(0)?, narrow(4)?)),
            b'Q' => Some((wide(0)?, wide(8)?)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    /// A file in memory with these cards and END.
    fn disk(cards: &[String]) -> Disk {
        let cards = cards.iter().map(String::as_str).chain(["END"]);
        let mut bytes: Vec<u8> = cards.flat_map(|card| format!("{card:80}").into_bytes()).collect();
        bytes.resize(bytes.len().next_multiple_of(BLOCK as usize), b' ');
        Disk::from_memory(Arc::new(bytes))
    }

    #[test]
    fn a_name_is_found_whatever_its_length() {
        let start = "SIMPLE  = T|BITPIX  = 8|NAXIS   = 0";
        let some =
            "A       = 1|AB      = 2|NAXIS   = 3|NAXIS1= 4|NAXIS12 = 5|ABCDEFGH= 6|ABCDEFGI= 7|A       = 8|NAXIS||=";
        // The names are in all places of a group, and the last header does not come with a single read.
        for count in [0, 1, 7, 31, 32, 300, 2000] {
            let others = (0..count).map(|i| format!("OTHER{:<3}= {i}", i % 1000));
            let mut cards: Vec<String> = start.split('|').map(str::to_owned).collect();
            cards.extend(some.split('|').map(str::to_owned));
            cards.extend(others.clone());
            cards.extend(some.split('|').map(|card| format!("{card}9")));
            cards.extend(others);
            let header = Header::read(&disk(&cards), 0).unwrap();
            assert_eq!(header.cards().len(), cards.len());
            assert_eq!(
                header.size,
                ((cards.len() + 1) * CARD).next_multiple_of(BLOCK as usize) as u64
            );
            let values = |name| header.values(name).collect::<Vec<_>>();
            assert_eq!(values("A"), ["1", "8", "19", "89"]);
            assert_eq!(values("NAXIS1"), ["4", "49"]);
            for name in "A AB ABC NAXIS NAXIS1 NAXIS12 NAXIS123 ABCDEFG ABCDEFGH ABCDEFGI ABCDEFGHI OTHER7 B".split(' ')
            {
                let all: Vec<_> = header.cards().iter().filter_map(|card| value(card, name)).collect();
                assert_eq!(values(name), all, "{name}");
            }
        }
    }

    #[test]
    fn a_keyword_has_its_number() {
        for number in [1, 9, 10, 99, 100, 101, 999] {
            assert_eq!(*Numbered::new("ZNAXIS", number), format!("ZNAXIS{number}"));
        }
    }

    /// What a header with these cards says about the bytes behind it.
    fn data_size(cards: &str) -> Result<u64> {
        let cards: Vec<String> = cards.split('|').map(str::to_owned).collect();
        Ok(Header::read(&disk(&cards), 0)?.data_sizes()?[0])
    }

    #[test]
    fn an_image_has_a_type_that_exists() {
        for (bitpix, is_right) in [
            (8, true),
            (-64, true),
            (0, false),
            (-8, false),
            (24, false),
            (64, true),
            (65, false),
        ] {
            // Also if it has no pixels.
            for axes in ["0", "1|NAXIS1  = 10"] {
                let size = data_size(&format!("SIMPLE  = T|BITPIX  = {bitpix}|NAXIS   = {axes}"));
                assert_eq!(size.is_ok(), is_right, "{bitpix}: {size:?}");
            }
        }
    }

    #[test]
    fn a_card_ends_at_a_zero_byte() {
        let card = |text: &str| <[u8; CARD]>::try_from(format!("{text:80}").as_bytes()).unwrap();
        for (text, expected) in [
            ("NAXIS   = 2\x001 / axes", Some("2")),
            ("NAXIS   = \x00 21", Some("")),
            ("NAXIS\x00  = 2", Some("")),
            ("NAXIS 'a\x00' = 2", Some("")),
            ("NAXIS   = 'two\x00three'", Some("'two")),
            ("NAXIS   = 'two'\x00", Some("'two'")),
            ("NAXIS   = 'two''s' / one", Some("'two''s'")),
            ("NAXIS   = '''' / one", Some("''''")),
            ("NAXIS   = 'two''\x00", Some("'two''")),
            ("NAXI\x00   = 2", None),
            ("NAXIS  == 2", Some("2")),
            ("NAXIS =3= 2", Some("2")),
            // CFITSIO looks for nothing on a card without a ninth character.
            ("NAXIS=2\x00", Some("")),
            ("NAXIS=2  \x00", Some("2")),
        ] {
            assert_eq!(value(&card(text), "NAXIS"), expected, "{text:?}");
        }
        // Then there is no number, which is 0 for CFITSIO.
        assert_eq!(data_size("SIMPLE  = T|BITPIX  = 8|NAXIS   = \x002|NAXIS1  = 9"), Ok(0));
        assert_eq!(
            data_size("SIMPLE  = T|BITPIX  = 8|NAXIS   = 1|NAXIS1  = 9\x009"),
            Ok(BLOCK)
        );
        assert!(data_size("SIMPLE  = T|BITPIX  = \x008|NAXIS   = 0").is_err());
        assert!(data_size("SIMPLE  = T|BITPIX\0X= 8|NAXIS   = 0|BITPIX  = 8").is_err());
    }

    #[test]
    fn a_value_begins_behind_blanks() {
        let sized = |simple: &str, side: &str| data_size(&format!("{simple}|BITPIX  = 8|NAXIS   = 1|NAXIS1  ={side}"));
        // The `=` can be anywhere behind the name, and tabs can stand in front of a number, but not in front of a
        // letter.
        for simple in ["SIMPLE  = T", "SIMPLE  ;=    T", "SIMPLE   =F"] {
            assert_eq!(sized(simple, " 9"), Ok(BLOCK), "{simple}");
        }
        for simple in [
            "SIMPLE  =\t T",
            "SIMPLE  = \x0cT",
            "SIMPLE  = 'T'",
            "SIMPLE T",
            "SIMPLE= T",
            "SIMPLE1 = T",
            "SIMPLX  = T",
        ] {
            assert!(sized(simple, " 9").is_err(), "{simple}");
        }
        assert_eq!(sized("SIMPLE  = T", " \t9"), Ok(BLOCK));
        assert!(sized("SIMPLE  = T", " (9").is_err());
        // Nobody knows what an extension is whose kind has no end.
        for (kind, is_known) in [("'IMAGE'", true), ("(IMAGE)", true), ("(IMAGE'", false), ("", false)] {
            let cards = format!("XTENSION= {kind}|BITPIX  = 8|NAXIS   = 0");
            let mut all = vec![String::new(); CARDS];
            all.extend(cards.split('|').map(str::to_owned));
            assert_eq!(Header::read(&disk(&all), BLOCK).is_ok(), is_known, "{kind}");
        }
    }

    #[test]
    fn a_table_says_that_it_is_one() {
        let names = [
            ("' TABLE  '", true),
            ("BINTABLE", true),
            ("TABLE'", false),
            ("'TABLES'", false),
        ];
        for (name, expected) in names {
            let card = format!("XTENSION= {name:70}");
            assert_eq!(
                is_table(card.as_bytes().as_chunks().0.first().unwrap()),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn one_card_is_enough_for_a_compressed_image() {
        for (cards, is_image) in [("F|ZIMAGE  = T", true), ("T|ZIMAGE  = F", true), ("F", false)] {
            let cards = format!(
                "XTENSION= 'BINTABLE'|BITPIX  = 8|NAXIS   = 2|NAXIS1  = 8|NAXIS2  = 0|PCOUNT  = 0|\
                                 GCOUNT  = 1|TFIELDS = 0|ZIMAGE  = {cards}"
            );
            // This one is not the first header of the file.
            let mut all = vec![String::new(); CARDS];
            all.extend(cards.split('|').map(str::to_owned));
            assert_eq!(Header::read(&disk(&all), BLOCK).unwrap().is_image(), is_image);
        }
    }

    #[test]
    fn a_header_has_to_end() {
        let mut bytes = b"SIMPLE  =".to_vec();
        bytes.resize(MOST_CARDS * CARD + 100_000, b' ');
        let error = |bytes| {
            Header::read(&Disk::from_memory(Arc::new(bytes)), 0)
                .err()
                .unwrap()
                .to_string()
        };
        assert_eq!(error(bytes.clone()), "the header at byte 0 has no END");
        bytes.truncate(100_000);
        assert_eq!(error(bytes), "the file ends at byte 100000, before byte 100800");
    }

    #[test]
    fn a_short_file_shows_what_it_is() {
        let error = |bytes: &[u8]| {
            let disk = Disk::from_memory(Arc::new(bytes.to_vec()));
            Header::read(&disk, 0).err().unwrap().to_string()
        };
        for size in [1, 20, 2879, 2880, 9000] {
            assert_eq!(error(&vec![b'<'; size]), "there is no FITS header at byte 0");
        }
        assert_eq!(error(b"SIMPLE  ="), "the file ends at byte 9, before byte 2880");
        assert_eq!(error(b""), "the file ends at byte 0, before byte 2880");
    }
}
