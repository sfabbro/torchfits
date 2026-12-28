//! Keywords with values of all types: reading, adding, changing and inserting them, with texts of any length, comments
//! and checksums.
//!
//! "The next keyword" is the one that [`Header::search`] finds.

use std::time::SystemTime;

use crate::cards::{self, Card};
use crate::errors::{self, Done, Fail, fail, push, push_line};
use crate::file::File;
use crate::header::Header;
use crate::status;
use crate::structure::{RECORD, whole_records};

/// A value for a keyword. Real numbers come with their decimals, as in `%E` of C, or with the number of digits that
/// count and a minus, as in `%G`.
#[derive(Clone, Copy, Debug)]
pub enum Value<'a> {
    /// It ends after 68 characters, or fewer with quotes in it. [`File::set_text`] writes longer ones.
    Text(&'a [u8]),
    Logical(bool),
    Integer(i64),
    Unsigned(u64),
    Real32(f32, i32),
    Real(f64, i32),
    Complex32([f32; 2], i32),
    Complex([f64; 2], i32),
    /// A number as it stands in a card.
    Written(&'a [u8]),
    /// The keyword has no value.
    Undefined,
}

impl Value<'_> {
    /// As it stands in a card. `problem` is the message for a complex number with too many digits.
    fn text(self, problem: &str) -> Done<Vec<u8>> {
        let pair = |real: Vec<u8>, imaginary: Vec<u8>| [b"(", &real[..], b", ", &imaginary, b")"].concat();
        let text = match self {
            Value::Text(text) => cards::quote(text),
            Value::Logical(is_true) => (if is_true { b"T" } else { b"F" }).to_vec(),
            Value::Integer(number) => number.to_string().into(),
            Value::Unsigned(number) => number.to_string().into(),
            Value::Real32(number, decimals) => cards::from_f32(number, decimals)?,
            Value::Real(number, decimals) => cards::from_f64(number, decimals)?,
            Value::Complex32([real, imaginary], decimals) => {
                pair(cards::from_f32(real, decimals)?, cards::from_f32(imaginary, decimals)?)
            }
            Value::Complex([real, imaginary], decimals) => {
                pair(cards::from_f64(real, decimals)?, cards::from_f64(imaginary, decimals)?)
            }
            Value::Written(number) => number.to_vec(),
            Value::Undefined => b" ".to_vec(),
        };
        if text.len() > cards::LONGEST_VALUE {
            return fail(status::BAD_F2C, problem);
        }
        Ok(text)
    }
}

impl Header {
    /// The value of the next keyword with this name, as it is written, and the comment (`ffgkey`).
    pub fn entry(&mut self, name: &[u8]) -> Done<(Vec<u8>, Vec<u8>)> {
        let found = self.search(name)?;
        let (value, comment) = cards::parse(cards::text(&self.cards()[found]))?;
        Ok((value, comment.to_vec()))
    }

    /// The text of the next keyword with this name, or what fits on one card of it (`ffgkys`).
    pub fn text(&mut self, name: &[u8]) -> Done<Vec<u8>> {
        cards::string(&self.value(name)?)
    }

    /// The whole text of the next keyword with this name, and its whole comment (`ffgsky`).
    pub fn long_text(&mut self, name: &[u8]) -> Done<(Vec<u8>, Vec<u8>)> {
        let (value, mut comment) = self.entry(name)?;
        if value.is_empty() {
            return Ok(Default::default());
        }
        let mut text = cards::string(&value)?;
        while text.ends_with(b"&") {
            // A comment that fills its card may stop within a word.
            let has_room = cards::text(&self.cards()[self.next - 1]).len() < size_of::<Card>();
            let (more, more_comment) = self.continuation();
            if more.is_empty() && more_comment.is_empty() {
                break;
            }
            text.pop();
            text.extend(more);
            if has_room && !comment.is_empty() && !more_comment.is_empty() {
                comment.push(b' ');
            }
            comment.extend(more_comment);
        }
        Ok((text, comment))
    }

    /// The text and the comment of the next card, if it goes on with those of the card before. Otherwise there are none
    /// (`ffgcnt`).
    fn continuation(&mut self) -> (Vec<u8>, Vec<u8>) {
        let card = self.cards().get(self.next).map(cards::text);
        let Some(rest) = card.and_then(|card| card.strip_prefix(b"CONTINUE  ")) else {
            return Default::default();
        };
        // Under its own name, the card would be a comment.
        let card = [b"ANYTHING= ", rest].concat();
        self.next += 1;
        cards::parse(&card).map_or_else(
            |_| Default::default(),
            |(value, comment)| (cards::string(&value).unwrap_or_default(), comment.to_vec()),
        )
    }
}

impl File {
    /// Add a keyword behind the last one (`ffpky`).
    pub fn add_key(&mut self, name: &[u8], value: Value, comment: Option<&[u8]>) -> Done {
        let value = value.text("Error converting complex to string (ffpkym)")?;
        self.append(&cards::make(name, &value, comment.unwrap_or_default())?)
    }

    /// Insert a keyword before the next one, which stays the next one.
    pub fn insert_key(&mut self, name: &[u8], value: Value, comment: Option<&[u8]>) -> Done {
        let value = value.text("complex key value too long (ffikym)")?;
        self.insert_next(&cards::make(name, &value, comment.unwrap_or_default())?)
    }

    fn insert_next(&mut self, text: &[u8]) -> Done {
        let at = self.header.next.min(self.cards().len());
        self.insert(at, &cards::legal(text)?)?;
        self.header.next = at + 1;
        Ok(())
    }

    /// Give the next keyword with this name another value (`ffmkyj`, `ffmkys` and others). The comment stays when there
    /// is no new one, or one that begins with `&`.
    pub fn change_key(&mut self, name: &[u8], value: Value, comment: Option<&[u8]>) -> Done {
        let (old_value, old_comment) = self.header.entry(name)?;
        let comment = new_comment(comment).unwrap_or(&old_comment);
        let text = value.text("complex key value too long (ffmkym)")?;
        let card = cards::legal_again(&cards::make(name, &text, comment)?)?;
        self.replace(self.header.next - 1, &card)?;
        match value {
            Value::Text(_) => self.remove_rest(&old_value, true),
            _ => Ok(()),
        }
    }

    /// Change a number that says what the HDU has. It is the first card with this name that counts, whatever the next one
    /// in line is. CFITSIO changes the second one of a damaged header that has two, and then nobody can read the HDU.
    pub fn change_size(&mut self, name: &[u8], number: i64) -> Done {
        self.header.next = 1;
        self.change_key(name, Value::Integer(number), None)
    }

    /// Say in the card THEAP, if there is one, how many bytes behind the first row the heap starts. Of two cards, the last
    /// one counts for CFITSIO and here, and the first one for others, so both say it.
    pub fn change_heap(&mut self, start: i64) -> Done {
        let mut from = 0;
        while let Some(at) = self.find(b"THEAP", from) {
            self.header.next = at;
            self.change_key(b"THEAP", Value::Integer(start), None)?;
            from = at + 1;
        }
        Ok(())
    }

    /// Change a keyword, or add it when there is none (`ffuky`).
    pub fn set_key(&mut self, name: &[u8], value: Value, comment: Option<&[u8]>) -> Done {
        match self.change_key(name, value, comment) {
            Err(Fail(status::KEY_NO_EXIST)) => self.add_key(name, value, comment),
            done => done,
        }
    }

    /// Put a card in the place of the next one with this name, or add it when there is none (`ffucrd`).
    pub fn set_card(&mut self, name: &[u8], text: &[u8]) -> Done {
        let at = match self.header.search(name) {
            Err(Fail(status::KEY_NO_EXIST)) => return self.append(text),
            found => found?,
        };
        let old = self.cards()[at];
        self.replace(at, &cards::legal_again(text)?)?;
        let (value, _) = cards::parse(cards::text(&old))?;
        self.remove_rest(&value, false)
    }

    /// Remove the cards that went on with a value, from the next one in line. With `sees_comments`, that includes cards
    /// which have only a comment.
    pub(crate) fn remove_rest(&mut self, value: &[u8], sees_comments: bool) -> Done {
        if value.is_empty() {
            return Ok(());
        }
        let at = self.header.next;
        errors::mark();
        if !value.contains(&b'&') {
            return Ok(()); // as nearly always
        }
        let mut text = cards::string(value)?;
        while text.ends_with(b"&") {
            let (more, comment) = self.header.continuation();
            if more.is_empty() && !(sees_comments && !comment.is_empty()) {
                break;
            }
            self.remove(at)?;
            text = more;
        }
        Ok(())
    }

    /// Add a keyword with a text of any length (`ffpkls`). It goes on in cards with the name CONTINUE, and so does its
    /// comment.
    pub fn add_text(&mut self, name: &[u8], text: &[u8], comment: Option<&[u8]>) -> Done {
        long_cards(name, text, comment.unwrap_or_default())?
            .iter()
            .try_for_each(|card| self.append(card))
    }

    /// Give the next keyword with this name a text of any length, or add it when there is none (`ffukls`). The comment
    /// stays when there is no new one, or one that begins with `&`.
    pub fn set_text(&mut self, name: &[u8], text: &[u8], comment: Option<&[u8]>) -> Done {
        match self.change_text(name, text, comment) {
            Err(Fail(status::KEY_NO_EXIST)) => {
                // This was the message that there is no such keyword.
                errors::pop();
                self.add_text(name, text, comment)
            }
            done => done,
        }
    }

    /// The same for a keyword that exists (`ffmkls`).
    fn change_text(&mut self, name: &[u8], text: &[u8], comment: Option<&[u8]>) -> Done {
        let old_comment;
        let comment = match new_comment(comment) {
            Some(comment) => comment,
            None => {
                // There can be more keywords with this name, so look for the same one again afterwards. As in CFITSIO,
                // that is an error when somebody has asked for a card behind the last one before.
                let next = self.header.next;
                old_comment = self.header.long_text(name)?.1;
                self.record(next)?;
                &old_comment
            }
        };
        self.remove_key(name)?;
        long_cards(name, text, comment)?
            .iter()
            .try_for_each(|card| self.insert_next(card))
    }

    /// Remove the next keyword with this name, and all cards that go on with its value (`ffdkey`).
    pub fn remove_key(&mut self, name: &[u8]) -> Done {
        let value = self.header.value(name).inspect_err(|_| {
            push_line([b"Could not find the ", name, b" keyword to delete (ffdkey)"].concat());
        })?;
        self.remove(self.header.next - 1)?;
        self.remove_rest(&value, true)
    }

    /// Add as many cards as a text needs, whose name is COMMENT or HISTORY (`ffpcom`, `ffphis`).
    pub fn add_comment(&mut self, name: &str, text: &[u8]) -> Done {
        let name = format!("{name:8}");
        text.chunks(72)
            .try_for_each(|part| self.append(&[name.as_bytes(), part].concat()))
    }

    /// Write the keywords DATASUM and CHECKSUM, or bring them up to date (`ffpcks`).
    pub fn set_checksums(&mut self) -> Done {
        self.set_checksums_with(None)
    }

    /// The same, without a look at the data when somebody knows their sum already.
    pub fn set_checksums_with(&mut self, sum: Option<u32>) -> Done {
        let now = now();
        let comment = format!("HDU checksum updated {now}");
        let data_comment = format!("data unit checksum updated {now}");
        let checksum = self.text_or(b"CHECKSUM", NO_CHECKSUM, &comment)?;
        let old = self.text_or(b"DATASUM", b"         0", &data_comment)?;
        let size = whole_records(self.size());
        self.finish()?;
        let sum = match sum {
            Some(sum) => sum,
            None => {
                // Where the file ended too early, it has zeros now, which count nothing, and one record that is filled
                // up. That can be a lot more than the file had, so do not read all of it.
                let (start, end) = (self.layout.datastart, self.next_start());
                let last = size.max(end - RECORD);
                let sum = self.sum(start, size.min(end), 0)?;
                self.sum(last.max(start), end, sum)?
            }
        };
        if sum != sum_from(&old) {
            let text = sum.to_string();
            self.change_key(b"DATASUM", Value::Text(text.as_bytes()), Some(data_comment.as_bytes()))?;
        }
        self.complete_checksum(sum, checksum != NO_CHECKSUM, &comment)
    }

    /// Bring CHECKSUM up to date, or write it. DATASUM has to be right already (`ffupck`).
    pub fn update_checksum(&mut self) -> Done {
        let comment = format!("HDU checksum updated {}", now());
        let sum = self.header.text(b"DATASUM").inspect_err(|error| {
            if *error == Fail(status::KEY_NO_EXIST) {
                push("DATASUM keyword not found (ffupck");
            }
        })?;
        self.define()?;
        let is_there = self.find("CHECKSUM", 0).is_some();
        self.text_or(b"CHECKSUM", NO_CHECKSUM, &comment)?;
        // As in CFITSIO, a scale that somebody has set stays, and NAXIS2 does not tell of new rows yet.
        self.end_header()?;
        self.complete_checksum(sum_from(&sum), is_there, &comment)
    }

    /// Write CHECKSUM so that the sum of the whole HDU is 0. `sum` is that of the data.
    fn complete_checksum(&mut self, sum: u32, may_be_right: bool, comment: &str) -> Done {
        if may_be_right {
            // Both are zero in this arithmetic.
            if matches!(self.sum(self.start(), self.layout.datastart, sum)?, 0 | u32::MAX) {
                return Ok(());
            }
            self.change_key(b"CHECKSUM", Value::Text(NO_CHECKSUM), Some(comment.as_bytes()))?;
        }
        let sum = self.sum(self.start(), self.layout.datastart, sum)?;
        self.change_key(b"CHECKSUM", Value::Text(&encode(!sum)), None)
    }

    /// Add whole records to a checksum.
    fn sum(&mut self, start: i64, end: i64, sum: u32) -> Done<u32> {
        if start >= end {
            return Ok(sum);
        }
        self.seek(start, false)?;
        self.checksum((end - start) / RECORD, sum)
    }

    /// The text of a keyword, which is added with this one if there is none.
    fn text_or(&mut self, name: &[u8], text: &[u8], comment: &str) -> Done<Vec<u8>> {
        match self.header.text(name) {
            Err(Fail(status::KEY_NO_EXIST)) => {
                self.add_key(name, Value::Text(text), Some(comment.as_bytes()))?;
                Ok(text.to_vec())
            }
            found => found,
        }
    }
}

/// A comment that takes the place of the old one.
fn new_comment(comment: Option<&[u8]>) -> Option<&[u8]> {
    comment.filter(|comment| !comment.starts_with(b"&"))
}

/// The cards for a text of any length (`fits_make_longstr_key_util`). Each part of the text but the last one ends with
/// `&`, and so does the text before a part of the comment that is not the last one.
fn long_cards(name: &[u8], text: &[u8], comment: &[u8]) -> Done<Vec<Vec<u8>>> {
    /// So much of a comment goes into one card, and so much room it takes there with the slash.
    const COMMENT: usize = 47;
    const ROOM: usize = COMMENT + 3;
    const CARD: usize = size_of::<Card>();

    let mut start = value_start(name)?;
    let (mut text, mut comment) = (text, comment);
    let mut cards = Vec::new();
    let mut add = |value: &[u8], comment: &[u8]| -> Done {
        let mut card = cards::make(if cards.is_empty() { name } else { b"CONTINUE" }, value, comment)?;
        if !cards.is_empty() {
            card[8..10].fill(b' ');
        }
        cards.push(card);
        Ok(())
    };
    let mut is_first = true;
    loop {
        let most = CARD.saturating_sub(start + 2);
        let mut size = 0;
        let mut count = text
            .iter()
            .take_while(|&&c| {
                size += if c == b'\'' { 2 } else { 1 };
                size <= most
            })
            .count();
        let quote = if is_first { cards::quote } else { cards::quote_tightly };
        let mut value = quote(&text[..count]);
        let end = start + value.len();
        let is_last = count == text.len();
        if is_first && is_last && end + comment.len() + 3 <= CARD && comment.len() < COMMENT {
            add(&value, comment)?;
            return Ok(cards);
        }
        if end == CARD && count > 0 && !(is_last && comment.is_empty()) {
            // The last character makes room for the `&`.
            count -= 1;
            value.pop();
            if value.pop() == Some(b'\'') {
                value.pop();
            }
            value.extend(b"&'");
        } else if end != CARD && !is_last || !comment.is_empty() && (end + ROOM > CARD || comment.len() > COMMENT) {
            value.pop();
            value.extend(b"&'");
        }
        text = &text[count..];
        if text.is_empty() {
            let here = if end + ROOM <= CARD {
                comment.len().min(COMMENT)
            } else {
                0
            };
            add(&value, &comment[..here])?;
            comment = &comment[here..];
            break;
        }
        add(&value, b"")?;
        (start, is_first) = (10, false);
    }
    for (i, part) in comment.chunks(COMMENT).enumerate() {
        let is_last = (i + 1) * COMMENT >= comment.len();
        add(format!("{:20}", if is_last { "''" } else { "'&'" }).as_bytes(), part)?;
    }
    Ok(cards)
}

/// Where the value begins in the card for a long text. [`cards::make`] decides that in another way when there are
/// blanks or strange characters in a short name, and then the text may lose its end, as in CFITSIO.
fn value_start(name: &[u8]) -> Done<usize> {
    let asked = name;
    let name = cards::without_blanks_at_start(name);
    let name = cards::without_blanks_at_end(&name[..name.len().min(74)]);
    if name.len() <= 8 && cards::is_standard(&name[name.len().saturating_sub(1)..]) {
        Ok(10)
    } else if name.starts_with(b"HIERARCH ") || name.starts_with(b"hierarch ") {
        Ok(name.len() + 2)
    } else if name.len() + 11 > size_of::<Card>() {
        push("The following keyword is too long to fit on a card in ffpkls:");
        fail(status::BAD_KEYCHAR, asked)
    } else {
        Ok(name.len() + 11)
    }
}

/// What CHECKSUM contains while the sum is computed.
const NO_CHECKSUM: &[u8] = b"0000000000000000";

/// The number in DATASUM, or 0.
fn sum_from(text: &[u8]) -> u32 {
    let number: Option<f64> = str::from_utf8(text).ok().and_then(|text| text.trim().parse().ok());
    number.unwrap_or(0.0) as u32
}

/// A checksum as 16 letters and digits. Each of its bytes is the sum of four of them, less four times `0` (`ffesum`).
fn encode(sum: u32) -> [u8; 16] {
    let mut text = [0; 16];
    for (i, byte) in sum.to_be_bytes().into_iter().enumerate() {
        let mut parts = [byte / 4 + b'0'; 4];
        parts[0] += byte % 4;
        for pair in parts.as_chunks_mut::<2>().0 {
            while !pair.iter().all(u8::is_ascii_alphanumeric) {
                pair[0] += 1;
                pair[1] -= 1;
            }
        }
        for (j, part) in parts.into_iter().enumerate() {
            // A value begins one byte after a multiple of four in its card.
            text[(4 * j + i + 1) % 16] = part;
        }
    }
    text
}

/// The time in UTC, as [`date`] writes it.
fn now() -> String {
    let time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
    date(time.map_or(0, |time| time.as_secs()))
}

/// A time such as `2026-12-25T06:00:00`, from the seconds since 1970.
fn date(seconds: u64) -> String {
    // Years that begin with March have the leap day at their end. These are days since March of the year 0.
    let days = seconds / 86400 + 719_468;
    let (centuries, day) = (days / 146_097, days % 146_097);
    let year = (day - day / 1460 + day / 36524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let day = day - (153 * month + 2) / 5 + 1;
    let (month, is_next) = if month < 10 { (month + 3, 0) } else { (month - 9, 1) };
    let year = 400 * centuries + year + is_next;
    let (hour, minute, second) = (seconds / 3600 % 24, seconds / 60 % 60, seconds % 60);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}")
}

#[cfg(test)]
mod tests {
    use super::date;

    #[test]
    fn dates() {
        // From `date -u -d`.
        for (seconds, text) in [
            (0, "1970-01-01T00:00:00"),
            (951_782_399, "2000-02-28T23:59:59"),
            (951_782_400, "2000-02-29T00:00:00"),
            (1_798_239_845, "2026-12-25T23:04:05"),
            (4_107_542_400, "2100-03-01T00:00:00"),
            (13_574_563_199, "2400-02-28T23:59:59"),
        ] {
            assert_eq!(date(seconds), text);
        }
    }
}
