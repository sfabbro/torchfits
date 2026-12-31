//! The cards of a header: keywords with their values and comments.
//!
//! Whoever reads one keyword gets the same as somebody who reads all of them, because both come from here. A header is
//! text of cards with 80 characters, see [`text`].

use std::borrow::Cow;
use std::ops::Range;

use bolide_pack::wide::{Work, with_widest_vectors};
use torchfits_compat::cards::Card;

/// Characters of a card.
const CARD: usize = 80;
/// Values of these keywords are text, even if a file has them without quotes. Many programs take `EXTNAME` for the
/// name of an HDU, and a number would break them.
const TEXT: [&str; 20] = [
    "EXTNAME", "EXTTYPE", "COMMENT", "HISTORY", "CONTINUE", "CTYPE1", "CTYPE2", "CTYPE3", "CTYPE4", "CUNIT1", "CUNIT2",
    "CUNIT3", "CUNIT4", "OBJECT", "TELESCOP", "INSTRUME", "OBSERVER", "DATE-OBS", "DATE", "ORIGIN",
];

/// The value of a keyword, by how the card writes it.
#[derive(Clone, Debug, PartialEq)]
pub enum Value<'a> {
    /// The card has a keyword, but nothing after its `=`.
    Nothing,
    /// `T` or `F`.
    Logical(bool),
    /// Digits without a point, such as `-3`.
    Integer(i64),
    /// An integer with more than 64 bits.
    Large(Cow<'a, str>),
    /// With a point or an exponent, such as `1.5` or `1E3`.
    Real(f64),
    /// Two numbers between parentheses.
    Complex(f64, f64),
    /// What stands between two apostrophes, without the blanks at its end.
    Text(Cow<'a, str>),
}

/// A keyword as Python shows it. A long string is one, also when it takes several cards.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry<'a> {
    /// Its name, such as `NAXIS1`.
    pub key: &'a str,
    /// What stands behind the `=`.
    pub value: Value<'a>,
    /// What stands behind the `/`. It is empty for `COMMENT` and `HISTORY`, whose text is the value.
    pub comment: Cow<'a, str>,
}

/// Whether the mapping of a header shows the last card with this name. For all others, it shows the first.
pub fn shows_last(key: &str) -> bool {
    key == "COMMENT" || key == "HISTORY"
}

/// The text of a header. As in CFITSIO, a card ends at a zero byte. No card may hold bytes that are not ASCII, so those
/// that do have a blank in their place.
pub fn text(cards: &[Card]) -> Cow<'_, str> {
    let bytes = cards.as_flattened();
    // Nearly every header can be used as it is.
    if with_widest_vectors(IsClean(bytes))
        && let Ok(text) = std::str::from_utf8(bytes)
    {
        return text.into();
    }
    let mut text = bytes.to_vec();
    for card in text.as_chunks_mut::<CARD>().0 {
        let end = card.iter().position(|&c| c == 0).unwrap_or(CARD);
        card[end..].fill(b' ');
        card.iter_mut().filter(|c| !c.is_ascii()).for_each(|c| *c = b' ');
    }
    String::from_utf8(text).expect("nothing but ASCII is left").into()
}

/// Whether all of this is ASCII without a 0.
struct IsClean<'a>(&'a [u8]);

impl Work for IsClean<'_> {
    type Result = bool;

    #[inline(always)]
    fn run(self) -> bool {
        // Looking at all of them is faster than to stop at the first one. Only 0 has the highest bit after this.
        self.0.iter().fold(0, |all, &c| all | c | c.wrapping_sub(1)) < 1 << 7
    }
}

/// To do something with eight characters at once.
const EACH: u64 = u64::from_le_bytes([1; 8]);

/// Bits that say where a `=` is among eight characters. The lowest of them is right, and there are none without a `=`.
fn equals_among(word: u64) -> u64 {
    let other = word ^ (EACH * u64::from(b'='));
    other.wrapping_sub(EACH) & !other & (EACH << 7)
}

/// The same for nothing but those cards that can have one of these names, whatever the case of their letters, and maybe
/// some others. Cards that go on with the string of another one stay with it.
pub fn text_with(cards: &[Card], names: &[&str]) -> String {
    const CASE: u64 = EACH << 5;
    let first = |text: &[u8]| {
        let mut word = [b' '; 8];
        word[..text.len().min(8)].copy_from_slice(&text[..text.len().min(8)]);
        u64::from_le_bytes(word)
    };
    let (long, segment) = (first(b"HIERARCH"), first(b"CONTINUE"));
    // These can be the names of cards that show it nowhere.
    if names
        .iter()
        .any(|name| name.is_empty() || name.eq_ignore_ascii_case("CONTINUE"))
    {
        return text(cards).into_owned();
    }
    // Longer names come after HIERARCH.
    let short = names.iter().filter(|name| name.len() <= 8);
    let wanted: Vec<u64> = short.map(|name| first(name.as_bytes()) | CASE).collect();
    let mut is_with_it = false;
    let some = cards.iter().filter(|card| {
        let word = u64::from_le_bytes(*card.first_chunk().expect("a card has 80 characters"));
        if word == segment && card[8] != b'=' {
            return is_with_it;
        }
        // Characters below the blank, and those that are not ASCII. All of them can count as a blank.
        let is_odd = (word | (word.wrapping_sub(EACH * u64::from(b' ')) & !word)) & (EACH << 7) != 0;
        // A name can end at a `=`.
        is_with_it = is_odd || equals_among(word) != 0 || word == long || wanted.contains(&(word | CASE));
        is_with_it
    });
    let some: Vec<Card> = some.copied().collect();
    text(&some).into_owned()
}

/// The text of a header with its last card, END.
pub fn whole_text(cards: &[Card]) -> String {
    let text = text(cards);
    let mut out = String::with_capacity(text.len() + CARD);
    out.push_str(&text);
    out.push_str("END");
    out.extend(std::iter::repeat_n(' ', CARD - 3));
    out
}

/// What a card is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// A keyword of up to 8 characters, `=`, and a value.
    Value,
    /// `HIERARCH`, a long keyword, `=`, and a value.
    Long,
    /// Text without a value.
    Text,
    /// Text without a name.
    Nameless,
    /// The next part of a long string, but there is no string before it.
    Orphan,
}

/// A card with a name, and those that go on with its string.
#[derive(Clone, Copy, Debug)]
pub struct Raw<'a> {
    /// The name of the keyword.
    pub key: &'a str,
    kind: Kind,
    card: &'a str,
    /// Where the value begins, if there is one.
    value: usize,
    /// The cards CONTINUE behind it.
    more: &'a str,
}

/// All cards of a header that say something, up to END.
pub struct Cards<'a> {
    text: &'a str,
}

/// `text` has to be ASCII. The last card can be shorter than 80 characters.
pub fn read(text: &str) -> Cards<'_> {
    debug_assert!(text.is_ascii());
    Cards { text }
}

impl<'a> Cards<'a> {
    fn card(&mut self) -> Option<&'a str> {
        if self.text.is_empty() {
            return None;
        }
        let (card, rest) = self.text.split_at(self.text.len().min(CARD));
        self.text = rest;
        Some(card)
    }
}

/// Where a card has the `=` that ends its name. That belongs into column 9, but some programs put it right behind the
/// name, and CFITSIO reads that as well.
fn equals_behind_name(card: &str) -> Option<usize> {
    let Some(name) = card.as_bytes().first_chunk() else {
        return card.find('=');
    };
    match equals_among(u64::from_le_bytes(*name)) {
        0 => (card.as_bytes().get(8) == Some(&b'=')).then_some(8),
        bits => Some(bits.trailing_zeros() as usize / 8),
    }
}

fn is_segment(card: &str) -> bool {
    card.starts_with("CONTINUE") && card.as_bytes().get(8) != Some(&b'=')
}

impl<'a> Iterator for Cards<'a> {
    type Item = Raw<'a>;

    fn next(&mut self) -> Option<Raw<'a>> {
        loop {
            let card = self.card()?;
            let bytes = card.as_bytes();
            let is_text = card.starts_with("COMMENT ") || card.starts_with("HISTORY ");
            // A name begins in the first column.
            let equals = equals_behind_name(card).filter(|&at| at > 0 && bytes[0] != b' ' && !is_text);
            let mut value = equals.map_or(0, |at| at + 1);
            let (kind, key) = if is_segment(card) {
                (Kind::Orphan, "CONTINUE")
            } else if let Some(key) = equals.map(|at| strip(&card[..at])).filter(|&key| key != "END") {
                // The text of these begins in column 9, where it always does. When a tab is in front of a `=` there,
                // this is another name.
                let is_text = value == 8 && (key == "COMMENT" || key == "HISTORY");
                (if is_text { Kind::Text } else { Kind::Value }, key)
            } else if card.starts_with("END     ") {
                self.text = "";
                return None;
            } else if card.bytes().all(is_space) {
                continue;
            } else if bytes[0] == b' ' {
                (Kind::Nameless, "")
            } else if is_text {
                // Also with a `=` in column 9.
                (Kind::Text, &card[..7])
            } else if card.starts_with("HIERARCH")
                && let Some(at) = card.find('=')
            {
                value = at + 1;
                let key = strip(&card[8..at]);
                (Kind::Long, if key.is_empty() { "HIERARCH" } else { key })
            } else {
                match strip(tail_to(card, 8)) {
                    "" => continue,
                    key => (Kind::Text, key),
                }
            };
            let mut raw = Raw {
                key,
                kind,
                card,
                value,
                more: "",
            };
            if matches!(kind, Kind::Value | Kind::Long) && is_segment(self.text) && !key.is_empty() {
                let (value, _) = raw.own_value();
                if matches!(value, Value::Text(_)) {
                    let (from, mut count) = (self.text, 0);
                    while is_segment(self.text) {
                        count += self.card().map_or(0, str::len);
                    }
                    raw.more = &from[..count];
                }
            }
            return Some(raw);
        }
    }
}

impl<'a> Raw<'a> {
    /// Which of the cards in the `text` that [`read`] got these are.
    pub fn among(&self, text: &str) -> Range<usize> {
        let first = (self.card.as_ptr().addr() - text.as_ptr().addr()) / CARD;
        first..first + 1 + self.more.len().div_ceil(CARD)
    }

    /// Where the value and the comment are, for a card that has a value.
    fn field(&self) -> &'a str {
        tail(self.card, self.value)
    }

    /// The value of the first card, and whether its string goes on.
    fn own_value(&self) -> (Value<'a>, bool) {
        let (value, _) = split(self.field());
        if self.kind == Kind::Value {
            return self::value(value, self.key);
        }
        // Some programs write text in double quotes there.
        match value.starts_with('"') {
            true => (Value::Text(value.trim_matches('"').into()), false),
            false => typed(value, false),
        }
    }

    /// The keyword, its whole value, and its comment.
    pub fn entry(&self) -> Entry<'a> {
        let entry = |value: &'a str| Entry {
            key: self.key,
            value: Value::Text(value.into()),
            comment: "".into(),
        };
        match self.kind {
            // Blanks before a text can be the form of a table.
            Kind::Text | Kind::Nameless => return entry(strip_end(tail(self.card, 8))),
            Kind::Orphan => {
                let (mut text, goes_on, comment) = segment(tail(self.card, 8));
                if goes_on {
                    text.to_mut().push('&');
                }
                return Entry {
                    key: self.key,
                    value: Value::Text(text),
                    comment: comment.into(),
                };
            }
            Kind::Value | Kind::Long => {}
        }
        let (mut value, mut goes_on) = self.own_value();
        let mut field = self.field();
        let mut comment = Cow::from(split(field).1);
        if let Value::Text(text) = &mut value {
            let mut rest = Cards { text: self.more };
            while let Some(card) = rest.card() {
                let is_cut = ends_with_half_a_quote(strip_end(field));
                field = tail(card, 8);
                if is_cut {
                    // A `&` in front of the half quote is no sign that the string goes on.
                    text.to_mut().push_str(if goes_on { "&'" } else { "'" });
                    field = field.split_once('\'').map_or("", |(_, second)| second);
                }
                let (more, and_on, note) = segment(field);
                text.to_mut().push_str(&more);
                goes_on = and_on;
                if comment.is_empty() {
                    comment = note.into();
                } else if !note.is_empty() {
                    comment = format!("{comment} {note}").into();
                }
            }
            // Nothing followed, so that was a part of the text. A card without a name has nothing that could follow.
            if goes_on && !self.key.is_empty() {
                text.to_mut().push('&');
            }
            // Blanks in front of a `&` matter only if more than blanks comes after it.
            if !self.more.is_empty() {
                let end = strip_end(text).len();
                text.to_mut().truncate(end);
            }
        }
        Entry {
            key: self.key,
            value,
            comment,
        }
    }
}

/// What Python takes for a space.
fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t'..=b'\r' | 0x1c..=0x1f)
}

fn strip_end(text: &str) -> &str {
    let mut bytes = text.as_bytes();
    // Most of a card is blank.
    while let Some((rest, b"        ")) = bytes.split_last_chunk() {
        bytes = rest;
    }
    let last = bytes.iter().rposition(|&c| !is_space(c));
    &text[..last.map_or(0, |last| last + 1)]
}

fn strip(text: &str) -> &str {
    let text = strip_end(text);
    let mut bytes = text.as_bytes();
    while let Some((b"        ", rest)) = bytes.split_first_chunk() {
        bytes = rest;
    }
    let first = bytes.iter().position(|&c| !is_space(c)).unwrap_or(0);
    &text[text.len() - bytes.len() + first..]
}

fn tail(text: &str, start: usize) -> &str {
    text.get(start..).unwrap_or_default()
}

fn tail_to(text: &str, end: usize) -> &str {
    text.get(..end).unwrap_or(text)
}

/// The value and the comment of what follows the `=`, as they are written.
pub fn split(field: &str) -> (&str, &str) {
    let Some(slash) = field.find('/') else {
        return (strip(field), "");
    };
    let slash = if field[..slash].contains('\'') {
        // The first one that is not in a string. Two quotes in a string end it and begin it again.
        let mut is_text = false;
        let found = field.bytes().position(|c| {
            is_text ^= c == b'\'';
            c == b'/' && !is_text
        });
        // A quote that nobody closes does not hide a comment behind the last one.
        let last = field.rfind('\'').unwrap_or(0);
        if slash > last { Some(slash) } else { found }
    } else {
        Some(slash)
    };
    match slash {
        Some(slash) => (strip(&field[..slash]), strip(&field[slash + 1..])),
        None => (strip(field), ""),
    }
}

/// The text of a string in quotes, in which two quotes stand for one.
fn unquoted(text: &str) -> Cow<'_, str> {
    let Some(inner) = text.strip_prefix('\'') else {
        return text.into();
    };
    if !text.contains("''") {
        return match inner.find('\'') {
            Some(end) => strip_end(&inner[..end]).into(),
            None => inner.into(),
        };
    }
    let mut out = String::new();
    let mut rest = inner;
    while let Some(quote) = rest.find('\'') {
        out.push_str(&rest[..quote]);
        rest = &rest[quote + 1..];
        let Some(more) = rest.strip_prefix('\'') else {
            return strip_end(&out).to_owned().into();
        };
        out.push('\'');
        rest = more;
    }
    out.push_str(rest);
    strip_end(&out).to_owned().into()
}

/// The value that some text stands for if a keyword has it, and whether it is a string that goes on with the next card.
pub fn value<'a>(text: &'a str, key: &str) -> (Value<'a>, bool) {
    typed(text, TEXT.contains(&key))
}

/// The value that this text stands for, and whether it is a string that goes on, see [`segment`].
fn typed(text: &str, is_text: bool) -> (Value<'_>, bool) {
    let value = match text.as_bytes().first() {
        None => Value::Nothing,
        Some(b'\'') => {
            let (text, goes_on) = marked(unquoted(text));
            return (Value::Text(text), goes_on);
        }
        Some(_) if is_text => Value::Text(text.into()),
        Some(b'+' | b'-' | b'.' | b'0'..=b'9') => number(text).unwrap_or(Value::Text(text.into())),
        Some(b'T') if text == "T" => Value::Logical(true),
        Some(b'F') if text == "F" => Value::Logical(false),
        Some(b'(') => complex(text).unwrap_or(Value::Text(text.into())),
        Some(_) => Value::Text(text.into()),
    };
    (value, false)
}

/// A string that goes on ends with a `&`, which is not a part of it.
fn marked(text: Cow<'_, str>) -> (Cow<'_, str>, bool) {
    match text {
        Cow::Borrowed(text) => text
            .strip_suffix('&')
            .map_or((text.into(), false), |text| (text.into(), true)),
        Cow::Owned(mut text) => {
            let goes_on = text.ends_with('&');
            text.truncate(text.len() - usize::from(goes_on));
            (text.into(), goes_on)
        }
    }
}

/// Whether the two quotes that stand for one are on two cards. Astropy cuts them like that when a string has more than
/// 64 characters without a blank, and never writes a comment behind them.
fn ends_with_half_a_quote(field: &str) -> bool {
    field.ends_with("'&'") && field.bytes().filter(|&c| c == b'\'').count() % 2 == 1
}

/// What the text behind CONTINUE adds to a string, whether that goes on, and its comment.
fn segment(field: &str) -> (Cow<'_, str>, bool, &str) {
    let (value, comment) = split(field);
    let (text, goes_on) = if value.starts_with('\'') {
        marked(unquoted(value))
    } else {
        (value.into(), false)
    };
    (text, goes_on, comment)
}

/// A number. Its exponent can have a D, and there is no `inf` and no `nan`.
fn number(text: &str) -> Option<Value<'_>> {
    if !text
        .bytes()
        .all(|c| matches!(c, b'0'..=b'9' | b'+' | b'-' | b'.' | b'E' | b'e' | b'D' | b'd'))
    {
        return None;
    }
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    if !digits.is_empty() && digits.bytes().all(|c| c.is_ascii_digit()) {
        return Some(text.parse().map_or(Value::Large(text.into()), Value::Integer));
    }
    real(text).map(Value::Real)
}

fn real(text: &str) -> Option<f64> {
    if text.contains(['D', 'd']) {
        return text.replace(['D', 'd'], "E").parse().ok();
    }
    text.parse().ok()
}

/// `(1.5, -2D3)`.
fn complex(text: &str) -> Option<Value<'_>> {
    let (one, two) = text.strip_prefix('(')?.strip_suffix(')')?.split_once(',')?;
    let part = |text| {
        let text = strip(text);
        // `real` would take more than digits here.
        number(text).and_then(|_| real(text))
    };
    Some(Value::Complex(part(one)?, part(two)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(cards: &[&str]) -> Vec<(String, Value<'static>, String)> {
        let text: String = cards.iter().map(|card| format!("{card:80}")).collect();
        let own = |value| match value {
            Value::Text(text) => Value::Text(Cow::Owned(String::from(text))),
            Value::Large(_) => Value::Large("large".into()),
            Value::Nothing => Value::Nothing,
            Value::Logical(value) => Value::Logical(value),
            Value::Integer(value) => Value::Integer(value),
            Value::Real(value) => Value::Real(value),
            Value::Complex(one, two) => Value::Complex(one, two),
        };
        read(&text)
            .map(|raw| raw.entry())
            .map(|entry| (entry.key.into(), own(entry.value), entry.comment.into()))
            .collect()
    }

    fn value(text: &str) -> Value<'static> {
        entries(&[&format!("KEY     = {text}")]).remove(0).1
    }

    #[test]
    fn values_have_their_types() {
        let text = |text: &str| Value::Text(text.to_owned().into());
        assert_eq!(value("17 / days"), Value::Integer(17));
        assert_eq!(value("-9223372036854775808"), Value::Integer(i64::MIN));
        assert_eq!(value("9223372036854775808"), Value::Large("large".into()));
        assert_eq!(value("1D5"), Value::Real(1e5));
        assert_eq!(value("+.5d-1"), Value::Real(0.05));
        assert_eq!(value("5 junk"), text("5 junk"));
        assert_eq!(value("1_0"), text("1_0"));
        assert_eq!(value("T"), Value::Logical(true));
        assert_eq!(value("TRUE"), text("TRUE"));
        assert_eq!(value("(1.5, -2D3)"), Value::Complex(1.5, -2000.0));
        assert_eq!(value("(1.5)"), text("(1.5)"));
        assert_eq!(value(""), Value::Nothing);
        assert_eq!(value("/ nothing"), Value::Nothing);
        assert_eq!(value("'O''HARA / x  ' / who"), text("O'HARA / x"));
        assert_eq!(value("'no end"), text("no end"));
        assert_eq!(value("''"), text(""));
    }

    #[test]
    fn long_strings_and_names() {
        let cards = entries(&[
            "A       = 'one &' / first",
            "CONTINUE  'two &' / second",
            "CONTINUE  'three'",
            "CONTINUE  'four'",
            "B       = 5",
            "CONTINUE  'orphan&'",
            "C       = 'open&'",
            "PADDED  = 'many blanks       &'",
            "CONTINUE  '     &'",
            "CONTINUE  '' / of a program that fills its texts up",
            "CUT     = 'it'&'",
            "CONTINUE  ''s / a'''&'",
            "CONTINUE  ''quote''' / half here, half there",
            "HIERARCH ESO TEL AMBI = 12.5 / C",
            "EXPTIME= 30.0 / s",
            "FILTER='r &'",
            "CONTINUE  'band'",
            "HISTORY= text",
            "HISTORY\t= 3",
            "======= text",
            "END= 5",
            "ENDDATE = 5",
            "HISTORY = not a value",
            "COMMENT   col1   col2",
            " text",
            "",
            "OBJECT  = 12",
            "NOTHING",
            "END",
            "D       = 1",
        ]);
        let text = |text: &str| Value::Text(text.to_owned().into());
        let expected = [
            ("A", text("one two threefour"), "first second"),
            ("B", Value::Integer(5), ""),
            ("CONTINUE", text("orphan&"), ""),
            ("C", text("open&"), ""),
            ("PADDED", text("many blanks"), "of a program that fills its texts up"),
            ("CUT", text("it's / a''quote'"), "half here, half there"),
            ("ESO TEL AMBI", Value::Real(12.5), "C"),
            ("EXPTIME", Value::Real(30.0), "s"),
            ("FILTER", text("r band"), ""),
            ("HISTORY", text(" text"), ""),
            ("HISTORY", text("3"), ""),
            ("=======", text("text"), ""),
            ("END= 5", text(""), ""),
            ("ENDDATE", Value::Integer(5), ""),
            ("HISTORY", text("= not a value"), ""),
            ("COMMENT", text("  col1   col2"), ""),
            ("", text(""), ""),
            ("OBJECT", text("12"), ""),
            ("NOTHING", text(""), ""),
        ];
        let expected = expected.map(|(key, value, comment)| (key.to_owned(), value, comment.to_owned()));
        assert_eq!(cards, expected);
    }

    /// Whoever looks for some names finds the same in the short text as in all of it, whatever the cards are.
    #[test]
    fn some_names_need_few_cards() {
        const STARTS: [&[u8]; 24] = [
            b"TELESCOP= ",
            b"telescop= ",
            b"EXPTIME = ",
            b"EXPTIME   ",
            b"EXPTIMES= ",
            b"HIERARCH TELESCOP = ",
            b"HIERARCH ",
            b"CONTINUE  ",
            b"CONTINUE  ",
            b"CONTINUE= ",
            b"COMMENT ",
            b"COMMENT= ",
            b" TELESCOP= ",
            b"\tFILTER = ",
            b"FILTER\x1f = ",
            b"FILTER\0 = ",
            b"FIL\xe9ER  = ",
            b"OTHER   = ",
            b"EXPTIME= ",
            b"FILTER =",
            b"COMMENT= ",
            b"A=B     = ",
            b"END\xff\xff\xff\xff\xff ",
            b"",
        ];
        const REST: [&[u8]; 6] = [b"'a&'", b"'b&' / TELESCOP= ", b"'c'", b"5 / x", b"\xe9", b""];
        const NAMES: [&str; 8] = [
            "TELESCOP",
            "exptime",
            "FILTER",
            "COMMENT",
            "FIL ER",
            "HIERARCH",
            "CONTINUE",
            "TELESCOPE",
        ];
        let mut random = 88_172_645_463_325_252_u64;
        let mut below = |n: usize| {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            random as usize % n
        };
        for _ in 0..20_000 {
            let mut cards = vec![[b' '; CARD]; 1 + below(8)];
            for card in &mut cards {
                let text = [STARTS[below(STARTS.len())], REST[below(REST.len())]].concat();
                card[..text.len()].copy_from_slice(&text);
            }
            let names = [NAMES[below(NAMES.len())], NAMES[below(NAMES.len())]];
            let is_wanted = |card: &Raw| names.iter().any(|name| card.key.eq_ignore_ascii_case(name));
            let (all, some) = (text(&cards), text_with(&cards, &names));
            let found = |text| {
                read(text)
                    .filter(is_wanted)
                    .map(|card| (card.kind, format!("{:?}", card.entry())))
                    .collect::<Vec<_>>()
            };
            assert_eq!(found(&some), found(&all), "{names:?} in {all}");
        }
    }

    #[test]
    fn text_is_ascii_with_whole_cards() {
        let mut cards = [[b' '; 80]; 2];
        cards[0][..12].copy_from_slice(b"KEY     = 1\0");
        cards[0][20] = b'x';
        cards[1][..11].copy_from_slice(b"OBJECT = '\xe9");
        let clean = format!("{:80}{:80}", "KEY     = 1", "OBJECT = '");
        assert_eq!(text(&cards), clean);
        assert_eq!(whole_text(&cards), format!("{clean}{:80}", "END"));
        assert!(matches!(text(&cards[1..1]), Cow::Borrowed("")));
    }
}
