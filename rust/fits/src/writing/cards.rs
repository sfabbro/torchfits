//! Keywords that somebody wants to have in a header.

use std::borrow::Cow;

use bolide_base::{Error, Result};
use torchfits_compat::cards::{self, Card};
use torchfits_compat::errors::{self, Done};
use torchfits_compat::file::{File, Insert};
use torchfits_compat::storage::Storage;
use torchfits_compat::structure::{ASCII_TBL, CARD, IMAGE_HDU, RECORD, whole_records};
use torchfits_compat::{formats, keys};

use super::failed;
pub use crate::cards::Value;

/// The longest text that fits into one card.
const LONGEST: usize = 68;

/// The longest name for a text that goes on in the next card. Behind a longer one, CFITSIO has no room for the `&` that
/// says so.
const LONGEST_NAME_OF_MORE: usize = 58;

/// A keyword that is about to be written.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    /// Its name, such as `EXPTIME`.
    pub key: String,
    /// What stands behind the `=`.
    pub value: Value<'static>,
    /// What stands behind the `/`.
    pub comment: String,
}

impl Entry {
    /// Or the reason why it cannot be.
    pub fn new(key: &str, value: Value<'static>, comment: &str) -> Result<Entry> {
        match &value {
            Value::Text(text) => check_text(text.as_bytes(), "header value")?,
            Value::Large(digits) if digits.len() > LONGEST => {
                let text = format!("FITS header integer has too many digits for one card: {key}");
                return Err(Error::Internal(text));
            }
            _ => {}
        }
        check_text(comment, "header comment")?;
        let is_blank = key.bytes().all(|c| c == b' ');
        let key = if is_blank { String::new() } else { clean_key(key)? };
        if let Value::Text(text) = &value
            && key.len() > LONGEST_NAME_OF_MORE
            && !fits_card(&key, text)
        {
            let text = format!(
                "FITS keyword '{key}' leaves no room for a text of {} characters",
                text.len()
            );
            return Err(Error::Argument(text));
        }
        Ok(Entry {
            key,
            value,
            comment: comment.into(),
        })
    }
}

/// FITS has nothing but printable ASCII. What else is in a text is refused, because without it, it would be another
/// text.
pub fn check_text(text: impl AsRef<[u8]>, what: &str) -> Result<()> {
    let text = text.as_ref();
    let is_good = |c: u8| (b' '..=b'~').contains(&c);
    // Looking at all of them is faster than to stop at the first one.
    if text.iter().fold(true, |good, &c| good & is_good(c)) {
        return Ok(());
    }
    match text.iter().position(|&c| !is_good(c)) {
        None => Ok(()),
        Some(index) => Err(Error::Argument(format!(
            "{what} must contain only printable ASCII characters (32..126); unexpected byte {} at index {index}",
            text[index]
        ))),
    }
}

/// A keyword without the blanks around it and without HIERARCH, in capitals.
pub fn clean_key(key: &str) -> Result<String> {
    let is_usual = |c: u8| matches!(c, b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'-');
    if (1..=8).contains(&key.len()) && key.bytes().all(is_usual) {
        return Ok(key.into());
    }
    check_text(key, "FITS keyword")?;
    let clean = key.trim_matches(' ').to_ascii_uppercase();
    let clean = match clean.strip_prefix("HIERARCH ") {
        Some(rest) => rest.trim_start_matches(' ').to_owned(),
        None => clean,
    };
    if clean.is_empty() {
        return Err(Error::Argument(format!("FITS keyword '{key}' is empty")));
    }
    let takes_blanks = clean.len() > 8 || clean.contains(' ');
    let is_fine = |c: char| c.is_ascii_alphanumeric() || "_-.".contains(c) || (takes_blanks && c == ' ');
    match clean.chars().find(|&c| !is_fine(c)) {
        None => Ok(clean),
        Some(wrong) => Err(Error::Argument(format!(
            "invalid FITS keyword '{key}': character '{wrong}' is not allowed; a keyword uses only letters, digits, '-', \
             '_' and '.' (a HIERARCH or longer-than-8 keyword may also contain spaces)"
        ))),
    }
}

/// The number in a keyword such as TFORM12. A longer one is no keyword of a column.
pub fn number_in(key: &str, name: &str) -> Option<usize> {
    let digits = key.strip_prefix(name)?;
    let is_number = !digits.is_empty() && key.len() <= 8 && digits.bytes().all(|c| c.is_ascii_digit());
    is_number
        .then(|| digits.parse().ok())
        .flatten()
        .filter(|&number| number > 0)
}

/// Whether a keyword follows from the data. Another value for it would say that they are something else.
pub fn is_structural(key: &str) -> bool {
    const NAMES: [&str; 12] = [
        "END", "SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT", "TFIELDS", "THEAP", "DATASUM",
        "CHECKSUM",
    ];
    NAMES.contains(&key) || has_number(key, "NAXIS")
}

fn has_number(key: &str, name: &str) -> bool {
    let digits = key.strip_prefix(name).unwrap_or_default();
    !digits.is_empty() && digits.bytes().all(|c| c.is_ascii_digit())
}

/// Whether a compressed image has its own value for a keyword. Readers take ZSCALE and ZZERO as the scale of all pixels.
/// Longer names, such as `ZNAXIS1000`, are of cards with HIERARCH, and mean nothing.
pub fn is_of_compression(key: &str) -> bool {
    const NAMES: [&str; 13] = [
        "ZIMAGE", "ZCMPTYPE", "ZBITPIX", "ZNAXIS", "ZPCOUNT", "ZGCOUNT", "ZHECKSUM", "ZDATASUM", "ZQUANTIZ",
        "ZDITHER0", "ZBLANK", "ZSCALE", "ZZERO",
    ];
    let is_numbered = |name: &&str| has_number(key, name);
    NAMES.contains(&key) || key.len() <= 8 && ["ZNAXIS", "ZTILE", "ZNAME", "ZVAL"].iter().any(is_numbered)
}

/// How a keyword gets into a header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Put {
    /// In the place of the first one with this name, which is the one that readers show.
    Set,
    /// Behind the last card.
    Add,
}

/// Give a keyword a value. If it has one already, its comment stays unless there is a new one.
pub fn put(file: &mut File, key: &str, value: &Value<'_>, comment: &str, how: Put) -> Result<()> {
    let name = key.as_bytes();
    let mut comment = Cow::from(comment.as_bytes());
    let there = if how == Put::Set { file.find(name, 0) } else { None };
    let how = if there.is_some() { Put::Set } else { Put::Add };
    if let Some(at) = there {
        if comment.is_empty() {
            comment = comment_of(file, at, name).into();
        }
        remove_rest(file, at).map_err(|fail| cannot_put(key, fail))?;
        file.header.next = at;
    }
    let comment = Some(&comment[..]).filter(|comment| !comment.is_empty());
    let written;
    let simple = match value {
        Value::Nothing => keys::Value::Undefined,
        &Value::Logical(is_true) => keys::Value::Logical(is_true),
        &Value::Integer(number) => keys::Value::Integer(number),
        &Value::Real(number) => {
            written = cards::exactly(number).map_err(|fail| cannot_put(key, fail))?;
            keys::Value::Written(&written)
        }
        &Value::Complex(real, imaginary) => keys::Value::Complex([real, imaginary], digits_of([real, imaginary])),
        Value::Text(text) if fits_card(key, text) => keys::Value::Text(text.as_bytes()),
        Value::Text(text) => {
            // The text would lose characters behind a short name that needs HIERARCH without saying so, as in CFITSIO.
            let hierarch = (key.len() <= 8 && !is_standard(key)).then(|| format!("HIERARCH {key}"));
            let name = hierarch.as_ref().map_or(name, |name| name.as_bytes());
            let done = match how {
                Put::Set => file.set_text(name, text.as_bytes(), comment),
                Put::Add => file.add_text(name, text.as_bytes(), comment),
            };
            return done
                .map_err(|fail| cannot_put(key, fail))
                .and_then(|()| announce_long_texts(file));
        }
        Value::Large(digits) => {
            let card = cards::make(name, digits.as_bytes(), comment.unwrap_or_default());
            let done = card.and_then(|card| match how {
                Put::Set => file.set_card(name, &card),
                Put::Add => file.append(&card),
            });
            return done.map_err(|fail| cannot_put(key, fail));
        }
    };
    let done = match how {
        Put::Set => file.set_key(name, simple, comment),
        Put::Add => file.add_key(name, simple, comment),
    };
    done.map_err(|fail| cannot_put(key, fail))
}

/// The comment of the card number `at`, and of those that go on with its text.
fn comment_of(file: &mut File, at: usize, name: &[u8]) -> Vec<u8> {
    file.header.next = at;
    let (_, own) = file.header.entry(name).unwrap_or_default();
    file.header.next = at;
    // It is empty if the card has no value.
    let (_, whole) = file.header.long_text(name).unwrap_or_default();
    if whole.is_empty() { own } else { whole }
}

/// Remove the cards that go on with the text of the card number `at`. Readers take them for a part of any text that
/// comes before them, also if they were behind a number.
fn remove_rest(file: &mut File, at: usize) -> Done {
    let goes_on = |card: &Card| card.starts_with(b"CONTINUE") && card[8] != b'=';
    while file.cards().get(at + 1).is_some_and(goes_on) {
        file.remove(at + 1)?;
    }
    Ok(())
}

/// Whether a card can begin with a keyword, without HIERARCH before it.
fn is_standard(key: &str) -> bool {
    key.len() <= 8 && key.bytes().all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c))
}

/// Whether a card has room for a keyword and all of its text. HIERARCH takes some of it, and so does a quote, which is
/// written twice.
pub(super) fn fits_card(key: &str, text: &str) -> bool {
    let most = if is_standard(key) {
        LONGEST
    } else {
        (LONGEST - 1).saturating_sub(key.len())
    };
    text.len() + text.matches('\'').count() <= most
}

fn cannot_put(key: &str, fail: errors::Fail) -> Error {
    failed(format_args!("Failed to write FITS header keyword: {key}"), fail)
}

/// The keyword of a header with texts that go on in the next card.
const LONGSTRN: &str = "LONGSTRN";

/// A header with a text that goes on in the next card says so, once.
fn announce_long_texts(file: &mut File) -> Result<()> {
    if file.find(LONGSTRN, 0).is_some() {
        return Ok(());
    }
    let comment = "The HEASARC Long String Convention may be used.";
    put(file, LONGSTRN, &Value::Text("OGIP 1.0".into()), comment, Put::Set)
}

/// The digits that give both numbers back, as [`keys::Value`] wants them. Most numbers need no more than 15.
fn digits_of(numbers: [f64; 2]) -> i32 {
    let is_exact = |&number: &f64| {
        let mut text = String::new();
        cards::printf(&mut text, number, b'G', 15);
        text.parse() == Ok(number)
    };
    if numbers.iter().all(is_exact) { -15 } else { -17 }
}

/// What the caller wants to have in the header of a new HDU.
#[derive(Clone, Copy, Default)]
pub struct Header<'a> {
    /// Keywords with values. What follows from the data stays as it is. If there are none, these are the ones of
    /// `cards`.
    pub keys: &'a [Entry],
    /// Whole cards, with comments and with those that have no value.
    pub cards: &'a [Entry],
    /// Whether the image is compressed, or the keywords may come from one that was.
    pub was_compressed: bool,
    /// Whether a table without `EXTNAME` stays without a name. Otherwise it gets one, as CFITSIO gives it.
    pub is_unnamed: bool,
}

/// Write the keywords with values of a new HDU. A card that repeats one gives it its comment, and is done with that.
/// HISTORY, COMMENT and cards without a keyword stay where they are between the others. The rest is left for
/// [`put_all`].
pub(super) fn put_keys<'a>(file: &mut File, header: Header<'a>) -> Result<Vec<&'a Entry>> {
    let is_table = file.kind().is_ok_and(|kind| kind != IMAGE_HDU);
    let columns = file.columns.len();
    // Whether a keyword is not for the caller to say, because it follows from the data.
    let is_fixed = |file: &mut File, Entry { key, value, .. }: &Entry| {
        if is_structural(key) || (header.was_compressed && is_of_compression(key)) {
            return true;
        }
        if !is_table || !key.starts_with('T') {
            return false;
        }
        let is_wrong = |number| match value {
            Value::Text(format) if number <= columns => !fits_layout(file, number, format),
            _ => true,
        };
        ["TTYPE", "TBCOL"].iter().any(|name| number_in(key, name).is_some())
            || number_in(key, "TFORM").is_some_and(is_wrong)
    };
    let mut left = Vec::with_capacity(header.cards.len());
    let mut cards = header.cards.iter().peekable();
    let mut keys = header.keys.iter();
    loop {
        while let Some(card) = cards.next_if(|card| is_text(&card.key)) {
            // It stays between the same two keywords. The text of a keyword would go on in CONTINUE, so that this one
            // comes behind all others.
            if card.key == "CONTINUE" {
                left.push(card);
            } else {
                put_all(file, [card])?;
            }
        }
        // Both are usually made of the same header, so that the next card with a value belongs to this keyword.
        let (entry, card) = if header.keys.is_empty() {
            let Some(card) = cards.next() else { break };
            (card, Some(card))
        } else {
            let Some(entry) = keys.next() else { break };
            if is_text(&entry.key) {
                // A mapping has one text of several, and the cards have all of them.
                let is_known = header.cards.iter().any(|card| card.key == entry.key);
                left.extend((!is_known).then_some(entry));
                continue;
            }
            (entry, cards.next_if(|card| card.key == entry.key))
        };
        if is_fixed(file, entry) {
            left.extend(card);
            continue;
        }
        let Entry { key, value, comment } = card.unwrap_or(entry);
        put(file, key, value, comment, Put::Set)?;
        if is_table && may_be_of_column(key) {
            left.extend(card);
        }
    }
    left.extend(cards);
    left.retain(|card| !header.was_compressed || !is_of_compression(&card.key));
    Ok(left)
}

/// End the header of a new HDU, with room for so many more cards, so that no data have to move when these come. All
/// cards are understood then, also those that came after somebody had a first look at the columns.
pub(super) fn end(file: &mut File, more: usize) -> Done {
    file.redefine()?;
    let there = file.layout.datastart - file.layout.headend;
    // The card END needs room too.
    let needed = i64::try_from(more)
        .unwrap_or(i64::MAX)
        .saturating_add(1)
        .saturating_mul(CARD);
    file.insert_blocks(whole_records(needed - there) / RECORD, Insert::Header)
}

/// Whether a keyword stands for text that no other text replaces.
fn is_text(key: &str) -> bool {
    matches!(key, "" | "HISTORY" | "COMMENT" | "CONTINUE")
}

/// Whether the schema of a table can have another value for a keyword, which the card then replaces.
fn may_be_of_column(key: &str) -> bool {
    key.starts_with('T') && key.ends_with(|c: char| c.is_ascii_digit())
}

/// Write a list of cards. A keyword that is there already gets the new value, except for those of comments, which come
/// behind the others. What follows from the data stays as it is.
pub fn put_all<'a>(file: &mut File, entries: impl IntoIterator<Item = &'a Entry>) -> Result<()> {
    for Entry { key, value, comment } in entries {
        if is_structural(key) {
            continue;
        }
        if let (Some(number), Value::Text(format)) = (number_in(key, "TFORM"), value)
            && !fits_layout(file, number, format)
        {
            continue;
        }
        match key.as_str() {
            "" | "HISTORY" | "COMMENT" => match value {
                Value::Text(text) => put_comment(file, key, text)?,
                Value::Nothing => put_comment(file, key, comment)?,
                _ => return Err(Error::Internal(format!("{key} text must be a str"))),
            },
            // The first card with this name goes on with the text of another keyword.
            "CONTINUE" => put(file, key, value, comment, Put::Add)?,
            _ => put(file, key, value, comment, Put::Set)?,
        }
    }
    Ok(())
}

/// The bytes of each card as a writer writes it. If its text is too long for one, there are more behind it, and the
/// header needs [`LONGSTRN`] then.
pub fn format(entries: &[Entry]) -> Result<Vec<Vec<u8>>> {
    let cannot = |fail| failed("Failed to write FITS header keywords", fail);
    let mut header = Vec::new();
    for text in [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    0",
        "END",
    ] {
        header.extend(format!("{text:80}").bytes());
    }
    header.resize(RECORD as usize, b' ');
    let mut file = File::new(b"", Storage::memory(header), true);
    file.begin().map_err(cannot)?;
    announce_long_texts(&mut file)?;
    let format = |entry @ Entry { key, value, comment }: &Entry| {
        let first = file.cards().len();
        match key.as_str() {
            "" | "HISTORY" | "COMMENT" => put_all(&mut file, [entry])?,
            _ => put(&mut file, key, value, comment, Put::Add)?,
        }
        Ok(file.cards()[first..].as_flattened().to_vec())
    };
    entries.iter().map(format).collect()
}

fn put_comment(file: &mut File, key: &str, text: &str) -> Result<()> {
    if text.is_empty() {
        let done = file.append(format!("{key:8}").as_bytes());
        return done.map_err(|fail| cannot_put(key, fail));
    }
    let name = if key.is_empty() { " " } else { key };
    file.add_comment(name, text.as_bytes())
        .map_err(|fail| cannot_put(key, fail))
}

/// Whether TFORM of a column can become this one without a change to the data, such as `J` for `1J`.
fn fits_layout(file: &mut File, number: usize, format: &str) -> bool {
    file.header.next = 0;
    let kind = file.kind().unwrap_or(IMAGE_HDU);
    let there = file.header.text(format!("TFORM{number}").as_bytes());
    errors::clear();
    match there {
        Ok(there) if kind != IMAGE_HDU => is_same_layout(&there, format.as_bytes(), kind == ASCII_TBL),
        _ => true,
    }
}

/// Whether two formats describe cells with the same bytes.
pub fn is_same_layout(a: &[u8], b: &[u8], is_ascii: bool) -> bool {
    let is_same = if is_ascii {
        matches!((formats::ascii(a), formats::ascii(b)), (Ok(a), Ok(b)) if (a.code, a.width) == (b.code, b.width))
    } else {
        // `PJ` and `QJ` differ in the size of their descriptors only.
        let is_long = |format: &[u8]| format.to_ascii_uppercase().contains(&b'Q');
        matches!((formats::binary(a), formats::binary(b)), (Ok(a), Ok(b)) if a == b) && is_long(a) == is_long(b)
    };
    errors::clear();
    is_same
}

/// Remove a keyword, or all lines of COMMENT or HISTORY.
pub fn remove(file: &mut File, key: &str) -> Result<()> {
    let at = file.find(key, 0);
    let mut at = at.ok_or_else(|| Error::Internal(format!("Header keyword not found: {key}")))?;
    let cannot = |fail| failed(format_args!("Failed to delete FITS header keyword: {key}"), fail);
    loop {
        remove_rest(file, at).and_then(|()| file.remove(at)).map_err(cannot)?;
        match file.find(key, at) {
            Some(next) if matches!(key, "COMMENT" | "HISTORY") => at = next,
            _ => return Ok(()),
        }
    }
}
