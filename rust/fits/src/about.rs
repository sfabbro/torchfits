//! Questions about an HDU.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashSet};

use bolide_base::{Error, Result};
use torchfits_compat::cards::Card;
use torchfits_compat::{cards as raw, status};
use torchfits_tiles::layout::MOST_AXES;

use crate::cards::{self, Entry, Raw};
use crate::fits::{Fits, Hdu, Kind};
use crate::tables::packed;

/// The type of an HDU, as torchfits calls it.
pub fn kind(hdu: &Hdu) -> &'static str {
    match hdu.kind {
        Kind::Image if has_groups(hdu) => "RANDOM_GROUPS",
        Kind::Image | Kind::CompressedImage => "IMAGE",
        Kind::AsciiTable => "ASCII_TABLE",
        Kind::BinaryTable => "BINARY_TABLE",
    }
}

/// Whether this is no image, but random groups. They are in the first HDU, and say so with a first axis of 0.
fn has_groups(hdu: &Hdu) -> bool {
    let is_true = |value: Vec<u8>| raw::logical(&value).unwrap_or(false);
    hdu.index == 0 && hdu.axes.first() == Some(&0) && hdu.value(b"GROUPS").is_some_and(is_true)
}

/// BITPIX and the axes of an image, in the order of NAXISn.
pub fn image(hdu: &Hdu) -> Result<(i32, &[i64])> {
    if hdu.kind == Kind::Image && has_groups(hdu) {
        return Err(Error::File(
            "Random Groups FITS images (GROUPS=T) are not a single image: read them with torchfits.read(path, hdu=0), \
             which returns torchfits.hdu.RandomGroups"
                .into(),
        ));
    }
    // The number of axes counts as 0 where its value is missing, which is no answer to give here.
    if !hdu.is_image() || hdu.kind == Kind::Image && hdu.integer(b"NAXIS").is_none() {
        return Err(Error::File("Could not read image parameters".into()));
    }
    let axes = &hdu.axes[..];
    if axes.len() > MOST_AXES {
        let text = format!("an image can have at most {MOST_AXES} axes; got NAXIS={}", axes.len());
        return Err(Error::File(text));
    }
    Ok((hdu.bitpix, axes))
}

/// An image in tiles is a table too: each row holds a tile.
fn table<'a>(hdu: &'a Hdu, reader: &str) -> Result<&'a Hdu> {
    if hdu.kind == Kind::Image {
        let why = status::text(status::NOT_TABLE);
        return Err(Error::File(format!("{reader} (HDU must be a table): {why}")));
    }
    Ok(hdu)
}

/// Whether each row of a table holds a tile of another table, which is the one that a user wants to know about.
pub fn is_packed(hdu: &Hdu) -> bool {
    hdu.kind == Kind::BinaryTable
        && hdu
            .value(b"ZTABLE")
            .is_some_and(|value| raw::logical(&value).unwrap_or(false))
}

/// The cards of the image or the table that a user reads, without END. In the file, a compressed one is a table that has
/// cards for itself too, and other names for some of those that it was made from.
pub fn cards_of(hdu: &Hdu) -> Result<Cow<'_, [Card]>> {
    let cards = hdu.header.cards();
    let restored = if hdu.kind == Kind::CompressedImage {
        torchfits_tiles::cards::of_image(cards)
            .map_err(|why| Error::Argument(format!("corrupt compressed image: {why}")))
    } else if is_packed(hdu) {
        packed::plain_cards(cards)
    } else {
        return Ok(cards.into());
    };
    restored.map(Cow::from).map_err(|why| {
        Error::Argument(format!(
            "the header of HDU {} is damaged ({}): decompress=False gives its cards as they are in the file",
            hdu.index,
            why.text()
        ))
    })
}

/// The codec of a compressed image, as its header says, or those of the columns of a compressed table.
pub fn codec(hdu: &Hdu) -> Option<String> {
    let text = |name: &str| Some(printable(&hdu.string(name.as_bytes())?));
    if hdu.kind == Kind::CompressedImage {
        return text("ZCMPTYPE");
    }
    let columns = if is_packed(hdu) { hdu.columns.len() } else { 0 };
    let codecs: BTreeSet<_> = (1..=columns)
        .filter_map(|column| text(&format!("ZCTYP{column}")))
        .collect();
    Some(codecs.into_iter().collect::<Vec<_>>().join(", ")).filter(|codecs| !codecs.is_empty())
}

/// How many rows a table has. A compressed one has those of the table that it holds.
pub fn rows(hdu: &Hdu, reader: &str) -> Result<i64> {
    let stored = table(hdu, reader)?.rows;
    if !is_packed(hdu) {
        return Ok(stored);
    }
    let rows = hdu.integer(b"ZNAXIS2").filter(|&rows| rows >= 0);
    rows.ok_or_else(|| packed::corrupt("missing ZNAXIS2 keyword"))
}

/// The number of the HDU that a user wants to see who does not say which one: the first with pixels, or the first
/// table, or the first image without pixels that says what shape it has.
pub fn first_with_data(fits: &Fits) -> Result<Option<i64>> {
    const COMPRESSED: [&[u8]; 5] = [b"ZIMAGE", b"ZCMPTYPE", b"ZBITPIX", b"ZNAXIS", b"ZTILE1"];
    let (mut table, mut empty) = (None, None);
    for number in 0.. {
        let Some(hdu) = fits.hdu_if_there(number)? else { break };
        match kind(&hdu) {
            "IMAGE" => {
                let is_empty = hdu.axes.contains(&0) || hdu.axes.is_empty() || hdu.axes.len() > MOST_AXES;
                if !is_empty {
                    return Ok(Some(number));
                }
                if hdu.axes.len() > 1 && empty.is_none() {
                    empty = Some(number);
                }
            }
            "RANDOM_GROUPS" => return Ok(Some(number)),
            // The tiles of an image, but nobody could understand them. Whoever reads them gets to know why.
            _ if COMPRESSED.iter().any(|name| hdu.header.find(name, 0).is_some()) => return Ok(Some(number)),
            _ => table = table.or(Some(number)),
        }
    }
    // The image can be in what the file lacks, and then this is an error.
    fits.count()?;
    Ok(table.or(empty))
}

/// What is in an HDU, for somebody who wants to choose one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    /// See [`Hdu::name`]. What is no text there has other characters in its place.
    pub name: Option<String>,
    /// EXTVER, or 1.
    pub version: i64,
    /// The same as [`kind`] says.
    pub kind: &'static str,
    /// The sides of an image, the fastest axis last, or the rows and the columns of a table. An image without pixels
    /// has none.
    pub shape: Vec<i64>,
    /// The type that holds all values of an image, or None if nobody can read it.
    pub values: Option<String>,
    /// The codec of a compressed image, or those of the columns of a compressed table.
    pub codec: Option<String>,
}

/// What is in all HDUs of a file. If one of them is damaged, there are only those before it, and what is wrong with it.
pub fn contents(fits: &Fits) -> Result<(Vec<Content>, Option<String>)> {
    let mut all = Vec::new();
    while let Some(hdu) = fits.hdu_if_there(all.len() as i64)? {
        match content(fits, all.len() as i64, &hdu) {
            Ok(content) => all.push(content),
            Err(why) => {
                let path = fits.file().map(|file| format!(" of {}", file.path().display()));
                let wrong = format!("HDU {}{} is damaged ({why})", all.len(), path.unwrap_or_default());
                return Ok((all, Some(wrong)));
            }
        }
    }
    Ok((all, fits.count().err().map(|why| why.text().to_owned())))
}

fn content(fits: &Fits, number: i64, hdu: &Hdu) -> Result<Content> {
    let (mut values, mut codec) = (None, codec(hdu));
    let shape = if hdu.is_image() {
        let is_empty = hdu.axes.contains(&0);
        let known = if is_empty { None } else { fits.type_of_values(number)? };
        if let Some((of_pixels, tiles)) = known {
            codec = tiles.map(|codec| codec.to_string_lossy().into_owned());
            values = Some(of_pixels.to_string());
        }
        if is_empty {
            Vec::new()
        } else {
            hdu.axes.iter().rev().copied().collect()
        }
    } else {
        let columns = columns(hdu, "read_table_info")?.names.len();
        vec![rows(hdu, "read_nrows")?, columns as i64]
    };
    Ok(Content {
        name: hdu.name().map(|name| String::from_utf8_lossy(&name).into_owned()),
        version: hdu.version(),
        kind: kind(hdu),
        shape,
        values,
        codec,
    })
}

/// The names of the columns, and their formats.
pub struct Columns {
    /// What users call them, from the first column on.
    pub names: Vec<String>,
    /// TFORM of each of them, or ZFORM if the table is compressed.
    pub formats: Vec<String>,
}

/// The columns of a table as a user knows them. `reader` is who asks, for the message.
pub fn columns<'a>(hdu: &'a Hdu, reader: &str) -> Result<&'a Columns> {
    Ok(table(hdu, reader)?.names.get_or_init(|| find_columns(hdu)))
}

fn find_columns(hdu: &Hdu) -> Columns {
    let (count, cards) = (hdu.columns.len(), hdu.header.cards());
    // The numbers are read as the last TFORM says.
    let formats = match is_packed(hdu) {
        true => texts_of_columns(cards, b"ZFORM", count, false),
        false => texts_of_columns(cards, b"TFORM", count, true),
    };
    Columns {
        names: names(cards, count),
        formats,
    }
}

/// What users call the columns of a table with these cards. If a TTYPE comes twice, the first one counts.
pub(crate) fn names(cards: &[Card], count: usize) -> Vec<String> {
    complete(texts_of_columns(cards, b"TTYPE", count, false))
}

/// The strings on the cards with this name and the number of a column, of which the first or the last one counts.
fn texts_of_columns(cards: &[Card], name: &[u8; 5], count: usize, is_last: bool) -> Vec<String> {
    let mut texts = vec![None; count];
    for card in cards.iter().filter(|card| card.starts_with(name)) {
        let place = number_in_name(card).and_then(|number| texts.get_mut(number - 1));
        if let Some(place) = place.filter(|place| is_last || place.is_none()) {
            *place = Some(text_of(card));
        }
    }
    texts.into_iter().map(Option::unwrap_or_default).collect()
}

/// The number of the column that a card is about, whose name is five letters and a number from 1 on.
pub(crate) fn number_in_name(card: &Card) -> Option<usize> {
    let name = torchfits_compat::header::name(card);
    let digits = name.get(5..)?;
    let is_number =
        !digits.is_empty() && digits.len() <= 3 && digits[0] != b'0' && digits.iter().all(u8::is_ascii_digit);
    is_number.then(|| digits.iter().fold(0, |number, c| number * 10 + usize::from(c - b'0')))
}

/// The string on a card, without what no header may hold.
fn text_of(card: &Card) -> String {
    // A usual card has nothing but this string.
    if let Some(rest) = card[8..].strip_prefix(b"= '")
        && let Some(end) = rest.iter().position(|&c| c == b'\'')
        && rest.get(end + 1) == Some(&b' ')
        && rest[..end].iter().all(|c| (b' '..=b'~').contains(c))
        && let Ok(text) = std::str::from_utf8(&rest[..end])
    {
        return text.trim_end_matches(' ').to_owned();
    }
    let value = raw::parse(raw::text(card)).and_then(|(value, _)| raw::string(&value));
    printable(&value.unwrap_or_default()).trim_end_matches(' ').to_owned()
}

/// Text without the bytes that no header may hold.
pub fn printable(text: &[u8]) -> String {
    text.iter()
        .filter(|c| (b' '..=b'~').contains(c))
        .map(|&c| c as char)
        .collect()
}

/// The names of all columns, if these are the ones in the file. Such a name belongs to the first column that has it.
/// Any other column is called COL and its number, or if that is the name of another one, COL7_1, COL7_2 and so on.
pub(crate) fn complete(mut names: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::with_capacity(names.len());
    if names.iter().all(|name| !name.is_empty() && seen.insert(&name[..])) {
        return names;
    }
    let mut taken: HashSet<String> = names.iter().cloned().collect();
    let mut seen = HashSet::new();
    for (name, number) in names.iter_mut().zip(1..) {
        if name.is_empty() || !seen.insert(name.clone()) {
            let made = format!("COL{number}");
            let more = (1..).map(|more| format!("{made}_{more}"));
            let mut all = std::iter::once(made.clone()).chain(more);
            *name = all.find(|name| !taken.contains(name)).unwrap_or_default();
            taken.insert(name.clone());
        }
    }
    names
}

/// How the numbers of an image become its values.
pub struct Scale {
    /// Whether the values differ from the numbers in the file, or some of them are missing.
    pub changes: bool,
    /// Whether everything that the header says could be read.
    pub is_sound: bool,
    /// What the integers of an image are multiplied with. For an image of floats it is 1 here, whatever the header
    /// says.
    pub scale: f64,
    /// What is added to them after that, or 0.
    pub zero: f64,
    /// Whether BLANK marks missing pixels.
    pub has_blank: bool,
}

/// How the integers of this image become its values.
pub fn scale(hdu: &Hdu) -> Scale {
    let mut out = Scale {
        changes: false,
        is_sound: true,
        scale: 1.0,
        zero: 0.0,
        has_blank: false,
    };
    // Pixels are read with the scale that was found when the header was understood. That took a card that is no number
    // for 1 or 0, and an empty one for 0.
    let pixels = if hdu.kind == Kind::Image {
        hdu.columns.get(1)
    } else {
        None
    };
    (out.scale, out.zero) = pixels.map_or((hdu.scale, hdu.zero), |pixels| (pixels.tscale, pixels.tzero));
    // Only an integer marks missing pixels, and only among integers. For a plain image the last card counts, and for a
    // compressed one the first.
    out.has_blank = match pixels {
        _ if hdu.bitpix < 0 => false,
        Some(pixels) => {
            pixels.tnull != torchfits_compat::structure::NULL_UNDEFINED
                && (pixels.tnull != 0 || last_blank_has_value(hdu))
        }
        None => hdu
            .value(b"BLANK")
            .is_some_and(|value| raw::kind(&value) == Ok(raw::Kind::Integer)),
    };
    out.changes = out.has_blank || out.scale != 1.0 || out.zero != 0.0;
    let is_unreadable = |name: &[u8]| {
        hdu.value(name).is_some_and(|value| {
            let read = if hdu.kind == Kind::Image {
                raw::real_f64
            } else {
                raw::real
            };
            read(&value).is_err()
        })
    };
    out.is_sound = !(out.scale == 1.0 && is_unreadable(b"BSCALE") || out.zero == 0.0 && is_unreadable(b"BZERO"));
    out
}

fn last_blank_has_value(hdu: &Hdu) -> bool {
    let cards = hdu.header.cards();
    let last = cards.iter().rev().find(|card| card.starts_with(b"BLANK   "));
    last.is_some_and(|card| raw::parse(raw::text(card)).is_ok_and(|(value, _)| !value.is_empty()))
}

/// The name that a card shows for this one.
fn name_in(key: &str) -> &str {
    let name = key.trim_matches(' ');
    match name.split_at_checked(8) {
        Some((start, rest)) if !rest.is_empty() && start.eq_ignore_ascii_case("HIERARCH") => {
            rest.trim_start_matches(' ')
        }
        _ => name,
    }
}

/// As much of the text of a header as [`keywords`] needs to find these. Most of a long header is something else.
pub fn text_with(cards: &[Card], keys: &[&str]) -> String {
    let names: Vec<&str> = keys.iter().map(|key| name_in(key)).collect();
    cards::text_with(cards, &names)
}

/// The entries for some keywords, in the order of `keys`. Blanks around a name do not count, nor does `HIERARCH` before
/// it, and small letters find capitals if nothing else has that name. A keyword that is not there is an error unless
/// `missing_ok`.
pub fn keywords<'a, 'k>(text: &'a str, keys: &[&'k str], missing_ok: bool) -> Result<Vec<(&'k str, Entry<'a>)>> {
    struct Wanted<'a, 'k> {
        name: &'k str,
        exact: Option<Raw<'a>>,
        similar: Option<Raw<'a>>,
    }
    let mut wanted = Vec::with_capacity(keys.len());
    for key in keys {
        if key.contains(['*', '?', '#']) {
            return Err(Error::Argument(format!(
                "read_keys: keyword names cannot contain '*', '?' or '#': {key}"
            )));
        }
        wanted.push(Wanted {
            name: name_in(key),
            exact: None,
            similar: None,
        });
    }
    // The keywords whose card can still change.
    let mut open = wanted.len();
    for card in if wanted.is_empty() {
        cards::read("")
    } else {
        cards::read(text)
    } {
        let shows_last = cards::shows_last(card.key);
        for wanted in &mut wanted {
            if card.key == wanted.name {
                if shows_last {
                    wanted.exact = Some(card);
                } else if wanted.exact.is_none() {
                    wanted.exact = Some(card);
                    open -= 1;
                }
            } else if wanted.exact.is_none() && card.key.eq_ignore_ascii_case(wanted.name) {
                let is_later = wanted.similar.is_some_and(|known| shows_last && known.key == card.key);
                if wanted.similar.is_none() || is_later {
                    wanted.similar = Some(card);
                }
            }
        }
        if open == 0 {
            break;
        }
    }
    let mut out = Vec::with_capacity(keys.len());
    for (key, wanted) in keys.iter().zip(wanted) {
        match wanted.exact.or(wanted.similar) {
            Some(card) => out.push((*key, card.entry())),
            None if missing_ok => {}
            None => return Err(Error::File(format!("read_keys: keyword not found: {key}"))),
        }
    }
    Ok(out)
}
