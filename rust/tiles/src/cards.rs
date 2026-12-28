//! The header of an image as text, for whoever knows more about headers than this crate, for example where on the sky a
//! pixel is.
//!
//! In the file, a compressed image is a table. Its header has the cards of the image, those of the table, and those
//! that say how it is compressed. The cards that an image and a table both have are there twice: BITPIX is that of the
//! table, and ZBITPIX that of the image. Here, this becomes the header that the image had before.

use crate::Result;
use crate::fits::{CARD, Card, Header, Numbered, value};

/// The cards that a table has for itself, and what the compression adds to them.
const OF_TABLE: [&str; 23] = [
    "SIMPLE", "XTENSION", "BITPIX", "NAXIS", "PCOUNT", "GCOUNT", "GROUPS", "EXTEND", "TFIELDS", "THEAP", "CHECKSUM",
    "DATASUM", "ZSIMPLE", "ZTENSION", "ZBITPIX", "ZNAXIS", "ZPCOUNT", "ZGCOUNT", "ZIMAGE", "ZCMPTYPE", "ZMASKCMP",
    "ZQUANTIZ", "ZDITHER0",
];
/// The same for those with a number behind their name. Without one, they are about no axis, column or parameter, and so
/// they are cards of the image.
const NUMBERED: [&str; 20] = [
    "NAXIS", "TTYPE", "TFORM", "TUNIT", "TNULL", "TSCAL", "TZERO", "TDISP", "TBCOL", "TDIM", "TCTYP", "TCUNI", "TCRPX",
    "TCRVL", "TCDLT", "TRPOS", "ZNAXIS", "ZTILE", "ZNAME", "ZVAL",
];
/// Cards of the image that have another name in the table, and stay where they are.
const RENAMED: [(&str, &str); 4] = [
    ("ZEXTEND", "EXTEND"),
    ("ZBLOCKED", "BLOCKED"),
    ("ZHECKSUM", "CHECKSUM"),
    ("ZDATASUM", "DATASUM"),
];

/// All cards of an image and END, 80 characters for each of them. What is no ASCII in the file is a `?`.
pub(crate) fn text(header: &Header, is_compressed: bool) -> Result<String> {
    let mut cards = match is_compressed {
        true => of_compressed(header)?,
        false => header.cards().to_vec(),
    };
    cards.push(card("END"));
    let characters = cards.as_flattened().iter();
    let characters = characters.map(|&byte| if matches!(byte, b' '..=b'~') { byte.into() } else { '?' });
    Ok(characters.collect())
}

/// The cards of an image whose header in the file is that of a table.
fn of_compressed(header: &Header) -> Result<Vec<Card>> {
    let first = |name: &str, to: &str| {
        let mut cards = header.cards().iter();
        cards
            .find(|card| value(card, name).is_some())
            .map(|card| renamed(card, to))
    };
    let was_primary = header.text("ZSIMPLE").is_some();
    let mut cards = vec![match (header.text("ZTENSION"), first("ZTENSION", "XTENSION")) {
        _ if was_primary => first("ZSIMPLE", "SIMPLE").expect("this card has a value"),
        (Some("IMAGE"), Some(card)) => card,
        _ => card("XTENSION= 'IMAGE   '"),
    }];
    cards.extend(first("ZBITPIX", "BITPIX"));
    cards.extend(first("ZNAXIS", "NAXIS"));
    for axis in 1..=header.size("ZNAXIS", None)?.min(999) as usize {
        cards.extend(first(&Numbered::new("ZNAXIS", axis), &Numbered::new("NAXIS", axis)));
    }
    if !was_primary {
        cards.push(first("ZPCOUNT", "PCOUNT").unwrap_or(card("PCOUNT  =                    0")));
        cards.push(first("ZGCOUNT", "GCOUNT").unwrap_or(card("GCOUNT  =                    1")));
    }
    // For a compressed image, ZBLANK marks missing pixels, or a column with this name.
    let bitpix = header
        .first_integer("ZBITPIX")
        .filter(|bitpix| (8..=64).contains(bitpix));
    let has_blank = header.values("BLANK").next().is_some();
    let of_integers = bitpix.filter(|_| !has_blank);
    let mut is_dropped = false;
    for one in header.cards() {
        let name = name_of(one);
        // Such a card goes on with the text of the one before it.
        if name != "CONTINUE" {
            let is_generic = name == "EXTNAME" && value(one, name) == Some("'COMPRESSED_IMAGE'");
            let (word, number) = name.split_at(name.trim_end_matches(|c: char| c.is_ascii_digit()).len());
            let is_of_column = NUMBERED.contains(&word) && number.starts_with(|c| c != '0');
            let is_of_table = OF_TABLE.contains(&name) || is_of_column;
            is_dropped = is_generic || is_of_table || matches!(name, "ZBLANK" | "ZSCALE" | "ZZERO");
        }
        if let Some((_, to)) = RENAMED.iter().find(|(from, _)| *from == name) {
            cards.push(renamed(one, to));
        } else if name == "ZBLANK" && of_integers.is_some() {
            cards.push(renamed(one, "BLANK"));
        } else if !is_dropped {
            cards.push(*one);
        }
    }
    let has_column = || header.columns().is_ok_and(|columns| columns.contains_key("ZBLANK"));
    if let Some(bitpix) = of_integers
        && header.values("ZBLANK").next().is_none()
        && has_column()
    {
        // The header does not say which number the missing pixels had. Everybody takes the lowest one.
        cards.push(card(&format!("BLANK   = {:>20}", -1_i128 << (bitpix - 1))));
    }
    Ok(cards)
}

/// The name of a card, which is empty if nobody could write it.
fn name_of(card: &Card) -> &str {
    let name = card[..8].split(|byte| b" =".contains(byte)).next().unwrap_or_default();
    std::str::from_utf8(name).unwrap_or_default()
}

fn card(text: &str) -> Card {
    let mut card = [b' '; CARD];
    card[..text.len()].copy_from_slice(text.as_bytes());
    card
}

/// The same card with another name.
fn renamed(from: &Card, name: &str) -> Card {
    let mut to = *from;
    to[..8].fill(b' ');
    to[..name.len()].copy_from_slice(name.as_bytes());
    to
}
