//! The header of an image as text, for whoever knows more about headers than this crate, for example where on the sky a
//! pixel is.
//!
//! In the file, a compressed image is a table. Its header has the cards of the image, those of the table, and those
//! that say how it is compressed. The cards that an image and a table both have are there twice: BITPIX is that of the
//! table, and ZBITPIX that of the image. Here, this becomes the header that the image had before.

use crate::fits::{CARD, Card, Header, Numbered, integer, unquoted, value};
use crate::{Result, file_error};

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
        true => of_image(header.cards())?,
        false => header.cards().to_vec(),
    };
    cards.push(card("END"));
    let characters = cards.as_flattened().iter();
    let characters = characters.map(|&byte| if matches!(byte, b' '..=b'~') { byte.into() } else { '?' });
    Ok(characters.collect())
}

/// The cards that an image had before it was compressed, from those of the table that holds its tiles. Both are without
/// END.
pub fn of_image(table: &[Card]) -> Result<Vec<Card>> {
    let first = |name: &str| table.iter().find_map(|card| Some((card, value(card, name)?)));
    let text_of = |value| Some(unquoted(value).trim()).filter(|text| !text.is_empty());
    let text = |name: &str| text_of(first(name)?.1);
    let needed = |name: &str, to: &str| -> Result<(Card, i64)> {
        let found = first(name).and_then(|(card, value)| Some((card, text_of(value)?)));
        let (card, value) = found.ok_or_else(|| file_error!("{name} is missing"))?;
        Ok((renamed(card, to), integer(name, value)?))
    };
    let was_primary = text("ZSIMPLE").is_some();
    let mut cards = vec![match (text("ZTENSION"), first("ZTENSION")) {
        _ if was_primary => renamed(first("ZSIMPLE").expect("this card has a value").0, "SIMPLE"),
        (Some("IMAGE"), Some((card, _))) => renamed(card, "XTENSION"),
        _ => card("XTENSION= 'IMAGE   '"),
    }];
    let (card_of_type, bitpix) = needed("ZBITPIX", "BITPIX")?;
    let (card_of_axes, axes) = needed("ZNAXIS", "NAXIS")?;
    cards.extend([card_of_type, card_of_axes]);
    for axis in 1..=axes.clamp(0, 999) as usize {
        cards.push(needed(&Numbered::new("ZNAXIS", axis), &Numbered::new("NAXIS", axis))?.0);
    }
    if !was_primary {
        let count = |name: &str, to: &str, usual: &str| first(name).map_or(card(usual), |(card, _)| renamed(card, to));
        cards.push(count("ZPCOUNT", "PCOUNT", "PCOUNT  =                    0"));
        cards.push(count("ZGCOUNT", "GCOUNT", "GCOUNT  =                    1"));
    }
    // For a compressed image, ZBLANK marks missing pixels, or a column with this name.
    let of_integers = ((8..=64).contains(&bitpix) && first("BLANK").is_none()).then_some(bitpix);
    let mut is_dropped = false;
    for one in table {
        let name = name_of(one);
        // Such a card goes on with the text of the one before it.
        if name != "CONTINUE" {
            let is_generic = name == "EXTNAME" && value(one, name) == Some("'COMPRESSED_IMAGE'");
            let (word, number) = name.split_at(name.trim_end_matches(|c: char| c.is_ascii_digit()).len());
            let is_of_column = NUMBERED.contains(&word) && number.starts_with(|c| c != '0');
            let is_of_table = OF_TABLE.contains(&name) || is_of_column;
            // Of these, the first card counts for a compressed image, but the last one for any other.
            let is_repeated = matches!(name, "BSCALE" | "BZERO" | "BLANK")
                && first(name).is_some_and(|(card, _)| !std::ptr::eq(card, one));
            is_dropped = is_generic || is_of_table || is_repeated || matches!(name, "ZBLANK" | "ZSCALE" | "ZZERO");
        }
        if let Some((_, to)) = RENAMED.iter().find(|(from, _)| *from == name) {
            cards.push(renamed(one, to));
        } else if name == "ZBLANK" && of_integers.is_some() {
            cards.push(renamed(one, "BLANK"));
        } else if !is_dropped {
            cards.push(*one);
        }
    }
    let is_column = |card: &Card| {
        let name = name_of(card);
        let title = value(card, name).filter(|_| name.starts_with("TTYPE"));
        title.is_some_and(|title| unquoted(title).trim().eq_ignore_ascii_case("ZBLANK"))
    };
    if let Some(bitpix) = of_integers
        && first("ZBLANK").is_none()
        && table.iter().any(is_column)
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
