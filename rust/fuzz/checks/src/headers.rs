//! Cards and headers. Several parsers read them, and all of them have to understand the same.

use std::sync::Arc;

use torchfits::cards::{self as shown, Value};
use torchfits::{Fits, about};
use torchfits_compat::cards::{self, Card};
use torchfits_compat::header;
use torchfits_tiles::disk::Disk;
use torchfits_tiles::fits::Header;

use crate::limits::{USUAL, within};
use crate::{Choices, short};

/// The cards of a header, one for each line of the case.
pub fn cards(bytes: &[u8]) {
    let cards: Vec<Card> = bytes.split(|&byte| byte == b'\n').take(200).map(short::card).collect();
    for card in &cards {
        one_card(card);
    }
    // The ways to show all of them, and what a text tells about them.
    let text = shown::text(&cards).into_owned();
    let whole = shown::whole_text(&cards);
    assert!(text.is_ascii() && whole.is_ascii());
    let entries: Vec<_> = shown::read(&text).map(|card| card.entry()).collect();
    let again: Vec<_> = shown::read(&text).map(|card| card.entry()).collect();
    assert!(format!("{entries:?}") == format!("{again:?}"));
    let keys: Vec<&str> = entries
        .iter()
        .map(|entry| entry.key)
        // Whoever asks for a name with HIERARCH in front means the name behind it.
        .filter(|key| !key.is_empty() && !key.to_ascii_uppercase().starts_with("HIERARCH"))
        .take(20)
        .collect();
    if let Ok(found) = about::keywords(&text, &keys, true) {
        for (key, entry) in found {
            let has_key = |other: &&shown::Entry| other.key == key;
            let first = if shown::shows_last(key) {
                entries.iter().rfind(has_key)
            } else {
                entries.iter().find(has_key)
            };
            assert_eq!(format!("{:?}", Some(&entry)), format!("{first:?}"), "{key}");
        }
    }
    // The first card with a name, wherever the search begins.
    let header = header::Header::new(cards.clone());
    for card in cards.iter().take(20) {
        let name = header::name(card);
        // With wildcards, and with HIERARCH, other cards count as well.
        let is_special = name.is_empty() || name.iter().any(|byte| b"?*# ".contains(byte));
        if is_special || name.to_ascii_uppercase().starts_with(b"HIERARCH") {
            continue;
        }
        let slow = |from: usize| (from..cards.len()).find(|&at| header::name(&cards[at]).eq_ignore_ascii_case(name));
        for from in [0, 1, cards.len() / 2, cards.len()] {
            assert_eq!(
                header.find(name, from),
                slow(from),
                "{:?} from card {from} on",
                String::from_utf8_lossy(name)
            );
        }
    }
}

/// What a single card means, also after somebody has written the same once more.
fn one_card(card: &Card) {
    let text = cards::text(card);
    let Ok((value, comment)) = cards::parse(text) else {
        return;
    };
    assert!(comment.len() <= text.len());
    if let Ok(string) = cards::string(&value) {
        let quoted = cards::quote(&string);
        // Blanks at the end do not count, and a long text is cut. Quotes take the room of two letters.
        let room = string.len() + string.iter().filter(|&&letter| letter == b'\'').count();
        if room < 60 && string.is_ascii() && !string.iter().any(u8::is_ascii_control) {
            assert_eq!(
                cards::string(&quoted),
                Ok(cards::without_blanks_at_end(&string).to_vec())
            );
        }
    }
    let real = cards::real(&value);
    if let Ok(number) = real
        && number.is_finite()
        && !value.starts_with(b"'")
        && let Ok(written) = cards::exactly(number)
    {
        assert_eq!(
            cards::real(&written).map(f64::to_bits),
            Ok(number.to_bits()),
            "{number} is written wrong"
        );
        let made = cards::make(b"SOMETHIN", &written, b"about it").expect("a number fits on a card");
        let (again, _) = cards::parse(&made).expect("what was written can be read");
        assert_eq!(cards::real(&again).map(f64::to_bits), Ok(number.to_bits()));
    }
    let _ = (
        cards::integer(&value),
        cards::unsigned(&value),
        cards::logical(&value),
        cards::real32(&value),
    );
    // What Python shows is the same number.
    let key = std::str::from_utf8(cards::name(text)).unwrap_or("");
    let written = std::str::from_utf8(&value).unwrap_or("");
    if !written.is_empty() && cards::kind(&value).is_ok() {
        match shown::value(written, key).0 {
            Value::Integer(number) => assert_eq!(cards::integer(&value), Ok(number), "{written}"),
            Value::Real(number) if real.is_ok() => {
                assert_eq!(real.map(f64::to_bits), Ok(number.to_bits()), "{written}");
            }
            Value::Logical(yes) => assert_eq!(cards::logical(&value), Ok(yes), "{written}"),
            _ => {}
        }
    }
}

/// Where the data of an HDU that begins at this byte are, and whether it is an image, by the core.
fn core(disk: &Disk, start: u64) -> torchfits_tiles::Result<(u64, u64, bool)> {
    let header = Header::read(disk, start)?;
    Ok((start + header.size, header.next(disk, start)?, header.is_image()))
}

/// Whether a card that every header needs is not written as the standard wants it. CFITSIO makes something of most of
/// these, such as no axes of `NAXIS =T`, and the core says that it cannot read them.
fn has_odd_start(cards: &[u8]) -> bool {
    const NEEDED: [&[u8]; 6] = [b"SIMPLE", b"XTENSION", b"BITPIX", b"NAXIS", b"PCOUNT", b"GCOUNT"];
    let (cards, _) = cards.as_chunks::<80>();
    cards
        .iter()
        .any(|card| NEEDED.iter().any(|name| card.starts_with(name)) && &card[8..10] != b"= ")
}

fn has_hierarch(cards: &[u8]) -> bool {
    cards.chunks(80).any(|card| card.starts_with(b"HIERARCH "))
}

/// The places of the HDUs of a file, by everybody who looks for them.
pub fn headers(bytes: &[u8]) {
    let file = short::expand(bytes);
    let disk = Disk::from_memory(Arc::new(file.clone()));
    let most = USUAL + 100 * file.len();
    within(most, || {
        let fits = Fits::in_memory(file.clone());
        let mut starts = Vec::new();
        while let Ok(Some(hdu)) = fits.hdu_if_there(starts.len() as i64) {
            starts.push(hdu.start);
            assert!(
                hdu.data.start > hdu.start && hdu.data.end >= hdu.data.start,
                "{:?}",
                hdu.data
            );
            let core = core(&disk, hdu.start);
            let ours = (hdu.data.start, hdu.data.end, hdu.is_image());
            // The core refuses a value that is no text, whatever its first letter says, a count that is no number, a
            // size that no file can have, and a header whose last block is cut. It does not know that its names can
            // stand behind HIERARCH as well.
            let cards = file
                .get(hdu.start as usize..hdu.data.start as usize)
                .unwrap_or_default();
            let refuses = |why: &str| {
                ["= ? is not a count", "larger than any file"]
                    .iter()
                    .any(|part| why.contains(part))
            };
            let can_differ = !cards.is_ascii()
                || cards.is_empty()
                || hdu.data.end == i64::MAX as u64
                || has_hierarch(cards)
                || core.is_err() && has_odd_start(cards)
                || matches!(&core, Err(error) if refuses(&error.to_string()));
            if !can_differ && (hdu.is_image() || core.is_ok()) {
                assert_eq!(core, Ok(ours), "HDU {}", hdu.index);
            }
            if starts.len() > 50 {
                return;
            }
        }
        // What only one of them can read.
        let end = starts
            .last()
            .map_or(0, |_| fits.hdu(starts.len() as i64 - 1, "").unwrap().data.end);
        if end < file.len() as u64
            && core(&disk, end).is_ok()
            && Header::read(&disk, end).is_ok_and(|header| !header.is_table)
        {
            let why = fits
                .hdu(starts.len() as i64, "")
                .map(|_| ())
                .expect_err("that was the last one")
                .to_string();
            // The core never looks at the names of the other cards, nor behind HIERARCH.
            let cards = Header::read(&disk, end).map(|header| file[end as usize..][..header.size as usize].to_vec());
            assert!(
                why.contains("illegal character")
                    || why.contains("no closing quote")
                    || has_hierarch(&cards.unwrap_or_default()),
                "only the core can read the image at byte {end}: {why}"
            );
        }
        // The last one first, so that nobody has read the headers before it as a whole.
        let others = Fits::in_memory(file.clone());
        for (number, &start) in starts.iter().enumerate().rev() {
            assert_eq!(
                others.hdu(number as i64, "").map(|hdu| hdu.start),
                Ok(start),
                "HDU {number}"
            );
        }
        let count = Fits::in_memory(file.clone()).count();
        assert_eq!(count.unwrap_or(starts.len()), starts.len());
        assert_eq!(fits.count().unwrap_or(starts.len()), starts.len());
    });
}

/// Names that users give to files, columns and HDUs.
pub fn names(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (from, count) = (choices.below(300), choices.below(5));
    let text = String::from_utf8_lossy(choices.rest());
    let _ = torchfits::names::parse(&text).map(|name| drop(format!("{name:?}")));
    let _ = torchfits::names::is_plain(&text);
    let _ = torchfits::names::refuse_programs(&text);
    let _ = torchfits_compat::names::Existing::parse(text.as_bytes()).is_ok();
    let _ = torchfits_compat::names::New::parse(text.as_bytes()).is_ok();
    let (template, name) = bytes.split_at(from.min(bytes.len()));
    if template.len() < 80 && name.len() < 80 {
        let (is_match, is_exact) = header::matches(template, name, count % 2 == 1);
        assert!(is_match || !is_exact);
        if !name.is_empty() && !name.iter().any(|byte| b"?*#\\".contains(byte)) {
            assert_eq!(header::matches(name, name, true), (true, true));
        }
    }
}
