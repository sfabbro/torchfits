//! A short way to write a FITS file. Real ones consist of blocks of 2,880 bytes, most of them blanks, and whoever
//! changes such bytes at random hardly ever hits something that counts.
//!
//! A line for each card, and an empty line behind the last one:
//!
//! ```text
//! SIMPLE=T
//! BITPIX=16
//! NAXIS=1
//! NAXIS1=3
//! ```
//!
//! The value of `NAME=value` goes where the standard wants it, and any other line, also one with a blank behind the
//! `=`, is a card as it is. Behind the empty line come two bytes, the lowest one first, that say how many bytes of data
//! follow, and these bytes. Then the next HDU begins. A file ends with what it has: without the empty line, there is no
//! END, and with fewer bytes than those that were promised, the last block is cut.

const CARD: usize = 80;
const BLOCK: usize = 2880;
/// No case needs more cards.
const MOST_CARDS: usize = 5000;

/// The file that some bytes describe.
pub fn expand(mut short: &[u8]) -> Vec<u8> {
    let (mut file, mut cards) = (Vec::new(), 0);
    while !short.is_empty() && cards < MOST_CARDS {
        let line = short.iter().position(|&byte| byte == b'\n').unwrap_or(short.len());
        let (text, rest) = short.split_at(line);
        short = rest.split_first().map_or(rest, |(_, rest)| rest);
        cards += 1;
        if !text.is_empty() {
            file.extend(card(text));
            continue;
        }
        file.extend(card(b"END"));
        file.resize(file.len().next_multiple_of(BLOCK), b' ');
        let Some((&size, rest)) = short.split_first_chunk() else {
            break;
        };
        let size = usize::from(u16::from_le_bytes(size));
        let (data, rest) = rest.split_at(size.min(rest.len()));
        file.extend(data);
        if data.len() < size {
            break;
        }
        file.resize(file.len().next_multiple_of(BLOCK), 0);
        short = rest;
    }
    file
}

pub fn card(text: &[u8]) -> [u8; CARD] {
    let is_letter = |byte: &u8| byte.is_ascii_uppercase() || byte.is_ascii_digit() || b"-_".contains(byte);
    let name = text.iter().take_while(|byte| is_letter(byte)).count();
    let mut card = [b' '; CARD];
    let mut put = |at: usize, text: &[u8]| {
        let size = text.len().min(CARD - at);
        card[at..at + size].copy_from_slice(&text[..size]);
    };
    if (1..=8).contains(&name)
        && let Some(value) = text[name..].strip_prefix(b"=")
        && !value.starts_with(b" ")
    {
        put(0, &text[..name]);
        put(8, b"= ");
        let is_text = value.starts_with(b"'");
        put(
            if is_text {
                10
            } else {
                30_usize.saturating_sub(value.len()).max(10)
            },
            value,
        );
    } else {
        put(0, text);
    }
    card
}

/// The short form of a file, from which [`expand`] makes the same one if its cards are usual and its data are short.
pub fn shorten(file: &[u8]) -> Vec<u8> {
    let (mut short, mut at) = (Vec::new(), 0);
    while at < file.len() {
        let mut has_end = false;
        for bytes in file[at..].chunks(CARD) {
            at += bytes.len();
            let text = bytes.trim_ascii_end();
            if text == b"END" {
                has_end = true;
                break;
            }
            let value = text.get(10..).map(<[u8]>::trim_ascii_start);
            let usual = value.map(|value| [text[..8].trim_ascii_end(), b"=", value].concat());
            let is_usual = |usual: &Vec<u8>| card(usual)[..] == *bytes;
            // A blank card is a line with a blank.
            let line = usual
                .filter(is_usual)
                .unwrap_or_else(|| if text.is_empty() { b" ".into() } else { text.into() });
            short.extend(line);
            short.push(b'\n');
        }
        if !has_end {
            return short;
        }
        at = at.next_multiple_of(BLOCK).min(file.len());
        let is_next = |at: &usize| *at >= file.len() || file[*at..].starts_with(b"XTENSION");
        let end = (at..=file.len() + BLOCK)
            .step_by(BLOCK)
            .find(is_next)
            .unwrap_or(file.len())
            .min(file.len());
        let data = &file[at..end];
        let used = data.iter().rposition(|&byte| byte != 0).map_or(0, |last| last + 1);
        // The zeros at the end of the last block come back by themselves.
        let least = if data.len().is_multiple_of(BLOCK) {
            data.len().saturating_sub(BLOCK - 1)
        } else {
            data.len()
        };
        let used = &data[..used.max(least)];
        short.push(b'\n');
        short.extend((used.len() as u16).to_le_bytes());
        short.extend(used);
        at = end;
    }
    short
}
