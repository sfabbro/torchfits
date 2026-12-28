//! PLIO_1, the line lists of IRAF for masks, section 10.4.3 of the FITS standard 4.0.
//!
//! A list is a program of 16-bit words. The highest four bits are an instruction, and the rest is its number. The
//! program keeps a value, which starts at 1, and writes runs of zeros or of this value from the first pixel to the
//! last.

/// Decode a tile of `pixels` pixels. None means that it is damaged.
pub fn decode(list: &[u8], pixels: usize) -> Option<Vec<i32>> {
    let (words, _) = list.as_chunks();
    let word = |at: usize| Some(usize::from(u16::from_be_bytes(*words.get(at)?)));
    // Short lists have their length in the third word. Newer ones have a negative number there, and then the length of
    // the header in the second word and the length of the list in the fourth and fifth.
    let (mut at, end) = match word(2)? {
        end @ 1..=0x7fff => (3, end),
        _ => (word(1)?, word(4)? << 15 | word(3)?),
    };
    if at > 0x7fff {
        return None;
    }
    // Nothing has to be written for a run of zeros. `x` is the next pixel.
    let (mut out, mut x, mut value) = (vec![0; pixels], 0, 1_i32);
    while at < end && x < pixels {
        let (instruction, number) = (word(at)? >> 12, word(at)? & 0xfff);
        at += 1;
        let after = x + number;
        let step = number as i32;
        match instruction {
            // a run of zeros
            0 => x = after,
            // the value is a new number, whose high bits are in the next word
            1 => {
                value = (word(at)? << 12 | number) as i32;
                at += 1;
            }
            2 => value = value.wrapping_add(step),
            3 => value = value.wrapping_sub(step),
            // a run of the value
            4 => {
                out[x..after.min(pixels)].fill(value);
                x = after;
            }
            // a run of zeros that ends with the value
            5 => {
                if number > 0 && after <= pixels {
                    out[after - 1] = value;
                }
                x = after;
            }
            // the value changes and is written once
            6 | 7 => {
                value = if instruction == 6 {
                    value.wrapping_add(step)
                } else {
                    value.wrapping_sub(step)
                };
                out[x] = value;
                x += 1;
            }
            _ => return None,
        }
    }
    Some(out)
}
