//! Numbers as text, and the texts that say what a column has.

use bolide_base::DType;
use bolide_base::arrow::{Lent, Values as InArrow};
use torchfits::Fits;
use torchfits::tables::{Choice, Values};
use torchfits::writing::tables::Format;
use torchfits_compat::{cards, decimal, formats};
use torchfits_text::csv;

use crate::limits::{USUAL, within};
use crate::{Choices, short, tables};

/// Text that becomes a number, and numbers that become text.
pub fn numbers(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    match choices.below(3) {
        0 => choices
            .rest()
            .split(|&byte| byte == b'\n')
            .take(50)
            .for_each(text_as_number),
        1 => {
            while !choices.is_empty() {
                let (decimals, number) = (choices.byte(), choices.number());
                number_as_text(f64::from_bits(number), usize::from(decimals % 20));
                short_text(number);
            }
        }
        _ => fields(choices),
    }
}

/// A number that everybody understands in the same way: its text for Rust. There can be blanks around it.
fn usual(text: &[u8]) -> Option<String> {
    let text = str::from_utf8(text).ok()?.trim_matches(' ');
    let number = text.strip_prefix(['+', '-']).unwrap_or(text);
    let end = number.find(['E', 'D']).unwrap_or(number.len());
    let (digits, exponent) = (&number[..end], number.get(end + 1..).unwrap_or("0"));
    let has_digits = digits.bytes().any(|c| c.is_ascii_digit()) && digits.bytes().filter(|&c| c == b'.').count() < 2;
    let exponent = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
    let is_usual = has_digits
        && digits.bytes().all(|c| c.is_ascii_digit() || c == b'.')
        && (1..9).contains(&exponent.len())
        && exponent.bytes().all(|c| c.is_ascii_digit());
    is_usual.then(|| text.replace('D', "E"))
}

fn text_as_number(text: &[u8]) {
    let (_, done) = cards::number(text, false);
    if let Some(usual) = usual(text).filter(|_| text.len() <= 72) {
        let expected: f64 = usual.parse().expect("this is a number");
        let has_digits = usual
            .split('E')
            .next()
            .is_some_and(|digits| digits.bytes().any(|c| (b'1'..=b'9').contains(&c)));
        let fits = expected.is_finite() && (!has_digits || expected.abs() >= f64::MIN_POSITIVE);
        assert_eq!(done.is_ok(), fits, "{usual}");
        if fits {
            assert_eq!(
                cards::real_f64(text).map(f64::to_bits),
                Ok(expected.to_bits()),
                "{usual}"
            );
            let single = cards::real_f32(text).map(f32::to_bits);
            assert!(single.is_err() || single == Ok((expected as f32).to_bits()), "{usual}");
        }
    }
    if let Ok(number) = str::from_utf8(text.trim_ascii_start()) {
        // Only the reason can differ: too large, or no number at all.
        if let Ok(number) = number.parse::<i64>() {
            assert_eq!(cards::whole_i64(text), Ok(number));
        } else if number.parse::<i128>().is_ok() {
            assert!(cards::whole_i64(text).is_err(), "{number}");
        }
        if let Ok(number) = number.parse::<u64>() {
            assert_eq!(cards::whole_u64(text), Ok(number));
        }
    }
}

/// So many digits of a number are those that Rust writes, and all of them give it back.
fn number_as_text(number: f64, decimals: usize) {
    if !number.is_finite() {
        assert!(cards::from_f64(number, decimals as i32).is_err() && cards::exactly(number).is_err());
        return;
    }
    // As in C, a number that has lost digits because it is so small is an error for whoever reads it.
    if let Ok(text) = cards::exactly(number)
        && !number.is_subnormal()
    {
        assert_eq!(cards::real(&text).map(f64::to_bits), Ok(number.to_bits()), "{number:e}");
    }
    let expected = format!("{number:.decimals$e}");
    if let Ok(text) = cards::from_f64(number, decimals as i32) {
        let text = String::from_utf8(text).expect("digits are text");
        let same = |text: &str| text.trim().parse::<f64>().map(f64::to_bits);
        assert_eq!(
            same(&text),
            same(&expected),
            "{number:e} with {decimals} decimals: {text}"
        );
    }
    let expected = expected.trim_start_matches('-');
    if number != 0.0
        && let Some((digits, power)) = decimal::digits(number, decimals + 1)
    {
        let (mantissa, ten) = expected.split_once('e').expect("it has an exponent");
        assert_eq!(digits.to_string(), mantissa.replace('.', ""), "{number:e}");
        assert_eq!(power.to_string(), ten, "{number:e}");
    }
    if let Some(whole) = decimal::scaled(number, decimals as i32) {
        let expected = format!("{:.decimals$}", number.abs()).replace('.', "");
        assert_eq!(
            whole,
            expected.parse::<u64>().expect("it fits"),
            "{number:e} times 10^{decimals}"
        );
    }
}

/// The shortest text of these 8 bytes as numbers of all types gives the same numbers back.
fn short_text(bits: u64) {
    let bytes = bits.to_ne_bytes();
    let text = |dtype: DType| {
        let values = InArrow::Numbers(dtype, &bytes);
        let column = Lent {
            name: "",
            first: 0,
            length: 1,
            valid: None,
            values,
        };
        let mut text = Vec::new();
        csv::put_row(&mut text, &[column], 0, b',').expect("this type is known");
        String::from_utf8(text).expect("digits are text").trim_end().to_owned()
    };
    macro_rules! check {
        ($($dtype:ident $type:ty),*) => { $({
            let number = <$type>::from_ne_bytes(*bytes.first_chunk().expect("8 bytes are enough"));
            assert_eq!(text(DType::$dtype).parse::<$type>().ok(), Some(number));
        })* };
    }
    check!(UInt8 u8, Int8 i8, UInt16 u16, Int16 i16, UInt32 u32, Int32 i32, UInt64 u64, Int64 i64);
    let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
    let double = f64::from_bits(bits);
    assert!(
        same(text(DType::Float64).parse().expect("a number"), double),
        "{double:e}"
    );
    let float = f32::from_ne_bytes(*bytes.first_chunk().expect("8 bytes are enough"));
    let read: f32 = text(DType::Float32).parse().expect("a number");
    assert!(same(read.into(), float.into()), "{float:e}");
}

/// The fields of a table that consists of text.
fn fields(choices: &mut Choices) {
    let (letter, width) = (choices.pick(b"EDFIA"), 1 + choices.below(40));
    let decimals = choices.below(width.min(20));
    let rows: Vec<&[u8]> = choices.rest().split(|&byte| byte == b'\n').take(20).collect();
    let mut data = Vec::new();
    for row in &rows {
        let field = &row[..row.len().min(width)];
        data.extend(field);
        data.resize(data.len() + width - field.len(), b' ');
    }
    let form = match letter {
        b'A' | b'I' => format!("{}{width}", char::from(letter)),
        _ => format!("{}{width}.{decimals}", char::from(letter)),
    };
    let file = file(
        &data,
        rows.len(),
        &format!("XTENSION='TABLE'\nTFORM1='{form}'\nTBCOL1=1"),
    );
    let fits = Fits::in_memory(file);
    let table = fits.table(1).unwrap_or_else(|error| panic!("{form} is right: {error}"));
    let read = fits.reader(&table, 1).read(Choice::Span(0, rows.len()), &[0]);
    let cells: Vec<&[u8]> = data.chunks(width).collect();
    let Ok(mut values) = read else {
        // One that everybody understands can only be too large.
        let right = |cell: &&[u8]| usual(cell).is_some_and(|text| text.len() < 10 && !text.contains(['.', 'E']));
        assert!(
            letter != b'A' && !cells.iter().all(right),
            "{form} cannot read {:?}",
            rows
        );
        return;
    };
    let Values::Same(array) = values.remove(0) else {
        panic!("no text has a heap")
    };
    for (row, cell) in cells.iter().enumerate() {
        let number: Option<f64> = match array.dtype() {
            DType::Float64 => Some(array.numbers::<f64>()[row]),
            DType::Float32 => Some(array.numbers::<f32>()[row].into()),
            DType::Int64 => Some(array.numbers::<i64>()[row] as f64),
            DType::Int32 => Some(array.numbers::<i32>()[row].into()),
            DType::Int16 => Some(array.numbers::<i16>()[row].into()),
            _ => None,
        };
        let (Some(number), Some(text)) = (number, usual(cell)) else {
            continue;
        };
        if letter == b'I' && text.contains(['.', 'E']) {
            // As for CFITSIO, these are integers that somebody has cut.
            continue;
        }
        let expected = if text.contains('.') || letter == b'I' {
            text
        } else {
            // The decimal point belongs before the last digits.
            let (digits, power) = text.split_once('E').unwrap_or((&text, "0"));
            format!(
                "{digits}E{}",
                power.parse::<i64>().expect("it is short") - decimals as i64
            )
        };
        let expected: f64 = expected.parse().expect("this is a number");
        let expected = if array.dtype() == DType::Float32 {
            f64::from(expected as f32)
        } else {
            expected
        };
        // A number of 4 bytes comes from the text itself, or from one of 8 bytes.
        let is_near = array.dtype() == DType::Float32 && (number - expected).abs() <= expected.abs() * 1.2e-7;
        assert!(
            number == expected || is_near,
            "{form}: {:?} is {number:e}",
            String::from_utf8_lossy(cell)
        );
    }
}

/// A file with a table that has one column of which these cards say the most.
fn file(data: &[u8], rows: usize, cards: &str) -> Vec<u8> {
    let (kind, more) = cards.split_once('\n').unwrap_or((cards, ""));
    let row = data.len() / rows.max(1);
    let sizes = format!("BITPIX=8\nNAXIS=2\nNAXIS1={row}\nNAXIS2={rows}\nPCOUNT=0\nGCOUNT=1\nTFIELDS=1");
    let start = format!("SIMPLE=T\nBITPIX=8\nNAXIS=0\n\n\0\0{kind}\n{sizes}\n{more}\n\n");
    let size = (data.len() as u16).to_le_bytes();
    short::expand(&[start.as_bytes(), &size, data].concat())
}

/// Everything that says what a column has: TFORM, TDIM, TNULL, TSCAL, TZERO and more cards, each on a line.
pub fn formats(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (is_text, rows, seed, extra) = (choices.yes(), choices.below(5), choices.byte(), choices.below(9));
    let head = &mut Choices::new(choices.bytes(8));
    let text = choices.rest();
    let mut lines = text.split(|&byte| byte == b'\n');
    let form = lines.next().unwrap_or_default();
    let wanted = formats::binary(form);
    if let (Ok(binary), Ok(text)) = (wanted, str::from_utf8(form))
        && let Ok(format) = Format::new(text)
        && text.is_ascii()
    {
        let repeat = i64::try_from(format.repeat).unwrap_or(i64::MAX);
        assert_eq!(repeat, binary.repeat.max(1), "{text:?}");
        assert_eq!(format.is_array, binary.code < 0, "{text:?}");
    }
    let _ = formats::print(form);
    let row = if is_text {
        formats::ascii(form).map_or(8, |ascii| ascii.width)
    } else {
        wanted.map_or(8, |binary| match binary.code {
            code if code < 0 => {
                if form.contains(&b'Q') {
                    16
                } else {
                    8
                }
            }
            formats::TBIT => binary.repeat / 8 + 1,
            formats::TSTRING => binary.repeat,
            _ => binary.repeat.saturating_mul(binary.width),
        })
    };
    let row = row.clamp(0, 3000) as usize + extra / 2;
    // Digits for a text, and bytes that change for everything else.
    let byte = |i: usize| {
        if is_text {
            b'0' + ((i + usize::from(seed)) % 10) as u8
        } else {
            (i * usize::from(seed)) as u8
        }
    };
    let data: Vec<u8> = (0..row * rows).map(byte).collect();
    let names = ["TDIM1", "TNULL1", "TSCAL1", "TZERO1", "TDISP1", "THEAP"];
    let kind = if is_text {
        "XTENSION='TABLE'\nTBCOL1=1"
    } else {
        "XTENSION='BINTABLE'"
    };
    let mut cards = format!("{kind}\nTFORM1='{}'", String::from_utf8_lossy(form));
    for (name, value) in names.iter().zip(lines.by_ref()).filter(|(_, value)| !value.is_empty()) {
        cards.push_str(&format!("\n{name}={}", String::from_utf8_lossy(value)));
    }
    for line in lines.filter(|line| !line.is_empty()) {
        cards.push('\n');
        cards.push_str(&String::from_utf8_lossy(line));
    }
    let file = file(&data, rows, &cards);
    within(USUAL + 300 * file.len(), || {
        let fits = Fits::in_memory(file);
        if let Ok(table) = fits.table(1) {
            tables::look_at(&fits, &table, head);
        }
    });
}
