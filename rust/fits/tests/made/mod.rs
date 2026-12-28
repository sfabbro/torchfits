//! Tables for the tests.

use crate::common::hdu;

/// The name and the format of a column, and more cards such as `TZERO` with their values.
pub type Described<'a> = (&'a str, &'a str, &'a [(&'a str, &'a str)]);

/// The bytes of a table.
pub fn table(kind: &str, rows: &[Vec<u8>], heap: &[u8], columns: &[Described<'_>]) -> Vec<u8> {
    let mut cards = vec![
        format!("XTENSION= '{kind:8}'"),
        "BITPIX  =                    8".into(),
        "NAXIS   =                    2".into(),
        format!("NAXIS1  = {:20}", rows.first().map_or(0, Vec::len)),
        format!("NAXIS2  = {:20}", rows.len()),
        format!("PCOUNT  = {:20}", heap.len()),
        "GCOUNT  =                    1".into(),
        format!("TFIELDS = {:20}", columns.len()),
    ];
    for (i, (name, format, more)) in columns.iter().enumerate() {
        let i = i + 1;
        cards.push(format!("{:8}= '{name}'", format!("TTYPE{i}")));
        cards.push(format!("{:8}= '{format}'", format!("TFORM{i}")));
        cards.extend(
            more.iter()
                .map(|(key, value)| format!("{:8}= {value}", format!("{key}{i}"))),
        );
    }
    let empty = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    0",
    ];
    let cards: Vec<_> = cards.iter().map(|card| &card[..]).collect();
    [hdu(&empty, &[]), hdu(&cards, &[&rows.concat()[..], heap].concat())].concat()
}

/// 500 rows with a number in several forms, a text, bits and logical values.
pub fn all_kinds() -> Vec<u8> {
    all_kinds_in(500)
}

/// The same for any number of rows. Every 500 rows, they begin again.
pub fn all_kinds_in(rows: usize) -> Vec<u8> {
    let rows: Vec<_> = (0..500i16)
        .cycle()
        .take(rows)
        .map(|i| {
            let mut row = Vec::new();
            row.extend(i.to_be_bytes());
            row.extend((i ^ i16::MIN).to_be_bytes());
            row.extend((f32::from(i) / 4.0).to_be_bytes());
            row.extend([f64::from(i), -f64::from(i)].map(f64::to_be_bytes).concat());
            row.extend(format!("row{i:<4}").as_bytes());
            row.extend([0b1010_0000 | (i % 2) as u8, 0b0100_0000]);
            row.push(if i % 3 == 0 { b'T' } else { b'F' });
            row.push(i as u8);
            row
        })
        .collect();
    table(
        "BINTABLE",
        &rows,
        &[],
        &[
            ("SHORT", "I", &[("TNULL", "7")]),
            ("UNSIGNED", "I", &[("TZERO", "32768.0"), ("TNULL", "-32768")]),
            ("REAL", "E", &[]),
            ("PAIR", "M", &[]),
            ("NAME", "7A", &[]),
            ("BITS", "10X", &[]),
            ("FLAG", "L", &[]),
            ("SCALED", "B", &[("TSCAL", "0.5"), ("TZERO", "100."), ("TNULL", "3")]),
        ],
    )
}

/// Arrays with 0, 1, 2 ... numbers. Those of odd rows lie at the end of the heap. Another column has arrays that are
/// always empty, and no bytes in the rows for them.
pub fn ragged() -> Vec<u8> {
    let (mut heap, mut rows) = (Vec::new(), vec![Vec::new(); 40]);
    for i in (0..40i32).step_by(2).chain((1..40).step_by(2)) {
        let start = heap.len() as i32;
        heap.extend((0..i).flat_map(|k| (100 * i + k).to_be_bytes()));
        rows[i as usize] = [i, start].map(i32::to_be_bytes).concat();
        let start = heap.len() as i64;
        heap.extend([0xff, 0x80]);
        rows[i as usize].extend([9i64, start].map(i64::to_be_bytes).concat());
    }
    table(
        "BINTABLE",
        &rows,
        &heap,
        &[
            ("ARRAYS", "1PJ(39)", &[]),
            ("NOTHING", "0PJ(0)", &[]),
            ("BITS", "1QX(9)", &[]),
        ],
    )
}
