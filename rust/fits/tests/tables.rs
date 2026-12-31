//! Tables: every kind of column, any choice of rows, and what a damaged table does.

use std::sync::Arc;

use bolide_base::{Array, DType, Error, slow};
use common::{Random, Temporary};
use made::{Described, all_kinds, all_kinds_in, ragged, table};
use pack::pack;
use torchfits::Fits;
use torchfits::tables::arrow::{self, Encoding, Wishes};
use torchfits::tables::{Choice, Function, Literal, Op, Part, Plan, Step, Subject, Table, Term, Terms, Test, Values};
use torchfits::writing::packed::unpack;

mod common;
mod made;
mod pack;

/// See that a file is not in memory any more, if the system can do that.
fn forget(temporary: &Temporary) {
    let file = std::fs::File::open(temporary.name()).unwrap();
    file.sync_all().unwrap();
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: this only gives advice about a file that is open.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
}

fn open(bytes: Vec<u8>) -> (Fits, Arc<Table>) {
    let fits = Fits::in_memory(bytes);
    let table = fits.table(1).unwrap();
    (fits, table)
}

fn read(fits: &Fits, table: &Table, choice: Choice<'_>, name: &str) -> Array {
    match one(fits, table, choice, name) {
        Values::Same(array) => array,
        Values::Ragged { .. } => panic!("{name} is ragged"),
    }
}

fn one(fits: &Fits, table: &Table, choice: Choice<'_>, name: &str) -> Values {
    let index = table.index(name).unwrap();
    fits.reader(table, 2).read(choice, &[index]).unwrap().remove(0)
}

#[test]
fn every_kind_of_column() {
    let (fits, table) = open(all_kinds());
    let all = Choice::Span(0, 500);
    assert!(
        read(&fits, &table, all, "SHORT")
            .numbers::<i16>()
            .iter()
            .copied()
            .eq(0..500)
    );
    assert!(
        read(&fits, &table, all, "UNSIGNED")
            .numbers::<u16>()
            .iter()
            .copied()
            .eq(0..500)
    );
    assert_eq!(read(&fits, &table, all, "REAL").numbers::<f32>()[..3], [0.0, 0.25, 0.5]);
    assert_eq!(read(&fits, &table, all, "PAIR").numbers::<[f64; 2]>()[9], [9.0, -9.0]);
    let names = read(&fits, &table, all, "NAME");
    assert_eq!(
        (names.shape(), &names.bytes()[7 * 42..][..7]),
        (&[500, 7][..], &b"row42  "[..])
    );
    let bits = read(&fits, &table, all, "BITS");
    assert_eq!((bits.dtype(), bits.shape()), (DType::Bool, &[500, 10][..]));
    assert_eq!(bits.bytes()[10..20], [1, 0, 1, 0, 0, 0, 0, 1, 0, 1]);
    assert_eq!(read(&fits, &table, all, "FLAG").bytes()[..4], [1, 0, 0, 1]);
    let scaled = read(&fits, &table, all, "SCALED");
    assert_eq!(scaled.numbers::<f64>()[..3], [100.0, 100.5, 101.0]);
    assert!(scaled.numbers::<f64>()[3].is_nan());
}

#[test]
fn any_rows() {
    let temporary = Temporary::new("any-rows", &all_kinds());
    let on_disk = Fits::open(temporary.name()).unwrap();
    let (in_memory, table) = open(all_kinds());
    let some = [499, 3, 4, 5, 3, 0, 250, 251];
    for fits in [&on_disk, &in_memory] {
        assert_eq!(
            read(fits, &table, Choice::Span(20, 23), "SHORT").numbers::<i16>(),
            [20, 21, 22]
        );
        let found = read(fits, &table, Choice::List(&some), "UNSIGNED");
        assert_eq!(found.numbers::<u16>(), some.map(|row| row as u16));
        assert_eq!(read(fits, &table, Choice::List(&[]), "NAME").shape(), [0, 7]);
        assert_eq!(read(fits, &table, Choice::Span(9, 9), "REAL").shape(), [0]);
        let too_far = fits.reader(&table, 1).read(Choice::List(&[500]), &[0]);
        assert!(matches!(too_far, Err(Error::Argument(_))));
    }
    assert!(matches!(table.index("MISSING"), Err(Error::Argument(_))));
}

/// Rows of a large file come from where the system has it in memory.
#[test]
fn chosen_rows_of_a_large_table() {
    const ROWS: usize = 20_000;
    let temporary = Temporary::new("chosen-rows", &all_kinds_in(ROWS));
    let on_disk = Fits::open(temporary.name()).unwrap();
    let (in_memory, table) = open(all_kinds_in(ROWS));
    let mut random = Random::default();
    let mut any: Vec<_> = (0..9000).map(|_| random.below(ROWS)).collect();
    let ends = vec![ROWS - 1, 0, ROWS - 1];
    let stretches = (0..ROWS).filter(|row| row / 100 % 3 == 0).collect();
    let mut choices = vec![any.clone(), ends, stretches];
    any.sort_unstable();
    choices.push(any);
    let indexes: Vec<_> = (0..table.columns.len()).collect();
    for rows in &choices {
        for threads in [1, 3] {
            let read = |fits: &Fits| fits.reader(&table, threads).read(Choice::List(rows), &indexes).unwrap();
            assert!(read(&on_disk).iter().zip(&read(&in_memory)).all(|(a, b)| is_same(a, b)));
            for &index in &indexes {
                let read = |fits: &Fits| fits.reader(&table, threads).read(Choice::List(rows), &[index]).unwrap();
                assert!(is_same(&read(&on_disk)[0], &read(&in_memory)[0]));
            }
        }
    }
}

/// Many rows together with any columns: a few cells of each row, or most of it.
#[test]
fn some_columns_of_a_large_table() {
    const ROWS: usize = 20_000;
    let temporary = Temporary::new("some-columns", &all_kinds_in(ROWS));
    let on_disk = Fits::open(temporary.name()).unwrap();
    let (in_memory, table) = open(all_kinds_in(ROWS));
    let mut random = Random::default();
    for threads in [1, 3] {
        for count in (1..=table.columns.len()).flat_map(|count| [count; 3]) {
            let indexes: Vec<_> = (0..count).map(|_| random.below(table.columns.len())).collect();
            for choice in [Choice::Span(0, ROWS), Choice::Span(random.below(300), ROWS - 1)] {
                let read = |fits: &Fits| fits.reader(&table, threads).read(choice, &indexes).unwrap();
                assert!(
                    read(&on_disk).iter().zip(&read(&in_memory)).all(|(a, b)| is_same(a, b)),
                    "columns {indexes:?} of the rows {choice:?}"
                );
            }
        }
    }
}

/// From storage that takes long to answer, threads ask for the next pieces before they need them.
#[test]
fn tables_that_are_far_away() {
    const ROWS: usize = 20_000;
    let pairs = [("far-rows", all_kinds_in(ROWS)), ("far-arrays", ragged())];
    for (name, bytes) in pairs {
        let temporary = Temporary::new(name, &bytes);
        let on_disk = Fits::open(temporary.name()).unwrap();
        let (in_memory, table) = open(bytes);
        let indexes: Vec<_> = (0..table.columns.len()).collect();
        let some: Vec<_> = (0..table.rows).filter(|row| row / 100 % 3 == 0).collect();
        for choice in [
            Choice::Span(0, table.rows),
            Choice::Span(7, table.rows - 1),
            Choice::List(&some),
            Choice::List(&some[3..4]),
            Choice::Span(3, 3),
        ] {
            let read = |fits: &Fits| fits.reader(&table, 3).read(choice, &indexes).unwrap();
            forget(&temporary);
            slow::expect_very_slow();
            assert!(read(&on_disk).iter().zip(&read(&in_memory)).all(|(a, b)| is_same(a, b)));
        }
    }
}

/// What is not in memory goes past the page cache if somebody wants whole rows, and through it the next time.
#[test]
fn tables_that_nobody_has_read_yet() {
    let bytes = all_kinds_in(40_000);
    assert!(bytes.len() > 5 << 18, "it is too small for that way");
    let temporary = Temporary::new("cold", &bytes);
    let (in_memory, table) = open(bytes);
    let indexes: Vec<_> = (0..table.columns.len()).collect();
    for (choice, indexes, threads) in [
        (Choice::Span(0, table.rows), &indexes[..], 1),
        (Choice::Span(7, table.rows - 1), &indexes, 3),
        (Choice::Span(7, table.rows - 1), &indexes[1..2], 3),
    ] {
        forget(&temporary);
        let fits = Fits::open(temporary.name()).unwrap();
        // This one has places that belong to it.
        let on_disk = fits.table(1).unwrap();
        let wanted = in_memory.reader(&table, 1).read(choice, indexes).unwrap();
        for _ in 0..3 {
            let found = fits.reader(&on_disk, threads).read(choice, indexes).unwrap();
            assert!(found.iter().zip(&wanted).all(|(a, b)| is_same(a, b)));
        }
    }
}

/// Large cells, and a cell that is wrong in a row that nobody wants.
#[test]
fn chosen_rows_with_large_and_wrong_cells() {
    let row = |i: usize| [vec![i as u8; 6000], (i as i16).to_be_bytes().to_vec()].concat();
    let rows: Vec<_> = (0..200).map(row).collect();
    let columns: [Described<'_>; 2] = [("LARGE", "6000B", &[]), ("SMALL", "I", &[])];
    let temporary = Temporary::new("large-cells", &made::table("BINTABLE", &rows, &[], &columns));
    let fits = Fits::open(temporary.name()).unwrap();
    let table = fits.table(1).unwrap();
    let wanted: Vec<_> = (0..200).step_by(3).collect();
    let found = fits.reader(&table, 1).read(Choice::List(&wanted), &[0, 1]).unwrap();
    let [Values::Same(large), Values::Same(small)] = &found[..] else {
        panic!("no column is ragged");
    };
    assert!(
        small
            .numbers::<i16>()
            .iter()
            .zip(&wanted)
            .all(|(&value, &row)| value as usize == row)
    );
    assert!(
        large
            .bytes()
            .chunks(6000)
            .zip(&wanted)
            .all(|(cell, &row)| cell.iter().all(|&c| c as usize == row))
    );

    let text = |i: usize| if i == 700 { "    12 x".into() } else { format!("{i:8}") };
    let rows: Vec<_> = (0..40_000).map(|i| text(i).into_bytes()).collect();
    let temporary = Temporary::new(
        "wrong-cell",
        &made::table("TABLE", &rows, &[], &[("COUNT", "I8", &[("TBCOL", "1")])]),
    );
    let fits = Fits::open(temporary.name()).unwrap();
    let table = fits.table(1).unwrap();
    let read = |rows: &[usize]| fits.reader(&table, 1).read(Choice::List(rows), &[0]);
    let good: Vec<_> = (0..40_000).step_by(3).collect();
    assert!(read(&good).is_ok());
    assert!(read(&(0..40_000).step_by(7).collect::<Vec<_>>()).is_err());
}

#[test]
fn arrays_of_different_lengths() {
    let (fits, table) = open(ragged());
    let numbers = |choice, name| match one(&fits, &table, choice, name) {
        Values::Ragged { values, offsets } => (values, offsets.numbers::<i64>().to_vec()),
        Values::Same(_) => panic!("{name} is not ragged"),
    };
    let (values, offsets) = numbers(Choice::Span(0, 40), "ARRAYS");
    for i in 0..40 {
        let row = &values.numbers::<i32>()[offsets[i] as usize..offsets[i + 1] as usize];
        assert!(
            row.iter().copied().eq((0..i as i32).map(|k| 100 * i as i32 + k)),
            "row {i}"
        );
    }
    let (values, offsets) = numbers(Choice::List(&[3, 0, 3]), "ARRAYS");
    assert_eq!(
        (values.numbers::<i32>(), offsets),
        (&[300, 301, 302, 300, 301, 302][..], vec![0, 3, 3, 6])
    );
    let (values, offsets) = numbers(Choice::Span(1, 3), "BITS");
    assert_eq!((values.bytes(), offsets), (&[1; 18][..], vec![0, 9, 18]));
    let (values, offsets) = numbers(Choice::Span(1, 3), "NOTHING");
    assert_eq!((values.shape(), offsets), (&[0][..], vec![0; 3]));
}

#[test]
fn compressed_tables() {
    let some = [38, 3, 4, 5, 3, 0, 14, 13];
    for plain in [all_kinds(), ragged()] {
        for (tile, codec) in [(1, "GZIP_1"), (7, "GZIP_2"), (13, "RICE_1"), (600, "GZIP_2")] {
            let (fits, table) = open(plain.clone());
            let (packed_fits, packed) = open(pack(&plain, tile, codec));
            assert_eq!((packed.rows, packed.columns.len()), (table.rows, table.columns.len()));
            let columns: Vec<_> = (0..table.columns.len()).collect();
            let all = Choice::Span(0, table.rows);
            // Those behind the first ones come from blocks that are still in memory.
            for choice in [
                all,
                Choice::Span(6, 29),
                Choice::Span(7, 8),
                Choice::List(&some),
                Choice::List(&[]),
            ] {
                let expected = fits.reader(&table, 1).read(choice, &columns).unwrap();
                let found = packed_fits.reader(&packed, 2).read(choice, &columns).unwrap();
                assert!(
                    expected.iter().zip(&found).all(|(a, b)| is_same(a, b)),
                    "tiles of {tile}, {codec}"
                );
            }
            let test = is(&table.columns[0].name, Op::Greater, Literal::Integer(9));
            let matches = |fits: &Fits, table: &Table| {
                let plan = Plan::new(table, &test, TERMS).ok()?;
                Some(fits.reader(table, 2).matches(all, &plan).unwrap())
            };
            assert_eq!(matches(&packed_fits, &packed), matches(&fits, &table));
        }
    }
}

/// CFITSIO also understands a card whose `=` stands right behind its name, and so does the reader of plain tables.
#[test]
fn a_compressed_table_with_cards_that_are_not_in_line() {
    let mut packed = pack(&all_kinds(), 7, "GZIP_2");
    let mut count = 0;
    for card in packed.as_chunks_mut::<80>().0 {
        if card.starts_with(b"ZFORM1  = ") || card.starts_with(b"ZNAXIS2 = ") {
            let end = if card[6] == b' ' { 6 } else { 7 };
            card.copy_within(8.., end);
            count += 1;
        }
    }
    assert_eq!(count, 2);
    let (fits, table) = open(all_kinds());
    let (packed_fits, packed) = open(packed);
    let all = Choice::Span(0, table.rows);
    let first = |fits: &Fits, table: &Table| fits.reader(table, 1).read(all, &[0]).unwrap().remove(0);
    assert!(is_same(&first(&fits, &table), &first(&packed_fits, &packed)));
}

fn is_same(a: &Values, b: &Values) -> bool {
    let bytes = |a: &Array, b: &Array| (a.dtype(), a.shape(), a.bytes()) == (b.dtype(), b.shape(), b.bytes());
    match (a, b) {
        (Values::Same(a), Values::Same(b)) => bytes(a, b),
        (Values::Ragged { values, offsets }, Values::Ragged { values: v, offsets: o }) => {
            bytes(values, v) && bytes(offsets, o)
        }
        _ => false,
    }
}

#[test]
fn numbers_as_text() {
    let rows = [
        ("  12", "  1.5D2", "-5,25 ", "ab "),
        ("NULL", " 12345 ", "1 2.5 ", "x\0y"),
        ("   0", "-1.E-2 ", "      ", "   "),
    ];
    let rows: Vec<_> = rows
        .iter()
        .map(|(a, b, c, d)| format!("{a} {b}{c}{d}").into_bytes())
        .collect();
    let bytes = table(
        "TABLE",
        &rows,
        &[],
        &[
            ("COUNT", "I4", &[("TBCOL", "1"), ("TNULL", "'NULL'")]),
            ("DOUBLE", "D7.2", &[("TBCOL", "6")]),
            ("SCALED", "F6.1", &[("TBCOL", "13"), ("TSCAL", "2.0")]),
            ("TEXT", "A3", &[("TBCOL", "19")]),
        ],
    );
    let (fits, table) = open(bytes);
    let all = Choice::Span(0, 3);
    assert_eq!(read(&fits, &table, all, "COUNT").numbers::<i16>(), [12, i16::MIN, 0]);
    assert_eq!(
        read(&fits, &table, all, "DOUBLE").numbers::<f64>(),
        [150.0, 123.45, -0.01]
    );
    assert_eq!(read(&fits, &table, all, "SCALED").numbers::<f64>(), [-10.5, 25.0, 0.0]);
    assert_eq!(read(&fits, &table, all, "TEXT").bytes(), b"ab x     ");

    let test = is("TEXT", Op::Equal, Literal::Text(b"x".into()));
    let plan = Plan::new(&table, &test, TERMS).unwrap();
    assert_eq!(fits.reader(&table, 1).matches(all, &plan).unwrap(), [1]);

    for (field, why) in [("12x4", "bad string"), ("99999999999999999999", "overflow")] {
        let (fits, table) = open(table_with_text(field));
        let failed = fits.reader(&table, 1).read(Choice::Span(0, 1), &[0]);
        let is_so = |error: Error| error.text().contains("column COUNT") && error.text().contains(why);
        assert!(failed.is_err_and(is_so), "{field}: {why}");
    }
}

#[test]
fn a_test_knows_what_the_bytes_of_a_text_mean() {
    let rows = [b"caf\xe9".to_vec(), "caf\u{e9}".into(), b"cafe ".to_vec()].map(|mut row| {
        row.resize(5, 0);
        row
    });
    let (fits, table) = open(table("BINTABLE", &rows, &[], &[("A", "5A", &[])]));
    let find = |op, text: &str, encoding| {
        let plan = Plan::new(
            &table,
            &is("A", op, Literal::Text(text.into())),
            Terms { encoding, ..TERMS },
        )?;
        fits.reader(&table, 1).matches(Choice::Span(0, 3), &plan)
    };
    assert_eq!(find(Op::Equal, "caf\u{e9}", None).unwrap(), [1]);
    assert_eq!(find(Op::Equal, "caf\u{e9}", Some(Encoding::Latin1)).unwrap(), [0]);
    assert_eq!(find(Op::Less, "cafz", Some(Encoding::Latin1)).unwrap(), [2]);
    for encoding in [Encoding::Ascii, Encoding::Utf8] {
        assert!(matches!(
            find(Op::Equal, "cafe", Some(encoding)),
            Err(Error::Encoding(_))
        ));
    }
}

#[test]
fn a_scale_that_is_no_number() {
    let columns: [Described<'_>; 2] = [("A", "I", &[]), ("B", "I", &[("TSCAL", "'E15.7'")])];
    let (fits, table) = open(table("BINTABLE", &[vec![0, 1, 0, 2]], &[], &columns));
    let read = |index| fits.reader(&table, 1).read(Choice::Span(0, 1), &[index]);
    assert!(read(0).is_ok());
    assert!(read(1).is_err_and(|error| error.text().contains("TSCAL2 = 'E15.7' is not a number")));
    assert!(Plan::new(&table, &is("B", Op::Less, Literal::Integer(3)), TERMS).is_err());
}

fn table_with_text(field: &str) -> Vec<u8> {
    table(
        "TABLE",
        &[field.as_bytes().to_vec()],
        &[],
        &[("COUNT", &format!("I{}", field.len()), &[("TBCOL", "1")])],
    )
}

fn is(name: &str, op: Op, literal: Literal) -> Test {
    Test(vec![Step::Compare(name.into(), op, literal)])
}

fn joined(first: Test, second: Test, step: Step) -> Test {
    Test([first.0, second.0, vec![step]].concat())
}

const TERMS: Terms = Terms {
    strips: true,
    sees_missing: true,
    encoding: None,
};

/// The values come in the same pass as the test where the file is in memory, and are the same as in two passes.
#[test]
fn values_of_rows_that_pass_a_test() {
    const ROWS: usize = 50_000;
    let temporary = Temporary::new("passing-rows", &all_kinds_in(ROWS));
    let on_disk = Fits::open(temporary.name()).unwrap();
    let (in_memory, table) = open(all_kinds_in(ROWS));
    let backwards: Vec<_> = (0..ROWS).rev().step_by(2).collect();
    let real = |op, number| is("REAL", op, Literal::Real(number));
    let tests = [
        real(Op::Less, -1.0),
        real(Op::Greater, 124.0),
        real(Op::Greater, 60.0),
        real(Op::GreaterOrEqual, 0.0),
        joined(
            is("FLAG", Op::Equal, Literal::Bool(true)),
            real(Op::Different, 3.0),
            Step::And,
        ),
    ];
    let indexes: Vec<_> = (0..table.columns.len()).rev().collect();
    for test in &tests {
        let plan = Plan::new(&table, test, TERMS).unwrap();
        for choice in [
            Choice::Span(0, ROWS),
            Choice::Span(5, 5),
            Choice::Span(77, ROWS - 1),
            Choice::List(&backwards),
        ] {
            let expected = in_memory.reader(&table, 1);
            let rows = expected.matches(choice, &plan).unwrap();
            let expected = expected.read(Choice::List(&rows), &indexes).unwrap();
            for threads in [1, 3] {
                let reader = on_disk.reader(&table, threads);
                let (count, found) = reader.read_matches(choice, &plan, &indexes).unwrap();
                assert_eq!(count, rows.len());
                assert!(found.len() == indexes.len() && found.iter().zip(&expected).all(|(a, b)| is_same(a, b)));
            }
        }
    }
}

/// Nobody knows how many rows follow when the first ones have their place.
#[test]
fn rows_that_pass_in_one_run() {
    const ROWS: i32 = 60_000;
    let row = |i: i32| [&i.to_be_bytes()[..], &f64::from(-i).to_be_bytes(), &[b' '; 200]].concat();
    let rows: Vec<_> = (0..ROWS).map(row).collect();
    let columns: [Described<'_>; 3] = [("NUMBER", "J", &[]), ("REAL", "D", &[]), ("BLANKS", "200A", &[])];
    let temporary = Temporary::new("one-run", &table("BINTABLE", &rows, &[], &columns));
    let fits = Fits::open(temporary.name()).unwrap();
    let table = fits.table(1).unwrap();
    for (first, end) in [
        (0, 0),
        (0, 100),
        (0, 4000),
        (0, 20_000),
        (0, ROWS),
        (20_000, 22_000),
        (20_000, ROWS),
        (ROWS - 1, ROWS),
    ] {
        let number = |row: i32| Literal::Integer((row).into());
        let plan = Plan::new(
            &table,
            &joined(
                is("NUMBER", Op::GreaterOrEqual, number(first)),
                is("NUMBER", Op::Less, number(end)),
                Step::And,
            ),
            TERMS,
        );
        let plan = plan.unwrap();
        for (threads, indexes) in [(1, &[1, 0][..]), (3, &[1, 0]), (1, &[1, 0, 2])] {
            let reader = fits.reader(&table, threads);
            let (count, found) = reader
                .read_matches(Choice::Span(0, ROWS as usize), &plan, indexes)
                .unwrap();
            let [Values::Same(reals), Values::Same(numbers), ..] = &found[..] else {
                panic!("no column is ragged");
            };
            assert_eq!(count, (end - first) as usize);
            assert!(numbers.numbers::<i32>().iter().copied().eq(first..end));
            assert!(
                reals
                    .numbers::<f64>()
                    .iter()
                    .copied()
                    .eq((first..end).map(|i| f64::from(-i)))
            );
            if let Some(Values::Same(blanks)) = found.get(2) {
                assert_eq!(blanks.shape(), [count, 200]);
                assert!(blanks.bytes().iter().all(|&c| c == b' '));
            }
        }
    }
}

/// Many rows pass here, and one that does not has text that is no number.
#[test]
fn a_wrong_value_in_a_row_that_does_not_pass() {
    let text = |i: usize| if i == 25_001 { "wrong".into() } else { format!("{i:5}") };
    let rows: Vec<_> = (0..40_000)
        .map(|i| format!("{} {}", text(i), i % 2).into_bytes())
        .collect();
    let columns: [Described<'_>; 2] = [("COUNT", "I5", &[("TBCOL", "1")]), ("ODD", "I1", &[("TBCOL", "7")])];
    let temporary = Temporary::new("wrong-value", &table("TABLE", &rows, &[], &columns));
    let fits = Fits::open(temporary.name()).unwrap();
    let table = fits.table(1).unwrap();
    for threads in [1, 3] {
        let read = |odd| {
            let plan = Plan::new(&table, &is("ODD", Op::Equal, Literal::Integer(odd)), TERMS).unwrap();
            let reader = fits.reader(&table, threads);
            reader.read_matches(Choice::Span(0, table.rows), &plan, &[0])
        };
        let (count, found) = read(0).unwrap();
        let [Values::Same(numbers)] = &found[..] else {
            panic!("no column is ragged");
        };
        assert_eq!(count, 20_000);
        assert!(numbers.numbers::<i32>().iter().copied().eq((0..40_000).step_by(2)));
        assert!(read(1).is_err_and(|error| error.text().contains("column COUNT")));
    }
}

#[test]
fn rows_that_pass_a_test() {
    let (fits, table) = open(all_kinds());
    let find = |test: &Test| {
        let plan = Plan::new(&table, test, TERMS)?;
        fits.reader(&table, 2).matches(Choice::Span(0, 500), &plan)
    };
    let expect = |test: Test, holds: &dyn Fn(usize) -> bool| {
        let expected: Vec<_> = (0..500).filter(|&row| holds(row)).collect();
        assert_eq!(find(&test).unwrap(), expected, "{test:?}");
    };
    let integer = Literal::Integer;
    let text = |text: &str| Literal::Text(text.as_bytes().into());
    // Row 7 has no value.
    expect(is("SHORT", Op::Less, integer(10)), &|i| i < 10 && i != 7);
    expect(is("SHORT", Op::Different, integer(3)), &|i| i != 3 && i != 7);
    expect(is("SHORT", Op::GreaterOrEqual, Literal::Real(497.5)), &|i| i > 497);
    expect(is("SHORT", Op::Equal, Literal::Real(5.5)), &|_| false);
    expect(is("SHORT", Op::Less, integer(1 << 90)), &|i| i != 7);
    let is_not_less = [is("SHORT", Op::Less, integer(490)).0, vec![Step::Not]].concat();
    expect(Test(is_not_less), &|i| i >= 490);
    let is_missing = Test(vec![Step::IsMissing("SHORT".into(), false)]);
    expect(is_missing.clone(), &|i| i == 7);
    // Row 0 has none here.
    expect(is("UNSIGNED", Op::LessOrEqual, integer(2)), &|i| i == 1 || i == 2);
    expect(is("REAL", Op::Greater, Literal::Real(124.0)), &|i| i > 496);
    expect(is("NAME", Op::Equal, text("row42")), &|i| i == 42);
    expect(is("FLAG", Op::Equal, text("T")), &|i| i % 3 == 0);
    expect(is("SCALED", Op::Less, Literal::Real(102.0)), &|i| {
        i % 256 < 4 && i % 256 != 3
    });
    let some = vec![integer(4), Literal::Null, integer(7), integer(1 << 40), integer(499)];
    let one_of = |name: &str, all, is_other| Test(vec![Step::OneOf(name.into(), all, is_other)]);
    expect(one_of("SHORT", some.clone(), false), &|i| i == 4 || i == 499);
    expect(one_of("SHORT", some, true), &|i| ![4, 7, 499].contains(&i));
    let names = vec![text("row1"), text("row9 ")];
    expect(one_of("NAME", names, false), &|i| i == 1 || i == 9);
    let between = |is_other| Test(vec![Step::Between("SHORT".into(), integer(5), integer(9), is_other)]);
    expect(between(false), &|i| (5..=9).contains(&i) && i != 7);
    expect(between(true), &|i| !(5..=9).contains(&i));
    expect(joined(between(false), is_missing, Step::Or), &|i| (5..=9).contains(&i));
    let is_true = is("FLAG", Op::Equal, Literal::Bool(true));
    expect(joined(between(false), is_true, Step::And), &|i| i == 6 || i == 9);

    let wrong = [
        is("BITS", Op::Equal, integer(1)),
        is("PAIR", Op::Equal, integer(1)),
        is("NAME", Op::Equal, integer(1)),
        is("SHORT", Op::Equal, text("one")),
        is("SHORT", Op::Equal, Literal::Null),
        is("FLAG", Op::Equal, integer(2)),
        is("NOBODY", Op::Equal, integer(1)),
    ];
    for test in wrong {
        assert!(matches!(find(&test), Err(Error::Argument(_))), "{test:?}");
    }
    let good = || is("SHORT", Op::Equal, integer(1));
    for lacking in [
        vec![],
        vec![Step::Not],
        [good().0, vec![Step::And]].concat(),
        [good().0, good().0].concat(),
    ] {
        assert!(matches!(find(&Test(lacking)), Err(Error::Internal(_))));
    }
}

/// One value of a cell with several, or one of its texts. Nobody has to read the others.
#[test]
fn rows_that_pass_a_test_of_one_value_of_a_cell() {
    let rows: Vec<_> = (0..300i32)
        .map(|i| {
            let mut row: Vec<u8> = [i, -i, 2 * i].map(i32::to_be_bytes).concat();
            row.extend([0b1010_0000 | (i % 2) as u8, if i % 5 == 0 { 0b0100_0000 } else { 0 }]);
            row.extend(format!("a{:<3}b{i:<3}rest", i % 4).as_bytes());
            row.extend(if i % 3 == 0 { b"TF" } else { b"FT" });
            row.extend([i as u8, 3, 1]);
            row
        })
        .collect();
    let columns: [Described<'_>; 6] = [
        ("MAGS", "3J", &[("TNULL", "-7")]),
        ("BITS", "10X", &[]),
        ("NAMES", "12A4", &[]),
        ("FLAGS", "2L", &[]),
        ("SCALED", "2B", &[("TSCAL", "0.5"), ("TNULL", "3")]),
        ("ONE", "1B", &[]),
    ];
    let plain = table("BINTABLE", &rows, &[], &columns);
    let of = |column: &str, element| Subject {
        column: column.to_owned(),
        part: Part::One(element),
    };
    let (integer, text) = (Literal::Integer, |text: &str| Literal::Text(text.as_bytes().into()));
    let is = |column, element, op, literal| vec![Step::Compare(of(column, element), op, literal)];
    let ways = [plain.clone(), pack(&plain, 7, "GZIP_2"), pack(&plain, 1000, "RICE_1")];
    for file in ways {
        let (fits, table) = open(file);
        let find = |steps: &[Step], choice: Choice<'_>| {
            let plan = Plan::new(&table, &Test(steps.to_vec()), TERMS)?;
            let reader = fits.reader(&table, 2);
            let found = reader.matches(choice, &plan)?;
            // The values come with the test, or later.
            let (count, _) = reader.read_matches(choice, &plan, &[1, 0])?;
            assert_eq!(count, found.len());
            Ok(found)
        };
        let expect = |steps: Vec<Step>, passes: &dyn Fn(i32) -> bool| {
            let expected: Vec<_> = (0..300).filter(|&i| passes(i as i32)).collect();
            assert_eq!(find(&steps, Choice::Span(0, 300)).unwrap(), expected, "{steps:?}");
            let some: Vec<_> = (0..300).rev().step_by(3).collect();
            let expected: Vec<_> = some.iter().copied().filter(|&i| passes(i as i32)).collect();
            assert_eq!(find(&steps, Choice::List(&some)).unwrap(), expected, "{steps:?}");
        };
        expect(is("MAGS", 0, Op::Less, integer(10)), &|i| i < 10);
        // Row 7 has no value here.
        expect(is("MAGS", 1, Op::Greater, integer(-10)), &|i| i < 10 && i != 7);
        expect(is("MAGS", 2, Op::GreaterOrEqual, integer(590)), &|i| i >= 295);
        expect(vec![Step::IsMissing(of("MAGS", 1), false)], &|i| i == 7);
        expect(is("BITS", 0, Op::Equal, integer(1)), &|_| true);
        expect(is("BITS", 1, Op::Equal, integer(1)), &|_| false);
        expect(vec![Step::Holds(of("BITS", 7))], &|i| i % 2 == 1);
        expect(vec![Step::Holds(of("BITS", 9)), Step::Not], &|i| i % 5 != 0);
        expect(is("NAMES", 0, Op::Equal, text("a2")), &|i| i % 4 == 2);
        expect(is("NAMES", 1, Op::Equal, text("b42")), &|i| i == 42);
        expect(vec![Step::Holds(of("FLAGS", 1))], &|i| i % 3 != 0);
        expect(is("SCALED", 0, Op::Less, Literal::Real(2.0)), &|i| {
            i % 256 < 4 && i % 256 != 3
        });
        expect(vec![Step::IsMissing(of("SCALED", 1), true)], &|_| false);
        expect(is("ONE", 0, Op::Equal, integer(1)), &|_| true);
        let both = [
            is("MAGS", 0, Op::Greater, integer(3)),
            is("MAGS", 2, Op::Less, integer(20)),
            vec![Step::And],
        ];
        expect(both.concat(), &|i| i > 3 && i < 10);
        let sum = vec![
            Term::Column(of("MAGS", 0)),
            Term::Column(of("MAGS", 1)),
            Term::Call(Function::Subtract),
        ];
        expect(vec![Step::Relate(sum, Op::Greater, vec![Term::Whole(500)])], &|i| {
            i > 250
        });

        // All values of a cell.
        let each = |column: &str| Subject {
            column: column.to_owned(),
            part: Part::Each,
        };
        let all_of = |column, op, literal, fold| vec![Step::Compare(each(column), op, literal), fold];
        // MAGS are i, -i without a value in row 7, and 2 * i.
        expect(all_of("MAGS", Op::Greater, integer(20), Step::Any), &|i| i > 10);
        expect(
            all_of("MAGS", Op::Greater, integer(20), Step::Count(Op::Equal, 2)),
            &|i| i > 20,
        );
        expect(all_of("MAGS", Op::Less, integer(20), Step::All), &|i| i < 10 && i != 7);
        let not_any = [all_of("MAGS", Op::Greater, integer(20), Step::Any), vec![Step::Not]].concat();
        expect(not_any, &|i| i <= 10 && i != 7);
        expect(vec![Step::IsMissing(each("MAGS"), false), Step::Any], &|i| i == 7);
        expect(
            vec![Step::Holds(each("BITS")), Step::Count(Op::GreaterOrEqual, 4)],
            &|i| i % 2 == 1 && i % 5 == 0,
        );
        expect(vec![Step::Holds(each("FLAGS")), Step::All], &|_| false);
        expect(all_of("NAMES", Op::Equal, text("b42"), Step::Any), &|i| i == 42);
        expect(
            all_of("NAMES", Op::Equal, text("rest"), Step::Count(Op::Equal, 1)),
            &|_| true,
        );
        expect(all_of("ONE", Op::Equal, integer(1), Step::All), &|_| true);
        // One value of the row beside each of the cell, and conditions of both kinds.
        let above = |column| {
            Step::Relate(
                vec![Term::Column(each("MAGS"))],
                Op::Greater,
                vec![Term::Column(column)],
            )
        };
        expect(vec![above(of("MAGS", 0)), Step::Count(Op::Equal, 1)], &|i| i > 0);
        let both = vec![
            above(of("SCALED", 0)),
            Step::Holds(of("FLAGS", 0)),
            Step::And,
            Step::All,
            Step::Holds(of("FLAGS", 1)),
            Step::Or,
        ];
        expect(both, &|i| i % 3 != 0);
        // The sum is 2 * i, and 3 * i in row 7.
        let fold = |name: &str| vec![Term::Column(each("MAGS")), Term::Call(Function::named(name).unwrap())];
        let compared = |name, op, number| vec![Step::Relate(fold(name), op, vec![Term::Whole(number)])];
        expect(compared("sum", Op::Equal, 14), &|_| false);
        expect(compared("sum", Op::Equal, 21), &|i| i == 7);
        expect(compared("sum", Op::Less, 21), &|i| i <= 10 && i != 7);
        expect([compared("sum", Op::Less, 21), vec![Step::Not]].concat(), &|i| {
            i > 10 || i == 7
        });
        expect(compared("mean", Op::Equal, 2), &|i| i == 3);
        // The one in the middle is i, or 3 * i / 2 of two.
        expect(compared("median", Op::Equal, 100), &|i| i == 100);
        expect(compared("median", Op::Equal, 10), &|i| i == 10);
        let of_two = vec![Step::Relate(fold("median"), Op::Equal, vec![Term::Real(10.5)])];
        expect(of_two, &|i| i == 7);
        // The squares of the distances from 2 * i / 3 add up to 14 * i * i / 3.
        let deviation = |i: i32| match i {
            7 => 24.5_f64.sqrt(),
            i => f64::from(i) * (7.0_f64 / 3.0).sqrt(),
        };
        let wide = vec![Step::Relate(fold("stddev"), Op::Greater, vec![Term::Real(150.0)])];
        expect(wide, &|i| deviation(i) > 150.0);
        let narrow = vec![Step::Relate(fold("stddev"), Op::Less, vec![Term::Real(5.0)])];
        expect(narrow, &|i| deviation(i) < 5.0);
        expect(compared("cellmin", Op::Less, -200), &|i| i > 200);
        expect(compared("cellmax", Op::GreaterOrEqual, 400), &|i| i >= 200);
        let far_from_mean = vec![
            Step::Relate(vec![Term::Column(each("MAGS"))], Op::Less, fold("mean")),
            Step::Any,
        ];
        expect(far_from_mean, &|i| i > 0);

        for wrong in [
            vec![Step::Holds(each("FLAGS"))],
            vec![above(of("NAMES", 0)), Step::Any],
            vec![
                Step::Relate(
                    vec![Term::Column(each("MAGS"))],
                    Op::Less,
                    vec![Term::Column(each("SCALED"))],
                ),
                Step::Any,
            ],
            is("MAGS", 3, Op::Equal, integer(1)),
            is("BITS", 10, Op::Equal, integer(1)),
            is("NAMES", 3, Op::Equal, text("rest")),
            is("ONE", 1, Op::Equal, integer(1)),
            vec![Step::Holds(of("MAGS", 0))],
            vec![Step::Holds("FLAGS".into())],
            is("NOBODY", 0, Op::Equal, integer(1)),
        ] {
            let found = find(&wrong, Choice::Span(0, 300));
            assert!(matches!(found, Err(Error::Argument(_))), "{wrong:?}");
        }
    }
}

/// Numbers that a test computes. Rows 7 of SHORT and 0 of UNSIGNED have no value.
#[test]
fn rows_that_pass_a_test_with_formulas() {
    let (fits, table) = open(all_kinds());
    let find = |test: &Test| {
        let plan = Plan::new(&table, test, TERMS)?;
        fits.reader(&table, 1).matches(Choice::Span(0, 500), &plan)
    };
    let expect = |steps: Vec<Step>, passes: &dyn Fn(usize) -> bool| {
        let expected: Vec<_> = (0..500).filter(|&i| passes(i)).collect();
        assert_eq!(find(&Test(steps.clone())).unwrap(), expected, "{steps:?}");
    };
    // SHORT is the number of the row.
    let short = || Term::Column("SHORT".into());
    let call = |mut terms: Vec<Term>, name| {
        terms.push(Term::Call(Function::named(name).unwrap()));
        terms
    };
    let with = |number, name| call(vec![short(), Term::Whole(number)], name);
    let is = |left, op, number| Step::Relate(left, op, vec![Term::Whole(number)]);
    let is_there = |i: usize| i != 7;

    expect(vec![is(with(4, "&"), Op::Equal, 4)], &|i| is_there(i) && i & 4 != 0);
    expect(vec![is(with(1, "|"), Op::Equal, 5)], &|i| i == 4 || i == 5);
    expect(vec![is(with(-10, "+"), Op::Less, -5)], &|i| i < 5);
    expect(vec![is(with(7, "%"), Op::Equal, 3)], &|i| i % 7 == 3);
    expect(vec![is(call(vec![short()], "neg"), Op::Greater, -3)], &|i| i < 3);
    expect(vec![is(call(vec![short()], "sqrt"), Op::GreaterOrEqual, 3)], &|i| {
        i >= 9
    });
    // In 64 bits these would start again from below.
    let large = i128::from(i64::MAX);
    expect(vec![is(with(large, "*"), Op::Greater, large)], &|i| {
        i > 1 && is_there(i)
    });
    expect(vec![is(with(large, "*"), Op::LessOrEqual, large)], &|i| i < 2);
    let square = vec![short(), short(), Term::Call(Function::Multiply)];
    expect(vec![Step::Relate(square, Op::Equal, vec![short()])], &|i| i < 2);
    let real = vec![Term::Column("REAL".into())];
    expect(vec![Step::Relate(real, Op::Less, vec![short()])], &|i| {
        i > 0 && is_there(i)
    });

    // A number that is missing passes no comparison, and not the opposite either.
    let inverse = || call(vec![Term::Whole(100), short()], "/");
    let is_small = || is(inverse(), Op::Less, 10);
    expect(vec![is_small()], &|i| i > 10);
    expect(vec![is_small(), Step::Not], &|i| (1..=10).contains(&i) && is_there(i));
    expect(vec![Step::IsUndefined(inverse(), false)], &|i| i == 0 || i == 7);
    expect(vec![Step::IsUndefined(inverse(), true)], &|i| i != 0 && i != 7);
    let is_first = Step::Compare("SHORT".into(), Op::Less, Literal::Integer(3));
    expect(vec![is_small(), is_first.clone(), Step::Or], &|i| {
        !(3..=10).contains(&i)
    });
    expect(vec![is_small(), is_first, Step::Or, Step::Not], &|i| {
        (3..=10).contains(&i) && is_there(i)
    });

    expect(vec![Step::Holds("FLAG".into())], &|i| i % 3 == 0);
    expect(vec![Step::Holds("FLAG".into()), Step::Not], &|i| i % 3 != 0);

    let column = |name: &str| vec![Term::Column(name.into())];
    let wrong = [
        Step::Holds("SHORT".into()),
        is(column("NAME"), Op::Equal, 1),
        is(column("PAIR"), Op::Equal, 1),
        is(column("NOBODY"), Op::Equal, 1),
        is(vec![], Op::Equal, 1),
        is(vec![short(), short()], Op::Equal, 1),
        is(call(vec![short()], "+"), Op::Equal, 1),
        is(call(vec![short(), Term::Real(1.0)], "&"), Op::Equal, 1),
        is(call(vec![short(), Term::Column("FLAG".into())], "&"), Op::Equal, 1),
        is(with(i128::MAX, "*"), Op::Equal, 1),
    ];
    for step in wrong {
        assert!(
            matches!(find(&Test(vec![step.clone()])), Err(Error::Argument(_))),
            "{step:?}"
        );
    }
}

/// Whichever way they are nested, on a thread that has hardly any stack.
#[test]
fn a_test_with_very_many_parts() {
    const PARTS: usize = 100_000;
    let bytes = all_kinds();
    let number = |i: usize| is("SHORT", Op::Equal, Literal::Integer(2 * i as i128)).0;
    let numbers = || (0..PARTS).flat_map(number);
    let to_the_left = (0..PARTS).flat_map(|i| [number(i), vec![Step::Or; usize::from(i > 0)]].concat());
    let to_the_right = numbers().chain(vec![Step::Or; PARTS - 1]);
    let turned = number(0).into_iter().chain(vec![Step::Not; PARTS]);
    // Two parts become one, two of these one, and so on.
    let halves = |i: usize| vec![Step::Or; (i + 1).trailing_zeros() as usize];
    let in_halves = (0..1 << 16).flat_map(|i| [number(i), halves(i)].concat());
    let even = |row: &usize| row.is_multiple_of(2);
    let tests: [(Vec<Step>, Vec<usize>); 4] = [
        (to_the_left.collect(), (0..20).filter(even).collect()),
        (to_the_right.collect(), (0..20).filter(even).collect()),
        (in_halves.collect(), (0..20).filter(even).collect()),
        (turned.collect(), vec![0]),
    ];
    let work = move || {
        let (fits, table) = open(bytes);
        for (steps, rows) in tests {
            let plan = Plan::new(&table, &Test(steps), TERMS).unwrap();
            assert_eq!(
                fits.reader(&table, 1).matches(Choice::Span(0, 20), &plan).unwrap(),
                rows
            );
        }
    };
    let thread = std::thread::Builder::new().stack_size(512 << 10).spawn(work);
    thread.unwrap().join().unwrap();
}

#[test]
fn columns_for_arrow() {
    let (fits, table) = open(all_kinds());
    let wishes = Wishes {
        text: Some(Encoding::Utf8),
        strips: true,
        sees_missing: true,
    };
    let get = |name: &str, wishes| {
        let column = &table.columns[table.index(name).unwrap()];
        arrow::column(column, one(&fits, &table, Choice::Span(0, 500), name), 500, wishes, 2).unwrap()
    };
    let bytes = |array: &Option<Array>| array.as_ref().unwrap().bytes().to_vec();
    let short = get("SHORT", wishes);
    assert_eq!((&short.format[..], short.length, short.missing), ("s", 500, 1));
    assert_eq!(bytes(&short.buffers[0])[..2], [0b0111_1111, 0xff]);
    let names = get("NAME", wishes);
    let offsets = names.buffers[1].as_ref().unwrap();
    assert_eq!(
        (&names.format[..], &offsets.numbers::<i32>()[..3]),
        ("u", &[0, 4, 8][..])
    );
    assert!(bytes(&names.buffers[2]).starts_with(b"row0row1row2"));
    let raw = Wishes { text: None, ..wishes };
    assert_eq!(get("NAME", raw).format, "w:7");
    let bits = get("BITS", wishes);
    assert_eq!((&bits.format[..], &bits.children[0].format[..]), ("+w:10", "b"));
    assert_eq!(bytes(&bits.children[0].buffers[1])[..2], [0b0000_0101, 0b0001_0110]);
    let pairs = one(&fits, &table, Choice::Span(0, 500), "PAIR");
    let column = &table.columns[table.index("PAIR").unwrap()];
    assert!(matches!(
        arrow::column(column, pairs, 500, wishes, 1),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn text_in_any_encoding() {
    let rows = [
        b"caf\xe9 ".to_vec(),
        b"\0\xe9\xe9\xe9\xe9".to_vec(),
        b" \xe9\xe9  ".to_vec(),
    ];
    let (fits, table) = open(table("BINTABLE", &rows, &[], &[("NAME", "5A", &[])]));
    let get = |text| {
        let wishes = Wishes {
            text,
            strips: true,
            sees_missing: true,
        };
        let values = one(&fits, &table, Choice::Span(0, 3), "NAME");
        arrow::column(&table.columns[0], values, 3, wishes, 1).unwrap()
    };
    for encoding in [None, Some(Encoding::Ascii), Some(Encoding::Utf8)] {
        assert_eq!(get(encoding).format, "w:5");
    }
    let names = get(Some(Encoding::Latin1));
    let part = |i: usize| names.buffers[i].as_ref().unwrap();
    assert_eq!(part(1).numbers::<i32>(), [0, 5, 5, 10]);
    assert_eq!(part(2).bytes(), "café éé".as_bytes());
}

/// Read every column of a file that may be damaged, and test it. Returns how many could be read.
fn ask(bytes: Vec<u8>) -> usize {
    let fits = Fits::in_memory(bytes);
    let Ok(table) = fits.table(1) else { return 0 };
    let reader = fits.reader(&table, 1);
    let all = Choice::Span(0, table.rows);
    let mut good = 0;
    for (index, column) in table.columns.iter().enumerate() {
        let wishes = Wishes {
            text: Some(Encoding::Utf8),
            strips: true,
            sees_missing: true,
        };
        if let Ok(mut values) = reader.read(all, &[index]) {
            let _ = arrow::column(column, values.remove(0), table.rows, wishes, 1).is_ok();
            good += 1;
        }
        for literal in [Literal::Integer(3), Literal::Text(b"a".into())] {
            let test = is(&column.name, Op::Less, literal);
            let _ = Plan::new(&table, &test, TERMS).map(|plan| reader.matches(all, &plan).is_ok());
        }
    }
    good
}

/// Headers with formats and sizes that no program would write, but that fit to each other as far as anybody can tell.
#[test]
fn odd_tables_are_errors() {
    const ODD: [&str; 12] = [
        "0",
        "1",
        "2",
        "3",
        "8",
        "255",
        "2147483648",
        "1099511627776",
        "4611686018427387904",
        "9223372036854775807",
        "-1",
        "-9223372036854775808",
    ];
    let mut random = Random::default();
    let mut good = 0;
    for _ in 0..6000 {
        let is_packed = random.below(3) == 0;
        let (mut row, mut cards) = (0, Vec::new());
        let columns = random.below(4);
        let odd = |random: &mut Random| ODD[random.below(ODD.len())];
        for i in 1..=columns {
            let letter = random.below(11);
            let (letter, size) = (
                "LXBAIJKEDCM".as_bytes()[letter],
                [1, 0, 1, 1, 2, 4, 8, 4, 8, 8, 16][letter],
            );
            let repeat = random.below(4);
            let array = ["", "", "P", "Q"][random.below(4)];
            row += match array {
                "P" => 8 * repeat,
                "Q" => 16 * repeat,
                _ if size == 0 => repeat.div_ceil(8),
                _ => size * repeat,
            };
            let repeat = if random.below(20) == 0 {
                odd(&mut random).into()
            } else {
                repeat.to_string()
            };
            let form = format!("{repeat}{array}{}", letter as char);
            if is_packed {
                let codec = ["GZIP_1", "GZIP_2", "RICE_1"][random.below(3)];
                cards.extend([
                    format!("TFORM{i}  = '1QB'"),
                    format!("ZFORM{i}  = '{form}'"),
                    format!("ZCTYP{i}  = '{codec}'"),
                ]);
            } else {
                cards.push(format!("TFORM{i}  = '{form}'"));
            }
            if random.below(3) == 0 {
                cards.push(format!("TNULL{i}  = {}", odd(&mut random)));
            }
        }
        let rows = if random.below(4) == 0 {
            odd(&mut random).into()
        } else {
            random.below(6).to_string()
        };
        let mut start = vec![
            "XTENSION= 'BINTABLE'".into(),
            "BITPIX  = 8".into(),
            "NAXIS   = 2".into(),
        ];
        if is_packed {
            start.extend([
                format!("NAXIS1  = {}", 16 * columns),
                format!("NAXIS2  = {}", random.below(6)),
                format!("PCOUNT  = {}", random.below(3000)),
                "ZTABLE  = T".into(),
                format!("ZNAXIS1 = {row}"),
                format!("ZNAXIS2 = {rows}"),
                format!("ZPCOUNT = {}", odd(&mut random)),
                format!("ZTILELEN= {}", odd(&mut random)),
            ]);
        } else {
            start.extend([
                format!("NAXIS1  = {row}"),
                format!("NAXIS2  = {rows}"),
                format!("PCOUNT  = {}", random.below(3000)),
            ]);
        }
        start.extend(["GCOUNT  = 1".into(), format!("TFIELDS = {columns}")]);
        let cards: Vec<_> = start.iter().chain(&cards).map(|card| &card[..]).collect();
        let most = [2, 4, 256][random.below(3)];
        let data: Vec<_> = (0..random.below(6000)).map(|_| random.below(most) as u8).collect();
        good += ask([&all_kinds()[..common::BLOCK], &common::hdu(&cards, &data)].concat());
    }
    assert!(good > 1000, "only {good} columns could be read");
}

/// A header can say that a cell has more bytes than there are anywhere. Without rows, that takes no room.
#[test]
fn cells_that_are_longer_than_any_memory() {
    let cards = [
        "XTENSION= 'BINTABLE'",
        "BITPIX  = 8",
        "NAXIS   = 2",
        "NAXIS1  = 5000000000000",
        "NAXIS2  = 0",
        "PCOUNT  = 0",
        "GCOUNT  = 1",
        "TFIELDS = 2",
        "TTYPE1  = 'LONG'",
        "TFORM1  = '1000000000000B'",
        "TFORM2  = '4000000000000B'",
    ];
    let (fits, table) = open([&all_kinds()[..common::BLOCK], &common::hdu(&cards, &[])].concat());
    let array = read(&fits, &table, Choice::Span(0, 0), "LONG");
    assert_eq!((array.shape(), array.bytes().len()), (&[0, 1_000_000_000_000][..], 0));
}

#[test]
fn damaged_tables_are_errors() {
    let mut random = Random::default();
    let packed = [pack(&all_kinds(), 200, "GZIP_2"), pack(&ragged(), 7, "RICE_1")];
    for good in [all_kinds(), ragged(), table_with_text("1234")]
        .into_iter()
        .chain(packed)
    {
        assert!(ask(good.clone()) > 0);
        (0..2000).for_each(|_| _ = ask(random.damage(&good)));
    }
}

#[test]
fn whole_tables_come_back() {
    let primary = &all_kinds()[..common::BLOCK];
    for plain in [all_kinds(), ragged()] {
        for (tile, codec) in [(1, "GZIP_1"), (7, "GZIP_2"), (13, "RICE_1"), (600, "GZIP_2")] {
            let packed = Temporary::new("packed", &pack(&plain, tile, codec));
            let out = Temporary::new("unpacked", primary);
            let end = unpack(packed.name(), 1, out.name(), primary.len() as u64).unwrap();
            let bytes = std::fs::read(&out.0).unwrap();
            assert!(
                end as usize == bytes.len() && bytes == plain,
                "tiles of {tile}, {codec}"
            );
        }
    }
}

#[test]
fn damaged_tables_do_not_come_back() {
    let mut random = Random::default();
    let out = Temporary::new("damaged-out", b"");
    for good in [pack(&all_kinds(), 200, "GZIP_2"), pack(&ragged(), 7, "RICE_1")] {
        let mut errors = 0;
        for _ in 0..1000 {
            let damaged = Temporary::new("damaged-in", &random.damage(&good));
            errors += i32::from(unpack(damaged.name(), 1, out.name(), 0).is_err());
            // Whatever the cards say, the disk does not fill up.
            assert!(std::fs::metadata(&out.0).unwrap().len() < 100_000_000);
        }
        assert!((100..1000).contains(&errors), "{errors}");
    }
}
