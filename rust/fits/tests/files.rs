//! Whole files: what is in them, what a damaged one does, and what happens when one changes.

use std::sync::Arc;

use bolide_base::{Array, Error, slow};
use common::{BLOCK, Random, Temporary, hdu};
use torchfits::images::{self, Cutouts};
use torchfits::stacks::{self, Hdus, Padded, Stack};
use torchfits::{Fits, Held, Kind, Needs, Which, about, cards};

mod common;

fn image(name: &str, first: i16) -> Vec<u8> {
    image_of(name, first, [4, 3])
}

/// So many columns and rows with numbers that begin with the first one.
fn image_of(name: &str, first: i16, [columns, rows]: [i16; 2]) -> Vec<u8> {
    let cards = [
        "XTENSION= 'IMAGE   '",
        "BITPIX  =                   16",
        "NAXIS   =                    2",
        &format!("NAXIS1  = {columns:20}"),
        &format!("NAXIS2  = {rows:20}"),
        "PCOUNT  =                    0",
        "GCOUNT  =                    1",
        &format!("EXTNAME = '{name}'"),
    ];
    let pixels = (first..first + columns * rows).flat_map(i16::to_be_bytes);
    hdu(&cards, &pixels.collect::<Vec<u8>>())
}

/// An empty HDU, three images, a table, and one more image.
fn file() -> Vec<u8> {
    let empty = hdu(
        &[
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
        ],
        &[],
    );
    let table = [
        "XTENSION= 'BINTABLE'",
        "BITPIX  =                    8",
        "NAXIS   =                    2",
        "NAXIS1  =                    6",
        "NAXIS2  =                    2",
        "PCOUNT  =                    0",
        "GCOUNT  =                    1",
        "TFIELDS =                    2",
        "TTYPE1  = 'A       '",
        "TFORM1  = 'J       '",
        "TTYPE2  = 'B       '",
        "TFORM2  = 'I       '",
        "EXTNAME = 'ROWS    '",
    ];
    [
        empty,
        image("ONE", 0),
        image("TWO", 100),
        image("THREE", 200),
        hdu(&table, &[0, 0, 0, 1, 0, 2, 0, 0, 0, 3, 0, 4]),
        image("LAST", 300),
    ]
    .concat()
}

fn pixels(fits: &Fits, hdu: &Which) -> Vec<i16> {
    let image = fits.image(fits.number(hdu).unwrap()).unwrap();
    images::read_whole(&image, false, 1).unwrap().numbers().to_vec()
}

fn name(name: &str) -> Which {
    Which::Name(name.to_owned())
}

#[test]
fn keywords_are_read_as_the_type_that_somebody_wants() {
    let cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    0",
        "EXPTIME =                 90.5",
        "GAIN    =              1.25D+1",
        "SEEING  = '0.8     '",
        "FILTER  = 'r       '",
        "EMPTY   =",
        "TOOMUCH =               1E+999",
    ];
    let fits = Fits::in_memory(hdu(&cards, &[]));
    let hdu = fits.hdu(0, "").unwrap();
    let names = [
        "EXPTIME", "GAIN", "SEEING", "BITPIX", "SIMPLE", "FILTER", "EMPTY", "TOOMUCH", "MISSING",
    ];
    let (none, some) = (None::<f64>, Some::<f64>);
    assert_eq!(
        names.map(|name| hdu.real(name.as_bytes())),
        [
            some(90.5),
            some(12.5),
            some(0.8),
            some(8.0),
            some(1.0),
            none,
            none,
            none,
            none
        ]
    );
    assert_eq!(hdu.integer(b"EXPTIME"), Some(90));
    assert_eq!(hdu.string(b"FILTER").as_deref(), Some(&b"r"[..]));
}

#[test]
fn a_damaged_card_is_not_a_missing_one() {
    let cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    0",
        "GAIN    =                  1.5",
        "TEXT    = '42      '",
        "NOTHING =",
        "EXPTIME = 'unknown '",
        "RAWGAIN =              1.5.2.7",
    ];
    let (fits, _) = Fits::from_bytes(Arc::new(hdu(&cards, &[]))).unwrap();
    let hdu = fits.hdu(0, "a test").unwrap();
    let whole = |name: &str| hdu.try_integer(name.as_bytes()).map_err(|error| error.to_string());
    let real = |name: &str| hdu.try_real(name.as_bytes()).map_err(|error| error.to_string());
    assert_eq!((whole("GAIN"), real("GAIN")), (Ok(Some(1)), Ok(Some(1.5))));
    assert_eq!((whole("TEXT"), real("TEXT")), (Ok(Some(42)), Ok(Some(42.0))));
    assert_eq!((whole("SIMPLE"), real("SIMPLE")), (Ok(Some(1)), Ok(Some(1.0))));
    for name in ["ABSENT", "NOTHING"] {
        assert_eq!((whole(name), real(name)), (Ok(None), Ok(None)), "{name}");
    }
    for (name, card) in [("EXPTIME", cards[6]), ("RAWGAIN", cards[7])] {
        let error = format!("this is no number: {card}");
        assert_eq!((whole(name), real(name)), (Err(error.clone()), Err(error)));
        assert_eq!((hdu.integer(name.as_bytes()), hdu.real(name.as_bytes())), (None, None));
    }
}

/// What the header of a compressed table says about the one that it holds.
#[test]
fn a_compressed_table_has_the_header_of_the_other_one() {
    let empty = hdu(
        &[
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
        ],
        &[],
    );
    let packed = [
        "XTENSION= 'BINTABLE'",
        "BITPIX  =                    8",
        "NAXIS   =                    2",
        "NAXIS1  =                    8",
        "NAXIS2  =                    1",
        "PCOUNT  =                    4",
        "GCOUNT  =                    1",
        "TFIELDS =                    1",
        "TTYPE1  = 'A       '",
        "TFORM1  = '1PB(4)  '",
        "EXTNAME = 'ROWS    '",
        "ZTABLE  =                    T",
        "ZTILELEN=                   50",
        "ZNAXIS1 =                    4",
        "ZNAXIS2 =                   50",
        "ZPCOUNT =                    0",
        "ZFORM1  = 'J       '",
        "ZCTYP1  = 'GZIP_1  '",
        "CHECKSUM= 'of what is packed'",
        "DATASUM = '1       '",
        "ZHECKSUM= 'of the other one'",
        "ZDATASUM= '2       '",
    ];
    let (fits, _) = Fits::from_bytes(Arc::new([empty, hdu(&packed, &[0; 12])].concat())).unwrap();
    let plain = fits.hdu(1, "a test").unwrap().unpacked().unwrap();
    let text = |name: &str| {
        plain
            .string(name.as_bytes())
            .map(|text| String::from_utf8(text).unwrap())
    };
    let whole = |name: &str| plain.integer(name.as_bytes());
    assert_eq!(
        (whole("NAXIS1"), whole("NAXIS2"), whole("PCOUNT")),
        (Some(4), Some(50), Some(0))
    );
    assert_eq!(
        (text("TFORM1").as_deref(), text("EXTNAME").as_deref()),
        (Some("J"), Some("ROWS"))
    );
    assert_eq!(
        (text("CHECKSUM").as_deref(), text("DATASUM").as_deref()),
        (Some("of the other one"), Some("2"))
    );
    for card in &packed[11..18] {
        assert_eq!(plain.value(card[..8].trim_end().as_bytes()), None, "{card}");
    }
}

/// A path is no text, and nothing in it means an extension.
#[test]
fn a_path_can_have_any_bytes() {
    let folder = std::env::temp_dir().join(format!("torchfits-paths-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    #[cfg(target_os = "linux")]
    let odd = <std::ffi::OsString as std::os::unix::ffi::OsStringExt>::from_vec(b"odd\xff[1].fits".to_vec());
    #[cfg(not(target_os = "linux"))]
    let odd = std::ffi::OsString::from("odd[1].fits");
    let path = folder.join(odd);
    std::fs::write(&path, file()).unwrap();
    assert_eq!(
        pixels(&Fits::open_path(&path).unwrap(), &Which::Number(1))[..3],
        [0, 1, 2]
    );
    std::fs::write(&path, [0x1f, 0x8b, 8, 0]).unwrap();
    let error = Fits::open_path(&path).err().unwrap().to_string();
    assert!(error.contains("[1].fits (failed to uncompress"), "{error}");
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn hdus_are_found_from_any_side() {
    // The last one first, so that nobody has read the headers before it as a whole.
    let fits = Fits::in_memory(file());
    assert_eq!(fits.hdu(5, "").unwrap().kind, Kind::Image);
    assert_eq!(fits.count().unwrap(), 6);
    assert_eq!(fits.find("three").unwrap(), 3);
    assert_eq!(fits.hdu(4, "").unwrap().rows, 2);
    assert_eq!(about::first_with_data(&fits).unwrap(), Some(1));
    assert!(fits.hdu(6, "").is_err() && fits.hdu(-1, "").is_err() && fits.find("FOUR").is_err());

    // The other way around.
    let fits = Fits::in_memory(file());
    let starts: Vec<_> = (0..6).map(|number| fits.hdu(number, "").unwrap().start).collect();
    let others = Fits::in_memory(file());
    assert_eq!(others.count().unwrap(), 6);
    let others: Vec<_> = (0..6).map(|number| others.hdu(number, "").unwrap().start).collect();
    assert_eq!(starts, others);
}

#[test]
fn images_by_number_and_by_name() {
    let temporary = Temporary::new("images", &file());
    let fits = Fits::open(temporary.name()).unwrap();
    assert_eq!(pixels(&fits, &Which::Number(2)), (100..112).collect::<Vec<_>>());
    assert_eq!(pixels(&fits, &name("LAST")), (300..312).collect::<Vec<_>>());

    let read = |hdu: Option<Which>| {
        let (_, _, image) = images::open_if_there(temporary.name(), hdu.as_ref())?;
        images::read_whole(&image, false, 1)
            .ok()
            .map(|array| array.numbers::<i16>()[0])
    };
    assert_eq!(read(Some(Which::Number(1))), Some(0));
    assert_eq!(read(Some(name("two"))), Some(100));
    assert_eq!(read(None), Some(0));
    for missing in [
        Which::Number(4),
        Which::Number(9),
        Which::Number(-1),
        name("ROWS"),
        name(""),
    ] {
        assert_eq!(read(Some(missing)), None);
    }
    let error = Fits::open_image_of(temporary.name(), &Which::Number(4), Needs::All)
        .err()
        .unwrap();
    assert_eq!(error, Error::File("Could not read image parameters".into()));
    // An extension in the name moves the numbers.
    let fits = Fits::open(&format!("{}[2]", temporary.name())).unwrap();
    assert_eq!(pixels(&fits, &Which::Number(1))[0], 200);

    let names = vec![temporary.name().to_owned(); 9];
    let all = stacks::read_files(&names, Some(&Which::Number(3))).unwrap();
    assert!(all.len() == 9 && all.iter().all(|array| array.numbers::<i16>()[0] == 200));
    // Without a number, it is the first one with data in each file. With an extension in the name, that is another one.
    let names = [temporary.name().to_owned(), format!("{}[2]", temporary.name())];
    let first = stacks::read_files(&names, None).unwrap();
    assert_eq!([first[0].numbers::<i16>()[0], first[1].numbers::<i16>()[0]], [0, 100]);
    let counts = stacks::from_headers(&names, |fits| Ok(fits.count()? - fits.first())).unwrap();
    assert_eq!(counts[0], counts[1] + 2);
    let names = [temporary.name().to_owned(), "/no/such/file".to_owned()];
    let missing = stacks::from_headers(&names, Fits::count).err().unwrap();
    assert!(matches!(&missing, Error::Missing(text) if text.starts_with("Error reading /no/such/file: ")));
    let error = stacks::read_files(&names, Some(&Which::Number(1))).err().unwrap();
    assert!(matches!(&error, Error::Missing(text) if text.starts_with("Error reading /no/such/file: ")));
}

#[test]
fn a_name_can_have_a_version() {
    // SCI is there without a version, and with 3 and 2, and ROWS with 1 and with 2, as a table and as an image.
    let with = |version: i64, bytes: Vec<u8>| {
        let card = format!("EXTVER  = {version:20}");
        let end = bytes.chunks(80).position(|card| card.starts_with(b"END")).unwrap() * 80;
        [
            &bytes[..end],
            format!("{card:80}{:80}", "END").as_bytes(),
            &bytes[end + 160..],
        ]
        .concat()
    };
    let bytes = file();
    let starts = {
        let fits = Fits::in_memory(bytes.clone());
        [1, 4, 5].map(|number| fits.hdu(number, "").unwrap().start as usize)
    };
    let empty = bytes[..starts[0]].to_vec();
    let table = with(1, bytes[starts[1]..starts[2]].to_vec());
    let whole = [
        empty.clone(),
        image("SCI", 0),
        with(3, image("SCI", 30)),
        table,
        with(2, image("SCI", 20)),
        with(2, bytes[starts[1]..starts[2]].to_vec()),
        with(2, image("ROWS", 50)),
    ]
    .concat();
    let fits = Fits::in_memory(whole);
    let version = |name: &str, version| Which::Version(name.to_owned(), version);
    let numbers = |hdu: Which| (fits.number(&hdu).ok(), fits.number_of_table(&hdu).ok());
    assert_eq!(numbers(name("sci")), (Some(1), Some(1)));
    assert_eq!(numbers(version("SCI", 1)), (Some(1), Some(1)));
    assert_eq!(numbers(version("sci ", 2)), (Some(4), Some(4)));
    assert_eq!(numbers(version("SCI", 3)), (Some(2), Some(2)));
    assert_eq!(numbers(version("SCI", 4)), (None, None));
    // The same question again gets its answer from what is known.
    assert_eq!(numbers(version("SCI", 2)), (Some(4), Some(4)));
    // A table goes first where only a table will do.
    assert_eq!(numbers(name("ROWS")), (Some(3), Some(3)));
    assert_eq!(numbers(version("ROWS", 2)), (Some(5), Some(5)));
    assert_eq!(numbers(version("PRIMARY", 1)), (Some(0), Some(0)));
    assert_eq!(numbers(version("PRIMARY", 2)), (None, None));
    assert_eq!(fits.first_table().unwrap(), Some(3));
    let Err(Error::File(text)) = fits.number(&version("SCI", 4)) else {
        panic!("this version is not there")
    };
    let all = "1 'SCI', 2 ('SCI', 3), 3 'ROWS', 4 ('SCI', 2), 5 ('ROWS', 2), 6 ('ROWS', 2)";
    assert!(text.contains("HDU name ('SCI', 4)") && text.contains(all), "{text}");

    let images = Fits::in_memory([empty, image("SCI", 0)].concat());
    assert_eq!(images.first_table().unwrap(), None);
}

#[test]
fn windows_and_cutouts() {
    let fits = Fits::in_memory(file());
    let image = fits.image(1).unwrap();
    let window = |corners| {
        let array = images::read_window(&image, corners).unwrap();
        (array.shape().to_vec(), array.numbers::<i16>().to_vec())
    };
    assert_eq!(window([1, 1, 3, 3]), (vec![2, 2], vec![5, 6, 9, 10]));
    assert_eq!(window([-5, 2, 99, i64::MAX]), (vec![1, 4], vec![8, 9, 10, 11]));
    assert_eq!(window([3, 0, 2, 1]), (vec![1, 0], vec![]));
    assert_eq!(window([i64::MAX, 0, i64::MIN, 1]), (vec![1, 0], vec![]));

    let cutouts = Cutouts::new(image.clone(), &[0, 0, 2, 1], 2, 2).unwrap();
    let array = cutouts.read(1).unwrap();
    assert_eq!(array.shape(), [2, 2, 2]);
    assert_eq!(array.numbers::<i16>(), [0, 1, 4, 5, 6, 7, 10, 11]);
    assert!(cutouts.type_for(bolide_base::DType::Float32).is_some());
    assert!(cutouts.type_for(bolide_base::DType::Int32).is_none());
    assert_eq!(
        Cutouts::new(image.clone(), &[], 2, 2).unwrap().read(1).unwrap().shape(),
        [0, 2, 2]
    );
    for (corners, width, height) in [
        ([3, 0], 2, 2),
        ([0, 2], 2, 2),
        ([-1, 0], 1, 1),
        ([0, 0], -1, 1),
        ([0, 0], 1 << 62, 1),
        ([i64::MAX, 0], 1, 1),
    ] {
        let error = Cutouts::new(image.clone(), &corners, width, height).err().unwrap();
        assert!(matches!(error, Error::Argument(_)), "{error}");
    }
}

#[test]
fn images_of_many_files_become_one_array() {
    let files = [Temporary::new("stack-1", &file()), Temporary::new("stack-2", &file())];
    let names = files.each_ref().map(|file| file.name().to_string());
    let stack = |hdus: &Hdus, rows| {
        let stack = Stack::of(&names, hdus, rows)?;
        let read = stack.read().map_err(|error| error.to_string());
        Some((stack.shape(), read.map(|array| array.numbers::<i16>().to_vec())))
    };
    let two = Hdus::Several(vec![Which::Number(3), name("one")]);
    let (shape, numbers) = stack(&two, None).unwrap();
    assert_eq!(shape, [2, 2, 3, 4]);
    let twice = |numbers: Vec<i16>| [&numbers[..], &numbers].concat();
    assert_eq!(numbers.unwrap(), twice((200..212).chain(0..12).collect()));
    // Some rows, or as many as there are.
    let (shape, numbers) = stack(&two, Some([1, 2])).unwrap();
    assert_eq!(
        (&shape[..], numbers.unwrap()),
        (&[2, 2, 1, 4][..], twice((204..208).chain(4..8).collect()))
    );
    let (shape, numbers) = stack(&Hdus::One(name("one")), Some([1, 99])).unwrap();
    assert_eq!(
        (&shape[..], numbers.unwrap()),
        (&[2, 2, 4][..], twice((4..12).collect()))
    );
    for rows in [[3, 4], [2, 2], [2, 1], [usize::MAX, usize::MAX]] {
        assert!(stack(&two, Some(rows)).is_none());
    }

    // An HDU without pixels, a table, one that is not there, and none at all.
    for hdus in [
        vec![Which::Number(0)],
        vec![Which::Number(4)],
        vec![Which::Number(9)],
        vec![],
    ] {
        let hdus = Hdus::Several(hdus);
        assert!(stack(&hdus, None).is_none() && Padded::of(&names, &hdus).is_none());
        assert!(stacks::read_apart(&names, &hdus, None).is_none());
    }
    // What comes later has to be like the first one, and to be there.
    for hdus in [
        [Which::Number(1), Which::Number(4)],
        [Which::Number(1), name("nothing")],
    ] {
        let hdus = Hdus::Several(hdus.to_vec());
        assert!(stack(&hdus, None).unwrap().1.is_err() && Padded::of(&names, &hdus).is_none());
        assert!(stacks::read_apart(&names, &hdus, None).is_none());
    }
    let one = Hdus::One(Which::Number(1));
    let stack = Stack::of(&names, &one, None).unwrap();
    assert!(matches!(stack.read_into(&mut [0; 47]), Err(Error::Argument(_))));
}

#[test]
fn images_from_a_slow_disk_are_read_side_by_side() {
    let of_file = |i: i16| {
        let bytes = [&file()[..BLOCK], &image_of("A", 100 * i, [4, 3 + i % 2])].concat();
        Temporary::new(&format!("slow-{i}"), &bytes)
    };
    let files: Vec<_> = (0..40).map(of_file).collect();
    let mut names: Vec<_> = files.iter().map(|file| file.name().to_owned()).collect();
    let same_size: Vec<_> = names.iter().step_by(2).cloned().collect();
    let hdu = Hdus::One(Which::Number(1));
    let numbers = |array: &Array| array.numbers::<i16>().to_vec();
    let windows = |names: &[String]| {
        let window = |name: &String| (name.clone(), Which::Number(1), [1, 1, 3, 99]);
        stacks::read_windows(&names.iter().map(window).collect::<Vec<_>>())
    };
    let read = || {
        let stack = Stack::of(&same_size, &hdu, None).unwrap().read().unwrap();
        let padded = Padded::of(&names, &hdu).unwrap();
        let mut out = vec![7; 2 * 40 * 16];
        padded.read_into(&mut out).unwrap();
        let each = stacks::read_files(&names, Some(&Which::Number(1))).unwrap();
        let apart = stacks::read_apart(&names, &hdu, None).unwrap();
        let windows = windows(&names).unwrap();
        (
            numbers(&stack),
            out,
            [each, apart, windows].map(|all| all.iter().map(numbers).collect::<Vec<_>>()),
        )
    };
    let quick = read();
    let [each, apart, cut] = &quick.2;
    let first = |i: i16| 100 * i;
    assert!(
        each.iter()
            .zip(0..40)
            .all(|(all, i)| all[..2] == [first(i), first(i) + 1])
            && apart == each
    );
    assert!(cut[1] == [105, 106, 109, 110, 113, 114] && cut[2] == [205, 206, 209, 210]);
    // Then more threads come at once, as many as wait for the shared storage of a cluster.
    slow::expect_very_slow();
    assert!(read() == quick);
    // Of those that are wrong, the first one counts.
    for i in [30, 11, 25] {
        names[i] = format!("/no/such/file-{i}");
    }
    for error in [stacks::read_files(&names, Some(&Which::Number(1))), windows(&names)] {
        let error = error.err().unwrap().to_string();
        assert!(error.starts_with("Error reading /no/such/file-11: "), "{error}");
    }
    let nothing = stacks::read_windows(&[(names[0].clone(), Which::Number(7), [0; 4])]);
    assert!(nothing.is_err() && stacks::read_windows(&[]).unwrap().is_empty());
}

#[test]
fn images_of_different_sizes_get_the_same_room() {
    let empty = &file()[..BLOCK];
    let of_size = |i: usize, size: [i16; 2]| {
        let images = [
            empty,
            &image_of("A", 1, size),
            &image_of("B", 101, size),
            &image_of("C", 1, [2, 2]),
        ];
        Temporary::new(&format!("padded-{i}"), &images.concat())
    };
    let sizes = [[2, 3], [3, 1], [1, 2]];
    let files: Vec<_> = sizes
        .into_iter()
        .enumerate()
        .map(|(i, size)| of_size(i, size))
        .collect();
    let names: Vec<_> = files.iter().map(|file| file.name().to_owned()).collect();
    let expected = |first: i16| {
        let (a, b, c) = (first, first + 1, first + 2);
        let (d, e, f) = (first + 3, first + 4, first + 5);
        [
            [a, b, 0, c, d, 0, e, f, 0],
            [a, b, c, 0, 0, 0, 0, 0, 0],
            [a, 0, 0, b, 0, 0, 0, 0, 0],
        ]
    };
    let hdus = Hdus::One(Which::Number(1));
    let padded = Padded::of(&names, &hdus).unwrap();
    assert_eq!(padded.shape(), [3, 3, 3]);
    assert_eq!(padded.shapes().collect::<Vec<_>>(), [[3, 2], [1, 3], [2, 1]]);
    let mut out = vec![7; 54];
    padded.read_into(&mut out).unwrap();
    let numbers = |out: &[u8]| -> Vec<i16> { out.as_chunks().0.iter().map(|two| i16::from_ne_bytes(*two)).collect() };
    assert_eq!(numbers(&out), expected(1).concat());
    let mut marks = vec![7; 27];
    padded.mark_into(&mut marks).unwrap();
    assert!(
        marks
            .iter()
            .zip(expected(1).concat())
            .all(|(&mark, number)| mark == u8::from(number != 0))
    );
    assert!(padded.read_into(&mut out[1..]).is_err() && padded.mark_into(&mut out).is_err());
    assert!(Stack::of(&names, &hdus, None).unwrap().read().is_err());

    // Those of one file have to have the same size.
    let two = Hdus::Several(vec![Which::Number(1), name("B")]);
    let padded = Padded::of(&names, &two).unwrap();
    assert_eq!(padded.shape(), [3, 2, 3, 3]);
    assert_eq!(padded.shapes().nth(1).unwrap(), [2, 1, 3]);
    let mut out = vec![7; 108];
    padded.read_into(&mut out).unwrap();
    let both = expected(1).into_iter().zip(expected(101));
    assert_eq!(
        numbers(&out),
        both.flat_map(|(a, b)| [a, b]).collect::<Vec<_>>().concat()
    );
    let unlike = Hdus::Several(vec![Which::Number(1), name("C")]);
    assert!(Padded::of(&names, &unlike).is_none());

    // Each as an array of its own.
    let arrays = stacks::read_apart(&names, &two, None).unwrap();
    assert_eq!(
        arrays.iter().map(|array| array.shape()).collect::<Vec<_>>(),
        [[2, 3, 2], [2, 1, 3], [2, 2, 1]]
    );
    assert_eq!(arrays[1].numbers::<i16>(), [1, 2, 3, 101, 102, 103]);
    let arrays = stacks::read_apart(&names, &hdus, Some([0, 1])).unwrap();
    let first_rows: Vec<_> = arrays.iter().map(|array| array.numbers::<i16>().to_vec()).collect();
    assert_eq!(first_rows, [vec![1, 2], vec![1, 2, 3], vec![1]]);
    // One of them has no second row.
    assert!(stacks::read_apart(&names, &hdus, Some([1, 2])).is_none());

    // So many do not all stay open.
    let many: Vec<_> = names.iter().cycle().take(90).cloned().collect();
    let padded_many = Padded::of(&many, &hdus).unwrap();
    assert_eq!(
        (padded_many.shape(), padded_many.shapes().count()),
        (vec![90, 3, 3], 90)
    );
    let mut out = vec![7; 54 * 30];
    padded_many.read_into(&mut out).unwrap();
    assert!(numbers(&out) == expected(1).concat().repeat(30));

    // A file that has another size now is not what its place was made for.
    let padded = Padded::of(&names, &hdus).unwrap();
    std::fs::write(&names[0], [empty, &image_of("A", 1, [3, 3])].concat()).unwrap();
    assert!(padded.read_into(&mut [0; 54]).is_err() && padded_many.read_into(&mut out).is_err());
}

#[test]
fn cutouts_come_from_images_that_are_there() {
    let temporary = Temporary::new("cut", &file());
    let cut = |name: &str, hdu: &Which, corners: &[i64], width, height| {
        images::cutouts_if_there(name, hdu, corners, width, height)?
            .read(1)
            .ok()
            .map(|array| (array.shape().to_vec(), array.numbers::<i16>().to_vec()))
    };
    let two = (vec![2, 1, 2], vec![100, 101, 110, 111]);
    for hdu in [Which::Number(2), name("two")] {
        assert_eq!(cut(temporary.name(), &hdu, &[0, 0, 2, 2], 2, 1).as_ref(), Some(&two));
    }
    let hdu = Which::Number(2);
    let missing = format!("{}-not", temporary.name());
    for (name, hdu, corners, width) in [
        (temporary.name(), &Which::Number(4), &[0, 0][..], 1),
        (temporary.name(), &Which::Number(9), &[0, 0], 1),
        (temporary.name(), &hdu, &[], 1),
        (temporary.name(), &hdu, &[3, 0], 2),
        (temporary.name(), &hdu, &[-1, 0], 1),
        (temporary.name(), &hdu, &[0, 0], -1),
        (&missing, &hdu, &[0, 0], 1),
        (&format!("{}[2]", temporary.name()), &hdu, &[0, 0], 1),
    ] {
        assert_eq!(cut(name, hdu, corners, width, 1), None, "{name} {hdu} {corners:?}");
    }
}

#[test]
fn an_open_file_shows_what_others_write_to_it() {
    let temporary = Temporary::new("held", &file());
    // Where the clock for files goes on in steps, nobody keeps something of a file that has just changed.
    let wait = || std::thread::sleep(std::time::Duration::from_millis(20));
    wait();
    let held = Held::new(Fits::open(temporary.name()).unwrap().for_many_parts(), temporary.name());
    let first = |hdu| {
        let fits = held.now().unwrap().unwrap();
        let image = fits.image(hdu).unwrap();
        images::read_whole(&image, false, 1).unwrap().numbers::<i16>()[0]
    };
    assert_eq!(first(2), 100);
    let known = held.now().unwrap().unwrap().image(2).unwrap();
    assert!(Arc::ptr_eq(&known, &held.now().unwrap().unwrap().image(2).unwrap()));

    // The same file with other bytes.
    wait();
    let mut bytes = file();
    let start = held.now().unwrap().unwrap().hdu(2, "").unwrap().data.start as usize;
    bytes[start..start + 2].copy_from_slice(&7i16.to_be_bytes());
    std::fs::write(&temporary.0, bytes).unwrap();
    assert_eq!(first(2), 7);

    // Another file with the same name is not the one that is open.
    let new = Temporary::new("held-new", &file()[..BLOCK * 3]);
    std::fs::rename(&new.0, &temporary.0).unwrap();
    assert_eq!(first(2), 7);

    // The file that is open has no name any more, so this opens the other one, and cuts it.
    let held = Held::new(Fits::open(temporary.name()).unwrap(), temporary.name());
    std::fs::File::options()
        .write(true)
        .open(&temporary.0)
        .unwrap()
        .set_len(0)
        .unwrap();
    assert!(held.now().is_err());
    held.close();
    assert!(held.is_closed() && held.now().unwrap().is_none());
}

#[test]
fn what_somebody_closes_stays_closed() {
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let temporary = Temporary::new("closed", &file());
    let writer = std::fs::File::options().write(true).open(&temporary.0).unwrap();
    let spin = |times| (0..times).for_each(|_| std::hint::spin_loop());
    let mut found = [0; 2];
    for i in 0..2000 {
        let held = Held::new(Fits::open(temporary.name()).unwrap(), temporary.name());
        // The file has changed, so whoever asks for it opens it again, and that takes a while.
        writer.write_all_at(b" ", 79).unwrap();
        let here = AtomicUsize::new(0);
        // Both begin at the same time, and then one of them waits for a while.
        let meet = || {
            here.fetch_add(1, Ordering::SeqCst);
            while here.load(Ordering::SeqCst) < 2 {
                std::thread::yield_now();
            }
        };
        let (closing, asking) = if i % 2 == 0 { (i % 64 * 50, 0) } else { (0, i % 64 * 50) };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                meet();
                spin(closing);
                held.close();
            });
            meet();
            spin(asking);
            found[usize::from(held.now().unwrap().is_some())] += 1;
        });
        assert!(held.is_closed() && held.now().unwrap().is_none());
    }
    // On a server, it takes far longer to open the file again than anybody waits here.
    let is_far = bolide_base::file::comes_from_afar(&writer).unwrap();
    assert!(is_far || found.iter().all(|&count| count > 0), "{found:?}");
}

/// Ask everything about a file, whatever is in it.
fn ask(fits: &Fits) {
    let _ = about::first_with_data(fits);
    let count = fits.count().unwrap_or(3);
    let _ = (fits.find("LAST"), fits.find("ROWS"));
    for number in 0..count.min(20) as i64 {
        if let Ok(hdu) = fits.hdu(number, "") {
            let text = cards::whole_text(hdu.header.cards());
            let _ = (about::kind(&hdu), about::rows(&hdu, ""), about::image(&hdu).is_ok());
            let _ = (about::columns(&hdu, "").is_ok(), about::scale(&hdu).changes);
            cards::read(&text).for_each(|card| drop(card.entry()));
        }
        if let Ok(image) = fits.image(number) {
            let _ = images::read_window(&image, [0, 0, 3, 3]);
            if image.layout().grid.size() < 1 << 20 {
                let _ = images::read_whole(&image, true, 1);
            }
        }
    }
}

#[test]
fn damaged_files_are_errors() {
    let good = file();
    ask(&Fits::in_memory(good.clone()));
    let mut random = Random::default();
    for _ in 0..4000 {
        ask(&Fits::in_memory(random.damage(&good)));
    }
}
