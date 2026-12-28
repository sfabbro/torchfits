//! Compares conversions with those of CFITSIO, on random numbers and texts. They are functions of CFITSIO that
//! `fitsio.h` does not have, so Python cannot do it.
//!
//! `test_conversions.py` builds CFITSIO and starts this. By hand:
//!
//!     CFITSIO_LIBRARY=$(python compat/tests/reference.py) cargo test --release -p torchfits-compat --test cfitsio

use std::ffi::{CStr, CString, c_char, c_double, c_int, c_long, c_void};
use std::fmt::Debug;
use std::sync::{Mutex, MutexGuard, PoisonError};

use torchfits_compat::numbers::{self, Fields, Meaning, Number, Stored};
use torchfits_compat::{Done, Fail, cards, errors, formats, header, status};

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// A function of CFITSIO by its name, or nothing when the library is not there.
fn cfitsio<F: Copy>(name: &str) -> Option<F> {
    const NOW: c_int = 2;
    let path = CString::new(std::env::var("CFITSIO_LIBRARY").ok()?).unwrap();
    let name = CString::new(name).unwrap();
    // SAFETY: the strings end with a 0, and `F` is the type of the function, as the caller says.
    unsafe {
        let library = dlopen(path.as_ptr(), NOW);
        assert!(!library.is_null(), "{path:?} cannot be loaded");
        let function = dlsym(library, name.as_ptr());
        assert!(!function.is_null(), "CFITSIO has no {name:?}");
        assert_eq!(size_of::<F>(), size_of::<*mut c_void>());
        Some(std::mem::transmute_copy(&function))
    }
}

/// Random numbers, the same ones in every run (splitmix64).
struct Chance(u64);

impl Chance {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }
    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
    fn one_of<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len())]
    }
    /// Numbers of all sizes, and those near the limits of the types.
    fn real(&mut self) -> f64 {
        let limits = [
            0.0,
            0.5,
            1.0,
            127.0,
            128.0,
            255.0,
            32767.0,
            32768.0,
            65535.0,
            2147483647.0,
            2147483648.0,
        ];
        let more = [
            4294967295.0,
            9223372036854775808.0,
            18446744073709551616.0,
            f32::MAX as f64,
            f64::INFINITY,
        ];
        let near = [0.0, 0.48, 0.49, 0.5, 0.51, 1.0];
        let number = match self.below(6) {
            0 => self.one_of(&limits) + self.one_of(&near),
            1 => self.one_of(&more),
            2 => f64::from_bits(self.next()),
            3 => f64::from(f32::from_bits(self.next() as u32)),
            4 => (self.next() >> self.below(64)) as f64,
            _ => (self.next() >> self.below(64)) as f64 / 1000.0,
        };
        if self.below(2) == 0 { number } else { -number }
    }
    fn text(&mut self, characters: &[u8], most: usize) -> Vec<u8> {
        (0..self.below(most + 1)).map(|_| self.one_of(characters)).collect()
    }
}

/// Numbers of any type from random bits, with many small ones and many near the limits.
trait Any: Number + Debug {
    fn any(chance: &mut Chance) -> Self;
    fn bits(self) -> u64;
}

macro_rules! any_integers {
    ($($t:ident)*) => { $(
        impl Any for $t {
            fn any(chance: &mut Chance) -> Self {
                match chance.below(3) {
                    0 => chance.next() as $t,
                    1 => (chance.next() as $t) >> chance.below($t::BITS as usize),
                    _ => Self::from_f64(chance.real(), true).0,
                }
            }
            fn bits(self) -> u64 {
                self as u64
            }
        }
    )* };
}
any_integers!(u8 i8 i16 u16 i32 u32 i64 u64);

impl Any for f32 {
    fn any(chance: &mut Chance) -> Self {
        chance.real() as f32
    }
    fn bits(self) -> u64 {
        self.to_bits().into()
    }
}

impl Any for f64 {
    fn any(chance: &mut Chance) -> Self {
        chance.real()
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

const COUNT: usize = 40;
const ROUNDS: usize = 3000;

fn scaling<S: Stored>(chance: &mut Chance) -> (f64, f64) {
    let shift = if S::SHIFT.is_nan() { 32768.0 } else { S::SHIFT };
    match chance.below(5) {
        0 => (1.0, 0.0),
        1 => (1.0, shift),
        2 => (
            1.0,
            chance.one_of(&[32768.0, 2147483648.0, 9223372036854775808.0, -128.0, -0.0, 0.25]),
        ),
        3 => (
            chance.one_of(&[0.1, -2.0, 1e-3, 3.0, 1e300, 1e-300]),
            chance.one_of(&[0.0, -0.0, 5.0, -1e10, 0.5]),
        ),
        // It depends on the compiler which of two NaN comes out of a calculation.
        _ => [chance.real(), chance.real()]
            .map(|number| if number.is_nan() { 1.0 } else { number })
            .into(),
    }
}

fn code<S: Stored>() -> i32 {
    match (size_of::<S>(), !S::IS_REAL) {
        (1, _) => formats::TBYTE,
        (2, _) => formats::TSHORT,
        (4, true) => formats::TLONG,
        (4, false) => formats::TFLOAT,
        (_, true) => formats::TLONGLONG,
        (_, false) => formats::TDOUBLE,
    }
}

macro_rules! compare_writing {
    ($chance:ident, $t:ident, $($name:literal $s:ident)*) => { $({
        type Convert = unsafe extern "C" fn(*const $t, c_long, c_double, c_double, *mut $s, *mut c_int) -> c_int;
        let Some(convert) = cfitsio::<Convert>($name) else { return };
        for _ in 0..ROUNDS {
            let (scale, zero) = scaling::<$s>(&mut $chance);
            let values: Vec<$t> = (0..COUNT)
                .map(|_| $t::any(&mut $chance))
                // The same accidents at the limits of 64 bits. The second one turns 1e19 into 2^63.
                .filter(|&value| size_of::<$s>() < 8 || $s::IS_REAL || !is_limit((value.to_f64() - zero) / scale))
                .filter(|&value| !$t::IS_REAL || zero != 9223372036854775808.0 || value.to_f64() < zero)
                .collect();
            let (mut expected, mut state) = (vec![$s::default(); values.len()], 0);
            // SAFETY: all arrays have as many elements as it is told.
            unsafe {
                convert(values.as_ptr(), values.len() as c_long, scale, zero, expected.as_mut_ptr(), &mut state);
            }
            let meaning = Meaning { scale, zero };
            let overflows = numbers::overflows(code::<$s>(), &values, meaning).unwrap();
            assert_eq!(state == status::OVERFLOW_ERR, overflows, "{} {values:?} {zero:e} {scale:e}", $name);
            for stride in [size_of::<$s>(), size_of::<$s>() + 3] {
                let mut bytes = vec![0; stride * values.len()];
                let overflow = numbers::write(code::<$s>(), &values, meaning, &mut bytes, stride).unwrap();
                for ((number, stored), value) in expected.iter().zip(bytes.chunks(stride)).zip(&values) {
                    let mut expected = vec![0; stride];
                    number.to_file(&mut expected);
                    assert_eq!(expected, stored, "{}: ({value:?} - {zero}) / {scale} is {number:?}", $name);
                }
                assert_eq!(state == status::OVERFLOW_ERR, overflow, "{} {values:?} {zero:e} {scale:e}", $name);
            }
        }
    })* };
}

fn is_limit(value: f64) -> bool {
    value.abs() == 9223372036854775808.0 || value == 18446744073709551616.0
}

#[test]
fn writing() {
    let mut chance = Chance(2);
    compare_writing!(chance, u8, "ffi1fi1" u8 "ffi1fi2" i16 "ffi1fi4" i32 "ffi1fi8" i64 "ffi1fr4" f32 "ffi1fr8" f64);
    compare_writing!(chance, i8, "ffs1fi1" u8 "ffs1fi2" i16 "ffs1fi4" i32 "ffs1fi8" i64 "ffs1fr4" f32 "ffs1fr8" f64);
    compare_writing!(chance, i16, "ffi2fi1" u8 "ffi2fi2" i16 "ffi2fi4" i32 "ffi2fi8" i64 "ffi2fr4" f32 "ffi2fr8" f64);
    compare_writing!(chance, u16, "ffu2fi1" u8 "ffu2fi2" i16 "ffu2fi4" i32 "ffu2fi8" i64 "ffu2fr4" f32 "ffu2fr8" f64);
    compare_writing!(chance, i32, "ffintfi1" u8 "ffintfi2" i16 "ffintfi4" i32 "ffintfi8" i64 "ffintfr4" f32
        "ffintfr8" f64);
    compare_writing!(chance, u32, "ffuintfi1" u8 "ffuintfi2" i16 "ffuintfi4" i32 "ffuintfi8" i64 "ffuintfr4" f32
        "ffuintfr8" f64);
    compare_writing!(chance, i64, "ffi8fi1" u8 "ffi8fi2" i16 "ffi8fi4" i32 "ffi8fi8" i64 "ffi8fr4" f32 "ffi8fr8" f64);
    compare_writing!(chance, u64, "ffu8fi1" u8 "ffu8fi2" i16 "ffu8fi4" i32 "ffu8fi8" i64 "ffu8fr4" f32 "ffu8fr8" f64);
    compare_writing!(chance, f32, "ffr4fi1" u8 "ffr4fi2" i16 "ffr4fi4" i32 "ffr4fi8" i64 "ffr4fr4" f32 "ffr4fr8" f64);
    compare_writing!(chance, f64, "ffr8fi1" u8 "ffr8fi2" i16 "ffr8fi4" i32 "ffr8fi8" i64 "ffr8fr4" f32 "ffr8fr8" f64);
}

macro_rules! compare_reading_text {
    ($chance:ident, $($name:literal $t:ident)*) => { $({
        type Convert = unsafe extern "C" fn(
            *mut c_char, c_long, c_double, c_double, c_long, c_double, c_int, *const c_char, $t, *mut c_char,
            *mut c_int, *mut $t, *mut c_int,
        ) -> c_int;
        let Some(convert) = cfitsio::<Convert>($name) else { return };
        for round in 0..ROUNDS * 10 {
            let width = 1 + $chance.below(20);
            let number = |chance: &mut Chance| match chance.below(4) {
                0 => chance.text(b"0123456789..,+- ED", width),
                1 => format!("{:e}", chance.real()).to_uppercase().into_bytes(),
                2 => format!("{:.3}", chance.real() / 10f64.powi(chance.below(300) as i32)).into_bytes(),
                _ => chance.any_number(),
            };
            let blank: &[u8] = $chance.one_of(&[b"\x01", b"", b"-", b"9", b" 1", b"NULL"]);
            let blank = CString::new(blank).unwrap();
            let decimals = $chance.below(6) as i32;
            let (scale, zero) = if $chance.below(2) == 0 { (1.0, 0.0) } else { scaling::<i32>(&mut $chance) };
            let checks = $chance.below(2) == 1;
            let (before, value) = ($t::any(&mut $chance), $t::any(&mut $chance));

            // One field at a time, because an error ends the work of CFITSIO.
            let mut field = number(&mut $chance);
            field.resize(width, b' ');
            if round % 100 == 0 {
                field[width / 2] = 0;
            }
            let (mut expected, mut missing, mut state) = (before, 0, 0);
            let mut room = [field.clone(), vec![0]].concat();
            let fields = Fields {
                width, meaning: Meaning { scale, zero }, power: 10f64.powi(decimals),
                blank: Some(blank.to_bytes()).filter(|blank| *blank != b"\x01"),
            };
            // SAFETY: there is one field, and a byte after it, which CFITSIO changes for a while.
            unsafe {
                convert(
                    room.as_mut_ptr().cast(), 1, scale, zero, width as c_long, fields.power, checks.into(),
                    blank.as_ptr(), value, std::ptr::null_mut(), &mut missing, &mut expected, &mut state,
                );
            }
            let mut out = [before];
            let done = numbers::read_text(&field, width, &fields, checks.then_some(value), &mut out);
            let text = String::from_utf8_lossy(&field);
            let context = format!("{} {text:?} * {scale:e} + {zero:e}, {decimals} decimals", $name);
            assert_eq!(errors_of_both(), Ok(()), "{context}");
            let Ok(found) = done else {
                assert_eq!(done, Err(Fail(state)), "{context}");
                continue;
            };
            let mut exact = [0f64];
            let _ = numbers::read_text(&field, width, &fields, None, &mut exact);
            // C leaves open what becomes of NaN, and of the limits of 64-bit integers.
            let is_open = !$t::IS_REAL && (exact[0].is_nan() || (size_of::<$t>() == 8 && is_limit(exact[0])));
            if !is_open {
                assert_eq!(expected.bits(), out[0].bits(), "{context} is {expected:?}, not {out:?}");
                assert_eq!((state == status::OVERFLOW_ERR, missing == 1), (found.overflow, found.missing), "{context}");
            }
        }
    })* };
}

impl Chance {
    fn any_number(&mut self) -> Vec<u8> {
        let digits = self.text(b"0123456789", 17);
        let decimals = self.text(b"0123456789", 17);
        let sign = self.one_of(&["", "-", "+", " ", "- "]);
        let exponent = self.one_of(&["", "E5", "E-10", "D+3", "E300", "E-320", "E 1 2", "E", "D-0"]);
        let point = self.one_of(&[".", "", ","]);
        [
            sign.as_bytes(),
            &digits,
            point.as_bytes(),
            &decimals,
            exponent.as_bytes(),
        ]
        .concat()
    }
}

/// CFITSIO has one stack of messages for all threads, so tests that compare them wait for each other.
fn alone() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Take the messages off both stacks, and compare them.
fn errors_of_both() -> Result<(), String> {
    let take = cfitsio::<unsafe extern "C" fn(*mut c_char) -> c_int>("ffgmsg").unwrap();
    let mut expected = Vec::new();
    let mut room = [0; 200];
    // SAFETY: a message has at most 80 bytes and a 0.
    while unsafe { take(room.as_mut_ptr()) } != 0 {
        expected.push(unsafe { CStr::from_ptr(room.as_ptr()) }.to_string_lossy().into_owned());
    }
    let ours: Vec<_> = std::iter::from_fn(errors::pop)
        .map(|text| String::from_utf8_lossy(&text).into_owned())
        .collect();
    if expected == ours {
        Ok(())
    } else {
        Err(format!("CFITSIO: {expected:?}, torchfits: {ours:?}"))
    }
}

#[test]
fn reading_text() {
    let _alone = alone();
    let mut chance = Chance(3);
    compare_reading_text!(chance, "fffstri1" u8 "fffstrs1" i8 "fffstri2" i16 "fffstru2" u16 "fffstrint" i32
        "fffstruint" u32 "fffstri4" i64 "fffstri8" i64 "fffstru4" u64 "fffstrr4" f32 "fffstrr8" f64);
}

macro_rules! compare_writing_text {
    ($chance:ident, $($name:literal $t:ident)*) => { $({
        type Format = unsafe extern "C" fn(*const c_char, *mut c_char);
        type Convert = unsafe extern "C" fn(
            *const $t, c_long, c_double, c_double, *const c_char, c_long, *mut c_char, *mut c_int,
        ) -> c_int;
        let Some(format) = cfitsio::<Format>("ffcfmt") else { return };
        let convert = cfitsio::<Convert>($name).unwrap();
        for _ in 0..ROUNDS {
            let width = 1 + $chance.below(30);
            let letter = $chance.one_of(&["I", "F", "E", "D", " E", "A", "e"]);
            let decimals = $chance.one_of(&["", ".0", ".1", ".3", ".7", ".17", "."]);
            let tform = CString::new(format!("{letter}{width}{decimals}").replace("I1.", "I1")).unwrap();
            let mut form = [0; 40];
            // SAFETY: the format is short.
            unsafe { format(tform.as_ptr(), form.as_mut_ptr()) };
            let print = formats::print(tform.to_bytes());
            let shows_numbers = form.iter().any(|&c| c as u8 == b'f' || c as u8 == b'E');
            assert_eq!(shows_numbers, print.is_some(), "{tform:?}");
            let Some(print) = print.filter(|_| !letter.ends_with('I') || decimals.is_empty()) else { continue };

            let (scale, zero) = if $chance.below(2) == 0 { (1.0, 0.0) } else { scaling::<i32>(&mut $chance) };
            let values = [$t::any(&mut $chance), $t::any(&mut $chance), $t::any(&mut $chance)];
            let mut expected = vec![0u8; 3 * width + 400];
            let mut state = 0;
            // SAFETY: there is room for the longest number behind the last field.
            unsafe {
                convert(
                    values.as_ptr(), 3, scale, zero, form.as_ptr(), width as c_long, expected.as_mut_ptr().cast(),
                    &mut state,
                );
            }
            let mut text = vec![0; 3 * width];
            let overflow = numbers::write_text(&values, print, Meaning { scale, zero }, width, &mut text, width);
            let context = format!("{} {values:?} * {scale:e} + {zero:e} as {tform:?}", $name);
            assert_eq!(String::from_utf8_lossy(&expected[..3 * width]), String::from_utf8_lossy(&text), "{context}");
            assert_eq!(state == status::OVERFLOW_ERR, overflow, "{context}");
        }
    })* };
}

#[test]
fn writing_text() {
    let mut chance = Chance(4);
    compare_writing_text!(chance, "ffi1fstr" u8 "ffs1fstr" i8 "ffi2fstr" i16 "ffu2fstr" u16 "ffintfstr" i32
        "ffuintfstr" u32 "ffi8fstr" i64 "ffu8fstr" u64 "ffr4fstr" f32 "ffr8fstr" f64);
}

impl Chance {
    /// What stands behind `= ` in a card.
    fn value(&mut self) -> Vec<u8> {
        match self.below(9) {
            0 => self.text(b"0123456789.,+-EDed TF", 25),
            1 => self.any_number(),
            2 => format!("{}", self.next() as i64 >> self.below(64)).into_bytes(),
            3 => format!("{:e}", self.real()).to_uppercase().into_bytes(),
            4 => format!("'{:.10e}'", self.real()).into_bytes(),
            5 => self
                .one_of(&["T", "F", "", " ", "'T'", "Inf", "NaN", "-infinity", "INDEF", "(1.5, 2)"])
                .into(),
            6 => [b"'", &self.text(b"ab ''", 60)[..], b"'"].concat(),
            7 => [b"'", &self.text(b"ab '1.", 68)[..]].concat(),
            _ => format!("{}", self.real()).into_bytes().into_iter().take(70).collect(),
        }
    }
}

macro_rules! compare_values {
    ($chance:ident, $($name:literal $t:ident $ours:expr;)*) => { $({
        type Read = unsafe extern "C" fn(*const c_char, *mut $t, *mut c_int) -> c_int;
        let Some(read) = cfitsio::<Read>($name) else { return };
        for _ in 0..ROUNDS * 10 {
            let text = $chance.value();
            let shown = format!("{} {:?}", $name, String::from_utf8_lossy(&text));
            // What comes out at the limits of 64 bits is an accident in CFITSIO.
            let is_open = !<$t>::IS_REAL && size_of::<$t>() == 8 && cards::real(&text).is_ok_and(is_limit);
            while errors::pop().is_some() {}
            let ours: Done<$t> = $ours(&text);
            // Numbers that are too large for a type without a sign are not compared.
            if is_open || (ours == Err(Fail(status::NUM_OVERFLOW)) && $name.starts_with("ffc2uj")) {
                while errors::pop().is_some() {}
                continue;
            }
            let room = CString::new(text).unwrap();
            let (mut expected, mut state) = ($t::default(), 0);
            // SAFETY: the text ends with a 0.
            unsafe { read(room.as_ptr(), &mut expected, &mut state) };
            assert_eq!(errors_of_both(), Ok(()), "{shown}");
            match ours {
                Ok(value) => assert_eq!((0, expected.bits()), (state, value.bits()), "{shown}"),
                Err(Fail(code)) => assert_eq!(state, code, "{shown}"),
            }
        }
    })* };
}

#[test]
fn values_of_cards() {
    let _alone = alone();
    let mut chance = Chance(5);
    compare_values!(chance,
        "ffc2ii" i64 cards::whole_long;
        "ffc2jj" i64 cards::whole_i64;
        "ffc2ujj" u64 cards::whole_u64;
        "ffc2rr" f32 cards::real_f32;
        "ffc2dd" f64 cards::real_f64;
        "ffc2j" i64 cards::integer;
        "ffc2uj" u64 cards::unsigned;
        "ffc2l" i32 |value| cards::logical(value).map(i32::from);
        "ffc2r" f32 cards::real32;
        "ffc2d" f64 cards::real;
    );
}

/// Call a function of CFITSIO that turns a text into another one.
fn change(name: &str, text: &[u8]) -> Option<(c_int, Vec<u8>)> {
    let change = cfitsio::<unsafe extern "C" fn(*const c_char, *mut c_char, *mut c_int) -> c_int>(name)?;
    let (text, mut room, mut state) = (CString::new(text).unwrap(), [0; 400], 0);
    // SAFETY: the texts are much shorter than the room.
    unsafe {
        change(text.as_ptr(), room.as_mut_ptr(), &mut state);
        Some((state, CStr::from_ptr(room.as_ptr()).to_bytes().to_vec()))
    }
}

#[test]
fn quotes() {
    let _alone = alone();
    let mut chance = Chance(6);
    for _ in 0..ROUNDS * 10 {
        let text = if chance.below(3) == 0 {
            chance.value()
        } else {
            chance.text(b"ab'  ", 90)
        };
        let shown = String::from_utf8_lossy(&text);
        let Some(expected) = change("ffs2c", &text) else { return };
        assert_eq!(expected, (0, cards::quote(&text)), "{shown:?}");
        assert_eq!(
            change("ffs2c_nopad", &text),
            Some((0, cards::quote_tightly(&text))),
            "{shown:?}"
        );
        let (state, expected) = change("ffc2s", &text).unwrap();
        let ours = cards::string(&text);
        assert_eq!(errors_of_both(), Ok(()), "{shown:?}");
        match ours {
            Ok(text) => assert_eq!((state, expected), (0, text), "{shown:?}"),
            Err(Fail(code)) => assert_eq!(state, code, "{shown:?}"),
        }
    }
}

#[test]
fn printed_numbers() {
    let _alone = alone();
    type Print64 = unsafe extern "C" fn(c_double, c_int, *mut c_char, *mut c_int) -> c_int;
    type Print32 = unsafe extern "C" fn(f32, c_int, *mut c_char, *mut c_int) -> c_int;
    let (Some(print64), Some(print32)) = (cfitsio::<Print64>("ffd2e"), cfitsio::<Print32>("ffr2e")) else {
        return;
    };
    let mut chance = Chance(7);
    for round in 0..ROUNDS * 40 {
        let (number, decimals) = (chance.real(), chance.below(60) as i32 - 30);
        let (mut room, mut state) = ([0; 400], 0);
        let ours = if round % 2 == 0 {
            // SAFETY: a number with 30 digits fits into the room.
            unsafe { print64(number, decimals, room.as_mut_ptr(), &mut state) };
            cards::from_f64(number, decimals)
        } else {
            // SAFETY: as above.
            unsafe { print32(number as f32, decimals, room.as_mut_ptr(), &mut state) };
            cards::from_f32(number as f32, decimals)
        };
        // SAFETY: CFITSIO has written a text into it.
        let expected = unsafe { CStr::from_ptr(room.as_ptr()) }.to_string_lossy();
        assert_eq!(errors_of_both(), Ok(()), "{number:e} with {decimals} decimals");
        match ours {
            Ok(text) => assert_eq!(
                (state, &*expected),
                (0, &*String::from_utf8_lossy(&text)),
                "{number:e} {decimals}"
            ),
            Err(Fail(code)) => assert_eq!(state, code, "{number:e} with {decimals} decimals"),
        }
    }
}

#[test]
fn names() {
    let _alone = alone();
    type Name = unsafe extern "C" fn(*const c_char, *mut c_char, *mut c_int, *mut c_int) -> c_int;
    type Check = unsafe extern "C" fn(*const c_char, *mut c_int) -> c_int;
    let Some(name_of) = cfitsio::<Name>("ffgknm") else {
        return;
    };
    let check = cfitsio::<Check>("fftkey").unwrap();
    let mut chance = Chance(8);
    for _ in 0..ROUNDS * 20 {
        let start = chance.one_of(&["", "HIERARCH ", "HIERARCH", "hierarch ", "NAXIS1", " "]);
        let mut text = [start.as_bytes(), &chance.text(b"AB1_-  a=.", 12)].concat();
        if chance.below(3) == 0 {
            text.extend_from_slice(b"= 5 / a = b");
        }
        let shown = String::from_utf8_lossy(&text).into_owned();
        let room = CString::new(text.clone()).unwrap();
        let (mut name, mut length, mut state) = ([0; 400], 0, 0);
        // SAFETY: the text ends with a 0, and the name is not longer.
        let expected = unsafe {
            name_of(room.as_ptr(), name.as_mut_ptr(), &mut length, &mut state);
            CStr::from_ptr(name.as_ptr()).to_bytes()
        };
        assert_eq!(
            (state, String::from_utf8_lossy(expected)),
            (0, String::from_utf8_lossy(cards::name(&text))),
            "{shown:?}"
        );
        // SAFETY: as above.
        unsafe { check(room.as_ptr(), &mut state) };
        let ours = cards::check_name(&text).err().map_or(0, |Fail(code)| code);
        assert_eq!((state, errors_of_both()), (ours, Ok(())), "{shown:?}");
    }
}

#[test]
fn wildcards() {
    type Compare = unsafe extern "C" fn(*const c_char, *const c_char, c_int, *mut c_int, *mut c_int);
    let Some(compare) = cfitsio::<Compare>("ffcmps") else {
        return;
    };
    let mut chance = Chance(9);
    for _ in 0..ROUNDS * 100 {
        let (template, name) = (chance.text(b"AB1*?# ", 8), chance.text(b"AB12* ", 8));
        let (is_match, is_exact) = header::matches(&template, &name, true);
        // With a star in the name, CFITSIO may never return.
        if name.contains(&b'*') {
            continue;
        }
        let shown = format!(
            "{:?} {:?}",
            String::from_utf8_lossy(&template),
            String::from_utf8_lossy(&name)
        );
        let (template, name) = (CString::new(template).unwrap(), CString::new(name).unwrap());
        let mut expected = [0, 0];
        let [matches, exact] = &mut expected;
        // SAFETY: the texts end with a 0.
        unsafe { compare(template.as_ptr(), name.as_ptr(), 1, matches, exact) };
        assert_eq!(expected, [i32::from(is_match), i32::from(is_exact)], "{shown}");
    }
}
