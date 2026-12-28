//! Keywords with values of all types.

use std::ffi::{c_char, c_double, c_int, c_longlong, c_void};

use super::pointers::{Out, give, given, take};
use super::{Handle, with};
use crate::cards;
use crate::errors::{Done, Fail, fail, push_line};
use crate::file::File;
use crate::formats::{
    TBYTE, TCOMPLEX, TDBLCOMPLEX, TDOUBLE, TFLOAT, TINT, TLOGICAL, TLONG, TLONGLONG, TSBYTE, TSHORT, TSTRING, TUINT,
    TULONG, TULONGLONG, TUSHORT,
};
use crate::keys::Value;
use crate::status;

/// The room for a name, a value and a comment (`FLEN_KEYWORD`, `FLEN_VALUE`, `FLEN_COMMENT`).
const NAME: usize = 75;
const VALUE: usize = 71;
const COMMENT: usize = 73;

/// Read a value, and give the comment. Both are empty after an error.
///
/// # Safety
/// `name` is a C string, and `comment` is NULL or points to room for 73 bytes.
unsafe fn read(file: &mut File, name: *const c_char, comment: *mut c_char) -> Done<Vec<u8>> {
    // SAFETY: the caller says so.
    unsafe {
        give(b"", comment, COMMENT);
        let (value, text) = file.header.entry(take(name))?;
        give(&text, comment, COMMENT);
        Ok(value)
    }
}

/// # Safety
/// See [`with`], and that `name` is a C string, `value` points to room for 71 bytes, and `comment` for 73 or is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgkey(
    handle: *mut Handle,
    name: *const c_char,
    value: *mut c_char,
    comment: *mut c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        give(b"", value, VALUE);
        give(b"", comment, COMMENT);
        with(handle, status, |file| {
            let (found, text) = file.header.entry(take(name))?;
            give(&found, value, VALUE);
            give(&text, comment, COMMENT);
            Ok(())
        })
    }
}

/// # Safety
/// As for [`torchfits_ffgkey`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgkys(
    handle: *mut Handle,
    name: *const c_char,
    value: *mut c_char,
    comment: *mut c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { torchfits_ffgky(handle, TSTRING, name, value.cast(), comment, status) }
}

/// # Safety
/// As for [`torchfits_ffgkey`], but `value` points to a number of the type that `code` says, or to two of them for the
/// complex types.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgky(
    handle: *mut Handle,
    code: c_int,
    name: *const c_char,
    value: *mut c_void,
    comment: *mut c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            let mut read = || read(file, name, comment);
            match code {
                TSTRING => {
                    give(b"", value.cast(), VALUE);
                    give(&cards::string(&read()?)?, value.cast(), VALUE);
                }
                TLOGICAL => Out::<c_int>::to(value).set(cards::logical(&read()?)?.into()),
                TBYTE => Out::<u8>::to(value).set(integer(&read()?)?),
                TSBYTE => Out::<i8>::to(value).set(integer(&read()?)?),
                TUSHORT => Out::<u16>::to(value).set(integer(&read()?)?),
                TSHORT => Out::<i16>::to(value).set(integer(&read()?)?),
                TUINT => Out::<u32>::to(value).set(integer(&read()?)?),
                TINT => Out::<i32>::to(value).set(integer(&read()?)?),
                TLONG | TLONGLONG => Out::<i64>::to(value).set(integer(&read()?)?),
                TULONG | TULONGLONG => Out::<u64>::to(value).set(cards::unsigned(&read()?)?),
                TFLOAT => Out::<f32>::to(value).set(cards::real32(&read()?)?),
                TDOUBLE => Out::<f64>::to(value).set(cards::real(&read()?)?),
                TCOMPLEX => {
                    let (real, imaginary) = parts(read(), take(name), "ffgkyc", status::BAD_C2F)?;
                    Out::<[f32; 2]>::to(value).set([cards::real32(&real)?, cards::real32(&imaginary)?]);
                }
                TDBLCOMPLEX => {
                    let (real, imaginary) = parts(read(), take(name), "ffgkym", status::BAD_C2D)?;
                    Out::<[f64; 2]>::to(value).set([cards::real(&real)?, cards::real(&imaginary)?]);
                }
                _ => return Err(Fail(status::BAD_DATATYPE)),
            }
            Ok(())
        })
    }
}

fn integer<T: TryFrom<i64>>(value: &[u8]) -> Done<T> {
    T::try_from(cards::integer(value)?).map_err(|_| Fail(status::NUM_OVERFLOW))
}

/// The two numbers in a complex value. When there is no such keyword, that is the same error as for another type.
fn parts(value: Done<Vec<u8>>, name: &[u8], function: &str, code: c_int) -> Done<(Vec<u8>, Vec<u8>)> {
    let value = value.unwrap_or_default();
    let Some(numbers) = value.strip_prefix(b"(") else {
        let problem = format!(" does not have a complex value ({function}):");
        push_line([b"keyword ", name, problem.as_bytes()].concat());
        return fail(code, value);
    };
    let end = numbers.iter().position(|&c| c == b')').unwrap_or(numbers.len());
    let mut numbers = numbers[..end].splitn(2, |&c| c == b',');
    let mut next = |before: &[u8]| [before, numbers.next().unwrap_or_default()].concat();
    // There is a blank in the place of the parenthesis, which shows in messages.
    Ok((next(b" "), next(b"")))
}

/// # Safety
/// See [`with`], and that `name` points to room for 75 bytes, `value` for 71, and `comment` for 73 or is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgkyn(
    handle: *mut Handle,
    number: c_int,
    name: *mut c_char,
    value: *mut c_char,
    comment: *mut c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        give(b"", name, NAME);
        give(b"", value, VALUE);
        give(b"", comment, COMMENT);
        with(handle, status, |file| {
            let card = file.record(usize::try_from(number).unwrap_or(0))?;
            let found = cards::name(&card);
            give(found, name, NAME);
            let (text, its_comment) = cards::parse(&card)?;
            give(&text, value, VALUE);
            give(its_comment, comment, COMMENT);
            cards::check_text(found).inspect_err(|_| {
                let message = format!("Name of keyword no. {number} contains illegal character(s): ");
                push_line([message.as_bytes(), found].concat());
                if number % 36 == 0 {
                    push_line("  (This may indicate a missing END keyword).");
                }
            })
        })
    }
}

/// As in CFITSIO, a text that is not there gets no blanks between its quotes, but an empty one does.
///
/// # Safety
/// `text` is NULL or a C string that stays as it is for `'a`.
unsafe fn text_at<'a>(text: *const c_char) -> Value<'a> {
    // SAFETY: the caller says so.
    unsafe { optional(text) }.map_or(Value::Written(b"''"), Value::Text)
}

/// What C calls a pointer to a value, with its type.
///
/// # Safety
/// `value` points to a number of the type that `code` says, to two of them for the complex types, or it is a C string.
unsafe fn value_at<'a>(value: *const c_void, code: c_int) -> Done<Value<'a>> {
    // SAFETY: the caller says so.
    Ok(unsafe {
        match code {
            TSTRING => text_at(value.cast()),
            TLOGICAL => Value::Logical(given(value.cast::<c_int>())? != 0),
            TBYTE => Value::Integer(given(value.cast::<u8>())?.into()),
            TSBYTE => Value::Integer(given(value.cast::<i8>())?.into()),
            TUSHORT => Value::Integer(given(value.cast::<u16>())?.into()),
            TSHORT => Value::Integer(given(value.cast::<i16>())?.into()),
            TUINT => Value::Integer(given(value.cast::<u32>())?.into()),
            TINT => Value::Integer(given(value.cast::<i32>())?.into()),
            TLONG | TLONGLONG => Value::Integer(given(value.cast::<i64>())?),
            TULONG | TULONGLONG => Value::Unsigned(given(value.cast::<u64>())?),
            TFLOAT => Value::Real32(given(value.cast::<f32>())?, -7),
            TDOUBLE => Value::Real(given(value.cast::<f64>())?, -15),
            TCOMPLEX => Value::Complex32(given(value.cast::<[f32; 2]>())?, -7),
            TDBLCOMPLEX => Value::Complex(given(value.cast::<[f64; 2]>())?, -15),
            _ => return Err(Fail(status::BAD_DATATYPE)),
        }
    })
}

/// # Safety
/// See [`with`] and [`value_at`], and that `name` is a C string, and `comment` too or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffpky(
    handle: *mut Handle,
    code: c_int,
    name: *const c_char,
    value: *const c_void,
    comment: *const c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            let value = value_at(value, code)
                .inspect_err(|_| push_line(format!("Bad keyword datatype code: {code} (ffpky)")))?;
            file.add_key(take(name), value, optional(comment))
        })
    }
}

/// # Safety
/// As for [`torchfits_ffpky`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffuky(
    handle: *mut Handle,
    code: c_int,
    name: *const c_char,
    value: *const c_void,
    comment: *const c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.set_key(take(name), value_at(value, code)?, optional(comment))
        })
    }
}

/// # Safety
/// `text` is NULL or a C string that stays as it is for `'a`.
unsafe fn optional<'a>(text: *const c_char) -> Option<&'a [u8]> {
    // SAFETY: the caller says so.
    (!text.is_null()).then(|| unsafe { take(text) })
}

/// Functions whose names say which type the value has.
macro_rules! writers {
    ($($cover:ident($($argument:ident: $type:ty),*) = $write:ident($value:expr);)*) => { $(
        /// # Safety
        /// See [`with`], and that every text is a C string, but the comment can be NULL. A complex number has two
        /// parts.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $cover(
            handle: *mut Handle,
            name: *const c_char,
            $($argument: $type,)*
            comment: *const c_char,
            status: Out<c_int>,
        ) -> c_int {
            // SAFETY: the caller says so.
            unsafe { with(handle, status, |file| file.$write(take(name), $value, optional(comment))) }
        }
    )* };
}

writers! {
    torchfits_ffpkyd(value: c_double, decimals: c_int) = add_key(Value::Real(value, decimals));
    torchfits_ffukyd(value: c_double, decimals: c_int) = set_key(Value::Real(value, decimals));
    torchfits_ffpkym(value: *const [c_double; 2], decimals: c_int) = add_key(Value::Complex(given(value)?, decimals));
    torchfits_ffukym(value: *const [c_double; 2], decimals: c_int) = set_key(Value::Complex(given(value)?, decimals));
    torchfits_ffpkyu() = add_key(Value::Undefined);
    torchfits_ffukyu() = set_key(Value::Undefined);
    torchfits_ffmkyj(value: c_longlong) = change_key(Value::Integer(value));
    torchfits_ffmkys(value: *const c_char) = change_key(text_at(value));
    torchfits_ffpkls(value: *const c_char) = add_text(take(value));
    torchfits_ffukls(value: *const c_char) = set_text(take(value));
}

/// # Safety
/// See [`with`], and that `name` and `card` are C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffucrd(
    handle: *mut Handle,
    name: *const c_char,
    card: *const c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.set_card(take(name), take(card))) }
}

/// # Safety
/// See [`with`], and that `text` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffpcom(handle: *mut Handle, text: *const c_char, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.add_comment("COMMENT", take(text))) }
}

/// # Safety
/// As for [`torchfits_ffpcom`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffphis(handle: *mut Handle, text: *const c_char, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.add_comment("HISTORY", take(text))) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffpcks(handle: *mut Handle, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, File::set_checksums) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffupck(handle: *mut Handle, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, File::update_checksum) }
}
