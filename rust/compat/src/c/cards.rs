//! Cards and formats, without a file.

use std::ffi::{c_char, c_double, c_int, c_long};

use super::pointers::{Out, give, take};
use super::{answer, run};
use crate::cards;
use crate::errors::Fail;
use crate::formats;
use crate::status::BAD_INDEX_KEY;

/// # Safety
/// `root` is a C string, and `name` points to room for 75 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffkeyn(
    root: *const c_char,
    value: c_int,
    name: *mut c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    let give = |text: &[u8]| unsafe { give(text, name, 75) };
    give(b"");
    // SAFETY: as above. The name can have the place of the root, so this is a copy.
    let root = unsafe { take(root) }.to_vec();
    if root.is_empty() || value < 0 {
        return answer(status, Err(Fail(BAD_INDEX_KEY)));
    }
    // The root stays there when the number does not fit.
    give(cards::without_blanks_at_end(&root));
    answer(status, cards::numbered(&root, value).map(|name| give(&name)))
}

/// # Safety
/// `name`, `value` and `comment` are C strings, `comment` may be NULL, and `card` points to room for 81 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffmkky(
    name: *const c_char,
    value: *const c_char,
    comment: *const c_char,
    card: *mut c_char,
    status: Out<c_int>,
) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        unsafe {
            give(b"", card, 81);
            give(&cards::make(take(name), take(value), take(comment))?, card, 81);
        }
        Ok(())
    })
}

/// # Safety
/// `card` is a C string, `value` points to room for 71 bytes, and `comment` to room for 73 or is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffpsvc(
    card: *const c_char,
    value: *mut c_char,
    comment: *mut c_char,
    status: Out<c_int>,
) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        unsafe {
            give(b"", value, 71);
            give(b"", comment, 73);
            let card = take(card).to_vec();
            let (text, its_comment) = cards::parse(&card)?;
            give(&text, value, 71);
            give(its_comment, comment, 73);
        }
        Ok(())
    })
}

/// # Safety
/// `value` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffdtyp(value: *const c_char, kind: Out<c_char>, status: Out<c_int>) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        kind.set(cards::kind(unsafe { take(value) })? as c_char);
        Ok(())
    })
}

/// # Safety
/// `text` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffc2dd(text: *const c_char, number: Out<c_double>, status: Out<c_int>) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        let (value, done) = cards::number(unsafe { take(text) }, false);
        number.set(value);
        done
    })
}

/// # Safety
/// `tform` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffbnfm(
    tform: *const c_char,
    code: Out<c_int>,
    repeat: Out<c_long>,
    width: Out<c_long>,
    status: Out<c_int>,
) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        let found = formats::binary(unsafe { take(tform) });
        let format = found.unwrap_or(formats::Binary {
            code: 0,
            repeat: 0,
            width: 0,
        });
        code.set(format.code);
        repeat.set(format.repeat);
        width.set(format.width);
        found.map(|_| ())
    })
}

/// # Safety
/// `tform` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffasfm(
    tform: *const c_char,
    code: Out<c_int>,
    width: Out<c_long>,
    decimals: Out<c_int>,
    status: Out<c_int>,
) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        let found = formats::ascii(unsafe { take(tform) });
        let format = found.unwrap_or(formats::Ascii {
            code: 0,
            width: 0,
            decimals: 0,
        });
        // This is the order of CFITSIO, for programs that give one variable for all of them.
        decimals.set(format.decimals);
        code.set(format.code);
        width.set(format.width);
        found.map(|_| ())
    })
}
