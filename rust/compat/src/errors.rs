//! What went wrong: a status, which is a number that CFITSIO defined, and a stack of messages for people.
//!
//! Messages are bytes, because they quote cards, and some cards hold bytes that are not ASCII.

use std::cell::RefCell;
use std::{io, iter};

/// Why a function could not do its work. Its messages are on the stack already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fail(pub i32);

pub type Done<T = ()> = Result<T, Fail>;

/// The most lines that the stack holds. After that, the oldest one makes room.
const MOST: usize = 25;
/// The longest line. A message that is longer becomes several.
const LONGEST: usize = 80;

struct Line {
    text: Vec<u8>,
    /// Whether the message goes on in the next line.
    goes_on: bool,
    /// Whether CFITSIO does not say this.
    is_more: bool,
}

thread_local! {
    /// The oldest line first. `None` is a mark, up to which the stack can be cleared.
    static MESSAGES: RefCell<Vec<Option<Line>>> = const { RefCell::new(Vec::new()) };
}

/// Give up, with a message that says what is wrong.
pub fn fail<T>(status: i32, text: impl AsRef<[u8]>) -> Done<T> {
    push(text);
    Err(Fail(status))
}

/// The same with a message of one line, see [`push_line`].
pub fn fail_line<T>(status: i32, text: impl AsRef<[u8]>) -> Done<T> {
    push_line(text);
    Err(Fail(status))
}

/// Add a message that ends where the line does. CFITSIO writes most messages with a value in them into a buffer that
/// has just this size.
pub fn push_line(text: impl AsRef<[u8]>) {
    let text = text.as_ref();
    push(&text[..text.len().min(LONGEST)]);
}

/// Work with the stack of this thread. When the thread ends, a file can be closed after the stack is gone, and nobody
/// can ask for the messages then.
fn messages<T: Default>(work: impl FnOnce(&mut Vec<Option<Line>>) -> T) -> T {
    let done = MESSAGES.try_with(|messages| work(&mut messages.borrow_mut()));
    done.unwrap_or_default()
}

/// Add a message to the stack.
pub fn push(text: impl AsRef<[u8]>) {
    push_lines(text.as_ref(), false);
}

/// Add what the system says about an error. CFITSIO does not tell that, so only [`pop_message`] does.
pub fn push_reason(error: &io::Error) {
    push_lines(error.to_string().as_bytes(), true);
}

fn push_lines(mut rest: &[u8], is_more: bool) {
    messages(|messages| {
        while !rest.is_empty() {
            let (line, more) = rest.split_at(rest.len().min(LONGEST));
            rest = more;
            let (text, goes_on) = (line.to_vec(), !rest.is_empty());
            add(messages, Some(Line { text, goes_on, is_more }));
        }
    });
}

/// Set a mark. [`clear_to_mark`] removes it with everything that came after it.
pub fn mark() {
    messages(|messages| add(messages, None));
}

fn add(messages: &mut Vec<Option<Line>>, line: Option<Line>) {
    if messages.len() == MOST {
        messages.remove(0);
    }
    messages.push(line);
}

pub fn clear_to_mark() {
    messages(|messages| while let Some(Some(_)) = messages.pop() {});
}

pub fn clear() {
    messages(Vec::clear);
}

/// Take the oldest line off the stack, as CFITSIO does.
pub fn pop() -> Option<Vec<u8>> {
    let line = iter::from_fn(pop_line).find(|line| !line.is_more);
    line.map(|line| line.text)
}

/// Take the oldest message off the stack, with all of its lines. It can be one that CFITSIO does not have.
pub fn pop_message() -> Option<Vec<u8>> {
    let Line {
        mut text, mut goes_on, ..
    } = pop_line()?;
    while goes_on && let Some(line) = pop_line() {
        text.extend(line.text);
        goes_on = line.goes_on;
    }
    Some(text)
}

fn pop_line() -> Option<Line> {
    messages(|messages| {
        while !messages.is_empty() {
            if let Some(line) = messages.remove(0) {
                return Some(line);
            }
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_message_has_several_lines() {
        let long: Vec<u8> = (0..200).map(|i| b'a' + i % 26).collect();
        for text in [&b"short"[..], &long, &long[..160], b"end"] {
            push(text);
        }
        let lines = [&b"short"[..], &long[..80], &long[80..160], &long[160..], &long[..80]];
        assert_eq!(lines.map(|_| pop().unwrap()), lines);
        // This is what is left of the third one.
        assert_eq!(pop_message().unwrap(), long[80..160]);
        assert_eq!(pop_message().unwrap(), b"end");
        push(&long);
        push("end");
        assert_eq!(pop_message().unwrap(), long);
        assert_eq!((pop_message().unwrap(), pop_message()), (b"end".to_vec(), None));
    }

    #[test]
    fn what_the_system_says_is_nothing_that_cfitsio_says() {
        let error = || {
            push_reason(&io::Error::from_raw_os_error(5));
            push("cannot read");
        };
        error();
        assert_eq!((pop().unwrap(), pop()), (b"cannot read".to_vec(), None));
        error();
        assert!(pop_message().unwrap().starts_with(b"Input/output error"));
        assert_eq!(pop_message().unwrap(), b"cannot read");
    }

    /// torchfits keeps handles for each thread, and closes them when the thread ends.
    #[test]
    fn messages_can_come_when_the_thread_ends() {
        struct Late;
        impl Drop for Late {
            fn drop(&mut self) {
                push("nobody hears this");
                assert_eq!(pop(), None);
            }
        }
        thread_local!(static LATE: Late = const { Late });
        let thread = std::thread::spawn(|| {
            LATE.with(|_| ());
            push("heard");
            assert!(pop().is_some());
        });
        thread.join().unwrap();
    }
}
