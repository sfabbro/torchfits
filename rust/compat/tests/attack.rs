//! Everything that torchfits does with a file, in a random order and with odd arguments, on files that are damaged
//! anywhere: a status is the only answer. There is no panic, no endless loop, no huge allocation, and no byte behind
//! the end of what the caller has. Files that were not damaged are sound afterwards.
//!
//! `TORCHFITS_FUZZ=100000 cargo test -p torchfits-compat --test attack` tries more cases than usual, on as many threads
//! as `TORCHFITS_THREADS` says. Files in the folder `TORCHFITS_SEEDS` are damaged too. `TORCHFITS_FROM=12` begins with
//! case 12, and `TORCHFITS_TRACE=1` prints all calls.
#![expect(clippy::disallowed_types, reason = "nothing forks here")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{CStr, CString, c_char, c_double, c_float, c_int, c_uchar, c_ulong, c_void};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};
use std::{env, fs, process, thread};

use torchfits_compat as _;
use torchfits_tiles::disk::{Keep, Reading};
use torchfits_tiles::image::{Image, Options};
use torchfits_tiles::numbers::Type; // where the functions below are

/// The functions of `fitsio.h` that take a handle first and the status last.
macro_rules! functions {
    ($($name:ident($($type:ty),*);)*) => {
        unsafe extern "C" { $(
            #[link_name = concat!("torchfits_", stringify!($name))]
            fn $name(handle: *mut c_void, $(_: $type,)* status: *mut c_int) -> c_int;
        )* }
    };
}
type Str = *const c_char;
type Room = *mut c_char;
type Int = *mut c_int;
type Long = *mut i64;

functions! {
    ffflus(); ffflsh(c_int); ffclos(); ffflnm(Room);
    ffthdu(Int); ffghdt(Int); ffmahd(c_int, Int); ffmnhd(c_int, Str, c_int); ffghadll(Long, Long, Long);
    ffrdef(); ffhdef(c_int); ffiblk(i64, c_int); ffmbyt(i64, c_int); ffgbyt(i64, *mut c_void);
    ffpbyt(i64, *const c_void); ffghsp(Int, Int); ffgrec(c_int, Room); ffgkey(Str, Room, Room);
    ffgky(c_int, Str, *mut c_void, Room);
    ffgkys(Str, Room, Room); ffgkyn(c_int, Room, Room, Room);
    ffhdr2str(c_int, *const Str, c_int, *mut *mut c_char, Int);
    ffprec(Str); ffucrd(Str, Str); ffpky(c_int, Str, *const c_void, Str); ffuky(c_int, Str, *const c_void, Str);
    ffpkyd(Str, c_double, c_int, Str); ffukyd(Str, c_double, c_int, Str); ffpkym(Str, *const [f64; 2], c_int, Str);
    ffukym(Str, *const [f64; 2], c_int, Str); ffpkyu(Str, Str); ffukyu(Str, Str); ffpkls(Str, Str, Str);
    ffukls(Str, Str, Str); ffpcom(Str); ffphis(Str); ffmkyj(Str, i64, Str); ffmkys(Str, Str, Str); ffdkey(Str);
    ffgidt(Int); ffgidm(Int); ffgisz(c_int, Long); ffgiprll(c_int, Int, Int, Long); ffcrim(c_int, c_int, Long);
    ffpscl(c_double, c_double);
    fits_write_pixels(c_int, i64, i64, *const c_void, c_int, *const c_void, *mut c_void);
    fits_set_compression_type(c_int); fits_set_tile_dim(c_int, Long); fits_set_quantize_level(c_float);
    fits_set_quantize_method(c_int); fits_set_dither_seed(c_int); fits_set_hdu_starts(*const i64, c_int);
    ffcrtb(c_int, i64, c_int, *const Str, *const Str, *const Str, Str);
    ffgnrw(Long); ffgncl(Int); ffgtcl(c_int, Int, Long, Long); ffeqty(c_int, Int, Long, Long);
    ffgacl(c_int, Room, Long, Room, Room, *mut f64, *mut f64, Room, Room); ffgcno(c_int, Str, Int);
    fftscl(c_int, c_double, c_double); ffgtbb(i64, i64, i64, *mut c_uchar); ffptbb(i64, i64, i64, *const c_uchar);
    ffgdessll(c_int, i64, i64, Long, Long); ffpcl(c_int, c_int, i64, i64, i64, *const c_void);
    ffpcn(c_int, c_int, i64, i64, i64, *const c_void, *const c_void); ffpclu(c_int, i64, i64, i64);
    ffirow(i64, i64); ffdrow(i64, i64); ffdcol(c_int);
    ffcsum(i64, *mut c_ulong); ffpcks(); ffupck();
}
unsafe extern "C" {
    #[link_name = "torchfits_ffdkopn"]
    fn ffdkopn(handle: *mut *mut c_void, name: Str, mode: c_int, status: Int) -> c_int;
    #[link_name = "torchfits_ffopentest"]
    fn ffopentest(soname: c_int, handle: *mut *mut c_void, name: Str, mode: c_int, status: Int) -> c_int;
    #[link_name = "torchfits_ffinit"]
    fn ffinit(handle: *mut *mut c_void, name: Str, status: Int) -> c_int;
    #[link_name = "torchfits_ffgmsg"]
    fn ffgmsg(text: Room) -> c_int;
    #[link_name = "torchfits_ffcmsg"]
    fn ffcmsg();
    #[link_name = "torchfits_fits_is_compressed_image"]
    fn fits_is_compressed_image(handle: *mut c_void, status: Int) -> c_int;
    #[link_name = "torchfits_fits_get_memory"]
    fn fits_get_memory(handle: *mut c_void, size: Long) -> *const u8;
    #[link_name = "torchfits_fffree"]
    fn fffree(memory: *mut c_void, status: Int) -> c_int;
    fn signal(number: c_int, handler: usize) -> usize;
    fn getrlimit(resource: c_int, limits: *mut [u64; 2]) -> c_int;
    fn setrlimit(resource: c_int, limits: *const [u64; 2]) -> c_int;
}

/// Counts the bytes in use, and the highest number so far.
struct Counting;
static USED: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let memory = unsafe { System.alloc(layout) };
        if !memory.is_null() {
            MOST.fetch_max(USED.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        }
        memory
    }

    unsafe fn dealloc(&self, memory: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(memory, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Names the case that caused a panic.
struct Case(u64);

impl Drop for Case {
    fn drop(&mut self) {
        if thread::panicking() {
            eprintln!("this was seed {}", self.0);
        }
    }
}

/// The same seed always gives the same numbers (splitmix64).
struct Random {
    state: u64,
    /// Whether the names of keywords are only those that say nothing about the layout of a file.
    is_careful: bool,
}

impl Random {
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// From 0 up to `n`, without `n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    /// Whether something happens that happens once in `n` cases.
    fn once_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    /// Mostly a small number, and sometimes one near a limit.
    fn number(&mut self) -> i64 {
        const ODD: [i64; 12] = [
            0,
            -1,
            -2880,
            255,
            1 << 15,
            i32::MAX as i64,
            1 << 31,
            1 << 40,
            1 << 62,
            i64::MAX,
            i64::MIN,
            -5,
        ];
        match self.below(8) {
            0 => self.pick(&ODD).wrapping_add(self.below(3) as i64 - 1),
            1 => self.below(5000) as i64,
            _ => self.below(12) as i64,
        }
    }

    fn text(&mut self) -> CString {
        let length = self.pick(&[0, 1, 5, 8, 20, 68, 70, 100, 300]);
        let text = (0..length).map(|_| match self.below(12) {
            0 => b'\'',
            1 => b' ',
            2 => self.pick(b"&/=()\t\x7f\xff"),
            _ => self.pick(b"abcXYZ0129.-_"),
        });
        CString::new(text.collect::<Vec<u8>>()).unwrap()
    }

    fn name(&mut self) -> CString {
        const NAMES: [&str; 40] = [
            "EXTNAME",
            "EXTVER",
            "DATASUM",
            "CHECKSUM",
            "COMMENT",
            "HISTORY",
            "CONTINUE",
            "",
            "NEW",
            "LONG",
            "HIERARCH ESO DET",
            "lower case name",
            "BSCALE",
            "BZERO",
            "BLANK",
            "TNULL1",
            "SIMPLE",
            "XTENSION",
            "BITPIX",
            "NAXIS",
            "NAXIS1",
            "NAXIS2",
            "PCOUNT",
            "GCOUNT",
            "TFIELDS",
            "TFORM1",
            "TFORM2",
            "TTYPE1",
            "TBCOL2",
            "THEAP",
            "TSCAL1",
            "TZERO1",
            "TDIM1",
            "ZIMAGE",
            "ZTILE1",
            "ZNAXIS1",
            "ZCMPTYPE",
            "END",
            "*",
            "T*1",
        ];
        let names = if self.is_careful { &NAMES[..16] } else { &NAMES[..] };
        match self.below(10) {
            0 => self.text(),
            1 => CString::new(format!("KEY{}", self.below(50))).unwrap(),
            _ => CString::new(self.pick(names)).unwrap(),
        }
    }

    fn format(&mut self) -> CString {
        const FORMATS: [&str; 34] = [
            "J",
            "E",
            "D",
            "I",
            "B",
            "L",
            "X",
            "12X",
            "A",
            "7A",
            "12A4",
            "K",
            "C",
            "M",
            "3E",
            "0J",
            "0PE",
            "PB",
            "1PE(5)",
            "QD(9)",
            "PA",
            "PX",
            "PC",
            "QM",
            "S",
            "U",
            "V",
            "W",
            "I5",
            "F8.3",
            "E12.4",
            "A9",
            "D25.16",
            "9223372036854775807J",
        ];
        match self.below(10) {
            0 => self.text(),
            _ => CString::new(self.pick(&FORMATS)).unwrap(),
        }
    }
}

/// Room for a text of the caller, and whether nothing is written behind it.
#[repr(C)]
struct Text<const SIZE: usize>([u8; SIZE], [u8; 64]);

impl<const SIZE: usize> Text<SIZE> {
    fn new() -> Self {
        Text([0xa5; SIZE], [0x5a; 64])
    }

    fn room(&mut self) -> Room {
        (&raw mut *self).cast()
    }
}

impl<const SIZE: usize> Drop for Text<SIZE> {
    fn drop(&mut self) {
        assert!(self.1 == [0x5a; 64], "bytes behind a text of {SIZE} have changed");
    }
}

/// Carry out one function, and look at its status.
macro_rules! call {
    ($handle:expr, $name:ident($($argument:expr),*)) => {{
        let mut status = 0;
        let returned = unsafe { $name($handle, $($argument,)* &mut status) };
        check(stringify!($name), status);
        assert_eq!(returned, status, stringify!($name));
        if *TRACE {
            eprintln!("{}({}) -> {status}", stringify!($name), stringify!($($argument),*));
        }
        status
    }};
}
static TRACE: LazyLock<bool> = LazyLock::new(|| env::var_os("TORCHFITS_TRACE").is_some());

fn check(name: &str, status: c_int) {
    if status == 1 {
        let mut text = Text::<81>::new();
        while unsafe { ffgmsg(text.room()) } != 0 {
            let message = CStr::from_bytes_until_nul(&text.0).unwrap();
            assert!(
                !message.to_string_lossy().contains("bug in torchfits"),
                "{name} panicked"
            );
        }
    }
    assert!((-200..1000).contains(&status), "{name} has the status {status}");
}

const CODES: [c_int; 17] = [1, 11, 12, 14, 20, 21, 30, 31, 40, 41, 42, 80, 81, 82, 83, 163, 7];
/// Elements of any type in the memory of the caller.
const ROOM: usize = 2048;

/// One step with an open file.
fn step(random: &mut Random, file: *mut c_void, room: &mut [u64]) -> c_int {
    let pointer: *mut c_void = room.as_mut_ptr().cast();
    let (mut a, mut b, mut c) = (0 as c_int, 0 as c_int, 0 as c_int);
    let (mut x, mut y, mut z) = (0i64, 0i64, 0i64);
    let name = random.name();
    let (text, comment) = (random.text(), random.text());
    let comment = if random.once_in(3) { null() } else { comment.as_ptr() };
    let number = random.number();
    let column = random.pick(&[0, 1, 1, 1, 2, 2, 3, 4, 5, 9, -1, 1000]);
    let code = random.pick(&CODES);
    let count = random.pick(&[0, 1, 2, 5, 50, 1000]);
    let mut rows = 0;
    if random.once_in(2) {
        call!(file, ffgnrw(&mut rows));
    }
    let row = random
        .pick(&[1, 1, 2, 3, rows, rows.saturating_add(1), rows.saturating_add(2), number])
        .min(100_000);
    let first = random.pick(&[1, 1, 1, 1, 2, 5, number]);
    // A file in memory would really take that many bytes.
    let first = if (1 << 24..1 << 34).contains(&first) {
        1 << 24
    } else {
        first
    };
    if *TRACE {
        eprintln!("  number {number} column {column} code {code} count {count} rows {rows} row {row} first {first}");
        eprintln!("  name {name:?} text {text:?}");
    }
    match random.below(75) {
        0 if random.once_in(3) => {
            let starts = [0, 2880, 2880 * random.below(9) as i64, number];
            call!(file, fits_set_hdu_starts(starts.as_ptr(), random.below(5) as c_int))
        }
        0 => call!(file, ffthdu(&mut a)),
        1..=5 => call!(file, ffmahd(random.pick(&[1, 2, 2, 3, 3, 4, number as c_int]), &mut a)),
        6 => call!(
            file,
            ffmnhd(random.pick(&[-1, 0, 1, 2]), name.as_ptr(), random.pick(&[0, 0, 1, 2]))
        ),
        7 => call!(file, ffghdt(&mut a)),
        8 => call!(file, ffghadll(&mut x, &mut y, &mut z)),
        9 => {
            let mut status = 0;
            unsafe { fits_is_compressed_image(file, &mut status) };
            check("fits_is_compressed_image", status);
            status
        }
        10 => call!(file, ffgidt(&mut a)),
        11 => call!(file, ffgidm(&mut a)),
        12 => call!(file, ffgisz(random.pick(&[0, 1, 2, 9]), pointer.cast())),
        13 => call!(file, ffgiprll(9, &mut a, &mut b, pointer.cast())),
        14 => call!(file, ffghsp(&mut a, &mut b)),
        15 => call!(file, ffgrec(number as c_int, Text::<81>::new().room())),
        16 => call!(
            file,
            ffgkey(name.as_ptr(), Text::<71>::new().room(), Text::<73>::new().room())
        ),
        17 if code != 16 => call!(file, ffgky(code, name.as_ptr(), pointer, Text::<73>::new().room())),
        17 => call!(
            file,
            ffgkys(name.as_ptr(), Text::<71>::new().room(), null_mut::<c_char>())
        ),
        18 => {
            let (mut value, mut comment) = (Text::<71>::new(), Text::<73>::new());
            call!(
                file,
                ffgkyn(number as c_int, Text::<75>::new().room(), value.room(), comment.room())
            )
        }
        19 => {
            let mut header = null_mut();
            let excluded = [name.as_ptr(), c"COMMENT".as_ptr()];
            let status = call!(file, ffhdr2str(a, excluded.as_ptr(), 2, &mut header, &mut a));
            if status == 0 {
                assert_eq!(unsafe { CStr::from_ptr(header) }.count_bytes(), a as usize * 80);
                unsafe { fffree(header.cast(), &mut c) };
            }
            status
        }
        20 => call!(file, ffprec(text.as_ptr())),
        21 => call!(file, ffucrd(name.as_ptr(), text.as_ptr())),
        22 if code == 16 => call!(file, ffpky(code, name.as_ptr(), text.as_ptr().cast(), comment)),
        22 => call!(file, ffpky(code, name.as_ptr(), pointer, comment)),
        23 if code == 16 => call!(file, ffuky(code, name.as_ptr(), text.as_ptr().cast(), comment)),
        23 => call!(file, ffuky(code, name.as_ptr(), pointer, comment)),
        24 => call!(
            file,
            ffpkyd(
                name.as_ptr(),
                number as f64 / 7.0,
                random.pick(&[-15, 0, 3, 50, 90, -90]),
                comment
            )
        ),
        25 => call!(file, ffukyd(name.as_ptr(), f64::from_bits(random.next()), -15, comment)),
        26 => call!(
            file,
            ffpkym(name.as_ptr(), pointer.cast(), random.pick(&[-15, 3, 50]), comment)
        ),
        27 => call!(file, ffukym(name.as_ptr(), pointer.cast(), -15, comment)),
        28 => call!(file, ffpkyu(name.as_ptr(), comment)),
        29 => call!(file, ffukyu(name.as_ptr(), comment)),
        30 | 31 => call!(file, ffpkls(name.as_ptr(), text.as_ptr(), comment)),
        32 | 33 => call!(file, ffukls(name.as_ptr(), text.as_ptr(), comment)),
        34 => call!(file, ffpcom(text.as_ptr())),
        35 => call!(file, ffphis(text.as_ptr())),
        36 => call!(file, ffmkyj(name.as_ptr(), number, comment)),
        37 => call!(file, ffmkys(name.as_ptr(), text.as_ptr(), comment)),
        38 | 39 => call!(file, ffdkey(name.as_ptr())),
        40 | 41 => {
            call!(file, ffgnrw(&mut rows));
            call!(file, ffghadll(&mut x, &mut y, &mut z));
            // A file that is open for writing gets all bytes that its header asks for, and a checksum reads them.
            if z.saturating_sub(y) > 1 << 30 || rows > 1 << 26 {
                return 0;
            } else if random.once_in(2) {
                return call!(file, ffpcks());
            }
            call!(file, ffupck())
        }
        42 => call!(file, ffrdef()),
        43 => call!(file, ffhdef(random.pick(&[-1, 0, 1, 36, 100]))),
        44 => call!(file, ffflus()),
        45 => call!(file, ffflsh(0)),
        46 => {
            if call!(
                file,
                ffmbyt(random.pick(&[number, 2880 * number.clamp(-1, 1 << 40), 5760]), 0)
            ) > 0
            {
                return 1000;
            }
            call!(file, ffgbyt(count, pointer))
        }
        47 => call!(
            file,
            ffcsum(random.pick(&[0, 1, 2, 5, number.min(100)]), pointer.cast())
        ),
        48 | 49 => {
            let naxis = random.pick(&[0, 1, 2, 2, 3]);
            for side in &mut room[..3] {
                *side = random.pick(&[0, 1, 2, 7, 20, 50, number as u64]);
            }
            let kind = random.pick(&[8, 10, 16, 20, 32, 40, 64, 80, -32, -64, 5]);
            if random.once_in(2) {
                call!(
                    file,
                    fits_set_compression_type(random.pick(&[0, 11, 21, 22, 31, 41, 51, 3]))
                );
                room[3..6].fill(random.pick(&[0, 1, 5, 16, u64::MAX]));
                call!(
                    file,
                    fits_set_tile_dim(random.pick(&[0, 1, 2, 3, 6, 7, -1]), room[3..].as_mut_ptr().cast())
                );
                call!(
                    file,
                    fits_set_quantize_level(random.pick(&[0.0, 4.0, -0.1, 1e30, f32::NAN, 0.0001]))
                );
                call!(file, fits_set_quantize_method(random.pick(&[-1, 1, 2, 3])));
                call!(file, fits_set_dither_seed(random.pick(&[0, 1, 10_000, 10_001])));
            }
            call!(file, ffcrim(kind, naxis, pointer.cast()))
        }
        50..=52 => {
            let (threads, none) = (random.pick(&[1, 1, 2, 0]), (null(), null_mut()));
            let count = random.pick(&[count, 14, 49, 140, 400, 1024]);
            call!(
                file,
                fits_write_pixels(code, first, count, pointer, threads, none.0, none.1)
            )
        }
        53 => call!(
            file,
            ffpscl(random.pick(&[0.0, 1.0, 0.5, f64::NAN]), random.pick(&[0.0, 32768.0]))
        ),
        54 | 55 => {
            let count = random.pick(&[0, 1, 2, 5]);
            let names: Vec<_> = (0..count).map(|_| random.name()).collect();
            let formats: Vec<_> = (0..count).map(|_| random.format()).collect();
            let (names, formats): (Vec<_>, Vec<_>) =
                (0..count).map(|i| (names[i].as_ptr(), formats[i].as_ptr())).collect();
            let rows = random.pick(&[0, 0, 1, 10, 1000, number.min(1 << 24)]);
            let kind = random.pick(&[2, 2, 2, 1, 1, 0]);
            call!(
                file,
                ffcrtb(
                    kind,
                    rows,
                    count as c_int,
                    names.as_ptr(),
                    formats.as_ptr(),
                    null::<Str>(),
                    text.as_ptr()
                )
            )
        }
        56 => call!(file, ffgncl(&mut a)),
        57 => call!(file, ffgtcl(column, &mut a, &mut x, &mut y)),
        58 => call!(file, ffeqty(column, &mut a, &mut x, &mut y)),
        59 => {
            let (mut name, mut unit, mut format) = (Text::<70>::new(), Text::<71>::new(), Text::<10>::new());
            let (mut missing, mut display, mut scale) = (Text::<20>::new(), Text::<71>::new(), [0.0; 2]);
            let (first, second) = scale.split_at_mut(1);
            let (name, unit, format) = (name.room(), unit.room(), format.room());
            let (first, second) = (first.as_mut_ptr(), second.as_mut_ptr());
            call!(
                file,
                ffgacl(
                    column,
                    name,
                    &mut x,
                    unit,
                    format,
                    first,
                    second,
                    missing.room(),
                    display.room()
                )
            )
        }
        60 => call!(file, ffgcno(random.pick(&[0, 1]), name.as_ptr(), &mut a)),
        61 => call!(
            file,
            fftscl(
                column,
                random.pick(&[0.0, 1.0, 0.5]),
                random.pick(&[0.0, 32768.0, -1e300])
            )
        ),
        62 => call!(file, ffgtbb(row, first, count, pointer.cast())),
        63 => call!(file, ffptbb(row, first, count, pointer.cast())),
        64 => call!(
            file,
            ffgdessll(column, row, count, pointer.cast(), room[ROOM / 2..].as_mut_ptr().cast())
        ),
        65 | 66 if code == 16 => {
            let texts = vec![text.as_ptr(); count as usize];
            call!(file, ffpcl(code, column, row, first, count, texts.as_ptr().cast()))
        }
        65 | 66 => call!(file, ffpcl(code, column, row, first, count, pointer)),
        67 if code != 16 => call!(file, ffpcn(code, column, row, first, count, pointer, pointer)),
        67 | 68 => call!(file, ffpclu(column, row, first, count)),
        69 => call!(
            file,
            ffirow(
                random.pick(&[0, 1, rows, number]),
                random.pick(&[count, number.min(1 << 20)])
            )
        ),
        70 => call!(
            file,
            ffdrow(
                random.pick(&[1, 1, 2, rows, number]),
                random.pick(&[1, 2, rows, number])
            )
        ),
        71 => {
            // This visits every row, and a new image can have a lot of tiles.
            call!(file, ffgnrw(&mut rows));
            if rows < 1 << 26 {
                call!(file, ffdcol(column));
            }
            0
        }
        72 => call!(file, ffflnm(Text::<1025>::new().room())),
        73 => {
            let memory = unsafe { fits_get_memory(file, &mut x) };
            assert_eq!(memory.is_null(), x == 0);
            0
        }
        _ => {
            // As when descriptors get wider, or a row does.
            call!(file, ffghadll(&mut x, &mut y, &mut z));
            if !random.is_careful && random.once_in(2) {
                return call!(file, ffiblk(random.pick(&[0, 1, 2]), random.pick(&[0, 1])));
            }
            let at = y.saturating_add(random.below(3000) as i64);
            let count = if random.is_careful { count.min(z - at) } else { count };
            if y < 0 || count <= 0 || call!(file, ffmbyt(at, 0)) > 0 {
                return 1000;
            }
            call!(file, ffpbyt(count, pointer))
        }
    }
}

/// What a handle sees of a file: the number of HDUs, or none if there is no first one.
fn walk(path: &Path) -> Option<c_int> {
    let file = open(path, "", 0)?;
    let mut count = 0;
    call!(file, ffthdu(&mut count));
    call!(file, ffclos());
    Some(count)
}

fn open(path: &Path, more: &str, mode: c_int) -> Option<*mut c_void> {
    let name = CString::new(format!("{}{more}", path.display())).unwrap();
    let (mut file, mut status) = (null_mut(), 0);
    unsafe {
        if more.is_empty() {
            ffdkopn(&mut file, name.as_ptr(), mode, &mut status);
        } else {
            ffopentest(10, &mut file, name.as_ptr(), mode, &mut status);
        }
        check("opening", status);
        ffcmsg();
    }
    assert_eq!(file.is_null(), status > 0);
    (status <= 0).then_some(file)
}

/// Read a little of an image as torchfits does.
fn read(random: &mut Random, path: &Path) {
    let options = Options {
        hdu: random.pick(&[None, Some(0), Some(1), Some(2)]),
        header: None,
        index: None,
        cell_px: None,
        keep: Keep::Nothing,
        reading: Reading::default(),
    };
    let Ok(image) = Image::open(path, &options) else { return };
    let shape: Vec<usize> = image.layout().grid.shape.iter().map(|&side| side.min(9)).collect();
    let mut out = vec![0f32; shape.iter().product()];
    let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len() * 4) };
    let _ = image.read(Type::F32, false, &vec![0; shape.len()], &shape, 1, out);
}

fn card(name: &str, value: &str) -> String {
    format!("{:80}", format!("{name:8}= {value:>20}"))
}

/// Whole blocks of a header, from names and values.
fn header(cards: &[(&str, &str)]) -> Vec<u8> {
    let mut text: String = cards.iter().map(|(name, value)| card(name, value)).collect();
    text.push_str(&format!("{:80}", "END"));
    let mut text = text.into_bytes();
    text.resize(text.len().next_multiple_of(2880), b' ');
    text
}

fn table(rows: usize, heap: usize) -> Vec<u8> {
    let (rows_text, heap_text) = (rows.to_string(), heap.to_string());
    let mut table = header(&[
        ("XTENSION", "'BINTABLE'"),
        ("BITPIX", "8"),
        ("NAXIS", "2"),
        ("NAXIS1", "37"),
        ("NAXIS2", &rows_text),
        ("PCOUNT", &heap_text),
        ("GCOUNT", "1"),
        ("TFIELDS", "5"),
        ("TTYPE1", "'number'"),
        ("TFORM1", "'J'"),
        ("TTYPE2", "'array'"),
        ("TFORM2", "'PE(3)'"),
        ("TTYPE3", "'text'"),
        ("TFORM3", "'5A'"),
        ("TTYPE4", "'long'"),
        ("TFORM4", "'1QB(9)'"),
        ("TTYPE5", "'bits'"),
        ("TFORM5", "'30X'"),
        ("TNULL1", "-1"),
        ("TSCAL1", "0.5"),
        ("EXTNAME", "'TABLE'"),
    ]);
    for row in 0..rows {
        table.extend((row as u32).to_be_bytes());
        table.extend(
            [(row % 4) as u32, (row * 4 % 40) as u32]
                .map(u32::to_be_bytes)
                .as_flattened(),
        );
        table.extend(b"text ");
        table.extend(
            [(row % 9) as u64, (row * 3 % 40) as u64]
                .map(u64::to_be_bytes)
                .as_flattened(),
        );
        table.extend([0xaa; 4]);
    }
    table.extend((0..heap).map(|i| i as u8));
    table.resize(table.len().next_multiple_of(2880), 0);
    table
}

fn ascii_table(rows: usize) -> Vec<u8> {
    let rows_text = rows.to_string();
    let mut table = header(&[
        ("XTENSION", "'TABLE   '"),
        ("BITPIX", "8"),
        ("NAXIS", "2"),
        ("NAXIS1", "24"),
        ("NAXIS2", &rows_text),
        ("PCOUNT", "0"),
        ("GCOUNT", "1"),
        ("TFIELDS", "3"),
        ("TBCOL1", "1"),
        ("TFORM1", "'I6'"),
        ("TBCOL2", "8"),
        ("TFORM2", "'F8.3'"),
        ("TBCOL3", "17"),
        ("TFORM3", "'A8'"),
        ("TNULL1", "'---'"),
    ]);
    for row in 0..rows {
        table.extend(format!("{row:6} {:8.3} text {:3}", row as f64 / 7.0, row % 1000).bytes());
    }
    table.resize(table.len().next_multiple_of(2880), b' ');
    table
}

fn image(is_first: bool, bitpix: &str, sides: [usize; 2]) -> Vec<u8> {
    let sides_text = sides.map(|side| side.to_string());
    let mut cards = vec![if is_first {
        ("SIMPLE", "T")
    } else {
        ("XTENSION", "'IMAGE   '")
    }];
    cards.extend([
        ("BITPIX", bitpix),
        ("NAXIS", "2"),
        ("NAXIS1", &sides_text[0]),
        ("NAXIS2", &sides_text[1]),
    ]);
    if !is_first {
        cards.extend([
            ("PCOUNT", "0"),
            ("GCOUNT", "1"),
            ("EXTNAME", "'IMAGE'"),
            ("LONG", "'text&'"),
        ]);
    }
    let mut image = header(&cards);
    let size = sides[0] * sides[1] * bitpix.trim_start_matches('-').parse::<usize>().unwrap() / 8;
    image.extend((0..size).map(|i| (i % 251) as u8));
    image.resize(image.len().next_multiple_of(2880), 0);
    image
}

/// A sound file with some HDUs.
fn example(random: &mut Random) -> Vec<u8> {
    let mut file = image(
        true,
        random.pick(&["8", "16", "-32", "-64"]),
        random.pick(&[[0, 0], [3, 2], [40, 50]]),
    );
    for _ in 0..random.below(4) {
        file.extend(match random.below(4) {
            0 => image(
                false,
                random.pick(&["16", "64", "-32"]),
                random.pick(&[[7, 5], [30, 100]]),
            ),
            1 => ascii_table(random.pick(&[0, 1, 30, 200])),
            _ => table(random.pick(&[0, 1, 5, 200]), random.pick(&[0, 60, 3000])),
        });
    }
    file
}

/// Change some cards and bytes, or cut the file.
fn damage(random: &mut Random, file: &mut Vec<u8>) {
    let values = [
        "0",
        "1",
        "2",
        "7",
        "100",
        "-1",
        "4294967296",
        "1099511627776",
        "9223372036854775807",
        "-9223372036854775808",
        "T",
        "'",
        "'text'",
        "(1, 2)",
        "1.5",
        "",
        "'0PE'",
        "'1PE(9)'",
        "'QB'",
        "'7A'",
        "1000000000000000000",
    ];
    let is_card = |at: &usize| file[*at..][..80].is_ascii() && file[at + 8] == b'=';
    let cards: Vec<usize> = (0..file.len() / 80).map(|i| i * 80).filter(is_card).collect();
    for _ in 0..random.pick(&[1, 1, 2, 5, 12]) {
        let at = random.pick(&cards);
        match random.below(9) {
            0 => file[at + random.below(80)] = 32 + random.below(95) as u8,
            1..=3 => file[at + 10..at + 30].copy_from_slice(format!("{:>20}", random.pick(&values)).as_bytes()),
            4 => {
                let other = random.pick(&cards);
                file.copy_within(other..other + 80, at);
            }
            5 => file[at..at + 80].fill(random.pick(&[b' ', b' ', 0, 255])),
            6 | 7 => {
                let (at, size) = (random.below(file.len() - 8), random.pick(&[1, 4, 8]));
                file[at..at + size].copy_from_slice(&random.number().to_be_bytes()[8 - size..]);
            }
            _ if random.once_in(3) => {
                let any = random.below(file.len());
                let size = random.pick(&[any, file.len() / 2880 * 2880 - 2880, file.len() - 1]);
                file.truncate(size.max(2880));
                return;
            }
            _ => {}
        }
    }
}

/// One file, from the first time that it is opened to the last. The answer is the memory that this can take: a section
/// is a copy in memory, which gets as long as damaged sizes ask for.
fn attack(random: &mut Random, seeds: &[Vec<u8>], path: &Path) -> usize {
    let mut content = if seeds.is_empty() || random.once_in(2) {
        example(random)
    } else {
        seeds[random.below(seeds.len())].clone()
    };
    random.is_careful = random.once_in(5);
    if !random.is_careful {
        damage(random, &mut content);
    }
    fs::write(path, &content).unwrap();
    read(random, path);
    let sections = ["[1:3,1:2]", "[1][*,2:1]", "[9:1:3,*]"];
    let extensions = ["", "", "", "", "[1]", "[2]", "+1", "[TABLE]", "[TABLE;2]", "[IMAGE,1]"];
    let is_section = !random.is_careful && random.once_in(4);
    let mode = if is_section { 0 } else { random.pick(&[0, 1, 1, 1, 1]) };
    let is_new = random.once_in(12);
    let first = if is_new {
        fs::remove_file(path).unwrap();
        let (mut file, mut status) = (null_mut(), 0);
        let name = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        unsafe { ffinit(&mut file, name.as_ptr(), &mut status) };
        assert_eq!(status, 0);
        Some(file)
    } else {
        let names = if is_section { &sections[..] } else { &extensions };
        open(path, random.pick(names), mode)
    };
    let most = if is_section { usize::MAX } else { 300 << 20 };
    let Some(first) = first else { return most };
    let mut handles = vec![first];
    let mut room: Vec<u64> = (0..ROOM)
        .map(|_| {
            if random.once_in(3) {
                random.number() as u64
            } else {
                random.next()
            }
        })
        .collect();
    room.extend([0x5a5a; 8]);
    let mut is_fine = true;
    for _ in 0..random.pick(&[3, 20, 60]) {
        if handles.len() < 3 && random.once_in(40) {
            handles.extend(open(path, random.pick(&extensions), mode));
        }
        let file = random.pick(&handles);
        step(random, file, &mut room);
        assert_eq!(room[ROOM..], [0x5a5a; 8]);
        unsafe { ffcmsg() };
    }
    let mut count = 0;
    for (i, file) in handles.iter().enumerate() {
        if i + 1 == handles.len() {
            is_fine &= call!(*file, ffflus()) == 0;
            call!(*file, ffthdu(&mut count));
        }
        is_fine &= call!(*file, ffclos()) == 0;
        unsafe { ffcmsg() };
    }
    // Nothing is left of the first round, and the file is still one.
    if fs::metadata(path).is_ok_and(|about| about.len() < 1 << 26) {
        let after = walk(path);
        if random.is_careful && !is_new && is_fine && mode == 1 {
            assert!(
                after.is_some_and(|after| after >= count),
                "{count} HDUs, and then {after:?}"
            );
        }
        read(random, path);
    }
    unsafe { ffcmsg() };
    most
}

#[test]
fn nothing_breaks_it() {
    const FILE_SIZE: c_int = 1; // RLIMIT_FSIZE
    const MEMORY: c_int = 9; // RLIMIT_AS
    let cases = env::var("TORCHFITS_FUZZ").map_or(3_000, |text| text.parse().unwrap());
    let threads = env::var("TORCHFITS_THREADS").map_or(1, |text| text.parse().unwrap());
    let from = env::var("TORCHFITS_FROM").map_or(0, |text| text.parse().unwrap());
    let folder = env::var("TORCHFITS_SEEDS").map(|folder| fs::read_dir(folder).unwrap());
    let mut files: Vec<PathBuf> = folder.map_or(Vec::new(), |files| files.map(|file| file.unwrap().path()).collect());
    files.sort();
    let seeds: Vec<Vec<u8>> = files.iter().map(|path| fs::read(path).unwrap()).collect();
    // Damaged sizes ask for files of any length. Writing them fails, as on a disk that is full, and so does taking the
    // memory for them.
    unsafe {
        signal(25, 1);
        // On macOS every program has more addresses than that from the start.
        let is_mac = cfg!(target_os = "macos");
        for (resource, limit) in [(MEMORY, 1 << 32), (FILE_SIZE, 1 << 25)]
            .into_iter()
            .skip(is_mac.into())
        {
            // Somebody else can have set lower ones, which nobody may raise.
            let mut limits = [0; 2];
            assert_eq!(getrlimit(resource, &mut limits), 0);
            limits[0] = limits[1].min(limit);
            assert_eq!(setrlimit(resource, &limits), 0);
        }
    }
    let next = AtomicU64::new(from);
    thread::scope(|scope| {
        for thread in 0..threads {
            let (next, seeds) = (&next, &seeds);
            scope.spawn(move || {
                let path = env::temp_dir().join(format!("torchfits-attack-{}-{thread}.fits", process::id()));
                loop {
                    let seed = next.fetch_add(1, Relaxed);
                    if seed >= from + cases {
                        break;
                    }
                    let _case = Case(seed);
                    let (used, start) = (USED.load(Relaxed), Instant::now());
                    MOST.store(used, Relaxed);
                    let mut random = Random {
                        state: seed,
                        is_careful: false,
                    };
                    let most = attack(&mut random, seeds, &path);
                    let bytes = MOST.load(Relaxed).saturating_sub(used);
                    assert!(threads > 1 || bytes < most, "seed {seed}: {bytes} bytes");
                    assert!(
                        start.elapsed() < Duration::from_secs(20),
                        "seed {seed} took {:?}",
                        start.elapsed()
                    );
                }
                let _ = fs::remove_file(path);
            });
        }
    });
}
