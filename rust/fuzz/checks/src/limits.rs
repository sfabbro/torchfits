//! How much memory and time a case may take.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Counts the bytes in use, and the highest number so far.
struct Counting;
static USED: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

fn count(bytes: usize) {
    MOST.fetch_max(USED.fetch_add(bytes, Relaxed) + bytes, Relaxed);
}

// SAFETY: the allocator of the system does all of the work.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller keeps the same promises.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller keeps the same promises.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, memory: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Relaxed);
        // SAFETY: the caller keeps the same promises.
        unsafe { System.dealloc(memory, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Sanitizers and debug builds take their time, and the machine can be busy. What hangs takes much longer.
const LONGEST: Duration = Duration::from_secs(10);
/// So much memory needs no explanation.
pub const USUAL: usize = 32 << 20;

/// Do some work, and see that it takes no more than a few seconds, and no more memory than so many bytes. Room that is
/// asked for counts, also if nobody writes to it.
pub fn within<T>(bytes: usize, work: impl FnOnce() -> T) -> T {
    let (used, begin) = (USED.load(Relaxed), Instant::now());
    MOST.store(used, Relaxed);
    let result = work();
    let most = MOST.load(Relaxed).saturating_sub(used);
    assert!(most <= bytes, "it took {most} bytes of memory, and not {bytes} at most");
    assert!(begin.elapsed() < LONGEST, "it took {:?}", begin.elapsed());
    result
}
