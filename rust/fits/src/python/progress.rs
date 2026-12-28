//! How far a call is that takes long, for another thread that asks.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ProgressSlot>()?;
    module.add_function(wrap_pyfunction!(set_progress_slot, module)?)
}

#[derive(Default)]
struct Counters {
    done: AtomicU64,
    planned: AtomicU64,
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Counters>>> = const { RefCell::new(None) };
}

/// Counts what the calls of a thread have done: tiles that are compressed, and bytes that are read for a checksum.
#[pyclass(frozen, module = "torchfits._native")]
struct ProgressSlot(Arc<Counters>);

#[pymethods]
impl ProgressSlot {
    #[new]
    fn new() -> ProgressSlot {
        ProgressSlot(Arc::default())
    }

    /// What is done, and what has to be done as far as it is known now.
    fn counters(&self) -> (u64, u64) {
        (self.0.done.load(Relaxed), self.0.planned.load(Relaxed))
    }
}

/// Let the calls of this thread count in `slot` from now on, or with None nowhere.
#[pyfunction]
fn set_progress_slot(slot: Option<&Bound<'_, ProgressSlot>>) {
    CURRENT.set(slot.map(|slot| slot.get().0.clone()));
}

/// Where a call counts.
pub(super) struct Progress(Option<Arc<Counters>>);

impl Progress {
    pub fn of_thread() -> Progress {
        Progress(CURRENT.with_borrow(Clone::clone))
    }

    pub fn add(&self, planned: u64, done: u64) {
        if let Some(counters) = &self.0 {
            counters.planned.fetch_add(planned, Relaxed);
            counters.done.fetch_add(done, Relaxed);
        }
    }
}
