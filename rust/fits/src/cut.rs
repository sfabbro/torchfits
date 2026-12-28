//! Packed files whose end is missing. What is there can be read, as from any other file that was cut. But the checksum
//! stood at the end, and one wrong bit can look the same, so somebody has to tell the user.

use std::collections::HashSet;
use std::hash::{BuildHasherDefault, DefaultHasher};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use bolide_base::lock::Lock;
use bolide_base::{File, Source, Version};

/// What to tell the user.
pub(crate) const END_IS_MISSING: &str = "the end of this packed file is missing, so nobody could check its content";

/// Whether the user does not know about one of them yet. This is all that anybody looks at with whole files.
static IS_NEW: AtomicBool = AtomicBool::new(false);
static FILES: Lock<Files> = Lock::new(Files {
    new: Vec::new(),
    told: HashSet::with_hasher(BuildHasherDefault::new()),
});

#[derive(Default)]
struct Files {
    new: Vec<(Version, String)>,
    told: HashSet<Version, BuildHasherDefault<DefaultHasher>>,
}

/// Somebody has opened such a file.
pub(crate) fn found(file: &File) {
    let (Some(version), path) = (file.version(), file.path().display()) else {
        return;
    };
    let mut files = FILES.lock();
    if !files.told.contains(&version) && files.new.iter().all(|&(new, _)| new != version) {
        let text = format!("{path}: {END_IS_MISSING}");
        files.new.push((version, text));
        IS_NEW.store(true, Relaxed);
    }
}

/// Tell the user about each version of such a file once. It counts only if that works.
pub fn tell<E>(tell: impl Fn(&str) -> Result<(), E>) -> Result<(), E> {
    while IS_NEW.load(Relaxed) {
        // Nobody else tells the same meanwhile.
        let new = {
            let mut files = FILES.lock();
            let new = files.new.pop();
            files.told.extend(new.iter().map(|&(version, _)| version));
            IS_NEW.store(!files.new.is_empty(), Relaxed);
            new
        };
        if let Some((version, text)) = new {
            tell(&text).inspect_err(|_| _ = FILES.lock().told.remove(&version))?;
        }
    }
    Ok(())
}
