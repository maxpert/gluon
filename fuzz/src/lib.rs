//! Shared by the fuzz targets: seed corpora written by code, and little helpers.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub use gluon_storage::fs::SimRng;

pub mod store;

/// Writes `seeds` into the corpus directory named on the command line (libFuzzer's first
/// argument that is not a flag) when it is empty. libFuzzer calls the target's `init` before it
/// reads the corpus.
pub fn write_seeds(seeds: &[Vec<u8>]) {
    let Some(dir) = std::env::args().skip(1).find(|a| !a.starts_with('-')) else {
        return;
    };
    let dir = Path::new(&dir);
    if dir.is_dir() && std::fs::read_dir(dir).unwrap().next().is_none() {
        for (i, s) in seeds.iter().enumerate() {
            std::fs::write(dir.join(format!("seed-{i:03}")), s).unwrap();
        }
        eprintln!("wrote {} seeds to {}", seeds.len(), dir.display());
    }
}

/// Counts inputs and those `what` holds for, and prints both at each power of two: a target
/// whose inputs are never accepted tests only the rejections.
pub struct Tally {
    what: &'static str,
    all: AtomicU64,
    ok: AtomicU64,
}

impl Tally {
    pub const fn new(what: &'static str) -> Tally {
        Tally {
            what,
            all: AtomicU64::new(0),
            ok: AtomicU64::new(0),
        }
    }

    pub fn count(&self, ok: bool) {
        let ok = self.ok.fetch_add(u64::from(ok), Relaxed) + u64::from(ok);
        let all = self.all.fetch_add(1, Relaxed) + 1;
        if all >= 1 << 12 && all.is_power_of_two() {
            eprintln!("tally: {ok} of {all} inputs {}", self.what);
        }
    }
}

/// The tally of inputs the parser accepted.
pub fn tally(accepted: bool) {
    static T: Tally = Tally::new("accepted");
    T.count(accepted);
}
