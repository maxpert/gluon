//! Shared by the fuzz targets: seed corpora written by code, and little helpers.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub use gluon_storage::fs::SimRng;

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

/// Counts inputs and those the parser accepted, and prints both at each power of two: a target
/// whose inputs are never accepted tests only the rejections.
pub fn tally(accepted: bool) {
    static ALL: AtomicU64 = AtomicU64::new(0);
    static OK: AtomicU64 = AtomicU64::new(0);
    let ok = OK.fetch_add(u64::from(accepted), Relaxed) + u64::from(accepted);
    let all = ALL.fetch_add(1, Relaxed) + 1;
    if all >= 1 << 14 && all.is_power_of_two() {
        eprintln!("tally: {ok} of {all} inputs accepted");
    }
}

/// `n` bytes of compressible text.
pub fn text(rng: &mut SimRng, n: usize) -> Vec<u8> {
    const WORDS: [&str; 8] = [
        "page",
        "table",
        "value",
        "stream",
        "codec",
        "footer",
        "{\"id\":",
        "0000000000",
    ];
    let mut v = Vec::with_capacity(n + 16);
    while v.len() < n {
        v.extend_from_slice(WORDS[rng.below(8) as usize].as_bytes());
        v.push(b' ' + rng.below(16) as u8);
    }
    v.truncate(n);
    v
}

pub fn le16(b: &[u8], at: usize) -> Option<usize> {
    let b = b.get(at..at + 2)?;
    Some(usize::from(u16::from_le_bytes([b[0], b[1]])))
}

pub fn le32(b: &[u8], at: usize) -> Option<usize> {
    let b = b.get(at..at + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
}
