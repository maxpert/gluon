//! Shared by the fuzz targets: seed corpora written by code, and little helpers.

use std::path::Path;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub use gluon_storage::fs::SimRng;
use gluon_storage::key::{key_hash, tag};
use gluon_storage::page::{ObjectIdentity, PAGE_SIZE, PageBuf};

pub mod store;
pub mod table;

/// The identity every target seals its pages under.
pub const ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"gluon-fuzz-uuid!",
    origin_shard: 3,
    object_id: 42,
    nonce: 9,
};

pub static SEED: LazyLock<u64> = LazyLock::new(|| ID.seed());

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

/// Writes the common trailer: `ID`'s object id, `page_no`, `page_type`, codec 0, the checksum.
pub fn seal(b: &mut PageBuf, page_no: u32, page_type: u8) {
    b[0xFE8..0xFF0].copy_from_slice(&ID.object_id.to_le_bytes());
    b[0xFF0..0xFF4].copy_from_slice(&page_no.to_le_bytes());
    b[0xFF4..0xFF8].copy_from_slice(&[page_type, 0, 0, 0]);
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&b[..0xFF8], *SEED);
    b[0xFF8..].copy_from_slice(&sum.to_le_bytes());
}

/// Entry `i`'s stored head and kinds byte.
pub fn lane(b: &PageBuf, i: usize) -> ([u8; 4], u8, usize) {
    let go = 0x80 + 128 * (i / 16);
    let at = go + 4 * (i % 16);
    (
        [b[at], b[at + 1], b[at + 2], b[at + 3]],
        b[go + 0x70 + i % 16],
        go,
    )
}

/// Rewrites every tag, the hints and `prefix16` from the keys as the columns give them, as far
/// as they can be read.
pub fn fix_keys(b: &mut PageBuf) -> Option<()> {
    let n = le16(b, 0x04)?.clamp(1, 256);
    let kheap = le16(b, 0x0E)?;
    let cp = le16(b, 0x06)?;
    let n = n.min((PAGE_SIZE - 0x80) / 128 * 16);
    let p16 = cp.min(16);
    let prefix = b.get(kheap..kheap + cp)?.to_vec();
    b[0x30..0x40].fill(0);
    b[0x30..0x30 + p16].copy_from_slice(&prefix[..p16]);
    let mut start = cp;
    for i in 0..n {
        let (stored, kinds, go) = lane(b, i);
        let end = le16(b, go + 0x50 + 2 * (i % 16))?;
        let valid = 4usize.saturating_sub(usize::from(kinds >> 3 & 7));
        let head = (u32::from_le_bytes(stored) ^ 0x8000_0000).to_be_bytes();
        let mut key = prefix.clone();
        key.extend_from_slice(&head[..valid]);
        key.extend_from_slice(b.get(kheap + start..kheap + end)?);
        b[go + 0x40 + i % 16] = tag(key_hash(&key));
        if i % 16 == 15 || i == n - 1 {
            b[0x40 + 4 * (i / 16)..][..4].copy_from_slice(&stored);
        }
        start = end;
    }
    Some(())
}
