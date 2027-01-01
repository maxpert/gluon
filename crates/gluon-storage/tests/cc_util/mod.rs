//! Shared support for the tests of stores with packed values and a dictionary
//! (`cc_dict_charge`, `dict_in_place`, `opt1b_scratch`, `ce_*`, `rpr2_*`,
//! `repair_unreadable_spots`).
//!
//! **The packed store** ([`packed_store`]): [`KEYS`] keys written once, flushed and
//! compacted into one table in L1. The engine trains its dictionary. Most values are
//! made of 200 texts of 256 bytes that do not pack, so that a block packs only with
//! the dictionary ([`value`]). A quarter of the values are noise and longer than a
//! block: a read of one needs no dictionary. The test reads the table with a decoder
//! of its own (`tests/frame_util`) to know which are packed.
//!
//! Binaries that include this module also include `verify_util`.

#![allow(dead_code, unused_imports)]

use std::collections::BTreeMap;

use gluon_storage::compress::Codec;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

use crate::verify_util::{self, TableInfo};

/// `min_value_bytes` of the fixtures (not the default): what a dictionary is trained on.
pub const MIN_VALUE: usize = 512;
/// Keys in the packed store.
pub const KEYS: u64 = 1_000;
/// The key of a value that is cut into pieces, and its length.
pub const LARGE_AT: u64 = 7;
pub const LARGE_LEN: usize = 70_000;

/// Key `i`.
pub fn key(i: u64) -> Vec<u8> {
    format!("cc/key{i:06}").into_bytes()
}

const WORDS: [&str; 16] = [
    "gluon",
    "packed",
    "value",
    "region",
    "stream",
    "carried",
    "dictionary",
    "slot",
    "verify",
    "repair",
    "decoder",
    "context",
    "budget",
    "share",
    "metadata",
    "page",
];

/// Compressible JSON-ish text of `n` bytes.
pub fn text(r: &mut SimRng, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 96);
    while v.len() < n {
        let rec = format!(
            "{{\"id\":{},\"k\":\"{} {}\",\"t\":[\"{}\"],\"ok\":{}}}\n",
            r.below(100_000),
            WORDS[r.below(16) as usize],
            WORDS[r.below(16) as usize],
            WORDS[r.below(16) as usize],
            r.below(2) == 1
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

/// `n` incompressible bytes.
pub fn noise(r: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| r.next_u64() as u8).collect()
}

/// Values of the 200 texts of `salt`, in random order.
#[derive(Debug)]
pub struct Texts(Vec<u8>);

impl Texts {
    pub fn new(salt: u64) -> Texts {
        Texts(noise(&mut SimRng::new(0xCC_D1C7 ^ salt), 200 * 256))
    }

    pub fn value(&self, r: &mut SimRng, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n + 256);
        while v.len() < n {
            v.extend_from_slice(&self.0[r.below(200) as usize * 256..][..256]);
        }
        v.truncate(n);
        v
    }
}

/// The value of key `i` in the packed store.
fn value(texts: &Texts, i: u64) -> Vec<u8> {
    let mut r = SimRng::new(0xCC00_0000 ^ i);
    match i % 8 {
        _ if i == LARGE_AT => noise(&mut r, LARGE_LEN),
        3 | 7 => noise(&mut r, 4_500),
        5 => texts.value(&mut r, 9_000),
        _ => {
            let n = 700 + r.below(800) as usize;
            texts.value(&mut r, n)
        }
    }
}

/// The store's options: `Inline` background, compaction only when asked,
/// a 1 MiB block cache, no `RESERVE` file.
pub fn opts() -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 8 << 20;
    o.wal_segment_bytes = 4 << 20;
    o.table_bytes = 64 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o.compression.min_value_bytes = MIN_VALUE as u32;
    o
}

/// The packed store and what it holds.
pub struct Fixture {
    pub fs: SimFs,
    pub opts: Options,
    pub table: TableInfo,
    pub model: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The keys of values that a read needs the dictionary for, and of those that it
    /// does not need it for.
    pub packed: Vec<Vec<u8>>,
    pub raw: Vec<Vec<u8>>,
}

/// The keys of the values of `t` that are packed with its dictionary, or in a block or a
/// value that is not packed.
pub fn packed_keys(t: &TableInfo) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let (mut packed, mut raw) = (Vec::new(), Vec::new());
    for f in t.frames() {
        // The rows of a block follow each other; the last row of a frame may have an
        // end value.
        let ends = usize::from(f.value.is_some());
        let mut rows = f.rows[..f.rows.len() - ends].iter();
        for &(_, stored, len) in &f.blocks {
            let mut left = len;
            while left > 0 {
                let r = rows.next().expect("a row of the block");
                let n = r.value.as_ref().map_or(0, Vec::len);
                left -= n;
                if n > 0 {
                    let to = if stored < len { &mut packed } else { &mut raw };
                    to.push(r.key.clone());
                }
            }
        }
        if let Some(v) = &f.value {
            let all_raw = v.lens.iter().sum::<usize>() == v.raw;
            let to = if all_raw { &mut raw } else { &mut packed };
            to.push(f.rows.last().expect("a row").key.clone());
        }
    }
    (packed, raw)
}

/// Builds the packed store.
pub fn packed_store() -> Fixture {
    let fs = SimFs::new();
    let mut o = opts();
    o.compression.codec = Codec::Simdlz;
    let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o.clone()).expect("open");
    let texts = Texts::new(0);
    let mut model = BTreeMap::new();
    for i in 0..KEYS {
        let v = value(&texts, i);
        db.put(&key(i), &v).expect("put");
        model.insert(key(i), v);
    }
    db.compact_all().expect("compact_all");
    db.close().expect("close");
    let mut ts = verify_util::sim_tables(&fs);
    assert_eq!(ts.len(), 1, "fixture: one table");
    let table = ts.remove(0);
    assert_eq!(table.footer.codec.dicts.len(), 1, "fixture: a dictionary");
    let (packed, raw) = packed_keys(&table);
    assert!(
        packed.len() > 600 && raw.len() > 200,
        "fixture: {} packed values, {} raw ones",
        packed.len(),
        raw.len()
    );
    Fixture {
        fs,
        opts: o,
        table,
        model,
        packed,
        raw,
    }
}

impl Fixture {
    #[track_caller]
    pub fn open(&self, o: &Options) -> Db {
        Db::open(verify_util::arc(&self.fs), verify_util::dir(), o.clone())
            .unwrap_or_else(|e| panic!("open the packed store: {e}"))
    }

    #[track_caller]
    pub fn check(&self, db: &Db, k: &[u8], what: &str) {
        check_get(db, k, self.model.get(k), false, what);
    }

    /// The bytes of the file in which the dictionary lies.
    pub fn dict_range(&self) -> std::ops::Range<u64> {
        let c = &self.table.footer.codec;
        let at = u64::from(c.dict_first) * 4_096;
        at..at + u64::from(c.dict_pages) * 4_096
    }
}

pub fn show(k: &[u8]) -> String {
    String::from_utf8_lossy(k).into_owned()
}

/// Seeds: `GLUON_CC_SEED` replays one; otherwise `0..GLUON_CC_SEEDS`
/// (default `default`). Every failure names its seed.
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_CC_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_CC_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

/// A panic's text.
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_else(|| "<non-string panic>".to_owned())
}

/// Runs `f`, turning a panic into `Err` with its text.
pub fn no_panic<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| panic_text(p.as_ref()))
}

/// `Ok(model)`, or (`may_fail`) `Err(Corruption)`.
#[track_caller]
pub fn check_get(db: &Db, k: &[u8], want: Option<&Vec<u8>>, may_fail: bool, what: &str) {
    match no_panic(|| db.get(k)) {
        Err(p) => panic!("{what}: get {} panicked: {p}", show(k)),
        Ok(Ok(got)) => assert!(
            got.as_ref() == want,
            "{what}: get {}: a wrong value ({:?} B, want {:?} B)",
            show(k),
            got.as_ref().map(Vec::len),
            want.map(Vec::len)
        ),
        Ok(Err(gluon_storage::Error::Corruption(_))) if may_fail => {}
        Ok(Err(e)) => panic!("{what}: get {}: {e}", show(k)),
    }
}
