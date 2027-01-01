//! What building tables without holding large values in memory must not
//! change.
//!
//! - `a_compaction_notes_its_form_and_a_flush_does_not`: of tables of only small
//!   values, only large ones, both, and values at the edges (65,535 to 131,073
//!   bytes). The bytes of a table are pinned in `frame_format.rs`, and that a flush
//!   writes those in `flush_drop_counts.rs`.
//! - `versions_of_large_values`: overwritten and deleted large values, two
//!   versions of one key held by snapshots, in one memtable and across
//!   tables, through a flush, a compaction and a full compaction.
//! - `random_versions_match_the_model`: the same against a model. Seeds:
//!   `GLUON_MEM2_SEEDS` (default 8), `GLUON_MEM2_SEED=n` replays one.

mod audit_util;
mod bg_util;
mod mem2_util;
mod verify_util;

use std::collections::BTreeMap;

use gluon_storage::compress::{Codec, CompressionOptions};
use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};
use mem2_util::{SEGMENT, key, noise};
use verify_util::sim_tables;

// ───────────────────────────── the form ─────────────────────────────

fn opts(codec: Codec) -> Options {
    let mut o = Options::plain();
    o.lean_pages = true;
    o.compression = CompressionOptions::off();
    o.compression.codec = codec;
    o.compression.min_value_bytes = 512;
    o.memtable_bytes = 32 << 20;
    o.table_bytes = 1 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.background = Background::Inline;
    o.reserve_bytes = Some(0);
    o
}

/// `len` compressible bytes.
fn text(r: &mut SimRng, len: usize) -> Vec<u8> {
    const WORDS: [&str; 8] = [
        "gluon", "table", "page", "value", "large", "region", "segment", "flush",
    ];
    let mut v = Vec::with_capacity(len + 64);
    while v.len() < len {
        let (a, b) = (r.below(8) as usize, r.below(8) as usize);
        let rec = format!("{{\"{}\":\"{}-{}\"}},", WORDS[a], WORDS[b], r.below(5_000));
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(len);
    v
}

/// The value of key `i` in round `round` (`None`: a delete).
type Values = fn(&mut SimRng, u64, u64) -> Option<Vec<u8>>;

fn small(r: &mut SimRng, i: u64, _: u64) -> Option<Vec<u8>> {
    let len = r.below(3_000) as usize;
    match i % 11 {
        3 => None,
        5 => Some(noise(r.next_u64(), len)),
        _ => Some(text(r, len)),
    }
}

fn large(r: &mut SimRng, _: u64, _: u64) -> Option<Vec<u8>> {
    let len = SEGMENT + 1 + r.below(250_000) as usize;
    Some(noise(r.next_u64(), len))
}

fn mixed(r: &mut SimRng, i: u64, round: u64) -> Option<Vec<u8>> {
    if i.is_multiple_of(40) {
        large(r, i, round)
    } else {
        small(r, i, round)
    }
}

fn edges(r: &mut SimRng, i: u64, _: u64) -> Option<Vec<u8>> {
    let len = [
        SEGMENT - 1,
        SEGMENT,
        SEGMENT + 1,
        2 * SEGMENT,
        2 * SEGMENT + 1,
    ][i as usize % 5];
    Some(noise(r.next_u64(), len))
}

/// A compaction writes into the footer under which options it made the table, and
/// whether nothing is left to do for it; a flush does neither.
#[test]
fn a_compaction_notes_its_form_and_a_flush_does_not() {
    let cases: [(&str, u64, Values); 4] = [
        ("small", 3_000, small),
        ("large", 24, large),
        ("mixed", 1_200, mixed),
        ("edges", 20, edges),
    ];
    for (name, keys, values) in cases {
        for codec in [Codec::Simdlz, Codec::None] {
            let ctx = format!("{name}, {codec:?}");
            let fs = SimFs::new();
            let db = verify_util::open(&fs, opts(codec)).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let mut r = SimRng::new(0x4D32);
            // Round 0 of every key and round 1 of every third.
            for round in 0..2 {
                let mut b = WriteBatch::new();
                for i in (0..keys).step_by(1 + 2 * round as usize) {
                    match values(&mut r, i, round) {
                        Some(v) => b.put(&key(i), &v),
                        None => b.delete(&key(i)),
                    };
                }
                db.write(&b, false).expect("write");
                db.flush().expect("flush");
            }
            let flushed = sim_tables(&fs);
            db.compact().expect("compact");
            let compacted = sim_tables(&fs);
            db.close().expect("close");
            assert_eq!(flushed.len(), 2, "{ctx}: two L0 tables");
            assert!(compacted.iter().all(|t| t.level == 1), "{ctx}: L1");
            for t in flushed.iter().chain(&compacted) {
                let form = &t.footer.form;
                assert_eq!(form.id != 0, t.level > 0, "{ctx}: {}: form", t.name);
                let settled = t.level > 0 && t.footer.tombstones == 0;
                assert_eq!(form.settled, settled, "{ctx}: {}: settled", t.name);
            }
        }
    }
}

// ───────────────────────────── versions ─────────────────────────────

/// Key → (tag, length) of its live value.
type View = BTreeMap<u64, (u64, usize)>;

/// `Db` beside a model that keeps one view per snapshot.
struct Pair {
    db: Db,
    now: View,
    snaps: Vec<(Snapshot, View)>,
    tag: u64,
    keys: u64,
}

impl Pair {
    fn new(o: Options, keys: u64, ctx: &str) -> Pair {
        Pair {
            db: verify_util::open(&SimFs::new(), o).unwrap_or_else(|e| panic!("{ctx}: open: {e}")),
            now: View::new(),
            snaps: Vec::new(),
            tag: 0,
            keys,
        }
    }

    fn put(&mut self, i: u64, len: usize) {
        self.tag += 1;
        self.db.put(&key(i), &noise(self.tag, len)).expect("put");
        self.now.insert(i, (self.tag, len));
    }

    fn delete(&mut self, i: u64) {
        self.db.delete(&key(i)).expect("delete");
        self.now.remove(&i);
    }

    fn snapshot(&mut self) {
        self.snaps.push((self.db.snapshot(), self.now.clone()));
    }

    /// Every key at every snapshot and now, and a scan of each.
    #[track_caller]
    fn check(&self, ctx: &str) {
        let same = |v: &View, i: u64, got: Option<&[u8]>, at: &str| {
            let want = v.get(&i).map(|&(tag, len)| noise(tag, len));
            assert!(
                got == want.as_deref(),
                "{ctx}, {at}: key {i}: got {:?} B, want {:?}",
                got.map(<[u8]>::len),
                v.get(&i)
            );
        };
        let scanned = |v: &View, got: Vec<(Vec<u8>, Vec<u8>)>, at: &str| {
            assert_eq!(got.len(), v.len(), "{ctx}, {at}: scan");
            for (&i, (k, val)) in v.keys().zip(&got) {
                assert_eq!(k, &key(i), "{ctx}, {at}: scan");
                same(v, i, Some(val), at);
            }
        };
        for (n, (s, v)) in self.snaps.iter().enumerate() {
            let at = format!("snapshot {n}");
            for i in 0..self.keys {
                let got = self.db.get_at(s, &key(i));
                let got = got.unwrap_or_else(|e| panic!("{ctx}, {at}: get {i}: {e}"));
                same(v, i, got.as_deref(), &at);
            }
            let got = self.db.scan_at(s, b"", None, usize::MAX).expect("scan_at");
            scanned(v, got, &at);
        }
        for i in 0..self.keys {
            let got = self.db.get(&key(i));
            let got = got.unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
            same(&self.now, i, got.as_deref(), "now");
        }
        scanned(
            &self.now,
            self.db.scan(b"", None, usize::MAX).expect("scan"),
            "now",
        );
    }

    fn entries(&self) -> u64 {
        self.db.shape().entries.iter().sum()
    }
}

#[test]
fn versions_of_large_values() {
    for codec in [Codec::Simdlz, Codec::None] {
        let ctx = format!("{codec:?}");
        let mut p = Pair::new(opts(codec), 6, &ctx);
        // In one memtable: key 0 has two versions that readers need and one
        // that none does, key 1 is deleted above a version one needs, key 2
        // is deleted and needed by none, key 3 is overwritten.
        p.put(0, 100_000);
        p.put(1, 90_000);
        p.put(4, 80_000);
        p.snapshot();
        p.put(0, 150_000);
        p.snapshot();
        p.put(0, 70_000);
        p.put(0, 200_000);
        p.delete(1);
        p.put(2, 75_000);
        p.delete(2);
        p.put(3, 66_000);
        p.put(3, 140_000);
        p.db.flush().expect("flush");
        p.check(&format!("{ctx}: flushed"));

        // Across tables: a large value over a large one, a small one over a
        // large one, and a delete of one.
        p.put(0, 110_000);
        p.put(3, 10);
        p.delete(4);
        p.put(5, 300_000);
        p.db.flush().expect("flush");
        p.db.compact().expect("compact");
        p.check(&format!("{ctx}: compacted"));

        p.snaps.clear();
        p.db.compact_all().expect("compact_all");
        p.put(5, 95_000);
        p.db.compact_all().expect("compact_all");
        p.check(&format!("{ctx}: fully compacted"));
        assert_eq!(
            p.entries(),
            p.now.len() as u64,
            "{ctx}: only the newest versions remain"
        );
        let r = p.db.verify().expect("verify");
        assert!(r.is_clean(), "{ctx}: {:?}", r.problems);
        p.db.close().expect("close");
    }
}

#[test]
fn random_versions_match_the_model() {
    const LENS: [usize; 7] = [0, 100, 3_000, SEGMENT, SEGMENT + 1, 90_000, 200_000];
    for seed in bg_util::seeds("GLUON_MEM2_SEEDS", "GLUON_MEM2_SEED", 8) {
        let ctx = format!("seed {seed} (replay with GLUON_MEM2_SEED={seed})");
        let mut r = SimRng::new(seed ^ 0x7645_5253);
        let mut o = if r.chance(1, 2) {
            opts(Codec::Simdlz)
        } else {
            opts(Codec::None)
        };
        o.memtable_bytes = 1 << 20;
        o.table_bytes = 512 << 10;
        o.l0_compaction_trigger = 3;
        let mut p = Pair::new(o, 12, &ctx);
        for step in 0..80 {
            let i = r.below(p.keys);
            match r.below(20) {
                0..=11 => p.put(i, LENS[r.below(LENS.len() as u64) as usize]),
                12..=14 => p.delete(i),
                15 if p.snaps.len() < 3 => p.snapshot(),
                16 if !p.snaps.is_empty() => {
                    let n = r.below(p.snaps.len() as u64) as usize;
                    p.snaps.remove(n);
                }
                17 => {
                    p.db.flush()
                        .unwrap_or_else(|e| panic!("{ctx}, step {step}: flush: {e}"));
                    p.check(&format!("{ctx}, step {step}: flushed"));
                }
                18 => {
                    p.db.compact()
                        .unwrap_or_else(|e| panic!("{ctx}, step {step}: compact: {e}"));
                    p.check(&format!("{ctx}, step {step}: compacted"));
                }
                19 => {
                    p.db.compact_all()
                        .unwrap_or_else(|e| panic!("{ctx}, step {step}: compact_all: {e}"));
                    p.check(&format!("{ctx}, step {step}: fully compacted"));
                }
                _ => {}
            }
        }
        p.check(&ctx);
        p.db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }
}
