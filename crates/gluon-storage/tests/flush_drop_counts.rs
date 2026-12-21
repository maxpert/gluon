//! Slice 022 (`the design notes`):
//! acceptance 2 (drop counts), acceptance 4 (edit fields and the next seq
//! after reopen) and requirement 4 (no format change).
//!
//! Each count is checked three ways: `Db::shape().entries` (the per-level
//! sum of the tables' recorded entry counts; added for this slice), the
//! manifest's `TableMeta::entries` of the flushed table, and the entries
//! read back from the table file, which must be exactly the versions the
//! rule keeps (`flush_drop_util::expected`). Every count test runs in
//! `Inline`, `Manual` and `Threads` mode; no compaction triggers (L0's
//! trigger is far away), so the flushed table stays in L0 to be read.
//!
//! Tombstones follow the maintainer's ruling (see `flush_drop_util`): a
//! shadowed tombstone is dropped, the newest version at or below `oldest`
//! is kept even if it is a tombstone. Every check is exact.
//!
//! Acceptance 4 note: under requirement 1 the version that carries a
//! memtable's `last_seq` is always the newest version of its key, so it is
//! always kept and cannot itself be dropped. The edit tests use the
//! closest case the rule allows: every write is a batch that writes one
//! key twice, so the version at `last_seq - 1` is dropped, and the
//! sealed memtable's `last_seq` is below `visible` when its flush runs.

mod flush_drop_util;

use std::path::Path;
use std::sync::Arc;

use flush_drop_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, Seq};
use gluon_storage::manifest::TableMeta;
use gluon_storage::page::BuilderConfig;
use gluon_storage::table2::{MemSink, ObjectIdentity, Table2Builder, Table2Options};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

const DIR: &str = "/db";
const MODES: [Background; 3] = [Background::Inline, Background::Manual, Background::Threads];

fn dir() -> &'static Path {
    Path::new(DIR)
}

/// Nothing seals or compacts by itself.
fn opts(mode: Background) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 8 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.block_bytes = 512;
        o.table_bytes = 1 << 20;
        o.l0_compaction_trigger = 1000;
        o.l0_stop_trigger = 1000;
        o.level_base_bytes = 1 << 40;
        o.level_multiplier = 10;
        o.sync_writes = false;
        o.block_cache_bytes = 0;
        o.background = mode;
        o.max_imms = 8;
        o
    }
}

struct Store {
    sim: SimFs,
    fs: Arc<dyn Fs>,
    db: Db,
    h: History,
}

impl Store {
    fn new(mode: Background) -> Store {
        Store::with(opts(mode))
    }

    fn with(o: Options) -> Store {
        let sim = SimFs::new();
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let db = Db::open(Arc::clone(&fs), dir(), o).expect("open");
        Store {
            sim,
            fs,
            db,
            h: History::default(),
        }
    }

    fn put(&mut self, k: &[u8], v: &[u8]) -> Seq {
        let s = self.db.put(k, v).expect("put");
        self.h.record(k, s, Some(v));
        s
    }

    fn del(&mut self, k: &[u8]) -> Seq {
        let s = self.db.delete(k).expect("delete");
        self.h.record(k, s, None);
        s
    }

    fn batch(&mut self, ops: &[(Vec<u8>, Option<Vec<u8>>)], sync: bool) -> Seq {
        let mut b = WriteBatch::new();
        for (k, v) in ops {
            match v {
                Some(v) => b.put(k, v),
                None => b.delete(k),
            };
        }
        let s = self.db.write(&b, sync).expect("write");
        self.h.record_batch(ops, s);
        s
    }

    /// Flushes and returns the new L0 table's manifest entry and entries.
    fn flush_one(&self, ctx: &str) -> (gluon_storage::manifest::TableMeta, Vec<V>) {
        let before = l0_metas(&self.fs, dir());
        self.db
            .flush()
            .unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        let after = l0_metas(&self.fs, dir());
        assert_eq!(
            after.len(),
            before.len() + 1,
            "{ctx}: one flush adds one L0 table: before {before:?}, after {after:?}"
        );
        let m = after[0].clone();
        let entries = table_entries(&self.fs, dir(), m.number);
        assert_eq!(
            m.entries,
            entries.len() as u64,
            "{ctx}: manifest entry count of table {}",
            m.number
        );
        (m, entries)
    }

    fn l0_entries(&self) -> u64 {
        self.db.shape().entries.first().copied().unwrap_or(0)
    }
}

fn key(i: usize) -> Vec<u8> {
    match i {
        0 => b"".to_vec(),
        1 => vec![0xFF; 8],
        2 => vec![0x00],
        3 => vec![b'L'; 300],
        _ => format!("key{i:04}").into_bytes(),
    }
}

fn val(round: usize, i: usize) -> Vec<u8> {
    format!("r{round}-k{i}-{}", "v".repeat(i % 13)).into_bytes()
}

// ---------------------------------------------------------------------------
// Acceptance 2: no snapshot

/// k versions of each of n keys, no snapshot: the flush writes exactly n
/// entries, each key's newest version. k = 1 has nothing to drop.
#[test]
fn with_no_snapshot_k_versions_of_n_keys_flush_to_n_entries() {
    for mode in MODES {
        for (n, k) in [(40usize, 1usize), (40, 2), (40, 7), (1, 50), (300, 3)] {
            let ctx = format!("{mode:?}, n {n}, k {k}");
            let mut s = Store::new(mode);
            for round in 0..k {
                for i in 0..n {
                    s.put(&key(i), &val(round, i));
                }
            }
            let (m, entries) = s.flush_one(&ctx);
            let want: Vec<V> =
                s.h.versions_in(0, s.h.last)
                    .into_iter()
                    .filter(|v| s.h.versions_of(&v.key, s.h.last)[0].0 == v.seq)
                    .collect();
            assert_eq!(want.len(), n, "{ctx}: model");
            assert_eq!(
                entries.len(),
                n,
                "{ctx}: flushed {} entries for {n} keys of {k} versions",
                entries.len()
            );
            assert_eq!(entries, want, "{ctx}: the newest version of each key");
            assert_eq!(m.entries, n as u64, "{ctx}: manifest entries");
            assert_eq!(s.l0_entries(), n as u64, "{ctx}: shape().entries[0]");
            assert_eq!(m.max_seq, s.h.last, "{ctx}: max_seq");
            check_reads_at(&s.db, None, s.h.last, &s.h, &all_keys(n), &ctx);
        }
    }
}

/// Batches that write one key several times: only the batch's last write
/// of the key survives, as if written separately.
#[test]
fn versions_inside_one_batch_are_dropped_too() {
    for mode in MODES {
        let ctx = format!("{mode:?}");
        let mut s = Store::new(mode);
        for round in 0..5 {
            let ops: Vec<(Vec<u8>, Option<Vec<u8>>)> = (0..10)
                .flat_map(|i| {
                    [
                        (key(i), Some(val(round * 2, i))),
                        (key(i), Some(val(round * 2 + 1, i))),
                    ]
                })
                .collect();
            s.batch(&ops, false);
        }
        let (m, entries) = s.flush_one(&ctx);
        assert_eq!(entries.len(), 10, "{ctx}: entries");
        assert_eq!(m.entries, 10, "{ctx}");
        assert_eq!(s.l0_entries(), 10, "{ctx}");
        check_table(&entries, &s.h.versions_in(0, s.h.last), s.h.last, &ctx);
        check_reads_at(&s.db, None, s.h.last, &s.h, &all_keys(10), &ctx);
    }
}

fn all_keys(n: usize) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = (0..n.max(4)).map(key).collect();
    v.push(b"absent".to_vec());
    v
}

// ---------------------------------------------------------------------------
// Acceptance 2: snapshots

/// With a snapshot at s, each key keeps its versions above s and its
/// newest version at or below s. Keys written only before s keep one
/// version; keys written only after s keep all of theirs.
#[test]
fn a_snapshot_at_s_keeps_versions_above_s_and_the_newest_at_or_below() {
    for mode in MODES {
        let ctx = format!("{mode:?}");
        let mut s = Store::new(mode);
        let (both, old_only, new_only) = (0..20usize, 20..30usize, 30..45usize);
        for round in 0..3 {
            for i in both.clone().chain(old_only.clone()) {
                s.put(&key(i), &val(round, i));
            }
        }
        let snap = s.db.snapshot();
        assert_eq!(snap.seq(), s.h.last, "{ctx}: snapshot seq");
        for round in 3..6 {
            for i in both.clone().chain(new_only.clone()) {
                s.put(&key(i), &val(round, i));
            }
        }
        let (m, entries) = s.flush_one(&ctx);
        // Counted by hand: 3 above s plus 1 at or below, 1, and 3.
        let want = both.len() * 4 + old_only.len() + new_only.len() * 3;
        assert_eq!(entries.len(), want, "{ctx}: entries");
        assert_eq!(m.entries, want as u64, "{ctx}: manifest entries");
        assert_eq!(s.l0_entries(), want as u64, "{ctx}: shape().entries[0]");
        let dropped = check_table(&entries, &s.h.versions_in(0, s.h.last), snap.seq(), &ctx);
        assert_eq!(
            dropped,
            both.len() * 2 + old_only.len() * 2,
            "{ctx}: dropped"
        );
        let keys = all_keys(45);
        check_reads_at(&s.db, Some(&snap), snap.seq(), &s.h, &keys, &ctx);
        check_reads_at(&s.db, None, s.h.last, &s.h, &keys, &ctx);
        // A compaction keeps what the snapshot needs too.
        s.db.compact().unwrap();
        check_reads_at(&s.db, Some(&snap), snap.seq(), &s.h, &keys, &ctx);
        check_reads_at(&s.db, None, s.h.last, &s.h, &keys, &ctx);
    }
}

/// Only the oldest snapshot bounds the drop: every version above it is
/// kept, also one shadowed between two snapshots (dropping it is the
/// out-of-scope snapshot-stripe rule).
#[test]
fn every_version_above_the_oldest_snapshot_is_kept() {
    for mode in MODES {
        let ctx = format!("{mode:?}");
        let mut s = Store::new(mode);
        let n = 12;
        for round in 0..2 {
            for i in 0..n {
                s.put(&key(i), &val(round, i));
            }
        }
        let s1 = s.db.snapshot();
        for round in 2..4 {
            for i in 0..n {
                s.put(&key(i), &val(round, i));
            }
        }
        let s2 = s.db.snapshot();
        for round in 4..6 {
            for i in 0..n {
                s.put(&key(i), &val(round, i));
            }
        }
        let (_, entries) = s.flush_one(&ctx);
        // Rounds 2..6 above s1, round 1 the newest at or below it.
        assert_eq!(entries.len(), n * 5, "{ctx}: entries");
        assert_eq!(s.l0_entries(), (n * 5) as u64, "{ctx}");
        check_table(&entries, &s.h.versions_in(0, s.h.last), s1.seq(), &ctx);
        let keys = all_keys(n);
        for snap in [&s1, &s2] {
            check_reads_at(&s.db, Some(snap), snap.seq(), &s.h, &keys, &ctx);
        }
    }
}

/// A snapshot released before the flush no longer holds anything back,
/// and one taken after the last write holds nothing either.
#[test]
fn released_and_current_snapshots_hold_nothing_back() {
    for mode in MODES {
        let ctx = format!("{mode:?}");
        let mut s = Store::new(mode);
        let n = 15;
        for round in 0..3 {
            for i in 0..n {
                s.put(&key(i), &val(round, i));
            }
            drop(s.db.snapshot());
        }
        let early = s.db.snapshot();
        for i in 0..n {
            s.put(&key(i), &val(3, i));
        }
        drop(early);
        let now = s.db.snapshot();
        let (_, entries) = s.flush_one(&ctx);
        assert_eq!(entries.len(), n, "{ctx}: entries");
        assert_eq!(s.l0_entries(), n as u64, "{ctx}");
        check_reads_at(&s.db, Some(&now), now.seq(), &s.h, &all_keys(n), &ctx);
    }
}

// ---------------------------------------------------------------------------
// Acceptance 2: tombstones

/// A flush never drops a tombstone that is a key's newest version at or
/// below `oldest`, nor one above it; the puts it shadows are dropped. A
/// tombstone shadowed by a newer version at or below `oldest` is dropped
/// (maintainer ruling): a flush has no `bottom` exception, and no other.
#[test]
fn tombstones_are_never_dropped_by_a_flush() {
    for mode in MODES {
        let ctx = format!("{mode:?}");
        let mut s = Store::new(mode);
        let k = |name: &str| name.as_bytes().to_vec();
        // No snapshot over these.
        s.del(&k("del-only"));
        s.put(&k("put-put-del"), b"1");
        s.put(&k("put-put-del"), b"2");
        s.del(&k("put-put-del"));
        s.del(&k("del-put"));
        s.put(&k("del-put"), b"back");
        s.del(&k("del-del"));
        s.del(&k("del-del"));
        s.put(&k("\u{ff}"), b"x");
        s.del(&k("\u{ff}"));
        // A snapshot between a put and its delete.
        s.put(&k("put-snap-del"), b"seen");
        s.put(&k("put-put-snap-del"), b"a");
        s.put(&k("put-put-snap-del"), b"b");
        let snap = s.db.snapshot();
        s.del(&k("put-snap-del"));
        s.del(&k("put-put-snap-del"));
        let (_, entries) = s.flush_one(&ctx);
        let versions = s.h.versions_in(0, s.h.last);
        check_table(&entries, &versions, snap.seq(), &ctx);
        let has = |name: &str, kind: Kind| {
            entries
                .iter()
                .filter(|v| v.key == k(name) && v.kind() == kind)
                .count()
        };
        // Exact per key: (tombstones, values) the table holds.
        for (name, tombstones, values) in [
            // The newest version at or below `oldest` is a tombstone: kept.
            ("del-only", 1, 0),
            ("put-put-del", 1, 0),
            ("\u{ff}", 1, 0),
            // A tombstone above `oldest`, and the snapshot's put below it.
            ("put-snap-del", 1, 1),
            ("put-put-snap-del", 1, 1),
            // Shadowed tombstones are dropped (the ruling): by a put, and
            // by a newer tombstone.
            ("del-put", 0, 1),
            ("del-del", 1, 0),
        ] {
            assert_eq!(
                has(name, Kind::Tombstone),
                tombstones,
                "{ctx}: tombstones of {name:?} (the newest at or below oldest is kept, \
                 a shadowed one is dropped)"
            );
            assert_eq!(has(name, Kind::Value), values, "{ctx}: values of {name:?}");
        }
        assert_eq!(entries.len(), 9, "{ctx}: entries");
        let keys: Vec<Vec<u8>> = [
            "del-only",
            "put-put-del",
            "del-put",
            "del-del",
            "\u{ff}",
            "put-snap-del",
            "put-put-snap-del",
        ]
        .iter()
        .map(|n| k(n))
        .collect();
        check_reads_at(&s.db, Some(&snap), snap.seq(), &s.h, &keys, &ctx);
        check_reads_at(&s.db, None, s.h.last, &s.h, &keys, &ctx);
    }
}

/// The reason a flush keeps a tombstone: older data may sit below L0. A
/// key in L1, then overwritten and deleted in the memtable: the flush
/// drops the overwrite, keeps the tombstone, and the key stays deleted
/// through reads, a reopen and a compaction.
#[test]
fn a_flushed_tombstone_still_hides_data_below_l0() {
    for mode in MODES {
        let ctx = format!("{mode:?}");
        let mut s = Store::new(mode);
        s.put(b"x", b"in-l1");
        s.put(b"y", b"in-l1");
        s.db.flush().unwrap();
        s.db.compact().unwrap();
        let shape = s.db.shape();
        assert_eq!(
            shape.tables.first().copied().unwrap_or(0),
            0,
            "{ctx}: {shape:?}"
        );
        s.put(b"x", b"newer");
        s.del(b"x");
        s.put(b"y", b"newer");
        let (_, entries) = s.flush_one(&ctx);
        check_table(&entries, &s.h.versions_in(2, s.h.last), s.h.last, &ctx);
        assert_eq!(
            entries.len(),
            2,
            "{ctx}: x's tombstone and y's put: {entries:?}"
        );
        let keys = vec![b"x".to_vec(), b"y".to_vec()];
        check_reads_at(&s.db, None, s.h.last, &s.h, &keys, &ctx);
        let Store { sim, fs, db, h } = s;
        db.close().unwrap();
        let db = Db::open(Arc::clone(&fs), dir(), opts(mode)).unwrap();
        check_reads_at(&db, None, h.last, &h, &keys, &format!("{ctx}, reopened"));
        db.compact().unwrap();
        check_reads_at(&db, None, h.last, &h, &keys, &format!("{ctx}, compacted"));
        drop((db, sim));
    }
}

// ---------------------------------------------------------------------------
// Requirement 4: no format change

/// The bytes `Table2Builder` writes for `entries` under the identity the
/// manifest records for `m`, with the writer numbers of `o` (slice 040: a
/// flush builds its table with `Table2Builder`; `S` and `R` at G1's
/// defaults).
fn builder_bytes(entries: &[V], m: &TableMeta, o: &Options) -> Vec<u8> {
    let options = Table2Options {
        groups: BuilderConfig {
            inline_max: o.inline_value_max as usize,
            old_inline_max: o.old_version_inline_max as usize,
            tie_min_fill: o.tie_min_fill,
            ..BuilderConfig::default()
        },
        ..Table2Options::default()
    };
    let id = ObjectIdentity {
        store_uuid: m.store_uuid,
        origin_shard: m.origin_shard,
        object_id: m.number,
        nonce: m.nonce,
    };
    let mut b = Table2Builder::new(MemSink::default(), options, id).unwrap();
    for v in entries {
        b.add(&v.key, v.seq, v.kind(), v.value.as_deref().unwrap_or(b""))
            .unwrap();
    }
    let (sink, _) = b.finish().unwrap();
    sink.pages.as_flattened().to_vec()
}

/// A memtable with nothing to drop flushes to the same bytes as before the
/// slice. Slice 040 re-baseline: the v1 golden (main `fff09f2`: number 4,
/// 23,257 bytes, XXH3 15627983061120365713) no longer applies. The flushed
/// table must be the bytes `Table2Builder` writes for its entries (whose
/// bytes `tests/g3a_golden.rs` pins), and, once blessed, the golden
/// [`GOLDEN_V2`]; until then the test prints `(number, length, xxh3)`.
/// (`SimFs` nonces are deterministic, so the identity is too.)
#[test]
fn a_flush_with_nothing_to_drop_writes_the_same_bytes_as_before() {
    for mode in MODES {
        let ctx = format!("{mode:?}");
        let mut s = Store::new(mode);
        for i in 0..300usize {
            let k = format!("golden{:05}", i * 7919 % 300).into_bytes();
            let v = format!("value-{i}-{}", "x".repeat(i % 37)).into_bytes();
            s.put(&k, &v);
        }
        s.del(b"golden-deleted");
        s.put(&[0xFF; 9], b"ff");
        s.put(b"", b"empty key");
        let (m, entries) = s.flush_one(&ctx);
        assert_eq!(entries.len(), 303, "{ctx}");
        let bytes = file_bytes(&s.fs, &table_path(dir(), m.number));
        assert!(
            bytes == builder_bytes(&entries, &m, &opts(mode)),
            "{ctx}: the flushed table ({} B) is not the builder's bytes for its entries",
            bytes.len()
        );
        let got = (m.number, bytes.len(), xxhash_rust::xxh3::xxh3_64(&bytes));
        eprintln!("{ctx}: flushed table (number, length, xxh3) = {got:?}");
        if let Some(want) = golden_v2() {
            assert_eq!(
                got, want,
                "{ctx}: the flushed table's (number, length, xxh3) changed"
            );
        }
    }
}

/// The table v2 golden `(number, length, xxh3)`: blessed by the maintainer
/// once slice 040's flush writes table v2.
const GOLDEN_V2: Option<(u64, usize, u64)> = Some((4, 28672, 13850219813105750639));
/// [`GOLDEN_V2`] at the filter density slice 051 made the default, 11,000
/// millibits per key: only the filter bytes differ (same page count).
const GOLDEN_V2_11_BITS: Option<(u64, usize, u64)> = Some((4, 28672, 13228219001729235757));

/// The golden of the default filter density. A flush takes
/// `Table2Options::default()` and `Options` carries no filter density, so
/// it cannot be pinned here: each density this file knows has its pinned
/// bytes, and any other is a failure.
fn golden_v2() -> Option<(u64, usize, u64)> {
    match Table2Options::default().filter_millibits_per_key {
        10_000 => GOLDEN_V2,
        11_000 => GOLDEN_V2_11_BITS,
        mb => panic!("no golden for the default filter density {mb}"),
    }
}

/// Tables only hold fewer entries: a flush that drops versions writes
/// exactly the bytes a `Table2Builder` writes for the kept versions, with
/// the same identity and options (slice 040 re-baseline: was v1's
/// `TableBuilder`).
#[test]
fn a_flush_that_drops_writes_the_table_of_the_kept_versions() {
    for mode in MODES {
        let mut rng = SimRng::new(0x0022_F0F0);
        let ctx = format!("{mode:?}");
        let mut s = Store::new(mode);
        let u = universe();
        let mut snap: Option<Snapshot> = None;
        for i in 0..400 {
            let (ops, _) = rand_batch(&mut rng, &u, 3);
            s.batch(&ops, false);
            if i == 150 {
                snap = Some(s.db.snapshot());
            }
        }
        let snap = snap.unwrap();
        let (m, entries) = s.flush_one(&ctx);
        let dropped = check_table(&entries, &s.h.versions_in(0, s.h.last), snap.seq(), &ctx);
        assert!(dropped > 0, "{ctx}: nothing was dropped");
        // The same entries through the builder.
        let built = builder_bytes(&entries, &m, &opts(mode));
        let flushed = file_bytes(&s.fs, &table_path(dir(), m.number));
        assert!(
            built == flushed,
            "{ctx}: the flushed table ({} B) differs from the builder's ({} B)",
            flushed.len(),
            built.len()
        );
        drop(snap);
    }
}

// ---------------------------------------------------------------------------
// Acceptance 4: edit fields and the next seq

/// Writes two-op batches (one hot key twice, so the first op is shadowed
/// by the second) until a memtable seals in `Manual` mode, then some more
/// into the next memtable. Returns the sealed memtable's last seq.
fn seal_with_more_behind(s: &mut Store, rng: &mut SimRng, more: usize, sync: bool) -> Seq {
    let u = universe();
    let mut last_before = s.h.last;
    for _ in 0..10_000 {
        let k = u[rng.below(HOT as u64) as usize].clone();
        let ops = vec![
            (k.clone(), Some(rand_value(rng))),
            (k, Some(rand_value(rng))),
        ];
        s.batch(&ops, sync);
        if s.db.shape().imms == 1 {
            break;
        }
        last_before = s.h.last;
    }
    assert_eq!(s.db.shape().imms, 1, "no memtable sealed");
    for _ in 0..more {
        let k = u[rng.below(u.len() as u64) as usize].clone();
        s.batch(&[(k, Some(rand_value(rng)))], sync);
    }
    last_before
}

fn wal_segments(fs: &Arc<dyn Fs>) -> Vec<u64> {
    let mut v: Vec<u64> = fs
        .list(&dir().join("wal"))
        .unwrap()
        .iter()
        .filter_map(|n| n.strip_suffix(".log"))
        .filter_map(|n| u64::from_str_radix(n, 16).ok())
        .collect();
    v.sort_unstable();
    v
}

/// Acceptance 4. The sealed memtable's flush drops versions (the one at
/// its `last_seq - 1` among them) and runs after later writes made
/// `visible` larger; its edit still records the memtable's own `last_seq`
/// and the WAL segment its seal rolled to, and the table's `max_seq` is
/// that `last_seq`.
#[test]
fn a_flush_that_drops_versions_records_the_sealed_last_seq_and_log_number() {
    for more in [0usize, 5] {
        let ctx = format!("{more} writes after the seal");
        let mut rng = SimRng::new(0x0022_0004 + more as u64);
        let mut s = Store::with({
            let mut o = opts(Background::Manual);
            o.memtable_bytes = 4096;
            o
        });
        let sealed_last = seal_with_more_behind(&mut s, &mut rng, more, false);
        // The sealing write (two ops) and `more` single writes are in the
        // next memtable.
        assert_eq!(s.h.last, sealed_last + 2 + more as u64, "{ctx}");
        let segs_before = wal_segments(&s.fs);
        assert!(s.db.run_background_once().unwrap(), "{ctx}: no flush ran");
        let st = manifest(&s.fs, dir());
        let t = st.levels[0][0].clone();
        let entries = table_entries(&s.fs, dir(), t.number);
        let versions = s.h.versions_in(0, sealed_last);
        let dropped = check_table(&entries, &versions, sealed_last, &ctx);
        assert!(
            dropped > 0,
            "{ctx}: the flush dropped nothing ({} versions)",
            versions.len()
        );
        assert!(
            !entries.iter().any(|v| v.seq == sealed_last - 1),
            "{ctx}: the version at last_seq - 1 was kept"
        );
        assert_eq!(st.last_seq, sealed_last, "{ctx}: edit last_seq");
        assert_eq!(t.max_seq, sealed_last, "{ctx}: table max_seq");
        let segs_after = wal_segments(&s.fs);
        assert_eq!(
            st.log_number, segs_after[0],
            "{ctx}: log_number is the oldest live WAL segment (before {segs_before:?}, after \
             {segs_after:?})"
        );
        assert!(
            segs_before.len() > segs_after.len(),
            "{ctx}: the flushed memtable's WAL segment was not deleted: {segs_before:?} -> \
             {segs_after:?}"
        );
        assert!(
            st.log_number > segs_before[0],
            "{ctx}: log_number did not move"
        );
        check_reads_at(&s.db, None, s.h.last, &s.h, &universe(), &ctx);
    }
}

/// Acceptance 4, the next seq. Two-op batches (each shadowing its own
/// first op), all synced, then a flush that drops versions, then `more`
/// synced writes; the store is reopened after a clean close, a process
/// crash or a power loss. Every write was synced, so all are recovered,
/// and the first new write gets the seq right after the last one. With
/// nothing written after the flush the WAL holds no record, so the seq
/// comes from the edit's `last_seq`.
#[test]
fn after_reopen_a_new_write_gets_a_seq_above_every_earlier_one() {
    for more in [0usize, 4] {
        for end in ["close", "process", "power"] {
            for seed in 0..4u64 {
                let ctx = format!("{more} writes after the flush, {end}, seed {seed}");
                let mut rng = SimRng::new(0x0022_0044 ^ seed);
                let o = opts(Background::Manual);
                let mut s = Store::with(o.clone());
                let u = universe();
                for _ in 0..60 {
                    let k = u[rng.below(HOT as u64) as usize].clone();
                    let ops = vec![
                        (k.clone(), Some(rand_value(&mut rng))),
                        (k, Some(rand_value(&mut rng))),
                    ];
                    s.batch(&ops, true);
                }
                let flushed_last = s.h.last;
                let (m, entries) = s.flush_one(&ctx);
                let versions = s.h.versions_in(0, flushed_last);
                let dropped = check_table(&entries, &versions, flushed_last, &ctx);
                assert!(dropped > 0, "{ctx}: the flush dropped nothing");
                assert_eq!(m.max_seq, flushed_last, "{ctx}: max_seq");
                assert_eq!(
                    manifest(&s.fs, dir()).last_seq,
                    flushed_last,
                    "{ctx}: edit last_seq"
                );
                for _ in 0..more {
                    let k = u[rng.below(u.len() as u64) as usize].clone();
                    s.batch(&[(k, Some(rand_value(&mut rng)))], true);
                }
                let Store { sim, db, h, .. } = s;
                let image = match end {
                    "close" => {
                        db.close().unwrap();
                        sim
                    }
                    "process" => {
                        let i = sim.crash(CrashKind::Process, &mut rng);
                        drop(db);
                        i
                    }
                    _ => {
                        let i = sim.crash(CrashKind::PowerLoss, &mut rng);
                        drop(db);
                        i
                    }
                };
                let fs: Arc<dyn Fs> = Arc::new(image);
                let db = Db::open(Arc::clone(&fs), dir(), o.clone())
                    .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
                check_reads_at(&db, None, h.last, &h, &u, &ctx);
                let next = db.put(b"after", b"reopen").unwrap();
                assert_eq!(next, h.last + 1, "{ctx}: first seq after reopen");
                // And once more, with the new write flushed.
                db.flush().unwrap();
                drop(db);
                let db = Db::open(fs, dir(), o).unwrap();
                let next2 = db.put(b"after", b"again").unwrap();
                assert_eq!(next2, next + 1, "{ctx}: second reopen");
            }
        }
    }
}
