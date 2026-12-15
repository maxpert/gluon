//! Slice 049d §4.1 (`the design notes`):
//! the write path and replay of range deletes.
//!
//! - `Db::delete_range` returns its sequence; within one batch a put then
//!   a covering range delete deletes the key, the reverse order keeps it
//!   (design 05 §1.2); `delete_range(b"", None)` deletes everything.
//! - Refusals (`start >= end`, `Some(b"")`, a 1,025-byte bound) are
//!   `InvalidArgument`: nothing written (WAL bytes and `visible`
//!   unchanged), not poisoned, the next put takes the next sequence.
//! - Replay: a store closed with range ops in its WAL reopens with every
//!   answer equal to the model, by `Db::open` and by a read-only open; the
//!   replay flush writes sections pruned to one sequence each; replay
//!   checks the list cap at segment ends (decision 5).
//! - A memtable holding only range deletes seals and flushes to an
//!   entry-free L0 table, and its WAL segment is deleted (the floor
//!   passes it).
//! - The memtable cap (§4.3, decisions 2 and 5) and the charge of a range
//!   op.
//! - The queue (P9's shape, small).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_write`.

mod rdel_e2e_util;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Error, Options, WriteBatch};

use rdel_e2e_util::check::{self, At};
use rdel_e2e_util::disk;
use rdel_e2e_util::*;

fn opts() -> Options {
    let mut o = small(Background::Inline);
    o.memtable_bytes = 1 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

fn invalid<T: std::fmt::Debug>(r: gluon_storage::Result<T>, what: &str) {
    match r {
        Err(Error::InvalidArgument(_)) => {}
        other => panic!("{what}: want InvalidArgument, got {other:?}"),
    }
}

/// §4.1: `Db::delete_range` returns its sequence and deletes `[start,
/// end)`, nothing else; batch order decides (§1.2); `delete_range(b"",
/// None)` deletes everything.
#[test]
fn delete_range_returns_its_sequence() {
    let fs = SimFs::new();
    let db = open_ok(&fs, &opts(), "open");
    let mut m = Model::default();
    for i in 0..20 {
        put(&db, &mut m, &key(i), &val("v", i), "fixture");
    }
    let before = visible(&db);
    let r = db
        .delete_range(&key(5), Some(&key(9)))
        .unwrap_or_else(|e| panic!("delete_range(k00005, k00009): {e}"));
    assert_eq!(r, before + 1, "delete_range takes the next sequence");
    assert_eq!(visible(&db), r, "delete_range publishes its sequence");
    m.apply(&Op::Range(key(5), Some(key(9))), r);
    for i in 0..20 {
        let want = (!(5..9).contains(&i)).then(|| val("v", i));
        assert_eq!(
            db.get(&key(i)).unwrap(),
            want,
            "get(k{i:05}) after [k00005, k00009)"
        );
    }
    check::full(&db, &m, At::latest(&db), "after [k00005, k00009)");

    // §1.2: put then delete_range in one batch: deleted.
    let ops = [
        Op::Put(b"b1".to_vec(), b"x".to_vec()),
        Op::Range(b"b".to_vec(), Some(b"c".to_vec())),
    ];
    write(&db, &mut m, &ops, false, "put then range");
    assert_eq!(
        db.get(b"b1").unwrap(),
        None,
        "a put then a covering range delete in one batch"
    );
    // delete_range then put: kept.
    let ops = [
        Op::Range(b"d".to_vec(), Some(b"e".to_vec())),
        Op::Put(b"d1".to_vec(), b"y".to_vec()),
    ];
    write(&db, &mut m, &ops, false, "range then put");
    assert_eq!(
        db.get(b"d1").unwrap(),
        Some(b"y".to_vec()),
        "a range delete then a put of a covered key in one batch"
    );
    check::full(&db, &m, At::latest(&db), "after the batches");

    // An unbounded range from a key.
    let r = db.delete_range(&key(15), None).unwrap();
    m.apply(&Op::Range(key(15), None), r);
    check::full(&db, &m, At::latest(&db), "after [k00015, inf)");

    // Everything.
    let snap = db.snapshot();
    let r = db.delete_range(b"", None).unwrap();
    m.apply(&Op::Range(Vec::new(), None), r);
    assert_eq!(
        db.scan(b"", None, usize::MAX).unwrap(),
        Vec::new(),
        "delete_range(\"\", None)"
    );
    check::full(&db, &m, At::latest(&db), "after delete_range(\"\", None)");
    check::full(&db, &m, At::snap(&snap), "a snapshot from before it");
    // A put after it is visible.
    put(&db, &mut m, b"after", b"z", "after everything");
    check::full(
        &db,
        &m,
        At::latest(&db),
        "a put after delete_range(\"\", None)",
    );
}

/// A refused range: (what, start, end).
type Refusal = (&'static str, Vec<u8>, Option<Vec<u8>>);

/// §4.1: the refusals. Each is `InvalidArgument` through
/// `Db::delete_range` and through `Db::write` (alone and beside a put),
/// with and without `sync`; nothing is written, the store is not
/// poisoned, and the next put takes the next sequence.
#[test]
fn refusals_write_nothing() {
    let fs = SimFs::new();
    let db = open_ok(&fs, &opts(), "open");
    let s1 = db.put(b"before", b"x").unwrap();
    let k1025 = vec![b'a'; 1025];
    let k1024 = vec![b'a'; 1024];
    let cases: Vec<Refusal> = vec![
        ("start = end", b"m".to_vec(), Some(b"m".to_vec())),
        ("start > end", b"n".to_vec(), Some(b"m".to_vec())),
        ("Some(b\"\")", b"a".to_vec(), Some(Vec::new())),
        (
            "Some(b\"\") with an empty start",
            Vec::new(),
            Some(Vec::new()),
        ),
        ("a 1,025-byte start", k1025.clone(), None),
        (
            "a 1,025-byte start, bounded",
            k1025.clone(),
            Some(vec![0xFF; 1024]),
        ),
        ("a 1,025-byte end", b"a".to_vec(), Some(k1025.clone())),
        (
            "a 1,024-byte start above its end",
            k1024.clone(),
            Some(b"a".to_vec()),
        ),
    ];
    for (what, s, e) in &cases {
        let wal = disk::wal_files(&fs);
        let seen = visible(&db);
        invalid(
            db.delete_range(s, e.as_deref()),
            &format!("Db::delete_range: {what}"),
        );
        for sync in [false, true] {
            let mut b = WriteBatch::new();
            b.delete_range(s, e.as_deref());
            invalid(
                db.write(&b, sync),
                &format!("Db::write (sync {sync}): {what}"),
            );
            let mut b = WriteBatch::new();
            b.put(b"p", b"v").delete_range(s, e.as_deref());
            invalid(
                db.write(&b, sync),
                &format!("Db::write beside a put (sync {sync}): {what}"),
            );
        }
        assert_eq!(visible(&db), seen, "{what}: the visible sequence moved");
        assert!(disk::wal_files(&fs) == wal, "{what}: the WAL changed");
    }
    let s2 = db
        .put(b"after", b"y")
        .unwrap_or_else(|e| panic!("the store is poisoned after the refusals: {e}"));
    assert_eq!(s2, s1 + 1, "the refused writes took no sequence");
    assert_eq!(
        db.get(b"p").unwrap(),
        None,
        "nothing of a refused batch is visible"
    );
    // The largest accepted bounds.
    let r = db.delete_range(&k1024, None).unwrap();
    assert_eq!(r, s2 + 1);
    let r = db.delete_range(b"", Some(&[0xFF; 1024][..])).unwrap();
    assert_eq!(r, s2 + 2);
    assert_eq!(db.get(b"after").unwrap(), None);
}

/// A random workload with range ops, written without a flush (the
/// memtable is large; the WAL rolls every 4 KiB), and its model.
fn wal_store(seed: u64, o: &Options, n: u64) -> (SimFs, Model, Vec<Vec<u8>>) {
    let fs = SimFs::new();
    let db = open_ok(&fs, o, "fixture: open");
    let mut rng = SimRng::new(seed ^ 0x049d_0001);
    let u = ops::universe(&mut rng);
    let mut m = Model::default();
    for i in 0..n {
        let b = ops::batch(&mut rng, &u, &m, 30, 4, i);
        write(
            &db,
            &mut m,
            &b,
            rng.chance(1, 8),
            &format!("fixture: seed {seed} write {i}"),
        );
    }
    assert_eq!(
        tables(&db).iter().sum::<usize>(),
        0,
        "fixture: nothing flushed"
    );
    db.close().unwrap();
    (fs, m, u)
}

/// §4.1 replay: a store closed with range ops in its WAL reopens with
/// every answer equal to the model, by `Db::open` and by a read-only
/// open.
#[test]
fn replay_equals_the_model() {
    let mut o = opts();
    o.wal_segment_bytes = 4 << 10;
    // The fixture's lists (about 66 KiB at seed 0) stay below the cap, so
    // nothing seals and the reopen replays every op (the cap has its own
    // tests). The cap is at most `memtable_bytes / 8`.
    o.memtable_bytes = 8 << 20;
    o.memtable_range_del_bytes = 1 << 20;
    for_each_seed(
        "replay_equals_the_model",
        "GLUON_RDEL_SEED",
        &seeds_or(20),
        |seed| {
            let (fs, m, u) = wal_store(seed, &o, 300);
            let mut rng = SimRng::new(seed);
            for ro in [true, false] {
                let ctx = format!("seed {seed}, read-only {ro}");
                let fs = fs.fork();
                let db = if ro { open_ro(&fs, &o) } else { open(&fs, &o) }
                    .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
                check::full(&db, &m, At::latest(&db), &ctx);
                check::all(&db, &m, At::latest(&db), &u, &mut rng, &ctx);
            }
        },
    );
}

/// §4.1 replay flush (design 05 §6.1): the replay flush writes sections
/// pruned to one sequence each (`oldest` = the last recovered sequence).
/// Decision 5: replay checks the list cap at segment ends, so a WAL whose
/// lists pass `memtable_range_del_bytes` replays into several L0 tables.
#[test]
fn replay_flush_prunes_and_checks_the_cap() {
    let mut o = opts();
    o.wal_segment_bytes = 4 << 10;
    o.memtable_range_del_bytes = 128 << 10;
    for_each_seed(
        "replay_flush_prunes_and_checks_the_cap",
        "GLUON_RDEL_SEED",
        &seeds_or(10),
        |seed| {
            // Nested and overlapping ranges, so lists hold several sequences.
            let fs = SimFs::new();
            let db = open_ok(&fs, &o, "fixture");
            let mut m = Model::default();
            let mut rng = SimRng::new(seed ^ 0x049d_0002);
            for i in 0..300u64 {
                let a = rng.below(400);
                let b = a + 1 + rng.below(60);
                put(&db, &mut m, &key(rng.below(500)), &val("p", i), "fixture");
                range(&db, &mut m, &key(a), Some(&key(b)), "fixture");
            }
            let last = visible(&db);
            assert_eq!(
                tables(&db).iter().sum::<usize>(),
                0,
                "seed {seed}: fixture: nothing flushed"
            );
            db.close().unwrap();
            let fs2 = fs.fork();
            let mut o2 = o.clone();
            o2.memtable_range_del_bytes = 4 << 10;
            let db = open_ok(
                &fs2,
                &o2,
                &format!("seed {seed}: reopen with a 4 KiB list cap"),
            );
            let ts = disk::tables(&fs2);
            let flushed: Vec<_> = ts.iter().filter(|(_, t)| t.rd.is_some()).collect();
            assert!(
                flushed.len() >= 2,
                "seed {seed}: the replay's lists pass a 4 KiB cap many times over, but it flushed \
             {} tables with sections ({} tables)",
                flushed.len(),
                ts.len()
            );
            for (l, t) in &flushed {
                assert_eq!(*l, 0, "seed {seed}: a replay flush writes L0");
                for f in disk::table_frags(&fs2, t) {
                    assert_eq!(
                        f.seqs.len(),
                        1,
                        "seed {seed}: table {}: the replay flush prunes against oldest = the last \
                     recovered sequence {last}, so every list holds one sequence: {f:?}",
                        t.number
                    );
                }
            }
            check::full(
                &db,
                &m,
                At::latest(&db),
                &format!("seed {seed}: after the replay"),
            );
            drop(db);
            let db = open_ok(&fs2, &o2, "reopen again");
            check::full(
                &db,
                &m,
                At::latest(&db),
                &format!("seed {seed}: reopened again"),
            );
        },
    );
}

/// §4.1: a memtable that holds only range deletes seals and flushes to an
/// entry-free L0 table, so its WAL segment is deleted: the manifest's
/// floor (`log_number`) passes it and the file is gone. Reopen; `get`,
/// `scan` and `DbIter` agree with the model.
#[test]
fn tombstone_only_memtable_flushes() {
    let fs = SimFs::new();
    let db = open_ok(&fs, &opts(), "open");
    let mut m = Model::default();
    for i in 0..40 {
        put(&db, &mut m, &key(i), &val("v", i), "fixture");
    }
    db.flush().unwrap();
    let floor0 = disk::manifest(&fs).log_number;
    let segs0 = disk::wal_segments(&fs);
    // Only range deletes in the memtable now.
    range(&db, &mut m, &key(3), Some(&key(7)), "only ranges");
    range(&db, &mut m, &key(30), None, "only ranges");
    range(&db, &mut m, b"", Some(&key(1)), "only ranges");
    let seg = *disk::wal_segments(&fs).last().unwrap();
    assert!(
        segs0.contains(&seg),
        "fixture: the ranges went to the current segment {seg}"
    );
    db.flush()
        .unwrap_or_else(|e| panic!("flush of a memtable holding only range deletes: {e}"));
    let st = disk::manifest(&fs);
    assert!(
        st.log_number > seg && st.log_number > floor0,
        "the floor must pass segment {seg} (was {floor0}, now {})",
        st.log_number
    );
    assert!(
        !disk::wal_segments(&fs).contains(&seg),
        "segment {seg} must be deleted once the entry-free table is in the manifest: {:?}",
        disk::wal_segments(&fs)
    );
    let l0 = st.levels.first().cloned().unwrap_or_default();
    let free: Vec<_> = l0.iter().filter(|t| t.entries == 0).collect();
    assert_eq!(free.len(), 1, "one entry-free L0 table: {l0:?}");
    let rd = free[0].rd.expect("the entry-free table is tag 8");
    assert_eq!(rd.covered, 0, "rd_covered is written as 0 (049f fills it)");
    assert_eq!(free[0].min_seq, 0);
    assert_eq!(free[0].max_seq, 0);
    check::full(&db, &m, At::latest(&db), "after the flush");
    drop(db);
    let db = open_ok(&fs, &opts(), "reopen");
    check::full(&db, &m, At::latest(&db), "reopened");
    assert_eq!(
        visible(&db),
        m.last,
        "the entry-free table holds the newest sequence"
    );
}

fn stats_mem(db: &Db) -> Vec<u64> {
    db.range_del_stats().memtables
}

/// §4.1, §4.3, decision 2: the memtable seals once its list reaches
/// `memtable_range_del_bytes`: a write into a memtable whose list is at
/// or above the cap seals it first, so no sealed list is above the cap
/// plus its last batch's growth. A batch whose own growth passes the cap
/// on an empty list is `InvalidArgument`, nothing written.
#[test]
fn memtable_cap_seals() {
    const CAP: u64 = 8 << 10;
    let mut o = small(Background::Manual);
    o.memtable_bytes = 1 << 20;
    o.max_imms = 4;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.memtable_range_del_bytes = CAP;
    for_each_seed(
        "memtable_cap_seals",
        "GLUON_RDEL_SEED",
        &seeds_or(10),
        |seed| {
            let fs = SimFs::new();
            let db = open_ok(&fs, &o, "open");
            let mut m = Model::default();
            let mut rng = SimRng::new(seed ^ 0x049d_0003);
            let mut seals = 0;
            for i in 0..1500u64 {
                let ctx = format!("seed {seed} write {i}");
                let before = stats_mem(&db);
                let a = rng.below(3000);
                let ops: Vec<Op> = (0..1 + rng.below(3))
                    .map(|j| {
                        let s = a + j * 7;
                        Op::Range(key(s), Some(key(s + 1 + rng.below(30))))
                    })
                    .collect();
                write(&db, &mut m, &ops, false, &ctx);
                let after = stats_mem(&db);
                if before[0] >= CAP {
                    assert_eq!(
                        after.len(),
                        before.len() + 1,
                        "{ctx}: the list was at {} >= the cap {CAP}: the write must seal first",
                        before[0]
                    );
                    seals += 1;
                    assert!(
                        after[0] < CAP,
                        "{ctx}: one batch on a fresh list must stay under the cap: {}",
                        after[0]
                    );
                } else {
                    assert_eq!(
                        after.len(),
                        before.len(),
                        "{ctx}: sealed below the cap ({})",
                        before[0]
                    );
                }
                for (j, b) in after.iter().enumerate().skip(1) {
                    assert!(
                        *b < 2 * CAP,
                        "{ctx}: sealed list {j} holds {b} B, above the cap {CAP} plus a batch's growth"
                    );
                }
                while db.shape().imms >= 3 {
                    db.run_background_once().unwrap();
                }
            }
            assert!(
                seals >= 3,
                "seed {seed}: the workload must seal at the cap ({seals} seals)"
            );
            check::full(&db, &m, At::latest(&db), &format!("seed {seed}: end"));

            // Decision 2: a batch alone over the cap.
            let wal = disk::wal_files(&fs);
            let seen = visible(&db);
            let mut b = WriteBatch::new();
            for j in 0..400u64 {
                b.delete_range(&key(10_000 + 2 * j), Some(&key(10_001 + 2 * j)));
            }
            invalid(
                db.write(&b, false),
                &format!("seed {seed}: a batch whose own growth passes the cap"),
            );
            assert_eq!(
                visible(&db),
                seen,
                "seed {seed}: the refused batch moved visible"
            );
            assert!(
                disk::wal_files(&fs) == wal,
                "seed {seed}: the refused batch wrote the WAL"
            );
            put(
                &db,
                &mut m,
                b"after",
                b"x",
                &format!("seed {seed}: not poisoned"),
            );
        },
    );
}

/// §4.1 charges: `memory_usage().memtables` moves by exactly the list's
/// `MemFrags::bytes()` growth per range op, plus the two keys' entry
/// charge (measured as a put of the start as key and the end as value).
#[test]
fn a_range_op_charges_its_growth_and_keys() {
    let fs = SimFs::new();
    let mut o = opts();
    o.memtable_range_del_bytes = 128 << 10;
    let db = open_ok(&fs, &o, "open");
    let mut m = Model::default();
    let mut rng = SimRng::new(0x049d_0004);
    for i in 0..200u64 {
        let a = rng.below(1000);
        let s = key(a);
        let e = (i % 7 != 0).then(|| key(a + 1 + rng.below(50)));
        // The entry charge of the two keys, measured by a put of the same
        // lengths into the same memtable.
        let pk = vec![b'#'; s.len()];
        let pv = vec![b'v'; e.as_ref().map_or(0, Vec::len)];
        let m0 = db.memory_usage().memtables.live;
        put(&db, &mut m, &pk, &pv, "probe put");
        let entry = db.memory_usage().memtables.live - m0;
        let l0 = stats_mem(&db)[0];
        let m1 = db.memory_usage().memtables.live;
        range(&db, &mut m, &s, e.as_deref(), "range");
        let l1 = stats_mem(&db)[0];
        let m2 = db.memory_usage().memtables.live;
        assert!(l1 > l0, "op {i}: a range op grows the list ({l0} -> {l1})");
        assert_eq!(
            m2 - m1,
            (l1 - l0) + entry,
            "op {i}: the charge of delete_range({}, {:?}) is the list growth {} plus the two \
             keys' entry charge {entry}",
            show(&s),
            e.as_deref().map(show),
            l1 - l0
        );
    }
    check::full(&db, &m, At::latest(&db), "end");
}

/// §4.1, P9's shape (small): 20,000 range deletes of consumed prefixes
/// (`[q, head)`), interleaved with appends and head reads, with small
/// memtables. Every answer equals the model; no memtable list is above
/// its cap and no table section above `table_range_del_bytes`
/// (`range_del_stats`); `memory_usage` stays within the budget.
#[test]
fn the_queue() {
    const LIST_CAP: u64 = 8 << 10;
    const SECTION_CAP: u64 = 16 << 10;
    let n: u64 = if cfg!(debug_assertions) {
        4_000
    } else {
        20_000
    };
    let mut o = small(Background::Inline);
    o.memtable_bytes = 256 << 10;
    o.memtable_range_del_bytes = LIST_CAP;
    o.table_range_del_bytes = SECTION_CAP;
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, "open");
    let mut m = Model::default();
    let q = |i: u64| format!("q{i:08}").into_bytes();
    let (mut head, mut tail) = (0u64, 0u64);
    let mut rng = SimRng::new(0x049d_0005);
    let mut peak_list = 0;
    for i in 0..n {
        let ctx = format!("queue op {i}");
        for _ in 0..1 + rng.below(3) {
            put(&db, &mut m, &q(tail), &val("e", tail), &ctx);
            tail += 1;
        }
        let got = db.get(&q(head)).unwrap();
        assert_eq!(
            got,
            m.get(&q(head), visible(&db)),
            "{ctx}: head read of q{head:08}"
        );
        head = (head + 1 + rng.below(2)).min(tail);
        range(&db, &mut m, b"q", Some(&q(head)), &ctx);
        let mu = db.memory_usage();
        assert!(
            mu.memtables.live <= mu.memtables.limit && mu.background.live <= mu.background.limit,
            "{ctx}: over a share: {mu:?}"
        );
        assert!(
            mu.memtables.live + mu.background.live + mu.metadata.live + mu.block_cache.live
                <= mu.budget,
            "{ctx}: over the budget: {mu:?}"
        );
        if i % 500 == 0 || i + 1 == n {
            let st = db.range_del_stats();
            for (j, b) in st.memtables.iter().enumerate() {
                peak_list = peak_list.max(*b);
                assert!(
                    *b <= LIST_CAP + (LIST_CAP / 2),
                    "{ctx}: memtable {j}'s list holds {b} B, above the cap {LIST_CAP} plus a \
                     batch's growth"
                );
            }
            for t in &st.tables {
                assert!(
                    t.section_bytes <= SECTION_CAP,
                    "{ctx}: table {} (L{}) has a section of {} B, above {SECTION_CAP}",
                    t.number,
                    t.level,
                    t.section_bytes
                );
            }
            for (l, t) in disk::tables(&fs) {
                let fr = disk::table_frags(&fs, &t);
                assert!(
                    disk::stream_bytes(&fr) <= SECTION_CAP,
                    "{ctx}: table {} (L{l}) has a section of {} B on disk",
                    t.number,
                    disk::stream_bytes(&fr)
                );
            }
        }
    }
    eprintln!(
        "the queue: {n} range deletes, peak list {peak_list} B, shape {:?}",
        db.shape()
    );
    check::full(&db, &m, At::latest(&db), "the queue, at the end");
}
