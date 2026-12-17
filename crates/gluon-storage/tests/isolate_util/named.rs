//! Slice 059b §4 tests 1, 2 and 5 as named functions: the test files run
//! each as a test, and `tests/isolate_canary.rs` plants a bug
//! (`gluon_storage::page::canary::Canary`) under each and requires it to
//! fail (§4 test 8).

use std::collections::BTreeMap;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Options};

use super::{
    Recorder, assert_bad, assert_fixture_get, assert_no_stray_tables, assert_writable, bad_numbers,
    file_name, fixture_value, guarded, is_corruption, names_table, open_with, page_live_indices,
    wal_image, write_synced,
};
use crate::verify_util::{
    PAGE, fill, fresh, in_page, key, key_page_near, open_rw, opts, rot_in, sim_tables, table_where,
};

// ───────────────────────────── test 1 ─────────────────────────────

/// §4 test 1, the POC as a test: one flipped key-page byte in an L1 table
/// (at rest, before open). `compact_all` returns `Err(Corruption)` naming
/// the table; the store is not poisoned (`put`, a `get` of an unaffected
/// key, `flush` and `close` succeed); `bad_tables()` lists the table; a
/// reopen starts with an empty bad set, and compacting again isolates the
/// table again.
pub fn poc_compact_all_isolates() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    let other = table_where(&ts, "a second L1+ table", |x| {
        x.level > 0 && x.meta.number != t.meta.number
    });
    let p = key_page_near(&t, 0.4);
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let ctx = format!("{rot:?}: key page {p} of {} (L{})", t.name, t.level);
    // A key of another L1 table, and keys on other pages of the same one.
    let kp = t.key_pages();
    let unaffected: Vec<u64> = page_live_indices(&other, other.key_pages()[1].0)
        .into_iter()
        .take(2)
        .chain(page_live_indices(&t, kp[0].0).into_iter().take(1))
        .chain([5_000, 3_001])
        .collect();
    assert!(
        unaffected.len() >= 4,
        "test bug: too few unaffected keys {unaffected:?}"
    );

    let db = open_rw(&fs);
    assert!(
        db.bad_tables().is_empty(),
        "{ctx}: bad set at open: {:?}",
        db.bad_tables()
    );
    let e = db.compact_all().expect_err(&format!(
        "{ctx}: compact_all over a corrupt input must fail"
    ));
    assert!(
        is_corruption(&e),
        "{ctx}: compact_all: want Corruption, got {e:?}"
    );
    assert_writable(
        &db,
        b"after-isolate-1",
        &format!("{ctx}: after compact_all failed"),
    );
    for &i in &unaffected {
        assert_fixture_get(&db, i, &format!("{ctx}: unaffected key"));
    }
    assert!(
        names_table(&e.to_string(), t.meta.number),
        "{ctx}: the error does not name the table {}: {e}",
        t.name
    );
    db.flush()
        .unwrap_or_else(|e| panic!("{ctx}: flush after the isolation: {e}"));
    assert_bad(&db, t.meta.number, t.level, &ctx);
    assert_eq!(
        bad_numbers(&db),
        vec![t.meta.number],
        "{ctx}: only the corrupt table is bad"
    );
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close after the isolation: {e}"));

    // Reopen: in memory only, so empty at open; the next compaction that
    // reads the table finds it bad again.
    let db = open_rw(&fs);
    let ctx = format!("{ctx}, reopened");
    assert!(
        db.bad_tables().is_empty(),
        "{ctx}: the bad set is in memory only, empty at open: {:?}",
        db.bad_tables()
    );
    assert_eq!(
        db.get(b"after-isolate-1")
            .unwrap_or_else(|e| panic!("{ctx}: get: {e}"))
            .map(|v| v.len()),
        Some(64),
        "{ctx}: the write after the isolation"
    );
    let e = db
        .compact_all()
        .expect_err(&format!("{ctx}: compact_all must fail again"));
    assert!(is_corruption(&e), "{ctx}: want Corruption, got {e:?}");
    assert_writable(
        &db,
        b"after-isolate-2",
        &format!("{ctx}: after compact_all failed"),
    );
    assert!(
        names_table(&e.to_string(), t.meta.number),
        "{ctx}: the error does not name {}: {e}",
        t.name
    );
    assert_bad(&db, t.meta.number, t.level, &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

// ───────────────────────────── test 2 ─────────────────────────────

/// Test 2's L0 compaction and stop triggers.
pub const T2_TRIGGER: usize = 2;
pub const T2_STOP: usize = 4;
/// Keys of the corrupt L0 table: `key(0..T2_KEYS)`.
const T2_KEYS: u64 = 1_500;

fn t2_opts(background: Background) -> Options {
    let mut o = opts();
    o.background = background;
    o.l0_compaction_trigger = T2_TRIGGER;
    o.l0_stop_trigger = T2_STOP;
    // No level trigger: only L0's.
    o.level_base_bytes = 1 << 30;
    o
}

fn t2_value(i: u64, round: u64) -> Vec<u8> {
    fill(i.wrapping_mul(7_919) ^ (round << 40), 200)
}

/// §4 test 2, `Threads`: a bad L0 table under a write load until L0
/// reaches the stop trigger.
///
/// - Every write and flush before the stop trigger succeeds (the L0 pick
///   that includes the bad table is refused, never poisons).
/// - At the stop trigger a write returns `Corruption` naming the table and
///   `gluon-fsck --repair`, under the hang guard (no hang), and again for
///   a second write.
/// - `corrupt_refusals > 0`; no busy loop: with nothing changing (100,000
///   gets, yielding the CPU), the count rises by at most 2, and in all it
///   stays within a bound set by the version changes (flushes).
/// - `flush` and `close` work; a reopen holds every acknowledged write.
pub fn threads_stop_refuses() {
    guarded("slice 059b test 2", threads_stop_body);
}

fn threads_stop_body() {
    let fs = SimFs::new();
    // The corrupt L0 table: one flush, below the compaction trigger.
    {
        let db = open_with(&fs, t2_opts(Background::Inline)).expect("test 2: build open");
        for c in 0..T2_KEYS / 50 {
            let pairs: Vec<_> = (c * 50..c * 50 + 50)
                .map(|i| (key(i), Some(t2_value(i, 0))))
                .collect();
            write_synced(&db, &pairs).expect("test 2: build write");
        }
        db.flush().expect("test 2: build flush");
        assert_eq!(
            db.shape().tables.first().copied(),
            Some(1),
            "test bug: one L0 table"
        );
        db.close().expect("test 2: build close");
    }
    let ts = sim_tables(&fs);
    assert_eq!(ts.len(), 1, "test bug: one table");
    let t0 = ts[0].clone();
    assert_eq!(t0.level, 0, "test bug: the table is in L0");
    let p = key_page_near(&t0, 0.5);
    let rot = rot_in(&fs, &t0.path, in_page(p, 0, PAGE));
    let ctx = format!("test 2: {rot:?}: key page {p} of L0 table {}", t0.name);

    let db =
        open_with(&fs, t2_opts(Background::Threads)).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    // Acknowledged writes: keys above the corrupt table's range, so no get
    // of them reads it.
    let mut model: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let mut flushes = 0u64;
    let l0 = |db: &Db| db.shape().tables.first().copied().unwrap_or(0);
    for round in 1..=(3 * T2_STOP as u64) {
        let n = l0(&db);
        if n >= T2_STOP {
            break;
        }
        let pairs: Vec<_> = (0..50)
            .map(|j| {
                let i = 2_000 + round * 50 + j;
                (key(i), Some(t2_value(i, round)))
            })
            .collect();
        write_synced(&db, &pairs).unwrap_or_else(|e| {
            panic!("{ctx}: round {round}, L0 {n} < stop {T2_STOP}: a write failed: {e}")
        });
        for (k, v) in &pairs {
            let i = super::key_index(k).expect("a fixture key");
            model.insert(i, v.clone().expect("a put"));
        }
        db.flush().unwrap_or_else(|e| {
            panic!("{ctx}: round {round}, L0 {n} < stop {T2_STOP}: a flush failed: {e}")
        });
        flushes += 1;
    }
    assert!(
        l0(&db) >= T2_STOP,
        "{ctx}: L0 never reached the stop trigger: {:?}",
        db.shape()
    );

    // The write at the stop trigger: refused, not hung.
    for attempt in 0..2 {
        let e =
            write_synced(&db, &[(key(9_000 + attempt), Some(b"x".to_vec()))]).expect_err(&format!(
                "{ctx}: attempt {attempt}: a write at the stop trigger behind a refused L0 \
                 pick must fail"
            ));
        assert!(
            is_corruption(&e),
            "{ctx}: attempt {attempt}: want Corruption, got {e:?}"
        );
        let msg = e.to_string();
        assert!(
            names_table(&msg, t0.meta.number),
            "{ctx}: the error does not name {}: {msg}",
            t0.name
        );
        assert!(
            msg.contains("gluon-fsck --repair"),
            "{ctx}: the error does not say `gluon-fsck --repair`: {msg}"
        );
    }
    let first = assert_bad(&db, t0.meta.number, 0, &ctx);

    // Refusals counted, and no busy loop while nothing changes.
    let c0 = db.memory_usage().corrupt_refusals;
    assert!(c0 > 0, "{ctx}: corrupt_refusals is 0");
    let probe = key(2_000 + 50);
    for g in 0..100_000u32 {
        let _ = db.get(&probe);
        if g % 1_000 == 0 {
            std::thread::yield_now();
        }
    }
    let c1 = db.memory_usage().corrupt_refusals;
    assert!(
        c1 <= c0 + 2,
        "{ctx}: busy loop: corrupt_refusals went {c0} -> {c1} while nothing changed"
    );
    let bound = 4 * (flushes + 2) + 8;
    assert!(
        c1 <= bound,
        "{ctx}: corrupt_refusals {c1} above {bound} for {flushes} flushes"
    );
    let again = assert_bad(&db, t0.meta.number, 0, &ctx);
    assert_eq!(
        again.first_seen, first.first_seen,
        "{ctx}: first_seen changed while the table stayed bad"
    );

    // Reads of the acknowledged writes, flush and close.
    for (i, v) in &model {
        let got = db
            .get(&key(*i))
            .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
        assert_eq!(got.as_deref(), Some(&v[..]), "{ctx}: key {i}");
    }
    db.flush()
        .unwrap_or_else(|e| panic!("{ctx}: flush at the stop trigger: {e}"));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));

    let db = open_with(&fs, t2_opts(Background::Manual))
        .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    for (i, v) in &model {
        let got = db
            .get(&key(*i))
            .unwrap_or_else(|e| panic!("{ctx}: reopened: get {i}: {e}"));
        assert_eq!(got.as_deref(), Some(&v[..]), "{ctx}: reopened: key {i}");
    }
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: reopened: close: {e}"));
}

// ───────────────────────────── test 5 ─────────────────────────────

/// §4 test 5, one deterministic case: a corrupt key page near 80% of the
/// last L1 table, so `compact_all`'s step has created outputs (each about
/// `table_bytes`) before it reads the page. After the failed job: none of
/// its outputs remains (each removed, and the directory lists only tables
/// the manifest names), the WAL chain is byte for byte the same, writes
/// go on, and a reopen moves nothing to `lost/` and holds every
/// acknowledged write.
pub fn failed_job_leaves_no_output() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = ts
        .iter()
        .rfind(|t| t.level > 0)
        .cloned()
        .expect("test bug: no L1+ table");
    let p = key_page_near(&t, 0.8);
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let ctx = format!("test 5: {rot:?}: key page {p} of {} (L{})", t.name, t.level);

    let rec = Recorder::over(&fs);
    let db = rec
        .open(opts())
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    // Acknowledged before the job.
    let before: Vec<(Vec<u8>, Option<Vec<u8>>)> = (0..20u64)
        .map(|j| (key(20_000 + j), Some(fill(j, 100))))
        .collect();
    write_synced(&db, &before).unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    let wal_before = wal_image(&fs);

    rec.arm(true);
    let e = db.compact_all().expect_err(&format!(
        "{ctx}: compact_all over a corrupt input must fail"
    ));
    rec.arm(false);
    assert!(is_corruption(&e), "{ctx}: want Corruption, got {e:?}");
    let created = rec.created();
    assert!(
        !created.is_empty(),
        "test bug: the job created no output before it read the corrupt page"
    );
    for c in &created {
        assert!(
            !fs.exists(c),
            "{ctx}: the failed job's output {} remains ({} created: {:?})",
            c.display(),
            created.len(),
            created.iter().map(|p| file_name(p)).collect::<Vec<_>>()
        );
    }
    assert_no_stray_tables(&fs, &ctx);
    assert_eq!(
        wal_image(&fs),
        wal_before,
        "{ctx}: the failed job changed the WAL chain"
    );

    // Writes go on; then a reopen holds every acknowledged write.
    let after: Vec<(Vec<u8>, Option<Vec<u8>>)> = (0..20u64)
        .map(|j| (key(21_000 + j), Some(fill(j ^ 0xA5, 100))))
        .collect();
    write_synced(&db, &after)
        .unwrap_or_else(|e| panic!("{ctx}: a write after the failed job: {e}"));
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close after the failed job: {e}"));
    let db = open_with(&fs, opts()).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    assert!(
        db.lost_files().is_empty(),
        "{ctx}: the reopen found stray files: {:?}",
        db.lost_files()
    );
    for (k, v) in before.iter().chain(&after) {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: reopened: get: {e}"));
        assert_eq!(&got, v, "{ctx}: reopened: an acknowledged write");
    }
    for i in [5_000u64, 5_001, 3_001, 4_001] {
        assert_fixture_get(&db, i, &format!("{ctx}: reopened"));
    }
    assert!(fixture_value(5_055).is_none(), "test bug: 5,055 is deleted");
    assert_fixture_get(&db, 5_055, &format!("{ctx}: reopened"));
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: reopened: close: {e}"));
}
