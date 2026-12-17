//! Slice 059b review 1, M1 (`the design notes`
//! §9): `Inline`, the default mode, applies the stop-trigger refusal too.
//! With L0 at its stop trigger and an L0 pick that includes an isolated
//! table, a write returns the §2.4 `Corruption` (naming the table as
//! `{n:016x}` and saying `gluon-fsck --repair`) before its append, and L0
//! stays bounded.
//!
//! The store (`isolate_review1_util`): [`KEYS`] keys in several L1 tables;
//! the middle L1 table rots one key page at rest. Every batch the tests
//! write spans the whole key range, so every L0 table overlaps the bad
//! table and every L0 pick includes it. The first L0 compaction (at the
//! compaction trigger, 2) reads the bad page and isolates the table; every
//! later L0 pick is refused, so only the stop trigger (4) can hold L0.
//!
//! - [`writes_alone_keep_l0_bounded`]: writes only. Each memtable that
//!   fills is flushed by the write that finds it full (`Inline`), so L0
//!   grows one table per memtable. L0 never passes the stop trigger; a
//!   write is refused with the §2.4 error once L0 is at it, and again
//!   after.
//! - [`flush_to_stop_then_write_is_refused`]: writes and flushes until L0
//!   is at the stop trigger (each flush succeeds, ruling 5), then a write
//!   is refused.
//!
//! Both then read every acknowledged write back, `close`, and a reopen
//! holds every acknowledged write.

mod audit_util;
mod bg_util;
mod isolate_review1_util;
mod isolate_util;
mod verify_util;

use std::collections::BTreeMap;

use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Error, Options};

use isolate_review1_util::{
    KEYS, STOP, fresh, index_range, l0, l1_tables, opts, rot_key_page, round_value,
};
use isolate_util::{assert_bad, guarded, is_corruption, names_table, open_with, write_synced};
use verify_util::{TableInfo, key};

type Model = BTreeMap<u64, Vec<u8>>;

/// Keys per batch: one every `KEYS / PER_BATCH`, so each batch spans the
/// whole key range.
const PER_BATCH: u64 = 50;

/// Batch `b`: `PER_BATCH` keys spread over `0..KEYS`, shifted by `b`.
fn batch(b: u64) -> Vec<(u64, Vec<u8>)> {
    let stride = KEYS / PER_BATCH;
    (0..PER_BATCH)
        .map(|j| {
            let i = j * stride + b % stride;
            (i, round_value(i, b + 1))
        })
        .collect()
}

fn write_batch(db: &Db, pairs: &[(u64, Vec<u8>)]) -> gluon_storage::Result<u64> {
    let kv: Vec<_> = pairs
        .iter()
        .map(|(i, v)| (key(*i), Some(v.clone())))
        .collect();
    write_synced(db, &kv)
}

/// The bad table: the middle L1 table, a key page near its middle rotted
/// at rest. Returns the table and the failure context.
fn setup(fs: &SimFs) -> (TableInfo, String) {
    let ts = l1_tables(fs);
    assert!(ts.len() >= 5, "test bug: {} L1 tables", ts.len());
    let t = ts[ts.len() / 2].clone();
    let (p, rot) = rot_key_page(fs, &t, 0.5);
    let (lo, hi) = index_range(&t);
    let ctx = format!(
        "M1 (Inline): {rot:?}: key page {p} of L1 table {} (keys {lo}..={hi}), stop trigger \
         {STOP}",
        t.name
    );
    (t, ctx)
}

/// The §2.4 refusal: `Corruption`, naming `t` and `gluon-fsck --repair`.
#[track_caller]
fn assert_refusal(e: &Error, t: &TableInfo, ctx: &str) {
    assert!(is_corruption(e), "{ctx}: want Corruption, got {e:?}");
    let msg = e.to_string();
    assert!(
        names_table(&msg, t.meta.number),
        "{ctx}: the error does not name {} ({:016x}): {msg}",
        t.name,
        t.meta.number
    );
    assert!(
        msg.contains("gluon-fsck --repair"),
        "{ctx}: the error does not say `gluon-fsck --repair`: {msg}"
    );
}

/// Every acknowledged write reads back (its newest version is in L0 or
/// the memtable, above the bad table), then `close`; a reopen (`Manual`:
/// no compaction) holds them all.
fn reads_close_reopen(fs: &SimFs, db: Db, model: &Model, o: &Options, ctx: &str) {
    for (i, v) in model {
        let got = db
            .get(&key(*i))
            .unwrap_or_else(|e| panic!("{ctx}: get of acknowledged key {i}: {e}"));
        assert_eq!(got.as_deref(), Some(&v[..]), "{ctx}: acknowledged key {i}");
    }
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close behind the refusal: {e}"));
    let mut o = o.clone();
    o.background = Background::Manual;
    let db = open_with(fs, o).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    for (i, v) in model {
        let got = db
            .get(&key(*i))
            .unwrap_or_else(|e| panic!("{ctx}: reopened: get of key {i}: {e}"));
        assert_eq!(
            got.as_deref(),
            Some(&v[..]),
            "{ctx}: reopened: acknowledged key {i}"
        );
    }
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: reopened: close: {e}"));
}

/// Writes only, until a write is refused (at most [`MAX_BATCHES`]).
///
/// - L0 never holds more than the stop trigger's tables (checked before
///   and after every write);
/// - a write is refused, with the §2.4 error, and L0 is then at the stop
///   trigger (not below: before it every write succeeds);
/// - a second write is refused the same way, and L0 does not move;
/// - the table is in the bad set, at L1;
/// - reads, `close` and a reopen hold every acknowledged write.
///
/// Today `Inline` never applies the refusal: L0 grows past the trigger.
#[test]
fn writes_alone_keep_l0_bounded() {
    guarded("M1, writes alone", writes_alone_body);
}

/// Enough batches to fill about 12 memtables (each ~17 batches): three
/// times the stop trigger.
const MAX_BATCHES: u64 = 200;

fn writes_alone_body() {
    let fs = fresh();
    let (t, ctx) = setup(&fs);
    let mut o = opts(Background::Inline);
    // About 17 batches per memtable: each memtable that fills is flushed
    // by the write that finds it full.
    o.memtable_bytes = 256 << 10;
    let db = open_with(&fs, o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));

    let mut model = Model::new();
    let mut refused: Option<(u64, Error)> = None;
    let mut peak = 0usize;
    for b in 0..MAX_BATCHES {
        let before = l0(&db);
        peak = peak.max(before);
        assert!(
            before <= STOP,
            "{ctx}: after {b} batches L0 holds {before} tables, above the stop trigger \
             {STOP}: behind an isolated table L0 must stay bounded (bad set {:?})",
            db.bad_tables()
        );
        let pairs = batch(b);
        match write_batch(&db, &pairs) {
            Ok(_) => {
                for (i, v) in pairs {
                    model.insert(i, v);
                }
            }
            Err(e) => {
                refused = Some((b, e));
                break;
            }
        }
    }
    let now = l0(&db);
    let (b, e) = refused.unwrap_or_else(|| {
        panic!(
            "{ctx}: {MAX_BATCHES} batches all succeeded; L0 peaked at {} tables (stop \
             trigger {STOP}): no write was refused behind the isolated table",
            peak.max(now)
        )
    });
    let ctx = format!("{ctx}, batch {b}");
    assert_refusal(&e, &t, &ctx);
    assert_eq!(
        now, STOP,
        "{ctx}: L0 at the refusal: the refusal comes at the stop trigger, not before"
    );
    let e2 = write_batch(&db, &batch(b + 1)).expect_err(&format!(
        "{ctx}: a second write at the stop trigger must fail"
    ));
    assert_refusal(&e2, &t, &format!("{ctx}, second write"));
    assert_eq!(l0(&db), STOP, "{ctx}: L0 moved after the second refusal");
    assert_bad(&db, t.meta.number, 1, &ctx);
    reads_close_reopen(&fs, db, &model, &o, &ctx);
}

/// Writes and flushes (each flush succeeds: a flush never waits on L0,
/// ruling 5) until L0 is at the stop trigger, then a write is refused with
/// the §2.4 error, twice, L0 stays at the stop trigger, and reads, `close`
/// and a reopen hold every acknowledged write.
///
/// Today `Inline` never applies the refusal: the write succeeds.
#[test]
fn flush_to_stop_then_write_is_refused() {
    guarded("M1, flush to the stop trigger", flush_to_stop_body);
}

fn flush_to_stop_body() {
    let fs = fresh();
    let (t, ctx) = setup(&fs);
    let o = opts(Background::Inline);
    let db = open_with(&fs, o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));

    let mut model = Model::new();
    let mut b = 0u64;
    while l0(&db) < STOP {
        assert!(
            b < 3 * STOP as u64,
            "{ctx}: L0 never reached the stop trigger: {:?}",
            db.shape()
        );
        let n = l0(&db);
        let pairs = batch(b);
        write_batch(&db, &pairs).unwrap_or_else(|e| {
            panic!("{ctx}: round {b}, L0 {n} below the stop trigger: a write failed: {e}")
        });
        for (i, v) in pairs {
            model.insert(i, v);
        }
        db.flush().unwrap_or_else(|e| {
            panic!("{ctx}: round {b}, L0 {n} below the stop trigger: a flush failed: {e}")
        });
        b += 1;
    }
    assert_eq!(l0(&db), STOP, "{ctx}: L0 after the flushes");
    assert_bad(&db, t.meta.number, 1, &ctx);
    for attempt in 0..2u64 {
        let e = write_batch(&db, &batch(b + attempt)).expect_err(&format!(
            "{ctx}: attempt {attempt}: a write with L0 at the stop trigger, behind an L0 pick \
             that includes the isolated table, must fail (L0 {})",
            l0(&db)
        ));
        assert_refusal(&e, &t, &format!("{ctx}, attempt {attempt}"));
        assert_eq!(l0(&db), STOP, "{ctx}: attempt {attempt}: L0 moved");
    }
    reads_close_reopen(&fs, db, &model, &o, &ctx);
}
