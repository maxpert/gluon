//! **A direction switch charges what it grows.** An iterator's charge is
//! recomputed after every positioning call and after any step in which a
//! source's buffer grew, and a switch must do the same.
//!
//! A switch re-seeks every source (`seek_rev_before` turning back, `seek`
//! turning forward). A source the switch re-seeks onto an entry larger
//! than any it held before grows its buffers there (the entry copied into
//! its cursor and, for a value across pages, the table iterator's value
//! buffer). A value over 64 KiB is not read by a seek, so [`BIG`] is below.
//! The test: right after the switching call returns, the iterator's charge
//! The test: right after the switching call returns, the iterator's charge
//! (observed as `memory_usage().metadata.live`) already includes that growth,
//! as it does right after a positioning call (checked too, as the control).
//!
//! The store: two L0 tables (no compaction: a high trigger), `t1` with
//! `a/000` ..= `a/099` (100-byte values) and `t2` with two keys between
//! them, one with a 60 KiB value ([`BIG`]), placed so that only the
//! switch's re-seek reaches it (the walks before never step `t2` onto it).
//! Deterministic: `Background::Inline`, no threads, no sleeps.
//!
//! Run: `cargo test -p gluon-storage --release --test rev_switch_charge`.

mod bg_util;
mod iter_util;

use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, DbIter, IterOptions};

use iter_util::*;

/// The big value's length: the largest a source copies as it steps.
const BIG: usize = 60 << 10;

fn val(tag: &str, len: usize) -> Vec<u8> {
    let mut v = tag.as_bytes().to_vec();
    v.resize(len, b'.');
    v
}

/// The store: `t1` holds `a/000` ..= `a/099`; `t2` holds `small` (a
/// 10-byte value) and `big` ([`BIG`] bytes). Two L0 tables, both loaded.
fn store(small: &[u8], big: &[u8]) -> (SimFs, Db) {
    let sim = SimFs::new();
    let mut o = pin_opts(Background::Inline);
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 16;
    o.block_cache_bytes = 8 << 20;
    let db = open_on(Arc::new(sim.clone()), &o, "switch charge");
    for i in 0..100u32 {
        db.put(
            format!("a/{i:03}").as_bytes(),
            &val(&format!("t1-{i}"), 100),
        )
        .unwrap();
    }
    db.flush().unwrap();
    db.put(small, &val("small", 10)).unwrap();
    db.put(big, &val("big", BIG)).unwrap();
    db.flush().unwrap();
    let shape = db.shape();
    assert_eq!(
        shape.tables.first().copied(),
        Some(2),
        "test bug: want two L0 tables, the shape is {shape:?}"
    );
    // Load both tables (Full) and warm the cache, so that the walks below
    // change only the iterator's own charge.
    for _ in 0..2 {
        let mut it = db.iter(IterOptions::default()).unwrap();
        assert_eq!(walk_all(&mut it).unwrap().len(), 102);
    }
    (sim, db)
}

fn live(db: &Db) -> i64 {
    db.memory_usage().metadata.live as i64
}

fn at(it: &DbIter<'_>) -> Option<String> {
    it.key().map(|k| String::from_utf8_lossy(k).into_owned())
}

/// Turning forward: `seek_for_prev(a/060)` (`t2` lands on `a/040x`, its
/// small entry), `prev` to `a/059`, then `next`. The switch re-seeks `t2`
/// to its first entry `>= a/059`, `a/070x`, whose value is [`BIG`]; `t2`
/// is not stepped after that seek (the winner is `t1`'s `a/060`).
#[test]
fn a_forward_switch_charges_the_growth_of_a_reseeked_source() {
    let (_sim, db) = store(b"a/040x", b"a/070x");
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_for_prev(b"a/060").unwrap();
    assert_eq!(at(&it).as_deref(), Some("a/060"));
    it.prev().unwrap();
    assert_eq!(at(&it).as_deref(), Some("a/059"));
    let before = live(&db);
    it.next().unwrap();
    assert_eq!(at(&it).as_deref(), Some("a/060"), "the switch");
    let after_switch = live(&db);
    // The control: a positioning call on the same key recharges.
    it.seek(b"a/060").unwrap();
    assert_eq!(at(&it).as_deref(), Some("a/060"));
    let after_seek = live(&db);
    eprintln!(
        "forward switch: charge before {before} B, right after the switch {after_switch} B, \
         after a seek to the same key {after_seek} B"
    );
    assert!(
        after_seek - before >= BIG as i64,
        "test bug: the re-seek onto the {BIG}-byte value grew the charge by only {} B",
        after_seek - before
    );
    assert!(
        after_switch - before >= BIG as i64,
        "the forward switch grew a source by at least {BIG} B (a seek to the same key charges \
         +{} B), but the charge right after it moved by {} B: the switch's growth is uncharged",
        after_seek - before,
        after_switch - before
    );
    drop(it);
    db.close().unwrap();
}

/// Turning back: `seek_to_last` and one `prev` first (the saved key and
/// value reach their size; `t2` stays on `a/070x`, its last entry), then
/// `seek(a/050)` (`t2` lands on `a/070x`), then `prev`. The switch
/// re-seeks `t2` to its last entry `< a/050`, `a/030x`, whose value is
/// [`BIG`]; `t2` is not stepped after that seek (the winner is `t1`'s
/// `a/049`), and the saved value does not change size (100 bytes, as
/// before).
#[test]
fn a_reverse_switch_charges_the_growth_of_a_reseeked_source() {
    let (_sim, db) = store(b"a/070x", b"a/030x");
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_last().unwrap();
    assert_eq!(at(&it).as_deref(), Some("a/099"));
    it.prev().unwrap();
    assert_eq!(at(&it).as_deref(), Some("a/098"));
    it.seek(b"a/050").unwrap();
    assert_eq!(at(&it).as_deref(), Some("a/050"));
    let before = live(&db);
    it.prev().unwrap();
    assert_eq!(at(&it).as_deref(), Some("a/049"), "the switch");
    let after_switch = live(&db);
    // The control: a positioning call on the same key recharges.
    it.seek_for_prev(b"a/049").unwrap();
    assert_eq!(at(&it).as_deref(), Some("a/049"));
    let after_seek = live(&db);
    eprintln!(
        "reverse switch: charge before {before} B, right after the switch {after_switch} B, \
         after a seek_for_prev to the same key {after_seek} B"
    );
    assert!(
        after_seek - before >= BIG as i64,
        "test bug: the re-seek onto the {BIG}-byte value grew the charge by only {} B",
        after_seek - before
    );
    assert!(
        after_switch - before >= BIG as i64,
        "the reverse switch grew a source by at least {BIG} B (a seek_for_prev to the same key \
         charges +{} B), but the charge right after it moved by {} B: the switch's growth is \
         uncharged",
        after_seek - before,
        after_switch - before
    );
    drop(it);
    db.close().unwrap();
}
