//! Slice MEM-2, **part B**: a flush refers to the large values of its
//! memtable, the memtable cursor stops at a byte limit, and the WAL record
//! buffer is charged and given back
//! (`the design notes`, design 3 to 6).
//!
//! Part B turns every test here green.
//!
//! The cursor and the WAL buffer are private, so their tests measure the
//! heap; each test takes [`SERIAL`], as the counters are the process's.
//!
//! # Decisions the slice left open
//!
//! - **The cursor's limit** (256 KiB, at least one entry) may be tested
//!   before or after the entry that passes it, and a `Vec` may double: the
//!   buffer is allowed `2 × (256 KiB + one value)`.
//! - **The share** that the WAL buffer is charged to is not named: the test
//!   reads the sum of all of them.

mod bg_util;
mod mem2_util;

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bg_util::{Ev, HookFs, is_log};
use gluon_storage::Db;
use gluon_storage::budget::reserve_terms;
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{SimFs, StdFs};
use gluon_storage::key::Kind;
use gluon_storage::memtable::Memtable;
use mem2_util::*;

#[global_allocator]
static HEAP: heap::Counting = heap::Counting;

static SERIAL: Mutex<()> = Mutex::new(());

// ───────────────────────────── a flush's memory ─────────────────────────────

/// One memtable of 8 MiB, only large values: one flush, alone.
#[test]
fn a_flush_of_large_values_stays_in_its_reserve() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let ctx = "flush of only large values";
    let dir = Scratch::new("flush");
    let fs = HookFs::new(Arc::new(StdFs));
    let o = opts();
    let db = open(&fs, &dir.db(), &o);
    let mut load = Load::new(4, 60, (100 << 10, 700 << 10));
    load.seal(&db);
    check_job(&fs, &db, reserve_terms(&o).0, ctx, |db| {
        assert!(db.run_background_once()?, "a flush was due");
        Ok(())
    });
    assert_eq!(l0(&db), 1, "{ctx}: fixture: one table");
    check_gets(&db, &load.model, ctx);
    close(db, ctx);
}

/// Values of [`EDGES`]' lengths, up to 64 MiB, a flush each.
#[test]
fn values_at_the_edges_flush_within_the_reserve() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = Scratch::new("edges-flush");
    let fs = HookFs::new(Arc::new(StdFs));
    let mut o = opts();
    o.l0_compaction_trigger = 16;
    o.l0_stop_trigger = 16;
    let db = open(&fs, &dir.db(), &o);
    let mut m = Model::new();
    for (i, len) in (0..).zip(EDGES) {
        let ctx = format!("flush of a value of {len} B");
        db.put(&key(i), &noise(i, len)).expect("put");
        m.insert(i, (i, len));
        check_job(&fs, &db, reserve_terms(&o).0, &ctx, Db::flush);
    }
    check_gets(&db, &m, "values at the edges, flushed");
    let r = db.verify().expect("verify");
    assert!(r.is_clean(), "{:?}", r.problems);
    close(db, "values at the edges");
}

/// Run values of 40 KiB and a value of 2 MiB at every 40th key, value runs
/// and no codec: `finish` holds the last groups' pages, then the copy
/// buffer, never both.
#[test]
fn a_flush_of_run_and_large_values_stays_in_its_reserve() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let ctx = "flush of run and large values";
    let dir = Scratch::new("runs-flush");
    let fs = HookFs::new(Arc::new(StdFs));
    let mut o = opts();
    o.value_layout = ValueLayout::Runs;
    let db = open(&fs, &dir.db(), &o);
    let mut m = Model::new();
    for i in 0.. {
        if db.shape().imms > 0 {
            break;
        }
        let len = if i % 40 == 0 { 2 << 20 } else { 40 << 10 };
        db.put(&key(i), &noise(i, len)).expect("put");
        m.insert(i, (i, len));
    }
    let term = reserve_terms(&o).0;
    println!("{ctx}: {} values, a term of {term} B", m.len());
    check_job(&fs, &db, term, ctx, |db| {
        assert!(db.run_background_once()?, "a flush was due");
        Ok(())
    });
    assert_eq!(l0(&db), 1, "{ctx}: fixture: one table");
    check_gets(&db, &m, ctx);
    close(db, ctx);
}

// ───────────────────────────── the cursor ─────────────────────────────

/// Two full refills by count (64 entries) of 200 KiB each, then an entry of
/// 1 MiB: the cursor holds about 256 KiB of them, and always at least one.
#[test]
fn the_memtable_cursor_stops_at_its_byte_limit() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    const LIMIT: usize = 256 << 10;
    const LONGEST: usize = 1 << 20;
    // The buffer, the caller's copy of one value, and the slots and keys.
    const ALLOWED: usize = 2 * (LIMIT + LONGEST) + LONGEST + (64 << 10);
    let m = Memtable::new();
    let len = |i: u64| if i == 128 { LONGEST } else { 200 << 10 };
    for i in 0..=128 {
        m.insert(&key(i), i + 1, Kind::Value, &noise(i, len(i)));
    }
    let base = heap::live();
    heap::reset_peak();
    let mut it = m.iter();
    for i in 0..=128 {
        let (k, seq, _, v) = it.next().unwrap_or_else(|| panic!("entry {i} is missing"));
        assert_eq!((k, seq, v.len()), (key(i), i + 1, len(i)), "entry {i}");
    }
    assert!(it.next().is_none(), "the cursor ends with the memtable");
    let held = heap::peak() - base;
    println!("the cursor held at most {held} B, {ALLOWED} B allowed");
    assert!(
        held <= ALLOWED as i64,
        "the cursor held {held} B, above {ALLOWED} B: it copies entries past its limit of \
         {LIMIT} B"
    );
}

// ───────────────────────────── the WAL record buffer ─────────────────────────────

/// While a record is handed to the log, the ledger counts the buffer that
/// holds it; after the write only the memtable's own charge is left.
#[test]
fn the_wal_record_buffer_is_charged_while_in_use() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let fs = HookFs::over(&SimFs::new());
    let mut o = opts();
    o.memtable_bytes = 32 << 20;
    let db = open(&fs, Path::new(bg_util::DIR), &o);
    let mut missing = Vec::new();
    for (i, len) in [(0, 600 << 10), (1, 4 << 20)] {
        let before = charged(&db.memory_usage());
        let w = Watch::new(&db, 0);
        let during = Arc::new(AtomicU64::new(0));
        let d = Arc::clone(&during);
        fs.set_hook(move |ev| {
            if let Ev::Append { path, len: n } = ev
                && is_log(path)
                && *n >= len
                && let Some(db) = w.db()
            {
                d.fetch_max(charged(&db.memory_usage()), Ordering::SeqCst);
            }
            Ok(())
        });
        db.put(&key(i), &noise(i, len)).expect("put");
        fs.clear_hook();
        let during = during.load(Ordering::SeqCst);
        assert!(during > 0, "fixture: no log append of {len} B");
        println!("record of {len} B: {before} B charged before, {during} B at its log append");
        if during < before + len as u64 {
            missing.push((len, before, during));
        }
        let after = charged(&db.memory_usage());
        assert!(
            after <= before + (len + 4096) as u64,
            "record of {len} B: {after} B charged after the write, {before} B before: more than \
             the memtable's own"
        );
    }
    assert!(
        missing.is_empty(),
        "the record buffer is not charged while it is in use: (record, charged before, charged \
         at the append) {missing:?}"
    );
    close(db, "the WAL record buffer");
}

/// A record over 1 MiB leaves no buffer of its size behind.
#[test]
fn the_wal_record_buffer_is_freed_after_a_large_record() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    const LEN: usize = 8 << 20;
    let ctx = "a record of 8 MiB";
    let dir = Scratch::new("wal");
    let fs = HookFs::new(Arc::new(StdFs));
    let db = open(&fs, &dir.db(), &opts());
    // A first round, so that what a store allocates once is not counted.
    db.put(&key(0), &noise(0, SEGMENT + 1)).expect("put");
    db.flush().expect("flush");
    let base = heap::live();
    db.put(&key(1), &noise(1, LEN)).expect("put");
    db.flush().expect("flush");
    let kept = heap::live() - base;
    println!("{ctx}: {kept} B more on the heap once it is flushed");
    assert!(
        kept <= MIB as i64 + (256 << 10),
        "{ctx}: {kept} B stay on the heap after its memtable is flushed: the log keeps the \
         record's buffer"
    );
    close(db, ctx);
}
