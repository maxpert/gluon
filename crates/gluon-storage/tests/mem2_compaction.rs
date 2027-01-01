//! A compaction copies large values from its inputs in steps.
//!
//! Two tests measure its memory:
//!
//! - `a_compaction_of_large_values_stays_in_its_reserve`;
//! - `values_at_the_edges_compact_within_the_reserve`.
//!
//! The others check what copying in steps could break:
//!
//! - `a_damaged_large_value_is_isolated`: a bit flipped in a piece, in an L0 input, in the first L1 input and in the last
//!   one, where the damage is met only after other outputs of the same
//!   compaction are finished. The error names that input table and no other,
//!   the outputs are removed, no `build-` file is left, the store is not
//!   poisoned;
//! - `a_damaged_list_of_lengths_loses_no_value`;
//! - `a_value_with_the_pieces_of_another_is_isolated`;
//! - `inputs_evicted_while_values_are_copied` and `inputs_pinned_by_an_iterator`:
//!   an input whose metadata the table cache let
//!   go, or that an iterator holds, still serves its large values;
//! - `a_whole_level_compaction_keeps_metadata_in_its_share`: many inputs
//!   with one output, a small metadata share and a small `max_open_files`:
//!   an output that held its inputs' tables would pass the share.

mod audit_util;
mod bg_util;
mod isolate_util;
mod mem2_util;
mod repair_util;
mod verify_util;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bg_util::{Ev, HookFs};
use gluon_storage::budget::reserve_terms;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, StdFs};
use gluon_storage::{Db, IterOptions, Options, WriteBatch};
use isolate_util::{
    Recorder, assert_bad, assert_no_stray_tables, assert_writable, bad_numbers, is_corruption,
    names_table,
};
use mem2_util::*;
use repair_util::{CutValue, cut_values};
use verify_util::{PAGE, TableInfo, rot_in, sim_tables};

// ───────────────────────────── memory ─────────────────────────────

/// Three L0 tables of 8 MiB, only large values: one compaction, alone.
#[test]
fn a_compaction_of_large_values_stays_in_its_reserve() {
    let ctx = "compaction of only large values";
    let dir = Scratch::new("compaction");
    let fs = HookFs::new(Arc::new(StdFs));
    let o = opts();
    let db = open(&fs, &dir.db(), &o);
    let mut load = Load::new(1, 60, (100 << 10, 700 << 10));
    load.fill_l0(&db, o.l0_compaction_trigger);
    check_job(&fs, &db, reserve_terms(&o).1, ctx, |db| {
        assert!(db.run_background_once()?, "a compaction was due");
        Ok(())
    });
    assert_eq!(l0(&db), 0, "{ctx}: fixture: L0 was compacted");
    check_gets(&db, &load.model, ctx);
    close(db, ctx);
}

/// Values of [`EDGES`]' lengths, up to 64 MiB: each is copied from its
/// input without being held.
#[test]
fn values_at_the_edges_compact_within_the_reserve() {
    let ctx = "compaction of values at the edges";
    let dir = Scratch::new("edges-compaction");
    let fs = HookFs::new(Arc::new(StdFs));
    let mut o = opts();
    o.l0_compaction_trigger = 16;
    o.l0_stop_trigger = 16;
    let db = open(&fs, &dir.db(), &o);
    let mut m = Model::new();
    for (i, len) in (0..).zip(EDGES) {
        db.put(&key(i), &noise(i, len)).expect("put");
        db.flush().expect("flush");
        m.insert(i, (i, len));
    }
    assert_eq!(l0(&db), EDGES.len(), "{ctx}: fixture: one table each");
    check_job(&fs, &db, reserve_terms(&o).1, ctx, Db::compact);
    assert_eq!(l0(&db), 0, "{ctx}: fixture: L0 was compacted");
    check_gets(&db, &m, ctx);
    let r = db.verify().expect("verify");
    assert!(r.is_clean(), "{ctx}: {:?}", r.problems);
    close(db, ctx);
}

// ───────────────────────────── a damaged value ─────────────────────────────

/// The damage fixture's values: each is cut in 7 pieces.
const LEN: usize = 100_000;
const KEYS: u64 = 40;
/// Written again after the first compaction, so in the L0 table: the L0 table
/// spans L1.
const AGAIN: [u64; 3] = [0, 20, KEYS - 1];

/// L1 holds the first version of every key in several tables, L0 one table
/// with the second version of [`AGAIN`].
fn damage_store() -> SimFs {
    let fs = SimFs::new();
    let db = verify_util::open_rw(&fs);
    let put = |keys: &[u64], round: u64| {
        let mut b = WriteBatch::new();
        for &i in keys {
            b.put(&key(i), &noise(tag(i, round), LEN));
        }
        db.write(&b, true).expect("fixture: write");
        db.flush().expect("fixture: flush");
    };
    put(&(0..KEYS).collect::<Vec<_>>(), 0);
    db.compact().expect("fixture: compact");
    put(&AGAIN, 1);
    db.close().expect("fixture: close");
    fs
}

fn tag(i: u64, round: u64) -> u64 {
    i | round << 32
}

/// The values of `t` in key order, each with its key's number.
fn values(t: &TableInfo) -> Vec<(u64, CutValue)> {
    let of = |v: &CutValue| (0..KEYS).find(|&i| key(i) == v.key).expect("a key");
    let all: Vec<_> = cut_values(t).into_iter().map(|v| (of(&v), v)).collect();
    assert_eq!(
        all.len() as u64,
        t.footer.entries,
        "test bug: {} holds other values than {LEN} B ones",
        t.name
    );
    all
}

/// Flips a bit in a piece of a large value that the compaction keeps in `t`, compacts,
/// and checks that the table is isolated and the job leaves nothing behind.
/// Returns how many outputs were finished (synced) before the job failed.
#[track_caller]
fn damaged(fs: &SimFs, t: &TableInfo) -> u64 {
    // An L1 value written again in L0 is dropped, so it may never be read.
    let (bad, v) = values(t)
        .into_iter()
        .find(|(i, _)| t.level == 0 || !AGAIN.contains(i))
        .expect("test bug: a table with no kept value");
    let middle = v.pieces.start + v.pieces.len() / 2;
    let rot = rot_in(fs, &t.path, middle as u64..middle as u64 + 100);
    let ctx = format!("a piece of key {bad} in {} (L{}), {rot:?}", t.name, t.level);

    let rec = Recorder::over(fs);
    let synced = Arc::new(AtomicU64::new(0));
    let db = rec
        .open(verify_util::opts())
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let s = Arc::clone(&synced);
    rec.fs.set_hook(move |ev| {
        if let Ev::Sync(p) = ev
            && is_build(p)
        {
            s.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    });
    let e = db
        .compact()
        .expect_err(&format!("{ctx}: a compaction over a damaged value"));
    rec.fs.clear_hook();
    assert!(is_corruption(&e), "{ctx}: want Corruption, got {e:?}");
    assert!(
        names_table(&e.to_string(), t.meta.number),
        "{ctx}: the error does not name the table: {e}"
    );
    assert_eq!(
        bad_numbers(&db),
        vec![t.meta.number],
        "{ctx}: exactly the damaged table is isolated"
    );
    assert_bad(&db, t.meta.number, t.level, &ctx);
    assert_eq!(
        build_files(fs, verify_util::dir()),
        Vec::<String>::new(),
        "{ctx}: outputs of the failed job remain"
    );
    assert_no_stray_tables(fs, &ctx);

    // Usable: writes, reads of every other key, a flush, a close, a reopen.
    assert_writable(&db, b"mem2/after", &ctx);
    let check = |db: &Db, ctx: &str| {
        for i in 0..KEYS {
            let got = db.get(&key(i));
            if i == bad {
                assert!(
                    matches!(&got, Err(e) if is_corruption(e)),
                    "{ctx}: the damaged value reads as {:?}",
                    got.map(|v| v.map(|v| v.len()))
                );
                continue;
            }
            let want = noise(tag(i, u64::from(AGAIN.contains(&i))), LEN);
            let got = got.unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
            assert!(got.as_deref() == Some(&want[..]), "{ctx}: key {i}");
        }
    };
    check(&db, &ctx);
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    let db = verify_util::open_rw(fs);
    check(&db, &format!("{ctx}, reopened"));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    synced.load(Ordering::SeqCst)
}

#[test]
fn a_damaged_large_value_is_isolated() {
    let base = damage_store();
    let ts = sim_tables(&base);
    let l1: Vec<&TableInfo> = ts.iter().filter(|t| t.level == 1).collect();
    assert!(l1.len() >= 3, "test bug: {} L1 tables", l1.len());
    let l0 = ts.iter().find(|t| t.level == 0).expect("an L0 table");
    damaged(&base.fork(), l0);
    damaged(&base.fork(), l1[0]);
    let finished = damaged(&base.fork(), l1[l1.len() - 1]);
    assert!(
        finished >= 2,
        "test bug: the last input: {finished} outputs were finished before the damage was \
         found, want 2"
    );
}

/// The lengths of a value's pieces are in its frame and in the table's note. A
/// compaction takes them from the note, so one over a damaged list in the frame keeps
/// every value, and the damage goes with the input.
#[test]
fn a_damaged_list_of_lengths_loses_no_value() {
    let base = damage_store();
    for t in &sim_tables(&base) {
        let fs = base.fork();
        let list = values(t).swap_remove(0).1.list;
        let rot = rot_in(&fs, &t.path, list.start as u64..list.end as u64);
        let ctx = format!("{rot:?}");
        let db = verify_util::open_rw(&fs);
        db.compact()
            .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
        for i in 0..KEYS {
            let want = noise(tag(i, u64::from(AGAIN.contains(&i))), LEN);
            let got = db
                .get(&key(i))
                .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
            assert!(got.as_deref() == Some(&want[..]), "{ctx}: key {i}");
        }
        let r = db.verify().expect("verify");
        assert!(r.is_clean(), "{ctx}: {:?}", r.problems);
        db.close().expect("close");
    }
}

// ───────────────────────────── the pieces of another value ─────────────────────────────

/// Gives value `j` of `t` the bytes of the table's next one behind its first page, or
/// all of them, its frame sealed again: only the checksums of the pieces, which name
/// their key, tell.
#[track_caller]
fn take_another(fs: &SimFs, t: &TableInfo, j: usize, whole: bool) {
    let all = values(t);
    let (to, from) = (&all[j].1, &all[j + 1].1);
    assert_eq!(
        to.pieces.len(),
        from.pieces.len(),
        "test bug: other lengths"
    );
    let mut bytes = t.bytes.clone();
    let page = PAGE as usize;
    let at = t.frames()[j].at;
    let skip = if whole {
        0
    } else {
        (at / page + 1) * page - to.pieces.start
    };
    bytes.copy_within(
        from.pieces.start + skip..from.pieces.end,
        to.pieces.start + skip,
    );
    bytes.copy_within(from.list.clone(), to.list.start);
    verify_util::reseal_frame(&mut bytes, at, t.identity().seed());
    assert!(bytes != t.bytes, "test bug: nothing changed");
    verify_util::rewrite(fs, &t.path, &bytes);
}

/// A value whose bytes are sealed correctly but are those of another: the compaction
/// must not seal them into an output that looks valid and then delete the input.
/// Outcome as for a damaged value.
#[test]
fn a_value_with_the_pieces_of_another_is_isolated() {
    let base = damage_store();
    let ts = sim_tables(&base);
    let l0 = ts.iter().find(|t| t.level == 0).expect("an L0 table");
    let last = ts.iter().rfind(|t| t.level == 1).expect("an L1 table");
    for (t, whole) in [(l0, false), (last, false), (l0, true), (last, true)] {
        let fs = base.fork();
        // The first value is kept by the compaction (L0's is the first it reads, so
        // it is found before any output is begun): L0's is the newest version,
        // and the last L1 table's first key is not written again.
        let bad = values(t)[0].0;
        assert!(
            t.level == 0 || !AGAIN.contains(&bad),
            "test bug: key {bad} is dropped"
        );
        take_another(&fs, t, 0, whole);
        let input = fs.read_all(&t.path).expect("read");
        let ctx = format!(
            "the pieces of another (whole: {whole}) for key {bad} in {} (L{})",
            t.name, t.level
        );

        let hook = HookFs::over(&fs);
        let started = Arc::new(AtomicU64::new(0));
        let db = Db::open(
            Arc::clone(&hook) as Arc<dyn Fs>,
            verify_util::dir(),
            verify_util::opts(),
        )
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        let n = Arc::clone(&started);
        hook.set_hook(move |ev| {
            if let Ev::Append { path, .. } = ev
                && is_build(path)
            {
                n.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        });
        let r = db.compact();
        hook.clear_hook();
        let e = r.expect_err(&format!("{ctx}: the compaction resealed the value"));
        assert!(is_corruption(&e), "{ctx}: want Corruption, got {e:?}");
        assert!(
            names_table(&e.to_string(), t.meta.number),
            "{ctx}: the error does not name the table: {e}"
        );
        assert_eq!(bad_numbers(&db), vec![t.meta.number], "{ctx}: isolated");
        assert_bad(&db, t.meta.number, t.level, &ctx);
        assert!(
            started.load(Ordering::SeqCst) > 0 || t.level == 0,
            "test bug: {ctx}: no output was begun"
        );
        assert_eq!(
            build_files(&fs, verify_util::dir()),
            Vec::<String>::new(),
            "{ctx}: outputs of the failed job remain"
        );
        assert_no_stray_tables(&fs, &ctx);
        assert!(
            fs.read_all(&t.path).expect("read") == input,
            "{ctx}: the input was changed or deleted"
        );
        assert_writable(&db, b"mem2/after", &ctx);
        for i in 0..KEYS {
            let got = db.get(&key(i));
            if i == bad {
                assert!(
                    matches!(&got, Err(e) if is_corruption(e)),
                    "{ctx}: the forged value reads as {:?}",
                    got.map(|v| v.map(|v| v.len()))
                );
                continue;
            }
            let want = noise(tag(i, u64::from(AGAIN.contains(&i))), LEN);
            let got = got.unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
            assert!(got.as_deref() == Some(&want[..]), "{ctx}: key {i}");
        }
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }
}

// ───────────────────────────── the inputs while values are copied ─────────────────────────────

/// L1 in several tables and one L0 table over all of them, `Manual`. The
/// metadata share holds nothing and few files stay open, so no L1 table is
/// pinned in the table cache.
fn reader_store(fs: &Arc<HookFs>) -> (Arc<Db>, Load) {
    let mut o = opts();
    o.memtable_bytes = 4 << 20;
    o.table_bytes = 1 << 20;
    o.l0_compaction_trigger = 8;
    o.metadata_limit = Some(1);
    o.max_open_files = Some(4);
    let db = open(fs, Path::new(bg_util::DIR), &o);
    let mut load = Load::new(2, 40, (70 << 10, 200 << 10));
    load.seal(&db);
    db.flush().expect("flush");
    db.compact().expect("compact");
    load.seal(&db);
    db.flush().expect("flush");
    let s = db.shape();
    assert!(
        s.tables[0] > 0 && s.tables[1] >= 3,
        "test bug: the fixture's shape {s:?}"
    );
    (db, load)
}

/// Empties the table cache before every append to an output, so that the metadata of
/// the inputs that nothing reads is gone. Returns the count of appends that found fewer
/// tables loaded then than the job has inputs.
fn evict_on_appends(fs: &HookFs, db: &Arc<Db>) -> Arc<AtomicU64> {
    let gone = Arc::new(AtomicU64::new(0));
    let (n, w) = (Arc::clone(&gone), Watch::new(db, 0));
    let inputs: usize = db.shape().tables.iter().sum();
    fs.set_hook(move |ev| {
        if let Ev::Append { path, .. } = ev
            && is_build(path)
            && let Some(db) = w.db()
        {
            db.empty_table_cache();
            n.fetch_add(
                u64::from(db.table_charges().len() < inputs),
                Ordering::SeqCst,
            );
        }
        Ok(())
    });
    gone
}

#[test]
fn inputs_evicted_while_values_are_copied() {
    let ctx = "inputs evicted during the copy";
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let (db, load) = reader_store(&fs);
    let evicted = evict_on_appends(&fs, &db);
    let r = db.compact();
    fs.clear_hook();
    r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
    assert!(
        evicted.load(Ordering::SeqCst) > 0,
        "test bug: {ctx}: the tables stayed loaded"
    );
    assert_eq!(l0(&db), 0, "{ctx}: L0 was compacted");
    check_gets(&db, &load.model, ctx);
    let r = db.verify().expect("verify");
    assert!(r.is_clean(), "{ctx}: {:?}", r.problems);
    close(db, ctx);
}

#[test]
fn inputs_pinned_by_an_iterator() {
    let ctx = "inputs an iterator pins";
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let (db, load) = reader_store(&fs);
    let inputs = bg_util::table_files(&sim);
    {
        let mut it = db.iter(IterOptions::default()).expect("iter");
        it.seek_to_first().expect("seek");
        let mut want = load.model.iter();
        let mut step = |it: &mut gluon_storage::DbIter<'_>, n: usize| {
            for (&i, &(tag, len)) in want.by_ref().take(n) {
                assert_eq!(it.key(), Some(&key(i)[..]), "{ctx}: the iterator's key");
                assert!(
                    it.value() == Some(&noise(tag, len)[..]),
                    "{ctx}: the iterator's value of key {i}"
                );
                it.next().unwrap_or_else(|e| panic!("{ctx}: next: {e}"));
            }
        };
        step(&mut it, 3);
        let evicted = evict_on_appends(&fs, &db);
        let r = db.compact();
        fs.clear_hook();
        r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
        assert!(
            evicted.load(Ordering::SeqCst) > 0,
            "test bug: {ctx}: the tables stayed loaded"
        );
        assert_eq!(l0(&db), 0, "{ctx}: L0 was compacted");
        // The inputs are gone from the version and still serve the iterator.
        assert!(
            inputs.iter().all(|p| sim.exists(p)),
            "{ctx}: an input an iterator holds was deleted"
        );
        step(&mut it, usize::MAX);
        assert!(!it.valid(), "{ctx}: the iterator ends with the model");
    }
    // Nothing the compaction took keeps them past the iterator: the next
    // step deletes them.
    db.run_background_once().expect("purge");
    assert!(
        inputs.iter().all(|p| !sim.exists(p)),
        "{ctx}: inputs remain after the iterator is gone"
    );
    check_gets(&db, &load.model, ctx);
    close(db, ctx);
}

// ───────────────────────────── many inputs ─────────────────────────────

/// The metadata the tables would take fully loaded, over the room the share
/// has for them.
const TIGHT: u64 = 4;

#[test]
fn a_whole_level_compaction_keeps_metadata_in_its_share() {
    let ctx = "whole-level compaction";
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let dir = Path::new(bg_util::DIR);
    // L1 in small tables, about three values each.
    let mut o: Options = opts();
    o.background = Background::Inline;
    o.memtable_bytes = 4 << 20;
    o.table_bytes = 256 << 10;
    let mut load = Load::new(3, 200, (70 << 10, 100 << 10));
    let db = open(&fs, dir, &o);
    let fixed = db.memory_usage().metadata.live;
    for _ in 0..200 {
        load.put(&db);
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    let tables = db.shape().tables[1];
    assert!(tables >= 30, "test bug: {ctx}: {tables} L1 tables");
    db.check_table_cache().expect("load every table");
    let wanted = db.memory_usage().metadata_wanted;
    close(db, ctx);

    // All of L1 into L2, in one output that takes values from many inputs.
    o.background = Background::Manual;
    o.table_bytes = 8 << 20;
    o.level_base_bytes = MIB;
    o.level_multiplier = 100;
    o.max_open_files = Some(8);
    o.metadata_limit = Some(fixed + wanted / TIGHT);
    let db = open(&fs, dir, &o);
    let w = Watch::new(&db, 0);
    w.arm(&fs, |_| Ok(()));
    let r = db.compact_all();
    fs.clear_hook();
    r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
    let (p, s) = (w.peaks(), db.shape());
    println!(
        "{ctx}: {tables} inputs, {wanted} B of metadata when all are loaded, share {} B: over \
         by {} B at most",
        fixed + wanted / TIGHT,
        p.metadata_over
    );
    assert!(
        s.tables[1] == 0 && (1..=3).contains(&s.tables[2]),
        "test bug: {ctx}: {s:?}"
    );
    assert!(
        p.metadata_over <= 0,
        "{ctx}: metadata passed its share by {} B: the output holds its inputs' metadata",
        p.metadata_over
    );
    check_gets(&db, &load.model, ctx);
    close(db, ctx);
}
