//! The scenarios the canaries (`tests/iter_canary.rs`) name. Each also runs
//! as an ordinary test in `iter_api`, `iter_pins` or `iter_crash`.
//!
//! | Canary | Scenario |
//! |---|---|
//! | `IterIgnoresSnapshot` | [`snapshot_iterator_sees_old_values`] |
//! | `IterTombstoneAdvances` | [`tombstones_are_hidden`] |
//! | `IterUpperInclusive` | [`upper_bound_is_exclusive`] |
//! | `PurgeIgnoresWeak` | [`purge_keeps_inputs_a_live_holder_pins`] |
//! | `DeferBeforeEditSynced` | [`every_cut_point_of_a_deferred_purge`] |
//! | `RetireSkipped` | [`writer_never_waits_on_a_held_memtable`] |
//! | `RetireKeepsMemtableCharge` | [`flush_moves_the_held_memtable_charge`] |

use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, IterOptions, Options, WriteBatch};

use super::*;

/// A fresh `Inline` store on `SimFs` for the fixed cases.
fn inline_store() -> (SimFs, Db) {
    let sim = SimFs::new();
    let db = open_on(
        Arc::new(sim.clone()),
        &pin_opts(Background::Inline),
        "inline store",
    );
    (sim, db)
}

fn m_of(v: &[(&[u8], &[u8])]) -> Pairs {
    v.iter().map(|(k, v)| (k.to_vec(), v.to_vec())).collect()
}

// ---------------------------------------------------------------------------
// Resolution

/// An iterator at a snapshot sees the values as of the snapshot, neither
/// later writes nor later deletes, from the memtable and from tables; an
/// iterator at the latest seq sees the newest.
pub fn snapshot_iterator_sees_old_values() {
    let (_sim, db) = inline_store();
    db.put(b"a", b"a1").unwrap();
    db.put(b"c", b"c1").unwrap();
    let snap = db.snapshot();
    db.put(b"a", b"a2").unwrap();
    db.put(b"b", b"b2").unwrap();
    db.delete(b"c").unwrap();
    let old = m_of(&[(b"a", b"a1"), (b"c", b"c1")]);
    let new = m_of(&[(b"a", b"a2"), (b"b", b"b2")]);
    for stage in ["memtable", "flushed", "compacted"] {
        match stage {
            "flushed" => db.flush().unwrap(),
            "compacted" => db.compact_all().unwrap(),
            _ => {}
        }
        let got = walk(&db, IterOptions::default().snapshot(&snap))
            .unwrap_or_else(|e| panic!("{stage}: snapshot walk: {e}"));
        assert_pairs(
            &got,
            &old,
            &format!("{stage}: the iterator at the snapshot"),
        );
        let got = walk(&db, IterOptions::default())
            .unwrap_or_else(|e| panic!("{stage}: latest walk: {e}"));
        assert_pairs(
            &got,
            &new,
            &format!("{stage}: the iterator at the latest seq"),
        );
        // A seek lands on the version the snapshot sees too.
        let mut it = db.iter(IterOptions::default().snapshot(&snap)).unwrap();
        it.seek(b"a").unwrap();
        assert_eq!(
            it.value(),
            Some(&b"a1"[..]),
            "{stage}: seek(a) at the snapshot"
        );
        it.seek(b"b").unwrap();
        assert_eq!(
            it.key(),
            Some(&b"c"[..]),
            "{stage}: b is after the snapshot"
        );
    }
    drop(snap);
    db.close().unwrap();
}

/// A visible tombstone hides every older version of its key, in the same
/// source and in older ones; a key deleted and rewritten shows the
/// rewrite.
pub fn tombstones_are_hidden() {
    let (_sim, db) = inline_store();
    db.put(b"k1", b"old").unwrap();
    db.put(b"k2", b"old").unwrap();
    db.put(b"k3", b"old").unwrap();
    db.flush().unwrap();
    // Over a table: the tombstone in the memtable, the value in L0.
    db.delete(b"k1").unwrap();
    // In one memtable: value, then tombstone.
    db.put(b"k4", b"old").unwrap();
    db.delete(b"k4").unwrap();
    // Deleted, then rewritten.
    db.delete(b"k2").unwrap();
    db.put(b"k2", b"new").unwrap();
    let want = m_of(&[(b"k2", b"new"), (b"k3", b"old")]);
    let got = walk(&db, IterOptions::default()).unwrap();
    assert_pairs(&got, &want, "memtable tombstones over L0");
    // In one table, with a snapshot keeping both versions.
    let snap = db.snapshot();
    db.flush().unwrap();
    let got = walk(&db, IterOptions::default()).unwrap();
    assert_pairs(&got, &want, "tombstones in L0 over L0");
    db.compact_all().unwrap();
    let got = walk(&db, IterOptions::default()).unwrap();
    assert_pairs(
        &got,
        &want,
        "tombstones kept by a snapshot, after compact_all",
    );
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek(b"k1").unwrap();
    assert_eq!(it.key(), Some(&b"k2"[..]), "seek(k1) skips the deleted key");
    it.seek(b"k4").unwrap();
    assert!(!it.valid(), "seek(k4): deleted, and nothing after it");
    drop(it);
    drop(snap);
    db.close().unwrap();
}

/// `upper_bound` is exclusive: a key equal to it is never returned, by a
/// walk or by a seek.
pub fn upper_bound_is_exclusive() {
    let (_sim, db) = inline_store();
    for k in [&b"a"[..], b"b", b"c", b"d"] {
        db.put(k, k).unwrap();
    }
    for stage in ["memtable", "flushed"] {
        if stage == "flushed" {
            db.flush().unwrap();
        }
        let got = walk(&db, IterOptions::default().upper_bound(b"c")).unwrap();
        assert_pairs(
            &got,
            &m_of(&[(b"a", b"a"), (b"b", b"b")]),
            &format!("{stage}: upper c"),
        );
        let got = walk(
            &db,
            IterOptions::default().lower_bound(b"b").upper_bound(b"c"),
        )
        .unwrap();
        assert_pairs(&got, &m_of(&[(b"b", b"b")]), &format!("{stage}: [b, c)"));
        let mut it = db.iter(IterOptions::default().upper_bound(b"c")).unwrap();
        it.seek(b"c").unwrap();
        assert!(!it.valid(), "{stage}: seek to the upper bound itself");
        it.seek(b"b").unwrap();
        assert_eq!(it.key(), Some(&b"b"[..]));
        it.next().unwrap();
        assert!(!it.valid(), "{stage}: next onto the upper bound");
        assert_eq!(it.key(), None);
    }
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Long-lived read pins

/// The purge deletes only inputs whose handles are all gone. A holder pins
/// round 0's table; a background step (a purge) runs while it lives and must
/// leave the inputs on disk, and the holder (an iterator) still reads its
/// creation-time data; once it drops, the next step deletes them.
pub fn purge_keeps_inputs_a_live_holder_pins(mode: Background, kind: PinKind) {
    let ctx = format!("purge keeps held inputs ({mode:?}, {kind:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let db = open_on(Arc::new(sim.clone()), &pin_opts(mode), &ctx);
        let mut m = Model::new();
        // The holder was taken right after round 0: it sees all of round
        // 0's pairs, not just the ones round 1 left untouched.
        let (mut holder, inputs, at_creation) = deferred_at(&db, &sim, kind, &mut m, &ctx);
        db.run_background_once()
            .unwrap_or_else(|e| panic!("{ctx}: a background step while held: {e}"));
        assert_on_disk(&sim, &inputs, &format!("{ctx}: after a step while held"));
        if let Some(it) = holder.iter() {
            let got = walk_all(it).unwrap_or_else(|e| {
                panic!("{ctx}: the holder reads its pinned tables after a purge: {e}")
            });
            assert_pairs(
                &got,
                &pairs(&at_creation),
                &format!("{ctx}: the holder's walk"),
            );
        }
        drop(holder);
        db.run_background_once()
            .unwrap_or_else(|e| panic!("{ctx}: the step after the drop: {e}"));
        if mode == Background::Threads {
            assert!(
                wait_until(HANG, || table_numbers(&sim)
                    .is_disjoint(&inputs.iter().copied().collect())),
                "{ctx}: inputs never deleted after the drop"
            );
        }
        assert_gone(&sim, &inputs, &format!("{ctx}: after the drop and a step"));
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert_pairs(&got, &pairs(&m), &format!("{ctx}: data"));
        db.close().unwrap();
    })
}

/// The cut-point sweep of a deferred purge (its `remove`s, its `sync_dir`s
/// and the manifest roll included): `Manual`, every write synced. The script,
/// on a store created first: round 0 flushed, a holder of `kind`, round 1
/// flushed in two tables (the compaction after the second defers), the holder dropped, a background step
/// (the purge), round 2 flushed, close. Dry-run once to count its mutating
/// operations; then for every cut point power is cut there, the image is
/// taken (after a power loss and after a process crash), and the reopened
/// store must hold every acknowledged write, name only tables that exist, and
/// keep no table a durable `RemoveTable` edit dropped (in the store or in
/// `lost/`).
pub fn every_cut_point_of_a_deferred_purge(kind: PinKind) {
    let ctx = format!("cut-point sweep ({kind:?})");
    within_for(&ctx.clone(), 6 * HANG, move || {
        let mut o = pin_opts(Background::Manual);
        o.sync_writes = true;
        o.l0_compaction_trigger = 3;
        let fresh = || {
            let sim = SimFs::new();
            drop(open_on(Arc::new(sim.clone()), &o, "create the store"));
            let base = sim.mutating_ops();
            (sim, base)
        };
        let total = {
            let (sim, base) = fresh();
            let mut acked = Model::new();
            purge_script(&sim, &o, kind, &mut acked, &mut None)
                .unwrap_or_else(|e| panic!("{ctx}: dry run: {e}"));
            sim.mutating_ops() - base
        };
        assert!(total > 50, "{ctx}: test bug: {total} mutating ops");
        // Both kinds at every cut: a fault may show in one of them only.
        let kinds = [CrashKind::PowerLoss, CrashKind::Process];
        for (cut, crash) in (0..total).flat_map(|c| kinds.map(|k| (c, k))) {
            let (sim, _) = fresh();
            let mut acked = Model::new();
            let mut pending = None;
            sim.cut_power_after(cut);
            let _ = purge_script(&sim, &o, kind, &mut acked, &mut pending);
            let mut rng = SimRng::new(cut);
            let img = sim.crash(crash, &mut rng);
            check_image(
                &img,
                &o,
                &acked,
                pending.as_ref(),
                &format!("{ctx}: cut after {cut} of {total} ops ({crash:?})"),
            );
        }
    })
}

type Pending = Option<(Vec<u8>, Vec<u8>)>;

/// One synced put of round `r`, key `i`: `pending` while in flight,
/// `acked` once acknowledged.
fn script_put(
    db: &Db,
    acked: &mut Model,
    pending: &mut Pending,
    r: u32,
    i: u32,
) -> gluon_storage::Result<()> {
    let k = format!("key{i:04}").into_bytes();
    let v = format!("r{r}-{i}-").repeat(4).into_bytes();
    *pending = Some((k.clone(), v.clone()));
    let mut b = WriteBatch::new();
    b.put(&k, &v);
    db.write(&b, true)?;
    acked.insert(k, v);
    *pending = None;
    Ok(())
}

/// The script of [`every_cut_point_of_a_deferred_purge`]: stops at the
/// first error (the cut).
fn purge_script(
    sim: &SimFs,
    o: &Options,
    kind: PinKind,
    acked: &mut Model,
    pending: &mut Pending,
) -> gluon_storage::Result<()> {
    let db = Db::open(Arc::new(sim.clone()), Path::new(DIR), o.clone())?;
    for i in 0..30 {
        script_put(&db, acked, pending, 0, i)?;
    }
    db.flush()?;
    let holder = match kind {
        PinKind::Version => Holder::Version(db.pin_version()),
        PinKind::Iter => {
            let mut it = db.iter(IterOptions::default())?;
            it.seek_to_first()?;
            Holder::Iter(Box::new(it))
        }
    };
    // Two tables: the holder keeps the first one too, since its memtable was handed over to
    // that table. Nobody holds the second, so a purge that comes too early deletes it.
    for part in [15..30, 30..45] {
        for i in part {
            script_put(&db, acked, pending, 1, i)?;
        }
        db.flush()?;
    }
    drop(holder);
    db.run_background_once()?;
    for i in 40..60 {
        script_put(&db, acked, pending, 2, i)?;
    }
    db.flush()?;
    db.close()
}

/// The reopened image holds every acknowledged write (and at most the one
/// in flight besides), names only tables that exist, keeps in the store
/// directory exactly the tables its manifest names, and keeps nowhere
/// (store or `lost/`) a table that the image's manifest proved dead.
pub fn check_image(
    img: &SimFs,
    o: &Options,
    acked: &Model,
    pending: Option<&(Vec<u8>, Vec<u8>)>,
    ctx: &str,
) {
    let fs: Arc<dyn Fs> = Arc::new(img.clone());
    let dead: BTreeSet<u64> = gluon_storage::manifest::recover_with_removed(&fs, Path::new(DIR))
        .map(|(_, removed)| removed)
        .unwrap_or_default();
    let mut o = o.clone();
    o.background = Background::Inline;
    let db = Db::open(Arc::clone(&fs), Path::new(DIR), o)
        .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("{ctx}: a table the manifest names is missing: {e}"));
    let named = manifest_numbers(&fs).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    let on_disk = table_numbers(&*fs);
    assert_eq!(
        on_disk, named,
        "{ctx}: table files in the store after the open differ from the manifest's"
    );
    for n in &dead {
        let name = format!("{n:016x}.gtb");
        assert!(
            !on_disk.contains(n) && !db.lost_files().iter().any(|l| l.starts_with(&name)),
            "{ctx}: table {name}, dropped by a durable edit, is still on disk after the open \
             (lost/: {:?})",
            db.lost_files()
        );
    }
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let mut want = acked.clone();
    if let Some((k, v)) = pending
        && got.iter().any(|(gk, gv)| gk == k && gv == v)
    {
        want.insert(k.clone(), v.clone());
    }
    assert_pairs(
        &got,
        &pairs(&want),
        &format!("{ctx}: data after the reopen"),
    );
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

/// A writer never waits on a memtable a holder pins. `max_imms` 1 and a 256
/// KiB memtable (a 512 KiB share): a holder pins a memtable of about 440 KB;
/// the next batches seal and flush it. If its charge stayed in the memtables
/// share while the holder lives, the next batch would wait for room that only
/// the holder's drop frees: a deadlock on the holder's own thread (`Inline`),
/// or a wait that never ends (`Threads`). So every write must complete, the
/// memtables share stays within its limit, and an iterator still reads its
/// creation-time data.
pub fn writer_never_waits_on_a_held_memtable(mode: Background, kind: PinKind) {
    let ctx = format!("writer never waits on a held memtable ({mode:?}, {kind:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let mut o = pin_opts(mode);
        o.memtable_bytes = 256 << 10;
        o.max_imms = 1;
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        let mut m = Model::new();
        let batch = |m: &mut Model, tag: &str, n: u32| {
            let mut b = WriteBatch::new();
            for i in 0..n {
                let k = format!("{tag}{i:04}").into_bytes();
                let v = value(&format!("{tag}{i}"), 4096);
                b.put(&k, &v);
                m.insert(k, v);
            }
            b
        };
        for i in 0..60 {
            let k = format!("a{i:04}").into_bytes();
            let v = value(&format!("a{i}"), 4096);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        let b = batch(&mut m, "b", 45);
        db.write(&b, false).unwrap();
        assert_eq!(db.shape().imms, 0, "{ctx}: fixture: nothing sealed yet");
        let held = db.memory_usage().memtables.live;
        assert!(
            held > 400_000,
            "{ctx}: fixture: the held memtable is {held} B"
        );
        let at_creation = m.clone();
        let mut holder = hold(&db, kind, &ctx);
        for r in 0..5 {
            relieve(&db, mode, &ctx);
            let b = batch(&mut m, &format!("c{r}-"), 45);
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{ctx}: batch {r}: {e}"));
        }
        relieve(&db, mode, &ctx);
        let u = db.memory_usage();
        assert!(
            u.memtables.live <= u.memtables.limit,
            "{ctx}: the memtables share is over its limit while a holder pins a flushed \
             memtable: {u:?}"
        );
        if let Some(it) = holder.iter() {
            let got = walk_all(it).unwrap_or_else(|e| panic!("{ctx}: walk: {e}"));
            assert_pairs(
                &got,
                &pairs(&at_creation),
                &format!("{ctx}: the holder's walk"),
            );
        }
        drop(holder);
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert_pairs(&got, &pairs(&m), &format!("{ctx}: data"));
        db.close().unwrap();
    })
}

/// A flush moves the held memtable's charge from the memtables counter to the
/// reader-held charge (the metadata share), or, if the holder is an iterator,
/// which the flush hands the table instead, frees it. With `M` the memtable's
/// charge (0 from the flush on for an iterator), `B` the holder's own charge and `T` the flushed table's metadata:
///
/// - after the flush, `memtables.live` dropped by `M` (to 0);
/// - `metadata.live` rose by `M + T`, so the ledger's sum
///   (`memtables + metadata`) rose by `T` alone: nothing is charged twice
///   or lost;
/// - once the holder drops, `metadata.live` is the baseline plus `T`.
pub fn flush_moves_the_held_memtable_charge(mode: Background, kind: PinKind) {
    let ctx = format!("flush moves the held memtable charge ({mode:?}, {kind:?})");
    within(&ctx.clone(), move || {
        let sim = SimFs::new();
        let mut o = pin_opts(mode);
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        let db = open_on(Arc::new(sim.clone()), &o, &ctx);
        for i in 0..100 {
            let k = format!("key{i:04}").into_bytes();
            db.put(&k, &value(&format!("v{i}"), 300)).unwrap();
        }
        let u0 = db.memory_usage();
        let mem = u0.memtables.live;
        assert!(mem > 30_000, "{ctx}: fixture: memtable charge {mem}");
        let holder = hold(&db, kind, &ctx);
        let u1 = db.memory_usage();
        assert_eq!(
            u1.memtables.live, mem,
            "{ctx}: taking a holder moves no memtable charge"
        );
        assert!(
            u1.metadata.live >= u0.metadata.live,
            "{ctx}: a holder released metadata: {u0:?} -> {u1:?}"
        );
        let own = u1.metadata.live - u0.metadata.live;
        let kept = match kind {
            PinKind::Version => mem,
            PinKind::Iter => 0,
        };
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        // (`Threads`: a memtable nobody holds goes as the flush worker returns.)
        if kind == PinKind::Iter {
            wait_until(HANG, || db.memory_usage().memtables.live == 0);
        }
        let u2 = db.memory_usage();
        assert_eq!(
            u2.memtables.live, 0,
            "{ctx}: after the flush the memtables counter still holds the flushed memtable \
             a holder pins (before {mem} B): {u2:?}"
        );
        drop(holder);
        // The drop releases the holder's own charge and the retired
        // memtable's. (`Threads`: the flush worker may still hold its
        // `Arc` of the memtable for a moment.)
        let released = own + kept;
        let want = u2.metadata.live.checked_sub(released).unwrap_or_else(|| {
            panic!(
                "{ctx}: the reader-held charge after the flush ({} B of metadata) does not \
                 hold the retired memtable ({kept} B) and the holder's buffers ({own} B): \
                 before {u1:?}, after {u2:?}",
                u2.metadata.live
            )
        });
        assert!(
            wait_until(HANG, || db.memory_usage().metadata.live == want),
            "{ctx}: after the drop, metadata.live is {} B, want {want} B (the flush's \
             {} B minus the memtable's {kept} B and the holder's {own} B)",
            db.memory_usage().metadata.live,
            u2.metadata.live
        );
        let table = want.checked_sub(u0.metadata.live).unwrap_or_else(|| {
            panic!("{ctx}: metadata fell below its baseline after the drop: {u0:?}")
        });
        assert_eq!(
            u2.memtables.live + u2.metadata.live + (mem - kept),
            u1.memtables.live + u1.metadata.live + table,
            "{ctx}: the ledger's sum changed across the flush by more than the new table's \
             metadata ({table} B): {u1:?} -> {u2:?}"
        );
        assert_eq!(db.memory_usage().memtables.live, 0, "{ctx}");
        db.close().unwrap();
    })
}
