//! Slice 060 §4.1 cases (`tests/seq0_compaction.rs` runs them; the
//! canaries of §4.5 run some of them in `tests/seq0_canary.rs`). Each case
//! runs its store on the calling thread (`Background::Inline`).

use std::collections::BTreeSet;
use std::path::Path;

use gluon_storage::entry_cache::State;
use gluon_storage::manifest::ManifestWriter;
use gluon_storage::repair::{RepairOptions, repair};

use super::*;

/// Edge keys mixed into the random ops: `FF` bytes of 1, 2, 16 and 1,024
/// bytes (the longest key), and a key of one zero byte.
pub fn edge_keys() -> Vec<Vec<u8>> {
    vec![
        vec![0x00],
        vec![0xFF],
        vec![0xFF; 2],
        vec![0xFF; 16],
        vec![0xFF; 1024],
    ]
}

fn put_edges(s: &mut Store, tag: u64) {
    for (i, k) in edge_keys().iter().enumerate() {
        let v = val(k, tag + i as u64, 1 + 40 * i);
        s.put(k, &v);
    }
}

/// The bottom after a compaction at `oldest` of everything `s` holds:
/// equal to [`expected_bottom`] with zeroing, R2's seq bounds, and the
/// `NO_VEND` layout of its empty-heap pages.
#[track_caller]
pub fn check_bottom(s: &Store, oldest: Seq, ctx: &str) {
    let ts = s.bottom();
    assert!(
        s.tables().iter().all(|t| t.level == ts[0].level),
        "{ctx}: data left above the bottom"
    );
    let want = expected_bottom(&s.m, oldest, true);
    assert_bottom(&all_entries(&ts), &want, ctx);
    assert_seq_bounds(&ts, &want, ctx);
}

/// 4.1.1: no snapshot, `compact_all`. Every bottom entry has seq 0, every
/// key page `seq_w` 0, `seq_off` 0, `seq_base` = `seq_max` = 0; the reads
/// and `verify()` equal the model.
pub fn no_snapshot_compact_all(seed: u64) {
    let ctx = format!("4.1.1 seed {seed}");
    let mut s = Store::new(opts(true), &ctx);
    let mut rng = SimRng::new(0x060_0411 ^ seed);
    put_edges(&mut s, 1);
    for round in 0..3 {
        random_ops(&mut s, &mut rng, 150, 120);
        if round < 2 {
            s.flush();
        }
    }
    put_edges(&mut s, 100);
    s.compact_all();
    let oldest = s.m.last;
    let ts = s.bottom();
    assert_all_zero(&ts, &ctx);
    check_bottom(&s, oldest, &ctx);
    assert_no_vend(&ts, true, &ctx);
    s.check_reads(&[], &[key(9_999), vec![0xFF; 3]], "after compact_all");
    // Reopened, the zeroed store reads the same.
    let mut s = s;
    s.reopen();
    s.check_reads(&[], &[], "after reopen");
}

/// 4.1.2: one snapshot held at `S` while overwriting and compacting.
/// Versions above `S` keep their seqs; the newest at or below `S` of each
/// key is 0. Then the snapshot released, a marker put and `compact_all`
/// (049e's marker): every entry is 0.
pub fn one_snapshot_held() {
    let ctx = "4.1.2";
    let mut s = Store::new(opts(true), ctx);
    let mut rng = SimRng::new(0x060_0412);
    random_ops(&mut s, &mut rng, 200, 80);
    s.flush();
    random_ops(&mut s, &mut rng, 100, 80);
    let snap = s.db().snapshot();
    let at = snap.seq();
    random_ops(&mut s, &mut rng, 150, 80);
    s.flush();
    s.compact_all();
    s.check_reads(&[&snap], &[], "S held, after the first compact_all");
    random_ops(&mut s, &mut rng, 150, 80);
    s.compact_all();
    s.check_reads(&[&snap], &[], "S held, after the second compact_all");
    // Some version above S survives, and some key's version at or below S
    // is zeroed under a held newer one.
    let want = expected_bottom(&s.m, at, true);
    assert!(want.iter().any(|e| e.1 > at), "test bug: nothing above S");
    assert!(
        want.windows(2)
            .any(|w| w[0].0 == w[1].0 && w[0].2 > at && w[1].2 <= at),
        "test bug: no zeroed version under a held one"
    );
    check_bottom(&s, at, &format!("{ctx}: S = {at}"));
    drop(snap);
    s.put(b"marker", b"m");
    s.compact_all();
    let ts = s.bottom();
    assert_all_zero(&ts, &format!("{ctx}: released, marker, compact_all"));
    check_bottom(&s, s.m.last, &format!("{ctx}: released"));
    s.check_reads(&[], &[], "released");
}

/// 4.1.3: not the bottom. With L2 holding a table, a compaction into L1
/// zeroes nothing; the bottom (L2) was zeroed by the `compact_all` that
/// filled it.
pub fn not_the_bottom() {
    let ctx = "4.1.3";
    let mut o = opts(true);
    o.level_base_bytes = 64 << 10;
    o.table_bytes = 32 << 10;
    let mut s = Store::new(o, ctx);
    for i in 0..400u64 {
        let k = key(i);
        s.put(&k, &val(&k, i, 400));
    }
    s.compact_all();
    let shape = s.db().shape();
    assert!(
        shape.tables.len() >= 3 && shape.tables[1] == 0 && shape.tables[2] > 0,
        "test bug: the data is not in L2 alone: {:?}",
        shape.tables
    );
    // L1 gets a table, then an L0 table overlapping it is merged into it:
    // a real merge into L1 with L2 below.
    for i in (0..400u64).step_by(9) {
        let k = key(i);
        s.put(&k, &val(&k, 10_000 + i, 30));
    }
    s.flush();
    s.compact();
    for i in (0..400u64).step_by(9) {
        let k = key(i);
        s.put(&k, &val(&k, 20_000 + i, 30));
    }
    s.flush();
    s.compact();
    let shape = s.db().shape();
    assert!(
        shape.tables[0] == 0 && shape.tables[1] > 0 && shape.tables[2] > 0,
        "test bug: want L1 and L2 tables, L0 empty: {:?}",
        shape.tables
    );
    let ts = s.tables();
    let l1: Vec<StoredTable> = ts.iter().filter(|t| t.level == 1).cloned().collect();
    let l2: Vec<StoredTable> = ts.iter().filter(|t| t.level == 2).cloned().collect();
    assert_none_zero(&l1, &format!("{ctx}: L1 (not the bottom)"));
    // L1 still holds versions at or below its compaction's oldest: they
    // could have been zeroed had it been the bottom.
    assert!(
        l1.iter().any(|t| t.entries.iter().any(|e| e.2.is_some())),
        "test bug: L1 holds no value"
    );
    assert_all_zero(&l2, &format!("{ctx}: L2 (the bottom)"));
    s.check_reads(&[], &[], "L1 over L2");
}

/// 4.1.4: a flush never zeroes, even when L0 is the only level. (Its
/// empty-heap pages are `NO_VEND`: lean applies to every key page.)
pub fn flush_never_zeroes() {
    let ctx = "4.1.4";
    let mut s = Store::new(opts(true), ctx);
    let mut rng = SimRng::new(0x060_0414);
    random_ops(&mut s, &mut rng, 300, 100);
    s.flush();
    let ts = s.tables();
    assert!(ts.iter().all(|t| t.level == 0), "test bug: not L0 only");
    assert_none_zero(&ts, ctx);
    s.check_reads(&[], &[], "after the flush");
    assert_no_vend(&ts, true, ctx);
}

/// 4.1.5: a point tombstone kept for a snapshot at the bottom keeps its
/// seq; the values at or below the snapshot are zeroed.
pub fn kept_tombstone_keeps_its_seq() {
    let ctx = "4.1.5";
    let mut s = Store::new(opts(true), ctx);
    for i in 0..60u64 {
        let k = key(i);
        s.put(&k, &val(&k, i, 100));
    }
    let snap = s.db().snapshot();
    let at = snap.seq();
    let mut tombs = BTreeSet::new();
    for i in (0..60u64).step_by(4) {
        tombs.insert((key(i), s.del(&key(i))));
    }
    s.compact_all();
    let ents = all_entries(&s.bottom());
    for (k, p) in &tombs {
        assert!(
            ents.iter()
                .any(|(ek, es, ev)| ek == k && es == p && ev.is_none()),
            "{ctx}: the tombstone of {} at {p} (above S = {at}) is not stored at its seq",
            show(k)
        );
    }
    check_bottom(&s, at, ctx);
    s.check_reads(&[&snap], &[], "S held");
}

/// One range-delete case of 4.1.6: the ops run by `setup`, which returns
/// the snapshots it took (held). Checked at every live snapshot and at the
/// latest state, before and after `compact_all`, and after the snapshots
/// are released and a marker put and `compact_all` run.
fn range_case(name: &str, setup: impl FnOnce(&mut Store) -> Vec<Snapshot>) {
    let ctx = format!("4.1.6 {name}");
    let mut s = Store::new(opts(true), &ctx);
    let snaps = setup(&mut s);
    let refs: Vec<&Snapshot> = snaps.iter().collect();
    let extra: Vec<Vec<u8>> = [b"a", b"b", b"c", b"d", b"e", b"f", b"g"]
        .iter()
        .map(|k| k.to_vec())
        .collect();
    s.check_reads(&refs, &extra, "before compact_all");
    s.compact_all();
    s.check_reads(&refs, &extra, "after compact_all");
    let oldest = snaps.iter().map(|x| x.seq()).min().unwrap_or(s.m.last);
    check_bottom(&s, oldest, &ctx);
    drop(refs);
    drop(snaps);
    s.put(b"marker", b"m");
    s.compact_all();
    s.check_reads(&[], &extra, "released, after compact_all");
    assert_all_zero(&s.bottom(), &format!("{ctx}: released"));
}

fn letters(s: &mut Store, tag: u64) {
    for k in [b"a", b"b", b"c", b"d", b"e", b"f", b"g"] {
        s.put(k, &val(k, tag, 60));
    }
}

/// 4.1.6 (i): `[a, f)@r`, then `e@p > r`, a snapshot at `s ≥ p`. The
/// bottom compaction drops the floor `r` (at or below `oldest`, nothing
/// beneath) and zeroes `e@p`; with the floor kept (PA bug 1) `e@0` would
/// read as deleted.
pub fn range_i() {
    range_case("(i) [a,f)@r, e@p > r, snapshot at s >= p", |s| {
        letters(s, 1);
        s.flush();
        s.range(b"a", Some(b"f"));
        s.put(b"e", &val(b"e", 2, 60));
        vec![s.db().snapshot()]
    });
}

/// 4.1.6 (ii): a snapshot between `r` and `p`.
pub fn range_ii() {
    range_case("(ii) snapshot between r and p", |s| {
        letters(s, 1);
        s.flush();
        s.range(b"a", Some(b"f"));
        let snap = s.db().snapshot();
        s.put(b"e", &val(b"e", 2, 60));
        vec![snap]
    });
}

/// 4.1.6 (iii): a snapshot below `r`, with an older version of `e` under
/// the fragment: `e`'s old version is zeroed under the kept fragment `r >
/// oldest` (Z4), and reads at the snapshot still see it.
pub fn range_iii() {
    range_case("(iii) snapshot below r, older e under the fragment", |s| {
        letters(s, 1);
        s.flush();
        let snap = s.db().snapshot();
        s.range(b"a", Some(b"f"));
        s.put(b"e", &val(b"e", 2, 60));
        vec![snap]
    });
}

/// 4.1.6 (iv): a newer tombstone from above covers keys zeroed earlier.
pub fn range_iv() {
    range_case("(iv) a newer range tombstone over zeroed keys", |s| {
        letters(s, 1);
        s.compact_all();
        assert_all_zero(&s.bottom(), "4.1.6 (iv): the letters zeroed first");
        let snap = s.db().snapshot();
        s.range(b"b", Some(b"f"));
        s.flush();
        s.check_reads(
            &[&snap],
            &[b"c".to_vec()],
            "(iv) the fragment in L0 over zeroed keys",
        );
        s.del(b"g");
        vec![snap]
    });
}

/// Options with the entry cache on (8 MiB of a 16 MiB block cache).
pub fn cache_opts() -> Options {
    let mut o = opts(true);
    o.block_cache_bytes = 16 << 20;
    o.entry_cache_share = 50;
    o
}

/// 4.1.7: a `get` that finds a zeroed version fills the entry cache with
/// `vseq = as_of` (§2.2 row 2), seen through the cache's probe.
pub fn fill_of_a_zeroed_version() {
    let ctx = "4.1.7";
    let mut s = Store::new(cache_opts(), ctx);
    let k = b"zeroed".to_vec();
    let v = val(&k, 1, 80);
    s.put(&k, &v);
    for i in 0..20u64 {
        let o = key(i);
        s.put(&o, &val(&o, i, 50));
    }
    s.compact_all();
    let ents = all_entries(&s.bottom());
    assert!(
        ents.iter().any(|(ek, es, _)| *ek == k && *es == 0),
        "{ctx}: {} is not stored at seq 0",
        show(&k)
    );
    let mut view = None;
    for _ in 0..3 {
        assert_eq!(s.db().get(&k).expect("get"), Some(v.clone()), "{ctx}: get");
        view = s.db().entry_cache_peek(&k);
        if view.is_some() {
            break;
        }
    }
    let e = view.unwrap_or_else(|| panic!("{ctx}: three gets filled no entry"));
    assert_eq!(e.state, State::Live, "{ctx}: the entry is live");
    assert_eq!(
        e.value.as_deref(),
        Some(v.as_slice()),
        "{ctx}: the entry's value"
    );
    assert_ne!(
        e.vseq, 0,
        "{ctx}: a zeroed version filled with vseq 0 (old rule)"
    );
    assert_eq!(e.vseq, e.as_of, "{ctx}: vseq = as_of for a zeroed version");
}

/// 4.1.8: seq continuity. After full zeroing: close, reopen, put. The new
/// write's seq is above the old `last_seq`, and `snapshot().seq()` does not
/// fall (049e's binding invariant).
pub fn seq_continuity() {
    let ctx = "4.1.8";
    let mut s = Store::new(opts(true), ctx);
    let mut rng = SimRng::new(0x060_0418);
    random_ops(&mut s, &mut rng, 300, 100);
    s.compact_all();
    let ts = s.bottom();
    // Every table's stored max is 0.
    assert_all_zero(&ts, ctx);
    let last = s.m.last;
    let before = s.visible();
    s.reopen();
    let after = s.visible();
    assert!(
        after >= before,
        "{ctx}: snapshot().seq() fell from {before} to {after}"
    );
    let p = s.put(b"after", b"v");
    assert!(
        p > last,
        "{ctx}: the new write's seq {p} is not above the old last seq {last}"
    );
    s.check_reads(&[], &[], "after reopen and put");
    // Twice more: close and reopen with only zeroed tables and the WAL.
    s.compact_all();
    let before = s.visible();
    s.reopen();
    assert!(
        s.visible() >= before,
        "{ctx}: snapshot().seq() fell after the second reopen"
    );
    let q = s.put(b"after2", b"v");
    assert!(q > p, "{ctx}: seq {q} not above {p}");
}

/// The WAL directory's segment files.
pub fn wal_files(fs: &Arc<dyn Fs>) -> Vec<std::path::PathBuf> {
    let d = dir().join("wal");
    let mut out: Vec<_> = fs
        .list(&d)
        .unwrap_or_default()
        .into_iter()
        .map(|n| d.join(n))
        .collect();
    out.sort();
    out
}

/// 4.1.9: F2 and `table_last_seq` under R2 (i). F2 ("no WAL segment
/// holds the log from the floor, the manifest's last seq is above 0, and no
/// table holds it") is reached when the manifest's WAL floor is 0 and the
/// WAL is wholly gone (with a floor above 0 the open refuses earlier, "WAL
/// floor segment is missing", lean or not). So: a zeroed store, its
/// manifest rewritten with floor 0 (`ManifestWriter::create`, the same
/// version otherwise), every WAL segment deleted. Under R2 (i) a table's
/// `max_seq` is the largest original seq, so a table holds the manifest's
/// last seq: the open succeeds and reads the model, and never reports a
/// table seq above the last seq. The same store without `lean_pages` gives
/// the same verdict (a guard that the scenario reaches F2 and passes).
pub fn f2_on_a_zeroed_store() {
    for lean in [false, true] {
        let ctx = format!("4.1.9 lean {lean}");
        let mut s = Store::new(opts(lean), &ctx);
        let mut rng = SimRng::new(0x060_0419);
        random_ops(&mut s, &mut rng, 200, 80);
        let last = s.put(b"zz-last", b"last");
        s.compact_all();
        if lean {
            assert_all_zero(&s.bottom(), &ctx);
        }
        s.close();
        let mut st = recover(&s.fs, dir()).expect("manifest");
        assert_eq!(st.last_seq, last, "{ctx}: the manifest's last seq");
        let max = st
            .levels
            .iter()
            .flatten()
            .map(|t| t.max_seq)
            .max()
            .unwrap_or(0);
        assert_eq!(
            max, last,
            "{ctx}: R2 (i): a table's max_seq is the last original seq"
        );
        st.log_number = 0;
        let n = st.next_file;
        st.next_file = n + 1;
        drop(
            ManifestWriter::create(&s.fs, dir(), n, &st)
                .unwrap_or_else(|e| panic!("{ctx}: rewrite the manifest with floor 0: {e}")),
        );
        for f in wal_files(&s.fs) {
            s.fs.remove(&f).expect("remove a WAL segment");
        }
        s.fs.sync_dir(&dir().join("wal")).expect("sync wal dir");
        let r = Db::open(Arc::clone(&s.fs), dir(), s.opts.clone());
        match r {
            Ok(db) => {
                check_db(&db, &s.m, &[], &[], &format!("{ctx}: WAL deleted"));
                let p = db.put(b"after", b"v").expect("put");
                assert!(p > last, "{ctx}: seq {p} not above the last seq {last}");
            }
            Err(e) => panic!("{ctx}: open refused a store whose WAL is wholly deleted: {e}"),
        }
    }
}

fn run_repair(s: &Store, rebuild: bool, ctx: &str) -> gluon_storage::repair::RepairReport {
    let mut ro = RepairOptions::new(s.opts.clone());
    ro.rebuild_manifest = rebuild;
    repair(Arc::clone(&s.fs), dir(), &ro).unwrap_or_else(|e| panic!("{ctx}: repair: {e}"))
}

fn after_repair(s: &mut Store, r: &gluon_storage::repair::RepairReport, ctx: &str) {
    s.open_again();
    s.check_reads(&[], &[], &format!("{ctx}: after repair"));
    let p = s.db().put(b"after-repair", b"v").expect("put");
    assert!(
        p > r.last_seq,
        "{ctx}: seq {p} not above repair's last_seq {}",
        r.last_seq
    );
    // Repair does not zero (R5); the next compaction does.
    s.m.apply(&Op::Put(b"after-repair".to_vec(), b"v".to_vec()), p);
    s.compact_all();
    assert_all_zero(&s.bottom(), &format!("{ctx}: compact_all after repair"));
}

/// A zeroed store, closed.
fn zeroed_store(ctx: &str) -> Store {
    let mut s = Store::new(opts(true), ctx);
    let mut rng = SimRng::new(0x060_4110);
    random_ops(&mut s, &mut rng, 250, 90);
    s.compact_all();
    assert_all_zero(&s.bottom(), ctx);
    s.close();
    s
}

/// 4.1.10, manifest intact: repair over a zeroed store reads the model.
pub fn repair_manifest_intact() {
    let ctx = "4.1.10 manifest intact";
    let mut s = zeroed_store(ctx);
    let r = run_repair(&s, false, ctx);
    after_repair(&mut s, &r, ctx);
}

/// 4.1.10, manifest lost, no leftovers.
pub fn repair_manifest_lost() {
    let ctx = "4.1.10 manifest lost";
    let mut s = zeroed_store(ctx);
    let r = run_repair(&s, true, ctx);
    assert!(r.manifest_rebuilt, "{ctx}: manifest_rebuilt");
    after_repair(&mut s, &r, ctx);
}

/// 4.1.10, manifest lost and a flushed WAL segment left over (§2.2 row
/// 10, R2 (i)): `k = v1 @p1` in the leftover segment, `k = v2 @p2`
/// flushed and zeroed to `k@0`. Repair's WAL floor is the tables' largest
/// original seq, so `@p1` is not replayed over `k@0`: `k` reads `v2`.
pub fn repair_manifest_lost_with_leftover_wal() {
    let ctx = "4.1.10 manifest lost, leftover WAL segment";
    let mut o = opts(true);
    o.sync_writes = true;
    let mut s = Store::new(o, ctx);
    for i in 0..30u64 {
        let k = key(i);
        s.put(&k, &val(&k, i, 40));
    }
    s.flush();
    let p1 = s.put(b"k", b"v1");
    // The segment that holds `@p1`, as it is now (synced).
    let saved: Vec<(std::path::PathBuf, Vec<u8>)> = wal_files(&s.fs)
        .into_iter()
        .map(|p| {
            let b = file_bytes(&s.fs, &p);
            (p, b)
        })
        .collect();
    s.flush();
    let p2 = s.put(b"k", b"v2");
    assert!(p2 > p1);
    s.compact_all();
    let ents = all_entries(&s.bottom());
    assert!(
        ents.iter()
            .any(|(k, q, v)| k == b"k" && *q == 0 && v.as_deref() == Some(b"v2".as_slice())),
        "{ctx}: k@0 = v2 at the bottom"
    );
    s.close();
    // The crash before WAL GC: the old segment is back.
    let mut restored = 0;
    for (p, b) in &saved {
        if s.fs.open(p).is_err() {
            let mut f = s.fs.create(p).expect("create");
            f.append(b).expect("append");
            f.sync().expect("sync");
            restored += 1;
        }
    }
    s.fs.sync_dir(&dir().join("wal")).expect("sync wal dir");
    assert!(restored > 0, "test bug: no flushed segment was deleted");
    let r = run_repair(&s, true, ctx);
    s.open_again();
    assert_eq!(
        s.db().get(b"k").expect("get"),
        Some(b"v2".to_vec()),
        "{ctx}: the leftover segment's v1 @{p1} came back over k@0 (R2 (i)); report {r:?}"
    );
    s.check_reads(&[], &[], ctx);
}

/// 4.1.10, an obsolete bottom input left over (§2.2 row 11, R3): the
/// obsolete `k@0 = v_old` and the newer `k@0 = v_new` tie on `(key, seq)`;
/// repair breaks the tie by the higher table number, so `v_new` wins.
pub fn repair_obsolete_bottom_input() {
    let ctx = "4.1.10 obsolete bottom input";
    let mut s = Store::new(opts(true), ctx);
    for i in 0..40u64 {
        let k = key(i);
        s.put(&k, &val(&k, i, 60));
    }
    s.compact_all();
    let old: Vec<(u64, Vec<u8>)> = s
        .bottom()
        .iter()
        .map(|t| (t.meta.number, file_bytes(&s.fs, &table_path(t.meta.number))))
        .collect();
    assert_all_zero(&s.bottom(), &format!("{ctx}: the first bottom"));
    for i in 0..40u64 {
        let k = key(i);
        s.put(&k, &val(&k, 1_000 + i, 70));
    }
    s.compact_all();
    let new_numbers: Vec<u64> = s.bottom().iter().map(|t| t.meta.number).collect();
    assert_all_zero(&s.bottom(), &format!("{ctx}: the second bottom"));
    s.close();
    let mut restored = 0;
    for (n, b) in &old {
        assert!(new_numbers.iter().all(|m| m > n), "test bug: numbers");
        let p = table_path(*n);
        if s.fs.open(&p).is_err() {
            let mut f = s.fs.create(&p).expect("create");
            f.append(b).expect("append");
            f.sync().expect("sync");
            restored += 1;
        }
    }
    s.fs.sync_dir(dir()).expect("sync dir");
    assert!(restored > 0, "test bug: the old bottom was not deleted");
    let r = run_repair(&s, true, ctx);
    s.open_again();
    s.check_reads(&[], &[], &format!("{ctx}: report {r:?}"));
}

/// `range_del_stats`: `(gc_versions_dropped, gc_floors_dropped,
/// inputs_skipped)`.
pub type GcStats = (u64, u64, u64);

/// The bottom's `(key, value or None)` entries.
pub type BottomSet = Vec<(Vec<u8>, Option<Vec<u8>>)>;

/// 4.1.11's scenario: 300 keys in 16 KiB tables, zeroed (or not) at the
/// bottom; then a range delete covering whole bottom tables (the skip
/// case), and a second over keys a snapshot below it still reads (the
/// no-skip case). Returns the store, its stats and the bottom's
/// `(key, value)` set at each stage.
pub fn gc_scenario(lean: bool) -> (Store, Vec<GcStats>, Vec<BottomSet>) {
    let mut o = opts(lean);
    o.table_bytes = 16 << 10;
    let mut s = Store::new(o, &format!("4.1.11 lean {lean}"));
    for i in 0..300u64 {
        let k = key(i);
        s.put(&k, &val(&k, i, 200));
    }
    s.compact_all();
    let mut stats = Vec::new();
    let mut sets = Vec::new();
    let mut stage = |s: &Store| {
        let r = s.db().range_del_stats();
        stats.push((r.gc_versions_dropped, r.gc_floors_dropped, r.inputs_skipped));
        sets.push(
            all_entries(&s.bottom())
                .into_iter()
                .map(|(k, _, v)| (k, v))
                .collect::<Vec<_>>(),
        );
    };
    stage(&s);
    // Skip: a range over whole bottom tables, no snapshot.
    s.range(&key(60), Some(&key(240)));
    s.flush();
    s.compact_all();
    stage(&s);
    // No skip: a snapshot below the range op.
    for i in 0..300u64 {
        let k = key(i);
        s.put(&k, &val(&k, 5_000 + i, 200));
    }
    s.compact_all();
    let snap = s.db().snapshot();
    s.range(&key(30), Some(&key(270)));
    s.flush();
    s.compact_all();
    stage(&s);
    s.check_reads(&[&snap], &[], "the no-skip stage");
    drop(snap);
    s.put(b"marker", b"m");
    s.compact_all();
    stage(&s);
    s.check_reads(&[], &[], "released");
    (s, stats, sets)
}

/// 4.1.11: 049e's skip and no-skip over zeroed bottom tables keep and
/// drop the same versions as over tables that were not zeroed (R2 (i)),
/// and `range_del_stats` gives the same counters.
pub fn gc_interplay() {
    let (plain, st0, sets0) = gc_scenario(false);
    let (lean, st1, sets1) = gc_scenario(true);
    assert!(
        st0.windows(2).any(|w| w[1].2 > w[0].2),
        "test bug: no input skipped without lean: {st0:?}"
    );
    assert_all_zero(&lean.bottom(), "4.1.11 lean: the bottom");
    assert_eq!(
        sets1, sets0,
        "4.1.11: the bottom's (key, value) sets, lean and not"
    );
    assert_eq!(
        st1, st0,
        "4.1.11: range_del_stats (gc_versions_dropped, gc_floors_dropped, inputs_skipped)"
    );
    drop(plain);
}

/// The directory of a store: for messages.
pub fn listing(fs: &Arc<dyn Fs>) -> Vec<String> {
    let mut v = fs.list(Path::new(DIR)).unwrap_or_default();
    v.sort();
    v
}
