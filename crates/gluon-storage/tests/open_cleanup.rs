//! What open and compaction leave behind.
//!
//! - **The only copy** ([`the_only_copy_stays_in_lost`]): what the clean-up must never
//!   delete. Nothing bounds the size of `lost/`: an unfinished table and a finished one that
//!   lost its footer look the same.
//! - **The order of the deletes**: a compaction, and an open that finishes one's clean-up,
//!   delete the replaced tables so that no power loss, followed by a repair without the
//!   manifest, shows an overwritten or deleted value. Every operation from the first delete
//!   on is cut, and at each cut every subset of the directory operations not yet synced is
//!   an image.
//! - **A table's record and its footer**: a table whose manifest record is not its footer's
//!   is `Corruption` when it is loaded, so at open.
//! - **Segments off the chain**: a log segment off the chain with a bad header, longer than
//!   the header and with no record of this store, moves to `lost/`.
//!
//! `tests/open_cleanup_cause.rs` checks how the cause of a poisoned store is reported. No
//! test draws a seed: the cuts and the subsets are exhaustive.

mod bg_util;
mod store_safety_util;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bg_util::{Ev, HookFs, is_table};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::manifest::{ManifestWriter, TableMeta, recover};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Error, Options};
use store_safety_util::*;

fn dir() -> &'static Path {
    Path::new("/db")
}

fn arc(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

/// Nothing flushes or compacts unless the test asks. `lean_pages` as by
/// default: a bottom compaction rewrites sequence numbers to 0.
fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.lean_pages = true;
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 1 << 20;
    o.l0_compaction_trigger = 64;
    o.block_cache_bytes = 32 << 10;
    o.reserve_bytes = Some(0);
    o.background = Background::Manual;
    o
}

fn open(fs: Arc<dyn Fs>) -> gluon_storage::Result<Db> {
    Db::open(fs, dir(), opts())
}

fn puts(db: &Db, kv: &[(&str, &str)]) {
    for (k, v) in kv {
        db.put(k.as_bytes(), v.as_bytes()).expect("put");
    }
}

fn contents(db: &Db) -> Vec<(String, String)> {
    let text = |b: Vec<u8>| String::from_utf8(b).expect("text");
    db.scan(b"", None, usize::MAX)
        .expect("scan")
        .into_iter()
        .map(|(k, v)| (text(k), text(v)))
        .collect()
}

fn pairs_of(kv: &[(&str, &str)]) -> Vec<(String, String)> {
    kv.iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

// ───────────────────────────── the only copy ─────────────────────────────

/// `CURRENT`, the manifests and the log: what a backup that is copied back
/// over a store replaces.
fn log_and_manifest(fs: &SimFs) -> Vec<PathBuf> {
    let top = fs.list(dir()).expect("list").into_iter();
    let mut out: Vec<PathBuf> = top
        .filter(|n| n == "CURRENT" || n.starts_with("MANIFEST-"))
        .map(|n| dir().join(n))
        .collect();
    let wal = dir().join("wal");
    out.extend(fs.list(&wal).expect("list wal").iter().map(|n| wal.join(n)));
    out
}

/// A store whose manifest and log were rolled back together to before its
/// last flush: `a` is in both, and only the returned table holds `b`. The
/// old manifest reads, its chain is whole, and nothing in it says that the
/// table was ever listed.
fn rolled_back() -> (SimFs, String) {
    let fs = SimFs::new();
    let db = open(arc(&fs)).expect("open");
    puts(&db, &[("a", "1")]);
    db.close().expect("close");
    let backup: Vec<(PathBuf, Vec<u8>)> = log_and_manifest(&fs)
        .into_iter()
        .map(|p| (p.clone(), fs.read_all(&p).expect("read")))
        .collect();
    let old = current_manifest(&fs, dir());

    let db = open(arc(&fs)).expect("open");
    puts(&db, &[("b", "2")]);
    db.flush().expect("flush");
    db.close().expect("close");
    let table = tables(&fs, dir()).into_keys().next().expect("a table");
    let old = old.file_name().and_then(|n| n.to_str()).expect("a name");
    assert!(
        format!("MANIFEST-{}", table.trim_end_matches(".gtb")).as_str() > old,
        "fixture: the table is newer than the manifest that comes back"
    );

    for p in log_and_manifest(&fs) {
        fs.remove(&p).expect("remove");
    }
    for (p, b) in &backup {
        rewrite(&fs, p, b);
    }
    fs.sync_dir(dir()).expect("sync_dir");
    (fs, table)
}

#[test]
fn the_only_copy_stays_in_lost() {
    type Damage = fn(&mut Vec<u8>);
    let cases: [(&str, Damage); 4] = [
        ("whole", |_| {}),
        ("a bit of its footer flipped", |b| {
            let at = b.len() - TABLE_PAGE + 0x90;
            b[at] ^= 1;
        }),
        ("its footer page zeroed", |b| {
            let at = b.len() - TABLE_PAGE;
            b[at..].fill(0);
        }),
        ("cut before its footer", |b| {
            b.truncate(b.len() - TABLE_PAGE);
        }),
    ];
    for (what, damage) in cases {
        let (fs, table) = rolled_back();
        let path = dir().join(&table);
        let mut bytes = fs.read_all(&path).expect("read");
        damage(&mut bytes);
        rewrite(&fs, &path, &bytes);
        let kept = |when: &str| {
            assert_eq!(
                lost_found_files(&fs, dir()).get(&table),
                Some(&bytes),
                "{what}, {when}: lost/{table} is the only copy of `b`"
            );
        };

        let db = open(arc(&fs)).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(contents(&db), pairs_of(&[("a", "1")]), "{what}");
        kept("after the open");
        // The store goes on, past the table's sequence numbers, and the user
        // puts the table back: its numbers now mean other operations.
        puts(&db, &[("c", "3"), ("d", "4"), ("e", "5")]);
        db.close().expect("close");
        fs.rename(&dir().join(LOST_DIR).join(&table), &path)
            .expect("put back");
        fs.sync_dir(dir()).expect("sync_dir");
        drop(open(arc(&fs)).unwrap_or_else(|e| panic!("{what}, put back: {e}")));
        kept("put back by hand, and another open");
    }
}

// ───────────────────────────── the order of the deletes ─────────────────────────────

const NEWEST: [(&str, &str); 2] = [("k", "new"), ("r5", "new")];

/// One table in L1 and three in L0 that hide values of the ones before: by a
/// put, a delete and a range delete. The compaction of all four keeps
/// [`NEWEST`], at sequence number 0, and no trace of the deletes.
fn four_inputs(db: &Db) {
    puts(
        db,
        &[("d", "old"), ("k", "old"), ("r1", "old"), ("r5", "old")],
    );
    db.flush().expect("flush");
    db.compact().expect("compact");
    puts(db, &[("d", "older"), ("k", "older"), ("r1", "older")]);
    db.flush().expect("flush");
    db.delete(b"d").expect("delete");
    db.delete_range(b"r", Some(b"s")).expect("delete_range");
    puts(db, &[("k", "newer")]);
    db.flush().expect("flush");
    puts(db, &NEWEST);
    db.flush().expect("flush");
    assert_eq!(db.shape().tables, [3, 1], "fixture: the inputs");
}

/// Cuts power at the `k`-th (from 0) operation that changes the disk,
/// counted from the first delete of a table on.
fn cut_from_first_delete(hook: &HookFs, sim: &SimFs, k: u64) {
    let (sim, seen) = (sim.clone(), AtomicU64::new(0));
    hook.set_hook(move |ev| {
        let first = matches!(ev, Ev::Remove(p) if is_table(p));
        let changes = !matches!(ev, Ev::Open(_) | Ev::Read { .. });
        if (first || seen.load(Ordering::SeqCst) > 0)
            && changes
            && seen.fetch_add(1, Ordering::SeqCst) == k
        {
            sim.cut_power();
        }
        Ok(())
    });
}

/// Every image a power loss of `sim` can leave now, repaired without its
/// manifest: the ones that do not read [`NEWEST`].
fn wrong_repairs(sim: &SimFs, ctx: &str, wrong: &mut Vec<String>) {
    let pending = sim.pending_dir_ops();
    assert!(pending.len() <= 10, "{ctx}: 2^{} images", pending.len());
    for mask in 0..1u64 << pending.len() {
        let kept = |i: usize| mask >> i & 1 == 1;
        let img = sim.crash_keeping_dir_ops(kept, &mut SimRng::new(mask));
        for n in img.list(dir()).expect("list") {
            if n == "CURRENT" || n.starts_with("MANIFEST-") {
                img.remove(&dir().join(n)).expect("remove");
            }
        }
        img.sync_dir(dir()).expect("sync_dir");
        repair(arc(&img), dir(), &RepairOptions::new(opts()))
            .unwrap_or_else(|e| panic!("{ctx}, image {mask:b}: repair: {e}"));
        let db = open(arc(&img)).unwrap_or_else(|e| panic!("{ctx}, image {mask:b}: open: {e}"));
        let got = contents(&db);
        if got != pairs_of(&NEWEST) {
            let ops: Vec<&String> = pending
                .iter()
                .enumerate()
                .filter(|(i, _)| kept(*i))
                .map(|(_, op)| op)
                .collect();
            wrong.push(format!("{ctx}: of {pending:?} only {ops:?}: {got:?}"));
        }
    }
}

fn report(wrong: &[String]) {
    assert!(
        wrong.is_empty(),
        "{} images show an old value after a repair, the first:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(5)].join("\n")
    );
}

#[test]
fn no_cut_in_a_compactions_deletes_brings_an_old_value_back() {
    let mut wrong = Vec::new();
    for k in 0.. {
        let sim = SimFs::new();
        let hook = HookFs::over(&sim);
        let db = open(hook.clone()).expect("open");
        four_inputs(&db);
        cut_from_first_delete(&hook, &sim, k);
        let r = db.compact();
        wrong_repairs(&sim, &format!("operation {k}"), &mut wrong);
        if r.is_ok() {
            assert!(k >= 5, "fixture: four deletes and a sync, not {k}");
            break;
        }
        assert!(k < 64, "never whole: {r:?}");
    }
    report(&wrong);
}

/// The process dies after the edit, before the first delete; the next open
/// deletes the inputs.
#[test]
fn no_cut_in_an_opens_deletes_brings_an_old_value_back() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let db = open(hook.clone()).expect("open");
    four_inputs(&db);
    cut_from_first_delete(&hook, &sim, 0);
    db.compact().expect_err("cut at the first delete");
    let base = sim.crash(CrashKind::Process, &mut SimRng::new(0));
    drop(db);
    assert_eq!(tables(&base, dir()).len(), 5, "fixture: inputs and output");

    let mut wrong = Vec::new();
    for k in 0.. {
        let sim = base.fork();
        let hook = HookFs::over(&sim);
        cut_from_first_delete(&hook, &sim, k);
        let r = open(hook.clone());
        // Before the store closes, so that its close adds nothing.
        let done = r.is_ok();
        wrong_repairs(&sim, &format!("operation {k}"), &mut wrong);
        if done {
            assert!(k >= 5, "fixture: four deletes and a sync, not {k}");
            break;
        }
        assert!(k < 64, "never whole");
    }
    report(&wrong);
}

// ───────────────────────────── a table's record and its footer ─────────────────────────────

/// Installs `fs`'s manifest anew, with `forge` applied to the record of the
/// table whose smallest key is `smallest`.
fn forge_record(fs: &SimFs, smallest: &[u8], forge: impl Fn(&mut TableMeta)) {
    let mut st = recover(&arc(fs), dir()).expect("recover");
    let m = st
        .levels
        .iter_mut()
        .flatten()
        .find(|m| m.smallest == smallest)
        .expect("fixture: the table");
    forge(m);
    let number = st.next_file;
    st.next_file += 1;
    ManifestWriter::create(&arc(fs), dir(), number, &st).expect("the forged manifest");
}

#[test]
fn a_record_that_is_not_its_tables_footer_is_corruption() {
    let base = SimFs::new();
    let db = open(arc(&base)).expect("open");
    puts(&db, &[("b", "1"), ("c", "1"), ("d", "1")]);
    db.flush().expect("flush");
    db.compact().expect("compact");
    puts(&db, &[("m", "1"), ("n", "1"), ("o", "1")]);
    db.flush().expect("flush");
    puts(&db, &[("t", "1"), ("u", "1"), ("v", "1")]);
    db.delete_range(b"w", Some(b"x")).expect("delete_range");
    db.flush().expect("flush");
    // So that a `max_seq` one higher is still below the last sequence.
    puts(&db, &[("z", "1")]);
    db.flush().expect("flush");
    assert_eq!(db.shape().tables, [3, 1], "fixture");
    let model = contents(&db);
    db.close().expect("close");

    type Forge = fn(&mut TableMeta);
    let counts: [(&str, Forge); 5] = [
        ("one entry more", |m| m.entries += 1),
        ("one entry less", |m| m.entries -= 1),
        ("min_seq + 1", |m| m.min_seq += 1),
        ("max_seq + 1", |m| m.max_seq += 1),
        ("max_seq - 1", |m| m.max_seq -= 1),
    ];
    // A table with range deletes has its bounds compared already.
    let bounds: [(&str, Forge); 4] = [
        // `get` would miss the first key, and `scan` return it.
        ("smallest above the first key", |m| m.smallest.push(0)),
        ("smallest below the first key", |m| m.smallest[0] -= 1),
        ("largest above the last key", |m| m.largest.push(0)),
        ("largest below the last key", |m| m.largest[0] -= 1),
    ];
    let mut accepted = Vec::new();
    for (table, key, with_bounds) in [
        ("L1", b"b", true),
        ("L0", b"m", true),
        ("L0 with a range delete", b"t", false),
    ] {
        let control = base.fork();
        forge_record(&control, key, |_| {});
        let db = open(arc(&control)).unwrap_or_else(|e| panic!("{table}, its own record: {e}"));
        assert_eq!(contents(&db), model, "{table}, its own record");
        let bounds = bounds.iter().filter(|_| with_bounds);
        for (what, forge) in counts.iter().chain(bounds) {
            let fs = base.fork();
            forge_record(&fs, key, forge);
            match open(arc(&fs)) {
                Err(Error::Corruption(_)) => {}
                r => accepted.push(format!("{table}, {what}: {:?}", r.map(drop))),
            }
        }
    }
    assert!(accepted.is_empty(), "opened with:\n{}", accepted.join("\n"));
}

// ───────────────────────────── segments off the chain ─────────────────────────────

/// A clean store, and segments with a bad header and no record: one below
/// the log's first segment and one above its last, 200 and 65 bytes long,
/// and one of exactly a header, which is what a torn create leaves.
fn with_bad_segments() -> (SimFs, Vec<(String, Vec<u8>)>, PathBuf) {
    let fs = SimFs::new();
    for v in ["1", "2"] {
        let db = open(arc(&fs)).expect("open");
        puts(&db, &[("a", v)]);
        db.flush().expect("flush");
        db.close().expect("close");
    }
    let used = used_numbers(&fs, dir());
    let wal = dir().join("wal");
    let floor = recover(&arc(&fs), dir()).expect("recover").log_number;
    let low = (1..floor).find(|n| !used.contains(n)).expect("a free one");
    let high = used.last().expect("a number") + 1;
    let long = vec![
        (format!("{low:016x}.log"), vec![0xA5; 200]),
        (format!("{high:016x}.log"), vec![0x5A; 65]),
    ];
    for (n, b) in &long {
        plant(&fs, &wal.join(n), b);
    }
    let short = wal.join(format!("{:016x}.log", high + 1));
    plant(&fs, &short, &[0xA5; 64]);
    (fs, long, short)
}

#[test]
fn a_bad_segment_longer_than_its_header_moves_to_lost() {
    let (fs, long, short) = with_bad_segments();
    let names: Vec<String> = long.iter().map(|(n, _)| n.clone()).collect();
    let lost: BTreeMap<String, Vec<u8>> = long.iter().cloned().collect();
    let db = open(arc(&fs)).expect("open");
    assert_eq!(lost_found_files(&fs, dir()), lost, "lost/");
    assert_eq!(db.lost_files(), names, "Db::lost_files");
    assert_eq!(contents(&db), pairs_of(&[("a", "2")]));
    for n in &names {
        assert!(!fs.exists(&dir().join("wal").join(n)), "wal/{n} is gone");
    }
    assert!(!fs.exists(&short), "a bare header is deleted, as before");
    db.close().expect("close");
    let db = open(arc(&fs)).expect("open again");
    assert!(db.lost_files().is_empty(), "nothing moves twice");
    assert_eq!(lost_found_files(&fs, dir()), lost, "lost/ after both");
}

/// Power fails at every operation of that open, with any of the directory
/// operations of the time lost: no image is without the bytes.
#[test]
fn no_cut_while_a_bad_segment_moves_loses_it() {
    let (base, long, _) = with_bad_segments();
    let mut gone = Vec::new();
    for k in 0.. {
        let sim = base.fork();
        sim.set_reorder_dir_ops(true);
        sim.cut_power_after(k);
        let done = open(arc(&sim)).is_ok();
        for seed in 0..8 {
            let img = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            let lost = lost_found_files(&img, dir());
            for (n, b) in &long {
                let left = img.read_all(&dir().join("wal").join(n)).ok();
                if left.as_ref() != Some(b) && lost.get(n) != Some(b) {
                    gone.push(format!("operation {k}, seed {seed}: {n}"));
                }
            }
        }
        if done {
            break;
        }
        assert!(k < 256, "never whole");
    }
    assert!(
        gone.is_empty(),
        "in neither directory:\n{}",
        gone.join("\n")
    );
}
