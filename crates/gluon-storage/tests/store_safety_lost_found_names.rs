//! Slice 026, maintainer ruling on reading 9: names in `lost/`.
//!
//! - **(i) Never overwrite.** When `lost/<name>` already exists, open
//!   moves the table to `<name>.1`, `.2`, and so on: the first free suffix.
//!   `Db::lost_files` lists the names the tables got there.
//! - **(ii) Numbers are never reused.** Open's `next_file` counts the table
//!   numbers found in `lost/`, suffixed names included, so that no
//!   number the store allocates later collides with a table kept there.
//!
//! Each runs over `SimFs` and `StdFs`.

mod store_safety_util;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng, StdFs};
use gluon_storage::manifest::recover;
use gluon_storage::{Db, Options};
use store_safety_util::*;

fn opts() -> Options {
    // Field assignments: `Options` is `#[non_exhaustive]` (slice 028).
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 3 << 10;
    o.wal_segment_bytes = 2 << 10;
    o.block_bytes = 256;
    o.table_bytes = 3 << 10;
    o.l0_compaction_trigger = 3;
    o.level_base_bytes = 12 << 10;
    o.level_multiplier = 4;
    o.sync_writes = false;
    o.block_cache_bytes = 0;
    o.background = Background::Inline;
    o
}

/// A closed store with a table and a WAL tail; returns the model.
fn build(fs: &Arc<dyn Fs>, d: &Path, seed: u64) -> Model {
    let mut rng = SimRng::new(seed);
    let u = universe();
    let mut m = Model::new();
    let db = Db::open(Arc::clone(fs), d, opts()).unwrap();
    for i in 0..120 {
        let (b, after) = rand_batch(&mut rng, &u, &m);
        db.write(&b, i % 13 == 0).unwrap();
        m = after;
        if i == 60 {
            db.flush().unwrap();
        }
    }
    db.close().unwrap();
    m
}

/// Every number used by a store file name in `dir` and `dir/wal` (not in
/// `lost/`).
fn store_numbers(fs: &dyn Fs, d: &Path) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    for dd in [d.to_path_buf(), d.join("wal")] {
        for n in fs.list(&dd).unwrap_or_default() {
            let stem = n
                .strip_prefix("MANIFEST-")
                .or_else(|| n.strip_suffix(".gtb"))
                .or_else(|| n.strip_suffix(".log"))
                .or_else(|| n.strip_suffix(".seal"));
            if let Some(h) = stem
                && let Ok(x) = u64::from_str_radix(h, 16)
            {
                out.insert(x);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// (i) Never overwrite

/// Unreferenced tables whose names `lost/` already holds (one of them
/// with its `.1` taken too) are moved to the first free suffix; nothing in
/// `lost/` changes, and a later open moves nothing.
fn never_overwrites(fs: Arc<dyn Fs>, d: &Path, ctx: &str) {
    let m = build(&fs, d, 0x26_8000);
    let used = used_numbers(&*fs, d);
    let low = (1..).find(|n| !used.contains(n)).unwrap();
    let high = used.last().unwrap() + 1000;
    assert!(low < *used.last().unwrap(), "{ctx}: a free number below");
    let lf = d.join(LOST_DIR);
    let (nl, nh) = (table_name(low), table_name(high));
    let earlier: BTreeMap<String, Vec<u8>> = [
        (nl.clone(), b"earlier low".to_vec()),
        (nh.clone(), b"earlier high".to_vec()),
        (format!("{nh}.1"), b"earlier high, first suffix".to_vec()),
        // Not a suffix taken by a table: a free `.2` is still free.
        (format!("{nh}.x"), b"not a numbered suffix".to_vec()),
    ]
    .into_iter()
    .collect();
    for (n, b) in &earlier {
        plant(&*fs, &lf.join(n), b);
    }
    plant(&*fs, &d.join(&nl), b"orphan low");
    plant(&*fs, &d.join(&nh), &[0xAB; 700]);

    let db = Db::open(Arc::clone(&fs), d, opts()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let mut want_moved = vec![format!("{nh}.2"), format!("{nl}.1")];
    want_moved.sort();
    assert_eq!(
        db.lost_files(),
        want_moved,
        "{ctx}: the names the tables got"
    );
    let mut want = earlier.clone();
    want.insert(format!("{nl}.1"), b"orphan low".to_vec());
    want.insert(format!("{nh}.2"), vec![0xAB; 700]);
    assert_eq!(
        lost_found_files(&*fs, d),
        want,
        "{ctx}: lost/ after the move"
    );
    let top = tables(&*fs, d);
    assert!(
        !top.contains_key(&nl) && !top.contains_key(&nh),
        "{ctx}: the moved tables are still in the store directory"
    );
    assert_db_eq(&db, &m, &universe(), ctx);
    db.close().unwrap();

    for round in 0..2 {
        let db = Db::open(Arc::clone(&fs), d, opts()).unwrap();
        assert!(db.lost_files().is_empty(), "{ctx}: later open {round}");
        assert_eq!(lost_found_files(&*fs, d), want, "{ctx}: later open {round}");
        assert_db_eq(&db, &m, &universe(), &format!("{ctx}: later open {round}"));
        db.close().unwrap();
    }
}

#[test]
fn moves_never_overwrite_in_lost_found_sim() {
    let sim = SimFs::new();
    never_overwrites(Arc::new(sim.clone()), Path::new("/db"), "SimFs");
    // The suffixed moves are durable: every power-loss image keeps them.
    let want = lost_found_files(&sim, Path::new("/db"));
    let mut rng = SimRng::new(0x26_8100);
    for i in 0..32 {
        let img = sim.crash(CrashKind::PowerLoss, &mut rng);
        assert_eq!(
            lost_found_files(&img, Path::new("/db")),
            want,
            "power-loss image {i}"
        );
    }
}

#[test]
fn moves_never_overwrite_in_lost_found_std() {
    let t = TempDir::new("lf-names");
    never_overwrites(Arc::new(StdFs), &t.path().join("store"), "StdFs");
}

/// An unreferenced table whose name `lost/` holds, and whose every
/// suffix up to `.9` is taken too, goes to `.10`.
#[test]
fn moves_take_the_first_free_suffix() {
    let sim = SimFs::new();
    let fs: Arc<dyn Fs> = Arc::new(sim);
    let d = Path::new("/db");
    let m = build(&fs, d, 0x26_8200);
    let n = table_name(0x7fff_0000);
    let lf = d.join(LOST_DIR);
    plant(&*fs, &lf.join(&n), b"0");
    for k in 1..=9 {
        plant(
            &*fs,
            &lf.join(format!("{n}.{k}")),
            format!("{k}").as_bytes(),
        );
    }
    plant(&*fs, &d.join(&n), b"newest");
    let db = Db::open(Arc::clone(&fs), d, opts()).unwrap();
    assert_eq!(db.lost_files(), vec![format!("{n}.10")]);
    let lfs = lost_found_files(&*fs, d);
    assert_eq!(lfs.len(), 11);
    assert_eq!(lfs.get(&n).map(Vec::as_slice), Some(&b"0"[..]));
    for k in 1..=9 {
        assert_eq!(
            lfs.get(&format!("{n}.{k}")),
            Some(&format!("{k}").into_bytes())
        );
    }
    assert_eq!(
        lfs.get(&format!("{n}.10")).map(Vec::as_slice),
        Some(&b"newest"[..])
    );
    assert_db_eq(&db, &m, &universe(), "first free suffix");
}

// ---------------------------------------------------------------------------
// (ii) Numbers are never reused

/// Tables in `lost/` with numbers far above every number in use, one
/// of them under a suffixed name, raise `next_file`: every number the store
/// allocates afterwards (WAL segments, manifests, tables), in this open and
/// later ones, is above them, and so is the manifest's `next_file`.
fn numbers_are_never_reused(fs: Arc<dyn Fs>, d: &Path, ctx: &str) {
    let mut m = build(&fs, d, 0x26_8300);
    let top = *used_numbers(&*fs, d).last().unwrap();
    let (a, b) = (top + 500, top + 900);
    let lf = d.join(LOST_DIR);
    plant(&*fs, &lf.join(table_name(a)), b"kept a");
    plant(&*fs, &lf.join(format!("{}.3", table_name(b))), b"kept b");
    plant(&*fs, &lf.join("note.txt"), b"anything");
    let before = store_numbers(&*fs, d);
    let want_lf = lost_found_files(&*fs, d);

    let mut rng = SimRng::new(0x26_8301);
    let u = universe();
    for round in 0..2 {
        let db =
            Db::open(Arc::clone(&fs), d, opts()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        assert!(db.lost_files().is_empty(), "{ctx}: round {round}");
        for _ in 0..150 {
            let (batch, after) = rand_batch(&mut rng, &u, &m);
            db.write(&batch, false).unwrap();
            m = after;
        }
        db.flush().unwrap();
        db.compact().unwrap();
        assert_db_eq(&db, &m, &u, &format!("{ctx}: round {round}"));
        db.close().unwrap();
        let fresh: Vec<u64> = store_numbers(&*fs, d)
            .difference(&before)
            .copied()
            .collect();
        assert!(
            !fresh.is_empty(),
            "{ctx}: round {round}: the store made files"
        );
        for x in &fresh {
            assert!(
                *x > b,
                "{ctx}: round {round}: number {x:#x} is not above lost/'s {b:#x} (fresh: \
                 {fresh:x?})"
            );
        }
        let next = recover(&fs, d).unwrap().next_file;
        assert!(
            next > b,
            "{ctx}: round {round}: next_file {next:#x} is not above {b:#x}"
        );
        assert_eq!(lost_found_files(&*fs, d), want_lf, "{ctx}: round {round}");
    }
}

#[test]
fn lost_found_numbers_are_never_reused_sim() {
    numbers_are_never_reused(Arc::new(SimFs::new()), Path::new("/db"), "SimFs");
}

#[test]
fn lost_found_numbers_are_never_reused_std() {
    let t = TempDir::new("lf-numbers");
    numbers_are_never_reused(Arc::new(StdFs), &t.path().join("store"), "StdFs");
}
