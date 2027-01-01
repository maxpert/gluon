//! Reading ahead is safe: damage in a page that a scan read but did not need is not
//! reported and not cached, and scans that stop anywhere match a model.
//!
//! The same for one table and for reads in reverse is in `frame_scan_damage.rs`.

mod g3c_util;

use std::path::PathBuf;
use std::sync::Arc;

use g3c_util::Model;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Error, Options};

fn opts(cache: u64) -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

/// Rewrites `path` on a process-crash image of `base` with byte `at`
/// flipped (as `g3c_cache::flipped`).
fn flipped(base: &SimFs, path: &std::path::Path, at: u64) -> SimFs {
    let sim = base.crash(CrashKind::Process, &mut SimRng::new(0));
    let mut b = sim.read_all(path).unwrap();
    b[at as usize] ^= 0x20;
    sim.remove(path).unwrap();
    let mut f = sim.create(path).unwrap();
    f.append(&b).unwrap();
    f.sync().unwrap();
    sim.sync_dir(g3c_util::dir()).unwrap();
    sim
}

/// 16-byte keys; `len(i)` bytes that do not pack.
fn rows(n: u64, len: fn(u64) -> usize) -> Model {
    let row = |i: u64| {
        let k = format!("user{i:012}").into_bytes();
        let v = g3c_util::value(&k, i, len(i));
        (k, v)
    };
    (0..n).map(row).collect()
}

/// A store with `m` in one L0 table: its file, and of each frame the page and the
/// number of its first key. The values do not pass the page of their frame.
fn store(m: &Model) -> (SimFs, PathBuf, Vec<(u64, usize)>) {
    let base = SimFs::new();
    let db = Db::open(Arc::new(base.clone()), g3c_util::dir(), opts(8 << 20)).unwrap();
    for (k, v) in m {
        db.put(k, v).unwrap();
    }
    db.flush().unwrap();
    db.close().unwrap();
    let fs: Arc<dyn Fs> = Arc::new(base.clone());
    let ts = g3c_util::assert_store(&fs, "one table");
    let mut frames = Vec::new();
    let mut n = 0;
    for f in &ts[0].table.frames {
        assert!(f.end <= (f.page() + 1) * 4096, "test bug: a frame of pages");
        frames.push((f.page() as u64, n));
        n += f.rows.len();
    }
    assert_eq!(n, m.len());
    (base, g3c_util::table_path(ts[0].meta.number), frames)
}

fn corrupt<T>(r: Result<T, Error>) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

/// A frame behind the one of entry `p + 100` (which the merge may peek) is damaged. A
/// `get` of its first key is `Corruption`; `scan(key p, None, 100)` succeeds with the
/// model's pairs; the `get` is still `Corruption` (nothing of the frame was cached); a
/// full scan is `Corruption`; the key before the frame still reads.
#[test]
fn an_engine_scan_that_stops_before_a_corrupt_frame_succeeds() {
    let m = rows(6_000, |_| 100);
    let (base, path, frames) = store(&m);
    let keys: Vec<_> = m.keys().collect();
    for p in [0usize, 2000] {
        let peek = frames.iter().rposition(|f| f.1 <= p + 100).unwrap();
        for c in [peek + 1, peek + 2, peek + 5] {
            let ctx = format!("scan of 100 from entry {p}; frame {c} damaged");
            let (page, first) = frames[c];
            let sim = flipped(&base, &path, page * 4096 + 0x47);
            let db = Db::open(Arc::new(sim), g3c_util::dir(), opts(8 << 20)).unwrap();
            assert!(corrupt(db.get(keys[first])), "{ctx}: get before the scan");
            g3c_util::check_scan(&db, &m, keys[p], None, 100, &ctx);
            for round in 0..2 {
                assert!(corrupt(db.get(keys[first])), "{ctx}: get {round} after it");
            }
            let before = db.get(keys[first - 1]).unwrap();
            assert_eq!(
                before.as_ref(),
                m.get(keys[first - 1]),
                "{ctx}: the key before"
            );
            assert!(
                corrupt(db.scan(b"", None, usize::MAX)),
                "{ctx}: a full scan"
            );
        }
    }
}

/// The damaged frame is the one the merge peeks: entry `p + 100` is its first. The scan
/// may succeed or fail with `Corruption`; if it succeeds its pairs are the model's.
/// Either way the bad page is never cached: afterwards a scan from the frame's first
/// key, a `get` of it and a full scan are `Corruption`, twice, so a warm cache cannot
/// hide it. With an 8 MiB cache and with none; a flipped byte of the key block and of
/// a value.
#[test]
fn an_engine_scan_whose_peek_frame_is_corrupt_returns_no_wrong_data_and_caches_nothing_bad() {
    let mixed = |i: u64| if i.is_multiple_of(4) { 700 } else { 100 };
    for (name, m) in [
        ("short", rows(6_000, |_| 100)),
        ("mixed", rows(4_000, mixed)),
    ] {
        let (base, path, frames) = store(&m);
        let keys: Vec<_> = m.keys().collect();
        for q in [150, 2000, m.len() - 200] {
            let (page, first) = *frames.iter().rfind(|f| f.1 <= q).unwrap();
            let p = first - 100;
            for at in [0x47, 0xC00] {
                for cache in [8u64 << 20, 0] {
                    let ctx = format!(
                        "{name}: scan of 100 from entry {p}, page {page} damaged at {at:#x}, \
                         cache {cache} B"
                    );
                    let sim = flipped(&base, &path, page * 4096 + at);
                    let db = Db::open(Arc::new(sim), g3c_util::dir(), opts(cache)).unwrap();
                    match db.scan(keys[p], None, 100) {
                        Ok(got) => assert!(
                            got == g3c_util::model_scan(&m, keys[p], None, 100),
                            "{ctx}: the scan succeeded with wrong pairs"
                        ),
                        Err(Error::Corruption(_)) => {}
                        Err(e) => panic!("{ctx}: not Corruption: {e}"),
                    }
                    for round in 0..2 {
                        let scan = db.scan(keys[first], None, 100);
                        assert!(corrupt(scan), "{ctx}: scan {round} from the damage");
                        assert!(corrupt(db.get(keys[first])), "{ctx}: get {round}");
                    }
                    assert!(
                        corrupt(db.scan(b"", None, usize::MAX)),
                        "{ctx}: a full scan"
                    );
                }
            }
        }
    }
}

/// `Db::scan` with random starts, ends and limits on a small cache (256
/// KiB, so pages are evicted), over memtables, L0 and L1 tables with
/// values of all lengths, overwrites and deletes, against a `BTreeMap`.
#[test]
fn engine_scans_with_random_limits_match_the_model() {
    for seed in g3c_util::seeds("GLUON_G3D_SEEDS", "GLUON_G3D_SEED", 3) {
        let mut rng = SimRng::new(0x0041_E5CA ^ seed);
        let mut o = opts(256 << 10);
        o.memtable_bytes = 256 << 10;
        o.table_bytes = 512 << 10;
        o.l0_compaction_trigger = 4;
        o.l0_stop_trigger = 12;
        let db = Db::open(Arc::new(SimFs::new()), g3c_util::dir(), o).unwrap();
        let universe = g3c_util::universe(1500);
        let mut model = Model::new();
        let lens = [0usize, 16, 100, 100, 100, 600, 5_000];
        for step in 0..6_000u64 {
            let ctx = format!("seed {seed}: step {step}");
            let k = &universe[rng.below(universe.len() as u64) as usize];
            match rng.below(100) {
                0..=69 => {
                    let len = if rng.chance(1, 200) {
                        70_000
                    } else {
                        lens[rng.below(lens.len() as u64) as usize]
                    };
                    let v = g3c_util::value(k, step, len);
                    db.put(k, &v).unwrap();
                    model.insert(k.clone(), v);
                }
                70..=79 => {
                    db.delete(k).unwrap();
                    model.remove(k);
                }
                80..=97 => {
                    let limit = match rng.below(6) {
                        0 => 0,
                        1 => 1,
                        2 => usize::MAX,
                        _ => rng.below(300) as usize,
                    };
                    let end = rng
                        .chance(1, 3)
                        .then(|| universe[rng.below(universe.len() as u64) as usize].clone());
                    g3c_util::check_scan(&db, &model, k, end.as_deref(), limit, &ctx);
                }
                _ => {
                    let got = db.get(k).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
                    assert!(got == model.get(k).cloned(), "{ctx}: get");
                }
            }
            if step % 1500 == 1499 {
                db.flush().unwrap();
            }
        }
        db.compact().unwrap();
        g3c_util::check_scan(
            &db,
            &model,
            b"",
            None,
            usize::MAX,
            &format!("seed {seed}: end"),
        );
        let s = db.shape();
        assert!(
            s.tables.iter().sum::<usize>() >= 2,
            "seed {seed}: test bug: the store holds {s:?}"
        );
    }
}
