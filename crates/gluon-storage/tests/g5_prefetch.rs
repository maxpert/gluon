//! Slice 044a, Contents 3 (implementer's tests, ruling 5): **the prefetch
//! hints of a cached `Db::get`, per point, exactly.**
//!
//! `pipeline::testing::prefetches()` counts, per thread and per point, the
//! hints the v2 point path issues (debug builds; `None` in release, where
//! these tests check nothing). One hint per 64 bytes from a span's first
//! byte:
//!
//! - **P0:** before the first filter probe, one line per filter plane of
//!   every candidate table (here both L0 tables, which cover the same
//!   range).
//! - **P2:** on a key-page hit, `min(64 × front, burst_cap)` bytes, with
//!   `front` from the key page's level 0 entry (`Table2::fence_get`).
//! - **P3:** the value's first `min(len, 512)` bytes: inline in the key
//!   page, a run value in its first run page.
//!
//! A memtable hit issues none. With `GLUON_PREFETCH=0` every count stays
//! 0; with `GLUON_BURST_CAP=3584` P2 follows the cap
//! ([`prefetch_off_and_burst_cap_children`] runs the same checks in child
//! processes).
//!
//! The keys checked are those whose lookup the counts can be computed for
//! without replaying the filter: every candidate table but the one holding
//! the key rejects it in its filter, and the key is on the key page the
//! fence names (no `CONT_NEXT` step). Absent keys checked are rejected by
//! every filter.

mod g3c_util;

use std::process::Command;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::{MAX_SEQ, key_hash};
use gluon_storage::pipeline::testing::{self, Prefetches};
use gluon_storage::table2::{PAGE_SIZE, PageCache, Table2, ValueLoc};
use gluon_storage::{Db, Options, WriteBatch};

const N: usize = 3_000;
const LINE: u64 = 64;
const VALUE_PREFETCH: u64 = 512;

fn key(i: usize) -> Vec<u8> {
    format!("key{i:07}").into_bytes()
}

/// Empty, inline (100 B, at the default `C` = 512), and run values: 700 B
/// and 1,500 B (one or two pages), 5,000 B (two or three).
fn vlen(i: usize) -> usize {
    [0, 100, 1_500, 700, 5_000, 100, 100][i % 7]
}

fn value(i: usize) -> Vec<u8> {
    let mut v = format!("{i:07}:").into_bytes();
    v.resize(vlen(i), (i % 251) as u8);
    v
}

fn delta(a: Prefetches, b: Prefetches) -> Prefetches {
    Prefetches {
        p0: b.p0 - a.p0,
        p2: b.p2 - a.p2,
        p3: b.p3 - a.p3,
    }
}

/// A store of two L0 tables over the same range (even keys, then odd
/// keys), on an 8 MiB cache warmed by two passes; the tables, newest first.
fn store() -> (Db, Vec<Table2>) {
    let sim = SimFs::new();
    let mut o = Options::legacy_runs();
    o.l0_compaction_trigger = 64;
    o.block_cache_bytes = 8 << 20;
    let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), o).unwrap();
    for parity in [0, 1] {
        let mut b = WriteBatch::new();
        for i in (parity..N).step_by(2) {
            b.put(&key(i), &value(i));
        }
        db.write(&b, false).unwrap();
        db.flush().unwrap();
    }
    for _ in 0..2 {
        for i in 0..N {
            assert_eq!(db.get(&key(i)).unwrap(), Some(value(i)), "key {i}");
        }
    }
    let fs: Arc<dyn Fs> = Arc::new(sim);
    let tables: Vec<Table2> = g3c_util::assert_store_v2(&fs, "prefetch store")
        .into_iter()
        .map(|t| {
            assert_eq!(t.level, 0, "test bug: a table below L0");
            t.table
        })
        .collect();
    assert_eq!(tables.len(), 2, "test bug: two L0 tables");
    (db, tables)
}

/// What a cached `get` of `k` must prefetch, or `None` when the lookup is
/// not one the module docs say these tests compute.
fn expect(tables: &[Table2], k: &[u8]) -> Option<Prefetches> {
    let on = testing::prefetch_enabled();
    let h = key_hash(k);
    let mut x = Prefetches::default();
    let mut holder = None;
    for t in tables {
        let f = t.footer();
        if f.smallest.as_slice() > k || k > f.largest.as_slice() {
            continue;
        }
        x.p0 += u64::from(f.filter_planes);
        let mut c = PageCache::new();
        if let Some(found) = t.get(k, MAX_SEQ, &mut c).unwrap() {
            if holder.is_some() {
                return None;
            }
            holder = Some((t, found));
        } else if t.may_contain(h) {
            return None;
        }
    }
    if let Some((t, found)) = holder {
        if !t.may_contain(h) {
            panic!("test bug: a filter rejects a key its table holds");
        }
        let g = t.fence_get(k, MAX_SEQ).unwrap();
        if g != found.group {
            return None;
        }
        let burst = (LINE * u64::from(g.front))
            .min(testing::burst_cap() as u64)
            .min(PAGE_SIZE as u64);
        x.p2 = burst.div_ceil(LINE);
        let first = match found.value {
            ValueLoc::Inline { start, end } => (end - start) as u64,
            ValueLoc::Run { start, end } => {
                let ps = PAGE_SIZE as u32;
                (end.min((start / ps + 1) * ps) - start) as u64
            }
            _ => 0,
        };
        x.p3 = first.min(VALUE_PREFETCH).div_ceil(LINE);
    }
    if !on {
        return Some(Prefetches::default());
    }
    Some(x)
}

/// The checks of the module docs, in this process's mode.
#[test]
fn cached_get_prefetches_p0_p2_p3_exactly() {
    if testing::prefetches().is_none() {
        eprintln!("release build: the prefetch counters exist in debug builds only");
        return;
    }
    let (db, tables) = store();
    let (mut checked, mut inline, mut run, mut absent) = (0, 0, 0, 0);
    for i in 0..N {
        let k = key(i);
        let Some(x) = expect(&tables, &k) else {
            continue;
        };
        let a = testing::prefetches().unwrap();
        let got = db.get(&k).unwrap();
        let d = delta(a, testing::prefetches().unwrap());
        assert_eq!(got, Some(value(i)), "key {i}");
        assert_eq!(d, x, "key {i} ({} B): prefetch hints per point", vlen(i));
        checked += 1;
        match vlen(i) {
            0 => {}
            100 => inline += 1,
            _ => run += 1,
        }
        // An absent key next to it, if every filter rejects it.
        let mut k2 = k.clone();
        k2.push(b'~');
        if let Some(x) = expect(&tables, &k2)
            && x.p2 == 0
        {
            let a = testing::prefetches().unwrap();
            assert_eq!(db.get(&k2).unwrap(), None);
            let d = delta(a, testing::prefetches().unwrap());
            assert_eq!(d, x, "absent {}: P0 only", String::from_utf8_lossy(&k2));
            absent += 1;
        }
    }
    assert!(
        checked > N / 2 && inline > 100 && run > 100 && absent > 100,
        "test bug: {checked} keys checked, {inline} inline, {run} run, {absent} absent"
    );
    // A memtable hit prefetches nothing.
    db.put(b"key0000005", b"fresh").unwrap();
    let a = testing::prefetches().unwrap();
    assert_eq!(db.get(b"key0000005").unwrap(), Some(b"fresh".to_vec()));
    let d = delta(a, testing::prefetches().unwrap());
    assert_eq!(d, Prefetches::default(), "a memtable hit");
    db.close().unwrap();
}

/// Runs `cached_get_prefetches_p0_p2_p3_exactly` in a child process with
/// `env`.
fn run_child(env: &[(&str, &str)]) {
    let name = "cached_get_prefetches_p0_p2_p3_exactly";
    let exe = std::env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    cmd.args([name, "--exact", "--nocapture", "--test-threads=1"]);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child `{name}` with {env:?} failed ({}):\n{text}",
        out.status
    );
}

#[test]
fn prefetch_off_and_burst_cap_children() {
    run_child(&[("GLUON_PREFETCH", "0")]);
    run_child(&[("GLUON_BURST_CAP", "3584")]);
    run_child(&[("GLUON_BURST_CAP", "0")]);
}
