//! Slice 041, acceptance 2: the read size grows 1, 2, 4, ... groups up to
//! 64 pages, a seek resets it, and `Direct` reads are 64 pages from the
//! first read.
//!
//! The expected reads come from [`g3d_util::ReadAhead`], the rule of the
//! slice file (Contents 1) written as a model: each miss reads from the
//! group it needs, whole groups, at most the current size in groups and at
//! most 64 pages (one group longer than that is read whole); the size
//! starts at 1 and doubles after each read; a seek outside the current
//! span resets it to 1; a seek inside the span reads nothing and does not
//! reset it. Fixtures, at `C` = 512:
//!
//! - `e-inline`: 12,000 keys of 16 bytes, 100-byte values: about 350
//!   one-page groups, so a full scan reads 1, 2, 4, 8, 16, 32, then 64
//!   pages until the end;
//! - `e-runs`: 12,000 keys of 16 bytes, every fourth value 700 bytes:
//!   groups of three pages (1, 2, 4, 8, 16 groups, then 21 groups = 63
//!   pages);
//! - `long`: `g3a_cache`'s groups up to 65 pages (four 64 KiB values per
//!   round): a group longer than the size is read whole.
//!
//! Through `Table2::iter_cached` on a cold cache, through `Table2::iter`
//! (`Direct`: 64 pages from the first read), and through the engine: a
//! full `Db::scan` on a cold cache, and a compaction's reads of its inputs
//! (`Direct`). Ruling R1: an engine scan sizes its first read from its
//! limit ([`g3d_util::hint_groups`]); a full scan (`limit = usize::MAX`)
//! reads 64 pages from the first read, then 64-page spans. User scans of a store with no block cache follow the
//! adaptive rule too (maintainer ruling 6; tested in
//! `g3d_short_scan.rs`); only compaction keeps 64-page reads.
//!
//! On `main`, every cached read is 64 pages from the first: the cached and
//! user-scan tests fail. The `Direct` tests pass on `main` (the rule keeps
//! today's behaviour there); they guard it.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3c_util;
mod g3d_util;

use std::sync::Arc;

use g3a_util::*;
use g3d_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::table2::READAHEAD_PAGES;
use gluon_storage::{Db, Options};

// ───────────────────────────── fixtures ─────────────────────────────

fn fixture(n: u64, len: impl Fn(u64) -> usize) -> Model {
    let mut rng = SimRng::new(0x0041_6A0E ^ n);
    let mut m = Model::default();
    for i in 0..n {
        let v = value_bytes(&mut rng, len(i));
        m.put(format!("user{i:012}").as_bytes(), 1 + i, Kind::Value, &v);
    }
    m
}

fn e_inline() -> Model {
    fixture(12_000, |_| 100)
}

fn e_runs() -> Model {
    fixture(12_000, |i| if i % 4 == 0 { 700 } else { 100 })
}

/// Groups up to 65 pages long (as `g3a_cache::long_groups`): in each of
/// eight rounds, four 65,536-byte values and 40 inline values of 100
/// bytes.
fn long() -> Model {
    let mut rng = SimRng::new(0x0038_7EAD);
    let mut m = Model::default();
    let mut seq = 1;
    for r in 0..8u32 {
        for i in 0..44u32 {
            let len = if i < 4 { 65_536 } else { 100 };
            m.put(
                format!("long/{r:02}/{i:03}").as_bytes(),
                seq,
                Kind::Value,
                &value_bytes(&mut rng, len),
            );
            seq += 1;
        }
    }
    m
}

fn fixtures() -> Vec<(&'static str, Model)> {
    vec![
        ("e-inline", e_inline()),
        ("e-runs", e_runs()),
        ("long", long()),
    ]
}

struct Opened {
    t: Table2,
    cfs: CountFs,
    geo: Geometry,
    want: Vec<ModelEntry>,
    gof: Vec<u32>,
}

fn open_fixture(name: &str, m: &Model) -> Opened {
    let (pages, meta) = build_pages(m, &topts_co(512, 0), ID, scalar(), name);
    let (fs, path) = fs_with(&pages, &ID);
    let cfs = CountFs::new(fs);
    let t = Table2::open_with_kernels(&cfs.arc(), &path, meta.pages, ID, scalar())
        .unwrap_or_else(|e| panic!("{name}: open: {e}"));
    let geo = Geometry::of(&t);
    let want = m.entries();
    let gof = want.iter().map(|e| geo.group_of(&e.key, e.seq)).collect();
    Opened {
        t,
        cfs,
        geo,
        want,
        gof,
    }
}

impl Opened {
    /// The index of group `g`'s first entry.
    fn first_entry(&self, g: u32) -> usize {
        self.gof.partition_point(|&x| x < g)
    }

    /// The index one past group `g`'s last entry.
    fn end_entry(&self, g: u32) -> usize {
        self.gof.partition_point(|&x| x <= g)
    }
}

fn drain_all<C: gluon_storage::table2::Table2Cache + ?Sized>(
    it: &mut Table2Iter<'_, C>,
    want: &[ModelEntry],
    ctx: &str,
) {
    let mut i = 0;
    while let Some(e) = it.next().unwrap_or_else(|err| panic!("{ctx}: next: {err}")) {
        let w = &want[i];
        assert!(
            e.key == w.key.as_slice() && e.seq == w.seq && e.value == w.value.as_slice(),
            "{ctx}: entry {i} is not the model's"
        );
        i += 1;
    }
    assert_eq!(i, want.len(), "{ctx}: entries");
}

// ───────────────────────────── table level ─────────────────────────────

/// A full scan through a cold cache reads 1, 2, 4, ... groups up to 64
/// pages, then 64-page spans (one group longer than the size whole).
#[test]
fn a_full_cached_scan_grows_1_2_4_groups_up_to_64_pages() {
    let mut failures = Vec::new();
    for (name, m) in fixtures() {
        let f = open_fixture(name, &m);
        let n = f.geo.groups();
        let mut cache = CountCache::new();
        f.cfs.reads.clear_log();
        drain_all(&mut f.t.iter_cached(&mut cache), &f.want, name);
        let got = group_reads(&f.cfs.reads.log(), &f.geo, name);
        let mut ra = ReadAhead::cached(&f.geo);
        ra.run(0, n - 1);
        if name == "e-inline" {
            assert!(n > 300, "test bug: {name}: {n} groups");
            let s = ra.sizes();
            assert_eq!(
                s[..8],
                [1, 2, 4, 8, 16, 32, 64, 64],
                "test bug: the rule's sizes"
            );
            assert!(s[7..s.len() - 1].iter().all(|&x| x == READAHEAD_PAGES));
        }
        let sizes: Vec<u64> = got.iter().map(|r| r.1).collect();
        if got != ra.reads {
            failures.push(format!(
                "{name}: a full cold cached scan of {n} groups: read sizes in pages \
                 {sizes:?}\n    the rule {:?}\n    reads (first page, pages) {got:?}\n    \
                 the rule {:?}",
                ra.sizes(),
                ra.reads
            ));
        }
        // Every page of the table was inserted once.
        assert_eq!(
            cache.inserted(),
            f.geo.pages_of(0..n),
            "{name}: a full scan caches every group page"
        );
        assert_eq!(
            cache.inserts.len() as u64,
            u64::from(f.geo.group_pages),
            "{name}: each page inserted once"
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A seek outside the current span resets the size to one group; a seek
/// inside it reads nothing and the scan's next miss keeps doubling.
#[test]
fn a_seek_outside_the_span_resets_the_read_size() {
    let mut failures = Vec::new();
    for (name, m) in [("e-inline", e_inline()), ("e-runs", e_runs())] {
        let f = open_fixture(name, &m);
        let n = f.geo.groups();
        assert!(n >= 250, "test bug: {name}: {n} groups");
        let mut cache = CountCache::new();
        f.cfs.reads.clear_log();
        let mut it = f.t.iter_cached(&mut cache);
        let mut ra = ReadAhead::cached(&f.geo);
        let mut steps = Vec::new();
        // (seek to group, then read through group). Step 2 seeks inside
        // the span step 1 left (its last read, 8 groups from n/2 + 7,
        // holds n/2 + 12); steps 1 and 3 seek to groups no read has
        // touched.
        let plan: [(u32, u32); 4] = [
            (0, 40),
            (n / 2, n / 2 + 10),
            (n / 2 + 12, n / 2 + 30),
            (100, 104),
        ];
        for (k, &(seek_g, to_g)) in plan.iter().enumerate() {
            let before = ra.reads.len();
            let in_span = k == 2;
            let e0 = f.first_entry(seek_g);
            it.seek(&f.want[e0].key)
                .unwrap_or_else(|e| panic!("{name}: step {k}: seek: {e}"));
            ra.seek(seek_g);
            for (i, w) in f.want.iter().enumerate().take(f.end_entry(to_g)).skip(e0) {
                let e = it
                    .next()
                    .unwrap_or_else(|e| panic!("{name}: step {k}: next: {e}"))
                    .unwrap_or_else(|| panic!("{name}: step {k}: ended early"));
                assert!(
                    e.key == w.key.as_slice() && e.seq == w.seq,
                    "{name}: step {k}: entry {i} is not the model's"
                );
            }
            ra.run(seek_g + 1, to_g);
            steps.push(format!(
                "step {k}: seek to group {seek_g}{} then read to group {to_g}: the rule reads \
                 {:?}",
                if in_span { " (inside the span)" } else { "" },
                &ra.reads[before..]
            ));
            if in_span {
                assert_eq!(
                    ra.reads.len(),
                    before + 1,
                    "test bug: step 2 should read once, after the span"
                );
            } else {
                assert_eq!(ra.reads[before].1, f.geo.len[seek_g as usize], "test bug");
            }
        }
        drop(it);
        let got = group_reads(&f.cfs.reads.log(), &f.geo, name);
        if got != ra.reads {
            failures.push(format!(
                "{name}: reads (first page, pages) {got:?}\n    the rule {:?}\n    {}",
                ra.reads,
                steps.join("\n    ")
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `Direct` (the table-level uncached `Table2::iter`): 64-page reads from
/// the first, on a full scan and after a seek. Holds on `main`. (User
/// scans of a store with no block cache are adaptive, ruling 6:
/// `g3d_short_scan::a_short_engine_scan_without_a_block_cache_reads_by_the_limit_hint`.)
#[test]
fn direct_reads_are_64_pages_from_the_first_read() {
    for (name, m) in fixtures() {
        let f = open_fixture(name, &m);
        let n = f.geo.groups();
        f.cfs.reads.clear_log();
        drain_all(&mut f.t.iter(), &f.want, name);
        let got = group_reads(&f.cfs.reads.log(), &f.geo, name);
        let mut ra = ReadAhead::direct(&f.geo);
        ra.run(0, n - 1);
        assert!(
            got == ra.reads,
            "{name}: a direct full scan: reads {got:?}\n  the rule {:?}",
            ra.reads
        );

        // After a seek to the middle: 64 pages again.
        f.cfs.reads.clear_log();
        let g = n / 2;
        let mut it = f.t.iter();
        it.seek(&f.want[f.first_entry(g)].key).unwrap();
        for _ in f.first_entry(g)..f.end_entry((g + 3).min(n - 1)) {
            it.next().unwrap().unwrap();
        }
        drop(it);
        let got = group_reads(&f.cfs.reads.log(), &f.geo, name);
        let mut ra = ReadAhead::direct(&f.geo);
        ra.seek(g);
        ra.run(g + 1, (g + 3).min(n - 1));
        assert!(
            got == ra.reads,
            "{name}: a direct seek to group {g}: reads {got:?}, the rule {:?}",
            ra.reads
        );
    }
}

// ───────────────────────────── engine level ─────────────────────────────

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = 64 << 20;
    o.background = Background::Inline;
    o
}

fn put_all(db: &Db, m: &Model, keep: impl Fn(usize) -> bool) {
    for (i, (k, vs)) in m.0.iter().enumerate() {
        if keep(i) {
            let (_, (_, v)) = vs.iter().next().unwrap();
            db.put(k, v).unwrap();
        }
    }
}

/// A full `Db::scan(b"", None, usize::MAX)` on a cold cache reads its
/// table by the rule with the limit's hint (ruling R1): an unbounded limit
/// asks for every group, so the first read is already 64 pages (63 for
/// `e-runs`' three-page groups), and every read after it too.
#[test]
fn a_full_engine_scan_reads_64_pages_from_the_first_read() {
    let mut failures = Vec::new();
    for (name, m) in [("e-inline", e_inline()), ("e-runs", e_runs())] {
        let sim = SimFs::new();
        {
            let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), opts()).unwrap();
            put_all(&db, &m, |_| true);
            db.flush().unwrap();
            db.close().unwrap();
        }
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let ts = g3c_util::assert_store_v2(&fs, name);
        assert_eq!(ts.len(), 1, "{name}: one table");
        let geo = Geometry::of(&ts[0].table);
        let file = table_file(ts[0].meta.number);

        let log = LogFs::over(Arc::new(sim.clone()));
        let db = Db::open(log.arc(), g3c_util::dir(), opts()).unwrap();
        db.check_table_cache().unwrap();
        log.take();
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert_eq!(got.len(), m.0.len(), "{name}: pairs");
        let raw: Vec<(u64, u64)> = log
            .take()
            .into_iter()
            .filter(|r| r.file == file)
            .map(|r| (r.offset, r.len))
            .collect();
        let reads = group_reads(&raw, &geo, name);
        let mut ra = ReadAhead::hinted(&geo, usize::MAX);
        ra.seek(0);
        ra.run(1, geo.groups() - 1);
        let s = ra.sizes();
        assert!(
            s.len() > 4 && s[..s.len() - 1].iter().all(|&x| x + 3 > READAHEAD_PAGES),
            "test bug: {name}: the rule's sizes {s:?}"
        );
        if reads != ra.reads {
            failures.push(format!(
                "{name}: a full cold engine scan (limit usize::MAX, ruling R1): read sizes \
                 {:?}\n    the rule {:?}",
                reads.iter().map(|r| r.1).collect::<Vec<_>>(),
                ra.sizes()
            ));
        }
        db.close().unwrap();
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Compaction's inputs are read `Direct`: 64 pages from the first read.
/// Holds on `main`.
#[test]
fn compaction_reads_its_inputs_in_64_page_spans_from_the_first_read() {
    let m = e_inline();
    let sim = SimFs::new();
    {
        let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), opts()).unwrap();
        put_all(&db, &m, |i| i % 2 == 0);
        db.flush().unwrap();
        put_all(&db, &m, |i| i % 2 == 1);
        db.flush().unwrap();
        assert_eq!(db.shape().tables.first().copied(), Some(2), "two L0 tables");
        db.close().unwrap();
    }
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let inputs: Vec<(String, Geometry)> = g3c_util::assert_store_v2(&fs, "inputs")
        .iter()
        .map(|t| (table_file(t.meta.number), Geometry::of(&t.table)))
        .collect();
    let log = LogFs::over(Arc::new(sim.clone()));
    let db = Db::open(log.arc(), g3c_util::dir(), opts()).unwrap();
    db.check_table_cache().unwrap();
    log.take();
    db.compact().unwrap();
    let all = log.take();
    for (file, geo) in &inputs {
        let raw: Vec<(u64, u64)> = all
            .iter()
            .filter(|r| &r.file == file)
            .map(|r| (r.offset, r.len))
            .collect();
        let reads = group_reads(&raw, geo, file);
        let mut ra = ReadAhead::direct(geo);
        ra.run(0, geo.groups() - 1);
        assert!(
            reads == ra.reads,
            "compaction input {file}: reads {reads:?}\n  the rule {:?}",
            ra.reads
        );
    }
    db.close().unwrap();
}
