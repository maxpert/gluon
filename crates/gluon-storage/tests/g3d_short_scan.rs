//! Slice 041, acceptance 1: pages, reads, verifications and cache inserts
//! of a short scan (a seek plus 100 entries) on a cold cache.
//!
//! **Table level** (`Table2::iter_cached` through a `CountCache` that logs
//! every insert, over `g3a_util::CountFs`, which logs every read), on three
//! fixed tables at `C` = 512:
//!
//! - `e-inline`: 6,000 keys of 16 bytes with 100-byte values (the YCSB E
//!   shape of the 1M head-to-head): groups of one key page;
//! - `dense`: 4,000 keys of 8 bytes with 8-byte values: about 100 or more
//!   entries per key page, so 100 entries span one or two groups;
//! - `e-runs`: 4,000 keys of 16 bytes, every fourth value 700 bytes (a run
//!   value) and the rest 100: groups with runs.
//!
//! For scans from fixed entries (the first, inside a group, a group's last
//! entry, near the end), the scan reaches the groups of the entries it
//! yields: the seek's group, then each group `next()` moves into. The
//! test requires:
//!
//! - the entries equal the model's;
//! - **reads**: exactly the reads of the read-ahead rule
//!   ([`g3d_util::ReadAhead`], written from the slice file: 1 group, then
//!   2, 4, ... up to 64 pages) for those loads;
//! - **verifications** (`table2::page_checks`, one per page verified):
//!   exactly the pages of the groups reached;
//! - **cache inserts**: exactly the pages of the groups reached, each once.
//!
//! The exact counts per scan are pinned in [`PINNED`] (computed from the
//! fixture's geometry by the rule; a change there means the fixture or the
//! builder changed, not the iterator).
//!
//! **The acceptance's "at most one group beyond"** for pages read holds by
//! the rule only when the entries span at most two groups (the `dense`
//! fixture, where it is asserted as written). With 100 entries over four
//! or more groups, the doubling rule of Contents 1 reads up to three
//! groups beyond (1 + 2 + 4 = 7 groups for 4 reached): the slice text
//! conflicts with itself there, and this test follows Contents 1 (see the
//! report). Verifications and inserts never go beyond the groups reached.
//!
//! **Engine level** (`Db::scan` with limit 100 on a cold 8 MiB cache, one
//! table): a user scan's merge steps its source once past the 100th entry
//! (`iter::scan`), so the groups reached are those of entries `p ..= p +
//! 99`, plus the group of entry `p + 100` when the merge peeks it. The
//! test accepts either: reads equal the rule's for one of the two, and
//! the cache holds (and the scan verified) exactly the pages of one of the
//! two. The same scans on a store with no block cache
//! (`block_cache_bytes = 0`, maintainer ruling 6) read by the same rule
//! and cache nothing: only compaction keeps 64-page reads.
//!
//! **Ruling R1:** an engine scan's first read per table is sized from its
//! limit ([`g3d_util::hint_groups`]: `ceil(100 * key_pages / entries) + 1`
//! groups, at most 64 pages), then doubles; the engine expectations use
//! [`g3d_util::ReadAhead::hinted`]. In the engine's tables (written by a
//! flush) `e-inline` and `e-runs` both get a first read of 4 groups (4
//! pages and 12 pages), which holds every scan here: each makes one read.
//! The table-level expectations (no hint: 1, 2, 4, ...) are unchanged.
//!
//! On `main` every short scan reads 64 pages (or to the end of the
//! table), verifies and inserts every group read: these fail. On the
//! unhinted adaptive read-ahead (`0b4045e`) the table-level tests pass and
//! the engine tests fail: their first read is one group.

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
use gluon_storage::{Db, Options};

// ───────────────────────────── fixtures ─────────────────────────────

/// `n` keys `prefix{i}` zero-padded to `key_len` bytes, seq `1 + i`, value
/// length `len(i)`.
fn fixture(n: u64, key_len: usize, prefix: &str, len: impl Fn(u64) -> usize) -> Model {
    let mut rng = SimRng::new(0x0041_F1C5 ^ n ^ key_len as u64);
    let mut m = Model::default();
    let digits = key_len - prefix.len();
    for i in 0..n {
        let k = format!("{prefix}{i:0digits$}");
        assert_eq!(k.len(), key_len, "test bug: key length");
        let v = value_bytes(&mut rng, len(i));
        m.put(k.as_bytes(), 1 + i, Kind::Value, &v);
    }
    m
}

fn e_inline() -> Model {
    fixture(6_000, 16, "user", |_| 100)
}

fn dense() -> Model {
    fixture(4_000, 8, "d", |_| 8)
}

fn e_runs() -> Model {
    fixture(4_000, 16, "user", |i| if i % 4 == 0 { 700 } else { 100 })
}

fn fixtures() -> Vec<(&'static str, Model)> {
    vec![
        ("e-inline", e_inline()),
        ("dense", dense()),
        ("e-runs", e_runs()),
    ]
}

/// Scan starts (entry indexes) for a table of `n` entries whose group 7
/// starts at entry `g7` and ends at entry `g7_last`.
fn starts(n: usize, g7: usize, g7_last: usize) -> Vec<usize> {
    vec![0, g7, g7_last, n / 3 + 17, n / 2, n - 60]
}

/// The exact counts of each scan: `(fixture, start entry, reads, pages
/// read, verifications, inserts)`, from the fixture's geometry by the
/// read-ahead rule.
///
/// `e-inline`: one-page groups of about 34 entries (group 7 is entries
/// 238..=271); `dense`: about 200 entries per group; `e-runs`: groups of a
/// key page and two run pages. A scan over four groups reads 1 + 2 + 4 = 7
/// pages of one-page groups and 3 + 6 + 12 = 21 pages of three-page ones.
/// `main` reads 64 pages (63 for `e-runs`, whole groups), or to the end.
const PINNED: &[(&str, usize, u64, u64, u64, u64)] = &[
    ("e-inline", 0, 2, 3, 3, 3),
    ("e-inline", 238, 2, 3, 3, 3),
    ("e-inline", 271, 3, 7, 4, 4),
    ("e-inline", 2017, 3, 7, 4, 4),
    ("e-inline", 3000, 3, 7, 4, 4),
    ("e-inline", 5940, 2, 3, 3, 3),
    ("dense", 0, 1, 1, 1, 1),
    ("dense", 1442, 1, 1, 1, 1),
    ("dense", 1647, 2, 3, 2, 2),
    ("dense", 1350, 2, 3, 2, 2),
    ("dense", 2000, 2, 3, 2, 2),
    ("dense", 3940, 1, 1, 1, 1),
    ("e-runs", 0, 2, 9, 9, 9),
    ("e-runs", 299, 2, 9, 9, 9),
    ("e-runs", 341, 3, 21, 12, 12),
    ("e-runs", 1350, 2, 9, 9, 9),
    ("e-runs", 2000, 3, 21, 12, 12),
    ("e-runs", 3940, 2, 6, 6, 6),
];

/// What one short scan did and should do.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Counts {
    reads: u64,
    pages: u64,
    verifications: u64,
    inserts: u64,
}

// ───────────────────────────── table level ─────────────────────────────

struct Opened {
    t: Table2,
    cfs: CountFs,
    geo: Geometry,
    want: Vec<ModelEntry>,
    /// The group of each entry.
    gof: Vec<u32>,
}

fn open_fixture(name: &str, m: &Model) -> Opened {
    let o = topts_co(512, 0);
    let (pages, meta) = build_pages(m, &o, ID, scalar(), name);
    let (fs, path) = fs_with(&pages, &ID);
    let cfs = CountFs::new(fs);
    let t = Table2::open_with_kernels(&cfs.arc(), &path, meta.pages, ID, scalar())
        .unwrap_or_else(|e| panic!("{name}: open: {e}"));
    let geo = Geometry::of(&t);
    let want = m.entries();
    let gof: Vec<u32> = want.iter().map(|e| geo.group_of(&e.key, e.seq)).collect();
    Opened {
        t,
        cfs,
        geo,
        want,
        gof,
    }
}

/// The page set `s` in short: its count and its contiguous page ranges.
fn short_set(s: &std::collections::BTreeSet<(u32, PageClass2)>) -> String {
    let pages: Vec<u32> = s.iter().map(|p| p.0).collect();
    let mut ranges = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let mut j = i;
        while j + 1 < pages.len() && pages[j + 1] == pages[j] + 1 {
            j += 1;
        }
        ranges.push(format!("{}..={}", pages[i], pages[j]));
        i = j + 1;
    }
    format!("{} pages [{}]", pages.len(), ranges.join(", "))
}

/// One seek plus up to 100 entries from entry `p`, on a cold cache; checks
/// the entries (panics on a wrong one) and returns what the scan did, what
/// the rule says, and a mismatch description if any.
fn short_scan(f: &Opened, name: &str, p: usize) -> (Counts, Counts, Option<String>) {
    let ctx = format!("{name}: seek to entry {p} plus 100");
    let key = f.want[p].key.clone();
    let mut cache = CountCache::new();
    f.cfs.reads.clear_log();
    let checks0 = page_checks();
    let mut got = Vec::new();
    {
        let mut it = f.t.iter_cached(&mut cache);
        it.seek(&key).unwrap_or_else(|e| panic!("{ctx}: seek: {e}"));
        while got.len() < 100 {
            match it.next() {
                Ok(Some(e)) => got.push((e.key.to_vec(), e.seq, e.value.to_vec())),
                Ok(None) => break,
                Err(e) => panic!("{ctx}: next after {} entries: {e}", got.len()),
            }
        }
    }
    let verifications = page_checks() - checks0;
    let end = (p + 100).min(f.want.len());
    assert_eq!(got.len(), end - p, "{ctx}: entries yielded");
    for (i, (g, w)) in got.iter().zip(&f.want[p..end]).enumerate() {
        assert!(
            g.0 == w.key && g.1 == w.seq && g.2 == w.value,
            "{ctx}: entry {} is not the model's",
            p + i
        );
    }

    // The groups reached: the seek's, then each group the entries are in.
    let first = f.geo.seek_group(&key).expect("seek group");
    assert_eq!(first, f.gof[p], "{ctx}: test bug: seek group");
    let last = f.gof[end - 1];
    let mut ra = ReadAhead::cached(&f.geo);
    ra.seek(first);
    ra.run(first + 1, last);
    let reached = first..=last;
    let want = Counts {
        reads: ra.reads.len() as u64,
        pages: ra.pages(),
        verifications: f.geo.page_count(reached.clone()),
        inserts: f.geo.page_count(reached.clone()),
    };

    let reads = group_reads(&f.cfs.reads.log(), &f.geo, &ctx);
    let got_counts = Counts {
        reads: reads.len() as u64,
        pages: reads.iter().map(|r| r.1).sum(),
        verifications,
        inserts: cache.inserts.len() as u64,
    };
    let (inserted, want_set) = (cache.inserted(), f.geo.pages_of(reached.clone()));
    let bad = got_counts != want || reads != ra.reads || inserted != want_set;
    let detail = bad.then(|| {
        format!(
            "{ctx}: groups reached {first}..={last} ({} pages)\n    reads (first page, \
             pages): got {reads:?}, the rule {:?}\n    inserted: got {}, want {}\n    \
             counts: got {got_counts:?}\n            want {want:?}",
            f.geo.page_count(reached),
            ra.reads,
            short_set(&inserted),
            short_set(&want_set),
        )
    });
    (got_counts, want, detail)
}

/// Acceptance 1, table level: exact reads, pages, verifications and
/// inserts per short scan, on each fixture.
#[test]
fn a_short_cold_scan_reads_verifies_and_caches_what_it_reaches() {
    let mut computed = Vec::new();
    let mut failures = Vec::new();
    for (name, m) in fixtures() {
        let f = open_fixture(name, &m);
        // Group 7's first and last entries.
        let g7 = f
            .gof
            .iter()
            .position(|&g| g == 7)
            .expect("test bug: group 7");
        let g7_last = f.gof.iter().rposition(|&g| g == 7).unwrap();
        for p in starts(f.want.len(), g7, g7_last) {
            let (_, want, bad) = short_scan(&f, name, p);
            computed.push((
                name,
                p,
                want.reads,
                want.pages,
                want.verifications,
                want.inserts,
            ));
            failures.extend(bad);
        }
    }
    // The pinned counts: the fixtures' geometry by the rule.
    println!("computed short-scan counts (fixture, start, reads, pages, verifications, inserts):");
    for c in &computed {
        println!("    {c:?},");
    }
    assert_eq!(
        computed, PINNED,
        "the fixtures' expected counts changed: the fixture or the builder changed"
    );
    assert!(
        failures.is_empty(),
        "{} of {} short scans differ from the rule:\n{}",
        failures.len(),
        computed.len(),
        failures.join("\n")
    );
}

/// Acceptance 1 as written, where it agrees with the doubling rule: on the
/// `dense` fixture (100 entries over at most two groups), every page read
/// is in the groups that hold the entries or the one group after them.
#[test]
fn a_dense_short_scan_reads_at_most_one_group_beyond_its_entries() {
    let m = dense();
    let f = open_fixture("dense", &m);
    let per_group = f.want.len() / f.geo.groups() as usize;
    assert!(
        per_group >= 100,
        "test bug: dense has {per_group} entries per group"
    );
    for p in (0..f.want.len() - 100).step_by(97) {
        let key = f.want[p].key.clone();
        let mut cache = CountCache::new();
        f.cfs.reads.clear_log();
        let mut it = f.t.iter_cached(&mut cache);
        it.seek(&key).unwrap();
        for _ in 0..100 {
            it.next().unwrap().expect("an entry");
        }
        drop(it);
        let (first, last) = (f.gof[p], f.gof[p + 99]);
        let beyond_end = if last + 1 < f.geo.groups() {
            f.geo.page[last as usize + 1] + f.geo.len[last as usize + 1] as u32
        } else {
            f.geo.group_pages
        };
        for (page, pages) in group_reads(&f.cfs.reads.log(), &f.geo, "dense") {
            assert!(
                page >= f.geo.page[first as usize] && page + pages as u32 <= beyond_end,
                "dense: entry {p}: a read of pages {page}..{} passes groups {first}..={last} \
                 and the one after (pages {}..{beyond_end})",
                page + pages as u32,
                f.geo.page[first as usize]
            );
        }
    }
}

// ───────────────────────────── engine level ─────────────────────────────

fn opts() -> Options {
    opts_cache(8 << 20)
}

fn opts_cache(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

/// A store on `SimFs` with `m`'s latest versions flushed into one L0
/// table, closed.
fn engine_store(m: &Model) -> SimFs {
    let sim = SimFs::new();
    let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), opts()).expect("open");
    for (k, vs) in &m.0 {
        let (_, (_, v)) = vs.iter().next().unwrap();
        db.put(k, v).unwrap();
    }
    db.flush().unwrap();
    assert_eq!(db.shape().tables.first().copied(), Some(1), "one L0 table");
    db.close().unwrap();
    sim
}

/// Acceptance 1, engine level: `Db::scan(key, None, 100)` on a cold cache
/// reads by the rule with the limit's hint (ruling R1: the first read is
/// `hint_groups(entries, key_pages, 100)` groups, then doubling), and
/// verifies and caches only the groups it reaches (with or without the
/// merge's one peek past the 100th entry).
#[test]
fn a_short_cold_engine_scan_reads_verifies_and_caches_what_it_reaches() {
    engine_short_scans(8 << 20);
}

/// maintainer ruling 6: a store with no block cache
/// (`block_cache_bytes = 0`) also reads user scans adaptively (the
/// limit's hint, ruling R1, then doubling), not 64 pages from the start;
/// only compaction keeps 64-page reads
/// (`g3d_growth::compaction_reads_its_inputs_in_64_page_spans_from_the_first_read`).
/// The same scans as above: the reads are the rule's, and nothing is
/// cached. (Verifications are not asserted here: what the uncached path
/// counts per run page is not settled.)
#[test]
fn a_short_engine_scan_without_a_block_cache_reads_by_the_limit_hint() {
    engine_short_scans(0);
}

fn engine_short_scans(cache: u64) {
    let mut failures = Vec::new();
    for (name, m) in [("e-inline", e_inline()), ("e-runs", e_runs())] {
        let sim = engine_store(&m);
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let ts = g3c_util::assert_store_v2(&fs, name);
        let t = &ts[0];
        let geo = Geometry::of(&t.table);
        let file = table_file(t.meta.number);
        let keys: Vec<Vec<u8>> = m.0.keys().cloned().collect();
        let gof: Vec<u32> = keys
            .iter()
            .map(|k| geo.seek_group(k).expect("a key's group"))
            .collect();
        let n = keys.len();
        let hint = hint_groups(geo.entries, geo.groups(), 100);
        let epg = geo.entries as f64 / f64::from(geo.groups());
        assert!(
            (3..=6).contains(&hint),
            "test bug: {name}: {epg:.1} entries per group, a hint of {hint} groups for 100"
        );
        for p in [0usize, 1234, n / 2 + 3, n - 101, n - 30] {
            let ctx = format!("{name}: engine scan from entry {p}, limit 100, cache {cache} B");
            let log = LogFs::over(Arc::new(sim.clone()));
            let db = Db::open(log.arc(), g3c_util::dir(), opts_cache(cache)).expect("reopen");
            db.check_table_cache().unwrap();
            log.take();
            let c0 = page_checks();
            let got = db
                .scan(&keys[p], None, 100)
                .unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let verifications = page_checks() - c0;
            let end = (p + 100).min(n);
            assert_eq!(got.len(), end - p, "{ctx}: pairs");
            for (i, (k, v)) in got.iter().enumerate() {
                let (_, (_, mv)) = m.0[&keys[p + i]].iter().next().unwrap();
                assert!(
                    *k == keys[p + i] && v == mv,
                    "{ctx}: pair {i} is not the model's"
                );
            }
            let raw: Vec<(u64, u64)> = log
                .take()
                .into_iter()
                .filter(|r| r.file == file)
                .map(|r| (r.offset, r.len))
                .collect();
            let reads = group_reads(&raw, &geo, &ctx);
            let entries = db.cache_entries();
            let first = gof[p];
            // Without and with the merge's peek at entry p + 100.
            let lasts = [gof[end - 1], gof[(p + 100).min(n - 1)]];
            let mut ok = false;
            let mut wants = Vec::new();
            for &last in &lasts {
                let mut ra = ReadAhead::hinted(&geo, 100);
                ra.seek(first);
                ra.run(first + 1, last);
                let pages = geo.page_count(first..=last);
                wants.push((ra.reads.clone(), pages));
                ok |= reads == ra.reads
                    && if cache == 0 {
                        entries == 0
                    } else {
                        entries == pages && verifications == pages
                    };
            }
            if !ok {
                failures.push(format!(
                    "{ctx}: reads (first page, pages) {reads:?}, cache entries {entries}, \
                     verifications {verifications}; the rule (a first read of {hint} groups, \
                     ruling R1), without and with the peek (reads, pages reached): {wants:?}"
                ));
            }
            db.close().unwrap();
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
