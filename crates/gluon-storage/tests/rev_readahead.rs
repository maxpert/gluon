//! Slice 048b, ruling R6 (`the design notes`
//! §10): `DbIter`'s read-ahead size, forward and reverse, pinned at the
//! engine level (a store on `SimFs` behind `g3d_util::LogFs`, which logs
//! every table read).
//!
//! # The pinned rule
//!
//! R6 says "size `DbIter`'s read-ahead (forward and reverse) the way
//! `Db::scan` sizes its own", and asks for a test that pins the pages per
//! read and the growth cap for both directions. `Db::scan` sizes its reads
//! from its limit (slice 041 ruling R1: a first read of `hint_groups`
//! groups, each read capped by what the limit still asks for); once the
//! limit is spent (ruling L4) its reads are one group, then doubling with
//! no hint cap, up to `READAHEAD_PAGES` pages. A `DbIter` has no limit, so
//! the only `Db::scan` rule that applies to it as written is the
//! limit-less one. This file pins that, from the constants below:
//!
//! - the first read after a seek (any of the four), and after a direction
//!   switch (R5: "read-ahead restarts at one group"), holds
//!   [`FIRST_GROUPS`] group;
//! - each further miss reads [`GROWTH`] times as many groups, up to
//!   [`CAP_PAGES`] pages (a group longer than that is read whole);
//! - forward, a read starts at the group needed and runs up; reverse
//!   (R4), it is one ascending block that **ends** at the group needed,
//!   so reverse reads go at descending offsets;
//! - a level hands the size from one table to the next (R2: "as
//!   forward").
//!
//! **Open (for the maintainer):** if R6 means a different first size for
//! a limit-less iterator (for example a fixed hint), change
//! [`FIRST_GROUPS`]; every expectation here derives from these three
//! constants. The forward tests pass on the base (they pin 048a's
//! behaviour, which is already this rule); the reverse ones fail on the
//! red commit's stubs.
//!
//! Fixture: 12,000 keys of 16 bytes with 100-byte values (the YCSB E shape
//! of the head-to-head: about 350 one-page groups), flushed into one
//! table, or compacted into a level of several tables. Block cache 8 MiB
//! (cold after a reopen) and none (ruling 6 of slice 041: the same
//! adaptive rule, from the files).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rev_readahead`.

mod g3c_util;
mod g3d_util;

use std::sync::Arc;

use g3d_util::{Geometry, LogFs, group_reads, table_file};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, DbIter, IterOptions, Options};

/// The first read after a seek or a direction switch, in groups.
const FIRST_GROUPS: u64 = 1;
/// Each further read's size in groups, as a multiple of the one before.
const GROWTH: u64 = 2;
/// The largest read in pages (`READAHEAD_PAGES`), unless one group is
/// longer.
const CAP_PAGES: u64 = 64;

const N: usize = 12_000;
const CACHES: [u64; 2] = [8 << 20, 0];

fn key(i: usize) -> Vec<u8> {
    format!("user{i:012}").into_bytes()
}

fn value(i: usize) -> Vec<u8> {
    let mut rng = SimRng::new(0x048B_6A00 ^ i as u64);
    (0..100).map(|_| rng.next_u64() as u8).collect()
}

fn opts(cache: u64, table_bytes: Option<u64>) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    if let Some(t) = table_bytes {
        o.table_bytes = t;
    }
    o
}

/// A closed store holding the fixture: one L0 table (`table_bytes`
/// `None`), or a level of tables of about `table_bytes` (compacted).
fn store(table_bytes: Option<u64>) -> SimFs {
    let sim = SimFs::new();
    let db = Db::open(
        Arc::new(sim.clone()),
        g3c_util::dir(),
        opts(8 << 20, table_bytes),
    )
    .expect("open");
    for i in 0..N {
        db.put(&key(i), &value(i)).unwrap();
    }
    db.flush().unwrap();
    if table_bytes.is_some() {
        db.compact_all().unwrap();
    }
    db.close().unwrap();
    sim
}

/// One table of the store: its file name and geometry.
struct T {
    file: String,
    geo: Geometry,
}

/// The store's tables, in key order.
fn tables(sim: &SimFs, ctx: &str) -> Vec<T> {
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let mut ts: Vec<T> = g3c_util::assert_store_v2(&fs, ctx)
        .into_iter()
        .map(|t| T {
            file: table_file(t.meta.number),
            geo: Geometry::of(&t.table),
        })
        .collect();
    ts.sort_by(|a, b| a.geo.last[0].0.cmp(&b.geo.last[0].0));
    ts
}

/// The pinned rule over one table's groups, in one direction.
#[derive(Debug, Clone)]
struct Rule<'g> {
    geo: &'g Geometry,
    rev: bool,
    span: Option<(u32, u32)>,
    size: u64,
    reads: Vec<(u32, u64)>,
}

impl<'g> Rule<'g> {
    fn new(geo: &'g Geometry, rev: bool) -> Rule<'g> {
        Rule {
            geo,
            rev,
            span: None,
            size: FIRST_GROUPS,
            reads: Vec::new(),
        }
    }

    /// The next table of a level, given the size this one reached.
    fn next_table<'h>(&self, geo: &'h Geometry) -> Rule<'h> {
        Rule {
            size: self.size,
            ..Rule::new(geo, self.rev)
        }
    }

    fn in_span(&self, o: u32) -> bool {
        self.span.is_some_and(|(lo, hi)| (lo..hi).contains(&o))
    }

    /// A miss at group `o` (cold: every group outside the span).
    fn load(&mut self, o: u32) {
        if self.in_span(o) {
            return;
        }
        let n = self.geo.groups() as i64;
        let (mut count, mut pages) = (0u64, 0u64);
        let (mut lo, mut hi) = (o, o);
        let mut e = o as i64;
        while (0..n).contains(&e) && count < self.size {
            let l = self.geo.len[e as usize];
            if count > 0 && pages + l > CAP_PAGES {
                break;
            }
            count += 1;
            pages += l;
            lo = lo.min(e as u32);
            hi = hi.max(e as u32);
            e += if self.rev { -1 } else { 1 };
        }
        self.reads.push((self.geo.page[lo as usize], pages));
        self.span = Some((lo, hi + 1));
        self.size = self.size.saturating_mul(GROWTH).min(CAP_PAGES);
    }

    /// A seek (or a switch) landing in group `o`.
    fn seek(&mut self, o: u32) {
        if !self.in_span(o) {
            self.size = FIRST_GROUPS;
        }
        self.load(o);
    }

    /// Loads groups from `a` to `b` in the rule's direction (`a` first).
    fn walk(&mut self, a: u32, b: u32) {
        if self.rev {
            for o in (b..=a).rev() {
                self.load(o);
            }
        } else {
            for o in a..=b {
                self.load(o);
            }
        }
    }

    fn sizes(&self) -> Vec<u64> {
        self.reads.iter().map(|r| r.1).collect()
    }
}

/// The reads `log` made of table `t`, as `(first page, pages)`.
fn reads_of(log: &LogFs, t: &T, ctx: &str) -> Vec<(u32, u64)> {
    let raw: Vec<(u64, u64)> = log
        .take()
        .into_iter()
        .filter(|r| r.file == t.file)
        .map(|r| (r.offset, r.len))
        .collect();
    group_reads(&raw, &t.geo, ctx)
}

fn open(sim: &SimFs, cache: u64) -> (LogFs, Db) {
    let log = LogFs::over(Arc::new(sim.clone()));
    let db = Db::open(log.arc(), g3c_util::dir(), opts(cache, None)).expect("reopen");
    db.check_table_cache().unwrap();
    log.take();
    (log, db)
}

fn iter(db: &Db) -> DbIter<'_> {
    db.iter(IterOptions::default()).expect("iter")
}

/// Steps `it` `n` times forward (or back), checking each key.
fn steps(it: &mut DbIter<'_>, from: usize, n: usize, rev: bool, ctx: &str) {
    for s in 0..=n {
        let i = if rev { from - s } else { from + s };
        assert_eq!(
            it.key().map(<[u8]>::to_vec),
            Some(key(i)),
            "{ctx}: step {s}: the key"
        );
        if s < n {
            if rev {
                it.prev().unwrap_or_else(|e| panic!("{ctx}: prev: {e}"));
            } else {
                it.next().unwrap_or_else(|e| panic!("{ctx}: next: {e}"));
            }
        }
    }
}

/// The group of entry `i` (one version per key).
fn gof(geo: &Geometry, i: usize) -> u32 {
    geo.seek_group(&key(i)).expect("a key's group")
}

/// Whether `reads` are the rule's from a seek at entry `p` through `n`
/// steps (the last group reached is that of the last entry, or of the
/// entry after it when the merge peeks one further).
fn short_ok(geo: &Geometry, reads: &[(u32, u64)], p: usize, n: usize, rev: bool) -> (bool, String) {
    let entry = |i: isize| -> Option<usize> { (0..N as isize).contains(&i).then_some(i as usize) };
    let step = if rev { -1isize } else { 1 };
    let ends: Vec<usize> = [n as isize, n as isize + 1]
        .iter()
        .filter_map(|&s| entry(p as isize + step * s))
        .collect();
    let mut wants = Vec::new();
    for e in ends {
        let mut r = Rule::new(geo, rev);
        r.seek(gof(geo, p));
        r.walk(gof(geo, p), gof(geo, e));
        if r.reads == reads {
            return (true, String::new());
        }
        wants.push(r.reads);
    }
    (
        false,
        format!("the rule, without and with a peek: {wants:?}"),
    )
}

// ───────────────────────────── short walks ─────────────────────────────

/// `seek(random)` + 99 × `next` (048a's `iter_e`): the reads are the
/// pinned rule's from the seek's group.
#[test]
fn a_forward_short_walk_reads_by_the_pinned_rule() {
    let sim = store(None);
    let ts = tables(&sim, "one table");
    assert_eq!(ts.len(), 1, "test bug: one table");
    let t = &ts[0];
    assert!(t.geo.groups() > 300, "test bug: {} groups", t.geo.groups());
    let mut failures = Vec::new();
    for cache in CACHES {
        for p in [0usize, 1234, N / 2 + 3, N - 101, N - 30] {
            let (log, db) = open(&sim, cache);
            let n = 99.min(N - 1 - p);
            let ctx = format!("cache {cache}: seek(entry {p}) + {n} next");
            {
                let mut it = iter(&db);
                it.seek(&key(p)).unwrap();
                steps(&mut it, p, n, false, &ctx);
            }
            let reads = reads_of(&log, t, &ctx);
            let (ok, want) = short_ok(&t.geo, &reads, p, n, false);
            if !ok {
                failures.push(format!(
                    "{ctx}: reads (first page, pages) {reads:?}; {want}"
                ));
            }
            db.close().unwrap();
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `seek_for_prev(random)` + 99 × `prev` (the `rev_e` cell): the reads
/// mirror the rule, each ending at the group needed, at descending
/// offsets.
#[test]
fn a_reverse_short_walk_reads_by_the_mirrored_rule() {
    let sim = store(None);
    let ts = tables(&sim, "one table");
    let t = &ts[0];
    let mut failures = Vec::new();
    for cache in CACHES {
        for p in [N - 1, N - 1235, N / 2 - 3, 100, 30] {
            let (log, db) = open(&sim, cache);
            let n = 99.min(p);
            let ctx = format!("cache {cache}: seek_for_prev(entry {p}) + {n} prev");
            {
                let mut it = iter(&db);
                it.seek_for_prev(&key(p)).unwrap();
                steps(&mut it, p, n, true, &ctx);
            }
            let reads = reads_of(&log, t, &ctx);
            let (ok, want) = short_ok(&t.geo, &reads, p, n, true);
            if !ok {
                failures.push(format!(
                    "{ctx}: reads (first page, pages) {reads:?}; {want}"
                ));
            }
            db.close().unwrap();
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ───────────────────────────── full walks ─────────────────────────────

/// A full walk each way: the rule's reads, sizes 1, 2, 4, ... up to the
/// cap, the cap reached and never passed, and the same pages read in
/// total in both directions.
#[test]
fn full_walks_grow_to_the_cap_in_both_directions() {
    let sim = store(None);
    let ts = tables(&sim, "one table");
    let t = &ts[0];
    let n = t.geo.groups();
    for cache in CACHES {
        let mut totals = Vec::new();
        for rev in [false, true] {
            let ctx = format!(
                "cache {cache}: a full {} walk",
                if rev { "reverse" } else { "forward" }
            );
            let (log, db) = open(&sim, cache);
            {
                let mut it = iter(&db);
                if rev {
                    it.seek_to_last().unwrap();
                    steps(&mut it, N - 1, N - 1, true, &ctx);
                    it.prev().unwrap();
                } else {
                    it.seek_to_first().unwrap();
                    steps(&mut it, 0, N - 1, false, &ctx);
                    it.next().unwrap();
                }
                assert!(!it.valid(), "{ctx}: valid past the end");
            }
            let reads = reads_of(&log, t, &ctx);
            let mut r = Rule::new(&t.geo, rev);
            if rev {
                r.seek(n - 1);
                r.walk(n - 1, 0);
            } else {
                r.seek(0);
                r.walk(0, n - 1);
            }
            let sizes: Vec<u64> = reads.iter().map(|r| r.1).collect();
            assert_eq!(
                r.sizes()[..8],
                [1, 2, 4, 8, 16, 32, 64, 64],
                "test bug: the rule"
            );
            assert!(
                sizes.iter().all(|&s| s <= CAP_PAGES),
                "{ctx}: a read over {CAP_PAGES} pages: {sizes:?}"
            );
            assert_eq!(
                reads,
                r.reads,
                "{ctx}: reads (first page, pages); sizes {sizes:?}, the rule's {:?}",
                r.sizes()
            );
            if rev {
                assert!(
                    reads.windows(2).all(|w| w[1].0 < w[0].0),
                    "{ctx}: reverse reads not at descending offsets"
                );
            }
            totals.push(sizes.iter().sum::<u64>());
            db.close().unwrap();
        }
        assert_eq!(
            totals[0], totals[1],
            "cache {cache}: pages read forward and reverse"
        );
    }
}

// ───────────────────────────── seeks and switches ─────────────────────────────

/// After a long walk (reads at the cap), a seek outside what was read
/// starts again at [`FIRST_GROUPS`], in each direction and across
/// directions (a forward walk then `seek_for_prev`, a reverse walk then
/// `seek`).
#[test]
fn a_seek_restarts_the_size_in_both_directions() {
    let sim = store(None);
    let ts = tables(&sim, "one table");
    let t = &ts[0];
    let mut failures = Vec::new();
    // (first walk reverse?, second walk reverse?)
    for (rev1, rev2) in [(false, false), (true, true), (false, true), (true, false)] {
        for cache in CACHES {
            let ctx = format!(
                "cache {cache}: a long {} walk, then a {}",
                if rev1 { "reverse" } else { "forward" },
                if rev2 { "seek_for_prev" } else { "seek" }
            );
            let (log, db) = open(&sim, cache);
            let mut it = iter(&db);
            // 3,000 entries: about 85 groups, reads at the cap.
            let (p1, p2) = if rev1 { (N - 1, 2000) } else { (0, N - 2000) };
            if rev1 {
                it.seek_for_prev(&key(p1)).unwrap();
            } else {
                it.seek(&key(p1)).unwrap();
            }
            steps(&mut it, p1, 3000, rev1, &ctx);
            let first = reads_of(&log, t, &ctx);
            assert!(
                first.iter().any(|r| r.1 == CAP_PAGES),
                "{ctx}: the first walk never reached the cap: {first:?}"
            );
            if rev2 {
                it.seek_for_prev(&key(p2)).unwrap();
            } else {
                it.seek(&key(p2)).unwrap();
            }
            steps(&mut it, p2, 200, rev2, &ctx);
            drop(it);
            let reads = reads_of(&log, t, &ctx);
            let (ok, want) = short_ok(&t.geo, &reads, p2, 200, rev2);
            if !ok {
                failures.push(format!(
                    "{ctx}: reads after the seek (first page, pages) {reads:?}; {want}"
                ));
            }
            db.close().unwrap();
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// R5: "read-ahead restarts at one group" on a direction switch. Through
/// the cache: `seek(entry p)` + 3,000 × `next` (reads grow to the cap),
/// then `prev` back past entry `p`. The groups the forward walk reached
/// are cached (no reads); the first miss, the group before `p`'s, reads
/// [`FIRST_GROUPS`] group ending there, then the sizes grow by the rule.
/// And the mirror: `seek_for_prev` + 3,000 × `prev`, then `next` past the
/// start.
#[test]
fn a_direction_switch_restarts_the_size() {
    let sim = store(None);
    let ts = tables(&sim, "one table");
    let t = &ts[0];
    let mut failures = Vec::new();
    for rev1 in [false, true] {
        let cache = 8 << 20;
        let p = if rev1 { N - 4000 } else { 4000 };
        let ctx = format!(
            "cache {cache}: {} from entry {p}, 3000 steps, then switch and 3500 back",
            if rev1 { "reverse" } else { "forward" }
        );
        let (log, db) = open(&sim, cache);
        let mut it = iter(&db);
        if rev1 {
            it.seek_for_prev(&key(p)).unwrap();
        } else {
            it.seek(&key(p)).unwrap();
        }
        steps(&mut it, p, 3000, rev1, &ctx);
        log.take();
        let at = if rev1 { p - 3000 } else { p + 3000 };
        if rev1 {
            it.next().unwrap();
        } else {
            it.prev().unwrap();
        }
        let back = if rev1 { at + 1 } else { at - 1 };
        steps(&mut it, back, 3499, !rev1, &ctx);
        drop(it);
        let reads = reads_of(&log, t, &ctx);
        // The first group the switched walk misses: the one past `p`'s.
        let g = gof(&t.geo, p);
        let a = if rev1 { g + 1 } else { g - 1 };
        let end = if rev1 { back + 3499 } else { back - 3499 };
        let peek = if rev1 { end + 1 } else { end - 1 };
        let mut wants = Vec::new();
        let mut ok = false;
        for e in [end, peek] {
            let mut r = Rule::new(&t.geo, !rev1);
            r.seek(a);
            r.walk(a, gof(&t.geo, e));
            ok |= r.reads == reads;
            wants.push(r.reads);
        }
        if !ok {
            failures.push(format!(
                "{ctx}: reads after the switch (first page, pages) {reads:?}; the rule, \
                 starting at {FIRST_GROUPS} group past entry {p}'s group {g}, without and with \
                 a peek: {wants:?}"
            ));
        }
        db.close().unwrap();
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ───────────────────────────── a level ─────────────────────────────

/// A full walk each way over a level of several tables: each table's
/// reads are the rule's, the first table starting at [`FIRST_GROUPS`]
/// and each next one at the size the table before reached (R2: the
/// read-ahead state is handed from table to table, as forward).
#[test]
fn a_level_hands_the_size_over_in_both_directions() {
    let sim = store(Some(192 << 10));
    let ts = tables(&sim, "a level");
    assert!(ts.len() >= 4, "test bug: {} tables", ts.len());
    for t in &ts[..ts.len() - 1] {
        assert!(
            t.geo.groups() >= 8,
            "test bug: a table of {} groups",
            t.geo.groups()
        );
    }
    let mut failures = Vec::new();
    for cache in CACHES {
        for rev in [false, true] {
            let ctx = format!(
                "cache {cache}: a full {} walk over {} tables",
                if rev { "reverse" } else { "forward" },
                ts.len()
            );
            let log = LogFs::over(Arc::new(sim.clone()));
            let db =
                Db::open(log.arc(), g3c_util::dir(), opts(cache, Some(192 << 10))).expect("reopen");
            db.check_table_cache().unwrap();
            log.take();
            {
                let mut it = iter(&db);
                if rev {
                    it.seek_to_last().unwrap();
                    steps(&mut it, N - 1, N - 1, true, &ctx);
                } else {
                    it.seek_to_first().unwrap();
                    steps(&mut it, 0, N - 1, false, &ctx);
                }
            }
            let all = log.take();
            let order: Vec<&T> = if rev {
                ts.iter().rev().collect()
            } else {
                ts.iter().collect()
            };
            let mut prev: Option<Rule<'_>> = None;
            for (i, t) in order.iter().enumerate() {
                let raw: Vec<(u64, u64)> = all
                    .iter()
                    .filter(|r| r.file == t.file)
                    .map(|r| (r.offset, r.len))
                    .collect();
                let reads = group_reads(&raw, &t.geo, &ctx);
                let n = t.geo.groups();
                let mut r = match &prev {
                    None => Rule::new(&t.geo, rev),
                    Some(p) => p.next_table(&t.geo),
                };
                if rev {
                    r.walk(n - 1, 0);
                } else {
                    r.walk(0, n - 1);
                }
                if reads != r.reads {
                    failures.push(format!(
                        "{ctx}: table {i} of the walk ({}): read sizes {:?}, the rule's {:?}",
                        t.file,
                        reads.iter().map(|r| r.1).collect::<Vec<_>>(),
                        r.sizes()
                    ));
                }
                prev = Some(r);
            }
            db.close().unwrap();
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
