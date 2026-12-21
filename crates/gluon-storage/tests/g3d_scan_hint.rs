//! Slice 041, ruling R1: an engine scan sizes each level's first read from
//! its limit.
//!
//! The rule ([`g3d_util::hint_groups`], [`g3d_util::ReadAhead::hinted`]):
//! the first read of each table iterator an engine `Db::scan(start, end,
//! limit)` seeks holds at most `ceil(limit * key_pages / entries) + 1`
//! groups (the table's footer counts) and at most 64 pages, then the size
//! doubles as before. Table-level iterators take no hint.
//!
//! - [`a_paginated_full_scan_reads_each_table_byte_about_once`]: the bench's
//!   `scanall` shape. A store of bench-shaped pairs (16-byte keys, the
//!   bench's `key(i)`; 100-byte values), settled into one level by
//!   `compact_all` (the bench's `--settle compact`), is scanned whole as
//!   successive `db.scan(start, None, 4096)` pages, each starting just
//!   after the last key returned (that key plus a zero byte, as the bench's
//!   runner does), on a cold cache: 8 MiB, and no block cache. The bytes
//!   read from table files (`*.gtb`, counted by [`g3d_util::LogFs`] from
//!   the first page on, after the store is open and every table loaded)
//!   are at most 1.05 times the table files' total length. On `0b4045e`
//!   (each page's iterators start at one group and double) the last read of
//!   each page is mostly unreached, unreached groups are not kept, and the
//!   next page reads them again: 1.466 times, 1,957 reads, at both cache
//!   sizes.
//!
//!   The test prints a model of the rule beside the measure (not
//!   asserted; the same model with the unhinted rule reproduces
//!   `0b4045e`'s measure exactly). At the bench shape (32 entries per
//!   group, so a page spans exactly 128 groups and the merge's peek lands
//!   in the 129th) ruling R1 as written (doubling after the first read)
//!   models 0.987 times with the 8 MiB cache but 1.473 times with no
//!   cache: the peek group needs a third 64-page read. With 92-byte values
//!   (about 35 entries per group, `GLUON_G3D_PAGED_VALUE=92`) it models
//!   1.077 times at both. Bounding every read, not only the first, by
//!   `hint_groups(entries, key_pages, limit - entries yielded)` models
//!   0.985 to 1.002 times at 80, 92, 100 and 110 bytes. Meeting 1.05 at
//!   every shape needs that bound (a scan that does not step a source past
//!   its last entry would fix only the bench shape's no-cache case): an
//!   maintainer decision.
//! - [`an_e_shaped_cold_scan_reads_once_per_level_it_touches`]: a seek plus
//!   100 entries on a cold cache, over a store with an L0 table (a quarter
//!   of the keys), an L1 (a quarter) and an L2 of several tables (half),
//!   interleaved, reads each table it touches once, when the groups it
//!   reaches in that table fit in the hinted first read (checked by the
//!   model; starts where they do not are skipped: none of the 40 here). On `0b4045e` the first read
//!   is one group, so a level whose part of the 100 entries spans two
//!   groups reads twice.
//!
//! Every failure message names the cache size and the scan's start.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3c_util;
mod g3d_util;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use g3d_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Options, WriteBatch};

/// The bench's page size (`gluon-bench`'s `SCAN_PAGE`).
const SCAN_PAGE: usize = 4096;

/// The most a paginated full scan may read, in table-file bytes per byte
/// of the table files (ruling R1).
const PAGED_READ_RATIO: f64 = 1.05;

/// The bench's `key(i)`: `2i` as 8 big-endian bytes, zero-padded to 16.
fn key(i: u64) -> Vec<u8> {
    let mut k = vec![0u8; 16];
    k[..8].copy_from_slice(&(2 * i).to_be_bytes());
    k
}

/// The values' length: 100, the bench's default (`GLUON_G3D_PAGED_VALUE`
/// changes it, to probe other entries-per-group shapes).
fn value_len() -> usize {
    static LEN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LEN.get_or_init(|| knob("GLUON_G3D_PAGED_VALUE", 100) as usize)
}

/// A fixed value of [`value_len`] bytes for key `i`.
fn value(i: u64) -> Vec<u8> {
    let mut v = vec![0u8; value_len()];
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for b in v.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    v
}

fn put_keys(db: &Db, keys: impl Iterator<Item = u64>) {
    let mut b = WriteBatch::new();
    for i in keys {
        b.put(&key(i), &value(i));
        if b.len() == 256 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).unwrap();
    }
}

fn dir() -> &'static Path {
    g3c_util::dir()
}

/// The store's live tables, by file name: level, geometry, smallest and
/// largest user key, file length.
struct Tables {
    by_file: BTreeMap<String, TableInfo>,
}

struct TableInfo {
    level: usize,
    geo: Geometry,
    smallest: Vec<u8>,
    largest: Vec<u8>,
    len: u64,
}

impl Tables {
    fn of(sim: &SimFs, ctx: &str) -> Tables {
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let mut by_file = BTreeMap::new();
        for t in g3c_util::assert_store_v2(&fs, ctx) {
            let file = table_file(t.meta.number);
            let len = fs
                .open(&dir().join(&file))
                .unwrap_or_else(|e| panic!("{ctx}: open {file}: {e}"))
                .len();
            let f = t.table.footer();
            by_file.insert(
                file,
                TableInfo {
                    level: t.level,
                    geo: Geometry::of(&t.table),
                    smallest: f.smallest.clone(),
                    largest: f.largest.clone(),
                    len,
                },
            );
        }
        Tables { by_file }
    }

    fn total_len(&self) -> u64 {
        self.by_file.values().map(|t| t.len).sum()
    }

    /// The tables of level `level`, in key order.
    fn level(&self, level: usize) -> Vec<(&String, &TableInfo)> {
        let mut v: Vec<_> = self.by_file.iter().filter(|t| t.1.level == level).collect();
        v.sort_by(|a, b| a.1.smallest.cmp(&b.1.smallest));
        v
    }
}

// ───────────────────────────── paginated full scan ─────────────────────────────

fn paged_opts(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

/// What the read-ahead rule (with the hint) reads, in pages, for one page
/// of a paginated scan over one level, from `(table, group)` `start` to
/// `end`, given the groups a warm cache holds. A model of the rule,
/// printed beside the measure (not asserted).
///
/// `yielded(t, g)` is how many of the page's entries lie before group `g`
/// of table `t`. With `remaining_cap`, the rule in force
/// ([`ReadAhead::load_yielded`]: ruling R1 amended, every read holds at
/// most `hint_groups(entries, key_pages, limit - yielded)` groups, and
/// ruling L4, a read with none of the limit left restarts at one group
/// and doubles uncapped); without, ruling R1 as first written (only the
/// first read is bounded by the hint).
fn model_page_reads(
    level: &[(&String, &TableInfo)],
    start: (usize, u32),
    end: (usize, u32),
    cached: &BTreeSet<(usize, u32)>,
    yielded: impl Fn(usize, u32) -> usize,
    remaining_cap: bool,
) -> u64 {
    let mut pages = 0;
    let mut prev: Option<ReadAhead<'_>> = None;
    for (t, (_, info)) in level.iter().enumerate().take(end.0 + 1).skip(start.0) {
        let geo = &info.geo;
        let mut ra = match &prev {
            None => ReadAhead::hinted(geo, SCAN_PAGE),
            Some(p) => p.next_table(geo, Handoff::ENGINE),
        };
        let lo = if t == start.0 { start.1 } else { 0 };
        let hi = if t == end.0 { end.1 } else { geo.groups() - 1 };
        for g in lo..=hi {
            if !cached.contains(&(t, g)) {
                if remaining_cap {
                    ra.load_yielded(g, yielded(t, g) as u64);
                } else {
                    ra.load(g);
                }
            }
        }
        pages += ra.pages();
        prev = Some(ra);
    }
    pages
}

/// Ruling R1: a store of `n` bench-shaped pairs in one level, scanned
/// whole in pages of 4,096 on a cold cache (8 MiB, and none), reads at
/// most 1.05 times the table files' bytes.
#[test]
fn a_paginated_full_scan_reads_each_table_byte_about_once() {
    let n = knob("GLUON_G3D_PAGED_KEYS", 1_000_000);
    let sim = SimFs::new();
    {
        let db = Db::open(Arc::new(sim.clone()), dir(), paged_opts(8 << 20)).expect("open");
        put_keys(&db, 0..n);
        db.compact_all().unwrap();
        let s = db.shape();
        assert!(
            s.tables.first().copied().unwrap_or(0) == 0
                && s.tables.iter().filter(|&&t| t > 0).count() == 1
                && s.imms == 0,
            "test bug: one level of tables, L0 empty: {s:?}"
        );
        db.close().unwrap();
    }
    let tables = Tables::of(&sim, "paged");
    let level_no = tables.by_file.values().next().expect("a table").level;
    let level = tables.level(level_no);
    let total = tables.total_len();
    let all_keys: Vec<Vec<u8>> = (0..n).map(key).collect();
    // (table index in the level, group) of each key.
    let loc: Vec<(usize, u32)> = {
        let mut t = 0;
        all_keys
            .iter()
            .map(|k| {
                while level[t].1.largest.as_slice() < k.as_slice() {
                    t += 1;
                }
                (t, level[t].1.geo.seek_group(k).expect("a key's group"))
            })
            .collect()
    };

    let mut failures = Vec::new();
    for cache in [8u64 << 20, 0] {
        let ctx = format!("paginated full scan of {n} keys, cache {} KiB", cache >> 10);
        let log = LogFs::over(Arc::new(sim.clone()));
        let db = Db::open(log.arc(), dir(), paged_opts(cache)).expect("reopen");
        db.check_table_cache().unwrap();
        log.take();

        let mut start: Vec<u8> = Vec::new();
        let (mut seen, mut pages_n) = (0usize, 0u64);
        let (mut model_pages, mut capped_pages) = (0u64, 0u64);
        let mut prev_reached: BTreeSet<(usize, u32)> = BTreeSet::new();
        loop {
            let page = db
                .scan(&start, None, SCAN_PAGE)
                .unwrap_or_else(|e| panic!("{ctx}: page {pages_n} from entry {seen}: {e}"));
            for (i, (k, v)) in page.iter().enumerate() {
                let j = seen + i;
                assert!(
                    j < all_keys.len() && *k == all_keys[j] && *v == value(j as u64),
                    "{ctx}: page {pages_n}: pair {i} (entry {j}) is not the model's"
                );
            }
            if !page.is_empty() {
                // The model: the page reaches its entries' groups and the
                // group of the entry after them (the merge's peek).
                let first = seen;
                let last = (seen + page.len()).min(all_keys.len() - 1);
                // `start` lies between the previous page's last key and
                // this page's first: the seek lands on the first's group.
                let cached = if cache > 0 {
                    prev_reached.clone()
                } else {
                    BTreeSet::new()
                };
                let page_locs = &loc[first..seen + page.len()];
                let yielded = |t: usize, g: u32| page_locs.partition_point(|&l| l < (t, g));
                model_pages +=
                    model_page_reads(&level, loc[first], loc[last], &cached, yielded, false);
                capped_pages +=
                    model_page_reads(&level, loc[first], loc[last], &cached, yielded, true);
                prev_reached = (first..=last).map(|j| loc[j]).collect();
            }
            seen += page.len();
            pages_n += 1;
            match page.last() {
                Some((last, _)) if page.len() == SCAN_PAGE => {
                    start.clear();
                    start.extend_from_slice(last);
                    start.push(0);
                }
                _ => break,
            }
        }
        assert_eq!(seen as u64, n, "{ctx}: pairs");
        let reads = log.take();
        let read_bytes: u64 = reads.iter().map(|r| r.len).sum();
        let ratio = read_bytes as f64 / total as f64;
        let group_bytes: u64 = tables
            .by_file
            .values()
            .map(|t| u64::from(t.geo.group_pages) * PS)
            .sum();
        let model_ratio = (model_pages * PS) as f64 / total as f64;
        let capped_ratio = (capped_pages * PS) as f64 / total as f64;
        let line = format!(
            "{ctx}: {pages_n} pages over {} tables: {} reads, {read_bytes} B read of {total} B of \
             table files ({group_bytes} B of groups): {ratio:.3}x (at most {PAGED_READ_RATIO}x); \
             the model of ruling R1 as written (doubling after the first read): \
             {model_ratio:.3}x; the rule in force (every read bounded by the limit left, \
             ruling L4 once none is left): {capped_ratio:.3}x (value {} B)",
            level.len(),
            reads.len(),
            value_len()
        );
        println!("{line}");
        if ratio > PAGED_READ_RATIO {
            failures.push(line);
        }
        db.close().unwrap();
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ───────────────────────────── E-shaped guard ─────────────────────────────

fn levels_opts(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.table_bytes = 512 << 10;
    o.level_base_bytes = 2 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

/// Ruling R1: a seek plus 100 entries on a cold cache reads each table it
/// touches once (one read per level whose first table it touches), when
/// the groups it reaches there fit in the hinted first read: that read
/// starts at the seek's group and holds every group the scan reaches in
/// the table (with the merge's peek). Its exact size is pinned by
/// `g3d_short_scan`'s engine tests, not here.
#[test]
fn an_e_shaped_cold_scan_reads_once_per_level_it_touches() {
    let n = 40_000u64;
    let sim = SimFs::new();
    {
        let db = Db::open(Arc::new(sim.clone()), dir(), levels_opts(8 << 20)).expect("open");
        // Half the keys into the deepest level, a quarter into L1, a
        // quarter in an L0 table: interleaved, so every scan meets all
        // three.
        put_keys(&db, (0..n).filter(|i| i % 4 < 2));
        db.compact_all().unwrap();
        put_keys(&db, (0..n).filter(|i| i % 4 == 2));
        db.flush().unwrap();
        db.compact().unwrap();
        put_keys(&db, (0..n).filter(|i| i % 4 == 3));
        db.flush().unwrap();
        let s = db.shape();
        assert!(
            s.tables.first().copied() == Some(1)
                && s.tables.iter().skip(1).filter(|&&t| t > 0).count() == 2
                && s.imms == 0,
            "test bug: an L0 table and two levels: {s:?}"
        );
        db.close().unwrap();
    }
    let tables = Tables::of(&sim, "levels");
    let levels: BTreeSet<usize> = tables.by_file.values().map(|t| t.level).collect();
    assert!(
        tables.level(*levels.iter().last().unwrap()).len() >= 3,
        "test bug: the deepest level should hold several tables"
    );
    let all: Vec<u64> = (0..n).collect();

    let mut checked = 0;
    let mut failures = Vec::new();
    for cache in [8u64 << 20, 0] {
        for p in (0..n as usize - 200).step_by(997) {
            let ctx = format!("seek to key {p} plus 100, cache {} KiB", cache >> 10);
            let start = key(all[p]);
            let got_end = p + 100;
            // The keys the merge may reach: the 100 returned and the one
            // after (its peek).
            let reach_last = key(all[got_end]);
            // Per touched table: the groups reached; the hinted model
            // must read them in one read, or this start is skipped.
            let mut touched = BTreeMap::new();
            let mut fits = true;
            for lv in &levels {
                let lt = tables.level(*lv);
                let Some(&(file, t)) = lt
                    .iter()
                    .find(|(_, t)| t.largest.as_slice() >= start.as_slice())
                else {
                    continue;
                };
                let g0 = t.geo.seek_group(&start).expect("seek group");
                // The last group reached: that of this table's first key
                // past the 100th entry's peek, or the table's last group.
                let g1 = t.geo.seek_group(&reach_last).unwrap_or(t.geo.groups() - 1);
                let in_next_table = t.largest.as_slice() < reach_last.as_slice();
                let mut ra = ReadAhead::hinted(&t.geo, 100);
                ra.seek(g0);
                ra.run(g0 + 1, g1);
                if ra.reads.len() != 1 || in_next_table {
                    fits = false;
                }
                touched.insert(file.clone(), (g0, g1, ra.reads.clone()));
            }
            if !fits {
                continue;
            }
            checked += 1;
            let log = LogFs::over(Arc::new(sim.clone()));
            let db = Db::open(log.arc(), dir(), levels_opts(cache)).expect("reopen");
            db.check_table_cache().unwrap();
            log.take();
            let got = db
                .scan(&start, None, 100)
                .unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(got.len(), 100, "{ctx}: pairs");
            for (i, (k, v)) in got.iter().enumerate() {
                assert!(
                    *k == key(all[p + i]) && *v == value(all[p + i]),
                    "{ctx}: pair {i} is not the model's"
                );
            }
            let mut per_file: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
            for r in log.take() {
                per_file.entry(r.file).or_default().push((r.offset, r.len));
            }
            // One read per touched table, from the seek's group through
            // every group the scan reaches there.
            let read_once = per_file.iter().all(|(f, r)| {
                let (Some(&(g0, g1, _)), [(off, len)]) = (touched.get(f), r.as_slice()) else {
                    return false;
                };
                let geo = &tables.by_file[f].geo;
                let reach_end = u64::from(geo.page[g1 as usize]) + geo.len[g1 as usize];
                *off == u64::from(geo.page[g0 as usize]) * PS && off + len >= reach_end * PS
            });
            let same_tables = per_file.keys().eq(touched.keys());
            if !read_once || !same_tables {
                let got: Vec<String> = per_file
                    .iter()
                    .map(|(f, r)| {
                        let geo = &tables.by_file[f].geo;
                        format!(
                            "{f} (L{}): {} reads (first page, pages) {:?}",
                            tables.by_file[f].level,
                            r.len(),
                            group_reads(r, geo, &ctx)
                        )
                    })
                    .collect();
                let want: Vec<String> = touched
                    .iter()
                    .map(|(f, (g0, g1, reads))| {
                        format!(
                            "{f} (L{}): groups {g0}..={g1}, hint {} groups: one read {reads:?}",
                            tables.by_file[f].level,
                            hint_groups(
                                tables.by_file[f].geo.entries,
                                tables.by_file[f].geo.groups(),
                                100
                            )
                        )
                    })
                    .collect();
                failures.push(format!(
                    "{ctx}:\n      got  {}\n      want {}",
                    got.join("\n           "),
                    want.join("\n           ")
                ));
            }
            db.close().unwrap();
        }
    }
    assert!(
        checked >= 40,
        "test bug: only {checked} starts fit the hinted read"
    );
    assert!(
        failures.is_empty(),
        "{} of {checked} cold E-shaped scans read a table more than once (or another \
         table):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
