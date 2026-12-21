//! Slice 041, review rulings L4 and L1: an engine scan source's reads once
//! its limit's hint is spent, and the hand-over of the read state from one
//! table of a level to the next.
//!
//! The rule in force ([`g3d_util::source_reads`], see `g3d_util`'s module
//! docs): each engine scan source counts `yielded`, every entry its table
//! iterators returned (shadowed versions and tombstones included), across
//! a level's tables. While `left = limit - yielded > 0` every read holds at
//! most `hint_groups(entries, key_pages, left)` groups (ruling R1,
//! amended). **Ruling L4:** once `left` is 0 and the source still reads,
//! the hint is spent: that read is 1 group, and the reads after it double
//! (1, 2, 4, ...) up to 64 pages, with no hint cap. A level hands its read
//! size, its `yielded` and the spent hint from table to table (L1).
//!
//! - [`a_spent_hint_reads_double_past_dead_entries`] (L4): a store whose
//!   bottom level (several 512 KiB tables) holds 50,500 keys, of which
//!   the first 50,000 are deleted by an L0 table of 50,000 tombstones.
//!   `scan(key(0), None, 100)` on a cold cache, with an 8 MiB block cache
//!   and with none, returns keys 50,000 to 50,099 after both sources
//!   yielded 50,000 dead entries. Each source's reads are the rule's
//!   exactly (the L0 table: one table; the level: across its tables), and
//!   their count is at most `9 + ceil(pages / 64) + tables` per source.
//!   On `4cfab7c` every read after the hint is spent holds one group
//!   (`hint_groups(_, _, 0)` = 1): one read per group.
//! - [`a_level_hands_yielded_and_read_size_to_the_next_table`] (L1): a
//!   level of 64 KiB tables, dense (8-byte values) then sparse (400-byte
//!   values); a scan of 300 entries that starts in the last groups of a
//!   table spans several. The reads on every table it touches are the
//!   rule's exactly. The test checks that its starts tell the rule from a
//!   level that drops `yielded` (the next table's reads capped by the
//!   whole limit's hint: larger) and from one that drops the read size
//!   (the next table starts at its own hint: larger, as the sparse
//!   tables' hint exceeds the dense table's doubled size) on the second
//!   or third table the scan touches.
//!
//! Every failure message names the cache size and the scan's start.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3c_util;
mod g3d_util;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use g3d_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::table2::READAHEAD_PAGES;
use gluon_storage::{Db, Options, WriteBatch};

/// The bench's `key(i)`: `2i` as 8 big-endian bytes, zero-padded to 16.
fn key(i: u64) -> Vec<u8> {
    let mut k = vec![0u8; 16];
    k[..8].copy_from_slice(&(2 * i).to_be_bytes());
    k
}

/// A fixed value of `len` bytes for key `i`.
fn value(i: u64, len: usize) -> Vec<u8> {
    let mut v = vec![0u8; len];
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for b in v.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    v
}

fn write_all(db: &Db, ops: impl Iterator<Item = (u64, Option<usize>)>) {
    let mut b = WriteBatch::new();
    for (i, v) in ops {
        match v {
            Some(len) => b.put(&key(i), &value(i, len)),
            None => b.delete(&key(i)),
        };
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

fn opts(table_bytes: u64, cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.table_bytes = table_bytes;
    o.level_base_bytes = 2 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

/// One live table: its file, level, geometry, entry count per group and
/// key bounds.
struct Info {
    file: String,
    level: usize,
    geo: Geometry,
    counts: Vec<u64>,
    smallest: Vec<u8>,
}

/// The store's live tables, by level, each level in key order.
fn tables(sim: &SimFs, ctx: &str) -> BTreeMap<usize, Vec<Info>> {
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let mut out: BTreeMap<usize, Vec<Info>> = BTreeMap::new();
    for t in g3c_util::assert_store_v2(&fs, ctx) {
        let geo = Geometry::of(&t.table);
        let counts = entry_counts(&t.table, &geo);
        let f = t.table.footer();
        out.entry(t.level).or_default().push(Info {
            file: table_file(t.meta.number),
            level: t.level,
            geo,
            counts,
            smallest: f.smallest.clone(),
        });
    }
    for l in out.values_mut() {
        l.sort_by(|a, b| a.smallest.cmp(&b.smallest));
    }
    out
}

/// Reads per table file, each `(first page, pages)` of its group region.
type FileReads = BTreeMap<String, Vec<(u32, u64)>>;

/// A key and its value, as `Db::scan` returns them.
type Pair = (Vec<u8>, Vec<u8>);

/// The reads of a cold `db.scan(start, None, limit)` on a store reopened
/// over `sim` with `cache`, per table file, as `(first page, pages)` of
/// its group region; and the pairs returned.
fn cold_scan(
    sim: &SimFs,
    o: Options,
    infos: &[&Info],
    start: &[u8],
    limit: usize,
    ctx: &str,
) -> (FileReads, Vec<Pair>) {
    let log = LogFs::over(Arc::new(sim.clone()));
    let db = Db::open(log.arc(), dir(), o).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    db.check_table_cache().unwrap();
    log.take();
    let got = db
        .scan(start, None, limit)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let mut raw: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    for r in log.take() {
        raw.entry(r.file).or_default().push((r.offset, r.len));
    }
    db.close().unwrap();
    let mut out = BTreeMap::new();
    for (f, r) in raw {
        let info = infos
            .iter()
            .find(|i| i.file == f)
            .unwrap_or_else(|| panic!("{ctx}: a read of {f}, not a live table"));
        let g = group_reads(&r, &info.geo, ctx);
        if !g.is_empty() {
            out.insert(f, g);
        }
    }
    (out, got)
}

/// What one source of a scan reads, by the rule (`h`), on the tables it
/// touches: `level` from table `t0` on, the seek in group `g0` (`skip`
/// entries before the key), `pull` entries yielded in all.
#[allow(clippy::too_many_arguments)]
fn model(
    level: &[Info],
    t0: usize,
    g0: u32,
    skip: u64,
    pull: u64,
    limit: usize,
    h: Handoff,
) -> FileReads {
    let tail = &level[t0..];
    let counts: Vec<Vec<u64>> = tail.iter().map(|i| i.counts.clone()).collect();
    let loads = source_loads(&counts, g0, skip, pull);
    let geos: Vec<&Geometry> = tail.iter().take(loads.len()).map(|i| &i.geo).collect();
    let reads = source_reads(&geos, &loads, limit, h);
    tail.iter()
        .zip(reads)
        .map(|(i, r)| (i.file.clone(), r))
        .collect()
}

/// Each table's read sizes in pages, runs of one size as `size x count`.
fn sizes(r: &FileReads, level: &[Info]) -> String {
    level
        .iter()
        .filter_map(|i| {
            r.get(&i.file).map(|v| {
                let mut runs: Vec<(u64, usize)> = Vec::new();
                for &(_, n) in v {
                    match runs.last_mut() {
                        Some((s, c)) if *s == n => *c += 1,
                        _ => runs.push((n, 1)),
                    }
                }
                let runs: Vec<String> = runs
                    .iter()
                    .map(|&(s, c)| {
                        if c == 1 {
                            s.to_string()
                        } else {
                            format!("{s} x{c}")
                        }
                    })
                    .collect();
                format!(
                    "{} (L{}): {} reads [{}]",
                    i.file,
                    i.level,
                    v.len(),
                    runs.join(", ")
                )
            })
        })
        .collect::<Vec<_>>()
        .join("\n           ")
}

// ───────────────────────────── L4 ─────────────────────────────

/// Live keys after the dead ones.
const DEAD: u64 = 50_000;
const KEYS: u64 = 50_500;
const VALUE: usize = 100;

/// Ruling L4: a cold `scan(key(0), None, 100)` over 50,000 dead entries in
/// each of two sources (an L0 table of tombstones; a level of several
/// tables of the values they shadow) reads by the spent-hint rule: 1, 2,
/// 4, ... groups up to 64 pages once each source has yielded 100 entries,
/// exactly the model's reads, at most `9 + ceil(pages / 64) + tables`
/// reads per source. With an 8 MiB block cache and with none.
#[test]
fn a_spent_hint_reads_double_past_dead_entries() {
    let sim = SimFs::new();
    {
        let db = Db::open(Arc::new(sim.clone()), dir(), opts(512 << 10, 8 << 20)).expect("open");
        write_all(&db, (0..KEYS).map(|i| (i, Some(VALUE))));
        db.compact_all().unwrap();
        db.close().unwrap();
    }
    {
        // The tombstones in one L0 table.
        let db = Db::open(Arc::new(sim.clone()), dir(), opts(64 << 20, 8 << 20)).expect("open");
        write_all(&db, (0..DEAD).map(|i| (i, None)));
        db.flush().unwrap();
        let s = db.shape();
        assert!(
            s.tables.first().copied() == Some(1)
                && s.tables.iter().skip(1).filter(|&&t| t > 0).count() == 1
                && s.imms == 0,
            "test bug: one L0 table over one level: {s:?}"
        );
        db.close().unwrap();
    }
    let all = tables(&sim, "spent hint");
    let l0 = &all[&0];
    let (&ln_no, ln) = all.iter().find(|(l, _)| **l > 0).expect("a level");
    assert!(
        ln.len() >= 3,
        "test bug: the level should hold several tables, not {}",
        ln.len()
    );
    assert_eq!(l0[0].geo.entries, DEAD, "test bug: L0 entries");
    let infos: Vec<&Info> = all.values().flatten().collect();

    // The L0 source yields all its tombstones; the level yields the 50,000
    // dead entries, the 100 returned and (with the merge's peek) one more.
    let l0_model = model(l0, 0, 0, 0, u64::MAX, 100, Handoff::ENGINE);
    let ln_models =
        [DEAD + 100, DEAD + 101].map(|pull| model(ln, 0, 0, 0, pull, 100, Handoff::ENGINE));
    // The fixture spends both hints early, and the doubling reaches 64
    // pages in each source.
    for m in std::iter::once(&l0_model).chain(&ln_models) {
        let s: Vec<u64> = m.values().flatten().map(|r| r.1).collect();
        assert!(
            s.len() > 8 && s.contains(&1) && s.contains(&READAHEAD_PAGES),
            "test bug: the rule's sizes {s:?}"
        );
    }
    let l0_pages: u64 = l0[0].geo.group_pages.into();
    let ln_pages: u64 = ln.iter().map(|i| u64::from(i.geo.group_pages)).sum();
    let bound = |pages: u64, tables: u64| 9 + pages.div_ceil(READAHEAD_PAGES) + tables;

    let mut failures = Vec::new();
    for cache in [8u64 << 20, 0] {
        let ctx = format!(
            "scan(key(0), None, 100) over {DEAD} dead entries, cache {} KiB",
            cache >> 10
        );
        let (got_reads, got) = cold_scan(&sim, opts(512 << 10, cache), &infos, &key(0), 100, &ctx);
        assert_eq!(got.len(), 100, "{ctx}: pairs");
        for (j, (k, v)) in got.iter().enumerate() {
            let i = DEAD + j as u64;
            assert!(
                *k == key(i) && *v == value(i, VALUE),
                "{ctx}: pair {j} is not key {i}'s"
            );
        }
        let l0_got: FileReads = got_reads
            .iter()
            .filter(|(f, _)| l0.iter().any(|i| &i.file == *f))
            .map(|(f, r)| (f.clone(), r.clone()))
            .collect();
        let ln_got: FileReads = got_reads
            .iter()
            .filter(|(f, _)| ln.iter().any(|i| &i.file == *f))
            .map(|(f, r)| (f.clone(), r.clone()))
            .collect();
        let count = |m: &FileReads| -> u64 { m.values().map(|v| v.len() as u64).sum() };
        let (n0, nn) = (count(&l0_got), count(&ln_got));
        let (b0, bn) = (bound(l0_pages, 1), bound(ln_pages, ln.len() as u64));
        if l0_got != l0_model {
            failures.push(format!(
                "{ctx}: the L0 table of {DEAD} tombstones ({} groups, {l0_pages} pages): \
                 {n0} reads (at most {b0})\n      got  {}\n      want {}",
                l0[0].geo.groups(),
                sizes(&l0_got, l0),
                sizes(&l0_model, l0)
            ));
        }
        if !ln_models.contains(&ln_got) {
            failures.push(format!(
                "{ctx}: L{ln_no} ({} tables, {ln_pages} pages): {nn} reads (at most {bn})\n      \
                 got  {}\n      want {}\n      or   {}",
                ln.len(),
                sizes(&ln_got, ln),
                sizes(&ln_models[0], ln),
                sizes(&ln_models[1], ln)
            ));
        }
        if n0 > b0 || nn > bn {
            failures.push(format!(
                "{ctx}: read counts L0 {n0} (at most {b0}), L{ln_no} {nn} (at most {bn})"
            ));
        }
        println!(
            "{ctx}: L0 {n0} reads of {l0_pages} pages, L{ln_no} {nn} reads of {} tables \
             ({ln_pages} pages)",
            ln.len()
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ───────────────────────────── L1 ─────────────────────────────

const DENSE: u64 = 8_000;
const SPARSE: u64 = 2_000;
const DENSE_VALUE: usize = 8;
const SPARSE_VALUE: usize = 400;
const L1_LIMIT: usize = 300;

fn l1_value(i: u64) -> Vec<u8> {
    value(i, if i < DENSE { DENSE_VALUE } else { SPARSE_VALUE })
}

/// Ruling L1: a level hands its `yielded` and its read size from table to
/// table. Cold scans of 300 entries from the last groups of a table, over
/// a level of 64 KiB tables (dense, then sparse), read exactly the rule's
/// reads on every table they touch, with an 8 MiB block cache and with
/// none; the starts are chosen (and checked) so that a level dropping
/// either would read otherwise on the second or third table.
#[test]
fn a_level_hands_yielded_and_read_size_to_the_next_table() {
    let sim = SimFs::new();
    {
        let db = Db::open(Arc::new(sim.clone()), dir(), opts(64 << 10, 8 << 20)).expect("open");
        write_all(
            &db,
            (0..DENSE + SPARSE)
                .map(|i| (i, Some(if i < DENSE { DENSE_VALUE } else { SPARSE_VALUE }))),
        );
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
    let all = tables(&sim, "hand-off");
    let level = all.values().next().expect("a level");
    let infos: Vec<&Info> = level.iter().collect();
    let all_keys: Vec<u64> = (0..DENSE + SPARSE).collect();

    // Candidate starts: the first key of each of the last three groups of
    // each table; kept when the scan touches at least three tables and a
    // mutant's reads differ from the rule's on the second or third.
    struct Start {
        t0: usize,
        g0: u32,
        first: u64,
        want: [FileReads; 2],
        caught: (bool, bool),
    }
    let mut starts = Vec::new();
    let mut base = 0u64;
    for (t, info) in level.iter().enumerate() {
        let groups = info.geo.groups();
        for g0 in groups.saturating_sub(3)..groups {
            let first = base + info.counts[..g0 as usize].iter().sum::<u64>();
            if first + L1_LIMIT as u64 + 1 >= all_keys.len() as u64 {
                continue;
            }
            let m = |pull: u64, h: Handoff| model(level, t, g0, 0, pull, L1_LIMIT, h);
            let lim = L1_LIMIT as u64;
            let want = [m(lim, Handoff::ENGINE), m(lim + 1, Handoff::ENGINE)];
            if want[1].len() < 3 {
                continue;
            }
            let second_third = |x: &FileReads| -> Vec<Vec<(u32, u64)>> {
                level[t + 1..t + 3]
                    .iter()
                    .map(|i| x.get(&i.file).cloned().unwrap_or_default())
                    .collect()
            };
            let differs = |h: Handoff| {
                [lim, lim + 1].iter().all(|&pull| {
                    let mu = m(pull, h);
                    want.iter().all(|w| second_third(&mu) != second_third(w))
                })
            };
            let caught = (differs(Handoff::NO_YIELDED), differs(Handoff::NO_SIZE));
            if caught.0 || caught.1 {
                starts.push(Start {
                    t0: t,
                    g0,
                    first,
                    want,
                    caught,
                });
            }
        }
        base += info.geo.entries;
    }
    assert!(
        starts.iter().any(|s| s.caught.0) && starts.iter().any(|s| s.caught.1),
        "test bug: no start tells the rule from a level that drops yielded ({}) or the size ({})",
        starts.iter().filter(|s| s.caught.0).count(),
        starts.iter().filter(|s| s.caught.1).count()
    );

    let mut failures = Vec::new();
    let mut checked = 0;
    for cache in [8u64 << 20, 0] {
        for s in &starts {
            let ctx = format!(
                "scan from key {} (table {} of {}, group {}), limit {L1_LIMIT}, cache {} KiB \
                 (catches a level dropping yielded: {}, the size: {})",
                s.first,
                s.t0,
                level.len(),
                s.g0,
                cache >> 10,
                s.caught.0,
                s.caught.1
            );
            let start = key(s.first);
            assert_eq!(
                level[s.t0].geo.seek_group(&start),
                Some(s.g0),
                "test bug: {ctx}: the seek's group"
            );
            let (got_reads, got) =
                cold_scan(&sim, opts(64 << 10, cache), &infos, &start, L1_LIMIT, &ctx);
            assert_eq!(got.len(), L1_LIMIT, "{ctx}: pairs");
            for (j, (k, v)) in got.iter().enumerate() {
                let i = s.first + j as u64;
                assert!(
                    *k == key(i) && *v == l1_value(i),
                    "{ctx}: pair {j} is not key {i}'s"
                );
            }
            checked += 1;
            if !s.want.contains(&got_reads) {
                failures.push(format!(
                    "{ctx}:\n      got  {}\n      want {}\n      or   {}",
                    sizes(&got_reads, level),
                    sizes(&s.want[0], level),
                    sizes(&s.want[1], level)
                ));
            }
        }
    }
    println!(
        "{checked} cold scans over {} tables; {} starts catch a level dropping yielded, {} one \
         dropping the size",
        level.len(),
        starts.iter().filter(|s| s.caught.0).count(),
        starts.iter().filter(|s| s.caught.1).count()
    );
    assert!(
        failures.is_empty(),
        "{} of {checked} cold scans across tables read otherwise than the rule:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
