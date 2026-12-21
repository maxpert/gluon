//! Slice 041, acceptance 3: safety is unchanged by the adaptive
//! read-ahead.
//!
//! - **A corrupt group past where a scan stops**
//!   ([`a_corrupt_group_past_a_short_scan_is_not_reported_or_cached`],
//!   table level; [`an_engine_scan_that_stops_before_a_corrupt_group_succeeds`],
//!   engine level): the scan yields its entries with no error, the corrupt
//!   group's pages are never inserted, and a later read that reaches the
//!   group is `Corruption` (so nothing of it was cached). At the engine
//!   level, the corrupt group lies past the group of entry `p + 100` too,
//!   which a user scan's merge may peek (see `g3d_short_scan.rs`).
//! - **A corrupt group at the peek**
//!   ([`an_engine_scan_whose_peek_group_is_corrupt_returns_no_wrong_data_and_caches_nothing_bad`],
//!   maintainer ruling 2): the scan may succeed or report `Corruption`,
//!   but never returns a wrong pair, and the bad page is never cached.
//! - **Hostile groups at every read-ahead size**
//!   ([`hostile_groups_through_a_cache_are_corruption_at_every_read_ahead_size`]):
//!   038's group-region cases (a flipped byte in a key page or a run page
//!   at fixed offsets; two adjacent key pages swapped and restamped; a
//!   middle `CONT_NEXT` cleared), read through a cache: for every start
//!   group `s` from `c - 126` to `c` (`c` the bad group), so the bad group
//!   falls at every position of every read size (1, 2, 4, ... 64 groups),
//!   first point reads of keys around it through the cache (the
//!   get-before-scan harness: each `Corruption` or the model's answer),
//!   then a seek to `s` and a drain: the model's entries, then
//!   `Corruption`; never a wrong entry, never a panic; the bad page never
//!   cached (for `CONT_NEXT` none: its page is valid by itself); and a
//!   second drain through the now warm cache ends the same.
//! - **Differentials** with scans that stop at random points:
//!   [`cached_scans_that_stop_at_random_points_match_the_model`] (table
//!   level, through unbounded and FIFO caches, with re-seeks, against the
//!   model; also: the cache gets no page of a group the scans did not
//!   reach, Contents 2) and
//!   [`engine_scans_with_random_limits_match_the_model`] (`Db::scan` with
//!   random starts, ends and limits, on a small cache, against a
//!   `BTreeMap`).
//!
//! Seeds: `GLUON_G3D_SEED` replays one; else `0..GLUON_G3D_SEEDS`.
//!
//! On `main`: the differential's "only reached groups cached" check fails
//! (the read-ahead caches up to 64 pages ahead); the other tests pass on
//! `main` and guard the fix.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3c_util;
mod g3d_util;

use std::collections::BTreeSet;
use std::sync::Arc;

use g3a_util::*;
use g3d_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs};
use gluon_storage::table2::{READAHEAD_PAGES, Table2Cache};
use gluon_storage::{Db, Options};

// ───────────────────────────── fixtures ─────────────────────────────

fn fixture(n: u64, len: impl Fn(u64) -> usize) -> Model {
    let mut rng = SimRng::new(0x0041_5AFE ^ n);
    let mut m = Model::default();
    for i in 0..n {
        let v = value_bytes(&mut rng, len(i));
        m.put(format!("user{i:012}").as_bytes(), 1 + i, Kind::Value, &v);
    }
    m
}

/// 6,000 keys of 16 bytes, 100-byte values: one-page groups (`C` = 512).
fn e_inline() -> Model {
    fixture(6_000, |_| 100)
}

/// Every fourth value 700 bytes (a run value at `C` = 512): groups of a
/// key page and two run pages.
fn e_runs() -> Model {
    fixture(4_000, |i| if i % 4 == 0 { 700 } else { 100 })
}

/// Short keys around one key with 400 versions over several key pages
/// (`CONT_NEXT`/`CONT_PREV` pairs), inline (`C` = `O` = 2,048), as
/// `g3a_hostile::base_versions`.
fn versions() -> Model {
    let mut rng = SimRng::new(0x0041_C0C0);
    let mut m = Model::default();
    for k in 0..300u64 {
        let len = rng.below(40) as usize;
        m.put(
            format!("a/{k:05}").as_bytes(),
            10 + k,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    for s in 0..400u64 {
        let len = 20 + rng.below(20) as usize;
        m.put(b"hot", 1000 + s, Kind::Value, &value_bytes(&mut rng, len));
    }
    for k in 0..300u64 {
        let len = rng.below(40) as usize;
        m.put(
            format!("z/{k:05}").as_bytes(),
            10 + k,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    m
}

/// A built table: its pages, geometry and the model's entries.
struct Built {
    pages: Vec<PageBuf>,
    geo: Geometry,
    want: Vec<ModelEntry>,
    gof: Vec<u32>,
}

fn build(name: &str, m: &Model, o: &Table2Options) -> Built {
    let (pages, _) = build_pages(m, o, ID, scalar(), name);
    let t = open_ok(&pages, ID, scalar(), name);
    let geo = Geometry::of(&t);
    let want = m.entries();
    let gof = want.iter().map(|e| geo.group_of(&e.key, e.seq)).collect();
    Built {
        pages,
        geo,
        want,
        gof,
    }
}

impl Built {
    fn first_entry(&self, g: u32) -> usize {
        self.gof.partition_point(|&x| x < g)
    }

    fn end_entry(&self, g: u32) -> usize {
        self.gof.partition_point(|&x| x <= g)
    }

    /// The index of the first entry a seek to `key` yields.
    fn seek_entry(&self, key: &[u8]) -> usize {
        self.want.partition_point(|e| e.key.as_slice() < key)
    }
}

/// An owned entry: key, seq, value.
type Got = (Vec<u8>, Seq, Vec<u8>);

/// Seeks `it` to `key` and drains it up to `max` entries or its first
/// error.
fn seek_drain<C: Table2Cache + ?Sized>(
    it: &mut Table2Iter<'_, C>,
    key: &[u8],
    max: usize,
) -> (Vec<Got>, Option<Error>) {
    if let Err(e) = it.seek(key) {
        return (Vec::new(), Some(e));
    }
    let mut out = Vec::new();
    while out.len() < max {
        match it.next() {
            Ok(Some(e)) => out.push((e.key.to_vec(), e.seq, e.value.to_vec())),
            Ok(None) => return (out, None),
            Err(e) => return (out, Some(e)),
        }
    }
    (out, None)
}

/// Whether `got` equals the model's entries from `from` on, in order.
fn first_wrong(got: &[Got], want: &[ModelEntry], from: usize) -> Option<usize> {
    got.iter().enumerate().position(|(i, g)| {
        want.get(from + i)
            .is_none_or(|w| g.0 != w.key || g.1 != w.seq || g.2 != w.value)
    })
}

// ───────────────────── a corrupt group past a short scan ─────────────────────

/// A scan of 100 entries from entry `p` reaches groups up to `last`; a
/// corrupt group `c` in `last + 1 ..= last + 6` (its key page, or for
/// `e-runs` also its first run page): the scan has no error and its
/// entries; `c`'s pages are never inserted; a later scan through the same
/// cache from `p` to the end yields the entries before `c`, then
/// `Corruption`; and `c`'s pages are still not cached.
#[test]
fn a_corrupt_group_past_a_short_scan_is_not_reported_or_cached() {
    for (name, m) in [("e-inline", e_inline()), ("e-runs", e_runs())] {
        let b = build(name, &m, &topts_co(512, 0));
        let n = b.geo.groups();
        for p in [0usize, 271, 2000] {
            let last = b.gof[p + 99];
            for c in last + 1..=(last + 6).min(n - 1) {
                let mut targets = vec![(b.geo.page[c as usize], "key page")];
                if b.geo.len[c as usize] > 1 {
                    targets.push((b.geo.page[c as usize] + 1, "run page 0"));
                }
                for (page, what) in targets {
                    let ctx = format!(
                        "{name}: scan of 100 from entry {p} (groups to {last}); group {c}'s \
                         {what} (page {page}) corrupt"
                    );
                    let mut pages = b.pages.clone();
                    pages[page as usize][0x47] ^= 0x04;
                    for k in levels() {
                        let ctx = format!("{ctx}, level {}", k.level());
                        let t = open_ok(&pages, ID, k, &ctx);
                        let bad = b.geo.pages_of([c]);
                        let mut cache = CountCache::new();
                        let r = no_panic(|| {
                            seek_drain(&mut t.iter_cached(&mut cache), &b.want[p].key, 100)
                        })
                        .unwrap_or_else(|e| panic!("{ctx}: panicked: {e}"));
                        assert!(r.1.is_none(), "{ctx}: the short scan failed: {:?}", r.1);
                        assert_eq!(r.0.len(), 100, "{ctx}: entries");
                        assert_eq!(first_wrong(&r.0, &b.want, p), None, "{ctx}: a wrong entry");
                        let cached = cache.inserted();
                        assert!(
                            cached.is_disjoint(&bad),
                            "{ctx}: the short scan cached pages of the corrupt group: {:?}",
                            cached.intersection(&bad).collect::<Vec<_>>()
                        );

                        // The rest of the table, through the same cache.
                        let r = no_panic(|| {
                            seek_drain(&mut t.iter_cached(&mut cache), &b.want[p].key, usize::MAX)
                        })
                        .unwrap_or_else(|e| panic!("{ctx}: the long scan panicked: {e}"));
                        assert!(
                            matches!(r.1, Some(Error::Corruption(_))),
                            "{ctx}: a scan through group {c} ended with {:?}",
                            r.1
                        );
                        assert_eq!(
                            r.0.len(),
                            b.first_entry(c) - p,
                            "{ctx}: the long scan yields the entries before group {c}"
                        );
                        assert_eq!(first_wrong(&r.0, &b.want, p), None, "{ctx}: a wrong entry");
                        let cached = cache.inserted();
                        assert!(
                            cached.is_disjoint(&bad),
                            "{ctx}: the corrupt group was cached: {:?}",
                            cached.intersection(&bad).collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }
}

// ─────────────── hostile groups at every read-ahead size ───────────────

/// One hostile table: its pages, the group the scans must fail at (or
/// before), and the pages that must never be cached (the bad pages
/// themselves: a valid key page of a group whose run page is bad may be
/// cached by a point read, which verifies only the key page).
struct Hostile {
    what: String,
    pages: Vec<PageBuf>,
    first_bad: u32,
    never_cached: BTreeSet<(u32, PageClass2)>,
}

fn hostile_cases(name: &str, b: &Built) -> Vec<Hostile> {
    let n = b.geo.groups();
    let mut out = Vec::new();
    let seed = seed_of(&ID);
    let offsets = [0x000usize, 0x047, 0x800, 0xFE7, 0xFF4, 0xFFF];
    let mut cs = vec![1u32, 7, 63, 64, 100, n - 1];
    cs.retain(|&c| c < n);
    cs.dedup();
    for (i, &c) in cs.iter().enumerate() {
        let at = offsets[i % offsets.len()];
        let kp = b.geo.page[c as usize];
        let mut pages = b.pages.clone();
        pages[kp as usize][at] ^= 0x10;
        out.push(Hostile {
            what: format!("{name}: group {c}: key page {kp} byte {at:#05x} flipped"),
            pages,
            first_bad: c,
            never_cached: [(kp, PageClass2::Key)].into(),
        });
        if b.geo.len[c as usize] > 1 {
            let rp = kp + b.geo.len[c as usize] as u32 - 1;
            let at = offsets[(i + 3) % offsets.len()];
            let mut pages = b.pages.clone();
            pages[rp as usize][at] ^= 0x10;
            out.push(Hostile {
                what: format!("{name}: group {c}: run page {rp} byte {at:#05x} flipped"),
                pages,
                first_bad: c,
                never_cached: [(rp, PageClass2::Run)].into(),
            });
        }
    }
    // Two adjacent one-page groups swapped, each restamped for its new
    // position and resealed (`g3a_hostile::hostile_group_position`).
    if b.geo.len.iter().all(|&l| l == 1) {
        for c in [5u32, 64, 90] {
            if c + 1 >= n {
                continue;
            }
            let mut pages = b.pages.clone();
            pages.swap(c as usize, c as usize + 1);
            for p in [c, c + 1] {
                put32(&mut pages[p as usize], 0xFF0, p);
                reseal(&mut pages[p as usize], seed);
            }
            out.push(Hostile {
                what: format!("{name}: key pages {c} and {} swapped and restamped", c + 1),
                pages,
                first_bad: c,
                never_cached: b.geo.pages_of([c, c + 1]),
            });
        }
    }
    out
}

/// `CONT_NEXT` cleared on a middle key page of [`versions`]
/// (`g3a_hostile`, ruling 2(c)): every page valid by itself.
fn cont_next_case() -> (Built, Hostile) {
    let b = build("versions", &versions(), &topts_co(2048, 2048));
    let n = b.geo.groups();
    let i = (1..n - 1)
        .find(|&i| le16(&b.pages[b.geo.page[i as usize] as usize], 0x02) & CONT_NEXT != 0)
        .expect("test bug: no middle key page with CONT_NEXT");
    let p = b.geo.page[i as usize];
    let mut pages = b.pages.clone();
    let flags = le16(&pages[p as usize], 0x02) & !CONT_NEXT;
    put16(&mut pages[p as usize], 0x02, flags);
    reseal(&mut pages[p as usize], seed_of(&ID));
    let h = Hostile {
        what: format!("versions: CONT_NEXT cleared on key page {p} (group {i})"),
        pages,
        first_bad: i,
        never_cached: BTreeSet::new(),
    };
    (b, h)
}

/// Point reads through `cache` of the last entry of groups `groups` and
/// the first entry of `first_bad`: each `Corruption` or the model's
/// answer.
fn gets_first<C: Table2Cache + ?Sized>(
    t: &Table2,
    b: &Built,
    groups: impl IntoIterator<Item = u32>,
    cache: &mut C,
    ctx: &str,
) {
    let mut v = Vec::new();
    let mut idx: Vec<usize> = groups
        .into_iter()
        .map(|g| b.end_entry(g).saturating_sub(1))
        .collect();
    idx.sort_unstable();
    idx.dedup();
    for i in idx {
        let w = &b.want[i];
        match no_panic(|| t.get_value(&w.key, w.seq, cache, &mut v)) {
            Err(p) => panic!("{ctx}: get_value of entry {i} panicked: {p}"),
            Ok(Err(Error::Corruption(_))) => {}
            Ok(Err(e)) => panic!("{ctx}: get_value of entry {i}: not Corruption: {e}"),
            Ok(Ok(None)) => panic!("{ctx}: get_value of entry {i} found nothing"),
            Ok(Ok(Some(f))) => assert!(
                f.seq == w.seq && v == w.value,
                "{ctx}: get_value of entry {i}: a wrong answer"
            ),
        }
    }
}

fn check_hostile(b: &Built, h: &Hostile) {
    let starts = h.first_bad.saturating_sub(126)..=h.first_bad;
    let never = &h.never_cached;
    for k in levels() {
        let t = open_pages(&h.pages, ID, k)
            .unwrap_or_else(|e| panic!("{}: level {}: open: {e}", h.what, k.level()));
        for s in starts.clone() {
            let ctx = format!(
                "{}: level {}: from group {s} (the bad group {} groups on)",
                h.what,
                k.level(),
                h.first_bad - s
            );
            let key = b.want[b.first_entry(s)].key.clone();
            let from = b.seek_entry(&key);
            let mut cache = CountCache::new();
            // Get before scan.
            gets_first(
                &t,
                b,
                [
                    s,
                    h.first_bad.saturating_sub(1),
                    h.first_bad,
                    h.first_bad + 1,
                ]
                .into_iter()
                .filter(|&g| g < b.geo.groups()),
                &mut cache,
                &ctx,
            );
            for round in ["cold", "warm"] {
                let (got, err) =
                    no_panic(|| seek_drain(&mut t.iter_cached(&mut cache), &key, usize::MAX))
                        .unwrap_or_else(|p| panic!("{ctx}: {round} scan panicked: {p}"));
                if let Some(i) = first_wrong(&got, &b.want, from) {
                    panic!("{ctx}: {round} scan: entry {} is wrong", from + i);
                }
                assert!(
                    matches!(err, Some(Error::Corruption(_))),
                    "{ctx}: {round} scan ended with {err:?} after {} entries",
                    got.len()
                );
                let bad: Vec<_> = cache.inserted().intersection(never).copied().collect();
                assert!(
                    bad.is_empty(),
                    "{ctx}: {round} scan: pages of a bad group were cached: {bad:?}"
                );
            }
        }
    }
}

#[test]
fn hostile_groups_through_a_cache_are_corruption_at_every_read_ahead_size() {
    for (name, m) in [("e-inline", e_inline()), ("e-runs", e_runs())] {
        let b = build(name, &m, &topts_co(512, 0));
        for h in hostile_cases(name, &b) {
            check_hostile(&b, &h);
        }
    }
    let (b, h) = cont_next_case();
    check_hostile(&b, &h);
}

// ───────────────────────────── table differential ─────────────────────────────

/// Random tables; through an unbounded cache and FIFO caches of 1, 3, 17
/// and 64 pages, 40 scans each: a seek to a random key (present or not),
/// a random number of entries (0 to 300, or to the end), sometimes a
/// re-seek in the same iterator and more entries. Every entry equals the
/// model's; every read is whole groups of at most 64 pages (or one longer
/// group); and the cache gets only pages of groups the scans reached (the
/// seek's group and the groups of the entries yielded).
#[test]
fn cached_scans_that_stop_at_random_points_match_the_model() {
    let mut reach_failures = Vec::new();
    for seed in g3d_seeds(6) {
        let mut rng = SimRng::new(0x0041_D1FF ^ seed);
        let shape = SHAPES[(seed % 3) as usize];
        let m = if seed % 2 == 0 {
            random_model(seed, shape, 600, 512, 0, true)
        } else {
            fixture(3_000 + seed * 100, |i| if i % 7 == 0 { 900 } else { 60 })
        };
        let ctx0 = format!("seed {seed} ({shape:?})");
        let b = build(&ctx0, &m, &topts_co(512, 0));
        let (fs, path) = fs_with(&b.pages, &ID);
        let cfs = CountFs::new(fs);
        let t = Table2::open_with_kernels(&cfs.arc(), &path, b.pages.len() as u32, ID, scalar())
            .unwrap_or_else(|e| panic!("{ctx0}: open: {e}"));
        let keys: Vec<&Vec<u8>> = m.0.keys().collect();
        for cap in [None, Some(1usize), Some(3), Some(17), Some(64)] {
            let mut cache = match cap {
                None => CountCache::new(),
                Some(c) => CountCache::fifo(c),
            };
            let mut reached: BTreeSet<u32> = BTreeSet::new();
            cfs.reads.clear_log();
            for j in 0..40 {
                let ctx = format!("{ctx0}: cache {cap:?}: scan {j}");
                let mut it = t.iter_cached(&mut cache);
                let rounds = if rng.chance(1, 4) { 2 } else { 1 };
                for r in 0..rounds {
                    let mut probe = keys[rng.below(keys.len() as u64) as usize].clone();
                    match rng.below(4) {
                        0 => probe.push(rng.next_u64() as u8),
                        1 if !probe.is_empty() => {
                            let l = probe.len() - 1;
                            probe[l] = probe[l].wrapping_sub(1);
                        }
                        _ => {}
                    }
                    let take = match rng.below(10) {
                        0 => 0,
                        1 => 1,
                        2 => usize::MAX,
                        _ => rng.below(300) as usize,
                    };
                    let (got, err) = seek_drain(&mut it, &probe, take);
                    assert!(err.is_none(), "{ctx}: round {r}: {err:?}");
                    let from = b.seek_entry(&probe);
                    if let Some(i) = first_wrong(&got, &b.want, from) {
                        panic!("{ctx}: round {r}: entry {} is wrong", from + i);
                    }
                    let want_len = take.min(b.want.len() - from);
                    assert_eq!(got.len(), want_len, "{ctx}: round {r}: entries");
                    if let Some(g) = b.geo.seek_group(&probe) {
                        reached.insert(g);
                    }
                    reached.extend(b.gof.iter().skip(from).take(got.len()));
                }
            }
            // Ruling 3: whole groups, at most 64 pages or one group.
            for (page, pages) in group_reads(&cfs.reads.log(), &b.geo, &ctx0) {
                let g = b.geo.group_at_page(page).unwrap_or_else(|| {
                    panic!("{ctx0}: cache {cap:?}: a read at page {page}: not a key page")
                });
                let end = page + pages as u32;
                assert!(
                    end == b.geo.group_pages || b.geo.group_at_page(end).is_some(),
                    "{ctx0}: cache {cap:?}: a read of pages {page}..{end}: not whole groups"
                );
                assert!(
                    pages <= READAHEAD_PAGES || pages == b.geo.len[g as usize],
                    "{ctx0}: cache {cap:?}: a read of {pages} pages from group {g}"
                );
            }
            // Contents 2: only reached groups are cached.
            let allowed = b.geo.pages_of(reached.iter().copied());
            let extra: Vec<_> = cache.inserted().difference(&allowed).copied().collect();
            if !extra.is_empty() {
                reach_failures.push(format!(
                    "{ctx0}: cache {cap:?}: {} pages inserted from groups no scan reached \
                     (first: {:?}; {} groups reached)",
                    extra.len(),
                    &extra[..extra.len().min(4)],
                    reached.len()
                ));
            }
        }
    }
    assert!(
        reach_failures.is_empty(),
        "every entry was right, but the cache got pages of groups no scan reached:\n{}",
        reach_failures.join("\n")
    );
}

// ───────────────────────────── engine level ─────────────────────────────

fn opts(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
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
    let b = sim.read_all(path).unwrap();
    let b = flip(&b, at, 0x20);
    sim.remove(path).unwrap();
    let mut f = sim.create(path).unwrap();
    f.append(&b).unwrap();
    f.sync().unwrap();
    sim.sync_dir(g3c_util::dir()).unwrap();
    sim
}

/// One L0 table of `e_inline`'s keys; a group past the one entry `p +
/// 100` is in (which the merge may peek) corrupt. A `get` of its key is
/// `Corruption`; `scan(key p, None, 100)` succeeds with the model's pairs;
/// the `get` is still `Corruption` (nothing of the group was cached); a
/// full scan is `Corruption`; keys before the group still read.
#[test]
fn an_engine_scan_that_stops_before_a_corrupt_group_succeeds() {
    let m = e_inline();
    let base = SimFs::new();
    {
        let db = Db::open(Arc::new(base.clone()), g3c_util::dir(), opts(8 << 20)).unwrap();
        for (k, vs) in &m.0 {
            db.put(k, &vs.iter().next().unwrap().1.1).unwrap();
        }
        db.flush().unwrap();
        db.close().unwrap();
    }
    let fs: Arc<dyn Fs> = Arc::new(base.clone());
    let ts = g3c_util::assert_store_v2(&fs, "engine corrupt");
    let geo = Geometry::of(&ts[0].table);
    let path = g3c_util::table_path(ts[0].meta.number);
    let keys: Vec<Vec<u8>> = m.0.keys().cloned().collect();
    let gof: Vec<u32> = keys.iter().map(|k| geo.seek_group(k).unwrap()).collect();
    for p in [0usize, 2000] {
        let peek = gof[p + 100];
        for c in [peek + 1, peek + 2, peek + 5] {
            let ctx = format!("engine: scan of 100 from entry {p}; group {c} corrupt");
            let at = u64::from(geo.page[c as usize]) * PS + 0x47;
            let sim = flipped(&base, &path, at);
            let db = Db::open(Arc::new(sim), g3c_util::dir(), opts(8 << 20)).unwrap();
            let in_c = gof.iter().position(|&g| g == c).unwrap();
            let before_c = in_c - 1;
            assert!(
                matches!(
                    db.get(&keys[in_c]),
                    Err(gluon_storage::Error::Corruption(_))
                ),
                "{ctx}: get of a key in the corrupt group (before the scan)"
            );
            let got = db
                .scan(&keys[p], None, 100)
                .unwrap_or_else(|e| panic!("{ctx}: the short scan failed: {e}"));
            let latest: g3c_util::Model =
                m.0.iter()
                    .map(|(k, vs)| (k.clone(), vs.iter().next().unwrap().1.1.clone()))
                    .collect();
            let want = g3c_util::model_scan(&latest, &keys[p], None, 100);
            assert!(got == want, "{ctx}: the short scan's pairs");
            for round in 0..2 {
                assert!(
                    matches!(
                        db.get(&keys[in_c]),
                        Err(gluon_storage::Error::Corruption(_))
                    ),
                    "{ctx}: get {round} of a key in the corrupt group after the scan"
                );
            }
            assert_eq!(
                db.get(&keys[before_c]).unwrap().as_deref(),
                Some(m.0[&keys[before_c]].iter().next().unwrap().1.1.as_slice()),
                "{ctx}: the key before the group"
            );
            assert!(
                matches!(
                    db.scan(b"", None, usize::MAX),
                    Err(gluon_storage::Error::Corruption(_))
                ),
                "{ctx}: a full scan"
            );
            drop(db);
        }
    }
}

/// maintainer ruling 2: the corrupt group is the one the merge peeks,
/// the group of entry `p + 100`, holding no entry the scan returns (entry
/// `p + 100` is its first). `scan(key p, None, 100)` may succeed or fail
/// with `Corruption`; if it succeeds its pairs are the model's. Either
/// way the bad page is never cached: afterwards a scan from the group's
/// first key is `Corruption` (twice, so a warm cache cannot hide it), a
/// `get` of that key is `Corruption` when the key page is the bad one, and
/// a full scan is `Corruption`. With an 8 MiB cache and with none; a
/// flipped byte (0x47) of the key page, and of the first run page for
/// `e-runs`.
#[test]
fn an_engine_scan_whose_peek_group_is_corrupt_returns_no_wrong_data_and_caches_nothing_bad() {
    let mut outcomes = Vec::new();
    for (name, m) in [("e-inline", e_inline()), ("e-runs", e_runs())] {
        let base = SimFs::new();
        {
            let db = Db::open(Arc::new(base.clone()), g3c_util::dir(), opts(8 << 20)).unwrap();
            for (k, vs) in &m.0 {
                db.put(k, &vs.iter().next().unwrap().1.1).unwrap();
            }
            db.flush().unwrap();
            db.close().unwrap();
        }
        let fs: Arc<dyn Fs> = Arc::new(base.clone());
        let ts = g3c_util::assert_store_v2(&fs, name);
        let geo = Geometry::of(&ts[0].table);
        let path = g3c_util::table_path(ts[0].meta.number);
        let keys: Vec<Vec<u8>> = m.0.keys().cloned().collect();
        let gof: Vec<u32> = keys.iter().map(|k| geo.seek_group(k).unwrap()).collect();
        let latest: g3c_util::Model =
            m.0.iter()
                .map(|(k, vs)| (k.clone(), vs.iter().next().unwrap().1.1.clone()))
                .collect();
        let n = keys.len();
        for q in [150usize, 2000, n - 200] {
            let c = gof[q];
            let first = gof.iter().position(|&g| g == c).unwrap();
            let p = first - 100;
            assert_ne!(
                gof[p + 99],
                c,
                "{name}: fixture: entry {p} + 99 is before group {c}"
            );
            let mut bad = vec![("key page", u64::from(geo.page[c as usize]))];
            if geo.len[c as usize] > 1 {
                bad.push(("run page", u64::from(geo.page[c as usize]) + 1));
            }
            for (what, page) in bad {
                for cache in [8u64 << 20, 0] {
                    let ctx = format!(
                        "{name}: scan of 100 from entry {p}; the peek group {c} (entry {first}) \
                         has its {what} {page} corrupt; cache {cache} B"
                    );
                    let sim = flipped(&base, &path, page * PS + 0x47);
                    let db = Db::open(Arc::new(sim), g3c_util::dir(), opts(cache)).unwrap();
                    let want = g3c_util::model_scan(&latest, &keys[p], None, 100);
                    match db.scan(&keys[p], None, 100) {
                        Ok(got) => {
                            assert!(got == want, "{ctx}: the scan succeeded with wrong pairs");
                            outcomes.push((ctx.clone(), "ok"));
                        }
                        Err(gluon_storage::Error::Corruption(_)) => {
                            outcomes.push((ctx.clone(), "corruption"));
                        }
                        Err(e) => panic!("{ctx}: the scan failed, but not with Corruption: {e}"),
                    }
                    for round in 0..2 {
                        assert!(
                            matches!(
                                db.scan(&keys[first], None, 100),
                                Err(gluon_storage::Error::Corruption(_))
                            ),
                            "{ctx}: scan {round} from the corrupt group's first key"
                        );
                        if what == "key page" {
                            assert!(
                                matches!(
                                    db.get(&keys[first]),
                                    Err(gluon_storage::Error::Corruption(_))
                                ),
                                "{ctx}: get {round} of the corrupt group's first key"
                            );
                        }
                    }
                    assert!(
                        matches!(
                            db.scan(b"", None, usize::MAX),
                            Err(gluon_storage::Error::Corruption(_))
                        ),
                        "{ctx}: a full scan"
                    );
                    drop(db);
                }
            }
        }
    }
    for (ctx, o) in &outcomes {
        println!("g3d_safety peek: {ctx}: {o}");
    }
}

/// `Db::scan` with random starts, ends and limits on a small cache (256
/// KiB, so pages are evicted), over memtables, L0 and L1 tables with runs
/// and large values, overwrites and deletes, against a `BTreeMap`.
#[test]
fn engine_scans_with_random_limits_match_the_model() {
    for seed in g3d_seeds(3) {
        let mut rng = SimRng::new(0x0041_E5CA ^ seed);
        let mut o = opts(256 << 10);
        o.memtable_bytes = 256 << 10;
        o.table_bytes = 512 << 10;
        o.l0_compaction_trigger = 4;
        o.l0_stop_trigger = 12;
        let db = Db::open(Arc::new(SimFs::new()), g3c_util::dir(), o).unwrap();
        let universe = g3c_util::universe(1500);
        let mut model = g3c_util::Model::new();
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
