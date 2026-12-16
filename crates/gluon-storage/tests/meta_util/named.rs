//! Slice 050: test bodies shared by the `meta_*` test files and
//! `meta_canary.rs` (each canary must fail one of these).

use std::collections::BTreeMap;
use std::sync::Arc;

use gluon_storage::cache::PAGE_CHARGE;
use gluon_storage::table_cache::{TableCacheStats, TableForm};
use gluon_storage::{Db, Snapshot, WriteBatch};

use super::*;

// ---------------------------------------------------------------------------
// Acceptance 1: reads per get

/// What one measured phase saw.
#[derive(Debug, Clone)]
pub struct Phase {
    pub gets: u64,
    /// Per get, its reads by class.
    pub per_get: Vec<ReadClasses>,
    pub total: ReadClasses,
    /// The table cache's counters over the phase.
    pub stats: TableCacheStats,
}

impl Phase {
    pub fn reads_per_get(&self) -> f64 {
        self.total.reads as f64 / self.gets as f64
    }
    pub fn bytes_per_get(&self) -> f64 {
        self.total.bytes as f64 / self.gets as f64
    }
}

/// Measured gets per phase: 20,000 (4,000 in debug builds).
pub fn measured_gets() -> usize {
    knob("GLUON_META_GETS", if RELEASE { 20_000 } else { 4_000 }) as usize
}

/// Runs `keys` as gets on `db` (each must answer as the fixture says:
/// `present`), logging each get's reads.
pub fn run_gets(s: &Store, db: &Db, fs: &LogFs, keys: &[u64], present: bool, ctx: &str) -> Phase {
    fs.set_logging(true);
    fs.clear();
    let before = db.table_cache_stats();
    let mut per_get = Vec::with_capacity(keys.len());
    for &i in keys {
        let m = fs.mark();
        if present {
            get_ok(s, db, i, ctx);
        } else {
            get_none(db, &absent_key(i), ctx);
        }
        per_get.push(classify(&s.tables, &fs.since(m)));
    }
    let all = fs.since(0);
    let stats = delta(&before, &db.table_cache_stats());
    fs.clear();
    Phase {
        gets: keys.len() as u64,
        per_get,
        total: classify(&s.tables, &all),
        stats,
    }
}

/// Opens `s` at `share` and `cache`, runs acceptance 1's warm-up (one
/// scan, `measured_gets()` uniform gets), then measures `measured_gets()`
/// more (present keys, or the absent key before each).
pub fn phase(s: &Store, share: Share, cache: Cache, present: bool, ctx: &str) -> Phase {
    let (db, fs) = s.open(share, cache);
    fs.set_logging(false);
    warm_up(s, &db, measured_gets(), ctx);
    let keys = uniform(s, 0xBEEF, measured_gets());
    let p = run_gets(s, &db, &fs, &keys, present, ctx);
    db.close().unwrap();
    p
}

/// No read longer than one page touches any table's `[filter_first,
/// footer)` (no region read, no tail).
#[track_caller]
pub fn assert_no_long_meta_read(p: &Phase, ctx: &str) {
    assert!(
        p.total.regions == 0 && p.total.tails == 0 && p.total.odd_meta == 0,
        "{ctx}: over {} gets, {} region reads ({} B), {} tail reads and {} other metadata \
         reads: reads longer than one page touched [filter_first, footer) (the cliff); {:?}",
        p.gets,
        p.total.regions,
        p.total.region_bytes,
        p.total.tails,
        p.total.odd_meta,
        p.stats
    );
}

/// Acceptance 1, the bounds of a warm phase against the reference.
#[track_caller]
pub fn assert_warm(p: &Phase, r: &Phase, ctx: &str) {
    assert_no_long_meta_read(p, ctx);
    let d = &p.stats;
    assert!(
        d.full_loads == 0 && d.promotions == 0 && d.demotions == 0,
        "{ctx}: full_loads {}, promotions {}, demotions {} over the measured gets (want 0)",
        d.full_loads,
        d.promotions,
        d.demotions
    );
    assert!(
        p.reads_per_get() <= r.reads_per_get() + 0.05,
        "{ctx}: {:.4} reads/get, the resident reference {:.4} (+0.05 allowed)",
        p.reads_per_get(),
        r.reads_per_get()
    );
    assert!(
        p.bytes_per_get() <= r.bytes_per_get() + 0.05 * 4096.0,
        "{ctx}: {:.1} bytes/get, the resident reference {:.1} (+204.8 allowed)",
        p.bytes_per_get(),
        r.bytes_per_get()
    );
    let mpr = d.meta_page_reads as f64 / p.gets as f64;
    assert!(
        mpr <= 0.05,
        "{ctx}: {mpr:.4} meta_page_reads/get (at most 0.05)"
    );
}

/// Acceptance 1, 2× warm: the cliff is gone. Red on `main`: the table
/// cache reloads evicted tables whole.
pub fn reads_2x_warm() {
    let s = big();
    let r = phase(s, Share::Unlimited, Cache::Warm, true, "reference, warm");
    let p = phase(s, Share::TwoX, Cache::Warm, true, "2x, warm");
    eprintln!(
        "2x warm: {:.4} reads/get ({:.1} B), reference {:.4} ({:.1} B); {:?}",
        p.reads_per_get(),
        p.bytes_per_get(),
        r.reads_per_get(),
        r.bytes_per_get(),
        p.stats
    );
    assert_warm(&p, &r, "2x, warm");
}

/// Acceptance 1, a cold (64 pages) or absent cache at 2×: every metadata
/// read is one page, at most `index_levels − 1 + filter_planes` a get, no
/// region read; reads/get at most the reference + 2.0.
pub fn reads_2x_cold(cache: Cache) {
    let s = big();
    let ctx = format!("2x, cache {cache:?}");
    let r = phase(s, Share::Unlimited, cache, true, "reference");
    let p = phase(s, Share::TwoX, cache, true, &ctx);
    assert_no_long_meta_read(&p, &ctx);
    let bound = s
        .tables
        .iter()
        .map(TableInfo::meta_pages_per_get)
        .max()
        .unwrap();
    for (n, g) in p.per_get.iter().enumerate() {
        assert!(
            g.meta_pages <= bound,
            "{ctx}: get {n} read {} metadata pages (at most {bound})",
            g.meta_pages
        );
    }
    assert!(
        p.reads_per_get() <= r.reads_per_get() + 2.0,
        "{ctx}: {:.4} reads/get, the reference {:.4} (+2.0 allowed)",
        p.reads_per_get(),
        r.reads_per_get()
    );
}

// ---------------------------------------------------------------------------
// Acceptance 2: equivalence

/// One version of a key in the model: its seq and value (`None`: a
/// tombstone).
pub type Versions = Vec<(u64, Option<Vec<u8>>)>;

/// The differential store's data, its model and its snapshots, all built in
/// one store session (snapshots do not survive a reopen).
pub struct DiffRun {
    pub db: Db,
    pub fs: LogFs,
    pub model: BTreeMap<Vec<u8>, Versions>,
    /// Snapshots kept through the compaction, with their seqs.
    pub snaps: Vec<Snapshot>,
    pub absent: Vec<Vec<u8>>,
    pub hot: Vec<Vec<u8>>,
}

/// Sizes of the differential data.
#[derive(Debug, Clone, Copy)]
pub struct DiffShape {
    pub long_keys: bool,
    pub plain: u64,
    pub hot_versions: u64,
    pub hot_value: usize,
}

impl DiffShape {
    pub fn plain() -> DiffShape {
        DiffShape {
            long_keys: false,
            plain: if RELEASE { 8_000 } else { 2_000 },
            hot_versions: if RELEASE { 6_000 } else { 1_500 },
            hot_value: 200,
        }
    }
    pub fn long() -> DiffShape {
        DiffShape {
            long_keys: true,
            plain: if RELEASE { 1_500 } else { 400 },
            hot_versions: if RELEASE { 600 } else { 200 },
            hot_value: 200,
        }
    }
}

fn diff_key(shape: &DiffShape, i: u64) -> Vec<u8> {
    if shape.long_keys {
        let mut k = format!("d{:015}", 2 * i + 1).into_bytes();
        k.extend_from_slice(&value(&k.clone(), 5, 1024 - 16));
        k
    } else {
        format!("d{:015}", 2 * i + 1).into_bytes()
    }
}

/// A value length for plain key `i` of seed `seed`: mostly inline (0 to
/// 300 B), 5% run values (600 B to 6 KB), 0.3% large values (65,537 B to
/// 80 KB).
fn diff_len(rng: &mut SimRng) -> usize {
    let r = rng.below(1000);
    if r < 3 {
        65_537 + rng.below(15_000) as usize
    } else if r < 53 {
        600 + rng.below(5_400) as usize
    } else {
        rng.below(301) as usize
    }
}

/// Builds the differential data on a fresh `SimFs` opened with `o`: plain
/// keys (batches; flushes go to L0), a snapshot, then two hot keys with
/// many versions and a snapshot after each (a `CONT_NEXT` chain across many
/// key pages and index level 0 pages), a snapshot, deletes of a tenth of
/// the plain keys (tombstones a snapshot keeps), then `compact_all` with
/// every snapshot held.
pub fn diff_build(seed: u64, shape: DiffShape, o: Options) -> DiffRun {
    let fs = LogFs::over(Arc::new(SimFs::new()));
    fs.set_logging(false);
    let db = open(fs.arc(), o);
    let mut rng = SimRng::new(seed);
    let mut model: BTreeMap<Vec<u8>, Versions> = BTreeMap::new();
    let mut snaps = Vec::new();
    let mut i = 0;
    while i < shape.plain {
        let mut b = WriteBatch::new();
        let mut pending = Vec::new();
        for j in i..(i + 200).min(shape.plain) {
            let k = diff_key(&shape, j);
            let v = value(&k, seed, diff_len(&mut rng));
            b.put(&k, &v);
            pending.push((k, v));
        }
        let seq = db.write(&b, false).unwrap();
        for (k, v) in pending {
            // Every op of the batch is at or below `seq`, and no snapshot
            // falls between them.
            model.entry(k).or_default().push((seq, Some(v)));
        }
        i += 200;
    }
    snaps.push(db.snapshot());
    // Hot keys in the middle of the range: even numbers, never a plain key.
    let mid = shape.plain / 2;
    let hot: Vec<Vec<u8>> = (0..2)
        .map(|h| {
            let mut k = format!("d{:015}", 2 * (mid + h * 7)).into_bytes();
            if shape.long_keys {
                k.extend_from_slice(&value(&k.clone(), 6, 1024 - 16));
            }
            k
        })
        .collect();
    for n in 0..shape.hot_versions {
        // The second hot key gets a twentieth of the versions.
        let k = if n % 20 == 19 { &hot[1] } else { &hot[0] };
        let v = value(k, n, shape.hot_value);
        let seq = db.put(k, &v).unwrap();
        model.entry(k.clone()).or_default().push((seq, Some(v)));
        snaps.push(db.snapshot());
    }
    for j in (0..shape.plain).filter(|j| j % 10 == 3) {
        let k = diff_key(&shape, j);
        let seq = db.delete(&k).unwrap();
        model.entry(k).or_default().push((seq, None));
    }
    snaps.push(db.snapshot());
    db.compact_all().unwrap();
    let mut absent: Vec<Vec<u8>> = vec![b"".to_vec(), b"a".to_vec(), b"z".to_vec(), b"d".to_vec()];
    for _ in 0..200 {
        let j = rng.below(shape.plain + 2);
        let mut k = format!("d{:015}", 2 * j).into_bytes();
        if shape.long_keys {
            k.extend_from_slice(&value(&k.clone(), 6, 1024 - 16));
        }
        if !model.contains_key(&k) {
            absent.push(k);
        }
    }
    DiffRun {
        db,
        fs,
        model,
        snaps,
        absent,
        hot,
    }
}

/// The value of `vs` visible at `seq`.
pub fn visible(vs: &Versions, seq: u64) -> Option<&[u8]> {
    vs.iter()
        .rev()
        .find(|(s, _)| *s <= seq)
        .and_then(|(_, v)| v.as_deref())
}

/// The model's live pairs at `seq`, `start <= key`, at most `limit`.
pub fn model_scan(
    m: &BTreeMap<Vec<u8>, Versions>,
    seq: u64,
    start: &[u8],
    limit: usize,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    m.range(start.to_vec()..)
        .filter_map(|(k, vs)| visible(vs, seq).map(|v| (k.clone(), v.to_vec())))
        .take(limit)
        .collect()
}

fn first_diff(got: &[(Vec<u8>, Vec<u8>)], want: &[(Vec<u8>, Vec<u8>)]) -> String {
    for (n, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            return format!(
                "first difference at {n}: got ({}, {} B), want ({}, {} B)",
                show(&g.0),
                g.1.len(),
                show(&w.0),
                w.1.len()
            );
        }
    }
    format!("got {} pairs, want {}", got.len(), want.len())
}

/// Checks every read the differential store serves against the model:
/// `get` of every key; `get_at` of each hot key at every snapshot, and of
/// plain keys at the oldest and the last; absent keys between, before and
/// after the tables; `multi_get`; full and partial scans, latest and at
/// snapshots, from random starts (across key pages and index level 0
/// pages).
pub fn diff_check(run: &DiffRun, seed: u64, ctx: &str) {
    let db = &run.db;
    let latest = db.snapshot();
    let latest_seq = latest.seq();
    for (k, vs) in &run.model {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert_eq!(
            got.as_deref(),
            visible(vs, latest_seq),
            "{ctx}: get {}",
            show(k)
        );
    }
    for k in &run.absent {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get absent {}: {e}", show(k)));
        assert!(got.is_none(), "{ctx}: get absent {}: found", show(k));
    }
    for s in &run.snaps {
        for h in &run.hot {
            let got = db
                .get_at(s, h)
                .unwrap_or_else(|e| panic!("{ctx}: get_at {} hot {}: {e}", s.seq(), show(h)));
            assert_eq!(
                got.as_deref(),
                visible(&run.model[h], s.seq()),
                "{ctx}: get_at {} of hot key {}",
                s.seq(),
                show(h)
            );
        }
    }
    let mut rng = SimRng::new(seed ^ 0x5EED);
    let keys: Vec<&Vec<u8>> = run.model.keys().collect();
    for s in [run.snaps.first().unwrap(), run.snaps.last().unwrap()] {
        for _ in 0..300 {
            let k = keys[rng.below(keys.len() as u64) as usize];
            let got = db
                .get_at(s, k)
                .unwrap_or_else(|e| panic!("{ctx}: get_at {} {}: {e}", s.seq(), show(k)));
            assert_eq!(
                got.as_deref(),
                visible(&run.model[k], s.seq()),
                "{ctx}: get_at {} {}",
                s.seq(),
                show(k)
            );
        }
    }
    // multi_get: batches of present, deleted, hot and absent keys.
    for _ in 0..20 {
        let mut batch: Vec<Vec<u8>> = (0..48)
            .map(|_| keys[rng.below(keys.len() as u64) as usize].clone())
            .collect();
        batch.extend(run.absent.iter().take(8).cloned());
        batch.extend(run.hot.iter().cloned());
        let refs: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
        let got = db
            .multi_get(&refs)
            .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
        for (k, g) in batch.iter().zip(&got) {
            let want = run.model.get(k).and_then(|vs| visible(vs, latest_seq));
            assert_eq!(g.as_deref(), want, "{ctx}: multi_get {}", show(k));
        }
    }
    // Scans.
    let all = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: full scan: {e}"));
    let want = model_scan(&run.model, latest_seq, b"", usize::MAX);
    assert!(all == want, "{ctx}: full scan: {}", first_diff(&all, &want));
    for s in [run.snaps.first().unwrap(), run.snaps.last().unwrap()] {
        let got = db
            .scan_at(s, b"", None, usize::MAX)
            .unwrap_or_else(|e| panic!("{ctx}: full scan at {}: {e}", s.seq()));
        let want = model_scan(&run.model, s.seq(), b"", usize::MAX);
        assert!(
            got == want,
            "{ctx}: full scan at {}: {}",
            s.seq(),
            first_diff(&got, &want)
        );
    }
    for _ in 0..30 {
        let start = keys[rng.below(keys.len() as u64) as usize];
        let limit = 1 + rng.below(800) as usize;
        let got = db
            .scan(start, None, limit)
            .unwrap_or_else(|e| panic!("{ctx}: scan from {}: {e}", show(start)));
        let want = model_scan(&run.model, latest_seq, start, limit);
        assert!(
            got == want,
            "{ctx}: scan from {} limit {limit}: {}",
            show(start),
            first_diff(&got, &want)
        );
    }
}

/// The metadata limits of the differential shares for data `shape` at
/// `seed`: `(M, the largest shell charge, the table count)`, from a store built at an unlimited
/// share (checked against the model as the resident reference) and a fork
/// of it opened at `M / 2`. `M` excludes the staging slots (slice 058);
/// a share built from it adds `cache.staging()`.
pub fn diff_reference(seed: u64, shape: DiffShape, cache: Cache) -> (u64, u64, u64) {
    let run = diff_build(seed, shape, options(None, cache));
    diff_check(&run, seed, &format!("seed {seed}: the resident reference"));
    run.db.check_table_cache().unwrap();
    let m = m_of(&run.db, cache, &format!("seed {seed}"));
    let fork_fs: Arc<dyn Fs> = run.fs.arc();
    let n_tables = tables(&*fork_fs).len() as u64;
    let DiffRun { db, fs, snaps, .. } = run;
    drop(snaps);
    db.close().unwrap();
    let db = open(
        fs.arc(),
        options(Some(Cache::Warm.staging() + m / 2), Cache::Warm),
    );
    db.check_table_cache().unwrap();
    let shells: Vec<u64> = db
        .table_charges()
        .iter()
        .filter(|c| c.form == TableForm::Shell)
        .map(|c| c.charge)
        .collect();
    assert!(
        !shells.is_empty(),
        "seed {seed}: no shell at M / 2 ({n_tables} tables)"
    );
    db.close().unwrap();
    (m, *shells.iter().max().unwrap(), n_tables)
}

/// One differential case: data `shape` at `seed`, at `share` (`TwoX`,
/// `ShellsOnly`, `BelowShells`; `Unlimited` checks the reference only) and
/// `cache`, against the model.
pub fn differential(seed: u64, shape: DiffShape, share: Share, cache: Cache) {
    let ctx = format!(
        "seed {seed}, {share:?}, cache {cache:?}, long keys {}",
        shape.long_keys
    );
    let (m, shell, n) = diff_reference(seed, shape, cache);
    if share == Share::Unlimited {
        return;
    }
    // The table count is the reference's: the data is the same. A named
    // share holds the staging slots on top (slice 058).
    let limit = match share {
        Share::TwoX => cache.staging() + m / 2,
        Share::ShellsOnly => cache.staging() + n * shell + 64 * KIB,
        Share::BelowShells => cache.staging() + n * shell / 2,
        Share::Bytes(b) => b,
        Share::Unlimited => unreachable!(),
    };
    let run = diff_build(seed, shape, options(Some(limit), cache));
    diff_check(&run, seed, &format!("{ctx} (limit {limit} B, M {m} B)"));
}

/// The differential configurations: every share × every cache, and the
/// reference; seed `s` runs configuration `s % 10`.
pub fn config_of(seed: u64) -> (Share, Cache) {
    let c = seed % 10;
    if c == 9 {
        return (Share::Unlimited, Cache::Warm);
    }
    (SHARES[(c / 3) as usize], CACHES[(c % 3) as usize])
}

/// The named differential case of the canary table: 2×, cache off.
pub fn differential_2x_cache_off() {
    differential(0, DiffShape::plain(), Share::TwoX, Cache::Off);
}

// ---------------------------------------------------------------------------
// Acceptance 4: charges

/// At quiescence: every loaded table's charge, the sum (plus the staging
/// slots of a store opened with `cache`, slice 058), and the shells'
/// exact charge. A shell charges `SHELL_OVERHEAD + PAGE_CHARGE` (the root
/// frame) + its footer's two keys; `SHELL_OVERHEAD` is the same for every
/// shell and is more than 0 and below 2 KiB. A Full table charges what it
/// did at an unlimited share. `metadata_wanted` is the sum of the tables'
/// `wanted`, which is their charge when Full.
pub fn assert_charges_exact(s: &Store, db: &Db, cache: Cache, ctx: &str) {
    let cs = db.table_charges();
    let u = db.memory_usage();
    let sum: u64 = cs.iter().map(|c| c.charge).sum();
    let staging = cache.staging();
    assert_eq!(
        sum + staging,
        u.metadata.live,
        "{ctx}: the tables' charges add up to {sum} B (+ {staging} B of staging slots), \
         metadata.live is {} B",
        u.metadata.live
    );
    let wanted: u64 = cs.iter().map(|c| c.wanted).sum();
    assert_eq!(
        u.metadata_wanted, wanted,
        "{ctx}: metadata_wanted {} B, the tables' Full charges add up to {wanted} B",
        u.metadata_wanted
    );
    let full = full_charges(s);
    let mut overhead: Option<u64> = None;
    for c in &cs {
        let t = s.tables.iter().find(|t| t.number == c.number);
        match c.form {
            TableForm::Full => {
                assert_eq!(c.wanted, c.charge, "{ctx}: Full table {}: wanted", c.number);
                if let Some(&f) = full.get(&c.number) {
                    assert_eq!(
                        c.charge, f,
                        "{ctx}: Full table {}: charge vs an unlimited share",
                        c.number
                    );
                }
            }
            TableForm::Shell => {
                assert!(!c.pinned, "{ctx}: shell {} is pinned", c.number);
                let Some(t) = t else { continue };
                let rest = c.charge.checked_sub(PAGE_CHARGE + t.key_bytes()).unwrap_or_else(|| {
                    panic!(
                        "{ctx}: shell {}: charge {} B is below the root frame ({PAGE_CHARGE} B) \
                         and its keys ({} B)",
                        c.number,
                        c.charge,
                        t.key_bytes()
                    )
                });
                assert!(
                    rest > 0 && rest < 2 * KIB,
                    "{ctx}: shell {}: SHELL_OVERHEAD {rest} B (want 1..2048)",
                    c.number
                );
                match overhead {
                    None => overhead = Some(rest),
                    Some(o) => {
                        assert_eq!(rest, o, "{ctx}: shell {}: SHELL_OVERHEAD differs", c.number)
                    }
                }
                if let Some(&f) = full.get(&c.number) {
                    assert!(
                        c.wanted >= t.implied() && c.wanted <= 2 * f,
                        "{ctx}: shell {}: wanted {} B, implied {} B, Full {f} B",
                        c.number,
                        c.wanted,
                        t.implied()
                    );
                }
            }
        }
    }
}

/// Acceptance 4's exact charges on the big fixture at 2×, every table
/// loaded (the canary "the shell charge omits the root frame" fails it).
pub fn charges_exact_2x() {
    let s = big();
    let (db, _fs) = s.open(Share::TwoX, Cache::Warm);
    db.check_table_cache().unwrap();
    let cs = db.table_charges();
    assert!(
        cs.iter().any(|c| c.form == TableForm::Shell)
            && cs.iter().any(|c| c.form == TableForm::Full),
        "2x: fixture: want both forms: {cs:?}"
    );
    assert_charges_exact(s, &db, Cache::Warm, "2x, all loaded");
    let u = db.memory_usage();
    assert!(
        u.metadata.live <= u.metadata.limit && !u.over,
        "2x: metadata {:?}, over {}",
        u.metadata,
        u.over
    );
}

// ---------------------------------------------------------------------------
// Acceptance 5: a promotion never evicts

/// Full tables not pinned, by number.
pub fn unpinned_full(db: &Db) -> Vec<u64> {
    db.table_charges()
        .iter()
        .filter(|c| c.form == TableForm::Full && !c.pinned)
        .map(|c| c.number)
        .collect()
}

pub fn shells(db: &Db) -> Vec<u64> {
    db.table_charges()
        .iter()
        .filter(|c| c.form == TableForm::Shell)
        .map(|c| c.number)
        .collect()
}

/// A present key of table `number`.
pub fn key_in(s: &Store, number: u64) -> u64 {
    let t = s.tables.iter().find(|t| t.number == number).unwrap();
    let (lo, hi) = s.range_of(t);
    (lo + hi) / 2
}

/// Acceptance 5: at 2× with every table loaded, three Full tables are
/// demoted (the hook), then gets go round the shells. Promotions happen
/// (room was made), and none evicts or demotes anything: `evicted`,
/// `demotions` and `shell_evictions` stay as they were after the hook,
/// and every table stays loaded.
pub fn promotion_never_evicts() {
    let s = big();
    let (db, _fs) = s.open(Share::TwoX, Cache::Warm);
    db.check_table_cache().unwrap();
    let full = unpinned_full(&db);
    assert!(
        full.len() >= 3,
        "fixture: {} unpinned Full tables",
        full.len()
    );
    for &n in &full[..3] {
        assert!(db.demote_table(n).unwrap(), "demote {n}");
    }
    let loaded = db.table_charges().len();
    let a = db.table_cache_stats();
    for round in 0..3 {
        for n in shells(&db) {
            get_ok(s, &db, key_in(s, n), &format!("round {round}, shell {n}"));
        }
    }
    let d = delta(&a, &db.table_cache_stats());
    assert!(
        d.promotions > 0,
        "no promotion after three demotions made room; {d:?}"
    );
    assert!(
        d.evicted == 0 && d.demotions == 0 && d.shell_evictions == 0,
        "a promotion evicted or demoted: {d:?}"
    );
    assert_eq!(db.table_charges().len(), loaded, "tables were dropped");
    let u = db.memory_usage();
    assert!(u.metadata.live <= u.metadata.limit && !u.over, "{u:?}");
}

/// Item E: a shell's metadata pages are cached as `Meta`. Shells only, the
/// 8 MiB cache (each shard's `Meta` cap far above the pages read): after
/// gets over every shell, the `Meta` charge is exactly the pages read,
/// each `PAGE_CHARGE + ENTRY_OVERHEAD`. (The canary "metadata pages are
/// admitted `Normal`" leaves it 0.)
pub fn shell_pages_are_cached_as_meta() {
    let s = small();
    let (db, _fs) = s.open(Share::ShellsOnly, Cache::Warm);
    for i in uniform(s, 0xE, 3_000) {
        get_ok(s, &db, i, "shells only, warm");
    }
    let st = db.table_cache_stats();
    assert!(st.meta_page_reads > 0, "no metadata page read: {st:?}");
    let meta: u64 = db.cache_meta_usage().iter().map(|&(m, _)| m).sum();
    assert_eq!(
        meta,
        st.meta_page_reads * (PAGE_CHARGE + gluon_storage::cache::ENTRY_OVERHEAD),
        "the Meta charge is not the {} metadata pages read; {st:?}",
        st.meta_page_reads
    );
}
