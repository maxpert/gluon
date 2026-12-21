//! Slice 040 (G3c), review round 1: tests for the maintainer's rulings
//! on the review's findings.
//!
//! - **M1: a merge holds at most one table per level.**
//!   [`a_scan_and_a_whole_level_compaction_hold_one_table_per_level`]
//!   samples `memory_usage().metadata.live` from an `Fs` read hook
//!   ([`SampleFs`]) on every read of a table file, during (a) one full
//!   `scan(b"", None, usize::MAX)` and (b) one `compact_all` step that
//!   merges every L0 table with every table of L1. The store is the
//!   `table_cache_metadata.rs` shape (1,000-byte keys, 1 MiB tables, the
//!   metadata share at its 16 MiB floor), on `SimFs`, with about three
//!   times the share in table metadata. The bound (our choice, as the
//!   ruling asks):
//!
//!   ```text
//!   live <= limit + Σ m(t) over L0's tables + 2 × max m(t) per level ≥ 1 the merge reads
//!   ```
//!
//!   where `m(t)` is table `t`'s metadata charge, measured beforehand
//!   on a store with a share large enough to hold every table (one `get`
//!   per table, the `live` delta it causes; L0's from its flush). The
//!   cache keeps `live` within `limit` while an idle table can be
//!   evicted, so what may pass it is what the merge holds: every L0 table
//!   (each its own source, and pinned anyway), and per deeper level the
//!   table its source reads, plus the next one while the source moves
//!   from one table to the next (an assignment that loads the new table
//!   before the old one drops). Two per level is the slack for that
//!   hand-off; a merge that keeps every table it passed exceeds the bound
//!   by tens of MiB here.
//! - **M5: compaction rejects a corrupt run page.**
//!   [`compaction_rejects_a_corrupt_run_page_and_installs_nothing`]: one
//!   byte of a run page of an L0 table flipped (on a process-crash image,
//!   as `g3c_cache.rs` does); `compact_all` is `Corruption` naming the
//!   input table (`{n:016x}`), which `bad_tables()` then lists, alone, at
//!   level 0 (slice 059b: the store isolates it and is not poisoned, so a
//!   write after the failure succeeds and reads back); the manifest still
//!   names only the input, no table file on disk holds the flipped bytes,
//!   and after a reopen the key whose value is on that page still reads as
//!   `Corruption` while the others read their values.
//! - **L2: `lost/`'s compare masks exactly the identity bytes.** Through
//!   the public behaviour (the mask is private to `db.rs`): an
//!   unreferenced table whose bytes, the masked ones left out, equal a
//!   file in `lost/` is deleted at open; one that differs is moved into
//!   `lost/` (`Db::lost_files`). For each masked range (each page's
//!   trailer `object_id` `0xFE8..0xFF0` and checksum `0xFF8..0x1000`; the
//!   footer's `object_id` and `nonce` `0x10..0x20`), in a key page and in
//!   the footer: a flip just before or just after the range is a
//!   difference, a flip inside it is not. `0x10..0x20` of a key page is
//!   not masked. A torn orphan (whole pages, but its last page is not a
//!   footer) gets no footer mask: a flip at `0x10..0x20` of its last page
//!   is a difference.
//! - **L4: each cached page charges exactly** `PAGE_CHARGE +
//!   ENTRY_OVERHEAD` (what one cached page holds: since slice 045 its
//!   `Arc<CachedPage>` and its separate 4 KiB-aligned frame; and the entry
//!   overhead), so `cache_usage() == cache_entries() × that`, over many
//!   pages and after each `get`.

mod g3c_util;

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, Weak};

use g3c_util::*;
use gluon_storage::cache::{ENTRY_OVERHEAD, PAGE_CHARGE};
use gluon_storage::db::Background;
use gluon_storage::fs::{
    BlockBuf, CrashKind, FileLock, Fs, ReadableFile, SimFs, SimRng, WritableFile,
};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::{FOOTER_MAGIC, PAGE_SIZE, PageCache, ValueLoc};
use gluon_storage::{Db, Error, Options, WriteBatch};

const MIB: u64 = 1 << 20;
const PAGE: u64 = PAGE_SIZE as u64;

// ===========================================================================
// SampleFs: samples the store's metadata at every table read

/// Where [`SampleFs`] reports: the store it samples (set once open has
/// returned), the largest `metadata.live` seen and how many samples.
#[derive(Debug, Default)]
struct Sampler {
    db: RwLock<Weak<Db>>,
    peak: AtomicU64,
    samples: AtomicU64,
}

impl Sampler {
    fn attach(&self, db: &Arc<Db>) {
        *self.db.write().unwrap() = Arc::downgrade(db);
    }

    fn reset(&self) {
        self.peak.store(0, Ordering::SeqCst);
        self.samples.store(0, Ordering::SeqCst);
    }

    /// `memory_usage` reads atomics only, so it is safe inside a read.
    fn sample(&self) {
        let db = self.db.read().unwrap().upgrade();
        if let Some(db) = db {
            let live = db.memory_usage().metadata.live;
            self.peak.fetch_max(live, Ordering::SeqCst);
            self.samples.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn peak(&self) -> u64 {
        self.peak.load(Ordering::SeqCst)
    }

    fn samples(&self) -> u64 {
        self.samples.load(Ordering::SeqCst)
    }
}

/// A wrapper `Fs` that calls [`Sampler::sample`] before every read of a
/// table file (`*.gtb`) and forwards everything else.
#[derive(Debug, Clone)]
struct SampleFs {
    inner: Arc<dyn Fs>,
    s: Arc<Sampler>,
}

#[derive(Debug)]
struct SampleReader {
    inner: Arc<dyn ReadableFile>,
    s: Arc<Sampler>,
}

impl ReadableFile for SampleReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.s.sample();
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.s.sample();
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for SampleFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let f = self.inner.open(path)?;
        if path.extension().is_some_and(|e| e == "gtb") {
            Ok(Arc::new(SampleReader {
                inner: f,
                s: Arc::clone(&self.s),
            }))
        } else {
            Ok(f)
        }
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

// ===========================================================================
// M1: a merge holds at most one table per level

const METADATA_FLOOR: u64 = 16 * MIB;
const BIG_KEY_LEN: usize = 1000;
/// The M1 store's budget: the smallest `Options::memory_budget` allows.
const M1_BUDGET: u64 = 256 * MIB;

/// Key `id`: `m`, 15 digits, then `.` up to 1,000 bytes. Ordered by `id`.
fn big_key(id: u64) -> Vec<u8> {
    let mut k = format!("m{id:015}").into_bytes();
    k.resize(BIG_KEY_LEN, b'.');
    k
}

fn small_value(id: u64, v: u8) -> [u8; 16] {
    let mut out = [v; 16];
    out[..8].copy_from_slice(&id.to_le_bytes());
    out
}

/// The `table_cache_metadata.rs` shape: 1 MiB memtables (one sealed at
/// most), 1 MiB tables, L0 compacted at 2 tables, L1's target large (the
/// data stays in L1), with `budget` and `cache` as given.
fn m1_opts(mode: Background, budget: u64, cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.max_imms = 1;
    o.table_bytes = 1 << 20;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.level_base_bytes = 1 << 40;
    o.level_multiplier = 10;
    o.background = mode;
    o.block_cache_bytes = cache;
    o.memory_budget = budget;
    o.max_open_files = Some(1 << 16);
    o
}

/// The options of the store under test: the smallest budget (256 MiB),
/// the metadata share at its 16 MiB floor, the decoder pool (slice CC,
/// C7, m5: taken from the metadata share) and the block cache the rest
/// (as `table_cache_metadata.rs`).
fn m1_small_share() -> Options {
    let probe = m1_opts(Background::Inline, 1 << 50, 0);
    let pool = gluon_storage::budget::decoder_pool_bytes(&probe);
    let db = Db::open(Arc::new(SimFs::new()), Path::new("/probe"), probe).expect("probe open");
    let u = db.memory_usage();
    db.close().expect("probe close");
    let fixed = u.memtables.limit + u.background.limit + pool + METADATA_FLOOR;
    assert!(
        fixed < M1_BUDGET,
        "fixture: shares {fixed} B leave no cache"
    );
    m1_opts(Background::Inline, M1_BUDGET, M1_BUDGET - fixed)
}

/// Options with a metadata share far larger than the store's metadata,
/// so that nothing is ever evicted: for measuring each table's charge.
fn m1_large_share(mode: Background) -> Options {
    m1_opts(mode, 1 << 40, 0)
}

fn meta_live(db: &Db) -> u64 {
    db.memory_usage().metadata.live
}

#[test]
fn a_scan_and_a_whole_level_compaction_hold_one_table_per_level() {
    let n = env_usize("GLUON_G3C_M1_MIB", 48) as u64 * MIB / BIG_KEY_LEN as u64;
    let ctx = format!("M1, {n} keys of {BIG_KEY_LEN} B");
    let sim = SimFs::new();
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());

    // 1. Load in key order into L1 (with the large share: the table bytes
    //    do not depend on it), then one L0 table that overwrites every
    //    64th key across the whole range.
    {
        let db = Db::open(Arc::clone(&fs), dir(), m1_large_share(Background::Inline))
            .unwrap_or_else(|e| panic!("{ctx}: load open: {e}"));
        let mut b = WriteBatch::new();
        for id in 0..n {
            b.put(&big_key(id), &small_value(id, 1));
            if b.len() == 16 || id + 1 == n {
                db.write(&b, false)
                    .unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
                b = WriteBatch::new();
            }
        }
        db.flush().unwrap();
        db.compact().unwrap();
        let s = db.shape();
        assert!(
            s.tables.first().copied().unwrap_or(0) == 0
                && s.tables.get(1).copied().unwrap_or(0) >= 20,
            "{ctx}: fixture: every table in L1, at least 20 of them; {s:?}"
        );
        for id in (0..n).step_by(64) {
            db.put(&big_key(id), &small_value(id, 2)).unwrap();
        }
        db.flush().unwrap();
        let s = db.shape();
        assert_eq!(
            s.tables.first().copied(),
            Some(1),
            "{ctx}: fixture: one L0 table; {s:?}"
        );
        db.close().unwrap();
    }
    let v_of = |id: u64| if id.is_multiple_of(64) { 2 } else { 1 };

    // 2. Each table's metadata charge m(t). The engine documents it as
    //    what `Table2` keeps resident, the footer's two keys and a fixed
    //    handle overhead (`Db::memory_usage`); the overhead is derived
    //    from the total `live` of a store that has loaded every table
    //    with nothing evicted (a share far larger than the metadata).
    let (l0_meta, max_l1, total_l1, l1_tables) = {
        let db = Db::open(Arc::clone(&fs), dir(), m1_large_share(Background::Manual))
            .unwrap_or_else(|e| panic!("{ctx}: probe open: {e}"));
        let count = db.check_table_cache().unwrap();
        let total = meta_live(&db);
        let st = db.table_cache_stats();
        assert_eq!(st.evicted, 0, "{ctx}: fixture: the probe evicted; {st:?}");
        db.close().unwrap();
        let ts = assert_store_v2(&fs, &ctx);
        assert_eq!(ts.len() as u64, count, "{ctx}: fixture: table count");
        let base = |t: &LiveTable| {
            let f = t.table.footer();
            t.table.resident_bytes() + (f.smallest.len() + f.largest.len()) as u64
        };
        let bases: u64 = ts.iter().map(base).sum();
        assert!(
            total >= bases && total - bases <= count * (64 << 10),
            "{ctx}: fixture: {total} B of metadata for {count} tables whose resident bytes \
             and footer keys are {bases} B: not a fixed overhead per table"
        );
        let overhead = (total - bases).div_ceil(count);
        let m = |t: &LiveTable| base(t) + overhead;
        let l0: u64 = ts.iter().filter(|t| t.level == 0).map(m).sum();
        let l1: Vec<u64> = ts.iter().filter(|t| t.level == 1).map(m).collect();
        (
            l0,
            l1.iter().copied().max().unwrap_or(0),
            l1.iter().sum::<u64>(),
            l1.len(),
        )
    };

    let o = m1_small_share();
    let sampler = Arc::new(Sampler::default());
    let hooked: Arc<dyn Fs> = Arc::new(SampleFs {
        inner: Arc::clone(&fs),
        s: Arc::clone(&sampler),
    });
    let db = Arc::new(Db::open(hooked, dir(), o).unwrap_or_else(|e| panic!("{ctx}: open: {e}")));
    sampler.attach(&db);
    let limit = db.memory_usage().metadata.limit;
    assert_eq!(
        limit, METADATA_FLOOR,
        "{ctx}: fixture: the share at its floor"
    );
    // L0's tables, and two tables of L1 (the one merge source per level).
    let bound = limit + l0_meta + 2 * max_l1;
    let shape = format!(
        "limit {limit} B, L0 table {l0_meta} B, {l1_tables} L1 tables of at most {max_l1} B \
         ({total_l1} B in all): bound {bound} B"
    );
    assert!(
        total_l1 >= bound + 8 * MIB,
        "{ctx}: fixture: L1's metadata must pass the bound by 8 MiB, or a merge that keeps \
         every table passes it; {shape}"
    );
    eprintln!("{ctx}: {shape}");

    let mut failures = Vec::new();

    // (a) One full scan.
    sampler.reset();
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    assert_eq!(got.len() as u64, n, "{ctx}: the scan's length");
    for (i, (k, v)) in got.iter().enumerate().step_by(997) {
        let id = i as u64;
        assert!(k == &big_key(id), "{ctx}: scan: key {id} out of place");
        assert_eq!(
            v[..],
            small_value(id, v_of(id))[..],
            "{ctx}: scan: key {id}"
        );
    }
    drop(got);
    let (peak, samples) = (sampler.peak(), sampler.samples());
    assert!(
        samples > 0,
        "{ctx}: the scan read no table through the hook"
    );
    eprintln!("{ctx}: full scan: metadata live peaked at {peak} B over {samples} reads");
    if peak > bound {
        failures.push(format!(
            "(a) a full scan: metadata live peaked at {peak} B ({} MiB), above the bound \
             {bound} B ({} MiB): the scan kept the tables it had passed",
            peak >> 20,
            bound >> 20
        ));
    }

    // (b) One whole-level step: every L0 table and every L1 table into L1.
    sampler.reset();
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
    let s = db.shape();
    assert_eq!(
        s.tables.first().copied().unwrap_or(0),
        0,
        "{ctx}: compact_all leaves L0 empty; {s:?}"
    );
    let (peak, samples) = (sampler.peak(), sampler.samples());
    assert!(
        samples > 0,
        "{ctx}: the compaction read no table through the hook"
    );
    eprintln!("{ctx}: compact_all: metadata live peaked at {peak} B over {samples} reads");
    if peak > bound {
        failures.push(format!(
            "(b) a whole-level compact_all step: metadata live peaked at {peak} B ({} MiB), \
             above the bound {bound} B ({} MiB): the merge kept the input tables it had passed",
            peak >> 20,
            bound >> 20
        ));
    }
    for id in (0..n).step_by(4093) {
        let got = db.get(&big_key(id)).unwrap();
        assert_eq!(
            got.as_deref(),
            Some(&small_value(id, v_of(id))[..]),
            "{ctx}: get {id} after compact_all"
        );
    }
    let db = Arc::try_unwrap(db).expect("the sampler holds the store weakly");
    db.close().unwrap();

    assert!(
        failures.is_empty(),
        "{ctx}: {shape}:\n{}",
        failures.join("\n")
    );
}

// ===========================================================================
// M5: compaction rejects a corrupt run page

fn m5_key(i: u32) -> Vec<u8> {
    format!("r{i:04}").into_bytes()
}

/// 5,000 bytes (a run value at the default `C` = 512, over two run
/// pages) for most keys, 100 bytes (inline) for every fourth.
fn m5_value(i: u32) -> Vec<u8> {
    let len = if i % 4 == 3 { 100 } else { 5_000 };
    value(&m5_key(i), u64::from(i), len)
}

const M5_KEYS: u32 = 120;

fn m5_opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = 8 << 20;
    o.background = Background::Inline;
    o
}

/// The table files in the store directory.
fn table_files(fs: &dyn Fs) -> BTreeSet<String> {
    fs.list(dir())
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .collect()
}

#[test]
fn compaction_rejects_a_corrupt_run_page_and_installs_nothing() {
    let base = SimFs::new();
    {
        let db = Db::open(Arc::new(base.clone()), dir(), m5_opts()).unwrap();
        for i in 0..M5_KEYS {
            db.put(&m5_key(i), &m5_value(i)).unwrap();
        }
        db.flush().unwrap();
        db.close().unwrap();
    }
    let fs: Arc<dyn Fs> = Arc::new(base.clone());
    let before = live_tables(&fs).unwrap();
    assert_eq!(before.len(), 1, "fixture: one table");
    let (level, input) = (before[0].0, before[0].1.clone());
    assert_eq!(level, 0, "fixture: the table is in L0");
    let t = &assert_store_v2(&fs, "M5 fixture")[0].table;

    // The first run page of a group with a run, and the keys whose value
    // it holds.
    let g = (0..t.footer().key_pages)
        .filter_map(|o| t.group(o))
        .find(|g| g.run > 0)
        .expect("fixture: a group with a run");
    let run_page = g.page + 1;
    let mut on_page = Vec::new();
    for i in 0..M5_KEYS {
        let f = t
            .get(&m5_key(i), MAX_SEQ, &mut PageCache::new())
            .unwrap()
            .unwrap();
        if let ValueLoc::Run { start, end } = f.value
            && f.group.page == g.page
            && start / PAGE_SIZE as u32 == 0
            && end > 0
        {
            on_page.push(i);
        }
    }
    assert!(
        !on_page.is_empty(),
        "fixture: no value on run page {run_page}"
    );

    // Flip a byte in the middle of the run page (value bytes), on a
    // process-crash image.
    let path = table_path(input.number);
    let at = u64::from(run_page) * PAGE + 0x800;
    let img = base.crash(CrashKind::Process, &mut SimRng::new(0));
    let mut bytes = img.read_all(&path).unwrap();
    bytes[at as usize] ^= 0x20;
    let window = bytes[at as usize - 16..at as usize + 16].to_vec();
    img.remove(&path).unwrap();
    let mut w = img.create(&path).unwrap();
    w.append(&bytes).unwrap();
    w.sync().unwrap();
    drop(w);
    img.sync_dir(dir()).unwrap();
    let ifs: Arc<dyn Fs> = Arc::new(img.clone());
    let ctx = format!(
        "run page {run_page} of table {}, byte {at:#x} flipped",
        input.number
    );

    let db =
        Db::open(Arc::clone(&ifs), dir(), m5_opts()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let r = db.compact_all();
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "{ctx}: compact_all over a corrupt run page returned {r:?}, not Corruption"
    );
    // Slice 059b: the input is isolated, not the store poisoned.
    let msg = r.unwrap_err().to_string();
    assert!(
        msg.contains(&format!("{:016x}", input.number)),
        "{ctx}: the compaction's error does not name table {:016x}: {msg}",
        input.number
    );
    let bad: Vec<(u64, usize)> = db
        .bad_tables()
        .iter()
        .map(|b| (b.number, b.level))
        .collect();
    assert_eq!(
        bad,
        vec![(input.number, 0)],
        "{ctx}: bad_tables() after the failed compaction"
    );
    let w = db.put(b"after the failure", b"x");
    assert!(
        w.is_ok(),
        "{ctx}: a write after the failed compaction returned {w:?}, not Ok"
    );
    assert_eq!(
        db.get(b"after the failure")
            .unwrap_or_else(|e| panic!("{ctx}: get after the failure: {e}")),
        Some(b"x".to_vec()),
        "{ctx}: the write after the failed compaction reads back"
    );
    // Nothing installed: the manifest names only the input, in L0.
    let now = live_tables(&ifs).unwrap();
    let numbers: Vec<(usize, u64)> = now.iter().map(|(l, m)| (*l, m.number)).collect();
    assert_eq!(
        numbers,
        vec![(0, input.number)],
        "{ctx}: the manifest after the failed compaction"
    );
    // No table file on disk holds the corrupt bytes but the input.
    let input_name = path.file_name().unwrap().to_str().unwrap().to_owned();
    for name in table_files(&*ifs) {
        if name == input_name {
            continue;
        }
        let b = ifs.read_all(&dir().join(&name)).unwrap();
        assert!(
            !b.windows(window.len()).any(|w| w == window.as_slice()),
            "{ctx}: output {name} holds the corrupt run page's bytes"
        );
    }
    drop(db);

    // After a reopen: still only the input; its corrupt value is an
    // error and every other value reads.
    let db = Db::open(Arc::clone(&ifs), dir(), m5_opts())
        .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    let numbers: Vec<(usize, u64)> = live_tables(&ifs)
        .unwrap()
        .iter()
        .map(|(l, m)| (*l, m.number))
        .collect();
    assert_eq!(numbers, vec![(0, input.number)], "{ctx}: after the reopen");
    for i in 0..M5_KEYS {
        let r = db.get(&m5_key(i));
        if on_page.contains(&i) {
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "{ctx}: get {i}, whose value is on the corrupt page: {:?}",
                r.map(|v| v.map(|v| v.len()))
            );
        } else {
            assert_eq!(
                r.unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}")),
                Some(m5_value(i)),
                "{ctx}: get {i}"
            );
        }
    }
    db.close().unwrap();
}

// ===========================================================================
// L2: lost/'s compare masks exactly the identity bytes

fn l2_opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.background = Background::Inline;
    o
}

/// A store with one table of several key pages; returns the file system
/// and the table's number and bytes.
fn l2_base() -> (SimFs, u64, Vec<u8>) {
    let sim = SimFs::new();
    {
        let db = Db::open(Arc::new(sim.clone()), dir(), l2_opts()).unwrap();
        for i in 0..600u32 {
            let k = format!("key{i:05}").into_bytes();
            db.put(&k, &value(&k, u64::from(i), 100)).unwrap();
        }
        db.flush().unwrap();
        db.close().unwrap();
    }
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let ts = assert_store_v2(&fs, "L2 fixture");
    assert_eq!(ts.len(), 1, "L2 fixture: one table");
    let t = &ts[0];
    assert_eq!(
        t.table.group(0).map(|g| g.page),
        Some(0),
        "L2 fixture: page 0 is a key page"
    );
    assert!(
        t.table.footer().key_pages >= 3,
        "L2 fixture: several key pages"
    );
    let bytes = fs.read_all(&table_path(t.meta.number)).unwrap();
    assert!(bytes.len() as u64 >= 6 * PAGE && (bytes.len() as u64).is_multiple_of(PAGE));
    (sim, t.meta.number, bytes)
}

fn write_file(fs: &SimFs, path: &Path, bytes: &[u8]) {
    let mut w = fs.create(path).unwrap();
    w.append(bytes).unwrap();
    w.sync().unwrap();
}

/// On a copy of `base`: `x` in `lost/` (as if an earlier open had moved
/// it there) and `y` as an unreferenced table in the store directory,
/// both the same length; then an open. Returns whether open found them
/// the same (deleted `y`) rather than different (moved it to `lost/`).
fn lost_finds_same(base: &SimFs, number: u64, x: &[u8], y: &[u8], ctx: &str) -> bool {
    assert_eq!(x.len(), y.len(), "{ctx}: fixture");
    let sim = base.fork();
    let lost = dir().join("lost");
    let x_name = format!("{:016x}.gtb", number + 99);
    let y_path: PathBuf = table_path(number + 100);
    sim.create_dir_all(&lost).unwrap();
    sim.sync_dir(dir()).unwrap();
    write_file(&sim, &lost.join(&x_name), x);
    sim.sync_dir(&lost).unwrap();
    write_file(&sim, &y_path, y);
    sim.sync_dir(dir()).unwrap();

    let db = Db::open(Arc::new(sim.clone()), dir(), l2_opts())
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let moved = db.lost_files();
    db.close().unwrap();
    assert!(
        !sim.exists(&y_path),
        "{ctx}: the unreferenced table is still in the store directory"
    );
    let mut in_lost = sim.list(&lost).unwrap();
    in_lost.sort();
    match moved.len() {
        0 => {
            assert_eq!(in_lost, vec![x_name], "{ctx}: lost/ after a dedup");
            true
        }
        1 => {
            assert_eq!(in_lost.len(), 2, "{ctx}: lost/ after a move: {in_lost:?}");
            assert_eq!(
                sim.read_all(&lost.join(&moved[0])).unwrap(),
                y,
                "{ctx}: the moved table's bytes"
            );
            false
        }
        _ => panic!("{ctx}: open moved {moved:?}"),
    }
}

/// `bytes` with byte `at` flipped.
fn flip(bytes: &[u8], at: u64) -> Vec<u8> {
    let mut b = bytes.to_vec();
    b[at as usize] ^= 0x5A;
    b
}

#[test]
fn lost_compare_masks_exactly_the_identity_ranges() {
    let (base, number, t) = l2_base();
    let len = t.len() as u64;
    let footer = len - PAGE;
    assert_eq!(
        &t[footer as usize..footer as usize + 8],
        &FOOTER_MAGIC,
        "fixture: footer"
    );

    // A baseline: the same bytes are the same.
    assert!(
        lost_finds_same(&base, number, &t, &t, "identical copy"),
        "identical copy: an unreferenced table equal to one in lost/ was moved, not deleted"
    );

    // (page, offset in the page, expected same).
    let mut cases: Vec<(&str, u64, u64, bool)> = Vec::new();
    for (what, page) in [("key page 0", 0u64), ("footer", footer)] {
        // Trailer object_id 0xFE8..0xFF0.
        cases.push((what, page, 0xFE7, false));
        cases.push((what, page, 0xFE8, true));
        cases.push((what, page, 0xFEF, true));
        cases.push((what, page, 0xFF0, false));
        // Trailer checksum 0xFF8..0x1000.
        cases.push((what, page, 0xFF7, false));
        cases.push((what, page, 0xFF8, true));
        cases.push((what, page, 0xFFF, true));
    }
    // Just after the key page's checksum: the next page's first byte.
    cases.push(("key page 0", 0, 0x1000, false));
    // The footer's object_id and nonce 0x10..0x20.
    cases.push(("footer", footer, 0x0F, false));
    cases.push(("footer", footer, 0x10, true));
    cases.push(("footer", footer, 0x17, true));
    cases.push(("footer", footer, 0x18, true));
    cases.push(("footer", footer, 0x1F, true));
    cases.push(("footer", footer, 0x20, false));
    // ... which is not masked in a key page.
    cases.push(("key page 0", 0, 0x10, false));
    cases.push(("key page 0", 0, 0x1F, false));

    let mut wrong = Vec::new();
    for (what, page, off, want_same) in cases {
        let ctx = format!("{what}, byte {off:#x} flipped");
        let same = lost_finds_same(&base, number, &t, &flip(&t, page + off), &ctx);
        if same != want_same {
            wrong.push(format!(
                "{ctx}: compared {}, want {}",
                if same { "the same" } else { "different" },
                if want_same { "the same" } else { "different" }
            ));
        }
    }
    assert!(wrong.is_empty(), "lost/ compare:\n{}", wrong.join("\n"));
}

#[test]
fn a_torn_orphan_whose_last_page_is_not_a_footer_gets_no_footer_mask() {
    let (base, number, t) = l2_base();
    let pages = t.len() as u64 / PAGE;
    let mut wrong = Vec::new();
    // Cut before the footer (the last page is an index page), and after
    // two key pages.
    for keep in [pages - 1, 2] {
        let torn = &t[..(keep * PAGE) as usize];
        let last = (keep - 1) * PAGE;
        assert_ne!(
            &torn[last as usize..last as usize + 8],
            &FOOTER_MAGIC,
            "fixture: the torn copy's last page is not a footer"
        );
        for off in [0x10u64, 0x18, 0x1F] {
            let ctx =
                format!("torn after {keep} of {pages} pages, last page byte {off:#x} flipped");
            if lost_finds_same(&base, number, torn, &flip(torn, last + off), &ctx) {
                wrong.push(format!(
                    "{ctx}: compared the same: the footer mask was applied to a page that \
                     is not a footer"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "lost/ compare:\n{}", wrong.join("\n"));
}

// ===========================================================================
// L4: each cached page charges exactly its allocation plus the overhead

fn l4_key(i: u32) -> Vec<u8> {
    format!("c{i:04}").into_bytes()
}

/// 100 bytes (inline) or 5,000 bytes (a run value).
fn l4_value(i: u32) -> Vec<u8> {
    value(
        &l4_key(i),
        u64::from(i),
        if i.is_multiple_of(2) { 100 } else { 5_000 },
    )
}

#[test]
fn each_cached_page_charges_its_allocation_plus_the_entry_overhead() {
    // Slice 045: the page bytes are a separate frame, so the per-entry
    // charge is the public `PAGE_CHARGE` (the `Arc<CachedPage>` and its
    // frame) plus the entry overhead, exactly.
    let per = PAGE_CHARGE + ENTRY_OVERHEAD;
    eprintln!(
        "per-entry charge {per} B (PAGE_CHARGE {PAGE_CHARGE} + ENTRY_OVERHEAD {ENTRY_OVERHEAD})"
    );
    let mut o = l2_opts();
    o.block_cache_bytes = 64 << 20;
    let db = Db::open(Arc::new(SimFs::new()), dir(), o).unwrap();
    for i in 0..300 {
        db.put(&l4_key(i), &l4_value(i)).unwrap();
    }
    db.flush().unwrap();
    db.check_table_cache().unwrap();
    assert_eq!(db.cache_entries(), 0, "fixture: flush filled the cache");
    for i in 0..300 {
        let (e0, u0) = (db.cache_entries(), db.cache_usage());
        let got = db.get(&l4_key(i)).unwrap();
        assert_eq!(got, Some(l4_value(i)), "get {i}");
        let (e1, u1) = (db.cache_entries(), db.cache_usage());
        assert!(
            e1 >= e0,
            "get {i}: an entry was evicted from a 64 MiB cache"
        );
        assert_eq!(
            u1 - u0,
            (e1 - e0) * per,
            "get {i}: {} new entries charged {} B, want {per} B each \
             (PAGE_CHARGE + ENTRY_OVERHEAD)",
            e1 - e0,
            u1 - u0
        );
    }
    let (e, u) = (db.cache_entries(), db.cache_usage());
    assert!(e >= 100, "fixture: {e} pages cached");
    assert_eq!(
        u,
        e * per,
        "{e} cached pages charge {u} B, want {per} B each"
    );
    db.close().unwrap();
}
