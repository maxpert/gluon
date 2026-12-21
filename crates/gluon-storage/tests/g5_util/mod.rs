//! Slice 044a (G5, the cold `get`): shared helpers for `tests/g5_*.rs`.
//!
//! Every file that includes this module declares `mod g3c_util; mod
//! g3d_util; mod g4_util; mod g5_util;`.
//!
//! # The API under test (slice 044a)
//!
//! ```text
//! gluon_storage::Options::read_gap_pages: u8         default 1, 0..=63, else InvalidArgument at open;
//!                                                    the writer's R = min(g + 1, 64)
//! gluon_storage::table2::Table2::get_value_gap(key, snapshot, &mut C, &mut Vec<u8>, g: u8)
//!     -> Result<Option<Found>>                       `get_value` at the reader gap `g`
//! gluon_storage::page::canary::Canary::{VerifyReadThrough, AdmitReadThrough}   (--cfg gluon_canary)
//! ```
//!
//! # The rule, as the tests read it ([`expect_get`])
//!
//! Written from the slice file (Contents 2, ruling 2 and ruling 12) and
//! design 04 §3.2 "Cold path", for one table and a cache state `resident`
//! (a set of `(page, class)`):
//!
//! - The lookup visits key pages in order (the fence's group, then each
//!   `CONT_NEXT` successor). For each visited key page `p` with run `r`:
//!   - **cached:** no read;
//!   - **missed, `r ≤ g + 1`:** one read from `p` to the last run page of
//!     the group not resident (`p` alone when every run page is resident or
//!     `r` = 0). The key page is verified and admitted (`Protected` when
//!     `r > 0`, else `Normal`); each run page of the read that the value
//!     needs, and is not resident, is verified and admitted `Normal`; every
//!     other non-resident page of the read is **read-through**: not
//!     verified, not admitted. Resident pages inside the read are served
//!     from the cache (their bytes dropped unchecked).
//!   - **missed, `r > g + 1`:** one 4 KiB read of `p`, verified, admitted.
//! - **The value** (the last visited key page's entry):
//!   - inline, tombstone: nothing more;
//!   - run: the value's pages `p + 1 + ⌊start / 4096⌋ ..= p + 1 + ⌊(end −
//!     1) / 4096⌋` not resident and not admitted by the key page's read are
//!     split into clusters whose inner gaps (pages strictly between two
//!     missing pages) are at most `g`; one read per cluster, from its first
//!     to its last missing page. Missing pages are verified and admitted
//!     `Normal`; resident pages inside a cluster are served from the cache.
//!   - large: one read of the extent (directory pages, then the segments),
//!     as on `main`.
//! - Every page verified is verified exactly once: `page_checks` grows by
//!   the number of pages admitted.
//!
//! Order of reads: the key pages' reads come first, in visit order (each
//! depends on the one before); the value's cluster reads follow, in an
//! order the slice does not fix (compared as a sorted list).
//!
//! # Fixtures
//!
//! A [`Fixture`] is a table built with `Table2Builder` from a list of
//! [`Entry`]s, written to a `SimFs`, opened through `g3d_util::LogFs`
//! (every read logged) and once more directly (`oracle`, for where a key
//! lives: the fence and `Table2::get`, whose `ValueLoc` names the value's
//! pages). A [`Donor`] holds every verified page of a fixture (key pages
//! and run pages), to put a chosen cache state in a [`G5Cache`] without
//! reads.
//!
//! Seeds: `GLUON_G5_SEED` replays one seed; otherwise `0..GLUON_G5_SEEDS`
//! (default per test, 20 at most). Every failure message names its seed.

#![allow(dead_code)]

pub mod engine;
pub mod named;

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::cache::Priority;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, MAX_SEQ, Seq};
use gluon_storage::page::DIR_ENTRIES;
use gluon_storage::table2::{
    BuilderConfig, CachedPage, Found, MemSink, ObjectIdentity, PAGE_SIZE, PageClass, Table2,
    Table2Builder, Table2Cache, Table2Options, ValueKind, ValueLoc, page_checks,
};
use gluon_storage::{Error, Result};

use crate::g3d_util::{Geometry, LogFs, PageClass2};

/// Bytes of a page.
pub const PS: u64 = PAGE_SIZE as u64;

/// The gaps acceptance 1 and 2 name.
pub const GAPS: [u8; 3] = [0, 1, 4];

// ---------------------------------------------------------------------------
// Seeds and knobs

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `GLUON_G5_SEED` replays one seed; otherwise `0..GLUON_G5_SEEDS`
/// (default `default`).
pub fn g5_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_G5_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_G5_SEEDS").unwrap_or(default)).collect()
}

/// A knob from the environment.
pub fn knob(name: &str, default: u64) -> u64 {
    env_u64(name).unwrap_or(default)
}

/// A short printable form of a key.
pub fn show(k: &[u8]) -> String {
    crate::g3c_util::show(k)
}

// ---------------------------------------------------------------------------
// Entries and the model

/// One table entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: Kind,
    pub value: Vec<u8>,
}

impl Entry {
    pub fn put(key: &[u8], seq: Seq, value: Vec<u8>) -> Entry {
        Entry {
            key: key.to_vec(),
            seq,
            kind: Kind::Value,
            value,
        }
    }

    pub fn del(key: &[u8], seq: Seq) -> Entry {
        Entry {
            key: key.to_vec(),
            seq,
            kind: Kind::Tombstone,
            value: Vec::new(),
        }
    }
}

/// Internal order: key ascending, seq descending.
pub fn sort_internal(es: &mut [Entry]) {
    es.sort_by(|a, b| a.key.cmp(&b.key).then(b.seq.cmp(&a.seq)));
}

/// The newest entry of `key` at `snap` in `es` (internal order).
pub fn model_get<'e>(es: &'e [Entry], key: &[u8], snap: Seq) -> Option<&'e Entry> {
    let lo = es.partition_point(|e| e.key.as_slice() < key);
    es[lo..]
        .iter()
        .take_while(|e| e.key == key)
        .find(|e| e.seq <= snap)
}

/// A 16-byte key.
pub fn key16(i: usize) -> Vec<u8> {
    let k = format!("key{i:013}");
    assert_eq!(k.len(), 16);
    k.into_bytes()
}

/// A `len`-byte value naming its key and `tag`, with a pattern a splice at
/// a page boundary would break.
pub fn val(key: &[u8], tag: u64, len: usize) -> Vec<u8> {
    crate::g3c_util::value(key, tag, len)
}

// ---------------------------------------------------------------------------
// Fixtures

/// The directory test tables live in.
pub const DIR: &str = "g5";

pub fn identity(n: u64) -> ObjectIdentity {
    ObjectIdentity {
        store_uuid: [0x44; 16],
        origin_shard: 0,
        object_id: n,
        nonce: 0x0440_A000 + n,
    }
}

fn table_path(id: &ObjectIdentity) -> PathBuf {
    Path::new(DIR).join(format!("{:016x}.gtb", id.object_id))
}

/// Writer numbers: `C`, `O`, `S`, `R`, tie 75.
pub fn config(c: usize, o: usize, s: usize, r: usize) -> BuilderConfig {
    BuilderConfig {
        inline_max: c,
        old_inline_max: o,
        tie_min_fill: BuilderConfig::DEFAULT_TIE_MIN_FILL,
        small_value_max: s,
        run_cap_pages: r,
        lean_pages: false,
        value_layout: gluon_storage::page::ValueLayout::Runs,
    }
}

/// A table on a `SimFs`, read through a [`LogFs`].
pub struct Fixture {
    pub name: String,
    pub config: BuilderConfig,
    pub id: ObjectIdentity,
    /// The entries, in internal order.
    pub entries: Vec<Entry>,
    /// The table file's bytes.
    pub bytes: Vec<u8>,
    pub log: LogFs,
    /// Opened through `log`: the table under test.
    pub table: Table2,
    /// Opened on the file system directly: where keys live.
    pub oracle: Table2,
    pub geo: Geometry,
}

impl Fixture {
    /// Builds `entries` (sorted here) with `config` into a table.
    pub fn build(name: &str, config: BuilderConfig, mut entries: Vec<Entry>) -> Fixture {
        sort_internal(&mut entries);
        let id = identity(0x44);
        let opts = Table2Options {
            groups: config,
            ..Table2Options::default()
        };
        let mut b = Table2Builder::new(MemSink::default(), opts, id)
            .unwrap_or_else(|e| panic!("{name}: test bug: Table2Builder::new: {e}"));
        for e in &entries {
            b.add(&e.key, e.seq, e.kind, &e.value)
                .unwrap_or_else(|err| panic!("{name}: test bug: add {}: {err}", show(&e.key)));
        }
        let (sink, meta) = b
            .finish()
            .unwrap_or_else(|e| panic!("{name}: test bug: finish: {e}"));
        assert_eq!(sink.pages.len() as u64, u64::from(meta.pages));
        let bytes = sink.pages.as_flattened().to_vec();
        Fixture::from_bytes(name, config, id, entries, bytes)
    }

    /// The table `bytes` (of `entries`, built with `config`) opened.
    pub fn from_bytes(
        name: &str,
        config: BuilderConfig,
        id: ObjectIdentity,
        entries: Vec<Entry>,
        bytes: Vec<u8>,
    ) -> Fixture {
        let sim = SimFs::new();
        let raw: Arc<dyn Fs> = Arc::new(sim.clone());
        raw.create_dir_all(Path::new(DIR)).unwrap();
        let path = table_path(&id);
        let mut f = raw.create(&path).unwrap();
        f.append(&bytes).unwrap();
        f.sync().unwrap();
        raw.sync_dir(Path::new(DIR)).unwrap();
        let pages = (bytes.len() / PAGE_SIZE) as u32;
        let log = LogFs::over(Arc::clone(&raw));
        let table = Table2::open(&log.arc(), &path, pages, id)
            .unwrap_or_else(|e| panic!("{name}: test bug: open: {e}"));
        let oracle = Table2::open(&raw, &path, pages, id)
            .unwrap_or_else(|e| panic!("{name}: test bug: open the oracle: {e}"));
        log.take();
        let geo = Geometry::of(&oracle);
        Fixture {
            name: name.to_owned(),
            config,
            id,
            entries,
            bytes,
            log,
            table,
            oracle,
            geo,
        }
    }

    /// This table with byte `at` of the file XORed with `mask` (a page of
    /// the group region: the open, which reads the footer, filter and
    /// index, still succeeds).
    pub fn flipped(&self, at: u64, mask: u8) -> Fixture {
        let mut b = self.bytes.clone();
        b[at as usize] ^= mask;
        Fixture::from_bytes(
            &format!("{} (byte {at} ^ {mask:#04x})", self.name),
            self.config,
            self.id,
            self.entries.clone(),
            b,
        )
    }

    /// The table reads logged since the last call, as `(first page,
    /// pages)`, in order. Panics on a read that is not whole pages.
    pub fn reads(&self) -> Vec<(u32, u64)> {
        pages_of_reads(&self.log.take(), &self.name)
    }

    /// The groups whose run is exactly `run` pages.
    pub fn groups_with_run(&self, run: u64) -> Vec<u32> {
        (0..self.geo.groups())
            .filter(|&o| self.geo.len[o as usize] - 1 == run)
            .collect()
    }

    /// The distinct user keys of group `o` (an entry's key is in the group
    /// that holds the entry).
    pub fn keys_of(&self, o: u32) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        for e in &self.entries {
            if self.geo.group_of(&e.key, e.seq) == o && out.last() != Some(&e.key) {
                out.push(e.key.clone());
            }
        }
        out
    }

    /// Where the newest version of `key` at `snap` lives (see [`locate`]).
    pub fn locate(&self, key: &[u8], snap: Seq) -> Located {
        locate(&self.oracle, &self.geo, key, snap)
    }

    /// [`expect_get`] for this table.
    pub fn expect(
        &self,
        key: &[u8],
        snap: Seq,
        resident: &BTreeSet<(u32, PageClass2)>,
        g: u8,
    ) -> Expect {
        expect_get(
            &self.geo,
            self.oracle.footer().large_first,
            &self.locate(key, snap),
            resident,
            g,
        )
    }

    /// Every verified page of this table, for seeding caches.
    pub fn donor(&self) -> Donor {
        Donor::of(self)
    }
}

/// `log`'s reads as `(first page, pages)`.
pub fn pages_of_reads(log: &[crate::g3d_util::Read], ctx: &str) -> Vec<(u32, u64)> {
    log.iter()
        .map(|r| {
            assert!(
                r.offset % PS == 0 && r.len % PS == 0 && r.len > 0,
                "{ctx}: a read of {} B at {} is not whole pages",
                r.len,
                r.offset
            );
            ((r.offset / PS) as u32, r.len / PS)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// A cache that logs

/// A [`Table2Cache`] for one table: unbounded, logging every insert with
/// its priority (`None` for `Table2Cache::insert`, which the table must not
/// call: slice 043), and counting hits and misses. Pages may be put in or
/// taken out directly, to set a cache state.
#[derive(Default)]
pub struct G5Cache {
    pages: HashMap<(u32, PageClass2), Arc<CachedPage>>,
    object: Option<u64>,
    /// Every insert, in order.
    pub inserts: Vec<(u32, PageClass2, Option<Priority>)>,
    pub hits: u64,
    pub misses: u64,
}

impl G5Cache {
    pub fn new() -> G5Cache {
        G5Cache::default()
    }

    /// The pages held.
    pub fn resident(&self) -> BTreeSet<(u32, PageClass2)> {
        self.pages.keys().copied().collect()
    }

    pub fn holds(&self, page: u32, class: PageClass2) -> bool {
        self.pages.contains_key(&(page, class))
    }

    /// Puts a verified page in (no log).
    pub fn put(&mut self, page: u32, class: PageClass2, p: Arc<CachedPage>) {
        self.pages.insert((page, class), p);
    }

    /// Takes a page out; whether it was held.
    pub fn evict(&mut self, page: u32, class: PageClass2) -> bool {
        self.pages.remove(&(page, class)).is_some()
    }

    pub fn clear(&mut self) {
        self.pages.clear();
        self.clear_log();
    }

    pub fn clear_log(&mut self) {
        self.inserts.clear();
        self.hits = 0;
        self.misses = 0;
    }

    /// The pages inserted since the last [`G5Cache::clear_log`].
    pub fn inserted(&self) -> BTreeSet<(u32, PageClass2)> {
        self.inserts.iter().map(|&(p, c, _)| (p, c)).collect()
    }

    fn note_object(&mut self, object_id: u64) {
        match self.object {
            None => self.object = Some(object_id),
            Some(o) => assert_eq!(o, object_id, "test bug: a G5Cache serves one table"),
        }
    }
}

impl Table2Cache for G5Cache {
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        self.note_object(object_id);
        let r = self.pages.get(&(page, PageClass2::from(class))).cloned();
        if r.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        r
    }

    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        self.note_object(object_id);
        let c = PageClass2::from(class);
        self.inserts.push((page, c, None));
        self.pages.insert((page, c), value);
    }

    fn insert_with(
        &mut self,
        object_id: u64,
        page: u32,
        class: PageClass,
        value: Arc<CachedPage>,
        priority: Priority,
    ) {
        self.note_object(object_id);
        let c = PageClass2::from(class);
        self.inserts.push((page, c, Some(priority)));
        self.pages.insert((page, c), value);
    }
}

/// Every page of a fixture's group region, verified: each key page
/// (`Key`) and each run page (`Run`), from `get_value` of every entry at
/// its own seq through a cache of its own (`main`'s API, on the oracle).
pub struct Donor {
    pub pages: HashMap<(u32, PageClass2), Arc<CachedPage>>,
}

impl Donor {
    pub fn of(fx: &Fixture) -> Donor {
        let mut c = G5Cache::new();
        let mut out = Vec::new();
        for e in &fx.entries {
            fx.oracle
                .get_value(&e.key, e.seq, &mut c, &mut out)
                .unwrap_or_else(|err| panic!("{}: test bug: donor get_value: {err}", fx.name))
                .unwrap_or_else(|| panic!("{}: test bug: donor found nothing", fx.name));
        }
        let want = fx.geo.pages_of(0..fx.geo.groups());
        let got = c.resident();
        assert!(
            want.is_subset(&got),
            "{}: test bug: the donor lacks pages {:?}",
            fx.name,
            want.difference(&got).take(8).collect::<Vec<_>>()
        );
        Donor { pages: c.pages }
    }

    /// Puts `pages` into `cache`.
    pub fn seed(&self, cache: &mut G5Cache, pages: impl IntoIterator<Item = (u32, PageClass2)>) {
        for k in pages {
            let p = self
                .pages
                .get(&k)
                .unwrap_or_else(|| panic!("test bug: the donor has no page {k:?}"));
            cache.put(k.0, k.1, Arc::clone(p));
        }
    }
}

// ---------------------------------------------------------------------------
// The rule

/// Where a lookup goes: the key pages it visits (group ordinals, in
/// order) and what it finds.
#[derive(Debug, Clone)]
pub struct Located {
    pub visited: Vec<u32>,
    pub found: Option<Found>,
}

/// Where `key` at `snap` lives in `t`: `Table2::get` (the format's lookup:
/// the fence, then `CONT_NEXT`) through a logging cache of its own; the
/// key pages it inserted are the ones it visited.
pub fn locate(t: &Table2, geo: &Geometry, key: &[u8], snap: Seq) -> Located {
    let mut c = G5Cache::new();
    let found = t
        .get(key, snap, &mut c)
        .unwrap_or_else(|e| panic!("test bug: oracle get {}: {e}", show(key)));
    let visited = c
        .inserts
        .iter()
        .filter(|i| i.1 == PageClass2::Key)
        .map(|i| {
            geo.group_at_page(i.0)
                .unwrap_or_else(|| panic!("test bug: key page {} is no group's", i.0))
        })
        .collect();
    Located { visited, found }
}

/// The run pages (logical page numbers) a found entry's value lies on.
pub fn needed_pages(f: &Found) -> Vec<u32> {
    match f.value {
        ValueLoc::Run { start, end } => {
            let ps = PAGE_SIZE as u32;
            let first = f.group.page + 1 + start / ps;
            let last = f.group.page + 1 + (end - 1) / ps;
            (first..=last).collect()
        }
        _ => Vec::new(),
    }
}

/// What one `get` must do.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Expect {
    /// Reads as `(first page, pages)`: key pages first, in visit order,
    /// then the value's.
    pub reads: Vec<(u32, u64)>,
    /// How many of `reads` are key-page reads (the rest are the value's).
    pub key_reads: usize,
    /// Pages verified and admitted.
    pub admitted: BTreeSet<(u32, PageClass2)>,
    /// Pages read that are neither admitted nor resident.
    pub read_through: BTreeSet<u32>,
    /// Key pages admitted, with their expected priority.
    pub key_priority: Vec<(u32, Priority)>,
}

impl Expect {
    pub fn pages_moved(&self) -> u64 {
        self.reads.iter().map(|r| r.1).sum()
    }
}

/// Splits sorted pages into clusters whose inner gaps are at most `g`:
/// `(first, pages)` each.
pub fn clusters(missing: &[u32], g: u8) -> Vec<(u32, u64)> {
    let mut out: Vec<(u32, u64)> = Vec::new();
    let mut prev: Option<u32> = None;
    for &p in missing {
        match prev {
            Some(q) if p - q - 1 <= u32::from(g) => {
                let last = out.last_mut().unwrap();
                last.1 = u64::from(p - last.0) + 1;
            }
            _ => out.push((p, 1)),
        }
        prev = Some(p);
    }
    out
}

/// The pages of the large extent `r`: directory pages, then the data.
pub fn large_extent(large_first: u32, first_page: u32, len: u32) -> (u32, u64) {
    let len = len as usize;
    let segments = len.div_ceil(65_536);
    let pages = segments.div_ceil(DIR_ENTRIES) + len.div_ceil(PAGE_SIZE);
    (large_first + first_page, pages as u64)
}

/// The rule (module docs) for a `get` whose lookup is `loc`, on a cache
/// holding `resident`, at gap `g`.
pub fn expect_get(
    geo: &Geometry,
    large_first: u32,
    loc: &Located,
    resident: &BTreeSet<(u32, PageClass2)>,
    g: u8,
) -> Expect {
    let mut x = Expect::default();
    let n = loc.visited.len();
    let needed: Vec<u32> = loc.found.as_ref().map(needed_pages).unwrap_or_default();
    let mut covered: BTreeSet<u32> = BTreeSet::new();
    for (i, &o) in loc.visited.iter().enumerate() {
        let p = geo.page[o as usize];
        let run = geo.len[o as usize] - 1;
        let last = i + 1 == n && loc.found.is_some();
        if resident.contains(&(p, PageClass2::Key)) {
            continue;
        }
        x.admitted.insert((p, PageClass2::Key));
        x.key_priority.push((
            p,
            if run > 0 {
                Priority::Protected
            } else {
                Priority::Normal
            },
        ));
        x.key_reads += 1;
        if run <= u64::from(g) + 1 {
            let end = (1..=run as u32)
                .rev()
                .map(|j| p + j)
                .find(|&q| !resident.contains(&(q, PageClass2::Run)))
                .unwrap_or(p);
            x.reads.push((p, u64::from(end - p) + 1));
            for q in p + 1..=end {
                if resident.contains(&(q, PageClass2::Run)) {
                    continue;
                }
                if last && needed.contains(&q) {
                    x.admitted.insert((q, PageClass2::Run));
                    covered.insert(q);
                } else {
                    x.read_through.insert(q);
                }
            }
        } else {
            x.reads.push((p, 1));
        }
    }
    if let Some(f) = &loc.found {
        match f.value {
            ValueLoc::Run { .. } => {
                let missing: Vec<u32> = needed
                    .iter()
                    .copied()
                    .filter(|&q| !resident.contains(&(q, PageClass2::Run)) && !covered.contains(&q))
                    .collect();
                for &q in &missing {
                    x.admitted.insert((q, PageClass2::Run));
                }
                x.reads.extend(clusters(&missing, g));
            }
            ValueLoc::Large(r) => x.reads.push(large_extent(large_first, r.first_page, r.len)),
            _ => {}
        }
    }
    x
}

/// The value bytes and kind the model gives for `key` at `snap`: `None`
/// when the table holds no version visible there.
pub fn want_of(es: &[Entry], key: &[u8], snap: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
    model_get(es, key, snap).map(|e| (e.seq, e.kind, e.value.clone()))
}

/// The outcome of one measured `get_value_gap`.
#[derive(Debug)]
pub struct Got {
    pub result: Result<Option<Found>>,
    pub value: Vec<u8>,
    pub reads: Vec<(u32, u64)>,
    pub checks: u64,
    pub inserts: Vec<(u32, PageClass2, Option<Priority>)>,
}

/// `get_value_gap(key, snap, cache, .., g)` on `fx.table`, measured; no
/// panic escapes (a panic is reported as one, naming `ctx`).
pub fn run_get(fx: &Fixture, cache: &mut G5Cache, key: &[u8], snap: Seq, g: u8, ctx: &str) -> Got {
    fx.log.take();
    cache.clear_log();
    let c0 = page_checks();
    let mut out = Vec::new();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fx.table.get_value_gap(key, snap, cache, &mut out, g)
    }));
    let result = match r {
        Ok(r) => r,
        Err(p) => panic!(
            "{ctx}: get_value_gap {} at gap {g} panicked: {}",
            show(key),
            panic_text(p.as_ref())
        ),
    };
    let checks = page_checks() - c0;
    Got {
        result,
        value: out,
        reads: fx.reads(),
        checks,
        inserts: cache.inserts.clone(),
    }
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "a non-string panic".to_owned()
    }
}

/// One `get_value_gap` checked against the model and the rule, exactly:
/// the result, the reads, the pages admitted (each once, with its
/// priority), `page_checks`, and the cache after. Returns what the rule
/// said.
pub fn check_get(
    fx: &Fixture,
    cache: &mut G5Cache,
    key: &[u8],
    snap: Seq,
    g: u8,
    ctx: &str,
) -> Expect {
    let ctx = format!("{ctx}: {} at seq {snap}, gap {g}", show(key));
    let resident0 = cache.resident();
    let loc = fx.locate(key, snap);
    let x = expect_get(&fx.geo, fx.oracle.footer().large_first, &loc, &resident0, g);
    let got = run_get(fx, cache, key, snap, g, &ctx);
    let found = got
        .result
        .unwrap_or_else(|e| panic!("{ctx}: get_value_gap: {e}"));
    // The result.
    let want = want_of(&fx.entries, key, snap);
    match (&found, &want) {
        (None, None) => {}
        (Some(f), Some((seq, kind, v))) => {
            assert_eq!(f.seq, *seq, "{ctx}: the version found");
            assert_eq!(
                f.kind == ValueKind::Tombstone,
                *kind == Kind::Tombstone,
                "{ctx}: tombstone or not"
            );
            assert!(
                got.value == *v,
                "{ctx}: a wrong value: {} B, want {} B",
                got.value.len(),
                v.len()
            );
        }
        _ => panic!(
            "{ctx}: found {:?}, want {:?}",
            found.map(|f| f.seq),
            want.as_ref().map(|w| w.0)
        ),
    }
    assert_eq!(found, loc.found, "{ctx}: get_value_gap and get disagree");
    // The reads: key pages first, in order; the value's in any order.
    let k = x.key_reads.min(got.reads.len());
    assert_eq!(
        &got.reads[..k],
        &x.reads[..x.key_reads],
        "{ctx}: the key-page reads (first page, pages); all reads {:?}, want {:?} \
         (resident {:?})",
        got.reads,
        x.reads,
        resident0
    );
    let mut gv = got.reads[k..].to_vec();
    let mut xv = x.reads[x.key_reads..].to_vec();
    gv.sort_unstable();
    xv.sort_unstable();
    assert_eq!(
        gv, xv,
        "{ctx}: the value's reads (first page, pages); all reads {:?}, want {:?}",
        got.reads, x.reads
    );
    // Admission: exactly the key page and the needed pages, each once.
    let inserted: BTreeSet<(u32, PageClass2)> = got.inserts.iter().map(|i| (i.0, i.1)).collect();
    assert_eq!(
        inserted, x.admitted,
        "{ctx}: pages admitted (read-through pages {:?} must not be)",
        x.read_through
    );
    assert_eq!(
        got.inserts.len(),
        x.admitted.len(),
        "{ctx}: a page admitted twice: {:?}",
        got.inserts
    );
    for &(p, c, pr) in &got.inserts {
        let want = match c {
            PageClass2::Key => x
                .key_priority
                .iter()
                .find(|kp| kp.0 == p)
                .map(|kp| kp.1)
                .unwrap_or(Priority::Normal),
            PageClass2::Run => Priority::Normal,
        };
        assert_eq!(
            pr,
            Some(want),
            "{ctx}: page {p} ({c:?}) admitted with {pr:?}, want {want:?} through insert_with"
        );
    }
    assert_eq!(
        got.checks,
        x.admitted.len() as u64,
        "{ctx}: page verifications: each admitted page once, nothing else (read-through \
         pages {:?})",
        x.read_through
    );
    let mut after = resident0.clone();
    after.extend(x.admitted.iter().copied());
    assert_eq!(cache.resident(), after, "{ctx}: the cache after");
    x
}

/// Checks the result of a `get` that may fail: `Ok` with the model's
/// answer, or `Err(Corruption)`; never a wrong value. Returns whether it
/// succeeded.
pub fn ok_or_corruption(fx: &Fixture, got: &Got, key: &[u8], snap: Seq, ctx: &str) -> bool {
    match &got.result {
        Ok(found) => {
            let want = want_of(&fx.entries, key, snap);
            let ok = match (found, &want) {
                (None, None) => true,
                (Some(f), Some((seq, kind, v))) => {
                    f.seq == *seq
                        && (f.kind == ValueKind::Tombstone) == (*kind == Kind::Tombstone)
                        && got.value == *v
                }
                _ => false,
            };
            assert!(
                ok,
                "{ctx}: {}: Ok with a wrong answer ({:?}, {} B), want {:?}",
                show(key),
                found.map(|f| f.seq),
                got.value.len(),
                want.map(|w| (w.0, w.2.len()))
            );
            true
        }
        Err(Error::Corruption(_)) => false,
        Err(e) => panic!("{ctx}: {}: an error other than Corruption: {e}", show(key)),
    }
}

// ---------------------------------------------------------------------------
// Table fixtures for exact counts

/// Value length of entry `i` of [`small_runs`]: 100 (inline), 1,000 and
/// 900 (run values within `S` = 1,024, so rule 5 caps each group's run
/// at `R` pages; 1,000 B values often lie on two pages), empty, a
/// tombstone (`None`), and now and then a large value.
pub fn small_runs_len(i: usize) -> Option<usize> {
    if i % 97 == 50 {
        return Some(70_000);
    }
    match i % 8 {
        0 | 3 => Some(100),
        1 | 4 | 6 => Some(1_000),
        2 => Some(900),
        5 => Some(0),
        _ => None,
    }
}

/// `C` = 512, `O` = 0, `S` = 1,024 and run cap `R` = `r`: groups of
/// inline and run values whose runs are `r` pages (but a tail group).
pub fn small_runs(r: usize) -> Fixture {
    let mut es = Vec::new();
    for i in 0..1_200usize {
        let k = key16(i);
        match small_runs_len(i) {
            Some(len) => es.push(Entry::put(&k, 10 + i as Seq, val(&k, 1, len))),
            None => es.push(Entry::del(&k, 10 + i as Seq)),
        }
    }
    Fixture::build(
        &format!("small_runs(R = {r})"),
        config(512, 0, 1_024, r),
        es,
    )
}

/// `C` = 512, rule 5 off: 9,000 B values (three or four pages each) among
/// 1,000 B ones; long runs.
pub fn big_runs() -> Fixture {
    let mut es = Vec::new();
    for i in 0..240usize {
        let k = key16(i);
        let len = if i % 2 == 0 { 9_000 } else { 1_000 };
        es.push(Entry::put(&k, 10 + i as Seq, val(&k, 2, len)));
    }
    Fixture::build("big_runs", config(512, 0, 0, 2), es)
}

/// `C` = 512: 65,536 B values (16 or 17 pages) among 1,000 B ones.
pub fn max_runs() -> Fixture {
    let mut es = Vec::new();
    for i in 0..24usize {
        let k = key16(i);
        let len = if i % 2 == 0 { 65_536 } else { 1_000 + 300 * i };
        es.push(Entry::put(&k, 10 + i as Seq, val(&k, 3, len)));
    }
    Fixture::build("max_runs", config(512, 0, 0, 2), es)
}

/// `C` = 512: 100 B values only; every group has run 0.
pub fn inline_only() -> Fixture {
    let mut es = Vec::new();
    for i in 0..600usize {
        let k = key16(i);
        es.push(Entry::put(&k, 10 + i as Seq, val(&k, 4, 100)));
    }
    Fixture::build("inline_only", config(512, 0, 128, 2), es)
}

/// Keys of every group of `fx` whose newest version is of `kind` (by
/// `ValueLoc`), each with its group.
pub fn keys_where(fx: &Fixture, f: impl Fn(&Found) -> bool) -> Vec<(u32, Vec<u8>)> {
    let mut out = Vec::new();
    let mut prev: Option<&[u8]> = None;
    for e in &fx.entries {
        if prev == Some(e.key.as_slice()) {
            continue;
        }
        prev = Some(&e.key);
        let loc = fx.locate(&e.key, MAX_SEQ);
        if let Some(found) = &loc.found
            && f(found)
        {
            out.push((found.group.ordinal, e.key.clone()));
        }
    }
    out
}

pub fn is_run(f: &Found) -> bool {
    matches!(f.value, ValueLoc::Run { .. })
}

pub fn is_inline(f: &Found) -> bool {
    matches!(f.value, ValueLoc::Inline { .. })
}

pub fn run_pages_of(f: &Found) -> usize {
    needed_pages(f).len()
}

// ---------------------------------------------------------------------------
// Random tables (the table-level differential)

/// A random table: writer numbers, keys (16-byte, `FF` bytes, the empty
/// key, long keys), versions (some keys with dozens, spanning key pages),
/// tombstones, and values of every class: empty, inline, run (one page,
/// two pages, 4,096, 65,536) and large.
pub fn random_fixture(rng: &mut SimRng, name: &str) -> Fixture {
    let c = [0usize, 512, 2_048][rng.below(3) as usize];
    let o = if rng.below(2) == 0 { 0 } else { c };
    let s = [0usize, 128, 1_024, 4_096][rng.below(4) as usize];
    let r = 1 + rng.below(6) as usize;
    let cfg = config(c, o, s, r);
    let lens: [usize; 18] = [
        0, 1, 50, 100, 128, 129, 500, 700, 1_000, 1_000, 1_500, 1_500, 4_000, 4_096, 5_000, 9_000,
        20_000, 65_536,
    ];
    let n = 40 + rng.below(260) as usize;
    let mut keys: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            let mut k = key16(i * 3 + rng.below(3) as usize);
            if rng.below(16) == 0 {
                k.truncate(5 + rng.below(10) as usize);
            }
            k
        })
        .collect();
    keys.push(Vec::new());
    keys.push(vec![0xFF; 1]);
    keys.push(vec![0xFF; 16]);
    keys.push(vec![0xFF; 1_024]);
    let mut long = b"key0000000000050-".to_vec();
    long.resize(1_024, b'L');
    keys.push(long);
    keys.sort();
    keys.dedup();
    let mut es = Vec::new();
    let mut seq: Seq = 1;
    let mut total = 0usize;
    for k in &keys {
        let versions = match rng.below(40) {
            0 => 20 + rng.below(60) as usize,
            1..=4 => 2 + rng.below(4) as usize,
            _ => 1,
        };
        for v in 0..versions {
            seq += 1 + rng.below(3);
            if rng.below(12) == 0 {
                es.push(Entry::del(k, seq));
                continue;
            }
            let len = if rng.below(120) == 0 && total < 1 << 20 {
                70_000 + rng.below(70_000) as usize
            } else {
                let l = lens[rng.below(lens.len() as u64) as usize];
                if l > 4_096 && total > 3 << 20 { 100 } else { l }
            };
            total += len;
            es.push(Entry::put(k, seq, val(k, v as u64, len)));
        }
    }
    Fixture::build(&format!("{name} (C {c}, O {o}, S {s}, R {r})"), cfg, es)
}

/// Keys near the fixture's keys that it does not hold.
pub fn absent_keys(fx: &Fixture, rng: &mut SimRng, n: usize) -> Vec<Vec<u8>> {
    let mut out = vec![vec![0xFF; 2], b"\x00".to_vec(), b"zzz".to_vec()];
    for _ in 0..n {
        let e = &fx.entries[rng.below(fx.entries.len() as u64) as usize];
        let mut a = e.key.clone();
        a.push(rng.next_u64() as u8);
        out.push(a);
    }
    out.retain(|k| k.len() <= 1_024 && model_get(&fx.entries, k, MAX_SEQ).is_none());
    out.retain(|k| !fx.entries.iter().any(|e| &e.key == k));
    out
}
