//! Shared support for slice 038's tests (`tests/g3a_*.rs`): table v2 as a
//! library. It builds on G1's test support (`tests/g1_util`: the model, the
//! key shapes, the spec oracle for the group and large regions) and G2's
//! (`tests/g2_util`: SIMD levels, corpora, `no_panic`), each included by the
//! test file as `mod g1_util; mod g2_util;`, unchanged.
//!
//! # The API under test (slice 038)
//!
//! ```text
//! gluon_storage::table2
//!   Table2Options { groups: BuilderConfig, filter_millibits_per_key }
//!   trait PageSink { append(&PageBuf), finish() }   MemSink { pages }   FileSink::create(fs, path)
//!   trait BuildCharge { set(bytes) }
//!   Table2Builder::{new, with_kernels}(sink, options, identity) -> Result<Table2Builder<S>>
//!     .charged(Box<dyn BuildCharge>), .add(key, seq, kind, value), .buffered_bytes(),
//!     .finish() -> Result<(S, Table2Meta { identity, pages, footer })>
//!   parse_footer(&page, pages, &identity) -> Result<Footer>
//!   Table2::{open, open_with_kernels}(fs, path, pages, identity) -> Result<Table2>   (2 reads)
//!     .footer(), .context(), .index_context(), .may_contain(hash),
//!     .group(ordinal) -> Option<GroupLoc>, .group_last(ordinal) -> Option<(&[u8], Seq)>,
//!     .fence_get(key, snapshot), .fence_seek(key) -> Option<GroupLoc>,
//!     .descend(key, snapshot) -> Result<Option<GroupRef>>,
//!     .get(key, snapshot, &mut PageCache) -> Result<Option<Found>>,
//!     .read_value(&Found, &mut PageCache, &mut Vec<u8>) -> Result<()>,
//!     .iter() -> Table2Iter { seek(key), next() -> Result<Option<EntryRef>> }
//!   page_checks() -> u64                        page verifications on this thread
//! gluon_storage::page::index
//!   IndexContext, IndexPage, IndexEntry, parse_index_page(&page, page_no, level, &ctx),
//!   descend(&ctx, &mut fetch, key, snapshot, kernels) -> Result<Option<GroupRef>>
//! gluon_storage::page::KeyPageView::{trusted(&page, page_no, kernels), entry_into(i, &mut PageEntry)}
//! gluon_storage::page::canary::Canary::{MissingContNext, DescentNoLevelCheck, RunFromIndex}
//! ```
//!
//! # The reference writer ([`reference`])
//!
//! Written from the spec, independent of the implementation: G1's oracle
//! (`oracle_region`) for the group and large regions, then `GF2` filter
//! pages, index pages (partitioned by G1's close-rule oracle) and the
//! footer, each encoded here byte by byte. Every table the builder writes
//! must equal it; hostile tables are made by mutating its parts and
//! resealing.
//!
//! Seeds: `GLUON_G3A_SEED` replays one seed; otherwise `0..GLUON_G3A_SEEDS`
//! (default per test). Every failure names its seed, case and level.

#![allow(dead_code, unused_imports)]

pub mod inputs;
pub mod named;
pub mod reference;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, WritableFile};
pub use gluon_storage::key::cmp_internal;
pub use gluon_storage::page::KeyPageView;
pub use gluon_storage::page::index::{
    IndexContext, IndexEntry, IndexPage, PAGE_TYPE_INDEX, descend, parse_index_page,
};
pub use gluon_storage::table2::{
    BuildCharge, DEFAULT_FILTER_MILLIBITS_PER_KEY, EntryRef, FILTER_SLOTS_PER_PLANE, FOOTER_MAGIC,
    FileSink, Footer, Found, GroupLoc, MemSink, PAGE_TYPE_FILTER, PAGE_TYPE_FOOTER,
    PAGE_TYPE_WINDOW, PageCache, PageSink, TABLE_VERSION, Table2, Table2Builder, Table2Iter,
    Table2Meta, Table2Options, page_checks, parse_footer,
};
pub use reference::*;

pub use crate::g1_util::*;
pub use crate::g2_util::{Kernels, SimdLevel, levels, no_panic, scalar};

// ───────────────────────────── seeds and options ─────────────────────────────

/// `GLUON_G3A_SEED` replays one seed; otherwise `0..GLUON_G3A_SEEDS`
/// (default `default`).
pub fn g3a_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_G3A_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    (0..env_count("GLUON_G3A_SEEDS", default)).collect()
}

/// Table options with the given writer numbers and 10 bits per key.
///
/// The density is pinned at 10,000, not the default (11,000 since slice
/// 051): the goldens of `g3a_golden.rs` record `filter_millibits=10000`
/// and pin the format, not the default.
pub fn topts(c: BuilderConfig) -> Table2Options {
    Table2Options {
        groups: c,
        filter_millibits_per_key: 10_000,
    }
}

/// `(C, O)` with §1.4's other defaults (tie 75, `S` = 128, `R` = 2).
pub fn topts_co(c: usize, o: usize) -> Table2Options {
    topts(cfg_co(c, o))
}

/// `(C, O)` pairs of acceptance 1: `C` in {0, 512, 2048}, `O` in {0, `C`}.
pub const CO_PAIRS: [(usize, usize); 5] = [(0, 0), (512, 0), (512, 512), (2048, 0), (2048, 2048)];

/// The model's kind of a table entry's value class.
pub fn kind_of(vk: ValueKind) -> Kind {
    if vk == ValueKind::Tombstone {
        Kind::Tombstone
    } else {
        Kind::Value
    }
}

// ───────────────────────────── building ─────────────────────────────

/// Builds `model` into memory with `k`; panics (naming `ctx`) on any error.
pub fn build_pages(
    model: &Model,
    o: &Table2Options,
    id: ObjectIdentity,
    k: &'static Kernels,
    ctx: &str,
) -> (Vec<PageBuf>, Table2Meta) {
    let lv = k.level();
    let mut b = no_panic(|| Table2Builder::with_kernels(MemSink::default(), *o, id, k))
        .unwrap_or_else(|p| panic!("{ctx}: level {lv}: Table2Builder::with_kernels panicked: {p}"))
        .unwrap_or_else(|e| panic!("{ctx}: level {lv}: Table2Builder::with_kernels: {e}"));
    for e in model.entries() {
        no_panic(|| b.add(&e.key, e.seq, e.kind, &e.value))
            .unwrap_or_else(|p| panic!("{ctx}: level {lv}: add panicked: {p}"))
            .unwrap_or_else(|err| panic!("{ctx}: level {lv}: add: {err}"));
    }
    let (sink, meta) = no_panic(|| b.finish())
        .unwrap_or_else(|p| panic!("{ctx}: level {lv}: finish panicked: {p}"))
        .unwrap_or_else(|err| panic!("{ctx}: level {lv}: finish: {err}"));
    assert_eq!(
        sink.pages.len() as u64,
        u64::from(meta.pages),
        "{ctx}: level {lv}: the sink holds meta.pages pages"
    );
    (sink.pages, meta)
}

/// The store directory every test table lives in.
pub const DIR: &str = "db";

/// `db/{object_id:016x}.gtb`.
pub fn table_path(id: &ObjectIdentity) -> PathBuf {
    Path::new(DIR).join(format!("{:016x}.gtb", id.object_id))
}

/// A fresh `SimFs` holding `bytes` as table `id`'s file (synced).
pub fn fs_with_bytes(bytes: &[u8], id: &ObjectIdentity) -> (Arc<dyn Fs>, PathBuf) {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new(DIR)).expect("mkdir");
    let path = table_path(id);
    let mut f = fs.create(&path).expect("create");
    f.append(bytes).expect("append");
    f.sync().expect("sync");
    fs.sync_dir(Path::new(DIR)).expect("sync_dir");
    (fs, path)
}

pub fn fs_with(pages: &[PageBuf], id: &ObjectIdentity) -> (Arc<dyn Fs>, PathBuf) {
    fs_with_bytes(pages.as_flattened(), id)
}

/// Opens `pages` as a table of `pages.len()` pages (no panic escapes).
pub fn open_pages(
    pages: &[PageBuf],
    id: ObjectIdentity,
    k: &'static Kernels,
) -> Result<Table2, Error> {
    let (fs, path) = fs_with(pages, &id);
    match no_panic(|| Table2::open_with_kernels(&fs, &path, pages.len() as u32, id, k)) {
        Ok(r) => r,
        Err(p) => panic!("Table2::open panicked: {p}"),
    }
}

/// Opens a built table, panicking with `ctx` on an error.
pub fn open_ok(pages: &[PageBuf], id: ObjectIdentity, k: &'static Kernels, ctx: &str) -> Table2 {
    open_pages(pages, id, k).unwrap_or_else(|e| panic!("{ctx}: level {}: open: {e}", k.level()))
}

// ───────────────────────────── reading ─────────────────────────────

/// An owned entry: key, seq, kind, value bytes.
pub type Owned = (Vec<u8>, Seq, Kind, Vec<u8>);

/// Every entry through the iterator, owned.
pub fn scan_all(t: &Table2) -> Result<Vec<Owned>, Error> {
    let mut it = t.iter();
    let mut out = Vec::new();
    while let Some(e) = it.next()? {
        out.push((e.key.to_vec(), e.seq, kind_of(e.kind), e.value.to_vec()));
    }
    Ok(out)
}

/// `get` and `read_value`: the model's `(seq, kind, value)`.
pub fn get_owned(
    t: &Table2,
    key: &[u8],
    snapshot: Seq,
    cache: &mut PageCache,
) -> Result<Option<(Seq, Kind, Vec<u8>)>, Error> {
    let Some(f) = t.get(key, snapshot, cache)? else {
        return Ok(None);
    };
    let mut v = Vec::new();
    t.read_value(&f, cache, &mut v)?;
    Ok(Some((f.seq, kind_of(f.kind), v)))
}

/// The fence answer from first principles over the table's level 0
/// entries: the first key page whose last `(key, seq)` is not before
/// `(key, snapshot)` in internal order.
pub fn expected_fence_get(t: &Table2, key: &[u8], snapshot: Seq) -> Option<u32> {
    let n = t.footer().key_pages;
    (0..n).find(|&i| {
        let (k, s) = t.group_last(i).expect("group_last below key_pages");
        cmp_internal(k, s, key, snapshot) != std::cmp::Ordering::Less
    })
}

pub fn expected_fence_seek(t: &Table2, key: &[u8]) -> Option<u32> {
    let n = t.footer().key_pages;
    (0..n).find(|&i| t.group_last(i).expect("group_last").0 >= key)
}

/// Keys near the model's keys that are not in it: each key with a byte
/// appended, its last byte decremented, and a few absent extremes.
pub fn miss_keys(model: &Model, rng: &mut SimRng, n: usize) -> Vec<Vec<u8>> {
    let keys: Vec<&Vec<u8>> = model.0.keys().collect();
    let mut out = vec![Vec::new(), vec![0xFF; 1024], b"\x00".to_vec()];
    // An entry-free table (slice 049a) has no key to derive a miss from:
    // only the fixed misses above.
    let n = if keys.is_empty() { 0 } else { n };
    for _ in 0..n {
        let k = keys[rng.below(keys.len() as u64) as usize];
        let mut a = k.clone();
        a.push(rng.next_u64() as u8);
        out.push(a);
        if let Some(&last) = k.last() {
            let mut b = k.clone();
            *b.last_mut().unwrap() = last.wrapping_sub(1);
            out.push(b);
        }
    }
    out.retain(|k| k.len() <= 1024 && !model.0.contains_key(k));
    out
}

/// Checks an open table against `model`: the footer's counts, the iterator
/// (every entry, in order, with its value), `get` + `read_value` at the
/// latest snapshot, at the first versions' seqs, at a random snapshot and
/// below every version, misses, the fence (`fence_get`, `fence_seek`)
/// against first principles, tree descent against the fence, and `seek`.
pub fn check_table(t: &Table2, model: &Model, c: &BuilderConfig, ctx: &str, rng: &mut SimRng) {
    let f = t.footer();
    let want = model.entries();
    assert_eq!(f.entries, want.len() as u64, "{ctx}: footer entries");
    assert_eq!(
        f.distinct_keys,
        model.0.len() as u64,
        "{ctx}: footer distinct_keys"
    );
    assert_eq!(
        f.tombstones,
        want.iter().filter(|e| e.kind == Kind::Tombstone).count() as u64,
        "{ctx}: footer tombstones"
    );
    assert_eq!(f.smallest, want[0].key, "{ctx}: footer smallest");
    assert_eq!(f.largest, want[want.len() - 1].key, "{ctx}: footer largest");
    assert_eq!(
        (f.inline_max as usize, f.old_inline_max as usize),
        (c.inline_max, c.old_inline_max),
        "{ctx}: footer (C, O)"
    );

    // The iterator.
    let all = scan_all(t).unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    assert_eq!(all.len(), want.len(), "{ctx}: scan entry count");
    for (i, (g, m)) in all.iter().zip(&want).enumerate() {
        assert!(
            g.0 == m.key && g.1 == m.seq && g.2 == m.kind && g.3 == m.value,
            "{ctx}: scan entry {i}: got ({:02x?}, {}, {:?}, {} B), want ({:02x?}, {}, {:?}, {} B)",
            &g.0[..g.0.len().min(24)],
            g.1,
            g.2,
            g.3.len(),
            &m.key[..m.key.len().min(24)],
            m.seq,
            m.kind,
            m.value.len()
        );
    }

    // Point reads.
    let mut cache = PageCache::new();
    for (k, vs) in &model.0 {
        let kk = &k[..k.len().min(24)];
        let mut snaps = vec![MAX_SEQ];
        snaps.extend(vs.keys().take(3).map(|std::cmp::Reverse(s)| *s));
        let lo = vs.keys().last().map(|std::cmp::Reverse(s)| *s).unwrap_or(1);
        snaps.push(lo + rng.below(16));
        if lo > 1 {
            snaps.push(lo - 1);
        }
        for s in snaps {
            let got = get_owned(t, k, s, &mut cache)
                .unwrap_or_else(|e| panic!("{ctx}: get({kk:02x?}, {s}): {e}"));
            assert_eq!(got, model.get(k, s), "{ctx}: get({kk:02x?}, {s})");
            let fg = t.fence_get(k, s).map(|g| g.ordinal);
            assert_eq!(
                fg,
                expected_fence_get(t, k, s),
                "{ctx}: fence_get({kk:02x?}, {s})"
            );
            let d = t
                .descend(k, s)
                .unwrap_or_else(|e| panic!("{ctx}: descend({kk:02x?}, {s}): {e}"));
            assert_eq!(
                d.map(|r| (r.page, r.run, r.front)),
                t.fence_get(k, s).map(|g| (g.page, g.run, g.front)),
                "{ctx}: descend({kk:02x?}, {s}) against the fence"
            );
        }
        assert_eq!(
            t.fence_seek(k).map(|g| g.ordinal),
            expected_fence_seek(t, k),
            "{ctx}: fence_seek({kk:02x?})"
        );
    }
    for k in miss_keys(model, rng, 32) {
        let got = get_owned(t, &k, MAX_SEQ, &mut cache)
            .unwrap_or_else(|e| panic!("{ctx}: get(miss {:02x?}): {e}", &k[..k.len().min(24)]));
        assert_eq!(got, None, "{ctx}: get(miss {:02x?})", &k[..k.len().min(24)]);
        assert_eq!(
            t.fence_get(&k, MAX_SEQ).map(|g| g.ordinal),
            expected_fence_get(t, &k, MAX_SEQ),
            "{ctx}: fence_get(miss)"
        );
        assert_eq!(
            t.fence_seek(&k).map(|g| g.ordinal),
            expected_fence_seek(t, &k),
            "{ctx}: fence_seek(miss)"
        );
    }

    // The filter has no false negative.
    for k in model.0.keys() {
        assert!(
            t.may_contain(key_hash(k)),
            "{ctx}: filter false negative for {:02x?}",
            &k[..k.len().min(24)]
        );
    }

    // Seek: a few keys and misses, then the next entry.
    let keys: Vec<&Vec<u8>> = model.0.keys().collect();
    for _ in 0..8 {
        let probe = if rng.chance(1, 2) {
            keys[rng.below(keys.len() as u64) as usize].clone()
        } else {
            let mut k = keys[rng.below(keys.len() as u64) as usize].clone();
            k.push(0x00);
            k
        };
        let mut it = t.iter();
        it.seek(&probe)
            .unwrap_or_else(|e| panic!("{ctx}: seek: {e}"));
        let got = it
            .next()
            .unwrap_or_else(|e| panic!("{ctx}: next after seek: {e}"))
            .map(|e| (e.key.to_vec(), e.seq));
        let exp = want
            .iter()
            .find(|e| e.key.as_slice() >= probe.as_slice())
            .map(|e| (e.key.clone(), e.seq));
        assert_eq!(
            got,
            exp,
            "{ctx}: seek({:02x?})",
            &probe[..probe.len().min(24)]
        );
    }
}

/// Point reads on their own (slice 038 review, ruling 1), on a table no
/// scan has touched: for every model key at the latest snapshot, at its
/// second newest and its oldest version's seq (when it has more than one)
/// and just below its oldest, `get` + `read_value` through one cache and
/// `get_value` through another; then absent keys near the model's. Each
/// answer must be `Corruption` or exactly the model's. A wrong answer
/// returns at once as `InvalidArgument("wrong answer: ..")`, which
/// `assert_hostile` reports; otherwise the first `Corruption` (after every
/// read was checked), or `Ok`.
pub fn point_reads_against_model(t: &Table2, model: &Model) -> Result<(), Error> {
    use std::cmp::Reverse;
    type Ans<'a> = Option<(Seq, Kind, &'a [u8])>;
    let mut first: Option<Error> = None;
    let mut cache = PageCache::new();
    let mut cache_v = PageCache::new();
    let mut out = Vec::new();
    let mut probe = |key: &[u8], s: Seq, first: &mut Option<Error>| -> Result<(), Error> {
        let want: Ans = model
            .0
            .get(key)
            .and_then(|vs| vs.range(Reverse(s)..).next())
            .map(|(Reverse(q), (k, v))| (*q, *k, v.as_slice()));
        let wrong = |path: &str, got: Ans| {
            let shape = |w: Ans| w.map(|(q, k, v)| (q, k, v.len(), xxh3(v, 0)));
            Err(Error::InvalidArgument(format!(
                "wrong answer: {path}({:02x?}, {s}) gave {:?}, the model says {:?} \
                 (seq, kind, value length, value hash)",
                &key[..key.len().min(24)],
                shape(got),
                shape(want)
            )))
        };
        let mut note = |r: Result<(), Error>| match r {
            Ok(()) => Ok(()),
            Err(Error::Corruption(m)) => {
                first.get_or_insert(Error::Corruption(m));
                Ok(())
            }
            Err(e) => Err(e),
        };
        // `get`, then `read_value`.
        let r = t.get(key, s, &mut cache).and_then(|f| match f {
            None => Ok(None),
            Some(f) => t
                .read_value(&f, &mut cache, &mut out)
                .map(|()| Some((f.seq, kind_of(f.kind)))),
        });
        match r {
            Ok(f) => {
                let got = f.map(|(q, k)| (q, k, out.as_slice()));
                if got != want {
                    return wrong("get + read_value", got);
                }
            }
            Err(e) => note(Err(e))?,
        }
        // `get_value`.
        match t.get_value(key, s, &mut cache_v, &mut out) {
            Ok(f) => {
                let got = f.map(|f| (f.seq, kind_of(f.kind), out.as_slice()));
                if got != want {
                    return wrong("get_value", got);
                }
            }
            Err(e) => note(Err(e))?,
        }
        Ok(())
    };
    for (k, vs) in &model.0 {
        let mut snaps = vec![MAX_SEQ];
        if vs.len() > 1 {
            snaps.extend(vs.keys().nth(1).map(|Reverse(s)| *s));
            snaps.extend(vs.keys().last().map(|Reverse(s)| *s));
        }
        if let Some(Reverse(lo)) = vs.keys().last()
            && *lo > 1
        {
            snaps.push(lo - 1);
        }
        for s in snaps {
            probe(k, s, &mut first)?;
        }
    }
    let mut rng = SimRng::new(0x0038_6E75);
    for k in miss_keys(model, &mut rng, 16) {
        probe(&k, MAX_SEQ, &mut first)?;
    }
    match first {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Opens the table `pages` and reads everything it holds, against `model`
/// (the model the table was made from before it was made hostile): first
/// point reads on their own ([`point_reads_against_model`], before any
/// scan), then the iterator over every entry and value, `get` +
/// `read_value` of every key page's last entry, and descent to every key
/// page. The first error, if any; a wrong answer is `InvalidArgument`. A
/// panic is reported as a panic (the caller asserts there is none).
pub fn read_everything(
    pages: &[PageBuf],
    n_pages: u32,
    id: ObjectIdentity,
    k: &'static Kernels,
    model: &Model,
) -> Result<(), Error> {
    let (fs, path) = fs_with(pages, &id);
    read_everything_at(&fs, &path, n_pages, id, k, model)
}

pub fn read_everything_at(
    fs: &Arc<dyn Fs>,
    path: &Path,
    n_pages: u32,
    id: ObjectIdentity,
    k: &'static Kernels,
    model: &Model,
) -> Result<(), Error> {
    let t = Table2::open_with_kernels(fs, path, n_pages, id, k)?;
    // Point reads first, on their own: the scan's checks across key pages
    // must not be what stands between a hostile table and a wrong `get`.
    let gets = point_reads_against_model(&t, model);
    if let Err(e) = &gets
        && !matches!(e, Error::Corruption(_))
    {
        return gets;
    }
    scan_all(&t)?;
    let mut cache = PageCache::new();
    for i in 0..t.footer().key_pages {
        let Some((key, seq)) = t.group_last(i).map(|(k, s)| (k.to_vec(), s)) else {
            continue;
        };
        // A wrong answer is not Corruption: it fails `assert_hostile`.
        let wrong = |what: &str| Err(Error::InvalidArgument(format!("wrong answer: {what}")));
        match t.get(&key, seq, &mut cache)? {
            Some(f) => {
                if f.seq != seq || f.group.ordinal != i {
                    return wrong("get of a key page's last entry");
                }
                let mut v = Vec::new();
                t.read_value(&f, &mut cache, &mut v)?;
            }
            None => return wrong("get of a key page's last entry found nothing"),
        }
        let d = t.descend(&key, seq)?.map(|r| (r.page, r.run, r.front));
        let g = t.group(i).map(|g| (g.page, g.run, g.front));
        if d != g {
            return wrong("descent disagrees with index level 0");
        }
    }
    gets
}

/// Asserts that reading the hostile table `pages`, made from `model`'s
/// table, is `Corruption`: never a panic, never a wrong answer (point reads
/// on their own included) and never a success.
#[track_caller]
pub fn assert_hostile(
    pages: &[PageBuf],
    n_pages: u32,
    id: ObjectIdentity,
    model: &Model,
    what: &str,
) {
    for k in levels() {
        let r = no_panic(|| read_everything(pages, n_pages, id, k, model))
            .unwrap_or_else(|p| panic!("{what}: level {}: panicked: {p}", k.level()));
        match r {
            Err(Error::Corruption(_)) => {}
            Err(e) => panic!("{what}: level {}: not Corruption: {e}", k.level()),
            Ok(()) => panic!(
                "{what}: level {}: the hostile table was accepted",
                k.level()
            ),
        }
    }
}

// ───────────────────────────── a counting Fs ─────────────────────────────

/// Read calls (`read_exact_at` and `read_block`) through files a
/// [`CountFs`] opened, and each read's `(offset, len)` in bytes.
#[derive(Debug, Default)]
pub struct Reads {
    n: AtomicU64,
    log: std::sync::Mutex<Vec<(u64, u64)>>,
}

impl Reads {
    pub fn get(&self) -> u64 {
        self.n.load(Ordering::SeqCst)
    }

    fn record(&self, offset: u64, len: usize) {
        self.n.fetch_add(1, Ordering::SeqCst);
        self.log.lock().unwrap().push((offset, len as u64));
    }

    /// Every read logged so far, in order: `(offset, len)` in bytes.
    pub fn log(&self) -> Vec<(u64, u64)> {
        self.log.lock().unwrap().clone()
    }

    /// Forgets the logged reads (the count stays).
    pub fn clear_log(&self) {
        self.log.lock().unwrap().clear();
    }
}

/// An `Fs` that counts reads (acceptance 5: open is exactly 2 reads).
#[derive(Debug, Clone)]
pub struct CountFs {
    pub inner: Arc<dyn Fs>,
    pub reads: Arc<Reads>,
}

impl CountFs {
    pub fn new(inner: Arc<dyn Fs>) -> CountFs {
        CountFs {
            inner,
            reads: Arc::new(Reads::default()),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }
}

#[derive(Debug)]
struct CountReader {
    inner: Arc<dyn ReadableFile>,
    reads: Arc<Reads>,
}

impl ReadableFile for CountReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.record(offset, buf.len());
        self.inner.read_exact_at(offset, buf)
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.reads.record(offset, len);
        self.inner.read_block(offset, len, spare)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CountFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let inner = self.inner.open(path)?;
        Ok(Arc::new(CountReader {
            inner,
            reads: Arc::clone(&self.reads),
        }))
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
}
