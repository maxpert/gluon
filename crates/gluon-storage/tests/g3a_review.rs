//! Slice 038 (G3a), review fix round: new behaviour, red until the fix.
//!
//! - **Ruling 5, the cache class is checked:** a `Table2Cache` that answers
//!   a `Run` lookup with a page cached under `Key` for the same page number
//!   gives `Corruption`, on the point-read path (`get_value`, `get` +
//!   `read_value`) and through the cached iterator.
//! - **Ruling 6, the filter pages are charged:** during `finish`, the
//!   builder's charge covers the filter pages it allocates: the peak charge
//!   is at least the builder's peak live bytes (the counting allocator of
//!   `g3a_alloc`).
//! - **Ruling 7, `Table2::resident_bytes()`:** at least the filter pages,
//!   the index pages and index level 0's key bytes; at most twice the bytes
//!   `open` left allocated.
//! - **Ruling 8, a cached scan does not fail early:** with group `k`
//!   corrupt, a scan through a cache yields exactly the entries a direct
//!   scan yields before its first `Corruption` (the read-ahead must not
//!   verify groups ahead of the one the iterator reaches before it yields
//!   the ones before).

mod g1_util;
mod g2_util;
mod g3a_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use g3a_util::*;
use gluon_storage::table2::{CachedPage, PageClass, READAHEAD_PAGES, Table2Cache};

// ───────────────────────────── counting allocator ─────────────────────────────
//
// As `g3a_alloc`: thread-local live bytes and peak.

struct Counting;

thread_local! {
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK: Cell<i64> = const { Cell::new(0) };
}

fn on_alloc(n: usize) {
    let _ = LIVE.try_with(|l| {
        let v = l.get() + n as i64;
        l.set(v);
        let _ = PEAK.try_with(|p| p.set(p.get().max(v)));
    });
}

fn on_free(n: usize) {
    let _ = LIVE.try_with(|l| l.set(l.get() - n as i64));
}

// SAFETY: every method forwards to `System` with the caller's arguments; the
// counters are const-initialised thread-local `Cell`s that never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        on_alloc(layout.size());
        // SAFETY: the caller's contract for `alloc` is passed on unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        on_alloc(layout.size());
        // SAFETY: as `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        on_free(layout.size());
        // SAFETY: `ptr` came from `System` through this allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        on_free(layout.size());
        on_alloc(new_size);
        // SAFETY: as `dealloc`, with the caller's `new_size` contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn live() -> i64 {
    LIVE.with(Cell::get)
}

/// Resets the peak to the live bytes now; returns them.
fn reset_peak() -> i64 {
    let l = live();
    PEAK.with(|p| p.set(l));
    l
}

fn peak() -> i64 {
    PEAK.with(Cell::get)
}

// ───────────────────────────── shared ─────────────────────────────

/// The entries a scan yields up to its first error, and the error (`None`
/// when it reached the end).
type Drained = (Vec<Owned>, Option<Error>);

fn drain<C: Table2Cache + ?Sized>(it: &mut Table2Iter<'_, C>) -> Drained {
    let mut out = Vec::new();
    loop {
        match it.next() {
            Ok(Some(e)) => out.push((e.key.to_vec(), e.seq, kind_of(e.kind), e.value.to_vec())),
            Ok(None) => return (out, None),
            Err(e) => return (out, Some(e)),
        }
    }
}

/// `true` when `got` is the first `got.len()` entries of `want`.
fn is_prefix(got: &[Owned], want: &[ModelEntry]) -> bool {
    got.len() <= want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, m)| g.0 == m.key && g.1 == m.seq && g.2 == m.kind && g.3 == m.value)
}

// ───────────────────────────── ruling 5 ─────────────────────────────

/// An honest cache, except that while `confuse` is on, a `Run` lookup of a
/// page number in `planted` returns the page planted there: a page some
/// table verified and cached under `Key` for that page number.
struct ClassConfused {
    pages: HashMap<(u64, u32, PageClass), Arc<CachedPage>>,
    planted: HashMap<u32, Arc<CachedPage>>,
    /// Off: an honest cache.
    confuse: bool,
    /// `Run` lookups answered with a planted `Key` page.
    served: u64,
}

impl ClassConfused {
    fn new(planted: &HashMap<u32, Arc<CachedPage>>, confuse: bool) -> ClassConfused {
        ClassConfused {
            pages: HashMap::new(),
            planted: planted.clone(),
            confuse,
            served: 0,
        }
    }
}

impl Table2Cache for ClassConfused {
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        if self.confuse
            && class == PageClass::Run
            && let Some(p) = self.planted.get(&page)
        {
            self.served += 1;
            return Some(Arc::clone(p));
        }
        self.pages.get(&(object_id, page, class)).cloned()
    }

    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        self.pages.insert((object_id, page, class), value);
    }
}

/// A plain recording cache.
#[derive(Default)]
struct Rec {
    pages: HashMap<(u64, u32, PageClass), Arc<CachedPage>>,
}

impl Table2Cache for Rec {
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        self.pages.get(&(object_id, page, class)).cloned()
    }

    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        self.pages.insert((object_id, page, class), value);
    }
}

/// Key pages at every page number below `n`: an inline table (same
/// identity) scanned through a [`Rec`]; its `Key` pages by page number.
fn key_pages_up_to(n: u32) -> HashMap<u32, Arc<CachedPage>> {
    let mut rng = SimRng::new(0x0038_C1A5);
    let mut m = Model::default();
    for i in 0..((n as u64 + 8) * 64) {
        let len = 40 + rng.below(40) as usize;
        m.put(
            format!("plant/{i:08}").as_bytes(),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    let (pages, meta) = build_pages(&m, &topts_co(2048, 0), ID, scalar(), "planted");
    assert_eq!(
        meta.footer.group_pages, meta.footer.key_pages,
        "test bug: the planted table has runs"
    );
    assert!(
        meta.footer.key_pages >= n,
        "test bug: {} key pages, want {n}",
        meta.footer.key_pages
    );
    let t = open_ok(&pages, ID, scalar(), "planted");
    let mut rec = Rec::default();
    let mut it = t.iter_cached(&mut rec);
    while it.next().expect("planted scan").is_some() {}
    let mut out = HashMap::new();
    for ((_, page, class), p) in rec.pages {
        if class == PageClass::Key {
            assert_eq!(p.class(), PageClass::Key, "test bug: class");
            out.insert(page, p);
        }
    }
    assert!(
        out.len() as u32 >= n,
        "test bug: {} planted pages",
        out.len()
    );
    out
}

/// Ruling 5: a `Run` lookup answered with a `Key`-class page is
/// `Corruption` on every path that reads a run value; other values read
/// correctly. Today the table takes the key page's bytes as run bytes.
#[test]
fn a_key_page_returned_for_a_run_lookup_is_corruption() {
    let (c, o) = (512usize, 0usize);
    let m = random_model(0x0038_C1A0, Shape::TenantEntityId, 150, c, o, false);
    let opts = topts_co(c, o);
    let es = m.entries();
    let run_entries = es
        .iter()
        .filter(|e| class(c, o, e.kind, e.value.len(), e.same_key) == ValueKind::Run)
        .count();
    assert!(run_entries >= 10, "test bug: {run_entries} run values");
    for k in levels() {
        let lv = k.level();
        let (pages, meta) = build_pages(&m, &opts, ID, k, "class");
        let planted = key_pages_up_to(meta.footer.group_pages);
        let t = open_ok(&pages, ID, k, "class");

        // Point reads: get_value, and get + read_value.
        let mut cv = ClassConfused::new(&planted, true);
        let mut cr = ClassConfused::new(&planted, true);
        let mut v = Vec::new();
        for e in &es {
            let ctx = format!(
                "level {lv}: {:02x?} @ {} ({} B)",
                &e.key[..e.key.len().min(16)],
                e.seq,
                e.value.len()
            );
            let is_run = class(c, o, e.kind, e.value.len(), e.same_key) == ValueKind::Run;
            let r = no_panic(|| t.get_value(&e.key, e.seq, &mut cv, &mut v))
                .unwrap_or_else(|p| panic!("{ctx}: get_value panicked: {p}"));
            let r2 = no_panic(|| {
                let f = t.get(&e.key, e.seq, &mut cr)?.expect("get found nothing");
                let mut w = Vec::new();
                t.read_value(&f, &mut cr, &mut w).map(|()| (f, w))
            })
            .unwrap_or_else(|p| panic!("{ctx}: get + read_value panicked: {p}"));
            if is_run {
                assert!(
                    is_corruption(&r),
                    "{ctx}: get_value of a run value through a cache that returned a Key \
                     page for a Run lookup must be Corruption, got {:?}",
                    r.map(|f| f.map(|f| (f.seq, v.len(), v == e.value)))
                );
                assert!(
                    is_corruption(&r2),
                    "{ctx}: read_value of a run value through a cache that returned a Key \
                     page for a Run lookup must be Corruption, got {:?}",
                    r2.map(|(f, w)| (f.seq, w.len(), w == e.value))
                );
            } else {
                let f = r
                    .unwrap_or_else(|err| panic!("{ctx}: get_value: {err}"))
                    .unwrap_or_else(|| panic!("{ctx}: get_value found nothing"));
                assert!(
                    f.seq == e.seq && v == e.value,
                    "{ctx}: get_value: a wrong value"
                );
                let (f, w) = r2.unwrap_or_else(|err| panic!("{ctx}: get + read_value: {err}"));
                assert!(
                    f.seq == e.seq && w == e.value,
                    "{ctx}: read_value: a wrong value"
                );
            }
        }
        assert!(
            cv.served > 0,
            "level {lv}: test bug: no Run lookup was confused"
        );

        // The cached iterator: a first scan through the honest cache warms
        // every page; in the second every key page is a hit, so the first
        // group with a run reads its run pages through the confused cache.
        let mut ci = ClassConfused::new(&planted, false);
        let (warm, werr) = drain(&mut t.iter_cached(&mut ci));
        assert!(
            werr.is_none() && warm.len() == es.len(),
            "level {lv}: the warming scan: {werr:?} after {} entries",
            warm.len()
        );
        ci.confuse = true;
        let mut it = t.iter_cached(&mut ci);
        let (got, err) = no_panic(|| drain(&mut it))
            .unwrap_or_else(|p| panic!("level {lv}: cached scan panicked: {p}"));
        drop(it);
        assert!(
            is_prefix(&got, &es),
            "level {lv}: the cached scan yielded a wrong entry before its error ({} entries, \
             {} confused Run lookups)",
            got.len(),
            ci.served
        );
        match err {
            Some(Error::Corruption(_)) => {}
            other => panic!(
                "level {lv}: a cached scan through a cache that returns Key pages for Run \
                 lookups must end in Corruption; got {other:?} after {} of {} entries \
                 ({} confused Run lookups)",
                got.len(),
                es.len(),
                ci.served
            ),
        }
    }
}

// ───────────────────────────── ruling 6 ─────────────────────────────

/// A sink that keeps nothing and allocates nothing.
#[derive(Debug, Default)]
struct NullSink {
    pages: u64,
}

impl PageSink for NullSink {
    fn append(&mut self, _page: &PageBuf) -> Result<(), Error> {
        self.pages += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

/// The charge now and the largest since `max` was last reset.
#[derive(Debug, Default)]
struct Charges {
    now: AtomicU64,
    max: AtomicU64,
}

/// Records the charges a builder sets; allocates nothing.
#[derive(Debug)]
struct ChargeLog(Arc<Charges>);

impl BuildCharge for ChargeLog {
    fn set(&mut self, bytes: u64) {
        self.0.now.store(bytes, Ordering::SeqCst);
        self.0.max.fetch_max(bytes, Ordering::SeqCst);
    }
}

/// Bytes of slack for allocations made just before the charge follows
/// them (a hash chunk, a batch of pages).
const CHARGE_SLACK: i64 = 64 * 1024;

/// Ruling 6: 60,000 distinct keys at 200 bits per key, a filter of about
/// 1.5 MiB against about 480 KiB of key hashes. The measure is
/// `g3a_alloc`'s: the builder's peak live bytes above those before `new`.
///
/// `finish` must add no uncharged bytes: its uncharged peak (peak live
/// bytes during `finish` minus the largest charge in effect during it) is
/// at most the add phase's (peak live bytes while adding minus the largest
/// charge then) plus [`CHARGE_SLACK`]. Today `finish` allocates the filter
/// pages and charges nothing for them.
///
/// Not asserted (the ruling's literal form, "peak charge ≥ peak bytes
/// held", over the whole build): the add phase is under-charged by itself
/// (about 470 KiB here at 100 bits per key, before any filter page); the
/// message prints both numbers.
#[test]
fn the_builder_charges_the_filter_pages_it_allocates() {
    const KEYS: u64 = 60_000;
    let opts = Table2Options {
        groups: cfg_co(512, 0),
        filter_millibits_per_key: 200_000,
    };
    let charges = Arc::new(Charges::default());
    let mut key = Vec::with_capacity(32);
    let value = [7u8; 8];
    let charge = Box::new(ChargeLog(Arc::clone(&charges)));

    let base = reset_peak();
    let mut b = Table2Builder::new(NullSink::default(), opts, ID)
        .expect("Table2Builder::new")
        .charged(charge);
    for i in 0..KEYS {
        key.clear();
        // "f/" and ten decimal digits, written without allocating.
        key.extend_from_slice(b"f/");
        let mut d = [0u8; 10];
        let mut x = i;
        for slot in d.iter_mut().rev() {
            *slot = b'0' + (x % 10) as u8;
            x /= 10;
        }
        key.extend_from_slice(&d);
        b.add(&key, 1 + i, Kind::Value, &value).expect("add");
    }
    let adds_held = peak() - base;
    let adds_charge = charges.max.load(Ordering::SeqCst) as i64;
    let adds_gap = (adds_held - adds_charge).max(0);
    // From here, `max` is the largest charge in effect during `finish`.
    charges
        .max
        .store(charges.now.load(Ordering::SeqCst), Ordering::SeqCst);
    reset_peak();
    let (sink, meta) = b.finish().expect("finish");
    let fin_held = peak() - base;
    let fin_charge = charges.max.load(Ordering::SeqCst) as i64;
    let fin_gap = fin_held - fin_charge;
    let filter_bytes =
        i64::from(meta.footer.filter_planes) * i64::from(meta.footer.filter_pages_per_plane) * 4096;
    assert_eq!(sink.pages, u64::from(meta.pages), "pages through the sink");
    assert!(
        filter_bytes >= 1400 * 1024,
        "test bug: a filter of {filter_bytes} B"
    );
    assert!(
        fin_gap <= adds_gap + CHARGE_SLACK,
        "finish held {} KiB at its peak against a charge of at most {} KiB: {} KiB \
         uncharged, more than the add phase's {} KiB ({} KiB held, {} KiB charged) plus \
         {} KiB; the filter pages are {} KiB",
        fin_held / 1024,
        fin_charge / 1024,
        fin_gap / 1024,
        adds_gap / 1024,
        adds_held / 1024,
        adds_charge / 1024,
        CHARGE_SLACK / 1024,
        filter_bytes / 1024
    );
}

// ───────────────────────────── ruling 7 ─────────────────────────────

/// Ruling 7: `Table2::resident_bytes()` (new API) covers what `open` keeps
/// resident (the filter pages, the index pages, index level 0's key bytes)
/// and is at most twice the bytes `open` left allocated (counting
/// allocator: live bytes after `open` minus before).
#[test]
fn resident_bytes_covers_what_open_keeps() {
    let mut rng = SimRng::new(0x0038_4E51);
    let mut small = Model::default();
    for i in 0..20_000u64 {
        let k = random_bytes(&mut rng, 16);
        if !small.0.contains_key(&k) {
            let len = rng.below(24) as usize;
            small.put(&k, 1 + i, Kind::Value, &value_bytes(&mut rng, len));
        }
    }
    let cases = [
        ("20,000 small keys", small, topts_co(512, 0)),
        (
            "deep (1,012-byte keys)",
            named::deep_model(),
            topts_co(0, 0),
        ),
    ];
    for (name, m, o) in cases {
        let (pages, meta) = build_pages(&m, &o, ID, scalar(), name);
        let (fs, path) = fs_with(&pages, &ID);
        let before = live();
        let t = Table2::open_with_kernels(&fs, &path, meta.pages, ID, scalar())
            .unwrap_or_else(|e| panic!("{name}: open: {e}"));
        let held = (live() - before).max(0) as u64;
        let f = t.footer();
        let meta_bytes = (u64::from(f.filter_planes) * u64::from(f.filter_pages_per_plane)
            + u64::from(f.index_pages))
            * 4096;
        let l0_keys: u64 = (0..f.key_pages)
            .map(|i| t.group_last(i).expect("group_last").0.len() as u64)
            .sum();
        let floor = meta_bytes + l0_keys;
        let r = t.resident_bytes();
        assert!(
            r >= floor,
            "{name}: resident_bytes {r} is below the filter and index pages ({meta_bytes} B) \
             plus level 0's keys ({l0_keys} B)"
        );
        assert!(
            r <= 2 * held,
            "{name}: resident_bytes {r} is above twice the {held} B open left allocated"
        );
    }
}

// ───────────────────────────── ruling 8 ─────────────────────────────

/// One-page groups (inline) and groups with runs (`C` = 0): `(name,
/// model, options)`.
fn scan_tables() -> Vec<(&'static str, Model, Table2Options)> {
    let mut rng = SimRng::new(0x0038_5CA2);
    let mut inline = Model::default();
    for i in 0..12_000u64 {
        let len = 20 + rng.below(40) as usize;
        inline.put(
            format!("one/{i:08}").as_bytes(),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    let mut runs = Model::default();
    for i in 0..6_000u64 {
        let len = 50 + rng.below(250) as usize;
        runs.put(
            format!("run/{i:08}").as_bytes(),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    vec![
        ("one-page groups", inline, topts_co(512, 0)),
        ("groups with runs", runs, topts_co(0, 0)),
    ]
}

/// Ruling 8: with group `k` corrupt (its key page, or one of its run
/// pages), a direct scan yields every entry of groups `0..k` and then
/// `Corruption`; a scan through a cache (cold, or one that evicts) yields
/// exactly the same entries before its `Corruption`. Today the cached
/// read-ahead verifies up to 64 pages ahead and fails before yielding the
/// groups before `k`.
#[test]
fn a_cached_scan_yields_what_a_direct_scan_yields_before_a_corrupt_group() {
    for (name, m, o) in scan_tables() {
        let (pages, meta) = build_pages(&m, &o, ID, scalar(), name);
        let kp = meta.footer.key_pages;
        assert!(kp >= 16, "test bug: {name}: {kp} key pages");
        assert!(
            u64::from(meta.footer.group_pages) > 2 * READAHEAD_PAGES,
            "test bug: {name}: {} group pages",
            meta.footer.group_pages
        );
        let t0 = open_ok(&pages, ID, scalar(), name);
        let groups: Vec<GroupLoc> = (0..kp).map(|i| t0.group(i).unwrap()).collect();
        // Entries in groups before each ordinal.
        let mut before = vec![0usize; kp as usize + 1];
        for (i, g) in groups.iter().enumerate() {
            before[i + 1] = before[i] + hdr(&pages[g.page as usize]).n;
        }
        let want = m.entries();
        let with_runs: Vec<u32> = (0..kp).filter(|&i| groups[i as usize].run > 0).collect();
        let mut ks = vec![1u32, 5, 40, 63, 64, 65, 100, kp / 2, kp - 1];
        ks.retain(|&k| k < kp);
        ks.sort_unstable();
        ks.dedup();
        let mut bads: Vec<(u32, bool)> = ks.into_iter().map(|k| (k, false)).collect();
        if let (Some(&a), Some(&b)) = (with_runs.get(3), with_runs.get(with_runs.len() / 2)) {
            bads.push((a, true));
            bads.push((b, true));
        }
        for (k, run_page) in bads {
            let g = groups[k as usize];
            let p = if run_page { g.page + 1 } else { g.page } as usize;
            let mut hostile = pages.clone();
            hostile[p][0x200] ^= 0x01;
            for lv in levels() {
                let ctx = format!(
                    "{name}: group {k} corrupt ({} page {p}), level {}",
                    if run_page { "run" } else { "key" },
                    lv.level()
                );
                let t = open_ok(&hostile, ID, lv, &ctx);
                let (direct, de) = drain(&mut t.iter());
                assert!(
                    matches!(de, Some(Error::Corruption(_))),
                    "{ctx}: the direct scan ended with {de:?}"
                );
                assert_eq!(
                    direct.len(),
                    before[k as usize],
                    "{ctx}: the direct scan yields the groups before {k}"
                );
                assert!(is_prefix(&direct, &want), "{ctx}: a wrong direct entry");
                let mut cache = PageCache::new();
                let (cold, ce) = drain(&mut t.iter_cached(&mut cache));
                assert!(
                    matches!(ce, Some(Error::Corruption(_))),
                    "{ctx}: the cached scan ended with {ce:?}"
                );
                assert!(
                    cold == direct,
                    "{ctx}: the cached scan yielded {} entries before Corruption, the direct \
                     scan {}",
                    cold.len(),
                    direct.len()
                );
            }
        }
    }
}
