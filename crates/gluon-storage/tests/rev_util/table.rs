//! The table-level reverse walk (acceptance §4.4, R4): fixtures, the
//! reverse read-ahead rule as a model, and the named scenarios the
//! canaries `RevSpanStartsAtGroup` and `RevSkipsContCheck` must fail.
//! Shared by `rev_table.rs` and `rev_canary.rs`.
//!
//! Included as `#[path = "rev_util/table.rs"] mod rev_table_util;` by
//! files that also declare `mod g1_util; mod g2_util; mod g3a_util; mod
//! g3d_util;` (slice 038's reference writer and counting `Fs`, slice
//! 041's geometry, counting cache and read-ahead model).
//!
//! # The reverse read-ahead rule ([`RevReadAhead`])
//!
//! Slice 041's rule mirrored (R4), written from the slice file:
//!
//! - a miss at group `k` reads the whole groups `[k - n + 1, k]` as one
//!   ascending `read_block` that **ends** at group `k` (so reads go at
//!   descending offsets);
//! - `n` starts at 1 and doubles per further miss, up to
//!   `READAHEAD_PAGES` (64) pages; a group longer than that is read whole;
//!   the read takes groups downwards from `k` while it holds fewer than
//!   `n` and the next group down still fits in 64 pages (`k` itself is
//!   always taken);
//! - a seek outside the span resets `n` to 1; inside it, nothing is read;
//! - `Direct` (`Table2::iter`): 64 pages from the first read (slice 041's
//!   `Direct`, mirrored).
//!
//! Only groups the walk reaches are verified and inserted.

#![allow(dead_code)]

use gluon_storage::table2::{READAHEAD_PAGES, Table2Cache};

use crate::g3a_util::*;
use crate::g3d_util::{CountCache, Geometry, PS, group_reads};

// ---------------------------------------------------------------------------
// The rule

#[derive(Debug, Clone)]
pub struct RevReadAhead<'g> {
    geo: &'g Geometry,
    /// Groups `span.0 .. span.1` are in the buffer.
    span: Option<(u32, u32)>,
    size: u64,
    direct: bool,
    pub reads: Vec<(u32, u64)>,
}

impl<'g> RevReadAhead<'g> {
    pub fn cached(geo: &'g Geometry) -> RevReadAhead<'g> {
        RevReadAhead {
            geo,
            span: None,
            size: 1,
            direct: false,
            reads: Vec::new(),
        }
    }

    pub fn direct(geo: &'g Geometry) -> RevReadAhead<'g> {
        RevReadAhead {
            direct: true,
            ..RevReadAhead::cached(geo)
        }
    }

    fn in_span(&self, o: u32) -> bool {
        self.span.is_some_and(|(lo, hi)| (lo..hi).contains(&o))
    }

    /// The walk loads group `o` (a cold cache: every group not in the span
    /// is a miss).
    pub fn load(&mut self, o: u32) {
        if self.in_span(o) {
            return;
        }
        let limit = if self.direct { u64::MAX } else { self.size };
        let (mut count, mut pages, mut first) = (0u64, 0u64, o);
        let mut e = o as i64;
        while e >= 0 && count < limit {
            let l = self.geo.len[e as usize];
            if count > 0 && pages + l > READAHEAD_PAGES {
                break;
            }
            count += 1;
            pages += l;
            first = e as u32;
            e -= 1;
        }
        self.reads.push((self.geo.page[first as usize], pages));
        self.span = Some((first, o + 1));
        if !self.direct {
            self.size = self.size.saturating_mul(2);
        }
    }

    /// A seek lands in group `o`.
    pub fn seek(&mut self, o: u32) {
        if !self.in_span(o) {
            self.size = 1;
        }
        self.load(o);
    }

    /// Loads groups `hi` down to `lo`, in that order.
    pub fn run_down(&mut self, hi: u32, lo: u32) {
        for o in (lo..=hi).rev() {
            self.load(o);
        }
    }

    pub fn sizes(&self) -> Vec<u64> {
        self.reads.iter().map(|r| r.1).collect()
    }
}

// ---------------------------------------------------------------------------
// Fixtures (slice 041's `g3d_growth`, at C = 512)

pub fn fixture(n: u64, len: impl Fn(u64) -> usize) -> Model {
    let mut rng = SimRng::new(0x0041_6A0E ^ n);
    let mut m = Model::default();
    for i in 0..n {
        let v = value_bytes(&mut rng, len(i));
        m.put(format!("user{i:012}").as_bytes(), 1 + i, Kind::Value, &v);
    }
    m
}

/// 12,000 keys of 16 bytes, 100-byte values: about 350 one-page groups.
pub fn e_inline() -> Model {
    fixture(12_000, |_| 100)
}

/// As `e_inline`, every fourth value 700 bytes: three-page groups.
pub fn e_runs() -> Model {
    fixture(12_000, |i| if i % 4 == 0 { 700 } else { 100 })
}

/// Groups up to 65 pages long (four 64 KiB values per round).
pub fn long() -> Model {
    let mut rng = SimRng::new(0x0038_7EAD);
    let mut m = Model::default();
    let mut seq = 1;
    for r in 0..8u32 {
        for i in 0..44u32 {
            let len = if i < 4 { 65_536 } else { 100 };
            m.put(
                format!("long/{r:02}/{i:03}").as_bytes(),
                seq,
                Kind::Value,
                &value_bytes(&mut rng, len),
            );
            seq += 1;
        }
    }
    m
}

pub fn fixtures() -> Vec<(&'static str, Model)> {
    vec![
        ("e-inline", e_inline()),
        ("e-runs", e_runs()),
        ("long", long()),
    ]
}

/// A built table on a counting `Fs`, its geometry and its entries.
pub struct Opened {
    pub t: Table2,
    pub cfs: CountFs,
    pub geo: Geometry,
    pub want: Vec<ModelEntry>,
}

pub fn open_model(name: &str, m: &Model, o: &Table2Options, k: &'static Kernels) -> Opened {
    let (pages, meta) = build_pages(m, o, ID, k, name);
    open_built(name, &pages, meta.pages, m, k)
}

pub fn open_built(
    name: &str,
    pages: &[PageBuf],
    n_pages: u32,
    m: &Model,
    k: &'static Kernels,
) -> Opened {
    let (fs, path) = fs_with(pages, &ID);
    let cfs = CountFs::new(fs);
    let t = Table2::open_with_kernels(&cfs.arc(), &path, n_pages, ID, k)
        .unwrap_or_else(|e| panic!("{name}: open: {e}"));
    let geo = Geometry::of(&t);
    Opened {
        t,
        cfs,
        geo,
        want: m.entries(),
    }
}

/// An owned entry of a table iterator.
pub type Got = (Vec<u8>, Seq, Kind, Vec<u8>);

pub fn own_entry(e: &EntryRef<'_>) -> Got {
    (e.key.to_vec(), e.seq, kind_of(e.kind), e.value.to_vec())
}

pub fn own_model(e: &ModelEntry) -> Got {
    (e.key.clone(), e.seq, e.kind, e.value.clone())
}

/// Every entry from `seek_to_last` back to the start, by `prev`.
pub fn reverse_all<C: Table2Cache + ?Sized>(it: &mut Table2Iter<'_, C>) -> Result<Vec<Got>, Error> {
    it.seek_to_last()?;
    let mut out = Vec::new();
    while let Some(e) = it.prev()? {
        out.push(own_entry(&e));
    }
    Ok(out)
}

/// A reverse walk from `seek_to_last` checked entry by entry against
/// `want` reversed: `Ok(n)` after `n` entries and the start, the first
/// error (after only right entries), or `InvalidArgument` naming a wrong
/// entry.
pub fn reverse_checked<C: Table2Cache + ?Sized>(
    it: &mut Table2Iter<'_, C>,
    want: &[ModelEntry],
) -> Result<usize, Error> {
    it.seek_to_last()?;
    let mut i = 0;
    while let Some(e) = it.prev()? {
        let Some(w) = want.len().checked_sub(i + 1).map(|j| &want[j]) else {
            return Err(Error::InvalidArgument(format!(
                "wrong answer: entry {i} past the model's start"
            )));
        };
        if own_entry(&e) != own_model(w) {
            return Err(Error::InvalidArgument(format!(
                "wrong answer: reverse entry {i} is not the model's"
            )));
        }
        i += 1;
    }
    Ok(i)
}

// ---------------------------------------------------------------------------
// Named scenarios

/// A reverse full walk through a cold cache reads 1, 2, 4, ... groups up
/// to 64 pages, each an ascending block **ending** at the group needed,
/// at strictly descending offsets; the total equals the forward walk's;
/// every page is verified and inserted exactly once. `Direct`: 64 pages
/// from the first read, ending at the group needed. (Canary
/// `RevSpanStartsAtGroup`.)
pub fn reverse_reads_end_at_the_needed_group() {
    let mut failures = Vec::new();
    for (name, m) in fixtures() {
        let f = open_model(name, &m, &topts_co(512, 0), scalar());
        let n = f.geo.groups();
        let mut want = f.want.clone();
        want.reverse();
        let want: Vec<Got> = want.iter().map(own_model).collect();

        // Forward, for the total.
        let mut cache = CountCache::new();
        f.cfs.reads.clear_log();
        {
            let mut it = f.t.iter_cached(&mut cache);
            while it.next().unwrap().is_some() {}
        }
        let fwd_pages: u64 = group_reads(&f.cfs.reads.log(), &f.geo, name)
            .iter()
            .map(|r| r.1)
            .sum();

        // Reverse, through a cold cache.
        let mut cache = CountCache::new();
        f.cfs.reads.clear_log();
        let got = {
            let mut it = f.t.iter_cached(&mut cache);
            reverse_all(&mut it).unwrap_or_else(|e| panic!("{name}: reverse walk: {e}"))
        };
        assert!(
            got == want,
            "{name}: the reverse walk is not the model reversed"
        );
        let reads = group_reads(&f.cfs.reads.log(), &f.geo, name);
        let mut ra = RevReadAhead::cached(&f.geo);
        ra.run_down(n - 1, 0);
        if name == "e-inline" {
            assert!(n > 300, "test bug: {name}: {n} groups");
            assert_eq!(
                ra.sizes()[..8],
                [1, 2, 4, 8, 16, 32, 64, 64],
                "test bug: the rule's sizes"
            );
        }
        if reads != ra.reads {
            failures.push(format!(
                "{name}: a cold cached reverse walk of {n} groups: read sizes {:?}\n    the rule \
                 {:?}\n    reads (first page, pages) {:?}\n    the rule {:?}",
                reads.iter().map(|r| r.1).collect::<Vec<_>>(),
                ra.sizes(),
                reads,
                ra.reads
            ));
        }
        for w in reads.windows(2) {
            if w[1].0 >= w[0].0 {
                failures.push(format!("{name}: reads not at descending offsets: {w:?}"));
                break;
            }
        }
        let rev_pages: u64 = reads.iter().map(|r| r.1).sum();
        if rev_pages != fwd_pages {
            failures.push(format!(
                "{name}: the reverse walk read {rev_pages} pages, the forward walk {fwd_pages}"
            ));
        }
        if cache.inserted() != f.geo.pages_of(0..n)
            || cache.inserts.len() as u64 != u64::from(f.geo.group_pages)
        {
            failures.push(format!(
                "{name}: {} inserts of {} distinct pages, want each of {} group pages once",
                cache.inserts.len(),
                cache.inserted().len(),
                f.geo.group_pages
            ));
        }

        // Direct: 64 pages from the first read, ending at the group needed.
        f.cfs.reads.clear_log();
        let got = {
            let mut it = f.t.iter();
            reverse_all(&mut it).unwrap_or_else(|e| panic!("{name}: direct reverse walk: {e}"))
        };
        assert!(
            got == want,
            "{name}: the direct reverse walk is not the model reversed"
        );
        let reads = group_reads(&f.cfs.reads.log(), &f.geo, name);
        let mut ra = RevReadAhead::direct(&f.geo);
        ra.run_down(n - 1, 0);
        if reads != ra.reads {
            failures.push(format!(
                "{name}: a direct reverse walk: reads {reads:?}\n    the rule {:?}",
                ra.reads
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Many versions of one key across key pages (`CONT_NEXT`/`CONT_PREV`
/// pairs) between short keys, inline (`C` = `O` = 2,048): `g3a_hostile`'s
/// `base_versions`.
pub fn base_versions() -> (Model, RefTable) {
    let mut rng = SimRng::new(0x0038_0C0C);
    let mut m = Model::default();
    for k in 0..200u64 {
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
    for k in 0..200u64 {
        let len = rng.below(40) as usize;
        m.put(
            format!("z/{k:05}").as_bytes(),
            10 + k,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    let t = ref_table(&m, &topts_co(2048, 2048), ID, 1);
    (m, t)
}

/// Reads the hostile table `pages` in reverse (cached and direct, at every
/// SIMD level) and asserts `Corruption`: never a panic, never a wrong
/// entry before it, never a clean end. The table must open (the damage is
/// for the walk to find).
#[track_caller]
pub fn assert_reverse_hostile(pages: &[PageBuf], n_pages: u32, model: &Model, what: &str) {
    let want = model.entries();
    for k in levels() {
        for cached in [true, false] {
            let ctx = format!(
                "{what}: level {}, {}",
                k.level(),
                if cached { "cached" } else { "direct" }
            );
            let r = no_panic(|| {
                let (fs, path) = fs_with(pages, &ID);
                let t = Table2::open_with_kernels(&fs, &path, n_pages, ID, k)
                    .unwrap_or_else(|e| panic!("{ctx}: test bug: the table does not open: {e}"));
                if cached {
                    let mut cache = PageCache::new();
                    reverse_checked(&mut t.iter_cached(&mut cache), &want)
                } else {
                    reverse_checked(&mut t.iter(), &want)
                }
            })
            .unwrap_or_else(|p| panic!("{ctx}: panicked: {p}"));
            match r {
                Err(Error::Corruption(_)) => {}
                Err(e) => panic!("{ctx}: not Corruption: {e}"),
                Ok(n) => panic!("{ctx}: the hostile table was read whole in reverse ({n} entries)"),
            }
        }
    }
}

/// A middle key page's `CONT_NEXT` cleared and the page resealed; the next
/// page keeps `CONT_PREV` (`g3a_hostile`'s ruling 2(c)). Every page is
/// valid by itself, and `order_across` holds across the pair (equal keys,
/// `CONT_PREV` set, seq descending): only the check that `CONT_NEXT` of a
/// page equals `CONT_PREV` of the next catches it, in reverse when the
/// walk steps from the later page to the earlier one. (Canary
/// `RevSkipsContCheck`.)
pub fn reverse_cont_next_cleared_is_corruption() {
    let (m, base) = base_versions();
    let refs = &base.region.refs;
    let i = (1..refs.len() - 1)
        .find(|&i| le16(&base.pages[refs[i].page as usize], 0x02) & CONT_NEXT != 0)
        .expect("test bug: no middle key page with CONT_NEXT");
    let p = refs[i].page;
    let mut pages = base.pages.clone();
    let flags = le16(&pages[p as usize], 0x02) & !CONT_NEXT;
    put16(&mut pages[p as usize], 0x02, flags);
    reseal(&mut pages[p as usize], seed_of(&ID));
    assert_reverse_hostile(
        &pages,
        base.n_pages(),
        &m,
        &format!("CONT_NEXT cleared on key page {p} (ordinal {i})"),
    );
}

/// Bytes `PS` as `usize`.
pub const PAGE: usize = PS as usize;
