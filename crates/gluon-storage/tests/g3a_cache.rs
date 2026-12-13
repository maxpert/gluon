//! Slice 038 follow-up (speed pass): reads through a `Table2Cache` answer
//! exactly as direct reads, with an empty cache, a warm one and one that
//! evicts; `get_value` equals `get` + `read_value`; the read-ahead
//! iterator makes fewer reads than groups; and corruption read through a
//! cache is `Corruption`, never a panic.
//!
//! Review rulings (slice 038): every read an iterator makes is at most
//! [`READAHEAD_PAGES`] pages of whole groups, or exactly one group when a
//! group is longer (ruling 3); after an error the iterator is fused: the
//! next `next()` is `Ok(None)` (ruling 4).

mod g1_util;
mod g2_util;
mod g3a_util;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use g3a_util::*;
use gluon_storage::table2::{CachedPage, PageClass, READAHEAD_PAGES, Table2Cache};

/// A cache holding at most `cap` pages, evicting the oldest insert.
#[derive(Default)]
struct Fifo {
    cap: usize,
    pages: HashMap<(u64, u32, PageClass), Arc<CachedPage>>,
    order: VecDeque<(u64, u32, PageClass)>,
}

impl Table2Cache for Fifo {
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        self.pages.get(&(object_id, page, class)).cloned()
    }

    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        let k = (object_id, page, class);
        if self.pages.insert(k, value).is_none() {
            self.order.push_back(k);
        }
        while self.pages.len() > self.cap {
            match self.order.pop_front() {
                Some(old) => {
                    self.pages.remove(&old);
                }
                None => break,
            }
        }
    }
}

fn models(seed: u64, c: usize, o: usize) -> Vec<(String, Model)> {
    let mut out = Vec::new();
    for shape in SHAPES {
        out.push((
            format!("random {shape:?}"),
            random_model(seed * 31 + c as u64 + o as u64, shape, 150, c, o, true),
        ));
    }
    out.push(("300 versions".into(), g2_util::versions_model(seed)));
    for (name, m) in g2_util::run_edge_models() {
        out.push((name, m));
    }
    out
}

fn scan_with<C: Table2Cache + ?Sized>(t: &Table2, cache: &mut C) -> Result<Vec<Owned>, Error> {
    let mut it = t.iter_cached(cache);
    let mut out = Vec::new();
    while let Some(e) = it.next()? {
        out.push((e.key.to_vec(), e.seq, kind_of(e.kind), e.value.to_vec()));
    }
    Ok(out)
}

/// Every entry's `get_value` (at its own seq) through `cache` equals the
/// direct scan's entry.
fn check_get_value<C: Table2Cache + ?Sized>(t: &Table2, want: &[Owned], cache: &mut C, ctx: &str) {
    let mut v = Vec::new();
    let mut w = Vec::new();
    let mut fresh = PageCache::new();
    for (key, seq, kind, value) in want {
        let f = t
            .get_value(key, *seq, cache, &mut v)
            .unwrap_or_else(|e| panic!("{ctx}: get_value: {e}"))
            .unwrap_or_else(|| panic!("{ctx}: get_value found nothing"));
        assert_eq!(
            (f.seq, kind_of(f.kind)),
            (*seq, *kind),
            "{ctx}: get_value entry"
        );
        assert!(&v == value, "{ctx}: get_value bytes");
        // Equals get + read_value through a cache of its own.
        let g = t.get(key, *seq, &mut fresh).unwrap().unwrap();
        assert_eq!(g, f, "{ctx}: get and get_value disagree");
        t.read_value(&g, &mut fresh, &mut w).unwrap();
        assert!(w == v, "{ctx}: read_value and get_value disagree");
    }
}

#[test]
fn cached_reads_equal_direct_reads() {
    for (c, o) in [(0, 0), (512, 0), (2048, 2048)] {
        for (name, m) in models(3, c, o) {
            let opts = topts_co(c, o);
            for k in levels() {
                let ctx = format!("{name} C={c} O={o} level {}", k.level());
                let (pages, _) = build_pages(&m, &opts, ID, k, &ctx);
                let t = open_ok(&pages, ID, k, &ctx);
                let want = scan_all(&t).unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
                assert_eq!(want.len(), m.entries().len(), "{ctx}: entries");

                let mut cache = PageCache::new();
                let cold = scan_with(&t, &mut cache).unwrap();
                assert!(cold == want, "{ctx}: cold cached scan");
                let warm = scan_with(&t, &mut cache).unwrap();
                assert!(warm == want, "{ctx}: warm cached scan");
                check_get_value(&t, &want, &mut cache, &ctx);

                for cap in [1, 3, 17] {
                    let mut small = Fifo {
                        cap,
                        ..Fifo::default()
                    };
                    let got = scan_with(&t, &mut small).unwrap();
                    assert!(got == want, "{ctx}: scan through a {cap}-page cache");
                    check_get_value(&t, &want, &mut small, &format!("{ctx} cap {cap}"));
                }
                // get_value before any scan: run pages loaded one by one.
                let mut empty = PageCache::new();
                check_get_value(&t, &want, &mut empty, &ctx);
            }
        }
    }
}

#[test]
fn seek_through_a_cache_equals_direct_seek() {
    let m = random_model(7, Shape::TenantEntityId, 400, 512, 0, true);
    let opts = topts_co(512, 0);
    for k in levels() {
        let ctx = format!("level {}", k.level());
        let (pages, _) = build_pages(&m, &opts, ID, k, &ctx);
        let t = open_ok(&pages, ID, k, &ctx);
        let mut rng = SimRng::new(0x0038_5EE4);
        let mut cache = PageCache::new();
        let keys: Vec<Vec<u8>> = m.0.keys().cloned().collect();
        for _ in 0..200 {
            let mut key = keys[rng.below(keys.len() as u64) as usize].clone();
            if rng.below(2) == 0 {
                key.push(0);
            }
            let mut a = t.iter();
            a.seek(&key).unwrap();
            let mut b = t.iter_cached(&mut cache);
            b.seek(&key).unwrap();
            for _ in 0..40 {
                let x = a
                    .next()
                    .unwrap()
                    .map(|e| (e.key.to_vec(), e.seq, e.value.to_vec()));
                let y = b
                    .next()
                    .unwrap()
                    .map(|e| (e.key.to_vec(), e.seq, e.value.to_vec()));
                assert_eq!(x, y, "{ctx}: seek {key:?}");
                if x.is_none() {
                    break;
                }
            }
        }
    }
}

#[test]
fn the_iterator_reads_ahead() {
    // Small inline values: one-page groups.
    let m = random_model(11, Shape::Sequential, 6000, 512, 0, false);
    let opts = topts_co(512, 0);
    let k = scalar();
    let (pages, meta) = build_pages(&m, &opts, ID, k, "read-ahead");
    let (fs, path) = fs_with(&pages, &ID);
    let cfs = CountFs::new(fs);
    let t = Table2::open_with_kernels(&cfs.arc(), &path, meta.pages, ID, k).unwrap();
    let key_pages = u64::from(meta.footer.key_pages);
    let group_pages = u64::from(meta.footer.group_pages);
    assert!(key_pages >= 100, "{key_pages} key pages");
    let before = cfs.reads.get();
    let n = scan_all(&t).unwrap().len();
    let reads = cfs.reads.get() - before;
    assert_eq!(n, m.entries().len());
    assert!(
        reads <= group_pages.div_ceil(48) + 2,
        "{reads} reads for {group_pages} group pages ({key_pages} groups)"
    );
    // Through a cache: the same on a cold cache, none when warm.
    let mut cache = PageCache::new();
    let before = cfs.reads.get();
    scan_with(&t, &mut cache).unwrap();
    assert!(cfs.reads.get() - before <= group_pages.div_ceil(48) + 2);
    let before = cfs.reads.get();
    scan_with(&t, &mut cache).unwrap();
    assert_eq!(
        cfs.reads.get() - before,
        0,
        "a warm cached scan reads nothing"
    );
}

#[test]
fn corruption_read_through_a_cache_is_corruption() {
    let m = random_model(5, Shape::Random16, 120, 512, 0, true);
    let opts = topts_co(512, 0);
    let k = scalar();
    let (pages, meta) = build_pages(&m, &opts, ID, k, "hostile");
    let group_pages = meta.footer.group_pages as usize;
    let mut rng = SimRng::new(0x0038_BAD0);
    for p in 0..group_pages {
        let mut bad = pages.clone();
        let at = rng.below(0xFE8) as usize;
        bad[p][at] ^= 1 << rng.below(8);
        let t = open_ok(&bad, ID, k, "hostile open");
        for cap in [usize::MAX, 2] {
            let mut cache = Fifo {
                cap,
                ..Fifo::default()
            };
            let r = no_panic(|| scan_with(&t, &mut cache))
                .unwrap_or_else(|e| panic!("page {p} byte {at:#x}: cached scan panicked: {e}"));
            match r {
                Err(Error::Corruption(_)) => {}
                other => panic!("page {p} byte {at:#x}: cached scan gave {other:?}"),
            }
            // Every key through get_value: Corruption or the right answer.
            let mut v = Vec::new();
            for e in m.entries() {
                match no_panic(|| t.get_value(&e.key, e.seq, &mut cache, &mut v)) {
                    Ok(Ok(Some(f))) => {
                        assert_eq!(f.seq, e.seq, "page {p}: a wrong version");
                        assert!(v == e.value, "page {p}: a wrong value");
                    }
                    Ok(Err(Error::Corruption(_))) => {}
                    Ok(other) => panic!("page {p}: get_value gave {other:?}"),
                    Err(panic) => panic!("page {p}: get_value panicked: {panic}"),
                }
            }
        }
    }
}

// ───────────────────────────── review rulings 3 and 4 ─────────────────────────────

/// One-page groups (12,000 keys, inline values of 20 to 59 bytes): more
/// than two read-ahead windows.
fn one_page_groups() -> (Model, Table2Options) {
    let mut rng = SimRng::new(0x0038_1E1E);
    let mut m = Model::default();
    for i in 0..12_000u64 {
        let len = 20 + rng.below(40) as usize;
        m.put(
            format!("one/{i:08}").as_bytes(),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    (m, topts_co(512, 0))
}

/// Groups up to 65 pages long: in each of eight rounds, four 65,536-byte
/// values (64 run pages together) and 40 inline values of 100 bytes, at
/// `C` = 512.
fn long_groups() -> (Model, Table2Options) {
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
    (m, topts_co(512, 0))
}

/// Checks the reads an iterator made (`log`, after open) against ruling
/// 3: each read in the group region starts at a key page and ends at a
/// group's end, and is at most `READAHEAD_PAGES` pages, or exactly one
/// group when that group is longer. Reads past the group region (large
/// extents) are not read-ahead. Returns the number of group-region reads.
fn check_read_ahead(t: &Table2, log: &[(u64, u64)], ctx: &str) -> usize {
    let f = t.footer();
    let ps = PAGE_SIZE as u64;
    let group_end = u64::from(f.group_pages) * ps;
    // Key page -> (ordinal, group length in pages).
    let mut starts = HashMap::new();
    for o in 0..f.key_pages {
        let g = t.group(o).unwrap();
        starts.insert(u64::from(g.page), (o, 1 + u64::from(g.run)));
    }
    let mut n = 0;
    for &(off, len) in log {
        if off >= group_end {
            continue;
        }
        n += 1;
        assert!(
            off % ps == 0 && len % ps == 0 && len > 0,
            "{ctx}: a read of {len} B at {off}: not whole pages"
        );
        let (start, pages) = (off / ps, len / ps);
        let Some(&(ord, glen)) = starts.get(&start) else {
            panic!("{ctx}: a read of {pages} pages at page {start}: not at a key page");
        };
        let end = start + pages;
        assert!(
            end == u64::from(f.group_pages) || starts.contains_key(&end),
            "{ctx}: a read of pages {start}..{end} (from group {ord}): not whole groups"
        );
        assert!(
            pages <= READAHEAD_PAGES || pages == glen,
            "{ctx}: a read of {pages} pages from group {ord} ({glen} pages): more than \
             {READAHEAD_PAGES} pages and not exactly one group"
        );
    }
    n
}

/// Ruling 3: the read-ahead is bounded, direct and through a cache (cold,
/// and through a 3-page cache that evicts), at every level.
#[test]
fn iterator_reads_are_at_most_64_pages_or_one_group() {
    for (name, (m, o)) in [
        ("one-page groups", one_page_groups()),
        ("long groups", long_groups()),
    ] {
        let (pages, meta) = build_pages(&m, &o, ID, scalar(), name);
        let f = &meta.footer;
        let runs: Vec<u8> = {
            let t = open_ok(&pages, ID, scalar(), name);
            (0..f.key_pages).map(|i| t.group(i).unwrap().run).collect()
        };
        if name == "one-page groups" {
            assert!(
                f.group_pages == f.key_pages && f.key_pages > 2 * READAHEAD_PAGES as u32 + 1,
                "test bug: {name}: {} key pages, {} group pages",
                f.key_pages,
                f.group_pages
            );
        } else {
            assert!(
                runs.contains(&64),
                "test bug: {name}: no group of 65 pages: runs {runs:?}"
            );
        }
        for k in levels() {
            let ctx = format!("{name}: level {}", k.level());
            let (fs, path) = fs_with(&pages, &ID);
            let cfs = CountFs::new(fs);
            let t = Table2::open_with_kernels(&cfs.arc(), &path, meta.pages, ID, k).unwrap();

            cfs.reads.clear_log();
            let got = scan_all(&t).unwrap();
            assert_eq!(got.len(), m.entries().len(), "{ctx}: direct scan");
            let n = check_read_ahead(&t, &cfs.reads.log(), &format!("{ctx}: direct"));
            assert!(n > 0, "{ctx}: the direct scan read nothing");

            cfs.reads.clear_log();
            let mut cache = PageCache::new();
            let got = scan_with(&t, &mut cache).unwrap();
            assert_eq!(got.len(), m.entries().len(), "{ctx}: cached scan");
            check_read_ahead(&t, &cfs.reads.log(), &format!("{ctx}: cold cache"));

            cfs.reads.clear_log();
            let mut small = Fifo {
                cap: 3,
                ..Fifo::default()
            };
            let got = scan_with(&t, &mut small).unwrap();
            assert_eq!(got.len(), m.entries().len(), "{ctx}: 3-page cache scan");
            check_read_ahead(&t, &cfs.reads.log(), &format!("{ctx}: 3-page cache"));
        }
    }
}

/// Drains `it` up to its first error; returns the entries it yielded
/// before it (keys and seqs) and the error. Panics if it ends first.
fn until_error<C: Table2Cache + ?Sized>(
    it: &mut Table2Iter<'_, C>,
    ctx: &str,
) -> (Vec<(Vec<u8>, Seq)>, Error) {
    let mut out = Vec::new();
    loop {
        match it.next() {
            Ok(Some(e)) => out.push((e.key.to_vec(), e.seq)),
            Ok(None) => panic!("{ctx}: the iterator ran past a corrupt group to the end"),
            Err(e) => return (out, e),
        }
    }
}

/// Ruling 4: after the iterator yields an error loading a group, it is
/// fused: every later `next()` is `Ok(None)` (the iteration ended), direct
/// and through a cache. (`Table2Iter`'s doc does not name the fused value;
/// `load`'s comment says an error ends the iteration, which is `Ok(None)`.)
#[test]
fn the_iterator_is_fused_after_an_error() {
    let (m, o) = one_page_groups();
    let (pages, meta) = build_pages(&m, &o, ID, scalar(), "fused");
    let kp = meta.footer.key_pages;
    assert_eq!(meta.footer.group_pages, kp, "test bug: runs");
    for bad in [0u32, 5, 70, kp - 1] {
        let mut hostile = pages.clone();
        // Key page `bad` (one-page groups: ordinal = page), a payload byte
        // flipped: its checksum fails.
        hostile[bad as usize][0x100] ^= 0x10;
        for k in levels() {
            let t = open_ok(&hostile, ID, k, "fused");
            for cached in [false, true] {
                let ctx = format!(
                    "key page {bad} corrupt, level {}, {}",
                    k.level(),
                    if cached { "through a cache" } else { "direct" }
                );
                let mut cache = PageCache::new();
                let mut it = if cached {
                    t.iter_cached(&mut cache)
                } else {
                    t.iter()
                };
                let (_, e) = until_error(&mut it, &ctx);
                assert!(
                    matches!(e, Error::Corruption(_)),
                    "{ctx}: not Corruption: {e}"
                );
                for i in 0..3 {
                    let r = it.next().map(|o| o.map(|e| (e.key.to_vec(), e.seq)));
                    assert!(
                        matches!(r, Ok(None)),
                        "{ctx}: next() {} after the error must be Ok(None), got {r:?}",
                        i + 1
                    );
                }
            }
        }
    }
}
