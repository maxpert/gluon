//! Slice 038 follow-up (speed pass): reads through a `Table2Cache` answer
//! exactly as direct reads, with an empty cache, a warm one and one that
//! evicts; `get_value` equals `get` + `read_value`; the read-ahead
//! iterator makes fewer reads than groups; and corruption read through a
//! cache is `Corruption`, never a panic.

mod g1_util;
mod g2_util;
mod g3a_util;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use g3a_util::*;
use gluon_storage::table2::{CachedPage, PageClass, Table2Cache};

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
