//! What the entry cache holds and charges: values too large to cache, the memory it reports, the
//! S3-FIFO frequencies, and snapshot reads that it serves.
//!
//! - **Large values.** A value over 65,536 bytes is never cached, even when
//!   the entry limit and ring S would admit it; a value of exactly 65,536 bytes is. The share is
//!   large enough that ring S of every stripe holds a 70,000-byte entry, so only the size rule
//!   keeps it out (the test checks this on a cache of the same share).
//! - **Memory.** `Db::memory_usage()` charges the entry cache's allocated bytes to the cache pool's
//!   share.
//! - **Frequencies.** An entry promoted from S to M restarts at frequency 0; each pass of ring M's
//!   tail over an entry with frequency above 0 moves it to M's head one lower.
//! - **Snapshot reads.** A `get_at` whose snapshot may use the entry is served by the entry cache:
//!   it reads no table and counts a hit.
//!
//! S evicts nothing while M has free bytes (a fill S cannot place borrows M), so the frequency
//! tests first fill both rings with never-hit entries ([`fill_main`]); and an absent key's first
//! miss fills nothing (its second does), so the snapshot test misses its absent key twice.
//!
//! ```sh
//! cargo test -p gluon-storage --release --test entry_cache_review
//! ```

mod bg_util;
mod entry_cache_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bg_util::{Ev, HookFs, is_table};
use entry_cache_util::{on, open, roomy, value};
use gluon_storage::db::Background;
use gluon_storage::entry_cache::{EntryCache, Fill, MAX_FREQ, Ring, entry_bytes};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::key_hash;
use gluon_storage::{Db, Options};

const MIB: u64 = 1 << 20;
/// The longest value the cache takes.
const MAX_CACHED: usize = 65_536;

// ---------------------------------------------------------------------------
// A value over 65,536 bytes is never cached

/// 256 MiB of cache at a 50% share: 128 MiB of entries, which leaves ring S
/// of each stripe (at most 64) above 170 KB. The entry limit is 1 MiB.
fn big_share() -> Options {
    let mut o = roomy(on(Background::Inline));
    o.block_cache_bytes = 256 * MIB;
    o.entry_cache_share = 50;
    o.entry_cache_max_entry_bytes = 1 << 20;
    o
}

/// The keys of the size cases, all 12 bytes: (key, value length, cached).
const SIZES: [(&[u8], usize, bool); 4] = [
    (b"mem-at-limit", MAX_CACHED, true),
    (b"mem-over-001", MAX_CACHED + 1, false),
    (b"mem-over-70k", 70_000, false),
    (b"mem-small-01", 600, true),
];

#[test]
fn values_over_65536_bytes_are_never_cached_and_65536_is() {
    let opts = big_share();
    // Fixture: a cache of this share would hold a 70,000-byte value. Its entry fits the entry limit
    // and ring S of every stripe, so nothing but the size rule keeps it out of the `Db`'s cache.
    let share = opts.block_cache_bytes * u64::from(opts.entry_cache_share) / 100;
    {
        let probe = EntryCache::new(share, opts.entry_cache_max_entry_bytes).unwrap();
        let l = probe.layout();
        let per_stripe_s = l.ring_s_bytes / u64::from(l.stripes);
        assert!(
            per_stripe_s >= entry_bytes(12, 70_000),
            "fixture: ring S per stripe is {per_stripe_s} B over {} stripes",
            l.stripes
        );
        assert!(probe.admits(12, 70_000), "fixture: {l:?}");
        assert!(probe.admits(12, MAX_CACHED + 1), "fixture: {l:?}");
    }
    let db = open(Arc::new(SimFs::new()), opts).unwrap();
    assert_eq!(db.entry_cache_stats().unwrap().share_bytes, share);

    // From the write path (the memtable, or the table a flush made of it).
    for (k, len, cached) in SIZES {
        let v = value(&String::from_utf8_lossy(k), len);
        db.put(k, &v).unwrap();
        assert_eq!(db.get(k).unwrap(), Some(v.clone()), "{len} B");
        assert_eq!(
            db.entry_cache_peek(k).is_some(),
            cached,
            "a get of a {len}-byte value: cached must be {cached}"
        );
        assert_eq!(db.get(k).unwrap(), Some(v), "{len} B, again");
    }

    // From tables a compaction wrote. A long value has an entry of its own in the block
    // cache, so this cache does not keep the same bytes once more. A short one, which
    // shares its block with others, it keeps.
    let table_keys: Vec<(Vec<u8>, usize, bool)> = SIZES
        .iter()
        .map(|(k, len, c)| {
            let mut t = k.to_vec();
            t[..3].copy_from_slice(b"tbl");
            (t, *len, *c && *len < MAX_CACHED)
        })
        .collect();
    for (k, len, _) in &table_keys {
        db.put(k, &value(&String::from_utf8_lossy(k), *len))
            .unwrap();
    }
    // The short one's neighbours in its block.
    for i in 2..6 {
        let k = format!("tbl-small-{i:02}");
        db.put(k.as_bytes(), &value(&k, 600)).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    for (k, len, cached) in &table_keys {
        let v = value(&String::from_utf8_lossy(k), *len);
        assert_eq!(db.get(k).unwrap(), Some(v.clone()), "table {len} B");
        assert_eq!(
            db.entry_cache_peek(k).is_some(),
            *cached,
            "a get of a {len}-byte value from a table: cached must be {cached}"
        );
        assert_eq!(db.get(k).unwrap(), Some(v), "table {len} B, again");
    }
    // The cached ones are served whole: the longest from the write path, the short one
    // from a table.
    for (k, len) in [
        (SIZES[0].0, SIZES[0].1),
        (&table_keys[3].0, table_keys[3].1),
    ] {
        let e = db.entry_cache_peek(k).unwrap();
        assert_eq!(e.value.map(|v| v.len()), Some(len));
    }
}

// ---------------------------------------------------------------------------
// `memory_usage` includes the entry cache

#[test]
fn memory_usage_charges_the_entry_cache_to_the_cache_pool() {
    let db = open(Arc::new(SimFs::new()), on(Background::Inline)).unwrap();
    let check = |db: &Db, when: &str| {
        let st = db.entry_cache_stats().unwrap();
        assert!(st.allocated_bytes > 0, "{when}: {st:?}");
        let mu = db.memory_usage();
        let pages = db.cache_usage();
        assert!(
            mu.block_cache.live >= pages + st.allocated_bytes,
            "{when}: the cache pool's live bytes {} leave out the entry cache's {} \
             (page cache {pages})",
            mu.block_cache.live,
            st.allocated_bytes
        );
        assert!(
            mu.block_cache.live <= pages + st.share_bytes,
            "{when}: live {} above the page cache {pages} plus the share {}",
            mu.block_cache.live,
            st.share_bytes
        );
    };
    check(&db, "at open");
    for i in 0..800u32 {
        let k = format!("k{i:04}");
        db.put(k.as_bytes(), &value(&k, 150)).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    for i in (0..800u32).step_by(3) {
        let k = format!("k{i:04}");
        assert_eq!(db.get(k.as_bytes()).unwrap(), Some(value(&k, 150)));
    }
    assert!(db.cache_usage() > 0, "fixture: the page cache holds pages");
    assert!(db.entry_cache_stats().unwrap().entries > 0);
    check(&db, "after reads");

    // The control: with the cache off the pool is the page cache alone.
    let mut off = on(Background::Inline);
    off.entry_cache_share = 0;
    let db = open(Arc::new(SimFs::new()), off).unwrap();
    db.put(b"k", b"v").unwrap();
    db.get(b"k").unwrap();
    assert_eq!(db.memory_usage().block_cache.live, db.cache_usage());
}

// ---------------------------------------------------------------------------
// S3-FIFO frequencies, on one 4 MiB stripe

const VLEN: usize = 216;
const SEQ: u64 = 100;

fn cache() -> EntryCache {
    EntryCache::with_stripes(4 * MIB, 1024, 1).expect("4 MiB cache")
}

fn key(tag: char, i: u64) -> Vec<u8> {
    let k = format!("{tag}{i:07}").into_bytes();
    assert_eq!(k.len(), 8);
    k
}

fn val(i: u64) -> Vec<u8> {
    let mut v = i.to_le_bytes().to_vec();
    v.resize(VLEN, b'.');
    v
}

fn fill(c: &EntryCache, k: &[u8], i: u64) {
    let f = c.fill(key_hash(k), k, Some(&val(i)), SEQ, SEQ);
    assert_eq!(f, Fill::Live, "fill {}", String::from_utf8_lossy(k));
}

fn hit(c: &EntryCache, k: &[u8], i: u64) {
    assert_eq!(
        c.get(key_hash(k), k, SEQ),
        Some(Some(val(i))),
        "hit {}",
        String::from_utf8_lossy(k)
    );
}

/// (ring, frequency) of `k`'s entry.
fn at(c: &EntryCache, k: &[u8]) -> Option<(Ring, u8)> {
    c.peek(key_hash(k), k).map(|v| (v.ring, v.freq))
}

/// Entries of 256 bytes ring S holds.
fn per_s(c: &EntryCache) -> u64 {
    assert_eq!(entry_bytes(8, VLEN), 256);
    c.layout().ring_s_bytes / 256
}

fn per_m(c: &EntryCache) -> u64 {
    c.layout().ring_m_bytes / 256
}

/// Allocations in ring M so far: promotions from S, and fills that went
/// straight to M on a ghost hit.
fn m_allocs(c: &EntryCache) -> u64 {
    let s = c.stats();
    s.promotions + s.ghost_hits
}

/// Fills both rings with never-hit keys `q…`: the first `per_s` go to S, the next `per_m` borrow M.
/// After it M has no room for another entry, and S evicts its tail as S3-FIFO does.
fn fill_main(c: &EntryCache) {
    let (n, m) = (per_s(c), per_m(c));
    for i in 0..n + m {
        fill(c, &key('q', i), i);
    }
    let st = c.stats();
    assert_eq!(
        (st.evictions, st.entries, st.promotions, st.ghost_hits),
        (0, n + m, 0, 0),
        "fixture: {n} + {m} fills fill both rings without evicting: {st:?}"
    );
    assert_eq!(
        at(c, &key('q', n)),
        Some((Ring::M, 0)),
        "fixture: the first fill past S borrowed M"
    );
    assert_eq!(
        at(c, &key('q', n + m - 1)),
        Some((Ring::M, 0)),
        "fixture: M took {m}"
    );
}

/// Fills never-hit keys `f…` until `k`'s entry leaves ring S.
fn push_out_of_s(c: &EntryCache, k: &[u8]) {
    let n = per_s(c);
    let mut i = 0;
    while at(c, k).is_some_and(|(r, _)| r == Ring::S) {
        fill(c, &key('f', i), i);
        i += 1;
        assert!(i <= n + 8, "still in S after {i} fills of {n}");
    }
}

#[test]
fn promotion_from_probation_restarts_the_frequency_at_0() {
    let c = cache();
    fill_main(&c);
    let h = key('h', 0);
    fill(&c, &h, 0);
    for _ in 0..3 {
        hit(&c, &h, 0);
    }
    assert_eq!(at(&c, &h), Some((Ring::S, MAX_FREQ)));
    push_out_of_s(&c, &h);
    assert_eq!(c.stats().promotions, 1);
    assert_eq!(
        at(&c, &h),
        Some((Ring::M, 0)),
        "promoted to M at frequency 0, not at the 3 it had in S"
    );
    hit(&c, &h, 0);
    assert_eq!(at(&c, &h), Some((Ring::M, 1)));
}

/// Fills and hits new keys `c…` (from `*next`) until ring M took `count`
/// more allocations: each is promoted when S's tail reaches it.
fn churn_m(c: &EntryCache, next: &mut u64, count: u64) {
    let target = m_allocs(c) + count;
    let bound = *next + count + 4 * per_s(c) + 64;
    while m_allocs(c) < target {
        let k = key('c', *next);
        fill(c, &k, *next);
        hit(c, &k, *next);
        *next += 1;
        assert!(*next < bound, "ring M took too few allocations");
    }
}

#[test]
fn each_pass_of_ring_ms_tail_lowers_the_frequency_by_one() {
    let c = cache();
    let m = per_m(&c);
    assert!(m > 1000, "ring M holds {m} entries of 256 bytes");
    fill_main(&c);
    let h = key('H', 0);
    fill(&c, &h, 0);
    hit(&c, &h, 0);
    push_out_of_s(&c, &h);
    // M is full of the never-hit fillers, oldest at its tail, and H was
    // promoted to its head: the fillers go first, one per allocation.
    assert_eq!(c.stats().promotions, 1, "H is the only promotion");
    assert_eq!(at(&c, &h), Some((Ring::M, 0)));
    for _ in 0..3 {
        hit(&c, &h, 0);
    }
    assert_eq!(at(&c, &h), Some((Ring::M, MAX_FREQ)));
    // H is at M's head behind `m - 1` fillers of frequency 0: the first
    // pass over H comes with allocation `m` after it, the second about
    // `m - 1` after that (every other entry has frequency 0 in M and is
    // evicted), and so on. Each check sits half a ring between two passes.
    let mut next = 0;
    churn_m(&c, &mut next, m + m / 2);
    assert_eq!(
        at(&c, &h),
        Some((Ring::M, 2)),
        "one pass of M's tail: moved to M's head one lower"
    );
    churn_m(&c, &mut next, m);
    assert_eq!(at(&c, &h), Some((Ring::M, 1)), "two passes");
    churn_m(&c, &mut next, m);
    assert_eq!(at(&c, &h), Some((Ring::M, 0)), "three passes");
    churn_m(&c, &mut next, m);
    assert_eq!(at(&c, &h), None, "a pass at frequency 0 evicts it");
}

// ---------------------------------------------------------------------------
// A snapshot read is served by the entry cache

/// A store over a `HookFs` that counts table reads, with `n` keys flushed
/// and compacted into tables.
fn counted(opts: Options, n: u32) -> (Db, Arc<HookFs>, Arc<AtomicU64>) {
    let fs = HookFs::over(&SimFs::new());
    let reads = Arc::new(AtomicU64::new(0));
    let r = Arc::clone(&reads);
    fs.set_hook(move |ev: &Ev<'_>| {
        if let Ev::Read { path, .. } = ev
            && is_table(path)
        {
            r.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    });
    let db = open(Arc::clone(&fs) as Arc<dyn Fs>, opts).unwrap();
    for i in 0..n {
        db.put(format!("k{i:04}").as_bytes(), &value(&format!("v{i}"), 100))
            .unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    (db, fs, reads)
}

fn reads_of(reads: &AtomicU64, f: impl FnOnce()) -> u64 {
    let before = reads.load(Ordering::SeqCst);
    f();
    reads.load(Ordering::SeqCst) - before
}

#[test]
fn a_snapshot_read_hit_is_served_by_the_entry_cache_and_reads_no_table() {
    let (db, _fs, reads) = counted(on(Background::Inline), 2000);
    let k: &[u8] = b"k0777";
    let gone: &[u8] = b"k0777~absent";
    let new = value("new-777", 100);
    let p = db.put(k, &new).unwrap();
    // `mid` reads at `p`: at or above the entries' `vseq`, below the value entry's `as_of`.
    let mid = db.snapshot();
    assert_eq!(mid.seq(), p);
    // The first miss records the key's ghost; the second fills its absent entry.
    assert_eq!(db.get(gone).unwrap(), None);
    assert_eq!(db.get(gone).unwrap(), None);
    let q = db.put(b"zz-last", b"x").unwrap();
    // Filled from the memtable: no page of `k`'s tables is read.
    assert_eq!(db.get(k).unwrap(), Some(new.clone()));
    let e = db
        .entry_cache_peek(k)
        .expect("a get at the latest seq fills");
    assert_eq!((e.as_of, e.vseq, e.freq), (q, p, 0));
    let a = db.entry_cache_peek(gone).expect("an absent entry");
    assert_eq!(a.vseq, a.as_of);
    // 0 once the second miss filled it; counted from here.
    let a_freq = a.freq;
    // The key's new version moves into tables written after the fills,
    // whose pages no read has brought into the page cache: L0's range
    // (`k0777` to `zz-last`) makes the compaction rewrite every table from
    // `k0777` on.
    db.flush().unwrap();
    db.compact_all().unwrap();
    let latest = db.snapshot();
    assert!(latest.seq() >= q);

    let n = reads_of(&reads, || {
        assert_eq!(db.get_at(&mid, k).unwrap(), Some(new.clone()), "at mid");
        assert_eq!(db.get_at(&latest, k).unwrap(), Some(new.clone()));
        assert_eq!(db.get_at(&mid, gone).unwrap(), None, "absent at mid");
        assert_eq!(db.get_at(&latest, gone).unwrap(), None, "absent");
    });
    assert_eq!(
        n, 0,
        "snapshot reads the entry cache may serve read {n} times from tables"
    );
    assert_eq!(
        db.entry_cache_peek(k).map(|e| e.freq),
        Some(2),
        "each snapshot hit counts"
    );
    assert_eq!(db.entry_cache_peek(gone).map(|e| e.freq), Some(a_freq + 2));

    // Control: a snapshot read of an uncached key in the rewritten tables
    // reads them, so the zero above is the cache's doing.
    let n = reads_of(&reads, || {
        assert_eq!(
            db.get_at(&latest, b"k1500").unwrap(),
            Some(value("v1500", 100))
        );
    });
    assert!(n > 0, "the control read nothing: the test proves nothing");
}
