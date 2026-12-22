//! Memory of the table builder and the allocation rules of the reader, by a
//! counting allocator (thread-local: live bytes, peak, calls):
//!
//! - **Streaming:** the builder's memory stays flat as the group region
//!   grows. The same 2,000 keys with values of 1 KiB, 8 KiB and 32 KiB
//!   (group regions from about 2 MiB to 64 MiB) go to a sink that keeps
//!   nothing; the builder's peak live bytes differ by at most 1 MiB and
//!   stay under 2 MiB.
//! - **The large region is charged:** a builder made `charged` reports its
//!   buffered bytes, which cover every large extent buffered so far, and
//!   drops to 0 when finished.
//! - **No allocation per entry:** the lending iterator over a table of
//!   about 20,000 small entries makes at most a few allocations per key
//!   page; `KeyPageView::entry_into` into a reused entry makes none.

mod g1_util;
mod g2_util;
mod g3a_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Arc, Mutex};

use g3a_util::*;

// ───────────────────────────── counting allocator ─────────────────────────────

struct Counting;

thread_local! {
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK: Cell<i64> = const { Cell::new(0) };
    static CALLS: Cell<u64> = const { Cell::new(0) };
}

fn on_alloc(n: usize) {
    let _ = LIVE.try_with(|l| {
        let v = l.get() + n as i64;
        l.set(v);
        let _ = PEAK.try_with(|p| p.set(p.get().max(v)));
    });
    let _ = CALLS.try_with(|c| c.set(c.get() + 1));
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

fn calls() -> u64 {
    CALLS.with(Cell::get)
}

// ───────────────────────────── a sink that keeps nothing ─────────────────────────────

/// Counts and hashes pages; allocates nothing.
#[derive(Debug, Default)]
struct HashSink {
    pages: u64,
    fold: u64,
    finished: bool,
}

impl PageSink for HashSink {
    fn append(&mut self, page: &PageBuf) -> Result<(), Error> {
        self.pages += 1;
        self.fold = self.fold.rotate_left(5) ^ xxh3(page, self.pages);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Error> {
        self.finished = true;
        Ok(())
    }
}

const MIB: i64 = 1 << 20;

/// Builds 2,000 keys with values of `len` bytes at `C` = 0 into a
/// [`HashSink`], generating each value into one reused buffer; returns the
/// builder's peak live bytes above the start, and the footer.
fn streamed_peak(len: usize) -> (i64, Footer) {
    let mut value = vec![0u8; len];
    let mut key = Vec::with_capacity(64);
    let base = reset_peak();
    let mut b = Table2Builder::new(HashSink::default(), topts(cfg(0, 0, 75, 128, 2)), ID)
        .expect("Table2Builder::new");
    for i in 0..2000u64 {
        key.clear();
        key.extend_from_slice(format!("stream/{i:08}").as_bytes());
        for (j, x) in value.iter_mut().enumerate() {
            *x = (i as u8).wrapping_mul(31) ^ j as u8;
        }
        b.add(&key, 1 + i, Kind::Value, &value).expect("add");
    }
    let (sink, meta) = b.finish().expect("finish");
    assert!(sink.finished, "finish called the sink's finish");
    assert_eq!(sink.pages, u64::from(meta.pages), "pages through the sink");
    (peak() - base, meta.footer)
}

#[test]
fn builder_memory_is_flat_as_the_group_region_grows() {
    let mut rows = Vec::new();
    for len in [1024usize, 8192, 32_768] {
        let (p, f) = streamed_peak(len);
        rows.push((len, p, f.group_pages));
    }
    let (_, p_small, g_small) = rows[0];
    let (_, _, g_big) = rows[2];
    assert!(
        u64::from(g_big) >= 16 * u64::from(g_small),
        "test bug: the group region grew only from {g_small} to {g_big} pages"
    );
    for &(len, p, g) in &rows {
        assert!(
            p <= 2 * MIB,
            "values of {len} B ({g} group pages, {} MiB): the builder peaked at {} KiB \
             above its start; it must stream the group region (at most 2 MiB): {rows:?}",
            u64::from(g) * 4096 / (1 << 20),
            p / 1024
        );
        assert!(
            p - p_small <= MIB,
            "values of {len} B: the builder's peak grew by {} KiB with the group region \
             ({g_small} -> {g} pages): {rows:?}",
            (p - p_small) / 1024
        );
    }
}

#[derive(Debug)]
struct Recorder(Arc<Mutex<Vec<u64>>>);

impl BuildCharge for Recorder {
    fn set(&mut self, bytes: u64) {
        self.0.lock().unwrap().push(bytes);
    }
}

#[test]
fn the_large_region_is_charged() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut b = Table2Builder::new(MemSink::default(), topts_co(0, 0), ID)
        .unwrap()
        .charged(Box::new(Recorder(Arc::clone(&log))));
    let mut rng = SimRng::new(0xC4A6);
    let mut large_bytes = 0u64;
    for i in 0..6u64 {
        let len = 70_000 + 10_000 * i as usize;
        let v = value_bytes(&mut rng, len);
        b.add(format!("big/{i}").as_bytes(), 10 + i, Kind::Value, &v)
            .unwrap();
        // One directory page and the padded segments.
        large_bytes += 4096 * (1 + len.div_ceil(4096) as u64);
        let charged = *log.lock().unwrap().last().expect("a charge was set");
        assert_eq!(
            charged,
            b.buffered_bytes(),
            "the charge is the buffered bytes"
        );
        assert!(
            charged >= large_bytes,
            "after {} large values: charged {charged} B, the large region holds {large_bytes} B",
            i + 1
        );
    }
    let (sink, meta) = b.finish().unwrap();
    assert_eq!(
        u64::from(meta.footer.large_pages) * 4096,
        large_bytes,
        "the large region"
    );
    assert_eq!(
        *log.lock().unwrap().last().unwrap(),
        0,
        "finish releases the charge"
    );
    drop(sink);

    // A dropped builder releases its charge too.
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut b = Table2Builder::new(MemSink::default(), topts_co(0, 0), ID)
        .unwrap()
        .charged(Box::new(Recorder(Arc::clone(&log))));
    b.add(b"big", 1, Kind::Value, &vec![7u8; 100_000]).unwrap();
    assert!(*log.lock().unwrap().last().unwrap() >= 100_000);
    drop(b);
    assert_eq!(
        *log.lock().unwrap().last().unwrap(),
        0,
        "drop releases the charge"
    );
}

#[test]
fn the_iterator_allocates_nothing_per_entry() {
    let mut rng = SimRng::new(0x17E2);
    let mut m = Model::default();
    for i in 0..20_000u64 {
        let k = random_bytes(&mut rng, 16);
        if !m.0.contains_key(&k) {
            let len = rng.below(24) as usize;
            m.put(&k, 1 + i, Kind::Value, &value_bytes(&mut rng, len));
        }
    }
    for (c, name) in [(512usize, "inline"), (0, "key-only")] {
        let o = topts(cfg(c, 0, 75, 0, 2));
        let (pages, meta) = build_pages(&m, &o, ID, scalar(), name);
        let key_pages = u64::from(meta.footer.key_pages);
        let entries = meta.footer.entries;
        for k in levels() {
            let t = open_ok(&pages, ID, k, name);
            let mut it = t.iter();
            // The first entry may set the buffers up.
            assert!(it.next().unwrap().is_some());
            let c0 = calls();
            let mut n = 1u64;
            while let Some(e) = it.next().unwrap() {
                std::hint::black_box(e.value.len());
                n += 1;
            }
            let made = calls() - c0;
            assert_eq!(n, entries, "{name}: entries");
            assert!(
                made <= 3 * key_pages + 64 && made * 16 <= entries,
                "{name}: level {}: the iterator made {made} allocations over {entries} \
                 entries in {key_pages} key pages",
                k.level()
            );
        }
    }
}

#[test]
fn entry_into_allocates_nothing() {
    let m = g2_util::edge_model(512, 0);
    let (pages, _) = build_pages(&m, &topts_co(512, 0), ID, scalar(), "entry_into");
    for k in levels() {
        let t = open_ok(&pages, ID, k, "entry_into");
        let ctx = t.context();
        let mut out = PageEntry {
            key: Vec::with_capacity(1024),
            seq: 0,
            kind: ValueKind::Inline,
            same_key: false,
            value: ValueLoc::None,
        };
        for ord in 0..t.footer().key_pages {
            let g = t.group(ord).unwrap();
            let v =
                KeyPageView::parse_with_kernels(&pages[g.page as usize], g.page, &ctx, k).unwrap();
            let c0 = calls();
            for i in 0..v.len() {
                v.entry_into(i, &mut out);
                std::hint::black_box(&out);
            }
            assert_eq!(calls(), c0, "level {}: entry_into allocated", k.level());
        }
    }
}
