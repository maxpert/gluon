//! Counting tests of the read path of packed (compressed) values: what a
//! read allocates, charges, hashes or looks up, never a time.
//!
//! This binary installs a global allocator that forwards to `System` and,
//! on the thread that armed it, counts allocations and sums the net heap
//! bytes (allocated less freed). Each measurement runs on a thread of its
//! own (fresh thread-local scratch), the stores run `Inline` background.
//!
//! - **Scans lend the stored bytes:** positioned on the 65,536 B packed
//!   value (65,535 B stored), `value()` read, an iterator charges no more
//!   than the raw twin's iterator at the same key (+ 8 KiB): it holds the
//!   decoded value, as the twin holds the raw one, and no copy of the 65,535
//!   stored bytes. A second buffer for them would be charged.
//! - **`multi_get` decodes into the result:** on a fresh reader thread, a
//!   cached `multi_get` of one key whose 12,000 B value packs into its key
//!   page (kind 2) grows the thread's heap by no more than a cached `get` of
//!   it on another fresh thread (+ 4 KiB): the result, and no scratch copy
//!   of the decoded value.
//! - **A cold single-page value skips the gather scratch:** on a fresh
//!   reader thread, a cold get of a kind 5 value whose stored bytes lie in
//!   one page charges no more reader-held bytes than the stored twin's cold
//!   get of the same key (+ 1 KiB): no 64 KiB gather scratch is taken. At
//!   read gaps 0, 1 and 63 (whole-group and key-alone reads), runs and ILV,
//!   with a dictionary and without.
//! - **Verify hashes each value page once:** `Db::verify` of a packed ILV
//!   store of more than 64 value pages hashes (`table2::ilv_value_hashes`,
//!   which counts every value-page hash verify makes) exactly its value
//!   pages, as the table reports count them: the hash check of a packed
//!   value's pages reuses the run-page and covered-page checks' results.
//! - **The dictionary handle in `LoadedTable`:** once a table's dictionaries
//!   are loaded, packed gets make no lookup of the cache's global dictionary
//!   map (`table_cache::dict_map_lookups`).
//! - **The decoder pool's fast path:** with N contexts, N − 1 checked out by
//!   other threads (held behind a gate), a checkout for a different `(table,
//!   slot)` succeeds without waiting (`waits` stays 0); the next one, with
//!   all N out, waits, and is woken when one comes back.
//!
//! Every failure names its fixture.
//!
//! Run: `cargo test -p gluon-storage --release --test opt1_read`.

mod audit_util;
mod cc_util;
mod cd_util;
mod verify_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

use gluon_storage::compress::{Codec, DecoderPool, TableDict, TableEncDict};
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, IterOptions, Options, WriteBatch};

use cc_util::*;
use cd_util::*;

// ───────────────────────────── counting allocator ─────────────────────────────

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static NET: Cell<isize> = const { Cell::new(0) };
}

fn armed() -> bool {
    ARMED.try_with(Cell::get).unwrap_or(false)
}

fn note(alloc: bool, delta: isize) {
    if armed() {
        if alloc {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        }
        let _ = NET.try_with(|c| c.set(c.get() + delta));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters only touch
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(true, layout.size() as isize);
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(true, layout.size() as isize);
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(true, new_size as isize - layout.size() as isize);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        note(false, -(layout.size() as isize));
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// What one measured call did on this thread: (allocations, net heap
/// bytes), and its result.
fn measure<R>(f: impl FnOnce() -> R) -> ((usize, isize), R) {
    ALLOCS.with(|c| c.set(0));
    NET.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    ((ALLOCS.with(Cell::get), NET.with(Cell::get)), r)
}

/// Runs `f` on a fresh thread and returns what it returns.
fn on_fresh_thread<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    std::thread::scope(|s| s.spawn(f).join().expect("reader thread"))
}

fn metadata(db: &Db) -> i64 {
    db.memory_usage().metadata.live as i64
}

/// Failures collected across fixtures, reported together.
#[derive(Default)]
struct Fails(Vec<String>);

impl Fails {
    fn check(&mut self, ok: bool, msg: impl FnOnce() -> String) {
        if !ok {
            self.0.push(msg());
        }
    }

    #[track_caller]
    fn finish(self) {
        assert!(
            self.0.is_empty(),
            "{} checks failed:\n{}",
            self.0.len(),
            self.0.join("\n")
        );
    }
}

fn specs() -> Vec<Spec> {
    let mut v = Vec::new();
    for layout in [ValueLayout::Runs, ilv4()] {
        for dict in [true, false] {
            v.push(Spec::new(Shape::L1, layout, dict));
        }
    }
    v
}

// ───────────────────────────── scans lend the stored bytes ─────────────────────────────

/// The metadata share's growth while an iterator is positioned on `k`
/// with `value()` read (`want`).
fn iterator_charge(db: &Db, k: &[u8], want: &[u8], what: &str) -> i64 {
    let base = metadata(db);
    let mut it = db.iter(IterOptions::default()).expect("iter");
    it.seek(k).unwrap_or_else(|e| panic!("{what}: seek: {e}"));
    assert_eq!(it.key(), Some(k), "{what}: positioned");
    assert!(it.value() == Some(want), "{what}: the value");
    let charged = metadata(db) - base;
    drop(it);
    charged
}

/// A scan lends a packed value's stored bytes to the lazy decode from the
/// span buffer or the cached page, without copying them first.
#[test]
fn a_scan_holds_no_copy_of_a_packed_values_stored_bytes() {
    let mut fails = Fails::default();
    for spec in specs() {
        let spec = edge_spec(spec);
        let (fx, raw) = with_twin(&spec, Twin::Raw);
        let what = fx.what();
        let big = key(EDGE_MAX);
        let want = fx.model[&big].clone().expect("live");
        let warm = fx.nth_packed(fx.first_kind2()).key.clone();
        let figure = |f: &Fixture| -> i64 {
            on_fresh_thread(|| {
                let db = f.open_ok();
                check_get(&db, &warm, f.model[&warm].as_ref(), false, &f.what());
                iterator_charge(&db, &big, &want, &f.what());
                let c = iterator_charge(&db, &big, &want, &f.what());
                db.close().expect("close");
                c
            })
        };
        let (p, t) = (figure(&fx), figure(&raw));
        println!(
            "opt1_read report: {what}: iterator on the 65,536 B packed value charges {p} B, the raw twin's {t} B"
        );
        fails.check(p <= t + 8 * 1024, || {
            format!(
                "{what}: the iterator on the packed value (65,535 B stored) charges {p} B, the \
                 raw twin's {t} B: want at most 8 KiB more (the decoded value, no copy of the \
                 stored bytes)"
            )
        });
    }
    fails.finish();
}

// ───────────────────────────── multi_get ─────────────────────────────

/// Key 11's value: 12,000 B of a 64 B noise unit repeated. It packs to the
/// unit and one token per 32 B of the rest, about 445 B, under `C`: kind 2.
/// (No value over about 16 KB is kind 2: its tokens alone pass `C`.)
fn big_kind2() -> Vec<u8> {
    let u = noise(&mut SimRng::new(0x0F71_0004), 64);
    u.iter().copied().cycle().take(12_000).collect()
}

const BIG2: u64 = 11;
/// What a `multi_get` may grow the heap by past a `get`.
const SLACK: usize = 4_096;

/// `multi_get` decodes a packed value straight into the result, not into
/// thread scratch and then out of it.
#[test]
fn multi_get_decodes_straight_into_the_result() {
    let mut fails = Fails::default();
    for spec in specs() {
        let spec = spec.with_value(BIG2, big_kind2(), None);
        let fx = packed_store(&spec);
        let what = fx.what();
        let k = key(BIG2);
        let e = fx
            .ents
            .iter()
            .find(|e| e.key == k)
            .expect("fixture: the big entry");
        assert!(
            e.is_kind2(),
            "{what}: fixture: the 12,000 B value is kind 2"
        );
        let want = fx.model[&k].clone().expect("live");
        let warm = fx.nth_packed(fx.first_kind2()).key.clone();
        assert_ne!(warm, k, "{what}: fixture: the warm key is another");
        // A scratch the warm value grew would still grow by more than the
        // slack below.
        let warm_len = fx.model[&warm].as_ref().map_or(0, Vec::len);
        assert!(
            want.len() > warm_len + 2 * SLACK,
            "{what}: fixture: a warm value of {warm_len} B hides a scratch copy of {} B",
            want.len()
        );
        let db = fx.open_ok();
        // Cache the pages and load the dictionaries.
        check_get(&db, &k, Some(&want), false, &what);
        let mg = on_fresh_thread(|| {
            for _ in 0..2 {
                db.multi_get(&[warm.as_slice()]).expect("warm multi_get");
            }
            let (a, got) = measure(|| db.multi_get(&[k.as_slice()]));
            let got = got.expect("multi_get");
            assert!(got[0].as_ref() == Some(&want), "{what}: multi_get's value");
            a
        });
        let g = on_fresh_thread(|| {
            for _ in 0..2 {
                db.get(&warm).expect("warm get");
            }
            let (a, got) = measure(|| db.get(&k));
            assert!(
                got.expect("get").as_ref() == Some(&want),
                "{what}: get's value"
            );
            a
        });
        println!(
            "opt1_read report: {what}: cached multi_get of the 12,000 B kind 2 value: {} allocs, \
             net {} B; get: {} allocs, net {} B",
            mg.0, mg.1, g.0, g.1
        );
        fails.check(mg.1 <= g.1 + SLACK as isize, || {
            format!(
                "{what}: a cached multi_get of the 12,000 B packed value grew the reader's heap \
                 {} B, a get {} B: want no more than the get's + 4 KiB (decoded straight into \
                 the result, no scratch copy)",
                mg.1, g.1
            )
        });
        db.close().expect("close");
    }
    fails.finish();
}

// ───────────────────────────── a cold single-page value ─────────────────────────────

/// A cold whole-group or key-alone run read of a single-page value does not
/// go through the gather scratch, which would cost one extra copy of up to 4
/// KiB.
#[test]
fn a_cold_single_page_packed_get_takes_no_gather_scratch() {
    let mut fails = Fails::default();
    for spec in specs() {
        let (fx, tw) = with_twin(&spec, Twin::Stored);
        let what = fx.what();
        let k5 = fx
            .packed()
            .into_iter()
            .find(|e| e.is_kind5() && !crosses_pages(&fx, e))
            .unwrap_or_else(|| panic!("{what}: fixture: a kind 5 value in one page"))
            .key
            .clone();
        let k2 = fx.nth_packed(fx.first_kind2()).key.clone();
        for gap in [0u8, 1, 63] {
            let held = |f: &Fixture| -> i64 {
                on_fresh_thread(|| {
                    let o = read_opts(f, |o| o.read_gap_pages = gap);
                    let db = Db::open(f.dyn_fs(), verify_util::dir(), o).expect("open");
                    // The dictionary loaded and the slot-0 decoder made.
                    for _ in 0..2 {
                        check_get(&db, &k2, f.model[&k2].as_ref(), false, &f.what());
                    }
                    cold(&db, f);
                    let base = metadata(&db);
                    let got = db.get(&k5).expect("cold get");
                    assert!(got == f.model[&k5], "{}: the cold get's value", f.what());
                    let h = metadata(&db) - base;
                    db.close().expect("close");
                    h
                })
            };
            let (p, t) = (held(&fx), held(&tw));
            println!(
                "opt1_read report: {what}, gap {gap}: cold single-page kind 5 get: reader-held \
                 +{p} B (stored twin +{t} B)"
            );
            fails.check(p <= t + 1_024, || {
                format!(
                    "{what}, read gap {gap}: a cold get of a single-page kind 5 value grew the \
                     reader-held charge {p} B, the stored twin's {t} B: want no gather scratch \
                     (at most 1 KiB more)"
                )
            });
        }
    }
    fails.finish();
}

// ───────────────────────────── verify ─────────────────────────────

fn v6_text(r: &mut SimRng, n: usize) -> Vec<u8> {
    const W: [&str; 8] = [
        "gluon", "verify", "hash", "page", "value", "stream", "packed", "table",
    ];
    let mut v = Vec::with_capacity(n + 64);
    while v.len() < n {
        let rec = format!(
            "{{\"n\":{},\"w\":\"{}\",\"x\":\"{}\"}},",
            r.below(1 << 20),
            W[r.below(8) as usize],
            W[r.below(8) as usize]
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

/// Verify hashes each value page of a packed table once, also past the first
/// 64 pages.
#[test]
fn verify_hashes_each_value_page_of_a_packed_ilv_table_once() {
    for big_store in [true, false] {
        let fs = SimFs::new();
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 16 << 20;
        o.table_bytes = 64 << 20;
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 128;
        o.block_cache_bytes = 1 << 20;
        o.reserve_bytes = Some(0);
        o.background = Background::Inline;
        o.inline_value_max = 1_024;
        o.value_layout = ValueLayout::Interleaved { max_back: 4 };
        o.compression.codec = Codec::Simdlz;
        // Two stores: 600 compressible keys (a dictionary may be kept),
        // and 60 with noise added (none kept: slot 0).
        let n = if big_store { 600u64 } else { 60 };
        let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o.clone()).expect("open");
        let mut r = SimRng::new(0x0F71_0006 ^ n);
        let mut b = WriteBatch::new();
        for i in 0..n {
            let v = if i % 5 == 0 {
                let len = 3_000 + r.below(3_000) as usize;
                noise(&mut r, len)
            } else {
                let len = 1_500 + r.below(6_000) as usize;
                v6_text(&mut r, len)
            };
            b.put(format!("v6/k{i:06}").as_bytes(), &v);
        }
        if !big_store {
            // Enough noise to pass 64 value pages without training.
            for i in 0..80u64 {
                b.put(format!("v6/n{i:06}").as_bytes(), &noise(&mut r, 4_000));
            }
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
        let before = gluon_storage::table2::ilv_value_hashes();
        let rep = db.verify().expect("verify");
        let hashes = gluon_storage::table2::ilv_value_hashes() - before;
        db.close().expect("close");
        let what = format!("packed ILV store of {n} keys (noise added: {})", !big_store);
        assert!(rep.is_clean(), "{what}: verify clean: {:?}", rep.problems);
        let value_pages: u64 = rep
            .table_reports
            .iter()
            .filter(|t| t.ilv)
            .map(|t| t.value_pages)
            .sum();
        let packed: u64 = rep.table_reports.iter().map(|t| t.packed_values).sum();
        assert!(
            value_pages > 64 && packed > 0,
            "{what}: fixture: more than 64 value pages ({value_pages}) and packed values \
             ({packed})"
        );
        println!("opt1_read report: {what}: {hashes} value-page hashes, {value_pages} value pages");
        assert_eq!(
            hashes, value_pages,
            "{what}: Db::verify hashed {hashes} value pages for {value_pages}: each value page \
             once (the packed values' page check reuses the covered-page checks)"
        );
    }
}

// ───────────────────────────── the dictionary handle ─────────────────────────────

/// The dictionary handle lives in `LoadedTable`: once a table's dictionaries
/// are loaded, a packed get makes no lookup of the global map.
#[test]
fn packed_gets_with_loaded_dictionaries_skip_the_global_dict_map() {
    let mut fails = Fails::default();
    for layout in [ValueLayout::Runs, ilv4()] {
        let fx = packed_store(&Spec::new(Shape::L1, layout, true));
        let what = fx.what();
        let keys = fx.packed_keys();
        let db = fx.open_ok();
        // Load the table, its dictionary, and cache its pages.
        for k in &keys {
            check_get(&db, k, fx.model[k].as_ref(), false, &what);
        }
        let n0 = gluon_storage::table_cache::dict_map_lookups();
        for k in &keys {
            check_get(&db, k, fx.model[k].as_ref(), false, &what);
        }
        let got = db.multi_get(&keys.iter().map(Vec::as_slice).collect::<Vec<_>>());
        assert!(got.is_ok(), "{what}: multi_get");
        let lookups = gluon_storage::table_cache::dict_map_lookups() - n0;
        println!(
            "opt1_read report: {what}: {} packed gets and a multi_get: {lookups} dictionary-map \
             lookups",
            keys.len()
        );
        fails.check(lookups == 0, || {
            format!(
                "{what}: {} packed gets (and one multi_get) of a table whose dictionaries are \
                 loaded made {lookups} lookups of the global dictionary map: want 0",
                keys.len()
            )
        });
        db.close().expect("close");
    }
    fails.finish();
}

// ───────────────────────────── the decoder pool ─────────────────────────────

fn pool_dict() -> TableDict {
    let src = text(&mut SimRng::new(0x0F71_0003), 20_000);
    let enc = TableEncDict::from_bytes(&src).expect("dictionary");
    TableDict::new(enc.as_bytes()).expect("decoder dictionary")
}

/// With N contexts and N − 1 held by other threads, a checkout for another
/// `(table, slot)` takes the free one without waiting; with all N out, the
/// next waits and is woken when one comes back. No sleeps: gates (channels)
/// and the pool's `waits` counter.
#[test]
fn pool_checkout_with_a_free_context_never_waits() {
    for n in [2usize, 4, 8] {
        let what = format!("{n} contexts");
        let pool = Arc::new(DecoderPool::new(n).expect("pool"));
        let dict = pool_dict();
        // N − 1 holders, each its own (table, slot), each released by its
        // own gate.
        let mut gates = Vec::new();
        let mut holders = Vec::new();
        let (held_tx, held_rx) = mpsc::channel::<()>();
        for t in 0..n - 1 {
            let (tx, rx) = mpsc::channel::<()>();
            gates.push(tx);
            let (pool, dict, held_tx) = (Arc::clone(&pool), dict.clone(), held_tx.clone());
            holders.push(std::thread::spawn(move || {
                let d = pool.checkout(1_000 + t as u64, 1, &dict);
                held_tx.send(()).expect("held");
                rx.recv().expect("release gate");
                drop(d);
            }));
        }
        for _ in 0..n - 1 {
            held_rx.recv().expect("a holder checked out");
        }
        assert_eq!(pool.stats().waits, 0, "{what}: the holders did not wait");
        // The free context, for a (table, slot) no holder has.
        let mine = pool.checkout(9_999, 1, &dict);
        assert_eq!(
            pool.stats().waits,
            0,
            "{what}: a checkout with one context free waited"
        );
        // All N out: the next checkout waits until one comes back.
        let done = Arc::new(AtomicBool::new(false));
        let waiter = {
            let (pool, dict, done) = (Arc::clone(&pool), dict.clone(), Arc::clone(&done));
            std::thread::spawn(move || {
                let d = pool.checkout(7_777, 1, &dict);
                done.store(true, Ordering::SeqCst);
                drop(d);
            })
        };
        let mut spins = 0u64;
        while pool.stats().waits == 0 {
            assert!(
                !done.load(Ordering::SeqCst),
                "{what}: the N+1th checkout did not wait"
            );
            std::thread::yield_now();
            spins += 1;
            assert!(spins < 1_000_000_000, "{what}: the waiter never waited");
        }
        assert!(
            !done.load(Ordering::SeqCst),
            "{what}: the waiter ran while every context was out"
        );
        // One holder gives its context back: the waiter is woken.
        gates[0].send(()).expect("release one");
        waiter.join().expect("waiter");
        assert!(done.load(Ordering::SeqCst), "{what}: the waiter ran");
        assert_eq!(pool.stats().waits, 1, "{what}: one wait");
        drop(mine);
        for g in &gates[1..] {
            g.send(()).expect("release");
        }
        for h in holders {
            h.join().expect("holder");
        }
        // Every context back: a checkout of each holder's key and a new
        // one never waits.
        let all: Vec<_> = (0..n)
            .map(|t| pool.checkout(1_000 + t as u64, 1, &dict))
            .collect();
        assert_eq!(
            pool.stats().waits,
            1,
            "{what}: N checkouts of N free contexts"
        );
        drop(all);
    }
}
