//! Slice CC, C7 (design 06 §5.3, §6.2, §11.1; §4.7): the fixed pool of N
//! decoder contexts, its fixed budget term, and each table's dictionary as
//! evictable metadata.
//!
//! **The pool** (`compress::DecoderPool`):
//!
//! - N is `1..=64`: 0 and 65 are `InvalidArgument`;
//! - its charge is `N × DECODER_CONTEXT_BYTES` (197,087 B: a context after
//!   `reserve(65_536)` bound to a 65,535 B dictionary, `simdlz_smoke`), the
//!   same through rebinds to dictionaries of 0, 1 and 65,535 B and under 8
//!   threads; each checked-out context reports the constant;
//! - a checkout is keyed by `(table, slot)`, never by `dict_id`: the same
//!   dictionary bytes under two tables (or two slots) are two bindings;
//! - a miss rebinds the least recently used free context; with none free
//!   the checkout waits (`PoolStats::waits`) until one comes back;
//! - every checkout decodes right (the raw value back).
//!
//! **The engine:**
//!
//! - `Options::compression.decoder_contexts` 0 and 65 are refused at open,
//!   1 and 64 open; the default is `DEFAULT_DECODER_CONTEXTS`;
//! - `memory_usage().decoder_pool` is `N × DECODER_CONTEXT_BYTES`, limit and
//!   live, with no table, with many tables, and while 8 readers read;
//! - m5: the term is taken from the metadata share (metadata = budget −
//!   memtables − cache − background − pool), never from the background
//!   reserve (§4.7: `background_reserve` does not change with N); a budget
//!   that fits the other shares with metadata at its floor but not the pool
//!   too is refused, the message naming the decoder pool;
//! - a table's dictionary is charged to its metadata on the first read of
//!   a packed value (slice CD: which reads its value exactly since C8),
//!   not on a raw read, once, and released when the table is evicted;
//!   under 8 reader threads and an evicting thread, every read is exact,
//!   the metadata share's live bytes stay within one load's charge (with
//!   the dictionary) and the readers' scratch above the baseline at every
//!   read, and come back to the baseline after a final eviction (no charge
//!   leaked or doubled);
//! - no pool context is held across a read: an `Fs` that checks
//!   `held_by_this_thread() == 0` at every read sees none held through
//!   `Db::verify` (which decodes every packed value) and packed gets.
//!
//! - slice CD, CC review minor 3 (canary build, fault injection
//!   `RebindPanics`): a panic inside a checkout's rebind does not leak the
//!   context (N = 1: the next checkout does not wait) nor leave it bound
//!   to a dictionary it never copied.
//!
//! Seeds: `GLUON_CC_SEEDS` (default 4), `GLUON_CC_SEED=n` replays one.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test cc_pool`.

mod audit_util;
mod cc_util;
mod verify_util;

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

use gluon_storage::budget::{background_reserve, decoder_pool_bytes};
use gluon_storage::compress::{
    self, DECODER_CONTEXT_BYTES, DEFAULT_DECODER_CONTEXTS, DecoderPool, MAX_DECODER_CONTEXTS,
    Packed, TableDict, TableEncDict, ValueEncoder,
};
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::{Db, Error, Options, WriteBatch};

use cc_util::*;

const C: u64 = DECODER_CONTEXT_BYTES as u64;

// ───────────────────────────── values ─────────────────────────────

/// A dictionary of `n` bytes (0: slot 0).
fn dict_of(n: usize, salt: u64) -> (Option<TableEncDict>, TableDict) {
    if n == 0 {
        return (None, TableDict::none());
    }
    let bytes = text(&mut SimRng::new(0xD1C7 ^ salt), n);
    let enc = TableEncDict::from_bytes(&bytes).expect("encoder dictionary");
    let dec = TableDict::new(enc.as_bytes()).expect("decoder dictionary");
    (Some(enc), dec)
}

/// A compressible value of `n` bytes packed under `enc`: (raw, stored).
fn packed(enc: Option<&TableEncDict>, n: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let raw = text(&mut SimRng::new(seed), n);
    let mut out = Vec::new();
    let mut e = ValueEncoder::new().expect("encoder");
    match e.pack(&raw, enc, 512, &mut out) {
        Packed::Stored(_) => (raw, out),
        Packed::Raw => panic!("test bug: a {n} B text value did not pack"),
    }
}

// ───────────────────────────── the pool ─────────────────────────────

#[test]
fn pool_size_is_1_to_64() {
    for n in [0usize, 65, 1000] {
        assert!(
            matches!(DecoderPool::new(n), Err(Error::InvalidArgument(_))),
            "DecoderPool::new({n}) must be InvalidArgument"
        );
    }
    for n in [1usize, 2, 64] {
        let p = DecoderPool::new(n).unwrap_or_else(|e| panic!("DecoderPool::new({n}): {e}"));
        assert_eq!(p.contexts(), n, "contexts()");
        assert_eq!(p.memory_bytes(), n as u64 * C, "N = {n}: memory_bytes");
    }
    assert_eq!(usize::from(MAX_DECODER_CONTEXTS), 64);
    assert_eq!(
        DECODER_CONTEXT_BYTES, 197_087,
        "the pinned constant (simdlz_smoke: a context bound to a 65,535 B dictionary)"
    );
}

/// The charge is fixed: rebinding to dictionaries of every size never
/// changes it, and each context reports the constant.
#[test]
fn pool_bytes_are_fixed_through_rebinds() {
    for n in [1usize, 2, 4] {
        let pool = DecoderPool::new(n).expect("pool");
        for (round, size) in [0usize, 1, 65_535, 4_000, 0, 65_535]
            .into_iter()
            .enumerate()
        {
            let (enc, dec) = dict_of(size, round as u64);
            let what = format!("N {n}, round {round}, dictionary {size} B");
            let (raw, stored) = packed(enc.as_ref(), 4_000, round as u64);
            {
                let mut d = pool.checkout(round as u64, u16::from(size > 0), &dec);
                assert_eq!(
                    d.memory_bytes(),
                    DECODER_CONTEXT_BYTES,
                    "{what}: the context"
                );
                let mut out = Vec::new();
                d.unpack_into(&stored, &mut out)
                    .unwrap_or_else(|e| panic!("{what}: unpack_into: {e}"));
                assert!(out == raw, "{what}: unpack_into decoded wrong");
                let got = d
                    .unpack_ref(&stored)
                    .unwrap_or_else(|e| panic!("{what}: unpack_ref: {e}"));
                assert!(got == raw.as_slice(), "{what}: unpack_ref decoded wrong");
                assert_eq!(pool.memory_bytes(), n as u64 * C, "{what}: checked out");
            }
            assert_eq!(pool.memory_bytes(), n as u64 * C, "{what}: returned");
        }
    }
}

/// §5.3, §3.3: keyed by `(table, slot)`, never by `dict_id`. The same
/// dictionary bytes under two tables, N = 1: every switch rebinds. The
/// same `(table, slot)` again: no rebind.
#[test]
fn pool_is_keyed_by_table_and_slot_not_dict_id() {
    let (enc, dec) = dict_of(20_000, 7);
    let (raw, stored) = packed(enc.as_ref(), 3_000, 1);
    let pool = DecoderPool::new(1).expect("pool");
    let mut out = Vec::new();
    let seq = [(1u64, 1u16), (1, 1), (2, 1), (2, 1), (1, 1), (1, 2), (1, 1)];
    for (t, s) in seq {
        let mut d = pool.checkout(t, s, &dec);
        d.unpack_into(&stored, &mut out).expect("decode");
        assert!(out == raw, "table {t} slot {s}: decoded wrong");
    }
    let st = pool.stats();
    assert_eq!(st.checkouts, seq.len() as u64, "checkouts: {st:?}");
    assert_eq!(
        st.rebinds, 5,
        "rebinds: first binding, (1,1)→(2,1), (2,1)→(1,1), (1,1)→(1,2), (1,2)→(1,1): {st:?}"
    );
}

/// §5.3: a miss rebinds the least recently used free context.
#[test]
fn pool_rebinds_the_least_recently_used_context() {
    let (_, dec) = dict_of(0, 0);
    let pool = DecoderPool::new(2).expect("pool");
    let mut rebinds = Vec::new();
    for t in [1u64, 2, 1, 3, 1, 2, 1] {
        drop(pool.checkout(t, 0, &dec));
        rebinds.push(pool.stats().rebinds);
    }
    // 1 binds, 2 binds, 1 hits, 3 evicts 2 (LRU), 1 hits, 2 evicts 3, 1 hits.
    assert_eq!(
        rebinds,
        vec![1, 2, 2, 3, 3, 4, 4],
        "rebinds after each checkout"
    );
}

/// §5.3: with every context checked out, a checkout waits until one comes
/// back. No sleeps: the main thread waits on the pool's `waits` counter.
#[test]
fn pool_checkout_waits_when_every_context_is_out() {
    waits_body(|| {});
}

/// The body of the test above; `on_waiter` runs first on the waiting
/// thread (the canary plants its bug there).
fn waits_body(on_waiter: fn()) {
    let (enc, dec) = dict_of(4_000, 3);
    let (raw, stored) = packed(enc.as_ref(), 3_000, 2);
    let pool = Arc::new(DecoderPool::new(1).expect("pool"));
    let held = pool.checkout(9, 1, &dec);
    assert_eq!(compress::held_by_this_thread(), 1, "one context held");
    let done = Arc::new(AtomicBool::new(false));
    let h = {
        let (pool, done, dec) = (Arc::clone(&pool), Arc::clone(&done), dec.clone());
        let (raw, stored) = (raw.clone(), stored.clone());
        std::thread::spawn(move || {
            on_waiter();
            let mut d = pool.checkout(9, 1, &dec);
            let mut out = Vec::new();
            d.unpack_into(&stored, &mut out).expect("decode");
            assert!(out == raw, "the waiter decoded wrong");
            done.store(true, Ordering::SeqCst);
        })
    };
    let mut spins = 0u64;
    while pool.stats().waits == 0 {
        assert!(!done.load(Ordering::SeqCst), "the checkout did not wait");
        std::thread::yield_now();
        spins += 1;
        assert!(spins < 1_000_000_000, "the waiter never waited");
    }
    assert!(
        !done.load(Ordering::SeqCst),
        "the waiter ran while the context was out"
    );
    assert_eq!(pool.memory_bytes(), C, "the pool did not grow");
    drop(held);
    assert_eq!(
        compress::held_by_this_thread(),
        0,
        "none held after the drop"
    );
    h.join().expect("waiter");
    assert!(done.load(Ordering::SeqCst));
    assert_eq!(pool.stats().waits, 1);
}

/// `held_by_this_thread` counts this thread's checkouts, across pools.
#[test]
fn held_by_this_thread_counts_checkouts() {
    let (_, dec) = dict_of(0, 0);
    let a = DecoderPool::new(2).expect("pool");
    let b = DecoderPool::new(1).expect("pool");
    assert_eq!(compress::held_by_this_thread(), 0);
    let x = a.checkout(1, 0, &dec);
    let y = a.checkout(2, 0, &dec);
    let z = b.checkout(1, 0, &dec);
    assert_eq!(compress::held_by_this_thread(), 3);
    let other = std::thread::spawn(compress::held_by_this_thread)
        .join()
        .unwrap();
    assert_eq!(other, 0, "another thread holds none");
    drop((x, y, z));
    assert_eq!(compress::held_by_this_thread(), 0);
}

/// Differential, 8 threads: N = 2 contexts, seeded checkouts over 6 tables
/// × 2 slots of dictionaries from 0 to 65,535 B; every decode equals the
/// raw value and the pool's bytes never move.
#[test]
fn pool_under_8_threads_decodes_right_with_fixed_bytes() {
    for seed in seeds(4) {
        let pool = Arc::new(DecoderPool::new(2).expect("pool"));
        let sizes = [0usize, 1, 2_000, 20_000, 65_535, 40_000];
        let dicts: Arc<Vec<DictCase>> = Arc::new(
            sizes
                .iter()
                .enumerate()
                .map(|(i, &n)| {
                    let (enc, dec) = dict_of(n, seed * 16 + i as u64);
                    let vals = (0..4)
                        .map(|j| {
                            packed(
                                enc.as_ref(),
                                1_000 + 3_000 * j,
                                seed * 64 + i as u64 * 8 + j as u64,
                            )
                        })
                        .collect();
                    (dec, vals)
                })
                .collect(),
        );
        let bad = Arc::new(AtomicU64::new(0));
        let go = Arc::new(Barrier::new(8));
        let hs: Vec<_> = (0..8u64)
            .map(|t| {
                let (pool, dicts, bad, go) = (
                    Arc::clone(&pool),
                    Arc::clone(&dicts),
                    Arc::clone(&bad),
                    Arc::clone(&go),
                );
                std::thread::spawn(move || {
                    let mut r = SimRng::new(seed ^ (t << 32) ^ 0xCC_9001);
                    let mut out = Vec::new();
                    go.wait();
                    for _ in 0..300 {
                        let ti = r.below(dicts.len() as u64) as usize;
                        let (dec, vals) = &dicts[ti];
                        let (raw, stored) = &vals[r.below(vals.len() as u64) as usize];
                        let slot = u16::from(sizes_nonzero(ti));
                        let mut d = pool.checkout(ti as u64, slot, dec);
                        if d.unpack_into(stored, &mut out).is_err()
                            || &out != raw
                            || d.memory_bytes() != DECODER_CONTEXT_BYTES
                            || pool.memory_bytes() != 2 * C
                            || compress::held_by_this_thread() != 1
                        {
                            bad.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        for h in hs {
            h.join()
                .unwrap_or_else(|_| panic!("seed {seed}: a thread panicked"));
        }
        assert_eq!(
            bad.load(Ordering::Relaxed),
            0,
            "seed {seed}: wrong decodes or bytes"
        );
        assert_eq!(pool.memory_bytes(), 2 * C, "seed {seed}");
        assert_eq!(pool.stats().checkouts, 8 * 300, "seed {seed}");
    }
}

/// A dictionary and values packed under it: (raw, stored).
type DictCase = (TableDict, Vec<(Vec<u8>, Vec<u8>)>);

fn sizes_nonzero(i: usize) -> bool {
    i != 0
}

// ───────────────────────────── the engine ─────────────────────────────

fn open_sim(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(verify_util::arc(fs), verify_util::dir(), o)
}

fn with_n(mut o: Options, n: u8) -> Options {
    o.compression.decoder_contexts = n;
    o
}

#[test]
fn decoder_contexts_option_is_1_to_64() {
    assert_eq!(
        Options::default().compression.decoder_contexts,
        DEFAULT_DECODER_CONTEXTS,
        "the default"
    );
    for n in [0u8, 65, 255] {
        let r = open_sim(&SimFs::new(), with_n(Options::legacy_runs(), n));
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "decoder_contexts {n}: want InvalidArgument, got {:?}",
            r.map(|_| ())
        );
    }
    for n in [1u8, 64] {
        let db = open_sim(&SimFs::new(), with_n(Options::legacy_runs(), n))
            .unwrap_or_else(|e| panic!("decoder_contexts {n}: {e}"));
        db.close().unwrap();
    }
}

/// The term is `N × C`, limit and live, from the open, with no table.
/// m5: it comes out of the metadata share, not the background reserve.
#[test]
fn pool_term_is_fixed_and_taken_from_metadata() {
    for n in [1u8, 4, 64] {
        let o = with_n(Options::legacy_runs(), n);
        let db = open_sim(&SimFs::new(), o.clone()).expect("open");
        let u = db.memory_usage();
        let what = format!("N {n}: {u:?}");
        assert_eq!(decoder_pool_bytes(&o), u64::from(n) * C, "{what}");
        assert_eq!(
            (u.decoder_pool.limit, u.decoder_pool.live),
            (u64::from(n) * C, u64::from(n) * C),
            "{what}: decoder pool (limit, live)"
        );
        assert_eq!(
            u.metadata.limit,
            u.budget
                - u.memtables.limit
                - u.block_cache.limit
                - u.background.limit
                - u.decoder_pool.limit,
            "{what}: metadata is the rest after the pool"
        );
        assert_eq!(
            u.background.limit,
            background_reserve(&o),
            "{what}: the background share"
        );
        db.close().unwrap();
    }
    assert_eq!(
        background_reserve(&with_n(Options::legacy_runs(), 1)),
        background_reserve(&with_n(Options::legacy_runs(), 64)),
        "§4.7: the pool is not a background reserve term"
    );
}

/// A budget that fits memtables + cache + background + 16 MiB exactly is
/// refused once the pool is counted; the message names the decoder pool
/// and its size; one pool's worth more opens.
#[test]
fn budget_without_room_for_the_pool_is_refused() {
    for n in [1u8, 64] {
        let mut o = with_n(Options::legacy_runs(), n);
        let bg = background_reserve(&o);
        let mem = (o.memtable_bytes as u64) * (o.max_imms as u64 + 1);
        o.memory_budget = 256 << 20;
        o.block_cache_bytes = o.memory_budget - mem - bg - (16 << 20);
        let what = format!("N {n}, budget {}", o.memory_budget);
        match open_sim(&SimFs::new(), o.clone()) {
            Err(Error::InvalidArgument(m)) => {
                let pool = u64::from(n) * C;
                assert!(
                    m.to_lowercase().contains("decoder pool") && m.contains(&pool.to_string()),
                    "{what}: the refusal names the decoder pool and {pool}: {m:?}"
                );
            }
            r => panic!("{what}: want InvalidArgument, got {:?}", r.map(|_| ())),
        }
        o.block_cache_bytes -= u64::from(n) * C;
        let db = open_sim(&SimFs::new(), o.clone()).unwrap_or_else(|e| panic!("{what}: {e}"));
        let u = db.memory_usage();
        assert_eq!(
            u.metadata.limit,
            16 << 20,
            "{what}: metadata at its floor: {u:?}"
        );
        db.close().unwrap();
    }
}

/// N does not grow with tables or readers: 24 tables and 8 reader threads,
/// the term sampled by every reader.
#[test]
fn pool_term_does_not_grow_with_tables_or_readers() {
    let fs = SimFs::new();
    let o = with_n(opts(ValueLayout::Runs), 2);
    let db = Arc::new(open_sim(&fs, o.clone()).expect("open"));
    for t in 0..24u64 {
        let mut b = WriteBatch::new();
        for i in 0..20 {
            b.put(&key(t * 100 + i), &value(t * 100 + i));
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
    }
    assert!(
        verify_util::sim_tables(&fs).len() >= 24,
        "fixture: 24 tables"
    );
    let want = 2 * C;
    let bad = Arc::new(AtomicU64::new(0));
    let hs: Vec<_> = (0..8u64)
        .map(|t| {
            let (db, bad) = (Arc::clone(&db), Arc::clone(&bad));
            std::thread::spawn(move || {
                let mut r = SimRng::new(t);
                for _ in 0..200 {
                    let i = r.below(24) * 100 + r.below(20);
                    if db.get(&key(i)).ok().flatten() != Some(value(i)) {
                        bad.fetch_add(1, Ordering::Relaxed);
                    }
                    let u = db.memory_usage();
                    if (u.decoder_pool.limit, u.decoder_pool.live) != (want, want) {
                        bad.fetch_add(1 << 32, Ordering::Relaxed);
                    }
                }
            })
        })
        .collect();
    for h in hs {
        h.join().expect("reader");
    }
    let b = bad.load(Ordering::Relaxed);
    assert_eq!(
        (b & 0xFFFF_FFFF, b >> 32),
        (0, 0),
        "(wrong reads, samples where the pool term moved)"
    );
    Arc::into_inner(db).expect("sole owner").close().unwrap();
}

/// The fixture's options with a metadata share small enough that its
/// table loads Full but unpinned (above a quarter of the share), with room
/// for the dictionary: the share's other bytes, plus four times the
/// table's Full charge and the dictionary. Opens the store once to
/// measure, and checks the shape.
fn unpinned(fx: &Fixture) -> Options {
    let n = fx.table.meta.number;
    let dict_len = u64::from(fx.table.footer.codec.dicts[0].len);
    let (other, full) = {
        let db = fx.open_ok();
        db.check_table_cache().expect("load every table");
        let cs = db.table_charges();
        let t = cs
            .iter()
            .find(|c| c.number == n)
            .copied()
            .expect("fixture: the table loaded");
        let tables: u64 = cs.iter().map(|c| c.charge).sum();
        let other = db.memory_usage().metadata.live - tables;
        db.close().expect("close");
        (other, t.wanted)
    };
    let mut o = fx.opts.clone();
    o.metadata_limit = Some(other + 4 * (full + dict_len));
    let db = Db::open(fx.dyn_fs(), verify_util::dir(), o.clone()).expect("open");
    db.check_table_cache().expect("load every table");
    let c = db
        .table_charges()
        .into_iter()
        .find(|c| c.number == n)
        .expect("fixture: the table loaded");
    assert!(
        c.form == gluon_storage::table_cache::TableForm::Full && !c.pinned,
        "fixture: the packed table is not Full and unpinned: {c:?}"
    );
    db.close().expect("close");
    o
}

fn charge_of(db: &Db, n: u64) -> Option<u64> {
    db.table_charges()
        .into_iter()
        .find(|c| c.number == n)
        .map(|c| c.charge)
}

/// §5.3 "The dictionary bytes": charged to the table's metadata on the
/// first read of a packed value under the slot, once; a raw read does not
/// load it; freed when the table is evicted.
#[test]
fn dictionary_is_metadata_charged_at_packed_page_in_and_freed_on_eviction() {
    let fx = packed_store(&Spec::new(Shape::L1, ValueLayout::Runs, true));
    let dict_len = fx.table.footer.codec.dicts[0].len as u64;
    let n = fx.table.meta.number;
    let db = Db::open(fx.dyn_fs(), verify_util::dir(), unpinned(&fx)).expect("open");
    db.empty_table_cache();
    assert_eq!(charge_of(&db, n), None, "fixture: the L1 table unloaded");
    let raw = fx.raw_keys();
    let packed = fx.packed_keys();
    check_get(&db, &raw[0], fx.model[&raw[0]].as_ref(), false, "raw read");
    let c1 = charge_of(&db, n).expect("loaded by the raw read");
    check_get(&db, &raw[1], fx.model[&raw[1]].as_ref(), false, "raw read");
    assert_eq!(
        charge_of(&db, n),
        Some(c1),
        "a raw read loads no dictionary"
    );
    check_get(
        &db,
        &packed[0],
        fx.model[&packed[0]].as_ref(),
        false,
        "packed read",
    );
    let c2 = charge_of(&db, n).expect("still loaded");
    assert!(
        c2 >= c1 + dict_len,
        "the first packed read charges the dictionary ({dict_len} B): {c1} → {c2}"
    );
    check_get(
        &db,
        &packed[1],
        fx.model[&packed[1]].as_ref(),
        false,
        "packed read",
    );
    assert_eq!(charge_of(&db, n), Some(c2), "charged once");
    assert!(db.empty_table_cache() >= 1, "evicted");
    assert_eq!(charge_of(&db, n), None, "released with the table");
    check_get(
        &db,
        &raw[0],
        fx.model[&raw[0]].as_ref(),
        false,
        "raw read again",
    );
    assert_eq!(
        charge_of(&db, n),
        Some(c1),
        "reloaded without the dictionary"
    );
    db.close().unwrap();
}

/// Metadata-share invariant: 8 readers of packed and raw keys and one
/// thread evicting; every read answers the model exactly (since C8, no
/// `Corruption` accepted); at every read the metadata share's live bytes
/// stay within the baseline plus one load of the table with its
/// dictionary plus each reader's scratch (64 KiB stored, 64 KiB decoded:
/// §5.5), so no charge leaks or doubles on the way; after a final eviction
/// they are back to the baseline, and the pool term never moved.
#[test]
fn dictionary_charges_balance_under_8_threads() {
    for seed in seeds(4) {
        let fx = packed_store(&Spec::new(Shape::L1, ValueLayout::Runs, true));
        let db = Arc::new(Db::open(fx.dyn_fs(), verify_util::dir(), unpinned(&fx)).expect("open"));
        // One load with the dictionary: its charge.
        let pk = fx.packed_keys()[0].clone();
        check_get(
            &db,
            &pk,
            fx.model[&pk].as_ref(),
            false,
            "fixture: packed read",
        );
        let full = charge_of(&db, fx.table.meta.number).expect("fixture: loaded");
        db.empty_table_cache();
        assert!(
            db.table_charges().is_empty(),
            "seed {seed}: fixture: the table unloaded"
        );
        let base = db.memory_usage().metadata.live;
        let bound = base + full + 8 * 2 * 65_536;
        let keys: Arc<Vec<Vec<u8>>> = Arc::new(fx.model.keys().cloned().collect());
        let model = Arc::new(fx.model.clone());
        let stop = Arc::new(AtomicBool::new(false));
        let bad = Arc::new(AtomicU64::new(0));
        let pool = decoder_pool_bytes(&fx.opts);
        let evict = {
            let (db, stop) = (Arc::clone(&db), Arc::clone(&stop));
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    n += db.empty_table_cache();
                    std::thread::yield_now();
                }
                n
            })
        };
        let hs: Vec<_> = (0..8u64)
            .map(|t| {
                let (db, keys, model, bad) = (
                    Arc::clone(&db),
                    Arc::clone(&keys),
                    Arc::clone(&model),
                    Arc::clone(&bad),
                );
                std::thread::spawn(move || {
                    let mut r = SimRng::new(seed ^ (t << 40) ^ 0x0CC7);
                    for _ in 0..150 {
                        let k = &keys[r.below(keys.len() as u64) as usize];
                        match db.get(k) {
                            Ok(v) if v.as_ref() == model[k].as_ref() => {}
                            _ => {
                                bad.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        let u = db.memory_usage();
                        if u.decoder_pool.live != pool {
                            bad.fetch_add(1 << 32, Ordering::Relaxed);
                        }
                        if u.metadata.live > bound {
                            bad.fetch_add(1 << 48, Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        for h in hs {
            h.join()
                .unwrap_or_else(|_| panic!("seed {seed}: a reader panicked"));
        }
        stop.store(true, Ordering::Relaxed);
        evict.join().expect("evictor");
        let b = bad.load(Ordering::Relaxed);
        assert_eq!(
            (b & 0xFFFF_FFFF, (b >> 32) & 0xFFFF, b >> 48),
            (0, 0, 0),
            "seed {seed}: (wrong reads, pool term moved, metadata live above {bound} B = base {base}              + one load {full} + 8 readers' scratch)"
        );
        db.empty_table_cache();
        let u = db.memory_usage();
        assert_eq!(
            u.metadata.live, base,
            "seed {seed}: metadata live back to the baseline after eviction: {u:?}"
        );
        Arc::into_inner(db).expect("sole owner").close().unwrap();
    }
}

// ───────────────────────────── never across a read ─────────────────────────────

/// Forwards to a `SimFs`; counts reads made while this thread held a pool
/// context.
#[derive(Debug, Clone)]
struct CheckFs {
    inner: SimFs,
    held_reads: Arc<AtomicU64>,
    reads: Arc<AtomicU64>,
}

#[derive(Debug)]
struct CheckReader {
    inner: Arc<dyn ReadableFile>,
    held_reads: Arc<AtomicU64>,
    reads: Arc<AtomicU64>,
}

impl ReadableFile for CheckReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        if compress::held_by_this_thread() != 0 {
            self.held_reads.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.read_exact_at(offset, buf)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CheckFs {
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
        Ok(Arc::new(CheckReader {
            inner: self.inner.open(path)?,
            held_reads: Arc::clone(&self.held_reads),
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
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

/// §5.3 "held across one decode and never across I/O": no read happens
/// while the reading thread holds a pool context, through `Db::verify`
/// (every packed value decoded: `packed_values` > 0) and packed gets
/// (cold: the table cache emptied first). Slice CE (folded CD review gap
/// 3): and cold forward and reverse scans, `multi_get`, and (C9b) a
/// `compact_all` that decodes every packed input (`Inline` background:
/// on this thread).
#[test]
fn no_context_is_held_across_a_read() {
    for spec in [
        Spec::new(Shape::L1, ValueLayout::Runs, true),
        Spec::new(Shape::L0, ilv4(), true),
    ] {
        let fx = packed_store(&spec);
        let what = fx.what();
        let fs = CheckFs {
            inner: fx.fs.clone(),
            held_reads: Arc::new(AtomicU64::new(0)),
            reads: Arc::new(AtomicU64::new(0)),
        };
        let db = Db::open(Arc::new(fs.clone()), verify_util::dir(), fx.opts.clone())
            .unwrap_or_else(|e| panic!("{what}: open: {e}"));
        let r = db
            .verify()
            .unwrap_or_else(|e| panic!("{what}: verify: {e}"));
        let decoded: u64 = r.table_reports.iter().map(|t| t.packed_values).sum();
        assert_eq!(
            decoded,
            fx.packed().len() as u64,
            "{what}: verify decoded every packed value"
        );
        for k in fx.packed_keys().iter().take(20) {
            db.empty_table_cache();
            check_get(&db, k, fx.model[k].as_ref(), false, &what);
        }
        let live: Vec<(Vec<u8>, Vec<u8>)> = fx
            .model
            .iter()
            .filter_map(|(k, v)| v.clone().map(|v| (k.clone(), v)))
            .collect();
        for rev in [false, true] {
            db.empty_table_cache();
            let mut it = db
                .iter(gluon_storage::IterOptions::default())
                .unwrap_or_else(|e| panic!("{what}: iter: {e}"));
            let mut got = Vec::new();
            if rev {
                it.seek_to_last()
                    .unwrap_or_else(|e| panic!("{what}: seek_to_last: {e}"));
            } else {
                it.seek_to_first()
                    .unwrap_or_else(|e| panic!("{what}: seek_to_first: {e}"));
            }
            while let Some(k) = it.key() {
                got.push((k.to_vec(), it.value().expect("value").to_vec()));
                if rev {
                    it.prev().unwrap_or_else(|e| panic!("{what}: prev: {e}"));
                } else {
                    it.next().unwrap_or_else(|e| panic!("{what}: next: {e}"));
                }
            }
            if rev {
                got.reverse();
            }
            assert!(got == live, "{what}: the scan (reverse {rev})");
        }
        db.empty_table_cache();
        let keys = fx.packed_keys();
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        let got = db
            .multi_get(&refs)
            .unwrap_or_else(|e| panic!("{what}: multi_get: {e}"));
        assert!(
            got.iter().zip(&keys).all(|(g, k)| *g == fx.model[k]),
            "{what}: multi_get"
        );
        db.put(b"zz one more", b"so compact_all writes").unwrap();
        db.compact_all()
            .unwrap_or_else(|e| panic!("{what}: compact_all: {e}"));
        assert!(
            fs.reads.load(Ordering::Relaxed) > 0,
            "{what}: fixture: reads seen"
        );
        assert!(
            fs.reads.load(Ordering::Relaxed) > 0,
            "{what}: fixture: reads seen"
        );
        assert_eq!(
            fs.held_reads.load(Ordering::Relaxed),
            0,
            "{what}: reads made while holding a decoder context"
        );
        db.close().unwrap();
    }
}

// ───────────────────────────── canaries ─────────────────────────────

/// `RUSTFLAGS='--cfg gluon_canary'`: each planted bug fails its named
/// test; with nothing planted the test passes.
#[cfg(gluon_canary)]
mod canaries {
    use gluon_storage::compress::canary as cc;

    #[track_caller]
    fn pool_canary(c: cc::Canary, name: &str, f: fn()) {
        cc::plant(None);
        if let Err(e) = super::no_panic(f) {
            panic!("{name}: must pass with nothing planted, failed: {e}");
        }
        cc::plant(Some(c));
        let got = super::no_panic(f);
        cc::plant(None);
        assert!(
            got.is_err(),
            "canary {c:?}: must fail {name}, but it passed"
        );
    }

    /// Planted on the waiting thread: it gets a new context at once.
    #[test]
    fn pool_grows() {
        if let Err(e) = super::no_panic(|| super::waits_body(|| {})) {
            panic!("pool_checkout_waits_when_every_context_is_out must pass unplanted: {e}");
        }
        let got = super::no_panic(|| super::waits_body(|| cc::plant(Some(cc::Canary::PoolGrows))));
        assert!(
            got.is_err(),
            "canary PoolGrows: must fail pool_checkout_waits_when_every_context_is_out"
        );
    }

    #[test]
    fn pool_keyed_by_dict_id() {
        pool_canary(
            cc::Canary::PoolKeyedByDictId,
            "pool_is_keyed_by_table_and_slot_not_dict_id",
            super::pool_is_keyed_by_table_and_slot_not_dict_id,
        );
    }

    /// Slice CD, CC review minor 3 (fault injection, `RebindPanics`): a
    /// panic inside the rebind of a checkout does not leak the context.
    /// N = 1: a checkout for `(1, 1)` that must rebind panics (planted on
    /// this thread); then a checkout for `(1, 1)` on another thread gets
    /// the one context without waiting (a leaked context would leave it
    /// waiting for ever: seen as `waits` = 1, and that thread is left
    /// blocked) and decodes right (the context is not left bound to a
    /// dictionary it never copied), and so does one for `(2, 1)`.
    #[test]
    fn rebind_panic_does_not_leak_the_context() {
        use std::sync::Arc;

        let pool = Arc::new(super::DecoderPool::new(1).expect("pool"));
        let (enc, dict) = super::dict_of(1_000, 7);
        let (raw, stored) = super::packed(enc.as_ref(), 4_000, 11);
        cc::plant(Some(cc::Canary::RebindPanics));
        let p = super::no_panic(|| {
            let _c = pool.checkout(1, 1, &dict);
        });
        cc::plant(None);
        assert!(p.is_err(), "fixture: the planted rebind panic happened");
        assert_eq!(
            super::compress::held_by_this_thread(),
            0,
            "no context counted as held here"
        );
        for table in [1u64, 2] {
            let h = {
                let (pool, dict, stored, raw) =
                    (Arc::clone(&pool), dict.clone(), stored.clone(), raw.clone());
                std::thread::spawn(move || {
                    let mut c = pool.checkout(table, 1, &dict);
                    let mut out = Vec::new();
                    c.unpack_into(&stored, &mut out).expect("decode");
                    assert!(out == raw, "table {table}: a wrong decode after the panic");
                })
            };
            while !h.is_finished() {
                assert!(
                    pool.stats().waits == 0,
                    "table {table}: the checkout after a rebind panic waits: the context leaked ({:?})",
                    pool.stats()
                );
                std::thread::yield_now();
            }
            h.join()
                .unwrap_or_else(|_| panic!("table {table}: the checkout's thread failed"));
        }
        assert_eq!(
            pool.stats().waits,
            0,
            "no checkout ever waited: {:?}",
            pool.stats()
        );
    }
}
