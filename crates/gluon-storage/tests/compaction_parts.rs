//! `Options::compaction_threads`: one compaction split by key range over
//! several threads (`Background::Threads` on a file system that is not
//! simulated). `src/db/split_tests.rs` has the cases that run part by part.
//!
//! - The parts run at the same time, on threads that are gone when the call
//!   returns, and give the reads of one merge.
//! - An error in one part ends the others and poisons the store.
//! - Memory: at the smallest budget, the working memory of a split merge, on
//!   the heap, stays within what the budget has for it. One thread keeps to
//!   the compaction's reserve.

mod bg_util;
mod mem2_util;

use std::collections::BTreeSet;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex, MutexGuard, PoisonError};
use std::thread;

use bg_util::{Ev, HookFs, Pairs, assert_db_eq, seeds};
use gluon_storage::budget::{last_parts_need, reserve_terms};
use gluon_storage::compress::{Codec, CompressionOptions, ENCODER_CONTEXT_BYTES};
use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng, StdFs};
use gluon_storage::{Db, Error, Options};
use mem2_util::{MIB, Scratch, build_files, heap, is_build, mib};

#[global_allocator]
static ALLOC: heap::Counting = heap::Counting;

/// The heap is the process's: one test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

type Model = bg_util::Model;

fn opts(threads: u8) -> Options {
    let mut o = Options::default();
    o.background = Background::Threads;
    o.memtable_bytes = 4 << 20;
    o.table_bytes = 64 << 10;
    o.compaction_threads = threads;
    o.compaction_split_bytes = 1;
    o.l0_compaction_trigger = 100;
    o.l0_stop_trigger = 100;
    o.reserve_bytes = Some(0);
    o
}

fn open(fs: &Arc<HookFs>, o: Options) -> Db {
    bg_util::open(fs.clone(), o).expect("open")
}

fn key(i: u64) -> Vec<u8> {
    format!("key{i:07}").into_bytes()
}

/// `n` bytes, the first `raw` of them random.
fn value(rng: &mut SimRng, n: usize, raw: usize) -> Vec<u8> {
    let mut v = vec![b'v'; n];
    v[..raw].fill_with(|| rng.below(256) as u8);
    v
}

/// Three overlapping L0 tables.
fn fill(db: &Db, seed: u64) -> Model {
    let mut rng = SimRng::new(seed);
    let mut m = Model::new();
    for _ in 0..3 {
        for _ in 0..1_500 {
            let k = key(rng.below(2_000));
            if rng.chance(1, 8) {
                db.delete(&k).unwrap();
                m.remove(&k);
            } else {
                let n = 100 + rng.below(400) as usize;
                let v = value(&mut rng, n, n / 2);
                db.put(&k, &v).unwrap();
                m.insert(k, v);
            }
        }
        db.flush().unwrap();
    }
    m
}

fn all(db: &Db) -> Pairs {
    db.scan(b"", None, usize::MAX).unwrap()
}

/// The parts' first outputs are created only once four threads stand at one:
/// they run at the same time.
#[test]
fn the_parts_run_at_the_same_time() {
    let _one = serial();
    let fs = HookFs::over(&SimFs::new());
    let db = open(&fs, opts(4));
    let m = fill(&db, 1);
    let threads = Arc::new(Mutex::new(BTreeSet::new()));
    let (all_here, seen) = (Arc::new(Barrier::new(4)), Arc::clone(&threads));
    fs.set_hook(move |ev| {
        if let Ev::Create(p) = ev
            && is_build(p)
        {
            let name = format!("{:?}", thread::current().id());
            if seen.lock().unwrap().insert(name) {
                all_here.wait();
            }
        }
        Ok(())
    });
    db.compact_all().unwrap();
    fs.clear_hook();
    assert_eq!(threads.lock().unwrap().len(), 4);
    assert_db_eq(&db, &m, &[], "after");
    assert!(db.verify().unwrap().is_clean());
    db.close().unwrap();
}

/// The same reads whatever the threads' timing, also with the writes that go
/// on meanwhile, and after a reopen.
#[test]
fn split_compactions_keep_every_read() {
    let _one = serial();
    for seed in seeds("GLUON_PARTS_SEEDS", "GLUON_PARTS_SEED", 8) {
        let fs = HookFs::over(&SimFs::new());
        let mut o = opts([2, 3, 4, 16][seed as usize % 4]);
        o.l0_compaction_trigger = 2;
        if seed % 2 == 0 {
            o.compression = CompressionOptions::off();
        }
        let db = open(&fs, o.clone());
        let mut m = fill(&db, seed);
        let snap = db.snapshot();
        let old = bg_util::pairs(&m);
        thread::scope(|s| {
            let c = s.spawn(|| db.compact_all());
            let mut rng = SimRng::new(seed ^ 99);
            for i in 0..400 {
                let (k, v) = (key(rng.below(2_500)), value(&mut rng, 200, 100));
                db.put(&k, &v).unwrap();
                m.insert(k, v);
                if i % 50 == 0 {
                    assert_eq!(db.scan_at(&snap, b"", None, usize::MAX).unwrap(), old);
                }
            }
            c.join().unwrap().unwrap();
        });
        assert_eq!(db.scan_at(&snap, b"", None, usize::MAX).unwrap(), old);
        drop(snap);
        db.compact_all().unwrap();
        assert_db_eq(&db, &m, &[], "settled");
        db.close().unwrap();
        let db = open(&fs, o);
        assert_db_eq(&db, &m, &[], "reopened");
        assert!(db.verify().unwrap().is_clean());
        db.close().unwrap();
    }
}

/// Split merges of frames, whose parts share one pool of encoders.
#[test]
fn split_merges_of_frames_keep_every_read() {
    let _one = serial();
    for (threads, codec) in [(2, true), (4, true), (16, false)] {
        let scratch = Scratch::new("parts-frames-reads");
        let fs = HookFs::new(Arc::new(StdFs));
        let mut o = opts(threads);
        if !codec {
            o.compression = CompressionOptions::off();
        }
        let db = Db::open(fs.clone(), &scratch.db(), o.clone()).unwrap();
        let m = fill(&db, u64::from(threads));
        let ids = Arc::new(Mutex::new(BTreeSet::new()));
        let seen = Arc::clone(&ids);
        fs.set_hook(move |ev| {
            if let Ev::Create(p) = ev
                && is_build(p)
            {
                let id = format!("{:?}", thread::current().id());
                seen.lock().unwrap().insert(id);
            }
            Ok(())
        });
        db.compact_all().unwrap();
        fs.clear_hook();
        assert!(ids.lock().unwrap().len() > 1, "not split");
        assert_db_eq(&db, &m, &[], "merged");
        db.close().unwrap();
        let db = Db::open(fs, &scratch.db(), o).unwrap();
        assert_db_eq(&db, &m, &[], "reopened");
        db.close().unwrap();
    }
}

/// [`the_parts_fit_the_budget`].
#[test]
fn the_parts_of_a_merge_of_frames_fit_the_budget() {
    let _one = serial();
    let scale = if cfg!(debug_assertions) { 4 } else { 1 };
    for (name, codec, value_len) in [
        ("frames raw", false, 300usize),
        ("frames packed", true, 300),
        ("frames tiny", false, 16),
    ] {
        let mut most = 0;
        for threads in [1u8, 4] {
            let mut o = Options::default();
            if !codec {
                o.compression = CompressionOptions::off();
            }
            o.memtable_bytes = 32 << 20;
            o.table_bytes = (32 << 20) / scale / if codec { 2 } else { 1 };
            o.compaction_split_bytes = (32 << 20) / scale;
            o.l0_compaction_trigger = 100;
            o.l0_stop_trigger = 100;
            o.compaction_threads = threads;
            let keys = 128 * MIB / scale / (value_len as u64 + 32);
            let raw = value_len / if codec { 2 } else { 3 };
            most = fits(name, &o, keys, value_len, raw, 0);
        }
        assert!(most > 1, "{name}: the merge was not split");
    }
}

/// The same with rows that pack well, whose outputs hold the most keys. Packed they
/// are less than the bytes from which a merge is split.
#[test]
fn the_parts_of_a_merge_of_frames_that_pack_well_fit_the_budget() {
    let _one = serial();
    let scale = if cfg!(debug_assertions) { 4 } else { 1 };
    let mut o = Options::default();
    o.memtable_bytes = 32 << 20;
    o.table_bytes = (32 << 20) / scale;
    o.compaction_split_bytes = (64 << 20) / scale;
    o.l0_compaction_trigger = 100;
    o.l0_stop_trigger = 100;
    o.compaction_threads = 4;
    let keys = 160 * MIB / scale / (100 + 16);
    let parts = fits("frames that pack well", &o, keys, 100, 10, 0);
    assert!(parts > 1, "the merge was not split");
}

/// One part's write fails while the others run: they end, the store is
/// poisoned, and the next open has the inputs and none of the outputs.
#[test]
fn an_error_in_one_part_ends_them_all() {
    let _one = serial();
    let fs = HookFs::over(&SimFs::new());
    let db = open(&fs, opts(4));
    let m = fill(&db, 5);
    let before = db.shape().tables.clone();
    // The fourth output created: one of the parts' first.
    let created = Mutex::new(0);
    fs.set_hook(move |ev| {
        if let Ev::Create(p) = ev
            && is_build(p)
        {
            let mut n = created.lock().unwrap();
            *n += 1;
            if *n == 4 {
                return Err(io::Error::other("planted"));
            }
        }
        Ok(())
    });
    let e = db.compact_all().unwrap_err();
    assert!(e.to_string().contains("planted"), "{e}");
    fs.clear_hook();
    assert!(matches!(db.put(b"k", b"v"), Err(Error::Poisoned)));
    assert_eq!(all(&db), bg_util::pairs(&m));
    drop(db);
    let db = open(&fs, opts(4));
    assert_eq!(db.shape().tables, before);
    assert!(build_files(&*fs, bg_util::DIR.as_ref()).is_empty());
    assert_db_eq(&db, &m, &[], "reopened");
    db.compact_all().unwrap();
    assert_db_eq(&db, &m, &[], "compacted");
    db.close().unwrap();
}

/// The default store at the smallest budget, on real files: a merge of L0 of
/// over 100 MiB in tables of 32 MiB. The most the heap grows is
/// within the compaction's reserve and what the merge charged to the metadata
/// share: its outputs, and what the parts borrowed.
#[test]
fn the_parts_fit_the_budget() {
    let _one = serial();
    let mib_scale = if cfg!(debug_assertions) { 4 } else { 1 };
    for (name, codec, value_len) in [
        ("raw", false, 300usize),
        ("packed", true, 300),
        ("tiny", false, 16),
    ] {
        let mut most = 0;
        for threads in [1u8, 4] {
            let mut o = Options::default();
            if !codec {
                o.compression = CompressionOptions::off();
            }
            o.memtable_bytes = 32 << 20;
            o.table_bytes = (32 << 20) / mib_scale;
            if codec {
                // Stored, the data is about half as large.
                o.table_bytes /= 2;
            }
            o.compaction_split_bytes = (32 << 20) / mib_scale;
            o.l0_compaction_trigger = 100;
            o.l0_stop_trigger = 100;
            o.compaction_threads = threads;
            let keys = 128 * MIB / mib_scale / (value_len as u64 + 32);
            let raw = value_len / if codec { 2 } else { 3 };
            most = fits(name, &o, keys, value_len, raw, 0);
        }
        assert!(most > 1, "{name}: the merge was not split");
    }
}

/// Loads `keys` keys into L0 with values of `value_len` bytes, `raw` of them
/// random, the first `early` of them merged into L1 at once, and merges all.
/// Checks the heap, and returns the parts.
fn fits(name: &str, o: &Options, keys: u64, value_len: usize, raw: usize, early: u64) -> usize {
    measured(name, o, keys, value_len, raw, early).0
}

/// [`fits`], with the most the heap grew by and the most charged to the metadata share.
fn measured(
    name: &str,
    o: &Options,
    keys: u64,
    value_len: usize,
    raw: usize,
    early: u64,
) -> (usize, u64, u64) {
    let mut o = o.clone();
    o.reserve_bytes = Some(0);
    let threads = o.compaction_threads;
    let scratch = Scratch::new(&format!("parts-{name}-{threads}"));
    let fs = HookFs::new(Arc::new(StdFs));
    let db = Db::open(fs.clone(), &scratch.db(), o.clone()).unwrap();
    let mut rng = SimRng::new(3);
    for i in 0..keys {
        if early > 0 && i == early {
            db.compact().unwrap();
        }
        // Every key once, in an order that spreads each table.
        let k = format!("{:016}", i * 7_919 % keys);
        let v = value(&mut rng, value_len, raw);
        db.put(k.as_bytes(), &v).unwrap();
    }
    db.flush().unwrap();
    db.close().unwrap();
    // Opened again: `base` must not count the load's last memtable,
    // which the merge would free while it runs.
    let db = Arc::new(Db::open(fs.clone(), &scratch.db(), o.clone()).unwrap());
    let names = Arc::new(Mutex::new(BTreeSet::new()));
    let seen = Arc::clone(&names);
    // The most charged to the metadata share while the merge runs: the
    // tables, and what the parts borrow.
    let charged = Arc::new(AtomicU64::new(0));
    let (store, most_charged) = (Arc::clone(&db), Arc::clone(&charged));
    fs.set_hook(move |ev| {
        if let Ev::Create(p) = ev
            && is_build(p)
        {
            let id = format!("{:?}", thread::current().id());
            seen.lock().unwrap().insert(id);
        }
        if matches!(ev, Ev::Append { .. }) {
            let live = store.memory_usage().metadata.live;
            most_charged.fetch_max(live, Ordering::Relaxed);
        }
        Ok(())
    });
    let base = heap::live();
    let meta = db.memory_usage().metadata.live;
    heap::reset_peak();
    db.compact_all().unwrap();
    let peak = (heap::peak() - base) as u64;
    fs.clear_hook();
    let u = db.memory_usage();
    let term = reserve_terms(&o).1;
    let charged = charged.load(Ordering::Relaxed).saturating_sub(meta);
    let parts = names.lock().unwrap().len();
    println!(
        "{name}, {threads} threads: {parts} parts, heap {:.1} MiB, reserve {:.1} MiB, \
         metadata and loan {:.1} MiB",
        mib(peak),
        mib(term),
        mib(charged)
    );
    assert_eq!(u.background.live, 0);
    assert!(!u.over);
    assert!(u.metadata.live <= meta + MIB, "the loan was given back");
    assert!(
        peak <= term + charged,
        "{name}, {threads} threads: {peak} B on the heap, {term} B of reserve, \
         {charged} B charged to the metadata share"
    );
    assert!(threads == 0 || parts <= usize::from(threads));
    Arc::into_inner(db).unwrap().close().unwrap();
    (parts, peak, charged)
}

/// At the default budget, the heap of a merge in two parts stays within what the parts
/// were counted to need, what the merge charged to the metadata share, and the contexts
/// of the encode threads, which the flush's reserve has. Small rows, and values that go
/// through in steps.
#[test]
fn two_parts_hold_no_more_than_their_count() {
    let _one = serial();
    let scale: u64 = if cfg!(debug_assertions) { 4 } else { 1 };
    let mut o = Options::default();
    // The shares are those of the defaults, only the tables and the load are smaller.
    let load = o.memtable_bytes as u64 * 9 / scale;
    o.table_bytes /= scale;
    o.compaction_split_bytes /= scale;
    o.compaction_threads = 2;
    o.l0_compaction_trigger = 20;
    let contexts = u64::from(o.compression.threads) * ENCODER_CONTEXT_BYTES;
    for (name, len, raw) in [
        ("count, small rows", 300, 60),
        ("count, steps", 300_000, 60_000),
    ] {
        let keys = load / (len as u64 + 32);
        let (parts, peak, charged) = measured(name, &o, keys, len, raw, keys * 7 / 10);
        assert_eq!(parts, 2, "{name}");
        let need = last_parts_need();
        println!("{name}: {:.1} MiB counted", mib(need));
        assert!(
            peak <= need + contexts + charged,
            "{name}: {peak} B on the heap, {need} B counted, {contexts} B of contexts, \
             {charged} B charged to the metadata share"
        );
    }
}

/// With room for it no part waits for another. Four of them, whose small outputs share
/// dictionaries, hold no more than was counted then: each may train, or keep the
/// dictionary of its last output while it gathers the first rows of the next.
#[test]
fn parts_that_do_not_wait_hold_no_more_than_their_count() {
    let _one = serial();
    let mut o = Options::default();
    o.memory_budget = 1 << 30;
    o.memtable_bytes = 32 << 20;
    o.table_bytes = 2 << 20;
    o.compaction_threads = 4;
    o.l0_compaction_trigger = 20;
    let contexts = u64::from(o.compression.threads) * ENCODER_CONTEXT_BYTES;
    for (name, len, raw) in [
        ("no waits, small rows", 300, 60),
        ("no waits, steps", 300_000, 60_000),
    ] {
        let keys = 64 * MIB / (len as u64 + 32);
        let (parts, peak, charged) = measured(name, &o, keys, len, raw, 0);
        assert_eq!(parts, 4, "{name}");
        let need = last_parts_need();
        println!("{name}: {:.1} MiB counted", mib(need));
        assert!(
            peak <= need + contexts + charged,
            "{name}: {peak} B on the heap, {need} B counted, {contexts} B of contexts, \
             {charged} B charged to the metadata share"
        );
    }
}

/// Raw tables merged into packed ones: the outputs hold far more keys than
/// tables of the inputs' size do, and the parts still write full tables.
#[test]
fn raw_inputs_give_full_packed_tables() {
    let _one = serial();
    let mut counts = Vec::new();
    for threads in [1u8, 4] {
        let scratch = Scratch::new(&format!("parts-raw-in-{threads}"));
        let fs = HookFs::new(Arc::new(StdFs));
        let mut o = opts(threads);
        o.table_bytes = 2 << 20;
        // Flushes write raw values, the bottom level packed ones.
        o.compression.bottommost_codec = Some(o.compression.codec);
        o.compression.codec = Codec::None;
        let db = Db::open(fs.clone(), &scratch.db(), o).unwrap();
        let mut rng = SimRng::new(9);
        let mut m = Model::new();
        for i in 0..100_000u64 {
            let (k, v) = (key(i * 7_919 % 100_000), value(&mut rng, 300, 30));
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        let names = Arc::new(Mutex::new(BTreeSet::new()));
        let seen = Arc::clone(&names);
        db.flush().unwrap();
        fs.set_hook(move |ev| {
            if let Ev::Create(p) = ev
                && is_build(p)
            {
                let id = format!("{:?}", thread::current().id());
                seen.lock().unwrap().insert(id);
            }
            Ok(())
        });
        db.compact_all().unwrap();
        fs.clear_hook();
        let parts = names.lock().unwrap().len();
        assert_eq!(parts > 1, threads > 1, "{parts} parts");
        assert_db_eq(&db, &m, &[], "after");
        counts.push((db.shape().tables.iter().sum::<usize>(), parts));
        db.close().unwrap();
    }
    let ((one, _), (split, parts)) = (counts[0], counts[1]);
    println!("{one} tables in one part, {split} in {parts}");
    assert!(
        split < one + parts,
        "{one} tables, then {split} in {parts} parts"
    );
}

/// The default options and budget: a merge of packed tables runs in two parts,
/// and its heap stays within what is charged.
#[test]
fn two_packed_parts_run_in_the_default_budget() {
    let _one = serial();
    let scale: u64 = if cfg!(debug_assertions) { 4 } else { 1 };
    let mut o = Options::default();
    o.memtable_bytes /= scale as usize;
    o.table_bytes /= scale;
    o.compaction_split_bytes /= scale;
    o.l0_compaction_trigger = 20;
    // Of 300 bytes, about 80 stored: over two tables, whose key hashes take
    // more than the prefix buffer. As in a load, most of L0 was merged before.
    let parts = fits("default", &o, 2_000_000 / scale, 300, 60, 1_400_000 / scale);
    assert!(parts >= 2, "{parts} part");
}

#[test]
fn the_option_is_checked() {
    let _one = serial();
    let fs = HookFs::over(&SimFs::new());
    match bg_util::open(fs.clone(), opts(17)) {
        Err(Error::InvalidArgument(m)) => assert!(m.contains("compaction_threads 17"), "{m}"),
        other => panic!("{other:?}"),
    }
    open(&fs, opts(16)).close().unwrap();
}
