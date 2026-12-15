//! Slice 025 (design 04 §4), the entry cache inside the `Db`: what a
//! `get` fills (its read seq and the version it found, §4.2, §4.3), who
//! may fill (§4.5), negative entries for absent keys and tombstones, the
//! writer's kill (§4.4), flush and compaction leaving entries alone
//! (§4.1), a hit reading no table, a failed read filling nothing, the
//! size limit, an empty cache at open (§4.1), and the share carved out of
//! the block cache (§4.6).
//!
//! Every store here runs `Background::Inline` over `SimFs` with 8 MiB of
//! cache at a 50% share (4 MiB of entries), from `entry_cache_util::on`.
//!
//! Slice 051 (§4.5 amendment, B2): an absent key's first miss records only
//! its ghost fingerprint; its second miss fills the absent entry (into
//! M). The tests that need an absent entry miss twice.

mod bg_util;
mod entry_cache_util;

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bg_util::{Ev, HookFs, is_table};
use entry_cache_util::{Ops, batch_of, on, open, roomy, value, visible};
use gluon_storage::db::Background;
use gluon_storage::entry_cache::{Ring, State};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::MAX_KEY_LEN;
use gluon_storage::{Db, Options};

const MIB: u64 = 1 << 20;

fn db_on() -> Db {
    open(Arc::new(SimFs::new()), on(Background::Inline)).unwrap()
}

fn fills(db: &Db) -> u64 {
    db.entry_cache_stats().expect("cache on").fills
}

// ---------------------------------------------------------------------------
// What a get fills

#[test]
fn a_get_fills_its_read_seq_and_the_version_it_found() {
    let db = db_on();
    let p = db.put(b"k", b"v").unwrap();
    let q = db.put(b"other", b"o").unwrap();
    assert!(db.entry_cache_peek(b"k").is_none(), "a write fills nothing");
    assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
    let e = db
        .entry_cache_peek(b"k")
        .expect("a get at the latest seq fills");
    assert_eq!(e.state, State::Live);
    assert_eq!(e.value.as_deref(), Some(&b"v"[..]));
    assert_eq!(e.as_of, q, "as_of is the seq the get read at");
    assert_eq!(e.vseq, p, "vseq is the version found");
    assert_eq!((e.ring, e.freq), (Ring::S, 0));
    assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
    assert_eq!(
        db.entry_cache_peek(b"k").unwrap().freq,
        1,
        "the second get hit"
    );
    assert_eq!(fills(&db), 1, "a hit fills nothing");
}

#[test]
fn a_get_from_a_table_fills_the_tables_version() {
    let db = db_on();
    let p = db.put(b"k", b"in-a-table").unwrap();
    db.flush().unwrap();
    db.compact().unwrap();
    let q = db.put(b"zz", b"later").unwrap();
    assert_eq!(db.get(b"k").unwrap(), Some(b"in-a-table".to_vec()));
    let e = db.entry_cache_peek(b"k").unwrap();
    assert_eq!((e.as_of, e.vseq), (q, p));
}

#[test]
fn a_get_of_a_key_never_written_fills_an_absent_entry() {
    let db = db_on();
    let q = db.put(b"other", b"o").unwrap();
    assert_eq!(db.get(b"absent").unwrap(), None);
    assert!(
        db.entry_cache_peek(b"absent").is_none(),
        "a first absent miss records only the key's ghost (slice 051, B2)"
    );
    assert_eq!(fills(&db), 0, "a first absent miss fills nothing");
    assert_eq!(db.get(b"absent").unwrap(), None);
    let e = db
        .entry_cache_peek(b"absent")
        .expect("the second miss fills: negative entries are on by default");
    assert_eq!(e.value, None);
    assert_eq!(e.state, State::Live);
    assert_eq!(
        (e.ring, e.freq),
        (Ring::M, 0),
        "a ghost hit fills straight to M"
    );
    // An absent entry made by the engine is valid only from its `as_of`
    // (review L1), so its `vseq` is `as_of`, not 0.
    assert_eq!((e.as_of, e.vseq), (q, q));
    assert_eq!(db.get(b"absent").unwrap(), None);
    assert_eq!(db.entry_cache_peek(b"absent").unwrap().freq, 1);
    assert_eq!(fills(&db), 1);
}

#[test]
fn a_tombstone_fills_an_absent_entry_at_its_seq() {
    let db = db_on();
    db.put(b"k", b"v").unwrap();
    let before = db.snapshot();
    let d = db.delete(b"k").unwrap();
    let after = db.snapshot();
    // Two misses: the second fills the absent entry (slice 051, B2).
    assert_eq!(db.get(b"k").unwrap(), None);
    assert_eq!(db.get(b"k").unwrap(), None);
    let e = db.entry_cache_peek(b"k").unwrap();
    assert_eq!(e.value, None);
    assert_eq!((e.as_of, e.vseq), (d, d));
    // A snapshot older than the tombstone falls through to the old value.
    assert_eq!(db.get_at(&before, b"k").unwrap(), Some(b"v".to_vec()));
    assert_eq!(db.get_at(&after, b"k").unwrap(), None);
    // Flushed and compacted, the same.
    db.flush().unwrap();
    db.compact().unwrap();
    assert_eq!(db.get_at(&before, b"k").unwrap(), Some(b"v".to_vec()));
    assert_eq!(db.get(b"k").unwrap(), None);
    // A write brings the key back.
    db.put(b"k", b"back").unwrap();
    assert_eq!(db.get(b"k").unwrap(), Some(b"back".to_vec()));
}

#[test]
fn an_empty_value_is_cached_as_a_value() {
    let db = db_on();
    db.put(b"empty", b"").unwrap();
    assert_eq!(db.get(b"empty").unwrap(), Some(Vec::new()));
    let e = db.entry_cache_peek(b"empty").unwrap();
    assert_eq!(e.value, Some(Vec::new()));
    assert_eq!(db.get(b"empty").unwrap(), Some(Vec::new()));
}

// ---------------------------------------------------------------------------
// Who may fill (§4.5)

#[test]
fn snapshot_reads_scans_multi_gets_and_background_work_never_fill() {
    let db = db_on();
    for i in 0..300u32 {
        db.put(format!("k{i:03}").as_bytes(), &value("v", 60))
            .unwrap();
    }
    let snap = db.snapshot();
    assert!(db.get_at(&snap, b"k001").unwrap().is_some());
    assert!(db.get_at(&snap, b"absent").unwrap().is_none());
    let _ = db.scan(b"", None, usize::MAX).unwrap();
    let _ = db.scan_at(&snap, b"", None, usize::MAX).unwrap();
    db.flush().unwrap();
    db.compact().unwrap();
    db.compact_all().unwrap();
    assert_eq!(fills(&db), 0, "nothing filled");
    assert_eq!(db.entry_cache_stats().unwrap().entries, 0);
    assert!(db.entry_cache_peek(b"k001").is_none());
    assert!(db.entry_cache_peek(b"absent").is_none());
}

#[test]
fn a_snapshot_read_may_be_served_but_never_fills() {
    let db = db_on();
    db.put(b"k", b"v").unwrap();
    assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
    let before = fills(&db);
    let snap = db.snapshot();
    for _ in 0..3 {
        assert_eq!(db.get_at(&snap, b"k").unwrap(), Some(b"v".to_vec()));
        assert_eq!(db.get_at(&snap, b"nope").unwrap(), None);
    }
    assert_eq!(fills(&db), before);
    assert!(db.entry_cache_peek(b"nope").is_none());
}

// ---------------------------------------------------------------------------
// The kill (§4.4)

#[test]
fn a_write_kills_the_keys_entry_before_it_returns() {
    let db = db_on();
    db.put(b"k", b"v0").unwrap();
    assert_eq!(db.get(b"k").unwrap(), Some(b"v0".to_vec()));
    assert!(db.entry_cache_peek(b"k").is_some());
    db.put(b"k", b"v1").unwrap();
    assert!(db.entry_cache_peek(b"k").is_none(), "killed by the put");
    assert_eq!(db.entry_cache_stats().unwrap().kills, 1);
    assert_eq!(db.get(b"k").unwrap(), Some(b"v1".to_vec()));
    // A delete kills too, and the absent entry after it.
    db.delete(b"k").unwrap();
    assert!(db.entry_cache_peek(b"k").is_none());
    // Two misses fill the absent entry (slice 051, B2).
    assert_eq!(db.get(b"k").unwrap(), None);
    assert_eq!(db.get(b"k").unwrap(), None);
    assert!(db.entry_cache_peek(b"k").is_some());
    db.put(b"k", b"v2").unwrap();
    assert!(
        db.entry_cache_peek(b"k").is_none(),
        "an absent entry is killed too"
    );
    assert_eq!(db.get(b"k").unwrap(), Some(b"v2".to_vec()));
    assert_eq!(db.entry_cache_stats().unwrap().kills, 3);
}

#[test]
fn a_batch_kills_every_key_it_writes_and_no_other() {
    let db = db_on();
    for k in ["a", "b", "c", "d"] {
        db.put(k.as_bytes(), k.as_bytes()).unwrap();
        assert!(db.get(k.as_bytes()).unwrap().is_some());
    }
    assert!(db.get(b"e").unwrap().is_none());
    let ops: Ops = vec![
        (b"a".to_vec(), Some(b"A".to_vec())),
        (b"c".to_vec(), None),
        (b"e".to_vec(), Some(b"E".to_vec())),
        (b"a".to_vec(), Some(b"AA".to_vec())),
    ];
    db.write(&batch_of(&ops), false).unwrap();
    for k in ["a", "c", "e"] {
        assert!(db.entry_cache_peek(k.as_bytes()).is_none(), "{k} killed");
    }
    for k in ["b", "d"] {
        assert!(db.entry_cache_peek(k.as_bytes()).is_some(), "{k} untouched");
    }
    assert_eq!(db.get(b"a").unwrap(), Some(b"AA".to_vec()));
    assert_eq!(db.get(b"c").unwrap(), None);
    assert_eq!(db.get(b"e").unwrap(), Some(b"E".to_vec()));
}

#[test]
fn a_write_to_another_key_leaves_the_entry() {
    let db = db_on();
    db.put(b"k", b"v").unwrap();
    db.get(b"k").unwrap();
    let e = db.entry_cache_peek(b"k").unwrap();
    for i in 0..50u32 {
        db.put(format!("other{i}").as_bytes(), b"x").unwrap();
    }
    assert_eq!(db.entry_cache_peek(b"k"), Some(e));
}

// ---------------------------------------------------------------------------
// Flush, compaction and table deletion do nothing to it (§4.1)

#[test]
fn flush_and_compaction_leave_entries_in_place() {
    let db = db_on();
    for i in 0..400u32 {
        db.put(format!("k{i:03}").as_bytes(), &value(&format!("v{i}"), 90))
            .unwrap();
    }
    db.flush().unwrap();
    db.put(b"k500", b"memtable").unwrap();
    let keys: Vec<Vec<u8>> = ["k001", "k200", "k399", "k500", "absent"]
        .iter()
        .map(|k| k.as_bytes().to_vec())
        .collect();
    for k in &keys {
        db.get(k).unwrap();
    }
    // An absent key's second miss fills it (slice 051, B2).
    db.get(b"absent").unwrap();
    let before: Vec<_> = keys.iter().map(|k| db.entry_cache_peek(k)).collect();
    assert!(before.iter().all(Option::is_some));
    db.flush().unwrap();
    db.compact().unwrap();
    db.compact_all().unwrap();
    let after: Vec<_> = keys.iter().map(|k| db.entry_cache_peek(k)).collect();
    assert_eq!(
        after, before,
        "flush and compaction touched the entry cache"
    );
    assert_eq!(db.get(b"k200").unwrap(), Some(value("v200", 90)));
}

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
fn a_hit_reads_no_table_even_after_compaction_rewrote_it() {
    let (db, _fs, reads) = counted(on(Background::Inline), 2000);
    assert_eq!(db.get(b"k0777").unwrap(), Some(value("v777", 100)));
    // Two misses fill the absent entry (slice 051, B2).
    assert_eq!(db.get(b"absent").unwrap(), None);
    assert_eq!(db.get(b"absent").unwrap(), None);
    assert!(db.entry_cache_peek(b"absent").is_some());
    // New tables: their blocks are in no cache, but the entries are.
    db.put(b"k9999", b"x").unwrap();
    db.flush().unwrap();
    db.compact_all().unwrap();
    let n = reads_of(&reads, || {
        assert_eq!(db.get(b"k0777").unwrap(), Some(value("v777", 100)));
        assert_eq!(db.get(b"absent").unwrap(), None);
    });
    assert_eq!(n, 0, "hits read {n} times");
    // A key that is not cached reads its new table.
    let n = reads_of(&reads, || {
        assert_eq!(db.get(b"k1500").unwrap(), Some(value("v1500", 100)));
    });
    assert!(n > 0, "the control read nothing: the test proves nothing");
}

// The control for the test above, the same get with the cache off
// reading its table, is in `entry_cache_baseline.rs`: it builds on `main`.

#[test]
fn a_failed_read_fills_nothing() {
    let (db, fs, _) = counted(on(Background::Inline), 500);
    let fail = Arc::new(AtomicBool::new(true));
    let f = Arc::clone(&fail);
    fs.set_hook(move |ev: &Ev<'_>| {
        if let Ev::Read { path, .. } = ev
            && is_table(path)
            && f.load(Ordering::SeqCst)
        {
            return Err(io::Error::other("injected read failure"));
        }
        Ok(())
    });
    assert!(db.get(b"k0123").is_err(), "the read failed");
    assert!(
        db.entry_cache_peek(b"k0123").is_none(),
        "an error fills nothing"
    );
    assert_eq!(fills(&db), 0);
    fail.store(false, Ordering::SeqCst);
    assert_eq!(db.get(b"k0123").unwrap(), Some(value("v123", 100)));
    assert!(db.entry_cache_peek(b"k0123").is_some());
}

// ---------------------------------------------------------------------------
// The size limit (§4.2)

#[test]
fn entries_over_the_limit_are_not_cached() {
    let db = db_on();
    // 8-byte keys: 32 + 8 + 984 = 1,024 fits; 985 does not.
    db.put(b"fits0000", &[1; 984]).unwrap();
    db.put(b"over0000", &[1; 985]).unwrap();
    assert_eq!(db.get(b"fits0000").unwrap(), Some(vec![1; 984]));
    assert_eq!(db.get(b"over0000").unwrap(), Some(vec![1; 985]));
    assert!(db.entry_cache_peek(b"fits0000").is_some());
    assert!(db.entry_cache_peek(b"over0000").is_none());
    assert_eq!(db.get(b"over0000").unwrap(), Some(vec![1; 985]));

    let mut small = on(Background::Inline);
    small.entry_cache_max_entry_bytes = 64;
    let db = open(Arc::new(SimFs::new()), small).unwrap();
    db.put(b"fits0000", &[1; 24]).unwrap();
    db.put(b"over0000", &[1; 25]).unwrap();
    db.get(b"fits0000").unwrap();
    db.get(b"over0000").unwrap();
    assert!(db.entry_cache_peek(b"fits0000").is_some());
    assert!(db.entry_cache_peek(b"over0000").is_none());
}

/// Keys at their edges: empty, `00`, `FF` runs, and the longest key the
/// engine accepts (`MAX_KEY_LEN`, 1 KiB since table v2; the v1 port used
/// 65,535 and 65,536 bytes, which a write now refuses). With the limit
/// raised to 1 MiB every entry here fits, so every key is cached.
/// Table v2 value classes (design 04 §1.1, §4.2): a run value under the
/// limit is cached, and a hit on it reads neither page of its group; a
/// value in the large region (over 65,536 bytes) is never cached, even
/// under a limit that would admit its size. Both are read from tables
/// that a compaction rewrote, so no page of theirs is in the page cache.
///
/// Only the table case is pinned for large values: whether a value over
/// 65,536 bytes found in a memtable is cached is not settled by §4.2 (it
/// is not a `LargeValue` until it is flushed); see the slice report.
#[test]
fn run_values_are_cached_and_large_values_never() {
    let mut opts = on(Background::Inline);
    opts.entry_cache_max_entry_bytes = 1 << 20;
    let (db, _fs, reads) = counted(opts, 300);
    let run = value("run", 600);
    let large = value("large", 70_000);
    assert!(
        run.len() > 512,
        "above the default inline cutoff: a run value"
    );
    db.put(b"run-key", &run).unwrap();
    db.put(b"large-key", &large).unwrap();
    db.flush().unwrap();
    db.compact_all().unwrap();
    assert_eq!(db.get(b"run-key").unwrap(), Some(run.clone()));
    assert_eq!(db.get(b"large-key").unwrap(), Some(large.clone()));
    let e = db
        .entry_cache_peek(b"run-key")
        .expect("a run value under the limit is cached");
    assert_eq!(e.value.as_deref(), Some(run.as_slice()));
    assert!(
        db.entry_cache_peek(b"large-key").is_none(),
        "a large value is left to the page cache (§4.2)"
    );
    // Rewrite the tables again: their pages are in no cache.
    db.put(b"zzzz", b"x").unwrap();
    db.flush().unwrap();
    db.compact_all().unwrap();
    let n = reads_of(&reads, || {
        assert_eq!(db.get(b"run-key").unwrap(), Some(run.clone()));
    });
    assert_eq!(n, 0, "a run-value hit read {n} times");
    let n = reads_of(&reads, || {
        assert_eq!(db.get(b"large-key").unwrap(), Some(large.clone()));
    });
    assert!(n > 0, "the large value was served without a read");
    assert!(db.entry_cache_peek(b"large-key").is_none());
}

#[test]
fn edge_keys_read_back_through_the_cache() {
    let mut opts = on(Background::Inline);
    opts.entry_cache_max_entry_bytes = 1 << 20;
    let db = open(Arc::new(SimFs::new()), opts).unwrap();
    let keys: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0xFF],
        vec![0xFF; 8],
        vec![0xFF; 300],
        vec![b'k'; MAX_KEY_LEN - 1],
        vec![0xFF; MAX_KEY_LEN],
    ];
    for (i, k) in keys.iter().enumerate() {
        db.put(k, &value(&format!("v{i}"), i * 10)).unwrap();
    }
    db.flush().unwrap();
    for _round in 0..3 {
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(
                db.get(k).unwrap(),
                Some(value(&format!("v{i}"), i * 10)),
                "key {i}"
            );
        }
    }
    for (i, k) in keys.iter().enumerate() {
        assert!(db.entry_cache_peek(k).is_some(), "key {i} cached");
    }
    db.delete(&[0xFF; 300]).unwrap();
    assert_eq!(db.get(&[0xFF; 300]).unwrap(), None);
    assert_eq!(db.get(&[0xFF; 300]).unwrap(), None);
}

// ---------------------------------------------------------------------------
// Open (§4.1)

#[test]
fn the_cache_starts_empty_at_open_and_replay_touches_it_not() {
    let fs = SimFs::new();
    let opts = on(Background::Inline);
    let db = open(Arc::new(fs.clone()), opts.clone()).unwrap();
    for i in 0..200u32 {
        let k = format!("k{i:03}");
        db.put(k.as_bytes(), k.as_bytes()).unwrap();
        db.get(k.as_bytes()).unwrap();
    }
    assert!(db.entry_cache_stats().unwrap().entries > 0);
    db.close().unwrap();
    let db = open(Arc::new(fs.clone()), opts).unwrap();
    let st = db.entry_cache_stats().unwrap();
    assert_eq!(st.entries, 0, "{st:?}");
    assert_eq!(st.fills, 0, "{st:?}");
    assert_eq!(st.stamp_stores, 0, "replay stamps nothing: {st:?}");
    for i in 0..200u32 {
        let k = format!("k{i:03}");
        assert_eq!(db.get(k.as_bytes()).unwrap(), Some(k.clone().into_bytes()));
        assert_eq!(db.get(k.as_bytes()).unwrap(), Some(k.into_bytes()));
    }
    assert!(
        db.entry_cache_stats().unwrap().entries > 0,
        "enabled once open completes"
    );
}

// ---------------------------------------------------------------------------
// The share is carved out of the block cache (§4.6)

#[test]
fn the_share_is_carved_out_of_the_block_cache() {
    let mut opts = on(Background::Inline);
    opts.block_cache_bytes = 8 * MIB;
    opts.entry_cache_share = 50;
    opts.memtable_bytes = 256 << 10;
    opts.table_bytes = 256 << 10;
    let db = open(Arc::new(SimFs::new()), opts).unwrap();
    // About 7 MiB of data (1,000-byte values: run values at the default
    // inline cutoff of 512), scanned twice: user scans fill the page cache
    // (slice 040), and a full 8 MiB page cache would hold all of it.
    let v = value("x", 1000);
    for i in 0..7000u32 {
        db.put(format!("k{i:05}").as_bytes(), &v).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    for _ in 0..2 {
        assert_eq!(db.scan(b"", None, usize::MAX).unwrap().len(), 7000);
    }
    let usage = db.cache_usage();
    assert!(
        usage <= 4 * MIB,
        "the block cache holds {usage} bytes: it keeps only 8 MiB - 4 MiB"
    );
    assert!(usage > 2 * MIB, "the block cache is used: {usage}");
    let st = db.entry_cache_stats().unwrap();
    assert_eq!(st.share_bytes, 4 * MIB);
    assert!(st.allocated_bytes <= st.share_bytes, "{st:?}");
}

#[test]
fn the_share_is_a_percentage_of_the_block_cache() {
    for (block, share, want) in [
        (20 * MIB, 20u8, 4 * MIB),
        (80 * MIB, 20, 16 * MIB),
        (100 * MIB + 99, 7, (100 * MIB + 99) * 7 / 100),
    ] {
        let mut opts = roomy(on(Background::Inline));
        opts.block_cache_bytes = block;
        opts.entry_cache_share = share;
        let db = open(Arc::new(SimFs::new()), opts).unwrap();
        let st = db.entry_cache_stats().unwrap();
        assert_eq!(st.share_bytes, want, "{block} at {share}%");
        assert!(st.allocated_bytes <= want);
    }
}

#[test]
fn reads_after_writes_see_the_newest_value_across_flushes() {
    // A small end-to-end check with a cache that has entries throughout.
    let db = db_on();
    for round in 0..20u32 {
        for i in 0..50u32 {
            let k = format!("k{i:02}");
            if (i + round) % 7 == 0 {
                db.delete(k.as_bytes()).unwrap();
            } else {
                db.put(k.as_bytes(), &value(&format!("{round}-{i}"), 40))
                    .unwrap();
            }
        }
        for i in 0..50u32 {
            let k = format!("k{i:02}");
            let want = ((i + round) % 7 != 0).then(|| value(&format!("{round}-{i}"), 40));
            assert_eq!(db.get(k.as_bytes()).unwrap(), want, "round {round} {k}");
            assert_eq!(
                db.get(k.as_bytes()).unwrap(),
                want,
                "round {round} {k}, again"
            );
        }
        if round % 5 == 4 {
            db.flush().unwrap();
        }
    }
    assert!(visible(&db) > 0);
    assert!(db.entry_cache_stats().unwrap().kills > 0);
}
