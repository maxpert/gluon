//! Slice 025, acceptance 2 (design 04 §4.6, §4.8 "Off means off"): off by
//! default, the options' limits, no stamp store and no hook with the
//! cache off, a stamp per written key with it on (even when empty), and
//! the bytes on disk the same with the cache on as off.
//!
//! The golden hash of those bytes with the cache off is in
//! `entry_cache_baseline.rs`, which builds on `main` without the entry
//! cache API and pins today's bytes. The allocation side of "off means
//! off" is in `entry_cache_alloc.rs`; the existing `get_alloc_*`,
//! `cache_sized_*` and `get_chain_*` tests run with the default options,
//! so with the cache off, and must stay green.

mod entry_cache_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use entry_cache_util::{Ops, batch_of, files, off, on, open, roomy, value, workload};
use gluon_storage::db::Background;
use gluon_storage::entry_cache::{Hook, Point};
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Error, Options};

const MIB: u64 = 1 << 20;

#[test]
fn the_defaults_are_off_and_1024() {
    let o = Options::legacy_runs();
    assert_eq!(o.entry_cache_share, 0, "off by default (§4.6)");
    assert_eq!(o.entry_cache_max_entry_bytes, 1024, "a quarter page (§4.2)");
}

fn open_with(block: u64, share: u8) -> gluon_storage::Result<Db> {
    let mut opts = roomy(off(Background::Inline));
    opts.block_cache_bytes = block;
    opts.entry_cache_share = share;
    open(Arc::new(SimFs::new()), opts)
}

fn invalid(r: gluon_storage::Result<Db>, what: &str) {
    match r {
        Err(Error::InvalidArgument(_)) => {}
        Err(e) => panic!("{what}: {e}, want InvalidArgument"),
        Ok(_) => panic!("{what}: opened, want InvalidArgument"),
    }
}

#[test]
fn the_share_is_at_most_50_percent_and_at_least_4_mib() {
    invalid(open_with(64 * MIB, 51), "51%");
    invalid(open_with(64 * MIB, 100), "100%");
    invalid(open_with(64 * MIB, 255), "255%");
    invalid(open_with(8 * MIB, 49), "49% of 8 MiB is under 4 MiB");
    invalid(open_with(8 * MIB - 1, 50), "50% of just under 8 MiB");
    invalid(open_with(0, 20), "a share of no cache");
    invalid(open_with(4 * MIB, 50), "2 MiB");
    open_with(8 * MIB, 50).expect("exactly 4 MiB");
    open_with(400 * MIB, 1).expect("1% of 400 MiB is 4 MiB");
    open_with(80 * MIB, 20).expect("the worked example");
    open_with(0, 0).expect("both off");
    open_with(1, 0).expect("the cache off ignores the block cache's size");
}

/// Counts every hook call.
fn counting_hook() -> (Hook, Arc<AtomicU64>, Arc<AtomicU64>) {
    let stamped = Arc::new(AtomicU64::new(0));
    let all = Arc::new(AtomicU64::new(0));
    let (s, a) = (Arc::clone(&stamped), Arc::clone(&all));
    let hook: Hook = Arc::new(move |p: Point| {
        a.fetch_add(1, Ordering::SeqCst);
        if p == Point::WriteStamped {
            s.fetch_add(1, Ordering::SeqCst);
        }
    });
    (hook, stamped, all)
}

#[test]
fn off_has_no_cache_no_stamp_and_no_hook() {
    let fs = SimFs::new();
    let db = open(Arc::new(fs), off(Background::Inline)).unwrap();
    let (hook, _, all) = counting_hook();
    db.set_entry_cache_hook(Some(hook));
    assert!(db.entry_cache_stats().is_none(), "off: no cache at all");
    for i in 0..300u32 {
        let k = format!("k{:03}", i % 40);
        db.put(k.as_bytes(), &value(&k, 30)).unwrap();
        if i % 3 == 0 {
            db.delete(k.as_bytes()).unwrap();
        }
        let _ = db.get(k.as_bytes()).unwrap();
        let _ = db.get(b"absent").unwrap();
    }
    db.flush().unwrap();
    db.compact().unwrap();
    for i in 0..40u32 {
        let _ = db.get(format!("k{i:03}").as_bytes()).unwrap();
    }
    assert_eq!(
        all.load(Ordering::SeqCst),
        0,
        "the hook ran with the cache off"
    );
    assert!(db.entry_cache_peek(b"k001").is_none());
    assert!(db.entry_cache_stats().is_none());
}

#[test]
fn on_every_written_key_is_stamped_even_with_the_cache_empty() {
    let fs = SimFs::new();
    let db = open(Arc::new(fs), on(Background::Inline)).unwrap();
    let (hook, stamped, _) = counting_hook();
    db.set_entry_cache_hook(Some(hook));
    let s0 = db.entry_cache_stats().unwrap();
    assert_eq!((s0.entries, s0.stamp_stores), (0, 0));
    db.put(b"a", b"1").unwrap();
    db.delete(b"b").unwrap();
    let ops: Ops = vec![
        (b"c".to_vec(), Some(b"3".to_vec())),
        (b"d".to_vec(), None),
        (b"c".to_vec(), Some(b"33".to_vec())),
    ];
    db.write(&batch_of(&ops), false).unwrap();
    let s1 = db.entry_cache_stats().unwrap();
    assert_eq!(s1.entries, 0, "no read filled anything");
    assert_eq!(
        s1.stamp_stores, 5,
        "one store per written key, cache empty (§4.4 step 1)"
    );
    assert_eq!(
        stamped.load(Ordering::SeqCst),
        3,
        "one WriteStamped per batch"
    );
    assert_eq!(s1.kills, 0);
}

// ---------------------------------------------------------------------------
// Bytes on disk

#[test]
fn bytes_on_disk_are_the_same_with_the_cache_on_as_off() {
    let mut opts_off = off(Background::Inline);
    opts_off.block_cache_bytes = 8 * MIB;
    let mut opts_on = opts_off.clone();
    opts_on.entry_cache_share = 50;
    let a = files(&workload(opts_off));
    let b = files(&workload(opts_on));
    let names = |f: &[(String, Vec<u8>)]| f.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
    assert_eq!(names(&a), names(&b), "the same files");
    for ((p, x), (_, y)) in a.iter().zip(&b) {
        assert!(x == y, "{p}: bytes differ with the entry cache on");
    }
}
