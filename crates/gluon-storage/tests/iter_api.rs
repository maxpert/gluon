//! Slice 048a, acceptance §6.2: **behaviour** of `Db::iter`, fixed cases.
//!
//! - Basics: an empty store; `seek_to_first`; `seek` to a present key,
//!   between keys, before all and past all; `next` through the end; `next`
//!   on an unpositioned, exhausted or failed iterator (`Ok`, invalid);
//!   `key` and `value` are `None` when invalid; a failed positioning call
//!   leaves the iterator invalid and a later `seek` starts afresh; a read
//!   error does not poison; an iterator works on a poisoned store.
//! - Bounds: `seek` below `lower_bound` lands on it; a key equal to
//!   `upper_bound` is excluded; `lower >= upper` is `InvalidArgument`; the
//!   empty key and 1,024-byte keys as bounds.
//! - Visibility: tombstones hidden; delete then rewrite; an iterator at a
//!   snapshot; an iterator created before a put, a delete, a flush,
//!   `compact_all` and a manifest roll returns exactly its creation-time
//!   model; two iterators at different seqs interleave on one thread.
//! - Values: inline, run (`C` = 0) and large (64 KiB + 1 and 1 MiB) values
//!   are returned whole, from the memtable and from tables.
//! - Types: `DbIter: Send` (compile time); an iterator moved to another
//!   thread mid-walk continues.
//!
//! Before the slice every case fails at `Db::iter` (the red stub's error).
//!
//! Not tested here: the gate's op count (one user op per seek-family call,
//! none per `next`, Decision 7): `IoStats::user_ops` is batched per thread
//! and reaches the controller at its next sample, and is not counted in
//! static mode, so no exact count is observable from a test.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test iter_api`.

mod bg_util;
mod iter_util;

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimOp};
use gluon_storage::{Db, DbIter, Error, IterOptions, Options, WriteBatch};

use iter_util::named;
use iter_util::*;

const _: () = {
    const fn send<T: Send>() {}
    send::<DbIter<'static>>();
};

fn opts() -> Options {
    pin_opts(Background::Inline)
}

fn store() -> (SimFs, Db) {
    let sim = SimFs::new();
    let db = open_on(Arc::new(sim.clone()), &opts(), "store");
    (sim, db)
}

fn p(k: &[u8], v: &[u8]) -> (Vec<u8>, Vec<u8>) {
    (k.to_vec(), v.to_vec())
}

#[track_caller]
fn at(it: &DbIter<'_>, k: &[u8], v: &[u8], ctx: &str) {
    assert!(it.valid(), "{ctx}: invalid, want {}", show(k));
    assert_eq!(it.key(), Some(k), "{ctx}: key");
    assert_eq!(it.value(), Some(v), "{ctx}: value");
}

#[track_caller]
fn invalid(it: &DbIter<'_>, ctx: &str) {
    assert!(!it.valid(), "{ctx}: valid at {:?}", it.key().map(show));
    assert_eq!(it.key(), None, "{ctx}: key of an invalid iterator");
    assert_eq!(it.value(), None, "{ctx}: value of an invalid iterator");
}

// ---------------------------------------------------------------------------
// Basics

#[test]
fn an_empty_store() {
    let (_sim, db) = store();
    let mut it = db.iter(IterOptions::default()).unwrap();
    invalid(&it, "unpositioned");
    it.next().unwrap();
    invalid(&it, "next on an unpositioned iterator");
    it.seek_to_first().unwrap();
    invalid(&it, "seek_to_first");
    it.seek(b"x").unwrap();
    invalid(&it, "seek");
    it.seek(b"").unwrap();
    invalid(&it, "seek to the empty key");
    it.next().unwrap();
    invalid(&it, "next");
    drop(it);
    db.close().unwrap();
}

/// Every positioning case over keys b, d, f, in the memtable, in L0 and in
/// L1.
#[test]
fn seek_and_next() {
    let (_sim, db) = store();
    for k in [&b"b"[..], b"d", b"f"] {
        db.put(k, &[k, b"-v"].concat()).unwrap();
    }
    for stage in ["memtable", "L0", "L1"] {
        match stage {
            "L0" => db.flush().unwrap(),
            "L1" => db.compact_all().unwrap(),
            _ => {}
        }
        let mut it = db.iter(IterOptions::default()).unwrap();
        invalid(&it, stage);
        it.next().unwrap();
        invalid(&it, &format!("{stage}: next on an unpositioned iterator"));
        it.seek_to_first().unwrap();
        at(&it, b"b", b"b-v", &format!("{stage}: seek_to_first"));
        it.seek(b"d").unwrap();
        at(
            &it,
            b"d",
            b"d-v",
            &format!("{stage}: seek to a present key"),
        );
        it.seek(b"c").unwrap();
        at(&it, b"d", b"d-v", &format!("{stage}: seek between keys"));
        it.seek(b"").unwrap();
        at(&it, b"b", b"b-v", &format!("{stage}: seek before all"));
        it.seek(b"a\xff\xff").unwrap();
        at(
            &it,
            b"b",
            b"b-v",
            &format!("{stage}: seek to a key with FF bytes"),
        );
        it.seek(b"g").unwrap();
        invalid(&it, &format!("{stage}: seek past all"));
        it.next().unwrap();
        invalid(&it, &format!("{stage}: next past all"));
        it.seek(b"e").unwrap();
        at(&it, b"f", b"f-v", stage);
        it.next().unwrap();
        invalid(&it, &format!("{stage}: next through the end"));
        it.next().unwrap();
        invalid(&it, &format!("{stage}: next on an exhausted iterator"));
        let got = walk_all(&mut it).unwrap();
        assert_eq!(
            got,
            vec![p(b"b", b"b-v"), p(b"d", b"d-v"), p(b"f", b"f-v")],
            "{stage}: a walk after exhaustion starts afresh"
        );
    }
    db.close().unwrap();
}

/// A failed positioning call: the error, then invalid; `next` is `Ok` and
/// invalid; a later `seek` starts afresh and succeeds after a transient
/// `Io`; the read error does not poison the store.
#[test]
fn a_failed_iterator() {
    let sim = SimFs::new();
    let fail = Arc::new(AtomicBool::new(false));
    let f = Arc::clone(&fail);
    let (hook, _log) = logged(&sim, move |op| match op {
        Op::Read(p, ..) if number_of(p).is_some() && f.swap(false, Ordering::SeqCst) => {
            Err(io::Error::other("injected read failure"))
        }
        _ => Ok(()),
    });
    let db = open_on(hook.clone(), &opts(), "failed iterator");
    let mut m = Model::new();
    for i in 0..300 {
        let k = format!("key{i:04}").into_bytes();
        let v = value(&format!("v{i}"), 100);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    for how in ["seek_to_first", "seek"] {
        let mut it = db.iter(IterOptions::default()).unwrap();
        fail.store(true, Ordering::SeqCst);
        let r = match how {
            "seek_to_first" => it.seek_to_first(),
            _ => it.seek(b"key0100"),
        };
        assert!(
            !fail.load(Ordering::SeqCst),
            "{how}: test bug: the positioning call read no table page"
        );
        assert!(matches!(r, Err(Error::Io(_))), "{how}: got {r:?}, want Io");
        invalid(&it, &format!("{how}: after the error"));
        it.next().unwrap();
        invalid(&it, &format!("{how}: next on a failed iterator"));
        it.seek(b"key0100").unwrap();
        at(
            &it,
            b"key0100",
            &m[&b"key0100"[..]],
            &format!("{how}: a later seek"),
        );
        let got = walk_all(&mut it).unwrap();
        assert_pairs(&got, &pairs(&m), &format!("{how}: a walk after the error"));
    }
    db.put(b"after", b"x")
        .expect("a read error does not poison the store");
    db.close().unwrap();
}

/// An iterator keeps working on a poisoned store, as `scan` does; one
/// created after the poison too.
#[test]
fn an_iterator_on_a_poisoned_store() {
    let (sim, db) = store();
    let mut m = Model::new();
    for i in 0..50 {
        let k = format!("key{i:04}").into_bytes();
        db.put(&k, b"v").unwrap();
        m.insert(k, b"v".to_vec());
    }
    db.flush().unwrap();
    let mut before = db.iter(IterOptions::default()).unwrap();
    before.seek(b"key0010").unwrap();
    sim.fail_next(SimOp::Sync, is_wal, io::ErrorKind::Other, 1);
    let mut b = WriteBatch::new();
    b.put(b"zz", b"poison");
    assert!(db.write(&b, true).is_err(), "fixture: the WAL sync failed");
    assert!(matches!(db.put(b"zz", b"x"), Err(Error::Poisoned)));
    let got = rest(&mut before).unwrap();
    assert_pairs(
        &got,
        &pairs(
            &m.range(b"key0010".to_vec()..)
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<Model>(),
        ),
        "an iterator from before the poison",
    );
    let got = walk(&db, IterOptions::default()).unwrap();
    let got: Pairs = got.into_iter().filter(|(k, _)| k != b"zz").collect();
    assert_pairs(&got, &pairs(&m), "an iterator created after the poison");
}

// ---------------------------------------------------------------------------
// Bounds

#[test]
fn bounds() {
    let (_sim, db) = store();
    for k in [&b""[..], b"a", b"b", b"c", b"d", b"e"] {
        db.put(k, &[b"v-", k].concat()).unwrap();
    }
    for stage in ["memtable", "L0"] {
        if stage == "L0" {
            db.flush().unwrap();
        }
        let o = IterOptions::default().lower_bound(b"b").upper_bound(b"d");
        let mut it = db.iter(o).unwrap();
        it.seek(b"a").unwrap();
        at(
            &it,
            b"b",
            b"v-b",
            &format!("{stage}: seek below lower_bound"),
        );
        it.seek(b"").unwrap();
        at(
            &it,
            b"b",
            b"v-b",
            &format!("{stage}: seek to the empty key"),
        );
        it.seek_to_first().unwrap();
        at(&it, b"b", b"v-b", &format!("{stage}: seek_to_first"));
        it.next().unwrap();
        at(&it, b"c", b"v-c", stage);
        it.next().unwrap();
        invalid(
            &it,
            &format!("{stage}: the key equal to upper_bound is excluded"),
        );
        it.seek(b"d").unwrap();
        invalid(&it, &format!("{stage}: seek to upper_bound"));
        it.seek(b"zz").unwrap();
        invalid(&it, &format!("{stage}: seek past upper_bound"));
        drop(it);
        // The empty key as a bound.
        let got = walk(&db, IterOptions::default().lower_bound(b"")).unwrap();
        assert_eq!(
            got.len(),
            6,
            "{stage}: lower bound \"\" holds the empty key"
        );
        assert_eq!(got[0], p(b"", b"v-"), "{stage}");
        let got = walk(&db, IterOptions::default().upper_bound(b"")).unwrap();
        assert!(
            got.is_empty(),
            "{stage}: upper bound \"\" excludes everything"
        );
        let got = walk(&db, IterOptions::default().upper_bound(b"\x00")).unwrap();
        assert_eq!(got, vec![p(b"", b"v-")], "{stage}: upper bound \\x00");
    }
    named::upper_bound_is_exclusive();
    db.close().unwrap();
}

#[test]
fn lower_bound_at_or_above_upper_bound_is_invalid_argument() {
    let (_sim, db) = store();
    db.put(b"a", b"1").unwrap();
    for (lo, hi) in [
        (&b"b"[..], &b"b"[..]),
        (b"c", b"b"),
        (b"", b""),
        (b"\xff", b"\x00"),
    ] {
        match db.iter(IterOptions::default().lower_bound(lo).upper_bound(hi)) {
            Err(Error::InvalidArgument(_)) => {}
            Err(e) => panic!(
                "lower {} upper {}: {e}, want InvalidArgument",
                show(lo),
                show(hi)
            ),
            Ok(_) => panic!(
                "lower {} upper {}: Ok, want InvalidArgument",
                show(lo),
                show(hi)
            ),
        }
    }
    db.close().unwrap();
}

/// 1,024-byte keys as keys and as bounds, ties on the first 1,023 bytes,
/// `FF` runs.
#[test]
fn long_keys_as_bounds() {
    let (_sim, db) = store();
    let key = |last: u8| {
        let mut k = vec![0xFF; 1024];
        k[1023] = last;
        k
    };
    for last in [0x00, 0x10, 0x20, 0xFF] {
        db.put(&key(last), &[last]).unwrap();
    }
    for stage in ["memtable", "L0", "L1"] {
        match stage {
            "L0" => db.flush().unwrap(),
            "L1" => db.compact_all().unwrap(),
            _ => {}
        }
        let (lo, hi) = (key(0x10), key(0xFF));
        let got = walk(
            &db,
            IterOptions::default().lower_bound(&lo).upper_bound(&hi),
        )
        .unwrap();
        assert_eq!(
            got,
            vec![p(&key(0x10), &[0x10]), p(&key(0x20), &[0x20])],
            "{stage}: [FF..10, FF..FF)"
        );
        let mut it = db.iter(IterOptions::default().lower_bound(&lo)).unwrap();
        it.seek(&key(0x11)).unwrap();
        at(
            &it,
            &key(0x20),
            &[0x20],
            &format!("{stage}: seek between long keys"),
        );
        it.next().unwrap();
        at(&it, &key(0xFF), &[0xFF], stage);
        it.next().unwrap();
        invalid(&it, stage);
    }
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Visibility

#[test]
fn tombstones_are_hidden() {
    named::tombstones_are_hidden();
}

#[test]
fn snapshot_iterator_sees_old_values() {
    named::snapshot_iterator_sees_old_values();
}

/// An iterator created before a put, a delete, a flush, `compact_all` and
/// a manifest roll returns exactly its creation-time model, and so does a
/// walk started after each of them.
#[test]
fn results_never_change_while_it_lives() {
    let sim = SimFs::new();
    let mut o = opts();
    o.max_manifest_bytes = 64 << 10;
    let db = open_on(Arc::new(sim.clone()), &o, "creation-time model");
    let mut m = Model::new();
    for i in 0..200 {
        let k = format!("key{i:04}").into_bytes();
        let v = value(&format!("v{i}"), 1 + i % 700);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
    db.flush().unwrap();
    for i in (0..200).step_by(3) {
        let k = format!("key{i:04}").into_bytes();
        let v = value(&format!("w{i}"), 40);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
    let want = pairs(&m);
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek(b"key0050").unwrap();
    let mut first: Pairs = Vec::new();
    for _ in 0..10 {
        first.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        it.next().unwrap();
    }
    let check = |it: &mut DbIter<'_>, after: &str| {
        let got = walk_all(it).unwrap_or_else(|e| panic!("after {after}: {e}"));
        assert_pairs(&got, &want, &format!("after {after}"));
    };
    db.put(b"key0001", b"changed").unwrap();
    db.put(b"new", b"key").unwrap();
    check(&mut it, "a put");
    db.delete(b"key0002").unwrap();
    check(&mut it, "a delete");
    db.flush().unwrap();
    check(&mut it, "a flush");
    db.compact_all().unwrap();
    check(&mut it, "compact_all");
    let before = manifests(&sim);
    let mut r = 0u32;
    while manifests(&sim) == before {
        let mut k = vec![b'z'; 1000];
        k[996..].copy_from_slice(&r.to_be_bytes());
        db.put(&k, b"roll").unwrap();
        db.flush().unwrap();
        r += 1;
        assert!(r < 400, "fixture: no manifest roll in 400 flushes");
    }
    check(&mut it, "a manifest roll");
    let w = pairs(&m);
    let from = w
        .iter()
        .position(|(k, _)| k.as_slice() >= &b"key0050"[..])
        .unwrap();
    assert_eq!(first, w[from..from + 10].to_vec(), "the first walk");
    drop(it);
    db.close().unwrap();
}

/// Two iterators at different seqs, interleaved on one thread.
#[test]
fn two_iterators_interleave() {
    let (_sim, db) = store();
    for i in 0..20 {
        db.put(format!("k{i:02}").as_bytes(), b"old").unwrap();
    }
    db.flush().unwrap();
    let mut a = db.iter(IterOptions::default()).unwrap();
    for i in (0..20).step_by(2) {
        db.put(format!("k{i:02}").as_bytes(), b"new").unwrap();
    }
    db.delete(b"k05").unwrap();
    let mut b = db.iter(IterOptions::default()).unwrap();
    a.seek_to_first().unwrap();
    b.seek_to_first().unwrap();
    for i in 0..20 {
        let k = format!("k{i:02}").into_bytes();
        at(&a, &k, b"old", &format!("a at k{i:02}"));
        a.next().unwrap();
        if i == 5 {
            continue;
        }
        let v: &[u8] = if i % 2 == 0 { b"new" } else { b"old" };
        at(&b, &k, v, &format!("b at k{i:02}"));
        b.next().unwrap();
    }
    invalid(&a, "a at the end");
    invalid(&b, "b at the end");
    drop((a, b));
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Values

/// Inline (100 B), run (`C` = 0) and large (64 KiB + 1, 1 MiB) values come
/// back whole, from the memtable, L0 and L1.
#[test]
fn values_are_returned_whole() {
    for c in [512u32, 0] {
        let sim = SimFs::new();
        let mut o = opts();
        o.inline_value_max = c;
        o.old_version_inline_max = 0;
        let db = open_on(Arc::new(sim.clone()), &o, "values");
        let mut m = Model::new();
        let lens = [
            0usize,
            1,
            100,
            511,
            512,
            513,
            4095,
            4096,
            4097,
            65_536,
            65_537,
            1 << 20,
        ];
        for (i, &len) in lens.iter().enumerate() {
            let k = format!("v{i:02}-{len}").into_bytes();
            let v: Vec<u8> = (0..len).map(|j| (j * 31 + i) as u8).collect();
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        for stage in ["memtable", "L0", "L1"] {
            match stage {
                "L0" => db.flush().unwrap(),
                "L1" => db.compact_all().unwrap(),
                _ => {}
            }
            let ctx = format!("C = {c}, {stage}");
            let got = walk(&db, IterOptions::default()).unwrap();
            assert_pairs(&got, &pairs(&m), &ctx);
            for (k, v) in &m {
                let mut it = db.iter(IterOptions::default()).unwrap();
                it.seek(k).unwrap();
                at(&it, k, v, &format!("{ctx}: seek {}", show(k)));
            }
        }
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// Types

/// An iterator moved to another thread mid-walk continues there.
#[test]
fn an_iterator_moves_to_another_thread() {
    let (_sim, db) = store();
    let mut m = Model::new();
    for i in 0..500 {
        let k = format!("key{i:04}").into_bytes();
        let v = value(&format!("v{i}"), 64);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
        if i == 250 {
            db.flush().unwrap();
        }
    }
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_first().unwrap();
    let mut got = Pairs::new();
    for _ in 0..100 {
        got.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        it.next().unwrap();
    }
    let rest_of = std::thread::scope(|s| s.spawn(move || rest(&mut it).unwrap()).join().unwrap());
    got.extend(rest_of);
    assert_pairs(&got, &pairs(&m), "a walk split across two threads");
    db.close().unwrap();
}
