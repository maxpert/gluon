//! Slice CE, C9c (design 06 §4.5): managed encode threads.
//!
//! - **Bytes do not depend on the thread count:** the same script (a
//!   flush of 6 MiB with a dictionary, a flush of a table that enters skip
//!   mode, a `compact_all`) under `Background::Threads` on real files
//!   (`ce_util::DetFs`: `StdFs` with deterministic nonces, so table
//!   identities match) writes identical table files at `threads` 1, 2 and
//!   4, and the same files as `Background::Inline` on the job thread.
//! - **Workers are started and joined with the store:** under `Threads`
//!   with compression on, `compress::encode_worker_threads()` rises by
//!   `threads` at open and is back where it was after `close`; under
//!   `Inline` and `Manual`, and on `SimFs` in every mode, no worker
//!   starts (encoding runs on the job thread).
//! - **No codec, no worker** (slice FLIP1): with both codecs `None` a
//!   `Threads` store starts none; with a codec at either level it does.
//! - The encode-ahead window's bound and charge are measured in
//!   `memory_budget_reserve.rs` (`compressed_jobs_with_encode_workers_fit_their_reserve_terms`).
//!
//! The worker count is process-wide: the tests here run one at a time.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ce_threads`.

mod audit_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::compress::{Codec, encode_worker_threads};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options};

use ce_util::*;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

fn script_pairs() -> (Pairs, Pairs) {
    let mut r = SimRng::new(0xCE_7C01);
    let big = (0..3_200u64)
        .map(|i| {
            let n = 1_200 + r.below(1_600) as usize;
            let v = if i % 10 == 4 {
                noise(&mut r, n)
            } else {
                text(&mut r, n)
            };
            ([b"b".as_slice(), &key(i)].concat(), v)
        })
        .collect();
    let mut skip = Vec::new();
    let mut i = 0u64;
    for (n, packable) in [(60, false), (80, true), (60, false), (80, true)] {
        for _ in 0..n {
            let len = 600 + r.below(300) as usize;
            let v = if packable {
                text(&mut r, len)
            } else {
                noise(&mut r, len)
            };
            skip.push((key(i), v));
            i += 1;
        }
    }
    (big, skip)
}

fn script_opts(mode: Background, threads: u8) -> Options {
    let mut o = on(cc_util::ilv4());
    o.inline_value_max = 2_048;
    o.background = mode;
    o.compression.threads = threads;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    o.block_cache_bytes = 1 << 20;
    o
}

/// The script on real files under `mode` and `threads`: the table files'
/// digests, and whether a packed table with a dictionary was written.
fn run(mode: Background, threads: u8) -> (BTreeMap<String, u64>, bool) {
    let what = format!("{mode:?} threads {threads}");
    let scratch = Scratch::new(&format!("threads-{mode:?}-{threads}"));
    let dir = scratch.0.join("db");
    let fs: Arc<dyn Fs> = Arc::new(DetFs::new());
    let db = Db::open(Arc::clone(&fs), &dir, script_opts(mode, threads))
        .unwrap_or_else(|e| panic!("{what}: open: {e}"));
    let (big, skip) = script_pairs();
    put_all(&db, &big, &what);
    db.flush().unwrap_or_else(|e| panic!("{what}: flush: {e}"));
    put_all(&db, &skip, &what);
    db.flush().unwrap_or_else(|e| panic!("{what}: flush: {e}"));
    let before = std_digests(&dir);
    db.compact_all()
        .unwrap_or_else(|e| panic!("{what}: compact_all: {e}"));
    db.close().unwrap_or_else(|e| panic!("{what}: close: {e}"));
    let mut d = std_digests(&dir);
    assert!(
        !before.is_empty() && !d.is_empty(),
        "{what}: fixture: tables written"
    );
    // The flushed tables are gone after compact_all; keep their digests too.
    for (k, v) in before {
        d.entry(format!("flushed {k}")).or_insert(v);
    }
    let packed = has_packed(&dir);
    (d, packed)
}

/// Some table is packed with a dictionary (the script encoded).
fn has_packed(dir: &Path) -> bool {
    let mut any = false;
    for e in std::fs::read_dir(dir).expect("read_dir") {
        let p = e.expect("entry").path();
        if p.extension().is_some_and(|x| x == "gtb") {
            let b = std::fs::read(&p).expect("read");
            let f = &b[b.len() - 4096..];
            any |= f[0xF1] == 0b10 && f[0xF0] == 1;
        }
    }
    any
}

/// §4.5: "threads change only how much work is wasted in skip mode, never
/// the bytes".
#[test]
fn identical_tables_at_1_2_and_4_threads() {
    let _s = serial();
    let (inline, inline_packed) = run(Background::Inline, 2);
    let mut packed = vec![inline_packed];
    for threads in [1u8, 2, 4] {
        let (got, p) = run(Background::Threads, threads);
        assert_eq!(
            got, inline,
            "Threads with {threads} encode threads against Inline (the job thread)"
        );
        packed.push(p);
    }
    assert!(
        packed.iter().all(|&p| p),
        "every run wrote a packed table with a dictionary (Inline, then threads 1, 2, 4): \
         {packed:?}"
    );
}

fn workers_after_open(fs: Arc<dyn Fs>, dir: &Path, mode: Background, threads: u8) -> (usize, Db) {
    let db = Db::open(fs, dir, script_opts(mode, threads)).expect("open");
    (encode_worker_threads(), db)
}

/// §4.5 "Encode threads are managed": started and joined with the store;
/// none in `Inline` and `Manual`, and none on `SimFs`.
#[test]
fn encode_workers_are_started_and_joined_with_the_store() {
    let _s = serial();
    let base = encode_worker_threads();
    let scratch = Scratch::new("workers");
    for threads in [1u8, 3] {
        let dir = scratch.0.join(format!("t{threads}"));
        let (n, db) =
            workers_after_open(Arc::new(DetFs::new()), &dir, Background::Threads, threads);
        assert_eq!(
            n,
            base + usize::from(threads),
            "Threads, {threads} workers, after open"
        );
        db.close().expect("close");
        assert_eq!(
            encode_worker_threads(),
            base,
            "Threads, {threads} workers, after close"
        );
    }
    for mode in [Background::Inline, Background::Manual] {
        let dir = scratch.0.join(format!("{mode:?}"));
        let (n, db) = workers_after_open(Arc::new(DetFs::new()), &dir, mode, 4);
        assert_eq!(n, base, "{mode:?}: encoding runs on the job thread");
        db.close().expect("close");
    }
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let fs = SimFs::new();
        let (n, db) = workers_after_open(verify_util::arc(&fs), verify_util::dir(), mode, 4);
        assert_eq!(n, base, "SimFs {mode:?}: encoding runs on the job thread");
        db.close().expect("close");
    }
    // A store dropped without close joins its workers too.
    let dir = scratch.0.join("dropped");
    let (n, db) = workers_after_open(Arc::new(DetFs::new()), &dir, Background::Threads, 2);
    assert_eq!(n, base + 2, "fixture: two workers");
    drop(db);
    assert_eq!(encode_worker_threads(), base, "after drop");
}

/// Slice FLIP1 (ruling): the workers start only when some table writer may
/// encode: with either codec on, and not with both `None`.
#[test]
fn encode_workers_start_only_with_a_codec_on() {
    let _s = serial();
    let base = encode_worker_threads();
    let scratch = Scratch::new("codec-off");
    let (none, lz) = (Codec::None, Codec::Simdlz);
    for (i, (codec, bottom, want)) in [
        (none, None, 0),
        (none, Some(none), 0),
        (none, Some(lz), 3),
        (lz, Some(none), 3),
    ]
    .into_iter()
    .enumerate()
    {
        let what = format!("codec {codec:?}, bottommost_codec {bottom:?}");
        let mut o = script_opts(Background::Threads, 3);
        o.compression.codec = codec;
        o.compression.bottommost_codec = bottom;
        let dir = scratch.0.join(format!("c{i}"));
        let db =
            Db::open(Arc::new(DetFs::new()), &dir, o).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(encode_worker_threads(), base + want, "{what}: after open");
        db.close().expect("close");
        assert_eq!(encode_worker_threads(), base, "{what}: after close");
    }
}
