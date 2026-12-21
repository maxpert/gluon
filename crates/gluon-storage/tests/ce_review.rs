//! Slice CE, review of `5fee6f2..e0e9a1e`: regression tests on real files
//! (`ce_util::DetFs`, so encode workers run) for the encode-ahead window.
//!
//! - **Finding 1:** a value above 65,536 B behind a run of compressible
//!   1-2 KiB values (the window holds entries when it comes) is committed
//!   without a copy into the window; the bytes under `Threads` equal those
//!   of `Inline` (the job thread), with and without dictionaries. (The
//!   window's own bound is checked by the unit test
//!   `compaction::pack::tests::a_large_value_behind_the_window_is_not_copied_into_it`.)
//! - **Finding 4:** the cut (`Packer::reaches`) drains the window before it
//!   compares the exact stored size: a `compact_all` into outputs of a
//!   small `table_bytes`, cut several times, writes the same files under
//!   `Threads` at 2 and 4 encode workers as under `Inline`. In
//!   no-dictionary mode, where no prefix is buffered and every cut is
//!   taken on the window path.
//!
//! The worker count is process-wide: the tests here run one at a time.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ce_review`.

mod audit_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gluon_storage::budget::{background_reserve, decoder_pool_bytes};
use gluon_storage::compress::WriteMode;
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{Fs, SimRng};
use gluon_storage::{Db, Options};

use ce_util::*;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

/// The budget that holds the options' memtables, block cache, decoder
/// pool and minimum metadata share, and `background` (`ce_options`).
fn need(o: &Options, background: u64) -> u64 {
    (o.memtable_bytes as u64) * (o.max_imms as u64 + 1)
        + o.block_cache_bytes
        + background
        + decoder_pool_bytes(o)
        + gluon_storage::budget::MIN_METADATA_BYTES
}

fn base(mode: Background, threads: u8, table_bytes: u64, dictionaries: bool) -> Options {
    let mut o = on(ValueLayout::Runs);
    o.background = mode;
    o.compression.threads = threads;
    o.table_bytes = table_bytes;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    o.block_cache_bytes = 300 << 20;
    let full = need(&o, background_reserve(&o));
    // One byte under the full reserve: the no-dictionary mode (§4.7).
    o.memory_budget = if dictionaries { full } else { full - 1 };
    o
}

/// Runs `pairs` (two flushes, then `compact_all`) on real files: the
/// table files' digests, the flushed ones included.
fn run(o: &Options, want: WriteMode, pairs: &[Pairs], what: &str) -> BTreeMap<String, u64> {
    let scratch = Scratch::new(&what.replace(' ', "-"));
    let dir = scratch.0.join("db");
    let fs: Arc<dyn Fs> = Arc::new(DetFs::new());
    let db =
        Db::open(Arc::clone(&fs), &dir, o.clone()).unwrap_or_else(|e| panic!("{what}: open: {e}"));
    assert_eq!(
        db.compression_mode(),
        want,
        "{what}: fixture: the write mode"
    );
    for p in pairs {
        put_all(&db, p, what);
        db.flush().unwrap_or_else(|e| panic!("{what}: flush: {e}"));
    }
    let before = std_digests(&dir);
    db.compact_all()
        .unwrap_or_else(|e| panic!("{what}: compact_all: {e}"));
    db.close().unwrap_or_else(|e| panic!("{what}: close: {e}"));
    let mut d = std_digests(&dir);
    assert!(
        !before.is_empty() && !d.is_empty(),
        "{what}: tables written"
    );
    for (k, v) in before {
        d.entry(format!("flushed {k}")).or_insert(v);
    }
    d
}

/// The compacted outputs (not the flushed tables) of a digest map.
fn outputs(d: &BTreeMap<String, u64>) -> usize {
    d.keys().filter(|k| !k.starts_with("flushed ")).count()
}

/// Compressible values of 1-2 KiB, keys `from..from + n`, with a value of
/// `big` bytes at every `every`-th key (0: none).
fn values(seed: u64, from: u64, n: u64, big: usize, every: u64) -> Pairs {
    let mut r = SimRng::new(seed);
    (from..from + n)
        .map(|i| {
            let len = if every > 0 && i % every == every - 1 {
                big
            } else {
                1_024 + r.below(1_024) as usize
            };
            (key(i), text(&mut r, len))
        })
        .collect()
}

/// Finding 1: a large value behind the window, under `Threads` and
/// `Inline`, with and without dictionaries: the same files.
#[test]
fn a_large_value_behind_the_window_writes_the_inline_bytes() {
    let _s = serial();
    // 400 small values, then one of 1.5 MiB, three times per flush.
    let pairs = [
        values(0xCE_F101, 0, 1_203, 3 << 19, 401),
        values(0xCE_F102, 600, 1_203, 3 << 19, 401),
    ];
    for dictionaries in [true, false] {
        let want = if dictionaries {
            WriteMode::Dictionaries
        } else {
            WriteMode::NoDictionary
        };
        let what = |m: &str| format!("large dict {dictionaries} {m}");
        let inline = run(
            &base(Background::Inline, 2, 64 << 20, dictionaries),
            want,
            &pairs,
            &what("inline"),
        );
        let threads = run(
            &base(Background::Threads, 2, 64 << 20, dictionaries),
            want,
            &pairs,
            &what("threads"),
        );
        assert_eq!(
            threads, inline,
            "dictionaries {dictionaries}: Threads (2 workers) against Inline"
        );
    }
}

/// Finding 4: cuts on stored bytes do not depend on the thread count.
#[test]
fn cuts_do_not_depend_on_the_thread_count() {
    let _s = serial();
    let table_bytes = 256 << 10;
    let pairs = [
        values(0xCE_F401, 0, 2_000, 0, 0),
        values(0xCE_F402, 1_000, 2_000, 0, 0),
    ];
    let want = WriteMode::NoDictionary;
    let inline = run(
        &base(Background::Inline, 2, table_bytes, false),
        want,
        &pairs,
        "cut inline",
    );
    assert!(
        outputs(&inline) >= 4,
        "fixture: the compaction cut several times: {} outputs",
        outputs(&inline)
    );
    for threads in [2u8, 4] {
        let got = run(
            &base(Background::Threads, threads, table_bytes, false),
            want,
            &pairs,
            &format!("cut threads {threads}"),
        );
        assert_eq!(
            got, inline,
            "Threads with {threads} encode workers against Inline: the same cuts"
        );
    }
}
