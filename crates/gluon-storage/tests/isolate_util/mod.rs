//! Shared support for slice 059b's tests (`tests/isolate_*.rs`,
//! `the design notes`): isolate a corrupt
//! table online.
//!
//! The corrupt tables come from slice 059's fixture and rot
//! (`verify_util`): one flipped bit of one key page, at rest before open
//! (open reads no key page, so open succeeds, as in the POC), or in place
//! under an open store. The named tests the canaries plant bugs under are
//! in [`named`].
//!
//! # Decisions the spec left open (see the slice report)
//!
//! - **"Names the table"** (§4 tests 1 and 2): the error text holds the
//!   table's file number as the file name writes it, 16 lowercase hex
//!   digits (`{n:016x}`, so `{n:016x}.gtb` matches too): what an operator
//!   needs to find the file ([`names_table`]).
//! - **`VerifyReport::bad`** holds names that end with the table's file
//!   name (`{n:016x}.gtb`), a bare name or a path, as `Problem::file`.
//! - **`BadTable::first_seen`** is a stamp of the store's own (no wall
//!   clock in the engine); the tests check only that it does not change
//!   while the table stays bad.
//! - **A flush that brings L0 to its stop trigger** (§2.4: "a flush that
//!   only needs to add an L0 table below the stop trigger succeeds"):
//!   test 2 reaches the stop trigger with a flush, so it requires the flush
//!   that adds the stop trigger's table to succeed; a flush never waits on
//!   L0 today.

#![allow(dead_code)]

pub mod named;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gluon_storage::db::{Background, BadTable};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::page::{Cutoffs, TableContext, parse_key_page};
use gluon_storage::{Db, Error, Options, WriteBatch};

use crate::bg_util::{Ev, HookFs, is_table};
use crate::verify_util::{self, TableInfo, dir, fill, key, val};

/// The hang guard of every test that could block (§4 test 2: a hang must
/// fail, not block). Not a sleep: the passing case never waits for it.
pub const HANG: Duration = Duration::from_secs(60);

// ───────────────────────────── seeds ─────────────────────────────

/// `GLUON_CRASH_SEED` replays one seed; otherwise
/// `0..GLUON_CRASH_SEEDS` (default `default`, at most 20 in this slice's
/// files: Small). Every failure message names its seed.
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_CRASH_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_CRASH_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

// ───────────────────────────── the fixture's data ─────────────────────────────

/// Keys a fixture round after round 0 rewrote (`verify_util::build_store`):
/// their newest version is in L0 or the memtable, not in L1+.
pub fn rewritten(i: u64) -> bool {
    (3_000..3_600).contains(&i) || (4_000..4_400).contains(&i) || (5_000..5_100).contains(&i)
}

/// The fixture's newest value of key `i` (`None`: deleted, or never
/// written), as `verify_util::build_store` writes it.
pub fn fixture_value(i: u64) -> Option<Vec<u8>> {
    let deleted =
        (1_000..1_010).contains(&i) || (3_100..3_120).contains(&i) || (5_050..5_060).contains(&i);
    if deleted || i >= 6_000 {
        return None;
    }
    let round = if (5_000..5_100).contains(&i) {
        3
    } else if (4_000..4_400).contains(&i) {
        2
    } else if (3_000..3_600).contains(&i) {
        1
    } else {
        0
    };
    Some(val(i, round))
}

/// The index `i` of a fixture key (`key(i)` is `key{i:08}-...`).
pub fn key_index(k: &[u8]) -> Option<u64> {
    let digits = k.get(3..11)?;
    if !k.starts_with(b"key") || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

/// The distinct user keys of key page `p` of `t`, parsed from the bytes
/// `t` captured (before any rot).
#[track_caller]
pub fn page_keys(t: &TableInfo, p: u32) -> Vec<Vec<u8>> {
    let f = &t.footer;
    let ctx = TableContext {
        object_id: t.meta.number,
        seed: t.identity().seed(),
        cutoffs: Cutoffs::new(usize::from(f.inline_max), usize::from(f.old_inline_max))
            .unwrap_or_else(|e| panic!("test bug: cutoffs of {}: {e}", t.name)),
        group_pages: f.group_pages,
        large_pages: f.large_pages,
        ilv: false,
        codec: gluon_storage::page::CodecContext::NONE,
    };
    let kp = parse_key_page(&t.page(p), p, &ctx)
        .unwrap_or_else(|e| panic!("test bug: key page {p} of {}: {e}", t.name));
    let mut out: Vec<Vec<u8>> = Vec::new();
    for e in kp.entries() {
        if out.last() != Some(&e.key) {
            out.push(e.key.clone());
        }
    }
    out
}

/// The fixture key indices of key page `p` of `t` whose newest version is
/// in `t` (not rewritten later) and live.
pub fn page_live_indices(t: &TableInfo, p: u32) -> Vec<u64> {
    page_keys(t, p)
        .iter()
        .filter_map(|k| key_index(k))
        .filter(|&i| !rewritten(i) && fixture_value(i).is_some())
        .collect()
}

// ───────────────────────────── options ─────────────────────────────

/// The fixture's options (`verify_util::opts`) with `background`.
pub fn fixture_opts(background: Background) -> Options {
    let mut o = verify_util::opts();
    o.background = background;
    o
}

pub fn open_with(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(verify_util::arc(fs), dir(), o)
}

// ───────────────────────────── errors ─────────────────────────────

pub fn is_corruption(e: &Error) -> bool {
    matches!(e, Error::Corruption(_))
}

/// Whether `msg` names table `number` (see the module docs).
pub fn names_table(msg: &str, number: u64) -> bool {
    msg.contains(&format!("{number:016x}"))
}

// ───────────────────────────── the bad set ─────────────────────────────

pub fn bad_numbers(db: &Db) -> Vec<u64> {
    db.bad_tables().iter().map(|b| b.number).collect()
}

/// The entry of `number` in `db.bad_tables()`, which must be there, at
/// `level`, with a non-empty error text.
#[track_caller]
pub fn assert_bad(db: &Db, number: u64, level: usize, ctx: &str) -> BadTable {
    let bad = db.bad_tables();
    let b = bad
        .iter()
        .find(|b| b.number == number)
        .unwrap_or_else(|| panic!("{ctx}: bad_tables() does not list {number:016x}: {bad:?}"))
        .clone();
    assert_eq!(b.level, level, "{ctx}: the bad table's level; {bad:?}");
    assert!(!b.error.is_empty(), "{ctx}: no error text; {bad:?}");
    assert_eq!(
        bad.iter().filter(|x| x.number == number).count(),
        1,
        "{ctx}: listed twice: {bad:?}"
    );
    b
}

// ───────────────────────────── writes and checks ─────────────────────────────

/// A synced write of `pairs`; `None` deletes.
pub fn write_synced(db: &Db, pairs: &[(Vec<u8>, Option<Vec<u8>>)]) -> gluon_storage::Result<u64> {
    let mut b = WriteBatch::new();
    for (k, v) in pairs {
        match v {
            Some(v) => {
                b.put(k, v);
            }
            None => {
                b.delete(k);
            }
        }
    }
    db.write(&b, true)
}

/// The store is not poisoned: a synced write of a probe key succeeds and
/// reads back.
#[track_caller]
pub fn assert_writable(db: &Db, probe: &[u8], ctx: &str) {
    let v = fill(probe.len() as u64 ^ 0x59B, 64);
    write_synced(db, &[(probe.to_vec(), Some(v.clone()))])
        .unwrap_or_else(|e| panic!("{ctx}: the store is poisoned: a synced write failed: {e}"));
    let got = db
        .get(probe)
        .unwrap_or_else(|e| panic!("{ctx}: get of the probe write: {e}"));
    assert_eq!(got.as_deref(), Some(&v[..]), "{ctx}: the probe write");
}

/// `get(key(i))` returns the fixture's value.
#[track_caller]
pub fn assert_fixture_get(db: &Db, i: u64, ctx: &str) {
    let got = db
        .get(&key(i))
        .unwrap_or_else(|e| panic!("{ctx}: get of fixture key {i}: {e}"));
    assert!(
        got == fixture_value(i),
        "{ctx}: fixture key {i}: got {:?} bytes, want {:?}",
        got.as_ref().map(Vec::len),
        fixture_value(i).as_ref().map(Vec::len)
    );
}

// ───────────────────────────── files ─────────────────────────────

/// The table files (`*.gtb`) in the store directory.
pub fn listed_tables(fs: &dyn Fs) -> BTreeSet<String> {
    fs.list(dir())
        .unwrap_or_default()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .collect()
}

/// The table files the store's manifest names.
pub fn manifest_tables(fs: &SimFs) -> BTreeSet<String> {
    let st = verify_util::state(&verify_util::arc(fs), dir());
    st.levels
        .iter()
        .flatten()
        .map(|m| verify_util::table_name(m.number))
        .collect()
}

/// Every table file in the directory is one the manifest names: no output
/// of a failed job remains.
#[track_caller]
pub fn assert_no_stray_tables(fs: &SimFs, ctx: &str) {
    let listed = listed_tables(fs);
    let named = manifest_tables(fs);
    let stray: Vec<&String> = listed.difference(&named).collect();
    assert!(
        stray.is_empty(),
        "{ctx}: table files no manifest edit names remain (a failed job's outputs): {stray:?}; \
         listed {listed:?}, manifest {named:?}"
    );
}

/// A [`HookFs`] over `sim` that records every table file created while
/// armed.
pub struct Recorder {
    pub fs: Arc<HookFs>,
    pub armed: Arc<std::sync::atomic::AtomicBool>,
    pub created: Arc<Mutex<Vec<PathBuf>>>,
}

impl Recorder {
    pub fn over(sim: &SimFs) -> Recorder {
        let fs = HookFs::over(sim);
        let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let created = Arc::new(Mutex::new(Vec::new()));
        let (a, c) = (Arc::clone(&armed), Arc::clone(&created));
        fs.set_hook(move |ev| {
            if let Ev::Create(p) = ev
                && is_table(p)
                && a.load(std::sync::atomic::Ordering::SeqCst)
            {
                c.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(p.to_path_buf());
            }
            Ok(())
        });
        Recorder { fs, armed, created }
    }

    pub fn arm(&self, on: bool) {
        self.armed.store(on, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn created(&self) -> Vec<PathBuf> {
        self.created
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn open(&self, o: Options) -> gluon_storage::Result<Db> {
        let fs: Arc<dyn Fs> = self.fs.clone();
        Db::open(fs, dir(), o)
    }
}

/// The live WAL chain's names and bytes.
pub fn wal_image(fs: &SimFs) -> BTreeMap<String, Vec<u8>> {
    verify_util::live_segments(&verify_util::arc(fs), dir())
        .into_iter()
        .collect()
}

/// `path`'s file name.
pub fn file_name(p: &Path) -> String {
    p.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_owned()
}

// ───────────────────────────── hang guard ─────────────────────────────

/// Runs `f` on its own thread under the hang guard ([`HANG`]); with the
/// cfg `gluon_canary`, the thread carries the canary planted on the
/// caller's thread (`page::canary`), so a store it opens (and, as the
/// implementation must arrange, that store's worker threads) sees it.
pub fn guarded<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    #[cfg(gluon_canary)]
    let planted = gluon_storage::page::canary::planted();
    crate::bg_util::within(what, HANG, move || {
        #[cfg(gluon_canary)]
        gluon_storage::page::canary::plant(planted);
        f()
    })
}
