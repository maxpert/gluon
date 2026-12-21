//! Slice 051, acceptance 5 and its canary (B1): the default filter
//! density is 11,000 millibits per key (11 bits), up from 10,000.
//!
//! The density is stored per table (`F_FILTER_MILLIBITS`), so this is no
//! format change: tables written before keep theirs, and goldens built
//! with an explicit density are unchanged.
//!
//! - **Unit.** 200K keys' `key_hash`, a filter at the default density
//!   (`Table2Options::default()`, what a flush or a compaction writes
//!   with), 2M absent probes: false positives at most 0.90% (10 bits give
//!   about 1.27%). Its bytes at most the 11-bit size plus the header and
//!   block rounding (`GF1`), and a default table's `GF2` filter pages at
//!   most the 11-bit size rounded up to whole pages.
//! - **Engine.** A store over `SimFs` with a read-counting `Fs`, block
//!   cache and entry cache off, 200K keys compacted into tables, 1M absent
//!   gets between them: table reads per get at most 0.009.
//!
//! Keys are `key{i:013}` (16 bytes): the even `i` are written, the odd
//! ones are the absent probes, so every probe falls inside the tables'
//! key range and is decided by a filter.
//!
//! # Canary (acceptance 8)
//!
//! Built with `RUSTFLAGS='--cfg gluon_canary'` (in a target directory of
//! its own), `entry_cache::Canary::Density10Bits` planted (the default
//! density back at 10,000) must fail both guards, which pass with nothing
//! planted.
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test filter_density
//! ```

mod bg_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bg_util::{Ev, HookFs, is_table};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::{Kind, key_hash};
use gluon_storage::table2::{
    DEFAULT_FILTER_MILLIBITS_PER_KEY, FILTER_SLOTS_PER_PLANE, MemSink, ObjectIdentity,
    Table2Builder, Table2Options,
};
use gluon_storage::testing::{DEFAULT_MILLIBITS_PER_KEY, FilterReader, build_filter};
use gluon_storage::{Db, Options, WriteBatch};

const KEYS: u64 = 200_000;
const PROBES: u64 = 2_000_000;
const ENGINE_PROBES: u64 = 1_000_000;
/// The guard: 0.90% false positives.
const FP_MAX_PER_10K: u64 = 90;
const PAGE: u64 = 4096;
/// Bytes of a `GF1` filter's header.
const GF1_HEADER: u64 = 64;

fn key(i: u64) -> Vec<u8> {
    let k = format!("key{i:013}").into_bytes();
    assert_eq!(k.len(), 16);
    k
}

/// The written keys' hashes: even `i` below `2 × KEYS`.
fn present() -> Vec<u64> {
    (0..KEYS).map(|j| key_hash(&key(2 * j))).collect()
}

/// The 11-bit size of a filter over `n` keys, in bytes.
fn bytes_at_11_bits(n: u64) -> u64 {
    (n * 11).div_ceil(8)
}

#[test]
fn the_default_filter_density_is_11_bits_per_key() {
    assert_eq!(
        DEFAULT_FILTER_MILLIBITS_PER_KEY, 11_000,
        "table v2's default (slice 051, B1)"
    );
    assert_eq!(
        DEFAULT_MILLIBITS_PER_KEY, 11_000,
        "GF1's default (slice 051, B1)"
    );
    assert_eq!(
        Table2Options::default().filter_millibits_per_key,
        DEFAULT_FILTER_MILLIBITS_PER_KEY
    );
}

/// Acceptance 5, unit: false positives at the default density.
#[test]
fn false_positives_at_the_default_density_are_at_most_0_90_percent() {
    let mb = Table2Options::default().filter_millibits_per_key;
    let hashes = present();
    let f = build_filter(&hashes, mb);
    let r = FilterReader::parse(&f).expect("a filter it built");
    for (j, &h) in hashes.iter().enumerate() {
        assert!(r.may_contain(h), "key {} was added", 2 * j);
    }
    // Bytes: the 11-bit size, the header, and at most one block of
    // rounding.
    let max = GF1_HEADER + bytes_at_11_bits(KEYS) + 31;
    assert!(
        f.len() as u64 <= max,
        "{} filter bytes for {KEYS} keys at {mb} millibits: above the 11-bit size {max}",
        f.len()
    );
    let fp = (0..PROBES)
        .filter(|&j| r.may_contain(key_hash(&key(2 * j + 1))))
        .count() as u64;
    let pct = fp as f64 * 100.0 / PROBES as f64;
    eprintln!("{mb} millibits per key: {fp} false positives in {PROBES} absent probes ({pct:.4}%)");
    assert!(
        fp * 10_000 <= FP_MAX_PER_10K * PROBES,
        "{fp} false positives in {PROBES} absent probes ({pct:.4}%) at the default density \
         {mb}: above 0.90%"
    );
}

/// Acceptance 5, unit: a default table's `GF2` filter pages are at most the
/// 11-bit size rounded up to whole pages (each page holds 126 blocks of
/// 32 bytes in one plane).
#[test]
fn a_default_tables_filter_is_at_most_11_bits_per_key_plus_page_overhead() {
    let opts = Table2Options::default();
    let id = ObjectIdentity {
        store_uuid: [0x51; 16],
        origin_shard: 0,
        object_id: 51,
        nonce: 0x0051_0051,
    };
    let mut b = Table2Builder::new(MemSink::default(), opts, id).expect("builder");
    for j in 0..KEYS {
        b.add(&key(2 * j), 1 + j, Kind::Value, b"v").expect("add");
    }
    let (_sink, meta) = b.finish().expect("finish");
    let f = &meta.footer;
    assert_eq!(f.filter_millibits_per_key, opts.filter_millibits_per_key);
    let per_page = u64::from(FILTER_SLOTS_PER_PLANE) * 32;
    let max_pages = bytes_at_11_bits(KEYS).div_ceil(per_page);
    let pages = u64::from(f.filter_planes) * u64::from(f.filter_pages_per_plane);
    assert!(
        pages <= max_pages,
        "{pages} filter pages ({} bytes) for {KEYS} keys: above the 11-bit size in whole \
         pages, {max_pages} ({} bytes)",
        pages * PAGE,
        max_pages * PAGE
    );
    // And the density is the one asked for, not more.
    let blocks_11 = (KEYS * 11_000).div_ceil(256_000);
    assert!(
        u64::from(f.filter_blocks) <= blocks_11,
        "{} blocks, above the {blocks_11} of 11 bits per key",
        f.filter_blocks
    );
}

/// Acceptance 5, engine: absent gets read at most 0.009 table pages each
/// with no cache in front of the tables.
#[test]
fn absent_gets_read_at_most_0_009_times_per_get() {
    let fs = HookFs::over(&SimFs::new());
    let reads = Arc::new(AtomicU64::new(0));
    let r = Arc::clone(&reads);
    fs.set_hook(move |ev: &Ev<'_>| {
        if let Ev::Read { path, .. } = ev
            && is_table(path)
        {
            r.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    });
    let mut o = Options::legacy_runs();
    o.block_cache_bytes = 0;
    o.entry_cache_share = 0;
    o.background = Background::Inline;
    let db = Db::open(
        Arc::clone(&fs) as Arc<dyn Fs>,
        std::path::Path::new("/db"),
        o,
    )
    .expect("open");
    let mut wb = WriteBatch::new();
    for j in 0..KEYS {
        wb.put(&key(2 * j), b"value-0123456789");
        if wb.len() == 1000 {
            db.write(&wb, false).unwrap();
            wb = WriteBatch::new();
        }
    }
    if !wb.is_empty() {
        db.write(&wb, false).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    // Fixture: the keys are in tables, and a present key reads one.
    let before = reads.load(Ordering::Relaxed);
    assert_eq!(
        db.get(&key(2 * 777)).unwrap().as_deref(),
        Some(&b"value-0123456789"[..])
    );
    assert!(
        reads.load(Ordering::Relaxed) > before,
        "fixture: a present key read no table: the count proves nothing"
    );

    let before = reads.load(Ordering::Relaxed);
    for j in 0..ENGINE_PROBES {
        let i = 2 * (j % KEYS) + 1;
        assert_eq!(db.get(&key(i)).unwrap(), None, "absent key {i}");
    }
    let n = reads.load(Ordering::Relaxed) - before;
    let per = n as f64 / ENGINE_PROBES as f64;
    eprintln!("{n} table reads in {ENGINE_PROBES} absent gets: {per:.5} per get");
    assert!(
        n * 1000 <= 9 * ENGINE_PROBES,
        "{n} table reads in {ENGINE_PROBES} absent gets ({per:.5} per get): above 0.009"
    );
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Canary

#[cfg(gluon_canary)]
mod canaries {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use gluon_storage::entry_cache::canary::{Canary, plant};

    fn passes(f: fn()) -> Result<(), String> {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(()) => Ok(()),
            Err(e) => Err(e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default()),
        }
    }

    #[track_caller]
    fn canary(c: Canary, name: &str, f: fn()) {
        plant(None);
        if let Err(e) = passes(f) {
            panic!("{name}: must pass with nothing planted, failed: {e}");
        }
        plant(Some(c));
        let got = passes(f);
        plant(None);
        match got {
            Ok(()) => panic!("canary {c:?}: the planted bug must fail {name}, but it passed"),
            Err(e) => eprintln!("canary {c:?} caught by {name}: {e}"),
        }
    }

    #[test]
    fn canary_density_10_bits_fails_the_false_positive_guard() {
        canary(
            Canary::Density10Bits,
            "false_positives_at_the_default_density_are_at_most_0_90_percent",
            super::false_positives_at_the_default_density_are_at_most_0_90_percent,
        );
    }

    #[test]
    fn canary_density_10_bits_fails_the_engine_guard() {
        canary(
            Canary::Density10Bits,
            "absent_gets_read_at_most_0_009_times_per_get",
            super::absent_gets_read_at_most_0_009_times_per_get,
        );
    }
}
