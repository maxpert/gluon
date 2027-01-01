//! The default filter density is 11,000 millibits per key (11 bits).
//!
//! The density is stored per table (`F_FILTER_MILLIBITS`), so changing the
//! default is no format change: tables written at 10 bits keep theirs.
//!
//! - **Size.** A default table's filter pages take at most the 11-bit size rounded up
//!   to whole pages.
//! - **Engine.** A store of frame tables over `SimFs` with a read-counting
//!   `Fs`, block cache and entry cache off, 200K keys flushed into one table,
//!   1M absent gets between them: table reads per get at most 0.009.
//!
//! Keys are `key{i:013}` (16 bytes): the even `i` are written, the odd
//! ones are the absent probes, so every probe falls inside the tables'
//! key range and is decided by a filter.
//!
//! # Canary
//!
//! Built with `RUSTFLAGS='--cfg gluon_canary'` (in a target directory of
//! its own), `entry_cache::Canary::Density10Bits` planted (the default
//! density back at 10,000) must fail the engine guard, which passes with
//! nothing planted.
//!
//! ```sh
//! cargo test -p gluon-storage --release --test filter_density
//! ```

mod bg_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bg_util::{Ev, HookFs, is_table};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::Kind;
use gluon_storage::table::{TableBuilder, TableOptions};
use gluon_storage::table_base::filter::{DEFAULT_FILTER_MILLIBITS_PER_KEY, FILTER_SLOTS_PER_PLANE};
use gluon_storage::table_base::pages::ObjectIdentity;
use gluon_storage::table_base::sink::MemSink;
use gluon_storage::{Db, Options, WriteBatch};

const KEYS: u64 = 200_000;
const ENGINE_PROBES: u64 = 1_000_000;
const PAGE: u64 = 4096;

fn key(i: u64) -> Vec<u8> {
    let k = format!("key{i:013}").into_bytes();
    assert_eq!(k.len(), 16);
    k
}

/// The 11-bit size of a filter over `n` keys, in bytes.
fn bytes_at_11_bits(n: u64) -> u64 {
    (n * 11).div_ceil(8)
}

#[test]
fn the_default_filter_density_is_11_bits_per_key() {
    assert_eq!(
        DEFAULT_FILTER_MILLIBITS_PER_KEY, 11_000,
        "a table's default is 11 bits per key"
    );
    assert_eq!(
        TableOptions::default().filter_millibits_per_key,
        DEFAULT_FILTER_MILLIBITS_PER_KEY
    );
}

/// A default table's filter pages are at most the 11-bit size rounded up
/// to whole pages (each page holds 126 blocks of 32 bytes in one plane).
#[test]
fn a_default_tables_filter_is_at_most_11_bits_per_key_plus_page_overhead() {
    let opts = TableOptions::default();
    let id = ObjectIdentity {
        store_uuid: [0x51; 16],
        origin_shard: 0,
        object_id: 51,
        nonce: 0x0051_0051,
    };
    let mut b = TableBuilder::new(MemSink::default(), opts, id, None);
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

/// Absent gets read at most 0.009 table pages each with no cache in front of
/// the tables.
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
    let mut o = Options::plain();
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
    assert_eq!(
        db.shape().tables.iter().sum::<usize>(),
        1,
        "fixture: one table"
    );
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
    fn canary_density_10_bits_fails_the_engine_guard() {
        canary(
            Canary::Density10Bits,
            "absent_gets_read_at_most_0_009_times_per_get",
            super::absent_gets_read_at_most_0_009_times_per_get,
        );
    }
}
