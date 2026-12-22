//! Slice 025, acceptance 2 and the controls of the other slice 025 files:
//! what must hold today and stay true with the entry cache built. This
//! file names no slice 025 API, so it builds and passes on `main`; it is
//! the reference the compile-red files are checked against.
//!
//! - **Bytes on disk with the cache off** (§4.6, §4.8 "Off means off"):
//!   the fixed workload of `entry_cache_util/base.rs` over the default
//!   options (the share defaults to 0), pinned by a golden XXH3 of every
//!   file. Any change to a format, or to what the engine writes, changes
//!   it. A second golden, from before slice FMT-W, pins the same files with
//!   the store key taken out of the log's headers. `entry_cache_off.rs`
//!   checks the same workload with the cache on writes the same bytes.
//! - **The control of `entry_cache_engine.rs`'s hit test:** with the cache
//!   off, a `get` of a key whose table a compaction rewrote reads that
//!   table. Without it, "a hit reads no table" would prove nothing.
//! - **The probe's kernel** (§4.2, §4.8 "Bucket probe"): `match16_u8`
//!   against a loop over bucket-shaped tags at every available level.

#[path = "entry_cache_util/base.rs"]
mod base;
mod bg_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use base::{base as base_options, digest, files, open, value, workload};
use bg_util::{Ev, HookFs, is_table};
use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::table2::Table2Options;

/// The workload with the cache off, at `main` `46cb1d4` (table v2, before
/// slice 025). The v1 port pinned `0x8216_f7fe_10ff_0ddd` at `c6ca783`;
/// table v2 changed the bytes, so this is today's value.
const GOLDEN_OFF: u64 = 0xbbc2_5ca8_bbb4_4afc;
/// The same workload with the filter density slice 051 made the default,
/// 11,000 millibits per key: only the tables' filter pages (and what
/// records their page counts) differ.
const GOLDEN_OFF_11_BITS: u64 = 0xc5a2_efc4_a8f4_6294;
/// The files as they are since slice FMT-W put the store key in each log
/// segment's header (0x30), at 11,000 millibits per key. The two goldens
/// above are from before it; [`without_store_keys`] gives their bytes.
const GOLDEN_OFF_11_BITS_KEYED: u64 = 0xda73_c522_af1f_3b4b;

/// `files` with the store key in every log segment's header set to 0 and
/// the header's checksum made right again: what the engine wrote before
/// slice FMT-W. The key also seeds the records' checksums, so this holds
/// only for segments without records, which is checked.
fn without_store_keys(files: &[(String, Vec<u8>)]) -> Vec<(String, Vec<u8>)> {
    let seed = u64::from_le_bytes(*b"GLN-WAL-");
    let sum = |h: &[u8]| xxhash_rust::xxh3::xxh3_64_with_seed(&h[..0x38], seed).to_le_bytes();
    let mut out = files.to_vec();
    let mut segments = 0;
    for (p, b) in out.iter_mut().filter(|(p, _)| p.ends_with(".log")) {
        assert_eq!(b.len(), 64, "{p}: a segment with records");
        assert_eq!(b[..8], *b"GLUONWAL", "{p}: magic");
        assert_eq!(b[0x38..], sum(b), "{p}: header checksum");
        assert_ne!(b[0x30..0x38], [0; 8], "{p}: no store key");
        b[0x30..0x38].fill(0);
        let s = sum(b);
        b[0x38..].copy_from_slice(&s);
        segments += 1;
    }
    assert!(segments > 0, "the workload left no log segment");
    out
}

/// The golden of the default filter density, without the store key. The
/// store's options carry no filter density (a flush takes
/// `Table2Options::default()`), so the density cannot be pinned here: each
/// density this file knows has its pinned bytes, and any other is a failure.
fn golden_off() -> u64 {
    match Table2Options::default().filter_millibits_per_key {
        10_000 => GOLDEN_OFF,
        11_000 => GOLDEN_OFF_11_BITS,
        mb => panic!("no golden for the default filter density {mb}"),
    }
}

#[test]
fn bytes_on_disk_with_the_cache_off_match_the_golden_hash() {
    let f = files(&workload(base_options(Background::Inline)));
    assert!(
        f.iter().any(|(p, _)| p.ends_with(".gtb")),
        "the workload made tables"
    );
    let names = || {
        f.iter()
            .map(|(p, b)| (p.as_str(), b.len()))
            .collect::<Vec<_>>()
    };
    // Slice FMT-W changed the store key and the checksum over it in the
    // log's headers and nothing else: tables, manifest and every other file
    // still have the bytes of the golden from before it.
    let d = digest(&without_store_keys(&f));
    let golden = golden_off();
    assert_eq!(
        d,
        golden,
        "store bytes with the cache off, store keys zeroed: {d:#018x}, golden {golden:#018x}; \
         files: {:?}",
        names()
    );
    let golden = match Table2Options::default().filter_millibits_per_key {
        11_000 => GOLDEN_OFF_11_BITS_KEYED,
        mb => panic!("no golden with the store key for the default filter density {mb}"),
    };
    let d = digest(&f);
    assert_eq!(
        d,
        golden,
        "store bytes with the cache off: {d:#018x}, golden {golden:#018x}; files: {:?}",
        names()
    );
}

#[test]
fn the_workload_is_deterministic() {
    let a = files(&workload(base_options(Background::Inline)));
    let b = files(&workload(base_options(Background::Inline)));
    assert!(
        a == b,
        "two runs of the fixed workload wrote different bytes"
    );
}

/// With the cache off (the default), the same `get` as
/// `entry_cache_engine.rs`'s `a_hit_reads_no_table_even_after_compaction_rewrote_it`
/// reads its table after a compaction rewrote it.
#[test]
fn control_with_the_cache_off_the_same_get_reads_its_table() {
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
    let db = open(
        Arc::clone(&fs) as Arc<dyn Fs>,
        base_options(Background::Inline),
    )
    .unwrap();
    for i in 0..2000u32 {
        db.put(format!("k{i:04}").as_bytes(), &value(&format!("v{i}"), 100))
            .unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    assert_eq!(db.get(b"k0777").unwrap(), Some(value("v777", 100)));
    db.put(b"k9999", b"x").unwrap();
    db.flush().unwrap();
    db.compact_all().unwrap();
    let before = reads.load(Ordering::SeqCst);
    assert_eq!(db.get(b"k0777").unwrap(), Some(value("v777", 100)));
    let n = reads.load(Ordering::SeqCst) - before;
    assert!(n > 0, "the get read no table: its pages were cached");
}

/// The kernel the bucket probe is built on (`gluon-simd`), against a loop
/// over bucket-shaped tags (zeros for empty ways, repeats for collisions).
#[test]
fn match16_u8_matches_the_loop_over_bucket_tags() {
    let mut rng = SimRng::new(0x16);
    for l in SimdLevel::ALL.into_iter().filter(|l| l.is_available()) {
        let k = Kernels::for_level(l).unwrap();
        for _ in 0..5_000 {
            let mut tags = [0u8; 16];
            let pool = 1 + rng.below(4) as u8;
            for x in &mut tags {
                *x = if rng.chance(1, 4) {
                    0
                } else {
                    rng.below(u64::from(pool) + 1) as u8
                };
            }
            let needle = rng.below(u64::from(pool) + 1) as u8;
            let mut want = 0u16;
            for (i, &t) in tags.iter().enumerate() {
                if t == needle {
                    want |= 1 << i;
                }
            }
            assert_eq!(
                k.match16_u8(&tags, needle),
                want,
                "{} {tags:?} {needle}",
                l.name()
            );
        }
    }
}
