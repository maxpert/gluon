//! Slice 025, acceptance 2 and the controls of the other slice 025 files:
//! what must hold today and stay true with the entry cache built. This
//! file names no slice 025 API, so it builds and passes on `main`; it is
//! the reference the compile-red files are checked against.
//!
//! - **Bytes on disk with the cache off** (§4.6, §4.8 "Off means off"):
//!   the fixed workload of `entry_cache_util/base.rs` over the default
//!   options (the share defaults to 0), pinned by a golden XXH3 of every
//!   file. Any change to a format, or to what the engine writes, changes
//!   it. `entry_cache_off.rs` checks the same workload with the cache on
//!   writes the same bytes.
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

/// The golden of the default filter density. The store's options carry no
/// filter density (a flush takes `Table2Options::default()`), so the
/// density cannot be pinned here: each density this file knows has its
/// pinned bytes, and any other is a failure.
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
    let d = digest(&f);
    let golden = golden_off();
    assert_eq!(
        d,
        golden,
        "store bytes with the cache off: {d:#018x}, golden {golden:#018x}; files: {:?}",
        f.iter()
            .map(|(p, b)| (p.as_str(), b.len()))
            .collect::<Vec<_>>()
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
