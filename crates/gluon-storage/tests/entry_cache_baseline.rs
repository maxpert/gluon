//! What holds whether or not the entry cache is on, and the controls of the other `entry_cache_*`
//! files. This file uses nothing of the entry cache's API.
//!
//! - **Bytes on disk with the cache off**: the fixed workload of `entry_cache_util/base.rs` over
//!   the default options (the share defaults to 0), pinned by a golden XXH3 of every file. Any
//!   change to a format, or to what the engine writes, changes it; only the versions in the
//!   manifest's header and the tables' footers do not ([`with_first_versions`]). A second golden pins the same
//!   files with the store key taken out of the log's headers. `entry_cache_off.rs` checks the same
//!   workload with the cache on writes the same bytes.
//! - **The control of `entry_cache_engine.rs`'s hit test:** with the cache
//!   off, a `get` of a key whose table a compaction rewrote reads that
//!   table. Without it, "a hit reads no table" would prove nothing.
//! - **The probe's kernel**: `match16_u8` against a loop over bucket-shaped tags at every available
//!   level.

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
use gluon_storage::page::ObjectIdentity;
use gluon_storage::table2::Table2Options;

/// The workload with the cache off, at 11,000 millibits of filter per key, with the store key taken
/// out of the log's headers ([`without_store_keys`]).
///
/// Recorded again when compactions began to move tables and `compact_all` to merge every level at
/// once: both write fewer files, so the later files have lower numbers, and the manifest has one
/// edit less. The entries and pages of the four tables stayed the same, but for what follows from
/// the number (object id, nonce and checksums) and the footer's `FORM` and `SETTLED` fields.
const GOLDEN_OFF_11_BITS: u64 = 0x51de_ab32_3ae1_b2e5;
/// The files as the engine writes them, with the store key in each log segment's header (0x30), at
/// 11,000 millibits per key.
const GOLDEN_OFF_11_BITS_KEYED: u64 = 0x6794_3a13_d772_e5bc;

/// `files` with the store key in every log segment's header set to 0 and the header's checksum made
/// right again. The key also seeds the records' checksums, so this holds only for segments without
/// records, which is checked.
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

/// `files` with manifest version 1 and table version 2, the ones the goldens were recorded with, and
/// the two checksums over them made right again.
fn with_first_versions(mut files: Vec<(String, Vec<u8>)>) -> Vec<(String, Vec<u8>)> {
    let sum = |b: &[u8], seed| xxhash_rust::xxh3::xxh3_64_with_seed(b, seed).to_le_bytes();
    let file_seed = u64::from_le_bytes(*b"GLNFILE-");
    let (mut manifests, mut tables) = (0, 0);
    for (p, b) in &mut files {
        if p.contains("MANIFEST-") {
            assert_eq!(b[0x38..0x40], sum(&b[..0x38], file_seed), "{p}: checksum");
            b[0x08] = 1;
            let s = sum(&b[..0x38], file_seed);
            b[0x38..0x40].copy_from_slice(&s);
            manifests += 1;
        } else if p.ends_with(".gtb") {
            let at = b.len() - 4096;
            let f = &mut b[at..];
            let id = ObjectIdentity {
                store_uuid: f[0x20..0x30].try_into().unwrap(),
                origin_shard: u32::from_le_bytes(f[0x30..0x34].try_into().unwrap()),
                object_id: u64::from_le_bytes(f[0x10..0x18].try_into().unwrap()),
                nonce: u64::from_le_bytes(f[0x18..0x20].try_into().unwrap()),
            };
            assert_eq!(f[0xFF8..], sum(&f[..0xFF8], id.seed()), "{p}: checksum");
            f[0x08] = 2;
            let s = sum(&f[..0xFF8], id.seed());
            f[0xFF8..].copy_from_slice(&s);
            tables += 1;
        }
    }
    assert!(
        manifests > 0 && tables > 0,
        "{manifests} and {tables} files"
    );
    files
}

/// The golden of the default filter density, without the store key. The
/// store's options carry no filter density (a flush takes
/// `Table2Options::default()`), so the density cannot be pinned here: each
/// density this file knows has its pinned bytes, and any other is a failure.
fn golden_off() -> u64 {
    match Table2Options::default().filter_millibits_per_key {
        11_000 => GOLDEN_OFF_11_BITS,
        mb => panic!("no golden for the default filter density {mb}"),
    }
}

#[test]
fn bytes_on_disk_with_the_cache_off_match_the_golden_hash() {
    let f = with_first_versions(files(&workload(base_options(Background::Inline))));
    assert!(
        f.iter().any(|(p, _)| p.ends_with(".gtb")),
        "the workload made tables"
    );
    let names = || {
        f.iter()
            .map(|(p, b)| (p.as_str(), b.len()))
            .collect::<Vec<_>>()
    };
    // The store key and the checksum over it are in the log's headers and nowhere else: with the
    // key taken out, every file must have the bytes of the golden.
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
