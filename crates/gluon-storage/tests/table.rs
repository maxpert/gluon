//! Slice 002 acceptance tests: `GB1` blocks, `GF1` filters and table files.
//!
//! Criteria are from `the design notes` and are cited as C1..C7.
//! Formats are from `the design notes` §P3 and design §6.1, §6.3, §6.5.
//!
//! The `spec` module below is an encoder written from the spec text only. It is
//! the oracle for byte-exact checks; the hand-assembled goldens check the
//! oracle itself.
//!
//! Seeds: `GLUON_TABLE_SEEDS` sets how many seeds the randomized tests run
//! (default below); `GLUON_TABLE_SEED` replays one seed. Every failure message
//! names its seed.
//!
//! Spec gaps, recorded rather than guessed (see the slice report):
//! - `kinds` byte of an unused lane is not stated in §6.3. Those bytes are
//!   masked out of byte comparisons, and no hashed golden has unused lanes.
//! - Whether a block ends with zero padding to a multiple of 8 is not stated.
//!   Golden inputs end 8-aligned, and the oracle adds no trailing padding.
//! - Whether the entry that crosses the block target is kept in the block is
//!   not stated (D-M6). Cut tests assert only what both readings share.
//! - Index `len` and footer `filter_len` / `index_len`: payload length, or
//!   payload plus the 16-byte trailer? Not stated. The file parser accepts
//!   either; the whole-file golden will pin the choice once it is made.
//! - `SAME_KEY` on entry 0 of a block whose previous block ends with the same
//!   user key (E-B4 item 3) is not stated for M0. Byte-exact table tests use
//!   inputs where no user key spans a block boundary.
//! - `cp_len` for keys longer than 65,535 bytes (D-M6) is not stated. No test
//!   uses such keys.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::Error;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, MAX_SEQ, Seq};
use gluon_storage::testing::{
    BlockBuilder, BlockReader, Entry, FilterReader, SALT, Table, TableBuilder, TableMeta,
    TableOptions, build_filter, filter_blocks, table_path,
};

// ───────────────────────────── helpers ─────────────────────────────

const DEFAULT_SEEDS: u64 = 48;

/// Seeds to run: `GLUON_TABLE_SEED` replays one, else `0..GLUON_TABLE_SEEDS`.
fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_TABLE_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_TABLE_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(DEFAULT_SEEDS);
    (0..n).collect()
}

fn ent(key: &[u8], seq: Seq, kind: Kind, value: &[u8]) -> Entry {
    Entry {
        key: key.to_vec(),
        seq,
        kind,
        value: value.to_vec(),
    }
}

fn val(key: &[u8], seq: Seq, value: &[u8]) -> Entry {
    ent(key, seq, Kind::Value, value)
}

fn tomb(key: &[u8], seq: Seq) -> Entry {
    ent(key, seq, Kind::Tombstone, b"")
}

fn sort_internal(entries: &mut [Entry]) {
    entries.sort_by(|a, b| a.key.cmp(&b.key).then(b.seq.cmp(&a.seq)));
}

fn assert_internal_order(entries: &[Entry]) {
    for w in entries.windows(2) {
        assert!(
            w[0].key < w[1].key || (w[0].key == w[1].key && w[0].seq > w[1].seq),
            "test input not in internal order: {:?} then {:?}",
            w[0],
            w[1]
        );
    }
}

/// Every kernel table this CPU supports, scalar first.
fn all_kernels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level"))
        .collect()
}

fn scalar() -> &'static Kernels {
    Kernels::for_level(SimdLevel::Scalar).expect("scalar is always available")
}

fn build_block(entries: &[Entry]) -> Vec<u8> {
    let mut b = BlockBuilder::new();
    for e in entries {
        b.add(&e.key, e.seq, e.kind, &e.value);
    }
    b.finish()
}

/// Model lower bound: first index whose user key is `>= key`.
fn model_seek(entries: &[Entry], key: &[u8]) -> usize {
    entries.partition_point(|e| e.key.as_slice() < key)
}

/// Model get: newest version of `key` with `seq <= snapshot`.
fn model_get(entries: &[Entry], key: &[u8], snapshot: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
    entries
        .iter()
        .find(|e| e.key == key && e.seq <= snapshot)
        .map(|e| (e.seq, e.kind, e.value.clone()))
}

fn hex(b: &[u8]) -> String {
    b.iter()
        .map(|x| format!("{x:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Byte-for-byte comparison, skipping offsets in `skip` (bytes the spec leaves open).
fn assert_bytes_eq(actual: &[u8], expected: &[u8], skip: &[usize], ctx: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{ctx}: length {} != expected {}",
        actual.len(),
        expected.len()
    );
    let skip: BTreeSet<usize> = skip.iter().copied().collect();
    for i in 0..actual.len() {
        if skip.contains(&i) {
            continue;
        }
        if actual[i] != expected[i] {
            let lo = i.saturating_sub(8);
            let hi = (i + 8).min(actual.len());
            panic!(
                "{ctx}: first difference at offset {i:#x}: got {:#04x}, expected {:#04x}\n  got      [{lo:#x}..{hi:#x}]: {}\n  expected [{lo:#x}..{hi:#x}]: {}",
                actual[i],
                expected[i],
                hex(&actual[lo..hi]),
                hex(&expected[lo..hi]),
            );
        }
    }
}

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

// ───────────────────────── spec oracle ─────────────────────────

/// Encoders written from the spec text, independent of the crate.
mod spec {
    use super::*;

    pub const SEED_TABLE: u64 = u64::from_le_bytes(*b"GLNTABLE");
    pub const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
    pub const HEAD_PAD: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];
    pub const SALTS: [u32; 8] = [
        0x47b6137b, 0x44974d91, 0x8824ad5b, 0xa2b7289d, 0x705495c7, 0x2df1424b, 0x9efc4947,
        0x5c6bfb31,
    ];

    pub fn key_hash(key: &[u8]) -> u64 {
        xxh3(key, SEED_TABLE)
    }

    /// Design §6.2.
    pub fn tag(key: &[u8]) -> u8 {
        (key_hash(key).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
    }

    /// Design §6.1: `[b3, b2, b1, b0 ^ 0x80]` of the zero-padded first 4 bytes.
    pub fn stored_head(rest: &[u8]) -> [u8; 4] {
        let mut b = [0u8; 4];
        let v = rest.len().min(4);
        b[..v].copy_from_slice(&rest[..v]);
        [b[3], b[2], b[1], b[0] ^ 0x80]
    }

    fn align8(x: usize) -> usize {
        x.div_ceil(8) * 8
    }

    fn put(b: &mut [u8], at: usize, v: u64, width: usize) {
        b[at..at + width].copy_from_slice(&v.to_le_bytes()[..width]);
    }

    pub fn seq_width(d: u64) -> usize {
        match d {
            0 => 0,
            1..=0xFF => 1,
            0x100..=0xFFFF => 2,
            0x1_0000..=0xFFFF_FFFF => 4,
            _ => 8,
        }
    }

    /// The `GB1` data block for `entries` (design §6.3 with the P3 `WIDE`
    /// rule), plus the offsets the spec leaves open (`kinds` of unused lanes).
    pub fn gb1(entries: &[Entry]) -> (Vec<u8>, Vec<usize>) {
        let n = entries.len();
        assert!((1..=256).contains(&n), "oracle: n = {n}");
        assert_internal_order(entries);
        let first = &entries[0].key;
        let last = &entries[n - 1].key;
        let cp = first.iter().zip(last).take_while(|(a, b)| a == b).count();
        assert!(cp <= 65_535, "oracle: cp_len {cp} needs the D-M6 rule");
        let g = n.div_ceil(16);

        let mut kheap = first[..cp].to_vec();
        let mut vheap = Vec::new();
        let (mut heads, mut tags, mut kend, mut kinds, mut vend) =
            (vec![], vec![], vec![], vec![], vec![]);
        let (mut unique, mut plain) = (true, true);
        for (i, e) in entries.iter().enumerate() {
            let rest = &e.key[cp..];
            let valid = rest.len().min(4);
            heads.push(stored_head(rest));
            kheap.extend_from_slice(&rest[valid..]);
            kend.push(kheap.len() as u64);
            let same = i > 0 && entries[i - 1].key == e.key;
            unique &= !same;
            let kb: u8 = match e.kind {
                Kind::Value => 0,
                Kind::Tombstone => 1,
            };
            plain &= kb == 0 && valid == 4;
            kinds.push(kb | (((4 - valid) as u8) << 3) | if same { 0x80 } else { 0 });
            tags.push(tag(&e.key));
            vheap.extend_from_slice(&e.value);
            vend.push(vheap.len() as u64);
        }
        let wide = kheap.len() > 65_535 || vheap.len() > 65_535;
        let seq_base = entries.iter().map(|e| e.seq).min().unwrap();
        let seq_max = entries.iter().map(|e| e.seq).max().unwrap();
        let seq_w = seq_width(seq_max - seq_base);
        let gsize = if wide { 192 } else { 128 };
        let ow = if wide { 4 } else { 2 };
        let kinds_at = if wide { 0x90 } else { 0x70 };

        let groups_end = 0x80 + g * gsize;
        let (seq_off, after_seq) = if seq_w == 0 {
            (0, groups_end)
        } else {
            (groups_end, groups_end + n * seq_w)
        };
        let vend_off = align8(after_seq);
        let kheap_off = align8(vend_off + n * ow);
        let vheap_off = align8(kheap_off + kheap.len());
        let total = vheap_off + vheap.len();

        let mut b = vec![0u8; total];
        let flags = u64::from(unique) | (u64::from(plain) << 1) | (u64::from(wide) << 2);
        b[0] = 0x01;
        b[1] = 0x00;
        put(&mut b, 0x02, flags, 2);
        put(&mut b, 0x04, n as u64, 2);
        put(&mut b, 0x06, cp as u64, 2);
        b[0x08] = seq_w as u8;
        put(&mut b, 0x0C, seq_off as u64, 4);
        put(&mut b, 0x10, vend_off as u64, 4);
        put(&mut b, 0x14, kheap_off as u64, 4);
        put(&mut b, 0x18, kheap.len() as u64, 4);
        put(&mut b, 0x1C, vheap_off as u64, 4);
        put(&mut b, 0x20, vheap.len() as u64, 4);
        put(&mut b, 0x28, seq_base, 8);
        put(&mut b, 0x30, seq_max, 8);
        for j in 0..16 {
            let h = if j < g {
                heads[(16 * j + 15).min(n - 1)]
            } else {
                HEAD_PAD
            };
            b[0x40 + 4 * j..0x44 + 4 * j].copy_from_slice(&h);
        }
        let mut open = Vec::new();
        for k in 0..g {
            let go = 0x80 + k * gsize;
            for lane in 0..16 {
                let i = 16 * k + lane;
                let (h, t, ke, ki) = if i < n {
                    (heads[i], tags[i], kend[i], Some(kinds[i]))
                } else {
                    (HEAD_PAD, 0, kheap.len() as u64, None)
                };
                b[go + 4 * lane..go + 4 * lane + 4].copy_from_slice(&h);
                b[go + 0x40 + lane] = t;
                put(&mut b, go + 0x50 + ow * lane, ke, ow);
                match ki {
                    Some(x) => b[go + kinds_at + lane] = x,
                    None => open.push(go + kinds_at + lane),
                }
            }
        }
        for (i, e) in entries.iter().enumerate() {
            if seq_w > 0 {
                put(&mut b, seq_off + i * seq_w, e.seq - seq_base, seq_w);
            }
            put(&mut b, vend_off + i * ow, vend[i], ow);
        }
        b[kheap_off..kheap_off + kheap.len()].copy_from_slice(&kheap);
        b[vheap_off..].copy_from_slice(&vheap);
        (b, open)
    }

    pub fn gf1_blocks(n_keys: u64, millibits: u64) -> u64 {
        (n_keys * millibits).div_ceil(256_000).max(1)
    }

    /// The `GF1` filter over `hashes` (design §6.5), `n_keys = hashes.len()`.
    pub fn gf1(hashes: &[u64], millibits: u64) -> Vec<u8> {
        let nb = gf1_blocks(hashes.len() as u64, millibits);
        let mut b = vec![0u8; 0x40 + 32 * nb as usize];
        b[0] = 0x01;
        b[1] = 0x01;
        put(&mut b, 0x04, nb, 4);
        for &h in hashes {
            let blk = (((h >> 32) * nb) >> 32) as usize;
            let x = h as u32;
            for (i, salt) in SALTS.iter().enumerate() {
                let bit = x.wrapping_mul(*salt) >> 27;
                let at = 0x40 + 32 * blk + 4 * i;
                let w = u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) | (1 << bit);
                b[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        b
    }
}

// ─────────────────────── C1: GB1 golden bytes ───────────────────────

fn golden_narrow_entries() -> Vec<Entry> {
    vec![
        val(b"user:", 1000, b"v0"),
        val(b"user:a", 1001, b""),
        tomb(b"user:ab", 1002),
        val(b"user:abc", 1003, b"x"),
        val(b"user:abcd", 1004, b"abcd"),
        val(b"user:abcde", 1005, b"e"),
        val(b"user:abce", 1300, b"abce"),
        val(b"user:k", 1500, b"newest"),
        tomb(b"user:k", 1200),
        val(b"user:k", 1100, b"older"),
        val(b"user:k\0\0\0", 1010, b"z3"),
        val(b"user:k\0\0\0\0", 1011, b"z4"),
        val(b"user:zzzz-long-suffix-0123456789", 1020, b"long"),
        val(b"user:\xFF\xFF\xFF\xFF", 1030, b"ff4"),
        val(b"user:\xFF\xFF\xFF\xFF\xFF", 1031, b"ff5"),
        val(b"user:\xFF\xFF\xFF\xFF\xFF\xFF", 1032, b"ff6"),
    ]
}

/// The narrow golden block, assembled by hand from §6.3. Only the tags are
/// computed (XXH3); every other byte is written out.
fn golden_narrow_bytes() -> Vec<u8> {
    let e = golden_narrow_entries();
    let mut x: Vec<u8> = Vec::new();
    // HEADER
    x.extend([0x01, 0x00, 0x00, 0x00]); // layout 1, kind data, flags 0 (key repeats, not all plain, narrow)
    x.extend([0x10, 0x00, 0x05, 0x00]); // n = 16, cp_len = 5 ("user:")
    x.extend([0x02, 0x00, 0x00, 0x00]); // seq_w = 2 (1500 - 1000 = 500), reserved
    x.extend([0x00, 0x01, 0x00, 0x00]); // seq_off = 0x100 = 0x80 + 1 group * 128
    x.extend([0x20, 0x01, 0x00, 0x00]); // vend_off = 0x120 = 0x100 + 16 * 2
    x.extend([0x40, 0x01, 0x00, 0x00]); // kheap_off = 0x140 = 0x120 + 16 * 2
    x.extend([0x21, 0x00, 0x00, 0x00]); // kheap_len = 33 = 5 + 1 + 1 + 23 + 1 + 2
    x.extend([0x68, 0x01, 0x00, 0x00]); // vheap_off = 0x168 = align8(0x140 + 33)
    x.extend([0x28, 0x00, 0x00, 0x00]); // vheap_len = 40
    x.extend([0x00, 0x00, 0x00, 0x00]); // reserved
    x.extend([0xE8, 0x03, 0, 0, 0, 0, 0, 0]); // seq_base = 1000
    x.extend([0xDC, 0x05, 0, 0, 0, 0, 0, 0]); // seq_max = 1500
    x.extend([0u8; 8]); // aux
    assert_eq!(x.len(), 0x40);
    // HINTS: hints[0] = head of entry 15 (rest FF FF FF FF FF FF) = FF FF FF 7F,
    // which equals the padding of hints[1..16].
    for _ in 0..16 {
        x.extend([0xFF, 0xFF, 0xFF, 0x7F]);
    }
    // GROUP 0: heads
    let heads: [[u8; 4]; 16] = [
        [0x00, 0x00, 0x00, 0x80], // ""
        [0x00, 0x00, 0x00, 0xE1], // "a"
        [0x00, 0x00, 0x62, 0xE1], // "ab"
        [0x00, 0x63, 0x62, 0xE1], // "abc"
        [0x64, 0x63, 0x62, 0xE1], // "abcd"
        [0x64, 0x63, 0x62, 0xE1], // "abcd|e"
        [0x65, 0x63, 0x62, 0xE1], // "abce"
        [0x00, 0x00, 0x00, 0xEB], // "k"
        [0x00, 0x00, 0x00, 0xEB], // "k"
        [0x00, 0x00, 0x00, 0xEB], // "k"
        [0x00, 0x00, 0x00, 0xEB], // "k\0\0\0": same head as "k", valid 4 vs 1
        [0x00, 0x00, 0x00, 0xEB], // "k\0\0\0|\0"
        [0x7A, 0x7A, 0x7A, 0xFA], // "zzzz|-long-suffix-0123456789"
        [0xFF, 0xFF, 0xFF, 0x7F], // FF FF FF FF: equals HEAD_PAD
        [0xFF, 0xFF, 0xFF, 0x7F], // FF FF FF FF|FF
        [0xFF, 0xFF, 0xFF, 0x7F], // FF FF FF FF|FF FF
    ];
    for h in heads {
        x.extend(h);
    }
    // tags
    for en in &e {
        x.push(spec::tag(&en.key));
    }
    // kend (u16), starting at cp_len = 5
    for k in [5u16, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 30, 30, 31, 33] {
        x.extend(k.to_le_bytes());
    }
    // kinds: kind | (4 - valid) << 3 | SAME_KEY << 7
    x.extend([
        0x20, 0x18, 0x11, 0x08, 0x00, 0x00, 0x00, 0x18, 0x99, 0x98, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ]);
    assert_eq!(x.len(), 0x100);
    // SEQ COLUMN (u16 deltas from 1000)
    for d in [
        0u16, 1, 2, 3, 4, 5, 300, 500, 200, 100, 10, 11, 20, 30, 31, 32,
    ] {
        x.extend(d.to_le_bytes());
    }
    assert_eq!(x.len(), 0x120);
    // VALUE-END COLUMN (u16)
    for v in [2u16, 2, 2, 3, 7, 8, 12, 18, 18, 23, 25, 27, 31, 34, 37, 40] {
        x.extend(v.to_le_bytes());
    }
    assert_eq!(x.len(), 0x140);
    // KEY HEAP: prefix, then the suffixes after the head bytes
    x.extend(b"user:");
    x.extend(b"e");
    x.extend(b"\0");
    x.extend(b"-long-suffix-0123456789");
    x.extend(b"\xFF");
    x.extend(b"\xFF\xFF");
    assert_eq!(x.len(), 0x161);
    x.extend([0u8; 7]);
    // VALUE HEAP
    for en in &e {
        x.extend(&en.value);
    }
    assert_eq!(x.len(), 0x190);
    x
}

fn golden_wide_entries() -> Vec<Entry> {
    (0..16u64)
        .map(|i| {
            let key = format!("wide-{i:02}").into_bytes();
            let value = if i == 7 {
                (0..70_000u32).map(|j| (j * 7 + 3) as u8).collect()
            } else {
                format!("value-{i:02}").into_bytes()
            };
            val(&key, 100 + i, &value)
        })
        .collect()
}

/// The `WIDE` golden block, assembled by hand from §6.3 and the P3 rule
/// (vheap_len 70,120 > 65,535).
fn golden_wide_bytes() -> Vec<u8> {
    let e = golden_wide_entries();
    let mut x: Vec<u8> = Vec::new();
    x.extend([0x01, 0x00, 0x05, 0x00]); // layout, kind, flags = UNIQUE_KEYS | WIDE (valid = 2, so not ALL_PLAIN)
    x.extend([0x10, 0x00, 0x05, 0x00]); // n = 16, cp_len = 5 ("wide-")
    x.extend([0x01, 0x00, 0x00, 0x00]); // seq_w = 1 (115 - 100 = 15)
    x.extend([0x40, 0x01, 0x00, 0x00]); // seq_off = 0x140 = 0x80 + 1 group * 192
    x.extend([0x50, 0x01, 0x00, 0x00]); // vend_off = 0x150 = 0x140 + 16
    x.extend([0x90, 0x01, 0x00, 0x00]); // kheap_off = 0x190 = 0x150 + 16 * 4
    x.extend([0x05, 0x00, 0x00, 0x00]); // kheap_len = 5 (prefix only; rests are 2 bytes)
    x.extend([0x98, 0x01, 0x00, 0x00]); // vheap_off = 0x198 = align8(0x195)
    x.extend([0xE8, 0x11, 0x01, 0x00]); // vheap_len = 70,120 = 0x111E8
    x.extend([0x00, 0x00, 0x00, 0x00]); // reserved
    x.extend([100, 0, 0, 0, 0, 0, 0, 0]); // seq_base
    x.extend([115, 0, 0, 0, 0, 0, 0, 0]); // seq_max
    x.extend([0u8; 8]); // aux
    // HINTS: head of "15" = [00 00 35 31^80]
    x.extend([0x00, 0x00, 0x35, 0xB1]);
    for _ in 1..16 {
        x.extend([0xFF, 0xFF, 0xFF, 0x7F]);
    }
    // GROUP 0 (192 bytes): heads, tags, kend u32 at +0x50, kinds at +0x90, zeros to +0xC0
    for i in 0..16u8 {
        x.extend([0x00, 0x00, 0x30 + i % 10, 0xB0 + i / 10]);
    }
    for en in &e {
        x.push(spec::tag(&en.key));
    }
    for _ in 0..16 {
        x.extend(5u32.to_le_bytes());
    }
    assert_eq!(x.len(), 0x80 + 0x90);
    x.extend([0x10u8; 16]); // Value, 4 - 2 valid = 2 -> 0x10
    x.extend([0u8; 32]);
    assert_eq!(x.len(), 0x140);
    // SEQ COLUMN (u8)
    x.extend(0..16u8);
    // VALUE-END COLUMN (u32)
    let mut end = 0u32;
    for en in &e {
        end += en.value.len() as u32;
        x.extend(end.to_le_bytes());
    }
    assert_eq!(x.len(), 0x190);
    x.extend(b"wide-");
    x.extend([0u8; 3]);
    for en in &e {
        x.extend(&en.value);
    }
    assert_eq!(x.len(), 0x198 + 70_120);
    x
}

/// XXH3-64 (seed 0) of `golden_narrow_bytes()`. Computed from the
/// hand-assembled bytes above, not from an implementation.
const GB1_NARROW_GOLDEN: u64 = 18282803390168970810;
/// XXH3-64 (seed 0) of `golden_wide_bytes()`.
const GB1_WIDE_GOLDEN: u64 = 5937241090191583544;

#[test]
fn c1_oracle_matches_hand_assembled_goldens() {
    // Checks the test oracle itself, so it does not need the implementation.
    let (narrow, open) = spec::gb1(&golden_narrow_entries());
    assert!(open.is_empty());
    assert_bytes_eq(
        &narrow,
        &golden_narrow_bytes(),
        &[],
        "oracle vs hand (narrow)",
    );
    let (wide, open) = spec::gb1(&golden_wide_entries());
    assert!(open.is_empty());
    assert_bytes_eq(&wide, &golden_wide_bytes(), &[], "oracle vs hand (wide)");
    assert_eq!(xxh3(&narrow, 0), GB1_NARROW_GOLDEN, "narrow golden hash");
    assert_eq!(xxh3(&wide, 0), GB1_WIDE_GOLDEN, "wide golden hash");
}

#[test]
fn c1_gb1_golden_narrow() {
    let got = build_block(&golden_narrow_entries());
    assert_bytes_eq(&got, &golden_narrow_bytes(), &[], "narrow golden block");
    assert_eq!(xxh3(&got, 0), GB1_NARROW_GOLDEN);
}

#[test]
fn c1_gb1_golden_wide() {
    let got = build_block(&golden_wide_entries());
    assert_bytes_eq(&got, &golden_wide_bytes(), &[], "WIDE golden block");
    assert_eq!(xxh3(&got, 0), GB1_WIDE_GOLDEN);
}

fn check_against_oracle(entries: &[Entry], ctx: &str) {
    let (expected, open) = spec::gb1(entries);
    let got = build_block(entries);
    assert_bytes_eq(&got, &expected, &open, ctx);
}

#[test]
fn c1_gb1_partial_groups_and_unused_lanes() {
    // Unused lanes: heads FF FF FF 7F, tags 0, kend = kheap_len; hints past g
    // are padding. (kinds of unused lanes are unspecified and masked.)
    for n in [1usize, 2, 3, 15, 17, 31, 33, 100, 255, 256] {
        let entries: Vec<Entry> = (0..n)
            .map(|i| {
                val(
                    format!("p{i:03}-key").as_bytes(),
                    10 + i as u64,
                    &[i as u8; 3],
                )
            })
            .collect();
        check_against_oracle(&entries, &format!("n = {n}"));
    }
}

#[test]
fn c1_gb1_wide_with_partial_groups() {
    // 20 entries: two 192-byte groups, the second partly unused.
    let mut entries: Vec<Entry> = (0..20u64)
        .map(|i| val(format!("w{i:02}").as_bytes(), 5 + i, b"small"))
        .collect();
    entries[3].value = vec![0xAB; 66_000];
    check_against_oracle(&entries, "WIDE, n = 20");
    let got = build_block(&entries);
    assert_eq!(got[2] & 0x04, 0x04, "WIDE flag");
}

#[test]
fn c1_wide_threshold_is_exactly_65535() {
    // vheap_len 65,535 is narrow; 65,536 is WIDE.
    for (len, wide) in [(65_535usize, false), (65_536, true)] {
        let entries = vec![val(b"a", 2, &vec![1u8; len - 1]), val(b"b", 1, b"x")];
        let got = build_block(&entries);
        assert_eq!(got[2] & 0x04 != 0, wide, "vheap_len {len}");
        check_against_oracle(&entries, &format!("vheap_len {len}"));
    }
    // kheap_len = (L1 - 4) + (L2 - 4) with cp = 0.
    for (l2, wide) in [(25_543usize, false), (25_544, true)] {
        let mut k1 = vec![b'x'; 40_000];
        k1[0] = b'a';
        let mut k2 = vec![b'y'; l2];
        k2[0] = b'b';
        let entries = vec![val(&k1, 1, b"v"), val(&k2, 1, b"w")];
        let got = build_block(&entries);
        let kheap_len = u32::from_le_bytes(got[0x18..0x1C].try_into().unwrap());
        assert_eq!(kheap_len as usize, 40_000 + l2 - 8);
        assert_eq!(got[2] & 0x04 != 0, wide, "kheap_len {kheap_len}");
        check_against_oracle(&entries, &format!("kheap_len {kheap_len}"));
    }
}

#[test]
fn c1_gb1_seq_widths_and_flags() {
    // seq_w is the smallest of 0, 1, 2, 4, 8 holding seq_max - seq_base.
    for (spread, w) in [
        (0u64, 0u8),
        (1, 1),
        (255, 1),
        (256, 2),
        (65_535, 2),
        (65_536, 4),
        (u64::from(u32::MAX), 4),
        (u64::from(u32::MAX) + 1, 8),
        (MAX_SEQ - 1, 8),
    ] {
        let entries = vec![val(b"k1", 1 + spread, b"a"), val(b"k2", 1, b"b")];
        let got = build_block(&entries);
        assert_eq!(got[8], w, "seq_w for spread {spread}");
        let seq_off = u32::from_le_bytes(got[0x0C..0x10].try_into().unwrap());
        if w == 0 {
            assert_eq!(seq_off, 0, "seq_off must be 0 when seq_w = 0");
        }
        check_against_oracle(&entries, &format!("seq spread {spread}"));
    }
    // UNIQUE_KEYS and ALL_PLAIN.
    let plain = vec![val(b"aaaa1", 3, b"x"), val(b"bbbb2", 2, b"y")];
    assert_eq!(build_block(&plain)[2], 0b011);
    let short = vec![val(b"aa", 3, b"x"), val(b"bbbb2", 2, b"y")];
    assert_eq!(build_block(&short)[2], 0b001, "valid < 4 clears ALL_PLAIN");
    let tomb_entries = vec![val(b"aaaa1", 3, b"x"), tomb(b"bbbb2", 2)];
    assert_eq!(
        build_block(&tomb_entries)[2],
        0b001,
        "tombstone clears ALL_PLAIN"
    );
    let dup = vec![
        val(b"aaaa1", 3, b"x"),
        val(b"aaaa1", 2, b"y"),
        val(b"bbbb2", 1, b"z"),
    ];
    assert_eq!(
        build_block(&dup)[2],
        0b010,
        "repeated key clears UNIQUE_KEYS"
    );
    for (i, set) in [plain, short, tomb_entries, dup].iter().enumerate() {
        check_against_oracle(set, &format!("flags case {i}"));
    }
}

#[test]
fn c1_block_builder_is_reusable_after_finish() {
    let a = golden_narrow_entries();
    let mut b = BlockBuilder::new();
    for e in &a {
        b.add(&e.key, e.seq, e.kind, &e.value);
    }
    assert_eq!(b.len(), 16);
    assert!(!b.is_empty());
    assert!(b.estimated_size() > 0);
    let first = b.finish();
    assert!(b.is_empty());
    for e in &a {
        b.add(&e.key, e.seq, e.kind, &e.value);
    }
    assert_eq!(b.finish(), first);
}

// ─────────────────────── C1: GB1 load checks ───────────────────────

#[test]
fn c1_gb1_header_checked_on_load() {
    let good = golden_narrow_bytes();
    assert!(BlockReader::parse(&good).is_ok());
    let mutate = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = good.clone();
        f(&mut b);
        b
    };
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("layout 2", mutate(&|b| b[0] = 2)),
        ("layout 0", mutate(&|b| b[0] = 0)),
        ("kind 2", mutate(&|b| b[1] = 2)),
        (
            "n = 0",
            mutate(&|b| b[4..6].copy_from_slice(&0u16.to_le_bytes())),
        ),
        (
            "n = 257",
            mutate(&|b| b[4..6].copy_from_slice(&257u16.to_le_bytes())),
        ),
        ("seq_w = 3", mutate(&|b| b[8] = 3)),
        ("seq_w = 5", mutate(&|b| b[8] = 5)),
        ("seq_w = 16", mutate(&|b| b[8] = 16)),
        (
            "kheap past end",
            mutate(&|b| b[0x18..0x1C].copy_from_slice(&1000u32.to_le_bytes())),
        ),
        (
            "vheap past end",
            mutate(&|b| b[0x20..0x24].copy_from_slice(&41u32.to_le_bytes())),
        ),
        (
            "vheap_off past end",
            mutate(&|b| b[0x1C..0x20].copy_from_slice(&u32::MAX.to_le_bytes())),
        ),
        (
            "vend_off past end",
            mutate(&|b| b[0x10..0x14].copy_from_slice(&0x190u32.to_le_bytes())),
        ),
        (
            "seq_off past end",
            mutate(&|b| b[0x0C..0x10].copy_from_slice(&0x18Fu32.to_le_bytes())),
        ),
        ("cut to header", good[..0x40].to_vec()),
        ("cut to hints", good[..0x80].to_vec()),
        ("cut by one", good[..good.len() - 1].to_vec()),
        ("empty", Vec::new()),
    ];
    for (name, bytes) in cases {
        let r = catch_unwind(AssertUnwindSafe(|| BlockReader::parse(&bytes).is_err()));
        assert!(
            matches!(r, Ok(true)),
            "{name}: parse must return Err (got {r:?})"
        );
    }
}

/// Runs every reader operation; returns normally whether or not they fail.
fn exercise_block(bytes: &[u8], probes: &[Vec<u8>]) {
    if let Ok(r) = BlockReader::parse(bytes) {
        let n = r.len();
        assert!(n <= 256, "parsed n {n} > 256");
        for i in 0..n {
            let _ = r.entry(i);
        }
        for p in probes {
            if let Ok(pos) = r.seek(p) {
                assert!(pos <= n, "seek {pos} > n {n}");
            }
            let _ = r.get(p, MAX_SEQ);
            let _ = r.get(p, 1);
        }
    }
}

#[test]
fn c6_corrupt_block_never_panics() {
    let mut rng = SimRng::new(7);
    let blocks = [
        golden_narrow_bytes(),
        build_block(&random_block_entries(&mut rng, 40, 2)),
        build_block(&random_block_entries(&mut rng, 33, 3)),
    ];
    for (bi, good) in blocks.iter().enumerate() {
        let entries: Vec<Entry> = {
            let r = BlockReader::parse(good).expect("valid block parses");
            (0..r.len()).map(|i| r.entry(i).unwrap()).collect()
        };
        let mut probes: Vec<Vec<u8>> = entries.iter().map(|e| e.key.clone()).collect();
        probes.extend([vec![], vec![0xFF; 9], b"user:k\0".to_vec()]);
        let mut cases: Vec<(String, Vec<u8>)> = Vec::new();
        for pos in 0..good.len() {
            for mask in [0x01u8, 0x80, 0xFF] {
                let mut b = good.clone();
                b[pos] ^= mask;
                cases.push((format!("block {bi} byte {pos:#x} ^ {mask:#04x}"), b));
            }
        }
        for len in 0..good.len() {
            cases.push((format!("block {bi} cut to {len}"), good[..len].to_vec()));
        }
        for (name, bytes) in cases {
            let r = catch_unwind(AssertUnwindSafe(|| exercise_block(&bytes, &probes)));
            assert!(r.is_ok(), "{name}: reader panicked");
        }
    }
    // Random garbage of block-ish sizes.
    for seed in 0..200u64 {
        let mut rng = SimRng::new(seed);
        let len = rng.below(600) as usize;
        let mut b: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        if len >= 8 && rng.chance(1, 2) {
            b[0] = 1;
            b[1] = 0;
            b[4] = rng.below(17) as u8;
            b[5] = 0;
            b[8] = [0u8, 1, 2, 4, 8][rng.below(5) as usize];
        }
        let r = catch_unwind(AssertUnwindSafe(|| {
            exercise_block(&b, &[vec![], b"abc".to_vec()])
        }));
        assert!(r.is_ok(), "seed {seed}: reader panicked on garbage");
    }
}

// ───────────────── C2 + C7: block seek and get vs a model ─────────────────

/// Probe keys around `entries`: every key, neighbours of each key, and extremes.
fn probe_keys(rng: &mut SimRng, entries: &[Entry]) -> Vec<Vec<u8>> {
    let mut p: BTreeSet<Vec<u8>> = BTreeSet::new();
    p.insert(vec![]);
    p.insert(vec![0x00]);
    p.insert(vec![0xFF; 4]);
    p.insert(vec![0xFF; 12]);
    for e in entries {
        let k = &e.key;
        p.insert(k.clone());
        let mut a = k.clone();
        a.push(0);
        p.insert(a);
        let mut a = k.clone();
        a.push(0xFF);
        p.insert(a);
        if let Some((&last, init)) = k.split_last() {
            p.insert(init.to_vec());
            if last > 0 {
                let mut d = k.clone();
                *d.last_mut().unwrap() = last - 1;
                p.insert(d);
            }
            if last < 0xFF {
                let mut d = k.clone();
                *d.last_mut().unwrap() = last + 1;
                p.insert(d);
            }
        }
    }
    for _ in 0..32 {
        let shape = rng.below(SHAPES);
        p.insert(random_key(rng, shape));
    }
    p.into_iter().collect()
}

fn random_bytes(rng: &mut SimRng, alphabet: &[u8], len: usize) -> Vec<u8> {
    (0..len)
        .map(|_| alphabet[rng.below(alphabet.len() as u64) as usize])
        .collect()
}

/// A random user key of one of several shapes.
fn random_key(rng: &mut SimRng, shape: u64) -> Vec<u8> {
    match shape {
        // Short keys over an alphabet with 00 and FF: empty keys, keys shorter
        // than a head, zero-padding collisions, FF heads.
        0 => {
            let len = rng.below(8) as usize;
            random_bytes(rng, &[0x00, 0x01, 0x61, 0xFE, 0xFF], len)
        }
        // A long shared prefix.
        1 => {
            let mut k = vec![b'P'; 48];
            let len = rng.below(8) as usize;
            k.extend(random_bytes(rng, &[0x00, 0x61, 0x62, 0xFF], len));
            k
        }
        // Many equal heads ("tie!") with sentinels that keep cp_len at 0.
        2 => match rng.below(16) {
            0 => vec![rng.below(3) as u8],
            1 => vec![0xFF; 1 + rng.below(6) as usize],
            _ => {
                let mut k = b"tie!".to_vec();
                let len = rng.below(4) as usize;
                k.extend(random_bytes(rng, &[0x00, 0x30, 0x31, 0xFF], len));
                k
            }
        },
        // FF-heavy keys: heads equal to the padding value.
        3 => {
            let len = rng.below(10) as usize;
            random_bytes(rng, &[0xFE, 0xFF], len)
        }
        // 8-byte big-endian integers.
        4 => rng.next_u64().to_be_bytes().to_vec(),
        // Anything, up to 40 bytes.
        _ => {
            let len = rng.below(41) as usize;
            (0..len).map(|_| rng.next_u64() as u8).collect()
        }
    }
}

const SHAPES: u64 = 6;

/// `n` entries in internal order: distinct random keys of `shape`, some with
/// several versions, some tombstones.
fn random_block_entries(rng: &mut SimRng, n: usize, shape: u64) -> Vec<Entry> {
    let spread = [0u64, 200, 60_000, 1 << 30, 1 << 50][rng.below(5) as usize];
    let base = 1 + rng.below(1 << 40);
    let mut used: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut out: Vec<Entry> = Vec::new();
    let mut tries = 0;
    while out.len() < n {
        tries += 1;
        assert!(tries < 100_000, "key shape {shape} cannot supply {n} keys");
        let key = random_key(rng, shape);
        if !used.insert(key.clone()) {
            continue;
        }
        let mut versions = if spread > 0 && rng.chance(1, 4) {
            2 + rng.below(20) as usize
        } else {
            1
        };
        versions = versions.min(n - out.len());
        let mut seqs: BTreeSet<u64> = BTreeSet::new();
        while seqs.len() < versions {
            seqs.insert(
                base + if spread == 0 {
                    0
                } else {
                    rng.below(spread + 1)
                },
            );
        }
        for s in seqs {
            if rng.chance(1, 5) {
                out.push(tomb(&key, s));
            } else {
                let len = rng.below(25) as usize;
                let v: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
                out.push(val(&key, s, &v));
            }
        }
    }
    sort_internal(&mut out);
    out
}

/// Builds a block from `entries` and checks every reader operation against
/// the model, under every available SIMD level.
fn check_block(entries: &[Entry], probes: &[Vec<u8>], ctx: &str) {
    assert_internal_order(entries);
    let bytes = build_block(entries);
    let mut snaps: BTreeSet<Seq> = [0, 1, MAX_SEQ].into_iter().collect();
    for e in entries {
        snaps.extend([e.seq - 1, e.seq, e.seq + 1]);
    }
    for k in all_kernels() {
        let lvl = k.level();
        let r = BlockReader::parse_with_kernels(&bytes, k)
            .unwrap_or_else(|e| panic!("{ctx} [{lvl}]: parse: {e}"));
        assert_eq!(r.len(), entries.len(), "{ctx} [{lvl}]: len");
        for (i, e) in entries.iter().enumerate() {
            let got = r
                .entry(i)
                .unwrap_or_else(|err| panic!("{ctx} [{lvl}]: entry {i}: {err}"));
            assert_eq!(&got, e, "{ctx} [{lvl}]: entry {i}");
        }
        for p in probes {
            let want = model_seek(entries, p);
            let got = r
                .seek(p)
                .unwrap_or_else(|e| panic!("{ctx} [{lvl}]: seek: {e}"));
            assert_eq!(got, want, "{ctx} [{lvl}]: seek({})", hex(p));
            // Point gets: every snapshot that matters for this key, plus extremes.
            let key_snaps: Vec<Seq> = if entries.iter().any(|e| e.key == *p) {
                snaps
                    .iter()
                    .copied()
                    .filter(|s| {
                        *s == 0
                            || *s == MAX_SEQ
                            || entries
                                .iter()
                                .any(|e| e.key == *p && e.seq.abs_diff(*s) <= 1)
                    })
                    .collect()
            } else {
                vec![0, 1, MAX_SEQ]
            };
            for s in key_snaps {
                let want = model_get(entries, p, s);
                let got = r
                    .get(p, s)
                    .unwrap_or_else(|e| panic!("{ctx} [{lvl}]: get: {e}"));
                assert_eq!(got, want, "{ctx} [{lvl}]: get({}, {s})", hex(p));
            }
        }
    }
}

#[test]
fn c2_c7_block_differential_random() {
    let sizes = [1usize, 2, 15, 16, 17, 31, 32, 33, 128, 255, 256];
    for seed in seeds() {
        let mut rng = SimRng::new(0xB10C_0000 + seed);
        let shape = seed % SHAPES;
        let n = if seed % 2 == 0 {
            sizes[(seed / 2) as usize % sizes.len()]
        } else {
            1 + rng.below(256) as usize
        };
        let entries = random_block_entries(&mut rng, n, shape);
        let probes = probe_keys(&mut rng, &entries);
        check_block(
            &entries,
            &probes,
            &format!("seed {seed} (GLUON_TABLE_SEED={seed}), shape {shape}, n {n}"),
        );
    }
}

fn check_block_named(entries: Vec<Entry>, ctx: &str) {
    let mut rng = SimRng::new(1);
    let probes = probe_keys(&mut rng, &entries);
    check_block(&entries, &probes, ctx);
}

#[test]
fn c2_block_sizes_1_15_16_17_256() {
    for n in [1usize, 15, 16, 17, 256] {
        let entries: Vec<Entry> = (0..n)
            .map(|i| val(format!("key-{:05}", i * 7).as_bytes(), 1 + i as u64, b"v"))
            .collect();
        check_block_named(entries, &format!("{n} entries"));
    }
    // One-entry blocks of awkward keys.
    for k in [
        &b""[..],
        b"\0",
        b"a",
        b"\xFF\xFF\xFF\xFF",
        b"\xFF\xFF\xFF\xFF\xFF\xFF",
    ] {
        check_block_named(vec![val(k, 9, b"only")], &format!("single {}", hex(k)));
    }
}

#[test]
fn c2_block_empty_key() {
    check_block_named(
        vec![
            val(b"", 9, b"e9"),
            tomb(b"", 5),
            val(b"", 2, b"e2"),
            val(b"\0", 3, b"z"),
            val(b"\0\0\0\0", 3, b"zzzz"),
            val(b"a", 4, b"a"),
        ],
        "empty key",
    );
}

#[test]
fn c2_block_ff_keys_equal_head_pad() {
    // Heads of FF FF FF FF.. equal HEAD_PAD; the tie run looks like it runs
    // into padding lanes and hints. Positions must clamp to n.
    for n_before in [0usize, 5, 12, 15, 16, 31] {
        let mut entries: Vec<Entry> = (0..n_before)
            .map(|i| val(format!("a{i:03}").as_bytes(), 1, b"x"))
            .collect();
        for l in 4..8 {
            entries.push(val(&vec![0xFF; l], 2, &[l as u8]));
        }
        check_block_named(entries, &format!("{n_before} keys then FF keys"));
    }
    // Every key is FF..: cp_len absorbs some of it.
    let entries: Vec<Entry> = (4..20).map(|l| val(&vec![0xFF; l], 3, b"f")).collect();
    check_block_named(entries, "all FF keys, n = 16");
}

#[test]
fn c2_block_keys_shorter_than_head_after_prefix() {
    check_block_named(
        vec![
            val(b"pre", 1, b"0"),
            val(b"pre\0", 1, b"1"),
            val(b"pre\0\0\0\0", 1, b"2"),
            val(b"pre\0\0\0\0\0", 1, b"3"),
            val(b"pre\x01", 1, b"4"),
            val(b"prea", 1, b"5"),
            val(b"preab", 1, b"6"),
            val(b"preab\0\0", 1, b"7"),
            val(b"preab\0\0\0", 1, b"8"),
            val(b"preabc", 1, b"9"),
            val(b"preabcd", 1, b"a"),
            val(b"pre\xFF", 1, b"b"),
        ],
        "short rests",
    );
}

#[test]
fn c2_block_long_shared_prefix() {
    let prefix = vec![0x5A; 2000];
    let entries: Vec<Entry> = (0..40u32)
        .map(|i| {
            let mut k = prefix.clone();
            k.extend(format!("{:03}", i * 3).as_bytes());
            if i % 5 == 0 {
                k.extend([0u8; 9]);
            }
            val(&k, 100, &i.to_le_bytes())
        })
        .collect();
    check_block_named(entries, "2000-byte prefix");
}

#[test]
fn c2_block_tie_runs_cross_group_boundaries() {
    // 50 keys with one head ("aaaa") at positions 10..60, so the run crosses
    // the group boundaries at 16, 32 and 48. Sentinels keep cp_len at 0.
    let mut entries = vec![val(b"0", 1, b"lo")];
    for i in 1..10 {
        entries.push(val(format!("0{i}").as_bytes(), 1, b"x"));
    }
    for i in 0..50 {
        entries.push(val(format!("aaaa{i:03}").as_bytes(), 2, b"t"));
    }
    entries.push(val(b"z", 1, b"hi"));
    check_block_named(entries, "tie run 10..60");

    // Versions of one key form the tie run instead.
    let mut entries = vec![val(b"0", 1, b"lo")];
    for s in (1..=40).rev() {
        entries.push(val(b"same", s, format!("v{s}").as_bytes()));
    }
    entries.push(val(b"z", 1, b"hi"));
    check_block_named(entries, "40 versions of one key");
}

#[test]
fn c2_block_get_e_m1_tie_run_continues_into_next_group() {
    // E-M1: entries 14 and 15 are "aaaa1", "aaaa2"; entry 16 is "aaaa3".
    // get("aaaa3") must not stop at group 0 for want of a tag match.
    let mut entries = vec![val(b"0", 1, b"lo")];
    for i in 1..14 {
        entries.push(val(format!("0{i:02}").as_bytes(), 1, b"x"));
    }
    entries.push(val(b"aaaa1", 1, b"one"));
    entries.push(val(b"aaaa2", 1, b"two"));
    entries.push(val(b"aaaa3", 1, b"three"));
    entries.push(val(b"z", 1, b"hi"));
    assert_eq!(entries[16].key, b"aaaa3");
    let bytes = build_block(&entries);
    for k in all_kernels() {
        let r = BlockReader::parse_with_kernels(&bytes, k).unwrap();
        assert_eq!(
            r.get(b"aaaa3", MAX_SEQ).unwrap(),
            Some((1, Kind::Value, b"three".to_vec())),
            "[{}]",
            k.level()
        );
        assert_eq!(r.seek(b"aaaa3").unwrap(), 16);
    }
    check_block_named(entries, "E-M1 example");
}

#[test]
fn c2_block_shapes_at_every_size() {
    // Each shape at the boundary sizes, a fixed seed per pair.
    for shape in 0..SHAPES {
        for n in [1usize, 15, 16, 17, 256] {
            let mut rng = SimRng::new(shape * 1000 + n as u64);
            let entries = random_block_entries(&mut rng, n, shape);
            let probes = probe_keys(&mut rng, &entries);
            check_block(&entries, &probes, &format!("shape {shape}, n {n}"));
        }
    }
}

// ─────────────────────────── C4: GF1 ───────────────────────────

#[test]
fn c4_salts_match_spec() {
    assert_eq!(SALT, spec::SALTS);
}

#[test]
fn c4_gf1_sizing() {
    for (n, m, want) in [
        (0u64, 10_000u32, 1u32),
        (1, 10_000, 1),
        (25, 10_000, 1), // 250,000 / 256,000
        (26, 10_000, 2), // 260,000 / 256,000
        (256, 1_000, 1), // exactly 256,000
        (257, 1_000, 2),
        (100_000, 10_000, 3907),
        (4, 192_000, 3),
    ] {
        assert_eq!(filter_blocks(n, m), want, "n_keys {n}, millibits {m}");
        assert_eq!(u64::from(want), spec::gf1_blocks(n, u64::from(m)));
    }
}

#[test]
fn c4_gf1_golden_hand_computed() {
    // n_keys 4 at 192,000 millibits: n_blocks = 3.
    //   h = 0                       -> block 0, x = 0: bit 0 of every word
    //   h = 0x0000_0000_8000_0000   -> block 0, x = 2^31: x*SALT = 2^31 (SALT odd), bit 16
    //   h = 0x8000_0000_0000_0001   -> block (2^31 * 3) >> 32 = 1, x = 1: bit SALT[i] >> 27
    //   h = 0xFFFF_FFFF_0000_0001   -> block (0xFFFF_FFFF * 3) >> 32 = 2, x = 1
    // SALT[i] >> 27 = 8, 8, 17, 20, 14, 5, 19, 11.
    let hashes = [
        0u64,
        0x8000_0000,
        0x8000_0000_0000_0001,
        0xFFFF_FFFF_0000_0001,
    ];
    let mut x: Vec<u8> = vec![0x01, 0x01, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00];
    x.extend([0u8; 56]);
    for _ in 0..8 {
        x.extend((1u32 | 1 << 16).to_le_bytes());
    }
    for _ in 0..2 {
        for bit in [8u32, 8, 17, 20, 14, 5, 19, 11] {
            x.extend((1u32 << bit).to_le_bytes());
        }
    }
    assert_eq!(x.len(), 0x40 + 3 * 32);
    assert_eq!(spec::gf1(&hashes, 192_000), x, "oracle vs hand");
    assert_eq!(build_filter(&hashes, 192_000), x);
    // Insertion order does not matter.
    let rev: Vec<u64> = hashes.iter().rev().copied().collect();
    assert_eq!(build_filter(&rev, 192_000), x);
    let f = FilterReader::parse(&x).unwrap();
    assert_eq!(f.n_blocks(), 3);
    for h in hashes {
        assert!(f.may_contain(h), "{h:#x}");
    }
}

/// XXH3-64 (seed 0) of the `GF1` filter over the keys `"key-0".."key-999"`
/// at 10 bits per key, as built by the oracle.
const GF1_GOLDEN: u64 = 10908361179444223340;

#[test]
fn c4_gf1_golden_keys() {
    let hashes: Vec<u64> = (0..1000)
        .map(|i| spec::key_hash(format!("key-{i}").as_bytes()))
        .collect();
    let expected = spec::gf1(&hashes, 10_000);
    assert_eq!(expected.len(), 0x40 + 32 * 40); // ceil(10,000,000 / 256,000) = 40
    assert_eq!(xxh3(&expected, 0), GF1_GOLDEN, "oracle golden hash");
    let got = build_filter(&hashes, 10_000);
    assert_bytes_eq(&got, &expected, &[], "GF1, 1000 keys");
    let mut shuffled = hashes.clone();
    let mut rng = SimRng::new(3);
    for i in (1..shuffled.len()).rev() {
        shuffled.swap(i, rng.below(i as u64 + 1) as usize);
    }
    assert_eq!(build_filter(&shuffled, 10_000), got, "order-independent");
}

#[test]
fn c4_gf1_no_false_negatives_and_fpr_at_10_bits() {
    let n = 100_000;
    let hashes: Vec<u64> = (0..n)
        .map(|i| spec::key_hash(format!("present-{i}").as_bytes()))
        .collect();
    let bytes = build_filter(&hashes, 10_000);
    assert_bytes_eq(&bytes, &spec::gf1(&hashes, 10_000), &[], "GF1, 100k keys");
    let f = FilterReader::parse(&bytes).unwrap();
    assert_eq!(f.n_blocks(), 3907);
    for (i, h) in hashes.iter().enumerate() {
        assert!(f.may_contain(*h), "false negative for key {i}");
    }
    let fp = (0..n)
        .filter(|i| f.may_contain(spec::key_hash(format!("absent-{i}").as_bytes())))
        .count();
    let rate = fp as f64 / n as f64;
    assert!(
        (0.005..=0.025).contains(&rate),
        "false-positive rate {rate:.4} outside [0.005, 0.025]"
    );
}

#[test]
fn c4_gf1_bad_headers_are_errors() {
    let good = spec::gf1(&[1, 2, 3], 10_000);
    assert!(FilterReader::parse(&good).is_ok());
    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut b = good.clone();
    b[0] = 2;
    cases.push(("layout 2", b));
    let mut b = good.clone();
    b[1] = 2;
    cases.push(("hash 2", b));
    let mut b = good.clone();
    b[4..8].copy_from_slice(&0u32.to_le_bytes());
    cases.push(("n_blocks 0", b));
    let mut b = good.clone();
    b[4..8].copy_from_slice(&2u32.to_le_bytes());
    cases.push(("n_blocks past end", b));
    let mut b = good.clone();
    b[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    cases.push(("n_blocks u32::MAX", b));
    for len in [0usize, 4, 8, 0x3F, 0x40, 0x5F] {
        cases.push(("truncated", good[..len].to_vec()));
    }
    for (name, bytes) in cases {
        let r = catch_unwind(AssertUnwindSafe(|| FilterReader::parse(&bytes).is_err()));
        assert!(
            matches!(r, Ok(true)),
            "{name} ({} bytes): must be Err",
            bytes.len()
        );
    }
}

// ─────────────────────── table file parsing (spec) ───────────────────────

const TRAILER: usize = 16;
const FOOTER: usize = 64;

#[derive(Debug)]
struct IndexEntry {
    key: Vec<u8>,
    seq: u64,
    offset: u64,
    len: u32,
}

#[derive(Debug)]
struct ParsedTable {
    data_blocks: Vec<Vec<u8>>,
    filter: Vec<u8>,
    index: Vec<IndexEntry>,
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// Checks a block trailer at `t` for a payload `file[p..t]`.
fn trailer_ok(file: &[u8], p: usize, t: usize, block_type: u8) -> bool {
    if t + TRAILER > file.len() || p > t {
        return false;
    }
    let tr = &file[t..t + TRAILER];
    let mut hashed = file[p..t].to_vec();
    hashed.extend_from_slice(&tr[..8]);
    tr[0] == block_type
        && tr[1] == 0
        && tr[2..4] == [0, 0]
        && u32_at(tr, 4) as usize == t - p
        && u64_at(tr, 8) == xxh3(&hashed, spec::SEED_FILE)
}

/// The payload of the block at `off` described by a handle length `len`, and
/// the offset just past its trailer. P3 leaves open whether `len` counts the
/// trailer, so either reading is accepted (a 64-bit checksum decides).
fn framed(file: &[u8], off: u64, len: u64, block_type: u8, what: &str) -> (Vec<u8>, usize) {
    let (off, len) = (off as usize, len as usize);
    if trailer_ok(file, off, off + len, block_type) {
        return (file[off..off + len].to_vec(), off + len + TRAILER);
    }
    if len >= TRAILER && trailer_ok(file, off, off + len - TRAILER, block_type) {
        return (file[off..off + len - TRAILER].to_vec(), off + len);
    }
    panic!("{what}: no valid type-{block_type} trailer for handle ({off}, {len})");
}

fn read_varint(b: &[u8], pos: &mut usize) -> u64 {
    let mut v = 0u64;
    for i in 0..10 {
        let byte = b[*pos];
        *pos += 1;
        v |= u64::from(byte & 0x7F) << (7 * i);
        if byte & 0x80 == 0 {
            assert!(i == 0 || byte != 0, "non-canonical varint");
            return v;
        }
    }
    panic!("varint too long");
}

/// Parses a table file by the P3 layout and checks every framing rule:
/// footer, trailers, block order and contiguity.
fn parse_table_file(file: &[u8], number: u64) -> ParsedTable {
    assert!(file.len() >= FOOTER, "file shorter than a footer");
    let f = &file[file.len() - FOOTER..];
    assert_eq!(&f[0..8], b"GLUONTBL", "footer magic");
    assert_eq!(u32_at(f, 0x08), 1, "footer version");
    assert_eq!(u32_at(f, 0x0C), 0, "footer flags");
    assert_eq!(u64_at(f, 0x30), number, "footer file number");
    assert_eq!(
        u64_at(f, 0x38),
        xxh3(&f[..0x38], spec::SEED_FILE),
        "footer checksum"
    );
    let (filter_off, filter_len) = (u64_at(f, 0x10), u64_at(f, 0x18));
    let (index_off, index_len) = (u64_at(f, 0x20), u64_at(f, 0x28));

    let (index_payload, index_end) = framed(file, index_off, index_len, 2, "index");
    assert_eq!(
        index_end,
        file.len() - FOOTER,
        "index block must end at the footer"
    );
    let (filter, filter_end) = framed(file, filter_off, filter_len, 3, "filter");
    assert_eq!(
        filter_end as u64, index_off,
        "filter block must end at the index block"
    );

    let mut index = Vec::new();
    let mut pos = 0;
    while pos < index_payload.len() {
        let klen = read_varint(&index_payload, &mut pos) as usize;
        let key = index_payload[pos..pos + klen].to_vec();
        pos += klen;
        let seq = u64_at(&index_payload, pos);
        let offset = u64_at(&index_payload, pos + 8);
        let len = u32_at(&index_payload, pos + 16);
        pos += 20;
        index.push(IndexEntry {
            key,
            seq,
            offset,
            len,
        });
    }
    assert_eq!(
        pos,
        index_payload.len(),
        "index entries must fill the payload"
    );

    let mut data_blocks = Vec::new();
    let mut expect_off = 0usize;
    for (i, h) in index.iter().enumerate() {
        assert_eq!(h.offset as usize, expect_off, "data block {i} offset");
        let (payload, end) = framed(
            file,
            h.offset,
            u64::from(h.len),
            1,
            &format!("data block {i}"),
        );
        data_blocks.push(payload);
        expect_off = end;
    }
    assert_eq!(
        expect_off as u64, filter_off,
        "filter must follow the last data block"
    );
    ParsedTable {
        data_blocks,
        filter,
        index,
    }
}

fn block_n(payload: &[u8]) -> usize {
    usize::from(u16::from_le_bytes([payload[4], payload[5]]))
}

// ─────────────────────── table helpers ───────────────────────

fn new_fs() -> (SimFs, Arc<dyn Fs>) {
    let sim = SimFs::new();
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    fs.create_dir_all(Path::new("db")).unwrap();
    (sim, fs)
}

fn write_table(
    fs: &Arc<dyn Fs>,
    number: u64,
    opts: TableOptions,
    entries: &[Entry],
) -> (PathBuf, TableMeta) {
    assert_internal_order(entries);
    let path = PathBuf::from(format!("db/{number:016x}.gtb"));
    let mut b = TableBuilder::new(fs, &path, number, opts).expect("TableBuilder::new");
    for e in entries {
        b.add(&e.key, e.seq, e.kind, &e.value).expect("add");
    }
    let meta = b.finish().expect("finish");
    (path, meta)
}

fn read_all(t: &Arc<Table>) -> gluon_storage::Result<Vec<Entry>> {
    let mut it = t.iter();
    let mut out = Vec::new();
    while let Some(e) = it.next()? {
        out.push(e);
    }
    Ok(out)
}

fn opts(block_bytes: usize) -> TableOptions {
    TableOptions {
        block_bytes,
        ..TableOptions::default()
    }
}

/// Distinct user keys in order.
fn distinct_keys(entries: &[Entry]) -> Vec<Vec<u8>> {
    let mut ks: Vec<Vec<u8>> = entries.iter().map(|e| e.key.clone()).collect();
    ks.dedup();
    ks
}

// ───────────────── C1, C4, C5: table layout, byte-exact ─────────────────

/// 130 keys x 4 versions = 520 entries: blocks of 256, 256 and 8 entries,
/// every block cut on a key boundary.
fn layout_entries() -> Vec<Entry> {
    let mut v = Vec::new();
    for k in 0..130u32 {
        let key = format!("key{:05}", k * 3).into_bytes();
        for s in (1..=4u64).rev() {
            let seq = 10 + u64::from(k) * 4 + s;
            if s == 2 {
                v.push(tomb(&key, seq));
            } else {
                v.push(val(&key, seq, format!("{k}.{s}").as_bytes()));
            }
        }
    }
    v
}

/// XXH3-64 (seed 0) of the whole table file built from `layout_entries()`
/// with default options and file number 7.
// GOLDEN: filled from the implementer's first green run (slice 002); every
// data block and the filter are checked byte-exact against the oracle above.
const TABLE_GOLDEN: u64 = 1436339804832286492;

#[test]
fn c1_c4_c5_table_layout_is_byte_exact() {
    let (_sim, fs) = new_fs();
    let entries = layout_entries();
    let (path, meta) = write_table(&fs, 7, TableOptions::default(), &entries);
    let file = fs.read_all(&path).unwrap();
    let parsed = parse_table_file(&file, 7);

    // Cut at 256 entries (these blocks are well under 8 KiB).
    let ns: Vec<usize> = parsed.data_blocks.iter().map(|b| block_n(b)).collect();
    assert_eq!(ns, vec![256, 256, 8], "entries per data block");

    // Each data block is the GB1 encoding of its entries.
    let mut at = 0;
    for (i, payload) in parsed.data_blocks.iter().enumerate() {
        let slice = &entries[at..at + ns[i]];
        let (expected, open) = spec::gb1(slice);
        assert_bytes_eq(payload, &expected, &open, &format!("data block {i}"));
        let last = slice.last().unwrap();
        assert_eq!(
            parsed.index[i].key, last.key,
            "index key {i}: last user key"
        );
        assert_eq!(parsed.index[i].seq, last.seq, "index seq {i}: last seq");
        at += ns[i];
    }

    // Filter over distinct user keys (130), not entries (520): n_blocks 6.
    let hashes: Vec<u64> = distinct_keys(&entries)
        .iter()
        .map(|k| spec::key_hash(k))
        .collect();
    let expected_filter = spec::gf1(&hashes, 10_000);
    assert_eq!(u32_at(&expected_filter, 4), 6);
    assert_bytes_eq(&parsed.filter, &expected_filter, &[], "filter block");

    assert_eq!(meta.size, file.len() as u64);
    assert_eq!(xxh3(&file, 0), TABLE_GOLDEN, "whole-file golden");
}

#[test]
fn c5_table_meta() {
    let (_sim, fs) = new_fs();
    let entries = layout_entries();
    let (path, meta) = write_table(&fs, 7, TableOptions::default(), &entries);
    let file_len = fs.read_all(&path).unwrap().len() as u64;
    assert_eq!(
        meta,
        TableMeta {
            number: 7,
            size: file_len,
            smallest: b"key00000".to_vec(),
            largest: b"key00387".to_vec(),
            min_seq: 11,
            max_seq: 10 + 129 * 4 + 4,
            entries: 520,
        }
    );
}

#[test]
fn c5_table_path_format() {
    assert_eq!(
        table_path(Path::new("db"), 0x1234),
        PathBuf::from("db/0000000000001234.gtb")
    );
    assert_eq!(
        table_path(Path::new("x/y"), u64::MAX),
        PathBuf::from("x/y/ffffffffffffffff.gtb")
    );
}

// ─────────────────────── C1: block cut rule ───────────────────────

fn data_block_sizes(fs: &Arc<dyn Fs>, path: &Path, number: u64) -> Vec<(usize, usize)> {
    let file = fs.read_all(path).unwrap();
    parse_table_file(&file, number)
        .data_blocks
        .iter()
        .map(|b| (block_n(b), b.len()))
        .collect()
}

#[test]
fn c1_block_cut_at_256_entries() {
    let (_sim, fs) = new_fs();
    let entries: Vec<Entry> = (0..600u32)
        .map(|i| val(format!("k{i:04}").as_bytes(), 5, b"v"))
        .collect();
    let (path, _) = write_table(&fs, 1, TableOptions::default(), &entries);
    let ns: Vec<usize> = data_block_sizes(&fs, &path, 1)
        .iter()
        .map(|x| x.0)
        .collect();
    assert_eq!(ns, vec![256, 256, 88]);
}

#[test]
fn c1_block_cut_oversized_entries_one_per_block() {
    // Each entry alone exceeds the 8 KiB target, so each is its own block
    // under either reading of the cut rule.
    let (_sim, fs) = new_fs();
    let entries: Vec<Entry> = (0..5u8)
        .map(|i| val(&[b'k', i], 1, &vec![i; 9000]))
        .collect();
    let (path, _) = write_table(&fs, 2, TableOptions::default(), &entries);
    let ns: Vec<usize> = data_block_sizes(&fs, &path, 2)
        .iter()
        .map(|x| x.0)
        .collect();
    assert_eq!(ns, vec![1; 5]);
}

#[test]
fn c1_block_cut_at_target_size() {
    // 200-byte values: the size target, not the count, cuts. Whether the entry
    // crossing the target stays in the block is open (D-M6), so the bounds
    // allow one entry of slack either way.
    for target in [1024usize, 4096, 8192] {
        let (_sim, fs) = new_fs();
        let entries: Vec<Entry> = (0..300u32)
            .map(|i| {
                val(
                    format!("key{i:05}").as_bytes(),
                    1 + u64::from(i),
                    &[7u8; 200],
                )
            })
            .collect();
        let (path, _) = write_table(&fs, 3, opts(target), &entries);
        let blocks = data_block_sizes(&fs, &path, 3);
        assert!(blocks.len() > 1, "target {target}: one block");
        let slack = 400;
        for (i, &(n, len)) in blocks.iter().enumerate() {
            assert!(n < 256, "target {target}: block {i} has {n} entries");
            assert!(
                len <= target + slack,
                "target {target}: block {i} is {len} bytes"
            );
            if i + 1 < blocks.len() {
                assert!(
                    len + slack >= target,
                    "target {target}: block {i} cut early at {len} bytes"
                );
            }
        }
    }
}

// ───────────────────── C5 + C7: table round trip vs a model ─────────────────────

fn random_table_entries(rng: &mut SimRng, n_keys: usize) -> Vec<Entry> {
    let mut used: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut out = Vec::new();
    // Edge keys always present.
    for k in [
        vec![],
        vec![0xFF; 4],
        vec![0xFF; 5],
        vec![0xFF; 11],
        vec![0x00],
        b"\0\0\0\0".to_vec(),
    ] {
        used.insert(k);
    }
    while used.len() < n_keys {
        let shape = rng.below(SHAPES);
        used.insert(random_key(rng, shape));
    }
    let mut seq = 1 + rng.below(1000);
    for key in used {
        let versions = if rng.chance(1, 10) {
            2 + rng.below(40)
        } else {
            1
        };
        let mut vs = Vec::new();
        for _ in 0..versions {
            seq += 1 + rng.below(3);
            if rng.chance(1, 6) {
                vs.push(tomb(&key, seq));
            } else {
                let len = if rng.chance(1, 400) {
                    66_000 + rng.below(1000) as usize // forces a WIDE block
                } else {
                    rng.below(60) as usize
                };
                let v: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
                vs.push(val(&key, seq, &v));
            }
        }
        vs.reverse();
        out.extend(vs);
    }
    // Keys arrive sorted; seqs within a key are descending.
    assert_internal_order(&out);
    out
}

/// Checks get, seek, iteration and the filter of `table` against `entries`.
fn check_table(table: &Arc<Table>, entries: &[Entry], probes: &[Vec<u8>], ctx: &str) {
    let all = read_all(table).unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
    assert_eq!(all.len(), entries.len(), "{ctx}: iter length");
    for (i, (g, w)) in all.iter().zip(entries).enumerate() {
        assert_eq!(g, w, "{ctx}: iter entry {i}");
    }
    for k in distinct_keys(entries) {
        assert!(
            table.may_contain(spec::key_hash(&k)),
            "{ctx}: filter false negative {}",
            hex(&k)
        );
    }
    for p in probes {
        let mut snaps = vec![0, 1, MAX_SEQ];
        for e in entries.iter().filter(|e| e.key == *p) {
            snaps.extend([e.seq - 1, e.seq, e.seq + 1]);
        }
        for s in snaps {
            let got = table
                .get(p, s)
                .unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
            assert_eq!(got, model_get(entries, p, s), "{ctx}: get({}, {s})", hex(p));
        }
        let mut it = table.iter();
        it.seek(p).unwrap_or_else(|e| panic!("{ctx}: seek: {e}"));
        let lb = model_seek(entries, p);
        for j in 0..3 {
            let got = it.next().unwrap_or_else(|e| panic!("{ctx}: next: {e}"));
            assert_eq!(
                got.as_ref(),
                entries.get(lb + j),
                "{ctx}: seek({}) + {j}",
                hex(p)
            );
        }
    }
}

#[test]
fn c5_c7_table_differential_random() {
    for seed in seeds() {
        let mut rng = SimRng::new(0x7AB1_E000 + seed);
        let n_keys = 50 + rng.below(700) as usize;
        let block_bytes = [256usize, 1024, 4096, 8192][rng.below(4) as usize];
        let entries = random_table_entries(&mut rng, n_keys);
        let ctx = format!(
            "seed {seed} (GLUON_TABLE_SEED={seed}), {} entries, block_bytes {block_bytes}",
            entries.len()
        );
        let (_sim, fs) = new_fs();
        let number = 100 + seed;
        let (path, meta) = write_table(&fs, number, opts(block_bytes), &entries);
        assert_eq!(meta.entries, entries.len() as u64, "{ctx}: meta.entries");
        let mut probe_rng = SimRng::new(seed);
        let mut probes = probe_keys(&mut probe_rng, &entries);
        // Keep the per-seed cost bounded.
        if probes.len() > 600 {
            let step = probes.len() / 600 + 1;
            probes = probes.into_iter().step_by(step).collect();
        }
        for k in all_kernels() {
            let t = Table::open_with_kernels(&fs, &path, number, k)
                .unwrap_or_else(|e| panic!("{ctx} [{}]: open: {e}", k.level()));
            check_table(&t, &entries, &probes, &format!("{ctx} [{}]", k.level()));
        }
    }
}

#[test]
fn c5_iter_seek_lands_on_lower_bound() {
    let (_sim, fs) = new_fs();
    let entries = layout_entries();
    let (path, _) = write_table(&fs, 9, opts(512), &entries);
    let t = Table::open(&fs, &path, 9).unwrap();
    assert_eq!(read_all(&t).unwrap(), entries);
    // Present keys, keys between, before all and after all.
    for (probe, want) in [
        (b"".to_vec(), Some(0usize)),
        (b"key00000".to_vec(), Some(0)),
        (b"key00001".to_vec(), Some(4)),
        (b"key00003".to_vec(), Some(4)),
        (b"key00387".to_vec(), Some(516)),
        (b"key00388".to_vec(), None),
        (vec![0xFF; 8], None),
    ] {
        let mut it = t.iter();
        it.seek(&probe).unwrap();
        let got = it.next().unwrap();
        assert_eq!(
            got.as_ref(),
            want.map(|i| &entries[i]),
            "seek({})",
            hex(&probe)
        );
    }
    // Seeking again moves the iterator, backwards too.
    let mut it = t.iter();
    it.seek(b"key00300").unwrap();
    it.next().unwrap();
    it.seek(b"key00003").unwrap();
    assert_eq!(it.next().unwrap().as_ref(), Some(&entries[4]));
}

#[test]
fn c7_table_results_identical_under_scalar() {
    let mut rng = SimRng::new(77);
    let entries = random_table_entries(&mut rng, 400);
    let (_sim, fs) = new_fs();
    let (path, _) = write_table(&fs, 5, opts(1024), &entries);
    let probes = probe_keys(&mut rng, &entries);
    let s = Table::open_with_kernels(&fs, &path, 5, scalar()).unwrap();
    for k in all_kernels() {
        let t = Table::open_with_kernels(&fs, &path, 5, k).unwrap();
        for p in &probes {
            for snap in [1, entries[0].seq, MAX_SEQ] {
                assert_eq!(
                    t.get(p, snap).unwrap(),
                    s.get(p, snap).unwrap(),
                    "[{}] get({}, {snap})",
                    k.level(),
                    hex(p)
                );
            }
            let (mut a, mut b) = (t.iter(), s.iter());
            a.seek(p).unwrap();
            b.seek(p).unwrap();
            assert_eq!(
                a.next().unwrap(),
                b.next().unwrap(),
                "[{}] seek({})",
                k.level(),
                hex(p)
            );
        }
    }
}

// ───────────────── C3: many versions across blocks and tables ─────────────────

#[test]
fn c3_versions_span_blocks_and_tables() {
    const K: &[u8] = b"many-versions";
    let version = |s: u64| {
        if s.is_multiple_of(7) {
            tomb(K, s)
        } else {
            val(K, s, format!("v{s}").as_bytes())
        }
    };
    // Three tables, oldest first, each with 300 versions of K between two
    // neighbours. 300 > 256, so K spans blocks even at the default size.
    let ranges = [1u64..=300, 301..=600, 601..=900];
    let mut global: Vec<Entry> = (1..=900).rev().map(version).collect();
    sort_internal(&mut global);
    for block_bytes in [512usize, 8192] {
        let (_sim, fs) = new_fs();
        let mut tables = Vec::new();
        for (ti, r) in ranges.iter().enumerate() {
            let mut es = vec![val(b"many-versionr", *r.start(), b"before")];
            es.extend(r.clone().rev().map(version));
            es.push(val(b"many-versiont", *r.start(), b"after"));
            let number = 10 + ti as u64;
            let (path, _) = write_table(&fs, number, opts(block_bytes), &es);
            let blocks = data_block_sizes(&fs, &path, number);
            assert!(
                blocks.len() >= 2,
                "block_bytes {block_bytes}: K must span blocks"
            );
            let t = Table::open(&fs, &path, number).unwrap();
            tables.push((t, es));
        }
        for snap in 0..=902u64 {
            // Each table alone.
            for (ti, (t, es)) in tables.iter().enumerate() {
                assert_eq!(
                    t.get(K, snap).unwrap(),
                    model_get(es, K, snap),
                    "block_bytes {block_bytes}, table {ti}, snapshot {snap}"
                );
            }
            // Newest table first, as a reader would consult them.
            let mut got = None;
            for (t, _) in tables.iter().rev() {
                if let Some(x) = t.get(K, snap).unwrap() {
                    got = Some(x);
                    break;
                }
            }
            assert_eq!(
                got,
                model_get(&global, K, snap),
                "block_bytes {block_bytes}, snapshot {snap}"
            );
        }
        for (ti, (t, es)) in tables.iter().enumerate() {
            assert_eq!(&read_all(t).unwrap(), es, "table {ti} iteration");
            let mut it = t.iter();
            it.seek(K).unwrap();
            assert_eq!(
                it.next().unwrap().as_ref(),
                Some(&es[1]),
                "table {ti}: seek(K)"
            );
        }
    }
}

// ───────────────────── C5: footer binding and durability ─────────────────────

#[test]
fn c5_open_with_wrong_number_is_corruption() {
    let (_sim, fs) = new_fs();
    let (path, _) = write_table(&fs, 42, TableOptions::default(), &layout_entries());
    assert!(Table::open(&fs, &path, 42).is_ok());
    for wrong in [0u64, 41, 43, 42 | (1 << 63)] {
        match Table::open(&fs, &path, wrong) {
            Err(Error::Corruption(_)) => {}
            other => panic!("open with number {wrong}: expected Corruption, got {other:?}"),
        }
    }
}

#[test]
fn c5_finish_syncs_the_file() {
    // finish syncs the file but not the directory. Once the test syncs the
    // directory, a power loss must leave a complete, readable table.
    let entries = layout_entries();
    for seed in seeds() {
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            let (sim, fs) = new_fs();
            let (path, _) = write_table(&fs, 3, opts(1024), &entries);
            fs.sync_dir(Path::new("db")).unwrap();
            let mut rng = SimRng::new(seed);
            let after: Arc<dyn Fs> = Arc::new(sim.crash(kind, &mut rng));
            let ctx = format!("seed {seed} (GLUON_TABLE_SEED={seed}), {kind:?}");
            let t = Table::open(&after, &path, 3).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
            assert_eq!(
                read_all(&t).unwrap_or_else(|e| panic!("{ctx}: {e}")),
                entries,
                "{ctx}"
            );
        }
    }
}

// ───────────────────── C6: corruption is an error, never a panic ─────────────────────

fn small_table_entries() -> Vec<Entry> {
    let mut v = vec![
        val(b"", 30, b"empty"),
        val(b"alpha", 31, b"a1"),
        tomb(b"alpha", 20),
        val(b"alpha", 10, b"a0"),
        val(b"beta", 12, b"b"),
        val(b"gamma-gamma-gamma", 13, b"g"),
        tomb(b"delta", 14),
        val(b"\xFF\xFF\xFF\xFF", 15, b"ff"),
        val(b"\xFF\xFF\xFF\xFF\x00", 16, b"ff0"),
    ];
    for i in 0..8u8 {
        v.push(val(&[b'm', i], 40 + u64::from(i), &[i; 30]));
    }
    sort_internal(&mut v);
    v
}

/// Opens and reads everything; the first error, if any.
fn read_everything(
    fs: &Arc<dyn Fs>,
    path: &Path,
    number: u64,
    entries: &[Entry],
) -> Result<(), Error> {
    let t = Table::open(fs, path, number)?;
    for e in entries {
        t.get(&e.key, MAX_SEQ)?;
        t.get(&e.key, e.seq)?;
    }
    let mut it = t.iter();
    while it.next()?.is_some() {}
    for e in entries {
        let mut it = t.iter();
        it.seek(&e.key)?;
        it.next()?;
    }
    Ok(())
}

fn expect_err_no_panic(bytes: &[u8], entries: &[Entry], ctx: &str) {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let (_sim, fs) = new_fs();
        let path = PathBuf::from("db/0000000000000005.gtb");
        let mut f = fs.create(&path).unwrap();
        f.append(bytes).unwrap();
        f.sync().unwrap();
        drop(f);
        read_everything(&fs, &path, 5, entries)
    }));
    match r {
        Err(_) => panic!("{ctx}: panicked"),
        Ok(Ok(())) => panic!("{ctx}: open, get and iter all succeeded on a damaged file"),
        Ok(Err(_)) => {}
    }
}

#[test]
fn c6_every_flipped_byte_is_an_error() {
    let entries = small_table_entries();
    let (_sim, fs) = new_fs();
    let (path, _) = write_table(&fs, 5, opts(600), &entries);
    let good = fs.read_all(&path).unwrap();
    let parsed = parse_table_file(&good, 5);
    assert!(parsed.data_blocks.len() >= 3, "want several data blocks");
    // The undamaged file reads cleanly.
    read_everything(&fs, &path, 5, &entries).unwrap();
    for pos in 0..good.len() {
        for mask in [0x01u8, 0xFF] {
            let mut b = good.clone();
            b[pos] ^= mask;
            expect_err_no_panic(
                &b,
                &entries,
                &format!("byte {pos:#x} of {} ^ {mask:#04x}", good.len()),
            );
        }
    }
}

/// Added by the implementer: the same flip loop as
/// `c6_every_flipped_byte_is_an_error`, at a block target that gives this
/// input three data blocks under the cut rule (600 bytes gives two: 16
/// entries in 581 bytes, then one).
#[test]
fn c6_every_flipped_byte_is_an_error_three_blocks() {
    let entries = small_table_entries();
    let (_sim, fs) = new_fs();
    let (path, _) = write_table(&fs, 5, opts(400), &entries);
    let good = fs.read_all(&path).unwrap();
    let parsed = parse_table_file(&good, 5);
    assert_eq!(parsed.data_blocks.len(), 3, "want three data blocks");
    read_everything(&fs, &path, 5, &entries).unwrap();
    for pos in 0..good.len() {
        for mask in [0x01u8, 0xFF] {
            let mut b = good.clone();
            b[pos] ^= mask;
            expect_err_no_panic(
                &b,
                &entries,
                &format!("byte {pos:#x} of {} ^ {mask:#04x}", good.len()),
            );
        }
    }
}

#[test]
fn c6_every_truncation_is_an_error() {
    let entries = small_table_entries();
    let (_sim, fs) = new_fs();
    let (path, _) = write_table(&fs, 5, opts(600), &entries);
    let good = fs.read_all(&path).unwrap();
    for len in 0..good.len() {
        expect_err_no_panic(
            &good[..len],
            &entries,
            &format!("truncated to {len} of {}", good.len()),
        );
    }
}
