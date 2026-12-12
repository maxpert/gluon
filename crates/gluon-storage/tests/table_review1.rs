//! Slice 002, review round 1 regression tests (items 12 to 16 of
//! `the design notes`).
//!
//! - Item 12: exact cut rule; `cp_len` cap at 65,535, with a golden. Since
//!   slice 033 (1 KiB keys engine-wide) the cap is a crafted table, which
//!   the reader must reject as `Corruption`.
//! - Item 13 + 14: hostile blocks whose frame checksum is recomputed, so only
//!   the structural checks can catch them.
//! - Item 16: guardrails G1 (filter density from the `GF1` header) and G2
//!   (zero bytes after the value heap are accepted, anything else is not).
//! - Tie-run sweep (ported from the lookup reviewer's scratch tests).

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::Error;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, MAX_SEQ, Seq};
use gluon_storage::testing::{
    BlockBuilder, BlockReader, Entry, FilterReader, Table, TableBuilder, TableOptions,
    filter_blocks,
};

// ───────────────────────────── helpers ─────────────────────────────

const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
const SEED_TABLE: u64 = u64::from_le_bytes(*b"GLNTABLE");
const FOOTER: usize = 64;

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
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

fn sort_internal(es: &mut Vec<Entry>) {
    es.sort_by(|a, b| a.key.cmp(&b.key).then(b.seq.cmp(&a.seq)));
    es.dedup_by(|a, b| a.key == b.key && a.seq == b.seq);
}

fn kernels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).unwrap())
        .collect()
}

fn model_seek(es: &[Entry], k: &[u8]) -> usize {
    es.partition_point(|e| e.key.as_slice() < k)
}

fn model_get(es: &[Entry], k: &[u8], s: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
    es.iter()
        .find(|e| e.key == k && e.seq <= s)
        .map(|e| (e.seq, e.kind, e.value.clone()))
}

fn build_block(es: &[Entry]) -> Vec<u8> {
    let mut b = BlockBuilder::new();
    for e in es {
        b.add(&e.key, e.seq, e.kind, &e.value);
    }
    b.finish()
}

fn new_fs() -> Arc<dyn Fs> {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("db")).unwrap();
    fs
}

fn opts(block_bytes: usize) -> TableOptions {
    TableOptions {
        block_bytes,
        ..TableOptions::default()
    }
}

fn write_table(fs: &Arc<dyn Fs>, number: u64, o: TableOptions, es: &[Entry]) -> PathBuf {
    let path = PathBuf::from(format!("db/{number:016x}.gtb"));
    let mut b = TableBuilder::new(fs, &path, number, o).unwrap();
    for e in es {
        b.add(&e.key, e.seq, e.kind, &e.value).unwrap();
    }
    b.finish().unwrap();
    path
}

fn read_all(t: &Arc<Table>) -> gluon_storage::Result<Vec<Entry>> {
    let mut it = t.iter();
    let mut out = Vec::new();
    while let Some(e) = it.next()? {
        out.push(e);
    }
    Ok(out)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// A frame of the file: payload at `off`, `len` bytes, trailer after it.
#[derive(Debug, Clone, Copy)]
struct Frame {
    off: usize,
    len: usize,
}

#[derive(Debug)]
struct Layout {
    data: Vec<Frame>,
    filter: Frame,
    index: Frame,
    /// Byte range of each index entry's key inside the file.
    index_keys: Vec<(usize, usize)>,
}

fn read_varint(b: &[u8], pos: &mut usize) -> u64 {
    let mut v = 0u64;
    for i in 0..10 {
        let byte = b[*pos];
        *pos += 1;
        v |= u64::from(byte & 0x7F) << (7 * i);
        if byte & 0x80 == 0 {
            return v;
        }
    }
    panic!("varint too long");
}

/// Locates every frame of a well-formed table (payload-length handles).
fn layout(file: &[u8]) -> Layout {
    let f = &file[file.len() - FOOTER..];
    let filter = Frame {
        off: u64_at(f, 0x10) as usize,
        len: u64_at(f, 0x18) as usize,
    };
    let index = Frame {
        off: u64_at(f, 0x20) as usize,
        len: u64_at(f, 0x28) as usize,
    };
    let mut data = Vec::new();
    let mut index_keys = Vec::new();
    let mut pos = index.off;
    while pos < index.off + index.len {
        let klen = read_varint(file, &mut pos) as usize;
        index_keys.push((pos, pos + klen));
        pos += klen + 8;
        let off = u64_at(file, pos) as usize;
        let len = u32_at(file, pos + 8) as usize;
        pos += 12;
        data.push(Frame { off, len });
    }
    Layout {
        data,
        filter,
        index,
        index_keys,
    }
}

/// Recomputes the trailer checksum of `fr` after its payload was patched.
fn reseal(file: &mut [u8], fr: Frame) {
    let t = fr.off + fr.len;
    let mut hashed = file[fr.off..t].to_vec();
    hashed.extend_from_slice(&file[t..t + 8]);
    let sum = xxh3(&hashed, SEED_FILE);
    file[t + 8..t + 16].copy_from_slice(&sum.to_le_bytes());
}

/// Every reader operation over `entries`; the first error, if any.
fn read_everything(
    fs: &Arc<dyn Fs>,
    path: &Path,
    number: u64,
    entries: &[Entry],
) -> Result<(), Error> {
    let t = Table::open(fs, path, number)?;
    for e in entries {
        t.get(&e.key, MAX_SEQ)?;
        for s in [e.seq.saturating_sub(1), e.seq, e.seq + 1] {
            t.get(&e.key, s)?;
        }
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

/// Writes `bytes` as table 5 and requires some reader operation to fail
/// without panicking.
fn expect_err(bytes: &[u8], entries: &[Entry], ctx: &str) {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let fs = new_fs();
        let path = PathBuf::from("db/0000000000000005.gtb");
        let mut f = fs.create(&path).unwrap();
        f.append(bytes).unwrap();
        f.sync().unwrap();
        drop(f);
        read_everything(&fs, &path, 5, entries)
    }));
    match r {
        Err(_) => panic!("{ctx}: panicked"),
        Ok(Ok(())) => panic!("{ctx}: every operation succeeded on a hostile table"),
        Ok(Err(_)) => {}
    }
}

/// Builds table 5 from `entries`, applies `patch` to data block 0's payload,
/// reseals the frame, and requires an error.
fn hostile_block(entries: &[Entry], ctx: &str, patch: impl Fn(&mut [u8])) {
    let fs = new_fs();
    let path = write_table(&fs, 5, TableOptions::default(), entries);
    let mut file = fs.read_all(&path).unwrap();
    read_everything(&fs, &path, 5, entries).unwrap_or_else(|e| panic!("{ctx}: clean table: {e}"));
    let l = layout(&file);
    let fr = l.data[0];
    patch(&mut file[fr.off..fr.off + fr.len]);
    reseal(&mut file, fr);
    expect_err(&file, entries, ctx);
}

/// Group 0 offsets (narrow blocks).
const HEADS: usize = 0x80;
const KEND: usize = 0x80 + 0x50;
const KINDS: usize = 0x80 + 0x70;

// ───────────────────── item 12: exact cut rule ─────────────────────

/// Sizes of the data blocks of a table: (entries, payload length).
fn data_blocks(fs: &Arc<dyn Fs>, path: &Path) -> Vec<(usize, usize)> {
    let file = fs.read_all(path).unwrap();
    layout(&file)
        .data
        .iter()
        .map(|fr| {
            let p = &file[fr.off..fr.off + fr.len];
            (usize::from(u16::from_le_bytes([p[4], p[5]])), p.len())
        })
        .collect()
}

fn random_entries(rng: &mut SimRng, n_keys: usize) -> Vec<Entry> {
    let mut keys: BTreeSet<Vec<u8>> = BTreeSet::new();
    while keys.len() < n_keys {
        let len = rng.below(20) as usize;
        keys.insert((0..len).map(|_| rng.next_u64() as u8).collect());
    }
    let mut seq = 1;
    let mut out = Vec::new();
    for k in keys {
        let versions = if rng.chance(1, 8) {
            2 + rng.below(30)
        } else {
            1
        };
        let mut vs = Vec::new();
        for _ in 0..versions {
            seq += 1 + rng.below(300);
            let v: Vec<u8> = (0..rng.below(120)).map(|_| rng.next_u64() as u8).collect();
            vs.push(if rng.chance(1, 6) {
                tomb(&k, seq)
            } else {
                val(&k, seq, &v)
            });
        }
        vs.reverse();
        out.extend(vs);
    }
    out
}

#[test]
fn item12_cut_rule_is_exact() {
    // Each block with more than one entry is at most the target, and the
    // next entry would have pushed it over the target unless the block
    // already held 256 entries. Sizes come from encoding the candidate
    // block independently.
    for target in [1usize, 300, 512, 1024, 4096, 8192, 65_536] {
        for seed in 0..8u64 {
            let mut rng = SimRng::new(seed * 31 + target as u64);
            let entries = random_entries(&mut rng, 300);
            let fs = new_fs();
            let path = write_table(&fs, 3, opts(target), &entries);
            let blocks = data_blocks(&fs, &path);
            let mut at = 0;
            for (i, &(n, len)) in blocks.iter().enumerate() {
                let ctx = format!("target {target} seed {seed} block {i}");
                assert_eq!(build_block(&entries[at..at + n]).len(), len, "{ctx}: size");
                assert!(n == 1 || len <= target, "{ctx}: {n} entries in {len} bytes");
                assert!(n <= 256, "{ctx}: {n} entries");
                if n < 256 && at + n < entries.len() {
                    let with_next = build_block(&entries[at..at + n + 1]).len();
                    assert!(
                        with_next > target,
                        "{ctx}: next entry fit ({with_next} <= {target})"
                    );
                }
                at += n;
            }
            assert_eq!(at, entries.len());
        }
    }
}

// ───────────────────── item 12: cp_len cap ─────────────────────
//
// Slice 033 (maintainer ruling on the engine-wide key limit): keys are at
// most 1,024 bytes everywhere, the table layer included. The builder
// refuses a longer key, so the cp_len cap (65,535, reached only by a key
// longer than that) is no longer reachable through it. The cap scenario
// moved to a crafted table: hand-built bytes (below, pinned as written by
// the slice 002 builder when 64 KiB keys were legal) whose only defect is
// a key past the limit. The reader must reject it with `Corruption`, never
// panic.

/// A piece of a crafted file: hex bytes, or a run of one byte.
enum Piece {
    Hex(&'static str),
    Run(u8, usize),
}

fn expand(pieces: &[Piece]) -> Vec<u8> {
    let mut out = Vec::new();
    for p in pieces {
        match p {
            Piece::Hex(h) => {
                let h: String = h.split_whitespace().collect();
                assert!(h.len().is_multiple_of(2), "odd hex");
                for i in (0..h.len()).step_by(2) {
                    out.push(u8::from_str_radix(&h[i..i + 2], 16).unwrap());
                }
            }
            Piece::Run(b, n) => out.resize(out.len() + n, *b),
        }
    }
    out
}

/// Table 77: one data block holding three versions of one 65,536-byte key
/// (65,535 `p` bytes then `q`) at seqs 9 (value "x"), 8 (tombstone) and 7
/// (value "yy"); the common prefix of the block's first and last key is
/// the whole key, capped at 65,535, so each rest is one byte.
fn cp_cap_entries() -> Vec<Entry> {
    let mut k = vec![b'p'; 65_536];
    k[65_535] = b'q';
    vec![val(&k, 9, b"x"), tomb(&k, 8), val(&k, 7, b"yy")]
}

/// XXH3-64 (seed 0) of table 77's data block payload. Pinned from the
/// slice 002 implementation; the fields it depends on are asserted by
/// hand below.
const CP_CAP_GOLDEN: u64 = 17967044564330802880;

/// Every frame checksum and the footer checksum of `file` verify, and the
/// footer names `number`: the file is a well-formed table but for what
/// its entries hold.
fn check_frames(file: &[u8], number: u64, ctx: &str) -> Layout {
    let f = &file[file.len() - FOOTER..];
    assert_eq!(&f[..8], b"GLUONTBL", "{ctx}: footer magic");
    assert_eq!(
        u64_at(f, 0x38),
        xxh3(&f[..0x38], SEED_FILE),
        "{ctx}: footer checksum"
    );
    assert_eq!(u64_at(f, 0x30), number, "{ctx}: footer file number");
    let l = layout(file);
    let frames: Vec<Frame> = l.data.iter().copied().chain([l.filter, l.index]).collect();
    for fr in frames {
        let t = fr.off + fr.len;
        assert_eq!(
            u64_at(file, t + 8),
            xxh3(&file[fr.off..t + 8], SEED_FILE),
            "{ctx}: frame at {} checksum",
            fr.off
        );
    }
    l
}

/// Opens table `number` holding `bytes` and runs every reader operation
/// over `keys`; requires `Corruption` from one of them, and no panic.
fn expect_corruption(bytes: &[u8], number: u64, keys: &[Vec<u8>], ctx: &str) {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let fs = new_fs();
        let path = PathBuf::from(format!("db/{number:016x}.gtb"));
        let mut f = fs.create(&path).unwrap();
        f.append(bytes).unwrap();
        f.sync().unwrap();
        drop(f);
        let run = || -> Result<(), Error> {
            let t = Table::open(&fs, &path, number)?;
            for k in keys {
                for s in [0, 7, 8, 9, MAX_SEQ] {
                    t.get(k, s)?;
                }
                let mut it = t.iter();
                it.seek(k)?;
                it.next()?;
            }
            read_all(&t)?;
            Ok(())
        };
        run()
    }));
    match r {
        Err(_) => panic!("{ctx}: panicked"),
        Ok(Err(Error::Corruption(_))) => {}
        Ok(other) => panic!("{ctx}: expected Corruption, got {other:?}"),
    }
}

/// Guard: table 77 is well formed but for its key length, and its data
/// block is the cp_len-capped block, field by field.
#[test]
fn item12_cp_len_cap_crafted_table_is_well_formed() {
    let file = expand(CP_CAP_TABLE);
    let l = check_frames(&file, 77, "table 77");
    assert_eq!(l.data.len(), 1, "one data block");
    let fr = l.data[0];
    let b = &file[fr.off..fr.off + fr.len];
    // Header by hand. kheap = the 65,535 prefix bytes and no suffixes, which
    // is exactly the narrow limit: not WIDE. A key repeats (no UNIQUE_KEYS)
    // and a rest is 1 byte (no ALL_PLAIN), so flags are 0.
    assert_eq!(&b[0..4], &[0x01, 0x00, 0x00, 0x00], "layout, kind, flags");
    assert_eq!(
        &b[4..8],
        &[0x03, 0x00, 0xFF, 0xFF],
        "n = 3, cp_len = 65,535"
    );
    assert_eq!(b[8], 1, "seq_w = 1 (9 - 7)");
    assert_eq!(u32_at(b, 0x0C), 0x100, "seq_off after one group");
    assert_eq!(u32_at(b, 0x10), 0x108, "vend_off = align8(0x100 + 3)");
    assert_eq!(u32_at(b, 0x14), 0x110, "kheap_off = align8(0x108 + 3 * 2)");
    assert_eq!(u32_at(b, 0x18), 65_535, "kheap_len = cp_len");
    assert_eq!(
        u32_at(b, 0x1C),
        0x1_0110,
        "vheap_off = align8(0x110 + 65,535)"
    );
    assert_eq!(u32_at(b, 0x20), 3, "vheap_len");
    assert_eq!(u64_at(b, 0x28), 7);
    assert_eq!(u64_at(b, 0x30), 9);
    // Heads: rest "q" -> [00 00 00 'q' ^ 0x80]; hints[0] the same.
    let h = [0x00, 0x00, 0x00, b'q' ^ 0x80];
    assert_eq!(&b[0x40..0x44], &h);
    for lane in 0..3 {
        assert_eq!(
            &b[HEADS + 4 * lane..HEADS + 4 * lane + 4],
            &h,
            "head {lane}"
        );
    }
    // kend (u16) all 65,535, used and unused lanes alike; kinds: valid 1 ->
    // 3 << 3, tombstone 1, SAME_KEY on entries 1 and 2, unused lanes 0.
    for lane in 0..16 {
        assert_eq!(
            u16::from_le_bytes([b[KEND + 2 * lane], b[KEND + 2 * lane + 1]]),
            65_535,
            "kend {lane}"
        );
    }
    assert_eq!(&b[KINDS..KINDS + 4], &[0x18, 0x99, 0x98, 0x00]);
    assert_eq!(&b[0x100..0x103], &[2, 1, 0], "seq deltas");
    assert_eq!(&b[0x108..0x10E], &[1, 0, 1, 0, 3, 0], "value ends");
    assert!(
        b[0x110..0x110 + 65_535].iter().all(|&x| x == b'p'),
        "prefix"
    );
    assert_eq!(&b[b.len() - 3..], b"xyy");
    assert_eq!(b.len(), 0x1_0110 + 3);
    assert_eq!(xxh3(b, 0), CP_CAP_GOLDEN, "golden");
    // The index names the block by its last key, the whole 65,536 bytes.
    let (ks, ke) = l.index_keys[0];
    assert_eq!(file[ks..ke], cp_cap_entries()[2].key[..], "index key");

    // Table 78: one entry, a key of 1,025 `k` bytes at seq 5, value "v".
    let file = expand(KEY_1025_TABLE);
    let l = check_frames(&file, 78, "table 78");
    let (ks, ke) = l.index_keys[0];
    assert_eq!(file[ks..ke], [b'k'; 1025][..], "table 78 index key");
}

/// Slice 033: the reader rejects a table holding a key past the 1,024-byte
/// limit with `Corruption`, never a panic: the cp_len-capped table 77
/// (65,536-byte keys) and table 78 (one key one byte past the limit).
#[test]
fn item12_a_crafted_table_with_a_key_past_the_limit_is_corruption() {
    let k77 = cp_cap_entries()[0].key.clone();
    expect_corruption(
        &expand(CP_CAP_TABLE),
        77,
        &[k77, vec![b'p'; 65_535], b"a".to_vec()],
        "table 77 (65,536-byte keys)",
    );
    expect_corruption(
        &expand(KEY_1025_TABLE),
        78,
        &[vec![b'k'; 1025], vec![b'k'; 1024], b"a".to_vec()],
        "table 78 (a 1,025-byte key)",
    );
}

/// Slice 033: the table builder refuses a key past 1,024 bytes with
/// `InvalidArgument` (`FF` and `00` keys alike) and accepts one of 1,024,
/// which round-trips.
#[test]
fn item12_builder_refuses_a_key_past_the_limit() {
    let fs = new_fs();
    for fill in [0xFFu8, 0x00] {
        let path = PathBuf::from(format!("db/{:016x}.gtb", 60 + u64::from(fill & 1)));
        let mut b = TableBuilder::new(&fs, &path, 60 + u64::from(fill & 1), opts(4096)).unwrap();
        let r = b.add(&vec![fill; 1025], 5, Kind::Value, b"v");
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "a 1,025-byte {fill:02x} key: {r:?}"
        );
    }
    let es = vec![val(&[0xFF; 1024], 5, b"v"), tomb(&[0xFF; 1024], 4)];
    let path = write_table(&fs, 62, opts(4096), &es);
    let t = Table::open(&fs, &path, 62).unwrap();
    assert_eq!(read_all(&t).unwrap(), es, "1,024-byte keys round-trip");
}

// ───────────────────── items 13 + 14: hostile blocks ─────────────────────

#[test]
fn item14_seq_delta_above_span() {
    // seq_base 5, seq_max 10, seq_w 1: entry 0's delta 5 becomes 6.
    let es = vec![val(b"a", 10, b"1"), val(b"b", 5, b"2")];
    hostile_block(&es, "seq delta above span", |p| {
        let seq_off = u32_at(p, 0x0C) as usize;
        assert_eq!(p[seq_off], 5);
        p[seq_off] = 6;
    });
}

#[test]
fn item14_same_key_on_entry_0() {
    let es = vec![val(b"a", 10, b"1"), val(b"b", 5, b"2")];
    hostile_block(&es, "SAME_KEY on entry 0", |p| p[KINDS] |= 0x80);
}

#[test]
fn item14_stray_head_byte_on_short_key() {
    // "ab" has 2 valid head bytes; set the third, which must be zero.
    let es = vec![val(b"ab", 10, b"1"), val(b"cdef", 5, b"2")];
    hostile_block(&es, "stray head byte", |p| {
        assert_eq!(p[HEADS + 1], 0);
        p[HEADS + 1] = 0x01;
    });
}

#[test]
fn item14_stray_suffix_on_short_key() {
    // Key heap is "g" (the suffix of "cdefg"); move it to "ab", which has
    // only 2 valid head bytes and so can have no suffix.
    let es = vec![val(b"ab", 10, b"1"), val(b"cdefg", 5, b"2")];
    hostile_block(&es, "stray suffix", |p| {
        assert_eq!(u16::from_le_bytes([p[KEND], p[KEND + 1]]), 0);
        p[KEND..KEND + 2].copy_from_slice(&1u16.to_le_bytes());
    });
}

#[test]
fn item14_wide_flag_inconsistent() {
    let es = vec![val(b"a", 10, b"1"), val(b"b", 5, b"2")];
    hostile_block(&es, "WIDE set on a narrow block", |p| p[2] |= 0x04);
    let big = vec![val(b"a", 10, &[7u8; 70_000]), val(b"b", 5, b"2")];
    hostile_block(&big, "WIDE cleared on a wide block", |p| p[2] &= !0x04);
}

#[test]
fn item13_item14_same_key_on_a_different_key() {
    // "a"@9, "a"@3, "b"@4: UNIQUE_KEYS is clear. Marking "b" as SAME_KEY
    // makes a get of "a" below seq 3 walk into "b"; the walk must compare
    // keys and report corruption instead of returning b's value.
    let es = vec![
        val(b"a", 9, b"a9"),
        val(b"a", 3, b"a3"),
        val(b"b", 4, b"b4"),
    ];
    hostile_block(&es, "SAME_KEY on a different key", |p| {
        assert_eq!(p[2] & 0x01, 0, "UNIQUE_KEYS clear");
        p[KINDS + 2] |= 0x80;
    });
    // The same, checked directly on the block reader.
    let mut b = build_block(&es);
    b[KINDS + 2] |= 0x80;
    for k in kernels() {
        let got = BlockReader::parse_with_kernels(&b, k).and_then(|r| r.get(b"a", 2));
        assert!(
            matches!(got, Err(Error::Corruption(_))),
            "[{}] get(a, 2) = {got:?}",
            k.level()
        );
    }
}

#[test]
fn item13_item14_unique_keys_on_repeated_keys() {
    let es = vec![val(b"k", 9, b"new"), val(b"k", 5, b"old")];
    hostile_block(&es, "UNIQUE_KEYS with a repeated key", |p| p[2] |= 0x01);
    let mut b = build_block(&es);
    b[2] |= 0x01;
    assert!(BlockReader::parse(&b).is_err(), "parse must reject");
}

#[test]
fn item13_all_plain_must_hold() {
    let cases: [(&str, Vec<Entry>); 2] = [
        (
            "short key",
            vec![val(b"ab", 10, b"1"), val(b"cdef", 5, b"2")],
        ),
        ("tombstone", vec![val(b"abcd", 10, b"1"), tomb(b"cdef", 5)]),
    ];
    for (name, es) in cases {
        hostile_block(&es, &format!("ALL_PLAIN with a {name}"), |p| p[2] |= 0x02);
        let mut b = build_block(&es);
        b[2] |= 0x02;
        assert!(BlockReader::parse(&b).is_err(), "{name}: parse must reject");
    }
}

#[test]
fn item14_index_out_of_order() {
    // One entry per block; index key 0 ("a") becomes "c", above key 1 ("b").
    let es = vec![val(b"a", 3, b"1"), val(b"b", 2, b"2"), val(b"d", 1, b"3")];
    let fs = new_fs();
    let path = write_table(&fs, 5, opts(1), &es);
    let mut file = fs.read_all(&path).unwrap();
    let l = layout(&file);
    assert_eq!(l.data.len(), 3);
    let (ks, _) = l.index_keys[0];
    assert_eq!(file[ks], b'a');
    file[ks] = b'c';
    reseal(&mut file, l.index);
    expect_err(&file, &es, "index out of order");
    // Equal internal keys are out of order too.
    let mut file = fs.read_all(&path).unwrap();
    file[ks] = b'b';
    let seq0 = l.index_keys[0].1;
    file[seq0..seq0 + 8].copy_from_slice(&2u64.to_le_bytes());
    reseal(&mut file, l.index);
    expect_err(&file, &es, "index with a repeated internal key");
}

// ───────────────────── item 16: guardrails ─────────────────────

#[test]
fn item16_g1_filter_density_is_a_builder_option() {
    let es: Vec<Entry> = (0..1000u32)
        .map(|i| val(format!("k{i:05}").as_bytes(), 1, b"v"))
        .collect();
    let fs = new_fs();
    for (i, millibits) in [1_000u32, 10_000, 24_000].into_iter().enumerate() {
        let number = 60 + i as u64;
        let o = TableOptions {
            filter_millibits_per_key: millibits,
            ..TableOptions::default()
        };
        let path = write_table(&fs, number, o, &es);
        let file = fs.read_all(&path).unwrap();
        let l = layout(&file);
        let f = FilterReader::parse(&file[l.filter.off..l.filter.off + l.filter.len]).unwrap();
        assert_eq!(
            f.n_blocks(),
            filter_blocks(1000, millibits),
            "millibits {millibits}"
        );
        // Opened with no knowledge of the density: everything from the header.
        let t = Table::open(&fs, &path, number).unwrap();
        for e in &es {
            assert!(t.may_contain(xxh3(&e.key, SEED_TABLE)));
            assert_eq!(
                t.get(&e.key, MAX_SEQ).unwrap(),
                model_get(&es, &e.key, MAX_SEQ)
            );
        }
    }
}

#[test]
fn item16_g2_zero_tail_after_value_heap_is_accepted() {
    let es = vec![val(b"a", 3, b"1"), tomb(b"b", 2), val(b"c", 1, b"33")];
    let exact = build_block(&es);
    for pad in [1usize, 7, 8, 4000] {
        let mut b = exact.clone();
        b.resize(exact.len() + pad, 0);
        for k in kernels() {
            let r =
                BlockReader::parse_with_kernels(&b, k).unwrap_or_else(|e| panic!("pad {pad}: {e}"));
            assert_eq!(r.len(), 3);
            for (i, e) in es.iter().enumerate() {
                assert_eq!(&r.entry(i).unwrap(), e, "pad {pad}");
                assert_eq!(
                    r.get(&e.key, MAX_SEQ).unwrap(),
                    model_get(&es, &e.key, MAX_SEQ)
                );
                assert_eq!(r.seek(&e.key).unwrap(), i);
            }
        }
        // A non-zero byte anywhere in the tail is corruption.
        for at in [0, pad - 1] {
            let mut bad = b.clone();
            bad[exact.len() + at] = 1;
            assert!(
                BlockReader::parse(&bad).is_err(),
                "pad {pad}, non-zero at {at}"
            );
        }
    }
}

// ───────────────────── tie-run sweep (ported) ─────────────────────

fn sweep_probes(es: &[Entry], extra: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut p: BTreeSet<Vec<u8>> = extra.iter().cloned().collect();
    for x in [
        vec![],
        vec![0],
        vec![0xFF; 3],
        vec![0xFF; 4],
        vec![0xFF; 5],
        vec![0xFF; 9],
    ] {
        p.insert(x);
    }
    for e in es {
        let k = &e.key;
        p.insert(k.clone());
        for b in [0u8, 0x7F, 0xFF] {
            let mut a = k.clone();
            a.push(b);
            p.insert(a);
        }
        for cut in 0..k.len() {
            p.insert(k[..cut].to_vec());
        }
        if let Some(&l) = k.last() {
            if l > 0 {
                let mut d = k.clone();
                *d.last_mut().unwrap() = l - 1;
                p.insert(d.clone());
                d.push(0xFF);
                p.insert(d);
            }
            if l < 0xFF {
                let mut d = k.clone();
                *d.last_mut().unwrap() = l + 1;
                p.insert(d);
            }
        }
    }
    p.into_iter().collect()
}

fn check_block(es: &[Entry], extra: &[Vec<u8>], ctx: &str) {
    let bytes = build_block(es);
    let mut snaps: BTreeSet<Seq> = [0, 1, MAX_SEQ].into_iter().collect();
    for x in es {
        snaps.extend([x.seq - 1, x.seq, x.seq + 1]);
    }
    let ps = sweep_probes(es, extra);
    for k in kernels() {
        let lvl = k.level();
        let r = BlockReader::parse_with_kernels(&bytes, k).unwrap();
        for (i, x) in es.iter().enumerate() {
            assert_eq!(&r.entry(i).unwrap(), x, "{ctx} [{lvl}] entry {i}");
        }
        for p in &ps {
            assert_eq!(
                r.seek(p).unwrap(),
                model_seek(es, p),
                "{ctx} [{lvl}] seek {p:02x?}"
            );
            for &s in &snaps {
                assert_eq!(
                    r.get(p, s).unwrap(),
                    model_get(es, p, s),
                    "{ctx} [{lvl}] get {p:02x?} @{s}"
                );
            }
        }
    }
}

/// Tie runs of every length 1..=39 starting at every position 0..=35, so
/// runs start and end at every lane and cross one or two group boundaries.
/// Heads are "aaaa" (with and without a key above the run) and `HEAD_PAD`
/// (FF FF FF FF, where the run looks like it continues into padding).
#[test]
fn tie_runs_every_start_and_length() {
    for start in 0..36usize {
        for len in 1..40usize {
            for variant in 0..3 {
                let mut es = Vec::new();
                for i in 0..start {
                    es.push(val(&[0x01, (i >> 8) as u8, i as u8], 5, b"f"));
                }
                let headb: Vec<u8> = if variant < 2 {
                    b"aaaa".to_vec()
                } else {
                    vec![0xFF; 4]
                };
                for j in 0..len {
                    let mut k = headb.clone();
                    match j % 3 {
                        0 => k.push((j / 3) as u8),
                        1 => k.extend([(j / 3) as u8, 0]),
                        _ => k.extend([(j / 3) as u8, 0x10, 0xFF]),
                    }
                    if j == 0 {
                        k.truncate(4);
                    }
                    let kind = if j % 4 == 3 {
                        Kind::Tombstone
                    } else {
                        Kind::Value
                    };
                    let v = if kind == Kind::Value {
                        vec![j as u8]
                    } else {
                        vec![]
                    };
                    es.push(ent(&k, 7, kind, &v));
                }
                if variant == 1 {
                    es.push(val(b"zz", 1, b"hi"));
                }
                sort_internal(&mut es);
                check_block(
                    &es,
                    std::slice::from_ref(&headb),
                    &format!("start {start} len {len} variant {variant}"),
                );
            }
        }
    }
}

/// Versions of one key form a tie run ending at every lane, beside a key
/// with the same head.
#[test]
fn version_runs_at_group_edges() {
    for start in 0..34usize {
        for nv in 1..40usize {
            let mut es = Vec::new();
            for i in 0..start {
                es.push(val(&[0x01, i as u8], 3, b"f"));
            }
            for s in 0..nv as u64 {
                es.push(val(b"kkkkk", 100 + 3 * s, &s.to_le_bytes()));
            }
            es.push(val(b"kkkkl", 50, b"n"));
            sort_internal(&mut es);
            check_block(&es, &[], &format!("start {start} versions {nv}"));
        }
    }
}

// ───────────────────── review round 2 ─────────────────────

/// `get` on a forged block must be `Err(Corruption)` on every kernel level.
fn assert_block_get_corrupt(b: &[u8], key: &[u8], snapshot: Seq, ctx: &str) {
    for k in kernels() {
        let got = BlockReader::parse_with_kernels(b, k).and_then(|r| r.get(key, snapshot));
        assert!(
            matches!(got, Err(Error::Corruption(_))),
            "{ctx} [{}]: get = {got:?}",
            k.level()
        );
    }
}

/// Finding 1, case 1: `k@9`, `k@5` with `SAME_KEY` cleared on entry 1 and
/// `UNIQUE_KEYS` set, so the flags agree with the bits. `get(k, 6)` must not
/// be a miss: the next entry carries the same key.
#[test]
fn r2_unique_keys_on_repeated_keys_without_same_key_bit() {
    let es = vec![val(b"k", 9, b"new"), val(b"k", 5, b"old")];
    let forge = |p: &mut [u8]| {
        p[KINDS + 1] &= !0x80;
        p[2] |= 0x01;
    };
    let mut b = build_block(&es);
    forge(&mut b);
    assert!(BlockReader::parse(&b).is_ok(), "flags agree with the bits");
    assert_block_get_corrupt(&b, b"k", 6, "UNIQUE_KEYS, SAME_KEY cleared");
    hostile_block(
        &es,
        "UNIQUE_KEYS with a repeated key, SAME_KEY cleared",
        forge,
    );
}

/// Finding 1, case 2: `a@9`, `a@5`, `a@3`, `b@1` with `SAME_KEY` cleared on
/// entry 2. `get(a, 4)` must not stop at entry 2 and report a miss.
#[test]
fn r2_same_key_bit_missing_ends_run_early() {
    let es = vec![
        val(b"a", 9, b"a9"),
        val(b"a", 5, b"a5"),
        val(b"a", 3, b"a3"),
        val(b"b", 1, b"b1"),
    ];
    let forge = |p: &mut [u8]| p[KINDS + 2] &= !0x80;
    let mut b = build_block(&es);
    forge(&mut b);
    assert!(BlockReader::parse(&b).is_ok(), "UNIQUE_KEYS stays clear");
    assert_block_get_corrupt(&b, b"a", 4, "SAME_KEY missing on entry 2");
    hostile_block(&es, "SAME_KEY missing on a repeated key", forge);
}

/// Finding 2: `SAME_KEY` on entry 0, in a block that really repeats a key
/// elsewhere, so `UNIQUE_KEYS` is clear and only the entry-0 rule applies.
#[test]
fn r2_same_key_on_entry_0_with_unique_keys_clear() {
    let es = vec![val(b"a", 9, b"1"), val(b"b", 5, b"2"), val(b"b", 3, b"3")];
    let mut b = build_block(&es);
    assert_eq!(b[2] & 0x01, 0, "UNIQUE_KEYS clear");
    assert_eq!(b[KINDS] & 0x80, 0);
    b[KINDS] |= 0x80;
    assert!(BlockReader::parse(&b).is_err(), "parse must reject");
}

/// Finding 2: an unused kinds lane must be 0 (maintainer decision 1).
#[test]
fn r2_unused_kinds_lane_rejected() {
    let es = vec![val(b"a", 10, b"1"), val(b"b", 5, b"2")];
    let good = build_block(&es);
    assert!(BlockReader::parse(&good).is_ok());
    for lane in [2usize, 5, 15] {
        for v in [0x01u8, 0x80] {
            let mut b = good.clone();
            b[KINDS + lane] = v;
            assert!(BlockReader::parse(&b).is_err(), "lane {lane} = {v:#04x}");
        }
    }
}

// ───────────────────── crafted tables (item 12) ─────────────────────

/// Table 77 (see [`cp_cap_entries`]), as the slice 002 builder wrote it.
const CP_CAP_TABLE: &[Piece] = &[
    Piece::Hex(
        "\
        010000000300ffff01000000000100000801000010010000ffff000010010100\
        0300000000000000070000000000000009000000000000000000000000000000\
        000000f1ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f\
        ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f\
        000000f1000000f1000000f1ffffff7fffffff7fffffff7fffffff7fffffff7f\
        ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f\
        80808000000000000000000000000000ffffffffffffffffffffffffffffffff\
        ffffffffffffffffffffffffffffffff18999800000000000000000000000000\
        02010000000000000100010003000000",
    ),
    Piece::Run(0x70, 65535),
    Piece::Hex(
        "\
        00787979010000001301010043a211205e6b5640010100000100000000000000\
        0000000000000000000000000000000000000000000000000000000000000000\
        0000000000000000000000000000000000000000000800000000000200040000\
        0000001000008000000000200000008040000000030000006000000016a70b15\
        2e1b0227808004",
    ),
    Piece::Run(0x70, 65535),
    Piece::Hex(
        "\
        7107000000000000000000000000000000130101000200000017000100a6a61c\
        6ebbe27904474c554f4e54424c01000000000000002301010000000000600000\
        0000000000930101000000000017000100000000004d0000000000000074252c\
        9c73439ccd",
    ),
];

/// Table 78: one value, a key of 1,025 `k` bytes at seq 5, value "v".
const KEY_1025_TABLE: &[Piece] = &[
    Piece::Hex(
        "\
        0100010001000104000000000000000000010000080100000104000010050000\
        0100000000000000050000000000000005000000000000000000000000000000\
        00000080ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f\
        ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f\
        00000080ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f\
        ffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7f\
        6600000000000000000000000000000001040104010401040104010401040104\
        0104010401040104010401040104010420000000000000000000000000000000\
        0100000000000000",
    ),
    Piece::Run(0x6b, 1025),
    Piece::Hex(
        "\
        0000000000000076010000001105000064fca0295c4452f90101000001000000\
        0000000000000000000000000000000000000000000000000000000000000000\
        0000000000000000000000000000000000000000000000000000001000000020\
        0000008002000000000000800000200000020000000000010300000060000000\
        66a5aa051079157c8108",
    ),
    Piece::Run(0x6b, 1025),
    Piece::Hex(
        "\
        050000000000000000000000000000001105000002000000170400008756a30b\
        243fabea474c554f4e54424c0100000000000000210500000000000060000000\
        00000000910500000000000017040000000000004e00000000000000576957bd\
        7f06615d",
    ),
];
