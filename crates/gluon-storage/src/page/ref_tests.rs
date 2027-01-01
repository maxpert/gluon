//! The check of an index page against a reference copy of its rules, at every SIMD
//! level this CPU supports, on built and on mutated pages: the same accept or
//! reject (`UnsupportedVersion` for a sealed page of another version, `Corruption`
//! for every other fault, never a panic), the same entries, and the same place of
//! every probe.
//!
//! [`refer`] is the scalar reference. It shares no code with the reader: do not edit
//! it to follow a change of the reader.

use std::cmp::{Ordering, Reverse};

use gluon_simd::SimdLevel;

use super::*;
use crate::error::Result;
use crate::fs::SimRng;
use crate::key::{MAX_KEY_LEN, MAX_SEQ};

const ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"index-page-tests",
    origin_shard: 3,
    object_id: 77,
    nonce: 0x5EED,
};
const END: usize = 0xFE8;
const PAD: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];

fn r16(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn r32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn r64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn sum(b: &PageBuf) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(&b[..0xFF8], ID.seed())
}

fn up8(x: usize) -> usize {
    x.div_ceil(8) * 8
}

/// One entry: its key, seq and value.
type Row = (Vec<u8>, Seq, Vec<u8>);

/// Why the reference refuses a page.
#[derive(Debug, PartialEq, Eq)]
enum Refused {
    Newer,
    Damaged(&'static str),
}

/// The entries of `b` as an index page at `level` and logical page `no`.
fn refer(b: &PageBuf, no: u32, level: u8) -> std::result::Result<Vec<Row>, Refused> {
    let bad = |why| Err(Refused::Damaged(why));
    if sum(b) != r64(b, 0xFF8) || r64(b, 0xFE8) != ID.object_id || r32(b, 0xFF0) != no {
        return bad("trailer");
    }
    if b[0xFF4] != 2 {
        return bad("page type");
    }
    let flags = r16(b, 0x02);
    if b[0] != 2 || !matches!(b[0xFF5], 0 | 5) || flags >> 9 != 0 {
        return Err(Refused::Newer);
    }
    if b[0xFF5] != 0 || r16(b, 0xFF6) != 0 || b[1] != 1 || flags & !12 != 0 || b[0x09] != level {
        return bad("codec, reserved bytes, kind, flags or level");
    }
    if r16(b, 0x16) != 0 || r32(b, 0x2C) != 0 {
        return bad("reserved header bytes");
    }
    let (n, cp, w) = (r16(b, 0x04), r16(b, 0x06), usize::from(b[0x08]));
    if n == 0 || n > 256 {
        return bad("n");
    }
    let (base, max) = (r64(b, 0x18), r64(b, 0x20));
    if base > max || max > MAX_SEQ {
        return bad("seqs");
    }
    let span = max - base;
    let want_w = match span {
        0 => 0,
        1..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFFFF_FFFF => 4,
        _ => 8,
    };
    if w != want_w {
        return bad("seq_w");
    }
    let (klen, vlen) = (r16(b, 0x10), r16(b, 0x14));
    let groups = n.div_ceil(16);
    let seq = 0x80 + 128 * groups;
    let vend = up8(seq + n * w);
    let kheap = up8(vend + 2 * n);
    let vheap = up8(kheap + klen);
    if vheap + vlen > END {
        return bad("sections pass the payload");
    }
    let offs = [r16(b, 0x0A), r16(b, 0x0C), r16(b, 0x0E), r16(b, 0x12)];
    if offs != [if w == 0 { 0 } else { seq }, vend, kheap, vheap] {
        return bad("a section offset");
    }
    let gaps = [
        seq + n * w..vend,
        vend + 2 * n..kheap,
        kheap + klen..vheap,
        vheap + vlen..END,
    ];
    if gaps.into_iter().any(|g| b[g].iter().any(|&x| x != 0)) {
        return bad("a gap");
    }
    if cp > klen || cp > MAX_KEY_LEN {
        return bad("cp_len");
    }
    let prefix = &b[kheap..kheap + cp];
    let mut p16 = [0u8; 16];
    p16[..cp.min(16)].copy_from_slice(&prefix[..cp.min(16)]);
    if b[0x30..0x40] != p16 {
        return bad("prefix16");
    }
    let head = |i: usize| 0x80 + 128 * (i / 16) + 4 * (i % 16);
    let zero_at = |i: usize| 0xC0 + 128 * (i / 16) + i % 16;
    let kend_at = |i: usize| 0xD0 + 128 * (i / 16) + 2 * (i % 16);
    let kind_at = |i: usize| 0xF0 + 128 * (i / 16) + i % 16;
    for i in 0..16 * groups {
        if b[zero_at(i)] != 0 {
            return bad("a reserved lane");
        }
    }
    for i in n..16 * groups {
        if b[head(i)..head(i) + 4] != PAD || b[kind_at(i)] != 0 || r16(b, kend_at(i)) != klen {
            return bad("an unused lane");
        }
    }
    for g in 0..16 {
        let want = if g < groups {
            let at = head((16 * g + 15).min(n - 1));
            &b[at..at + 4]
        } else {
            &PAD[..]
        };
        if &b[0x40 + 4 * g..0x44 + 4 * g] != want {
            return bad("a hint");
        }
    }
    let (mut kprev, mut vprev) = (cp, 0);
    let mut firsts = Vec::with_capacity(n);
    let mut rows: Vec<Row> = Vec::with_capacity(n);
    for i in 0..n {
        let kind = b[kind_at(i)];
        let short = usize::from(kind >> 3 & 7);
        if kind & 0x47 != 0 || short > 4 {
            return bad("a kinds byte");
        }
        let (valid, same) = (4 - short, kind & 0x80 != 0);
        let h = (r32(b, head(i)) ^ 0x8000_0000).to_be_bytes();
        if h[valid..].iter().any(|&x| x != 0) {
            return bad("a short head");
        }
        let kend = r16(b, kend_at(i));
        if kend < kprev || kend > klen || (valid < 4 && kend != kprev) {
            return bad("kend");
        }
        let mut key = prefix.to_vec();
        key.extend_from_slice(&h[..valid]);
        key.extend_from_slice(&b[kheap + kprev..kheap + kend]);
        kprev = kend;
        if key.len() > MAX_KEY_LEN {
            return bad("a key's length");
        }
        let mut d = [0u8; 8];
        d[..w].copy_from_slice(&b[seq + i * w..seq + (i + 1) * w]);
        let d = u64::from_le_bytes(d);
        if d > span {
            return bad("a seq delta");
        }
        let v = r16(b, vend + 2 * i);
        if v < vprev || v > vlen || v - vprev > if level == 0 { 5 } else { 0 } {
            return bad("a value");
        }
        let value = b[vheap + vprev..vheap + v].to_vec();
        vprev = v;
        let ordered = match rows.last() {
            None => same == (flags & 4 != 0),
            Some((k, s, _)) => match key.cmp(k) {
                Ordering::Greater => !same,
                Ordering::Equal => same && base + d < *s,
                Ordering::Less => false,
            },
        };
        if !ordered {
            return bad("order or SAME_KEY");
        }
        firsts.push((valid > 0).then_some(h[0]));
        rows.push((key, base + d, value));
    }
    let seqs = || rows.iter().map(|r| r.1);
    if kprev != klen || vprev != vlen || seqs().min() != Some(base) || seqs().max() != Some(max) {
        return bad("a heap or the seqs are not used up");
    }
    if firsts[0].is_some() && firsts[0] == firsts[n - 1] {
        return bad("cp_len is not the common prefix");
    }
    Ok(rows)
}

fn levels() -> impl Iterator<Item = &'static gluon_simd::Kernels> {
    let of = |l| gluon_simd::Kernels::for_level(l).unwrap();
    SimdLevel::available().into_iter().map(of)
}

/// Compares the reader with the reference on `b`. Whether both accept it.
fn judge(b: &PageBuf, no: u32, level: u8, probes: &[(Vec<u8>, Seq)], what: &str) -> bool {
    let want = refer(b, no, level);
    for k in levels() {
        let at = format!("{what}, level {}", k.level().name());
        let got: Result<_> = IndexPageView::parse(b, no, level, ID.object_id, ID.seed(), k);
        match (&want, got) {
            (Err(Refused::Newer), Err(Error::UnsupportedVersion { .. }))
            | (Err(Refused::Damaged(_)), Err(Error::Corruption(_))) => {}
            (Ok(rows), Ok(v)) => {
                assert_eq!(v.len(), rows.len(), "{at}");
                let mut e = PageEntry::default();
                for (i, (key, seq, value)) in rows.iter().enumerate() {
                    v.entry_into(i, &mut e);
                    assert_eq!((&e.key, e.seq), (key, *seq), "{at}: entry {i}");
                    assert_eq!(v.slot(i), value, "{at}: value {i}");
                }
                for (key, snap) in probes {
                    let p = rows.partition_point(|r| (&r.0, Reverse(r.1)) < (key, Reverse(*snap)));
                    assert_eq!(v.seek_internal(key, *snap), p, "{at}: {key:02x?} at {snap}");
                }
            }
            (want, got) => panic!("{at}: want {want:?}, got {:?}", got.map(|v| v.len())),
        }
    }
    want.is_ok()
}

/// The pages of a random level, each with its logical page.
fn pages(rng: &mut SimRng, level: u8) -> (Vec<Row>, Vec<(u32, PageBuf)>) {
    let bytes = |rng: &mut SimRng, n: u64| (0..n).map(|_| rng.next_u64() as u8).collect();
    let plen = [0, 1, 3, 4, 8, 15, 16, 17, 33, 64][rng.below(10) as usize];
    let prefix: Vec<u8> = if rng.chance(1, 4) {
        vec![0xFF; plen as usize]
    } else {
        bytes(rng, plen)
    };
    let heads: Vec<Vec<u8>> = (0..3).map(|_| bytes(rng, 4)).collect();
    let tail = [2, 6, 20, 300][rng.below(4) as usize];
    let count = 1 + rng.below(400);
    let span = [0, 0xFF, 0xFFFF, 0xFFFF_FFFF, 1 << 40][rng.below(5) as usize];
    let base = rng.below(MAX_SEQ - span);
    let mut rows: Vec<Row> = Vec::new();
    while (rows.len() as u64) < count {
        let mut key = prefix.clone();
        if rng.chance(2, 3) {
            key.extend_from_slice(&heads[rng.below(3) as usize]);
        }
        let n = rng.below(tail);
        key.extend::<Vec<u8>>(bytes(rng, n));
        for _ in 0..1 + rng.below(3) {
            let value = bytes(rng, if level == 0 { 5 } else { 0 });
            rows.push((key.clone(), base + rng.below(span + 1), value));
        }
    }
    rows.sort_by(|a, b| (&a.0, Reverse(a.1)).cmp(&(&b.0, Reverse(b.1))));
    rows.dedup_by(|a, b| (&a.0, a.1) == (&b.0, b.1));
    let first = rng.below(5_000) as u32;
    let mut b = IndexPageBuilder::new(ID, gluon_simd::kernels(), level, first);
    for (i, (key, seq, value)) in rows.iter().enumerate() {
        b.add(key, *seq, value, i as u32).unwrap();
    }
    let (pages, _) = b.finish();
    (rows, (first..).zip(pages).collect())
}

/// `b` with the checksum of its bytes.
fn sealed(mut b: PageBuf) -> PageBuf {
    let s = sum(&b);
    b[0xFF8..].copy_from_slice(&s.to_le_bytes());
    b
}

/// `b` with one byte of its header, its columns or anywhere changed, and sealed
/// again but for one time in ten.
fn mutate(rng: &mut SimRng, b: &PageBuf) -> (String, PageBuf) {
    let mut m = *b;
    let n = r16(b, 0x04) as u64;
    let at = match rng.below(4) {
        0 => rng.below(0x80),
        1 => 0x80 + rng.below(128 * n.div_ceil(16)),
        2 => 0x80 + 128 * n.div_ceil(16) + rng.below(11 * n),
        _ => rng.below(0xFF8),
    }
    .min(0xFF7) as usize;
    m[at] = match rng.below(4) {
        0 => m[at].wrapping_add(1),
        1 => m[at].wrapping_sub(1),
        2 => m[at] ^ 1 << rng.below(8),
        _ => rng.next_u64() as u8,
    };
    if !rng.chance(1, 10) {
        m = sealed(m);
    }
    (format!("byte {at:#x} is {:#x}", m[at]), m)
}

#[test]
fn the_reader_and_the_reference_agree() {
    let (mut kept, mut refused, mut tied, mut full, mut chained) = (0, 0, 0, 0, 0);
    for seed in 0..60 {
        let mut rng = SimRng::new(seed ^ 0x1DE7_0000);
        let level = rng.below(3) as u8;
        let (rows, pages) = pages(&mut rng, level);
        let mut read = Vec::new();
        for (no, b) in &pages {
            let mine = refer(b, *no, level).unwrap();
            let mut probes = vec![(Vec::new(), MAX_SEQ), (vec![0xFF; 70], 0)];
            for _ in 0..6 {
                let (key, seq, _) = &rows[rng.below(rows.len() as u64) as usize];
                let mut near = key.clone();
                near.push(0);
                probes.push((near, *seq));
                probes.push((key.clone(), (seq + rng.below(3)).saturating_sub(1)));
            }
            let what = format!("seed {seed}, page {no}");
            assert!(judge(b, *no, level, &probes, &what), "{what}");
            assert!(!judge(b, *no, level + 1, &probes, &what), "{what}");
            assert!(!judge(b, no + 1, level, &probes, &what), "{what}");
            full += u32::from(mine.len() == 256);
            tied += u32::from(mine.windows(2).any(|w| w[0].0 == w[1].0));
            chained += u32::from(b[2] & 12 != 0);
            for _ in 0..80 {
                let (how, m) = mutate(&mut rng, b);
                if judge(&m, *no, level, &probes, &format!("{what}, {how}")) {
                    kept += 1;
                } else {
                    refused += 1;
                }
            }
            read.extend(mine);
        }
        assert!(read == rows, "seed {seed}: the pages hold the level");
    }
    let seen = (kept, refused, tied, full, chained);
    assert!(
        kept > 0 && refused > 0 && tied > 0 && full > 0 && chained > 0,
        "{seen:?}"
    );
}

/// Bits 0 and 1 of the flags and the 16 bytes at 0x40 of every block are written as
/// 0, and any other value is refused, in the lanes of entries and in unused ones.
#[test]
fn the_reserved_bits_and_lanes_are_zero_and_checked() {
    let k = gluon_simd::kernels();
    let mut b = IndexPageBuilder::new(ID, k, 0, 7);
    for i in 0..20u32 {
        b.add(format!("key{i:04}").as_bytes(), 1, &[1, 0, 0, 1, 1], i)
            .unwrap();
    }
    let (pages, _) = b.finish();
    let [good] = pages[..] else {
        panic!("{} pages", pages.len());
    };
    assert_eq!(good[0x02] & 3, 0);
    assert!(judge(&good, 7, 0, &[], "as built"));
    let mut edits = vec![(0x02, 1), (0x02, 2), (0x02, 3)];
    for block in [0x80, 0x100] {
        assert_eq!(good[block + 0x40..block + 0x50], [0; 16]);
        edits.extend((0..16).map(|lane| (block + 0x40 + lane, 1 << (lane % 8))));
    }
    for (at, bits) in edits {
        let mut m = good;
        m[at] |= bits;
        let what = format!("bits {bits:#x} at {at:#x}");
        assert!(!judge(&sealed(m), 7, 0, &[], &what), "{what}");
    }
}
