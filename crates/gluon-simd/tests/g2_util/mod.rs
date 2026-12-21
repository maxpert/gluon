//! Shared support for slice 035's kernel tests (`tests/g2_*.rs`): the
//! levels, a seeded generator, an independent oracle per kernel written
//! from its documented semantics (`gluon_simd::page`), a synthesiser of
//! key-page column regions for K4, and the named test bodies that
//! `g2_kernels.rs` runs and `g2_canary.rs` plants bugs under.
//!
//! Every kernel is checked at every level this CPU supports
//! (`SimdLevel::available()`) against both its scalar reference
//! (`gluon_simd::page::*`) and the oracle here. The oracle is what catches
//! a bug planted at every level, scalar included.
//!
//! Seeds: `GLUON_G2_SEED` replays one seed; otherwise `0..GLUON_G2_SEEDS`
//! (default per test). Every failure message names its seed and level.

#![allow(dead_code)]

pub mod named;

use gluon_simd::page::{self, GroupCheck, HEAD_PAD_BYTES, PAGE_LEN, PAYLOAD_END};
use gluon_simd::{Kernels, SimdLevel};

// ───────────────────────────── levels and seeds ─────────────────────────────

/// Every level this CPU supports, scalar first.
pub fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).unwrap_or_else(|e| panic!("level {l}: {e}")))
        .collect()
}

pub fn env_count(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

/// `GLUON_G2_SEED` replays one seed; otherwise `0..GLUON_G2_SEEDS`
/// (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_G2_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    (0..env_count("GLUON_G2_SEEDS", default)).collect()
}

/// splitmix64: the only randomness of these tests.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x6702_0035_0000_0000)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (`n > 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    /// Uniform in `lo..=hi`.
    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }

    /// True with probability `a / b`.
    pub fn chance(&mut self, a: u64, b: u64) -> bool {
        self.below(b) < a
    }

    pub fn fill(&mut self, b: &mut [u8]) {
        for chunk in b.chunks_mut(8) {
            let x = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&x[..chunk.len()]);
        }
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.fill(&mut v);
        v
    }

    pub fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize]
    }
}

/// A buffer of `len` bytes starting `align` bytes past a 64-byte boundary,
/// so every kernel sees misaligned inputs too.
pub struct Aligned {
    buf: Vec<u8>,
    off: usize,
    len: usize,
}

impl Aligned {
    pub fn new(len: usize, align: usize) -> Aligned {
        let buf = vec![0u8; len + 128];
        let base = buf.as_ptr() as usize;
        let off = (64 - base % 64) % 64 + align % 64;
        Aligned { buf, off, len }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.buf[self.off..self.off + self.len]
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.buf[self.off..self.off + self.len]
    }
}

// ───────────────────────────── oracles ─────────────────────────────

/// The stored head of up to 4 key bytes (design 01 §6.1): zero padded,
/// big-endian, top bit flipped, stored little-endian.
pub fn o_head(bytes: &[u8]) -> [u8; 4] {
    let mut b = [0u8; 4];
    let n = bytes.len().min(4);
    b[..n].copy_from_slice(&bytes[..n]);
    (u32::from_be_bytes(b) ^ 0x8000_0000).to_le_bytes()
}

/// The key bytes of a stored head.
pub fn o_head_key_bytes(stored: [u8; 4]) -> [u8; 4] {
    (u32::from_le_bytes(stored) ^ 0x8000_0000).to_be_bytes()
}

/// K10.
pub fn o_heads16(raw: &[u8; 64], valid: &[u8; 16], lanes: usize) -> [u8; 64] {
    let mut out = [0u8; 64];
    for i in 0..16 {
        let h = if i < lanes.min(16) {
            let v = usize::from(valid[i]).min(4);
            o_head(&raw[4 * i..4 * i + v])
        } else {
            HEAD_PAD_BYTES
        };
        out[4 * i..4 * i + 4].copy_from_slice(&h);
    }
    out
}

/// K11, `u16`.
pub fn o_prefix_u16(lens: &[u16], start: u16) -> Vec<u16> {
    let mut acc = start;
    lens.iter()
        .map(|&l| {
            acc = acc.wrapping_add(l);
            acc
        })
        .collect()
}

/// K11, `u32`.
pub fn o_prefix_u32(lens: &[u32], start: u32) -> Vec<u32> {
    let mut acc = start;
    lens.iter()
        .map(|&l| {
            acc = acc.wrapping_add(l);
            acc
        })
        .collect()
}

/// K11, the leaf position sum.
pub fn o_leaf_sum(run: &[u8; 16], k: usize) -> u32 {
    run[..k.min(16)].iter().map(|&b| u32::from(b)).sum()
}

/// K12.
pub fn o_seq_column(seqs: &[u64], base: u64, width: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(seqs.len() * width);
    for &s in seqs {
        out.extend_from_slice(&s.wrapping_sub(base).to_le_bytes()[..width]);
    }
    out
}

/// K15 for a valid `rend` column, one entry at a time (design 04 §3.4's
/// scalar oracle).
pub fn o_wanted_pages(select: &[u64; 4], rend: &[u32]) -> u64 {
    let mut want = 0u64;
    let mut prev = 0u32;
    for (i, &r) in rend.iter().enumerate().take(256) {
        if select[i / 64] >> (i % 64) & 1 == 1 && r > prev {
            for j in prev / 4096..=(r - 1) / 4096 {
                if j < 64 {
                    want |= 1 << j;
                }
            }
        }
        prev = r;
    }
    want
}

pub fn rend_bytes(rend: &[u32]) -> Vec<u8> {
    rend.iter().flat_map(|r| r.to_le_bytes()).collect()
}

// Column positions of a GB2 key page (design 04 §1.3).
pub const HINTS: usize = 0x40;
pub const GROUPS: usize = 0x80;
pub const GROUP: usize = 128;
pub const G_TAGS: usize = 0x40;
pub const G_KEND: usize = 0x50;
pub const G_KINDS: usize = 0x70;

pub fn head_at(i: usize) -> usize {
    GROUPS + GROUP * (i / 16) + 4 * (i % 16)
}

pub fn tag_at(i: usize) -> usize {
    GROUPS + GROUP * (i / 16) + G_TAGS + i % 16
}

pub fn kend_at(i: usize) -> usize {
    GROUPS + GROUP * (i / 16) + G_KEND + 2 * (i % 16)
}

pub fn kinds_at(i: usize) -> usize {
    GROUPS + GROUP * (i / 16) + G_KINDS + i % 16
}

fn rd16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

/// K4, written from `gluon_simd::page::validate_groups`'s seven rules,
/// with design 06 §3.1's rule 1 (slice CB, C3): kind codes 2
/// (`PackedValue`) and 5 (`PackedRun`) are accepted beside 0, 1, 3 and 4.
pub fn o_validate_groups(b: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
    let n = usize::from(p.n);
    let w = usize::from(p.seq_w);
    if n == 0 || n > 256 || !matches!(w, 0 | 1 | 2 | 4 | 8) {
        return false;
    }
    if w > 0 && usize::from(p.seq_off) + n * w > PAYLOAD_END {
        return false;
    }
    let delta = |i: usize| -> u64 {
        if w == 0 {
            return 0;
        }
        let at = usize::from(p.seq_off) + i * w;
        let mut d = [0u8; 8];
        d[..w].copy_from_slice(&b[at..at + w]);
        u64::from_le_bytes(d)
    };
    let mut kprev = usize::from(p.cp_len);
    let kheap = usize::from(p.kheap_len);
    let (mut dmin, mut dmax) = (u64::MAX, 0u64);
    for i in 0..n {
        let k = b[kinds_at(i)];
        let hc = usize::from((k >> 3) & 7);
        // 1 (codes 2 and 5: slice CB, C3).
        if !matches!(k & 7, 0..=5) || k & 0x40 != 0 || hc > 4 {
            return false;
        }
        let valid = 4 - hc;
        // 2.
        let mut h = [0u8; 4];
        h.copy_from_slice(&b[head_at(i)..head_at(i) + 4]);
        if o_head_key_bytes(h)[valid..].iter().any(|&x| x != 0) {
            return false;
        }
        // 3.
        let ke = usize::from(rd16(b, kend_at(i)));
        if ke < kprev || ke > kheap || (valid < 4 && ke != kprev) {
            return false;
        }
        kprev = ke;
        // 4.
        let d = delta(i);
        if d > p.seq_span {
            return false;
        }
        if i >= 1 && k & 0x80 != 0 && d >= delta(i - 1) {
            return false;
        }
        dmin = dmin.min(d);
        dmax = dmax.max(d);
    }
    // 5.
    if kprev != kheap || dmin != 0 || dmax != p.seq_span {
        return false;
    }
    // 6.
    let g = n.div_ceil(16);
    for lane in n..16 * g {
        if b[head_at(lane)..head_at(lane) + 4] != HEAD_PAD_BYTES
            || b[tag_at(lane)] != 0
            || usize::from(rd16(b, kend_at(lane))) != kheap
            || b[kinds_at(lane)] != 0
        {
            return false;
        }
    }
    // 7.
    for j in 0..16 {
        let want: [u8; 4] = if j < g {
            let last = (16 * j + 15).min(n - 1);
            b[head_at(last)..head_at(last) + 4].try_into().unwrap()
        } else {
            HEAD_PAD_BYTES
        };
        if b[HINTS + 4 * j..HINTS + 4 * j + 4] != want {
            return false;
        }
    }
    true
}

// ───────────────────────────── K4 page synthesiser ─────────────────────────────

/// A page whose hint line, groups and seq column satisfy every rule of
/// K4, with random bytes everywhere K4 does not look.
#[derive(Clone)]
pub struct Synth {
    pub page: [u8; PAGE_LEN],
    pub check: GroupCheck,
}

/// Synthesises a valid column region of `n` entries with `seq_w` bytes per
/// delta (`seq_w` = 0 forces a span of 0). `n = 1` forces a span of 0.
pub fn synth(rng: &mut Rng, n: usize, seq_w: usize) -> Synth {
    assert!((1..=256).contains(&n) && matches!(seq_w, 0 | 1 | 2 | 4 | 8));
    let mut b = [0u8; PAGE_LEN];
    rng.fill(&mut b);
    let g = n.div_ceil(16);
    let seq_off = GROUPS + GROUP * g;
    assert!(
        seq_w == 0 || seq_off + n * seq_w <= PAYLOAD_END,
        "test bug: seq column does not fit"
    );
    let cp = rng.below(24) as usize;
    // Heads, valid counts, kend.
    let mut kprev = cp;
    let mut valids = vec![0usize; n];
    for (i, v) in valids.iter_mut().enumerate() {
        *v = if rng.chance(3, 4) {
            4
        } else {
            rng.below(4) as usize
        };
        let mut key = [0u8; 4];
        rng.fill(&mut key[..*v]);
        // Now and then a head of FF or 00 bytes: edges of the signed compare.
        if rng.chance(1, 10) {
            key[..*v].fill(0xFF);
        } else if rng.chance(1, 10) {
            key[..*v].fill(0x00);
        }
        b[head_at(i)..head_at(i) + 4].copy_from_slice(&o_head(&key[..*v]));
        if *v == 4 {
            kprev += rng.below(12) as usize;
        }
        b[kend_at(i)..kend_at(i) + 2].copy_from_slice(&(kprev as u16).to_le_bytes());
    }
    let kheap = kprev;
    // Seq deltas: min 0, max span, SAME_KEY only on strict descents.
    let span: u64 = if n == 1 {
        0
    } else {
        match seq_w {
            0 => 0,
            1 => rng.range(1, 0xFF),
            2 => rng.range(0x100, 0xFFFF),
            4 => rng.range(0x1_0000, 0xFFFF_FFFF),
            _ => rng.range(0x1_0000_0000, u64::MAX),
        }
    };
    let mut d: Vec<u64> = (0..n)
        .map(|_| match rng.below(4) {
            0 => 0,
            1 => span,
            _ => {
                if span == 0 {
                    0
                } else {
                    rng.below(span) + 1
                }
            }
        })
        .collect();
    // Runs of strictly falling deltas, as SAME_KEY runs have.
    let mut i = 1;
    while i < n {
        if rng.chance(1, 4) && d[i - 1] > 0 {
            let len = rng.range(1, 20) as usize;
            for j in i..(i + len).min(n) {
                d[j] = if d[j - 1] == 0 {
                    0
                } else {
                    d[j - 1] - 1 - rng.below(d[j - 1].min(5))
                };
            }
            i += len;
        } else {
            i += 1;
        }
    }
    if n >= 2 {
        let a = rng.below(n as u64) as usize;
        let mut c = rng.below(n as u64) as usize;
        if c == a {
            c = (a + 1) % n;
        }
        d[a] = 0;
        d[c] = span;
    }
    for i in 0..n {
        let same = i >= 1 && d[i] < d[i - 1] && rng.chance(3, 4);
        // Slice CB (C3): the packed kinds 2 and 5 too.
        let code = rng.pick(&[0u8, 1, 2, 3, 4, 5]);
        b[kinds_at(i)] = code | (((4 - valids[i]) as u8) << 3) | if same { 0x80 } else { 0 };
        if seq_w > 0 {
            let at = seq_off + i * seq_w;
            b[at..at + seq_w].copy_from_slice(&d[i].to_le_bytes()[..seq_w]);
        }
    }
    // Unused lanes and hints.
    for lane in n..16 * g {
        b[head_at(lane)..head_at(lane) + 4].copy_from_slice(&HEAD_PAD_BYTES);
        b[tag_at(lane)] = 0;
        b[kend_at(lane)..kend_at(lane) + 2].copy_from_slice(&(kheap as u16).to_le_bytes());
        b[kinds_at(lane)] = 0;
    }
    for j in 0..16 {
        let h: [u8; 4] = if j < g {
            let last = (16 * j + 15).min(n - 1);
            b[head_at(last)..head_at(last) + 4].try_into().unwrap()
        } else {
            HEAD_PAD_BYTES
        };
        b[HINTS + 4 * j..HINTS + 4 * j + 4].copy_from_slice(&h);
    }
    let check = GroupCheck {
        n: n as u16,
        cp_len: cp as u16,
        kheap_len: kheap as u16,
        seq_off: if seq_w == 0 {
            rng.below(4096) as u16
        } else {
            seq_off as u16
        },
        seq_w: seq_w as u8,
        seq_span: span,
    };
    let s = Synth { page: b, check };
    assert!(
        o_validate_groups(&s.page, &s.check),
        "test bug: synthesised page fails the oracle (n {n}, seq_w {seq_w})"
    );
    s
}

/// The `(n, seq_w)` shapes K4 is checked on: one entry, group edges, a
/// full page, and every seq width that fits.
pub fn k4_shapes() -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for n in [1usize, 2, 15, 16, 17, 31, 32, 33, 100, 200, 255, 256] {
        for w in [0usize, 1, 2, 4, 8] {
            if w == 0 || GROUPS + GROUP * n.div_ceil(16) + n * w <= PAYLOAD_END {
                out.push((n, w));
            }
        }
    }
    out
}

/// Calls the scalar reference and every level on `f`, and checks each
/// against `want`.
#[track_caller]
pub fn all_levels<T: PartialEq + std::fmt::Debug>(
    want: &T,
    scalar: impl Fn() -> T,
    level: impl Fn(&Kernels) -> T,
    ctx: &dyn Fn() -> String,
) {
    let s = scalar();
    assert_eq!(&s, want, "{}: scalar reference against the oracle", ctx());
    for k in levels() {
        let got = level(k);
        assert_eq!(
            &got,
            want,
            "{}: level {} against the oracle",
            ctx(),
            k.level()
        );
    }
}

pub use page::{CHECKSUM_LEN, COPY_SLACK};
