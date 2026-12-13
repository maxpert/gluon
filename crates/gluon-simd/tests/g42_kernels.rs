//! Slice 042, acceptance 3: the harness each new verification kernel is
//! checked in. Every kernel the slice adds (the spec leaves which ones to
//! the implementer: say an order check over the head column, `kend`/`vend`
//! monotonicity, the kind and value-class rules as column compares) must
//! equal its scalar reference at every level this CPU supports, on inputs
//! of every length 0 to 256 at every start alignment (so every tail
//! length), with ties, `FF` bytes and a single rule broken at every
//! position.
//!
//! The kernels do not exist yet, so this file holds the harness
//! ([`check_kernel`]) and the input generators ([`byte_pairs`],
//! [`columns_u16`], [`columns_u32`]) and runs them on the kernels today's
//! verifier already calls with slices (`mismatch`, K13 `copy_slack`) and on
//! K11's column prefix sums. A new kernel `k` adds one test of the shape
//!
//! ```text
//! #[test]
//! fn k_matches_scalar() {
//!     check_kernel("k", &columns_u16(&mut rng, ..), |x| page::k(x), Some(&|x| o_k(x)),
//!                  |kernels, x| kernels.k(x));
//! }
//! ```
//!
//! with `o_k` an oracle written from the kernel's documented semantics, as
//! `g2_util` has one per G2 kernel. Inputs are placed at every alignment
//! by the generators, so a vector loop's head and tail both run.
//!
//! Seeds: `GLUON_G2_SEEDS` (default 1) or `GLUON_G2_SEED`, as `g2_util`.

mod g2_util;

use std::fmt::Debug;

use g2_util::{Rng, levels, seeds};
use gluon_simd::{Kernels, page, scalar};

/// Longest input the harness generates: a page's entry count.
const MAX_LEN: usize = 256;

// ───────────────────────────── the harness ─────────────────────────────

/// Checks one kernel on `inputs`: the scalar reference against `oracle`
/// (when given), then every level against the scalar reference. Each
/// failure names the kernel, the input and the level.
#[track_caller]
pub fn check_kernel<I, O: PartialEq + Debug>(
    name: &str,
    inputs: &[(String, I)],
    reference: impl Fn(&I) -> O,
    oracle: Option<&dyn Fn(&I) -> O>,
    at_level: impl Fn(&'static Kernels, &I) -> O,
) {
    assert!(!inputs.is_empty(), "{name}: test bug: no inputs");
    for (what, x) in inputs {
        let want = reference(x);
        if let Some(o) = oracle {
            assert_eq!(
                want,
                o(x),
                "{name}: {what}: the scalar reference against the oracle"
            );
        }
        for k in levels() {
            assert_eq!(
                at_level(k, x),
                want,
                "{name}: {what}: level {} against the scalar reference",
                k.level()
            );
        }
    }
}

// ───────────────────────────── inputs ─────────────────────────────

/// A slice of `T` that starts `off` elements past a 64-byte boundary.
/// Not `Clone`: a copy would lose the placement.
#[derive(Debug)]
pub struct Placed<T> {
    buf: Vec<T>,
    off: usize,
    len: usize,
}

impl<T: Copy + Default> Placed<T> {
    pub fn new(data: &[T], off: usize) -> Placed<T> {
        let mut buf = vec![T::default(); data.len() + off + 64];
        let size = std::mem::size_of::<T>().max(1);
        let base = (buf.as_ptr() as usize) % 64 / size;
        let skip = ((64 / size) - base) % (64 / size) + off;
        buf[skip..skip + data.len()].copy_from_slice(data);
        Placed {
            buf,
            off: skip,
            len: data.len(),
        }
    }

    pub fn get(&self) -> &[T] {
        &self.buf[self.off..self.off + self.len]
    }
}

/// Byte patterns: random, all zero, all `FF`, the sign-bit edges, and a
/// two-symbol alphabet (long runs of ties).
fn fill_bytes(rng: &mut Rng, len: usize, pattern: usize) -> Vec<u8> {
    match pattern {
        0 => rng.bytes(len),
        1 => vec![0; len],
        2 => vec![0xFF; len],
        3 => (0..len)
            .map(|_| rng.pick(&[0x00, 0x7F, 0x80, 0xFF]))
            .collect(),
        _ => (0..len).map(|_| rng.pick(&[0x61, 0x62])).collect(),
    }
}

/// Two placed byte slices.
pub type Pair = (Placed<u8>, Placed<u8>);

/// A K13-shaped copy.
type CopyFn = dyn Fn(&mut [u8], usize, &[u8]);

/// A source placed, the copy's offset, and `dst`'s length.
pub type Copy3 = (Placed<u8>, usize, usize);

/// Pairs `(a, b)` of every length 0 to [`MAX_LEN`] (and `b` one shorter
/// and one longer), each at a start alignment cycling through 0 to 15,
/// equal or differing at one position (every position for lengths up to
/// 40, 8 positions above).
pub fn byte_pairs(rng: &mut Rng) -> Vec<(String, Pair)> {
    let mut out = Vec::new();
    for len in 0..=MAX_LEN {
        let pattern = len % 5;
        let a = fill_bytes(rng, len, pattern);
        let positions: Vec<usize> = if len <= 40 {
            (0..len).collect()
        } else {
            (0..8)
                .map(|_| rng.below(len as u64) as usize)
                .chain([0, len - 1])
                .collect()
        };
        let mut add = |what: String, b: Vec<u8>, rng: &mut Rng| {
            let (oa, ob) = (rng.below(16) as usize, rng.below(16) as usize);
            out.push((
                format!("len {len} {what} (offsets {oa}, {ob}, pattern {pattern})"),
                (Placed::new(&a, oa), Placed::new(&b, ob)),
            ));
        };
        add("equal".into(), a.clone(), rng);
        for p in positions {
            let mut b = a.clone();
            b[p] ^= 1 << rng.below(8);
            add(format!("differ at {p}"), b, rng);
        }
        let mut longer = a.clone();
        longer.push(rng.below(256) as u8);
        add("b one longer".into(), longer, rng);
        if len > 0 {
            add("b one shorter".into(), a[..len - 1].to_vec(), rng);
        }
    }
    out
}

/// A column of `len` values of the shape a page column has: random,
/// non-decreasing (ties included), strictly increasing, constant, at the
/// maximum, or non-decreasing but for one drop at a random position.
fn column<T: Copy>(
    rng: &mut Rng,
    len: usize,
    shape: usize,
    max: u64,
    of: impl Fn(u64) -> T,
) -> Vec<T> {
    let mut acc = 0u64;
    let drop_at = if len > 0 {
        rng.below(len as u64) as usize
    } else {
        0
    };
    (0..len)
        .map(|i| {
            let v = match shape {
                0 => rng.below(max + 1),
                1 => {
                    acc = (acc + rng.below(3)).min(max);
                    acc
                }
                2 => (i as u64).min(max),
                3 => max / 2,
                4 => max,
                _ => {
                    acc = (acc + 1 + rng.below(4)).min(max);
                    if i == drop_at && acc > 0 {
                        acc - 1
                    } else {
                        acc
                    }
                }
            };
            of(v)
        })
        .collect()
}

/// `u16` columns of every length 0 to [`MAX_LEN`], every shape, at a start
/// alignment cycling through 0 to 31 elements.
pub fn columns_u16(rng: &mut Rng) -> Vec<(String, Placed<u16>)> {
    let mut out = Vec::new();
    for len in 0..=MAX_LEN {
        for shape in 0..6 {
            let off = (len + shape) % 32;
            let c = column(rng, len, shape, u64::from(u16::MAX), |v| v as u16);
            out.push((
                format!("len {len} shape {shape} offset {off}"),
                Placed::new(&c, off),
            ));
        }
    }
    out
}

/// `u32` columns, as [`columns_u16`].
pub fn columns_u32(rng: &mut Rng) -> Vec<(String, Placed<u32>)> {
    let mut out = Vec::new();
    for len in 0..=MAX_LEN {
        for shape in 0..6 {
            let off = (len + shape) % 16;
            let c = column(rng, len, shape, u64::from(u32::MAX), |v| v as u32);
            out.push((
                format!("len {len} shape {shape} offset {off}"),
                Placed::new(&c, off),
            ));
        }
    }
    out
}

// ───────────────────────────── the verifier's kernels today ─────────────────────────────

#[test]
fn mismatch_every_length_alignment_and_position() {
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0x0042_0005);
        let inputs = byte_pairs(&mut rng);
        let oracle = |x: &Pair| {
            let (a, b) = (x.0.get(), x.1.get());
            a.iter().zip(b).take_while(|(p, q)| p == q).count()
        };
        check_kernel(
            &format!("seed {seed}: mismatch"),
            &inputs,
            |x| scalar::mismatch(x.0.get(), x.1.get()),
            Some(&oracle),
            |k, x| k.mismatch(x.0.get(), x.1.get()),
        );
    }
}

#[test]
fn copy_slack_every_length_and_alignment() {
    // The copy lands at `at`; bytes before it never change, the copy is
    // exact, and nothing is written past `dst.len()` (the slack after the
    // copy is unspecified, so only the copy and the prefix are compared).
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0x0042_0006);
        let mut inputs = Vec::new();
        for len in 0..=MAX_LEN {
            let src = fill_bytes(&mut rng, len, len % 5);
            let at = rng.below(40) as usize;
            let room = rng.pick(&[0usize, 1, 31, 32, 40]);
            let off = len % 16;
            inputs.push((
                format!("len {len} at {at} room {room} offset {off}"),
                (Placed::new(&src, off), at, at + len + room),
            ));
        }
        let run = |copy: &CopyFn, x: &Copy3| {
            let (src, at, dst_len) = (x.0.get(), x.1, x.2);
            let mut dst = vec![0xA5u8; dst_len];
            copy(&mut dst, at, src);
            (dst[..at].to_vec(), dst[at..at + src.len()].to_vec())
        };
        let oracle = |x: &Copy3| (vec![0xA5u8; x.1], x.0.get().to_vec());
        check_kernel(
            &format!("seed {seed}: copy_slack"),
            &inputs,
            |x| run(&page::copy_slack, x),
            Some(&oracle),
            |k, x| run(&|d, a, s| k.copy_slack(d, a, s), x),
        );
    }
}

#[test]
fn prefix_sums_every_length_shape_and_alignment() {
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0x0042_0007);
        let start16 = rng.below(1 << 16) as u16;
        check_kernel(
            &format!("seed {seed}: prefix_sum_u16"),
            &columns_u16(&mut rng),
            |x| {
                let mut out = vec![0u16; x.get().len()];
                page::prefix_sum_u16(x.get(), start16, &mut out);
                out
            },
            Some(&|x: &Placed<u16>| {
                let mut acc = start16;
                x.get()
                    .iter()
                    .map(|&l| {
                        acc = acc.wrapping_add(l);
                        acc
                    })
                    .collect()
            }),
            |k, x| {
                let mut out = vec![0u16; x.get().len()];
                k.prefix_sum_u16(x.get(), start16, &mut out);
                out
            },
        );
        let start32 = rng.below(1 << 32) as u32;
        check_kernel(
            &format!("seed {seed}: prefix_sum_u32"),
            &columns_u32(&mut rng),
            |x| {
                let mut out = vec![0u32; x.get().len()];
                page::prefix_sum_u32(x.get(), start32, &mut out);
                out
            },
            Some(&|x: &Placed<u32>| {
                let mut acc = start32;
                x.get()
                    .iter()
                    .map(|&l| {
                        acc = acc.wrapping_add(l);
                        acc
                    })
                    .collect()
            }),
            |k, x| {
                let mut out = vec![0u32; x.get().len()];
                k.prefix_sum_u32(x.get(), start32, &mut out);
                out
            },
        );
    }
}

#[test]
fn the_generators_cover_every_length_and_alignment() {
    let mut rng = Rng::new(42);
    let pairs = byte_pairs(&mut rng);
    for len in 0..=MAX_LEN {
        assert!(
            pairs.iter().any(|(_, (a, _))| a.get().len() == len),
            "test bug: no pair of length {len}"
        );
    }
    let cols = columns_u16(&mut rng);
    for off in 0..32 {
        let lens: Vec<usize> = cols
            .iter()
            .filter(|(w, _)| w.ends_with(&format!("offset {off}")))
            .map(|(_, c)| c.get().len())
            .collect();
        assert!(lens.len() > 10, "test bug: few columns at offset {off}");
    }
    // A placed slice starts exactly `off` elements past a 64-byte boundary.
    for off in 0..16 {
        let p = Placed::new(&[1u8, 2, 3], off);
        assert_eq!(p.get().as_ptr() as usize % 64, off, "test bug: placement");
        let q = Placed::new(&[1u32, 2, 3], off);
        assert_eq!(
            q.get().as_ptr() as usize % 64,
            (4 * off) % 64,
            "test bug: placement"
        );
    }
}
