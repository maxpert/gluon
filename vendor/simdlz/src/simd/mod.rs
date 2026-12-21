//! Instruction-set levels and the private kernel tables.
//!
//! The codec's leaf operations (a 16-byte compare, a 32-byte copy) run once per sequence, so a
//! call per leaf would cost more than the leaf. The tables therefore hold whole-block entry
//! points (`encode`, the decode entries, the replay index build, the self-test): each is one
//! function per level, compiled with that level's `#[target_feature]`s, in which the generic,
//! plain-Rust codec body (`enc`, `dec`) is monomorphised over the level's [`Simd`] primitives
//! and inlined. The primitives are the only SIMD code.
//!
//! Every level produces identical bytes: encoder output, index tables and decoder results
//! (including the error on corrupt input) equal the scalar level's. The scalar implementation
//! of each primitive defines its semantics.

use crate::dec::Spl;
use crate::enc::{EncScratch, IndexRef};
use crate::{Error, Isa};

pub(crate) mod scalar;
#[cfg(simdlz_internal)]
mod selftest;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) mod neon;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

/// Whole-block entry points for one level.
///
/// Safety invariant: a table whose level is not available on the running CPU is never handed
/// out; only [`Kernels::for_isa`] returns ISA tables and it checks availability first
/// (`scalar_w32` uses scalar primitives only). That makes calling the pointers sound although
/// they name `#[target_feature]` code.
pub(crate) struct Kernels {
    pub(crate) isa: Isa,
    /// Encodes `src` into `dst` (`cap` bytes); see `enc::encode_impl`.
    pub(crate) encode: EncodeFn,
    /// Decodes into a `[dictionary | block | tail]` buffer, then copies the block to `out`.
    pub(crate) dec_own_into: OwnIntoFn,
    /// Decodes into a `[dictionary | block | tail]` buffer and leaves the block there.
    pub(crate) dec_own_ref: OwnRefFn,
    /// Decodes a block without a dictionary into exactly `out`.
    pub(crate) dec_exact: ExactFn,
    /// Decodes a block without a dictionary into `n + ZPAD` writable, possibly uninitialised
    /// bytes.
    pub(crate) dec_append: AppendFn,
    /// The replay-built dictionary index (`dict.rs`).
    pub(crate) build_replay: unsafe fn(&[u8], &[u8]) -> Vec<u32>,
    /// The primitive self-test (`--cfg simdlz_internal`).
    #[cfg(simdlz_internal)]
    pub(crate) selftest: unsafe fn() -> Result<u64, String>,
}

pub(crate) type EncodeFn =
    unsafe fn(&mut EncScratch, &[u8], &IndexRef<'_>, *mut u8, usize) -> Result<usize, Error>;
pub(crate) type OwnIntoFn =
    unsafe fn(&mut Vec<u8>, &mut [u8], usize, &[u8], &mut [u8]) -> Result<(), Error>;
pub(crate) type OwnRefFn =
    unsafe fn(&mut Vec<u8>, &mut [u8], usize, &[u8], usize) -> Result<(), Error>;
pub(crate) type ExactFn = unsafe fn(&mut Vec<u8>, &[u8], &mut [u8]) -> Result<(), Error>;
pub(crate) type AppendFn = unsafe fn(&mut Vec<u8>, &[u8], usize, *mut u8) -> Result<(), Error>;

/// aarch64 parse loop: one streak of four probes unrolled (same bytes as the rolled loop; the
/// rolled one is faster on x86, where the unrolled loop spilled).
pub(crate) const UNROLL_PROBES: bool = cfg!(target_arch = "aarch64");
/// x86 parse: each exit of the search loop (in-block candidate; dictionary tag only) enters its
/// own copy of the candidate code, with the in-block-candidate flag a constant, and the dictionary
/// range check (`probe_rest`) moves into that code's dictionary branch (a failed check is a
/// miss either way: same decisions, same bytes). Measured on Ivy Bridge (P6, nci d16384,
/// LBR): with one copy, its in-block-candidate test after the two exits merged mispredicted on
/// ~15% of candidates (the baseline's on 0.2%: history aliasing of the two exit branches, which sit
/// 4 bytes apart), +15% branch mispredictions per block in all. aarch64 keeps one copy.
pub(crate) const SPLIT_EXITS: bool = cfg!(target_arch = "x86_64");
/// aarch64 copy-out after a dictionary decode: the level's 32-byte copies; x86 keeps libc
/// `memcpy` (`rep movsb`, measured faster on Ivy Bridge).
pub(crate) const SIMD_COPY_OUT: bool = cfg!(target_arch = "aarch64");
/// aarch64 decode loop: the plain capacity; x86 hides it from the optimiser (with a constant
/// capacity LLVM rewrites the cursor as base + index, one more add per update).
pub(crate) const PLAIN_CAP: bool = cfg!(target_arch = "aarch64");
/// x86 exact-size decode (`MODE_EXACT`): the sequence whose 4x batch reserve failed is decoded
/// by `seq_exact` at the failed reserve, inside the batch loop; aarch64 records it and decodes
/// it after the loop. Measured (P4-exact crate instructions per block): on x86 (callgrind) the
/// call inside is 0.99x (SSE4.2) and 0.93x (scalar) of the call after; on aarch64 (counters)
/// it is 1.02x (NEON) and 1.04x (scalar).
pub(crate) const EXACT_SEQ_IN_LOOP: bool = cfg!(target_arch = "x86_64");
/// x86 `MODE_UNINIT` in-output offsets 2..=31: the byte-by-byte copy is inlined as a cold loop
/// instead of called. On x86-64 a value live across a call needs one of the six callee-saved
/// registers, and the batch keeps more than six live: with the 17 call sites in the loop the
/// batch spilled the offsets word, the offset cursor and the sequence count. Measured on Ivy
/// Bridge (`simdlz-gate counters`, P3-append-hot geomean crate / baseline instructions): SSE4.2
/// 1.057 -> 1.040, scalar 1.061 -> 1.017. aarch64 (ten callee-saved registers) keeps the call.
pub(crate) const INLINE_OVERLAP_BYTES: bool = cfg!(target_arch = "x86_64");
/// x86 `MODE_UNINIT`: the 4x batch room test compares against the precomputed bound, as the
/// other modes do, instead of recomputing the distance (aarch64 keeps the distance form, one
/// value fewer live). On top of `INLINE_OVERLAP_BYTES`, on Ivy Bridge (P3-append-hot geomean
/// crate / baseline): SSE4.2 instructions 1.040 -> 1.011, cycles 1.046 -> 1.024.
pub(crate) const UNINIT_ROOM_BOUND: bool = cfg!(target_arch = "x86_64");

impl Kernels {
    /// The table of `isa`, if this CPU runs it.
    pub(crate) fn for_isa(isa: Isa) -> Result<&'static Kernels, Error> {
        if !isa.is_available() {
            return Err(Error::IsaUnavailable(isa));
        }
        let t: Option<&'static Kernels> = match isa {
            Isa::Scalar => Some(&scalar::KERNELS),
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Isa::Neon => Some(&neon::KERNELS),
            #[cfg(target_arch = "x86_64")]
            Isa::Sse42 => Some(&x86::SSE42),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => Some(&x86::AVX2),
            #[allow(unreachable_patterns)]
            _ => None,
        };
        t.ok_or(Error::IsaUnavailable(isa))
    }

    /// The best table of this CPU.
    pub(crate) fn detect() -> &'static Kernels {
        Kernels::for_isa(Isa::detect()).unwrap_or(&scalar::KERNELS)
    }

    /// Test-only table: scalar primitives driven through the AVX2 level's control flow
    /// (32-byte compare width, 32-then-16 RLE prefilter chunks). Reports `Isa::Scalar`.
    #[cfg(simdlz_internal)]
    pub(crate) fn scalar_w32() -> &'static Kernels {
        &scalar::KERNELS_W32
    }
}

pub(crate) fn is_available(isa: Isa) -> bool {
    match isa {
        Isa::Scalar => true,
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Isa::Neon => std::arch::is_aarch64_feature_detected!("neon"),
        #[cfg(target_arch = "x86_64")]
        Isa::Sse42 => x86::has_sse42(),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => x86::has_avx2(),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// The SIMD primitives of one level. Every method is `#[inline(always)]` so it is compiled
/// inside the level's `#[target_feature]` entry point. Semantics are those of the scalar impl.
///
/// # Safety
/// Callers guarantee the pointer ranges each method documents are valid.
pub(crate) trait Simd: Copy + 'static {
    /// Width of [`Simd::mismatch_w`]: 16, or 32 for AVX2.
    const CMP_W: usize;
    /// Decode loop shape (x86 tuning; the aarch64 levels keep the defaults): bit `1 << MODE`
    /// (`dec::MODE_*`) set bounds that mode's SAFE 4x batch loop (offsets checked) by the token
    /// end pointer instead of a sequence count, which frees the count's register (or its stack
    /// slot and the reload) across the batch. Same bytes, same checks. Per level and mode
    /// because Ivy Bridge measured it both ways (see the level impls).
    const DEC_TOKEN_END_SAFE: u8 = 0;
    /// As `DEC_TOKEN_END_SAFE`, for the FAST 4x loop (offsets past the floor check).
    const DEC_TOKEN_END_FAST: u8 = 0;
    /// Decode loop shape (x86 tuning; the aarch64 levels and x86 scalar keep the default): each
    /// sequence of a 4x batch loads its own offset (one 1- or 2-byte load) instead of
    /// extracting it from the batch's offsets word, which then is not kept live across the
    /// batch. Same bytes read, same checks.
    const DEC_OFF_LOADS: bool = false;
    /// Index of the first `i < CMP_W` with `a[i] != b[i]`, or `CMP_W` if all equal.
    /// Reads `CMP_W` bytes from each.
    unsafe fn mismatch_w(a: *const u8, b: *const u8) -> usize;
    /// Loads 16 bytes from `s`, then stores them at `d` (ranges may overlap).
    unsafe fn copy16(d: *mut u8, s: *const u8);
    /// Loads 32 bytes from `s`, then stores them at `d` (all loads before any store).
    unsafe fn copy32(d: *mut u8, s: *const u8);
    /// Stores 16 copies of `v` at `d`.
    unsafe fn fill16(d: *mut u8, v: u8);
    /// `dst[i] = src[i] as u8` (truncation) for i < n.
    unsafe fn narrow_u16(dst: *mut u8, src: *const u16, n: usize);
    /// Counts positions `i` with `p[i] == p[i+1] == p[i+2] == p[i+3]` for i in 0..end, where
    /// `end` is any value the impl picks with `end + 3 <= n`; returns `(count, end)`.
    /// The caller counts the rest. (Scalar steps eight positions at a time in integer code.)
    unsafe fn run4_count(p: *const u8, n: usize) -> (usize, usize);
    /// `off` in 2..=31, `ml` <= 32: builds `p[i] = *(dst - off + i % off)` for i < 32 (reads 32
    /// bytes at dst - off; uses only the first `off`), then stores `p[..16]` at dst if
    /// `ml <= 16`, else `p[..32]`.
    unsafe fn overlap_short(dst: *mut u8, off: usize, ml: usize);
    /// `off` in 2..=31: the same 32-byte `p`, stored at dst + k for k = 0, st, 2 st, ... while
    /// k < ml, st = `STRIDE32[off]`.
    unsafe fn overlap_run32(dst: *mut u8, off: usize, ml: usize);
    /// The decoder's sequence loop (`dec::spl_impl`), not inlined, compiled with this level's
    /// features.
    unsafe fn spl<const DICT: bool, const OFF8: bool, const MODE: u8>(
        s: &Spl<'_>,
        dst: *mut u8,
        cap: usize,
        dn: usize,
    ) -> Result<*const u8, Error>;
}

/// `MASKS32[off][i] = i % off` for offsets 1..31 (the overlap shuffles).
#[repr(align(32))]
pub(crate) struct Masks32(pub(crate) [[u8; 32]; 32]);
pub(crate) static MASKS32: Masks32 = {
    let mut m = [[0u8; 32]; 32];
    let mut off = 1;
    while off < 32 {
        let mut i = 0;
        while i < 32 {
            m[off][i] = (i % off) as u8;
            i += 1;
        }
        off += 1;
    }
    Masks32(m)
};
/// The largest multiple of `off` <= 32 (overlap store stride).
pub(crate) static STRIDE32: [u8; 32] = {
    let mut s = [32u8; 32];
    let mut off = 2;
    while off < 32 {
        s[off] = ((32 / off) * off) as u8;
        off += 1;
    }
    s
};

/// Generates a level's entry points and its out-of-line decoder loop. With a feature string
/// every function gets `#[target_feature(enable = ...)]`.
macro_rules! level_entries {
    ($S:ty $(, $feat:literal)?) => {
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn encode(e: &mut $crate::enc::EncScratch, src: &[u8], ix: &$crate::enc::IndexRef<'_>, dst: *mut u8, cap: usize) -> Result<usize, $crate::Error> {
            // SAFETY: forwarded caller contract (the table's level is available).
            unsafe { $crate::enc::encode_impl::<$S>(e, src, ix, dst, cap) }
        }
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn dec_own_into(rle: &mut Vec<u8>, buf: &mut [u8], dn: usize, src: &[u8], out: &mut [u8]) -> Result<(), $crate::Error> {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::dec::own_into_impl::<$S>(rle, buf, dn, src, out) }
        }
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn dec_own_ref(rle: &mut Vec<u8>, buf: &mut [u8], dn: usize, src: &[u8], n: usize) -> Result<(), $crate::Error> {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::dec::own_ref_impl::<$S>(rle, buf, dn, src, n) }
        }
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn dec_exact(rle: &mut Vec<u8>, src: &[u8], out: &mut [u8]) -> Result<(), $crate::Error> {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::dec::exact_impl::<$S>(rle, src, out) }
        }
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn dec_append(rle: &mut Vec<u8>, src: &[u8], n: usize, dst: *mut u8) -> Result<(), $crate::Error> {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::dec::append_impl::<$S>(rle, src, n, dst) }
        }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn spl<const DICT: bool, const OFF8: bool, const MODE: u8>(s: &$crate::dec::Spl<'_>, dst: *mut u8, cap: usize, dn: usize) -> Result<*const u8, $crate::Error> {
            // SAFETY: forwarded caller contract (dec.rs).
            unsafe { $crate::dec::spl_impl::<$S, DICT, OFF8, MODE>(s, dst, cap, dn) }
        }
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn build_replay(dict: &[u8], prefix: &[u8]) -> Vec<u32> {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::dict::replay_impl::<$S>(dict, prefix) }
        }
        #[cfg(simdlz_internal)]
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn selftest() -> Result<u64, String> {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::simd::selftest::run::<$S>() }
        }
    };
}
pub(crate) use level_entries;

/// The table of a module generated by [`level_entries!`].
macro_rules! kernels_of {
    ($isa:expr, $m:ident) => {
        $crate::simd::Kernels {
            isa: $isa,
            encode: $m::encode,
            dec_own_into: $m::dec_own_into,
            dec_own_ref: $m::dec_own_ref,
            dec_exact: $m::dec_exact,
            dec_append: $m::dec_append,
            build_replay: $m::build_replay,
            #[cfg(simdlz_internal)]
            selftest: $m::selftest,
        }
    };
}
pub(crate) use kernels_of;
