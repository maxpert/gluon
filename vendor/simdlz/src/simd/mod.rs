//! Instruction-set levels and the private kernel tables.
//!
//! The codec's leaf operations (copies of 16 and 32 bytes) run once per op, so a
//! call per leaf would cost more than the leaf. The tables therefore hold whole-block entry
//! points (the encode and decode loops, the self-test): each is one
//! function per level, compiled with that level's `#[target_feature]`s, in which the generic,
//! plain-Rust codec body (`enc`, `dec`) is monomorphised over the level's [`Simd`] primitives
//! and inlined. The primitives are the only SIMD code.
//!
//! Every level produces identical bytes: encoder output and decoder results
//! (including the error on corrupt input) equal the scalar level's. The scalar implementation
//! of each primitive defines its semantics.

use core::mem::MaybeUninit;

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
    /// Encodes a block without a dictionary into `dst` (`cap` bytes); see `enc::encode_plain`.
    pub(crate) encode_plain: EncodePlainFn,
    /// Encodes one block with a dictionary; see `enc::encode_dict`.
    pub(crate) encode_dict: EncodeDictFn,
    /// Encodes one part of a block that is written in several; see `enc::encode_part`.
    pub(crate) encode_part: EncodePartFn,
    /// Decodes the ops of a block with 16-bit offsets; see `dec::ops_wide`.
    pub(crate) ops_wide: OpsWideFn,
    /// The same with the dictionary in any place; see `dec::ops_in_place` and `dec::BEHIND_SEAM`.
    pub(crate) ops_behind_seam: OpsInPlaceFn,
    /// The same with nothing before the output; see `dec::APART`.
    pub(crate) ops_apart: OpsInPlaceFn,
    /// The same with 12-bit offsets and no dictionary; see `dec::ops_narrow`.
    pub(crate) ops_narrow: OpsNarrowFn,
    /// The primitive self-test (`--cfg simdlz_internal`).
    #[cfg(simdlz_internal)]
    pub(crate) selftest: unsafe fn() -> Result<u64, String>,
}

pub(crate) type EncodePlainFn =
    unsafe fn(&mut EncScratch, &[u8], *mut u8, usize) -> Result<usize, Error>;
pub(crate) type EncodePartFn =
    unsafe fn(&mut EncScratch, &[u8], usize, *mut u8, usize) -> Result<usize, Error>;
pub(crate) type EncodeDictFn =
    unsafe fn(&mut EncScratch, &[u8], &IndexRef<'_>, *mut u8, usize) -> Result<usize, Error>;
pub(crate) type OpsWideFn = unsafe fn(&[u8], usize, *mut u8, usize, usize, usize) -> bool;
pub(crate) type OpsInPlaceFn = unsafe fn(&[u8], usize, *mut u8, &[u8], usize, usize) -> bool;
pub(crate) type OpsNarrowFn = unsafe fn(&[u8], usize, *mut u8, usize, usize) -> bool;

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

    /// Test-only table: scalar primitives with the control flow of the vector levels (12-bit offsets
    /// eight at a time). Reports `Isa::Scalar`.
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
    /// 16 bytes as the level holds them in a register. With an array, a copy may be compiled to one by
    /// way of the stack.
    type Block: Copy;
    /// Loads 16 bytes from `s`, then stores them at `d` (ranges may overlap). The bytes may be
    /// uninitialised; the copies then are too.
    #[inline(always)]
    unsafe fn copy16(d: *mut u8, s: *const u8) {
        // SAFETY: caller guarantees 16 readable bytes at s, 16 writable at d.
        unsafe { store(d, load::<Self::Block>(s)) }
    }
    /// Loads 32 bytes from `s`, then stores them at `d` (all loads before any store). The bytes may
    /// be uninitialised; the copies then are too.
    #[inline(always)]
    unsafe fn copy32(d: *mut u8, s: *const u8) {
        // SAFETY: caller guarantees 32 readable bytes at s, 32 writable at d; both loads first.
        unsafe {
            let (a, b) = (load::<Self::Block>(s), load::<Self::Block>(s.add(16)));
            store(d, a);
            store(d.add(16), b);
        }
    }
    /// Reads `n` offsets of 12 bits, stored downwards from `end`, and writes them as u16, downwards
    /// from `out` as well: offset `i` at `out - 1 - i`.
    ///
    /// The bytes `first..end` are readable, and nothing else is read. An offset with a byte before
    /// `first`, or in the 3 bytes from there on, may come out as 0. Writes up to
    /// [`OFFSETS_OVERRUN`] more values below the last one.
    unsafe fn offsets12(end: *const u8, first: *const u8, n: usize, out: *mut u16);
}

/// Loads a `T` whose bytes may be uninitialised. The type is what allows that: a `MaybeUninit` may
/// hold such bytes, an integer or a vector register type (`uint8x16_t`, `__m128i`) may not.
///
/// # Safety
/// `size_of::<T>()` readable bytes at `s`.
#[inline(always)]
pub(crate) unsafe fn load<T>(s: *const u8) -> MaybeUninit<T> {
    // SAFETY: caller contract; any bytes are a valid MaybeUninit.
    unsafe { s.cast::<MaybeUninit<T>>().read_unaligned() }
}

/// Stores what [`load`] has loaded.
///
/// # Safety
/// `size_of::<T>()` writable bytes at `d`.
#[inline(always)]
pub(crate) unsafe fn store<T>(d: *mut u8, v: MaybeUninit<T>) {
    // SAFETY: caller contract.
    unsafe { d.cast::<MaybeUninit<T>>().write_unaligned(v) }
}

/// How many values [`Simd::offsets12`] may write below the last one.
pub(crate) const OFFSETS_OVERRUN: usize = 8;

/// The end of [`Simd::offsets12`], two offsets at a time, for every level: `n` offsets that are left.
///
/// # Safety
/// As [`Simd::offsets12`].
#[inline(always)]
pub(crate) unsafe fn offsets12_by_two(
    mut end: *const u8,
    first: *const u8,
    n: usize,
    mut out: *mut u16,
) {
    // SAFETY: 3 bytes are read only if they are behind `first`. n rounded up to even u16 are written.
    unsafe {
        for _ in 0..n.div_ceil(2) {
            let mut v = 0;
            if end.offset_from(first) >= 3 {
                end = end.sub(3);
                v = u32::from_le_bytes([*end, *end.add(1), *end.add(2), 0]);
            }
            out = out.sub(2);
            // The first of the two is in the high bits. A wide block has its offsets in this order.
            out.add(1).write_unaligned(((v >> 12) as u16).to_le());
            out.write_unaligned(((v & 0xFFF) as u16).to_le());
        }
    }
}

/// Generates a level's entry points and its out-of-line encoder and decoder loops. With a feature
/// string every function gets `#[target_feature(enable = ...)]`.
macro_rules! level_entries {
    ($S:ty $(, $feat:literal)?) => {
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        unsafe fn plain_loop<const BITS: u32>(e: &mut $crate::enc::EncScratch, src: &[u8], dst: *mut u8, cap: usize) -> Result<usize, $crate::Error> {
            // SAFETY: forwarded caller contract (the table's level is available).
            unsafe { $crate::enc::encode_plain::<$S, BITS, { $crate::enc::PLAIN_AT }>(e, src, dst, cap) }
        }
        pub(crate) unsafe fn encode_plain(e: &mut $crate::enc::EncScratch, src: &[u8], dst: *mut u8, cap: usize) -> Result<usize, $crate::Error> {
            // SAFETY: forwarded caller contract; the table size is that of the block.
            unsafe {
                match $crate::enc::table_bits(src.len()) {
                    $crate::enc::BITS_1K => plain_loop::<{ $crate::enc::BITS_1K }>(e, src, dst, cap),
                    $crate::enc::BITS_4K => plain_loop::<{ $crate::enc::BITS_4K }>(e, src, dst, cap),
                    _ => plain_loop::<{ $crate::enc::BITS_64K }>(e, src, dst, cap),
                }
            }
        }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        unsafe fn part_loop<const WEAK: bool, const BITS: u32>(e: &mut $crate::enc::EncScratch, src: &[u8], from: usize, dst: *mut u8, cap: usize) -> Result<usize, $crate::Error> {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::enc::encode_part::<$S, WEAK, BITS, { $crate::enc::PLAIN_AT }>(e, src, from, dst, cap) }
        }
        pub(crate) unsafe fn encode_part(e: &mut $crate::enc::EncScratch, src: &[u8], from: usize, dst: *mut u8, cap: usize) -> Result<usize, $crate::Error> {
            // SAFETY: forwarded caller contract.
            unsafe {
                match (e.before.bits, e.before.weak) {
                    // In small blocks both loops find the same but for a few matches behind raw parts, so
                    // there is only one.
                    ($crate::enc::BITS_1K, _) => part_loop::<true, { $crate::enc::BITS_1K }>(e, src, from, dst, cap),
                    ($crate::enc::BITS_4K, _) => part_loop::<true, { $crate::enc::BITS_4K }>(e, src, from, dst, cap),
                    (_, true) => part_loop::<true, { $crate::enc::BITS_64K }>(e, src, from, dst, cap),
                    (_, false) => part_loop::<false, { $crate::enc::BITS_64K }>(e, src, from, dst, cap),
                }
            }
        }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        unsafe fn dict_loop<const BITS: u32, const UNDO: bool>(e: &mut $crate::enc::EncScratch, src: &[u8], ix: &$crate::enc::IndexRef<'_>, dst: *mut u8, cap: usize) -> Result<usize, $crate::Error> {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::enc::encode_dict::<$S, BITS, UNDO>(e, src, ix, dst, cap) }
        }
        pub(crate) unsafe fn encode_dict(e: &mut $crate::enc::EncScratch, src: &[u8], ix: &$crate::enc::IndexRef<'_>, dst: *mut u8, cap: usize) -> Result<usize, $crate::Error> {
            // SAFETY: forwarded caller contract; the table size is that of the block.
            unsafe {
                if src.len() <= $crate::enc::UNDO_MAX {
                    return dict_loop::<{ $crate::enc::IX_SMALL_BITS }, true>(e, src, ix, dst, cap);
                }
                match $crate::enc::dict_table_bits(src.len()) {
                    $crate::enc::IX_SMALL_BITS => dict_loop::<{ $crate::enc::IX_SMALL_BITS }, false>(e, src, ix, dst, cap),
                    _ => dict_loop::<{ $crate::enc::IX_LARGE_BITS }, false>(e, src, ix, dst, cap),
                }
            }
        }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn ops_wide(src: &[u8], n_ops: usize, dst: *mut u8, dn: usize, n: usize, cap: usize) -> bool {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::dec::ops_wide::<$S>(src, n_ops, dst, dn, n, cap) }
        }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn ops_behind_seam(src: &[u8], n_ops: usize, dst: *mut u8, dict: &[u8], n: usize, cap: usize) -> bool {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::dec::ops_in_place::<$S, { $crate::dec::BEHIND_SEAM }>(src, n_ops, dst, dict, n, cap) }
        }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn ops_apart(src: &[u8], n_ops: usize, dst: *mut u8, dict: &[u8], n: usize, cap: usize) -> bool {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::dec::ops_in_place::<$S, { $crate::dec::APART }>(src, n_ops, dst, dict, n, cap) }
        }
        #[inline(never)]
        $(#[target_feature(enable = $feat)])?
        pub(crate) unsafe fn ops_narrow(src: &[u8], n_ops: usize, dst: *mut u8, n: usize, cap: usize) -> bool {
            // SAFETY: forwarded caller contract.
            unsafe { $crate::dec::ops_narrow::<$S>(src, n_ops, dst, n, cap) }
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
            encode_plain: $m::encode_plain,
            encode_dict: $m::encode_dict,
            encode_part: $m::encode_part,
            ops_wide: $m::ops_wide,
            ops_behind_seam: $m::ops_behind_seam,
            ops_apart: $m::ops_apart,
            ops_narrow: $m::ops_narrow,
            #[cfg(simdlz_internal)]
            selftest: $m::selftest,
        }
    };
}
pub(crate) use kernels_of;
