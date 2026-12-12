//! SIMD kernels with runtime dispatch for the Gluon storage engine.
//!
//! Every kernel has a scalar implementation in [`scalar`] that defines its exact
//! result. Each SIMD backend must return bit-identical results for every input:
//! SIMD may change how fast Gluon computes something, never what it computes.
//! That rule is what keeps persisted bytes identical across x86-64 and ARM.
//!
//! The backend is chosen once per process by [`kernels`]. It can be forced with
//! the `GLUON_SIMD` environment variable (`scalar`, `neon`, `sse42`, `avx2`,
//! `avx512`); forcing a level the CPU lacks is an error.
//!
//! All `unsafe` code in Gluon's SIMD layer lives in this crate.

use std::fmt;
use std::sync::OnceLock;

pub mod page;
pub mod scalar;
pub mod sort;

// Vector backends load persisted little-endian lanes directly, so they are
// built only for little-endian targets. Big-endian hosts use scalar.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;

#[cfg(target_arch = "x86_64")]
mod x86;

/// A SIMD instruction-set level. Ordered from least to most capable within an
/// architecture; `Scalar` is available everywhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimdLevel {
    /// Portable reference code. Defines every kernel's semantics.
    Scalar,
    /// AArch64 Advanced SIMD (128-bit). Baseline on every AArch64 CPU.
    Neon,
    /// x86-64-v2: SSE4.2 and POPCNT.
    Sse42,
    /// x86-64-v3: AVX2, BMI1, BMI2, LZCNT.
    Avx2,
    /// AVX-512 F, BW, VL, DQ, VBMI, VBMI2 (Ice Lake, Sapphire Rapids, Zen 4 and later).
    Avx512,
}

impl SimdLevel {
    /// Every level, in the order tests and benchmarks should report them.
    pub const ALL: [SimdLevel; 5] = [
        SimdLevel::Scalar,
        SimdLevel::Neon,
        SimdLevel::Sse42,
        SimdLevel::Avx2,
        SimdLevel::Avx512,
    ];

    /// The name used by `GLUON_SIMD`.
    pub const fn name(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Neon => "neon",
            SimdLevel::Sse42 => "sse42",
            SimdLevel::Avx2 => "avx2",
            SimdLevel::Avx512 => "avx512",
        }
    }

    /// Parses a `GLUON_SIMD` value.
    pub fn parse(s: &str) -> Option<SimdLevel> {
        SimdLevel::ALL
            .into_iter()
            .find(|l| l.name().eq_ignore_ascii_case(s.trim()))
    }

    /// Whether this CPU supports the level.
    pub fn is_available(self) -> bool {
        match self {
            SimdLevel::Scalar => true,
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            SimdLevel::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Sse42 => x86::has_sse42(),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => x86::has_avx2(),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => x86::has_avx512(),
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// The most capable level this CPU supports.
    pub fn detect() -> SimdLevel {
        SimdLevel::ALL
            .into_iter()
            .rev()
            .find(|l| l.is_available())
            .unwrap_or(SimdLevel::Scalar)
    }

    /// Every level this CPU supports, scalar first.
    pub fn available() -> Vec<SimdLevel> {
        SimdLevel::ALL
            .into_iter()
            .filter(|l| l.is_available())
            .collect()
    }
}

impl fmt::Display for SimdLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Why a kernel table could not be selected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SimdError {
    /// `GLUON_SIMD` named no known level.
    UnknownLevel(String),
    /// The requested level is not supported by this CPU.
    Unavailable(SimdLevel),
}

impl fmt::Display for SimdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimdError::UnknownLevel(s) => write!(
                f,
                "GLUON_SIMD={s:?} is not a known level (scalar, neon, sse42, avx2, avx512)"
            ),
            SimdError::Unavailable(l) => write!(f, "SIMD level {l} is not supported by this CPU"),
        }
    }
}

impl std::error::Error for SimdError {}

/// A table of kernel entry points for one [`SimdLevel`].
///
/// Safety invariant: a `Kernels` value whose level is not available on the
/// running CPU is never handed out. Only [`Kernels::for_level`] returns tables,
/// and it checks availability first. That is what makes the safe wrapper
/// methods sound even though the pointers may name `#[target_feature]` code.
pub struct Kernels {
    level: SimdLevel,
    rank16_i32: unsafe fn(&[u8; 64], i32) -> (u32, u32),
    match16_u8: unsafe fn(&[u8; 16], u8) -> u16,
    mismatch: unsafe fn(&[u8], &[u8]) -> usize,
}

impl fmt::Debug for Kernels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Kernels")
            .field("level", &self.level)
            .finish()
    }
}

static SCALAR: Kernels = Kernels {
    level: SimdLevel::Scalar,
    rank16_i32: scalar::rank16_i32_unsafe,
    match16_u8: scalar::match16_u8_unsafe,
    mismatch: scalar::mismatch_unsafe,
};

impl Kernels {
    /// The kernel table for `level`, if this CPU supports it.
    pub fn for_level(level: SimdLevel) -> Result<&'static Kernels, SimdError> {
        if !level.is_available() {
            return Err(SimdError::Unavailable(level));
        }
        let table: Option<&'static Kernels> = match level {
            SimdLevel::Scalar => Some(&SCALAR),
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            SimdLevel::Neon => Some(&neon::KERNELS),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Sse42 => Some(&x86::SSE42),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => Some(&x86::AVX2),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => Some(&x86::AVX512),
            #[allow(unreachable_patterns)]
            _ => None,
        };
        table.ok_or(SimdError::Unavailable(level))
    }

    /// The table chosen by `GLUON_SIMD` if set, otherwise the best level this CPU supports.
    pub fn from_env_or_detect() -> Result<&'static Kernels, SimdError> {
        match std::env::var("GLUON_SIMD") {
            Ok(v) if !v.trim().is_empty() => {
                let level = SimdLevel::parse(&v).ok_or(SimdError::UnknownLevel(v))?;
                Kernels::for_level(level)
            }
            _ => Kernels::for_level(SimdLevel::detect()),
        }
    }

    /// The level these kernels were built for.
    pub fn level(&self) -> SimdLevel {
        self.level
    }

    /// Ranks `needle` within a group of 16 signed 32-bit key heads, given as
    /// the 64 bytes stored on disk: 16 little-endian `i32` lanes (design §6.1).
    ///
    /// Returns `(lt, le)`: how many elements are `< needle` and `<= needle`.
    /// For a sorted group these are the lower and upper bound positions. The
    /// group need not be sorted; the counts are exact either way.
    #[inline]
    pub fn rank16_i32(&self, group: &[u8; 64], needle: i32) -> (u32, u32) {
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.rank16_i32)(group, needle) }
    }

    /// Bit `i` of the result is set when `tags[i] == tag`.
    #[inline]
    pub fn match16_u8(&self, tags: &[u8; 16], tag: u8) -> u16 {
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.match16_u8)(tags, tag) }
    }

    /// Index of the first byte where `a` and `b` differ, or the shorter length
    /// if one is a prefix of the other.
    #[inline]
    pub fn mismatch(&self, a: &[u8], b: &[u8]) -> usize {
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.mismatch)(a, b) }
    }
}

/// Hints the CPU to bring the cache line holding `ptr` into the L1 data
/// cache for a read (slice 024): `prfm pldl1keep` on aarch64,
/// `_mm_prefetch` with `_MM_HINT_T0` on x86-64, nothing elsewhere.
///
/// Safe for any pointer value, null, dangling, unaligned or unmapped
/// included: a prefetch never faults, never reads into Rust-visible state
/// and never changes memory. It is a hint only; no result may depend on it.
#[inline(always)]
pub fn prefetch_read<T>(ptr: *const T) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: `prfm` is a hint. The architecture defines it never to
    // fault, whatever the address (null, unmapped and unaligned included),
    // and never to write memory or change a register or flag. The `asm!`
    // block only passes `ptr` in a register; `readonly` and `nostack`
    // describe it exactly.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, preserves_flags, readonly)
        );
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: `prefetcht0` is a hint. It never faults, whatever the address
    // (null, unmapped and unaligned included), and never writes memory.
    // SSE, which `_mm_prefetch` needs, is part of the x86-64 baseline.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr.cast::<i8>());
    }
    #[cfg(any(miri, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
    let _ = ptr;
}

/// The process-wide kernel table, chosen on first use.
///
/// # Panics
///
/// Panics if `GLUON_SIMD` names an unknown level or one this CPU lacks. Call
/// [`Kernels::from_env_or_detect`] at startup to report that as an error instead.
pub fn kernels() -> &'static Kernels {
    static K: OnceLock<&'static Kernels> = OnceLock::new();
    K.get_or_init(|| Kernels::from_env_or_detect().unwrap_or_else(|e| panic!("gluon-simd: {e}")))
}
