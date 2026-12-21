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
    // `GB2` page kernels (slice 035); semantics in [`page`].
    xxh3_4088: unsafe fn(&[u8; page::CHECKSUM_LEN], u64) -> u64,
    xxh3_4096: unsafe fn(&[u8; page::PAGE_LEN], u64) -> u64,
    validate_groups: unsafe fn(&[u8; page::PAGE_LEN], &page::GroupCheck) -> bool,
    heads16: unsafe fn(&[u8; 64], &[u8; 16], usize) -> [u8; 64],
    prefix_sum_u16: unsafe fn(&[u16], u16, &mut [u16]),
    prefix_sum_u32: unsafe fn(&[u32], u32, &mut [u32]),
    leaf_position_sum: unsafe fn(&[u8; 16], usize) -> u32,
    seq_column: unsafe fn(&[u64], u64, usize, &mut [u8]),
    copy_slack: unsafe fn(&mut [u8], usize, &[u8]),
    wanted_pages: unsafe fn(&[u64; 4], &[u8]) -> u64,
    // Page verification kernels (slice 042); semantics in [`page`].
    order_heads: unsafe fn(&[u8; page::PAGE_LEN], usize) -> page::HeadOrder,
    value_rules: unsafe fn(&[u8; page::PAGE_LEN], &page::ValueCheck) -> page::ValueSummary,
    // Slice CB speed fix: K17 split by the page's trailer codec.
    value_rules_plain: unsafe fn(&[u8; page::PAGE_LEN], &page::ValueCheck) -> page::ValueSummary,
    value_rules_packed: unsafe fn(&[u8; page::PAGE_LEN], &page::ValueCheck) -> page::ValueSummary,
    // Range-tombstone kernels (slice 049b); semantics in [`scalar`].
    rank16_u64: unsafe fn(&[u64; 16], usize, u64) -> (u32, u32),
    first_le_u64: unsafe fn(&[u64], u64) -> usize,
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
    xxh3_4088: page::xxh3_4088_unsafe,
    xxh3_4096: page::xxh3_4096_unsafe,
    validate_groups: page::validate_groups_unsafe,
    heads16: page::heads16_unsafe,
    prefix_sum_u16: page::prefix_sum_u16_unsafe,
    prefix_sum_u32: page::prefix_sum_u32_unsafe,
    leaf_position_sum: page::leaf_position_sum_unsafe,
    seq_column: page::seq_column_unsafe,
    copy_slack: page::copy_slack_unsafe,
    wanted_pages: page::wanted_pages_unsafe,
    order_heads: page::order_heads_unsafe,
    value_rules: page::value_rules_unsafe,
    value_rules_plain: page::value_rules_plain_unsafe,
    value_rules_packed: page::value_rules_unsafe,
    rank16_u64: scalar::rank16_u64_unsafe,
    first_le_u64: scalar::first_le_u64_unsafe,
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

    /// K1: XXH3-64 of a page without its checksum field ([`page::xxh3_4088`]).
    #[inline]
    pub fn xxh3_4088(&self, data: &[u8; page::CHECKSUM_LEN], seed: u64) -> u64 {
        let planted = page::hook_k1(self.level, data);
        let data = planted.as_ref().unwrap_or(data);
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.xxh3_4088)(data, seed) }
    }

    /// K1: XXH3-64 of one page ([`page::xxh3_4096`]).
    #[inline]
    pub fn xxh3_4096(&self, data: &[u8; page::PAGE_LEN], seed: u64) -> u64 {
        let planted = page::hook_k1(self.level, data);
        let data = planted.as_ref().unwrap_or(data);
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.xxh3_4096)(data, seed) }
    }

    /// K4: the column rules of a key page ([`page::validate_groups`]).
    #[inline]
    pub fn validate_groups(&self, page: &[u8; page::PAGE_LEN], p: &page::GroupCheck) -> bool {
        let planted = page::hook_k4(page, p);
        let page = planted.as_ref().unwrap_or(page);
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.validate_groups)(page, p) }
    }

    /// K10: 16 keys to stored heads ([`page::heads16`]).
    #[inline]
    pub fn heads16(&self, raw: &[u8; 64], valid: &[u8; 16], lanes: usize) -> [u8; 64] {
        // SAFETY: tables are only handed out for available levels (see type docs).
        let mut out = unsafe { (self.heads16)(raw, valid, lanes) };
        page::hook_k10(&mut out, lanes);
        out
    }

    /// K11: inclusive `u16` prefix sum ([`page::prefix_sum_u16`]).
    ///
    /// # Panics
    ///
    /// When `out.len() != lens.len()`.
    #[inline]
    pub fn prefix_sum_u16(&self, lens: &[u16], start: u16, out: &mut [u16]) {
        assert_eq!(out.len(), lens.len(), "prefix_sum_u16: out and lens differ");
        // SAFETY: tables are only handed out for available levels (see type
        // docs); the lengths were checked above.
        unsafe { (self.prefix_sum_u16)(lens, start, out) }
    }

    /// K11: inclusive `u32` prefix sum, `rend` ([`page::prefix_sum_u32`]).
    ///
    /// # Panics
    ///
    /// When `out.len() != lens.len()`.
    #[inline]
    pub fn prefix_sum_u32(&self, lens: &[u32], start: u32, out: &mut [u32]) {
        assert_eq!(out.len(), lens.len(), "prefix_sum_u32: out and lens differ");
        // SAFETY: tables are only handed out for available levels (see type
        // docs); the lengths were checked above.
        unsafe { (self.prefix_sum_u32)(lens, start, out) };
        page::hook_k11_rend(lens, out);
    }

    /// K11: the fence-leaf position sum ([`page::leaf_position_sum`]).
    #[inline]
    pub fn leaf_position_sum(&self, run: &[u8; 16], k: usize) -> u32 {
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.leaf_position_sum)(run, k) }
    }

    /// K12: the seq column ([`page::seq_column`]).
    ///
    /// # Panics
    ///
    /// When `width` is not 0, 1, 2, 4 or 8, or `out.len() != seqs.len() × width`.
    #[inline]
    pub fn seq_column(&self, seqs: &[u64], base: u64, width: usize, out: &mut [u8]) {
        assert!(
            matches!(width, 0 | 1 | 2 | 4 | 8),
            "seq_column: width {width} is not 0, 1, 2, 4 or 8"
        );
        assert_eq!(
            Some(out.len()),
            seqs.len().checked_mul(width),
            "seq_column: out is not seqs.len() × width bytes"
        );
        // SAFETY: tables are only handed out for available levels (see type
        // docs); width and lengths were checked above.
        unsafe { (self.seq_column)(seqs, base, width, out) };
        page::hook_k12(seqs, width, out);
    }

    /// K13: a copy that may write 32 bytes of slack ([`page::copy_slack`]).
    ///
    /// # Panics
    ///
    /// When `at + src.len() > dst.len()`.
    #[inline]
    pub fn copy_slack(&self, dst: &mut [u8], at: usize, src: &[u8]) {
        assert!(
            at.checked_add(src.len())
                .is_some_and(|end| end <= dst.len()),
            "copy_slack: the copy passes dst"
        );
        let saved = page::hook_k13_pre(dst, at, src);
        // SAFETY: tables are only handed out for available levels (see type
        // docs); the bounds were checked above.
        unsafe { (self.copy_slack)(dst, at, src) };
        page::hook_k13_post(dst, at, src, saved);
    }

    /// K15: the wanted-page bitmap ([`page::wanted_pages`]).
    #[inline]
    pub fn wanted_pages(&self, select: &[u64; 4], rend: &[u8]) -> u64 {
        let planted = page::hook_k15(select, rend);
        let select = planted.as_ref().unwrap_or(select);
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.wanted_pages)(select, rend) }
    }

    /// K16: the key order on the head column ([`page::order_heads`]).
    #[inline]
    pub fn order_heads(&self, page: &[u8; page::PAGE_LEN], n: usize) -> page::HeadOrder {
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.order_heads)(page, n) }
    }

    /// K17: the value columns of a key or index page
    /// ([`page::value_rules`]).
    #[inline]
    pub fn value_rules(
        &self,
        page: &[u8; page::PAGE_LEN],
        p: &page::ValueCheck,
    ) -> page::ValueSummary {
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.value_rules)(page, p) }
    }

    /// K17 on a page whose trailer codec is known (slice CB speed fix):
    /// `packed` false (codec 0, and every index page) is
    /// [`page::value_rules_plain`], which rejects kinds 2 and 5; `packed`
    /// true (codec 1) is [`page::value_rules`]. The same verdicts as
    /// [`Kernels::value_rules`] followed by F2's "codec 0 has no packed
    /// kind", with no per-page look for the packed codes.
    #[inline]
    pub fn value_rules_codec(
        &self,
        page: &[u8; page::PAGE_LEN],
        p: &page::ValueCheck,
        packed: bool,
    ) -> page::ValueSummary {
        let f = if packed {
            self.value_rules_packed
        } else {
            self.value_rules_plain
        };
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { f(page, p) }
    }

    /// Slice 049b: `(lt, le)`, how many of `heads[..n]` are `< needle` and
    /// `<= needle`, compared as unsigned `u64` ([`scalar::rank16_u64`]).
    /// Lanes `n..16` are ignored, whatever they hold.
    ///
    /// # Panics
    ///
    /// When `n > 16`.
    #[inline]
    pub fn rank16_u64(&self, heads: &[u64; 16], n: usize, needle: u64) -> (u32, u32) {
        assert!(n <= 16, "rank16_u64: n {n} is above 16");
        // SAFETY: tables are only handed out for available levels (see type
        // docs); `n` was checked above.
        unsafe { (self.rank16_u64)(heads, n, needle) }
    }

    /// Slice 049b: how many elements of `seqs` are `> snapshot`
    /// ([`scalar::first_le_u64`]). For a strictly descending list that is
    /// the index of the first element `<= snapshot` (`seqs.len()` if none).
    #[inline]
    pub fn first_le_u64(&self, seqs: &[u64], snapshot: u64) -> usize {
        // SAFETY: tables are only handed out for available levels (see type docs).
        unsafe { (self.first_le_u64)(seqs, snapshot) }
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
