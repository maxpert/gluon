//! The in-place key-page reader (slice 035, G2): [`KeyPageView`] reads a
//! verified `GB2` key page where it lies, as `GB1`'s `BlockReader` does,
//! with the kernels of one SIMD level. [`validate_key_page`] is K4 at page
//! level.
//!
//! **Slice 035 red commit:** every body is `unimplemented!()`. The
//! signatures and the documented semantics are what the red tests pin.

use gluon_simd::Kernels;

use crate::error::Result;
use crate::key::Seq;

use super::{PageBuf, PageEntry, TableContext, ValueLoc};

/// **K4 at page level**: checks the key page `page` at logical page
/// `page_no` of the table `ctx` against every rule [`super::parse_key_page`]
/// checks, using `kernels` (K1 at 4,088 bytes for the checksum, K4's
/// column rules, `mismatch` for key order).
///
/// Accepts and rejects exactly the pages `parse_key_page` accepts and
/// rejects, at every level. Every rejection is `Error::Corruption`, never a
/// panic, and no allocation is sized from an unchecked field.
pub fn validate_key_page(
    page: &PageBuf,
    page_no: u32,
    ctx: &TableContext,
    kernels: &'static Kernels,
) -> Result<()> {
    let _ = (page, page_no, ctx, kernels);
    unimplemented!("slice 035: validate_key_page (K4)")
}

/// A key page that passed every page-level rule of design 04 §1.8, read
/// in place: no entry is decoded until it is asked for.
///
/// Built by [`KeyPageView::parse_with_kernels`], which accepts and rejects
/// exactly the pages [`super::parse_key_page`] does. Every accessor reads
/// the page through the kernels it was parsed with; results never depend
/// on the level.
#[derive(Debug, Clone, Copy)]
pub struct KeyPageView<'a> {
    page: &'a PageBuf,
    kernels: &'static Kernels,
}

impl<'a> KeyPageView<'a> {
    /// [`KeyPageView::parse_with_kernels`] with the process-wide kernels
    /// (`gluon_simd::kernels()`).
    pub fn parse(page: &'a PageBuf, page_no: u32, ctx: &TableContext) -> Result<Self> {
        Self::parse_with_kernels(page, page_no, ctx, gluon_simd::kernels())
    }

    /// Verifies `page` as [`validate_key_page`] does and returns a view of
    /// it that uses `kernels` for every search. Tests use this to force a
    /// SIMD level.
    pub fn parse_with_kernels(
        page: &'a PageBuf,
        page_no: u32,
        ctx: &TableContext,
        kernels: &'static Kernels,
    ) -> Result<Self> {
        let _ = (page, page_no, ctx, kernels);
        unimplemented!("slice 035: KeyPageView::parse_with_kernels")
    }

    /// The SIMD level's kernels this view uses.
    pub fn kernels(&self) -> &'static Kernels {
        self.kernels
    }

    /// Entries, `1..=256`.
    pub fn len(&self) -> usize {
        unimplemented!("slice 035: KeyPageView::len")
    }

    /// Always false for a parsed page.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Logical page of this key page.
    pub fn page_no(&self) -> u32 {
        unimplemented!("slice 035: KeyPageView::page_no")
    }

    /// The header's flags.
    pub fn flags(&self) -> u16 {
        let _ = self.page;
        unimplemented!("slice 035: KeyPageView::flags")
    }

    /// The header's `run_pages`.
    pub fn run_pages(&self) -> u32 {
        unimplemented!("slice 035: KeyPageView::run_pages")
    }

    /// `rend[n-1]`: the run's length (0 without a run).
    pub fn run_len(&self) -> u32 {
        unimplemented!("slice 035: KeyPageView::run_len")
    }

    /// Whether every entry's kind is `RunValue` (design 04 §1.3): derived at
    /// page-in, no format bit. The fast-path question of acceptance 8.
    pub fn all_run(&self) -> bool {
        unimplemented!("slice 035: KeyPageView::all_run")
    }

    /// Entry `i`, decoded: equal to `parse_key_page(..).entries()[i]`.
    ///
    /// # Panics
    ///
    /// When `i ≥ len()`.
    pub fn entry(&self, i: usize) -> PageEntry {
        let _ = i;
        unimplemented!("slice 035: KeyPageView::entry")
    }

    /// Where entry `i`'s value is: equal to `entry(i).value`.
    ///
    /// # Panics
    ///
    /// When `i ≥ len()`.
    pub fn value(&self, i: usize) -> ValueLoc {
        let _ = i;
        unimplemented!("slice 035: KeyPageView::value")
    }

    /// **K2**, page seek: the index of the first entry whose user key is
    /// `≥ key`, or `len()` when there is none. `key` may be any bytes,
    /// longer than 1,024 included. `rank16` on the hints, `rank16` on the
    /// group, then a binary search by full key (`mismatch`) inside the head
    /// tie run.
    pub fn seek(&self, key: &[u8]) -> usize {
        let _ = key;
        unimplemented!("slice 035: KeyPageView::seek (K2)")
    }

    /// **K3**, point search: the index of the first entry whose user key
    /// equals `key`, if any. K2's ranks, then `match16` on the tags of the
    /// tie run, following it into later groups.
    pub fn find(&self, key: &[u8]) -> Option<usize> {
        let _ = key;
        unimplemented!("slice 035: KeyPageView::find (K3)")
    }

    /// **K3** at a snapshot: the index of the first entry whose user key
    /// equals `key` and whose seq is `≤ snapshot` (entries of one key are
    /// newest first, so this is the visible version in this page), if any.
    pub fn get(&self, key: &[u8], snapshot: Seq) -> Option<usize> {
        let _ = (key, snapshot);
        unimplemented!("slice 035: KeyPageView::get (K3)")
    }

    /// **K15** over this page's `rend` column: bit `j` is set exactly when
    /// a selected entry (bit `i` of `select`, `select[i / 64] >> (i %
    /// 64)`) is a `RunValue` with a byte in run page `j`. Bits of `select`
    /// at `i ≥ len()` are ignored; a page without a run gives 0.
    pub fn wanted_pages(&self, select: &[u64; 4]) -> u64 {
        let _ = select;
        unimplemented!("slice 035: KeyPageView::wanted_pages (K15)")
    }

    /// As [`super::KeyPage::verify_run_page`], with K1 at 4,096 bytes:
    /// XXH3-64 of run page `j` with `SEED_FILE` equals `rhash[j]`, and the
    /// last run page is zero past the run. `Corruption` otherwise, or when
    /// `j ≥ run_pages`.
    pub fn verify_run_page(&self, j: u32, run_page: &PageBuf) -> Result<()> {
        let _ = (j, run_page);
        unimplemented!("slice 035: KeyPageView::verify_run_page (K1)")
    }
}
