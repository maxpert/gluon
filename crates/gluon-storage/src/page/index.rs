//! Index pages of a table v2 (slice 038; design 03 §1.3 "Index pages",
//! §1.6 "Index page", design 04 §1.6 "Index level 0", §1.8 "Index level 0").
//!
//! An index page is a `GB2` page with `kind = 1` and trailer `page_type` 2,
//! laid out exactly as a key page (§1.3, the same derived section offsets,
//! zero gaps, `prefix16`, hints, unused lanes, canonical form). Entry *i* is
//! the last user key of one child, with that child's last sequence number;
//! entries order by `(separator ascending, last seq descending)`.
//!
//! **The index kind rule** (slice 038: "a 2-byte value at `C` < 2"). An
//! index page is never checked against the table's `(C, O)`:
//!
//! - every entry's kind code is 0 (`Value`, inline); codes 1, 3 and 4 are
//!   `Corruption`, and `HAS_TOMBSTONE`, `HAS_LARGE`, `HAS_RUN` are clear,
//!   `run_pages`, `rend_off` and `rhash_off` are 0;
//! - at level 0 every value is exactly 2 bytes, `[run, front]`, so
//!   `vheap_len = 2n`, with `run ≤ 64` and `1 ≤ front ≤ 64`;
//! - above level 0 every value is empty (`vheap_len = 0`).
//!
//! **`SAME_KEY` is level-wide** (the index form of "object-wide"): it is
//! set exactly when the entry's separator equals the previous separator of
//! the same level, so two children whose last entries share a user key
//! (a key continued with `CONT_NEXT`) give equal separators with
//! descending seqs. `CONT_PREV` and `CONT_NEXT` link consecutive pages of
//! one level the same way. `UNIQUE_KEYS` and `ALL_PLAIN` follow the key
//! page rules.
//!
//! **Children.** `ilevel` is the page's level and `aux` the logical page of
//! its first child.
//!
//! - Level 0: child *i* is the key page at `aux + i + Σ run[t]` for `t < i`
//!   (design 04 §1.6). Consecutive level 0 pages tile the group region:
//!   `aux[j+1] = aux[j] + n[j] + Σ run` over page *j*; the first `aux` is 0
//!   and the last page ends at `group_pages`.
//! - Level *k* > 0: child *i* is the index page at `aux + i`, which has
//!   `ilevel = k − 1` and lies in `[index_first, index_first +
//!   index_pages)`. Consecutive pages of a level tile the level below.
//!
//! **Page cuts** (design 04 §1.4, "Index pages follow the same rule with
//! the same minimum fill"): an index page closes before an entry when the
//! derived layout with it would pass `0xFE8` (rule 1), when `n` would pass
//! 256 (rule 2), or by the tie rule at the table's `tie_min_fill` with the
//! payload and `n` shares (rule 3). Rules 4 and 5 never apply. Levels are
//! built until one has a single page, the root; `index_levels ≥ 1`.

use gluon_simd::Kernels;

use crate::error::{Error, Result};
use crate::key::Seq;

use super::canary::Canary;
use super::layout::{H_AUX, H_ILEVEL, rd32};
use super::{GroupRef, KeyPageView, PageBuf, planted};

/// `page_type` of an index page in the trailer (design 03 §1.2).
pub const PAGE_TYPE_INDEX: u8 = 2;

/// The header's kind byte of an index page (design 03 §1.3).
pub(crate) const KIND_INDEX_PAGE: u8 = 1;

fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(format!("GB2 index: {}", msg.into()))
}

/// The logical page of an index page's root: `index_first + index_pages −
/// 1`, with `index_levels ≥ 1` and `index_pages ≥ 1`.
fn root(ctx: &IndexContext) -> Result<u32> {
    if ctx.index_levels == 0 || ctx.index_pages == 0 {
        return Err(corrupt("no index levels or no index pages"));
    }
    u32::try_from(u64::from(ctx.index_first) + u64::from(ctx.index_pages) - 1)
        .map_err(|_| corrupt("the index root passes 2^32 pages"))
}

/// The children of a verified index page at `level`, bounded (design 03
/// §1.6, design 04 §1.8 "Index level 0"): level 0: `aux + n + Σ run ≤
/// group_pages`; above: `[aux, aux + n)` inside the index region. Returns
/// `aux`.
pub(crate) fn check_children(
    v: &KeyPageView<'_>,
    page: &PageBuf,
    level: u8,
    ctx: &IndexContext,
) -> Result<u32> {
    let aux = rd32(page, H_AUX);
    let n = v.len() as u64;
    let at = v.page_no();
    if level == 0 {
        let runs: u64 = (0..v.len())
            .map(|i| u64::from(v.slot(i).first().copied().unwrap_or(0)))
            .sum();
        if u64::from(aux) + n + runs > u64::from(ctx.group_pages) {
            return Err(corrupt(format!(
                "level 0 page {at}: its children pass group_pages"
            )));
        }
    } else {
        let lo = u64::from(ctx.index_first);
        let hi = lo + u64::from(ctx.index_pages);
        if u64::from(aux) < lo || u64::from(aux) + n > hi {
            return Err(corrupt(format!(
                "level {level} page {at}: its children leave the index region"
            )));
        }
    }
    Ok(aux)
}

/// What parsing an index page and descending the tree need from the
/// footer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexContext {
    pub object_id: u64,
    /// The object seed ([`super::ObjectIdentity::seed`]).
    pub seed: u64,
    pub group_pages: u32,
    pub index_first: u32,
    pub index_pages: u32,
    pub index_levels: u8,
}

/// One entry of an index page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexEntry {
    /// The separator: the child's last user key.
    pub key: Vec<u8>,
    /// The child's last sequence number.
    pub seq: Seq,
    /// `SAME_KEY` (level-wide).
    pub same_key: bool,
    /// Level 0: the child's `(run, front)`; above level 0: `None`.
    pub group: Option<(u8, u8)>,
}

/// An index page that passed every page-level rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexPage {
    page_no: u32,
    level: u8,
    aux: u32,
    flags: u16,
    entries: Vec<IndexEntry>,
}

impl IndexPage {
    /// Logical page of this index page.
    pub fn page_no(&self) -> u32 {
        self.page_no
    }

    /// `ilevel`.
    pub fn level(&self) -> u8 {
        self.level
    }

    /// Logical page of the first child.
    pub fn aux(&self) -> u32 {
        self.aux
    }

    /// The header's flags.
    pub fn flags(&self) -> u16 {
        self.flags
    }

    /// The entries, in page order.
    pub fn entries(&self) -> &[IndexEntry] {
        &self.entries
    }
}

/// Parses and verifies the index page `page` at logical page `page_no`,
/// expected at level `level`: the trailer (checksum under `ctx.seed`,
/// `object_id`, `page_no`, `page_type` 2, codec, reserved), the `GB2` page
/// rules of a key page, the index kind rule of this module, `ilevel =
/// level < index_levels`, and the bounds of its children (level 0: `aux +
/// n + Σ run ≤ group_pages`; above: `[aux, aux + n)` inside the index
/// region). `Corruption` on any failure, never a panic.
pub fn parse_index_page(
    page: &PageBuf,
    page_no: u32,
    level: u8,
    ctx: &IndexContext,
) -> Result<IndexPage> {
    if level >= ctx.index_levels {
        return Err(corrupt(format!(
            "page {page_no}: level {level} is not below index_levels {}",
            ctx.index_levels
        )));
    }
    let v = KeyPageView::parse_index(
        page,
        page_no,
        level,
        ctx.object_id,
        ctx.seed,
        gluon_simd::kernels(),
    )?;
    let aux = check_children(&v, page, level, ctx)?;
    let entries = (0..v.len())
        .map(|i| {
            let e = v.entry(i);
            let group = match (level, v.slot(i)) {
                (0, &[run, front]) => Some((run, front)),
                _ => None,
            };
            IndexEntry {
                key: e.key,
                seq: e.seq,
                same_key: e.same_key,
                group,
            }
        })
        .collect();
    Ok(IndexPage {
        page_no,
        level,
        aux,
        flags: v.flags(),
        entries,
    })
}

/// **Tree descent** (tests until G4): from the root (`index_first +
/// index_pages − 1`, level `index_levels − 1`), at each page the first
/// entry whose `(separator, seq)` is at or after `(key, snapshot)` in
/// internal order names the child; at level 0 that child is the answer, as
/// a [`GroupRef`] (its logical page, `run`, `front`, separator and seq).
/// `Ok(None)` when `(key, snapshot)` is after every entry of the root.
///
/// Every page is read through `fetch(logical page)` and parsed with
/// [`parse_index_page`] at the level descent expects: the root at
/// `index_levels − 1`, each child at its parent's level − 1, and a child of
/// a level *k* > 0 page must lie in the index region. So descent fetches
/// at most `index_levels` pages and cannot loop, whatever the bytes
/// (design 03 §1.6). An error from `fetch` is returned as is.
pub fn descend<'p>(
    ctx: &IndexContext,
    fetch: &mut dyn FnMut(u32) -> Result<&'p PageBuf>,
    key: &[u8],
    snapshot: Seq,
    kernels: &'static Kernels,
) -> Result<Option<GroupRef>> {
    let mut no = root(ctx)?;
    let mut level = ctx.index_levels - 1;
    let mut at_root = true;
    loop {
        let page = fetch(no)?;
        // Canary: the level is taken from the page, so nothing bounds the
        // steps of a descent through a page that names itself.
        if planted(Canary::DescentNoLevelCheck) {
            level = page[H_ILEVEL];
        }
        if level >= ctx.index_levels {
            return Err(corrupt(format!(
                "page {no}: level {level} is not below index_levels"
            )));
        }
        let v = KeyPageView::parse_index(page, no, level, ctx.object_id, ctx.seed, kernels)?;
        let aux = check_children(&v, page, level, ctx)?;
        let i = v.seek_internal(key, snapshot);
        if i == v.len() {
            if at_root {
                return Ok(None);
            }
            // The parent's separator is at or after the needle, and it is
            // this child's last entry: a tree that disagrees is corrupt.
            return Err(corrupt(format!(
                "page {no}: every separator is before one its parent routed here"
            )));
        }
        if level == 0 {
            // Child i is the key page at aux + i + Σ run[t] for t < i;
            // `check_children` bounded the sum by group_pages.
            let runs: u64 = (0..i)
                .map(|t| u64::from(v.slot(t).first().copied().unwrap_or(0)))
                .sum();
            let &[run, front] = v.slot(i) else {
                return Err(corrupt(format!(
                    "page {no}: a level 0 value of the wrong size"
                )));
            };
            let page_no = u64::from(aux) + i as u64 + runs;
            let e = v.entry(i);
            return Ok(Some(GroupRef {
                page: u32::try_from(page_no).map_err(|_| corrupt("a key page past 2^32 pages"))?,
                run,
                front,
                last_key: e.key,
                last_seq: e.seq,
            }));
        }
        // `check_children` kept [aux, aux + n) inside the index region.
        no = aux + i as u32;
        level -= 1;
        at_root = false;
    }
}
