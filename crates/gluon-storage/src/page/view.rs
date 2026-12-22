//! The in-place key-page reader (slice 035, G2): [`KeyPageView`] reads a
//! verified `GB2` key page where it lies, as `GB1`'s `BlockReader` does,
//! with the kernels of one SIMD level. [`validate_key_page`] is K4 at page
//! level.
//!
//! Verification ([`check`]) accepts exactly the pages G1's
//! [`super::parse_key_page`] accepts. It runs the same rules, in an order
//! that lets the kernels carry the column work:
//!
//! 1. the trailer, with the checksum by K1 at 4,088 bytes;
//! 2. the header (with `FLAG_ILV` against the table, and on an ILV page
//!    with a run its head: design 06 §I.2.3, rules I1 and I2), the derived
//!    section offsets and the zero gaps (each gap checked with `mismatch`
//!    against a zero page), `cp_len`, `prefix16`;
//! 3. **K4** (`validate_groups`): kinds codes, short heads, `kend` order and
//!    bounds, seq deltas and their `SAME_KEY` descents, seq bounds, unused
//!    lanes and hints, for every entry at once;
//! 4. **K16** (`order_heads`, slice 042): the key order on the head column,
//!    16 entries at a time, `SAME_KEY` on every strict rise, and the mask of
//!    entries whose head ties the previous one;
//! 5. **K17** (`value_rules`, slice 042): `vend`, `rend` and the class of
//!    every value as column compares, and the flags the entries imply;
//!    then the large bounds of the entries K17 marks, the flags, `run_pages`,
//!    `SAME_KEY` on entry 0 and `cp_len` maximal;
//! 6. one pass over the entries for the rules that need the key: its length,
//!    its tag (the key stitched into a stack buffer that already holds the
//!    prefix, by 16-byte moves) and, only where K16 found a head tie, its
//!    order against the previous key (valid counts, then the suffixes by
//!    `mismatch`, in place).
//!
//! The order of the rules differs from G1's; the set does not, so the
//! verdicts are equal. Every rejection is `Error::Corruption`; nothing is
//! allocated, and every index is checked before use, so a kernel that
//! accepted a bad page could not make this code panic.
//!
//! Search (K2, K3) follows `GB1`'s reader: `rank16` on the hint line and on
//! the groups gives the head tie run of the needle; `seek` binary-searches
//! it by full key, `find` filters it with `match16` on the tags and
//! follows it across groups.

use std::cmp::Ordering;

use gluon_simd::Kernels;
use gluon_simd::page::{COPY_SLACK, GroupCheck, ValueCheck, ValueRole};

use crate::coding::SEED_FILE;
use crate::error::{Error, Result};
use crate::key::{MAX_KEY_LEN, MAX_SEQ, Seq, head, key_hash, tag};

use super::canary::Canary;
use super::index::{KIND_INDEX_PAGE, PAGE_TYPE_INDEX};
use super::layout::*;
use super::parse::check_large_bounds;
use super::{
    INLINE_LIMIT, LargeRef, MAX_ENTRIES, MAX_RUN_BYTES, MAX_RUN_PAGES, PAGE_SIZE, PAGE_TYPE_DATA,
    PageBuf, PageEntry, RUN_VALUE_MAX, TableContext, ValueKind, ValueLoc, planted,
};

fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(format!("GB2: {}", msg.into()))
}

thread_local! {
    /// Slice CC (IL9+IL10 minor 4): the rule of design 06 the last page
    /// check that failed on this thread enforces, and the page it failed
    /// on: set only on a failure (never on the hot path that passes), and
    /// taken by `Db::verify` right after the parse. The parsers' error type
    /// is the crate's `Error`, so the tag travels beside it, typed; verify
    /// never classifies a failure by its text.
    static PAGE_RULE: std::cell::Cell<Option<(crate::verify::Rule, u32)>> =
        const { std::cell::Cell::new(None) };
}

/// Slice CC: tags `e`, a page check's failure on page `page_no`, with
/// `rule` ([`take_page_rule`]).
#[cold]
fn ruled(rule: crate::verify::Rule, page_no: u32, e: Error) -> Error {
    PAGE_RULE.with(|c| c.set(Some((rule, page_no))));
    e
}

/// Slice CC: the rule tag of the last page check that failed on this
/// thread since the last call (`None`: no tag, or none failed), and its
/// page. Verify calls it once before a parse (to clear) and once after a
/// failure.
pub(crate) fn take_page_rule() -> Option<(crate::verify::Rule, u32)> {
    PAGE_RULE.with(|c| c.take())
}

/// A page of zeros: the right-hand side of every zero check.
static ZEROS: PageBuf = [0u8; PAGE_SIZE];

/// Whether `b` is all zero (`b` is at most a page).
fn zero(k: &Kernels, b: &[u8]) -> bool {
    match ZEROS.get(..b.len()) {
        Some(z) => k.mismatch(b, z) == b.len(),
        None => b.iter().all(|&x| x == 0),
    }
}

/// `Less`/`Equal`/`Greater` of `a` against `b`, bytewise, via `mismatch`.
#[inline]
fn cmp_bytes(k: &Kernels, a: &[u8], b: &[u8]) -> Ordering {
    let m = k.mismatch(a, b);
    match (a.get(m), b.get(m)) {
        (Some(x), Some(y)) => x.cmp(y),
        _ => a.len().cmp(&b.len()),
    }
}

/// Slice 050 (fix round, R1): a user key where a key or index page holds
/// it, in its three parts (the page prefix, the head's valid bytes, the
/// suffix), or a key's bytes whole. A shell's walk compares the separators
/// of two pages through these, with no copy of either key.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KeyRef<'a> {
    prefix: &'a [u8],
    head: [u8; 4],
    /// The head's valid bytes, `0..=4`.
    valid: u8,
    suffix: &'a [u8],
}

impl<'a> KeyRef<'a> {
    /// The key `key`, whole.
    #[inline]
    pub(crate) fn whole(key: &'a [u8]) -> KeyRef<'a> {
        KeyRef {
            prefix: key,
            head: [0; 4],
            valid: 0,
            suffix: &[],
        }
    }

    /// The key's three parts, in order.
    #[inline]
    fn parts(&self) -> [&[u8]; 3] {
        [
            self.prefix,
            self.head.get(..usize::from(self.valid)).unwrap_or(&[]),
            self.suffix,
        ]
    }

    /// The key's length in bytes.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.prefix.len() + usize::from(self.valid) + self.suffix.len()
    }

    /// Order of this key against `other`, bytewise (as the keys' bytes
    /// whole would compare), in place.
    #[inline]
    pub(crate) fn cmp_with(&self, other: &KeyRef<'_>, k: &Kernels) -> Ordering {
        cmp_parts(k, self.parts(), other.parts())
    }

    /// Whether this key equals `other`.
    #[inline]
    pub(crate) fn eq_with(&self, other: &KeyRef<'_>, k: &Kernels) -> bool {
        self.len() == other.len() && self.cmp_with(other, k) == Ordering::Equal
    }
}

/// Order of the concatenation of `a`'s parts against `b`'s, bytewise: the
/// overlap of the current parts at a time, by `mismatch` when it is 16
/// bytes or more, else byte by byte.
fn cmp_parts(k: &Kernels, a: [&[u8]; 3], b: [&[u8]; 3]) -> Ordering {
    let (mut ai, mut bi) = (0usize, 0usize);
    let (mut x, mut y): (&[u8], &[u8]) = (a[0], b[0]);
    loop {
        while x.is_empty() && ai + 1 < a.len() {
            ai += 1;
            x = a[ai];
        }
        while y.is_empty() && bi + 1 < b.len() {
            bi += 1;
            y = b[bi];
        }
        if x.is_empty() || y.is_empty() {
            // A key that ended first is a prefix of the other.
            return (!x.is_empty()).cmp(&!y.is_empty());
        }
        let n = x.len().min(y.len());
        let (xs, xr) = x.split_at(n);
        let (ys, yr) = y.split_at(n);
        let m = if n >= 16 {
            k.mismatch(xs, ys)
        } else {
            xs.iter().zip(ys).take_while(|(p, q)| p == q).count()
        };
        if let (Some(p), Some(q)) = (xs.get(m), ys.get(m)) {
            return p.cmp(q);
        }
        x = xr;
        y = yr;
    }
}

/// Bits `lo..hi` set, for `lo <= hi <= 16`.
#[inline]
fn lane_mask(lo: usize, hi: usize) -> u32 {
    ((1u32 << hi) - 1) & !((1u32 << lo) - 1)
}

/// A view's layout, unpacked (the iterator's per-page copy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FullMeta(Layout);

/// IL1 (design 06 §I.2.3): the ILV head of a key page that has `FLAG_ILV`
/// and `HAS_RUN` (8 bytes at `rend_off + 4n`: `base` u32, `head` u16, a
/// reserved u16 that is 0), and the number of value pages the page's range
/// covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IlvRange {
    /// Logical page of the value page holding the page's first stream
    /// byte.
    pub base: u32,
    /// Offset of that byte in its page, `0..=4,095`.
    pub head: u16,
    /// `ceil((head + rend[n-1]) / 4,096)`, `1..=64`: the `rhash` entries.
    pub covered: u32,
}

/// A view's layout, kept apart from its bytes in 40 bytes (slice 038: a
/// cached key page keeps it beside its bytes, so a hit derives nothing;
/// the table iterator keeps it beside the group it read). Every offset and
/// length of a page fits a `u16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ViewMeta {
    seq_base: Seq,
    page_no: u32,
    run_len: u32,
    flags: u16,
    n: u16,
    cp: u16,
    seq_off: u16,
    vend_off: u16,
    rend_off: u16,
    rhash_off: u16,
    kheap_off: u16,
    kheap_len: u16,
    vheap_off: u16,
    run_pages: u8,
    seq_w: u8,
    all_run: AllRun,
}

/// [`Layout::all_run`] packed into [`ViewMeta`]: an enum, so that
/// `Option<ViewMeta>` takes no tag of its own (slice 045: a cached key
/// page's handle stays within `PAGE_CHARGE`'s floor).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AllRun {
    Unknown,
    No,
    Yes,
}

impl ViewMeta {
    #[inline]
    fn pack(l: &Layout) -> ViewMeta {
        // Every field is bounded by the page (offsets < 4,096, n ≤ 256,
        // run_pages ≤ 64, seq_w ≤ 8) on any view `check` or `trusted` made.
        let w = |x: usize| x.min(usize::from(u16::MAX)) as u16;
        ViewMeta {
            seq_base: l.seq_base,
            page_no: l.page_no,
            run_len: l.run_len,
            flags: l.flags,
            n: w(l.n),
            cp: w(l.cp),
            seq_off: w(l.seq_off),
            vend_off: w(l.vend_off),
            rend_off: w(l.rend_off),
            rhash_off: w(l.rhash_off),
            kheap_off: w(l.kheap_off),
            kheap_len: w(l.kheap_len),
            vheap_off: w(l.vheap_off),
            run_pages: l.run_pages.min(255) as u8,
            seq_w: l.seq_w.min(8) as u8,
            all_run: match l.all_run {
                None => AllRun::Unknown,
                Some(false) => AllRun::No,
                Some(true) => AllRun::Yes,
            },
        }
    }

    #[inline]
    fn unpack(&self) -> Layout {
        Layout {
            page_no: self.page_no,
            flags: self.flags,
            n: usize::from(self.n),
            cp: usize::from(self.cp),
            seq_w: usize::from(self.seq_w),
            seq_off: usize::from(self.seq_off),
            vend_off: usize::from(self.vend_off),
            rend_off: usize::from(self.rend_off),
            rhash_off: usize::from(self.rhash_off),
            kheap_off: usize::from(self.kheap_off),
            kheap_len: usize::from(self.kheap_len),
            vheap_off: usize::from(self.vheap_off),
            run_pages: u32::from(self.run_pages),
            run_len: self.run_len,
            seq_base: self.seq_base,
            all_run: match self.all_run {
                AllRun::Unknown => None,
                AllRun::No => Some(false),
                AllRun::Yes => Some(true),
            },
        }
    }
}

/// The numbers of a verified key page that its readers use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    page_no: u32,
    flags: u16,
    n: usize,
    cp: usize,
    seq_w: usize,
    seq_off: usize,
    vend_off: usize,
    rend_off: usize,
    rhash_off: usize,
    kheap_off: usize,
    kheap_len: usize,
    vheap_off: usize,
    run_pages: u32,
    run_len: u32,
    seq_base: Seq,
    /// `None` on a trusted view: derived on demand.
    all_run: Option<bool>,
}

impl Layout {
    /// The layout an early stop of [`check_until`] returns (benchmark only).
    fn placeholder(page_no: u32) -> Layout {
        Layout {
            page_no,
            flags: 0,
            n: 0,
            cp: 0,
            seq_w: 0,
            seq_off: 0,
            vend_off: 0,
            rend_off: 0,
            rhash_off: 0,
            kheap_off: 0,
            kheap_len: 0,
            vheap_off: 0,
            run_pages: 0,
            run_len: 0,
            seq_base: 0,
            all_run: Some(false),
        }
    }
}

thread_local! {
    /// Page verifications (K1 and K4) run on this thread (slice 038,
    /// acceptance 5): `table2::page_checks`.
    static CHECKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one page verification on this thread.
#[inline]
pub(crate) fn count_check() {
    CHECKS.with(|c| c.set(c.get() + 1));
}

/// Page verifications run on this thread so far.
pub(crate) fn checks() -> u64 {
    CHECKS.with(std::cell::Cell::get)
}

/// What a `GB2` page is checked as: a key page of a table, or an index page
/// at an expected level (slice 038). Both share every layout rule; they
/// differ in the trailer's `page_type`, the kind byte, `ilevel` and `aux`,
/// the group position (key pages only) and the value rule (key pages: the
/// classes under `(C, O)`; index pages: kind 0 and the index value rule).
#[derive(Debug, Clone, Copy)]
pub(crate) enum Role<'c> {
    Key(&'c TableContext),
    Index {
        object_id: u64,
        seed: u64,
        level: u8,
    },
}

/// Every page-level rule of design 04 §1.8, as [`super::parse_key_page`]
/// applies them; the layout of an accepted page.
fn check(page: &PageBuf, page_no: u32, role: Role<'_>, k: &'static Kernels) -> Result<Layout> {
    check_collect(page, page_no, role, k, None)
}

/// Where [`check`] appends each entry's full user key as it verifies it
/// (slice 038: the reader builds the resident index level 0 from the
/// verification pass, with no second decode): the keys end to end in
/// `bytes`, each key's end offset pushed to `ends`.
pub(crate) struct KeyCollect<'o> {
    pub(crate) bytes: &'o mut Vec<u8>,
    pub(crate) ends: &'o mut Vec<usize>,
}

fn check_collect(
    page: &PageBuf,
    page_no: u32,
    role: Role<'_>,
    k: &'static Kernels,
    collect: Option<&mut KeyCollect<'_>>,
) -> Result<Layout> {
    check_until::<STOP_NONE>(page, page_no, role, k, collect)
}

/// Steps of [`check_until`] (slice 042's step benchmark): `STOP_K1` returns
/// after the trailer and K1, `STOP_HEADER` after the header and section
/// rules, `STOP_GROUPS` after K4, `STOP_COLUMNS` after K16, K17 and the
/// page-wide rules (before the pass over the keys), `STOP_NONE` runs every
/// rule. An early stop returns a placeholder layout; only the benchmark
/// asks for one.
const STOP_NONE: u8 = 0;
const STOP_K1: u8 = 1;
const STOP_HEADER: u8 = 2;
const STOP_GROUPS: u8 = 3;
const STOP_COLUMNS: u8 = 4;

fn check_until<const STOP: u8>(
    page: &PageBuf,
    page_no: u32,
    role: Role<'_>,
    k: &'static Kernels,
    collect: Option<&mut KeyCollect<'_>>,
) -> Result<Layout> {
    check_summed::<STOP>(page, page_no, role, k, collect, None)
}

/// [`check_until`] with `sum`, when given, standing for the K1 checksum of
/// the page's first 4,088 bytes (slice 047, V: the caller computed it).
///
/// IL1 (design 06 §I.2.3): one branch on the page's `FLAG_ILV` picks the
/// body, so a page without the flag (every runs table's page, and every
/// index page) runs the pre-IL1 code, with each ILV rule compiled out, and
/// only `ILV_TABLE`'s rule I1 left. The IL1 fix round measured the rules
/// inline at +2-5% per page on `seq0_bench` `parse` and `validate`: they
/// spilled the key loop's registers.
#[inline]
fn check_summed<const STOP: u8>(
    page: &PageBuf,
    page_no: u32,
    role: Role<'_>,
    k: &'static Kernels,
    collect: Option<&mut KeyCollect<'_>>,
    sum: Option<u64>,
) -> Result<Layout> {
    if rd16(page, H_FLAGS) & FLAG_ILV != 0 {
        check_ilv::<STOP>(page, page_no, role, k, collect, sum)
    } else {
        check_body::<STOP, false>(page, page_no, role, k, collect, sum)
    }
}

/// [`check_body`] for a page with `FLAG_ILV`, kept out of line so the
/// compiler never inlines it next to the runs-table body.
#[inline(never)]
fn check_ilv<const STOP: u8>(
    page: &PageBuf,
    page_no: u32,
    role: Role<'_>,
    k: &'static Kernels,
    collect: Option<&mut KeyCollect<'_>>,
    sum: Option<u64>,
) -> Result<Layout> {
    check_body::<STOP, true>(page, page_no, role, k, collect, sum)
}

/// [`check_summed`] on a page whose `FLAG_ILV` is `ILV`.
fn check_body<const STOP: u8, const ILV: bool>(
    page: &PageBuf,
    page_no: u32,
    role: Role<'_>,
    k: &'static Kernels,
    mut collect: Option<&mut KeyCollect<'_>>,
    sum: Option<u64>,
) -> Result<Layout> {
    use crate::verify::Rule as R;
    count_check();
    let b = page;
    let what = match role {
        Role::Key(_) => "key page",
        Role::Index { .. } => "index page",
    };
    let at = |msg: &str| corrupt(format!("{what} at {page_no}: {msg}"));
    let (seed, object_id, page_type, kind_byte) = match role {
        Role::Key(ctx) => (ctx.seed, ctx.object_id, PAGE_TYPE_DATA, KIND_KEY_PAGE),
        Role::Index {
            object_id, seed, ..
        } => (seed, object_id, PAGE_TYPE_INDEX, KIND_INDEX_PAGE),
    };

    // The trailer (design 03 §1.2), the checksum by K1.
    let Some(sealed) = b.first_chunk::<T_CHECKSUM>() else {
        return Err(at("short page"));
    };
    let computed = match sum {
        Some(c) => c,
        None => k.xxh3_4088(sealed, seed),
    };
    if computed != rd64(b, T_CHECKSUM) {
        return Err(at("checksum mismatch"));
    }
    if rd64(b, T_OBJECT_ID) != object_id {
        return Err(at("wrong object_id"));
    }
    if rd32(b, T_PAGE_NO) != page_no {
        return Err(at("wrong page_no"));
    }
    if b[T_PAGE_TYPE] != page_type {
        return Err(at("wrong page_type"));
    }
    // Slice FMT-A: before every other rule of the page.
    if is_newer(b) {
        return Err(newer_error(b));
    }
    // Slice CB (design 06 §3.1): a key page's trailer `codec` and `dict`
    // are F1, F2 and F4's (below); an index page's are 0.
    let codec = b[T_CODEC];
    let dict = rd16(b, T_RESERVED);
    if matches!(role, Role::Index { .. }) && (codec != 0 || dict != 0) {
        return Err(ruled(R::F1, page_no, at("codec or reserved non-zero")));
    }
    if STOP == STOP_K1 {
        return Ok(Layout::placeholder(page_no));
    }

    // The header.
    if b[H_LAYOUT] != LAYOUT_GB2 || b[H_KIND] != kind_byte {
        return Err(at("layout is not 0x02 or the kind byte is wrong"));
    }
    let flags = rd16(b, H_FLAGS);
    // Slice 060: `NO_VEND` (bit 8) is known on key pages only.
    let known = match role {
        Role::Key(_) => FLAGS_KNOWN_KEY,
        Role::Index { .. } => FLAGS_KNOWN,
    };
    if flags & !known != 0 {
        // Slice CC (minor 5): `FLAG_ILV` on an index page is I1's.
        let e = at("unknown flag bits");
        return Err(
            if matches!(role, Role::Index { .. }) && flags & FLAG_ILV != 0 {
                ruled(R::I1, page_no, e)
            } else {
                e
            },
        );
    }
    // IL1, rule I1 (design 06 §I.2.3): a key page has `FLAG_ILV` exactly
    // when its table's footer has `ILV_TABLE` (an index page never has it:
    // bit 7 is unknown there). `ILV` is the flag, as `check_summed` read it.
    if let Role::Key(ctx) = role
        && ILV != ctx.ilv
    {
        return Err(ruled(
            R::I1,
            page_no,
            at("FLAG_ILV disagrees with the table's ILV_TABLE"),
        ));
    }
    let n = usize::from(rd16(b, H_N));
    if n == 0 || n > MAX_ENTRIES {
        return Err(at("n outside 1..=256"));
    }
    let cp = usize::from(rd16(b, H_CP_LEN));
    let seq_w = usize::from(b[H_SEQ_W]);
    if !matches!(seq_w, 0 | 1 | 2 | 4 | 8) {
        return Err(at("seq_w not in {0, 1, 2, 4, 8}"));
    }
    match role {
        Role::Key(ctx) => {
            if b[H_ILEVEL] != 0 {
                return Err(at("ilevel non-zero on a key page"));
            }
            // Slice CB (design 06 §3.2): F1 and F4 on `codec`, `dict` and
            // `aux` (all 0 on a codec-0 page); F2 after the entries.
            let aux = rd32(b, H_AUX);
            if (u32::from(codec) | u32::from(dict) | aux) != 0 {
                ctx.codec
                    .check_page(codec, dict, aux)
                    .map_err(|m| ruled(codec_page_rule(codec, ctx), page_no, at(m)))?;
            }
        }
        Role::Index { level, .. } => {
            // `aux` names the children: the caller bounds it.
            if b[H_ILEVEL] != level {
                return Err(at("ilevel is not the expected level"));
            }
        }
    }
    let kheap_len = usize::from(rd16(b, H_KHEAP_LEN));
    let vheap_len = usize::from(rd16(b, H_VHEAP_LEN));
    let run_pages = usize::from(rd16(b, H_RUN_PAGES));
    if run_pages > MAX_RUN_PAGES {
        return Err(at("run_pages above 64"));
    }
    if let Role::Key(ctx) = role
        && u64::from(page_no) + run_pages as u64 >= u64::from(ctx.group_pages)
    {
        return Err(ruled(R::I4, page_no, at("the group passes group_pages")));
    }
    let has_run = flags & FLAG_HAS_RUN != 0;
    let rend_off = usize::from(rd16(b, H_REND_OFF));
    let rhash_off = usize::from(rd16(b, H_RHASH_OFF));
    // IL1: an ILV range may lie inside its carried page (`run_pages` 0
    // with a run; I2 below); without a run `run_pages` is 0.
    let pages_agree = if ILV {
        has_run || run_pages == 0
    } else {
        has_run == (run_pages >= 1)
    };
    if !pages_agree || has_run != (rend_off != 0) || has_run != (rhash_off != 0) {
        // Slice CC (minor 4): `HAS_RUN` against `run_pages` is the ILV
        // range's (I2); against the section offsets, the sections' (I3).
        let rule = if pages_agree { R::I3 } else { R::I2 };
        return Err(ruled(
            rule,
            page_no,
            at("HAS_RUN, run_pages >= 1, rend_off != 0 and rhash_off != 0 disagree"),
        ));
    }
    let seq_base = rd64(b, H_SEQ_BASE);
    let seq_max = rd64(b, H_SEQ_MAX);
    if seq_base > seq_max || seq_max > MAX_SEQ {
        return Err(at("seq_base > seq_max or seq_max > MAX_SEQ"));
    }
    let span = seq_max - seq_base;
    if seq_w != seq_width(span) {
        return Err(at("seq_w is not the smallest width for seq_max - seq_base"));
    }
    // Slice 060 (§3): `NO_VEND` only with an empty value heap; the page
    // then has no `vend` column, `vend_off` is 0, and K17 reads every
    // `vend` as 0.
    let no_vend = flags & FLAG_NO_VEND != 0;
    // The `NoVendIgnoresHeap` canary reads a `NO_VEND` page as if its
    // heap were empty, whatever `vheap_len` says.
    let vheap_len = if no_vend && planted(Canary::NoVendIgnoresHeap) {
        0
    } else {
        vheap_len
    };
    if no_vend && vheap_len != 0 {
        return Err(at("NO_VEND with a value heap"));
    }

    // Section offsets: exactly the derived ones, inside the payload, with
    // zeros between and after them.
    //
    // IL1, rules I2 and I3 (design 06 §I.2.3): on an ILV page with a run,
    // the 8-byte head follows `rend` and `rhash` has `covered` entries.
    // The sections through the head do not depend on `covered`: derive
    // them, check the head against `rend[n-1]` as stored (K17 checks the
    // steps that reach it and returns that value as `run_len`), then
    // derive the page. A runs table's page (`ILV` false) derives as before
    // IL1.
    let s = if ILV && has_run {
        let s0 = Sections::derive_ilv(n, seq_w, !no_vend, kheap_len, vheap_len, 0);
        if !s0.fits() {
            return Err(ruled(R::I3, page_no, at("sections pass 0xFE8")));
        }
        let covered = ilv_head_rule(b, page_no, s0.rend_off, n, run_pages)
            .map_err(|m| ruled(R::I2, page_no, at(m)))?;
        Sections::derive_ilv(n, seq_w, !no_vend, kheap_len, vheap_len, covered)
    } else {
        Sections::derive(n, seq_w, !no_vend, has_run, kheap_len, vheap_len, run_pages)
    };
    if !s.fits() {
        return Err(ruled(R::I3, page_no, at("sections pass 0xFE8")));
    }
    for (field, want) in [
        (H_SEQ_OFF, s.seq_off),
        (H_VEND_OFF, s.vend_off),
        (H_KHEAP_OFF, s.kheap_off),
        (H_VHEAP_OFF, s.vheap_off),
        (H_REND_OFF, s.rend_off),
        (H_RHASH_OFF, s.rhash_off),
    ] {
        if usize::from(rd16(b, field)) != want {
            return Err(ruled(
                R::I3,
                page_no,
                at("a section offset is not the derived one"),
            ));
        }
    }
    for (from, to) in s.gaps() {
        if from < to && !zero(k, &b[from..to]) {
            return Err(ruled(R::I3, page_no, at("non-zero byte between sections")));
        }
    }
    if cp > kheap_len || cp > MAX_KEY_LEN {
        return Err(at("cp_len above kheap_len or 1,024"));
    }
    let kheap = &b[s.kheap_off..s.kheap_end];
    let vheap = &b[s.vheap_off..s.vheap_end];
    let prefix = &kheap[..cp];
    let p16 = cp.min(16);
    if b[H_PREFIX16..H_PREFIX16 + p16] != prefix[..p16]
        || !zero(k, &b[H_PREFIX16 + p16..H_PREFIX16 + 16])
    {
        return Err(at("prefix16 is not the first min(cp_len, 16) prefix bytes"));
    }
    if STOP == STOP_HEADER {
        return Ok(Layout::placeholder(page_no));
    }

    // K4: the column rules of every entry, the unused lanes and the hints.
    // Every value here was bounded above, so each fits its field.
    let gc = GroupCheck {
        n: n as u16,
        cp_len: cp as u16,
        kheap_len: kheap_len as u16,
        seq_off: s.seq_off as u16,
        seq_w: seq_w as u8,
        seq_span: span,
    };
    if !k.validate_groups(b, &gc) {
        return Err(at(
            "the hint line, groups or seq column break a column rule",
        ));
    }
    if STOP == STOP_GROUPS {
        return Ok(Layout::placeholder(page_no));
    }

    // K16: the key order on the head column, 16 entries at a time; the
    // entries whose head ties the previous one are ordered below.
    let order = k.order_heads(b, n);
    if !order.ok {
        return Err(at("out of internal order, or SAME_KEY wrong"));
    }
    // K17: `vend`, `rend` and the value class of every entry, and the flags
    // the entries imply. `C` and `O` are at most 2,048 (`Cutoffs::new`).
    let value_role = match role {
        Role::Key(ctx) => ValueRole::Key {
            inline_max: ctx.cutoffs.inline_max().min(INLINE_LIMIT) as u16,
            old_inline_max: ctx.cutoffs.old_inline_max().min(INLINE_LIMIT) as u16,
        },
        Role::Index { level: 0, .. } => ValueRole::Index0,
        Role::Index { .. } => ValueRole::IndexUpper,
    };
    // Every offset and length here was bounded by the page above. Slice
    // CB: split once per page on the trailer codec (F1 left it 0 or 1; an
    // index page's is 0). A codec-0 page runs K17's plain loop, which
    // rejects kinds 2 and 5: F2's "codec 0 has no packed entry".
    let values = k.value_rules_codec(
        b,
        &ValueCheck {
            n: n as u16,
            vend_off: s.vend_off as u16,
            vheap_off: s.vheap_off as u16,
            vheap_len: vheap_len as u16,
            rend_off: s.rend_off as u16,
            role: value_role,
        },
        codec != 0,
    );
    if !values.ok {
        return Err(at("a vend, rend or value class rule is broken"));
    }
    if let Role::Key(ctx) = role {
        for (w, &bits) in values.large.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let i = 64 * w + m.trailing_zeros() as usize;
                m &= m - 1;
                // K17 found `vlen` = 16, so the page has its column.
                let start = match i.checked_sub(1) {
                    None => 0,
                    Some(_) if s.vend_off == 0 => 0,
                    Some(j) => usize::from(rd16(b, s.vend_off + 2 * j)),
                };
                let Some(r) = vheap.get(start..start + LARGE_REF_LEN) else {
                    return Err(at(&format!("entry {i}: a large slot past the value heap")));
                };
                check_large_bounds(&large_ref(r), u64::from(ctx.large_pages))
                    .map_err(|e| at(&format!("entry {i}: {e}")))?;
            }
        }
    }
    if flags & DERIVED_FLAGS != values.flags & DERIVED_FLAGS {
        return Err(at("a flag disagrees with the entries"));
    }
    // On an ILV page with a run, `run_pages` was checked against the
    // range by rule I2, on the `rend[n-1]` that K17 returns as `run_len`.
    if !(ILV && has_run) && u64::from(values.run_len).div_ceil(PAGE_SIZE as u64) != run_pages as u64
    {
        return Err(at("run_pages is not ceil(rend[n-1] / 4096)"));
    }
    // SAME_KEY on entry 0 is CONT_PREV (the seq descent of a SAME_KEY
    // entry is K4's).
    if (b[GROUPS_OFF + G_KINDS] & SAME_KEY != 0) != (flags & FLAG_CONT_PREV != 0) {
        return Err(at("entry 0: SAME_KEY disagrees with CONT_PREV"));
    }
    // `cp_len` is the common prefix of the first and the last key: both
    // start with the prefix, so their rests must differ at their first byte
    // or one of them must be empty.
    let rest0 = |i: usize| {
        let go = GROUPS_OFF + GROUP_SIZE * (i / 16);
        let li = i % 16;
        let valid = 4usize.saturating_sub(usize::from((b[go + G_KINDS + li] >> 3) & 0x07));
        (valid > 0).then(|| head_key_bytes(stored_at(b, go + 4 * li))[0])
    };
    if let (Some(f), Some(l)) = (rest0(0), rest0(n - 1))
        && f == l
    {
        return Err(at(
            "cp_len is not the common prefix of the first and last key",
        ));
    }
    if STOP == STOP_COLUMNS {
        return Ok(Layout::placeholder(page_no));
    }

    // The keys: each one's length, its tag, and the order of the tied
    // entries. The key at hand is stitched into a stack buffer that holds
    // the prefix (written once): its head bytes, then its suffix by
    // 16-byte moves whose slack the buffer and the page both have room for.
    //
    // Each entry's tag is checked as its key is stitched (slice 045 measured
    // a four-lane batch of the tags at +41 ns per 100 B key page on neon,
    // `g42_steps`, and dropped it: see [`tag_unchecked`]).
    let mut key_buf = [0u8; MAX_KEY_LEN + 4 + COPY_SLACK];
    key_buf[..cp].copy_from_slice(prefix);
    // Collected keys: sized once for the page (each key is at most `cp +
    // 4` bytes plus its suffix), with slack, trimmed after.
    let collect_base = collect.as_ref().map_or(0, |c| c.bytes.len());
    let mut collect_at = collect_base;
    if let Some(c) = collect.as_mut() {
        c.bytes
            .resize(collect_base + n * (cp + 4) + kheap_len + COPY_SLACK, 0);
        c.ends.reserve(n);
    }
    let mut kprev = cp;
    // The previous entry's valid head bytes and the start of its suffix.
    let (mut pvalid, mut pstart) = (0usize, cp);
    for i in 0..n {
        let go = GROUPS_OFF + GROUP_SIZE * (i / 16);
        let li = i % 16;
        let kb = b[go + G_KINDS + li];
        // K4 bounded the head-count field by 4.
        let valid = 4usize.saturating_sub(usize::from((kb >> 3) & 0x07));
        let kend = usize::from(rd16(b, go + G_KEND + 2 * li));
        let Some(suffix) = kheap.get(kprev..kend) else {
            return Err(at(&format!(
                "entry {i}: kend decreases or passes the key heap"
            )));
        };
        let key_len = cp + valid + suffix.len();
        if key_len > MAX_KEY_LEN {
            return Err(at(&format!("entry {i}: key above 1,024 bytes")));
        }
        key_buf[cp..cp + 4].copy_from_slice(&head_key_bytes(stored_at(b, go + 4 * li)));
        move16(
            &mut key_buf,
            cp + valid,
            b,
            s.kheap_off + kprev,
            suffix.len(),
        );
        // Slice 047's canary `StitchDropsLastByte16` (S itself was dropped):
        // the stitched 16-byte key loses its last byte.
        let key_len = if key_len == 16 && planted(Canary::StitchDropsLastByte16) {
            15
        } else {
            key_len
        };
        let stored_tag = b[go + G_TAGS + li];
        if stored_tag != tag(key_hash(&key_buf[..key_len])) && !tag_unchecked(i) {
            return Err(at(&format!("entry {i}: tag does not match the key")));
        }
        if (order.ties[i / 64] >> (i % 64)) & 1 == 1 {
            // Heads equal: the valid counts decide, then the suffixes.
            let ord = valid
                .cmp(&pvalid)
                .then_with(|| cmp_bytes(k, suffix, kheap.get(pstart..kprev).unwrap_or(&[])));
            let ok = match ord {
                Ordering::Greater => kb & SAME_KEY == 0,
                Ordering::Equal => kb & SAME_KEY != 0,
                Ordering::Less => false,
            };
            if !ok {
                return Err(at(&format!(
                    "entry {i}: out of internal order, or SAME_KEY wrong"
                )));
            }
        }
        if let Some(c) = collect.as_mut() {
            move16(c.bytes, collect_at, &key_buf, 0, key_len);
            collect_at += key_len;
            c.ends.push(collect_at);
        }
        pvalid = valid;
        pstart = kprev;
        kprev = kend;
    }
    if kprev != kheap_len {
        return Err(at("key suffixes do not fill the key heap"));
    }
    // F2 (slice CB): codec ≠ 0 exactly when an entry is packed. On codec
    // 0 (every index page) K17's plain loop refused the packed kinds; a
    // codec-1 page (F1 left codec 0 or 1) needs one.
    if codec != 0
        && !(0..n).any(|i| {
            let kb = b[GROUPS_OFF + GROUP_SIZE * (i / 16) + G_KINDS + i % 16];
            PACKED_CODES >> (kb & KINDS_CODE) & 1 != 0
        })
    {
        return Err(ruled(
            R::F2,
            page_no,
            at("trailer codec disagrees with the packed entries (F2)"),
        ));
    }
    // On an error above, the collected bytes past the last good page are
    // left as they are: the caller drops the whole collection.
    if let Some(c) = collect {
        c.bytes.truncate(collect_at);
    }

    Ok(Layout {
        page_no,
        flags,
        n,
        cp,
        seq_w,
        seq_off: s.seq_off,
        vend_off: s.vend_off,
        rend_off: s.rend_off,
        rhash_off: s.rhash_off,
        kheap_off: s.kheap_off,
        kheap_len,
        vheap_off: s.vheap_off,
        // At most 64, and the run at most 262,144 bytes (K17): both fit.
        run_pages: run_pages as u32,
        run_len: values.run_len,
        seq_base,
        all_run: Some(values.all_run),
    })
}

/// Slice CC (minor 4): the rule a key page's `codec`, `dict` and `aux`
/// that `CodecContext::check_page` refused break: F1 (codec above 1, or 1
/// without the footer's bit), F2 (codec 0 with a slot or `aux`), F4 (the
/// slot or its `aux`).
#[cold]
fn codec_page_rule(codec: u8, ctx: &TableContext) -> crate::verify::Rule {
    use crate::verify::Rule as R;
    match codec {
        0 => R::F2,
        1 if ctx.codec.codec_mask & super::CODEC_MASK_SIMDLZ != 0 => R::F4,
        _ => R::F1,
    }
}

/// IL1, rule I2 (design 06 §I.2.3), as [`check`] applies it: the ILV head
/// at `rend_off + 4n` of a `FLAG_ILV` page with `HAS_RUN` (`1 ≤ n ≤ 256`;
/// the `rend` section with the head lies in the payload). `head` < 4,096,
/// the reserved `u16` is 0, `covered` = `ceil((head + rend[n-1]) / 4,096)`
/// is in 1..=64, `base == p + 1` when `head == 0` and `1 ≤ p − base ≤ 16`
/// when `head > 0`, and `run_pages == covered − (head > 0)`. Returns
/// `covered`.
fn ilv_head_rule(
    b: &PageBuf,
    page_no: u32,
    rend_off: usize,
    n: usize,
    run_pages: usize,
) -> std::result::Result<usize, &'static str> {
    let h = rend_off + 4 * n;
    let (Some(last), Some(head)) = (
        b.get(h.saturating_sub(4)..h)
            .and_then(|x| x.first_chunk::<4>()),
        b.get(h..h + ILV_HEAD_LEN)
            .and_then(|x| x.first_chunk::<ILV_HEAD_LEN>()),
    ) else {
        return Err("ILV head past the page");
    };
    let run = u32::from_le_bytes(*last);
    let [b0, b1, b2, b3, h0, h1, r0, r1] = *head;
    let base = u32::from_le_bytes([b0, b1, b2, b3]);
    let off = usize::from(u16::from_le_bytes([h0, h1]));
    if off >= PAGE_SIZE || u16::from_le_bytes([r0, r1]) != 0 {
        return Err("ILV head at or above 4,096, or its reserved word non-zero");
    }
    let covered = (off as u64 + u64::from(run)).div_ceil(PAGE_SIZE as u64);
    if covered == 0 || covered > MAX_RUN_PAGES as u64 {
        return Err("ILV range covers 0 or more than 64 pages");
    }
    let covered = covered as usize;
    let back = page_no.checked_sub(base);
    let placed = if off == 0 {
        page_no.checked_add(1) == Some(base)
    } else {
        matches!(back, Some(d) if (1..=ILV_BACK_MAX).contains(&d))
    };
    if !placed {
        return Err("ILV base out of place for its head");
    }
    if run_pages + usize::from(off > 0) != covered {
        return Err("run_pages is not the ILV range's own pages");
    }
    Ok(covered)
}

/// Slice CB (F2): bit `c` set for the packed kind codes 2 and 5, so
/// `PACKED_CODES >> code` has bit 0 set exactly for them.
const PACKED_CODES: u8 = (1 << ValueKind::PackedValue as u8) | (1 << ValueKind::PackedRun as u8);

/// The header flags K17 derives from the entries.
const DERIVED_FLAGS: u16 =
    FLAG_UNIQUE_KEYS | FLAG_ALL_PLAIN | FLAG_HAS_TOMBSTONE | FLAG_HAS_LARGE | FLAG_HAS_RUN;

// K17 reports the flags at the header's bit positions.
const _: () = {
    assert!(gluon_simd::page::FLAG_UNIQUE_KEYS == FLAG_UNIQUE_KEYS);
    assert!(gluon_simd::page::FLAG_ALL_PLAIN == FLAG_ALL_PLAIN);
    assert!(gluon_simd::page::FLAG_HAS_TOMBSTONE == FLAG_HAS_TOMBSTONE);
    assert!(gluon_simd::page::FLAG_HAS_LARGE == FLAG_HAS_LARGE);
    assert!(gluon_simd::page::FLAG_HAS_RUN == FLAG_HAS_RUN);
    assert!(gluon_simd::page::LARGE_REF_LEN as usize == LARGE_REF_LEN);
    assert!(gluon_simd::page::RUN_VALUE_MAX as usize == RUN_VALUE_MAX);
    assert!(gluon_simd::page::MAX_RUN_BYTES as usize == MAX_RUN_BYTES);
    assert!(gluon_simd::page::INLINE_LIMIT as usize == INLINE_LIMIT);
    assert!(gluon_simd::page::INDEX_RUN_MAX as usize == MAX_RUN_PAGES);
};

// K4, K16 and K17 (and the shared group helpers) hard-code the `kinds`
// byte, the column positions and the page bounds; `gluon-simd` pins its
// constants to those values, and these pin the layout to its constants.
const _: () = {
    use gluon_simd::page as simd;
    assert!(simd::SAME_KEY == SAME_KEY);
    assert!(simd::KINDS_CODE == KINDS_CODE);
    assert!(simd::KINDS_BIT6 == KINDS_BIT6);
    // The head-count field: this file and `parse.rs` read it as
    // `(kinds >> 3) & 0x07`; `FLAG_ALL_PLAIN` masks it with the code.
    assert!(simd::KINDS_HC_SHIFT == 3 && simd::KINDS_HC == 0x07 << 3);
    assert!(simd::KINDS_PLAIN_MASK == KINDS_CODE | simd::KINDS_HC);
    assert!(simd::KINDS_PLAIN_MASK & (SAME_KEY | KINDS_BIT6) == 0);
    assert!(simd::KIND_INLINE == ValueKind::Inline as u8);
    assert!(simd::KIND_TOMBSTONE == ValueKind::Tombstone as u8);
    assert!(simd::KIND_LARGE == ValueKind::Large as u8);
    assert!(simd::KIND_RUN == ValueKind::Run as u8);
    assert!(simd::KIND_PACKED_VALUE == ValueKind::PackedValue as u8);
    assert!(simd::KIND_PACKED_RUN == ValueKind::PackedRun as u8);
    assert!(simd::HINTS_OFF == HINTS_OFF);
    assert!(simd::GROUPS_OFF == GROUPS_OFF);
    assert!(simd::GROUP_SIZE == GROUP_SIZE);
    assert!(simd::G_TAGS == G_TAGS);
    assert!(simd::G_KEND == G_KEND);
    assert!(simd::G_KINDS == G_KINDS);
    assert!(simd::PAYLOAD_END == super::PAYLOAD_END);
    assert!(simd::MAX_ENTRIES == MAX_ENTRIES);
    assert!(simd::PAGE_LEN == PAGE_SIZE);
    assert!(u32::from_le_bytes(simd::HEAD_PAD_BYTES) == u32::from_le_bytes(HEAD_PAD_BYTES));
};

/// The 4 stored head bytes at `at`.
#[inline(always)]
fn stored_at(b: &PageBuf, at: usize) -> [u8; 4] {
    match b.get(at..).and_then(|s| s.first_chunk::<4>()) {
        Some(h) => *h,
        None => [0; 4],
    }
}

/// Copies `src[from..from + len]` to `dst[at..at + len]` by 16-byte moves:
/// it may also write up to 15 bytes past `at + len` (and read past `from +
/// len`) where both have room; the callers' buffers and the page do, and
/// otherwise it copies exactly. Never panics.
#[inline(always)]
fn move16(dst: &mut [u8], at: usize, src: &[u8], from: usize, len: usize) {
    let mut d = 0;
    while d < len {
        let s = src.get(from + d..).and_then(|s| s.first_chunk::<16>());
        let o = dst
            .get_mut(at + d..)
            .and_then(|o| o.first_chunk_mut::<16>());
        match (s, o) {
            (Some(s), Some(o)) => *o = *s,
            _ => {
                if let (Some(o), Some(s)) =
                    (dst.get_mut(at + d..at + len), src.get(from + d..from + len))
                {
                    o.copy_from_slice(s);
                }
                return;
            }
        }
        d += 16;
    }
}

/// Whether the tag of entry `i` goes unchecked: only with the
/// `TagPassSkipsLastLane` canary planted, for the last of every four entries
/// (lane 3 of the four-entry groups the dropped batched pass used; slice
/// 045, item 3). Without the canary this folds to `false`.
#[inline(always)]
fn tag_unchecked(i: usize) -> bool {
    i % 4 == 3 && planted(Canary::TagPassSkipsLastLane)
}

/// A large reference from its 16 bytes (a slot of exactly 16 bytes).
fn large_ref(r: &[u8]) -> LargeRef {
    let mut f = [0u8; 16];
    f.copy_from_slice(&r[..16]);
    let [a0, a1, a2, a3, l0, l1, l2, l3, c @ ..] = f;
    LargeRef {
        first_page: u32::from_le_bytes([a0, a1, a2, a3]),
        len: u32::from_le_bytes([l0, l1, l2, l3]),
        check: u64::from_le_bytes(c),
    }
}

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
    check(page, page_no, Role::Key(ctx), kernels).map(|_| ())
}

/// The needle's view after the page prefix: its head, valid-byte count and
/// the bytes past the head.
#[derive(Clone, Copy)]
struct Needle<'k> {
    head: i32,
    valid: usize,
    suffix: &'k [u8],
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
    l: Layout,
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
        let l = check(page, page_no, Role::Key(ctx), kernels)?;
        Ok(KeyPageView { page, kernels, l })
    }

    /// Slice 047 (V): [`KeyPageView::parse_with_kernels`] with `sum`, the K1
    /// checksum of the page's first 4,088 bytes, already computed by the
    /// caller.
    #[inline]
    pub(crate) fn parse_summed(
        page: &'a PageBuf,
        page_no: u32,
        ctx: &TableContext,
        kernels: &'static Kernels,
        sum: Option<u64>,
    ) -> Result<Self> {
        let l = check_summed::<STOP_NONE>(page, page_no, Role::Key(ctx), kernels, None, sum)?;
        Ok(KeyPageView { page, kernels, l })
    }

    /// Slice 038: a view of a key page **already verified** by
    /// [`KeyPageView::parse_with_kernels`] (or by the table reader) for the
    /// same `(object, page_no)`: a cache hit. It runs no checksum and no K4:
    /// it reads the header and derives the layout only, so it costs a few
    /// loads, and it does not count in `table2::page_checks`.
    ///
    /// Every accessor then answers exactly as the verified view did. Bytes
    /// that were never verified are a caller bug: the answers are then
    /// unspecified.
    pub fn trusted(page: &'a PageBuf, page_no: u32, kernels: &'static Kernels) -> Self {
        let b = page;
        let flags = rd16(b, H_FLAGS);
        let n = usize::from(rd16(b, H_N));
        let cp = usize::from(rd16(b, H_CP_LEN));
        let seq_w = usize::from(b[H_SEQ_W]);
        let kheap_len = usize::from(rd16(b, H_KHEAP_LEN));
        let vheap_len = usize::from(rd16(b, H_VHEAP_LEN));
        let run_pages = usize::from(rd16(b, H_RUN_PAGES));
        let has_run = flags & FLAG_HAS_RUN != 0;
        // Slice 060: the `vend` column's presence from the header flag.
        let has_vend = flags & FLAG_NO_VEND == 0;
        // The offsets are derived, not read: on a verified page they equal
        // the header's, and derived ones that fit keep every column read in
        // the page whatever the bytes. A header no verified page has gives
        // an empty view rather than a panic.
        let s = if flags & FLAG_ILV != 0 && has_run {
            // IL1: the head follows `rend`, and `rhash` has `covered`
            // entries: the own pages, plus the carried page when `head >
            // 0` (I2).
            let nn = n.min(MAX_ENTRIES);
            let derive = |count| {
                Sections::derive_ilv(nn, seq_w.min(8), has_vend, kheap_len, vheap_len, count)
            };
            let s0 = derive(run_pages);
            let at = s0.rend_off + 4 * nn + 4;
            let carried = b.get(at..at + 2).is_some_and(|h| h != [0, 0]);
            derive(run_pages + usize::from(carried))
        } else {
            Sections::derive(
                n.min(MAX_ENTRIES),
                seq_w.min(8),
                has_vend,
                has_run,
                kheap_len,
                vheap_len,
                run_pages,
            )
        };
        let sane = (1..=MAX_ENTRIES).contains(&n)
            && matches!(seq_w, 0 | 1 | 2 | 4 | 8)
            && run_pages <= MAX_RUN_PAGES
            && cp <= kheap_len
            && s.fits();
        let n = if sane { n } else { 0 };
        let run_len = if has_run && n > 0 {
            rd32(b, s.rend_off + 4 * (n - 1))
        } else {
            0
        };
        KeyPageView {
            page,
            kernels,
            l: Layout {
                page_no,
                flags,
                n,
                cp,
                seq_w,
                seq_off: s.seq_off,
                vend_off: s.vend_off,
                rend_off: s.rend_off,
                rhash_off: s.rhash_off,
                kheap_off: s.kheap_off,
                kheap_len,
                vheap_off: s.vheap_off,
                // At most 64 on a sane header.
                run_pages: if sane { run_pages as u32 } else { 0 },
                run_len,
                seq_base: rd64(b, H_SEQ_BASE),
                all_run: None,
            },
        }
    }

    /// Slice 038: entry `i` decoded into `out`, reusing its buffers: equal
    /// to `*out = self.entry(i)`, but `out.key` keeps its allocation, so a
    /// caller that reuses one [`PageEntry`] allocates nothing once its key
    /// buffer has grown to the longest key (at most 1,024 bytes).
    ///
    /// # Panics
    ///
    /// When `i ≥ len()`.
    pub fn entry_into(&self, i: usize, out: &mut PageEntry) {
        assert!(i < self.l.n, "entry {i} of a {}-entry page", self.l.n);
        self.key_into(i, &mut out.key);
        out.seq = self.seq(i);
        out.kind = self.kind(i);
        out.same_key = self.kinds_byte(i) & SAME_KEY != 0;
        out.value = self.value(i);
    }

    /// Entry `i`'s user key into `key` (cleared first), keeping its
    /// allocation. `i < len()`.
    fn key_into(&self, i: usize, key: &mut Vec<u8>) {
        let valid = self.valid(i);
        let hb = head_key_bytes(self.stored_head(i));
        key.clear();
        key.extend_from_slice(self.prefix());
        key.extend_from_slice(&hb[..valid]);
        key.extend_from_slice(self.suffix(i));
    }

    /// Slice 038: verifies `page` as an index page at `level` of the object
    /// `(object_id, seed)` (the layout rules of a key page and the index
    /// kind rule of [`super::index`]), and returns a view of it. `aux` is
    /// not bounded here.
    pub(crate) fn parse_index(
        page: &'a PageBuf,
        page_no: u32,
        level: u8,
        object_id: u64,
        seed: u64,
        kernels: &'static Kernels,
    ) -> Result<Self> {
        let role = Role::Index {
            object_id,
            seed,
            level,
        };
        let l = check(page, page_no, role, kernels)?;
        Ok(KeyPageView { page, kernels, l })
    }

    /// As [`KeyPageView::parse_index`], appending each entry's full user
    /// key to `collect` as the verification stitches it (slice 038: the
    /// resident index level 0 is built from this pass).
    pub(crate) fn parse_index_collect(
        page: &'a PageBuf,
        page_no: u32,
        level: u8,
        object_id: u64,
        seed: u64,
        kernels: &'static Kernels,
        collect: &mut KeyCollect<'_>,
    ) -> Result<Self> {
        let role = Role::Index {
            object_id,
            seed,
            level,
        };
        let l = check_collect(page, page_no, role, kernels, Some(collect))?;
        Ok(KeyPageView { page, kernels, l })
    }

    /// The page this view reads.
    pub(crate) fn page_bytes(&self) -> &'a PageBuf {
        self.page
    }

    /// The value heap's bytes: on index level 0, the `[run, front]` pairs
    /// of every entry in order (each value is exactly 2 bytes).
    pub(crate) fn vheap(&self) -> &'a [u8] {
        let p: &'a PageBuf = self.page;
        let end = if self.l.n == 0 {
            self.l.vheap_off
        } else {
            self.l.vheap_off + self.vend(self.l.n - 1)
        };
        p.get(self.l.vheap_off..end).unwrap_or(&[])
    }

    /// The layout this view reads by, to rebuild the view later over the
    /// same bytes ([`KeyPageView::attach`]) without deriving it again.
    #[inline]
    pub(crate) fn detach(&self) -> ViewMeta {
        ViewMeta::pack(&self.l)
    }

    /// As [`KeyPageView::detach`], unpacked: the table iterator keeps it
    /// per page and rebuilds its view on every entry.
    #[inline]
    pub(crate) fn detach_full(&self) -> FullMeta {
        FullMeta(self.l)
    }

    /// As [`KeyPageView::attach`], from a [`FullMeta`]: a copy, no unpack.
    #[inline]
    pub(crate) fn attach_full(
        page: &'a PageBuf,
        kernels: &'static Kernels,
        meta: &FullMeta,
    ) -> Self {
        KeyPageView {
            page,
            kernels,
            l: meta.0,
        }
    }

    /// A view over `page` with the layout `meta` that a view of the same
    /// bytes gave ([`KeyPageView::detach`]): no header read, no derive.
    #[inline]
    pub(crate) fn attach(page: &'a PageBuf, kernels: &'static Kernels, meta: ViewMeta) -> Self {
        KeyPageView {
            page,
            kernels,
            l: meta.unpack(),
        }
    }

    /// `CONT_PREV`: entry 0 continues the previous page's last user key.
    pub fn cont_prev(&self) -> bool {
        self.l.flags & FLAG_CONT_PREV != 0
    }

    /// `CONT_NEXT`: the last user key continues on the next page.
    pub fn cont_next(&self) -> bool {
        self.l.flags & FLAG_CONT_NEXT != 0
    }

    /// `ceil(vheap_off / 64)`: the front region in 64-byte lines.
    pub fn front(&self) -> u8 {
        // vheap_off ≤ 4,072 on a verified page, so at most 64.
        self.l.vheap_off.div_ceil(64).min(255) as u8
    }

    /// The header's `aux`: an index page's first child; on a key page the
    /// low 32 bits of its dictionary's `dict_id`, or 0 (slice CB, F4).
    pub(crate) fn aux(&self) -> u32 {
        rd32(self.page, H_AUX)
    }

    /// Entry `i`'s sequence number. `i < len()`.
    pub(crate) fn seq_at(&self, i: usize) -> Seq {
        self.seq(i)
    }

    /// Entry `i`'s value class. `i < len()`.
    pub(crate) fn kind_at(&self, i: usize) -> ValueKind {
        self.kind(i)
    }

    /// The inline bytes of entry `i`'s value-heap slot (the value of an
    /// inline entry; `[run, front]` on index level 0). `i < len()`.
    pub(crate) fn slot(&self, i: usize) -> &'a [u8] {
        let start = if i == 0 { 0 } else { self.vend(i - 1) };
        let p: &'a PageBuf = self.page;
        p.get(self.l.vheap_off + start..self.l.vheap_off + self.vend(i))
            .unwrap_or(&[])
    }

    /// Order of entry `i`'s user key against `key`, by the kernels, in
    /// place. `i < len()`.
    pub(crate) fn cmp_key(&self, i: usize, key: &[u8]) -> Ordering {
        match self.needle(key) {
            // `key` sorts before every entry: entry i is greater.
            Err(Ordering::Less) => Ordering::Greater,
            Err(_) => Ordering::Less,
            Ok(nd) => self
                .head_of(i)
                .cmp(&nd.head)
                .then_with(|| self.cmp_tied(i, &nd)),
        }
    }

    /// Whether entry `i` is `(key, seq)`. `i < len()`.
    pub(crate) fn entry_is(&self, i: usize, key: &[u8], seq: Seq) -> bool {
        self.seq(i) == seq && self.cmp_key(i, key) == Ordering::Equal
    }

    /// Slice 050 (R1): entry `i`'s user key in place, in its parts.
    /// `i < len()`.
    #[inline]
    pub(crate) fn key_ref(&self, i: usize) -> KeyRef<'a> {
        let valid = self.valid(i);
        KeyRef {
            prefix: self.prefix(),
            head: head_key_bytes(self.stored_head(i)),
            // At most 4.
            valid: valid as u8,
            suffix: self.suffix(i),
        }
    }

    /// **K2 in internal order**: the index of the first entry whose `(user
    /// key, seq)` is at or after `(key, snapshot)` (key ascending, seq
    /// descending), or `len()`. Index separators are searched this way.
    /// The needle is split once, for the seek and the tie walk.
    pub(crate) fn seek_internal(&self, key: &[u8], snapshot: Seq) -> usize {
        let nd = match self.needle(key) {
            Ok(nd) => nd,
            Err(Ordering::Less) => return 0,
            Err(_) => return self.l.n,
        };
        let mut i = self.seek_needle(&nd);
        while i < self.l.n && self.seq(i) > snapshot && self.key_equals(i, &nd) {
            i += 1;
        }
        i
    }

    /// The SIMD level's kernels this view uses.
    pub fn kernels(&self) -> &'static Kernels {
        self.kernels
    }

    /// Entries, `1..=256`.
    pub fn len(&self) -> usize {
        self.l.n
    }

    /// Always false for a parsed page.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Logical page of this key page.
    pub fn page_no(&self) -> u32 {
        self.l.page_no
    }

    /// The header's flags.
    pub fn flags(&self) -> u16 {
        self.l.flags
    }

    /// The header's `run_pages`.
    pub fn run_pages(&self) -> u32 {
        self.l.run_pages
    }

    /// `rend[n-1]`: the run's length (0 without a run).
    pub fn run_len(&self) -> u32 {
        self.l.run_len
    }

    /// IL1 (design 06 §I.2.3): the ILV head and the covered page count of
    /// a page with `FLAG_ILV` and `HAS_RUN`; `None` on any other page (a
    /// runs table's page, or an ILV page without a run).
    ///
    /// Read from the page on each call (8 bytes and `run_len`), so a view
    /// rebuilt from a [`ViewMeta`] answers too. Entry `i`'s stored bytes are
    /// `[head + rend[i−1], head + rend[i])` of the covered pages in order;
    /// [`ValueLoc::Run`] keeps `rend[i−1]..rend[i]` (as the POC did), and a
    /// reader adds `head`.
    pub fn ilv(&self) -> Option<IlvRange> {
        if self.l.flags & FLAG_ILV == 0 || self.l.rend_off == 0 || self.l.n == 0 {
            return None;
        }
        let at = self.l.rend_off + 4 * self.l.n;
        let h = self.page.get(at..at + 6)?;
        let base = u32::from_le_bytes([h[0], h[1], h[2], h[3]]);
        let head = u16::from_le_bytes([h[4], h[5]]);
        // On a verified page at most 64; a trusted view of bytes never
        // verified gets some number, not a panic.
        let covered = (u64::from(head) + u64::from(self.l.run_len)).div_ceil(PAGE_SIZE as u64);
        Some(IlvRange {
            base,
            head,
            covered: u32::try_from(covered).unwrap_or(u32::MAX),
        })
    }

    /// IL1 (design 06 §I.2.3, the page map, rule I4): the logical page of
    /// covered page `j`: `base` for `j` = 0; for `j` ≥ 1, `p + j` when
    /// `head > 0` (page 0 is the carried page) and `base + j` when `head ==
    /// 0`. `None` when `j ≥ covered` or [`KeyPageView::ilv`] is `None`.
    pub fn covered_page(&self, j: u32) -> Option<u32> {
        let r = self.ilv()?;
        if j >= r.covered {
            None
        } else if j == 0 {
            Some(r.base)
        } else if r.head > 0 {
            self.l.page_no.checked_add(j)
        } else {
            r.base.checked_add(j)
        }
    }

    /// IL1 (design 06 §I.2.3): `rhash[j]`, the XXH3-64 (seed `SEED_FILE`)
    /// covered page `j` must have. `None` when `j ≥ covered` or
    /// [`KeyPageView::ilv`] is `None`.
    pub fn covered_hash(&self, j: u32) -> Option<u64> {
        let r = self.ilv()?;
        if j >= r.covered {
            return None;
        }
        let at = self.l.rhash_off + 8 * j as usize;
        let h = self.page.get(at..at + 8)?.first_chunk::<8>()?;
        Some(u64::from_le_bytes(*h))
    }

    /// Slice CB (C4, design 06 §3.1): the trailer's `codec` byte (`0xFF5`):
    /// 0 none, 1 simdlz block v1.
    pub fn codec(&self) -> u8 {
        self.page[T_CODEC]
    }

    /// Slice CB (C4, design 06 §3.1): the trailer's `dict` slot (`0xFF6`):
    /// 0 none, `1..=8` an entry of the footer's directory.
    pub fn dict(&self) -> u16 {
        rd16(self.page, T_RESERVED)
    }

    /// Whether every entry's kind is `RunValue` (design 04 §1.3), or
    /// `PackedRun` (slice CB: every value's bytes are `rend[i-1]..rend[i]`,
    /// raw or packed; [`KeyPageView::value`]'s fast path): derived at
    /// page-in, no format bit. The fast-path question of acceptance 8.
    pub fn all_run(&self) -> bool {
        match self.l.all_run {
            Some(a) => a,
            // A trusted view derives it here, not when it is made.
            None => {
                (0..self.l.n).all(|i| matches!(self.kind(i), ValueKind::Run | ValueKind::PackedRun))
            }
        }
    }

    // Column access. `check` verified every column of every entry `i < n`,
    // so these reads are in bounds and their values consistent; each still
    // goes through checked indexing.

    fn group_off(i: usize) -> usize {
        GROUPS_OFF + GROUP_SIZE * (i / 16)
    }

    fn kinds_byte(&self, i: usize) -> u8 {
        self.page[Self::group_off(i) + G_KINDS + i % 16]
    }

    fn valid(&self, i: usize) -> usize {
        4usize.saturating_sub(usize::from((self.kinds_byte(i) >> 3) & 0x07))
    }

    fn kend(&self, i: usize) -> usize {
        usize::from(rd16(self.page, Self::group_off(i) + G_KEND + 2 * (i % 16)))
    }

    fn kheap(&self) -> &'a [u8] {
        let p: &'a PageBuf = self.page;
        p.get(self.l.kheap_off..self.l.kheap_off + self.l.kheap_len)
            .unwrap_or(&[])
    }

    fn prefix(&self) -> &'a [u8] {
        self.kheap().get(..self.l.cp).unwrap_or(&[])
    }

    /// Key bytes of entry `i` past its head.
    fn suffix(&self, i: usize) -> &'a [u8] {
        let start = if i == 0 { self.l.cp } else { self.kend(i - 1) };
        self.kheap().get(start..self.kend(i)).unwrap_or(&[])
    }

    fn stored_head(&self, i: usize) -> [u8; 4] {
        let at = Self::group_off(i) + 4 * (i % 16);
        [
            self.page[at],
            self.page[at + 1],
            self.page[at + 2],
            self.page[at + 3],
        ]
    }

    fn head_of(&self, i: usize) -> i32 {
        i32::from_le_bytes(self.stored_head(i))
    }

    fn seq(&self, i: usize) -> Seq {
        let w = self.l.seq_w;
        if w == 0 {
            return self.l.seq_base;
        }
        let at = self.l.seq_off + i * w;
        let mut d = [0u8; 8];
        d[..w].copy_from_slice(&self.page[at..at + w]);
        // `check` bounded every delta by seq_max − seq_base.
        self.l.seq_base.saturating_add(u64::from_le_bytes(d))
    }

    fn kind(&self, i: usize) -> ValueKind {
        match self.kinds_byte(i) & KINDS_CODE {
            1 => ValueKind::Tombstone,
            2 => ValueKind::PackedValue,
            3 => ValueKind::Large,
            4 => ValueKind::Run,
            5 => ValueKind::PackedRun,
            _ => ValueKind::Inline,
        }
    }

    /// `vend[i]`; 0 on a page without the column (slice 060: `NO_VEND`,
    /// `vend_off` 0, which a page with the column never has).
    fn vend(&self, i: usize) -> usize {
        if self.l.vend_off == 0 {
            0
        } else {
            usize::from(rd16(self.page, self.l.vend_off + 2 * i))
        }
    }

    fn rend(&self, i: usize) -> u32 {
        if self.l.rend_off == 0 {
            0
        } else {
            rd32(self.page, self.l.rend_off + 4 * i)
        }
    }

    /// Entry `i`, decoded: equal to `parse_key_page(..).entries()[i]`.
    ///
    /// # Panics
    ///
    /// When `i ≥ len()`.
    pub fn entry(&self, i: usize) -> PageEntry {
        assert!(i < self.l.n, "entry {i} of a {}-entry page", self.l.n);
        let valid = self.valid(i);
        let suffix = self.suffix(i);
        let hb = head_key_bytes(self.stored_head(i));
        let mut key = Vec::with_capacity(self.l.cp + valid + suffix.len());
        key.extend_from_slice(self.prefix());
        key.extend_from_slice(&hb[..valid]);
        key.extend_from_slice(suffix);
        PageEntry {
            key,
            seq: self.seq(i),
            kind: self.kind(i),
            same_key: self.kinds_byte(i) & SAME_KEY != 0,
            value: self.value(i),
        }
    }

    /// Where entry `i`'s value is: equal to `entry(i).value`.
    ///
    /// # Panics
    ///
    /// When `i ≥ len()`.
    pub fn value(&self, i: usize) -> ValueLoc {
        assert!(i < self.l.n, "entry {i} of a {}-entry page", self.l.n);
        // Acceptance 8: on a page whose every kind is `RunValue` (derived
        // at page-in, no format bit), the value is the `rend` step, with no
        // kinds byte read.
        if self.l.all_run == Some(true) {
            return ValueLoc::Run {
                start: if i == 0 { 0 } else { self.rend(i - 1) },
                end: self.rend(i),
            };
        }
        match self.kind(i) {
            ValueKind::Tombstone => ValueLoc::None,
            // Slice CB: a packed inline value is the `vend` step's stored
            // bytes, as an inline value's.
            ValueKind::Inline | ValueKind::PackedValue => {
                let start = if i == 0 { 0 } else { self.vend(i - 1) };
                ValueLoc::Inline {
                    start: self.l.vheap_off + start,
                    end: self.l.vheap_off + self.vend(i),
                }
            }
            // Slice CB: a packed out-of-line value is the `rend` step's
            // stored bytes, as a run value's.
            ValueKind::Run | ValueKind::PackedRun => ValueLoc::Run {
                start: if i == 0 { 0 } else { self.rend(i - 1) },
                end: self.rend(i),
            },
            ValueKind::Large => {
                let start = if i == 0 { 0 } else { self.vend(i - 1) };
                let at = self.l.vheap_off + start;
                // `check` bounded the slot; a trusted view of bytes that
                // were never checked reads zeros rather than panic.
                let r = self.page.get(at..at + LARGE_REF_LEN).unwrap_or(&[0; 16]);
                ValueLoc::Large(large_ref(r))
            }
        }
    }

    /// Splits `key` against the page prefix. `Err(ord)` when `key` does not
    /// start with the prefix: `Less` if it sorts before every entry,
    /// `Greater` if after.
    fn needle<'k>(&self, key: &'k [u8]) -> std::result::Result<Needle<'k>, Ordering> {
        let p = self.prefix();
        let m = self.kernels.mismatch(key, p);
        if m < p.len() {
            return Err(match key.get(m) {
                Some(&c) if c > p[m] => Ordering::Greater,
                _ => Ordering::Less,
            });
        }
        let rest = &key[p.len()..];
        let valid = rest.len().min(4);
        Ok(Needle {
            head: head(rest),
            valid,
            suffix: &rest[valid..],
        })
    }

    /// Order of entry `i` against the needle, given that their heads are
    /// equal: the valid-byte counts decide first (a shorter rest is a prefix
    /// of the longer one), then the suffixes.
    fn cmp_tied(&self, i: usize, nd: &Needle<'_>) -> Ordering {
        self.valid(i)
            .cmp(&nd.valid)
            .then_with(|| cmp_bytes(self.kernels, self.suffix(i), nd.suffix))
    }

    fn key_equals(&self, i: usize, nd: &Needle<'_>) -> bool {
        self.head_of(i) == nd.head && self.cmp_tied(i, nd) == Ordering::Equal
    }

    fn hints(&self) -> &'a [u8; 64] {
        let p: &'a PageBuf = self.page;
        match p[HINTS_OFF..].first_chunk::<64>() {
            Some(h) => h,
            None => &[0u8; 64],
        }
    }

    fn heads(&self, grp: usize) -> &'a [u8; 64] {
        let p: &'a PageBuf = self.page;
        match p[GROUPS_OFF + GROUP_SIZE * grp..].first_chunk::<64>() {
            Some(h) => h,
            None => &[0u8; 64],
        }
    }

    fn tags(&self, grp: usize) -> &'a [u8; 16] {
        let p: &'a PageBuf = self.page;
        match p[GROUPS_OFF + GROUP_SIZE * grp + G_TAGS..].first_chunk::<16>() {
            Some(t) => t,
            None => &[0u8; 16],
        }
    }

    fn groups(&self) -> usize {
        self.l.n.div_ceil(16)
    }

    /// First group whose hint is `>= h`, or `None` past the last group.
    fn first_group(&self, h: i32) -> Option<usize> {
        let (lt, _) = self.kernels.rank16_i32(self.hints(), h);
        let grp = lt as usize;
        (grp < self.groups()).then_some(grp)
    }

    /// Entries `lo..hi` whose head equals `h`; everything before `lo` has a
    /// smaller head and everything from `hi` a larger one. The run may cross
    /// group boundaries; positions are clamped to `n`, which removes padding
    /// lanes when `h` equals the pad head.
    fn tie_run(&self, h: i32) -> (usize, usize) {
        let n = self.l.n;
        let Some(mut grp) = self.first_group(h) else {
            return (n, n);
        };
        let (lt, mut le) = self.kernels.rank16_i32(self.heads(grp), h);
        let lo = (16 * grp + lt as usize).min(n);
        let mut hi = (16 * grp + le as usize).min(n);
        while le == 16 && grp + 1 < self.groups() {
            grp += 1;
            le = self.kernels.rank16_i32(self.heads(grp), h).1;
            hi = (16 * grp + le as usize).min(n);
        }
        (lo, hi.max(lo))
    }

    /// **K2**, page seek: the index of the first entry whose user key is
    /// `≥ key`, or `len()` when there is none. `key` may be any bytes,
    /// longer than 1,024 included. `rank16` on the hints, `rank16` on the
    /// group, then a binary search by full key (`mismatch`) inside the head
    /// tie run.
    pub fn seek(&self, key: &[u8]) -> usize {
        match self.needle(key) {
            Ok(nd) => self.seek_needle(&nd),
            Err(Ordering::Less) => 0,
            Err(_) => self.l.n,
        }
    }

    /// Slice 048b (R4): the index of the first entry whose user key is
    /// `> key`, or `len()` when there is none: the upper bound a reverse
    /// seek positions at. As [`KeyPageView::seek`], with the binary search
    /// inside the head tie run going past the entries equal to `key`.
    pub(crate) fn seek_after(&self, key: &[u8]) -> usize {
        let nd = match self.needle(key) {
            Ok(nd) => nd,
            Err(Ordering::Less) => return 0,
            Err(_) => return self.l.n,
        };
        let (mut lo, mut hi) = self.tie_run(nd.head);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cmp_tied(mid, &nd) == Ordering::Greater {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    /// [`KeyPageView::seek`] of a split needle.
    #[inline]
    fn seek_needle(&self, nd: &Needle<'_>) -> usize {
        let (mut lo, mut hi) = self.tie_run(nd.head);
        if planted(Canary::K2NoTieSearch) {
            return lo;
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cmp_tied(mid, nd) == Ordering::Less {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// The first entry equal to the needle: tags filter the tie run before
    /// any key byte is read, and the run is followed into later groups
    /// while it fills a group to its end.
    fn find_needle(&self, nd: &Needle<'_>, t: u8) -> Option<usize> {
        let mut grp = self.first_group(nd.head)?;
        let n = self.l.n;
        let (mut lt, mut le) = self.kernels.rank16_i32(self.heads(grp), nd.head);
        loop {
            let base = 16 * grp;
            let end = (base + le as usize).min(n);
            let start = (base + lt as usize).min(end);
            if start < end {
                let mut m = u32::from(self.kernels.match16_u8(self.tags(grp), t))
                    & lane_mask(start - base, end - base);
                while m != 0 {
                    let i = base + m.trailing_zeros() as usize;
                    if self.key_equals(i, nd) {
                        return Some(i);
                    }
                    m &= m - 1;
                }
            }
            if le < 16 || grp + 1 >= self.groups() || planted(Canary::K3StopAtGroupEnd) {
                return None;
            }
            grp += 1;
            lt = 0;
            le = self.kernels.rank16_i32(self.heads(grp), nd.head).1;
        }
    }

    /// **K3**, point search: the index of the first entry whose user key
    /// equals `key`, if any. K2's ranks, then `match16` on the tags of the
    /// tie run, following it into later groups.
    pub fn find(&self, key: &[u8]) -> Option<usize> {
        let nd = self.needle(key).ok()?;
        self.find_needle(&nd, tag(key_hash(key)))
    }

    /// **K3** at a snapshot: the index of the first entry whose user key
    /// equals `key` and whose seq is `≤ snapshot` (entries of one key are
    /// newest first, so this is the visible version in this page), if any.
    pub fn get(&self, key: &[u8], snapshot: Seq) -> Option<usize> {
        let i = self.find(key)?;
        self.visible_from(i, snapshot)
    }

    /// [`KeyPageView::get`] with `t`, the caller's `tag(key_hash(key))`
    /// (slice 045, item 4: the filter's hash reused, so the key is not
    /// hashed again).
    #[inline]
    pub(crate) fn get_tagged(&self, key: &[u8], t: u8, snapshot: Seq) -> Option<usize> {
        let nd = self.needle(key).ok()?;
        let i = self.find_needle(&nd, t)?;
        self.visible_from(i, snapshot)
    }

    /// From entry `i`, the first of the key's versions whose seq is `≤
    /// snapshot`.
    #[inline]
    fn visible_from(&self, mut i: usize, snapshot: Seq) -> Option<usize> {
        // The versions of one key follow it, each with SAME_KEY (`check`
        // verified that SAME_KEY marks exactly the repeats).
        loop {
            if self.seq(i) <= snapshot {
                return Some(i);
            }
            i += 1;
            if i >= self.l.n || self.kinds_byte(i) & SAME_KEY == 0 {
                return None;
            }
        }
    }

    /// **K15** over this page's `rend` column: bit `j` is set exactly when
    /// a selected entry (bit `i` of `select`, `select[i / 64] >> (i %
    /// 64)`) is a `RunValue` with a byte in run page `j`. Bits of `select`
    /// at `i ≥ len()` are ignored; a page without a run gives 0.
    pub fn wanted_pages(&self, select: &[u64; 4]) -> u64 {
        if self.l.rend_off == 0 {
            return 0;
        }
        let col = self
            .page
            .get(self.l.rend_off..self.l.rend_off + 4 * self.l.n)
            .unwrap_or(&[]);
        self.kernels.wanted_pages(select, col)
    }

    /// Slice 059: whether run page `j` (`j < run_pages`) hashes to
    /// `rhash[j]`: the checksum part of [`KeyPageView::verify_run_page`]
    /// alone, which `Db::verify` asks after that check fails, to tell a
    /// checksum mismatch from a padding error. `false` past `run_pages`,
    /// and on an ILV page (IL1: its `rhash` is by covered page).
    pub(crate) fn run_page_hash_ok(&self, j: u32, run_page: &PageBuf) -> bool {
        j < self.l.run_pages
            && self.l.flags & FLAG_ILV == 0
            && self.kernels.xxh3_4096(run_page, SEED_FILE)
                == rd64(self.page, self.l.rhash_off + 8 * j as usize)
    }

    /// As [`super::KeyPage::verify_run_page`], with K1 at 4,096 bytes:
    /// XXH3-64 of run page `j` with `SEED_FILE` equals `rhash[j]`, and the
    /// last run page is zero past the run. `Corruption` otherwise, or when
    /// `j ≥ run_pages`, or on an ILV page (IL1: its `rhash` is by covered
    /// page, [`KeyPageView::covered_hash`]; ILV value pages are checked
    /// from IL4 on).
    pub fn verify_run_page(&self, j: u32, run_page: &PageBuf) -> Result<()> {
        let p = self.l.page_no;
        if self.l.flags & FLAG_ILV != 0 {
            return Err(corrupt(format!(
                "group at {p}: run page {j} asked of an ILV key page"
            )));
        }
        if j >= self.l.run_pages {
            return Err(corrupt(format!(
                "group at {p}: run page {j} of {}",
                self.l.run_pages
            )));
        }
        let want = rd64(self.page, self.l.rhash_off + 8 * j as usize);
        if !planted(Canary::SkipRhash) && self.kernels.xxh3_4096(run_page, SEED_FILE) != want {
            return Err(corrupt(format!(
                "group at {p}: run page {j} does not match rhash"
            )));
        }
        if j + 1 == self.l.run_pages {
            // run_len is in (4,096 × (run_pages − 1), 4,096 × run_pages].
            let tail = (self.l.run_len as usize).saturating_sub(PAGE_SIZE * j as usize);
            if !zero(self.kernels, run_page.get(tail..).unwrap_or(&[])) {
                return Err(corrupt(format!(
                    "group at {p}: the last run page is not zero past the run"
                )));
            }
        }
        Ok(())
    }
}

/// Slice 042: the verifier's internals for tests and the step benchmark.
/// Not an API: nothing outside `tests/` calls it.
#[doc(hidden)]
pub mod testing {
    use gluon_simd::Kernels;

    use super::{
        KeyCollect, Layout, Role, STOP_COLUMNS, STOP_GROUPS, STOP_HEADER, STOP_K1, STOP_NONE,
        check_until, tag_unchecked,
    };
    use crate::error::Result;
    use crate::key::{Seq, key_hash, tag};
    use crate::page::{PageBuf, TableContext};

    /// The verifier's `Layout` of an accepted page, field for field.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct TestLayout {
        pub page_no: u32,
        pub flags: u16,
        pub n: usize,
        pub cp: usize,
        pub seq_w: usize,
        pub seq_off: usize,
        pub vend_off: usize,
        pub rend_off: usize,
        pub rhash_off: usize,
        pub kheap_off: usize,
        pub kheap_len: usize,
        pub vheap_off: usize,
        pub run_pages: u32,
        pub run_len: u32,
        pub seq_base: Seq,
        /// `None` only on a trusted view; the verifier always derives it.
        pub all_run: Option<bool>,
    }

    impl From<Layout> for TestLayout {
        fn from(l: Layout) -> TestLayout {
            TestLayout {
                page_no: l.page_no,
                flags: l.flags,
                n: l.n,
                cp: l.cp,
                seq_w: l.seq_w,
                seq_off: l.seq_off,
                vend_off: l.vend_off,
                rend_off: l.rend_off,
                rhash_off: l.rhash_off,
                kheap_off: l.kheap_off,
                kheap_len: l.kheap_len,
                vheap_off: l.vheap_off,
                run_pages: l.run_pages,
                run_len: l.run_len,
                seq_base: l.seq_base,
                all_run: l.all_run,
            }
        }
    }

    /// Where [`test_check_until`] stops.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Step {
        /// After the trailer and K1.
        K1,
        /// After the header and section rules.
        Header,
        /// After K4 (`validate_groups`).
        Groups,
        /// After K16, K17 and the page-wide rules, before the pass over the
        /// keys (slice 042's verifier; added after the first benchmark).
        Columns,
        /// Every rule.
        All,
    }

    fn role(ctx: &TableContext, index_level: Option<u8>) -> Role<'_> {
        match index_level {
            None => Role::Key(ctx),
            Some(level) => Role::Index {
                object_id: ctx.object_id,
                seed: ctx.seed,
                level,
            },
        }
    }

    /// The verifier on `page` at `page_no`: a key page of `ctx` when
    /// `index_level` is `None`, else an index page at that level of the
    /// object `(ctx.object_id, ctx.seed)`. With `collect`, also every
    /// entry's full user key as the verifier hands it to `KeyCollect`
    /// (collected after 3 bytes and 1 end already there, as a reader that
    /// collects several pages has them).
    pub fn test_check(
        page: &PageBuf,
        page_no: u32,
        ctx: &TableContext,
        index_level: Option<u8>,
        kernels: &'static Kernels,
        collect: bool,
    ) -> Result<(TestLayout, Option<Vec<Vec<u8>>>)> {
        let r = role(ctx, index_level);
        if !collect {
            let l = check_until::<STOP_NONE>(page, page_no, r, kernels, None)?;
            return Ok((l.into(), None));
        }
        let (mut bytes, mut ends) = (vec![0xA5u8; 3], vec![3usize]);
        let mut c = KeyCollect {
            bytes: &mut bytes,
            ends: &mut ends,
        };
        let l = check_until::<STOP_NONE>(page, page_no, r, kernels, Some(&mut c))?;
        assert_eq!(
            &bytes[..3],
            &[0xA5; 3],
            "the collection overwrote earlier keys"
        );
        assert_eq!(
            bytes.len(),
            *ends.last().unwrap_or(&0),
            "collected bytes past the last end"
        );
        let keys = ends
            .windows(2)
            .map(|w| bytes.get(w[0]..w[1]).unwrap_or(&[]).to_vec())
            .collect();
        Ok((l.into(), Some(keys)))
    }

    /// Slice 045, item 3: the per-key pass's tag computation, as the
    /// verifier runs it: `out[i]` is set to `tag(key_hash(keys[i]))`. The
    /// batched (four-lane) version was measured slower and dropped; the
    /// `TagPassSkipsLastLane` canary still leaves out every fourth key.
    /// `out` is as long as `keys`.
    pub fn tag_pass(keys: &[&[u8]], out: &mut [u8]) {
        for (i, (&key, o)) in keys.iter().zip(out.iter_mut()).enumerate() {
            if !tag_unchecked(i) {
                *o = tag(key_hash(key));
            }
        }
    }

    /// The verifier stopped after `step` (the step benchmark): `Ok` when
    /// every rule up to there holds. With `collect`, keys are collected
    /// into its buffers (cleared first).
    pub fn test_check_until(
        step: Step,
        page: &PageBuf,
        page_no: u32,
        ctx: &TableContext,
        index_level: Option<u8>,
        kernels: &'static Kernels,
        collect: Option<(&mut Vec<u8>, &mut Vec<usize>)>,
    ) -> Result<()> {
        let r = role(ctx, index_level);
        let mut c = collect.map(|(bytes, ends)| {
            bytes.clear();
            ends.clear();
            KeyCollect { bytes, ends }
        });
        let c = c.as_mut();
        match step {
            Step::K1 => check_until::<STOP_K1>(page, page_no, r, kernels, c),
            Step::Header => check_until::<STOP_HEADER>(page, page_no, r, kernels, c),
            Step::Groups => check_until::<STOP_GROUPS>(page, page_no, r, kernels, c),
            Step::Columns => check_until::<STOP_COLUMNS>(page, page_no, r, kernels, c),
            Step::All => check_until::<STOP_NONE>(page, page_no, r, kernels, c),
        }
        .map(|_| ())
    }
}
