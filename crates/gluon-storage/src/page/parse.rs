//! The key-page parser: the page-level parse rules of design 04 §1.8 (and
//! the design 03 §1.6 rules they extend), run-page verification and large
//! extents.
//!
//! [`parse_key_page`] checks, in this order: the trailer and checksum; the
//! header fields (with `FLAG_ILV` against the table, rule I1 of design 06
//! §I.2.3) and the group position; on an ILV page with a run, its head
//! (rule I2), which sizes `rhash`; the section offsets, which must be
//! the derived ones, so every later column read is in bounds; the zero
//! bytes between and after the sections; `prefix16`; then each entry (kinds
//! byte, head, key end, tag, seq, `vend` and `rend` steps, the class of its
//! length under `(C, O)`, large bounds, internal order); then the page-wide
//! rules (heaps fully claimed, seq bounds, `cp_len`, hints, unused lanes,
//! flags, `run_pages`). Nothing is allocated or read from an unchecked
//! field: every loop is bounded by `n ≤ 256`, `run_pages ≤ 64` or the page.

use std::cmp::Ordering;

use crate::coding::{SEED_FILE, xxh3};
use crate::error::{Error, Result};
use crate::key::{MAX_KEY_LEN, MAX_SEQ, key_hash, tag};

use super::canary::Canary;
use super::layout::*;
use super::{
    DIR_ENTRIES, GroupRef, INLINE_LIMIT, IlvRange, LARGE_VALUE_MAX, LargeRef, MAX_ENTRIES,
    MAX_RUN_BYTES, MAX_RUN_PAGES, PAGE_SIZE, PAGE_TYPE_DATA, PAGE_TYPE_LARGE_DIR, PAYLOAD_END,
    PageBuf, PageEntry, RUN_VALUE_MAX, SEGMENT_SIZE, TableContext, ValueKind, ValueLoc, planted,
};

/// Slice CB (F5): a packed value's smallest stored length, and a kind 5
/// value's largest.
const PACKED_MIN: usize = gluon_simd::page::PACKED_MIN as usize;
const PACKED_RUN_MAX: usize = gluon_simd::page::PACKED_RUN_MAX as usize;

fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(format!("GB2: {}", msg.into()))
}

/// A key page that passed every page-level rule of §1.8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyPage {
    page_no: u32,
    flags: u16,
    run_pages: u32,
    vheap_off: usize,
    /// `rend[n-1]`, the run's length (0 without a run).
    run_len: u32,
    /// IL1 (design 06 §I.2.3): the ILV head and `covered`, on a
    /// `FLAG_ILV` page with `HAS_RUN`.
    ilv: Option<IlvRange>,
    /// `rhash[j]`: one per run page, or on an ILV page one per covered
    /// page.
    rhash: Vec<u64>,
    entries: Vec<PageEntry>,
    /// Slice CB (design 06 §3.1): the trailer's `codec` and `dict`.
    codec: u8,
    dict: u16,
}

/// Verifies the common trailer (design 03 §1.2): checksum under `seed`,
/// then `object_id`, `page_no`, `page_type`, codec and reserved.
fn check_trailer(
    b: &PageBuf,
    seed: u64,
    object_id: u64,
    page_no: u64,
    page_type: u8,
    what: &str,
) -> Result<()> {
    check_sealed(b, seed, object_id, page_no, page_type, what)?;
    if b[T_CODEC] != 0 || rd16(b, T_RESERVED) != 0 {
        return Err(corrupt(format!(
            "{what} at {page_no}: codec or reserved non-zero"
        )));
    }
    Ok(())
}

/// [`check_trailer`] without its codec and reserved bytes: a key page's
/// are its trailer `codec` and `dict` (slice CB, design 06 §3.1), checked
/// by F1, F2 and F4.
fn check_sealed(
    b: &PageBuf,
    seed: u64,
    object_id: u64,
    page_no: u64,
    page_type: u8,
    what: &str,
) -> Result<()> {
    if xxh3(&b[..T_CHECKSUM], seed) != rd64(b, T_CHECKSUM) {
        return Err(corrupt(format!("{what} at {page_no}: checksum mismatch")));
    }
    if rd64(b, T_OBJECT_ID) != object_id {
        return Err(corrupt(format!("{what} at {page_no}: wrong object_id")));
    }
    if u64::from(rd32(b, T_PAGE_NO)) != page_no {
        return Err(corrupt(format!("{what} at {page_no}: wrong page_no")));
    }
    if b[T_PAGE_TYPE] != page_type {
        return Err(corrupt(format!(
            "{what} at {page_no}: page_type {} is not {page_type}",
            b[T_PAGE_TYPE]
        )));
    }
    Ok(())
}

/// Parses and verifies the key page `page` at logical page `page_no` of the
/// table described by `ctx`: the trailer under `ctx.seed`, then every
/// page-level rule of §1.8 ("Key page header", "Canonical form" within one
/// page, "Kinds and columns", the group-position rules `page_no` and
/// `page_no + run_pages < group_pages`, and each large reference's bounds).
///
/// IL1 (design 06 §I.2.3): one branch on the page's `FLAG_ILV` picks the
/// body, so a runs table's page runs the pre-IL1 rules with every ILV rule
/// compiled out but I1 (as `view::check_summed` does).
pub fn parse_key_page(page: &PageBuf, page_no: u32, ctx: &TableContext) -> Result<KeyPage> {
    if rd16(page, H_FLAGS) & FLAG_ILV != 0 {
        parse_key_page_as::<true>(page, page_no, ctx)
    } else {
        parse_key_page_as::<false>(page, page_no, ctx)
    }
}

/// [`parse_key_page`] on a page whose `FLAG_ILV` is `ILV`. Each body is
/// its own function, as `parse_key_page` was before IL1, so the compiler
/// never lays the two out (and allocates their registers) together.
#[inline(never)]
fn parse_key_page_as<const ILV: bool>(
    page: &PageBuf,
    page_no: u32,
    ctx: &TableContext,
) -> Result<KeyPage> {
    let b = page;
    check_sealed(
        b,
        ctx.seed,
        ctx.object_id,
        u64::from(page_no),
        PAGE_TYPE_DATA,
        "key page",
    )?;
    if is_newer(b) {
        return Err(newer_error(b));
    }
    let at = |msg: &str| corrupt(format!("key page at {page_no}: {msg}"));
    // Slice CB (design 06 §3.2): F1 and F4 on the trailer `codec`, `dict`
    // and the header `aux` (all 0 on a codec-0 page); F2 after the
    // entries.
    let codec = b[T_CODEC];
    let dict = rd16(b, T_RESERVED);
    let aux = rd32(b, H_AUX);
    if (u32::from(codec) | u32::from(dict) | aux) != 0 {
        ctx.codec.check_page(codec, dict, aux).map_err(at)?;
    }

    // Header.
    if b[H_LAYOUT] != LAYOUT_GB2 {
        return Err(at("layout is not 0x02"));
    }
    if b[H_KIND] != KIND_KEY_PAGE {
        return Err(at("kind is not 0 (key page)"));
    }
    let flags = rd16(b, H_FLAGS);
    if flags & !FLAGS_KNOWN_KEY != 0 {
        return Err(at("unknown flag bits"));
    }
    // I1 (design 06 §I.2.3): `FLAG_ILV` exactly when the table's footer
    // has `ILV_TABLE`, as the caller's context says. `ILV` is the flag.
    if ILV != ctx.ilv {
        return Err(at("FLAG_ILV disagrees with the table's ILV_TABLE"));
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
    // `aux` is F4's (above).
    if b[H_ILEVEL] != 0 {
        return Err(at("ilevel non-zero on a key page"));
    }
    let kheap_len = usize::from(rd16(b, H_KHEAP_LEN));
    let vheap_len = usize::from(rd16(b, H_VHEAP_LEN));
    let run_pages = usize::from(rd16(b, H_RUN_PAGES));
    if run_pages > MAX_RUN_PAGES {
        return Err(at("run_pages above 64"));
    }
    // Group position: the run ends inside the group region. On an ILV page
    // `run_pages` is the own pages, so this is also I4: with I2, every
    // covered page is `base < p` or at most `p + run_pages`.
    if u64::from(page_no) + run_pages as u64 >= u64::from(ctx.group_pages) {
        return Err(at("the group passes group_pages"));
    }
    let has_run = flags & FLAG_HAS_RUN != 0;
    let rend_off = usize::from(rd16(b, H_REND_OFF));
    let rhash_off = usize::from(rd16(b, H_RHASH_OFF));
    // On an ILV page a run may lie inside the carried page (`run_pages` 0);
    // I2 checks `run_pages` against `covered` below. Without a run it is 0.
    let pages_agree = if ILV {
        has_run || run_pages == 0
    } else {
        has_run == (run_pages >= 1)
    };
    if !pages_agree || has_run != (rend_off != 0) || has_run != (rhash_off != 0) {
        return Err(at(
            "HAS_RUN, run_pages >= 1, rend_off != 0 and rhash_off != 0 disagree",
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
    // then has no `vend` column (every `vend` is 0).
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

    // Section offsets: exactly the derived ones, inside the payload.
    //
    // I2 and I3 (design 06 §I.2.3): on an ILV page with a run, the head
    // follows `rend`, and `rhash` has `covered` entries, which the head and
    // `rend[n-1]` give. The sections up to the head do not depend on that
    // count: derive them, read the head, then derive the whole page.
    let (s, range, rhash_count) = if ILV && has_run {
        let s0 = Sections::derive_ilv(n, seq_w, !no_vend, kheap_len, vheap_len, 0);
        if !s0.fits() {
            return Err(at("sections pass 0xFE8"));
        }
        let r = check_ilv_head(b, page_no, s0.rend_off, n, run_pages).map_err(at)?;
        let covered = r.covered as usize;
        let s = Sections::derive_ilv(n, seq_w, !no_vend, kheap_len, vheap_len, covered);
        (s, Some(r), covered)
    } else {
        let s = Sections::derive(n, seq_w, !no_vend, has_run, kheap_len, vheap_len, run_pages);
        (s, None, run_pages)
    };
    if !s.fits() {
        return Err(at("sections pass 0xFE8"));
    }
    for (field, want, name) in [
        (H_SEQ_OFF, s.seq_off, "seq_off"),
        (H_VEND_OFF, s.vend_off, "vend_off"),
        (H_KHEAP_OFF, s.kheap_off, "kheap_off"),
        (H_VHEAP_OFF, s.vheap_off, "vheap_off"),
        (H_REND_OFF, s.rend_off, "rend_off"),
        (H_RHASH_OFF, s.rhash_off, "rhash_off"),
    ] {
        if usize::from(rd16(b, field)) != want {
            return Err(at(&format!("{name} is not the derived offset")));
        }
    }
    for (from, to) in s.gaps() {
        if from < to && !all_zero(&b[from..to]) {
            return Err(at(&format!(
                "non-zero byte between sections ({from:#x}..{to:#x})"
            )));
        }
    }
    if cp > kheap_len || cp > MAX_KEY_LEN {
        return Err(at("cp_len above kheap_len or 1,024"));
    }
    let kheap = &b[s.kheap_off..s.kheap_end];
    let vheap = &b[s.vheap_off..s.vheap_end];
    let prefix = &kheap[..cp];

    // prefix16.
    let p16 = cp.min(16);
    if b[H_PREFIX16..H_PREFIX16 + p16] != prefix[..p16]
        || !all_zero(&b[H_PREFIX16 + p16..H_PREFIX16 + 16])
    {
        return Err(at("prefix16 is not the first min(cp_len, 16) prefix bytes"));
    }

    // Entries.
    let cutoffs = ctx.cutoffs;
    let mut entries: Vec<PageEntry> = Vec::with_capacity(n);
    let mut heads = [[0u8; 4]; MAX_ENTRIES];
    let mut kprev = cp;
    let mut vprev = 0usize;
    let mut rprev = 0u64;
    let mut delta_min = u64::MAX;
    let mut delta_max = 0u64;
    // Slice CB (F2): some entry is packed (kind 2 or 5).
    let mut packed = false;
    for (i, head) in heads.iter_mut().enumerate().take(n) {
        let go = GROUPS_OFF + GROUP_SIZE * (i / 16);
        let li = i % 16;
        let ectx = |msg: &str| at(&format!("entry {i}: {msg}"));

        let kb = b[go + G_KINDS + li];
        let kind = match kb & KINDS_CODE {
            0 => ValueKind::Inline,
            1 => ValueKind::Tombstone,
            2 => ValueKind::PackedValue,
            3 => ValueKind::Large,
            4 => ValueKind::Run,
            5 => ValueKind::PackedRun,
            c => return Err(ectx(&format!("kind code {c}"))),
        };
        let hc = usize::from((kb >> 3) & 0x07);
        if hc > 4 {
            return Err(ectx("head-count field above 4"));
        }
        if kb & KINDS_BIT6 != 0 {
            return Err(ectx("kinds bit 6 set"));
        }
        let same_key = kb & SAME_KEY != 0;
        let valid = 4 - hc;

        // Key: prefix, valid head bytes, suffix.
        let mut stored = [0u8; 4];
        stored.copy_from_slice(&b[go + 4 * li..go + 4 * li + 4]);
        let hb = head_key_bytes(stored);
        if !all_zero(&hb[valid..]) {
            return Err(ectx("head bytes past the valid count are not zero"));
        }
        let kend = usize::from(rd16(b, go + G_KEND + 2 * li));
        if kend < kprev || kend > kheap_len {
            return Err(ectx("kend decreases or passes the key heap"));
        }
        if valid < 4 && kend != kprev {
            return Err(ectx("a key with fewer than 4 head bytes has a suffix"));
        }
        let key_len = cp + valid + (kend - kprev);
        if key_len > MAX_KEY_LEN {
            return Err(ectx("key above 1,024 bytes"));
        }
        let mut key = Vec::with_capacity(key_len);
        key.extend_from_slice(prefix);
        key.extend_from_slice(&hb[..valid]);
        key.extend_from_slice(&kheap[kprev..kend]);
        kprev = kend;
        if b[go + G_TAGS + li] != tag(key_hash(&key)) {
            return Err(ectx("tag does not match the key"));
        }

        // Sequence number.
        let delta = if seq_w == 0 {
            0
        } else {
            let mut d = [0u8; 8];
            let at = s.seq_off + i * seq_w;
            d[..seq_w].copy_from_slice(&b[at..at + seq_w]);
            u64::from_le_bytes(d)
        };
        if delta > span {
            return Err(ectx("seq delta above seq_max - seq_base"));
        }
        delta_min = delta_min.min(delta);
        delta_max = delta_max.max(delta);
        let seq = seq_base + delta;

        // Order and SAME_KEY.
        match entries.last() {
            None => {
                if same_key != (flags & FLAG_CONT_PREV != 0) {
                    return Err(ectx("SAME_KEY on entry 0 disagrees with CONT_PREV"));
                }
            }
            Some(prev) => {
                let ok = match prev.key.as_slice().cmp(&key) {
                    Ordering::Less => !same_key,
                    Ordering::Equal => same_key && seq < prev.seq,
                    Ordering::Greater => false,
                };
                if !ok {
                    return Err(ectx("out of internal order, or SAME_KEY wrong"));
                }
            }
        }

        // Value-heap slot: 0 on a page without the column.
        let vend = if no_vend {
            0
        } else {
            usize::from(rd16(b, s.vend_off + 2 * i))
        };
        if vend < vprev || vend > vheap_len {
            return Err(ectx("vend decreases or passes the value heap"));
        }
        let vlen = vend - vprev;
        // Run bytes: each step checked before it is added.
        let (rstart, rend) = if has_run {
            let r = u64::from(rd32(b, s.rend_off + 4 * i));
            let step = r.checked_sub(rprev).ok_or_else(|| ectx("rend decreases"))?;
            let ok = match kind {
                ValueKind::Run => (1..=RUN_VALUE_MAX as u64).contains(&step),
                // Slice CB (F5).
                ValueKind::PackedRun => (PACKED_MIN as u64..=PACKED_RUN_MAX as u64).contains(&step),
                _ => step == 0,
            };
            if !ok {
                return Err(ectx("rend step does not fit the kind"));
            }
            if r > MAX_RUN_BYTES as u64 {
                return Err(ectx("rend passes 262,144"));
            }
            let start = rprev;
            rprev = r;
            (start as u32, r as u32)
        } else {
            (0, 0)
        };

        // Kinds agree with lengths under (C, O).
        let limit = cutoffs.limit(same_key);
        let value = match kind {
            ValueKind::Inline => {
                if vlen > INLINE_LIMIT || (vlen > 0 && vlen > limit) {
                    return Err(ectx("inline value longer than the cutoff"));
                }
                ValueLoc::Inline {
                    start: s.vheap_off + vprev,
                    end: s.vheap_off + vend,
                }
            }
            ValueKind::Tombstone => {
                if vlen != 0 {
                    return Err(ectx("a tombstone with a value-heap slot"));
                }
                ValueLoc::None
            }
            ValueKind::Run => {
                if vlen != 0 {
                    return Err(ectx("a RunValue with a value-heap slot"));
                }
                if (rend - rstart) as usize <= limit {
                    return Err(ectx("a RunValue short enough to be inline"));
                }
                ValueLoc::Run {
                    start: rstart,
                    end: rend,
                }
            }
            ValueKind::Large => {
                if vlen != LARGE_REF_LEN {
                    return Err(ectx("a large slot that is not 16 bytes"));
                }
                let r = &vheap[vprev..vend];
                let lr = LargeRef {
                    first_page: u32::from_le_bytes([r[0], r[1], r[2], r[3]]),
                    len: u32::from_le_bytes([r[4], r[5], r[6], r[7]]),
                    check: u64::from_le_bytes([
                        r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15],
                    ]),
                };
                check_large_bounds(&lr, u64::from(ctx.large_pages)).map_err(ectx)?;
                ValueLoc::Large(lr)
            }
            // Slice CB (F5, F8): a packed value in the value heap, its
            // stored length in `2..=` the cutoff.
            ValueKind::PackedValue => {
                if vlen < PACKED_MIN || vlen > limit || vlen > INLINE_LIMIT {
                    return Err(ectx("a packed inline value outside 2..= the cutoff"));
                }
                packed = true;
                ValueLoc::Inline {
                    start: s.vheap_off + vprev,
                    end: s.vheap_off + vend,
                }
            }
            // Slice CB (F8): a packed value out of the key page, its stored
            // length above the cutoff.
            ValueKind::PackedRun => {
                if vlen != 0 {
                    return Err(ectx("a packed run value with a value-heap slot"));
                }
                if (rend - rstart) as usize <= limit {
                    return Err(ectx("a packed run value short enough to be inline"));
                }
                packed = true;
                ValueLoc::Run {
                    start: rstart,
                    end: rend,
                }
            }
        };
        vprev = vend;

        *head = stored;
        entries.push(PageEntry {
            key,
            seq,
            kind,
            same_key,
            value,
        });
    }
    if kprev != kheap_len {
        return Err(at("key suffixes do not fill the key heap"));
    }
    if vprev != vheap_len {
        return Err(at("value slots do not fill the value heap"));
    }
    // F2 (slice CB): codec ≠ 0 exactly when an entry is packed (F1 left
    // codec 0 or 1); `packed` was set by the entry loop's packed arms.
    if (codec != 0) != packed {
        return Err(at("trailer codec disagrees with the packed entries (F2)"));
    }
    if delta_min != 0 || delta_max != span {
        return Err(at("seq_base or seq_max is not an entry's seq"));
    }
    if common_prefix(&entries[0].key, &entries[n - 1].key) != cp {
        return Err(at(
            "cp_len is not the common prefix of the first and last key",
        ));
    }

    // Hints and unused lanes.
    let g = n.div_ceil(16);
    for j in 0..16 {
        let want = if j < g {
            heads[(16 * j + 15).min(n - 1)]
        } else {
            HEAD_PAD_BYTES
        };
        if b[HINTS_OFF + 4 * j..HINTS_OFF + 4 * j + 4] != want {
            return Err(at(&format!("hint {j} is not the group's last head")));
        }
    }
    for lane in n..16 * g {
        let go = GROUPS_OFF + GROUP_SIZE * (lane / 16);
        let li = lane % 16;
        if b[go + 4 * li..go + 4 * li + 4] != HEAD_PAD_BYTES
            || b[go + G_TAGS + li] != 0
            || usize::from(rd16(b, go + G_KEND + 2 * li)) != kheap_len
            || b[go + G_KINDS + li] != 0
        {
            return Err(at(&format!("unused lane {lane} is not padding")));
        }
    }

    // Flags agree with the entries.
    let any = |k: ValueKind| entries.iter().any(|e| e.kind == k);
    let unique = entries[1..].iter().all(|e| !e.same_key);
    let plain = entries
        .iter()
        .all(|e| e.kind == ValueKind::Inline && e.key.len() - cp >= 4);
    for (bit, want, name) in [
        (FLAG_UNIQUE_KEYS, unique, "UNIQUE_KEYS"),
        (FLAG_ALL_PLAIN, plain, "ALL_PLAIN"),
        (
            FLAG_HAS_TOMBSTONE,
            any(ValueKind::Tombstone),
            "HAS_TOMBSTONE",
        ),
        (FLAG_HAS_LARGE, any(ValueKind::Large), "HAS_LARGE"),
        (
            FLAG_HAS_RUN,
            any(ValueKind::Run) || any(ValueKind::PackedRun),
            "HAS_RUN",
        ),
    ] {
        if (flags & bit != 0) != want {
            return Err(at(&format!("{name} disagrees with the entries")));
        }
    }

    // The run: its length and the page count, then rhash.
    // On an ILV page the head's checks read `rend[n-1]`; the entry pass
    // checked every step up to it, so `covered` and `run_pages` stand.
    let run_len = rprev;
    if !ILV && run_len.div_ceil(PAGE_SIZE as u64) != run_pages as u64 {
        return Err(at("run_pages is not ceil(rend[n-1] / 4096)"));
    }
    let rhash = (0..rhash_count)
        .map(|j| rd64(b, s.rhash_off + 8 * j))
        .collect();

    Ok(KeyPage {
        page_no,
        flags,
        // At most 64, and run_len at most 262,144: both fit a u32.
        run_pages: run_pages as u32,
        vheap_off: s.vheap_off,
        run_len: run_len as u32,
        ilv: range,
        rhash,
        entries,
        codec,
        dict,
    })
}

/// Rule I2 (design 06 §I.2.3) on the ILV head of a `FLAG_ILV` page with
/// `HAS_RUN`, whose `rend` section starts at `rend_off` and, with the head,
/// lies inside the payload (`1 ≤ n ≤ 256`): `head` < 4,096; the reserved
/// `u16` is 0; `covered` = `ceil((head + rend[n-1]) / 4,096)` is in
/// 1..=64; `base` is `p + 1` when `head == 0` and `1 ≤ p − base ≤ 16` when
/// `head > 0`; and `run_pages == covered − (head > 0 ? 1 : 0)`. `rend[n-1]`
/// is read as stored: the entry pass checks the steps that reach it.
fn check_ilv_head(
    b: &PageBuf,
    page_no: u32,
    rend_off: usize,
    n: usize,
    run_pages: usize,
) -> std::result::Result<IlvRange, &'static str> {
    let at = rend_off + 4 * n;
    let run_len = u64::from(rd32(b, at - 4));
    let base = rd32(b, at);
    let head = rd16(b, at + 4);
    if usize::from(head) >= PAGE_SIZE {
        return Err("ILV head at or above 4,096");
    }
    if rd16(b, at + 6) != 0 {
        return Err("ILV head's reserved word is not zero");
    }
    let covered = (u64::from(head) + run_len).div_ceil(PAGE_SIZE as u64);
    if !(1..=MAX_RUN_PAGES as u64).contains(&covered) {
        return Err("ILV range covers 0 or more than 64 pages");
    }
    let p = u64::from(page_no);
    let base_ok = if head == 0 {
        u64::from(base) == p + 1
    } else {
        u64::from(base) < p && p - u64::from(base) <= u64::from(ILV_BACK_MAX)
    };
    if !base_ok {
        return Err("ILV base out of place for its head");
    }
    if run_pages as u64 != covered - u64::from(head > 0) {
        return Err("run_pages is not the ILV range's own pages");
    }
    Ok(IlvRange {
        base,
        head,
        // At most 64.
        covered: covered as u32,
    })
}

/// A large reference's own bounds (§1.5, §1.8 "Large reference"): `len` in
/// `65,537..=67,108,864` and the extent inside `large_pages`.
pub(super) fn check_large_bounds(
    r: &LargeRef,
    large_pages: u64,
) -> std::result::Result<(), &'static str> {
    let len = r.len as usize;
    if len <= RUN_VALUE_MAX || len > LARGE_VALUE_MAX {
        return Err("large len outside 65,537..=67,108,864");
    }
    if u64::from(r.first_page) + r.pages() > large_pages {
        return Err("large extent passes the large region");
    }
    Ok(())
}

impl KeyPage {
    /// Logical page of this key page.
    pub fn page_no(&self) -> u32 {
        self.page_no
    }

    /// Slice CB (C4, design 06 §3.1): the trailer's `codec` byte (`0xFF5`):
    /// 0 none, 1 simdlz block v1.
    pub fn codec(&self) -> u8 {
        self.codec
    }

    /// Slice CB (C4, design 06 §3.1): the trailer's `dict` slot (`0xFF6`):
    /// 0 none, `1..=8` an entry of the footer's directory.
    pub fn dict(&self) -> u16 {
        self.dict
    }

    /// The header's flags.
    pub fn flags(&self) -> u16 {
        self.flags
    }

    pub fn cont_prev(&self) -> bool {
        self.flags & FLAG_CONT_PREV != 0
    }

    pub fn cont_next(&self) -> bool {
        self.flags & FLAG_CONT_NEXT != 0
    }

    /// The header's `run_pages`.
    pub fn run_pages(&self) -> u32 {
        self.run_pages
    }

    /// `rend[n-1]`: the run's length (0 without a run).
    pub fn run_len(&self) -> u32 {
        self.run_len
    }

    /// `ceil(vheap_off / 64)`: the front region in 64-byte lines.
    pub fn front(&self) -> u8 {
        // vheap_off ≤ 4,072, so at most 64.
        self.vheap_off.div_ceil(64) as u8
    }

    /// The entries, in page order.
    pub fn entries(&self) -> &[PageEntry] {
        &self.entries
    }

    /// IL1 (design 06 §I.2.3): as [`super::KeyPageView::ilv`].
    pub fn ilv(&self) -> Option<IlvRange> {
        self.ilv
    }

    /// IL1 (design 06 §I.2.3, rule I4): as
    /// [`super::KeyPageView::covered_page`].
    pub fn covered_page(&self, j: u32) -> Option<u32> {
        let r = self.ilv?;
        if j >= r.covered {
            None
        } else if j == 0 {
            Some(r.base)
        } else if r.head > 0 {
            self.page_no.checked_add(j)
        } else {
            r.base.checked_add(j)
        }
    }

    /// IL1 (design 06 §I.2.3): as [`super::KeyPageView::covered_hash`].
    pub fn covered_hash(&self, j: u32) -> Option<u64> {
        self.ilv?;
        self.rhash.get(j as usize).copied()
    }

    /// Checks run page `j` (`j < run_pages`): XXH3-64 of its 4,096 bytes
    /// with `SEED_FILE` equals `rhash[j]`, and for the last run page, the
    /// bytes past the run's end are zero. `Corruption` otherwise, or when
    /// `j ≥ run_pages`, or on an ILV page (IL1: its `rhash` is by covered
    /// page, [`KeyPage::covered_hash`]; ILV value pages are checked from
    /// IL4 on).
    pub fn verify_run_page(&self, j: u32, run_page: &PageBuf) -> Result<()> {
        let p = self.page_no;
        if self.ilv.is_some() {
            return Err(corrupt(format!(
                "group at {p}: run page {j} asked of an ILV key page"
            )));
        }
        let Some(&want) = self.rhash.get(j as usize) else {
            return Err(corrupt(format!(
                "group at {p}: run page {j} of {}",
                self.run_pages
            )));
        };
        if !planted(Canary::SkipRhash) && xxh3(run_page, SEED_FILE) != want {
            return Err(corrupt(format!(
                "group at {p}: run page {j} does not match rhash"
            )));
        }
        if j + 1 == self.run_pages {
            // run_len is in (4,096 × (run_pages − 1), 4,096 × run_pages].
            let tail = self.run_len as usize - PAGE_SIZE * j as usize;
            if !all_zero(&run_page[tail..]) {
                return Err(corrupt(format!(
                    "group at {p}: the last run page is not zero past the run"
                )));
            }
        }
        Ok(())
    }

    /// Key page ordinal 0: `CONT_PREV` clear.
    pub fn check_first(&self) -> Result<()> {
        if self.cont_prev() {
            return Err(corrupt(format!(
                "key page at {}: CONT_PREV on key page 0",
                self.page_no
            )));
        }
        Ok(())
    }

    /// The last key page: `CONT_NEXT` clear.
    pub fn check_last(&self) -> Result<()> {
        if self.cont_next() {
            return Err(corrupt(format!(
                "key page at {}: CONT_NEXT on the last key page",
                self.page_no
            )));
        }
        Ok(())
    }

    /// `self` is the key page after `prev`: `prev`'s `CONT_NEXT` equals this
    /// page's `CONT_PREV`, and entries stay in internal order across the
    /// boundary.
    pub fn check_after(&self, prev: &KeyPage) -> Result<()> {
        let p = self.page_no;
        if prev.cont_next() != self.cont_prev() {
            return Err(corrupt(format!(
                "key page at {p}: CONT_PREV disagrees with the previous CONT_NEXT"
            )));
        }
        // Both pages passed the parser, so both have at least one entry.
        let (Some(last), Some(first)) = (prev.entries.last(), self.entries.first()) else {
            return Err(corrupt(format!("key page at {p}: no entries")));
        };
        let ok = match last.key.as_slice().cmp(&first.key) {
            Ordering::Less => !self.cont_prev(),
            Ordering::Equal => self.cont_prev() && first.seq < last.seq,
            Ordering::Greater => false,
        };
        if !ok {
            return Err(corrupt(format!(
                "key page at {p}: out of internal order with the previous key page"
            )));
        }
        Ok(())
    }

    /// The key page was named by `r` (an index level 0 entry or a fence
    /// entry): `r.page` is this page, the header's `run_pages` equals
    /// `r.run`, `ceil(vheap_off / 64)` equals `r.front`, and the last entry
    /// is `(r.last_key, r.last_seq)`.
    pub fn check_ref(&self, r: &GroupRef) -> Result<()> {
        let p = self.page_no;
        if r.page != p {
            return Err(corrupt(format!(
                "key page at {p}: named by a ref to page {}",
                r.page
            )));
        }
        if self.run_pages != u32::from(r.run) && !planted(Canary::TrustRefRun) {
            return Err(corrupt(format!(
                "key page at {p}: run_pages {} disagrees with the ref's run {}",
                self.run_pages, r.run
            )));
        }
        if self.front() != r.front {
            return Err(corrupt(format!(
                "key page at {p}: front {} disagrees with the ref's front {}",
                self.front(),
                r.front
            )));
        }
        let ok = self
            .entries
            .last()
            .is_some_and(|e| e.key == r.last_key && e.seq == r.last_seq);
        if !ok {
            return Err(corrupt(format!(
                "key page at {p}: last entry disagrees with the ref"
            )));
        }
        Ok(())
    }
}

/// Reads and verifies one large extent (§1.5): `large_region[i]` is page
/// `i` of the large region (logical page `ctx.group_pages + i`). Checks the
/// directory pages' trailers (`page_type` 5, `page_no`, the object-seeded
/// checksum) and their zero unused payload, `r.check` against the
/// serialised entries, each padded segment against its entry, and the zero
/// padding. `Corruption` on any failure, or when the extent passes
/// `large_region`.
pub fn read_large(r: &LargeRef, large_region: &[PageBuf], ctx: &TableContext) -> Result<Vec<u8>> {
    // `r` is a public value: recheck its bounds, against the table and
    // against the pages actually given, before anything is sized from it.
    let region = (large_region.len() as u64).min(u64::from(ctx.large_pages));
    check_large_bounds(r, region).map_err(|m| corrupt(format!("large reference: {m}")))?;
    let mut value = Vec::with_capacity(r.len as usize);
    let mut pages = large_region;
    check_large(r, ctx, &mut pages, Some(&mut value)).map_err(|f| f.error)?;
    Ok(value)
}

/// Slice 059: where [`check_large`] reads an extent's pages from:
/// `pages(rel, n)` returns pages `rel..rel + n` of the large region (`rel`
/// relative to its first page), or an error.
pub(crate) trait LargePages {
    fn pages(&mut self, rel: usize, n: usize) -> Result<&[PageBuf]>;
}

/// The large region held in memory ([`read_large`]): no copy.
impl LargePages for &[PageBuf] {
    fn pages(&mut self, rel: usize, n: usize) -> Result<&[PageBuf]> {
        rel.checked_add(n)
            .and_then(|end| self.get(rel..end))
            .ok_or_else(|| corrupt("large extent: pages past the region given"))
    }
}

/// Slice 059: why [`check_large`] failed. `page` is the logical page of
/// the page that failed, when one did; `checksum` says the failure is a
/// directory page's trailer checksum or a segment's hash (the bytes do not
/// match what sealed them), not another rule.
#[derive(Debug)]
pub(crate) struct LargeFault {
    pub page: Option<u64>,
    pub checksum: bool,
    pub error: Error,
}

impl From<Error> for LargeFault {
    fn from(error: Error) -> Self {
        LargeFault {
            page: None,
            checksum: false,
            error,
        }
    }
}

/// The checks of [`read_large`], one directory page or one segment (at most
/// 16 pages) at a time from `src`: the directory pages' trailers and zero
/// unused payload, `r.check`, each padded segment against its entry, and the
/// padding. Appends the value to `out` when given. `r`'s bounds are checked
/// against `ctx.large_pages` first. Slice 059: `Db::verify` streams an
/// extent through a bounded buffer with it; `read_large` is this over the
/// region in memory.
pub(crate) fn check_large(
    r: &LargeRef,
    ctx: &TableContext,
    src: &mut dyn LargePages,
    mut out: Option<&mut Vec<u8>>,
) -> std::result::Result<(), LargeFault> {
    check_large_bounds(r, u64::from(ctx.large_pages))
        .map_err(|m| corrupt(format!("large reference: {m}")))?;
    let first = r.first_page as usize;
    // The extent's first logical page.
    let base = u64::from(ctx.group_pages) + first as u64;
    let dir_pages = r.dir_pages() as usize;
    let mut dir = Vec::with_capacity(r.segments() as usize);
    for d in 0..dir_pages {
        let b = src
            .pages(first + d, 1)?
            .first()
            .ok_or_else(|| corrupt(format!("large directory at {}: not read", base + d as u64)))?;
        check_large_dir_page(r, ctx.object_id, ctx.seed, base, d, b, &mut dir)?;
    }
    check_large_directory(r, base, &dir)?;
    let len = r.len as usize;
    let mut page = first + dir_pages;
    for (j, &want) in dir.iter().enumerate() {
        let seg_len = (len - SEGMENT_SIZE * j).min(SEGMENT_SIZE);
        let np = seg_len.div_ceil(PAGE_SIZE);
        let no = u64::from(ctx.group_pages) + page as u64;
        let padded = src.pages(page, np)?.as_flattened();
        page += np;
        if padded.len() != np * PAGE_SIZE {
            return Err(corrupt(format!("large segment {j}: not read whole")).into());
        }
        check_large_segment(r, no, j, want, padded)?;
        if let Some(v) = out.as_deref_mut() {
            v.extend_from_slice(&padded[..seg_len]);
        }
    }
    Ok(())
}

/// Checks directory page `d` of the extent `r` of table `(object_id,
/// seed)`, whose first logical page is `base`, and appends its entries to
/// `dir` (the entries of the pages before it).
pub(super) fn check_large_dir_page(
    r: &LargeRef,
    object_id: u64,
    seed: u64,
    base: u64,
    d: usize,
    b: &PageBuf,
    dir: &mut Vec<u64>,
) -> std::result::Result<(), LargeFault> {
    let no = base + d as u64;
    if let Err(error) = check_trailer(
        b,
        seed,
        object_id,
        no,
        PAGE_TYPE_LARGE_DIR,
        "large directory",
    ) {
        let checksum = xxh3(&b[..T_CHECKSUM], seed) != rd64(b, T_CHECKSUM);
        return Err(LargeFault {
            page: Some(no),
            checksum,
            error,
        });
    }
    let segments = r.segments() as usize;
    let count = segments.saturating_sub(DIR_ENTRIES * d).min(DIR_ENTRIES);
    dir.extend((0..count).map(|j| rd64(b, 8 * j)));
    if !all_zero(&b[8 * count..PAYLOAD_END]) {
        return Err(LargeFault {
            page: Some(no),
            checksum: false,
            error: corrupt(format!(
                "large directory at {no}: payload past its entries is not zero"
            )),
        });
    }
    Ok(())
}

/// Checks `r.check` against the extent's whole directory `dir`.
pub(super) fn check_large_directory(
    r: &LargeRef,
    base: u64,
    dir: &[u64],
) -> std::result::Result<(), LargeFault> {
    let bytes: Vec<u8> = dir.iter().flat_map(|h| h.to_le_bytes()).collect();
    if xxh3(&bytes, SEED_FILE) != r.check {
        return Err(LargeFault {
            page: Some(base),
            checksum: false,
            error: corrupt("large reference: check does not match the directory"),
        });
    }
    Ok(())
}

/// Checks segment `j` of `r`, `padded` (its whole pages, from logical page
/// `no`), against its directory entry `want`, and its padding.
pub(super) fn check_large_segment(
    r: &LargeRef,
    no: u64,
    j: usize,
    want: u64,
    padded: &[u8],
) -> std::result::Result<(), LargeFault> {
    if xxh3(padded, SEED_FILE) != want {
        return Err(LargeFault {
            page: Some(no),
            checksum: true,
            error: corrupt(format!(
                "large segment {j}: does not match its directory entry"
            )),
        });
    }
    let seg_len = (r.len as usize)
        .saturating_sub(SEGMENT_SIZE * j)
        .min(SEGMENT_SIZE);
    if !padded.get(seg_len..).is_some_and(all_zero) {
        return Err(LargeFault {
            page: Some(no),
            checksum: false,
            error: corrupt(format!("large segment {j}: padding not zero")),
        });
    }
    Ok(())
}

impl LargeRef {
    /// Slice 059: the extent's pages (directory pages and padded
    /// segments), for a caller that walks the large region.
    pub(crate) fn extent_pages(&self) -> u64 {
        self.pages()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BuilderConfig, GroupBuilder, GroupRegion, ObjectIdentity};
    use super::*;
    use crate::key::Kind;

    const ID: ObjectIdentity = ObjectIdentity {
        store_uuid: [7; 16],
        origin_shard: 1,
        object_id: 42,
        nonce: 9,
    };

    fn region(values: &[usize]) -> (GroupRegion, TableContext) {
        let c = BuilderConfig {
            inline_max: 0,
            old_inline_max: 0,
            ..BuilderConfig::default()
        };
        let mut b = GroupBuilder::new(c, ID).unwrap();
        for (i, &len) in values.iter().enumerate() {
            let v: Vec<u8> = (0..len).map(|j| (i + j) as u8 | 1).collect();
            b.add(format!("k{i:04}").as_bytes(), 1 + i as u64, Kind::Value, &v)
                .unwrap();
        }
        let r = b.finish().unwrap();
        let ctx = TableContext {
            object_id: ID.object_id,
            seed: ID.seed(),
            cutoffs: c.cutoffs().unwrap(),
            group_pages: r.group_pages,
            large_pages: r.large_pages,
            ilv: false,
            codec: crate::page::CodecContext::NONE,
        };
        (r, ctx)
    }

    fn is_corruption<T>(r: &Result<T>) -> bool {
        matches!(r, Err(Error::Corruption(_)))
    }

    #[test]
    fn verify_run_page_rejects_an_index_past_the_run() {
        let (r, ctx) = region(&[5000, 100]);
        let kp = parse_key_page(&r.pages[0], 0, &ctx).unwrap();
        assert_eq!(kp.run_pages(), 2);
        kp.verify_run_page(0, &r.pages[1]).unwrap();
        kp.verify_run_page(1, &r.pages[2]).unwrap();
        for j in [2, 64, u32::MAX] {
            assert!(
                is_corruption(&kp.verify_run_page(j, &r.pages[2])),
                "j = {j}"
            );
        }
        // The right bytes in the wrong slot.
        assert!(is_corruption(&kp.verify_run_page(0, &r.pages[2])));
    }

    #[test]
    fn read_large_checks_a_ref_against_the_pages_it_is_given() {
        let (r, ctx) = region(&[10, 70_000]);
        let kp = parse_key_page(&r.pages[0], 0, &ctx).unwrap();
        let ValueLoc::Large(lr) = kp.entries()[1].value else {
            panic!("entry 1 is large");
        };
        let large = &r.pages[r.group_pages as usize..];
        assert_eq!(read_large(&lr, large, &ctx).unwrap().len(), 70_000);
        // A region shorter than the extent, or than the context says.
        assert!(is_corruption(&read_large(
            &lr,
            &large[..large.len() - 1],
            &ctx
        )));
        let mut short = ctx;
        short.large_pages -= 1;
        assert!(is_corruption(&read_large(&lr, large, &short)));
        // A reference the parser would not have accepted.
        for bad in [
            LargeRef { len: 65_536, ..lr },
            LargeRef {
                len: u32::MAX,
                ..lr
            },
            LargeRef {
                first_page: u32::MAX,
                ..lr
            },
            LargeRef {
                check: lr.check ^ 1,
                ..lr
            },
        ] {
            assert!(is_corruption(&read_large(&bad, large, &ctx)), "{bad:?}");
        }
    }

    /// Slice 059: `check_large` through a source that holds one read at a
    /// time (one directory page, or one segment of at most 16 pages) reads
    /// what `read_large` reads, and names the page a hash or a checksum
    /// failed on.
    #[test]
    fn check_large_streams_and_names_the_failing_page() {
        struct OneRead<'a> {
            region: &'a [PageBuf],
            buf: Vec<PageBuf>,
            reads: usize,
        }
        impl LargePages for OneRead<'_> {
            fn pages(&mut self, rel: usize, n: usize) -> Result<&[PageBuf]> {
                assert!(n <= SEGMENT_SIZE / PAGE_SIZE, "a read of {n} pages");
                self.reads += 1;
                let p = self
                    .region
                    .get(rel..rel + n)
                    .ok_or_else(|| corrupt("past the region"))?;
                self.buf.clear();
                self.buf.extend_from_slice(p);
                Ok(&self.buf)
            }
        }
        let (r, ctx) = region(&[10, 200_000]);
        let kp = parse_key_page(&r.pages[0], 0, &ctx).unwrap();
        let ValueLoc::Large(lr) = kp.entries()[1].value else {
            panic!("entry 1 is large");
        };
        let large = &r.pages[r.group_pages as usize..];
        let want = read_large(&lr, large, &ctx).unwrap();
        let mut src = OneRead {
            region: large,
            buf: Vec::new(),
            reads: 0,
        };
        let mut got = Vec::new();
        check_large(&lr, &ctx, &mut src, Some(&mut got)).unwrap();
        assert_eq!(got, want);
        // One directory page, then 4 segments.
        assert_eq!(src.reads, 5);

        let base = u64::from(ctx.group_pages);
        let dir = lr.first_page as usize;
        let seg1 = dir + 1 + SEGMENT_SIZE / PAGE_SIZE;
        for (page, at) in [(dir, 8), (seg1, 100)] {
            let mut bad = large.to_vec();
            bad[page][at] ^= 0x01;
            let f = check_large(&lr, &ctx, &mut &bad[..], None).unwrap_err();
            assert!(f.checksum, "page {page}: {f:?}");
            assert_eq!(f.page, Some(base + page as u64), "{f:?}");
            assert!(is_corruption(&read_large(&lr, &bad, &ctx)));
        }
        // A reference whose check is wrong: not a checksum of the bytes.
        let wrong = LargeRef {
            check: lr.check ^ 1,
            ..lr
        };
        let f = check_large(&wrong, &ctx, &mut &large[..], None).unwrap_err();
        assert!(!f.checksum, "{f:?}");
    }
}
