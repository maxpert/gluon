//! The group reader: parse rules of design 04 §1.8 for key pages, run
//! pages and large references, over pages held in memory.
//!
//! The key-page parser ([`parse_key_page`]) checks every rule of design 03
//! §1.6 for a data page as amended by design 04 §1.8, in this order: the
//! trailer and checksum; the header fields; the section offsets, which must
//! be the derived ones, so every later column read is in bounds; the zero
//! bytes between and after the sections; then each entry (kinds byte, head,
//! key end, tag, seq, `vend` and `rend` steps, the class of its length under
//! `(C, O)`, internal order); then the page-wide rules (hints, unused lanes,
//! `prefix16`, seq bounds, flags). Nothing is allocated from an unchecked
//! field.

use std::cmp::Ordering;

use gluon_storage::key::{MAX_SEQ, key_hash, tag};
use gluon_storage::{Error, Result};
use xxhash_rust::xxh3::xxh3_64_with_seed;

use super::layout::*;
use super::{
    Cutoffs, DIR_ENTRIES, GroupRef, INLINE_LIMIT, LARGE_VALUE_MAX, MAX_RUN_BYTES, MAX_RUN_PAGES,
    PAGE_SIZE, PAGE_TYPE_DATA, PAGE_TYPE_LARGE_DIR, PAYLOAD_END, Page, RUN_VALUE_MAX, SEED_FILE,
    SEGMENT_SIZE, Seq, TableMeta, ValueKind, object_seed,
};

/// One entry as read back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupEntry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: ValueKind,
    /// The value's bytes, whatever its class; empty for a tombstone.
    pub value: Vec<u8>,
}

/// One group, read and verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    /// Logical page of the key page.
    pub page: u32,
    /// The key page's `run_pages`.
    pub run_pages: u32,
    /// The key page's entries, values resolved (run values from the run
    /// pages, large values from the large region).
    pub entries: Vec<GroupEntry>,
}

/// One entry of a verified key page, its value not read: what a scan
/// planner sees before it fetches values (lab aid for `p3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryInfo {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: ValueKind,
    /// `SAME_KEY`: an older version of the previous entry's key.
    pub same_key: bool,
    /// The value's bytes in the group's run, `rend[i-1]..rend[i]` (empty
    /// unless `kind` is `Run`).
    pub rstart: u32,
    pub rend: u32,
}

fn corrupt(msg: impl Into<String>) -> Error {
    Error::Corruption(format!("GB2 group: {}", msg.into()))
}

/// A large reference (§1.5), its bounds already checked against the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LargeRef {
    pub first_page: u32,
    pub len: u32,
    pub check: u64,
}

impl LargeRef {
    fn segments(&self) -> u64 {
        u64::from(self.len).div_ceil(SEGMENT_SIZE as u64)
    }

    fn dir_pages(&self) -> u64 {
        self.segments().div_ceil(DIR_ENTRIES as u64)
    }

    /// Pages of the extent: directory pages and the padded segments.
    pub(crate) fn pages(&self) -> u64 {
        self.dir_pages() + u64::from(self.len).div_ceil(PAGE_SIZE as u64)
    }
}

/// One entry of a parsed key page; its value is not resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedEntry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: ValueKind,
    pub same_key: bool,
    /// The entry's slot in the value heap, relative to `vheap_off`.
    pub vstart: usize,
    pub vend: usize,
    /// The entry's bytes in the run: `rend[i-1]..rend[i]`.
    pub rstart: u32,
    pub rend: u32,
    /// For a `LargeValue`, its checked reference.
    pub large: Option<LargeRef>,
}

/// A key page that passed every rule of §1.8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KeyPage {
    pub flags: u16,
    pub run_pages: u32,
    pub vheap_off: usize,
    /// `rend[n-1]`, the run's length (0 without a run).
    pub run_len: u32,
    pub rhash: Vec<u64>,
    pub entries: Vec<ParsedEntry>,
}

impl KeyPage {
    pub(crate) fn cont_prev(&self) -> bool {
        self.flags & FLAG_CONT_PREV != 0
    }

    pub(crate) fn cont_next(&self) -> bool {
        self.flags & FLAG_CONT_NEXT != 0
    }

    /// `ceil(vheap_off / 64)`.
    pub(crate) fn front(&self) -> u64 {
        self.vheap_off.div_ceil(64) as u64
    }
}

/// Verifies the common trailer (design 03 §1.2): checksum under `seed`,
/// then `object_id`, `page_no`, `page_type`, codec and reserved.
fn check_trailer(
    b: &[u8; PAGE_SIZE],
    seed: u64,
    object_id: u64,
    page_no: u64,
    page_type: u8,
    what: &str,
) -> Result<()> {
    if xxh3_64_with_seed(&b[..T_CHECKSUM], seed) != rd64(b, T_CHECKSUM) {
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
    if b[T_CODEC] != 0 || rd16(b, T_RESERVED) != 0 {
        return Err(corrupt(format!(
            "{what} at {page_no}: codec or reserved non-zero"
        )));
    }
    Ok(())
}

fn all_zero(b: &[u8]) -> bool {
    b.iter().all(|&x| x == 0)
}

/// Parses and verifies the key page `b` at logical page `page_no` of the
/// table described by `meta` (`seed` is its object seed). Every rule of
/// §1.8 that one key page can check on its own is applied here.
pub(crate) fn parse_key_page(
    b: &[u8; PAGE_SIZE],
    page_no: u64,
    meta: &TableMeta,
    seed: u64,
) -> Result<KeyPage> {
    check_trailer(b, seed, meta.object_id, page_no, PAGE_TYPE_DATA, "key page")?;
    let at = |msg: &str| corrupt(format!("key page at {page_no}: {msg}"));

    // Header.
    if b[H_LAYOUT] != LAYOUT_GB2 {
        return Err(at("layout is not 0x02"));
    }
    if b[H_KIND] != KIND_KEY_PAGE {
        return Err(at("kind is not 0 (key page)"));
    }
    let flags = rd16(b, H_FLAGS);
    if flags & !FLAGS_KNOWN != 0 {
        return Err(at("unknown flag bits"));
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
    if b[H_ILEVEL] != 0 || rd32(b, H_AUX) != 0 {
        return Err(at("ilevel or aux non-zero on a key page"));
    }
    let kheap_len = usize::from(rd16(b, H_KHEAP_LEN));
    let vheap_len = usize::from(rd16(b, H_VHEAP_LEN));
    let run_pages = usize::from(rd16(b, H_RUN_PAGES));
    if run_pages > MAX_RUN_PAGES {
        return Err(at("run_pages above 64"));
    }
    let has_run = flags & FLAG_HAS_RUN != 0;
    let rend_off = usize::from(rd16(b, H_REND_OFF));
    let rhash_off = usize::from(rd16(b, H_RHASH_OFF));
    if has_run != (run_pages >= 1) || has_run != (rend_off != 0) || has_run != (rhash_off != 0) {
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

    // Section offsets: exactly the derived ones, inside the payload.
    let s = Sections::derive(n, seq_w, has_run, kheap_len, vheap_len, run_pages);
    if !s.fits() {
        return Err(at("sections pass 0xFE8"));
    }
    let header_offs = [
        (H_SEQ_OFF, s.seq_off, "seq_off"),
        (H_VEND_OFF, s.vend_off, "vend_off"),
        (H_KHEAP_OFF, s.kheap_off, "kheap_off"),
        (H_VHEAP_OFF, s.vheap_off, "vheap_off"),
        (H_REND_OFF, s.rend_off, "rend_off"),
        (H_RHASH_OFF, s.rhash_off, "rhash_off"),
    ];
    for (field, want, name) in header_offs {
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
    let prefix = &kheap[..cp];

    // prefix16.
    let p16 = cp.min(16);
    if b[H_PREFIX16..H_PREFIX16 + p16] != prefix[..p16]
        || !all_zero(&b[H_PREFIX16 + p16..H_PREFIX16 + 16])
    {
        return Err(at("prefix16 is not the first min(cp_len, 16) prefix bytes"));
    }

    // Entries.
    let limit_new = meta.cutoffs.inline_max();
    let limit_old = meta.cutoffs.old_inline_max();
    let mut entries: Vec<ParsedEntry> = Vec::with_capacity(n);
    let mut heads: Vec<[u8; 4]> = Vec::with_capacity(n);
    let mut kprev = cp;
    let mut vprev = 0usize;
    let mut rprev = 0u64;
    let mut delta_min = u64::MAX;
    let mut delta_max = 0u64;
    for i in 0..n {
        let go = GROUPS_OFF + GROUP_SIZE * (i / 16);
        let li = i % 16;
        let ctx = |msg: &str| at(&format!("entry {i}: {msg}"));

        let kb = b[go + G_KINDS + li];
        let kind = match kb & KINDS_CODE {
            0 => ValueKind::Inline,
            1 => ValueKind::Tombstone,
            3 => ValueKind::Large,
            4 => ValueKind::Run,
            c => return Err(ctx(&format!("kind code {c}"))),
        };
        let hc = usize::from((kb >> 3) & 0x07);
        if hc > 4 {
            return Err(ctx("head-count field above 4"));
        }
        if kb & KINDS_BIT6 != 0 {
            return Err(ctx("kinds bit 6 set"));
        }
        let same_key = kb & SAME_KEY != 0;
        let valid = 4 - hc;

        // Key: prefix, valid head bytes, suffix.
        let mut stored = [0u8; 4];
        stored.copy_from_slice(&b[go + 4 * li..go + 4 * li + 4]);
        let hb = head_key_bytes(stored);
        if !all_zero(&hb[valid..]) {
            return Err(ctx("head bytes past the valid count are not zero"));
        }
        let kend = usize::from(rd16(b, go + G_KEND + 2 * li));
        if kend < kprev || kend > kheap_len {
            return Err(ctx("kend decreases or passes the key heap"));
        }
        if valid < 4 && kend != kprev {
            return Err(ctx("a key with fewer than 4 head bytes has a suffix"));
        }
        let key_len = cp + valid + (kend - kprev);
        if key_len > MAX_KEY_LEN {
            return Err(ctx("key above 1,024 bytes"));
        }
        let mut key = Vec::with_capacity(key_len);
        key.extend_from_slice(prefix);
        key.extend_from_slice(&hb[..valid]);
        key.extend_from_slice(&kheap[kprev..kend]);
        kprev = kend;
        if b[go + G_TAGS + li] != tag(key_hash(&key)) {
            return Err(ctx("tag does not match the key"));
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
            return Err(ctx("seq delta above seq_max - seq_base"));
        }
        delta_min = delta_min.min(delta);
        delta_max = delta_max.max(delta);
        let seq = seq_base + delta;

        // Order and SAME_KEY.
        match entries.last() {
            None => {
                if same_key != (flags & FLAG_CONT_PREV != 0) {
                    return Err(ctx("SAME_KEY on entry 0 disagrees with CONT_PREV"));
                }
            }
            Some(prev) => {
                let ord = prev.key.as_slice().cmp(&key);
                let ok = match ord {
                    Ordering::Less => !same_key,
                    Ordering::Equal => same_key && seq < prev.seq,
                    Ordering::Greater => false,
                };
                if !ok {
                    return Err(ctx("out of internal order, or SAME_KEY wrong"));
                }
            }
        }

        // Value-heap slot.
        let vend = usize::from(rd16(b, s.vend_off + 2 * i));
        if vend < vprev || vend > vheap_len {
            return Err(ctx("vend decreases or passes the value heap"));
        }
        let vlen = vend - vprev;
        // Run bytes.
        let (rstart, rend) = if has_run {
            let r = u64::from(rd32(b, s.rend_off + 4 * i));
            let step = r.checked_sub(rprev).ok_or_else(|| ctx("rend decreases"))?;
            let ok = match kind {
                ValueKind::Run => (1..=RUN_VALUE_MAX as u64).contains(&step),
                _ => step == 0,
            };
            if !ok {
                return Err(ctx("rend step does not fit the kind"));
            }
            if r > MAX_RUN_BYTES as u64 {
                return Err(ctx("rend passes 262,144"));
            }
            let start = rprev;
            rprev = r;
            (start as u32, r as u32)
        } else {
            (0, 0)
        };

        // Kinds agree with lengths under (C, O).
        let limit = if same_key { limit_old } else { limit_new };
        let mut large = None;
        match kind {
            ValueKind::Inline => {
                if vlen > INLINE_LIMIT || (vlen > 0 && vlen > limit) {
                    return Err(ctx("inline value longer than the cutoff"));
                }
            }
            ValueKind::Tombstone => {
                if vlen != 0 {
                    return Err(ctx("a tombstone with a value-heap slot"));
                }
            }
            ValueKind::Run => {
                if vlen != 0 {
                    return Err(ctx("a RunValue with a value-heap slot"));
                }
                if (rend - rstart) as usize <= limit {
                    return Err(ctx("a RunValue short enough to be inline"));
                }
            }
            ValueKind::Large => {
                if vlen != LARGE_REF_LEN {
                    return Err(ctx("a large slot that is not 16 bytes"));
                }
                let r = &b[s.vheap_off + vprev..s.vheap_off + vend];
                let first_page = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
                let len = u32::from_le_bytes([r[4], r[5], r[6], r[7]]);
                let mut c = [0u8; 8];
                c.copy_from_slice(&r[8..16]);
                let lr = LargeRef {
                    first_page,
                    len,
                    check: u64::from_le_bytes(c),
                };
                let len = len as usize;
                if len <= RUN_VALUE_MAX || len > LARGE_VALUE_MAX {
                    return Err(ctx("large len outside 65,537..=67,108,864"));
                }
                if u64::from(first_page) + lr.pages() > u64::from(meta.large_pages) {
                    return Err(ctx("large extent passes the large region"));
                }
                large = Some(lr);
            }
        }
        vprev = vend;

        heads.push(stored);
        entries.push(ParsedEntry {
            key,
            seq,
            kind,
            same_key,
            vstart: vend - vlen,
            vend,
            rstart,
            rend,
            large,
        });
    }
    if kprev != kheap_len {
        return Err(at("key suffixes do not fill the key heap"));
    }
    if vprev != vheap_len {
        return Err(at("value slots do not fill the value heap"));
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
    let want_flags = [
        (FLAG_UNIQUE_KEYS, unique, "UNIQUE_KEYS"),
        (FLAG_ALL_PLAIN, plain, "ALL_PLAIN"),
        (
            FLAG_HAS_TOMBSTONE,
            any(ValueKind::Tombstone),
            "HAS_TOMBSTONE",
        ),
        (FLAG_HAS_LARGE, any(ValueKind::Large), "HAS_LARGE"),
        (FLAG_HAS_RUN, any(ValueKind::Run), "HAS_RUN"),
    ];
    for (bit, want, name) in want_flags {
        if (flags & bit != 0) != want {
            return Err(at(&format!("{name} disagrees with the entries")));
        }
    }

    // The run: its length and the page count, then rhash.
    let run_len = rprev;
    if run_len.div_ceil(PAGE_SIZE as u64) != run_pages as u64 {
        return Err(at("run_pages is not ceil(rend[n-1] / 4096)"));
    }
    let rhash = (0..run_pages)
        .map(|j| rd64(b, s.rhash_off + 8 * j))
        .collect();

    Ok(KeyPage {
        flags,
        run_pages: run_pages as u32,
        vheap_off: s.vheap_off,
        run_len: run_len as u32,
        rhash,
        entries,
    })
}

/// A reader over one table's pages.
///
/// Every page or meta that breaks a rule of design 04 §1.8 (or the design 03
/// §1.6 rules it extends) yields `Error::Corruption`, never a panic, and no
/// allocation or read is sized from an unchecked field.
#[derive(Debug)]
pub struct Reader<'a> {
    pages: &'a [Page],
    meta: TableMeta,
    seed: u64,
    /// Logical pages of the key pages, in order.
    key_pages: Vec<u32>,
    /// `is_key[p]` for every page of the group region.
    is_key: Vec<bool>,
}

/// Checks the footer rules of §1.8 that `meta` carries, and that `pages`
/// holds exactly the group and large regions.
fn check_meta(pages: &[Page], meta: &TableMeta) -> Result<()> {
    let kp = u64::from(meta.key_pages);
    let gp = u64::from(meta.group_pages);
    let lp = u64::from(meta.large_pages);
    if kp == 0 || kp > gp || gp > 65 * kp {
        return Err(corrupt(
            "meta: not 1 <= key_pages <= group_pages <= 65 x key_pages",
        ));
    }
    if pages.len() as u64 != gp + lp {
        return Err(corrupt(format!(
            "meta: {} pages, but group_pages + large_pages = {}",
            pages.len(),
            gp + lp
        )));
    }
    // Cutoffs are valid by construction (`Cutoffs::new`); recheck anyway.
    Cutoffs::new(meta.cutoffs.inline_max(), meta.cutoffs.old_inline_max())
        .map_err(|_| corrupt("meta: invalid cutoffs"))?;
    Ok(())
}

impl<'a> Reader<'a> {
    /// Checks `meta` (the footer rules of §1.8 that it carries) and that
    /// `pages.len() = group_pages + large_pages`, then walks the key pages
    /// from logical page 0 (next key page `p + 1 + run_pages`), verifying
    /// each key page's trailer and structure, so that the class of every
    /// page of the group region is known: key page or run page. The walk
    /// must visit exactly `key_pages` key pages and end at `group_pages`.
    pub fn open(pages: &'a [Page], meta: TableMeta) -> Result<Reader<'a>> {
        check_meta(pages, &meta)?;
        let seed = object_seed(meta.object_id, meta.nonce);
        let group_pages = u64::from(meta.group_pages);
        let mut key_pages = Vec::new();
        let mut is_key = vec![false; meta.group_pages as usize];
        let mut prev_last: Option<(Vec<u8>, Seq, bool)> = None;
        let mut p = 0u64;
        while p < group_pages {
            if key_pages.len() as u64 == u64::from(meta.key_pages) {
                return Err(corrupt("the walk finds more key pages than key_pages"));
            }
            let kp = parse_key_page(pages[p as usize].bytes(), p, &meta, seed)?;
            if p + u64::from(kp.run_pages) >= group_pages {
                return Err(corrupt(format!(
                    "key page at {p}: its run passes group_pages"
                )));
            }
            check_continuity(prev_last.as_ref(), &kp, p)?;
            let last = &kp.entries[kp.entries.len() - 1];
            prev_last = Some((last.key.clone(), last.seq, kp.cont_next()));
            key_pages.push(p as u32);
            is_key[p as usize] = true;
            p += 1 + u64::from(kp.run_pages);
        }
        if key_pages.len() as u64 != u64::from(meta.key_pages) {
            return Err(corrupt("the walk finds fewer key pages than key_pages"));
        }
        if let Some((_, _, true)) = prev_last {
            return Err(corrupt("the last key page has CONT_NEXT"));
        }
        Ok(Reader {
            pages,
            meta,
            seed,
            key_pages,
            is_key,
        })
    }

    /// Logical pages of the key pages, in order.
    pub fn key_page_numbers(&self) -> Vec<u32> {
        self.key_pages.clone()
    }

    fn is_key_page(&self, p: u32) -> bool {
        self.is_key.get(p as usize).copied().unwrap_or(false)
    }

    /// Parses the key page at `p` (which `open` found to be one) and
    /// resolves its group.
    fn load(&self, p: u32) -> Result<(KeyPage, Group)> {
        if !self.is_key_page(p) {
            return Err(corrupt(format!("page {p} is not a key page")));
        }
        let kp = parse_key_page(
            self.pages[p as usize].bytes(),
            u64::from(p),
            &self.meta,
            self.seed,
        )?;
        let run = self.read_run(p, &kp)?;
        let vheap = &self.pages[p as usize].bytes()[kp.vheap_off..];
        let mut entries = Vec::with_capacity(kp.entries.len());
        for e in &kp.entries {
            let value = match e.kind {
                ValueKind::Inline => vheap[e.vstart..e.vend].to_vec(),
                ValueKind::Tombstone => Vec::new(),
                ValueKind::Run => run[e.rstart as usize..e.rend as usize].to_vec(),
                ValueKind::Large => match e.large {
                    Some(r) => self.read_large(&r)?,
                    None => return Err(corrupt("large entry without a reference")),
                },
            };
            entries.push(GroupEntry {
                key: e.key.clone(),
                seq: e.seq,
                kind: e.kind,
                value,
            });
        }
        let g = Group {
            page: p,
            run_pages: kp.run_pages,
            entries,
        };
        Ok((kp, g))
    }

    /// The run of the group at `p`: each run page checked against `rhash`,
    /// the last one's padding checked zero. At most 64 pages (`kp` passed
    /// §1.8, and `open` checked the run lies inside the group region).
    fn read_run(&self, p: u32, kp: &KeyPage) -> Result<Vec<u8>> {
        let mut run = Vec::with_capacity(kp.run_pages as usize * PAGE_SIZE);
        for (j, &want) in kp.rhash.iter().enumerate() {
            let q = p as usize + 1 + j;
            let page = self
                .pages
                .get(q)
                .filter(|_| (q as u64) < u64::from(self.meta.group_pages))
                .ok_or_else(|| corrupt(format!("group at {p}: run passes group_pages")))?;
            if xxh3_64_with_seed(page.bytes(), SEED_FILE) != want {
                return Err(corrupt(format!(
                    "group at {p}: run page {j} does not match rhash"
                )));
            }
            run.extend_from_slice(page.bytes());
        }
        let len = kp.run_len as usize;
        if !all_zero(&run[len..]) {
            return Err(corrupt(format!(
                "group at {p}: the last run page is not zero past the run"
            )));
        }
        run.truncate(len);
        Ok(run)
    }

    /// Reads and verifies one large extent (§1.5): directory pages under
    /// the object seed, the reference's `check`, each padded segment against
    /// its directory entry, and zero padding.
    fn read_large(&self, r: &LargeRef) -> Result<Vec<u8>> {
        let segments = r.segments() as usize;
        let start = u64::from(self.meta.group_pages) + u64::from(r.first_page);
        // The parser checked first_page + pages <= large_pages, and `open`
        // that the table holds the large region: every page below is there.
        let mut dir = Vec::with_capacity(segments);
        for d in 0..r.dir_pages() {
            let no = start + d;
            let b = self.pages[no as usize].bytes();
            check_trailer(
                b,
                self.seed,
                self.meta.object_id,
                no,
                PAGE_TYPE_LARGE_DIR,
                "large directory",
            )?;
            let count = (segments - DIR_ENTRIES * d as usize).min(DIR_ENTRIES);
            for j in 0..count {
                dir.push(rd64(b, 8 * j));
            }
            if !all_zero(&b[8 * count..PAYLOAD_END]) {
                return Err(corrupt(format!(
                    "large directory at {no}: payload past its entries is not zero"
                )));
            }
        }
        let bytes: Vec<u8> = dir.iter().flat_map(|h| h.to_le_bytes()).collect();
        if xxh3_64_with_seed(&bytes, SEED_FILE) != r.check {
            return Err(corrupt(
                "large reference: check does not match the directory",
            ));
        }
        let len = r.len as usize;
        let mut value = Vec::with_capacity(len);
        let mut page = start + r.dir_pages();
        let mut padded = Vec::with_capacity(SEGMENT_SIZE);
        for (j, &want) in dir.iter().enumerate() {
            let seg_len = (len - SEGMENT_SIZE * j).min(SEGMENT_SIZE);
            let np = seg_len.div_ceil(PAGE_SIZE);
            padded.clear();
            for _ in 0..np {
                padded.extend_from_slice(self.pages[page as usize].bytes());
                page += 1;
            }
            if xxh3_64_with_seed(&padded, SEED_FILE) != want {
                return Err(corrupt(format!(
                    "large segment {j}: does not match its directory entry"
                )));
            }
            if !all_zero(&padded[seg_len..]) {
                return Err(corrupt(format!("large segment {j}: padding not zero")));
            }
            value.extend_from_slice(&padded[..seg_len]);
        }
        Ok(value)
    }

    /// The key page at logical page `p`, verified, without reading its run
    /// or large values: its `run_pages` and its entries.
    pub fn key_page_info(&self, p: u32) -> Result<(u32, Vec<EntryInfo>)> {
        if !self.is_key_page(p) {
            return Err(corrupt(format!("page {p} is not a key page")));
        }
        let kp = parse_key_page(
            self.pages[p as usize].bytes(),
            u64::from(p),
            &self.meta,
            self.seed,
        )?;
        let entries = kp
            .entries
            .into_iter()
            .map(|e| EntryInfo {
                key: e.key,
                seq: e.seq,
                kind: e.kind,
                same_key: e.same_key,
                rstart: e.rstart,
                rend: e.rend,
            })
            .collect();
        Ok((kp.run_pages, entries))
    }

    /// The group whose key page is logical page `p`. The key page is
    /// verified (trailer, §1.8 rules under the table's `(C, O)`); each run
    /// page is checked against `rhash` and the last one's zero padding; large
    /// values are read and verified. `Corruption` when `p` is not a key page
    /// (a run page is never parsed).
    pub fn group(&self, p: u32) -> Result<Group> {
        self.load(p).map(|(_, g)| g)
    }

    /// [`Reader::group_at`] that also returns the parsed key page.
    fn load_at(&self, r: &GroupRef) -> Result<(KeyPage, Group)> {
        let (kp, g) = self.load(r.page)?;
        if kp.run_pages != u32::from(r.run) {
            return Err(corrupt(format!(
                "key page at {}: run_pages {} disagrees with the ref's run {}",
                r.page, kp.run_pages, r.run
            )));
        }
        if kp.front() != u64::from(r.front) {
            return Err(corrupt(format!(
                "key page at {}: front {} disagrees with the ref's front {}",
                r.page,
                kp.front(),
                r.front
            )));
        }
        let last = &kp.entries[kp.entries.len() - 1];
        if last.key != r.last_key || last.seq != r.last_seq {
            return Err(corrupt(format!(
                "key page at {}: last entry disagrees with the ref",
                r.page
            )));
        }
        Ok((kp, g))
    }

    /// As [`Reader::group`] for `r.page`, coming through an index or fence
    /// entry: also `Corruption` when the header's `run_pages` differs from
    /// `r.run` or `ceil(vheap_off / 64)` differs from `r.front` (§1.8,
    /// "Group position").
    pub fn group_at(&self, r: &GroupRef) -> Result<Group> {
        self.load_at(r).map(|(_, g)| g)
    }

    /// Every entry of the table in internal order, every value resolved and
    /// verified. Also checks `CONT_PREV` clear on key page 0 and `CONT_NEXT`
    /// clear on the last key page.
    pub fn scan(&self) -> Result<Vec<GroupEntry>> {
        let mut out = Vec::new();
        let mut prev_last: Option<(Vec<u8>, Seq, bool)> = None;
        for &p in &self.key_pages {
            let (kp, g) = self.load(p)?;
            check_continuity(prev_last.as_ref(), &kp, u64::from(p))?;
            let last = &kp.entries[kp.entries.len() - 1];
            prev_last = Some((last.key.clone(), last.seq, kp.cont_next()));
            out.extend(g.entries);
        }
        if let Some((_, _, true)) = prev_last {
            return Err(corrupt("the last key page has CONT_NEXT"));
        }
        Ok(out)
    }

    /// The newest version of `key` with `seq ≤ snapshot`, tombstones
    /// included, found through `fence` (one [`GroupRef`] per key page) and
    /// following `CONT_NEXT` to the key page at `p + 1 + run_pages`.
    pub fn get(&self, fence: &[GroupRef], key: &[u8], snapshot: Seq) -> Result<Option<GroupEntry>> {
        // The first key page whose last user key is at or after `key`: the
        // page where the key's versions start, if it is stored.
        let mut k = fence.partition_point(|f| f.last_key.as_slice() < key);
        loop {
            let Some(r) = fence.get(k) else {
                return Ok(None);
            };
            let (kp, g) = self.load_at(r)?;
            for e in g.entries {
                match e.key.as_slice().cmp(key) {
                    Ordering::Less => {}
                    Ordering::Equal if e.seq <= snapshot => return Ok(Some(e)),
                    Ordering::Equal => {}
                    Ordering::Greater => return Ok(None),
                }
            }
            // Every entry so far is at or before the key; continue only when
            // the key's versions go on to the next key page.
            let last = &kp.entries[kp.entries.len() - 1];
            if last.key != key || !kp.cont_next() {
                return Ok(None);
            }
            let next = u64::from(r.page) + 1 + u64::from(kp.run_pages);
            k += 1;
            match fence.get(k) {
                Some(nr) if u64::from(nr.page) == next => {}
                _ => {
                    return Err(corrupt(format!(
                        "key page at {}: CONT_NEXT, but the fence's next entry is not at {next}",
                        r.page
                    )));
                }
            }
        }
    }
}

/// The rules between consecutive key pages: `CONT_PREV` clear on the first,
/// `CONT_NEXT` of one page equal to `CONT_PREV` of the next, and entries in
/// internal order across the boundary.
fn check_continuity(prev: Option<&(Vec<u8>, Seq, bool)>, kp: &KeyPage, p: u64) -> Result<()> {
    let first = &kp.entries[0];
    match prev {
        None => {
            if kp.cont_prev() {
                return Err(corrupt(format!("key page at {p}: CONT_PREV on key page 0")));
            }
        }
        Some((lk, ls, cont_next)) => {
            if *cont_next != kp.cont_prev() {
                return Err(corrupt(format!(
                    "key page at {p}: CONT_PREV disagrees with the previous CONT_NEXT"
                )));
            }
            let ok = match lk.as_slice().cmp(&first.key) {
                Ordering::Less => !kp.cont_prev(),
                Ordering::Equal => kp.cont_prev() && first.seq < *ls,
                Ordering::Greater => false,
            };
            if !ok {
                return Err(corrupt(format!(
                    "key page at {p}: out of internal order with the previous key page"
                )));
            }
        }
    }
    Ok(())
}
