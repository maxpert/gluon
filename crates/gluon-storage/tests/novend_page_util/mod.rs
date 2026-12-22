//! Slice 060 §4.4: the cases of `tests/novend_page.rs`, shared with the
//! `NoVendIgnoresHeap` canary of `tests/seq0_canary.rs`. See
//! `novend_page.rs` for the rule. A test file that uses this module also
//! declares `mod g1_util; mod g2_util; mod g3a_util;`.

#![allow(dead_code)]

/// Slice FMT-A: which of the two refusals a sealed page gets.
#[path = "../fmta_util/mod.rs"]
pub mod fmta_util;

use crate::g2_util::{probes, validate_key_page};
use crate::g3a_util::*;

const C0: (usize, usize) = (0, 0);

fn c0() -> BuilderConfig {
    cfg(C0.0, C0.1, 75, 128, 2)
}

fn lean0() -> BuilderConfig {
    lean(c0())
}

// ───────────────────────────── models ─────────────────────────────

/// `n` keys `nv/0000`.. with consecutive seqs from `seq0`, each value
/// from `len(i)` (`None` a tombstone).
fn model(n: usize, seq0: u64, len: impl Fn(usize) -> Option<usize>) -> Model {
    let mut m = Model::default();
    let mut rng = SimRng::new(0x060 ^ n as u64);
    for i in 0..n {
        let k = format!("nv/{i:04}/key");
        match len(i) {
            None => m.put(k.as_bytes(), seq0 + i as u64, Kind::Tombstone, &[]),
            Some(l) => m.put(
                k.as_bytes(),
                seq0 + i as u64,
                Kind::Value,
                &value_bytes(&mut rng, l),
            ),
        }
    }
    m
}

/// Runs of 10 to 300 bytes at `C` = 0.
fn runs(n: usize, seq0: u64) -> Model {
    model(n, seq0, |i| Some(10 + (i * 37) % 291))
}

/// Tombstones and empty inline values only (no heap bytes, no run).
fn no_bytes(n: usize, seq0: u64) -> Model {
    model(n, seq0, |i| if i % 3 == 0 { None } else { Some(0) })
}

/// Runs, tombstones and empty values mixed.
fn mixed(n: usize, seq0: u64) -> Model {
    model(n, seq0, |i| match i % 4 {
        0 => None,
        1 => Some(0),
        _ => Some(20 + i % 200),
    })
}

/// The first key page of `m`'s oracle region under `c`, with its context.
fn oracle_page(m: &Model, c: &BuilderConfig) -> (PageBuf, TableContext) {
    let r = oracle_region(m, c, ID);
    let ctx = TableContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        cutoffs: cut(c.inline_max, c.old_inline_max),
        group_pages: r.group_pages,
        large_pages: r.large_pages,
        ilv: false,
        codec: gluon_storage::page::CodecContext::NONE,
    };
    (r.pages[0], ctx)
}

// ───────────────────────────── judging ─────────────────────────────

/// Every parser's verdict on `page`: `parse_key_page`, and at every level
/// `validate_key_page` and `KeyPageView::parse_with_kernels`. They must
/// agree; a rejection must be `Corruption` (for a newer build's page
/// `UnsupportedVersion`, slice FMT-A); a panic fails. Returns whether
/// the page is accepted.
fn judge(page: &PageBuf, page_no: u32, ctx: &TableContext, what: &str) -> bool {
    let mut verdicts: Vec<(String, Result<(), Error>)> = Vec::new();
    let r = no_panic(|| parse_key_page(page, page_no, ctx).map(|_| ()))
        .unwrap_or_else(|p| panic!("{what}: parse_key_page panicked: {p}"));
    verdicts.push(("parse_key_page".into(), r));
    for k in levels() {
        let lv = k.level();
        let r = no_panic(|| validate_key_page(page, page_no, ctx, k))
            .unwrap_or_else(|p| panic!("{what}: validate_key_page at {lv} panicked: {p}"));
        verdicts.push((format!("validate_key_page at {lv}"), r));
        let r = no_panic(|| KeyPageView::parse_with_kernels(page, page_no, ctx, k).map(|_| ()))
            .unwrap_or_else(|p| panic!("{what}: KeyPageView at {lv} panicked: {p}"));
        verdicts.push((format!("KeyPageView at {lv}"), r));
    }
    let newer = fmta_util::newer_page(page, page_no, ctx.object_id, ctx.seed, 1);
    for (who, r) in &verdicts {
        if let Err(e) = r {
            fmta_util::check_refusal(e, newer, &format!("{what}: {who}"));
        }
    }
    let ok0 = verdicts[0].1.is_ok();
    for (who, r) in &verdicts {
        assert_eq!(
            r.is_ok(),
            ok0,
            "{what}: {who} ({r:?}) disagrees with parse_key_page ({:?})",
            verdicts[0].1
        );
    }
    ok0
}

#[track_caller]
fn accept(page: &PageBuf, ctx: &TableContext, what: &str) {
    assert!(
        judge(page, 0, ctx, what),
        "{what}: rejected (a valid page): {:?}",
        parse_key_page(page, 0, ctx).err()
    );
}

#[track_caller]
fn reject(page: &PageBuf, ctx: &TableContext, what: &str) {
    assert!(!judge(page, 0, ctx, what), "{what}: accepted");
}

/// `page` with `f` applied and its checksum recomputed.
fn broken(page: &PageBuf, f: impl FnOnce(&mut PageBuf)) -> PageBuf {
    let mut b = *page;
    f(&mut b);
    reseal_id(&mut b);
    b
}

fn set_flags(b: &mut PageBuf, f: impl FnOnce(u16) -> u16) {
    let v = f(le16(b, 0x02));
    put16(b, 0x02, v);
}

// ───────────────────────────── layout ─────────────────────────────

/// Checks the `NO_VEND` layout of every key page of a built region: the
/// flag exactly when `vheap_len` is 0, `vend_off` 0 then, the column
/// present otherwise, and the key heap (or `rend`) right after the seq
/// column (or the groups) rounded up to 8.
fn check_lean_headers(r: &GroupRegion, ctx: &str) {
    for p in key_page_numbers(&r.pages, r.group_pages) {
        let b = &r.pages[p as usize];
        let h = hdr(b);
        let groups_end = 0x80 + 128 * h.n.div_ceil(16);
        let seq_end = if h.seq_w == 0 {
            groups_end
        } else {
            groups_end + h.n * h.seq_w
        };
        if h.vheap_len == 0 {
            assert_ne!(
                h.flags & NO_VEND,
                0,
                "{ctx}: page {p}: vheap_len 0 without NO_VEND"
            );
            assert_eq!(h.vend_off, 0, "{ctx}: page {p}: NO_VEND with vend_off");
            let next = if h.rend_off != 0 {
                h.rend_off
            } else {
                h.kheap_off
            };
            assert_eq!(
                next,
                align8(seq_end),
                "{ctx}: page {p}: the section after the seq column"
            );
        } else {
            assert_eq!(
                h.flags & NO_VEND,
                0,
                "{ctx}: page {p}: NO_VEND with a value heap"
            );
            assert_eq!(h.vend_off, align8(seq_end), "{ctx}: page {p}: vend_off");
        }
    }
}

/// The builder with `lean_pages` writes the oracle's bytes (`NO_VEND`
/// pages, no column), for pages of runs, tombstones and empty inline
/// values, at `seq_w` 0 and above, with and without `rend`.
pub fn lean_builder_writes_no_vend_pages() {
    for (name, m) in [
        ("runs, seq_w 1", runs(40, 100)),
        ("runs, seq_w 0", runs(1, 100)),
        ("tombstones and empty values", no_bytes(50, 1 << 20)),
        ("mixed", mixed(300, 7)),
        ("one empty value", model(1, 9, |_| Some(0))),
    ] {
        let c = lean0();
        let r = build(&m, &c, name);
        assert_region_eq(&r, &oracle_region(&m, &c, ID), name);
        check_lean_headers(&r, name);
        let back = read_scan(&r.pages, meta_of(&r, &c, ID))
            .unwrap_or_else(|e| panic!("{name}: read back: {e}"));
        assert_eq!(back.len(), m.len(), "{name}: entries");
    }
}

/// A page with one large reference or one non-empty inline value keeps
/// its column (no `NO_VEND`), with `lean_pages` set.
pub fn lean_builder_keeps_vend_for_heap_bytes() {
    let large = model(20, 50, |i| Some(if i == 7 { 70_000 } else { 40 }));
    let inline = model(20, 50, |i| Some(if i == 3 { 100 } else { 0 }));
    for (name, m, c) in [
        ("one large value, C = 0", large, lean0()),
        (
            "one non-empty inline value, C = 512",
            inline,
            lean(cfg(512, 0, 75, 128, 2)),
        ),
    ] {
        let r = build(&m, &c, name);
        assert_region_eq(&r, &oracle_region(&m, &c, ID), name);
        let h = hdr(&r.pages[0]);
        assert!(h.vheap_len > 0, "test bug: {name}: empty heap");
        assert_eq!(h.flags & NO_VEND, 0, "{name}: NO_VEND with a value heap");
        assert_ne!(h.vend_off, 0, "{name}: no vend column");
    }
}

/// With `lean_pages` clear the builder writes today's bytes: no page has
/// `NO_VEND`, even with an empty heap (green at the red commit: a guard).
pub fn lean_off_builder_keeps_the_column() {
    for (name, m) in [("runs", runs(40, 100)), ("no bytes", no_bytes(50, 1))] {
        let r = build(&m, &c0(), name);
        assert_region_eq(&r, &oracle_region(&m, &c0(), ID), name);
        for p in key_page_numbers(&r.pages, r.group_pages) {
            let h = hdr(&r.pages[p as usize]);
            assert_eq!(
                h.flags & NO_VEND,
                0,
                "{name}: page {p}: NO_VEND with lean off"
            );
            assert_ne!(h.vend_off, 0, "{name}: page {p}: no column with lean off");
        }
    }
}

/// The close-rule partition (rule 1 and the fill share use the no-column
/// derivation, with the entry added) equals the spec oracle's, over random
/// models of every shape at `C` = 0 with `lean_pages`, and the lean pages
/// hold at least as many entries as the pages without the option.
pub fn lean_partition_equals_the_oracle() {
    for seed in seeds(9) {
        let shape = SHAPES[(seed % 3) as usize];
        let large = seed % 4 == 3;
        let m = random_model(seed, shape, 400, 0, 0, large);
        let c = lean0();
        let ctx = format!("seed {seed} ({shape:?}, large {large})");
        let want = oracle_region(&m, &c, ID);
        let r = build(&m, &c, &ctx);
        assert_region_eq(&r, &want, &ctx);
        check_lean_headers(&r, &ctx);
        check_against_model(&m, &c, &r, &ctx, &mut SimRng::new(seed));
        let off = oracle_region(&m, &c0(), ID);
        assert!(
            want.key_pages <= off.key_pages,
            "{ctx}: lean pages ({}) more than without the option ({})",
            want.key_pages,
            off.key_pages
        );
    }
}

/// A page's first large value costs its 16 bytes plus the whole `vend`
/// column: an entry that fits a `NO_VEND` page as a run may not fit as a
/// large reference. The oracle and the builder agree on that close.
pub fn first_large_value_costs_the_column() {
    // Fill a lean page of runs nearly to rule 1, then add one large value.
    let mut m = Model::default();
    let mut rng = SimRng::new(60);
    for i in 0..200usize {
        let k = format!("cl/{i:04}/{}", "k".repeat(i % 7));
        m.put(
            k.as_bytes(),
            10 + i as u64,
            Kind::Value,
            &value_bytes(&mut rng, 60),
        );
    }
    m.put(
        b"cl/zzzz",
        5_000,
        Kind::Value,
        &value_bytes(&mut rng, 70_000),
    );
    let c = lean0();
    let want = oracle_region(&m, &c, ID);
    let r = build(&m, &c, "first large");
    assert_region_eq(&r, &want, "first large");
}

// ───────────────────────────── hostile ─────────────────────────────

/// `NO_VEND` with `vheap_len` > 0 (the `NoVendIgnoresHeap` case).
pub fn hostile_no_vend_with_a_value_heap() {
    let (p, ctx) = oracle_page(&runs(30, 100), &lean0());
    assert_ne!(hdr(&p).flags & NO_VEND, 0, "test bug: not a NO_VEND page");
    accept(&p, &ctx, "control: a NO_VEND page of runs");
    for len in [1u16, 8, 16] {
        let b = broken(&p, |b| put16(b, 0x14, len));
        reject(&b, &ctx, &format!("NO_VEND with vheap_len {len}"));
    }
    // The column-present page of a large reference, with NO_VEND set.
    let m = model(10, 50, |i| Some(if i == 4 { 70_000 } else { 40 }));
    let (q, qctx) = oracle_page(&m, &lean0());
    assert!(hdr(&q).vheap_len > 0, "test bug");
    accept(&q, &qctx, "control: a lean page with a large reference");
    let b = broken(&q, |b| set_flags(b, |f| f | NO_VEND));
    reject(&b, &qctx, "NO_VEND on a page with a large reference");
}

/// `NO_VEND` with `vend_off` ≠ 0.
pub fn hostile_no_vend_with_vend_off() {
    for (name, m) in [("runs", runs(30, 100)), ("no bytes", no_bytes(30, 100))] {
        let (p, ctx) = oracle_page(&m, &lean0());
        accept(&p, &ctx, &format!("control: {name}"));
        let h = hdr(&p);
        let groups_end = 0x80 + 128 * h.n.div_ceil(16);
        let at = align8(groups_end + h.n * h.seq_w);
        for v in [at as u16, 8, 0x80, 0xFFFF] {
            let b = broken(&p, |b| put16(b, 0x0C, v));
            reject(&b, &ctx, &format!("{name}: NO_VEND with vend_off {v:#x}"));
        }
    }
}

/// `NO_VEND` with the section offsets of the column-present layout.
pub fn hostile_no_vend_with_the_column_layout() {
    for (name, m) in [
        ("runs", runs(30, 100)),
        ("no bytes", no_bytes(30, 100)),
        ("mixed", mixed(60, 1)),
    ] {
        let (lean_p, ctx) = oracle_page(&m, &lean0());
        accept(&lean_p, &ctx, &format!("control: {name}"));
        let (old, octx) = oracle_page(&m, &c0());
        assert_eq!(ctx, octx, "test bug: the two layouts' contexts");
        accept(&old, &ctx, &format!("control: {name}, column present"));
        // The flag set on the column-present page.
        let b = broken(&old, |b| set_flags(b, |f| f | NO_VEND));
        reject(&b, &ctx, &format!("{name}: NO_VEND over the column layout"));
        // And with vend_off cleared too: the offsets after it still those
        // of the column layout.
        let b = broken(&old, |b| {
            set_flags(b, |f| f | NO_VEND);
            put16(b, 0x0C, 0);
        });
        reject(
            &b,
            &ctx,
            &format!("{name}: NO_VEND, vend_off 0, column-layout offsets"),
        );
    }
}

/// `NO_VEND` with a large kind: every `vend` is 0, so the 16-byte slot
/// rule fails.
pub fn hostile_no_vend_with_a_large_kind() {
    let (p, ctx) = oracle_page(&no_bytes(20, 100), &lean0());
    accept(&p, &ctx, "control");
    let es = parse_key_page_lenient(&p);
    let i = es
        .iter()
        .position(|&code| code == 0)
        .expect("an empty inline value");
    let b = broken(&p, |b| {
        let at = kinds_at(i);
        b[at] = (b[at] & !0x07) | 3;
        set_flags(b, |f| (f | HAS_LARGE) & !ALL_PLAIN);
    });
    reject(&b, &ctx, "NO_VEND with a LargeValue entry");
}

/// The kinds codes of a page's entries, read from the bytes.
fn parse_key_page_lenient(p: &PageBuf) -> Vec<u8> {
    (0..hdr(p).n).map(|i| p[kinds_at(i)] & 0x07).collect()
}

/// Bit 7 (design 06's `FLAG_REGION`, unknown until VR1) and bit 9 set, on
/// a `NO_VEND` page and on a column-present page.
pub fn hostile_unknown_flag_bits() {
    let m = runs(30, 100);
    let (lean_p, ctx) = oracle_page(&m, &lean0());
    accept(&lean_p, &ctx, "control: NO_VEND");
    let (old, _) = oracle_page(&m, &c0());
    accept(&old, &ctx, "control: column present");
    for (name, base) in [("NO_VEND page", lean_p), ("column page", old)] {
        for bit in [7u16, 9, 10, 15] {
            let b = broken(&base, |b| set_flags(b, |f| f | (1 << bit)));
            reject(&b, &ctx, &format!("{name}: flag bit {bit}"));
        }
    }
}

/// A non-zero byte in the gap the missing column leaves: between the end
/// of the seq column and the next multiple of 8 (where the column-present
/// layout puts `vend`).
pub fn hostile_byte_in_the_gap_after_the_seq_column() {
    // n = 3, seq span 2: seq_w 1, the seq column at 0x100..0x103, the next
    // section at 0x108.
    for (name, m) in [
        ("runs", runs(3, 100)),
        ("tombstones and empty values", no_bytes(3, 100)),
    ] {
        let (p, ctx) = oracle_page(&m, &lean0());
        let h = hdr(&p);
        assert_eq!((h.n, h.seq_w), (3, 1), "test bug: {name}: the page shape");
        accept(&p, &ctx, &format!("control: {name}"));
        for at in 0x103..0x108usize {
            let b = broken(&p, |b| b[at] = 0x01);
            reject(&b, &ctx, &format!("{name}: byte {at:#x} in the gap"));
        }
    }
}

// ───────────────────────────── index pages ─────────────────────────────

/// A table whose index has at least two levels, built by the reference
/// writer with `lean_pages` (its index pages are written without
/// `NO_VEND`).
fn deep_lean_table() -> RefTable {
    let t = ref_table(
        &crate::g3a_util::inputs::keyonly_input(),
        &topts(lean0()),
        ID,
        1,
    );
    assert!(
        t.levels.len() >= 2,
        "test bug: {} index levels",
        t.levels.len()
    );
    t
}

fn index_ctx_of(t: &RefTable) -> IndexContext {
    IndexContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        group_pages: t.footer.group_pages,
        index_first: t.footer.index_first,
        index_pages: t.footer.index_pages,
        index_levels: t.footer.index_levels,
    }
}

fn judge_index(page: &PageBuf, page_no: u32, level: u8, ctx: &IndexContext, what: &str) -> bool {
    let r = no_panic(|| parse_index_page(page, page_no, level, ctx).map(|_| ()))
        .unwrap_or_else(|p| panic!("{what}: parse_index_page panicked: {p}"));
    if let Err(e) = &r {
        let newer = fmta_util::newer_page(page, page_no, ctx.object_id, ctx.seed, 2);
        fmta_util::check_refusal(e, newer, what);
    }
    r.is_ok()
}

/// `NO_VEND` on an index level 0 page and on an upper index page is
/// `Corruption` (bit 8 stays invalid on index pages), both with the bit
/// alone and with the column dropped as a lean key page drops it. The
/// whole table with such a page does not open.
pub fn hostile_no_vend_on_index_pages() {
    let t = deep_lean_table();
    let ictx = index_ctx_of(&t);
    let top = t.levels.len() - 1;
    for (level, pg) in [(0usize, &t.levels[0][0]), (top, &t.levels[top][0])] {
        let p = pg.page_no;
        let page = t.pages[p as usize];
        let what = format!("index level {level} page {p}");
        assert!(
            judge_index(&page, p, level as u8, &ictx, &what),
            "{what}: control rejected"
        );
        assert_eq!(
            hdr(&page).flags & NO_VEND,
            0,
            "{what}: NO_VEND on an index page"
        );
        // The bit alone.
        let mut b = page;
        set_flags(&mut b, |f| f | NO_VEND);
        seal_page(&mut b, &ID, p, PAGE_TYPE_INDEX);
        assert!(
            !judge_index(&b, p, level as u8, &ictx, &what),
            "{what}: NO_VEND bit accepted"
        );
        // Re-encoded the lean way (no column) where the heap is empty.
        if level > 0 {
            let (mut l, _) = encode_key_page_lean(
                &pg.entries,
                pg.cont_next,
                p,
                ID.object_id,
                seed_of(&ID),
                true,
            );
            assert_ne!(hdr(&l).flags & NO_VEND, 0, "test bug: not lean");
            l[0x01] = 1;
            l[0x09] = pg.level;
            put32(&mut l, 0x28, pg.aux);
            seal_page(&mut l, &ID, p, PAGE_TYPE_INDEX);
            assert!(
                !judge_index(&l, p, level as u8, &ictx, &what),
                "{what}: a lean upper index page accepted"
            );
        }
        // The table with the page swapped in does not open.
        let mut pages = t.pages.clone();
        pages[p as usize] = b;
        let (fs, path) = fs_with(&pages, &ID);
        let r =
            no_panic(|| Table2::open_with_kernels(&fs, &path, pages.len() as u32, ID, scalar()))
                .unwrap_or_else(|e| panic!("{what}: open panicked: {e}"));
        assert!(
            is_corruption(&r),
            "{what}: table with NO_VEND index page: {:?}",
            r.err()
        );
    }
}

// ───────────────────────────── legacy and trusted ─────────────────────────────

/// An entry with its inline value as bytes (`page[start..end]`) instead of
/// its location. `ValueLoc::Inline` is page-absolute and `NO_VEND` moves
/// the value heap (`vheap_off`), so an empty inline value has a different
/// location in a legacy page and in a `NO_VEND` page of the same entries
/// (slice 060 ruling B). The engine's location semantics stay as they are
/// (`g42_hostile`, `g42_differential`); two layouts compare by bytes.
#[derive(Debug, PartialEq, Eq)]
struct ByBytes {
    key: Vec<u8>,
    seq: u64,
    kind: ValueKind,
    same_key: bool,
    /// `Some(bytes)` for an inline value; `None` otherwise.
    inline: Option<Vec<u8>>,
    /// The location of a non-inline value; `ValueLoc::None` for inline.
    loc: ValueLoc,
}

fn by_bytes(e: &PageEntry, page: &[u8], what: &str) -> ByBytes {
    let (inline, loc) = match e.value {
        ValueLoc::Inline { start, end } => (
            Some(
                page.get(start..end)
                    .unwrap_or_else(|| panic!("{what}: inline {start}..{end} past the page"))
                    .to_vec(),
            ),
            ValueLoc::None,
        ),
        other => (None, other),
    };
    ByBytes {
        key: e.key.clone(),
        seq: e.seq,
        kind: e.kind,
        same_key: e.same_key,
        inline,
        loc,
    }
}

fn all_by_bytes(es: &[PageEntry], page: &[u8], what: &str) -> Vec<ByBytes> {
    es.iter().map(|e| by_bytes(e, page, what)).collect()
}

/// `NO_VEND` clear, `vheap_len` 0 and a zero column (the pre-slice
/// encoding) parse to the same entries as the `NO_VEND` page of the same
/// entries (inline values compared by bytes, not by page-absolute
/// location: [`ByBytes`]); a non-zero `vend` there is still rejected.
pub fn legacy_zero_column_equals_the_no_vend_page() {
    for (name, m) in [
        ("runs", runs(30, 100)),
        ("no bytes", no_bytes(30, 100)),
        ("mixed", mixed(60, 1)),
        ("seq_w 0", runs(1, 9)),
    ] {
        let (lean_p, ctx) = oracle_page(&m, &lean0());
        let (old, _) = oracle_page(&m, &c0());
        assert_eq!(hdr(&old).vheap_len, 0, "test bug: {name}");
        accept(&old, &ctx, &format!("{name}: legacy page"));
        accept(&lean_p, &ctx, &format!("{name}: NO_VEND page"));
        let a = parse_key_page(&old, 0, &ctx).expect("legacy");
        let b = parse_key_page(&lean_p, 0, &ctx).expect("NO_VEND");
        assert_eq!(
            all_by_bytes(a.entries(), &old, name),
            all_by_bytes(b.entries(), &lean_p, name),
            "{name}: entries"
        );
        for k in levels() {
            let va = KeyPageView::parse_with_kernels(&old, 0, &ctx, k).expect("legacy view");
            let vb = KeyPageView::parse_with_kernels(&lean_p, 0, &ctx, k).expect("lean view");
            assert_eq!(va.len(), vb.len(), "{name}: level {}: n", k.level());
            for i in 0..va.len() {
                assert_eq!(
                    by_bytes(&va.entry(i), &old, name),
                    by_bytes(&vb.entry(i), &lean_p, name),
                    "{name}: level {}: entry {i}",
                    k.level()
                );
            }
        }
        // A non-zero vend in the legacy column.
        let h = hdr(&old);
        let bad = broken(&old, |b| put16(b, h.vend_off + 2 * (h.n - 1), 1));
        reject(
            &bad,
            &ctx,
            &format!("{name}: legacy page with a non-zero vend"),
        );
    }
}

/// `KeyPageView::trusted` on a `NO_VEND` page answers as the verified view
/// on every accessor (it derives the offsets from the header flags).
pub fn trusted_view_of_a_no_vend_page_equals_the_verified_view() {
    for (name, m) in [
        ("runs", runs(40, 100)),
        ("no bytes", no_bytes(40, 1 << 20)),
        ("mixed", mixed(70, 1)),
        ("seq_w 0", runs(1, 9)),
    ] {
        let c = lean0();
        let r = oracle_region(&m, &c, ID);
        let ctx = TableContext {
            object_id: ID.object_id,
            seed: seed_of(&ID),
            cutoffs: cut(0, 0),
            group_pages: r.group_pages,
            large_pages: r.large_pages,
            ilv: false,
            codec: gluon_storage::page::CodecContext::NONE,
        };
        let mut rng = SimRng::new(0x7175);
        for p in key_page_numbers(&r.pages, r.group_pages) {
            let page = &r.pages[p as usize];
            if hdr(page).flags & NO_VEND == 0 {
                continue;
            }
            for k in levels() {
                let what = format!("{name}: page {p}: level {}", k.level());
                let v = no_panic(|| KeyPageView::parse_with_kernels(page, p, &ctx, k))
                    .unwrap_or_else(|e| panic!("{what}: view panicked: {e}"))
                    .unwrap_or_else(|e| panic!("{what}: view: {e}"));
                let t = KeyPageView::trusted(page, p, k);
                assert_eq!(t.len(), v.len(), "{what}: len");
                assert_eq!(t.flags(), v.flags(), "{what}: flags");
                assert_eq!(t.run_pages(), v.run_pages(), "{what}: run_pages");
                assert_eq!(t.run_len(), v.run_len(), "{what}: run_len");
                assert_eq!(t.all_run(), v.all_run(), "{what}: all_run");
                assert_eq!(t.front(), v.front(), "{what}: front");
                assert_eq!(t.cont_prev(), v.cont_prev(), "{what}: cont_prev");
                assert_eq!(t.cont_next(), v.cont_next(), "{what}: cont_next");
                let mut into = PageEntry {
                    key: Vec::new(),
                    seq: 0,
                    kind: ValueKind::Tombstone,
                    same_key: false,
                    value: ValueLoc::None,
                };
                let mut keys = Vec::new();
                for i in 0..v.len() {
                    let e = v.entry(i);
                    assert_eq!(t.entry(i), e, "{what}: entry {i}");
                    assert_eq!(t.value(i), v.value(i), "{what}: value {i}");
                    t.entry_into(i, &mut into);
                    assert_eq!(into, e, "{what}: entry_into {i}");
                    keys.push(e.key);
                }
                let es: Vec<PageEntry> = (0..v.len()).map(|i| v.entry(i)).collect();
                for probe in probes(&es, &keys, &mut rng) {
                    assert_eq!(t.seek(&probe), v.seek(&probe), "{what}: seek");
                    assert_eq!(t.find(&probe), v.find(&probe), "{what}: find");
                    for snap in [0, 1, 100, 1 << 20, MAX_SEQ] {
                        assert_eq!(
                            t.get(&probe, snap),
                            v.get(&probe, snap),
                            "{what}: get at {snap}"
                        );
                    }
                }
            }
        }
    }
}
