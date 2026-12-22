//! Verdict identity across SIMD levels. At every level this CPU supports
//! (iterated inside each test), `validate_key_page` (the full validation) and
//! `KeyPageView::parse_with_kernels` (the in-place reader) accept exactly the
//! key pages the scalar `parse_key_page` accepts, and reject the others with
//! `Error::Corruption` (for a newer build's page `UnsupportedVersion`), never a
//! panic, allocating at most [`ALLOC_MAX`] bytes per call. When all accept, the
//! view reads the same entries as `parse_key_page`.
//!
//! The pages:
//! - **Built pages** of many shapes (`base_pages`): the fixtures of `g1_util` (`t_mix`
//!   and friends), key-only and inline pages, large references, a 64-page
//!   group, `CONT` pages, a full page of 256, edge keys, every seq width,
//!   prefixes over 16 bytes.
//! - **Every byte, resealed:** for [`SWEEP_PAGES`] base pages, every offset
//!   below the checksum, three values each, with the checksum recomputed;
//!   400 random offsets on the other base pages.
//! - **Field mutations, resealed:** each header field and each column
//!   entry stepped by ±1 and ±8, set to 0 and to its maximum.
//! - **The hostile constructions of `g1_hostile.rs`** that are not single
//!   bytes, through the page encoder (`g1_util::encode_key_page`):
//!   entries out of order, a repeated `(key, seq)`, `SAME_KEY` on a
//!   different key or with a rising seq, kinds that disagree with `(C, O)`,
//!   257 entries, a 1,025-byte key, a seq above `MAX_SEQ`, large references
//!   with a 65,536-byte `len` or past the region, a 65,537-byte or empty
//!   `RunValue`.
//! - **The canonical-form constructions of `g1_hostile.rs`** that re-encode
//!   a page around one wrong field (`canonical_constructions_same_verdict`,
//!   through a copy of `g1_hostile.rs`'s `Spec` encoder): `cp_len` 1 and 0
//!   where the keys share 2, `seq_w` wider than the span needs, a short
//!   head with a suffix, an unclaimed key- or value-heap byte, `seq_base`
//!   below every seq, and a consistent group of 65 run pages: no single
//!   byte or field change of a built page reaches them. Also `kinds` bit 6,
//!   one byte that only the random values above set.
//! - **The wrong context:** another object seed or id, another `page_no`,
//!   a `group_pages` the run passes, other `(C, O)`, no large region.
//! - **Seeded random mutations** of 2 to 6 bytes, resealed, and unresealed
//!   flips.
//!
//! The lab crate's hostile pages have twins in `g1_hostile.rs`, and its
//! builder's pages are this builder's bytes at `S` = 0
//! (`gluon-lab/tests/g1_parity.rs`), so the corpus here covers them as page
//! bytes without linking `gluon-lab`.
//!
//! Env: `GLUON_G2_SEEDS` (default 2) or `GLUON_G2_SEED`; `GLUON_G2_SWEEP`
//! (default 8) base pages swept byte by byte; `GLUON_G2_FUZZ` (default 60)
//! random mutations per base page per seed.

mod fmta_util;
mod g1_util;
mod g2_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use g1_util::*;
use g2_util::*;

// ───────────────────────────── counting allocator ─────────────────────────────

/// Most bytes one `validate_key_page` or `parse_with_kernels` call may
/// allocate, whatever the page: the bound `g1_hostile.rs` sets for
/// `parse_key_page` (`PARSE_ALLOC_MAX`).
const ALLOC_MAX: u64 = 1 << 20;

struct Counting;

thread_local! {
    static ALLOCATED: Cell<u64> = const { Cell::new(0) };
}

fn count(n: usize) {
    let _ = ALLOCATED.try_with(|a| a.set(a.get().saturating_add(n as u64)));
}

// SAFETY: every method forwards to `System` with the caller's arguments; the
// counter is a const-initialised thread-local `Cell` that never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the caller's contract for `alloc` is passed on unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: as `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` through this allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        // SAFETY: as `dealloc`, with the caller's `new_size` contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn allocated() -> u64 {
    ALLOCATED.with(|a| a.get())
}

// ───────────────────────────── the judge ─────────────────────────────

/// Judges one page at every level: `parse_key_page`'s verdict against
/// `validate_key_page`'s and the view's. Returns whether `parse_key_page`
/// accepted.
fn judge(page: &PageBuf, page_no: u32, ctx: &TableContext, what: &dyn Fn() -> String) -> bool {
    let g1 = no_panic(|| parse_key_page(page, page_no, ctx))
        .unwrap_or_else(|e| panic!("{}: parse_key_page panicked: {e}", what()));
    for k in levels() {
        let lv = k.level();
        let before = allocated();
        let v = no_panic(|| validate_key_page(page, page_no, ctx, k))
            .unwrap_or_else(|e| panic!("{}: level {lv}: validate_key_page panicked: {e}", what()));
        let used = allocated() - before;
        assert!(
            used <= ALLOC_MAX,
            "{}: level {lv}: validate_key_page allocated {used} bytes",
            what()
        );
        assert_eq!(
            v.is_ok(),
            g1.is_ok(),
            "{}: level {lv}: validate_key_page says {v:?}, parse_key_page says {:?}",
            what(),
            g1.as_ref().map(|_| ())
        );
        let newer = fmta_util::newer_page(page, page_no, ctx.object_id, ctx.seed, 1);
        if let Err(e) = &v {
            let at = format!("{}: level {lv}: validate_key_page", what());
            fmta_util::check_refusal(e, newer, &at);
        }
        let before = allocated();
        let w = no_panic(|| KeyPageView::parse_with_kernels(page, page_no, ctx, k))
            .unwrap_or_else(|e| panic!("{}: level {lv}: parse_with_kernels panicked: {e}", what()));
        let used = allocated() - before;
        assert!(
            used <= ALLOC_MAX,
            "{}: level {lv}: parse_with_kernels allocated {used} bytes",
            what()
        );
        match (&w, &g1) {
            (Ok(view), Ok(d)) => {
                let es = d.entries();
                assert_eq!(view.len(), es.len(), "{}: level {lv}: len", what());
                for (i, e) in es.iter().enumerate() {
                    assert_eq!(&view.entry(i), e, "{}: level {lv}: entry {i}", what());
                }
            }
            (Err(e), Err(_)) => {
                fmta_util::check_refusal(e, newer, &format!("{}: level {lv}: view", what()));
            }
            _ => panic!(
                "{}: level {lv}: the view says {:?}, parse_key_page says {:?}",
                what(),
                w.as_ref().map(|_| ()),
                g1.as_ref().map(|_| ())
            ),
        }
    }
    g1.is_ok()
}

// ───────────────────────────── base pages ─────────────────────────────

fn base_pages() -> Vec<KeyPageCase> {
    let mut out = Vec::new();
    let mut add = |name: &str, m: &Model, c: BuilderConfig| {
        let r = build(m, &c, name);
        out.extend(key_page_cases(name, &r, &c));
    };
    // The fixtures of `g1_util`.
    let (m, c, _) = g1_util::named::t_mix();
    add("t_mix", &m, c);
    let mut rng = SimRng::new(2);
    let mut m = Model::default();
    for k in [b"a", b"b", b"c", b"d", b"e"] {
        m.put(k, 5, Kind::Value, &value_bytes(&mut rng, 100));
    }
    add("t_inline", &m, cfg_co(1024, 0));
    let mut m = Model::default();
    m.put(b"a", 5, Kind::Value, &value_bytes(&mut rng, 10));
    m.put(b"b", 6, Kind::Value, &value_bytes(&mut rng, 65_537));
    add("t_large", &m, cfg_co(1024, 0));
    let mut m = Model::default();
    for k in ["prefix/a1", "prefix/a2", "prefix/b3"] {
        m.put(k.as_bytes(), 1, Kind::Value, b"value");
    }
    add("t_prefix", &m, cfg_co(1024, 0));
    // A prefix past 16 bytes (prefix16 holds 16 of them).
    let mut m = Model::default();
    for i in 0..30u32 {
        m.put(
            format!("a-very-long-common-prefix/{i:04}").as_bytes(),
            9,
            Kind::Value,
            b"v",
        );
    }
    add("long prefix", &m, cfg_co(0, 0));
    // Every seq width: spans of 0, 1 B, 2 B, 4 B and 8 B.
    for (w, span) in [
        (0usize, 0u64),
        (1, 200),
        (2, 60_000),
        (4, 1 << 30),
        (8, 1 << 50),
    ] {
        let mut m = Model::default();
        for i in 0..20u64 {
            let seq = 1 + span * i / 19;
            m.put(
                format!("w{w}/{i:03}").as_bytes(),
                seq.max(1),
                Kind::Value,
                &value_bytes(&mut rng, 30),
            );
        }
        add(&format!("seq width {w}"), &m, cfg_co(512, 0));
    }
    // Key-only and inline, every shape; large values; versions; edges.
    for shape in SHAPES {
        add(
            &format!("{shape:?} C=0"),
            &random_model(5, shape, 60, 0, 0, true),
            cfg_co(0, 0),
        );
        add(
            &format!("{shape:?} C=1024"),
            &random_model(6, shape, 40, 1024, 1024, true),
            cfg_co(1024, 1024),
        );
    }
    add("300 versions", &versions_model(0), cfg_co(512, 0));
    add("edge keys", &edge_model(1024, 0), cfg_co(1024, 0));
    add("dense 256", &dense_model(), cfg_co(0, 0));
    add("long tie run", &long_tie_model(), cfg_co(0, 0));
    for (name, m) in run_edge_models() {
        add(&name, &m, cfg_co(0, 0));
    }
    out
}

/// A one-page context at `(c, o)` with room for any run and large region.
fn wide_ctx(c: usize, o: usize) -> TableContext {
    TableContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        cutoffs: cut(c, o),
        group_pages: 1_000,
        large_pages: 1_000,
        ilv: false,
        codec: gluon_storage::page::CodecContext::NONE,
    }
}

// ───────────────────────────── tests ─────────────────────────────

#[test]
fn every_built_page_is_accepted_at_every_level() {
    let bases = base_pages();
    assert!(bases.len() >= 30, "test bug: {} base pages", bases.len());
    for b in &bases {
        assert!(
            judge(&b.page, b.page_no, &b.ctx, &|| b.name.clone()),
            "{}: parse_key_page rejects a built page",
            b.name
        );
    }
}

#[test]
fn every_byte_resealed_same_verdict() {
    let bases = base_pages();
    let sweep = env_count("GLUON_G2_SWEEP", 8) as usize;
    // Sweep the smallest pages fully (they are the fastest to parse), and
    // sample the rest.
    let mut order: Vec<usize> = (0..bases.len()).collect();
    order.sort_by_key(|&i| (hdr(&bases[i].page).n, i));
    let mut rejected = 0usize;
    let mut accepted = 0usize;
    for (rank, &bi) in order.iter().enumerate() {
        let b = &bases[bi];
        let mut rng = SimRng::new(0x62B7 + bi as u64);
        let offsets: Vec<usize> = if rank < sweep {
            (0..0xFF8).collect()
        } else {
            (0..400).map(|_| rng.below(0xFF8) as usize).collect()
        };
        for at in offsets {
            let old = b.page[at];
            let mut vals = vec![old ^ 0x01, old ^ 0x80, rng.next_u64() as u8];
            vals.dedup();
            for v in vals {
                if v == old {
                    continue;
                }
                let mut p = b.page;
                p[at] = v;
                reseal(&mut p, b.ctx.seed);
                let what = || {
                    format!(
                        "{}: byte {at:#05x} {old:#04x} -> {v:#04x} ({})",
                        b.name,
                        field_name(&b.page, at)
                    )
                };
                if judge(&p, b.page_no, &b.ctx, &what) {
                    accepted += 1;
                } else {
                    rejected += 1;
                }
            }
        }
    }
    // Both verdicts occur (value bytes are free; structure bytes are not).
    assert!(
        rejected > 1000 && accepted > 100,
        "test bug: {rejected} rejected, {accepted} accepted"
    );
}

#[test]
fn unresealed_flips_and_trailer_fields_same_verdict() {
    for b in base_pages() {
        let mut rng = SimRng::new(0x62F0);
        for _ in 0..16 {
            let at = rng.below(PAGE_SIZE as u64) as usize;
            let mut p = b.page;
            p[at] ^= 1 << rng.below(8);
            let what = || format!("{}: unresealed flip at {at:#05x}", b.name);
            assert!(
                !judge(&p, b.page_no, &b.ctx, &what),
                "{}: parse_key_page accepts a bad checksum",
                what()
            );
        }
        // Trailer fields with the checksum recomputed.
        for (at, name) in [
            (0xFE8, "object_id"),
            (0xFF0, "page_no"),
            (0xFF4, "page_type"),
            (0xFF5, "codec"),
            (0xFF6, "reserved"),
        ] {
            let mut p = b.page;
            p[at] ^= 1;
            reseal(&mut p, b.ctx.seed);
            let what = || format!("{}: trailer {name}", b.name);
            judge(&p, b.page_no, &b.ctx, &what);
        }
    }
}

#[test]
fn wrong_context_same_verdict() {
    for b in base_pages() {
        let h = hdr(&b.page);
        let mut ctxs: Vec<(String, u32, TableContext)> = vec![
            ("as built".into(), b.page_no, b.ctx),
            (
                "other seed".into(),
                b.page_no,
                TableContext {
                    seed: b.ctx.seed ^ 1,
                    ..b.ctx
                },
            ),
            (
                "other object_id".into(),
                b.page_no,
                TableContext {
                    object_id: b.ctx.object_id ^ 1,
                    ..b.ctx
                },
            ),
            ("other page_no".into(), b.page_no + 1, b.ctx),
            (
                "group_pages at the run's end".into(),
                b.page_no,
                TableContext {
                    group_pages: b.page_no + h.run_pages as u32,
                    ..b.ctx
                },
            ),
            (
                "no large region".into(),
                b.page_no,
                TableContext {
                    large_pages: 0,
                    ..b.ctx
                },
            ),
        ];
        for (c, o) in [
            (0usize, 0usize),
            (512, 0),
            (1024, 1024),
            (2048, 0),
            (2048, 2048),
        ] {
            ctxs.push((
                format!("(C, O) = ({c}, {o})"),
                b.page_no,
                TableContext {
                    cutoffs: cut(c, o),
                    ..b.ctx
                },
            ));
        }
        for (name, page_no, ctx) in &ctxs {
            let what = || format!("{}: context {name}", b.name);
            judge(&b.page, *page_no, ctx, &what);
        }
    }
}

#[test]
fn field_mutations_resealed_same_verdict() {
    let mut n_cases = 0usize;
    for b in base_pages() {
        let h = hdr(&b.page);
        let mut muts: Vec<(String, PageBuf)> = Vec::new();
        let u16_field = |name: &str, at: usize, muts: &mut Vec<(String, PageBuf)>| {
            let v = le16(&b.page, at);
            for nv in [
                0u16,
                1,
                v.wrapping_sub(1),
                v.wrapping_add(1),
                v.wrapping_sub(8),
                v.wrapping_add(8),
                u16::MAX,
            ] {
                if nv != v {
                    let mut p = b.page;
                    put16(&mut p, at, nv);
                    muts.push((format!("{name} {v} -> {nv}"), p));
                }
            }
        };
        for (name, at) in [
            ("flags", 0x02),
            ("n", 0x04),
            ("cp_len", 0x06),
            ("seq_off", 0x0A),
            ("vend_off", 0x0C),
            ("kheap_off", 0x0E),
            ("kheap_len", 0x10),
            ("vheap_off", 0x12),
            ("vheap_len", 0x14),
            ("run_pages", 0x16),
            ("rend_off", 0x2C),
            ("rhash_off", 0x2E),
        ] {
            u16_field(name, at, &mut muts);
        }
        for w in [0u8, 1, 2, 3, 4, 8, 9] {
            let mut p = b.page;
            p[0x08] = w;
            muts.push((format!("seq_w = {w}"), p));
        }
        for (name, at) in [("seq_base", 0x18), ("seq_max", 0x20)] {
            let v = le64(&b.page, at);
            for nv in [
                v.wrapping_sub(1),
                v.wrapping_add(1),
                0,
                u64::MAX,
                (1 << 56) - 1,
                1 << 56,
            ] {
                let mut p = b.page;
                put64(&mut p, at, nv);
                muts.push((format!("{name} -> {nv:#x}"), p));
            }
        }
        for flag in 0..16u16 {
            let mut p = b.page;
            put16(&mut p, 0x02, le16(&b.page, 0x02) ^ (1 << flag));
            muts.push((format!("flag bit {flag} toggled"), p));
        }
        for i in 0..h.n {
            let ka = 0x80 + 128 * (i / 16) + 0x50 + 2 * (i % 16);
            let kv = le16(&b.page, ka);
            for nv in [kv.wrapping_sub(1), kv.wrapping_add(1)] {
                let mut p = b.page;
                put16(&mut p, ka, nv);
                muts.push((format!("kend[{i}] -> {nv}"), p));
            }
            let va = h.vend_off + 2 * i;
            let vv = le16(&b.page, va);
            for nv in [vv.wrapping_sub(1), vv.wrapping_add(1), vv.wrapping_add(16)] {
                let mut p = b.page;
                put16(&mut p, va, nv);
                muts.push((format!("vend[{i}] -> {nv}"), p));
            }
            if h.rend_off != 0 {
                let ra = h.rend_off + 4 * i;
                let rv = le32(&b.page, ra);
                for nv in [
                    rv.wrapping_sub(1),
                    rv.wrapping_add(1),
                    rv.wrapping_add(4096),
                    rv.wrapping_add(65_537),
                    u32::MAX,
                ] {
                    let mut p = b.page;
                    put32(&mut p, ra, nv);
                    muts.push((format!("rend[{i}] -> {nv}"), p));
                }
            }
            let kb = kinds_at(i);
            for code in 0..8u8 {
                let mut p = b.page;
                p[kb] = (p[kb] & !7) | code;
                muts.push((format!("kinds[{i}] code {code}"), p));
            }
            let mut p = b.page;
            p[kb] ^= 0x80;
            muts.push((format!("kinds[{i}] SAME_KEY toggled"), p));
            for hc in 0..8u8 {
                let mut p = b.page;
                p[kb] = (p[kb] & !0x38) | (hc << 3);
                muts.push((format!("kinds[{i}] head count field {hc}"), p));
            }
            if h.seq_w > 0 {
                let sa = h.seq_off + i * h.seq_w;
                let mut p = b.page;
                p[sa] = p[sa].wrapping_add(1);
                muts.push((format!("seq delta[{i}] + 1"), p));
                let mut p = b.page;
                p[sa] = p[sa].wrapping_sub(1);
                muts.push((format!("seq delta[{i}] - 1"), p));
            }
        }
        for j in 0..16 {
            let mut p = b.page;
            p[0x40 + 4 * j] ^= 1;
            muts.push((format!("hint {j}"), p));
        }
        for j in 0..h.run_pages {
            let mut p = b.page;
            p[h.rhash_off + 8 * j] ^= 1;
            muts.push((format!("rhash[{j}]"), p));
        }
        for i in 0..16 {
            let mut p = b.page;
            p[0x30 + i] ^= 1;
            muts.push((format!("prefix16[{i}]"), p));
        }
        for (what, mut p) in muts {
            reseal(&mut p, b.ctx.seed);
            let w = || format!("{}: {what}", b.name);
            judge(&p, b.page_no, &b.ctx, &w);
            n_cases += 1;
        }
    }
    assert!(n_cases > 5000, "test bug: {n_cases} field cases");
}

/// `OEntry` shorthand for the constructions below.
fn oe(key: &[u8], seq: Seq, vk: ValueKind, same_key: bool, value: Vec<u8>) -> OEntry {
    OEntry {
        key: key.to_vec(),
        seq,
        vk,
        same_key,
        value,
        large_ref: None,
    }
}

fn large_ref(first_page: u32, len: u32, check: u64) -> [u8; 16] {
    let mut r = [0u8; 16];
    r[0..4].copy_from_slice(&first_page.to_le_bytes());
    r[4..8].copy_from_slice(&len.to_le_bytes());
    r[8..16].copy_from_slice(&check.to_le_bytes());
    r
}

/// Key pages that break one rule while staying consistent elsewhere, built
/// with `g1_util`'s page encoder: `(name, entries, (C, O))`.
fn constructed() -> Vec<(&'static str, Vec<OEntry>, (usize, usize))> {
    use ValueKind::*;
    let v = |n: usize| vec![0x5A; n];
    let mut out: Vec<(&'static str, Vec<OEntry>, (usize, usize))> = vec![
        (
            "control",
            vec![
                oe(b"a", 5, Inline, false, v(3)),
                oe(b"b", 6, Inline, false, v(3)),
                oe(b"c", 7, Inline, false, v(3)),
            ],
            (1024, 0),
        ),
        (
            "out of order",
            vec![
                oe(b"b", 5, Inline, false, v(3)),
                oe(b"a", 6, Inline, false, v(3)),
                oe(b"c", 7, Inline, false, v(3)),
            ],
            (1024, 0),
        ),
        (
            "repeated (key, seq)",
            vec![
                oe(b"a", 5, Inline, false, v(3)),
                oe(b"a", 5, Inline, true, v(0)),
                oe(b"c", 7, Inline, false, v(3)),
            ],
            (1024, 0),
        ),
        (
            "SAME_KEY on a different key",
            vec![
                oe(b"a", 5, Inline, false, v(3)),
                oe(b"b", 4, Inline, true, v(0)),
                oe(b"c", 7, Inline, false, v(3)),
            ],
            (1024, 0),
        ),
        (
            "SAME_KEY with a rising seq",
            vec![
                oe(b"a", 5, Inline, false, v(3)),
                oe(b"a", 6, Inline, true, v(0)),
                oe(b"c", 7, Inline, false, v(3)),
            ],
            (1024, 0),
        ),
        (
            "SAME_KEY on entry 0 (CONT_PREV)",
            vec![
                oe(b"a", 5, Inline, true, v(0)),
                oe(b"b", 6, Inline, false, v(3)),
            ],
            (1024, 0),
        ),
        (
            "inline value of C + 1",
            vec![
                oe(b"a", 5, Inline, false, v(1025)),
                oe(b"b", 6, Inline, false, v(3)),
            ],
            (1024, 0),
        ),
        (
            "RunValue of C bytes",
            vec![
                oe(b"a", 5, Run, false, v(1024)),
                oe(b"b", 6, Inline, false, v(3)),
            ],
            (1024, 0),
        ),
        (
            "inline old version at O = 0",
            vec![
                oe(b"a", 5, Inline, false, v(3)),
                oe(b"a", 4, Inline, true, v(10)),
            ],
            (1024, 0),
        ),
        (
            "inline old version at O = C",
            vec![
                oe(b"a", 5, Inline, false, v(3)),
                oe(b"a", 4, Inline, true, v(10)),
            ],
            (1024, 1024),
        ),
        (
            "RunValue of 65,537 bytes",
            vec![oe(b"a", 5, Run, false, v(65_537))],
            (0, 0),
        ),
        (
            "empty RunValue",
            vec![
                oe(b"a", 5, Run, false, v(0)),
                oe(b"b", 6, Run, false, v(10)),
            ],
            (0, 0),
        ),
        (
            "seq above MAX_SEQ",
            vec![
                oe(b"a", MAX_SEQ + 1, Inline, false, v(1)),
                oe(b"b", 6, Inline, false, v(1)),
            ],
            (1024, 0),
        ),
        (
            "seq at MAX_SEQ",
            vec![
                oe(b"a", MAX_SEQ, Inline, false, v(1)),
                oe(b"b", 6, Inline, false, v(1)),
            ],
            (1024, 0),
        ),
    ];
    let mut big = vec![b'm'; 1025];
    big[0] = b'm';
    out.push((
        "a 1,025-byte key",
        vec![
            oe(b"a", 5, Inline, false, v(1)),
            oe(&big, 6, Inline, false, v(1)),
            oe(b"z", 7, Inline, false, v(1)),
        ],
        (1024, 0),
    ));
    out.push((
        "a 1,024-byte key",
        vec![
            oe(b"a", 5, Inline, false, v(1)),
            oe(&big[..1024], 6, Inline, false, v(1)),
            oe(b"z", 7, Inline, false, v(1)),
        ],
        (1024, 0),
    ));
    let many: Vec<OEntry> = (0..257u32)
        .map(|i| {
            oe(
                format!("k{i:03}").as_bytes(),
                10 + u64::from(i),
                Inline,
                false,
                v(0),
            )
        })
        .collect();
    out.push(("257 entries", many.clone(), (0, 0)));
    out.push(("256 entries", many[..256].to_vec(), (0, 0)));
    let mut l = oe(b"b", 6, Large, false, v(70_000));
    l.large_ref = Some(large_ref(0, 65_536, 1));
    out.push((
        "large len 65,536",
        vec![oe(b"a", 5, Inline, false, v(1)), l.clone()],
        (1024, 0),
    ));
    l.large_ref = Some(large_ref(990, 70_000, 1));
    out.push((
        "large extent past the region",
        vec![oe(b"a", 5, Inline, false, v(1)), l.clone()],
        (1024, 0),
    ));
    l.large_ref = Some(large_ref(0, 70_000, 1));
    out.push((
        "large reference in bounds",
        vec![oe(b"a", 5, Inline, false, v(1)), l.clone()],
        (1024, 0),
    ));
    l.large_ref = Some(large_ref(0, u32::MAX, 1));
    out.push((
        "large len u32::MAX",
        vec![oe(b"a", 5, Inline, false, v(1)), l],
        (1024, 0),
    ));
    out
}

#[test]
fn constructed_hostile_pages_same_verdict() {
    let mut rejected = 0;
    for (name, es, (c, o)) in constructed() {
        let ctx = wide_ctx(c, o);
        for cont_next in [false, true] {
            let (page, _run) = encode_key_page(&es, cont_next, 0, ctx.object_id, ctx.seed);
            let what = || format!("constructed \"{name}\" (cont_next {cont_next})");
            if !judge(&page, 0, &ctx, &what) {
                rejected += 1;
            }
            // And each with one byte stepped anywhere in its front.
            let front = le16(&page, 0x12) as usize;
            for at in (0..front).step_by(7) {
                let mut p = page;
                p[at] = p[at].wrapping_add(1);
                reseal(&mut p, ctx.seed);
                let what = || {
                    format!("constructed \"{name}\" (cont_next {cont_next}): byte {at:#05x} + 1")
                };
                judge(&p, 0, &ctx, &what);
            }
        }
    }
    assert!(
        rejected >= 20,
        "test bug: only {rejected} constructed pages rejected"
    );
}

// ─────────────────── canonical form (from g1_hostile.rs) ───────────────────

/// `g1_hostile.rs`'s `Spec`, copied: distinct keys in ascending order with
/// inline values, and overrides for the fields a case breaks. The encoder
/// keeps every other field consistent with the overrides, so no single
/// byte or field change of a built page reaches these pages.
#[derive(Clone)]
struct Spec {
    entries: Vec<(Vec<u8>, Seq, Vec<u8>)>,
    cp: Option<usize>,
    seq_w: Option<usize>,
    seq_base: Option<u64>,
    kheap_extra: usize,
    vheap_extra: usize,
}

impl Spec {
    fn three(keys: [&[u8]; 3], seqs: [Seq; 3]) -> Spec {
        Spec {
            entries: (0..3)
                .map(|i| (keys[i].to_vec(), seqs[i], format!("value-{i}").into_bytes()))
                .collect(),
            cp: None,
            seq_w: None,
            seq_base: None,
            kheap_extra: 0,
            vheap_extra: 0,
        }
    }

    /// The same entries for `g1_util`'s page encoder.
    fn oentries(&self) -> Vec<OEntry> {
        self.entries
            .iter()
            .map(|(k, s, v)| oe(k, *s, ValueKind::Inline, false, v.clone()))
            .collect()
    }
}

/// `g1_hostile.rs`'s `encode_at` at page 0, copied: an inline-only key page
/// from `spec` with the overrides, sealed for `ID`.
fn encode_spec(spec: &Spec) -> PageBuf {
    let es = &spec.entries;
    let n = es.len();
    let cp = spec
        .cp
        .unwrap_or_else(|| common_prefix(&es[0].0, &es[n - 1].0));
    let lo = es.iter().map(|e| e.1).min().unwrap();
    let hi = es.iter().map(|e| e.1).max().unwrap();
    let seq_base = spec.seq_base.unwrap_or(lo);
    let seq_max = hi;
    let seq_w = spec.seq_w.unwrap_or(seq_width(seq_max - seq_base));
    let kheap_len = cp
        + es.iter()
            .map(|e| (e.0.len() - cp).saturating_sub(4))
            .sum::<usize>()
        + spec.kheap_extra;
    let vheap_len = es.iter().map(|e| e.2.len()).sum::<usize>() + spec.vheap_extra;
    let g = n.div_ceil(16);
    let groups_end = 0x80 + 128 * g;
    let (seq_off, seq_end) = if seq_w == 0 {
        (0, groups_end)
    } else {
        (groups_end, groups_end + n * seq_w)
    };
    let vend_off = align8(seq_end);
    let kheap_off = align8(vend_off + 2 * n);
    let vheap_off = align8(kheap_off + kheap_len);
    assert!(
        vheap_off + vheap_len <= PAYLOAD_END,
        "test bug: page too full"
    );
    let mut b = [0u8; PAGE_SIZE];
    let mut flags = UNIQUE_KEYS;
    if es.iter().all(|e| e.0.len() - cp >= 4) {
        flags |= ALL_PLAIN;
    }
    b[0] = 0x02;
    put16(&mut b, 0x02, flags);
    put16(&mut b, 0x04, n as u16);
    put16(&mut b, 0x06, cp as u16);
    b[0x08] = seq_w as u8;
    put16(&mut b, 0x0A, seq_off as u16);
    put16(&mut b, 0x0C, vend_off as u16);
    put16(&mut b, 0x0E, kheap_off as u16);
    put16(&mut b, 0x10, kheap_len as u16);
    put16(&mut b, 0x12, vheap_off as u16);
    put16(&mut b, 0x14, vheap_len as u16);
    put64(&mut b, 0x18, seq_base);
    put64(&mut b, 0x20, seq_max);
    let p16 = cp.min(16);
    b[0x30..0x30 + p16].copy_from_slice(&es[0].0[..p16]);
    for j in 0..16 {
        let h = if j < g {
            stored_head(&es[(16 * j + 15).min(n - 1)].0[cp..])
        } else {
            PAD_HEAD
        };
        b[0x40 + 4 * j..0x44 + 4 * j].copy_from_slice(&h);
    }
    for lane in n..16 * g {
        let go = 0x80 + 128 * (lane / 16);
        let li = lane % 16;
        b[go + 4 * li..go + 4 * li + 4].copy_from_slice(&PAD_HEAD);
        put16(&mut b, go + 0x50 + 2 * li, kheap_len as u16);
    }
    b[kheap_off..kheap_off + cp].copy_from_slice(&es[0].0[..cp]);
    let (mut kpos, mut vpos) = (cp, 0usize);
    for (i, (k, s, v)) in es.iter().enumerate() {
        let go = 0x80 + 128 * (i / 16);
        let li = i % 16;
        let rest = &k[cp..];
        let valid = rest.len().min(4);
        b[go + 4 * li..go + 4 * li + 4].copy_from_slice(&stored_head(rest));
        b[go + 0x40 + li] = tag(key_hash(k));
        let suffix = &rest[valid..];
        b[kheap_off + kpos..kheap_off + kpos + suffix.len()].copy_from_slice(suffix);
        kpos += suffix.len();
        put16(&mut b, go + 0x50 + 2 * li, kpos as u16);
        b[go + 0x70 + li] = ((4 - valid) as u8) << 3;
        if seq_w > 0 {
            let d = (s - seq_base).to_le_bytes();
            b[seq_off + i * seq_w..seq_off + (i + 1) * seq_w].copy_from_slice(&d[..seq_w]);
        }
        b[vheap_off + vpos..vheap_off + vpos + v.len()].copy_from_slice(v);
        vpos += v.len();
        put16(&mut b, vend_off + 2 * i, vpos as u16);
    }
    put64(&mut b, 0xFE8, ID.object_id);
    put32(&mut b, 0xFF0, 0);
    b[0xFF4] = PAGE_TYPE_DATA;
    reseal_id(&mut b);
    b
}

/// The natural encoding of `base`, checked against `g1_util`'s page encoder (so
/// the copy above writes the same bytes when nothing is overridden).
fn natural(base: &Spec, name: &str) -> PageBuf {
    let b = encode_spec(base);
    let (g1, _) = encode_key_page(&base.oentries(), false, 0, ID.object_id, seed_of(&ID));
    if let Some(d) = diff_page(&b, &g1, true) {
        panic!("{name}: test bug: the copied encoder differs from g1_util's: {d}");
    }
    b
}

/// Page 0 of a one-page table, each with its expected verdict: `(name,
/// page, (C, O), accepted)`. The rejected pages break one rule of the key page
/// format and keep every other rule true, except where a case says otherwise.
fn canonical_constructed() -> Vec<(String, PageBuf, (usize, usize), bool)> {
    let mut out: Vec<(String, PageBuf, (usize, usize), bool)> = Vec::new();
    let mut add = |name: String, page: PageBuf, accepted: bool| {
        out.push((name, page, (1024, 0), accepted));
    };

    // `cp_len` is the exact common prefix of the first and last key
    // (g1_hostile.rs `canonical_cp_len_is_exact`): "pa1", "pa2", "pa3"
    // share 2 bytes, re-encoded around 1 and 0.
    let pa = Spec::three([b"pa1", b"pa2", b"pa3"], [10, 12, 14]);
    let b = natural(&pa, "pa");
    assert_eq!(hdr(&b).cp, 2, "test bug: pa cp_len");
    add("control: cp_len 2 where the keys share 2".into(), b, true);
    for cp in [1usize, 0] {
        let mut s = pa.clone();
        s.cp = Some(cp);
        let b = encode_spec(&s);
        assert_eq!(hdr(&b).cp, cp, "test bug: cp_len {cp}");
        add(format!("cp_len {cp} where the keys share 2"), b, false);
    }

    // `seq_w` is the smallest width for the span
    // (`canonical_seq_w_is_the_minimal_width`).
    let abc = Spec::three([b"alpha", b"bravo", b"charlie"], [10, 12, 14]);
    let b = natural(&abc, "abc");
    assert_eq!(hdr(&b).seq_w, 1, "test bug: abc seq_w");
    add("control: abc".into(), b, true);
    for w in [2usize, 4, 8] {
        let mut s = abc.clone();
        s.seq_w = Some(w);
        add(
            format!("seq_w {w} where 1 holds the span"),
            encode_spec(&s),
            false,
        );
    }

    // `seq_base` is an entry's seq (`canonical_seq_base_and_max_are_entry_
    // seqs`): 9 below seqs 10, 12, 14, the deltas re-encoded from it.
    let mut s = abc.clone();
    s.seq_base = Some(9);
    let b = encode_spec(&s);
    assert_eq!(
        (hdr(&b).seq_base, hdr(&b).seq_w),
        (9, 1),
        "test bug: seq_base"
    );
    add("seq_base below every seq".into(), b, false);

    // `kinds` bit 6 is zero (`canonical_head_count_field_and_kinds_bit_6`).
    let mut b = natural(&abc, "abc");
    b[kinds_at(1)] |= 0x40;
    reseal_id(&mut b);
    add("kinds bit 6 on entry 1".into(), b, false);

    // Both heaps are fully claimed (`canonical_heaps_fully_claimed`).
    let long = Spec::three([b"alpha-key", b"bravo-key", b"charlie-key"], [10, 12, 14]);
    add("control: alpha-key".into(), natural(&long, "long"), true);
    let mut s = long.clone();
    s.kheap_extra = 1;
    add("one unclaimed key-heap byte".into(), encode_spec(&s), false);
    let mut s = abc.clone();
    s.vheap_extra = 1;
    add(
        "one unclaimed value-heap byte".into(),
        encode_spec(&s),
        false,
    );

    // A short head has no suffix (`canonical_short_head_has_no_suffix`):
    // entry 1 re-encoded with 3 valid head bytes ("222") and its suffix
    // ("222") kept, its tag that of the key this spells, "k222222". The
    // keys stay in order. As in g1_hostile.rs the page keeps ALL_PLAIN,
    // which entry 1 no longer is (a second broken rule); the second page
    // clears it, so only the short-head rule is broken.
    let k = Spec::three([b"k1111111", b"k2222222", b"k3333333"], [10, 12, 14]);
    let mut b = natural(&k, "k");
    assert_eq!(hdr(&b).cp, 1, "test bug: k cp_len");
    let go = 0x80;
    let stored = ((u32::from_be_bytes([b'2', b'2', b'2', 0]) ^ 0x8000_0000) as i32).to_le_bytes();
    b[go + 4..go + 8].copy_from_slice(&stored);
    b[go + 0x70 + 1] = 1 << 3;
    b[go + 0x40 + 1] = tag(key_hash(b"k222222"));
    reseal_id(&mut b);
    add(
        "3 valid head bytes and a suffix (ALL_PLAIN kept)".into(),
        b,
        false,
    );
    assert_ne!(hdr(&b).flags & ALL_PLAIN, 0, "test bug: ALL_PLAIN");
    let flags = hdr(&b).flags;
    put16(&mut b, 0x02, flags & !ALL_PLAIN);
    reseal_id(&mut b);
    add(
        "3 valid head bytes and a suffix (ALL_PLAIN cleared)".into(),
        b,
        false,
    );

    // A consistent group of 65 run pages
    // (`a_consistent_group_of_65_run_pages_is_rejected_by_the_cap_only`):
    // 4 RunValues of 65,536 bytes fill 64 run pages exactly; one more of
    // 2,000 makes 65, every step, rend and rhash consistent.
    for (lens, accepted) in [
        (&[65_536usize; 4][..], true),
        (&[65_536, 65_536, 65_536, 65_536, 2000][..], false),
    ] {
        let es: Vec<OEntry> = lens
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                oe(
                    &[b'a' + i as u8],
                    100 + i as u64,
                    ValueKind::Run,
                    false,
                    vec![0x5A; len],
                )
            })
            .collect();
        let (b, run) = encode_key_page(&es, false, 0, ID.object_id, seed_of(&ID));
        let pages = run.len().div_ceil(PAGE_SIZE);
        assert_eq!(hdr(&b).run_pages, pages, "test bug: run_pages");
        add(
            format!("a consistent group of {pages} run pages"),
            b,
            accepted,
        );
    }
    out
}

#[test]
fn canonical_constructions_same_verdict() {
    // Each page is judged at every level (`judge`: the view's and
    // `validate_key_page`'s verdicts equal `parse_key_page`'s), and that
    // verdict is the one the case expects, so a rejected case is rejected by
    // every level.
    for (name, page, (c, o), want) in canonical_constructed() {
        let ctx = wide_ctx(c, o);
        let what = || format!("canonical \"{name}\"");
        let got = judge(&page, 0, &ctx, &what);
        assert_eq!(
            got,
            want,
            "{}: parse_key_page {} the page",
            what(),
            if got { "accepts" } else { "rejects" }
        );
    }
}

#[test]
fn seeded_random_mutations_same_verdict() {
    let fuzz = env_count("GLUON_G2_FUZZ", 60);
    let bases = base_pages();
    for seed in g2_seeds(2) {
        let mut rng = SimRng::new(seed ^ 0x62F2);
        for b in &bases {
            let front = (le16(&b.page, 0x12) as usize).max(0x80);
            for case in 0..fuzz {
                let mut p = b.page;
                let mut desc = String::new();
                for _ in 0..2 + rng.below(5) {
                    let at = if rng.chance(3, 4) {
                        rng.below(front as u64) as usize
                    } else {
                        rng.below(0xFF8) as usize
                    };
                    let v = match rng.below(4) {
                        0 => 0,
                        1 => 0xFF,
                        _ => rng.next_u64() as u8,
                    };
                    p[at] = v;
                    desc.push_str(&format!(" [{at:#05x}]={v:#04x}"));
                }
                reseal(&mut p, b.ctx.seed);
                let what = || format!("seed {seed} {} case {case}:{desc}", b.name);
                judge(&p, b.page_no, &b.ctx, &what);
            }
        }
    }
}

#[test]
fn run_page_padding_with_matching_rhash_same_verdict() {
    // A non-zero padding byte in the last run page, with rhash
    // recomputed and the key page resealed. Every view rejects the run page
    // as `parse_key_page` does; the key page itself stays valid.
    let m = lens_model(&[1000, 3096, 100, 50], 9);
    let c = cfg_co(0, 0);
    let r = build(&m, &c, "padding");
    let base = &key_page_cases("padding", &r, &c)[0];
    let h = hdr(&base.page);
    assert_eq!(h.run_pages, 2, "test bug: two run pages");
    let mut run_last = base.run[1];
    run_last[4000] = 7;
    let mut page = base.page;
    put64(&mut page, h.rhash_off + 8, run_hash(&run_last));
    reseal(&mut page, base.ctx.seed);
    assert!(judge(&page, base.page_no, &base.ctx, &|| {
        "padding: key page".into()
    }));
    let d = parse_key_page(&page, base.page_no, &base.ctx).expect("the key page parses");
    assert!(
        is_corruption(&d.verify_run_page(1, &run_last)),
        "parse_key_page rejects the padding"
    );
    for k in levels() {
        let v = KeyPageView::parse_with_kernels(&page, base.page_no, &base.ctx, k).expect("view");
        let got = v.verify_run_page(1, &run_last);
        assert!(is_corruption(&got), "level {}: padding: {got:?}", k.level());
        assert!(
            v.verify_run_page(0, &base.run[0]).is_ok(),
            "level {}: run page 0",
            k.level()
        );
    }
}
