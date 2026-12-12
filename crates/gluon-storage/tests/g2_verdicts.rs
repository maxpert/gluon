//! Slice 035 (G2), acceptance 2: verdict identity. At every level this CPU
//! supports (iterated inside each test), `validate_key_page` (K4 at page
//! level) and `KeyPageView::parse_with_kernels` (the in-place reader)
//! accept exactly the key pages G1's `parse_key_page` accepts, and reject
//! the others with `Error::Corruption`, never a panic, allocating at most
//! [`ALLOC_MAX`] bytes per call. When all accept, the view reads the same
//! entries as G1.
//!
//! The pages:
//! - **Built pages** of many shapes (`base_pages`): G1's fixtures (`t_mix`
//!   and friends), key-only and inline pages, large references, a 64-page
//!   group, `CONT` pages, a full page of 256, edge keys, every seq width,
//!   prefixes over 16 bytes.
//! - **Every byte, resealed:** for [`SWEEP_PAGES`] base pages, every offset
//!   below the checksum, three values each, with the checksum recomputed;
//!   400 random offsets on the other base pages.
//! - **Field mutations, resealed:** each header field and each column
//!   entry stepped by ±1 and ±8, set to 0 and to its maximum.
//! - **The hostile constructions of `g1_hostile.rs`** that are not single
//!   bytes, ported through G1's page encoder (`g1_util::encode_key_page`):
//!   entries out of order, a repeated `(key, seq)`, `SAME_KEY` on a
//!   different key or with a rising seq, kinds that disagree with `(C, O)`,
//!   257 entries, a 1,025-byte key, a seq above `MAX_SEQ`, large references
//!   with a 65,536-byte `len` or past the region, a 65,537-byte or empty
//!   `RunValue`.
//! - **The wrong context:** another object seed or id, another `page_no`,
//!   a `group_pages` the run passes, other `(C, O)`, no large region.
//! - **Seeded random mutations** of 2 to 6 bytes, resealed, and unresealed
//!   flips.
//!
//! On the lab corpus of `g1_parity`: the lab's hostile and review cases
//! were ported into `g1_hostile.rs` (slice 034) and the lab builder's pages
//! are G1's bytes at `S` = 0 (`g1_parity`), so the corpus here covers them
//! as page bytes; it does not link `gluon-lab` (see the slice report).
//!
//! Env: `GLUON_G2_SEEDS` (default 2) or `GLUON_G2_SEED`; `GLUON_G2_SWEEP`
//! (default 8) base pages swept byte by byte; `GLUON_G2_FUZZ` (default 60)
//! random mutations per base page per seed.

mod g1_util;
mod g2_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use g1_util::*;
use g2_util::*;

// ───────────────────────────── counting allocator ─────────────────────────────

/// Most bytes one `validate_key_page` or `parse_with_kernels` call may
/// allocate, whatever the page: G1's bound for its own parser
/// (`g1_hostile.rs`, `PARSE_ALLOC_MAX`).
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

/// Judges one page at every level: G1's verdict against K4's and the
/// view's. Returns whether G1 accepted.
fn judge(page: &PageBuf, page_no: u32, ctx: &TableContext, what: &dyn Fn() -> String) -> bool {
    let g1 = no_panic(|| parse_key_page(page, page_no, ctx))
        .unwrap_or_else(|e| panic!("{}: G1's parser panicked: {e}", what()));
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
            "{}: level {lv}: validate_key_page says {v:?}, G1 says {:?}",
            what(),
            g1.as_ref().map(|_| ())
        );
        if v.is_err() {
            assert!(
                is_corruption(&v),
                "{}: level {lv}: validate_key_page: {v:?}",
                what()
            );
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
            (Err(_), Err(_)) => assert!(
                is_corruption(&w),
                "{}: level {lv}: view: {:?}",
                what(),
                w.as_ref().map(|_| ())
            ),
            _ => panic!(
                "{}: level {lv}: the view says {:?}, G1 says {:?}",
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
    // G1's fixtures.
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
            "{}: G1 rejects a built page",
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
                "{}: G1 accepts a bad checksum",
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
/// with G1's page encoder: `(name, entries, (C, O))`.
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
    // §1.9: a non-zero padding byte in the last run page, with rhash
    // recomputed and the key page resealed. Every view rejects the run page
    // as G1 does; the key page itself stays valid.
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
    let d = parse_key_page(&page, base.page_no, &base.ctx).expect("G1 accepts the key page");
    assert!(
        is_corruption(&d.verify_run_page(1, &run_last)),
        "G1 rejects the padding"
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
