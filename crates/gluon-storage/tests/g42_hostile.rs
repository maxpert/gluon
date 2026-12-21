//! Slice 042, acceptance 1: every page-level hostile case of slice 034
//! (`g1_hostile.rs`), through the verification path the engine reads with
//! (`validate_key_page`, `KeyPageView::parse_with_kernels`,
//! `KeyPageView::verify_run_page`) at every SIMD level this CPU supports.
//!
//! `g1_hostile.rs` judges its cases through G1's scalar parser
//! (`parse_key_page`) only. Slice 035 ported part of them to the view at
//! every level (`g2_verdicts.rs`); this file ports every one whose verdict
//! is the page's own, each with the same bases and the same broken field
//! as its `g1_hostile.rs` test (named in each section). Each case goes
//! through `g42_util::judge_key`: the frozen reference verifier, G1 and
//! the engine at every level must agree, rejections must be
//! `Error::Corruption` and never a panic, and the case must be rejected
//! (its control accepted).
//!
//! Not here, because the verifier does not decide them:
//! - large directories and segments, `check` (`read_large`):
//!   `large_directory_and_segments`,
//!   `large_check_over_the_padded_directory_page_is_wrong`,
//!   `large_segment_padding_is_zero_even_with_matching_hashes` (the page
//!   itself stays valid: "large check off by one bit" is an accepted page
//!   below);
//! - rules between pages or against the index (`check_ref`,
//!   `check_after`, `check_first`, `CONT_PREV` on page 0, `CONT_NEXT` on
//!   the last page, the walk's frame class): `ref_*`,
//!   `get_requires_the_next_ref_after_cont_next`,
//!   `a_run_page_is_never_parsed_as_a_key_page`,
//!   `continuity_between_key_pages`, `check_after_*`, `check_first_*`, the
//!   last two cases of `key_page_trailer`; table v2's versions of these run
//!   at every level in `g3a_hostile.rs` (`assert_hostile`);
//! - the canonical cases that re-encode a whole page (`cp_len` 1 and 0,
//!   `seq_w` 2, 4 and 8 where 1 holds the span, one unclaimed key- or
//!   value-heap byte): `g2_verdicts.rs`
//!   (`canonical_constructions_same_verdict`) runs them at every level.
//! - `mutated_pages_with_valid_checksums_never_panic`: G1's fuzz;
//!   `g42_differential.rs` mutates pages at every level against the
//!   reference.

mod g1_util;
mod g2_util;
mod g42_util;

use g42_util::*;

// ───────────────────────────── judging ─────────────────────────────

#[track_caller]
fn reject(c: &PageCase, what: &str) {
    assert!(
        !judge_case(c, &|| format!("{}: {what}", c.name)),
        "{}: {what}: accepted",
        c.name
    );
}

#[track_caller]
fn accept(c: &PageCase, what: &str) {
    assert!(
        judge_case(c, &|| format!("{}: {what}", c.name)),
        "{}: {what}: the control is rejected",
        c.name
    );
}

/// `c` with key page bytes changed by `f` and resealed.
fn patched(c: &PageCase, f: impl FnOnce(&mut PageBuf, &Hdr)) -> PageCase {
    let mut out = c.clone();
    let h = hdr(&out.page);
    f(&mut out.page, &h);
    reseal(&mut out.page, out.ctx.seed);
    out
}

/// `c` read under another context.
fn with_ctx(c: &PageCase, f: impl FnOnce(&mut TableContext)) -> PageCase {
    let mut out = c.clone();
    f(&mut out.ctx);
    out
}

// ───────────────────────────── bases (g1_hostile.rs) ─────────────────────────────

/// Key page `p` of `r`, built under `c`.
fn key_page(name: &str, r: &GroupRegion, c: &BuilderConfig, p: u32) -> PageCase {
    region_cases(name, r, c)
        .into_iter()
        .find(|k| k.page_no == p)
        .unwrap_or_else(|| panic!("{name}: test bug: no key page {p}"))
}

fn t_mix() -> PageCase {
    let (_, c, r) = g1_util::named::t_mix();
    key_page("t_mix", &r, &c, 0)
}

fn t_inline() -> PageCase {
    let mut rng = SimRng::new(2);
    let mut m = Model::default();
    for k in [b"a", b"b", b"c", b"d", b"e"] {
        m.put(k, 5, Kind::Value, &value_bytes(&mut rng, 100));
    }
    let c = cfg_co(1024, 0);
    key_page("t_inline", &build(&m, &c, "t_inline"), &c, 0)
}

/// "a" inline 10 B, "b" large 65,537 B: a large region of 18 pages.
fn t_large() -> PageCase {
    let mut rng = SimRng::new(3);
    let mut m = Model::default();
    m.put(b"a", 5, Kind::Value, &value_bytes(&mut rng, 10));
    m.put(b"b", 6, Kind::Value, &value_bytes(&mut rng, 65_537));
    let c = cfg_co(1024, 0);
    let r = build(&m, &c, "t_large");
    assert_eq!(r.large_pages, 18, "t_large: large_pages");
    key_page("t_large", &r, &c, 0)
}

/// 33 values of 8,000 B: group 0 at 0 with 63 run pages, group 1 at 64.
fn t_two(p: u32) -> PageCase {
    let m = lens_model(&[8000; 33], 4);
    let c = cfg_co(1024, 0);
    key_page("t_two", &build(&m, &c, "t_two"), &c, p)
}

fn t_prefix() -> PageCase {
    let mut m = Model::default();
    for k in ["prefix/a1", "prefix/a2", "prefix/b3"] {
        m.put(k.as_bytes(), 1, Kind::Value, b"value");
    }
    let c = cfg_co(1024, 0);
    let r = build(&m, &c, "t_prefix");
    assert_eq!(hdr(&r.pages[0]).cp, 7, "t_prefix: cp_len");
    key_page("t_prefix", &r, &c, 0)
}

/// The context of a one-page table at `(C, O)` = (1,024, 0) with no large
/// region (`g1_hostile.rs` `one_page_ctx`).
fn one_page_ctx() -> TableContext {
    TableContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        cutoffs: cut(1024, 0),
        group_pages: 1,
        large_pages: 0,
        ilv: false,
        codec: gluon_storage::page::CodecContext::NONE,
    }
}

fn oe(key: &[u8], seq: Seq) -> OEntry {
    OEntry {
        key: key.to_vec(),
        seq,
        vk: ValueKind::Inline,
        same_key: false,
        value: Vec::new(),
        large_ref: None,
    }
}

/// `es` encoded by G1's oracle as key page 0 of a one-page table.
fn one_page(name: &str, es: &[OEntry]) -> PageCase {
    let (page, run) = encode_key_page(es, false, 0, ID.object_id, seed_of(&ID));
    assert!(run.is_empty(), "{name}: test bug: a run");
    PageCase {
        name: name.into(),
        page,
        page_no: 0,
        ctx: one_page_ctx(),
        run: Vec::new(),
    }
}

/// The canonical-form base of `g1_hostile.rs`: three keys, seqs, and the
/// inline values `value-0`..`value-2`.
fn spec3(keys: [&[u8]; 3], seqs: [Seq; 3]) -> PageCase {
    let es: Vec<OEntry> = (0..3)
        .map(|i| OEntry {
            value: format!("value-{i}").into_bytes(),
            ..oe(keys[i], seqs[i])
        })
        .collect();
    let name = String::from_utf8_lossy(&keys.join(&b' ')).into_owned();
    one_page(&name, &es)
}

fn abc() -> PageCase {
    spec3([b"alpha", b"bravo", b"charlie"], [10, 12, 14])
}

// ───────────────────────────── run_pages, HAS_RUN, flags ─────────────────────────────

#[test]
fn run_pages_out_of_range_or_disagreeing_with_rend() {
    let base = t_mix();
    accept(&base, "control");
    for (v, what) in [
        (65u16, "run_pages = 65"),
        (3, "run_pages one more than ceil(rend[n-1] / 4096)"),
        (1, "run_pages one less"),
        (0, "run_pages 0 with HAS_RUN"),
        (u16::MAX, "run_pages = 65,535"),
    ] {
        reject(&patched(&base, |b, _| put16(b, 0x16, v)), what);
    }
    // g1_hostile `run_pages_one_more_than_ceil_on_a_group_that_is_not_last`.
    let roomy = with_ctx(&base, |x| x.group_pages = 100);
    accept(&roomy, "control, group_pages 100");
    reject(
        &patched(&roomy, |b, _| put16(b, 0x16, 3)),
        "run_pages = ceil + 1, group not last",
    );
}

#[test]
fn has_run_must_match_kind_4() {
    reject(
        &patched(&t_mix(), |b, h| put16(b, 0x02, h.flags & !HAS_RUN)),
        "HAS_RUN clear with a kind 4",
    );
    let base = t_inline();
    accept(&base, "control");
    reject(
        &patched(&base, |b, h| put16(b, 0x02, h.flags | HAS_RUN)),
        "HAS_RUN set with no kind 4",
    );
}

#[test]
fn flags_must_agree_with_the_entries() {
    for bit in 7..16 {
        reject(
            &patched(&t_mix(), |b, h| put16(b, 0x02, h.flags | (1 << bit))),
            &format!("unknown flag bit {bit}"),
        );
    }
    for (bit, name) in [
        (UNIQUE_KEYS, "UNIQUE_KEYS"),
        (ALL_PLAIN, "ALL_PLAIN"),
        (HAS_TOMBSTONE, "HAS_TOMBSTONE"),
        (HAS_LARGE, "HAS_LARGE"),
    ] {
        for base in [t_mix(), t_inline(), t_large()] {
            reject(
                &patched(&base, |b, h| put16(b, 0x02, h.flags ^ bit)),
                &format!("{name} toggled"),
            );
        }
    }
}

// ───────────────────────────── rend ─────────────────────────────

#[test]
fn rend_cases() {
    // rend_decreasing, rend_step_on_a_tombstone_or_an_inline_value,
    // rend_last_is_u32_max.
    let base = t_mix();
    reject(
        &patched(&base, |b, h| put32(b, h.rend_off + 4 * 3, 1400)),
        "rend decreasing",
    );
    reject(
        &patched(&base, |b, h| put32(b, h.rend_off + 4 * 2, 1600)),
        "rend step on a Tombstone",
    );
    reject(
        &patched(&base, |b, h| put32(b, h.rend_off, 10)),
        "rend step on an inline Value",
    );
    reject(
        &patched(&base, |b, h| put32(b, h.rend_off + 4 * (h.n - 1), u32::MAX)),
        "rend[n-1] = u32::MAX",
    );
    // rend_step_of_65537: C = 0, "a" run 2 B, "b" run 65,536 B.
    let mut rng = SimRng::new(5);
    let mut m = Model::default();
    m.put(b"a", 1, Kind::Value, &value_bytes(&mut rng, 2));
    m.put(b"b", 2, Kind::Value, &value_bytes(&mut rng, 65_536));
    let co = cfg_co(0, 0);
    let base = key_page("rend step", &build(&m, &co, "rend step"), &co, 0);
    accept(&base, "control");
    reject(
        &patched(&base, |b, h| {
            assert_eq!(rend(b, h, 0), 2, "test bug: rend[0]");
            put32(b, h.rend_off, 1)
        }),
        "rend step of 65,537",
    );
}

// ───────────────────────────── offsets and zeros ─────────────────────────────

#[test]
fn section_offsets_off_by_8() {
    for base in [t_mix(), t_inline()] {
        for (field, fname) in [
            (0x0Ausize, "seq_off"),
            (0x0C, "vend_off"),
            (0x0E, "kheap_off"),
            (0x12, "vheap_off"),
            (0x2C, "rend_off"),
            (0x2E, "rhash_off"),
        ] {
            if le16(&base.page, field) == 0 {
                continue;
            }
            for delta in [8i32, -8] {
                reject(
                    &patched(&base, |b, _| {
                        let v = le16(b, field) as i32 + delta;
                        put16(b, field, v as u16)
                    }),
                    &format!("{fname} {delta:+}"),
                );
            }
        }
    }
    for field in [0x2Cusize, 0x2E] {
        reject(
            &patched(&t_inline(), |b, h| put16(b, field, h.kheap_off as u16)),
            &format!("offset {field:#x} non-zero without HAS_RUN"),
        );
    }
}

#[test]
fn non_zero_byte_after_rhash_or_between_sections() {
    let base = t_mix();
    reject(
        &patched(&base, |b, h| {
            let at = h.rhash_off + 8 * h.run_pages;
            assert!(at < PAYLOAD_END);
            b[at] = 1;
        }),
        "non-zero byte between rhash and 0xFE8",
    );
    reject(
        &patched(&base, |b, _| b[PAYLOAD_END - 1] = 0x80),
        "non-zero byte just before 0xFE8",
    );
    reject(
        &patched(&base, |b, h| {
            let at = h.vheap_off + h.vheap_len;
            assert!(at < h.rhash_off, "test bug: no gap before rhash");
            b[at] = 1;
        }),
        "non-zero byte between the value heap and rhash",
    );
}

#[test]
fn a_consistent_group_of_65_run_pages_is_rejected_by_the_cap_only() {
    let mut rng = SimRng::new(65);
    let page = |lens: &[usize], rng: &mut SimRng| {
        let es: Vec<OEntry> = lens
            .iter()
            .enumerate()
            .map(|(i, &len)| OEntry {
                vk: ValueKind::Run,
                value: value_bytes(rng, len),
                ..oe(&[b'a' + i as u8], 100 + i as u64)
            })
            .collect();
        let (page, run) = encode_key_page(&es, false, 0, ID.object_id, seed_of(&ID));
        PageCase {
            name: format!("{} run values", lens.len()),
            page,
            page_no: 0,
            ctx: TableContext {
                group_pages: 100,
                ..one_page_ctx()
            },
            run: run_pages_of(&run),
        }
    };
    let ok = page(&[65_536; 4], &mut rng);
    assert_eq!(hdr(&ok.page).run_pages, 64, "test bug: run_pages");
    accept(&ok, "control: a 64-page run");
    let bad = page(&[65_536, 65_536, 65_536, 65_536, 2000], &mut rng);
    assert_eq!(hdr(&bad.page).run_pages, 65, "test bug: run_pages");
    reject(&bad, "a consistent 65-page run");
}

// ───────────────────────────── canonical form ─────────────────────────────

#[test]
fn canonical_ilevel_aux_and_seq_w() {
    accept(&abc(), "control");
    reject(
        &patched(&abc(), |b, _| b[0x09] = 1),
        "ilevel 1 on a key page",
    );
    reject(
        &patched(&abc(), |b, _| put32(b, 0x28, 7)),
        "aux 7 on a key page",
    );
    reject(&patched(&abc(), |b, _| b[0x08] = 3), "seq_w 3");
}

#[test]
fn canonical_heads_kinds_and_tags() {
    let base = spec3([b"k1", b"k2", b"k3"], [10, 12, 14]);
    accept(&base, "control");
    reject(
        &patched(&base, |b, _| {
            let stored =
                ((u32::from_be_bytes([b'1', 0x01, 0, 0]) ^ 0x8000_0000) as i32).to_le_bytes();
            b[0x80..0x84].copy_from_slice(&stored);
        }),
        "head byte 1 non-zero with 1 valid head byte",
    );
    let base = spec3([b"k1111111", b"k2222222", b"k3333333"], [10, 12, 14]);
    accept(&base, "control");
    reject(
        &patched(&base, |b, _| {
            let go = 0x80;
            let stored =
                ((u32::from_be_bytes([b'2', b'2', b'2', 0]) ^ 0x8000_0000) as i32).to_le_bytes();
            b[go + 4..go + 8].copy_from_slice(&stored);
            b[go + 0x70 + 1] = 1 << 3;
            b[go + 0x40 + 1] = tag(key_hash(b"k222222"));
        }),
        "3 valid head bytes and a suffix",
    );
    for hc in [5u8, 6, 7] {
        reject(
            &patched(&abc(), |b, _| {
                let at = kinds_at(1);
                b[at] = (b[at] & !0x38) | (hc << 3);
            }),
            &format!("head-count field {hc}"),
        );
    }
    reject(
        &patched(&abc(), |b, _| b[kinds_at(1)] |= 0x40),
        "kinds bit 6",
    );
    reject(
        &patched(&abc(), |b, _| b[0x80 + 0x40 + 1] ^= 0x01),
        "tag of entry 1 off by one bit",
    );
}

#[test]
fn canonical_seq_base_and_max_are_entry_seqs() {
    // seq_base 9: every delta one more, so the span and width stay.
    reject(
        &patched(&abc(), |b, h| {
            put64(b, 0x18, 9);
            for i in 0..3 {
                b[h.seq_off + i] += 1;
            }
        }),
        "seq_base below every seq",
    );
    reject(
        &patched(&abc(), |b, _| put64(b, 0x20, 15)),
        "seq_max above every seq",
    );
    let top = spec3(
        [b"alpha", b"bravo", b"charlie"],
        [MAX_SEQ - 2, MAX_SEQ - 1, MAX_SEQ],
    );
    accept(&top, "control: seq_max = MAX_SEQ");
    reject(
        &patched(&top, |b, _| {
            put64(b, 0x18, MAX_SEQ - 1);
            put64(b, 0x20, MAX_SEQ + 1);
        }),
        "seq_max above MAX_SEQ",
    );
    reject(
        &patched(&abc(), |b, _| put64(b, 0x18, u64::MAX - 1)),
        "seq_base near u64::MAX",
    );
}

#[test]
fn canonical_cp_len_is_exact() {
    let base = spec3([b"pa1", b"pa2", b"pa3"], [10, 12, 14]);
    accept(&base, "control");
    reject(
        &patched(&base, |b, _| put16(b, 0x06, 3)),
        "cp_len above kheap_len",
    );
    let long = spec3([b"alpha-key", b"bravo-key", b"charlie-key"], [10, 12, 14]);
    accept(&long, "control");
    reject(
        &patched(&long, |b, _| {
            assert_eq!(le16(b, 0x80 + 0x50), 5, "test bug: kend[0]");
            put16(b, 0x06, 6)
        }),
        "cp_len above kend[0]",
    );
    reject(&patched(&base, |b, _| put16(b, 0x06, 1025)), "cp_len 1,025");
}

#[test]
fn canonical_unused_lanes_and_hints() {
    for (at, v, what) in [
        (kinds_at(5), 0x04u8, "non-zero kinds byte in an unused lane"),
        (
            kinds_at(15),
            0x80,
            "SAME_KEY in an unused lane's kinds byte",
        ),
        (0x80 + 0x40 + 7, 0x01, "non-zero tag in an unused lane"),
        (0x80 + 4 * 9, 0x00, "unused lane head not FF FF FF 7F"),
        (0x80 + 0x50 + 2 * 4, 0x00, "unused lane kend not kheap_len"),
        (0x40 + 4 * 3, 0x00, "hint 3 (no group) not FF FF FF 7F"),
        (0x40, 0x00, "hint 0 not the group's last head"),
    ] {
        reject(&patched(&abc(), |b, _| b[at] = v), what);
    }
}

#[test]
fn header_basics() {
    for (at, v, what) in [
        (0x00usize, 0x01u8, "layout 0x01"),
        (0x00, 0x03, "layout 0x03"),
        (0x01, 0x01, "kind 1 (index) on a key page"),
        (0x01, 0x02, "kind 2"),
    ] {
        reject(&patched(&abc(), |b, _| b[at] = v), what);
    }
    for (n, what) in [(0u16, "n = 0"), (257, "n = 257"), (u16::MAX, "n = 65,535")] {
        reject(&patched(&abc(), |b, _| put16(b, 0x04, n)), what);
    }
}

// ───────────────────────────── kinds against (C, O) ─────────────────────────────

/// `m` built at `(bc, bo)`, read under `(rc, ro)`.
fn reread(m: &Model, (bc, bo): (usize, usize), (rc, ro): (usize, usize), what: &str) {
    let co = cfg_co(bc, bo);
    let base = key_page(what, &build(m, &co, what), &co, 0);
    accept(&base, "control");
    reject(&with_ctx(&base, |x| x.cutoffs = cut(rc, ro)), what);
}

#[test]
fn kinds_must_agree_with_lengths_under_c_and_o() {
    let mut rng = SimRng::new(6);
    for cc in [1usize, 100, 512, 1024, 2047] {
        let mut m = Model::default();
        m.put(b"k", 1, Kind::Value, &value_bytes(&mut rng, cc + 1));
        reread(
            &m,
            (cc + 1, 0),
            (cc, 0),
            &format!("an inline value of C + 1 = {}", cc + 1),
        );
        let mut m = Model::default();
        m.put(b"k", 1, Kind::Value, &value_bytes(&mut rng, cc));
        reread(&m, (cc - 1, 0), (cc, 0), &format!("a RunValue of C = {cc}"));
    }
    let mut m = Model::default();
    m.put(b"k", 2, Kind::Value, &value_bytes(&mut rng, 10));
    m.put(b"k", 1, Kind::Value, &value_bytes(&mut rng, 10));
    reread(&m, (100, 100), (100, 0), "an inline old version at O = 0");
    reread(
        &m,
        (100, 0),
        (100, 100),
        "a 10-byte RunValue old version at O = 100",
    );
}

#[test]
fn kind_codes_2_5_6_7() {
    for code in [2u8, 5, 6, 7] {
        for entry in [0usize, 1, 2] {
            reject(
                &patched(&t_mix(), |b, _| {
                    let at = kinds_at(entry);
                    b[at] = (b[at] & !0x07) | code
                }),
                &format!("kind code {code} on entry {entry}"),
            );
        }
    }
}

// ───────────────────────────── value slots and large references ─────────────────────────────

#[test]
fn value_slots() {
    // large_slot_of_15_bytes, large_slot_past_the_value_heap.
    let base = t_large();
    accept(&base, "control");
    reject(
        &patched(&base, |b, h| {
            assert_eq!(vend(b, h, 0), 10, "test bug: vend[0]");
            put16(b, h.vend_off, 11)
        }),
        "a 15-byte large slot",
    );
    reject(
        &patched(&base, |b, h| {
            assert_eq!((vend(b, h, 1), h.vheap_len), (26, 26), "test bug: vheap");
            put16(b, h.vend_off, 11);
            put16(b, h.vend_off + 2, 27);
        }),
        "a large slot ending past the value heap",
    );
    // tombstone_with_a_one_byte_slot.
    let mut m = Model::default();
    m.put(b"a", 5, Kind::Value, b"xyz");
    m.put(b"b", 6, Kind::Tombstone, &[]);
    let co = cfg_co(1024, 0);
    let base = key_page("tombstone slot", &build(&m, &co, "tomb"), &co, 0);
    accept(&base, "control");
    reject(
        &patched(&base, |b, h| put16(b, h.vend_off, 2)),
        "a tombstone with a 1-byte slot",
    );
    // run_value_with_a_one_byte_slot.
    let mut rng = SimRng::new(9);
    let mut m = Model::default();
    m.put(b"a", 5, Kind::Value, &value_bytes(&mut rng, 100));
    m.put(b"b", 6, Kind::Value, &value_bytes(&mut rng, 1500));
    let base = key_page("run slot", &build(&m, &co, "run slot"), &co, 0);
    accept(&base, "control");
    reject(
        &patched(&base, |b, h| put16(b, h.vend_off, 99)),
        "a RunValue with a 1-byte slot",
    );
    // large_slot_of_17_bytes.
    let mut rng = SimRng::new(3);
    let mut m = Model::default();
    m.put(b"a", 6, Kind::Value, &value_bytes(&mut rng, 65_537));
    m.put(b"b", 5, Kind::Value, &value_bytes(&mut rng, 10));
    let base = key_page("17-byte slot", &build(&m, &co, "17"), &co, 0);
    accept(&base, "control");
    reject(
        &patched(&base, |b, h| {
            assert_eq!(vend(b, h, 0), 16, "test bug: vend[0]");
            put16(b, h.vend_off, 17)
        }),
        "a 17-byte large slot",
    );
}

#[test]
fn large_reference_fields() {
    // large_reference_fields, large_len_65536_is_rejected_by_the_parser,
    // large_extent_one_page_past_the_region.
    let base = t_large();
    let slot = |b: &[u8], h: &Hdr| h.vheap_off + vend(b, h, 0);
    for (len, what) in [
        (65_536u32, "large len 65,536"),
        (1, "large len 1"),
        (67_108_865, "large len 64 MiB + 1"),
        (u32::MAX, "large len u32::MAX"),
        (65_537 + 4096, "an extent one page past large_pages"),
    ] {
        reject(
            &patched(&base, |b, h| {
                let at = slot(&b[..], h);
                put32(b, at + 4, len)
            }),
            what,
        );
    }
    accept(
        &patched(&base, |b, h| {
            let at = slot(&b[..], h);
            put32(b, at + 4, 65_537)
        }),
        "control: large len 65,537",
    );
    for (first, what) in [
        (1u32, "extent ends past large_pages"),
        (18, "first_page = large_pages"),
        (u32::MAX, "first_page = u32::MAX"),
    ] {
        reject(
            &patched(&base, |b, h| {
                let at = slot(&b[..], h);
                put32(b, at, first)
            }),
            what,
        );
    }
    // The page does not check `check` (read_large does): the page stays
    // valid at every level.
    accept(
        &patched(&base, |b, h| {
            let at = slot(&b[..], h) + 8;
            b[at] ^= 1
        }),
        "large check off by one bit (a page-level accept)",
    );
}

#[test]
fn prefix16_wrong_byte_or_past_cp_len() {
    let base = t_prefix();
    accept(&base, "control");
    for i in [0usize, 6] {
        reject(
            &patched(&base, |b, _| b[0x30 + i] ^= 0x01),
            &format!("prefix16 byte {i} wrong"),
        );
    }
    for i in [7usize, 15] {
        reject(
            &patched(&base, |b, _| b[0x30 + i] = 0x01),
            &format!("prefix16 byte {i} non-zero past cp_len"),
        );
    }
}

// ───────────────────────────── group position, trailer, identity ─────────────────────────────

#[test]
fn run_passes_group_pages() {
    let base = t_mix();
    accept(&base, "control");
    reject(
        &with_ctx(&base, |x| x.group_pages = 2),
        "the run passes group_pages",
    );
    reject(&with_ctx(&base, |x| x.group_pages = 0), "group_pages 0");
}

#[test]
fn key_page_trailer() {
    let base = t_two(64);
    accept(&base, "control: key page 64");
    for (at, v, what) in [
        (0xFF0usize, 3u8, "page_no wrong"),
        (0xFF4, 2, "page_type 2"),
        (0xFF4, 5, "page_type 5"),
        (0xFF5, 1, "codec 1"),
        (0xFF6, 1, "reserved non-zero"),
        (0xFE8, 0x55, "object_id wrong"),
    ] {
        reject(&patched(&base, |b, _| b[at] = v), what);
    }
    let mut c = base.clone();
    c.page[0x10] ^= 1;
    reject(&c, "checksum mismatch");
    let mut c = base.clone();
    c.page_no = 63;
    reject(&c, "read at another page_no");
}

#[test]
fn wrong_object_identity_fails_the_key_page() {
    let base = t_mix();
    for f in 0..4 {
        let mut id = ID;
        match f {
            0 => id.store_uuid[15] ^= 1,
            1 => id.origin_shard ^= 1,
            2 => id.nonce ^= 1,
            _ => id.object_id ^= 1,
        }
        reject(
            &with_ctx(&base, |x| {
                x.object_id = id.object_id;
                x.seed = seed_of(&id);
            }),
            &format!("read as {id:?}"),
        );
    }
}

#[test]
fn every_single_byte_flip_is_corruption() {
    // Unresealed: the checksum (or, past 4,088, the checksum field itself).
    for (base, step) in [(t_mix(), 1usize), (t_large(), 3)] {
        for at in (0..PAGE_SIZE).step_by(step) {
            let mut c = base.clone();
            c.page[at] ^= 1 << (at % 8);
            reject(&c, &format!("byte {at:#05x} flipped"));
        }
    }
}

// ───────────────────────────── run pages ─────────────────────────────

/// Run page `j` of `c` must be `Corruption` at every level (and the key
/// page accepted): `judge_key` compares each run page's verdict with the
/// reference's and G1's.
#[track_caller]
fn reject_run_page(c: &PageCase, j: usize, what: &str) {
    accept(c, what);
    for k in levels() {
        let v = KeyPageView::parse_with_kernels(&c.page, c.page_no, &c.ctx, k)
            .unwrap_or_else(|e| panic!("{what}: level {}: {e}", k.level()));
        let got = v.verify_run_page(j as u32, &c.run[j]);
        assert!(
            matches!(got, Err(Error::Corruption(_))),
            "{what}: level {}: run page {j}: {got:?}",
            k.level()
        );
    }
}

#[test]
fn run_page_flipped_value_byte() {
    for (j, at) in [(0usize, 0usize), (0, 4095), (1, 100), (1, 2403)] {
        let mut c = t_mix();
        c.run[j][at] ^= 0x04;
        reject_run_page(&c, j, &format!("run page {j} byte {at} flipped"));
    }
}

#[test]
fn run_page_non_zero_padding_with_matching_rhash() {
    for at in [2404usize, 4095] {
        let mut c = t_mix();
        c.run[1][at] = 0x01;
        let h = hdr(&c.page);
        put64(&mut c.page, h.rhash_off + 8, run_hash(&c.run[1]));
        reseal(&mut c.page, c.ctx.seed);
        reject_run_page(
            &c,
            1,
            &format!("run padding byte {at} non-zero, rhash matching"),
        );
    }
}

#[test]
fn run_pages_swapped() {
    let mut c = t_mix();
    c.run.swap(0, 1);
    reject_run_page(&c, 0, "two run pages of one group swapped: page 0");
    reject_run_page(&c, 1, "two run pages of one group swapped: page 1");
    let base = t_two(0);
    let other = t_two(64);
    let mut c = base.clone();
    c.run[0] = other.page;
    reject_run_page(&c, 0, "a key page of another group as run page 0");
}

// ───────────────────────────── constructed pages ─────────────────────────────

#[test]
fn n_of_257_on_an_otherwise_consistent_page() {
    let keys = |n: usize| -> Vec<OEntry> {
        (0..n)
            .map(|i| oe(format!("k{i:03}").as_bytes(), 5))
            .collect()
    };
    accept(&one_page("256 entries", &keys(256)), "control: n = 256");
    reject(
        &one_page("257 entries", &keys(257)),
        "n = 257, every other field consistent",
    );
}

#[test]
fn key_of_1025_bytes_with_cp_len_0() {
    accept(
        &one_page("1,024-byte key", &[oe(&[b'a'; 1024], 5), oe(b"b", 5)]),
        "control",
    );
    let bad = one_page("1,025-byte key", &[oe(&[b'a'; 1025], 5), oe(b"b", 5)]);
    assert_eq!(hdr(&bad.page).cp, 0, "test bug: cp_len");
    reject(&bad, "a 1,025-byte key, cp_len 0");
}

#[test]
fn seq_max_above_max_seq_at_page_level() {
    let page = |top: u64| {
        one_page(
            &format!("top {top}"),
            &[
                oe(b"alpha", top - 2),
                oe(b"bravo", top - 1),
                oe(b"charlie", top),
            ],
        )
    };
    accept(&page(MAX_SEQ), "control: seq_max = MAX_SEQ");
    let bad = page(MAX_SEQ + 1);
    assert_eq!(hdr(&bad.page).seq_max, MAX_SEQ + 1, "test bug: seq_max");
    reject(&bad, "seq_max = MAX_SEQ + 1");
}

#[test]
fn same_key_rules() {
    // same_key_on_entry_0_must_equal_cont_prev.
    let base = one_page("alpha bravo", &[oe(b"alpha", 7), oe(b"bravo", 8)]);
    accept(&base, "control");
    reject(
        &patched(&base, |b, _| b[kinds_at(0)] |= SAME_KEY),
        "SAME_KEY on entry 0, CONT_PREV clear",
    );
    reject(
        &patched(&base, |b, h| put16(b, 0x02, h.flags | CONT_PREV)),
        "CONT_PREV, entry 0's SAME_KEY clear",
    );
    // equal_key_and_seq_twice_in_a_page.
    let mut es = [oe(b"alpha", 7), oe(b"alpha", 6)];
    es[1].same_key = true;
    accept(&one_page("seq 7 then 6", &es), "control");
    es[1].seq = 7;
    reject(&one_page("(alpha, 7) twice", &es), "(alpha, 7) twice");
    // same_key_on_a_different_key.
    let mut es = [oe(b"alpha", 7), oe(b"bravo", 6)];
    accept(&one_page("alpha bravo", &es), "control");
    es[1].same_key = true;
    reject(
        &one_page("SAME_KEY on bravo", &es),
        "SAME_KEY on a different key",
    );
}
