//! Slice IL1 (design 06 revision 7, §I.2.3 rules I1–I4, §I.8): hostile ILV
//! key pages, and the differential of both parsers on random and mutated
//! pages.
//!
//! **One hostile page per clause.** Each test pairs a valid page (its
//! "twin") with pages that break one clause of I1–I4 and nothing else: the
//! independent encoder of `tests/ilv_page_util` derives every other field
//! from the broken one and seals the page, so the checksum passes and the
//! clause is what must reject it. Each hostile page is judged by
//! `parse_key_page` and, at every SIMD level, by `validate_key_page` and
//! `KeyPageView::parse_with_kernels`: all must reject it with `Corruption`,
//! none may panic, and they must agree. The twin must be accepted by all
//! of them, so a parser that rejects every `FLAG_ILV` page fails here.
//!
//! Unless a test says otherwise the context is an ILV table (`ilv: true`)
//! of 1,000 group pages, so no clause but the one under test can fire.
//!
//! **The differential.** Random valid ILV pages (seeded through `SimRng`)
//! and mutations of them (a bit flipped and resealed, a header or head
//! field set to a boundary value, a zeroed tail as the stand-in for a
//! truncated page, a flip left unsealed) get the same verdict from both
//! parsers and every kernel level, never a panic; every valid page is
//! accepted under `ilv: true` and rejected under `ilv: false`; on a page
//! all accept, the ILV range and the entries agree. Seeds:
//! `GLUON_IL1_SEEDS` (default 16), or `GLUON_IL1_SEED` to replay one.
//! Every failure names its seed.

mod ilv_page_util;

use ilv_page_util::*;

// ───────────────────────────── base pages ─────────────────────────────

/// Group pages of the default hostile context.
const WIDE: u32 = 1000;

fn wide() -> TableContext {
    ctx(true, WIDE)
}

fn runs_entries(prefix: &str, lens: &[usize], seq0: u64) -> Vec<Ent> {
    let mut g = Mix(0x6057 ^ seq0);
    let mut es = Vec::new();
    for (i, &len) in lens.iter().enumerate() {
        es.push(ent(
            format!("{prefix}/{:03}", 2 * i).as_bytes(),
            seq0 + 2 * i as u64,
            V::Inline(g.bytes(7)),
        ));
        es.push(ent(
            format!("{prefix}/{:03}", 2 * i + 1).as_bytes(),
            seq0 + 2 * i as u64 + 1,
            V::Run(g.bytes(len)),
        ));
    }
    es
}

/// `head > 0`: `p` = 3, `base` = 2, `head` = 1,000, `covered` = 3,
/// `run_pages` = 2.
fn tail() -> PageSpec {
    PageSpec::new(3, runs_entries("h/tail", &[5000, 3000, 513], 10)).at(1, 1000)
}

/// `head == 0`: `p` = 5, `base` = 6, `covered` = `run_pages` = 2.
fn head0() -> PageSpec {
    PageSpec::new(5, runs_entries("h/head0", &[600, 1500, 4000, 700], 20)).at(0, 0)
}

/// The whole range inside the carried page: `p` = 8, `base` = 6, `covered`
/// = 1, `run_pages` = 0 (with `HAS_RUN`).
fn carried_only() -> PageSpec {
    PageSpec::new(8, runs_entries("h/carried", &[513, 600], 30)).at(2, 2000)
}

/// `FLAG_ILV` without `HAS_RUN`: no head, no `rhash`, `run_pages` 0.
fn norun(lean: bool) -> PageSpec {
    let mut es = vec![
        ent(
            b"h/norun/000",
            40,
            V::Inline(if lean { vec![] } else { b"abc".to_vec() }),
        ),
        ent(b"h/norun/001", 41, V::Tomb),
        ent(b"h/norun/002", 42, V::Inline(vec![])),
    ];
    es.push(ent(&[0xFF; 6], 43, V::Tomb));
    let mut s = PageSpec::new(4, es);
    s.lean = lean;
    s
}

/// A `NO_VEND` variant of `s`: inline values emptied, `lean` set.
fn lean(mut s: PageSpec) -> PageSpec {
    for e in &mut s.entries {
        if let V::Inline(v) = &mut e.v {
            v.clear();
        }
    }
    s.lean = true;
    s
}

fn with_run_bases() -> Vec<(&'static str, PageSpec)> {
    vec![
        ("head > 0", tail()),
        ("head == 0", head0()),
        ("carried page only", carried_only()),
        ("head > 0, NO_VEND", lean(tail())),
        ("head == 0, NO_VEND", lean(head0())),
    ]
}

/// The twin is accepted under `ok_ctx`, then every hostile page is
/// rejected under `bad_ctx`.
#[track_caller]
fn pair(
    what: &str,
    twin: &PageSpec,
    ok_ctx: &TableContext,
    bad: &[(String, PageSpec)],
    bad_ctx: &TableContext,
) {
    let t = encode(twin);
    accept(
        &t.page,
        twin.page_no,
        ok_ctx,
        &format!("{what}: the valid twin"),
    );
    for (name, s) in bad {
        let e = encode(s);
        reject(&e.page, s.page_no, bad_ctx, &format!("{what}: {name}"));
    }
}

/// [`pair`] with both contexts [`wide`].
#[track_caller]
fn hostile(what: &str, twin: &PageSpec, bad: Vec<(String, PageSpec)>) {
    pair(what, twin, &wide(), &bad, &wide());
}

// ───────────────────────────── I1 ─────────────────────────────

/// I1: a key page with `FLAG_ILV` in a table whose footer lacks
/// `ILV_TABLE` (`ilv: false`) is `Corruption`.
#[test]
fn i1_flag_without_the_footer_bit() {
    let mut cases = with_run_bases();
    cases.push(("no run", norun(false)));
    cases.push(("no run, NO_VEND", norun(true)));
    for (what, s) in cases {
        let e = encode(&s);
        accept(
            &e.page,
            s.page_no,
            &wide(),
            &format!("{what}: under ilv: true"),
        );
        reject(
            &e.page,
            s.page_no,
            &ctx(false, WIDE),
            &format!("{what}: FLAG_ILV under ilv: false"),
        );
    }
}

/// I1, the reverse: a key page without `FLAG_ILV` in a table whose footer
/// has `ILV_TABLE` is `Corruption` (a runs table's page, valid under `ilv:
/// false`, with and without a run and `NO_VEND`).
#[test]
fn i1_footer_bit_without_the_flag() {
    let mut cases = with_run_bases();
    cases.push(("no run", norun(false)));
    cases.push(("no run, NO_VEND", norun(true)));
    for (what, mut s) in cases {
        s.ilv = false;
        let e = encode(&s);
        accept(
            &e.page,
            s.page_no,
            &ctx(false, WIDE),
            &format!("{what}: a runs page under ilv: false"),
        );
        reject(
            &e.page,
            s.page_no,
            &wide(),
            &format!("{what}: a runs page under ilv: true"),
        );
    }
}

/// I1: index pages never have `FLAG_ILV`, in an ILV table or not.
#[test]
fn i1_bit_7_on_an_index_page() {
    let index = |extra: u16| {
        let mut s = PageSpec::new(
            70,
            vec![
                ent(b"idx/a", 9, V::Inline(vec![0, 2])),
                ent(b"idx/m", 8, V::Inline(vec![3, 2])),
                ent(b"idx/z", 7, V::Inline(vec![0, 2])),
            ],
        );
        s.ilv = false;
        s.index = Some((0, 0));
        s.extra_flags = extra;
        encode(&s).page
    };
    for ilv in [false, true] {
        let cx = ctx(ilv, WIDE);
        assert!(
            judge_index(&index(0), 70, 0, &cx, "index page"),
            "test bug: the valid index page is rejected (ilv: {ilv})"
        );
        assert!(
            !judge_index(&index(FLAG_ILV), 70, 0, &cx, "index page with bit 7"),
            "an index page with FLAG_ILV is accepted (ilv: {ilv})"
        );
    }
}

// ───────────────────────────── I2 ─────────────────────────────

/// I2: `head` < 4,096. A head of 4,096 or more (the covered count, the
/// own pages and `rhash` follow the head, so only this clause breaks).
#[test]
fn i2_head_at_or_above_4096() {
    let twin = tail().at(1, 4095);
    let bad = [4096u16, 4097, 8191, 0xFFFF]
        .into_iter()
        .map(|h| (format!("head {h}"), tail().at(1, h)))
        .collect();
    hostile("head >= 4096", &twin, bad);
}

/// I2: the reserved `u16` of the head is 0.
#[test]
fn i2_reserved_word_non_zero() {
    for (what, base) in [("head > 0", tail()), ("head == 0", head0())] {
        let bad = [1u16, 0x8000, 0xFFFF]
            .into_iter()
            .map(|r| {
                let mut s = base.clone();
                s.reserved = r;
                (format!("reserved {r:#x}"), s)
            })
            .collect();
        hostile(&format!("reserved word, {what}"), &base, bad);
    }
}

/// I2: with `head > 0`, `1 ≤ p − base`: `base` at `p` is `Corruption`.
#[test]
fn i2_base_at_p_with_a_head() {
    let mut s = tail();
    s.base = s.page_no;
    hostile("base at p", &tail(), vec![("base = p".into(), s)]);
}

/// I2: with `head > 0`, `p − base ≤ 16`: `base` 17 back is `Corruption`
/// (16 back is the twin).
#[test]
fn i2_base_17_back() {
    let at = |back: u32| {
        let mut s = tail();
        s.page_no = 40;
        s.at(back, 1000)
    };
    hostile(
        "base 17 back",
        &at(16),
        vec![("p − base = 17".into(), at(17))],
    );
}

/// I2: with `head > 0`, `base` after `p` is `Corruption`, including a
/// `base` above `p` whose wrapping `p − base` would fall in 1..=16.
#[test]
fn i2_base_after_p_with_a_head() {
    let bad = [4u32, 5, 19, u32::MAX, u32::MAX - 12]
        .into_iter()
        .map(|b| {
            let mut s = tail();
            s.base = b;
            (format!("p = 3, base = {b}"), s)
        })
        .collect();
    hostile("base after p", &tail(), bad);
}

/// I2: with `head == 0`, `base == p + 1`.
#[test]
fn i2_base_not_p_plus_1_with_head_0() {
    let p = head0().page_no;
    let bad = [p, p + 2, p - 1, 0, u32::MAX, p + 17]
        .into_iter()
        .map(|b| {
            let mut s = head0();
            s.base = b;
            (format!("p = {p}, head 0, base = {b}"), s)
        })
        .collect();
    hostile("base != p + 1 with head 0", &head0(), bad);
}

/// I2: `run_pages == covered − (head > 0 ? 1 : 0)`: one more or one fewer
/// is `Corruption`.
#[test]
fn i2_run_pages_off_by_one() {
    for (what, base) in with_run_bases() {
        let rule = base.rule_run_pages();
        let mut bad = Vec::new();
        for rp in [rule.checked_sub(1), Some(rule + 1)].into_iter().flatten() {
            let mut s = base.clone();
            s.run_pages = Some(rp as u16);
            bad.push((format!("run_pages {rp} (rule {rule})"), s));
        }
        hostile(&format!("run_pages off by one, {what}"), &base, bad);
    }
}

/// I2: without `HAS_RUN`, `run_pages == 0`.
#[test]
fn i2_run_pages_without_a_run() {
    for lean in [false, true] {
        let bad = [1u16, 2, 64]
            .into_iter()
            .map(|rp| {
                let mut s = norun(lean);
                s.run_pages = Some(rp);
                (format!("run_pages {rp}"), s)
            })
            .collect();
        hostile(&format!("no run (NO_VEND {lean})"), &norun(lean), bad);
    }
}

/// I2: `covered` in 1..=64. `head` 100 with `rend[n-1]` = 262,144 covers
/// 65 pages (`run_pages` 64, 65 `rhash` entries): `Corruption`. The twin
/// covers 64.
#[test]
fn i2_covered_65() {
    let page = |last: usize| {
        PageSpec::new(
            3,
            runs_entries("h/cov", &[65_536, 65_536, 65_536, last], 50),
        )
        .at(1, 100)
    };
    let twin = page(65_536 - 100);
    assert_eq!(twin.covered(), 64, "test bug");
    let bad = page(65_536);
    assert_eq!(bad.covered(), 65, "test bug");
    assert_eq!(bad.rule_run_pages(), 64, "test bug");
    hostile("covered 65", &twin, vec![("covered 65".into(), bad)]);
}

// ───────────────────────────── I3 ─────────────────────────────

/// I3: `rhash` has exactly `covered` entries. One entry more (a non-zero
/// hash after the section) is `Corruption`.
#[test]
fn i3_rhash_one_entry_more() {
    for (what, base) in with_run_bases() {
        let mut s = base.clone();
        s.rhash_count = Some(base.covered() + 1);
        hostile(
            &format!("rhash + 1, {what}"),
            &base,
            vec![(format!("{} entries", base.covered() + 1), s)],
        );
    }
}

/// I3: one entry fewer. On a page whose `rhash` with `covered − 1` entries
/// ends exactly at `0xFE8` (a writer that sized it by the own pages), the
/// derived section passes the payload: `Corruption`. The twin is a page
/// filled the same way with `covered` entries.
#[test]
fn i3_rhash_one_entry_fewer_on_a_full_page() {
    for (what, base) in [
        ("head > 0", PageSpec::new(9, Vec::new()).at(2, 1000)),
        ("head == 0", PageSpec::new(9, Vec::new()).at(0, 0)),
    ] {
        let twin = fill_to_end(base.clone(), None);
        let covered = twin.covered();
        let bad = fill_to_end(base, Some(covered - 1));
        assert_eq!(encode(&twin).offs.end, PAYLOAD_END, "test bug");
        assert_eq!(encode(&bad).offs.end, PAYLOAD_END, "test bug");
        hostile(
            &format!("rhash − 1, {what}"),
            &twin,
            vec![(format!("{} entries of {covered}", covered - 1), bad)],
        );
    }
}

/// I3: the section offsets count the head's 8 bytes. A page laid out
/// without them (the key heap right after `rend`) is `Corruption`.
#[test]
fn i3_offsets_without_the_head() {
    for (what, base) in with_run_bases() {
        let mut s = base.clone();
        s.head_in_layout = Some(false);
        hostile(
            &format!("no head in the layout, {what}"),
            &base,
            vec![("sections without the head".into(), s)],
        );
    }
}

/// I3: with `NO_VEND` the offsets are `NO_VEND`'s: an ILV page that sets
/// `NO_VEND` but keeps the `vend` column is `Corruption`.
#[test]
fn i3_no_vend_offsets_on_an_ilv_page() {
    for (what, base) in [
        ("head > 0", lean(tail())),
        ("head == 0", lean(head0())),
        ("no run", norun(true)),
    ] {
        let mut s = base.clone();
        s.lean = false;
        s.extra_flags = NO_VEND;
        hostile(
            &format!("NO_VEND with a vend column, {what}"),
            &base,
            vec![("vend column kept".into(), s)],
        );
    }
}

// ───────────────────────────── I4 ─────────────────────────────

/// I4: a covered page at or past `group_pages` is `Corruption`: a region
/// one page short of the last covered page (`p + run_pages`). With the
/// range inside the carried page, that page is `p` itself.
#[test]
fn i4_covered_page_past_group_pages() {
    let mut cases = with_run_bases();
    cases.push((
        "64 pages, head > 0",
        PageSpec::new(
            2,
            runs_entries("h/r64", &[65_536, 65_536, 65_536, 61_441], 60),
        )
        .at(1, 4095),
    ));
    cases.push((
        "64 pages, head == 0",
        PageSpec::new(
            2,
            runs_entries("h/r64z", &[65_536, 65_536, 65_536, 65_536], 70),
        )
        .at(0, 0),
    ));
    for (what, s) in cases {
        // The group region must hold `p + run_pages`: the last covered page
        // when the range has own pages, and the key page itself when it
        // lies inside the carried page (`run_pages` 0).
        let last = s.last_page();
        let last_covered = (0..s.covered()).map(|j| s.covered_page(j)).max();
        assert_eq!(
            Some(last),
            last_covered.map(|c| c.max(s.page_no)),
            "test bug: {what}: the last page"
        );
        pair(
            &format!("group_pages, {what}"),
            &s,
            &ctx(true, last + 1),
            &[(format!("group_pages = {last}"), s.clone())],
            &ctx(true, last),
        );
    }
}

// ─────────────────────── a head past the page ───────────────────────

/// A sealed header-only key page (every byte but the header and the
/// trailer zero) at `p` = 3 under [`wide`].
fn header_only(flags: u16, n: u16, seq_w: u8, seq_max: u64, kheap_len: u16) -> PageBuf {
    let mut b = [0u8; PAGE];
    b[0x00] = 0x02;
    b[0x01] = 0;
    put16(&mut b, 0x02, flags);
    put16(&mut b, 0x04, n);
    b[0x08] = seq_w;
    put16(&mut b, 0x10, kheap_len);
    put16(&mut b, 0x16, 1);
    put64(&mut b, 0x18, 0);
    put64(&mut b, 0x20, seq_max);
    put16(&mut b, 0x2C, 0x100);
    put16(&mut b, 0x2E, 0x200);
    put64(&mut b, 0xFE8, ID.object_id);
    put32(&mut b, 0xFF0, 3);
    b[0xFF4] = PAGE_TYPE_DATA;
    reseal(&mut b);
    b
}

/// Review round 1: an ILV page whose header puts `rend` and the head past
/// the page. `FLAG_ILV | HAS_RUN`, `n` = 256, `seq_w` = 8 (`seq_max` =
/// 2^40 over `seq_base` 0), `rend_off` = 0x100, `rhash_off` = 0x200,
/// `run_pages` = 1, sealed: every header rule a parser checks before the
/// head holds, but the sections derived up to the head (groups 0x80..0x880,
/// 2,048 seq bytes, the `vend` column, `rend`) already pass the page, so
/// the head (`rend_off + 4n`) cannot be read. Every parser at every level
/// must reject it with `Corruption`, never index out of the page, and the
/// trusted view of it must not panic. Variants: `seq_w` 4 (which still
/// puts `rend[n-1]` past the page), `NO_VEND`, and a key heap of 0xFFFF.
#[test]
fn ilv_head_past_the_page_is_corruption() {
    let base = FLAG_ILV | HAS_RUN;
    let cases: [(&str, u16, u16, u8, u64, u16); 5] = [
        ("n 256, seq_w 8", base, 256, 8, 1 << 40, 0),
        (
            "n 256, seq_w 8, NO_VEND",
            base | NO_VEND,
            256,
            8,
            1 << 40,
            0,
        ),
        ("n 256, seq_w 4", base, 256, 4, 1 << 20, 0),
        (
            "n 256, seq_w 8, kheap 0xFFFF",
            base,
            256,
            8,
            1 << 40,
            0xFFFF,
        ),
        ("n 200, seq_w 8", base, 200, 8, 1 << 40, 0),
    ];
    for (what, flags, n, seq_w, seq_max, kheap_len) in cases {
        let what = format!("head past the page ({what})");
        let b = header_only(flags, n, seq_w, seq_max, kheap_len);
        reject(&b, 3, &wide(), &what);
        for k in levels() {
            let lv = k.level();
            no_panic(|| {
                let v = KeyPageView::trusted(&b, 3, k);
                let _ = (v.len(), v.flags(), v.run_pages(), v.run_len(), v.ilv());
                for j in 0..66 {
                    let _ = (v.covered_page(j), v.covered_hash(j));
                }
                for i in 0..v.len() {
                    let _ = v.entry(i);
                }
            })
            .unwrap_or_else(|p| panic!("{what}: trusted view at {lv} panicked: {p}"));
        }
    }
}

// ───────────────────────────── flag bits ─────────────────────────────

/// Bit 9 and every bit above it are unknown on a key page, ILV or not.
#[test]
fn bits_9_and_up_are_unknown() {
    for (what, base) in [("head > 0", tail()), ("no run", norun(false))] {
        let bad = (9..16)
            .map(|bit| {
                let mut s = base.clone();
                s.extra_flags = 1 << bit;
                (format!("bit {bit}"), s)
            })
            .collect();
        hostile(&format!("unknown flags, {what}"), &base, bad);
    }
}

// ───────────────────────────── the differential ─────────────────────────────

fn il1_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_IL1_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_IL1_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

fn random_key(rng: &mut SimRng) -> Vec<u8> {
    let len = 1 + rng.below(20) as usize;
    let ff = rng.chance(1, 8);
    (0..len)
        .map(|_| {
            if ff || rng.chance(1, 10) {
                0xFF
            } else {
                b"abc/0189"[rng.below(8) as usize]
            }
        })
        .collect()
}

/// A random valid ILV page and its context.
fn random_page(rng: &mut SimRng) -> PageSpec {
    let p = rng.below(300) as u32;
    // One page in four is long (up to 256 entries before the fit), so a
    // page near the payload end with `seq_w` 8 is reachable.
    let n = if rng.chance(1, 4) {
        100 + rng.below(157) as usize
    } else {
        1 + rng.below(40) as usize
    };
    let mut keys: Vec<Vec<u8>> = (0..n).map(|_| random_key(rng)).collect();
    keys.sort();
    keys.dedup();
    let span = [0u64, 200, 60_000, 1 << 31, 1 << 40][rng.below(5) as usize];
    let span = if keys.len() == 1 { 0 } else { span };
    let seq_base = 1 + rng.below(1000);
    let lean_page = rng.chance(1, 2);
    let mut g = Mix(rng.next_u64());
    let mut es: Vec<Ent> = keys
        .into_iter()
        .map(|k| {
            let v = match rng.below(10) {
                0 | 1 => V::Tomb,
                2 | 3 => V::Inline(Vec::new()),
                4 if !lean_page => V::Inline(g.bytes(1 + rng.below(C as u64) as usize)),
                5 if !lean_page && rng.chance(1, 4) => V::Large {
                    first_page: 0,
                    len: 65_537,
                    check: rng.next_u64(),
                },
                _ => {
                    let len = match rng.below(8) {
                        0 => RUN_VALUE_MAX,
                        1 => C + 1,
                        _ => C + 1 + rng.below(6000) as usize,
                    };
                    V::Run(g.bytes(len))
                }
            };
            let seq = seq_base + if span == 0 { 0 } else { rng.below(span + 1) };
            ent(&k, seq, v)
        })
        .collect();
    // The span's two ends sit on the first two entries, so dropping
    // entries from the end to fit the page keeps `seq_w`.
    if es.len() >= 2 && span > 0 {
        es[0].seq = seq_base;
        es[1].seq = seq_base + span;
    }
    let mut s = PageSpec::new(p, es);
    s.lean = lean_page;
    let back = if p == 0 || rng.chance(1, 3) {
        0
    } else {
        1 + rng.below(u64::from(p.min(BACK_MAX))) as u32
    };
    let head = if back == 0 {
        0
    } else {
        1 + rng.below(4095) as u16
    };
    s = s.at(back, head);
    // Bound the range to 64 pages, then the page to its payload.
    while s.covered() > MAX_COVERED || s.run_len() > MAX_COVERED * PAGE {
        let i = s
            .entries
            .iter()
            .rposition(|e| matches!(e.v, V::Run(_)))
            .unwrap();
        s.entries[i].v = V::Tomb;
    }
    while s.entries.len() > 1 && layout(&s).end > PAYLOAD_END {
        s.entries.pop();
    }
    s
}

/// One field edit of [`mutate`].
type Edit = Box<dyn Fn(&mut PageBuf)>;

/// A mutation of a valid page: `(name, bytes)`.
fn mutate(rng: &mut SimRng, s: &PageSpec, e: &Encoded) -> (String, PageBuf) {
    let mut b = e.page;
    let o = e.offs;
    let p = s.page_no;
    let field = |rng: &mut SimRng| -> (String, Edit) {
        let at_head = o.head_off;
        match rng.below(11) {
            9 => {
                let n = o.n as u16;
                let v = [1u16, n - 1, n + 1, 255, 256, 257][rng.below(6) as usize];
                (
                    format!("n = {v}"),
                    Box::new(move |b: &mut PageBuf| put16(b, 0x04, v)),
                )
            }
            10 => {
                let v = [0u8, 1, 2, 4, 8][rng.below(5) as usize];
                (
                    format!("seq_w = {v}"),
                    Box::new(move |b: &mut PageBuf| b[0x08] = v),
                )
            }
            0 if at_head != 0 => {
                let v = [
                    p,
                    p.wrapping_add(1),
                    p.wrapping_add(2),
                    p.wrapping_sub(16),
                    p.wrapping_sub(17),
                    0,
                    u32::MAX,
                    rng.next_u64() as u32,
                ][rng.below(8) as usize];
                (
                    format!("base = {v}"),
                    Box::new(move |b: &mut PageBuf| put32(b, at_head, v)),
                )
            }
            1 if at_head != 0 => {
                let v = [0u16, 1, 4095, 4096, 0xFFFF][rng.below(5) as usize];
                (
                    format!("head = {v}"),
                    Box::new(move |b: &mut PageBuf| put16(b, at_head + 4, v)),
                )
            }
            2 if at_head != 0 => {
                let v = 1u16 << rng.below(16);
                (
                    format!("reserved = {v:#x}"),
                    Box::new(move |b: &mut PageBuf| put16(b, at_head + 6, v)),
                )
            }
            3 => {
                let rp = o.run_pages as u16;
                let v = [rp.wrapping_sub(1), rp + 1, 0, 64, 65][rng.below(5) as usize];
                (
                    format!("run_pages = {v}"),
                    Box::new(move |b: &mut PageBuf| put16(b, 0x16, v)),
                )
            }
            4 => {
                let bit = rng.below(16);
                (
                    format!("flags ^= bit {bit}"),
                    Box::new(move |b: &mut PageBuf| {
                        let f = le16(b, 0x02) ^ (1 << bit);
                        put16(b, 0x02, f)
                    }),
                )
            }
            5 if o.rend_off != 0 => {
                let at = o.rend_off + 4 * (o.n - 1);
                let d = [1u32, 4096, 8, u32::MAX][rng.below(4) as usize];
                (
                    format!("rend[n-1] += {d}"),
                    Box::new(move |b: &mut PageBuf| {
                        let v = le32(b, at).wrapping_add(d);
                        put32(b, at, v)
                    }),
                )
            }
            6 => {
                let at = [0x0E, 0x12, 0x2C, 0x2E, 0x0C][rng.below(5) as usize];
                let d = [8u16, 0xFFF8][rng.below(2) as usize];
                (
                    format!("offset at {at:#x} += {d:#x}"),
                    Box::new(move |b: &mut PageBuf| {
                        let v = le16(b, at).wrapping_add(d);
                        put16(b, at, v)
                    }),
                )
            }
            _ => {
                let at = rng.below(0xFF8) as usize;
                let bit = rng.below(8);
                (
                    format!("bit {bit} of byte {at:#x}"),
                    Box::new(move |b: &mut PageBuf| b[at] ^= 1 << bit),
                )
            }
        }
    };
    match rng.below(10) {
        0 => {
            let at = rng.below(PAGE as u64) as usize;
            let bit = rng.below(8);
            b[at] ^= 1 << bit;
            (format!("unsealed flip of bit {bit} at {at:#x}"), b)
        }
        1 => {
            let from = rng.below(PAGE as u64) as usize;
            b[from..].fill(0);
            if rng.chance(1, 2) {
                reseal(&mut b);
                (format!("zeroed from {from:#x}, resealed"), b)
            } else {
                (format!("zeroed from {from:#x}"), b)
            }
        }
        _ => {
            let (name, f) = field(rng);
            f(&mut b);
            reseal(&mut b);
            (format!("{name}, resealed"), b)
        }
    }
}

/// On a page every parser accepted, both parsers and every level agree on
/// the entries and the ILV range, and every run value is the `rend` step
/// read from the page's bytes: `ValueLoc::Run` is `rend[i−1]..rend[i]`
/// (`0..rend[0]` for entry 0), without `head` (review round 1 ruling:
/// readers add `head`).
fn agree(page: &PageBuf, p: u32, cx: &TableContext, what: &str) {
    let kp = parse_key_page(page, p, cx).unwrap();
    let covered = kp.ilv().map_or(0, |r| r.covered);
    let rend_off = usize::from(le16(page, 0x2C));
    let rend = |i: usize| le32(page, rend_off + 4 * i);
    for (i, e) in kp.entries().iter().enumerate() {
        if let ValueLoc::Run { start, end } = e.value {
            assert_ne!(rend_off, 0, "{what}: entry {i}: a run without rend");
            let want = (if i == 0 { 0 } else { rend(i - 1) }, rend(i));
            assert_eq!(
                (start, end),
                want,
                "{what}: parse_key_page entry {i}: ValueLoc::Run is not rend[i-1]..rend[i] (head {:?})",
                kp.ilv().map(|r| r.head)
            );
        }
    }
    for k in levels() {
        let lv = k.level();
        let v = KeyPageView::parse_with_kernels(page, p, cx, k).unwrap();
        let t = KeyPageView::trusted(page, p, k);
        for (who, v) in [("verified", &v), ("trusted", &t)] {
            let w = format!("{what}: {who} view at {lv}");
            assert_eq!(v.ilv(), kp.ilv(), "{w}: ilv()");
            assert_eq!(v.run_pages(), kp.run_pages(), "{w}: run_pages");
            assert_eq!(v.run_len(), kp.run_len(), "{w}: run_len");
            for j in 0..covered + 2 {
                assert_eq!(
                    v.covered_page(j),
                    kp.covered_page(j),
                    "{w}: covered_page({j})"
                );
                assert_eq!(
                    v.covered_hash(j),
                    kp.covered_hash(j),
                    "{w}: covered_hash({j})"
                );
            }
            let got: Vec<PageEntry> = (0..v.len()).map(|i| v.entry(i)).collect();
            assert_eq!(got, kp.entries(), "{w}: entries");
        }
    }
}

/// Random valid ILV pages and mutations of them: one verdict from both
/// parsers at every level, never a panic.
#[test]
fn differential_random_and_mutated_pages() {
    const PAGES: usize = 8;
    const MUTATIONS: usize = 32;
    let seeds = il1_seeds(16);
    // Pages with many entries and `seq_w` 8 (the review round 1 shape).
    let mut long_wide = 0usize;
    for &seed in &seeds {
        let mut rng = SimRng::new(0x11_D1FF ^ seed);
        for pi in 0..PAGES {
            let s = random_page(&mut rng);
            let e = encode(&s);
            let what = format!(
                "seed {seed} page {pi} (p {}, n {}, seq_w {}, head {}, base {}, covered {}, NO_VEND {})",
                s.page_no,
                s.entries.len(),
                e.offs.seq_w,
                s.head,
                s.base,
                s.covered(),
                e.offs.no_vend
            );
            if s.entries.len() >= 100 && e.offs.seq_w == 8 {
                long_wide += 1;
            }
            let cx = ctx(true, s.last_page() + 1 + rng.below(3) as u32);
            accept(&e.page, s.page_no, &cx, &format!("{what}: valid"));
            agree(&e.page, s.page_no, &cx, &format!("{what}: valid"));
            let ilv = kp_range(&e.page, s.page_no, &cx);
            let want = s.has_run().then(|| IlvRange {
                base: s.base,
                head: s.head,
                covered: s.covered() as u32,
            });
            assert_eq!(ilv, want, "{what}: ilv()");
            reject(
                &e.page,
                s.page_no,
                &ctx(false, cx.group_pages),
                &format!("{what}: under ilv: false"),
            );
            for mi in 0..MUTATIONS {
                let (name, b) = mutate(&mut rng, &s, &e);
                let w = format!("{what}: mutation {mi} ({name})");
                let (ok, _) = judge(&b, s.page_no, &cx, &w);
                if ok {
                    agree(&b, s.page_no, &cx, &w);
                }
            }
        }
    }
    if seeds.len() >= 16 {
        assert!(
            long_wide > 0,
            "test bug: {} seeds made no page with 100+ entries and seq_w 8",
            seeds.len()
        );
    }
}

fn kp_range(page: &PageBuf, p: u32, cx: &TableContext) -> Option<IlvRange> {
    parse_key_page(page, p, cx).unwrap().ilv()
}
