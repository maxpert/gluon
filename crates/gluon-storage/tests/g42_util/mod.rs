//! Shared support for slice 042's tests (`tests/g42_*.rs`): faster page
//! verification with identical verdicts. Each test file includes it as
//! `mod g1_util; mod g2_util; mod g42_util;` (G1's model, oracle encoder
//! and headers; G2's levels and `no_panic`), unchanged.
//!
//! # The oracle
//!
//! [`reference::ref_check`] is the verifier of `main` at `434e670`
//! (`page/view.rs` `check_collect`), frozen as a copy in this directory
//! with every rule and the K4 scalar reference it calls. It returns the
//! page's layout (`Layout`, field for field) and every entry's full user
//! key (what `KeyCollect` receives). Its verdict is also checked against
//! G1's `parse_key_page` on every key page, so a slip in the copy shows as
//! a test bug, not as an engine failure.
//!
//! # The paths under test (all public; nothing private is reached)
//!
//! ```text
//! validate_key_page(&page, page_no, &TableContext, &'static Kernels)      key page verdict
//! KeyPageView::parse_with_kernels(..)                                     verdict + layout + keys
//!   len, page_no, flags, run_pages, run_len, all_run, front,
//!   cont_prev, cont_next, entry(i), value(i), wanted_pages, verify_run_page
//! page::index::descend(&IndexContext, fetch, key, snapshot, kernels)      index page verdict
//! page::index::parse_index_page(..)                                       index entries
//! table2::Table2::open_with_kernels + group_last(ord)                     index level 0 keys (KeyCollect)
//! ```
//!
//! The layout is compared through what a view exposes: `len`, `flags`,
//! `run_pages`, `run_len`, `all_run` directly, `vheap_off` through
//! `front()` and every inline slot's page offsets, `cp`, `kheap_off`,
//! `kheap_len` through every key, `seq_off`, `seq_w`, `seq_base` through
//! every seq, `rend_off` through every run range and `wanted_pages`,
//! `rhash_off` through `verify_run_page`. A direct comparison of `Layout`
//! and of `KeyCollect` needs a `testing` hook the engine does not have yet
//! (see the slice 042 red-test report).
//!
//! Seeds: `GLUON_G42_SEED` replays one seed; otherwise `0..GLUON_G42_SEEDS`
//! (default per test). Every failure names its seed, case and level.

#![allow(dead_code, unused_imports)]

pub mod reference;

/// Slice FMT-A: which of the two refusals a sealed page gets.
#[path = "../fmta_util/mod.rs"]
pub mod fmta_util;

use std::cmp::Ordering;
use std::collections::BTreeSet;

pub use gluon_storage::page::index::{IndexContext, IndexEntry, descend, parse_index_page};
pub use gluon_storage::page::{KeyPageView, validate_key_page};
pub use reference::*;

pub use crate::g1_util::*;
pub use crate::g2_util::{Kernels, SimdLevel, levels, no_panic, scalar};

// ───────────────────────────── seeds ─────────────────────────────

/// `GLUON_G42_SEED` replays one seed; otherwise `0..GLUON_G42_SEEDS`
/// (default `default`).
pub fn g42_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_G42_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    (0..env_count("GLUON_G42_SEEDS", default)).collect()
}

pub fn below(rng: &mut SimRng, n: usize) -> usize {
    rng.below(n as u64) as usize
}

pub fn pick<T: Copy>(rng: &mut SimRng, xs: &[T]) -> T {
    xs[below(rng, xs.len())]
}

// ───────────────────────────── a key page case ─────────────────────────────

/// One key page with what verifying it needs: its context and its run
/// pages (zero padded, in order).
#[derive(Clone)]
pub struct PageCase {
    pub name: String,
    pub page: PageBuf,
    pub page_no: u32,
    pub ctx: TableContext,
    pub run: Vec<PageBuf>,
}

/// The run bytes of a group cut into zero-padded pages.
pub fn run_pages_of(run: &[u8]) -> Vec<PageBuf> {
    run.chunks(PAGE_SIZE)
        .map(|ch| {
            let mut pg = [0u8; PAGE_SIZE];
            pg[..ch.len()].copy_from_slice(ch);
            pg
        })
        .collect()
}

/// The key pages of a built region, with their run pages.
pub fn region_cases(name: &str, r: &GroupRegion, c: &BuilderConfig) -> Vec<PageCase> {
    let ctx = ctx_of(r, c, ID);
    key_page_numbers(&r.pages, r.group_pages)
        .into_iter()
        .map(|p| {
            let rp = hdr(&r.pages[p as usize]).run_pages;
            PageCase {
                name: format!("{name}/p{p}"),
                page: r.pages[p as usize],
                page_no: p,
                ctx,
                run: r.pages[p as usize + 1..p as usize + 1 + rp].to_vec(),
            }
        })
        .collect()
}

// ───────────────────────────── the key-page judge ─────────────────────────────

/// The pages a selection of entries touches in the run (K15's meaning),
/// from the reference's run ranges.
fn ref_wanted(page: &PageBuf, l: &RefLayout, select: &[u64; 4]) -> u64 {
    let mut out = 0u64;
    for i in 0..l.n {
        if (select[i / 64] >> (i % 64)) & 1 == 0 {
            continue;
        }
        let (s, e) = ref_run(page, l, i);
        if e > s {
            for j in s / 4096..=(e - 1) / 4096 {
                out |= 1 << j;
            }
        }
    }
    out
}

/// The reference's verdict on run page `j` of an accepted key page.
fn ref_run_page_ok(page: &PageBuf, l: &RefLayout, j: u32, run_page: &PageBuf) -> bool {
    if j >= l.run_pages {
        return false;
    }
    if run_hash(run_page) != ref_rhash(page, l, j as usize) {
        return false;
    }
    if j + 1 == l.run_pages {
        let tail = (l.run_len as usize).saturating_sub(PAGE_SIZE * j as usize);
        if run_page[tail.min(PAGE_SIZE)..].iter().any(|&b| b != 0) {
            return false;
        }
    }
    true
}

#[track_caller]
fn want_corruption<T>(got: &Result<T, Error>, what: &dyn Fn() -> String) {
    want_refusal(got, false, what);
}

/// Slice FMT-A: a refusal of a `newer` build's page is `UnsupportedVersion`,
/// any other `Corruption`.
#[track_caller]
fn want_refusal<T>(got: &Result<T, Error>, newer: bool, what: &dyn Fn() -> String) {
    if let Err(e) = got {
        fmta_util::check_refusal(e, newer, &what());
    }
}

/// Judges one key page at every level this CPU supports: the frozen
/// reference's verdict (checked against G1's) against `validate_key_page`
/// and `KeyPageView::parse_with_kernels`; on acceptance, the view's layout
/// and every entry against the reference's layout and collected keys, and
/// each of `run` through `verify_run_page`. Returns whether the reference
/// accepted.
pub fn judge_key(
    page: &PageBuf,
    page_no: u32,
    ctx: &TableContext,
    run: &[PageBuf],
    what: &dyn Fn() -> String,
) -> bool {
    let want = no_panic(|| ref_check(page, page_no, &RefRole::Key(*ctx)))
        .unwrap_or_else(|p| panic!("{}: test bug: the reference panicked: {p}", what()));
    let g1 = no_panic(|| parse_key_page(page, page_no, ctx))
        .unwrap_or_else(|p| panic!("{}: G1's parser panicked: {p}", what()));
    assert_eq!(
        want.is_ok(),
        g1.is_ok(),
        "{}: test bug: the frozen reference says {:?}, G1 says {:?}",
        what(),
        want.as_ref().map(|_| ()),
        g1.as_ref().map(|_| ())
    );
    let newer = fmta_util::newer_page(page, page_no, ctx.object_id, ctx.seed, 1);
    for k in levels() {
        let lv = k.level();
        let at = || format!("{}: level {lv}", what());
        let v = no_panic(|| validate_key_page(page, page_no, ctx, k))
            .unwrap_or_else(|p| panic!("{}: validate_key_page panicked: {p}", at()));
        assert_eq!(
            v.is_ok(),
            want.is_ok(),
            "{}: validate_key_page says {v:?}, the reference says {:?}",
            at(),
            want.as_ref().map(|_| ())
        );
        want_refusal(&v, newer, &at);
        let w = no_panic(|| KeyPageView::parse_with_kernels(page, page_no, ctx, k))
            .unwrap_or_else(|p| panic!("{}: parse_with_kernels panicked: {p}", at()));
        match (&w, &want) {
            (Ok(view), Ok(r)) => {
                let es = g1.as_ref().map(|d| d.entries()).unwrap_or(&[]);
                compare_view(view, page, r, es, run, &at);
            }
            (Err(_), Err(_)) => want_refusal(&w, newer, &at),
            _ => panic!(
                "{}: parse_with_kernels says {:?}, the reference says {:?}",
                at(),
                w.as_ref().map(|_| ()),
                want.as_ref().map(|_| ())
            ),
        }
    }
    if let (Ok(r), Ok(d)) = (&want, &g1) {
        // The reference's run-page verdicts are G1's.
        for (j, rp) in run.iter().enumerate() {
            assert_eq!(
                ref_run_page_ok(page, &r.layout, j as u32, rp),
                d.verify_run_page(j as u32, rp).is_ok(),
                "{}: test bug: the reference's run page {j} verdict is not G1's",
                what()
            );
        }
    }
    want.is_ok()
}

/// A verified view against the reference's layout and keys and G1's
/// decoded entries.
fn compare_view(
    view: &KeyPageView<'_>,
    page: &PageBuf,
    r: &RefOut,
    g1: &[PageEntry],
    run: &[PageBuf],
    at: &dyn Fn() -> String,
) {
    let l = &r.layout;
    assert_eq!(view.len(), l.n, "{}: len (n)", at());
    assert_eq!(view.page_no(), l.page_no, "{}: page_no", at());
    assert_eq!(view.flags(), l.flags, "{}: flags", at());
    assert_eq!(view.run_pages(), l.run_pages, "{}: run_pages", at());
    assert_eq!(view.run_len(), l.run_len, "{}: run_len", at());
    assert_eq!(view.all_run(), l.all_run, "{}: all_run", at());
    assert_eq!(
        usize::from(view.front()),
        l.vheap_off.div_ceil(64),
        "{}: front (vheap_off)",
        at()
    );
    assert_eq!(
        view.cont_prev(),
        l.flags & CONT_PREV != 0,
        "{}: cont_prev",
        at()
    );
    assert_eq!(
        view.cont_next(),
        l.flags & CONT_NEXT != 0,
        "{}: cont_next",
        at()
    );
    assert_eq!(g1.len(), l.n, "{}: test bug: G1's entry count", at());
    for i in 0..l.n {
        let e = view.entry(i);
        assert_eq!(e, g1[i], "{}: entry {i} differs from G1's", at());
        assert_eq!(e.key, r.keys[i], "{}: entry {i}: the collected key", at());
        assert_eq!(e.seq, ref_seq(page, l, i), "{}: entry {i}: seq", at());
        assert_eq!(
            e.same_key,
            ref_same_key(page, i),
            "{}: entry {i}: SAME_KEY",
            at()
        );
        let v = view.value(i);
        assert_eq!(
            v,
            e.value,
            "{}: entry {i}: value(i) is not entry(i).value",
            at()
        );
        match v {
            ValueLoc::Inline { start, end } => {
                assert_eq!(
                    (start, end),
                    ref_slot(page, l, i),
                    "{}: entry {i}: slot",
                    at()
                )
            }
            ValueLoc::Run { start, end } => {
                assert_eq!(
                    (start, end),
                    ref_run(page, l, i),
                    "{}: entry {i}: run",
                    at()
                )
            }
            ValueLoc::Large(_) => {
                let (s, e) = ref_slot(page, l, i);
                assert_eq!(e - s, 16, "{}: entry {i}: large slot", at());
            }
            ValueLoc::None => {}
        }
    }
    for select in [
        [u64::MAX; 4],
        [0x5555_5555_5555_5555; 4],
        [1, 0, 0, 1 << 63],
        [0; 4],
    ] {
        assert_eq!(
            view.wanted_pages(&select),
            ref_wanted(page, l, &select),
            "{}: wanted_pages({select:x?})",
            at()
        );
    }
    for (j, rp) in run.iter().enumerate() {
        let got = no_panic(|| view.verify_run_page(j as u32, rp))
            .unwrap_or_else(|p| panic!("{}: verify_run_page({j}) panicked: {p}", at()));
        assert_eq!(
            got.is_ok(),
            ref_run_page_ok(page, l, j as u32, rp),
            "{}: verify_run_page({j}): {got:?}",
            at()
        );
        want_corruption(&got, at);
    }
    for j in [l.run_pages, l.run_pages + 1, 64, u32::MAX] {
        let rp = run.first().copied().unwrap_or([0u8; PAGE_SIZE]);
        let got = no_panic(|| view.verify_run_page(j, &rp))
            .unwrap_or_else(|p| panic!("{}: verify_run_page({j}) panicked: {p}", at()));
        assert!(
            matches!(got, Err(Error::Corruption(_))),
            "{}: verify_run_page({j}) past the run: {got:?}",
            at()
        );
    }
}

/// [`judge_key`] on a case.
pub fn judge_case(c: &PageCase, what: &dyn Fn() -> String) -> bool {
    judge_key(&c.page, c.page_no, &c.ctx, &c.run, what)
}

// ───────────────────────────── the index-page judge ─────────────────────────────

/// The `IndexContext` an index page at `page_no` is judged under: its root
/// is `page_no` at `level`, level 0's children may run to `u32::MAX`, and
/// an upper level's children are `0..=page_no`.
pub fn index_ctx(page_no: u32, level: u8) -> IndexContext {
    IndexContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        group_pages: u32::MAX,
        index_first: 0,
        index_pages: page_no + 1,
        index_levels: level + 1,
    }
}

/// `index.rs`'s children rule for a page the reference accepted, under
/// [`index_ctx`].
fn children_ok(page: &PageBuf, l: &RefLayout, level: u8) -> bool {
    let aux = u64::from(le32(page, 0x28));
    let n = l.n as u64;
    if level == 0 {
        let runs: u64 = (0..l.n)
            .map(|i| u64::from(page[ref_slot(page, l, i).0]))
            .sum();
        aux + n + runs <= u64::from(u32::MAX)
    } else {
        aux + n <= u64::from(l.page_no) + 1
    }
}

/// The first entry at or after `(key, snap)` in internal order.
fn ref_seek_internal(page: &PageBuf, r: &RefOut, key: &[u8], snap: Seq) -> usize {
    (0..r.layout.n)
        .find(|&i| match r.keys[i].as_slice().cmp(key) {
            Ordering::Greater => true,
            Ordering::Equal => ref_seq(page, &r.layout, i) <= snap,
            Ordering::Less => false,
        })
        .unwrap_or(r.layout.n)
}

/// Judges one index page at `level` at every level this CPU supports,
/// through `descend` (a one-page tree whose root is the page) for each
/// probe, and through `parse_index_page` at the process kernels: the
/// reference's verdict, then the answer and the entries it implies.
/// Returns whether the reference accepted.
pub fn judge_index(
    page: &PageBuf,
    page_no: u32,
    level: u8,
    probes: &[(Vec<u8>, Seq)],
    what: &dyn Fn() -> String,
) -> bool {
    let role = RefRole::Index {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        level,
    };
    let want = no_panic(|| ref_check(page, page_no, &role))
        .unwrap_or_else(|p| panic!("{}: test bug: the reference panicked: {p}", what()));
    let ictx = index_ctx(page_no, level);
    let children = want
        .as_ref()
        .map(|r| children_ok(page, &r.layout, level))
        .unwrap_or(false);
    for k in levels() {
        let lv = k.level();
        for (key, snap) in probes {
            let at = || format!("{}: level {lv}: descend({key:02x?}, {snap})", what());
            let mut calls = 0u32;
            let mut fetch = |no: u32| -> Result<&PageBuf, Error> {
                calls += 1;
                if calls == 1 && no == page_no {
                    Ok(page)
                } else {
                    Err(Error::InvalidArgument(format!("g42: child {no}")))
                }
            };
            let got = no_panic(|| descend(&ictx, &mut fetch, key, *snap, k))
                .unwrap_or_else(|p| panic!("{}: panicked: {p}", at()));
            let r = match &want {
                Err(e) => {
                    assert!(
                        got.is_err(),
                        "{}: the reference rejects ({e}), descend says {got:?}",
                        at()
                    );
                    let newer = fmta_util::newer_page(page, page_no, ictx.object_id, ictx.seed, 2);
                    want_refusal(&got, newer, &at);
                    continue;
                }
                Ok(r) => r,
            };
            if !children {
                assert!(
                    matches!(got, Err(Error::Corruption(_))),
                    "{}: children out of bounds, descend says {got:?}",
                    at()
                );
                continue;
            }
            let l = &r.layout;
            let i = ref_seek_internal(page, r, key, *snap);
            if i == l.n {
                assert!(
                    matches!(got, Ok(None)),
                    "{}: past every separator, descend says {got:?}",
                    at()
                );
            } else if level == 0 {
                let slot = |t: usize| ref_slot(page, l, t).0;
                let runs: u64 = (0..i).map(|t| u64::from(page[slot(t)])).sum();
                let want_ref = GroupRef {
                    page: (u64::from(le32(page, 0x28)) + i as u64 + runs) as u32,
                    run: page[slot(i)],
                    front: page[slot(i) + 1],
                    last_key: r.keys[i].clone(),
                    last_seq: ref_seq(page, l, i),
                };
                match &got {
                    Ok(Some(g)) => assert_eq!(g, &want_ref, "{}: entry {i}", at()),
                    _ => panic!("{}: want {want_ref:?}, got {got:?}", at()),
                }
            } else {
                assert!(
                    matches!(&got, Err(Error::InvalidArgument(m)) if m.starts_with("g42: child")),
                    "{}: want the fetch of child {i}, got {got:?}",
                    at()
                );
            }
        }
    }
    let at = || format!("{}: parse_index_page", what());
    let got = no_panic(|| parse_index_page(page, page_no, level, &ictx))
        .unwrap_or_else(|p| panic!("{}: panicked: {p}", at()));
    match (&want, &got) {
        (Ok(r), Ok(ip)) if children => {
            let l = &r.layout;
            assert_eq!(ip.page_no(), page_no, "{}: page_no", at());
            assert_eq!(ip.level(), level, "{}: level", at());
            assert_eq!(ip.aux(), le32(page, 0x28), "{}: aux", at());
            assert_eq!(ip.flags(), l.flags, "{}: flags", at());
            let es = ip.entries();
            assert_eq!(es.len(), l.n, "{}: entries", at());
            for (i, e) in es.iter().enumerate() {
                let (s, _) = ref_slot(page, l, i);
                let want_e = IndexEntry {
                    key: r.keys[i].clone(),
                    seq: ref_seq(page, l, i),
                    same_key: ref_same_key(page, i),
                    group: (level == 0).then(|| (page[s], page[s + 1])),
                };
                assert_eq!(e, &want_e, "{}: entry {i}", at());
            }
        }
        (Ok(_), Err(Error::Corruption(_))) if !children => {}
        (Err(_), Err(_)) => {
            let newer = fmta_util::newer_page(page, page_no, ictx.object_id, ictx.seed, 2);
            want_refusal(&got, newer, &at);
        }
        _ => panic!(
            "{}: got {:?}, the reference says {:?} (children {children})",
            at(),
            got.as_ref().map(|_| ()),
            want.as_ref().map(|_| ())
        ),
    }
    want.is_ok()
}

// ───────────────────────────── generating pages ─────────────────────────────

/// How a page's user keys look past the shared prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rest {
    /// The first 4 bytes from a pool of 1 to 3 heads: long head tie runs,
    /// ordered by their suffixes.
    Tie,
    /// 0 to 5 bytes from a 5-byte alphabet: short heads (valid < 4).
    Short,
    /// 0 to 24 bytes, any value.
    Random,
    /// 0 to 8 bytes from {00, 01, 7F, 80, FE, FF}: the sign bit of a head
    /// and keys of `FF` bytes.
    Edge,
    /// 5 to 120 bytes, any value.
    Long,
}

/// What one generated key page holds.
#[derive(Debug, Clone, Copy)]
pub struct Profile {
    /// Entries wanted (a page that does not fit loses entries from its end).
    pub n: usize,
    /// Bytes every key starts with: 0 to 64.
    pub prefix: usize,
    /// The prefix is all `FF`.
    pub prefix_ff: bool,
    pub rest: Rest,
    /// The seq width wanted: 0, 1, 2, 4 or 8.
    pub seq_w: usize,
    /// Keys with 2 or 3 versions (`SAME_KEY`).
    pub versions: bool,
    /// `(C, O)`.
    pub co: (usize, usize),
    pub tombstones: bool,
    pub runs: bool,
    pub large: bool,
    /// Entry 0 continues the previous page's key (`CONT_PREV`).
    pub cont_prev: bool,
    pub cont_next: bool,
}

pub const PREFIXES: [usize; 14] = [0, 0, 1, 3, 4, 5, 8, 15, 16, 17, 31, 33, 63, 64];
pub const CO: [(usize, usize); 7] = [
    (0, 0),
    (16, 0),
    (100, 100),
    (512, 0),
    (1024, 512),
    (2048, 0),
    (2048, 2048),
];

/// A random profile; `n` 1 and 256 and every `seq_w` come up often.
pub fn random_profile(rng: &mut SimRng) -> Profile {
    let n = match below(rng, 10) {
        0 => 1,
        1 => 256,
        2 => 2,
        3 => pick(rng, &[15, 16, 17, 31, 32, 33]),
        4 => 200 + below(rng, 57),
        _ => 1 + below(rng, 120),
    };
    let big = n >= 150;
    let seq_w = if n == 1 {
        0
    } else if big {
        pick(rng, &[0, 1, 2, 4])
    } else {
        pick(rng, &[0, 1, 2, 4, 8])
    };
    let rest = if big {
        pick(rng, &[Rest::Tie, Rest::Short, Rest::Edge])
    } else {
        pick(
            rng,
            &[
                Rest::Tie,
                Rest::Tie,
                Rest::Short,
                Rest::Random,
                Rest::Edge,
                Rest::Long,
            ],
        )
    };
    Profile {
        n,
        prefix: pick(rng, &PREFIXES),
        prefix_ff: rng.chance(1, 4),
        rest,
        seq_w,
        versions: seq_w > 0 && rng.chance(1, 2),
        co: pick(rng, &CO),
        tombstones: rng.chance(1, 2),
        runs: !big && rng.chance(1, 2),
        large: !big && rng.chance(1, 4),
        cont_prev: rng.chance(1, 6),
        cont_next: rng.chance(1, 4),
    }
}

/// One key's bytes past the prefix. `big` pages (150 entries or more) get
/// short suffixes, so that 256 entries fit.
fn gen_rest(rng: &mut SimRng, rest: Rest, heads: &[[u8; 4]], big: bool) -> Vec<u8> {
    const SMALL: [u8; 5] = [0x00, 0x01, 0x61, 0x62, 0xFF];
    const EDGE: [u8; 6] = [0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF];
    match rest {
        Rest::Tie if big => {
            let mut r = pick(rng, heads).to_vec();
            let len = 1 + below(rng, 2);
            r.extend(random_bytes(rng, len));
            r
        }
        Rest::Tie => {
            let mut r = pick(rng, heads).to_vec();
            let len = below(rng, 9);
            r.extend((0..len).map(|_| pick(rng, &SMALL)));
            r
        }
        Rest::Short => {
            let len = below(rng, 6);
            (0..len).map(|_| pick(rng, &SMALL)).collect()
        }
        Rest::Random => {
            let len = below(rng, 25);
            random_bytes(rng, len)
        }
        Rest::Edge => {
            let len = below(rng, if big { 6 } else { 9 });
            (0..len).map(|_| pick(rng, &EDGE)).collect()
        }
        Rest::Long => {
            let len = 5 + below(rng, 116);
            random_bytes(rng, len)
        }
    }
}

/// `count` distinct user keys, sorted.
fn gen_keys(rng: &mut SimRng, p: &Profile, count: usize) -> Vec<Vec<u8>> {
    let prefix: Vec<u8> = if p.prefix_ff {
        vec![0xFF; p.prefix]
    } else {
        random_bytes(rng, p.prefix)
    };
    let pool = 1 + below(rng, 3);
    let heads: Vec<[u8; 4]> = (0..pool)
        .map(|_| {
            let mut h = [0u8; 4];
            for b in &mut h {
                *b = if rng.chance(1, 3) {
                    0xFF
                } else {
                    rng.next_u64() as u8
                };
            }
            h
        })
        .collect();
    let mut set = BTreeSet::new();
    let mut tries = 0;
    while set.len() < count && tries < 50 * count + 100 {
        let mut k = prefix.clone();
        k.extend(gen_rest(rng, p.rest, &heads, p.n >= 150));
        set.insert(k);
        tries += 1;
    }
    set.into_iter().collect()
}

/// The seq span of a width: 0 for 0, else a value whose width is `w`.
fn span_for(rng: &mut SimRng, w: usize) -> u64 {
    let (lo, hi) = match w {
        0 => return 0,
        1 => (2u64, 0xFF),
        2 => (0x100, 0xFFFF),
        4 => (0x1_0000, 0xFFFF_FFFF),
        _ => (1 << 32, MAX_SEQ),
    };
    match below(rng, 3) {
        0 => lo,
        1 => hi,
        _ => lo + rng.below(hi - lo),
    }
}

/// A large reference in bounds of any `large_pages >= 1 << 20`.
fn large_ref_for(rng: &mut SimRng, len: usize) -> [u8; 16] {
    let mut r = [0u8; 16];
    r[0..4].copy_from_slice(&(rng.below(1000) as u32).to_le_bytes());
    r[4..8].copy_from_slice(&(len as u32).to_le_bytes());
    r[8..16].copy_from_slice(&rng.next_u64().to_le_bytes());
    r
}

/// The entries of a page under `p`, in internal order, before fitting.
pub fn gen_entries(rng: &mut SimRng, p: &Profile) -> Vec<OEntry> {
    let n = p.n.max(1);
    // Versions per key, summing to n.
    let mut versions = Vec::new();
    let mut left = n;
    while left > 0 {
        let v = if p.versions {
            (1 + below(rng, 3)).min(left)
        } else {
            1
        };
        versions.push(v);
        left -= v;
    }
    let keys = gen_keys(rng, p, versions.len());
    versions.truncate(keys.len());
    let span = span_for(rng, p.seq_w);
    let base = match below(rng, 4) {
        0 => 0,
        1 => MAX_SEQ - span,
        _ => rng.below(MAX_SEQ - span + 1),
    };
    // Deltas: distinct and descending within a key.
    let mut deltas: Vec<Vec<u64>> = versions
        .iter()
        .map(|&v| {
            let mut d: Vec<u64> = Vec::with_capacity(v);
            while d.len() < v {
                let x = if span == 0 { 0 } else { rng.below(span + 1) };
                if !d.contains(&x) {
                    d.push(x);
                }
                if span == 0 {
                    break;
                }
            }
            d.sort_unstable_by(|a, b| b.cmp(a));
            d
        })
        .collect();
    if span > 0 && !deltas.is_empty() {
        let a = below(rng, deltas.len());
        deltas[a][0] = span;
        let b = if deltas[a].len() >= 2 || deltas.len() == 1 {
            a
        } else {
            (a + 1 + below(rng, deltas.len() - 1)) % deltas.len()
        };
        let last = deltas[b].len() - 1;
        if !(a == b && last == 0) {
            deltas[b][last] = 0;
        }
    }
    let (c, o) = p.co;
    let mut run_total = 0usize;
    let mut out = Vec::with_capacity(n);
    for (ki, key) in keys.iter().enumerate() {
        for (vi, d) in deltas[ki].iter().enumerate() {
            let same_key = vi > 0 || (out.is_empty() && p.cont_prev);
            let seq = base + d;
            let tomb = p.tombstones && rng.chance(1, 5);
            let limit = if same_key { o } else { c };
            let mut len = match below(rng, 8) {
                0 => 0,
                1 => 1 + below(rng, 16),
                2 => limit.saturating_sub(1),
                3 => limit,
                4 => limit + 1,
                5 => limit + 1 + below(rng, 3000),
                6 => pick(rng, &[RUN_VALUE_MAX, RUN_VALUE_MAX + 1, 70_000]),
                _ => below(rng, 64),
            };
            if p.n >= 150 {
                len = len.min(1);
            }
            let mut vk = class(c, o, Kind::Value, len, same_key);
            if vk == ValueKind::Large && !p.large {
                len = len.min(RUN_VALUE_MAX);
                vk = class(c, o, Kind::Value, len, same_key);
            }
            if vk == ValueKind::Run && (!p.runs || run_total + len > MAX_RUN_BYTES) {
                len = limit.min(16);
                vk = class(c, o, Kind::Value, len, same_key);
            }
            let (vk, value, large_ref) = if tomb {
                (ValueKind::Tombstone, Vec::new(), None)
            } else {
                match vk {
                    ValueKind::Large => {
                        (ValueKind::Large, Vec::new(), Some(large_ref_for(rng, len)))
                    }
                    ValueKind::Run => {
                        run_total += len;
                        (ValueKind::Run, value_bytes(rng, len), None)
                    }
                    k => (k, value_bytes(rng, len), None),
                }
            };
            out.push(OEntry {
                key: key.clone(),
                seq,
                vk,
                same_key,
                value,
                large_ref,
            });
        }
    }
    out
}

/// Drops entries from the end until the page fits.
pub fn fit(mut es: Vec<OEntry>) -> Vec<OEntry> {
    while es.len() > 1 && layout(&es).end > PAYLOAD_END {
        es.pop();
    }
    es
}

/// A random valid key page under a random profile.
pub fn gen_key_page(rng: &mut SimRng, name: &str) -> (Profile, PageCase) {
    let p = random_profile(rng);
    gen_key_page_with(rng, &p, name)
}

/// A random valid key page under `p`.
pub fn gen_key_page_with(rng: &mut SimRng, p: &Profile, name: &str) -> (Profile, PageCase) {
    let es = fit(gen_entries(rng, p));
    let page_no = rng.below(3000) as u32;
    let (page, run) = encode_key_page(&es, p.cont_next, page_no, ID.object_id, seed_of(&ID));
    let run = run_pages_of(&run);
    let ctx = TableContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        cutoffs: cut(p.co.0, p.co.1),
        group_pages: page_no + run.len() as u32 + 1 + rng.below(3) as u32,
        large_pages: 1 << 20,
        ilv: false,
        codec: gluon_storage::page::CodecContext::NONE,
    };
    (
        *p,
        PageCase {
            name: format!("{name} {p:?}"),
            page,
            page_no,
            ctx,
            run,
        },
    )
}

/// A random index page at `level` under a random profile (no runs, no
/// tombstones, no large values: level 0 values `[run, front]`, upper levels
/// empty), with `aux` in bounds for [`index_ctx`]; returns it with its
/// `page_no` and the probes to descend with.
pub fn gen_index_page(rng: &mut SimRng, level: u8) -> (Profile, PageBuf, u32, Vec<(Vec<u8>, Seq)>) {
    let mut p = random_profile(rng);
    p.runs = false;
    p.large = false;
    p.tombstones = false;
    p.cont_prev = rng.chance(1, 8);
    let mut es = gen_entries(rng, &p);
    for e in &mut es {
        e.vk = ValueKind::Inline;
        e.large_ref = None;
        e.value = if level == 0 {
            let run = if rng.chance(1, 4) {
                0
            } else {
                below(rng, 65) as u8
            };
            let front = 1 + below(rng, 64) as u8;
            vec![run, front]
        } else {
            Vec::new()
        };
    }
    let es = fit(es);
    let n = es.len() as u32;
    let page_no = 300 + rng.below(5000) as u32;
    let aux = if level == 0 {
        rng.below(100_000) as u32
    } else {
        rng.below(u64::from(page_no + 1 - n)) as u32
    };
    let seed = seed_of(&ID);
    let (mut b, run) = encode_key_page(&es, p.cont_next, page_no, ID.object_id, seed);
    assert!(run.is_empty(), "test bug: an index page with a run");
    b[0x01] = 1;
    b[0x09] = level;
    put32(&mut b, 0x28, aux);
    b[0xFF4] = 2;
    reseal(&mut b, seed);
    let mut probes = Vec::new();
    for _ in 0..3 {
        let e = &es[below(rng, es.len())];
        let snap = match below(rng, 3) {
            0 => e.seq,
            1 => e.seq.saturating_sub(1),
            _ => e.seq.saturating_add(1),
        };
        probes.push((e.key.clone(), snap));
    }
    let len = below(rng, 6);
    probes.push((random_bytes(rng, len), MAX_SEQ));
    probes.push((vec![0xFF; 1 + below(rng, 70)], 0));
    (p, b, page_no, probes)
}

// ───────────────────────────── mutating pages ─────────────────────────────

/// Adds `delta` to the little-endian field of `w` bytes at `at`.
fn step(b: &mut PageBuf, at: usize, w: usize, delta: i64) {
    let mut v = [0u8; 8];
    v[..w].copy_from_slice(&b[at..at + w]);
    let x = u64::from_le_bytes(v).wrapping_add(delta as u64);
    b[at..at + w].copy_from_slice(&x.to_le_bytes()[..w]);
}

/// One seeded mutation of a valid page: a single byte anywhere, a column
/// entry stepped, or a header field stepped; resealed under `seed` unless
/// the mutation is a bare flip. Returns what it did and the page.
pub fn mutate(rng: &mut SimRng, base: &PageBuf, seed: u64) -> (String, PageBuf) {
    let mut b = *base;
    let h = hdr(base);
    let n = h.n.clamp(1, 256);
    let mut reseal_it = true;
    let desc = match below(rng, 10) {
        0..=3 => {
            let at = below(rng, 0xFF8);
            let v = match below(rng, 4) {
                0 => b[at] ^ (1 << below(rng, 8)),
                1 => 0,
                2 => 0xFF,
                _ => rng.next_u64() as u8,
            };
            b[at] = v;
            reseal_it = !rng.chance(1, 10);
            format!("byte {at:#05x} = {v:#04x} ({})", field_name(base, at))
        }
        4 => {
            let at = below(rng, 0x80);
            b[at] ^= 1 << below(rng, 8);
            format!(
                "header/hint byte {at:#04x} bit flip ({})",
                field_name(base, at)
            )
        }
        5..=7 => {
            let i = below(rng, n);
            let go = 0x80 + 128 * (i / 16);
            let li = i % 16;
            let d = if rng.chance(1, 2) { 1 } else { -1 };
            match below(rng, 9) {
                0 => {
                    let j = below(rng, 4);
                    step(&mut b, go + 4 * li + j, 1, d);
                    format!("entry {i}: head byte {j} {d:+}")
                }
                1 => {
                    step(&mut b, go + 0x40 + li, 1, d);
                    format!("entry {i}: tag {d:+}")
                }
                2 => {
                    step(&mut b, go + 0x50 + 2 * li, 2, d);
                    format!("entry {i}: kend {d:+}")
                }
                3 => {
                    b[go + 0x70 + li] ^= 0x80;
                    format!("entry {i}: SAME_KEY toggled")
                }
                4 => {
                    let at = go + 0x70 + li;
                    b[at] = (b[at] & !0x38) | ((below(rng, 8) as u8) << 3);
                    format!("entry {i}: head-count field {}", (b[at] >> 3) & 7)
                }
                5 => {
                    let at = go + 0x70 + li;
                    b[at] = (b[at] & !0x07) | below(rng, 8) as u8;
                    format!("entry {i}: kind code {}", b[at] & 7)
                }
                6 if h.seq_w > 0 && h.seq_off + (i + 1) * h.seq_w <= PAYLOAD_END => {
                    step(&mut b, h.seq_off + i * h.seq_w, h.seq_w, d);
                    format!("entry {i}: seq delta {d:+}")
                }
                7 if h.vend_off + 2 * i + 2 <= PAYLOAD_END => {
                    step(&mut b, h.vend_off + 2 * i, 2, d);
                    format!("entry {i}: vend {d:+}")
                }
                8 if h.rend_off != 0 && h.rend_off + 4 * i + 4 <= PAYLOAD_END => {
                    let dd = if rng.chance(1, 2) { d } else { d * 4096 };
                    step(&mut b, h.rend_off + 4 * i, 4, dd);
                    format!("entry {i}: rend {dd:+}")
                }
                _ => {
                    b[go + 0x70 + li] ^= 0x40;
                    format!("entry {i}: kinds bit 6")
                }
            }
        }
        _ => {
            const FIELDS: [(usize, usize, &str); 19] = [
                (0x02, 2, "flags"),
                (0x04, 2, "n"),
                (0x06, 2, "cp_len"),
                (0x08, 1, "seq_w"),
                (0x09, 1, "ilevel"),
                (0x0A, 2, "seq_off"),
                (0x0C, 2, "vend_off"),
                (0x0E, 2, "kheap_off"),
                (0x10, 2, "kheap_len"),
                (0x12, 2, "vheap_off"),
                (0x14, 2, "vheap_len"),
                (0x16, 2, "run_pages"),
                (0x18, 8, "seq_base"),
                (0x20, 8, "seq_max"),
                (0x28, 4, "aux"),
                (0x2C, 2, "rend_off"),
                (0x2E, 2, "rhash_off"),
                (0x30, 1, "prefix16[0]"),
                (0x3F, 1, "prefix16[15]"),
            ];
            let (at, w, name) = pick(rng, &FIELDS);
            if name == "flags" {
                let bit = below(rng, 16);
                b[at + bit / 8] ^= 1 << (bit % 8);
                format!("flags bit {bit} toggled")
            } else {
                let d = pick(rng, &[1i64, -1, 8, -8]);
                step(&mut b, at, w, d);
                format!("{name} {d:+}")
            }
        }
    };
    if reseal_it {
        reseal(&mut b, seed);
    }
    (
        format!("{desc}{}", if reseal_it { ", resealed" } else { "" }),
        b,
    )
}
